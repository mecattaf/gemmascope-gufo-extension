// SPDX-License-Identifier: MIT
// The Gemma 3 forward on the device (executor.hpp). The layer loop, cache
// layout and projection split follow franzmoca/gemma4-gufo-extension
// hip/executor.cpp at a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt);
// every operator's semantics is docs/GEMMA3-SEMANTICS.md's, as the CPU
// reference (src/reference.cpp) computes it.
#include "src/hip/executor.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>

#include "src/hip/gemv.hpp"
#include "src/hip/half_gemm.hpp"
#include "src/hip/kernels.hpp"

namespace gufo::models::gemmascope::rocm {
namespace {

/// Prefill batches from this many rows take the GEMM's 128 x 128 tiles
/// (gemma4 passes the same width for its dense binary16 projections).
constexpr std::size_t kWideGemmRows = 128;

}  // namespace

Executor::Executor(const DeviceModel& model, std::uint32_t max_rows)
    : model_(model), max_rows_(max_rows) {}

Executor::~Executor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  if (scratch_ != nullptr)
    (void)hipFree(scratch_);
  if (kv_cache_ != nullptr)
    (void)hipFree(kv_cache_);
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           std::uint32_t max_context,
                                           std::uint32_t max_rows,
                                           std::string* error) {
  const auto fail = [&](std::string why) -> std::unique_ptr<Executor> {
    if (error)
      *error = std::move(why);
    return nullptr;
  };
  const TextConfig& c = model.config();
  if (!SupportedHeadDim(c.head_dim))
    return fail("the HIP executor supports head_dim 128 and 256, not " +
                std::to_string(c.head_dim));
  if (c.num_kv_heads == 0 || c.num_heads % c.num_kv_heads != 0)
    return fail("attention heads do not group over the KV heads");
  if (c.hidden_size % 32 != 0 || c.intermediate_size % 32 != 0)
    return fail("projection widths must be multiples of 32");
  if (c.hidden_size > 6144)
    return fail("the fused residual norms take rows of at most 6144 values");
  if (max_rows == 0 || max_context == 0)
    return fail("the executor needs at least one row and one position");
  std::unique_ptr<Executor> e(new Executor(model, max_rows));
  e->kv_ = PlanKvCache(c, max_context, max_rows);
  e->layout_ = PlanScratch(c, max_rows);
  e->steer_prompt_.assign(c.num_layers, 0);
  e->steer_generated_.assign(c.num_layers, 0);
  if (hip::AllocateDevice(&e->kv_cache_, e->kv_.bytes) != hipSuccess)
    return fail("cannot allocate the K/V caches (" +
                std::to_string(e->kv_.bytes) + " bytes)");
  if (hip::AllocateDevice(&e->scratch_, e->layout_.total) != hipSuccess)
    return fail("cannot allocate the forward scratch (" +
                std::to_string(e->layout_.total) + " bytes)");
  if (hipMemset(e->scratch_, 0, e->layout_.total) != hipSuccess ||
      hipStreamCreateWithFlags(&e->stream_, hipStreamNonBlocking) != hipSuccess)
    return fail("cannot prepare the executor stream");
  return e;
}

void Executor::SetSteering(const std::vector<LayerSteer>& steer) {
  const TextConfig& c = model_.config();
  std::fill(steer_prompt_.begin(), steer_prompt_.end(), 0);
  std::fill(steer_generated_.begin(), steer_generated_.end(), 0);
  auto* base = Scratch<float>(layout_.steer);
  const std::size_t d = c.hidden_size;
  for (const LayerSteer& s : steer) {
    if (s.layer >= c.num_layers)
      throw std::invalid_argument("steering layer out of range");
    const auto upload = [&](const std::vector<float>& v, std::size_t which,
                            std::vector<std::uint8_t>& set) {
      if (v.empty())
        return;
      if (v.size() != d)
        throw std::invalid_argument("steering vector width differs");
      HIP_CHECK(hipMemcpyAsync(base + (2 * std::size_t{s.layer} + which) * d,
                               v.data(), d * sizeof(float),
                               hipMemcpyHostToDevice, stream_));
      set[s.layer] = 1;
    };
    upload(s.prompt, 0, steer_prompt_);
    upload(s.generated, 1, steer_generated_);
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
}

const float* Executor::Steer(std::uint32_t layer, bool generated) const {
  const auto& set = generated ? steer_generated_ : steer_prompt_;
  if (set[layer] == 0)
    return nullptr;
  const std::size_t d = model_.config().hidden_size;
  return Scratch<float>(layout_.steer) +
         (2 * std::size_t{layer} + (generated ? 1 : 0)) * d;
}

void Executor::Project(const void* w, const float* x, float* y,
                       std::uint32_t rows, std::uint32_t m, std::uint32_t k) {
  if (rows <= kGemvRows) {
    if (!LaunchHalfGemv(w, x, y, rows, m, k, stream_))
      throw std::runtime_error("binary16 GEMV shape unsupported");
    return;
  }
  auto* half = Scratch<__half>(layout_.half);
  NarrowActivations(x, half, std::size_t{rows} * k,
                    Scratch<std::uint32_t>(layout_.overflow), stream_);
  if (!UnquantizedF16Gemm(w, half, y, rows, m, k, stream_, kWideGemmRows))
    throw std::runtime_error("binary16 GEMM shape unsupported");
}

void Executor::Forward(std::span<const std::int32_t> tokens, bool generated,
                       std::span<const TapCopy> taps,
                       std::vector<float>* logits) {
  const TextConfig& c = model_.config();
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (rows == 0 || rows > max_rows_)
    throw std::invalid_argument("forward rows must be 1 to " +
                                std::to_string(max_rows_));
  if (std::size_t{position_} + rows > kv_.max_context)
    throw std::invalid_argument("the sequence exceeds the context of " +
                                std::to_string(kv_.max_context));
  for (const std::int32_t t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size)
      throw std::invalid_argument("token id outside the vocabulary");
  std::vector<std::uint8_t> tapped(c.num_layers, 0);
  std::vector<float*> tap_dst(c.num_layers, nullptr);
  for (const TapCopy& t : taps) {
    if (t.layer >= c.num_layers || t.dst == nullptr)
      throw std::invalid_argument("tap layer out of range");
    tapped[t.layer] = 1;
    tap_dst[t.layer] = t.dst;
  }

  const std::uint32_t d = c.hidden_size;
  const std::uint32_t hd = c.head_dim;
  const std::uint32_t qd = c.num_heads * hd;
  const std::uint32_t kvd = c.num_kv_heads * hd;
  const std::uint32_t ffn = c.intermediate_size;
  const auto eps = static_cast<float>(c.rms_norm_eps);
  float* x = Scratch<float>(layout_.x);
  float* h = Scratch<float>(layout_.h);
  float* q = Scratch<float>(layout_.q);
  float* k = Scratch<float>(layout_.k);
  float* v = Scratch<float>(layout_.v);
  float* attn = Scratch<float>(layout_.attn);
  float* o = Scratch<float>(layout_.o);
  float* gate = Scratch<float>(layout_.gate);
  float* up = Scratch<float>(layout_.up);
  auto* ids = Scratch<std::int32_t>(layout_.tokens);
  auto* overflow = Scratch<std::uint32_t>(layout_.overflow);
  auto* cache = static_cast<std::uint8_t*>(kv_cache_);

  HIP_CHECK(hipMemsetAsync(overflow, 0, 2 * sizeof(std::uint32_t), stream_));
  HIP_CHECK(hipMemcpyAsync(ids, tokens.data(), rows * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream_));
  // Gemma3TextScaledWordEmbedding, then layer 0's input_layernorm.
  EmbedRows(model_.embed(), ids, x, rows, d, stream_);
  ScaleRmsNorm(x, static_cast<float>(c.EmbeddingScale()),
               model_.layer(0).input_norm, h, rows, d, eps, stream_);
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const DeviceLayer& L = model_.layer(l);
    const KvLayerLayout& cache_l = kv_.layers[l];
    const bool sliding = c.IsSliding(l);
    const std::uint32_t ring = cache_l.ring ? cache_l.slots : 0;
    auto* k_cache = reinterpret_cast<std::uint16_t*>(cache + cache_l.k_offset);
    auto* v_cache = reinterpret_cast<std::uint16_t*>(cache + cache_l.v_offset);

    Project(L.q, h, q, rows, qd, d);
    Project(L.k, h, k, rows, kvd, d);
    Project(L.v, h, v, rows, kvd, d);
    QkvPost({q, k, v, L.q_norm, L.k_norm, model_.inv_freq(sliding), k_cache,
             v_cache, rows, c.num_heads, c.num_kv_heads, hd, position_, ring,
             eps, overflow + 1},
            stream_);
    Attention({q, k_cache, v_cache, attn, rows, c.num_heads, c.num_kv_heads, hd,
               position_, sliding ? c.sliding_window : 0U, ring,
               static_cast<float>(c.AttentionScale())},
              stream_);
    Project(L.o, attn, o, rows, d, qd);
    // post_attention_layernorm, the residual add, pre_feedforward_layernorm.
    PostAttentionNorm(o, L.post_attn_norm, x, L.pre_ffn_norm, h, rows, d, eps,
                      stream_);
    Project(L.gate, h, gate, rows, ffn, d);
    Project(L.up, h, up, rows, ffn, d);
    GeGlu(gate, up, std::size_t{rows} * ffn, stream_);
    Project(L.down, gate, o, rows, d, ffn);
    const float* next = l + 1 < c.num_layers ? model_.layer(l + 1).input_norm
                                             : model_.final_norm();
    if (const float* add = Steer(l, generated)) {
      // The steered path: the residual add, then the steering vector, then
      // the next norm of the steered residual. Layers without a vector take
      // the fused branch below, so alpha = 0 is the unsteered forward.
      PostFeedForwardNorm(o, L.post_ffn_norm, x, nullptr, h, rows, d, eps,
                          stream_);
      AddRows(x, add, rows, d, stream_);
      RmsNorm(x, next, h, rows, d, eps, stream_);
    } else {
      PostFeedForwardNorm(o, L.post_ffn_norm, x, next, h, rows, d, eps,
                          stream_);
    }
    // The resid_post tap (gemma4 hip/executor.cpp:1138 calls its tap sink
    // here): the block output after any steering add.
    if (tapped[l] != 0)
      HIP_CHECK(hipMemcpyAsync(tap_dst[l], x,
                               std::size_t{rows} * d * sizeof(float),
                               hipMemcpyDeviceToHost, stream_));
  }
  if (logits != nullptr) {
    // The last row's logits against the (tied) binary16 head; h holds the
    // final norm of every row.
    float* out = Scratch<float>(layout_.logits);
    if (!LaunchHalfGemv(model_.head(), h + std::size_t{rows - 1} * d, out, 1,
                        c.vocab_size, d, stream_))
      throw std::runtime_error("logit GEMV shape unsupported");
    logits->resize(c.vocab_size);
    HIP_CHECK(hipMemcpyAsync(logits->data(), out,
                             std::size_t{c.vocab_size} * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
  }
  std::uint32_t counts[2] = {0, 0};
  HIP_CHECK(hipMemcpyAsync(counts, overflow, sizeof(counts),
                           hipMemcpyDeviceToHost, stream_));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(stream_));
  // The activation count first: a narrowed activation past 65504 is stored
  // as inf, the GEMM turns its row into inf/NaN, the post-FFN norm spreads
  // that over the residual row, and the next layer's QkvPost then counts
  // those NaN keys and values as K/V overflow. K/V counts of a pass whose
  // activations overflowed mean nothing; the 16-row rerun
  // (engine_hip.cpp RunPrompt) decides whether K/V really overflow.
  if (counts[0] != 0)
    throw ActivationOverflow(std::to_string(counts[0]) +
                             " prefill activations left the binary16 range");
  if (counts[1] != 0)
    throw std::runtime_error(
        std::to_string(counts[1]) +
        " K/V values left the binary16 range of the cache at positions " +
        std::to_string(position_) + ".." + std::to_string(position_ + rows - 1));
  position_ += rows;
}

}  // namespace gufo::models::gemmascope::rocm
