// SPDX-License-Identifier: MIT
// Row kernels of the Gemma 3 HIP executor: the token embedding, the fused
// residual norms, Q/K/V post-processing with RoPE and the binary16 caches,
// attention, GeGLU and the steering add.
//
// Transferred from franzmoca/gemma4-gufo-extension hip/kernels.hpp and
// hip/kernels.hip.cpp at a71716a (identical at the registry-reviewed
// 8dcfdbb8; MIT, Francesco Moca, LICENSES/gemma4.txt) and adapted to Gemma 3
// as docs/GEMMA3-SEMANTICS.md states it:
//   - no V norm (QkvPost writes the raw V projection to the cache);
//   - RoPE angles are float32 products position * inv_freq[i] of host
//     tables (src/reference.cpp RopeInverseFrequencies: per attention kind,
//     linear scaling folded in) instead of ggml's theta_scale^i / factor;
//   - attention scores are scaled by query_pre_attn_scalar^-0.5 (gemma4
//     uses scale 1);
//   - head_dim 128 (27B) as well as 256 (270M, 1B, 4B, 12B);
//   - no layer output scale in the post-FFN norm;
// and reduced to the dense single-session path: no Q8_1 prefill encodings,
// WMMA activation packs, MTP drafter, sibling rows, derived keys, image
// rows, experts, split (batch-invariant) attention or key moves.
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_KERNELS_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemmascope::rocm {

/// x[r] = float(table[tokens[r]]) for a binary16 [vocab][dim] table.
void EmbedRows(const void* table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, std::uint32_t dim, hipStream_t stream);

/// x[r] *= scale; h[r] = rms(x[r]) * weight. The scaled token embedding
/// (Gemma3TextScaledWordEmbedding, scale sqrt(hidden)) feeding the first
/// input norm.
void ScaleRmsNorm(float* x, float scale, const float* weight, float* h,
                  std::uint32_t rows, std::uint32_t dim, float eps,
                  hipStream_t stream);

/// Plain row RMSNorm: y[r] = rms(x[r]) * weight (weight already 1 + w).
void RmsNorm(const float* x, const float* weight, float* y, std::uint32_t rows,
             std::uint32_t dim, float eps, hipStream_t stream);

/// x[r] += rms(o[r]) * post_norm; h[r] = rms(x[r]) * next_norm
/// (post_attention_layernorm, the residual add, pre_feedforward_layernorm).
void PostAttentionNorm(const float* o, const float* post_norm, float* x,
                       const float* next_norm, float* h, std::uint32_t rows,
                       std::uint32_t dim, float eps, hipStream_t stream);

/// x[r] += rms(f[r]) * post_norm; then, when next_norm is not null,
/// h[r] = rms(x[r]) * next_norm (post_feedforward_layernorm, the residual
/// add, and the next layer's input_layernorm or the final norm). A null
/// next_norm leaves h alone: the executor then adds a steering vector to x
/// and normalizes it with RmsNorm.
void PostFeedForwardNorm(const float* f, const float* post_norm, float* x,
                         const float* next_norm, float* h, std::uint32_t rows,
                         std::uint32_t dim, float eps, hipStream_t stream);

/// Per-head attention input post-processing for `rows` consecutive positions
/// starting at `first_position`:
///   Q = rope(rms(q) * q_norm) in place (FP32);
///   K = rope(rms(k) * k_norm) and V = v written as binary16 into the caches
///   at slot (position % ring), ring 0 meaning a linear cache.
/// Pair i (dims i and i + head_dim / 2, NEOX halves) turns by the float32
/// angle position * inv_freq[i]. Every K or V value whose binary16 is not
/// finite adds one to *overflow.
struct QkvPostArgs {
  float* q;
  const float* k;
  const float* v;
  const float* q_norm;  ///< [head_dim], 1 + w
  const float* k_norm;  ///< [head_dim], 1 + w
  const float* inv_freq;  ///< [head_dim / 2]
  std::uint16_t* k_cache;  ///< binary16 [slots][kv_heads][head_dim]
  std::uint16_t* v_cache;  ///< binary16 [slots][kv_heads][head_dim]
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t first_position;
  std::uint32_t ring;
  float eps;
  std::uint32_t* overflow;
};
void QkvPost(const QkvPostArgs& args, hipStream_t stream);

/// Attention of FP32 queries over the binary16 K/V caches: row r queries
/// position first_position + r and attends keys [lo, position] with
/// lo = position + 1 - window when window > 0 and position + 1 > window
/// (masking_utils.py sliding_window_overlay), else 0. Keys live at slot
/// (key % ring) when ring > 0. Head h reads KV head h / (heads / kv_heads).
/// Scores are (q . k) * scale before the softmax.
struct AttentionArgs {
  const float* q;
  const std::uint16_t* k_cache;
  const std::uint16_t* v_cache;
  float* out;  ///< [rows][heads * head_dim]
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t first_position;
  std::uint32_t window;
  std::uint32_t ring;
  float scale;
};
void Attention(const AttentionArgs& args, hipStream_t stream);

/// gate[i] = gelu_tanh(gate[i]) * up[i] over `count` values (in place).
void GeGlu(float* gate, const float* up, std::size_t count, hipStream_t stream);

/// x[r] += v for every row (the steering add, v device [dim]).
void AddRows(float* x, const float* v, std::uint32_t rows, std::uint32_t dim,
             hipStream_t stream);

/// Head widths QkvPost and Attention take.
[[nodiscard]] constexpr bool SupportedHeadDim(std::uint32_t d) noexcept {
  return d == 128 || d == 256;
}

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_KERNELS_HPP_
