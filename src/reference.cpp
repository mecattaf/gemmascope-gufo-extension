// SPDX-License-Identifier: MIT
// Transferred from franzmoca/gemma4-gufo-extension reference.cpp at a71716a
// (MIT, Francesco Moca; LICENSES/gemma4.txt): double-accumulating MatMul,
// RMSNorm, NEOX rotation, window-masked attention over full K/V, GeGLU and
// the layer loop. Adapted to dense Gemma 3 as transformers 5.17.0 defines it
// (docs/GEMMA3-SEMANTICS.md): Hugging Face (1 + w) norm weights, no V norm,
// attention scale query_pre_attn_scalar^-0.5, float32 RoPE angles with
// per-kind bases and linear scaling, no experts, no layer output scale and
// no logit softcap. OpenMP is replaced by WorkerPool.
#include "src/reference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/device_plan.hpp"
#include "src/weight_map.hpp"

namespace gufo::models::gemmascope {
namespace {

/// y = x * rsqrt(mean(x^2) + eps) * w, with w already 1 + weight
/// (Gemma3RMSNorm, modeling_gemma3.py:142-150).
void RmsNorm(const float* x, const float* w, std::size_t n, double eps,
             float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    sum += static_cast<double>(x[i]) * x[i];
  const double scale = 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
  for (std::size_t i = 0; i < n; ++i)
    y[i] = static_cast<float>(static_cast<double>(x[i]) * scale * w[i]);
}

/// gelu(x, approximate="tanh") (activations.py:45, GELUTanh).
double GeluTanh(double x) {
  constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
  return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
}

/// inv_freq = 1 / (base ** (arange(0, dim, 2) / dim)) / factor, in float32
/// (modeling_gemma3.py:203, modeling_rope_utils.py:184-189).
std::vector<float> InverseFrequencies(const Rope& rope, std::uint32_t dim) {
  std::vector<float> out(dim / 2);
  const auto base = static_cast<float>(rope.theta);
  const auto factor = static_cast<float>(rope.type == "linear" ? rope.factor : 1.0);
  for (std::uint32_t i = 0; i < dim / 2; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
    float inv = 1.0F / std::pow(base, exponent);
    if (rope.type == "linear")
      inv /= factor;
    out[i] = inv;
  }
  return out;
}

/// q * cos + rotate_half(q) * sin with cos/sin of the float32 angle
/// inv_freq * position (modeling_gemma3.py:212-225, 228-258).
void Rotate(float* head, std::uint32_t dim, std::uint32_t position,
            const std::vector<float>& inv_freq) {
  const std::uint32_t half = dim / 2;
  const auto pos = static_cast<float>(position);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float angle = inv_freq[i] * pos;
    const auto c = static_cast<float>(std::cos(static_cast<double>(angle)));
    const auto s = static_cast<float>(std::sin(static_cast<double>(angle)));
    const double a = head[i];
    const double b = head[i + half];
    head[i] = static_cast<float>(a * c - b * s);
    head[i + half] = static_cast<float>(b * c + a * s);
  }
}

struct Fail {
  std::string why;
};

}  // namespace

std::vector<float> RopeInverseFrequencies(const Rope& rope, std::uint32_t dim) {
  return InverseFrequencies(rope, dim);
}

std::uint64_t TextParameterCount(const TextConfig& c) {
  const std::uint64_t hidden = c.hidden_size;
  const std::uint64_t q = std::uint64_t{c.num_heads} * c.head_dim;
  const std::uint64_t kv = std::uint64_t{c.num_kv_heads} * c.head_dim;
  const std::uint64_t ffn = c.intermediate_size;
  const std::uint64_t per_layer = hidden * q * 2 + hidden * kv * 2 +
                                  hidden * ffn * 3 + hidden * 4 +
                                  std::uint64_t{c.head_dim} * 2;
  std::uint64_t total = std::uint64_t{c.vocab_size} * hidden +
                        per_layer * c.num_layers + hidden;
  if (!c.tie_word_embeddings)
    total += std::uint64_t{c.vocab_size} * hidden;
  return total;
}

std::string CpuReferenceRefusal(const TextConfig& config) {
  const std::uint64_t params = TextParameterCount(config);
  if (params <= kCpuReferenceMaxParameters)
    return {};
  return "the CPU reference holds float32 weights and takes at most " +
         std::to_string(kCpuReferenceMaxParameters / 1'000'000) +
         "M parameters; this model has " + std::to_string(params / 1'000'000) +
         "M; run it with the HIP engine on a gfx1151 GPU (--engine hip)";
}

std::optional<Gemma3Weights> Gemma3Weights::Load(const TextConfig& config,
                                                 const TensorSource& source,
                                                 std::string* error) {
  try {
    if (std::string why = CpuReferenceRefusal(config); !why.empty())
      throw Fail{why};
    if (config.layer_types.size() != config.num_layers)
      throw Fail{"layer_types does not list every layer"};
    if (config.head_dim % 2 != 0)
      throw Fail{"head_dim must be even for RoPE"};
    // The names, shapes and slots come from the weight map the HIP
    // executor uploads too (src/weight_map.cpp).
    std::string why;
    const auto map = ResolveWeightMap(config, source, &why);
    if (!map)
      throw Fail{why};
    const auto read = [&](const WeightEntry& e) {
      std::vector<float> out(static_cast<std::size_t>(e.Elements()));
      source.Read(e.name, 0, out);
      if (e.norm())
        for (float& v : out)
          v = 1.0F + v;  // float32, as 1.0 + weight.float()
      return out;
    };
    Gemma3Weights w;
    w.config = config;
    w.layers.resize(config.num_layers);
    for (const WeightEntry& e : map->entries) {
      if (e.layer < 0) {
        switch (e.role) {
          case WeightRole::kEmbed:
            w.embed = read(e);
            break;
          case WeightRole::kLmHead:
            w.lm_head = read(e);
            break;
          case WeightRole::kFinalNorm:
            w.final_norm = read(e);
            break;
          default:
            throw Fail{"unexpected model-level " + e.name};
        }
        continue;
      }
      Layer& L = w.layers.at(static_cast<std::size_t>(e.layer));
      std::vector<float>* slot = nullptr;
      switch (e.role) {
        case WeightRole::kInputNorm: slot = &L.input_norm; break;
        case WeightRole::kQ: slot = &L.q; break;
        case WeightRole::kK: slot = &L.k; break;
        case WeightRole::kV: slot = &L.v; break;
        case WeightRole::kQNorm: slot = &L.q_norm; break;
        case WeightRole::kKNorm: slot = &L.k_norm; break;
        case WeightRole::kO: slot = &L.o; break;
        case WeightRole::kPostAttnNorm: slot = &L.post_attn_norm; break;
        case WeightRole::kPreFfnNorm: slot = &L.pre_ffn_norm; break;
        case WeightRole::kGate: slot = &L.gate; break;
        case WeightRole::kUp: slot = &L.up; break;
        case WeightRole::kDown: slot = &L.down; break;
        case WeightRole::kPostFfnNorm: slot = &L.post_ffn_norm; break;
        default:
          throw Fail{"unexpected per-layer " + e.name};
      }
      *slot = read(e);
    }
    return w;
  } catch (const Fail& f) {
    if (error)
      *error = f.why;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
  }
  return std::nullopt;
}

float RoundBinary16(float value) noexcept {
  return static_cast<float>(static_cast<_Float16>(value));
}

TokenId Argmax(std::span<const float> logits) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > logits[best])
      best = i;
  return static_cast<TokenId>(best);
}

Gemma3Reference::Gemma3Reference(const Gemma3Weights& weights, unsigned threads)
    : weights_(weights), pool_(threads) {
  inv_freq_full_ =
      InverseFrequencies(weights.config.rope_full, weights.config.head_dim);
  inv_freq_sliding_ =
      InverseFrequencies(weights.config.rope_sliding, weights.config.head_dim);
  Reset();
}

void Gemma3Reference::Reset() {
  position_ = 0;
  keys_.assign(weights_.config.num_layers, {});
  values_.assign(weights_.config.num_layers, {});
}

void Gemma3Reference::MatMul(const std::vector<float>& weight,
                             std::size_t outputs, std::size_t inputs,
                             const float* x, std::size_t rows, float* out) {
  pool_.For(outputs, 8, [&](std::size_t begin, std::size_t end) {
    for (std::size_t o = begin; o < end; ++o) {
      const float* w = weight.data() + o * inputs;
      std::size_t r = 0;
      // Four rows at a time: four independent sums, each in the same order
      // as the one-row loop below, so results do not depend on batching.
      for (; r + 4 <= rows; r += 4) {
        const float* x0 = x + r * inputs;
        const float* x1 = x0 + inputs;
        const float* x2 = x1 + inputs;
        const float* x3 = x2 + inputs;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (std::size_t c = 0; c < inputs; ++c) {
          const double wc = w[c];
          a0 += wc * x0[c];
          a1 += wc * x1[c];
          a2 += wc * x2[c];
          a3 += wc * x3[c];
        }
        out[r * outputs + o] = static_cast<float>(a0);
        out[(r + 1) * outputs + o] = static_cast<float>(a1);
        out[(r + 2) * outputs + o] = static_cast<float>(a2);
        out[(r + 3) * outputs + o] = static_cast<float>(a3);
      }
      for (; r < rows; ++r) {
        const float* xr = x + r * inputs;
        double a = 0.0;
        for (std::size_t c = 0; c < inputs; ++c) {
          const double wc = w[c];
          a += wc * xr[c];
        }
        out[r * outputs + o] = static_cast<float>(a);
      }
    }
  });
}

void Gemma3Reference::Attention(std::uint32_t layer, const float* q,
                                std::size_t rows, float* out) {
  const TextConfig& c = weights_.config;
  const std::uint32_t dim = c.head_dim;
  const std::uint32_t heads = c.num_heads;
  const std::uint32_t group = heads / c.num_kv_heads;
  const std::size_t kv_stride = std::size_t{c.num_kv_heads} * dim;
  const std::vector<float>& keys = keys_[layer];
  const std::vector<float>& values = values_[layer];
  const bool sliding = c.IsSliding(layer);
  const double scale = c.AttentionScale();
  const std::uint32_t first = position_;
  pool_.For(rows * heads, 1, [&](std::size_t begin, std::size_t end) {
    std::vector<double> scores;
    std::vector<double> acc(dim);
    for (std::size_t item = begin; item < end; ++item) {
      const std::size_t r = item / heads;
      const auto h = static_cast<std::uint32_t>(item % heads);
      const auto pos = static_cast<std::uint32_t>(first + r);
      // Causal; sliding layers see keys with kv > q - window
      // (masking_utils.py:81, 100): the last `window` positions.
      const std::uint32_t lo =
          sliding && pos + 1 > c.sliding_window ? pos + 1 - c.sliding_window : 0;
      const std::uint32_t hi = pos + 1;
      const float* qh = q + (r * heads + h) * dim;
      const std::uint32_t kvh = h / group;
      scores.assign(hi - lo, 0.0);
      std::uint32_t p = lo;
      for (; p + 4 <= hi; p += 4) {
        const float* k0 = keys.data() + std::size_t{p} * kv_stride + kvh * dim;
        const float* k1 = k0 + kv_stride;
        const float* k2 = k1 + kv_stride;
        const float* k3 = k2 + kv_stride;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (std::uint32_t d = 0; d < dim; ++d) {
          const double qd = qh[d];
          s0 += qd * k0[d];
          s1 += qd * k1[d];
          s2 += qd * k2[d];
          s3 += qd * k3[d];
        }
        scores[p - lo] = s0 * scale;
        scores[p + 1 - lo] = s1 * scale;
        scores[p + 2 - lo] = s2 * scale;
        scores[p + 3 - lo] = s3 * scale;
      }
      for (; p < hi; ++p) {
        const float* k = keys.data() + std::size_t{p} * kv_stride + kvh * dim;
        double s = 0.0;
        for (std::uint32_t d = 0; d < dim; ++d) {
          const double qd = qh[d];
          s += qd * k[d];
        }
        scores[p - lo] = s * scale;
      }
      double max_score = -INFINITY;
      for (const double s : scores)
        max_score = std::max(max_score, s);
      double total = 0.0;
      for (double& s : scores) {
        s = std::exp(s - max_score);
        total += s;
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      for (p = lo; p < hi; ++p) {
        const float* v = values.data() + std::size_t{p} * kv_stride + kvh * dim;
        const double weight = scores[p - lo] / total;
        for (std::uint32_t d = 0; d < dim; ++d)
          acc[d] += weight * v[d];
      }
      float* o = out + (r * heads + h) * dim;
      for (std::uint32_t d = 0; d < dim; ++d)
        o[d] = static_cast<float>(acc[d]);
    }
  });
}

void Gemma3Reference::Forward(
    std::span<const TokenId> tokens, std::span<const Add> adds,
    std::span<const std::uint32_t> taps,
    std::map<std::uint32_t, std::vector<float>>* taps_out, Logits logits_rows,
    std::vector<float>* logits) {
  const TextConfig& c = weights_.config;
  const std::size_t n = tokens.size();
  if (n == 0)
    return;
  const std::size_t d = c.hidden_size;
  const std::size_t dim = c.head_dim;
  const std::size_t heads = c.num_heads;
  const std::size_t kv_heads = c.num_kv_heads;
  const std::size_t q_dim = heads * dim;
  const std::size_t kv_dim = kv_heads * dim;
  const std::size_t ffn = c.intermediate_size;
  const double eps = c.rms_norm_eps;
  for (const Add& add : adds)
    if (add.layer >= c.num_layers || add.vector.size() != d)
      throw std::invalid_argument("gemma3 reference: bad residual add");
  for (const std::uint32_t tap : taps)
    if (tap >= c.num_layers)
      throw std::invalid_argument("gemma3 reference: tap past the last layer");
  if (std::uint64_t{position_} + n > c.max_position_embeddings)
    throw std::invalid_argument("gemma3 reference: past max_position_embeddings");

  // Scaled embeddings: weight row * float32(sqrt(hidden)) in float32
  // (modeling_gemma3.py:106-117, 494-497).
  std::vector<float> x(n * d);
  const auto embed_scale = static_cast<float>(c.EmbeddingScale());
  for (std::size_t r = 0; r < n; ++r) {
    const auto id = static_cast<std::uint64_t>(tokens[r]);
    if (tokens[r] < 0 || id >= c.vocab_size)
      throw std::invalid_argument("gemma3 reference: token id out of range");
    const float* row = weights_.embed.data() + id * d;
    for (std::size_t i = 0; i < d; ++i)
      x[r * d + i] = row[i] * embed_scale;
  }
  if (taps_out)
    for (const std::uint32_t tap : taps)
      (*taps_out)[tap].clear();

  std::vector<float> h(n * d), q(n * q_dim), k(n * kv_dim), v(n * kv_dim),
      attn(n * q_dim), o(n * d), gate(n * ffn), up(n * ffn), f(n * d);
  // Test-only binary16 emulation (SetBinary16Emulation): a projection's
  // input as the executor's prefill GEMM reads it.
  const bool narrow = emulation_.activations && n > kGemvRows;
  std::vector<float> narrowed;
  const auto input = [&](const std::vector<float>& x) -> const float* {
    if (!narrow)
      return x.data();
    narrowed.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      narrowed[i] = RoundBinary16(x[i]);
    return narrowed.data();
  };
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const Gemma3Weights::Layer& w = weights_.layers[l];
    const std::vector<float>& inv_freq =
        c.IsSliding(l) ? inv_freq_sliding_ : inv_freq_full_;
    // Attention block (modeling_gemma3.py:408-421).
    pool_.For(n, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r)
        RmsNorm(&x[r * d], w.input_norm.data(), d, eps, &h[r * d]);
    });
    MatMul(w.q, q_dim, d, input(h), n, q.data());
    MatMul(w.k, kv_dim, d, input(h), n, k.data());
    MatMul(w.v, kv_dim, d, input(h), n, v.data());
    // q/k norm, then RoPE; V is not normed (modeling_gemma3.py:356-360).
    pool_.For(n, 4, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r) {
        const auto pos = static_cast<std::uint32_t>(position_ + r);
        for (std::size_t hh = 0; hh < heads; ++hh) {
          float* head = &q[(r * heads + hh) * dim];
          RmsNorm(head, w.q_norm.data(), dim, eps, head);
          Rotate(head, static_cast<std::uint32_t>(dim), pos, inv_freq);
        }
        for (std::size_t hh = 0; hh < kv_heads; ++hh) {
          float* head = &k[(r * kv_heads + hh) * dim];
          RmsNorm(head, w.k_norm.data(), dim, eps, head);
          Rotate(head, static_cast<std::uint32_t>(dim), pos, inv_freq);
        }
      }
    });
    if (emulation_.kv) {
      for (float& value : k)
        value = RoundBinary16(value);
      for (float& value : v)
        value = RoundBinary16(value);
    }
    keys_[l].insert(keys_[l].end(), k.begin(), k.end());
    values_[l].insert(values_[l].end(), v.begin(), v.end());
    Attention(l, q.data(), n, attn.data());
    MatMul(w.o, d, q_dim, input(attn), n, o.data());
    pool_.For(n, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r) {
        RmsNorm(&o[r * d], w.post_attn_norm.data(), d, eps, &o[r * d]);
        for (std::size_t i = 0; i < d; ++i)
          x[r * d + i] += o[r * d + i];
        RmsNorm(&x[r * d], w.pre_ffn_norm.data(), d, eps, &h[r * d]);
      }
    });
    // MLP block: down(gelu_tanh(gate(h)) * up(h)) (modeling_gemma3.py:131-133,
    // 423-427).
    MatMul(w.gate, ffn, d, input(h), n, gate.data());
    MatMul(w.up, ffn, d, input(h), n, up.data());
    pool_.For(n * ffn, 4096, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        gate[i] = static_cast<float>(GeluTanh(gate[i]) * up[i]);
    });
    MatMul(w.down, d, ffn, input(gate), n, f.data());
    pool_.For(n, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r) {
        RmsNorm(&f[r * d], w.post_ffn_norm.data(), d, eps, &f[r * d]);
        for (std::size_t i = 0; i < d; ++i)
          x[r * d + i] += f[r * d + i];
      }
    });
    // The block output is model.layers.N.output (the resid_post hook);
    // steering adds to it before the next layer reads it.
    for (const Add& add : adds) {
      if (add.layer != l)
        continue;
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t i = 0; i < d; ++i)
          x[r * d + i] += add.vector[i];
    }
    if (taps_out && std::find(taps.begin(), taps.end(), l) != taps.end())
      (*taps_out)[l] = x;
  }

  if (logits_rows != Logits::kNone && logits) {
    const std::size_t first = logits_rows == Logits::kLast ? n - 1 : 0;
    const std::size_t rows = n - first;
    for (std::size_t r = first; r < n; ++r)
      RmsNorm(&x[r * d], weights_.final_norm.data(), d, eps, &h[r * d]);
    const std::size_t vocab = c.vocab_size;
    logits->assign(rows * vocab, 0.0F);
    // Tied head: logits = norm(x) . embed rows, no softcap
    // (modeling_gemma3.py:583, 643-647; final_logit_softcapping is null).
    MatMul(weights_.Head(), vocab, d, &h[first * d], rows, logits->data());
  }
  position_ += static_cast<std::uint32_t>(n);
}

}  // namespace gufo::models::gemmascope
