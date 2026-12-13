// SPDX-License-Identifier: MIT
// Scalar reference of the Gemma 3 text decoder, the CPU oracle of this
// extension. Transferred from franzmoca/gemma4-gufo-extension reference.hpp
// at a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt) and adapted to dense
// Gemma 3 with Hugging Face weights. Every semantic is taken from
// transformers 5.17.0 modeling_gemma3.py; docs/GEMMA3-SEMANTICS.md lists each
// with its source line.
#ifndef GUFO_MODELS_GEMMASCOPE_REFERENCE_HPP_
#define GUFO_MODELS_GEMMASCOPE_REFERENCE_HPP_

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/parallel.hpp"
#include "src/tensor_source.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::gemmascope {

/// Parameters of the text decoder the config describes: embedding, layers,
/// final norm, and the LM head when it is not tied. Computed from the
/// dimensions alone, so it can refuse a model before reading any weight.
[[nodiscard]] std::uint64_t TextParameterCount(const TextConfig& config);

/// RoPE inverse frequencies of one attention kind ([head_dim / 2] float32),
/// computed as transformers does: 1 / base^(2i / dim), divided by the linear
/// factor. The HIP executor uploads the same tables.
[[nodiscard]] std::vector<float> RopeInverseFrequencies(const Rope& rope,
                                                        std::uint32_t dim);

/// The CPU reference holds every weight as float32; it is meant for the test
/// tiers (270M, 1B). Larger models are refused before anything is read.
inline constexpr std::uint64_t kCpuReferenceMaxParameters = 2'000'000'000;

/// Why the CPU reference refuses this model (too many parameters), or empty.
[[nodiscard]] std::string CpuReferenceRefusal(const TextConfig& config);

/// The text decoder's weights in float32, row-major [out][in] as Hugging
/// Face stores nn.Linear. RMSNorm weights hold (1 + w): Gemma3RMSNorm
/// multiplies by 1 + weight (modeling_gemma3.py:149).
struct Gemma3Weights {
  struct Layer {
    std::vector<float> input_norm;     ///< [hidden]
    std::vector<float> q;              ///< [heads * head_dim][hidden]
    std::vector<float> k;              ///< [kv_heads * head_dim][hidden]
    std::vector<float> v;              ///< [kv_heads * head_dim][hidden]
    std::vector<float> q_norm;         ///< [head_dim]
    std::vector<float> k_norm;         ///< [head_dim]
    std::vector<float> o;              ///< [hidden][heads * head_dim]
    std::vector<float> post_attn_norm; ///< [hidden]
    std::vector<float> pre_ffn_norm;   ///< [hidden]
    std::vector<float> gate;           ///< [ffn][hidden]
    std::vector<float> up;             ///< [ffn][hidden]
    std::vector<float> down;           ///< [hidden][ffn]
    std::vector<float> post_ffn_norm;  ///< [hidden]
  };

  TextConfig config;
  std::vector<float> embed;       ///< [vocab][hidden], unscaled
  std::vector<float> lm_head;     ///< [vocab][hidden]; empty when tied
  std::vector<float> final_norm;  ///< [hidden]
  std::vector<Layer> layers;

  /// Reads the decoder's tensors (names under config.WeightPrefix()) and
  /// checks every shape against the config. Refuses configs above
  /// kCpuReferenceMaxParameters without reading.
  [[nodiscard]] static std::optional<Gemma3Weights> Load(
      const TextConfig& config, const TensorSource& source,
      std::string* error);

  [[nodiscard]] const std::vector<float>& Head() const {
    return lm_head.empty() ? embed : lm_head;
  }
};

/// Index of the largest value; ties go to the lowest index (torch.argmax).
[[nodiscard]] TokenId Argmax(std::span<const float> logits);

class Gemma3Reference {
public:
  /// `weights` must outlive the reference.
  Gemma3Reference(const Gemma3Weights& weights, unsigned threads);

  /// A vector added to the residual stream after decoder layer `layer`
  /// (to model.layers.N.output) on every row of one Forward call.
  struct Add {
    std::uint32_t layer{0};
    std::span<const float> vector;  ///< hidden_size values
  };

  enum class Logits : std::uint8_t { kNone, kLast, kAll };

  /// Appends `tokens` after the current position. For each layer in `taps`,
  /// (*taps_out)[layer] receives the rows of this call ([rows][hidden]) after
  /// the layer and any add at it. `logits` receives [vocab] (kLast) or
  /// [rows][vocab] (kAll) values. Processing a prefix in several calls gives
  /// bit-identical results: each row's reductions run in a fixed order.
  void Forward(std::span<const TokenId> tokens, std::span<const Add> adds,
               std::span<const std::uint32_t> taps,
               std::map<std::uint32_t, std::vector<float>>* taps_out,
               Logits logits_rows, std::vector<float>* logits);

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  void Reset();

  /// Test-only precision study (tests/precision_270m_test.cpp): round values
  /// to IEEE binary16 where the HIP executor stores them, so its error can
  /// be told apart from a defect. `activations`: the inputs of every
  /// decoder projection when a call has more than kGemvRows rows (the
  /// executor's prefill GEMM narrows them; its GEMV keeps FP32). `kv`: the
  /// keys (after norm and RoPE) and values the cache holds. Off by default;
  /// no shipped path turns it on.
  struct Binary16Emulation {
    bool activations{false};
    bool kv{false};
  };
  void SetBinary16Emulation(Binary16Emulation emulation) noexcept {
    emulation_ = emulation;
  }
  [[nodiscard]] const Gemma3Weights& weights() const noexcept {
    return weights_;
  }

private:
  /// out[r][o] = sum_c W[o][c] * x[r][c], accumulated in double.
  void MatMul(const std::vector<float>& w, std::size_t outputs,
              std::size_t inputs, const float* x, std::size_t rows,
              float* out);
  void Attention(std::uint32_t layer, const float* q, std::size_t rows,
                 float* out);

  const Gemma3Weights& weights_;
  WorkerPool pool_;
  std::uint32_t position_{0};
  /// RoPE inverse frequencies per attention kind, float32 as transformers
  /// computes them ([head_dim / 2]).
  std::vector<float> inv_freq_full_;
  std::vector<float> inv_freq_sliding_;
  /// Per layer, [position][kv_heads * head_dim].
  std::vector<std::vector<float>> keys_;
  std::vector<std::vector<float>> values_;
  Binary16Emulation emulation_{};
};

/// The nearest IEEE binary16 value (ties to even; past 65504 gives inf), as
/// float. The HIP executor's narrowing and caches round this way.
[[nodiscard]] float RoundBinary16(float value) noexcept;

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_REFERENCE_HPP_
