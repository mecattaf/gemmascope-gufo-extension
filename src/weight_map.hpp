// SPDX-License-Identifier: MIT
// The tensors of the Gemma 3 text decoder, named as Hugging Face stores
// them, and the executor slot each one fills. One map serves both engines:
// the CPU reference (src/reference.cpp) reads every entry as float32, the
// HIP executor (src/hip/device_model.cpp) uploads the matrices as binary16
// and the norms as float32 (1 + w). The layout of names follows
// docs/GEMMA3-SEMANTICS.md ("Weight names"); gemma4-gufo-extension's
// weights.hpp binds GGUF names to the same roles (LayerWeights).
#ifndef GUFO_MODELS_GEMMASCOPE_WEIGHT_MAP_HPP_
#define GUFO_MODELS_GEMMASCOPE_WEIGHT_MAP_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/config.hpp"
#include "src/tensor_source.hpp"

namespace gufo::models::gemmascope {

/// The executor slot a tensor fills. Model-level roles come first; the
/// per-layer roles are listed in the order of a decoder layer.
enum class WeightRole : std::uint8_t {
  kEmbed,      ///< embed_tokens [vocab][hidden] (also the head when tied)
  kLmHead,     ///< lm_head [vocab][hidden], only when untied
  kFinalNorm,  ///< norm [hidden]
  kInputNorm,  ///< input_layernorm [hidden]
  kQ,          ///< q_proj [heads * head_dim][hidden]
  kK,          ///< k_proj [kv_heads * head_dim][hidden]
  kV,          ///< v_proj [kv_heads * head_dim][hidden]
  kQNorm,      ///< q_norm [head_dim]
  kKNorm,      ///< k_norm [head_dim]
  kO,          ///< o_proj [hidden][heads * head_dim]
  kPostAttnNorm,  ///< post_attention_layernorm [hidden]
  kPreFfnNorm,    ///< pre_feedforward_layernorm [hidden]
  kGate,          ///< mlp.gate_proj [ffn][hidden]
  kUp,            ///< mlp.up_proj [ffn][hidden]
  kDown,          ///< mlp.down_proj [hidden][ffn]
  kPostFfnNorm,   ///< post_feedforward_layernorm [hidden]
};

/// Per-layer roles, kInputNorm .. kPostFfnNorm.
inline constexpr std::size_t kLayerRoles = 13;

[[nodiscard]] std::string_view RoleName(WeightRole role) noexcept;
/// RMSNorm weights (Gemma3RMSNorm multiplies by 1 + w).
[[nodiscard]] bool IsNormRole(WeightRole role) noexcept;

struct WeightEntry {
  std::string name;  ///< Hugging Face tensor name
  WeightRole role{WeightRole::kEmbed};
  std::int32_t layer{-1};  ///< -1 for model-level tensors
  std::vector<std::uint64_t> shape;
  /// As stored. ExpectedWeightMap assumes BF16 (every pinned checkpoint).
  StoredType type{StoredType::kBF16};
  std::string type_name{"BF16"};
  [[nodiscard]] bool norm() const noexcept { return IsNormRole(role); }
  [[nodiscard]] std::uint64_t Elements() const noexcept;
  /// Bytes in the checkpoint.
  [[nodiscard]] std::uint64_t StoredBytes() const noexcept;
  /// Bytes the HIP executor keeps for it: binary16 matrices, float32 norms.
  [[nodiscard]] std::uint64_t DeviceBytes() const noexcept;
};

struct WeightMap {
  /// Model-level entries (embed, lm_head when untied, final norm), then
  /// kLayerRoles entries per layer in role order.
  std::vector<WeightEntry> entries;
  bool tied{true};
  std::uint32_t num_layers{0};
  /// Names the source holds that the text decoder does not read (Gemma 3
  /// 27B's vision tower and projector), sorted; empty without a source.
  std::vector<std::string> unused;

  [[nodiscard]] const WeightEntry& At(WeightRole role,
                                      std::int32_t layer = -1) const;
  /// Sum of StoredBytes() / DeviceBytes() over the entries.
  [[nodiscard]] std::uint64_t StoredBytes() const noexcept;
  [[nodiscard]] std::uint64_t DeviceBytes() const noexcept;
};

/// The tensors `config` describes, from the config alone (BF16 assumed):
/// what the memory planner counts before any file exists.
[[nodiscard]] WeightMap ExpectedWeightMap(const TextConfig& config);

/// ExpectedWeightMap checked against a checkpoint's headers: every entry
/// present with its shape, stored as BF16, F16 or F32 (the types the
/// engines convert). Reads no tensor data. Returns nullopt with the first
/// problem in `error`.
[[nodiscard]] std::optional<WeightMap> ResolveWeightMap(
    const TextConfig& config, const TensorSource& source, std::string* error);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_WEIGHT_MAP_HPP_
