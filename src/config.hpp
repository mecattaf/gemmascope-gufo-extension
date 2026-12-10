// SPDX-License-Identifier: MIT
// Gemma 3 text configuration, read from a Hugging Face config.json.
#ifndef GUFO_MODELS_GEMMASCOPE_CONFIG_HPP_
#define GUFO_MODELS_GEMMASCOPE_CONFIG_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::gemmascope {

enum class AttentionKind : std::uint8_t { kSliding, kFull };

/// Rotary embedding of one attention kind (transformers 5.17
/// Gemma3TextConfig.convert_rope_params_to_dict): full-attention layers use
/// rope_theta (default 1e6) and rope_scaling; sliding layers use
/// rope_local_base_freq (default 1e4) and no scaling.
struct Rope {
  double theta{0.0};
  std::string type{"default"};  ///< "default" or "linear"
  double factor{1.0};           ///< Linear scaling divides positions by it.
};

/// The text decoder of Gemma 3. Accepts `gemma3_text` (Gemma3ForCausalLM,
/// such as google/gemma-3-270m-it) and the text_config of `gemma3`
/// (Gemma3ForConditionalGeneration, such as google/gemma-3-27b-it). Keys
/// absent from the file take transformers 5.17's Gemma3TextConfig defaults.
struct TextConfig {
  std::string model_type;    ///< Top-level model_type: gemma3 or gemma3_text.
  std::string architecture;  ///< architectures[0]
  /// Gemma3ForConditionalGeneration keeps the text decoder under
  /// `language_model.` in its weights (assumed from the transformers class
  /// layout; checked against shard headers when the 27B is acquired).
  bool multimodal{false};

  std::uint32_t vocab_size{262208};
  std::uint32_t hidden_size{2304};
  std::uint32_t intermediate_size{9216};
  std::uint32_t num_layers{26};
  std::uint32_t num_heads{8};
  std::uint32_t num_kv_heads{4};
  std::uint32_t head_dim{256};
  std::uint32_t max_position_embeddings{131072};
  std::uint32_t sliding_window{4096};
  double rms_norm_eps{1e-6};
  double query_pre_attn_scalar{256.0};
  std::string hidden_activation{"gelu_pytorch_tanh"};
  bool tie_word_embeddings{true};
  bool attention_bias{false};
  /// Present in the file only for unusual checkpoints; Gemma 3 sets both
  /// to null and this runtime refuses anything else.
  std::optional<double> final_logit_softcapping;
  std::optional<double> attn_logit_softcapping;

  Rope rope_full;
  Rope rope_sliding;
  std::vector<AttentionKind> layer_types;

  std::int32_t bos_token_id{2};
  std::int32_t pad_token_id{0};
  std::vector<std::int32_t> eos_token_ids{1};
  std::string dtype;  ///< torch_dtype / dtype as written, such as bfloat16.

  /// sqrt(hidden_size): Gemma3TextScaledWordEmbedding multiplies the
  /// embedding rows by it (in the activation dtype).
  [[nodiscard]] double EmbeddingScale() const;
  /// query_pre_attn_scalar ** -0.5, the attention score scale.
  [[nodiscard]] double AttentionScale() const;
  [[nodiscard]] bool IsSliding(std::uint32_t layer) const {
    return layer_types.at(layer) == AttentionKind::kSliding;
  }
  [[nodiscard]] const Rope& RopeFor(std::uint32_t layer) const {
    return IsSliding(layer) ? rope_sliding : rope_full;
  }
  /// The weight-name prefix of the decoder: "model." or
  /// "language_model.model.".
  [[nodiscard]] std::string WeightPrefix() const;
  /// "gemma-scope-2-<size>-it" for the sizes Gemma Scope 2 covers (270m, 1b,
  /// 4b, 12b, 27b), from hidden size and depth; empty otherwise.
  [[nodiscard]] std::string ScopeModelId() const;
  /// "google/gemma-3-<size>-it" for the same sizes (the `model_name` a
  /// Gemma Scope 2 SAE of this base records); empty otherwise.
  [[nodiscard]] std::string BaseModelName() const;
};

/// Parses config.json text. Returns nullopt with a reason for files that are
/// not Gemma 3 or use features this runtime does not implement (logit
/// softcapping, bidirectional attention, an activation other than
/// gelu_pytorch_tanh, rope types other than default/linear).
[[nodiscard]] std::optional<TextConfig> ParseTextConfig(std::string_view json,
                                                        std::string* error);
[[nodiscard]] std::optional<TextConfig> LoadTextConfig(
    const std::filesystem::path& model_dir, std::string* error);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_CONFIG_HPP_
