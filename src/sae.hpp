// SPDX-License-Identifier: MIT
// Gemma Scope 2 sparse autoencoders and transcoders (JumpReLU), on the host.
#ifndef GUFO_MODELS_GEMMASCOPE_SAE_HPP_
#define GUFO_MODELS_GEMMASCOPE_SAE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::gemmascope {

/// Where an SAE reads the model, as the Gemma Scope 2 folders name it.
/// Hook names are Hugging Face module paths of Gemma 3 (config.json
/// "hf_hook_point_in"/"hf_hook_point_out"):
///   resid_post  model.layers.N.output (the decoder block's output)
///   attn_out    model.layers.N.self_attn.o_proj.input
///   mlp_out     model.layers.N.post_feedforward_layernorm.output
///   transcoder  in: model.layers.N.pre_feedforward_layernorm.output,
///               out: model.layers.N.post_feedforward_layernorm.output
enum class Site : std::uint8_t { kResidPost, kAttnOut, kMlpOut, kTranscoder };

[[nodiscard]] std::string_view SiteName(Site site) noexcept;
[[nodiscard]] std::optional<Site> ParseSite(std::string_view name) noexcept;

/// "16k" for 16384, "65k" for 65536, "262k" for 262144, "1m" for 1048576:
/// the spelling of the release's folder names. Empty for other widths.
[[nodiscard]] std::string WidthLabel(std::uint32_t width);
[[nodiscard]] std::optional<std::uint32_t> ParseWidthLabel(
    std::string_view label) noexcept;
/// "small", "medium" or "big".
[[nodiscard]] bool IsL0Label(std::string_view label) noexcept;

/// One SAE of the release, named as its folder is:
/// `<site>/layer_<L>_width_<W>_l0_<size>[_affine]`.
struct SaeName {
  Site site{Site::kResidPost};
  std::uint32_t layer{0};
  std::uint32_t width{0};
  std::string l0;  ///< small, medium or big
  bool affine{false};

  /// The folder, relative to the release root.
  [[nodiscard]] std::string Folder() const;
  friend bool operator==(const SaeName&, const SaeName&) = default;
};

/// Parses a relative folder such as "resid_post/layer_12_width_16k_l0_small".
/// Rejects the `_all` sets' spelling only through their site directory
/// (`resid_post_all/...`), which is not a Site.
[[nodiscard]] std::optional<SaeName> ParseSaeFolder(std::string_view folder);

/// The folder's config.json.
struct SaeConfig {
  std::string hook_in;
  std::string hook_out;
  std::uint32_t width{0};
  std::string model_name;
  std::string architecture;  ///< "jump_relu"
  double l0{0.0};            ///< Measured mean L0 the release reports.
  bool affine{false};
  std::string type;  ///< "sae" or "transcoder"
};

[[nodiscard]] std::optional<SaeConfig> ParseSaeConfig(std::string_view json,
                                                      std::string* error);

/// One active latent: its index and value.
struct Feature {
  std::uint32_t id{0};
  float act{0.0F};
  friend bool operator==(const Feature&, const Feature&) = default;
};

/// The latents of one token that are not zero, in increasing id order.
using SparseCode = std::vector<Feature>;

/// A JumpReLU SAE or transcoder held in float32, as the release stores it:
///   z      = x W_enc + b_enc                       (W_enc is [d_in][d_sae])
///   f      = ReLU(z) * (z > threshold)             (SAELens JumpReLU)
///   x_hat  = f W_dec + b_dec [+ x W_skip]          (W_dec is [d_sae][d_out];
///                                                   W_skip, the file's
///                                                   affine_skip_connection,
///                                                   is [d_in][d_out])
/// Inputs are raw model activations: the release folds the training-time
/// normalisation into the parameters (Gemma Scope 2 paper, section 3.1).
/// Products accumulate in double and round once to float.
class Sae {
public:
  struct Tensors {
    std::uint32_t d_in{0};
    std::uint32_t d_sae{0};
    std::uint32_t d_out{0};
    std::vector<float> w_enc;      ///< d_in * d_sae
    std::vector<float> b_enc;      ///< d_sae
    std::vector<float> threshold;  ///< d_sae
    std::vector<float> w_dec;      ///< d_sae * d_out
    std::vector<float> b_dec;      ///< d_out
    std::vector<float> w_skip;     ///< d_in * d_out, or empty
  };

  /// Reads `<folder>/config.json` and `<folder>/params.safetensors` (F32
  /// tensors w_enc, w_dec, b_enc, b_dec, threshold and, for affine
  /// transcoders, affine_skip_connection). Checks every shape.
  [[nodiscard]] static std::unique_ptr<Sae> Load(
      const std::filesystem::path& folder, std::string* error);
  /// Builds one from tensors already in memory (tests, synthetic data).
  [[nodiscard]] static std::unique_ptr<Sae> FromTensors(
      Tensors tensors, SaeConfig config, std::string* error);

  [[nodiscard]] std::uint32_t d_in() const noexcept { return t_.d_in; }
  [[nodiscard]] std::uint32_t d_sae() const noexcept { return t_.d_sae; }
  [[nodiscard]] std::uint32_t d_out() const noexcept { return t_.d_out; }
  [[nodiscard]] bool has_skip() const noexcept { return !t_.w_skip.empty(); }
  [[nodiscard]] const SaeConfig& config() const noexcept { return config_; }
  /// Bytes of parameters held.
  [[nodiscard]] std::size_t Bytes() const noexcept;

  /// Pre-activations z of one token (d_in values) into `z` (d_sae values).
  void PreActivations(std::span<const float> x, std::span<double> z) const;
  /// The latents of one token that are not zero.
  [[nodiscard]] SparseCode Encode(std::span<const float> x) const;
  /// Encodes `tokens` rows of d_in values each on up to `threads` threads.
  [[nodiscard]] std::vector<SparseCode> EncodeRows(std::span<const float> x,
                                                   std::size_t tokens,
                                                   unsigned threads = 1) const;
  /// x_hat of one token (d_out values). `x` is the encoder input, read only
  /// by transcoders with a skip connection; it may be empty otherwise.
  void Decode(const SparseCode& code, std::span<const float> x,
              std::span<float> out) const;
  /// Row `feature` of W_dec (d_out values): the steering direction.
  [[nodiscard]] std::span<const float> DecoderRow(std::uint32_t feature) const;
  /// Threshold of one latent.
  [[nodiscard]] float Threshold(std::uint32_t feature) const {
    return t_.threshold.at(feature);
  }

private:
  Sae() = default;
  Tensors t_;
  SaeConfig config_;
};

/// The `k` largest activations of a code, largest first; ties go to the
/// lower id. k = 0 returns every active latent in that order.
[[nodiscard]] std::vector<Feature> TopK(const SparseCode& code,
                                        std::size_t k);

/// Reconstruction statistics over a set of tokens.
struct Reconstruction {
  /// Per token: number of active latents, ||x||, ||x - x_hat||.
  std::vector<std::uint32_t> l0;
  std::vector<double> norm;
  std::vector<double> error_norm;
  /// Over the tokens counted (mask true): mean L0 and the fraction of
  /// variance unexplained, sum ||x - x_hat||^2 / sum ||x - mean(x)||^2 with
  /// mean(x) over the same tokens (Gemma Scope 2 paper 4.1: loss normalised
  /// by always predicting the mean). NaN when fewer than two tokens count.
  double l0_mean{0.0};
  double fvu{0.0};
  std::size_t counted{0};
};

/// `x` holds `tokens` rows of d_in values (the encoder input) and `target`
/// rows of d_out values (what the SAE reconstructs: x itself for an SAE, the
/// MLP output for a transcoder). `counted` selects the tokens that enter
/// the aggregates (special tokens are left out by the caller).
[[nodiscard]] Reconstruction Reconstruct(const Sae& sae,
                                         std::span<const float> x,
                                         std::span<const float> target,
                                         std::size_t tokens,
                                         const std::vector<SparseCode>& codes,
                                         const std::vector<bool>& counted);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_SAE_HPP_
