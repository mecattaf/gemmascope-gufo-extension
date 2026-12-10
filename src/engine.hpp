// SPDX-License-Identifier: MIT
// The seam between the decision runner and a Gemma 3 forward pass.
#ifndef GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_
#define GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/config.hpp"
#include "src/device_plan.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::gemmascope {

/// A vector added to the residual stream after decoder layer `layer`
/// (to model.layers.N.output), on prompt tokens too when `prompt` is set.
/// The runner sums alpha * W_dec[feature] of the request's steering entries
/// per (layer, prompt) into one vector. An empty plan must take the
/// unsteered path, so alpha = 0 steering is the identity by construction.
struct SteerAdd {
  std::uint32_t layer{0};
  bool prompt{true};
  std::vector<float> vector;  ///< hidden_size values
};
using SteerPlan = std::vector<SteerAdd>;

/// Why `plan` cannot run on a model of `layers` layers and `hidden` width
/// (a layer out of range, a vector of another width, a value that is not
/// finite, or per-layer sums as SteerByLayer rounds them that are not
/// finite), or empty. The runner refuses such a plan as `bad_steer` before
/// either engine sees it; both engines check it again.
[[nodiscard]] std::string CheckSteerPlan(const SteerPlan& plan,
                                         std::uint32_t hidden,
                                         std::uint32_t layers);

/// The adds of one layer as both engines apply them: `prompt` to prompt
/// rows (the adds with prompt set), `generated` to generated rows (every
/// add), each summed in double and rounded once. A sum that is exactly zero
/// is left empty, so that layer takes the unsteered path.
struct LayerSteer {
  std::uint32_t layer{0};
  std::vector<float> prompt;
  std::vector<float> generated;
};

/// Per layer in increasing order; layers with neither vector are left out.
/// An empty result means the unsteered forward.
[[nodiscard]] std::vector<LayerSteer> SteerByLayer(const SteerPlan& plan);

/// A Gemma 3 forward pass with residual taps. Two implementations: the
/// scalar CPU reference (src/engine_cpu.cpp over src/reference.cpp, the
/// oracle, models up to 2 B parameters) and the HIP executor
/// (src/hip/engine_hip.cpp, binary16 weights on a gfx1151 GPU).
class ResidualEngine {
public:
  virtual ~ResidualEngine() = default;
  [[nodiscard]] virtual std::uint32_t hidden_size() const = 0;
  [[nodiscard]] virtual std::uint32_t num_layers() const = 0;
  /// Runs `tokens` from position 0 and copies, for each layer in `taps`,
  /// the decoder block's output (the resid_post hook, after any steering
  /// add at that layer) into (*out)[layer] as tokens x hidden_size floats.
  virtual void Prefill(std::span<const TokenId> tokens,
                       std::span<const std::uint32_t> taps,
                       const SteerPlan& steer,
                       std::map<std::uint32_t, std::vector<float>>* out) = 0;
  /// Greedy continuation of `prompt`: at most `max_tokens` new tokens,
  /// ending after the first token in `stop` (which is returned).
  [[nodiscard]] virtual std::vector<TokenId> GenerateGreedy(
      std::span<const TokenId> prompt, std::size_t max_tokens,
      std::span<const TokenId> stop, const SteerPlan& steer) = 0;
};

/// Which engine a runner uses (the provider option --engine).
enum class EngineKind : std::uint8_t {
  kAuto,  ///< the CPU reference until the HIP executor passes its GPU
          ///< gates (engine_select.cpp kAutoSelectsHip); then HIP when built
          ///< and a gfx1151 device is visible, else CPU
  kCpu,   ///< the scalar reference (models up to 2 B parameters)
  kHip,   ///< the HIP executor; an error when unavailable
};

[[nodiscard]] std::optional<EngineKind> ParseEngineKind(
    std::string_view name) noexcept;

struct EngineOptions {
  EngineKind kind{EngineKind::kAuto};
  /// CPU reference threads.
  unsigned threads{1};
  /// Positions one session holds (the HIP engine sizes its caches by it).
  std::uint32_t max_context{8192};
  /// Rows of one HIP prefill forward.
  std::uint32_t prefill_rows{kDefaultPrefillRows};
};

/// The scalar CPU reference for `model_dir`, or nullptr with the reason in
/// `why`. It refuses models above kCpuReferenceMaxParameters
/// (src/reference.hpp) before it reads any weight.
[[nodiscard]] std::unique_ptr<ResidualEngine> CreateCpuEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    unsigned threads, std::string* why);

/// Whether this build contains the HIP executor.
[[nodiscard]] bool HipEngineBuilt() noexcept;

/// The engine `options.kind` selects (see EngineKind), or nullptr with the
/// reason in `why`.
[[nodiscard]] std::unique_ptr<ResidualEngine> CreateEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    const EngineOptions& options, std::string* why);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_
