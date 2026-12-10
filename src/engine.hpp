// SPDX-License-Identifier: MIT
// The seam between the decision runner and a Gemma 3 forward pass.
#ifndef GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_
#define GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/config.hpp"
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

/// A Gemma 3 forward pass with residual taps. This version builds the CPU
/// reference (src/engine_cpu.cpp over src/reference.cpp, scalar, the
/// oracle); the HIP executor is not written yet (docs/STATUS.md).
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

/// The engine built into this version for `model_dir` on `threads` CPU
/// threads, or nullptr with the reason in `why`. The CPU reference refuses
/// models above kCpuReferenceMaxParameters (src/reference.hpp) before it
/// reads any weight.
[[nodiscard]] std::unique_ptr<ResidualEngine> CreateEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    unsigned threads, std::string* why);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_ENGINE_HPP_
