// SPDX-License-Identifier: MIT
// The gemmascope-sae decision runner.
#ifndef GUFO_MODELS_GEMMASCOPE_RUNNER_HPP_
#define GUFO_MODELS_GEMMASCOPE_RUNNER_HPP_

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/sae_catalog.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::gemmascope {

struct RunnerParts {
  TextConfig config;
  std::unique_ptr<Tokenizer> tokenizer;
  SaeCatalog catalog;
  /// The forward pass (the HIP executor or the CPU reference). When null,
  /// encode, reconstruct and generate answer not_implemented after checking
  /// the request (engine_missing says why).
  std::unique_ptr<ResidualEngine> engine;
  std::string engine_missing;  ///< Why there is no engine.
  std::vector<TokenId> stop_tokens;
  std::size_t max_context{8192};
  unsigned threads{1};
};

/// A runner over parts built elsewhere (tests use a fake engine).
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> MakeRunner(
    RunnerParts parts);

/// The provider's factory (src/runner_factory.cpp, in the provider target):
/// reads config.json, tokenizer.json and generation_config.json from the
/// model directory, scans --sae-dir (the model directory when absent) and
/// picks the engine by --engine (auto when absent).
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error);

/// Test hook. The CPU reference engine is a test target and is never served:
/// CreateRunner refuses `--engine cpu` unless a test has called this first.
/// Nothing in the provider, the options or the CLI reaches it.
void AllowCpuEngineForTests() noexcept;

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_RUNNER_HPP_
