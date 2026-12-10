// SPDX-License-Identifier: MIT
// The CPU ResidualEngine: the scalar Gemma 3 reference (src/reference.cpp)
// over the checkpoint's safetensors. It is the oracle for the test tiers
// and for the HIP executor; the 27B runs on the HIP executor and is refused
// here before any weight is read.
#include <algorithm>
#include <stdexcept>
#include <utility>

#include "src/engine.hpp"
#include "src/reference.hpp"
#include "src/tensor_source.hpp"

namespace gufo::models::gemmascope {
namespace {

class CpuReferenceEngine final : public ResidualEngine {
public:
  CpuReferenceEngine(Gemma3Weights weights, unsigned threads)
      : weights_(std::move(weights)), reference_(weights_, threads) {}

  std::uint32_t hidden_size() const override {
    return weights_.config.hidden_size;
  }
  std::uint32_t num_layers() const override {
    return weights_.config.num_layers;
  }

  void Prefill(std::span<const TokenId> tokens,
               std::span<const std::uint32_t> taps, const SteerPlan& steer,
               std::map<std::uint32_t, std::vector<float>>* out) override {
    Check(steer);
    reference_.Reset();
    const auto adds = Adds(steer, /*prompt_rows=*/true);
    reference_.Forward(tokens, adds, taps, out,
                       Gemma3Reference::Logits::kNone, nullptr);
  }

  std::vector<TokenId> GenerateGreedy(std::span<const TokenId> prompt,
                                      std::size_t max_tokens,
                                      std::span<const TokenId> stop,
                                      const SteerPlan& steer) override {
    std::vector<TokenId> out;
    if (prompt.empty() || max_tokens == 0)
      return out;
    Check(steer);
    reference_.Reset();
    // apply_to "all" steers prompt rows and generated rows; "generated"
    // only the rows whose input is a generated token.
    const auto prompt_adds = Adds(steer, true);
    const auto all_adds = Adds(steer, false);
    std::vector<float> logits;
    reference_.Forward(prompt, prompt_adds, {}, nullptr,
                       Gemma3Reference::Logits::kLast, &logits);
    for (;;) {
      const TokenId next = Argmax(logits);
      out.push_back(next);
      if (std::find(stop.begin(), stop.end(), next) != stop.end() ||
          out.size() >= max_tokens ||
          reference_.Position() >= weights_.config.max_position_embeddings)
        break;
      const TokenId one[] = {next};
      reference_.Forward(one, all_adds, {}, nullptr,
                         Gemma3Reference::Logits::kLast, &logits);
    }
    return out;
  }

private:
  /// The HIP engine's check (engine_hip.cpp Steer), so both engines refuse
  /// the same plans.
  void Check(const SteerPlan& steer) const {
    const std::string why = CheckSteerPlan(steer, hidden_size(), num_layers());
    if (!why.empty())
      throw std::invalid_argument(why);
  }

  static std::vector<Gemma3Reference::Add> Adds(const SteerPlan& steer,
                                                bool prompt_rows) {
    std::vector<Gemma3Reference::Add> adds;
    for (const SteerAdd& add : steer)
      if (!prompt_rows || add.prompt)
        adds.push_back({add.layer, add.vector});
    return adds;
  }

  Gemma3Weights weights_;
  Gemma3Reference reference_;
};

}  // namespace

std::unique_ptr<ResidualEngine> CreateCpuEngine(const TextConfig& config,
                                                const std::filesystem::path& dir,
                                                unsigned threads,
                                                std::string* why) {
  // Refuse by size first, from the config alone.
  if (std::string refusal = CpuReferenceRefusal(config); !refusal.empty()) {
    if (why)
      *why = std::move(refusal);
    return nullptr;
  }
  std::string error;
  auto source = OpenSafetensorsFolder(dir, &error);
  if (!source) {
    if (why)
      *why = error;
    return nullptr;
  }
  auto weights = Gemma3Weights::Load(config, *source, &error);
  if (!weights) {
    if (why)
      *why = error;
    return nullptr;
  }
  return std::make_unique<CpuReferenceEngine>(std::move(*weights), threads);
}

}  // namespace gufo::models::gemmascope
