// SPDX-License-Identifier: MIT
// The HIP ResidualEngine (engine_hip.hpp). Its row semantics are the CPU
// engine's (src/engine_cpu.cpp): prompt rows take the prompt adds,
// generated rows every add, the tap is the block output after the add, and
// greedy decoding takes the lowest index among equal logits.
#include "src/hip/engine_hip.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "src/hip/device_model.hpp"
#include "src/hip/executor.hpp"
#include "src/reference.hpp"
#include "src/tensor_source.hpp"

namespace gufo::models::gemmascope::rocm {
namespace {

class HipEngine final : public ResidualEngine {
public:
  HipEngine(std::unique_ptr<TensorSource> source,
            std::unique_ptr<DeviceModel> model,
            std::unique_ptr<Executor> executor)
      : source_(std::move(source)),
        model_(std::move(model)),
        executor_(std::move(executor)) {}

  std::uint32_t hidden_size() const override {
    return model_->config().hidden_size;
  }
  std::uint32_t num_layers() const override {
    return model_->config().num_layers;
  }

  void Prefill(std::span<const TokenId> tokens,
               std::span<const std::uint32_t> taps, const SteerPlan& steer,
               std::map<std::uint32_t, std::vector<float>>* out) override {
    Steer(steer);
    for (const std::uint32_t layer : taps)
      if (layer >= num_layers())
        throw std::invalid_argument("tap layer " + std::to_string(layer) +
                                    " is outside the model");
    RunPrompt(tokens, taps, out, nullptr);
  }

  std::vector<TokenId> GenerateGreedy(std::span<const TokenId> prompt,
                                      std::size_t max_tokens,
                                      std::span<const TokenId> stop,
                                      const SteerPlan& steer) override {
    std::vector<TokenId> out;
    if (prompt.empty() || max_tokens == 0)
      return out;
    Steer(steer);
    std::vector<float> logits;
    RunPrompt(prompt, {}, nullptr, &logits);
    const std::uint32_t limit =
        std::min<std::uint32_t>(executor_->max_context(),
                                model_->config().max_position_embeddings);
    for (;;) {
      const TokenId next = Argmax(logits);
      out.push_back(next);
      if (std::find(stop.begin(), stop.end(), next) != stop.end() ||
          out.size() >= max_tokens || executor_->position() >= limit)
        break;
      const std::int32_t one[] = {next};
      executor_->Forward(one, /*generated=*/true, {}, &logits);
    }
    return out;
  }

private:
  void Steer(const SteerPlan& steer) {
    const std::string why = CheckSteerPlan(steer, hidden_size(), num_layers());
    if (!why.empty())
      throw std::invalid_argument(why);
    // Uploaded once per request; an all-zero sum leaves its layer unsteered.
    executor_->SetSteering(SteerByLayer(steer));
  }

  /// Runs the prompt from position 0 in chunks. A chunk whose binary16
  /// prefill activations overflow makes the whole prompt run again in
  /// chunks of kGemvRows rows, whose projections keep FP32 activations.
  void RunPrompt(std::span<const TokenId> tokens,
                 std::span<const std::uint32_t> taps,
                 std::map<std::uint32_t, std::vector<float>>* out,
                 std::vector<float>* logits) {
    if (tokens.size() > executor_->max_context())
      throw std::invalid_argument(
          "the prompt has " + std::to_string(tokens.size()) +
          " tokens; this engine holds " +
          std::to_string(executor_->max_context()));
    try {
      RunChunks(tokens, taps, out, logits, executor_->max_rows());
    } catch (const ActivationOverflow& overflow) {
      // One line per rerun on stderr: the rerun is correct but slower, and
      // the speed figures of docs/STATUS.md depend on whether it ran.
      std::fprintf(stderr,
                   "gemmascope: %s; the %zu-token prompt runs again in "
                   "%u-row chunks with FP32 activations\n",
                   overflow.what(), tokens.size(), kGemvRows);
      RunChunks(tokens, taps, out, logits, kGemvRows);
    }
  }

  void RunChunks(std::span<const TokenId> tokens,
                 std::span<const std::uint32_t> taps,
                 std::map<std::uint32_t, std::vector<float>>* out,
                 std::vector<float>* logits, std::uint32_t chunk) {
    const std::size_t d = hidden_size();
    if (out != nullptr)
      for (const std::uint32_t layer : taps)
        (*out)[layer].assign(tokens.size() * d, 0.0F);
    executor_->Reset();
    std::vector<TapCopy> copies;
    for (std::size_t at = 0; at < tokens.size(); at += chunk) {
      const std::size_t n = std::min<std::size_t>(chunk, tokens.size() - at);
      copies.clear();
      if (out != nullptr)
        for (const std::uint32_t layer : taps)
          copies.push_back({layer, (*out)[layer].data() + at * d});
      const bool last = at + n == tokens.size();
      executor_->Forward(tokens.subspan(at, n), /*generated=*/false, copies,
                         last ? logits : nullptr);
    }
  }

  std::unique_ptr<TensorSource> source_;
  std::unique_ptr<DeviceModel> model_;
  std::unique_ptr<Executor> executor_;
};

}  // namespace

bool HipDevicePresent(std::string* why) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    (void)hipGetLastError();
    if (why)
      *why = "no HIP device is visible";
    return false;
  }
  hipDeviceProp_t props{};
  if (hipGetDeviceProperties(&props, 0) != hipSuccess) {
    if (why)
      *why = "cannot read the HIP device properties";
    return false;
  }
  if (std::strncmp(props.gcnArchName, "gfx1151", 7) != 0) {
    if (why)
      *why = std::string("HIP device 0 is ") + props.gcnArchName +
             "; this build's kernels target gfx1151";
    return false;
  }
  return true;
}

std::unique_ptr<ResidualEngine> CreateHipEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    const EngineOptions& options, std::string* why) {
  std::string error;
  auto source = OpenSafetensorsFolder(model_dir, &error);
  if (!source) {
    if (why)
      *why = error;
    return nullptr;
  }
  return CreateHipEngine(config, std::move(source), options, why);
}

std::unique_ptr<ResidualEngine> CreateHipEngine(
    const TextConfig& config, std::unique_ptr<TensorSource> source,
    const EngineOptions& options, std::string* why) {
  std::string error;
  if (!source) {
    if (why)
      *why = "no tensor source";
    return nullptr;
  }
  auto model = DeviceModel::Upload(config, *source, &error);
  if (!model) {
    if (why)
      *why = "HIP weight upload: " + error;
    return nullptr;
  }
  const std::uint32_t context =
      std::min<std::uint32_t>(options.max_context, config.max_position_embeddings);
  auto executor = Executor::Create(*model, context,
                                   std::max<std::uint32_t>(1, options.prefill_rows),
                                   &error);
  if (!executor) {
    if (why)
      *why = "HIP executor: " + error;
    return nullptr;
  }
  return std::make_unique<HipEngine>(std::move(source), std::move(model),
                                     std::move(executor));
}

}  // namespace gufo::models::gemmascope::rocm
