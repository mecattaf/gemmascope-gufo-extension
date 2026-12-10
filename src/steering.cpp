// SPDX-License-Identifier: MIT
// Steering plans as the engines apply them (src/engine.hpp).
#include <cmath>
#include <map>

#include "src/engine.hpp"

namespace gufo::models::gemmascope {
namespace {

bool AllZero(const std::vector<double>& v) {
  for (const double x : v)
    if (x != 0.0)
      return false;
  return true;
}

std::vector<float> Rounded(const std::vector<double>& v) {
  if (v.empty() || AllZero(v))
    return {};
  return {v.begin(), v.end()};
}

}  // namespace

std::string CheckSteerPlan(const SteerPlan& plan, std::uint32_t hidden,
                           std::uint32_t layers) {
  for (const SteerAdd& add : plan) {
    if (add.layer >= layers)
      return "steering layer " + std::to_string(add.layer) +
             " is outside the model's " + std::to_string(layers) + " layers";
    if (add.vector.size() != hidden)
      return "steering vector at layer " + std::to_string(add.layer) +
             " has " + std::to_string(add.vector.size()) +
             " values; the model is " + std::to_string(hidden) + " wide";
    for (const float v : add.vector)
      if (!std::isfinite(v))
        return "steering vector at layer " + std::to_string(add.layer) +
               " holds a value that is not finite";
  }
  // Generated rows take the sum of every add of a layer, rounded once; two
  // finite float32 vectors can sum past the float32 range.
  for (const LayerSteer& layer : SteerByLayer(plan))
    for (const auto* v : {&layer.prompt, &layer.generated})
      for (const float x : *v)
        if (!std::isfinite(x))
          return "the steering adds at layer " + std::to_string(layer.layer) +
                 " sum to a value outside the float32 range";
  return {};
}

std::vector<LayerSteer> SteerByLayer(const SteerPlan& plan) {
  struct Sums {
    std::vector<double> prompt;
    std::vector<double> generated;
  };
  std::map<std::uint32_t, Sums> sums;
  for (const SteerAdd& add : plan) {
    Sums& s = sums[add.layer];
    const auto accumulate = [&](std::vector<double>& into) {
      into.resize(add.vector.size(), 0.0);
      for (std::size_t i = 0; i < add.vector.size(); ++i)
        into[i] += static_cast<double>(add.vector[i]);
    };
    if (add.prompt)
      accumulate(s.prompt);
    accumulate(s.generated);
  }
  std::vector<LayerSteer> out;
  for (const auto& [layer, s] : sums) {
    LayerSteer steer;
    steer.layer = layer;
    steer.prompt = Rounded(s.prompt);
    steer.generated = Rounded(s.generated);
    if (!steer.prompt.empty() || !steer.generated.empty())
      out.push_back(std::move(steer));
  }
  return out;
}

std::optional<EngineKind> ParseEngineKind(std::string_view name) noexcept {
  if (name.empty() || name == "auto")
    return EngineKind::kAuto;
  if (name == "cpu")
    return EngineKind::kCpu;
  if (name == "hip")
    return EngineKind::kHip;
  return std::nullopt;
}

}  // namespace gufo::models::gemmascope
