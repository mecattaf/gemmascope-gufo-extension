// SPDX-License-Identifier: MIT
// The HIP ResidualEngine: DeviceModel + Executor behind the engine seam
// (src/engine.hpp). Built only in the HIP target; src/engine_select.cpp
// reaches it when GEMMASCOPE_WITH_HIP is defined.
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_ENGINE_HIP_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_ENGINE_HIP_HPP_

#include <filesystem>
#include <memory>
#include <string>

#include "src/engine.hpp"
#include "src/tensor_source.hpp"

namespace gufo::models::gemmascope::rocm {

/// Whether a device this build's kernels run on (gfx1151) is visible; the
/// reason when not.
[[nodiscard]] bool HipDevicePresent(std::string* why);

/// Uploads `model_dir`'s text decoder and sizes one session by
/// options.max_context and options.prefill_rows. nullptr with the reason.
[[nodiscard]] std::unique_ptr<ResidualEngine> CreateHipEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    const EngineOptions& options, std::string* why);

/// The same over an open source backed by safetensors files (the engine
/// keeps it). Tests pass a source that substitutes a tensor.
[[nodiscard]] std::unique_ptr<ResidualEngine> CreateHipEngine(
    const TextConfig& config, std::unique_ptr<TensorSource> source,
    const EngineOptions& options, std::string* why);

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_ENGINE_HIP_HPP_
