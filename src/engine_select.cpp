// SPDX-License-Identifier: MIT
// Engine selection for the provider (--engine auto|cpu|hip). Compiled into
// the provider target; GEMMASCOPE_WITH_HIP is defined there when the HIP
// executor target exists in this build (extension.cmake).
#include "src/engine.hpp"

#if defined(GEMMASCOPE_WITH_HIP)
#include "src/hip/engine_hip.hpp"
#endif

namespace gufo::models::gemmascope {
#if defined(GEMMASCOPE_WITH_HIP)
namespace {

/// Whether --engine auto (the default) may pick the HIP executor. False
/// until the executor passes the GPU gates G0-G4 of docs/HARDWARE.md: its
/// kernels have never run, so they run only on request (--engine hip) and
/// auto stays on the CPU reference, which refuses bases above 2 B
/// parameters. Set to true once the gates pass, and change the --engine
/// help in extension.json with it (it describes this rule).
constexpr bool kAutoSelectsHip = false;

}  // namespace
#endif

bool HipEngineBuilt() noexcept {
#if defined(GEMMASCOPE_WITH_HIP)
  return true;
#else
  return false;
#endif
}

std::unique_ptr<ResidualEngine> CreateEngine(
    const TextConfig& config, const std::filesystem::path& model_dir,
    const EngineOptions& options, std::string* why) {
  if (options.kind == EngineKind::kCpu)
    return CreateCpuEngine(config, model_dir, options.threads, why);
#if defined(GEMMASCOPE_WITH_HIP)
  if (options.kind == EngineKind::kAuto && !kAutoSelectsHip) {
    // The HIP runtime is not queried at all.
    auto cpu = CreateCpuEngine(config, model_dir, options.threads, why);
    if (!cpu && why)
      *why += " [--engine auto does not pick the HIP executor until it passes "
              "the GPU gates of docs/HARDWARE.md; --engine hip runs it]";
    return cpu;
  }
  std::string device;
  const bool present = rocm::HipDevicePresent(&device);
  if (present)
    return rocm::CreateHipEngine(config, model_dir, options, why);
  if (options.kind == EngineKind::kHip) {
    if (why)
      *why = "--engine hip: " + device;
    return nullptr;
  }
  auto cpu = CreateCpuEngine(config, model_dir, options.threads, why);
  if (!cpu && why)
    *why += " [HIP executor built, but " + device + "]";
  return cpu;
#else
  if (options.kind == EngineKind::kHip) {
    if (why)
      *why = "--engine hip: this build has no HIP executor";
    return nullptr;
  }
#endif
  return CreateCpuEngine(config, model_dir, options.threads, why);
}

}  // namespace gufo::models::gemmascope
