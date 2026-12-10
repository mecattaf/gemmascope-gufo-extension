// SPDX-License-Identifier: MIT
// Engine selection for the provider (--engine auto|cpu|hip). Compiled into
// the provider target; GEMMASCOPE_WITH_HIP is defined there when the HIP
// executor target exists in this build (extension.cmake).
#include "src/engine.hpp"

#if defined(GEMMASCOPE_WITH_HIP)
#include "src/hip/engine_hip.hpp"
#endif

namespace gufo::models::gemmascope {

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
