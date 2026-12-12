// SPDX-License-Identifier: MIT
// Engine selection for the provider (--engine auto|hip; cpu is for tests).
// Compiled into the provider target; GEMMASCOPE_WITH_HIP is defined there when the HIP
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
  // The CPU reference is a test target: only an explicit kCpu (the tests'
  // provider option) reaches it. auto and hip both run the HIP executor, and
  // neither falls back to the CPU.
  if (options.kind == EngineKind::kCpu)
    return CreateCpuEngine(config, model_dir, options.threads, why);
#if defined(GEMMASCOPE_WITH_HIP)
  std::string device;
  if (!rocm::HipDevicePresent(&device)) {
    if (why)
      *why = "--engine " +
             std::string(options.kind == EngineKind::kHip ? "hip" : "auto") +
             ": " + device;
    return nullptr;
  }
  return rocm::CreateHipEngine(config, model_dir, options, why);
#else
  (void)config;
  (void)model_dir;
  if (why)
    *why = "--engine hip: this build has no HIP executor";
  return nullptr;
#endif
}

}  // namespace gufo::models::gemmascope
