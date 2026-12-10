// SPDX-License-Identifier: MIT
// Version 0.0.x: no Gemma 3 forward pass is built yet. The CPU reference
// (scalar oracle, transferred from gemma4-gufo-extension's reference.cpp) and
// the HIP executor replace this file (docs/STATUS.md).
#include "src/engine.hpp"

namespace gufo::models::gemmascope {

std::unique_ptr<ResidualEngine> CreateEngine(const TextConfig& /*config*/,
                                             const std::filesystem::path& /*dir*/,
                                             std::string* why) {
  if (why)
    *why =
        "this build of gemmascope has no Gemma 3 forward pass yet; list and "
        "tokenize work, encode, reconstruct and generate need the next "
        "version";
  return nullptr;
}

}  // namespace gufo::models::gemmascope
