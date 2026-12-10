// SPDX-License-Identifier: MIT
#include "src/probe.hpp"

#include <filesystem>
#include <system_error>

#include "src/config.hpp"

namespace gufo::models::gemmascope {

bool Resolve(std::string_view model_root, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error)
      *error = why;
    return false;
  };
  try {
    const std::filesystem::path dir(model_root);
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec))
      return fail("not a Gemma 3 model directory: " + std::string(model_root));
    std::string reason;
    if (!LoadTextConfig(dir, &reason))
      return fail(std::string(model_root) + ": " + reason);
    if (!std::filesystem::is_regular_file(dir / "tokenizer.json", ec))
      return fail(std::string(model_root) + ": no tokenizer.json");
    if (!std::filesystem::is_regular_file(dir / "model.safetensors", ec) &&
        !std::filesystem::is_regular_file(dir / "model.safetensors.index.json",
                                          ec))
      return fail(std::string(model_root) +
                  ": no model.safetensors or model.safetensors.index.json");
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool Probe(std::string_view model_root) { return Resolve(model_root, nullptr); }

}  // namespace gufo::models::gemmascope
