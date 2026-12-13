// SPDX-License-Identifier: MIT
#ifndef GUFO_MODELS_GEMMASCOPE_PROBE_HPP_
#define GUFO_MODELS_GEMMASCOPE_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::gemmascope {

/// A Hugging Face Gemma 3 directory: config.json of model_type gemma3 or
/// gemma3_text that this runtime implements, tokenizer.json, and
/// model.safetensors or model.safetensors.index.json. Reads config.json only.
[[nodiscard]] bool Probe(std::string_view model_root);
[[nodiscard]] bool Resolve(std::string_view model_root, std::string* error);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_PROBE_HPP_
