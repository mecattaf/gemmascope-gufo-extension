// SPDX-License-Identifier: MIT
// Gemma 3 config.json reading: the 270M file (byte-identical to
// google/gemma-3-270m-it@ac82b4e8), the 1B and 27B files of the ungated
// unsloth mirrors, and synthetic variants. No model needed.
#include <cmath>

#include "src/config.hpp"
#include "src/probe.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;

namespace {

std::optional<TextConfig> Load(const char* name) {
  std::string error;
  auto c = ParseTextConfig(gemmascope_test::ReadText(
                               gemmascope_test::Fixtures() / "configs" / name),
                           &error);
  Expect(c.has_value(), std::string(name) + " parses (" + error + ")");
  return c;
}

std::vector<std::uint32_t> FullLayers(const TextConfig& c) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0; i < c.num_layers; ++i)
    if (!c.IsSliding(i))
      out.push_back(i);
  return out;
}

void Gemma270m() {
  const auto c = Load("gemma-3-270m-it.config.json");
  if (!c)
    return;
  Expect(c->model_type == "gemma3_text" && !c->multimodal &&
             c->architecture == "Gemma3ForCausalLM",
         "270m: text-only Gemma3ForCausalLM");
  Expect(c->hidden_size == 640 && c->num_layers == 18 && c->num_heads == 4 &&
             c->num_kv_heads == 1 && c->head_dim == 256 &&
             c->intermediate_size == 2048 && c->vocab_size == 262144,
         "270m: dimensions");
  Expect(c->sliding_window == 512 &&
             FullLayers(*c) == std::vector<std::uint32_t>{5, 11, 17},
         "270m: sliding window 512, global layers 5, 11, 17");
  Expect(c->rope_full.theta == 1e6 && c->rope_full.type == "default" &&
             c->rope_sliding.theta == 1e4 && c->rope_sliding.factor == 1.0,
         "270m: rope 1e6 global, 1e4 local, unscaled");
  Expect(c->AttentionScale() == 1.0 / 16.0 &&
             std::fabs(c->EmbeddingScale() - std::sqrt(640.0)) < 1e-12,
         "270m: attention scale 256^-0.5, embedding scale sqrt(640)");
  Expect(c->bos_token_id == 2 && c->pad_token_id == 0 &&
             c->eos_token_ids == std::vector<std::int32_t>{1},
         "270m: special token ids");
  Expect(c->WeightPrefix() == "model." &&
             c->ScopeModelId() == "gemma-scope-2-270m-it" &&
             c->BaseModelName() == "google/gemma-3-270m-it" &&
             c->tie_word_embeddings,
         "270m: weight prefix, model id, base name, tied embeddings");
}

void Gemma1b() {
  const auto c = Load("gemma-3-1b-it.unsloth-mirror.config.json");
  if (!c)
    return;
  Expect(c->hidden_size == 1152 && c->num_layers == 26 &&
             FullLayers(*c) == std::vector<std::uint32_t>{5, 11, 17, 23} &&
             c->ScopeModelId() == "gemma-scope-2-1b-it" &&
             c->eos_token_ids == std::vector<std::int32_t>{106},
         "1b: 26 layers, pattern 6 without layer_types, eos 106");
}

void Gemma27b() {
  const auto c = Load("gemma-3-27b-it.unsloth-mirror.config.json");
  if (!c)
    return;
  Expect(c->model_type == "gemma3" && c->multimodal &&
             c->WeightPrefix() == "language_model.model.",
         "27b: multimodal wrapper, text decoder under language_model");
  Expect(c->hidden_size == 5376 && c->num_layers == 62 && c->num_heads == 32 &&
             c->num_kv_heads == 16 && c->head_dim == 128 &&
             c->intermediate_size == 21504 && c->vocab_size == 262208,
         "27b: dimensions");
  Expect(FullLayers(*c) ==
             std::vector<std::uint32_t>{5, 11, 17, 23, 29, 35, 41, 47, 53, 59},
         "27b: ten global layers from sliding_window_pattern 6");
  Expect(c->sliding_window == 1024 && c->rope_full.type == "linear" &&
             c->rope_full.factor == 8.0 && c->rope_full.theta == 1e6 &&
             c->rope_sliding.type == "default" && c->rope_sliding.theta == 1e4,
         "27b: linear x8 scaling on global layers only");
  Expect(std::fabs(c->AttentionScale() - 1.0 / std::sqrt(168.0)) < 1e-15 &&
             c->ScopeModelId() == "gemma-scope-2-27b-it" &&
             c->BaseModelName() == "google/gemma-3-27b-it" &&
             c->eos_token_ids == std::vector<std::int32_t>{106},
         "27b: query_pre_attn_scalar 168, id, base name, top-level eos 106");
}

void Synthetic() {
  std::string error;
  const auto defaults = ParseTextConfig(R"({"model_type":"gemma3_text"})", &error);
  Expect(defaults && defaults->hidden_size == 2304 &&
             defaults->num_layers == 26 && defaults->sliding_window == 4096 &&
             FullLayers(*defaults).size() == 4,
         "defaults: transformers 5.17 Gemma3TextConfig values");
  const auto params = ParseTextConfig(
      R"({"model_type":"gemma3_text","num_hidden_layers":2,"layer_types":["sliding_attention","full_attention"],
          "rope_parameters":{"full_attention":{"rope_type":"linear","factor":4.0,"rope_theta":500000.0},
                             "sliding_attention":{"rope_type":"default","rope_theta":20000.0}}})",
      &error);
  Expect(params && params->rope_full.factor == 4.0 &&
             params->rope_full.theta == 5e5 &&
             params->rope_sliding.theta == 2e4 && params->IsSliding(0) &&
             !params->IsSliding(1),
         "rope_parameters (transformers 5 format)");
  const auto refused = [&](const char* json, const char* word,
                           const char* what) {
    error.clear();
    const bool ok = !ParseTextConfig(json, &error) &&
                    error.find(word) != std::string::npos;
    Expect(ok, std::string("refused: ") + what + " (" + error + ")");
  };
  refused(R"({"model_type":"gemma4"})", "gemma4", "another model type");
  refused(R"({"model_type":"gemma3_text","final_logit_softcapping":30.0})",
          "softcapping", "logit softcapping");
  refused(R"({"model_type":"gemma3_text","hidden_activation":"gelu"})",
          "gelu", "another activation");
  refused(R"({"model_type":"gemma3_text","num_hidden_layers":2,"layer_types":["sliding_attention"]})",
          "layer_types", "layer_types of the wrong length");
  refused(R"({"model_type":"gemma3_text","rope_scaling":{"rope_type":"yarn","factor":2}})",
          "yarn", "an unimplemented rope type");
  refused(R"({"model_type":"gemma3_text","use_bidirectional_attention":true})",
          "bidirectional", "bidirectional attention");
  refused(R"({"model_type":"gemma3"})", "text_config", "gemma3 without text_config");
  refused("[1]", "object", "a non-object");

  // The probe needs a directory with config.json, tokenizer.json and weights.
  Expect(!Probe((gemmascope_test::Fixtures() / "configs").string()),
         "probe: a folder without tokenizer.json and weights is refused");
  std::string why;
  Expect(!Resolve("/nonexistent/gemma", &why) &&
             why.find("not a Gemma 3") != std::string::npos,
         "resolve: names the reason");
}

}  // namespace

int main() {
  Gemma270m();
  Gemma1b();
  Gemma27b();
  Synthetic();
  return gemmascope_test::Finish();
}
