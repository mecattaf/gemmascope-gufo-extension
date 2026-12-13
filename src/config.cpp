// SPDX-License-Identifier: MIT
#include "src/config.hpp"

#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <limits>
#include <sstream>

namespace gufo::models::gemmascope {
namespace {

using json::Value;

struct Fail {
  std::string why;
};

std::uint32_t Uint(const Value& object, const char* key,
                   std::uint32_t fallback) {
  const Value* v = object.find(key);
  if (!v || v->is_null())
    return fallback;
  const std::size_t n = v->as_size(std::numeric_limits<std::size_t>::max());
  if (n == std::numeric_limits<std::size_t>::max() ||
      n > std::numeric_limits<std::uint32_t>::max())
    throw Fail{std::string(key) + " must be a non-negative integer"};
  return static_cast<std::uint32_t>(n);
}

double Number(const Value& object, const char* key, double fallback) {
  const Value* v = object.find(key);
  if (!v || v->is_null())
    return fallback;
  if (!v->is_number() || !std::isfinite(v->as_double()))
    throw Fail{std::string(key) + " must be a number"};
  return v->as_double();
}

std::optional<double> OptionalNumber(const Value& object, const char* key) {
  const Value* v = object.find(key);
  if (!v || v->is_null())
    return std::nullopt;
  if (!v->is_number())
    throw Fail{std::string(key) + " must be a number or null"};
  return v->as_double();
}

std::string String(const Value& object, const char* key,
                   const std::string& fallback) {
  const Value* v = object.find(key);
  if (!v || v->is_null())
    return fallback;
  if (!v->is_string())
    throw Fail{std::string(key) + " must be a string"};
  return v->str();
}

bool Bool(const Value& object, const char* key, bool fallback) {
  const Value* v = object.find(key);
  if (!v || v->is_null())
    return fallback;
  if (!v->is_bool())
    throw Fail{std::string(key) + " must be a boolean"};
  return v->as_bool();
}

// A rope_scaling / rope_parameters entry: rope_type (or the older "type")
// and, for linear, factor.
void ReadRope(const Value& entry, Rope* rope) {
  if (!entry.is_object())
    throw Fail{"rope parameters must be an object"};
  std::string type = String(entry, "rope_type", "");
  if (type.empty())
    type = String(entry, "type", "default");
  if (type != "default" && type != "linear")
    throw Fail{"rope type '" + type + "' is not implemented"};
  rope->type = type;
  rope->factor = type == "linear" ? Number(entry, "factor", 1.0) : 1.0;
  if (!(rope->factor > 0.0))
    throw Fail{"rope factor must be positive"};
  rope->theta = Number(entry, "rope_theta", rope->theta);
}

TextConfig Parse(const Value& root) {
  if (!root.is_object())
    throw Fail{"config.json is not an object"};
  TextConfig c;
  c.model_type = String(root, "model_type", "");
  if (const Value* archs = root.find("architectures");
      archs && archs->is_array() && !archs->empty() &&
      archs->items()[0].is_string())
    c.architecture = archs->items()[0].str();
  const Value* text = &root;
  if (c.model_type == "gemma3") {
    text = root.find("text_config");
    if (!text || !text->is_object())
      throw Fail{"a gemma3 config.json needs text_config"};
    const std::string inner = String(*text, "model_type", "gemma3_text");
    if (inner != "gemma3_text")
      throw Fail{"text_config.model_type is '" + inner + "', not gemma3_text"};
    c.multimodal = true;
  } else if (c.model_type != "gemma3_text") {
    throw Fail{"model_type is '" + c.model_type +
               "', not gemma3 or gemma3_text"};
  }
  const Value& t = *text;
  c.vocab_size = Uint(t, "vocab_size", c.vocab_size);
  c.hidden_size = Uint(t, "hidden_size", c.hidden_size);
  c.intermediate_size = Uint(t, "intermediate_size", c.intermediate_size);
  c.num_layers = Uint(t, "num_hidden_layers", c.num_layers);
  c.num_heads = Uint(t, "num_attention_heads", c.num_heads);
  c.num_kv_heads = Uint(t, "num_key_value_heads", c.num_kv_heads);
  c.head_dim = Uint(t, "head_dim", c.head_dim);
  c.max_position_embeddings =
      Uint(t, "max_position_embeddings", c.max_position_embeddings);
  c.sliding_window = Uint(t, "sliding_window", c.sliding_window);
  c.rms_norm_eps = Number(t, "rms_norm_eps", c.rms_norm_eps);
  c.query_pre_attn_scalar =
      Number(t, "query_pre_attn_scalar", c.query_pre_attn_scalar);
  c.hidden_activation = String(t, "hidden_activation", c.hidden_activation);
  c.tie_word_embeddings = Bool(t, "tie_word_embeddings",
                               Bool(root, "tie_word_embeddings", true));
  c.attention_bias = Bool(t, "attention_bias", false);
  c.final_logit_softcapping = OptionalNumber(t, "final_logit_softcapping");
  c.attn_logit_softcapping = OptionalNumber(t, "attn_logit_softcapping");
  c.dtype = String(t, "torch_dtype", String(t, "dtype", ""));
  if (c.dtype.empty())
    c.dtype = String(root, "torch_dtype", String(root, "dtype", ""));

  if (c.hidden_size == 0 || c.num_layers == 0 || c.num_heads == 0 ||
      c.num_kv_heads == 0 || c.head_dim == 0 || c.intermediate_size == 0 ||
      c.vocab_size == 0)
    throw Fail{"every dimension must be positive"};
  if (c.num_heads % c.num_kv_heads != 0)
    throw Fail{"num_attention_heads must be a multiple of num_key_value_heads"};
  if (c.hidden_activation != "gelu_pytorch_tanh")
    throw Fail{"hidden_activation '" + c.hidden_activation +
               "' is not implemented (only gelu_pytorch_tanh)"};
  if (c.final_logit_softcapping || c.attn_logit_softcapping)
    throw Fail{"logit softcapping is not implemented (Gemma 3 sets none)"};
  if (Bool(t, "use_bidirectional_attention", false))
    throw Fail{"bidirectional attention is not implemented"};
  if (c.attention_bias)
    throw Fail{"attention_bias is not implemented"};
  if (!(c.query_pre_attn_scalar > 0.0) || !(c.rms_norm_eps > 0.0))
    throw Fail{"query_pre_attn_scalar and rms_norm_eps must be positive"};

  // Rotary embeddings: rope_parameters (transformers 5 format) or
  // rope_theta / rope_local_base_freq / rope_scaling (the files on the Hub).
  c.rope_full.theta = 1'000'000.0;
  c.rope_sliding.theta = 10'000.0;
  if (const Value* params = t.find("rope_parameters");
      params && !params->is_null()) {
    if (const Value* full = params->find("full_attention"))
      ReadRope(*full, &c.rope_full);
    if (const Value* sliding = params->find("sliding_attention"))
      ReadRope(*sliding, &c.rope_sliding);
  } else {
    c.rope_full.theta = Number(t, "rope_theta", c.rope_full.theta);
    c.rope_sliding.theta =
        Number(t, "rope_local_base_freq", c.rope_sliding.theta);
    if (const Value* scaling = t.find("rope_scaling");
        scaling && !scaling->is_null()) {
      const double theta = c.rope_full.theta;
      ReadRope(*scaling, &c.rope_full);
      c.rope_full.theta = theta;
    }
  }
  if (!(c.rope_full.theta > 0.0) || !(c.rope_sliding.theta > 0.0))
    throw Fail{"rope thetas must be positive"};

  // Layer types: explicit, else every sliding_window_pattern-th layer is
  // global (transformers Gemma3TextConfig.__post_init__, default 6).
  if (const Value* types = t.find("layer_types");
      types && !types->is_null()) {
    if (!types->is_array() || types->size() != c.num_layers)
      throw Fail{"layer_types must list one type per layer"};
    for (const Value& type : types->items()) {
      if (type.str() == "sliding_attention")
        c.layer_types.push_back(AttentionKind::kSliding);
      else if (type.str() == "full_attention")
        c.layer_types.push_back(AttentionKind::kFull);
      else
        throw Fail{"unknown layer type '" + type.str() + "'"};
    }
  } else {
    const std::uint32_t pattern = Uint(
        t, "sliding_window_pattern", Uint(t, "_sliding_window_pattern", 6));
    if (pattern == 0)
      throw Fail{"sliding_window_pattern must be positive"};
    for (std::uint32_t i = 0; i < c.num_layers; ++i)
      c.layer_types.push_back((i + 1) % pattern != 0 ? AttentionKind::kSliding
                                                     : AttentionKind::kFull);
  }

  // Token ids: the text config's, else the top level's.
  const auto id = [&](const char* key, std::int32_t fallback) {
    const Value* v = t.find(key);
    if (!v || v->is_null())
      v = root.find(key);
    if (!v || v->is_null())
      return fallback;
    if (!v->is_number())
      throw Fail{std::string(key) + " must be an integer"};
    return static_cast<std::int32_t>(v->as_double());
  };
  c.bos_token_id = id("bos_token_id", 2);
  c.pad_token_id = id("pad_token_id", 0);
  const Value* eos = t.find("eos_token_id");
  if (!eos || eos->is_null())
    eos = root.find("eos_token_id");
  if (eos && eos->is_array()) {
    c.eos_token_ids.clear();
    for (const Value& e : eos->items())
      c.eos_token_ids.push_back(static_cast<std::int32_t>(e.as_double()));
  } else if (eos && eos->is_number()) {
    c.eos_token_ids = {static_cast<std::int32_t>(eos->as_double())};
  }
  return c;
}

}  // namespace

double TextConfig::EmbeddingScale() const {
  return std::sqrt(static_cast<double>(hidden_size));
}

double TextConfig::AttentionScale() const {
  return 1.0 / std::sqrt(query_pre_attn_scalar);
}

std::string TextConfig::WeightPrefix() const {
  return multimodal ? "language_model.model." : "model.";
}

namespace {

/// The Gemma 3 size Gemma Scope 2 names for a hidden size and depth, or
/// nullptr.
const char* ScopeSize(std::uint32_t hidden_size, std::uint32_t num_layers) {
  struct Size {
    std::uint32_t hidden, layers;
    const char* name;
  };
  static constexpr Size kSizes[] = {{640, 18, "270m"},
                                    {1152, 26, "1b"},
                                    {2560, 34, "4b"},
                                    {3840, 48, "12b"},
                                    {5376, 62, "27b"}};
  for (const Size& size : kSizes)
    if (size.hidden == hidden_size && size.layers == num_layers)
      return size.name;
  return nullptr;
}

}  // namespace

std::string TextConfig::ScopeModelId() const {
  const char* size = ScopeSize(hidden_size, num_layers);
  return size ? std::string("gemma-scope-2-") + size + "-it" : std::string();
}

std::string TextConfig::BaseModelName() const {
  const char* size = ScopeSize(hidden_size, num_layers);
  return size ? std::string("google/gemma-3-") + size + "-it" : std::string();
}

std::optional<TextConfig> ParseTextConfig(std::string_view text,
                                          std::string* error) {
  try {
    return Parse(json::parse(text));
  } catch (const Fail& f) {
    if (error)
      *error = f.why;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("config.json: ") + e.what();
  }
  return std::nullopt;
}

std::optional<TextConfig> LoadTextConfig(const std::filesystem::path& dir,
                                         std::string* error) {
  std::ifstream in(dir / "config.json", std::ios::binary);
  if (!in) {
    if (error)
      *error = "cannot open " + (dir / "config.json").string();
    return std::nullopt;
  }
  std::ostringstream text;
  text << in.rdbuf();
  return ParseTextConfig(text.str(), error);
}

}  // namespace gufo::models::gemmascope
