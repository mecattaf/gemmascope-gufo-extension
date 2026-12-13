// SPDX-License-Identifier: MIT
#include "src/contract.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

namespace gufo::models::gemmascope {
namespace {

using json::Value;

[[noreturn]] void Refuse(const char* code, const std::string& reason) {
  throw ContractError(code, reason);
}

void OnlyMembers(const Value& object, std::initializer_list<const char*> keys,
                 const char* code, const std::string& where) {
  for (const auto& [key, value] : object.members()) {
    (void)value;
    const bool known = std::any_of(keys.begin(), keys.end(),
                                   [&](const char* k) { return key == k; });
    if (!known)
      Refuse(code, "unknown member '" + key + "' in " + where);
  }
}

std::optional<std::uint64_t> Integer(const Value& v, std::uint64_t max) {
  if (!v.is_number())
    return std::nullopt;
  const double d = v.as_double();
  if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d ||
      d > static_cast<double>(max))
    return std::nullopt;
  return static_cast<std::uint64_t>(d);
}

bool BoolMember(const Value& body, const char* key, bool fallback) {
  const Value* v = body.find(key);
  if (!v)
    return fallback;
  if (!v->is_bool())
    Refuse("bad_field", std::string(key) + " must be true or false");
  return v->as_bool();
}

std::vector<ContentPart> ParseContent(const Value& content, bool* is_string,
                                      std::size_t index) {
  const std::string where = "messages[" + std::to_string(index) + "]";
  std::vector<ContentPart> parts;
  if (content.is_string()) {
    *is_string = true;
    parts.push_back({ContentPart::Kind::kText, content.str()});
    return parts;
  }
  if (!content.is_array())
    Refuse("bad_messages", where + ".content must be a string or a list of parts");
  *is_string = false;
  for (const Value& part : content.items()) {
    if (!part.is_object())
      Refuse("bad_messages", where + ".content parts must be objects");
    const std::string type = part.member_str("type");
    if (type == "text") {
      OnlyMembers(part, {"type", "text"}, "bad_messages", where + ".content");
      const Value* text = part.find("text");
      if (!text || !text->is_string())
        Refuse("bad_messages", where + ": a text part needs a string 'text'");
      parts.push_back({ContentPart::Kind::kText, text->str()});
    } else if (type == "image" || type == "image_url") {
      Refuse("bad_messages", "this provider reads text only (" + where +
                                 " has an image part)");
    } else {
      Refuse("bad_messages", where + ": unknown content part type '" + type + "'");
    }
  }
  return parts;
}

Input ParseInput(const Value& body, bool generation_prompt_default) {
  Input input;
  const Value* messages = body.find("messages");
  const Value* text = body.find("text");
  if ((messages != nullptr) == (text != nullptr))
    Refuse("bad_input", "give exactly one of 'messages' and 'text'");
  if (text) {
    if (!text->is_string())
      Refuse("bad_input", "'text' must be a string");
    if (body.find("add_generation_prompt"))
      Refuse("bad_input", "add_generation_prompt applies to messages only");
    input.text = text->str();
    return input;
  }
  if (!messages->is_array() || messages->empty())
    Refuse("bad_messages", "'messages' must be a non-empty list");
  if (messages->size() > kMaxMessages)
    Refuse("bad_messages", "at most " + std::to_string(kMaxMessages) +
                               " messages");
  std::size_t index = 0;
  for (const Value& message : messages->items()) {
    if (!message.is_object())
      Refuse("bad_messages", "messages must be objects");
    OnlyMembers(message, {"role", "content"}, "bad_messages",
                "messages[" + std::to_string(index) + "]");
    ChatMessage parsed;
    parsed.role = message.member_str("role");
    if (parsed.role != "system" && parsed.role != "user" &&
        parsed.role != "assistant")
      Refuse("bad_messages", "messages[" + std::to_string(index) +
                                 "].role must be system, user or assistant");
    if (parsed.role == "system" && index != 0)
      Refuse("bad_messages", "only the first message may be a system message");
    const Value* content = message.find("content");
    if (!content)
      Refuse("bad_messages",
             "messages[" + std::to_string(index) + "] has no content");
    parsed.parts = ParseContent(*content, &parsed.is_string, index);
    input.messages.push_back(std::move(parsed));
    ++index;
  }
  input.add_generation_prompt =
      BoolMember(body, "add_generation_prompt", generation_prompt_default);
  // The template's own check, so a refused conversation fails here.
  try {
    (void)RenderChat(input.messages, input.add_generation_prompt);
  } catch (const TemplateError& e) {
    Refuse("bad_messages", e.what());
  }
  return input;
}

SaeSelector ParseSelector(const Value& object, const char* layer_code) {
  SaeSelector s;
  if (const Value* site = object.find("site")) {
    const auto parsed = site->is_string() ? ParseSite(site->str()) : std::nullopt;
    if (!parsed)
      Refuse("bad_site",
             "site must be resid_post, attn_out, mlp_out or transcoder");
    s.site = *parsed;
  }
  const Value* layer = object.find("layer");
  if (!layer)
    Refuse(layer_code, "'layer' is required");
  const auto value = Integer(*layer, std::numeric_limits<std::uint32_t>::max());
  if (!value)
    Refuse(layer_code, "'layer' must be a non-negative integer");
  s.layer = static_cast<std::uint32_t>(*value);
  if (const Value* width = object.find("width")) {
    if (!width->is_string() || !ParseWidthLabel(width->str()))
      Refuse("bad_width", "width must be 16k, 65k, 262k, 524k or 1m");
    s.width = width->str();
  }
  if (const Value* l0 = object.find("l0")) {
    if (!l0->is_string() || !IsL0Label(l0->str()))
      Refuse("bad_l0", "l0 must be small, medium or big");
    s.l0 = l0->str();
  }
  return s;
}

std::vector<Steer> ParseSteer(const Value& body) {
  std::vector<Steer> out;
  const Value* steer = body.find("steer");
  if (!steer)
    return out;
  if (!steer->is_array())
    Refuse("bad_steer", "'steer' must be a list");
  if (steer->size() > kMaxSteer)
    Refuse("bad_steer", "at most " + std::to_string(kMaxSteer) +
                            " steering entries");
  std::size_t index = 0;
  for (const Value& entry : steer->items()) {
    const std::string where = "steer[" + std::to_string(index++) + "]";
    if (!entry.is_object())
      Refuse("bad_steer", where + " must be an object");
    OnlyMembers(entry,
                {"site", "layer", "width", "l0", "feature", "alpha",
                 "apply_to"},
                "bad_steer", where);
    Steer s;
    try {
      s.sae = ParseSelector(entry, "bad_steer");
    } catch (const ContractError& e) {
      Refuse(e.code().c_str(), where + ": " + e.reason());
    }
    const Value* feature = entry.find("feature");
    const auto id =
        feature ? Integer(*feature, std::numeric_limits<std::uint32_t>::max())
                : std::nullopt;
    if (!id)
      Refuse("bad_steer", where + ".feature must be a non-negative integer");
    s.feature = static_cast<std::uint32_t>(*id);
    const Value* alpha = entry.find("alpha");
    if (!alpha || !alpha->is_number() || !std::isfinite(alpha->as_double()))
      Refuse("bad_steer", where + ".alpha must be a finite number");
    s.alpha = alpha->as_double();
    if (const Value* apply = entry.find("apply_to")) {
      if (!apply->is_string() ||
          (apply->str() != "all" && apply->str() != "generated"))
        Refuse("bad_steer", where + ".apply_to must be all or generated");
      s.apply_to = apply->str();
    }
    out.push_back(std::move(s));
  }
  return out;
}

Value SaeJson(const SaeAvailability& sae, bool with_loaded) {
  Value out = Value::object();
  out["site"] = std::string(SiteName(sae.name.site));
  out["layer"] = static_cast<std::size_t>(sae.name.layer);
  out["width"] = WidthLabel(sae.name.width);
  out["l0"] = sae.name.l0;
  out["d_sae"] = static_cast<std::size_t>(sae.d_sae);
  out["l0_value"] = MetricValue(sae.l0_value);
  out["hook"] = sae.hook;
  out["folder"] = sae.name.Folder();
  if (with_loaded)
    out["loaded"] = sae.loaded;
  return out;
}

Value Ids(const std::vector<std::int32_t>& ids) {
  Value out = Value::array();
  for (const auto id : ids)
    out.push_back(static_cast<long long>(id));
  return out;
}

Value Row(const TokenRow& row) {
  Value out = Value::object();
  out["index"] = row.index;
  out["id"] = static_cast<long long>(row.id);
  out["text"] = row.text;
  return out;
}

Value Usage(std::size_t input, std::optional<std::size_t> output) {
  Value usage = Value::object();
  usage["input_tokens"] = input;
  if (output)
    usage["output_tokens"] = *output;
  return usage;
}

Value Header(const char* op) {
  Value out = Value::object();
  out["op"] = op;
  out["contract"] = std::string(kContractVersion);
  return out;
}

}  // namespace

SaeName SaeSelector::Name() const {
  SaeName name;
  name.site = site;
  name.layer = layer;
  name.width = ParseWidthLabel(width).value_or(0);
  name.l0 = l0;
  return name;
}

Request ParseRequest(const Value& body) {
  if (!body.is_object())
    Refuse("bad_request", "the body must be a JSON object");
  const Value* op = body.find("op");
  if (!op || !op->is_string())
    Refuse("bad_op",
           "'op' must be encode, reconstruct, generate, list or tokenize");
  const std::string& name = op->str();
  if (const Value* model = body.find("model"); model && !model->is_string())
    Refuse("bad_field", "'model' must be a string");
  if (name == "encode") {
    OnlyMembers(body,
                {"op", "model", "messages", "text", "add_generation_prompt",
                 "site", "layer", "width", "l0", "top_k", "include_bos"},
                "bad_request", "an encode request");
    EncodeRequest r;
    r.input = ParseInput(body, false);
    r.sae = ParseSelector(body, "bad_layer");
    if (const Value* k = body.find("top_k")) {
      const auto value = Integer(*k, kMaxTopK);
      if (!value)
        Refuse("bad_top_k", "top_k must be an integer from 0 to " +
                                std::to_string(kMaxTopK) +
                                " (0: every active latent)");
      r.top_k = static_cast<std::size_t>(*value);
    }
    r.include_bos = BoolMember(body, "include_bos", false);
    return r;
  }
  if (name == "reconstruct") {
    OnlyMembers(body,
                {"op", "model", "messages", "text", "add_generation_prompt",
                 "site", "layer", "width", "l0", "include_bos"},
                "bad_request", "a reconstruct request");
    ReconstructRequest r;
    r.input = ParseInput(body, false);
    r.sae = ParseSelector(body, "bad_layer");
    r.include_bos = BoolMember(body, "include_bos", false);
    return r;
  }
  if (name == "generate") {
    OnlyMembers(body,
                {"op", "model", "messages", "text", "add_generation_prompt",
                 "max_tokens", "temperature", "steer"},
                "bad_request", "a generate request");
    GenerateRequest r;
    r.input = ParseInput(body, true);
    if (const Value* m = body.find("max_tokens")) {
      const auto value = Integer(*m, kMaxNewTokens);
      if (!value || *value == 0)
        Refuse("bad_max_tokens", "max_tokens must be an integer from 1 to " +
                                     std::to_string(kMaxNewTokens));
      r.max_tokens = static_cast<std::size_t>(*value);
    }
    if (const Value* t = body.find("temperature")) {
      if (!t->is_number() || t->as_double() != 0.0)
        Refuse("bad_temperature",
               "only greedy decoding is offered: temperature must be 0");
    }
    r.steer = ParseSteer(body);
    return r;
  }
  if (name == "list") {
    OnlyMembers(body, {"op", "model"}, "bad_request", "a list request");
    return ListRequest{};
  }
  if (name == "tokenize") {
    OnlyMembers(body,
                {"op", "model", "messages", "text", "add_generation_prompt"},
                "bad_request", "a tokenize request");
    TokenizeRequest r;
    r.input = ParseInput(body, false);
    return r;
  }
  Refuse("bad_op", "unknown op '" + name +
                       "' (encode, reconstruct, generate, list or tokenize)");
}

void CheckAgainstModel(const Request& request, const ModelInfo& model,
                       const std::vector<SaeAvailability>& saes) {
  const auto check = [&](const SaeSelector& selector, const char* layer_code,
                         const std::string& where) -> const SaeAvailability* {
    if (selector.site != Site::kResidPost)
      Refuse("unsupported_site",
             where + "site " + std::string(SiteName(selector.site)) +
                 " is not read by this version (resid_post only)");
    if (selector.layer >= model.num_layers)
      Refuse(layer_code, where + "layer " + std::to_string(selector.layer) +
                             " is outside 0.." +
                             std::to_string(model.num_layers - 1));
    const SaeName name = selector.Name();
    for (const SaeAvailability& sae : saes)
      if (sae.name == name)
        return &sae;
    Refuse("sae_not_found", where + "no SAE " + name.Folder() +
                                " under the SAE folder (op 'list' shows them)");
  };
  if (const auto* r = std::get_if<EncodeRequest>(&request)) {
    (void)check(r->sae, "bad_layer", "");
  } else if (const auto* r = std::get_if<ReconstructRequest>(&request)) {
    (void)check(r->sae, "bad_layer", "");
  } else if (const auto* r = std::get_if<GenerateRequest>(&request)) {
    std::size_t index = 0;
    for (const Steer& s : r->steer) {
      const std::string where = "steer[" + std::to_string(index++) + "]: ";
      const SaeAvailability* sae = check(s.sae, "bad_steer", where);
      if (s.feature >= sae->d_sae)
        Refuse("bad_steer", where + "feature " + std::to_string(s.feature) +
                                " is outside the SAE's " +
                                std::to_string(sae->d_sae) + " latents");
    }
  }
}

Value FloatValue(float value) {
  if (!std::isfinite(value))
    return Value();
  char buffer[32];
  const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (ec != std::errc{})
    return Value(static_cast<double>(value));
  double shortest = 0.0;
  std::from_chars(buffer, end, shortest);
  return Value(shortest);
}

Value MetricValue(double value) {
  if (!std::isfinite(value))
    return Value();
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.6g", value);
  return Value(std::strtod(buffer, nullptr));
}

Value EncodeResponse(const EncodeResult& r) {
  Value out = Header("encode");
  out["sae"] = SaeJson(r.sae, false);
  out["token_ids"] = Ids(r.token_ids);
  Value tokens = Value::array();
  for (std::size_t i = 0; i < r.rows.size(); ++i) {
    Value row = Row(r.rows[i]);
    row["l0"] = static_cast<std::size_t>(r.l0.at(i));
    Value features = Value::array();
    for (const Feature& f : r.features.at(i)) {
      Value item = Value::object();
      item["id"] = static_cast<std::size_t>(f.id);
      item["act"] = FloatValue(f.act);
      features.push_back(std::move(item));
    }
    row["features"] = std::move(features);
    tokens.push_back(std::move(row));
  }
  out["tokens"] = std::move(tokens);
  out["l0_mean"] = MetricValue(r.l0_mean);
  out["usage"] = Usage(r.token_ids.size(), std::nullopt);
  return out;
}

Value ReconstructResponse(const ReconstructResult& r) {
  Value out = Header("reconstruct");
  out["sae"] = SaeJson(r.sae, false);
  out["token_ids"] = Ids(r.token_ids);
  Value tokens = Value::array();
  for (std::size_t i = 0; i < r.rows.size(); ++i) {
    Value row = Row(r.rows[i]);
    row["l0"] = static_cast<std::size_t>(r.l0.at(i));
    row["norm"] = MetricValue(r.norm.at(i));
    row["error_norm"] = MetricValue(r.error_norm.at(i));
    tokens.push_back(std::move(row));
  }
  out["tokens"] = std::move(tokens);
  out["fvu"] = MetricValue(r.fvu);
  out["l0_mean"] = MetricValue(r.l0_mean);
  out["counted_tokens"] = r.counted;
  out["usage"] = Usage(r.token_ids.size(), std::nullopt);
  return out;
}

Value GenerateResponse(const GenerateResult& r) {
  Value out = Header("generate");
  out["text"] = r.text;
  out["token_ids"] = Ids(r.token_ids);
  out["finish_reason"] = r.finish_reason;
  Value steer = Value::array();
  for (const Steer& s : r.steer) {
    Value item = Value::object();
    item["site"] = std::string(SiteName(s.sae.site));
    item["layer"] = static_cast<std::size_t>(s.sae.layer);
    item["width"] = s.sae.width;
    item["l0"] = s.sae.l0;
    item["feature"] = static_cast<std::size_t>(s.feature);
    item["alpha"] = s.alpha;
    item["apply_to"] = s.apply_to;
    steer.push_back(std::move(item));
  }
  out["steer"] = std::move(steer);
  out["usage"] = Usage(r.prompt_tokens, r.token_ids.size());
  return out;
}

Value ListResponse(const ListResult& r) {
  Value out = Header("list");
  Value base = Value::object();
  base["id"] = r.model.id;
  base["layers"] = static_cast<std::size_t>(r.model.num_layers);
  base["hidden_size"] = static_cast<std::size_t>(r.model.hidden_size);
  base["max_context"] = r.model.max_context;
  out["base"] = std::move(base);
  Value sites = Value::array();
  sites.push_back("resid_post");
  out["sites"] = std::move(sites);
  Value saes = Value::array();
  for (const SaeAvailability& sae : r.saes)
    saes.push_back(SaeJson(sae, true));
  out["saes"] = std::move(saes);
  return out;
}

Value TokenizeResponse(const TokenizeResult& r) {
  Value out = Header("tokenize");
  out["prompt"] = r.rendered;
  out["token_ids"] = Ids(r.token_ids);
  Value tokens = Value::array();
  for (const TokenRow& row : r.rows)
    tokens.push_back(Row(row));
  out["tokens"] = std::move(tokens);
  out["usage"] = Usage(r.token_ids.size(), std::nullopt);
  return out;
}

}  // namespace gufo::models::gemmascope
