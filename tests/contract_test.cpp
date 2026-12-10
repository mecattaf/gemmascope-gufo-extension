// SPDX-License-Identifier: MIT
// The /v1/systemone contract: request parsing and model checks against
// tests/fixtures/contract/requests.json, response bodies against
// tests/fixtures/contract/responses.json. No model needed.
#include <cmath>
#include <variant>

#include "src/contract.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;

namespace {

ModelInfo Model() { return {"gemma-scope-2-270m-it", 18, 640, 8192}; }

SaeAvailability Available(const std::string& l0, double l0_value,
                          bool loaded) {
  SaeAvailability sae;
  sae.name = *ParseSaeFolder("resid_post/layer_12_width_16k_l0_" + l0);
  sae.l0_value = l0_value;
  sae.d_sae = 16384;
  sae.hook = "model.layers.12.output";
  sae.loaded = loaded;
  return sae;
}

std::vector<SaeAvailability> Saes() {
  return {Available("small", 20, true), Available("medium", 60, false)};
}

std::string Outcome(const Value& body, bool with_model) {
  try {
    const Request request = ParseRequest(body);
    if (with_model)
      CheckAgainstModel(request, Model(), Saes());
    return "ok";
  } catch (const ContractError& e) {
    return e.code();
  } catch (const std::exception& e) {
    return std::string("unexpected exception: ") + e.what();
  }
}

void Requests() {
  const Value cases = gemmascope_test::ReadJson(
      gemmascope_test::Fixtures() / "contract" / "requests.json");
  for (const Value& c : cases.items()) {
    const std::string name = c.member_str("name");
    const Value& body = *c.find("body");
    const std::string parse = Outcome(body, false);
    Expect(parse == c.member_str("parse"),
           "request " + name + ": parse gives " + parse);
    if (const Value* check = c.find("check"); check && check->is_string()) {
      const std::string full = Outcome(body, true);
      Expect(full == check->str(), "request " + name + ": check gives " + full);
    }
  }
  // Parsed values and defaults.
  const Value body = gufo::json::parse(
      R"({"op":"encode","messages":[{"role":"user","content":"  hi \n"}],"layer":12})");
  const auto request = std::get<EncodeRequest>(ParseRequest(body));
  Expect(request.top_k == 16 && !request.include_bos &&
             request.sae.width == "16k" && request.sae.l0 == "medium" &&
             request.sae.site == Site::kResidPost &&
             !request.input.add_generation_prompt,
         "defaults: top_k 16, include_bos false, 16k, medium, resid_post");
  const auto generate = std::get<GenerateRequest>(ParseRequest(
      gufo::json::parse(R"({"op":"generate","text":"a"})")));
  Expect(generate.max_tokens == 128 && generate.steer.empty(),
         "defaults: generate max_tokens 128");
  const auto chat = std::get<GenerateRequest>(ParseRequest(gufo::json::parse(
      R"({"op":"generate","messages":[{"role":"user","content":"a"}]})")));
  Expect(chat.input.add_generation_prompt,
         "defaults: generate adds the generation prompt to messages");
  try {
    (void)ParseRequest(gufo::json::parse(
        R"({"op":"generate","messages":[{"role":"user","content":"a"}],"steer":[{"layer":1,"site":"x","feature":1,"alpha":1}]})"));
    Expect(false, "steer: bad site refused");
  } catch (const ContractError& e) {
    Expect(e.code() == "bad_site" &&
               std::string(e.what()).find("steer[0]") != std::string::npos,
           std::string("steer: errors name the entry (") + e.what() + ")");
  }
}

void Responses() {
  const Value golden = gemmascope_test::ReadJson(
      gemmascope_test::Fixtures() / "contract" / "responses.json");
  const auto same = [&](const char* key, const Value& got) {
    const std::string want = golden.find(key)->dump();
    Expect(got.dump() == want, std::string("response ") + key +
                                   (got.dump() == want ? "" : ": " + got.dump()));
  };
  const std::vector<TokenRow> rows = {
      {1, 105, "<start_of_turn>"}, {2, 2364, "user"}, {3, 107, "\n"}};
  EncodeResult encode;
  encode.sae = Available("small", 20, false);
  encode.token_ids = {2, 105, 2364, 107};
  encode.rows = rows;
  encode.l0 = {2, 1, 0};
  encode.features = {{{3, 4.25F}, {17, 1.5F}}, {{8, 0.1F}}, {}};
  encode.l0_mean = 1.0;
  same("encode", EncodeResponse(encode));

  ReconstructResult rec;
  rec.sae = encode.sae;
  rec.token_ids = encode.token_ids;
  rec.rows = rows;
  rec.l0 = {2, 1, 0};
  rec.norm = {3.5, 2.0, 1.25};
  rec.error_norm = {0.5, 0.25, 1.0};
  rec.fvu = 1.0 / 3.0;
  rec.l0_mean = 1.0;
  rec.counted = 3;
  same("reconstruct", ReconstructResponse(rec));

  GenerateResult gen;
  gen.text = "Rayleigh scattering.";
  gen.token_ids = {10, 11, 106};
  gen.prompt_tokens = 12;
  gen.finish_reason = "stop";
  Steer steer;
  steer.sae.layer = 12;
  steer.sae.l0 = "small";
  steer.feature = 123;
  steer.alpha = 4.0;
  gen.steer = {steer};
  same("generate", GenerateResponse(gen));

  same("list", ListResponse({Model(), Saes()}));

  TokenizeResult tok;
  tok.rendered = "<bos>hi";
  tok.token_ids = {2, 2289};
  tok.rows = {{0, 2, "<bos>"}, {1, 2289, "hi"}};
  same("tokenize", TokenizeResponse(tok));

  Expect(FloatValue(0.1F).dump() == "0.1" &&
             FloatValue(std::nanf("")).is_null() &&
             MetricValue(2.0 / 3.0).dump() == "0.666667",
         "numbers: shortest float spelling, 6-digit metrics, NaN as null");
}

}  // namespace

int main() {
  Requests();
  Responses();
  return gemmascope_test::Finish();
}
