// SPDX-License-Identifier: MIT
// End to end on the 270M tier: the provider factory over the real model and
// SAE folders runs list, tokenize, encode, reconstruct and generate through
// the gemmascope/1 JSON contract on the CPU reference, and the steering
// tests of docs/EVALUATION.md:
//   - alpha = 0 gives exactly the unsteered greedy tokens (hard gate), through
//     the contract (where zero sums are dropped) and through the engine with
//     an explicit zero vector (which the engine's SteerByLayer drops, as the
//     HIP engine does; reference_tiny applies a zero add that is not dropped);
//   - alpha > 0 moves the tapped layer-L residual by alpha * W_dec[feature]
//     within 1e-3 relative on every token, leaves layer L-1 unchanged and
//     changes layer L+1;
//   - a steered generate through the contract (alpha 2000) gives exactly the
//     tokens of the engine run with alpha * W_dec built here (the runner's
//     vector construction against the real SAE);
//   - one recorded example (an alpha sweep on one feature), not gated;
// and --engine auto never selects the CPU reference; the HIP executor's
// GPU gates: on the 27B config it returns the CPU reference's refusal,
// naming --engine hip (config only; no file of the 27B is read).
// Needs GUFO_GEMMASCOPE_MODEL, GUFO_GEMMASCOPE_SAE_DIR and
// GUFO_GEMMASCOPE_CAPTURES; skips (77) without them. GUFO_GEMMASCOPE_REPORT
// names a JSON file for the transcript.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/runner.hpp"
#include "src/sae_catalog.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gemmascope_test::Sci;
using gufo::json::Value;

namespace {

std::vector<std::int64_t> Ints(const Value& list) {
  std::vector<std::int64_t> out;
  for (const Value& v : list.items())
    out.push_back(static_cast<std::int64_t>(v.as_double()));
  return out;
}

Value Chat(const std::string& user) {
  Value messages = Value::array();
  Value m = Value::object();
  m["role"] = "user";
  m["content"] = user;
  messages.push_back(std::move(m));
  return messages;
}

}  // namespace

int main() {
  const auto model = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  const auto sae_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_SAE_DIR");
  const auto captures_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_CAPTURES");
  Value transcript = Value::array();
  const auto call = [&](gufo::ext::DecisionRunner& runner, const Value& request) {
    const auto begin = std::chrono::steady_clock::now();
    Value response = runner.Decide(request);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - begin).count();
    Value entry = Value::object();
    entry["request"] = request;
    entry["ms"] = ms;
    // Keep the transcript small: encode/reconstruct rows are summarised.
    Value kept = response;
    if (const Value* tokens = response.find("tokens"); tokens && tokens->size() > 6) {
      Value head = Value::array();
      for (std::size_t i = 0; i < 6; ++i)
        head.push_back(tokens->items()[i]);
      kept["tokens"] = std::move(head);
      kept["tokens_shown"] = std::string("first 6 of ") + std::to_string(tokens->size());
    }
    entry["response"] = std::move(kept);
    transcript.push_back(std::move(entry));
    return response;
  };

  std::string error;
  gufo::ext::DecisionRunnerOptions options;
  options.model_root = model.string();
  options.maximum_context_tokens = 8192;
  options.provider_options["--sae-dir"] = sae_dir.string();
  // The CPU tier: never probe for a GPU.
  options.provider_options["--engine"] = std::string("cpu");
  {
    // The shipped factory refuses the CPU engine until a test opts in.
    std::string refused;
    Expect(CreateRunner(options, &refused) == nullptr &&
               refused.find("not served") != std::string::npos,
           "engine: --engine cpu is refused by the provider factory (" +
               refused + ")");
  }
  AllowCpuEngineForTests();
  auto runner = CreateRunner(options, &error);
  Expect(runner != nullptr, "runner: the provider opens the 270M with its CPU engine (" +
                                error + ")");
  if (!runner)
    return gemmascope_test::Finish();

  {
    std::ifstream in(gemmascope_test::Fixtures() / "configs" /
                         "gemma-3-27b-it.config.json",
                     std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    std::string why;
    const auto big = ParseTextConfig(text.str(), &why);
    EngineOptions automatic;  // kAuto, the provider's default
    auto none = big ? CreateEngine(*big, "/nonexistent", automatic, &why) : nullptr;
    Expect(big && !none && !why.empty(),
           "engine: --engine auto on the 27B config without weights gives no "
           "engine and a reason (never the CPU reference): " + why);
  }

  const Value captures = gemmascope_test::ReadJson(captures_dir / "captures.json");
  const Value* capital = nullptr;
  const Value* sky = nullptr;
  for (const Value& r : captures.find("prompts")->items()) {
    if (r.member_str("name") == "capital")
      capital = &r;
    if (r.member_str("name") == "sky")
      sky = &r;
  }
  if (!capital || !sky) {
    Expect(false, "captures: prompts 'capital' and 'sky' present");
    return gemmascope_test::Finish();
  }

  // list and tokenize.
  const Value list = call(*runner, gufo::json::parse(R"({"op":"list"})"));
  Expect(list.find("base")->member_size("layers") == 18 && list.find("saes")->size() == 2,
         "list: 18 layers, two layer-12 SAEs");
  Value tok = Value::object();
  tok["op"] = "tokenize";
  tok["messages"] = Chat("What is the capital of France?");
  tok["add_generation_prompt"] = true;  // as the frozen prompt
  const Value tokenized = call(*runner, tok);
  Expect(Ints(*tokenized.find("token_ids")) == Ints(*capital->find("token_ids")),
         "tokenize: the reference ids of 'capital'");

  // encode: per-token top-16 against the numpy reference on the capture.
  Value enc = Value::object();
  enc["op"] = "encode";
  enc["messages"] = Chat("What is the capital of France?");
  enc["add_generation_prompt"] = true;  // as the frozen prompt
  enc["layer"] = 12;
  enc["l0"] = "small";
  enc["top_k"] = 16;
  enc["include_bos"] = true;
  const Value encoded = call(*runner, enc);
  const Value& ref_small = *capital->find("sae")->find("layer_12_width_16k_l0_small");
  double jaccard_sum = 0.0;
  std::size_t rows = 0;
  std::int64_t france_feature = -1;
  for (const Value& row : encoded.find("tokens")->items()) {
    const std::size_t index = row.member_size("index");
    const Value& want = ref_small.find("tokens")->items()[index];
    std::set<std::int64_t> a, b;
    for (const Value& f : row.find("features")->items())
      a.insert(static_cast<std::int64_t>(f.member_double("id")));
    for (const auto id : Ints(*want.find("top16")))
      b.insert(id);
    std::size_t inter = 0;
    for (const auto id : a)
      inter += b.count(id);
    const std::size_t uni = a.size() + b.size() - inter;
    jaccard_sum += uni == 0 ? 1.0 : double(inter) / double(uni);
    ++rows;
    if (row.member_str("text").find("France") != std::string::npos &&
        !row.find("features")->items().empty())
      france_feature =
          static_cast<std::int64_t>(row.find("features")->items()[0].member_double("id"));
  }
  Expect(rows == capital->find("token_ids")->size() && jaccard_sum / double(rows) >= 0.99,
         "encode: " + std::to_string(rows) + " rows (BOS included), top-16 Jaccard mean " +
             Sci(jaccard_sum / double(rows)) + " vs the reference");
  Expect(france_feature >= 0,
         "encode: top feature at ' France' is " + std::to_string(france_feature));

  // reconstruct: FVU and mean L0 against the reference (BOS/EOS/PAD masked).
  Value rec = Value::object();
  rec["op"] = "reconstruct";
  rec["messages"] = Chat("What is the capital of France?");
  rec["add_generation_prompt"] = true;  // as the frozen prompt
  rec["layer"] = 12;
  rec["l0"] = "small";
  const Value reconstructed = call(*runner, rec);
  const double fvu = reconstructed.member_double("fvu");
  const double l0 = reconstructed.member_double("l0_mean");
  Expect(std::fabs(fvu - ref_small.member_double("fvu")) <= 0.005 &&
             std::fabs(l0 - ref_small.member_double("l0_mean")) <=
                 0.02 * ref_small.member_double("l0_mean"),
         "reconstruct: FVU " + Sci(fvu) + " (reference " + Sci(ref_small.member_double("fvu")) +
             "), L0 " + Sci(l0) + " (reference " + Sci(ref_small.member_double("l0_mean")) + ")");

  // generate: greedy, then alpha = 0 steering (hard gate).
  Value gen = Value::object();
  gen["op"] = "generate";
  gen["messages"] = Chat("Why is the sky blue?");
  gen["max_tokens"] = 32;
  gen["temperature"] = 0;
  const Value plain = call(*runner, gen);
  const auto plain_ids = Ints(*plain.find("token_ids"));
  const auto want_sky = Ints(*sky->find("greedy")->find("ids"));
  std::printf("INFO  generate 'sky': %s; reference greedy %s\n",
              plain.member_str("text").c_str(),
              plain_ids == want_sky ? "equal" : "DIFFERS");
  for (const char* apply_to : {"all", "generated"}) {
    Value steered = gen;
    Value steer = Value::array();
    Value s = Value::object();
    s["layer"] = 12;
    s["l0"] = "small";
    s["feature"] = static_cast<double>(std::max<std::int64_t>(0, france_feature));
    s["alpha"] = 0.0;
    s["apply_to"] = apply_to;
    steer.push_back(std::move(s));
    steered["steer"] = std::move(steer);
    const Value zero = call(*runner, steered);
    Expect(Ints(*zero.find("token_ids")) == plain_ids,
           std::string("generate: alpha 0 (apply_to ") + apply_to +
               ") gives exactly the unsteered " + std::to_string(plain_ids.size()) +
               " tokens");
  }

  // Engine level: an explicit zero vector, and the steering delta.
  const auto config = LoadTextConfig(model, &error);
  auto engine = config ? CreateCpuEngine(*config, model, 8, &error) : nullptr;
  Expect(engine != nullptr, "engine: CreateEngine opens the 270M (" + error + ")");
  const SaeCatalog catalog = SaeCatalog::Scan(sae_dir, nullptr);
  const auto sae = catalog.Get(*ParseSaeFolder("resid_post/layer_12_width_16k_l0_small"));
  Value delta_report = Value::array();
  if (engine && france_feature >= 0) {
    const auto ids64 = Ints(*sky->find("token_ids"));
    const std::vector<TokenId> prompt(ids64.begin(), ids64.end());
    const TokenId stop[] = {1, 106};
    const auto base = engine->GenerateGreedy(prompt, 32, stop, {});
    SteerPlan zero{{12, true, std::vector<float>(640, 0.0F)}};
    Expect(engine->GenerateGreedy(prompt, 32, stop, zero) == base &&
               std::vector<std::int64_t>(base.begin(), base.end()) == plain_ids,
           "engine: an explicit zero vector (dropped by SteerByLayer) gives the same greedy "
           "tokens as the contract");

    const auto row = sae->DecoderRow(static_cast<std::uint32_t>(france_feature));
    const std::uint32_t taps[] = {11, 12, 13};
    std::map<std::uint32_t, std::vector<float>> before, after;
    engine->Prefill(prompt, taps, {}, &before);
    // Layer-12 residual norms are about 1.2e4 (BOS about 1e5) and decoder
    // rows have unit norm, so meaningful alphas are in the thousands; at
    // alpha 1 the float32 rounding of x + v alone is about 3e-3 of |v| on
    // the BOS row, so the gate uses alphas >= 100.
    for (const double alpha : {100.0, 2000.0}) {
      std::vector<float> v(row.size());
      for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = static_cast<float>(alpha * row[i]);
      engine->Prefill(prompt, taps, SteerPlan{{12, true, v}}, &after);
      double worst = 0.0;
      double vnorm = 0.0;
      for (const float x : v)
        vnorm += double(x) * x;
      vnorm = std::sqrt(vnorm);
      const std::size_t d = 640, n = prompt.size();
      for (std::size_t t = 0; t < n; ++t) {
        double err = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          const double delta = double(after[12][t * d + i]) - before[12][t * d + i];
          err += (delta - v[i]) * (delta - v[i]);
        }
        worst = std::max(worst, std::sqrt(err) / vnorm);
      }
      const bool l11_same = after[11] == before[11];
      const bool l13_moved = after[13] != before[13];
      Expect(worst <= 1e-3 && l11_same && l13_moved,
             "steering delta alpha " + Sci(alpha) + " x W_dec[" +
                 std::to_string(france_feature) + "] (norm " + Sci(vnorm) + "): layer 12 moved by" +
                 " the vector within " + Sci(worst) + " relative on " + std::to_string(n) +
                 " tokens; layer 11 unchanged; layer 13 changed");
      Value one = Value::object();
      one["alpha"] = alpha;
      one["feature"] = france_feature;
      one["vector_norm"] = vnorm;
      one["max_rel_err"] = worst;
      one["layer11_unchanged"] = l11_same;
      one["layer13_changed"] = l13_moved;
      delta_report.push_back(std::move(one));
    }
  }

  // Recorded example: an alpha sweep on the ' France' feature.
  Value sweep = Value::array();
  if (france_feature >= 0) {
    for (const double alpha : {0.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0}) {
      Value request = Value::object();
      request["op"] = "generate";
      request["messages"] = Chat("Tell me about your favorite place.");
      request["max_tokens"] = 24;
      request["temperature"] = 0;
      Value steer = Value::array();
      Value s = Value::object();
      s["layer"] = 12;
      s["l0"] = "small";
      s["feature"] = static_cast<double>(france_feature);
      s["alpha"] = alpha;
      steer.push_back(std::move(s));
      request["steer"] = std::move(steer);
      const Value out = call(*runner, request);
      std::printf("INFO  steer alpha %-5g -> %s\n", alpha, out.member_str("text").c_str());
      Value one = Value::object();
      one["alpha"] = alpha;
      one["text"] = out.member_str("text");
      one["token_ids"] = *out.find("token_ids");
      sweep.push_back(std::move(one));
    }
  }

  // Gate: the contract's steered generate (alpha 2000, apply_to all) equals
  // the engine run with the vector built here, token for token.
  if (engine && france_feature >= 0) {
    const double alpha = 2000.0;
    Value request = Value::object();
    request["op"] = "generate";
    request["messages"] = Chat("Tell me about your favorite place.");
    request["add_generation_prompt"] = true;
    request["max_tokens"] = 24;
    request["temperature"] = 0;
    Value steer = Value::array();
    Value s = Value::object();
    s["layer"] = 12;
    s["l0"] = "small";
    s["feature"] = static_cast<double>(france_feature);
    s["alpha"] = alpha;
    s["apply_to"] = "all";
    steer.push_back(std::move(s));
    request["steer"] = std::move(steer);
    const Value contract_out = call(*runner, request);
    Value tok_request = Value::object();
    tok_request["op"] = "tokenize";
    tok_request["messages"] = Chat("Tell me about your favorite place.");
    tok_request["add_generation_prompt"] = true;
    const auto prompt64 = Ints(*call(*runner, tok_request).find("token_ids"));
    const std::vector<TokenId> prompt(prompt64.begin(), prompt64.end());
    const auto row = sae->DecoderRow(static_cast<std::uint32_t>(france_feature));
    std::vector<float> v(row.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      v[i] = static_cast<float>(alpha * row[i]);
    const TokenId stop[] = {1, 106};
    const auto direct = engine->GenerateGreedy(prompt, 24, stop, SteerPlan{{12, true, v}});
    const auto through = Ints(*contract_out.find("token_ids"));
    const auto plain = engine->GenerateGreedy(prompt, 24, stop, {});
    Expect(!through.empty() &&
               std::vector<std::int64_t>(direct.begin(), direct.end()) == through &&
               direct != plain,
           "generate: the contract's steered tokens (alpha 2000 x W_dec[" +
               std::to_string(france_feature) + "] at layer 12, " +
               std::to_string(through.size()) +
               " tokens) equal the engine's with the same vector, and differ from unsteered");
  }

  if (const char* path = std::getenv("GUFO_GEMMASCOPE_REPORT"); path && *path) {
    Value report = Value::object();
    report["test"] = "gemmascope.e2e_270m";
    report["france_feature"] = france_feature;
    report["steering_delta"] = std::move(delta_report);
    report["steering_example"] = std::move(sweep);
    report["transcript"] = std::move(transcript);
    std::ofstream(path) << report.dump() << "\n";
  }
  return gemmascope_test::Finish();
}
