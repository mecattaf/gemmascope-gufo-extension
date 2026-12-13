// SPDX-License-Identifier: MIT
// CPU precision study on the 270M tier (labels cpu;reference;quality;
// external-model; reported, not gated). The HIP executor stores values in
// IEEE binary16 at three places (docs/HARDWARE.md): the matrices (BF16
// rewritten as binary16, the embedding and tied head included), the K/V
// cache, and the inputs of every projection in a prefill call wider than
// kGemvRows rows. This test runs the CPU reference with each of those
// roundings (Gemma3Reference::SetBinary16Emulation, and a binary16 copy of
// the matrices), alone and together, on the prompts the HIP parity test
// uses (tests/hip_parity_270m_test.cpp: the first 16 of the frozen T1 set
// and the longest), and compares every layer's residuals with the float32
// reference: per-token cosine minimum and where, and how many token-layers
// fall under 0.9999, 0.999, 0.995 and 0.99. It tells a rounding effect
// apart from an executor defect: the HIP run should look like the variant
// with all three roundings. Needs GUFO_GEMMASCOPE_MODEL; skips (77)
// without it. GUFO_GEMMASCOPE_REPORT names a JSON file for the numbers;
// GUFO_GEMMASCOPE_THREADS sets the reference's threads (default 16).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

#include "src/chat_template.hpp"
#include "src/config.hpp"
#include "src/device_plan.hpp"
#include "src/reference.hpp"
#include "src/tensor_source.hpp"
#include "src/tokenizer.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gemmascope_test::Sci;
using gufo::json::Value;

namespace {

std::vector<ChatMessage> Messages(const Value& list) {
  std::vector<ChatMessage> out;
  for (const Value& m : list.items()) {
    ChatMessage message;
    message.role = m.member_str("role");
    const Value& content = *m.find("content");
    message.is_string = content.is_string();
    if (content.is_string()) {
      message.parts.push_back({ContentPart::Kind::kText, content.str()});
    } else {
      for (const Value& part : content.items())
        message.parts.push_back({ContentPart::Kind::kText, part.member_str("text")});
    }
    out.push_back(std::move(message));
  }
  return out;
}

using Taps = std::map<std::uint32_t, std::vector<float>>;

void RoundMatrix(std::vector<float>& m) {
  for (float& v : m)
    v = RoundBinary16(v);
}

/// The weights as the executor holds them: every matrix through binary16;
/// norm weights stay float32.
Gemma3Weights HalfMatrices(const Gemma3Weights& w) {
  Gemma3Weights out = w;
  RoundMatrix(out.embed);
  RoundMatrix(out.lm_head);
  for (auto& l : out.layers) {
    RoundMatrix(l.q);
    RoundMatrix(l.k);
    RoundMatrix(l.v);
    RoundMatrix(l.o);
    RoundMatrix(l.gate);
    RoundMatrix(l.up);
    RoundMatrix(l.down);
  }
  return out;
}

struct Worst {
  double cos;
  std::size_t prompt, layer, token;
};

}  // namespace

int main() {
  const auto model = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  unsigned threads = 16;
  if (const char* t = std::getenv("GUFO_GEMMASCOPE_THREADS"); t && *t)
    threads = static_cast<unsigned>(std::max(1, std::atoi(t)));
  std::string error;
  const auto config = LoadTextConfig(model, &error);
  auto tokenizer = config ? Tokenizer::Load(model, &error) : std::nullopt;
  Expect(config && tokenizer, "config and tokenizer load (" + error + ")");
  if (!config || !tokenizer)
    return gemmascope_test::Finish();
  auto source = OpenSafetensorsFolder(model, &error);
  auto weights = source ? Gemma3Weights::Load(*config, *source, &error) : std::nullopt;
  Expect(weights.has_value(), "weights: the 270M loads as float32 (" + error + ")");
  if (!weights)
    return gemmascope_test::Finish();
  const Gemma3Weights half = HalfMatrices(*weights);

  // The HIP parity test's inputs: the first 16 prompts and the longest.
  std::vector<std::vector<TokenId>> inputs;
  {
    std::vector<Value> prompts;
    std::ifstream in(gemmascope_test::Fixtures() / "prompts_t1.jsonl");
    for (std::string line; std::getline(in, line);)
      if (!line.empty())
        prompts.push_back(gufo::json::parse(line));
    std::size_t longest = 0;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      const Value& p = prompts[i];
      auto ids = tokenizer->Encode(
          RenderChat(Messages(*p.find("messages")), p.find("add_generation_prompt")->as_bool()),
          false);
      if (i < 16)
        inputs.push_back(ids);
      if (ids.size() > longest) {
        longest = ids.size();
        if (i >= 16) {
          if (inputs.size() > 16)
            inputs.back() = ids;
          else
            inputs.push_back(ids);
        }
      }
    }
  }
  Expect(inputs.size() == 17 && inputs.back().size() > 512,
         "prompts: 16 short and the longest (" + std::to_string(inputs.back().size()) +
             " tokens)");

  std::vector<std::uint32_t> layers;
  for (std::uint32_t l = 0; l < config->num_layers; ++l)
    layers.push_back(l);
  const std::size_t d = config->hidden_size;
  const auto run = [&](const Gemma3Weights& w, Gemma3Reference::Binary16Emulation e,
                       const std::vector<TokenId>& ids) {
    Gemma3Reference ref(w, threads);
    ref.SetBinary16Emulation(e);
    Taps taps;
    ref.Forward(ids, {}, layers, &taps, Gemma3Reference::Logits::kNone, nullptr);
    return taps;
  };

  std::vector<Taps> base;
  for (const auto& ids : inputs)
    base.push_back(run(*weights, {}, ids));

  struct Variant {
    std::string name;
    bool half_matrices;
    Gemma3Reference::Binary16Emulation emulation;
  };
  const std::vector<Variant> variants = {
      {"matrices", true, {}},
      {"kv", false, {false, true}},
      {"activations", false, {true, false}},
      {"matrices+kv", true, {false, true}},
      {"matrices+kv+activations", true, {true, true}},
  };
  const double thresholds[] = {0.9999, 0.999, 0.995, 0.99};
  // The HIP parity run's worst token-layer (kit run gs-gpu-270m-g1e2e,
  // 2026-12-13): prompt 16, layer 7, token 4427.
  const std::size_t hip_prompt = 16, hip_layer = 7, hip_token = 4427;
  Value report = Value::object();
  report["threads"] = std::size_t{threads};
  report["longest_tokens"] = inputs.back().size();
  Value out = Value::object();
  for (const Variant& v : variants) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Worst> all;
    std::size_t counts[4] = {0, 0, 0, 0};
    std::size_t total = 0;
    double at_hip_worst = std::nan("");
    Value per_prompt = Value::array();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const Taps got = run(v.half_matrices ? half : *weights, v.emulation, inputs[i]);
      double prompt_min = 1.0;
      for (const std::uint32_t l : layers)
        for (std::size_t t = 0; t < inputs[i].size(); ++t) {
          double ab = 0, aa = 0, bb = 0;
          for (std::size_t k = t * d; k < (t + 1) * d; ++k) {
            const double a = got.at(l)[k], b = base[i].at(l)[k];
            ab += a * b;
            aa += a * a;
            bb += b * b;
          }
          const double c = ab / std::sqrt(aa * bb);
          ++total;
          for (int j = 0; j < 4; ++j)
            counts[j] += c < thresholds[j];
          prompt_min = std::min(prompt_min, c);
          all.push_back({c, i, l, t});
          if (i == hip_prompt && l == hip_layer && t == hip_token)
            at_hip_worst = c;
        }
      per_prompt.push_back(prompt_min);
    }
    std::partial_sort(all.begin(), all.begin() + std::min<std::size_t>(10, all.size()),
                      all.end(), [](const Worst& a, const Worst& b) { return a.cos < b.cos; });
    Value row = Value::object();
    row["min_cos"] = all.front().cos;
    row["token_layers"] = total;
    row["below_0.9999"] = counts[0];
    row["below_0.999"] = counts[1];
    row["below_0.995"] = counts[2];
    row["below_0.99"] = counts[3];
    row["at_hip_worst"] = at_hip_worst;
    row["per_prompt_min"] = std::move(per_prompt);
    Value worst = Value::array();
    for (std::size_t j = 0; j < 10 && j < all.size(); ++j) {
      Value w = Value::object();
      w["cos"] = all[j].cos;
      w["prompt"] = all[j].prompt;
      w["layer"] = all[j].layer;
      w["token"] = all[j].token;
      w["token_id"] = static_cast<std::size_t>(inputs[all[j].prompt][all[j].token]);
      worst.push_back(std::move(w));
    }
    row["worst"] = std::move(worst);
    row["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("INFO  %-24s min cos %s (prompt %zu layer %zu token %zu); under 0.9999/0.999/"
                "0.995/0.99: %zu/%zu/%zu/%zu of %zu token-layers; at the HIP run's worst "
                "(prompt 16 layer 7 token 4427): %s\n",
                v.name.c_str(), Sci(all.front().cos).c_str(), all.front().prompt,
                all.front().layer, all.front().token, counts[0], counts[1], counts[2],
                counts[3], total, Sci(at_hip_worst).c_str());
    Expect(std::isfinite(all.front().cos), "variant " + v.name + ": finite residuals");
    out[v.name] = std::move(row);
  }
  report["variants"] = std::move(out);
  if (const char* path = std::getenv("GUFO_GEMMASCOPE_REPORT"); path && *path) {
    std::ofstream file(path);
    file << report.dump() << "\n";
  }
  return gemmascope_test::Finish();
}
