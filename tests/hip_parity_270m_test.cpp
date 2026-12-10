// SPDX-License-Identifier: MIT
// GPU test (labels gpu;hip;gfx1151; written, not yet run): the HIP engine
// against the CPU reference engine on the 270M tier (docs/HARDWARE.md, item
// G1; the T3 gates of docs/EVALUATION.md):
//   - per-token residual cosine >= 0.995 at every layer of every prompt;
//   - layer-12 SAE (each width found): mean top-16 Jaccard >= 0.95 over the
//     tokens after BOS, per-prompt FVU difference <= 0.01;
//   - greedy continuations reported (not gated);
// and the steering hook (item G4):
//   - an all-zero plan gives bit-identical taps and tokens to no plan
//     (alpha = 0 takes the unsteered path);
//   - alpha * W_dec[f] at layer 12 moves the layer-12 tap by the vector
//     within 1e-3 relative on every token, and leaves layers below 12
//     bit-identical.
// The prompts are the frozen T1 set (tests/fixtures/prompts_t1.jsonl): the
// first 16 plus the longest, which exceeds the 512-row prefill chunk and
// the 512-position window. Needs GUFO_GEMMASCOPE_MODEL and
// GUFO_GEMMASCOPE_SAE_DIR and a visible gfx1151 device; skips (77) without
// them. GUFO_GEMMASCOPE_REPORT names a JSON file for the numbers.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>

#include "src/chat_template.hpp"
#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/hip/engine_hip.hpp"
#include "src/reference.hpp"
#include "src/sae_catalog.hpp"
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

double Jaccard(const std::vector<Feature>& a, const std::vector<Feature>& b) {
  std::set<std::uint32_t> sa, sb;
  for (const auto& f : a)
    sa.insert(f.id);
  for (const auto& f : b)
    sb.insert(f.id);
  if (sa.empty() && sb.empty())
    return 1.0;
  std::size_t both = 0;
  for (const auto id : sa)
    both += sb.count(id);
  return double(both) / double(sa.size() + sb.size() - both);
}

}  // namespace

int main() {
  std::string why;
  if (!rocm::HipDevicePresent(&why)) {
    std::printf("SKIP  %s\n", why.c_str());
    return 77;
  }
  const auto model = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  const auto sae_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_SAE_DIR");
  auto config = LoadTextConfig(model, &why);
  auto tokenizer = config ? Tokenizer::Load(model, &why) : std::nullopt;
  if (!config || !tokenizer) {
    Expect(false, "the 270M opens (" + why + ")");
    return gemmascope_test::Finish();
  }
  EngineOptions hip_options;
  hip_options.kind = EngineKind::kHip;
  hip_options.max_context = 8192;
  auto hip = rocm::CreateHipEngine(*config, model, hip_options, &why);
  Expect(hip != nullptr, "engine: the HIP engine uploads the 270M (" + why + ")");
  auto cpu = CreateCpuEngine(*config, model, 8, &why);
  Expect(cpu != nullptr, "engine: the CPU reference opens the 270M (" + why + ")");
  if (!hip || !cpu)
    return gemmascope_test::Finish();

  std::vector<Value> prompts;
  {
    std::ifstream in(gemmascope_test::Fixtures() / "prompts_t1.jsonl");
    for (std::string line; std::getline(in, line);)
      if (!line.empty())
        prompts.push_back(gufo::json::parse(line));
  }
  std::vector<std::vector<TokenId>> inputs;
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
  Expect(longest > 512, "prompts: the longest has " + std::to_string(longest) +
                            " tokens, past one chunk and the window");

  const SaeCatalog catalog = SaeCatalog::Scan(sae_dir, nullptr);
  std::vector<std::shared_ptr<const Sae>> saes;
  std::vector<std::string> sae_names;
  for (const auto& e : catalog.entries())
    if (e.name.site == Site::kResidPost && e.name.layer == 12) {
      saes.push_back(catalog.Get(e.name));
      sae_names.push_back(e.name.Folder());
    }
  Expect(!saes.empty(), "saes: layer-12 SAEs found under GUFO_GEMMASCOPE_SAE_DIR");

  const std::size_t d = config->hidden_size;
  std::vector<std::uint32_t> all_layers;
  for (std::uint32_t l = 0; l < config->num_layers; ++l)
    all_layers.push_back(l);

  double min_cos = 1.0;
  std::string worst;
  std::vector<double> jaccard_sum(saes.size(), 0.0);
  std::vector<std::size_t> jaccard_n(saes.size(), 0);
  std::vector<double> fvu_diff(saes.size(), 0.0);
  Value report = Value::object();
  Value rows = Value::array();
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& ids = inputs[i];
    std::map<std::uint32_t, std::vector<float>> want, got;
    cpu->Prefill(ids, all_layers, {}, &want);
    hip->Prefill(ids, all_layers, {}, &got);
    double prompt_min = 1.0;
    for (const std::uint32_t l : all_layers)
      for (std::size_t t = 0; t < ids.size(); ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (std::size_t k = t * d; k < (t + 1) * d; ++k) {
          ab += double(got[l][k]) * want[l][k];
          aa += double(got[l][k]) * got[l][k];
          bb += double(want[l][k]) * want[l][k];
        }
        const double c = ab / std::sqrt(aa * bb);
        if (c < prompt_min)
          prompt_min = c;
        if (c < min_cos) {
          min_cos = c;
          worst = "prompt " + std::to_string(i) + " layer " + std::to_string(l) +
                  " token " + std::to_string(t);
        }
      }
    Value row = Value::object();
    row["tokens"] = ids.size();
    row["min_cos"] = prompt_min;
    std::vector<bool> counted(ids.size(), true);
    counted[0] = false;  // BOS: residual norm ~7.8x the rest at layer 12
    for (std::size_t s = 0; s < saes.size(); ++s) {
      const auto cw = saes[s]->EncodeRows(want[12], ids.size(), 8);
      const auto hw = saes[s]->EncodeRows(got[12], ids.size(), 8);
      for (std::size_t t = 1; t < ids.size(); ++t) {
        jaccard_sum[s] += Jaccard(TopK(cw[t], 16), TopK(hw[t], 16));
        ++jaccard_n[s];
      }
      const auto rc = Reconstruct(*saes[s], want[12], want[12], ids.size(), cw, counted);
      const auto rh = Reconstruct(*saes[s], got[12], got[12], ids.size(), hw, counted);
      if (std::isfinite(rc.fvu) && std::isfinite(rh.fvu))
        fvu_diff[s] = std::max(fvu_diff[s], std::abs(rc.fvu - rh.fvu));
    }
    rows.push_back(std::move(row));
  }
  Expect(min_cos >= 0.995, "parity: residual cosine min " + Sci(min_cos) +
                               " over every layer and token (at " + worst + ")");
  for (std::size_t s = 0; s < saes.size(); ++s) {
    const double mean = jaccard_n[s] ? jaccard_sum[s] / jaccard_n[s] : 0.0;
    Expect(mean >= 0.95, "parity: " + sae_names[s] + " top-16 Jaccard mean " + Sci(mean));
    Expect(fvu_diff[s] <= 0.01,
           "parity: " + sae_names[s] + " per-prompt FVU diff max " + Sci(fvu_diff[s]));
    report[sae_names[s] + ".jaccard_mean"] = mean;
    report[sae_names[s] + ".fvu_diff_max"] = fvu_diff[s];
  }
  report["min_cos"] = min_cos;
  report["prompts"] = std::move(rows);

  // Greedy continuations, reported.
  const TokenId stop[] = {1, 106};
  std::size_t same = 0;
  for (std::size_t i = 0; i < 4 && i < inputs.size(); ++i) {
    const auto a = cpu->GenerateGreedy(inputs[i], 32, stop, {});
    const auto b = hip->GenerateGreedy(inputs[i], 32, stop, {});
    same += a == b;
  }
  std::printf("INFO  greedy continuations equal: %zu/4\n", same);
  report["greedy_equal_of_4"] = same;

  // Steering: alpha = 0 identity and the delta of one decoder row.
  if (!saes.empty()) {
    const auto& ids = inputs[0];
    std::map<std::uint32_t, std::vector<float>> plain, zero, steered;
    hip->Prefill(ids, all_layers, {}, &plain);
    SteerAdd add;
    add.layer = 12;
    add.prompt = true;
    add.vector.assign(d, 0.0F);
    hip->Prefill(ids, all_layers, {add}, &zero);
    Expect(zero == plain, "steering: an all-zero plan gives bit-identical taps");
    const auto row = saes[0]->DecoderRow(7);
    const float alpha = 8.0F;
    for (std::size_t k = 0; k < d; ++k)
      add.vector[k] = alpha * row[k];
    hip->Prefill(ids, all_layers, {add}, &steered);
    bool below = true;
    for (std::uint32_t l = 0; l < 12; ++l)
      below = below && steered[l] == plain[l];
    Expect(below, "steering: layers below 12 are unchanged");
    double worst_rel = 0;
    double vv = 0;
    for (const float v : add.vector)
      vv += double(v) * v;
    for (std::size_t t = 0; t < ids.size(); ++t) {
      double dd = 0;
      for (std::size_t k = 0; k < d; ++k) {
        const double delta =
            double(steered[12][t * d + k]) - plain[12][t * d + k] - add.vector[k];
        dd += delta * delta;
      }
      worst_rel = std::max(worst_rel, std::sqrt(dd / vv));
    }
    Expect(worst_rel <= 1e-3, "steering: the layer-12 tap moves by alpha * W_dec (rel " +
                                  Sci(worst_rel) + ")");
    const auto a = hip->GenerateGreedy(ids, 16, stop, {});
    const auto b = hip->GenerateGreedy(ids, 16, stop, {SteerAdd{12, false, std::vector<float>(d, 0.0F)}});
    Expect(a == b, "steering: zero generated-row steering keeps the greedy tokens");
    report["steer_rel"] = worst_rel;
  }

  if (const char* path = std::getenv("GUFO_GEMMASCOPE_REPORT"); path && *path) {
    std::ofstream out(path);
    out << report.dump() << "\n";
  }
  return gemmascope_test::Finish();
}
