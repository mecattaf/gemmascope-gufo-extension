// SPDX-License-Identifier: MIT
// GPU test (labels gpu;hip;gfx1151): the HIP engine on
// the 27B against a transformers BF16 capture (docs/HARDWARE.md, item G3;
// tools/reference/capture_27b.py), on the capture's few short prompts:
//   - per-token residual cosine >= 0.995 at each captured layer;
//   - per 16k SAE of those layers (the catalog's), mean top-16 Jaccard of
//     the HIP residuals' features against the captured residuals' features
//     >= 0.95 over the tokens after BOS, per-prompt FVU difference <= 0.01
//     (tokens whose id is in the capture's masked_ids are left out of FVU);
// reported, not gated: the greedy continuation against the capture's,
// prefill and decode speed, the largest residual magnitude seen.
// Needs GUFO_GEMMASCOPE_MODEL (the 27B folder), GUFO_GEMMASCOPE_SAE_DIR (the
// folder holding resid_post/) and GUFO_GEMMASCOPE_CAPTURES (capture_27b.py's
// output) and a gfx1151 device; skips (77) without them.
// GUFO_GEMMASCOPE_REPORT names a JSON file for the numbers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <set>

#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/hip/engine_hip.hpp"
#include "src/sae_catalog.hpp"
#include "src/tensor_source.hpp"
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

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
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
  const auto captures_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_CAPTURES");
  auto config = LoadTextConfig(model, &why);
  Expect(config.has_value() && config->hidden_size == 5376 && config->num_layers == 62,
         "the 27B config opens (" + why + ")");
  if (!config)
    return gemmascope_test::Finish();

  const Value captures = gemmascope_test::ReadJson(captures_dir / "captures.json");
  auto residuals = OpenSafetensorsFile(captures_dir / "residuals.safetensors", &why);
  Expect(residuals != nullptr, "captures: residuals.safetensors opens (" + why + ")");
  if (!residuals)
    return gemmascope_test::Finish();
  const Value& meta = *captures.find("meta");
  const Value& records = *captures.find("prompts");
  std::vector<std::uint32_t> layers;
  for (const auto l : Ints(*meta.find("layers")))
    layers.push_back(static_cast<std::uint32_t>(l));
  std::set<std::int64_t> masked;
  for (const auto id : Ints(*meta.find("masked_ids")))
    masked.insert(id);
  Expect(masked == std::set<std::int64_t>({0, 1, 2, 106}),
         "captures: the masked ids are {0, 1, 2, 106}");

  const auto t_load = std::chrono::steady_clock::now();
  EngineOptions options;
  options.kind = EngineKind::kHip;
  options.max_context = 8192;
  auto hip = rocm::CreateHipEngine(*config, model, options, &why);
  const double load_seconds = Seconds(t_load);
  Expect(hip != nullptr, "engine: the HIP engine uploads the 27B in " + Sci(load_seconds) +
                             " s (" + why + ")");
  if (!hip)
    return gemmascope_test::Finish();

  // The SAEs are read one at a time after the engine is released (below),
  // so their 0.7 GB each do not add to the device weights in this
  // unified-memory host's peak.
  const SaeCatalog catalog = SaeCatalog::Scan(sae_dir, nullptr, &*config);
  std::vector<std::filesystem::path> sae_folders;
  std::vector<std::string> sae_names;
  std::vector<std::uint32_t> sae_layers;
  for (const Value& v : meta.find("sae_names")->items()) {
    const auto name = ParseSaeFolder("resid_post/" + v.str());
    const CatalogEntry* entry = name ? catalog.Find(*name) : nullptr;
    Expect(entry != nullptr, "saes: " + v.str() + " is in the catalog");
    if (!entry)
      continue;
    sae_folders.push_back(entry->folder);
    sae_names.push_back(v.str());
    sae_layers.push_back(name->layer);
  }

  const std::size_t d = config->hidden_size;
  Value report = Value::object();
  report["load_seconds"] = load_seconds;
  double min_cos = 1.0;
  std::string worst;
  double max_abs = 0;
  std::vector<double> jaccard_sum(sae_names.size(), 0.0);
  std::vector<std::size_t> jaccard_n(sae_names.size(), 0);
  std::vector<double> fvu_diff(sae_names.size(), 0.0);
  // Per prompt: the captured and the HIP residuals of every captured layer,
  // and which tokens the aggregates count.
  struct Taps {
    std::size_t n{0};
    std::map<std::uint32_t, std::vector<float>> want, got;
    std::vector<bool> counted;
  };
  std::vector<Taps> taps(records.size());
  std::vector<Value> row_values(records.size());
  Value rows = Value::array();
  std::size_t total_tokens = 0;
  double total_prefill = 0;
  for (std::size_t i = 0; i < records.size(); ++i) {
    const Value& r = records.items()[i];
    const auto want_ids = Ints(*r.find("token_ids"));
    const std::vector<TokenId> ids(want_ids.begin(), want_ids.end());
    const std::size_t n = ids.size();
    std::map<std::uint32_t, std::vector<float>> got;
    const auto tp = std::chrono::steady_clock::now();
    try {
      hip->Prefill(ids, layers, {}, &got);
    } catch (const std::exception& e) {
      Expect(false, "prefill of " + r.member_str("name") + " failed: " + e.what());
      continue;
    }
    const double prefill_seconds = Seconds(tp);
    total_tokens += n;
    total_prefill += prefill_seconds;
    std::map<std::uint32_t, std::vector<float>> want;
    double prompt_min = 1.0;
    for (const std::uint32_t l : layers) {
      want[l].resize(n * d);
      residuals->Read("p" + std::to_string(i) + ".layer" + std::to_string(l), 0, want[l]);
      for (const float v : got[l])
        max_abs = std::max(max_abs, std::abs(double(v)));
      for (std::size_t t = 0; t < n; ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (std::size_t k = t * d; k < (t + 1) * d; ++k) {
          ab += double(got[l][k]) * want[l][k];
          aa += double(got[l][k]) * got[l][k];
          bb += double(want[l][k]) * want[l][k];
        }
        const double c = ab / std::sqrt(aa * bb);
        prompt_min = std::min(prompt_min, c);
        if (c < min_cos) {
          min_cos = c;
          worst = r.member_str("name") + " layer " + std::to_string(l) + " token " + std::to_string(t);
        }
      }
    }
    std::vector<bool> counted(n);
    for (std::size_t t = 0; t < n; ++t)
      counted[t] = masked.count(want_ids[t]) == 0;
    Value row = Value::object();
    row["name"] = r.member_str("name");
    row["tokens"] = n;
    row["prefill_seconds"] = prefill_seconds;
    row["min_cos"] = prompt_min;
    taps[i].n = n;
    taps[i].want = std::move(want);
    taps[i].got = std::move(got);
    taps[i].counted = std::move(counted);
    // Greedy continuation against the capture's (reported).
    if (const Value* greedy = r.find("greedy")) {
      const auto want_new = Ints(*greedy->find("ids"));
      const TokenId stop[] = {1, 106};
      const auto td = std::chrono::steady_clock::now();
      const auto got_new = hip->GenerateGreedy(ids, want_new.size(), stop, {});
      const double decode_seconds = Seconds(td);
      std::size_t common = 0;
      while (common < got_new.size() && common < want_new.size() &&
             got_new[common] == want_new[common])
        ++common;
      std::printf("INFO  %s greedy: %zu of %zu tokens equal to the capture's prefix; %zu generated in %.2f s\n",
                  r.member_str("name").c_str(), common, want_new.size(), got_new.size(),
                  decode_seconds);
      row["greedy_prefix_equal"] = common;
      row["greedy_capture_tokens"] = want_new.size();
      row["greedy_generated"] = got_new.size();
      row["greedy_seconds_incl_prefill"] = decode_seconds;
    }
    row_values[i] = std::move(row);
  }
  // The device weights go before the SAEs are read.
  hip.reset();
  for (std::size_t s = 0; s < sae_names.size(); ++s) {
    std::string error;
    const auto sae = Sae::Load(sae_folders[s], &error);
    Expect(sae != nullptr, "saes: " + sae_names[s] + " loads (" + error + ")");
    if (!sae)
      continue;
    const std::uint32_t l = sae_layers[s];
    for (std::size_t i = 0; i < taps.size(); ++i) {
      Taps& tp = taps[i];
      if (tp.n == 0)
        continue;
      const auto cw = sae->EncodeRows(tp.want[l], tp.n, 8);
      const auto hw = sae->EncodeRows(tp.got[l], tp.n, 8);
      for (std::size_t t = 1; t < tp.n; ++t) {
        jaccard_sum[s] += Jaccard(TopK(cw[t], 16), TopK(hw[t], 16));
        ++jaccard_n[s];
      }
      const auto rc = Reconstruct(*sae, tp.want[l], tp.want[l], tp.n, cw, tp.counted);
      const auto rh = Reconstruct(*sae, tp.got[l], tp.got[l], tp.n, hw, tp.counted);
      if (std::isfinite(rc.fvu) && std::isfinite(rh.fvu)) {
        fvu_diff[s] = std::max(fvu_diff[s], std::abs(rc.fvu - rh.fvu));
        row_values[i][sae_names[s] + ".fvu_capture"] = rc.fvu;
        row_values[i][sae_names[s] + ".fvu_hip"] = rh.fvu;
      }
    }
  }
  for (std::size_t i = 0; i < records.size(); ++i)
    if (taps[i].n != 0)
      rows.push_back(std::move(row_values[i]));
  Expect(min_cos >= 0.995, "parity: residual cosine min " + Sci(min_cos) +
                               " over the captured layers and tokens (at " + worst + ")");
  for (std::size_t s = 0; s < sae_names.size(); ++s) {
    const double mean = jaccard_n[s] ? jaccard_sum[s] / jaccard_n[s] : 0.0;
    Expect(mean >= 0.95, "parity: " + sae_names[s] + " top-16 Jaccard mean " + Sci(mean));
    Expect(fvu_diff[s] <= 0.01,
           "parity: " + sae_names[s] + " per-prompt FVU diff max " + Sci(fvu_diff[s]));
    report[sae_names[s] + ".jaccard_mean"] = mean;
    report[sae_names[s] + ".fvu_diff_max"] = fvu_diff[s];
  }
  std::printf("INFO  largest |residual| at the captured layers: %.1f (binary16 max 65504)\n", max_abs);
  std::printf("INFO  prefill %zu tokens in %.2f s over the prompts\n", total_tokens, total_prefill);
  report["min_cos"] = min_cos;
  report["max_abs_residual"] = max_abs;
  report["prefill_tokens"] = total_tokens;
  report["prefill_seconds_total"] = total_prefill;
  report["prompts"] = std::move(rows);
  if (const char* path = std::getenv("GUFO_GEMMASCOPE_REPORT"); path && *path) {
    std::ofstream out(path);
    out << report.dump() << "\n";
  }
  return gemmascope_test::Finish();
}
