// SPDX-License-Identifier: MIT
// GPU test (labels gpu;hip;gfx1151): the HIP engine on
// the 27B against a transformers capture (docs/HARDWARE.md, item G3;
// tools/reference/capture_27b.py; the FP32 capture is the reference since
// 2026-12-13, docs/EVALUATION.md T4), on the capture's few short prompts:
//   - per-token residual cosine >= 0.995 at each captured layer;
//   - per 16k SAE of those layers (the catalog's), mean top-16 Jaccard of
//     the HIP residuals' features against the captured residuals' features
//     >= 0.95 over the tokens after BOS, per-prompt FVU difference <= 0.01
//     (tokens whose id is in the capture's masked_ids are left out of FVU);
// G4 at the 27B, on the first prompt, along feature 7 of the layer-31 16k
// small SAE: an all-zero plan gives bit-identical taps; a layer-31 add
// leaves layer 30 bit-identical and moves the layer-31 tap by the added
// vector within 1e-3 relative; a zero generated-row plan keeps the greedy
// tokens.
// reported, not gated: the greedy continuation against the capture's,
// prefill and decode speed, the largest residual magnitude seen, and the
// greedy tokens steered with a vector half the median layer-31 row norm.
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
  // G4: steering at layer 31 (see the header).
  for (std::size_t s = 0; s < sae_names.size(); ++s) {
    if (sae_names[s] != "layer_31_width_16k_l0_small" || records.items().empty())
      continue;
    std::string error;
    const auto sae = Sae::Load(sae_folders[s], &error);
    Expect(sae != nullptr, "steering: " + sae_names[s] + " loads (" + error + ")");
    if (!sae)
      break;
    const auto want_ids = Ints(*records.items()[0].find("token_ids"));
    const std::vector<TokenId> ids(want_ids.begin(), want_ids.end());
    const std::vector<std::uint32_t> steer_taps = {30, 31};
    std::map<std::uint32_t, std::vector<float>> plain, zero, steered;
    hip->Prefill(ids, steer_taps, {}, &plain);
    SteerAdd add{31, true, std::vector<float>(d, 0.0F)};
    hip->Prefill(ids, steer_taps, {add}, &zero);
    Expect(zero == plain, "steering: an all-zero plan gives bit-identical taps");
    const auto row = sae->DecoderRow(7);
    double row_norm = 0;
    for (const float v : row)
      row_norm += double(v) * v;
    row_norm = std::sqrt(row_norm);
    std::vector<double> norms;
    for (std::size_t t = 1; t < ids.size(); ++t) {
      double nn = 0;
      for (std::size_t k = t * d; k < (t + 1) * d; ++k)
        nn += double(plain[31][k]) * plain[31][k];
      norms.push_back(std::sqrt(nn));
    }
    std::sort(norms.begin(), norms.end());
    const double median = norms[norms.size() / 2];
    const double alpha = 0.5 * median / row_norm;
    for (std::size_t k = 0; k < d; ++k)
      add.vector[k] = static_cast<float>(alpha * row[k]);
    hip->Prefill(ids, steer_taps, {add}, &steered);
    Expect(steered[30] == plain[30], "steering: layer 30 is unchanged by a layer-31 add");
    double vv = 0, worst_rel = 0;
    for (const float v : add.vector)
      vv += double(v) * v;
    for (std::size_t t = 0; t < ids.size(); ++t) {
      double dd = 0;
      for (std::size_t k = 0; k < d; ++k) {
        const double delta =
            double(steered[31][t * d + k]) - plain[31][t * d + k] - add.vector[k];
        dd += delta * delta;
      }
      worst_rel = std::max(worst_rel, std::sqrt(dd / vv));
    }
    Expect(worst_rel <= 1e-3, "steering: the layer-31 tap moves by alpha * W_dec (rel " +
                                  Sci(worst_rel) + ")");
    const TokenId stop[] = {1, 106};
    const auto a = hip->GenerateGreedy(ids, 16, stop, {});
    const auto b =
        hip->GenerateGreedy(ids, 16, stop, {SteerAdd{31, false, std::vector<float>(d, 0.0F)}});
    Expect(a == b, "steering: a zero generated-row plan keeps the greedy tokens");
    const auto c = hip->GenerateGreedy(ids, 16, stop, {add});
    std::size_t same = 0;
    while (same < a.size() && same < c.size() && a[same] == c[same])
      ++same;
    std::string plain_ids, steered_ids;
    Value plain_list = Value::array(), steered_list = Value::array();
    for (const auto id : a) {
      plain_ids += " " + std::to_string(id);
      plain_list.push_back(static_cast<std::int64_t>(id));
    }
    for (const auto id : c) {
      steered_ids += " " + std::to_string(id);
      steered_list.push_back(static_cast<std::int64_t>(id));
    }
    std::printf("INFO  steering: |W_dec[7]| %.4g, median layer-31 row norm %.4g, alpha %.4g\n",
                row_norm, median, alpha);
    std::printf("INFO  steering: greedy unsteered:%s\n", plain_ids.c_str());
    std::printf("INFO  steering: greedy steered:  %s (first %zu tokens equal)\n",
                steered_ids.c_str(), same);
    Value steer = Value::object();
    steer["sae"] = sae_names[s];
    steer["feature"] = 7;
    steer["decoder_row_norm"] = row_norm;
    steer["median_row_norm_layer31"] = median;
    steer["alpha"] = alpha;
    steer["tap_rel"] = worst_rel;
    steer["greedy_unsteered"] = std::move(plain_list);
    steer["greedy_steered"] = std::move(steered_list);
    steer["greedy_equal_prefix"] = same;
    report["steering"] = std::move(steer);
    break;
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
