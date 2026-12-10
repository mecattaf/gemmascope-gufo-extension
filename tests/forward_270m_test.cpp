// SPDX-License-Identifier: MIT
// T1 gates of the CPU reference forward on the 270M tier against the
// transformers FP32 captures of tools/reference/capture_270m.py
// (docs/EVALUATION.md):
//   - token ids from our template and tokenizer equal the captured ids
//     (hard gate, 64/64 prompts);
//   - per-token residual cosine >= 0.999 at the SAE layer (12) on every token
//     of every prompt; every layer is reported (and gated the same way);
//   - our layer-12 residuals through the C++ SAE: mean top-16 Jaccard >= 0.99
//     against the numpy reference (near-threshold ids excluded), per-prompt
//     FVU within 0.005, per-prompt mean L0 within 2%;
//   - argmax of every row of the prompts of at most 64 tokens equals the
//     captured argmax (1,190 rows), and the 11 greedy continuations equal
//     transformers generate token for token. Both were measured at 100% and
//     are gated there: the reference is deterministic (fixed reduction
//     order, no FMA contraction), so a lost row is a regression to explain.
// Needs GUFO_GEMMASCOPE_MODEL, GUFO_GEMMASCOPE_SAE_DIR and
// GUFO_GEMMASCOPE_CAPTURES; skips (77) without them. Optional:
// GUFO_GEMMASCOPE_REPORT (write the numbers as JSON there) and
// GUFO_GEMMASCOPE_THREADS (default 8).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <set>

#include "src/chat_template.hpp"
#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/reference.hpp"
#include "src/sae_catalog.hpp"
#include "src/tensor_source.hpp"
#include "src/tokenizer.hpp"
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

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

struct LayerStats {
  double min_cos{1.0};
  double sum_cos{0.0};
  std::size_t tokens{0};
  std::size_t below{0};  ///< tokens under 0.999
  std::string worst_prompt;
  std::size_t worst_token{0};
  double max_rel{0.0};  ///< max ||ours - ref|| / ||ref||
};

struct SaeStats {
  double jaccard_sum{0.0};
  double jaccard_min{1.0};
  std::size_t tokens{0};
  std::size_t jaccard_below{0};  ///< tokens with Jaccard < 0.99
  std::size_t set_differs{0};    ///< active sets differ outside near ids
  double max_fvu_diff{0.0};
  std::string max_fvu_prompt;
  double max_l0_rel{0.0};
  std::string max_l0_prompt;
};

}  // namespace

int main() {
  const auto model = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  const auto sae_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_SAE_DIR");
  const auto captures_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_CAPTURES");
  unsigned threads = 8;
  if (const char* t = std::getenv("GUFO_GEMMASCOPE_THREADS"); t && *t)
    threads = static_cast<unsigned>(std::max(1, std::atoi(t)));
  const auto started = std::chrono::steady_clock::now();

  std::string error;
  const auto config = LoadTextConfig(model, &error);
  auto tokenizer = Tokenizer::Load(model, &error);
  Expect(config && tokenizer, "config and tokenizer load (" + error + ")");
  if (!config || !tokenizer)
    return gemmascope_test::Finish();
  auto source = OpenSafetensorsFolder(model, &error);
  Expect(source != nullptr, "source: model.safetensors opens (" + error + ")");
  if (!source)
    return gemmascope_test::Finish();
  auto t0 = std::chrono::steady_clock::now();
  auto weights = Gemma3Weights::Load(*config, *source, &error);
  const double load_seconds = Seconds(t0);
  Expect(weights.has_value(), "weights: 270M loads as float32 in " +
                                  Sci(load_seconds) + " s (" + error + ")");
  if (!weights)
    return gemmascope_test::Finish();

  const Value captures = gemmascope_test::ReadJson(captures_dir / "captures.json");
  auto residuals = OpenSafetensorsFile(captures_dir / "residuals.safetensors", &error);
  Expect(residuals != nullptr, "captures: residuals.safetensors opens (" + error + ")");
  if (!residuals)
    return gemmascope_test::Finish();
  std::vector<Value> prompts;
  {
    std::ifstream in(gemmascope_test::Fixtures() / "prompts_t1.jsonl");
    std::string line;
    while (std::getline(in, line))
      if (!line.empty())
        prompts.push_back(gufo::json::parse(line));
  }
  const Value& records = *captures.find("prompts");
  const Value& meta = *captures.find("meta");
  const auto sae_layer = static_cast<std::uint32_t>(meta.member_size("sae_layer"));
  std::set<std::int64_t> masked;
  for (const auto id : Ints(*meta.find("masked_ids")))
    masked.insert(id);
  std::vector<std::string> sae_names;
  for (const Value& v : meta.find("sae_names")->items())
    sae_names.push_back(v.str());
  const SaeCatalog catalog = SaeCatalog::Scan(sae_dir, nullptr);
  std::vector<std::shared_ptr<const Sae>> saes;
  for (const auto& name : sae_names)
    saes.push_back(catalog.Get(*ParseSaeFolder("resid_post/" + name)));

  const std::size_t d = config->hidden_size;
  const std::uint32_t layers = config->num_layers;
  const std::size_t vocab = config->vocab_size;
  std::vector<std::uint32_t> all_layers;
  for (std::uint32_t l = 0; l < layers; ++l)
    all_layers.push_back(l);

  Gemma3Reference ref(*weights, threads);
  std::vector<LayerStats> layer_stats(layers);
  std::vector<SaeStats> sae_stats(saes.size());
  std::size_t ids_equal = 0, argmax_rows = 0, argmax_equal = 0, longest = 0;
  Value per_prompt = Value::array();
  t0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < records.size() && i < prompts.size(); ++i) {
    const Value& r = records.items()[i];
    const Value& p = prompts[i];
    const std::string name = r.member_str("name");
    const auto want_ids = Ints(*r.find("token_ids"));
    const auto ids = tokenizer->Encode(
        RenderChat(Messages(*p.find("messages")), p.find("add_generation_prompt")->as_bool()),
        false);
    if (std::vector<std::int64_t>(ids.begin(), ids.end()) == want_ids)
      ++ids_equal;
    else
      Expect(false, "token ids of " + name + " differ");
    const std::size_t n = want_ids.size();
    longest = std::max(longest, n);
    std::vector<TokenId> input(want_ids.begin(), want_ids.end());

    ref.Reset();
    std::map<std::uint32_t, std::vector<float>> taps;
    std::vector<float> logits;
    const bool with_logits = n <= 64;
    const auto tp = std::chrono::steady_clock::now();
    ref.Forward(input, {}, all_layers, &taps,
                with_logits ? Gemma3Reference::Logits::kAll : Gemma3Reference::Logits::kNone,
                &logits);
    const double forward_seconds = Seconds(tp);

    Value row = Value::object();
    row["name"] = name;
    row["tokens"] = n;
    row["forward_seconds"] = forward_seconds;
    Value cos_min = Value::array();
    for (std::uint32_t l = 0; l < layers; ++l) {
      std::vector<float> want(n * d);
      residuals->Read("p" + std::to_string(i) + ".layer" + std::to_string(l), 0, want);
      const std::vector<float>& got = taps[l];
      LayerStats& s = layer_stats[l];
      double prompt_min = 1.0;
      for (std::size_t t = 0; t < n; ++t) {
        double ab = 0, aa = 0, bb = 0, dd = 0;
        for (std::size_t k = t * d; k < (t + 1) * d; ++k) {
          ab += double(got[k]) * want[k];
          aa += double(got[k]) * got[k];
          bb += double(want[k]) * want[k];
          dd += (double(got[k]) - want[k]) * (double(got[k]) - want[k]);
        }
        const double c = ab / std::sqrt(aa * bb);
        s.sum_cos += c;
        ++s.tokens;
        if (c < 0.999)
          ++s.below;
        if (c < s.min_cos) {
          s.min_cos = c;
          s.worst_prompt = name;
          s.worst_token = t;
        }
        s.max_rel = std::max(s.max_rel, std::sqrt(dd / bb));
        prompt_min = std::min(prompt_min, c);
      }
      cos_min.push_back(prompt_min);
    }
    row["layer_cos_min"] = std::move(cos_min);

    if (with_logits) {
      const auto want_argmax = Ints(*r.find("argmax"));
      for (std::size_t t = 0; t < n; ++t) {
        ++argmax_rows;
        argmax_equal +=
            Argmax(std::span<const float>(logits.data() + t * vocab, vocab)) == want_argmax[t];
      }
    }

    // SAEs on our layer-12 residuals vs the numpy reference on theirs.
    const std::vector<float>& x = taps[sae_layer];
    std::vector<bool> counted(n);
    for (std::size_t t = 0; t < n; ++t)
      counted[t] = masked.count(want_ids[t]) == 0;
    Value sae_row = Value::object();
    for (std::size_t s = 0; s < saes.size(); ++s) {
      const auto codes = saes[s]->EncodeRows(x, n, threads);
      const Value& sref = *r.find("sae")->find(sae_names[s]);
      SaeStats& st = sae_stats[s];
      for (std::size_t t = 0; t < n; ++t) {
        const Value& tok = sref.find("tokens")->items()[t];
        const auto near_list = Ints(*tok.find("near"));
        const std::set<std::int64_t> near(near_list.begin(), near_list.end());
        std::set<std::int64_t> a, b, got_set, want_set;
        for (const Feature& f : TopK(codes[t], 16))
          if (!near.count(f.id))
            a.insert(f.id);
        for (const auto id : Ints(*tok.find("top16")))
          if (!near.count(id))
            b.insert(id);
        std::size_t inter = 0;
        for (const auto id : a)
          inter += b.count(id);
        const std::size_t uni = a.size() + b.size() - inter;
        const double j = uni == 0 ? 1.0 : double(inter) / double(uni);
        st.jaccard_sum += j;
        st.jaccard_min = std::min(st.jaccard_min, j);
        st.jaccard_below += j < 0.99;
        ++st.tokens;
        for (const Feature& f : codes[t])
          if (!near.count(f.id))
            got_set.insert(f.id);
        for (const auto id : Ints(*tok.find("ids")))
          if (!near.count(id))
            want_set.insert(id);
        st.set_differs += got_set != want_set;
      }
      const Reconstruction rec = Reconstruct(*saes[s], x, x, n, codes, counted);
      Value one = Value::object();
      if (const Value* fvu = sref.find("fvu"); fvu && fvu->is_number()) {
        const double diff = std::fabs(rec.fvu - fvu->as_double());
        one["fvu"] = rec.fvu;
        one["fvu_ref"] = fvu->as_double();
        if (diff > st.max_fvu_diff) {
          st.max_fvu_diff = diff;
          st.max_fvu_prompt = name;
        }
      }
      if (const Value* l0 = sref.find("l0_mean"); l0 && l0->is_number() && l0->as_double() > 0) {
        const double rel = std::fabs(rec.l0_mean - l0->as_double()) / l0->as_double();
        one["l0_mean"] = rec.l0_mean;
        one["l0_mean_ref"] = l0->as_double();
        if (rel > st.max_l0_rel) {
          st.max_l0_rel = rel;
          st.max_l0_prompt = name;
        }
      }
      sae_row[sae_names[s]] = std::move(one);
    }
    row["sae"] = std::move(sae_row);
    per_prompt.push_back(std::move(row));
    std::printf("INFO  %-18s %5zu tokens  %.2f s  layer-%u min cos %.6f\n", name.c_str(), n,
                forward_seconds, sae_layer,
                per_prompt.items().back().find("layer_cos_min")->items()[sae_layer].as_double());
    std::fflush(stdout);
  }
  const double forward_total = Seconds(t0);

  Expect(ids_equal == records.size() && records.size() == 64,
         "token ids: " + std::to_string(ids_equal) + "/" + std::to_string(records.size()) +
             " prompts equal the reference (hard gate)");
  Expect(longest > config->sliding_window,
         "a prompt crosses the " + std::to_string(config->sliding_window) +
             "-token sliding window (" + std::to_string(longest) + " tokens)");
  Value layer_report = Value::array();
  for (std::uint32_t l = 0; l < layers; ++l) {
    const LayerStats& s = layer_stats[l];
    const std::string line = "layer " + std::to_string(l) + " residual cosine over " +
                             std::to_string(s.tokens) + " tokens: min " + Sci(s.min_cos) +
                             " (" + s.worst_prompt + " token " + std::to_string(s.worst_token) +
                             "), mean " + Sci(s.sum_cos / double(s.tokens)) + ", " +
                             std::to_string(s.below) + " below 0.999, max rel err " +
                             Sci(s.max_rel);
    Expect(s.min_cos >= 0.999, (l == sae_layer ? "[SAE layer] " : "") + line);
    Value one = Value::object();
    one["layer"] = static_cast<std::size_t>(l);
    one["min_cos"] = s.min_cos;
    one["mean_cos"] = s.sum_cos / double(s.tokens);
    one["below_0_999"] = s.below;
    one["worst"] = s.worst_prompt + "#" + std::to_string(s.worst_token);
    one["max_rel_err"] = s.max_rel;
    layer_report.push_back(std::move(one));
  }
  Value sae_report = Value::object();
  for (std::size_t s = 0; s < saes.size(); ++s) {
    const SaeStats& st = sae_stats[s];
    const double mean_j = st.jaccard_sum / double(st.tokens);
    const std::string label = sae_names[s] + " on our layer-" + std::to_string(sae_layer) +
                              " residuals, " + std::to_string(st.tokens) + " tokens: ";
    Expect(mean_j >= 0.99, label + "top-16 Jaccard mean " + Sci(mean_j) + " (min " +
                               Sci(st.jaccard_min) + ", " + std::to_string(st.jaccard_below) +
                               " tokens below 0.99)");
    Expect(st.max_fvu_diff <= 0.005, label + "per-prompt FVU max abs diff " +
                                         Sci(st.max_fvu_diff) + " (" + st.max_fvu_prompt + ")");
    Expect(st.max_l0_rel <= 0.02, label + "per-prompt mean L0 max rel diff " +
                                      Sci(st.max_l0_rel) + " (" + st.max_l0_prompt + ")");
    std::printf("INFO  %s%zu tokens with another active set (near-threshold ids excluded)\n",
                label.c_str(), st.set_differs);
    Value one = Value::object();
    one["tokens"] = st.tokens;
    one["top16_jaccard_mean"] = mean_j;
    one["top16_jaccard_min"] = st.jaccard_min;
    one["tokens_jaccard_below_0_99"] = st.jaccard_below;
    one["tokens_active_set_differs"] = st.set_differs;
    one["fvu_max_abs_diff"] = st.max_fvu_diff;
    one["fvu_max_abs_diff_prompt"] = st.max_fvu_prompt;
    one["l0_mean_max_rel_diff"] = st.max_l0_rel;
    one["l0_mean_max_rel_diff_prompt"] = st.max_l0_prompt;
    sae_report[sae_names[s]] = std::move(one);
  }
  Expect(argmax_rows > 0 && argmax_equal == argmax_rows,
         "logits: argmax equal on " + std::to_string(argmax_equal) + "/" +
             std::to_string(argmax_rows) + " rows of prompts with at most 64 tokens");

  // Greedy continuations through the engine, as the provider runs them.
  Value greedy_report = Value::array();
  std::size_t greedy_total = 0, greedy_equal = 0;
  {
    auto engine = CreateCpuEngine(*config, model, threads, &error);
    Expect(engine != nullptr, "engine: CreateEngine opens the 270M (" + error + ")");
    const TokenId stop[] = {1, 106};
    for (std::size_t i = 0; engine && i < records.size(); ++i) {
      const Value& r = records.items()[i];
      const Value* greedy = r.find("greedy");
      if (!greedy || greedy->is_null())
        continue;
      const auto want = Ints(*greedy->find("ids"));
      const auto ids = Ints(*r.find("token_ids"));
      const std::vector<TokenId> prompt(ids.begin(), ids.end());
      const auto got = engine->GenerateGreedy(prompt, greedy->member_size("max_new_tokens"),
                                              stop, {});
      std::size_t same = 0;
      while (same < got.size() && same < want.size() && got[same] == want[same])
        ++same;
      const bool equal = std::vector<std::int64_t>(got.begin(), got.end()) == want;
      ++greedy_total;
      greedy_equal += equal;
      Value one = Value::object();
      one["name"] = r.member_str("name");
      one["equal"] = equal;
      one["common_prefix"] = same;
      one["reference_tokens"] = want.size();
      one["tokens"] = got.size();
      one["text"] = tokenizer->Decode(got, true);
      greedy_report.push_back(std::move(one));
      std::printf("INFO  greedy %-16s %s (common prefix %zu of %zu)\n",
                  r.member_str("name").c_str(), equal ? "equal" : "DIFFERS", same, want.size());
    }
  }
  Expect(greedy_total == 11 && greedy_equal == greedy_total,
         "greedy: " + std::to_string(greedy_equal) + "/" + std::to_string(greedy_total) +
             " continuations equal transformers generate (11 captured)");

  if (const char* path = std::getenv("GUFO_GEMMASCOPE_REPORT"); path && *path) {
    Value report = Value::object();
    report["test"] = "gemmascope.forward_270m";
    report["threads"] = static_cast<std::size_t>(threads);
    report["load_seconds"] = load_seconds;
    report["forward_seconds_total"] = forward_total;
    report["seconds_total"] = Seconds(started);
    report["prompts"] = records.size();
    report["token_ids_equal"] = ids_equal;
    report["longest_prompt"] = longest;
    report["layers"] = std::move(layer_report);
    report["saes"] = std::move(sae_report);
    report["argmax_rows"] = argmax_rows;
    report["argmax_equal"] = argmax_equal;
    report["greedy_equal"] = greedy_equal;
    report["greedy_total"] = greedy_total;
    report["greedy"] = std::move(greedy_report);
    report["per_prompt"] = std::move(per_prompt);
    std::ofstream(path) << report.dump() << "\n";
  }
  return gemmascope_test::Finish();
}
