// SPDX-License-Identifier: MIT
// The scalar Gemma 3 reference on a tiny random model against transformers
// 5.17.0 FP32 (tools/reference/tiny_gemma3.py; no real weights needed):
// residuals after every layer, logits, greedy tokens, and steering through a
// forward hook. Also: chunked prefill and thread count give bit-identical
// results, alpha = 0 steering is the identity, a steering add changes the
// tapped residual by exactly the vector, both apply_to kinds at one layer
// are applied as SteerByLayer gives them (prompt rows the "all" vector,
// generated rows the sum rounded once, a cancelling pair dropped), the size
// guard refuses the 27B config before reading, and the loader names a wrong
// tensor shape.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/reference.hpp"
#include "src/tensor_source.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gemmascope_test::Sci;
using gufo::json::Value;

namespace {

std::vector<float> Tensor(const TensorSource& source, const std::string& name) {
  const TensorInfo* info = source.Find(name);
  if (!info) {
    std::fprintf(stderr, "fixture lacks %s\n", name.c_str());
    std::exit(1);
  }
  std::vector<float> out(static_cast<std::size_t>(info->Elements()));
  source.Read(name, 0, out);
  return out;
}

std::vector<TokenId> Ids(const Value& list) {
  std::vector<TokenId> out;
  for (const Value& v : list.items())
    out.push_back(static_cast<TokenId>(v.as_double()));
  return out;
}

struct Diff {
  double min_cos{1.0};
  double max_rel{0.0};  ///< max over rows of ||a - b|| / ||b||
};

Diff Compare(const std::vector<float>& a, const std::vector<float>& b,
             std::size_t width) {
  Diff out;
  if (a.size() != b.size() || width == 0 || a.size() % width != 0) {
    out.min_cos = -2.0;
    out.max_rel = INFINITY;
    return out;
  }
  for (std::size_t r = 0; r < a.size() / width; ++r) {
    double ab = 0, aa = 0, bb = 0, dd = 0;
    for (std::size_t i = r * width; i < (r + 1) * width; ++i) {
      ab += double(a[i]) * b[i];
      aa += double(a[i]) * a[i];
      bb += double(b[i]) * b[i];
      dd += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    }
    out.min_cos = std::min(out.min_cos, ab / std::sqrt(aa * bb));
    out.max_rel = std::max(out.max_rel, std::sqrt(dd / bb));
  }
  return out;
}

/// Greedy decoding on the reference itself, the loop of
/// CpuReferenceEngine::GenerateGreedy with explicit adds: `prompt_adds` on
/// the prompt rows, `generated_adds` on each generated row (an add here is
/// never dropped, and two adds at one layer are two float32 additions).
/// `logits` receives the last row's logits.
std::vector<TokenId> ReferenceGreedy(
    Gemma3Reference& ref, std::span<const TokenId> prompt, std::size_t max_tokens,
    std::span<const TokenId> stop, std::span<const Gemma3Reference::Add> prompt_adds,
    std::span<const Gemma3Reference::Add> generated_adds, std::vector<float>* logits) {
  std::vector<TokenId> out;
  ref.Reset();
  ref.Forward(prompt, prompt_adds, {}, nullptr, Gemma3Reference::Logits::kLast, logits);
  for (;;) {
    const TokenId next = Argmax(*logits);
    out.push_back(next);
    if (std::find(stop.begin(), stop.end(), next) != stop.end() ||
        out.size() >= max_tokens)
      break;
    const TokenId one[] = {next};
    ref.Forward(one, generated_adds, {}, nullptr, Gemma3Reference::Logits::kLast, logits);
  }
  return out;
}

std::string IdsText(const std::vector<TokenId>& ids) {
  std::string out;
  for (const TokenId id : ids)
    out += (out.empty() ? "" : " ") + std::to_string(id);
  return out;
}

}  // namespace

int main() {
  const auto dir = gemmascope_test::Fixtures() / "tiny_gemma3";
  std::string error;
  const auto config = LoadTextConfig(dir, &error);
  Expect(config.has_value(), "config: the transformers 5 config.json parses");
  if (!config)
    return gemmascope_test::Finish();
  Expect(config->rope_full.type == "linear" && config->rope_full.factor == 8.0 &&
             config->rope_sliding.theta == 10000.0 && !config->IsSliding(2) &&
             config->IsSliding(3) && config->sliding_window == 6,
         "config: linear x8 global RoPE, local base 1e4, layer 2 global, window 6");
  auto source = OpenSafetensorsFolder(dir, &error);
  Expect(source != nullptr, "source: model.safetensors opens (" + error + ")");
  auto expected = OpenSafetensorsFile(dir / "expected.safetensors", &error);
  Expect(expected != nullptr, "fixture: expected.safetensors opens (" + error + ")");
  if (!source || !expected)
    return gemmascope_test::Finish();
  Expect(source->Find("model.embed_tokens.weight") &&
             source->Find("model.embed_tokens.weight")->type == StoredType::kBF16,
         "source: BF16 embedding as stored");
  auto weights = Gemma3Weights::Load(*config, *source, &error);
  Expect(weights.has_value(), "weights: load and match the config (" + error + ")");
  if (!weights)
    return gemmascope_test::Finish();

  const Value meta = gemmascope_test::ReadJson(dir / "expected.json");
  const auto prompt = Ids(*meta.find("prompt_ids"));
  const std::size_t d = config->hidden_size;
  const std::size_t layers = config->num_layers;
  std::vector<std::uint32_t> all_layers;
  for (std::uint32_t l = 0; l < layers; ++l)
    all_layers.push_back(l);

  // Whole prompt: every layer and every row's logits.
  Gemma3Reference ref(*weights, 4);
  std::map<std::uint32_t, std::vector<float>> taps;
  std::vector<float> logits;
  ref.Forward(prompt, {}, all_layers, &taps, Gemma3Reference::Logits::kAll,
              &logits);
  for (std::uint32_t l = 0; l < layers; ++l) {
    const Diff diff = Compare(taps[l], Tensor(*expected, "layer" + std::to_string(l)), d);
    Expect(diff.min_cos >= 0.999999 && diff.max_rel <= 1e-5,
           "layer " + std::to_string(l) + " residual vs transformers: min cos " +
               Sci(diff.min_cos) + ", max rel err " + Sci(diff.max_rel));
  }
  const auto want_logits = Tensor(*expected, "logits");
  const Diff logit_diff = Compare(logits, want_logits, config->vocab_size);
  std::size_t argmax_equal = 0;
  for (std::size_t r = 0; r < prompt.size(); ++r) {
    const std::span<const float> a(logits.data() + r * config->vocab_size, config->vocab_size);
    const std::span<const float> b(want_logits.data() + r * config->vocab_size,
                                   config->vocab_size);
    argmax_equal += Argmax(a) == Argmax(b);
  }
  Expect(logit_diff.max_rel <= 1e-5 && argmax_equal == prompt.size(),
         "logits vs transformers: max rel err " + Sci(logit_diff.max_rel) +
             ", argmax equal on " + std::to_string(argmax_equal) + "/" +
             std::to_string(prompt.size()) + " rows");

  // Chunked prefill (across the 6-token window) and thread count.
  {
    Gemma3Reference serial(*weights, 1);
    std::map<std::uint32_t, std::vector<float>> part, joined;
    std::vector<float> chunk_logits, all_logits;
    const std::size_t cuts[] = {0, 7, 8, 13, prompt.size()};
    for (std::size_t c = 0; c + 1 < std::size(cuts); ++c) {
      const std::span<const TokenId> piece(prompt.data() + cuts[c], cuts[c + 1] - cuts[c]);
      serial.Forward(piece, {}, all_layers, &part, Gemma3Reference::Logits::kAll,
                     &chunk_logits);
      for (std::uint32_t l = 0; l < layers; ++l)
        joined[l].insert(joined[l].end(), part[l].begin(), part[l].end());
      all_logits.insert(all_logits.end(), chunk_logits.begin(), chunk_logits.end());
    }
    bool same = all_logits == logits;
    for (std::uint32_t l = 0; l < layers; ++l)
      same = same && joined[l] == taps[l];
    Expect(same, "chunked prefill (7+1+5+7 rows, 1 thread) equals one call on 4 threads bit for bit");
  }

  // Greedy and steered greedy through the engine, as the provider runs them.
  auto engine = CreateCpuEngine(*config, dir, 2, &error);
  Expect(engine != nullptr, "engine: CreateEngine opens the tiny model (" + error + ")");
  if (engine) {
    const auto want = Ids(*meta.find("greedy_ids"));
    const auto stop = Ids(*meta.find("stop_ids"));
    const auto got = engine->GenerateGreedy(prompt, want.size(), stop, {});
    Expect(got == want, "greedy: " + std::to_string(want.size()) +
                            " tokens equal transformers generate");

    const auto layer = static_cast<std::uint32_t>(meta.member_size("steer_layer"));
    const auto vector = Tensor(*expected, "steer.vector");
    SteerPlan plan{{layer, true, vector}};
    const auto steered = engine->GenerateGreedy(prompt, want.size(), stop, plan);
    const auto want_steered = Ids(*meta.find("steered_greedy_ids"));
    Expect(steered == want_steered && steered != want,
           "steered greedy (hook adds the vector at layer " + std::to_string(layer) +
               "): equals transformers and differs from unsteered");
    std::map<std::uint32_t, std::vector<float>> steered_taps;
    engine->Prefill(prompt, all_layers, plan, &steered_taps);
    double worst_cos = 1.0, worst_rel = 0.0;
    for (std::uint32_t l = 0; l < layers; ++l) {
      const Diff diff = Compare(steered_taps[l],
                                Tensor(*expected, "steered.layer" + std::to_string(l)), d);
      worst_cos = std::min(worst_cos, diff.min_cos);
      worst_rel = std::max(worst_rel, diff.max_rel);
    }
    Expect(worst_cos >= 0.999999 && worst_rel <= 1e-5,
           "steered residuals vs transformers hook, all layers: min cos " +
               Sci(worst_cos) + ", max rel err " + Sci(worst_rel));

    // Identity. The engines drop a zero sum (SteerByLayer), so a zero plan
    // through the engine takes the unsteered path; the reference applies an
    // explicit all-zero add (not dropped) on prompt and generated rows. Both
    // give the unsteered residuals, logits and tokens exactly.
    {
      const std::vector<float> zeros(d, 0.0F);
      const Gemma3Reference::Add zero_add[] = {{layer, zeros}};
      std::map<std::uint32_t, std::vector<float>> zero_taps;
      std::vector<float> zero_logits, last;
      ref.Reset();
      ref.Forward(prompt, zero_add, all_layers, &zero_taps, Gemma3Reference::Logits::kAll,
                  &zero_logits);
      bool identical = zero_logits == logits &&
                       ReferenceGreedy(ref, prompt, want.size(), stop, zero_add, zero_add,
                                       &last) == got;
      for (std::uint32_t l = 0; l < layers; ++l)
        identical = identical && zero_taps[l] == taps[l];
      Expect(identical, "alpha 0: an explicit zero add in the reference (not dropped) gives "
                        "the unsteered residuals, logits and tokens exactly");
      const SteerPlan zero{{layer, true, zeros}, {layer, false, zeros}};
      std::map<std::uint32_t, std::vector<float>> engine_zero_taps;
      engine->Prefill(prompt, all_layers, zero, &engine_zero_taps);
      identical = engine->GenerateGreedy(prompt, want.size(), stop, zero) == got;
      for (std::uint32_t l = 0; l < layers; ++l)
        identical = identical && engine_zero_taps[l] == taps[l];
      Expect(identical, "alpha 0: a zero plan through the engine (dropped) gives the "
                        "unsteered residuals and tokens exactly");
    }

    // The tapped residual moves by the vector at the steered layer only.
    const Diff before = Compare(steered_taps[layer - 1], taps[layer - 1], d);
    double worst = 0.0;
    for (std::size_t r = 0; r < prompt.size(); ++r) {
      double err = 0, norm = 0;
      for (std::size_t i = 0; i < d; ++i) {
        const double delta = double(steered_taps[layer][r * d + i]) - taps[layer][r * d + i];
        err += (delta - vector[i]) * (delta - vector[i]);
        norm += double(vector[i]) * vector[i];
      }
      worst = std::max(worst, std::sqrt(err / norm));
    }
    Expect(before.max_rel == 0.0 && worst <= 1e-3,
           "steering delta: layer " + std::to_string(layer - 1) +
               " unchanged, layer " + std::to_string(layer) +
               " moved by the vector (max rel err " + Sci(worst) + ")");

    // Both apply_to kinds at one layer (docs/CONTRACT.md, Steering). Prompt
    // rows take the "all" vector only; generated rows take the two vectors
    // summed in double and rounded once to float32 (one addition, as the
    // HIP engine applies them), not two float32 additions.
    using Add = Gemma3Reference::Add;
    {
      std::vector<float> half(d), sum(d);
      for (std::size_t i = 0; i < d; ++i) {
        half[i] = -0.5F * vector[i];
        sum[i] = static_cast<float>(double(vector[i]) + double(half[i]));
      }
      const SteerPlan mixed{{layer, true, vector}, {layer, false, half}};
      std::map<std::uint32_t, std::vector<float>> mixed_taps;
      engine->Prefill(prompt, all_layers, mixed, &mixed_taps);
      bool prompt_same = true;
      for (std::uint32_t l = 0; l < layers; ++l)
        prompt_same = prompt_same && mixed_taps[l] == steered_taps[l];
      Expect(prompt_same, "both kinds at one layer: prompt rows take the \"all\" vector only "
                          "(every tap bit-identical to that vector alone)");
      const Add on_prompt[] = {{layer, vector}};
      const Add once[] = {{layer, sum}};
      const Add twice[] = {{layer, vector}, {layer, half}};
      std::vector<float> logits_once, logits_twice;
      const auto ids_once =
          ReferenceGreedy(ref, prompt, want.size(), stop, on_prompt, once, &logits_once);
      const auto ids_twice =
          ReferenceGreedy(ref, prompt, want.size(), stop, on_prompt, twice, &logits_twice);
      const auto ids_engine = engine->GenerateGreedy(prompt, want.size(), stop, mixed);
      Expect(ids_engine == ids_once,
             "both kinds at one layer (all v, generated -v/2): the engine's tokens equal "
             "the reference with one rounded add of v/2 per generated row (" +
                 IdsText(ids_engine) + ")");
      std::printf("INFO  the same plan as two float32 adds per generated row: tokens %s, "
                  "last logits %s\n",
                  ids_twice == ids_once ? "equal" : "different",
                  logits_twice == logits_once ? "bit-identical" : "different");
    }
    // A pair that cancels exactly: generated rows take the unsteered path.
    // With a vector of 2^30, two float32 additions would round each
    // generated row's residual to a multiple of 128 (the float32 spacing at
    // 2^30). On this fixture that changes the greedy tokens, so this case
    // tells the two semantics apart (with 2^12, 2^16 or 2^24 the tokens did
    // not differ).
    {
      const std::vector<float> big(d, 1073741824.0F), minus(d, -1073741824.0F);
      const SteerPlan cancel{{layer, true, big}, {layer, false, minus}};
      const Add on_prompt[] = {{layer, big}};
      const Add twice[] = {{layer, big}, {layer, minus}};
      std::vector<float> logits_none, logits_twice;
      const auto ids_none =
          ReferenceGreedy(ref, prompt, want.size(), stop, on_prompt, {}, &logits_none);
      const auto ids_twice =
          ReferenceGreedy(ref, prompt, want.size(), stop, on_prompt, twice, &logits_twice);
      const auto ids_engine = engine->GenerateGreedy(prompt, want.size(), stop, cancel);
      Expect(ids_engine == ids_none,
             "both kinds cancelling at one layer (all 2^30, generated -2^30): the engine "
             "leaves generated rows unsteered (" + IdsText(ids_engine) + ")");
      Expect(ids_twice != ids_none,
             "the cancelling plan as two float32 adds gives other tokens (" +
                 IdsText(ids_twice) + "), so the check above tells the two apart");
    }
  }

  // The size guard refuses the 27B before reading anything: the folder
  // given holds only the tiny model, so any read would fail differently.
  {
    const auto big = ParseTextConfig(
        gemmascope_test::ReadText(gemmascope_test::Fixtures() / "configs" /
                                  "gemma-3-27b-it.config.json"),
        &error);
    std::string why;
    const bool refused = big && CreateCpuEngine(*big, dir, 1, &why) == nullptr &&
                         why.find("parameters") != std::string::npos;
    Expect(refused && TextParameterCount(*big) > 27'000'000'000ULL,
           "size guard: the 27B config (" +
               std::to_string(big ? TextParameterCount(*big) / 1'000'000 : 0) +
               "M parameters) is refused before any read: " + why);
  }

  // A wrong shape is named.
  {
    MemoryTensorSource bad;
    for (const auto& name : source->Names()) {
      const TensorInfo* info = source->Find(name);
      std::vector<std::uint64_t> shape = info->shape;
      if (name == "model.layers.1.self_attn.k_proj.weight")
        shape[0] /= 2;
      std::vector<float> values(static_cast<std::size_t>(
          name == "model.layers.1.self_attn.k_proj.weight" ? info->Elements() / 2
                                                           : info->Elements()));
      bad.Add(name, shape, std::move(values));
    }
    std::string why;
    const bool refused = !Gemma3Weights::Load(*config, bad, &why);
    Expect(refused && why.find("k_proj") != std::string::npos,
           "loader: a wrong k_proj shape is refused (" + why + ")");
  }
  return gemmascope_test::Finish();
}
