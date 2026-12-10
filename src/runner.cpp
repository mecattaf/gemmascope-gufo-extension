// SPDX-License-Identifier: MIT
// The decision runner's shape (a factory that loads everything up front and
// reports failures through `error`; Decide() serialised by a mutex) follows
// ConjunctionCreature/pplx-decider-gufo-extension src/runner.cpp at e03b0ad
// (MIT, LICENSES/pplx-decider.txt).
#include "src/runner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/chat_template.hpp"
#include "src/contract.hpp"

namespace gufo::models::gemmascope {
namespace {

using json::Value;

class Runner final : public gufo::ext::DecisionRunner {
public:
  explicit Runner(RunnerParts parts) : p_(std::move(parts)) {
    model_.id = p_.config.ScopeModelId();
    if (model_.id.empty())
      model_.id = "gemma-scope-2";
    model_.num_layers = p_.config.num_layers;
    model_.hidden_size = p_.config.hidden_size;
    model_.max_context = p_.max_context;
  }

  Value Decide(const Value& body) override {
    const std::lock_guard lock(mutex_);
    const Request request = ParseRequest(body);
    const std::vector<SaeAvailability> saes = Available();
    CheckAgainstModel(request, model_, saes);
    if (std::holds_alternative<ListRequest>(request))
      return ListResponse({model_, saes});
    if (const auto* r = std::get_if<TokenizeRequest>(&request)) {
      TokenizeResult result;
      result.rendered = Render(r->input);
      result.token_ids = Tokens(r->input);
      for (std::size_t i = 0; i < result.token_ids.size(); ++i)
        result.rows.push_back(MakeRow(i, result.token_ids[i]));
      return TokenizeResponse(result);
    }
    if (const auto* r = std::get_if<EncodeRequest>(&request))
      return Encode(*r, Find(saes, r->sae));
    if (const auto* r = std::get_if<ReconstructRequest>(&request))
      return Reconstruct(*r, Find(saes, r->sae));
    return Generate(std::get<GenerateRequest>(request));
  }

  std::string ModelId() const override { return model_.id; }

private:
  std::vector<SaeAvailability> Available() const {
    std::vector<SaeAvailability> out;
    for (const CatalogEntry& entry : p_.catalog.entries()) {
      SaeAvailability sae;
      sae.name = entry.name;
      sae.l0_value = entry.config.l0;
      sae.d_sae = entry.config.width;
      sae.hook = entry.config.hook_in;
      sae.loaded = p_.catalog.Loaded(entry.name);
      out.push_back(std::move(sae));
    }
    return out;
  }

  static const SaeAvailability& Find(const std::vector<SaeAvailability>& saes,
                                     const SaeSelector& selector) {
    const SaeName name = selector.Name();
    for (const auto& sae : saes)
      if (sae.name == name)
        return sae;
    throw std::logic_error("checked SAE vanished");
  }

  std::string Render(const Input& input) const {
    if (!input.is_chat())
      return *input.text;
    return RenderChat(input.messages, input.add_generation_prompt);
  }

  // BOS policy: the model always reads <bos> first. Chat prompts get it from
  // the template (encoded without the post-processor, as transformers'
  // apply_chat_template does); raw text gets it from the post-processor.
  std::vector<TokenId> Tokens(const Input& input) const {
    std::vector<TokenId> ids =
        input.is_chat()
            ? p_.tokenizer->Encode(Render(input), false)
            : p_.tokenizer->Encode(*input.text, true);
    if (ids.size() > p_.max_context)
      throw ContractError("too_long",
                          "the prompt has " + std::to_string(ids.size()) +
                              " tokens; the limit is " +
                              std::to_string(p_.max_context) + " (--context)");
    return ids;
  }

  TokenRow MakeRow(std::size_t index, TokenId id) const {
    const TokenId one[] = {id};
    return {index, id, p_.tokenizer->Decode(one, false)};
  }

  ResidualEngine& Engine() const {
    if (!p_.engine)
      throw std::runtime_error("not_implemented: " + p_.engine_missing);
    return *p_.engine;
  }

  // Rows reported and tokens counted in aggregates. BOS is reported only
  // with include_bos; aggregates leave out BOS, EOS and PAD, as the Gemma
  // Scope 2 metrics mask special tokens (paper 4.1).
  void Masks(const std::vector<TokenId>& ids, bool include_bos,
             std::vector<bool>* reported, std::vector<bool>* counted) const {
    reported->assign(ids.size(), true);
    counted->assign(ids.size(), true);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const TokenId id = ids[i];
      const bool bos = id == p_.config.bos_token_id;
      const bool eos = std::find(p_.config.eos_token_ids.begin(),
                                 p_.config.eos_token_ids.end(),
                                 id) != p_.config.eos_token_ids.end();
      if (bos || eos || id == p_.config.pad_token_id)
        (*counted)[i] = false;
      if (bos && !include_bos)
        (*reported)[i] = false;
    }
  }

  struct Pass {
    std::vector<TokenId> ids;
    std::vector<float> x;
    std::shared_ptr<const Sae> sae;
    std::vector<SparseCode> codes;
  };

  Pass Run(const Input& input, const SaeSelector& selector) {
    Pass pass;
    pass.ids = Tokens(input);
    ResidualEngine& engine = Engine();
    pass.sae = p_.catalog.Get(selector.Name());
    if (pass.sae->d_in() != p_.config.hidden_size)
      throw std::runtime_error("SAE " + selector.Name().Folder() + " reads " +
                               std::to_string(pass.sae->d_in()) +
                               " values; the model's hidden size is " +
                               std::to_string(p_.config.hidden_size));
    std::map<std::uint32_t, std::vector<float>> taps;
    const std::uint32_t layer = selector.layer;
    engine.Prefill(pass.ids, std::span<const std::uint32_t>(&layer, 1), {},
                   &taps);
    pass.x = std::move(taps.at(layer));
    if (pass.x.size() != pass.ids.size() * p_.config.hidden_size)
      throw std::runtime_error("the engine returned a residual of the wrong size");
    pass.codes = pass.sae->EncodeRows(pass.x, pass.ids.size(), p_.threads);
    return pass;
  }

  Value Encode(const EncodeRequest& r, const SaeAvailability& sae) {
    Pass pass = Run(r.input, r.sae);
    std::vector<bool> reported, counted;
    Masks(pass.ids, r.include_bos, &reported, &counted);
    EncodeResult result;
    result.sae = sae;
    result.token_ids = pass.ids;
    double l0_sum = 0.0;
    std::size_t n = 0;
    for (std::size_t i = 0; i < pass.ids.size(); ++i) {
      if (counted[i]) {
        l0_sum += static_cast<double>(pass.codes[i].size());
        ++n;
      }
      if (!reported[i])
        continue;
      result.rows.push_back(MakeRow(i, pass.ids[i]));
      result.l0.push_back(static_cast<std::uint32_t>(pass.codes[i].size()));
      result.features.push_back(TopK(pass.codes[i], r.top_k));
    }
    result.l0_mean = n == 0 ? std::nan("") : l0_sum / static_cast<double>(n);
    return EncodeResponse(result);
  }

  Value Reconstruct(const ReconstructRequest& r, const SaeAvailability& sae) {
    Pass pass = Run(r.input, r.sae);
    std::vector<bool> reported, counted;
    Masks(pass.ids, r.include_bos, &reported, &counted);
    const Reconstruction rec = gemmascope::Reconstruct(
        *pass.sae, pass.x, pass.x, pass.ids.size(), pass.codes, counted);
    ReconstructResult result;
    result.sae = sae;
    result.token_ids = pass.ids;
    for (std::size_t i = 0; i < pass.ids.size(); ++i) {
      if (!reported[i])
        continue;
      result.rows.push_back(MakeRow(i, pass.ids[i]));
      result.l0.push_back(rec.l0[i]);
      result.norm.push_back(rec.norm[i]);
      result.error_norm.push_back(rec.error_norm[i]);
    }
    result.l0_mean = rec.l0_mean;
    result.fvu = rec.fvu;
    result.counted = rec.counted;
    return ReconstructResponse(result);
  }

  Value Generate(const GenerateRequest& r) {
    const std::vector<TokenId> prompt = Tokens(r.input);
    ResidualEngine& engine = Engine();
    // alpha * W_dec[feature], summed per (layer, prompt).
    std::map<std::pair<std::uint32_t, bool>, std::vector<double>> sums;
    for (const Steer& s : r.steer) {
      const auto sae = p_.catalog.Get(s.sae.Name());
      const auto row = sae->DecoderRow(s.feature);
      if (row.size() != p_.config.hidden_size)
        throw std::runtime_error("steering SAE writes " +
                                 std::to_string(row.size()) + " values");
      auto& sum = sums[{s.sae.layer, s.apply_to == "all"}];
      sum.resize(row.size(), 0.0);
      for (std::size_t d = 0; d < row.size(); ++d)
        sum[d] += s.alpha * static_cast<double>(row[d]);
    }
    SteerPlan plan;
    for (const auto& [key, sum] : sums) {
      if (std::all_of(sum.begin(), sum.end(),
                      [](double v) { return v == 0.0; }))
        continue;  // alpha = 0 takes the unsteered path
      SteerAdd add;
      add.layer = key.first;
      add.prompt = key.second;
      add.vector.assign(sum.begin(), sum.end());
      plan.push_back(std::move(add));
    }
    const std::size_t room =
        p_.max_context > prompt.size() ? p_.max_context - prompt.size() : 0;
    const std::size_t budget = std::min(r.max_tokens, room);
    if (budget == 0)
      throw ContractError("too_long", "the prompt leaves no room to generate");
    GenerateResult result;
    result.prompt_tokens = prompt.size();
    result.token_ids =
        engine.GenerateGreedy(prompt, budget, p_.stop_tokens, plan);
    const bool stopped =
        !result.token_ids.empty() &&
        std::find(p_.stop_tokens.begin(), p_.stop_tokens.end(),
                  result.token_ids.back()) != p_.stop_tokens.end();
    result.finish_reason = stopped ? "stop" : "length";
    result.text = p_.tokenizer->Decode(result.token_ids, true);
    result.steer = r.steer;
    return GenerateResponse(result);
  }

  RunnerParts p_;
  ModelInfo model_;
  std::mutex mutex_;
};

std::vector<TokenId> StopTokens(const TextConfig& config,
                                const std::filesystem::path& dir) {
  std::set<TokenId> stop(config.eos_token_ids.begin(),
                         config.eos_token_ids.end());
  std::ifstream in(dir / "generation_config.json", std::ios::binary);
  if (in) {
    std::ostringstream text;
    text << in.rdbuf();
    try {
      const Value root = json::parse(text.str());
      if (const Value* eos = root.find("eos_token_id")) {
        if (eos->is_number())
          stop.insert(static_cast<TokenId>(eos->as_double()));
        for (const Value& id : eos->items())
          stop.insert(static_cast<TokenId>(id.as_double()));
      }
    } catch (const std::exception&) {
      // A malformed generation_config.json leaves the config's EOS ids.
    }
  }
  return {stop.begin(), stop.end()};
}

}  // namespace

std::unique_ptr<gufo::ext::DecisionRunner> MakeRunner(RunnerParts parts) {
  if (!parts.tokenizer)
    throw std::invalid_argument("MakeRunner needs a tokenizer");
  return std::make_unique<Runner>(std::move(parts));
}

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  try {
    const std::filesystem::path dir(options.model_root);
    std::string reason;
    auto config = LoadTextConfig(dir, &reason);
    if (!config)
      throw std::runtime_error(reason);
    auto tokenizer = Tokenizer::Load(dir, &reason);
    if (!tokenizer)
      throw std::runtime_error(reason);
    std::filesystem::path sae_root = dir;
    if (const auto* given = gufo::ext::FindOption<std::string>(
            options.provider_options, "--sae-dir"))
      sae_root = *given;
    // gufo model install may hand a component's file; use its folder.
    if (std::filesystem::is_regular_file(sae_root))
      sae_root = sae_root.parent_path();
    RunnerParts parts;
    parts.config = *config;
    parts.tokenizer = std::make_unique<Tokenizer>(std::move(*tokenizer));
    parts.catalog = SaeCatalog::Scan(sae_root, nullptr);
    parts.threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    parts.engine =
        CreateEngine(*config, dir, parts.threads, &parts.engine_missing);
    parts.stop_tokens = StopTokens(*config, dir);
    parts.max_context = std::min<std::size_t>(
        options.maximum_context_tokens, config->max_position_embeddings);
    return MakeRunner(std::move(parts));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::gemmascope
