// SPDX-License-Identifier: MIT
// The provider's runner factory (CreateRunner): reads the model folder,
// scans the SAE folders and picks the engine. Shape as in
// ConjunctionCreature/pplx-decider-gufo-extension src/runner.cpp at e03b0ad
// (MIT, LICENSES/pplx-decider.txt). Built into the provider target, which
// links the HIP executor when the build has one.
#include <algorithm>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "src/runner.hpp"

namespace gufo::models::gemmascope {
namespace {

using json::Value;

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

bool g_allow_cpu_engine = false;

}  // namespace

void AllowCpuEngineForTests() noexcept { g_allow_cpu_engine = true; }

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
    EngineOptions engine;
    if (const auto* kind = gufo::ext::FindOption<std::string>(
            options.provider_options, "--engine")) {
      const auto parsed = ParseEngineKind(*kind);
      if (!parsed)
        throw std::runtime_error("--engine must be auto or hip (got " +
                                 *kind + ")");
      if (*parsed == EngineKind::kCpu && !g_allow_cpu_engine)
        throw std::runtime_error(
            "--engine must be auto or hip: the CPU engine is not served");
      engine.kind = *parsed;
    }
    RunnerParts parts;
    parts.config = *config;
    parts.tokenizer = std::make_unique<Tokenizer>(std::move(*tokenizer));
    // Folders whose hook names another layer, or SAEs of another base, are
    // skipped here rather than failing a request later.
    parts.catalog = SaeCatalog::Scan(sae_root, nullptr, &*config);
    parts.threads =
        std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    parts.stop_tokens = StopTokens(*config, dir);
    parts.max_context = std::min<std::size_t>(
        options.maximum_context_tokens, config->max_position_embeddings);
    engine.threads = parts.threads;
    engine.max_context = static_cast<std::uint32_t>(parts.max_context);
    parts.engine = CreateEngine(*config, dir, engine, &parts.engine_missing);
    // An explicit --engine that cannot run is a load error; auto falls back
    // to answering list/tokenize with the forward ops not_implemented.
    if (!parts.engine && engine.kind != EngineKind::kAuto)
      throw std::runtime_error(parts.engine_missing);
    return MakeRunner(std::move(parts));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::gemmascope
