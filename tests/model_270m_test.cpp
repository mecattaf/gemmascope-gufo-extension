// SPDX-License-Identifier: MIT
// T1 checks on the 270M tier against the transformers FP32 captures of
// tools/reference/capture_270m.py (docs/EVALUATION.md):
//   - the Gemma 3 template and tokenizer give the reference's token ids for
//     every prompt of tests/fixtures/prompts_t1.jsonl (hard gate);
//   - the C++ SAE library on the captured layer-12 residuals gives the
//     numpy reference's features, top-16 sets, L0 and FVU;
//   - the provider factory opens the model and SAE folders.
// Needs GUFO_GEMMASCOPE_MODEL (google/gemma-3-270m-it), GUFO_GEMMASCOPE_SAE_DIR
// (google/gemma-scope-2-270m-it) and GUFO_GEMMASCOPE_CAPTURES (the capture
// folder: residuals.safetensors, captures.json); skips (77) without them.
// The forward pass itself (residuals from our engine) is gated by
// tests/forward_270m_test.cpp.
#include <gufo/ext/safetensors.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>

#include "src/chat_template.hpp"
#include "src/config.hpp"
#include "src/probe.hpp"
#include "src/runner.hpp"
#include "src/sae_catalog.hpp"
#include "src/tokenizer.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;
namespace safetensors = gufo::safetensors;

namespace {

// The capture's float32 tensors, read on demand.
class Residuals {
public:
  explicit Residuals(const std::filesystem::path& path)
      : in_(path, std::ios::binary) {
    if (!in_)
      throw std::runtime_error("cannot open " + path.string());
    in_.seekg(0, std::ios::end);
    const auto size = static_cast<std::uint64_t>(in_.tellg());
    in_.seekg(0);
    std::byte prefix[safetensors::kLengthBytes];
    in_.read(reinterpret_cast<char*>(prefix), sizeof(prefix));
    std::vector<std::byte> bytes(
        static_cast<std::size_t>(safetensors::HeaderLength(prefix, size)));
    in_.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
    header_ = safetensors::ParseHeader(bytes, size);
  }
  // rows x columns float32 values of `name`.
  std::vector<float> Read(const std::string& name, std::size_t* rows,
                          std::size_t* columns) {
    for (const auto& t : header_.tensors) {
      if (t.name != name)
        continue;
      if (t.dtype != safetensors::Dtype::kF32 || t.shape.size() != 2)
        throw std::runtime_error(name + ": expected a 2-D F32 tensor");
      *rows = static_cast<std::size_t>(t.shape[0]);
      *columns = static_cast<std::size_t>(t.shape[1]);
      std::vector<float> out(*rows * *columns);
      in_.seekg(static_cast<std::streamoff>(header_.payload_offset + t.begin));
      in_.read(reinterpret_cast<char*>(out.data()),
               static_cast<std::streamsize>(out.size() * sizeof(float)));
      if (!in_)
        throw std::runtime_error(name + ": short read");
      return out;
    }
    throw std::runtime_error("no tensor " + name);
  }

private:
  std::ifstream in_;
  safetensors::Header header_;
};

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
        message.parts.push_back(
            {ContentPart::Kind::kText, part.member_str("text")});
    }
    out.push_back(std::move(message));
  }
  return out;
}

struct Totals {
  std::size_t tokens{0};
  std::size_t set_mismatch{0};     // active sets differ outside near-threshold ids
  std::size_t near_excluded{0};    // ids left out of the comparison as boundary ties
  double max_act_rel{0.0};
  double min_jaccard{1.0};
  double max_fvu_diff{0.0};
  double max_l0_rel{0.0};
};

}  // namespace

int main() {
  const auto model = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  const auto sae_dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_SAE_DIR");
  const auto captures_dir =
      gemmascope_test::RequireDir("GUFO_GEMMASCOPE_CAPTURES");

  std::string error;
  Expect(Probe(model.string()) && Resolve(model.string(), &error),
         "probe: the 270M folder is a Gemma 3 model (" + error + ")");
  const auto config = LoadTextConfig(model, &error);
  Expect(config && config->hidden_size == 640 && config->num_layers == 18,
         "config: 640 x 18 (" + error + ")");
  auto tokenizer = Tokenizer::Load(model, &error);
  Expect(tokenizer.has_value(), "tokenizer: loads (" + error + ")");
  if (!config || !tokenizer)
    return gemmascope_test::Finish();

  const Value captures =
      gemmascope_test::ReadJson(captures_dir / "captures.json");
  std::vector<Value> prompts;
  {
    std::ifstream in(gemmascope_test::Fixtures() / "prompts_t1.jsonl");
    std::string line;
    while (std::getline(in, line))
      if (!line.empty())
        prompts.push_back(gufo::json::parse(line));
  }
  const Value& records = *captures.find("prompts");
  Expect(records.size() == prompts.size(),
         "captures: one record per frozen prompt (" +
             std::to_string(records.size()) + ")");

  // Front end: template text and token ids (T1 hard gate).
  std::size_t rendered_ok = 0, ids_ok = 0, longest = 0;
  for (std::size_t i = 0; i < prompts.size() && i < records.size(); ++i) {
    const Value& p = prompts[i];
    const Value& r = records.items()[i];
    const std::string rendered =
        RenderChat(Messages(*p.find("messages")),
                   p.find("add_generation_prompt")->as_bool());
    if (rendered == r.member_str("rendered"))
      ++rendered_ok;
    else
      Expect(false, "template " + p.member_str("name") + " differs");
    const auto ids = tokenizer->Encode(rendered, false);
    const auto want = Ints(*r.find("token_ids"));
    longest = std::max(longest, want.size());
    if (std::vector<std::int64_t>(ids.begin(), ids.end()) == want)
      ++ids_ok;
    else
      Expect(false, "token ids " + p.member_str("name") + " differ");
  }
  Expect(rendered_ok == prompts.size(),
         "template: " + std::to_string(rendered_ok) + "/" +
             std::to_string(prompts.size()) +
             " prompts equal apply_chat_template");
  Expect(ids_ok == prompts.size(),
         "tokenizer: " + std::to_string(ids_ok) + "/" +
             std::to_string(prompts.size()) +
             " prompts give the reference token ids");
  Expect(longest > 1024, "prompts: the longest crosses 1024 tokens (" +
                             std::to_string(longest) + ")");

  // SAE parity on the captured residuals.
  std::vector<std::string> skipped;
  // With the base: the release's folders must pass the hook-layer and
  // model_name checks the provider applies.
  const SaeCatalog catalog = SaeCatalog::Scan(sae_dir, &skipped, &*config);
  Expect(skipped.empty() && catalog.entries().size() == 2,
         "catalog: both layer-12 SAEs pass the hook and base checks (" +
             std::to_string(skipped.size()) + " skipped" +
             (skipped.empty() ? std::string() : ": " + skipped[0]) + ")");
  const Value& meta = *captures.find("meta");
  const auto layer = static_cast<std::uint32_t>(meta.member_size("sae_layer"));
  std::set<std::int64_t> masked;
  for (const auto id : Ints(*meta.find("masked_ids")))
    masked.insert(id);
  Residuals residuals(captures_dir / "residuals.safetensors");
  for (const Value& sae_name : meta.find("sae_names")->items()) {
    const auto name = ParseSaeFolder("resid_post/" + sae_name.str());
    const CatalogEntry* entry = name ? catalog.Find(*name) : nullptr;
    Expect(entry != nullptr, "catalog: has " + sae_name.str());
    if (!entry)
      continue;
    const auto sae = catalog.Get(*name);
    Expect(sae->d_in() == 640 && sae->d_sae() == 16384 &&
               entry->config.hook_in == "model.layers." +
                                            std::to_string(layer) + ".output",
           sae_name.str() + ": 640 -> 16384 at model.layers.12.output");
    Totals t;
    for (std::size_t i = 0; i < records.size(); ++i) {
      const Value& r = records.items()[i];
      std::size_t rows = 0, columns = 0;
      const auto x = residuals.Read(
          "p" + std::to_string(i) + ".layer" + std::to_string(layer), &rows,
          &columns);
      const auto codes = sae->EncodeRows(x, rows, 8);
      const Value& ref = *r.find("sae")->find(sae_name.str());
      const auto ids = Ints(*r.find("token_ids"));
      std::vector<bool> counted(rows);
      for (std::size_t k = 0; k < rows; ++k)
        counted[k] = masked.count(ids[k]) == 0;
      for (std::size_t k = 0; k < rows; ++k) {
        const Value& tok = ref.find("tokens")->items()[k];
        const auto want_ids = Ints(*tok.find("ids"));
        const auto& want_acts = tok.find("acts")->items();
        const auto near_list = Ints(*tok.find("near"));
        const std::set<std::int64_t> near(near_list.begin(), near_list.end());
        std::set<std::int64_t> got_set, want_set(want_ids.begin(), want_ids.end());
        for (const Feature& f : codes[k])
          got_set.insert(f.id);
        bool mismatch = false;
        for (const auto id : got_set)
          if (!want_set.count(id)) {
            if (near.count(id))
              ++t.near_excluded;
            else
              mismatch = true;
          }
        for (const auto id : want_set)
          if (!got_set.count(id)) {
            if (near.count(id))
              ++t.near_excluded;
            else
              mismatch = true;
          }
        if (mismatch)
          ++t.set_mismatch;
        for (std::size_t j = 0; j < want_ids.size(); ++j) {
          const auto it = std::lower_bound(
              codes[k].begin(), codes[k].end(),
              static_cast<std::uint32_t>(want_ids[j]),
              [](const Feature& f, std::uint32_t id) { return f.id < id; });
          if (it == codes[k].end() || it->id != want_ids[j])
            continue;
          const double want = want_acts[j].as_double();
          t.max_act_rel = std::max(
              t.max_act_rel, std::fabs(it->act - want) / std::max(1.0, std::fabs(want)));
        }
        // Top-16 Jaccard with boundary ties left out of both sets.
        std::set<std::int64_t> a, b;
        for (const Feature& f : TopK(codes[k], 16))
          if (!near.count(f.id))
            a.insert(f.id);
        for (const auto id : Ints(*tok.find("top16")))
          if (!near.count(id))
            b.insert(id);
        std::size_t inter = 0;
        for (const auto id : a)
          inter += b.count(id);
        const std::size_t uni = a.size() + b.size() - inter;
        if (uni > 0)
          t.min_jaccard = std::min(t.min_jaccard,
                                   static_cast<double>(inter) / static_cast<double>(uni));
      }
      const Reconstruction rec =
          gufo::models::gemmascope::Reconstruct(*sae, x, x, rows, codes, counted);
      if (const Value* fvu = ref.find("fvu"); fvu && fvu->is_number())
        t.max_fvu_diff = std::max(t.max_fvu_diff, std::fabs(rec.fvu - fvu->as_double()));
      if (const Value* l0 = ref.find("l0_mean"); l0 && l0->is_number() && l0->as_double() > 0)
        t.max_l0_rel = std::max(t.max_l0_rel,
                                std::fabs(rec.l0_mean - l0->as_double()) / l0->as_double());
      t.tokens += rows;
    }
    const std::string label = sae_name.str() + " on " + std::to_string(t.tokens) + " tokens: ";
    Expect(t.set_mismatch == 0,
           label + std::to_string(t.set_mismatch) +
               " tokens with another active set (" +
               std::to_string(t.near_excluded) + " boundary ids excluded)");
    Expect(t.max_act_rel <= 1e-5,
           label + "activation max rel err " + gemmascope_test::Sci(t.max_act_rel));
    Expect(t.min_jaccard >= 0.99,
           label + "top-16 Jaccard min " + gemmascope_test::Sci(t.min_jaccard));
    Expect(t.max_fvu_diff <= 1e-5,
           label + "FVU max abs diff " + gemmascope_test::Sci(t.max_fvu_diff));
    Expect(t.max_l0_rel <= 1e-9,
           label + "L0 mean max rel diff " + gemmascope_test::Sci(t.max_l0_rel));
  }

  // The provider factory over the real folders: no engine in this version.
  gufo::ext::DecisionRunnerOptions options;
  options.model_root = model.string();
  options.provider_options["--sae-dir"] = sae_dir.string();
  // The CPU tier: never probe for a GPU.
  AllowCpuEngineForTests();
  options.provider_options["--engine"] = std::string("cpu");
  auto runner = CreateRunner(options, &error);
  Expect(runner != nullptr, "runner: opens the model and SAE folders (" + error + ")");
  if (runner) {
    const Value list = runner->Decide(gufo::json::parse(R"({"op":"list"})"));
    Expect(list.find("base")->member_size("layers") == 18 &&
               list.find("saes")->size() == 2,
           "runner: list names 18 layers and the two layer-12 SAEs");
    Value request = Value::object();
    request["op"] = "tokenize";
    request["messages"] = *prompts[0].find("messages");
    request["add_generation_prompt"] =
        prompts[0].find("add_generation_prompt")->as_bool();
    const Value tok = runner->Decide(request);
    Expect(Ints(*tok.find("token_ids")) == Ints(*records.items()[0].find("token_ids")),
           "runner: tokenize gives the reference ids for prompt 0");
  }
  return gemmascope_test::Finish();
}
