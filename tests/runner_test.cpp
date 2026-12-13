// SPDX-License-Identifier: MIT
// The decision runner end to end over a fake engine (synthetic residuals),
// the tiny tokenizer and in-memory SAEs; and the SAE catalog over a
// temporary folder. No model needed.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>

#include "src/contract.hpp"
#include "src/runner.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;

namespace {

constexpr std::uint32_t kHidden = 8;
constexpr std::uint32_t kWidth = 16384;

float Lcg(std::uint64_t* state) {
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<float>((*state >> 40) & 0xFFFFFF) / 16777216.0F - 0.5F;
}

Sae::Tensors Tensors(std::uint64_t seed) {
  Sae::Tensors t;
  t.d_in = kHidden;
  t.d_sae = kWidth;
  t.d_out = kHidden;
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < std::size_t{kHidden} * kWidth; ++i)
    t.w_enc.push_back(2.0F * Lcg(&s));
  for (std::size_t i = 0; i < kWidth; ++i) {
    t.b_enc.push_back(0.1F * Lcg(&s));
    t.threshold.push_back(1.0F + Lcg(&s));
  }
  for (std::size_t i = 0; i < std::size_t{kWidth} * kHidden; ++i)
    t.w_dec.push_back(0.2F * Lcg(&s));
  for (std::size_t i = 0; i < kHidden; ++i)
    t.b_dec.push_back(0.01F * Lcg(&s));
  return t;
}

SaeConfig Config(std::uint32_t layer, double l0) {
  SaeConfig c;
  c.width = kWidth;
  c.architecture = "jump_relu";
  c.hook_in = c.hook_out = "model.layers." + std::to_string(layer) + ".output";
  c.l0 = l0;
  c.type = "sae";
  return c;
}

float Residual(TokenId token, std::size_t position, std::uint32_t d,
               std::uint32_t layer) {
  return 3.0F * std::sin(0.37F * static_cast<float>(token + 1) *
                             static_cast<float>(d + 1) +
                         0.11F * static_cast<float>(position) +
                         static_cast<float>(layer));
}

class FakeEngine final : public ResidualEngine {
public:
  std::uint32_t hidden_size() const override { return kHidden; }
  std::uint32_t num_layers() const override { return 4; }
  void Prefill(std::span<const TokenId> tokens,
               std::span<const std::uint32_t> taps, const SteerPlan& steer,
               std::map<std::uint32_t, std::vector<float>>* out) override {
    last_steer = steer;
    for (const std::uint32_t layer : taps) {
      std::vector<float> v(tokens.size() * kHidden);
      for (std::size_t t = 0; t < tokens.size(); ++t)
        for (std::uint32_t d = 0; d < kHidden; ++d)
          v[t * kHidden + d] = Residual(tokens[t], t, d, layer);
      (*out)[layer] = std::move(v);
    }
  }
  std::vector<TokenId> GenerateGreedy(std::span<const TokenId> prompt,
                                      std::size_t max_tokens,
                                      std::span<const TokenId> stop,
                                      const SteerPlan& steer) override {
    (void)prompt;
    last_steer = steer;
    last_stop.assign(stop.begin(), stop.end());
    std::vector<TokenId> out = {40, 41, 1};
    if (out.size() > max_tokens)
      out.resize(max_tokens);
    return out;
  }
  SteerPlan last_steer;
  std::vector<TokenId> last_stop;
};

std::unique_ptr<Tokenizer> TinyTokenizer() {
  std::string error;
  auto t = Tokenizer::Load(gemmascope_test::Fixtures() / "tiny_tokenizer",
                           &error);
  if (!t) {
    std::printf("tiny tokenizer: %s\n", error.c_str());
    std::exit(1);
  }
  return std::make_unique<Tokenizer>(std::move(*t));
}

struct Setup {
  std::unique_ptr<gufo::ext::DecisionRunner> runner;
  FakeEngine* engine{nullptr};
  std::shared_ptr<const Sae> sae;
  std::unique_ptr<Tokenizer> tokenizer;  // a second copy for expectations
};

Setup Make(bool with_engine, std::size_t max_context = 64) {
  Setup s;
  std::string error;
  auto config = ParseTextConfig(
      R"({"model_type":"gemma3_text","hidden_size":8,"num_hidden_layers":4,
          "num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,
          "intermediate_size":16,"vocab_size":300,"max_position_embeddings":64,
          "eos_token_id":[1,5]})",
      &error);
  RunnerParts parts;
  parts.config = *config;
  parts.tokenizer = TinyTokenizer();
  s.tokenizer = TinyTokenizer();
  s.sae = Sae::FromTensors(Tensors(7), Config(2, 12.5), &error);
  parts.catalog.Add({*ParseSaeFolder("resid_post/layer_2_width_16k_l0_small"),
                     Config(2, 12.5), "", 0},
                    s.sae);
  if (with_engine) {
    auto engine = std::make_unique<FakeEngine>();
    s.engine = engine.get();
    parts.engine = std::move(engine);
  } else {
    parts.engine_missing = "no engine in this test";
  }
  parts.stop_tokens = {1, 5};
  parts.max_context = max_context;
  parts.threads = 2;
  s.runner = MakeRunner(std::move(parts));
  return s;
}

Value Decide(Setup& s, const char* body) {
  return s.runner->Decide(gufo::json::parse(body));
}

std::string Code(Setup& s, const char* body) {
  try {
    (void)Decide(s, body);
    return "ok";
  } catch (const ContractError& e) {
    return e.code();
  } catch (const std::invalid_argument& e) {
    return std::string("invalid_argument: ") + e.what();
  } catch (const std::exception& e) {
    return std::string("error: ") + e.what();
  }
}

void ListAndTokenize() {
  Setup s = Make(true);
  const Value list = Decide(s, R"({"op":"list"})");
  const Value& saes = *list.find("saes");
  Expect(list.member_str("op") == "list" &&
             list.find("base")->member_size("layers") == 4 &&
             saes.size() == 1 && saes.items()[0].find("loaded")->as_bool() &&
             saes.items()[0].member_str("folder") ==
                 "resid_post/layer_2_width_16k_l0_small",
         "list: base and SAE set");
  const Value tok = Decide(s, R"({"op":"tokenize","text":"hello world"})");
  std::vector<TokenId> ids;
  for (const Value& v : tok.find("token_ids")->items())
    ids.push_back(static_cast<TokenId>(v.as_double()));
  Expect(ids == s.tokenizer->Encode("hello world", true) && ids.front() == 2 &&
             tok.find("tokens")->items()[0].member_str("text") == "<bos>",
         "tokenize: raw text gets <bos> from the post-processor");
  const Value chat = Decide(
      s, R"({"op":"tokenize","messages":[{"role":"user","content":"hello"}],"add_generation_prompt":true})");
  const std::string rendered = chat.member_str("prompt");
  Expect(rendered ==
             "<bos><start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n",
         "tokenize: chat prompts are rendered with the Gemma 3 template");
  std::vector<TokenId> chat_ids;
  for (const Value& v : chat.find("token_ids")->items())
    chat_ids.push_back(static_cast<TokenId>(v.as_double()));
  Expect(chat_ids == s.tokenizer->Encode(rendered, false) &&
             std::count(chat_ids.begin(), chat_ids.end(), 2) == 1,
         "tokenize: chat prompts carry exactly one <bos>");
}

void Encode() {
  Setup s = Make(true);
  const char* body =
      R"({"op":"encode","messages":[{"role":"user","content":"hello world"}],"layer":2,"l0":"small","top_k":0})";
  const Value out = Decide(s, body);
  const auto ids = s.tokenizer->Encode(
      "<bos><start_of_turn>user\nhello world<end_of_turn>\n", false);
  const Value& rows = *out.find("tokens");
  Expect(rows.size() == ids.size() - 1 &&
             rows.items()[0].member_size("index") == 1,
         "encode: every token but <bos> is reported");
  bool equal = true;
  for (const Value& row : rows.items()) {
    const std::size_t t = row.member_size("index");
    std::vector<float> x(kHidden);
    for (std::uint32_t d = 0; d < kHidden; ++d)
      x[d] = Residual(ids[t], t, d, 2);
    const auto want = TopK(s.sae->Encode(x), 0);
    const Value& features = *row.find("features");
    if (features.size() != want.size() ||
        row.member_size("l0") != want.size()) {
      equal = false;
      continue;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
      const Value& f = features.items()[i];
      if (f.member_size("id") != want[i].id ||
          static_cast<float>(f.member_double("act")) != want[i].act)
        equal = false;
    }
  }
  Expect(equal, "encode: features equal the SAE on the engine's residuals");
  const Value with_bos = Decide(
      s, R"({"op":"encode","text":"hello","layer":2,"l0":"small","include_bos":true,"top_k":2})");
  const Value& first = with_bos.find("tokens")->items()[0];
  Expect(first.member_size("index") == 0 && first.member_size("id") == 2 &&
             first.find("features")->size() <= 2,
         "encode: include_bos reports <bos>; top_k caps the list");
  Expect(Code(s, R"({"op":"encode","text":"x","layer":4,"l0":"small"})") ==
             "bad_layer",
         "encode: a layer outside the model is refused");
  Expect(Code(s, R"({"op":"encode","text":"x","layer":2})") == "sae_not_found",
         "encode: an SAE that is not installed is refused");
}

void Reconstruct() {
  Setup s = Make(true);
  const Value out = Decide(
      s, R"({"op":"reconstruct","text":"hello world","layer":2,"l0":"small"})");
  const auto ids = s.tokenizer->Encode("hello world", true);
  std::vector<float> x(ids.size() * kHidden);
  for (std::size_t t = 0; t < ids.size(); ++t)
    for (std::uint32_t d = 0; d < kHidden; ++d)
      x[t * kHidden + d] = Residual(ids[t], t, d, 2);
  const auto codes = s.sae->EncodeRows(x, ids.size(), 1);
  std::vector<bool> counted(ids.size(), true);
  counted[0] = false;  // <bos>
  const Reconstruction r =
      gufo::models::gemmascope::Reconstruct(*s.sae, x, x, ids.size(), codes,
                                            counted);
  Expect(std::fabs(out.member_double("fvu") - r.fvu) <= 1e-6 * r.fvu &&
             out.member_size("counted_tokens") == ids.size() - 1,
         "reconstruct: FVU over the tokens after <bos> (" +
             std::to_string(r.fvu) + ")");
}

void Generate() {
  Setup s = Make(true);
  const Value plain = Decide(
      s, R"({"op":"generate","messages":[{"role":"user","content":"hello"}]})");
  Expect(s.engine->last_steer.empty() &&
             plain.member_str("finish_reason") == "stop" &&
             plain.member_str("text") == s.tokenizer->Decode(
                                             std::vector<TokenId>{40, 41, 1},
                                             true) &&
             s.engine->last_stop == std::vector<TokenId>{1, 5},
         "generate: unsteered, stops at EOS, text without special tokens");
  (void)Decide(
      s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":5,"alpha":0}]})");
  Expect(s.engine->last_steer.empty(),
         "generate: alpha 0 takes the unsteered path");
  (void)Decide(
      s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":5,"alpha":2.0},{"layer":2,"l0":"small","feature":9,"alpha":-1.0}]})");
  bool vector_ok = s.engine->last_steer.size() == 1 &&
                   s.engine->last_steer[0].layer == 2 &&
                   s.engine->last_steer[0].prompt;
  if (vector_ok) {
    const auto r5 = s.sae->DecoderRow(5);
    const auto r9 = s.sae->DecoderRow(9);
    for (std::uint32_t d = 0; d < kHidden; ++d) {
      const double want = 2.0 * r5[d] - 1.0 * r9[d];
      vector_ok = vector_ok &&
                  std::fabs(s.engine->last_steer[0].vector[d] - want) <= 1e-6;
    }
  }
  Expect(vector_ok, "generate: steering adds sum(alpha * W_dec[feature]) at the layer");
  (void)Decide(
      s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":5,"alpha":1,"apply_to":"generated"}]})");
  Expect(s.engine->last_steer.size() == 1 && !s.engine->last_steer[0].prompt,
         "generate: apply_to generated leaves the prompt alone");
  const Value cut =
      Decide(s, R"({"op":"generate","text":"hello","max_tokens":2})");
  Expect(cut.member_str("finish_reason") == "length" &&
             cut.find("token_ids")->size() == 2,
         "generate: max_tokens ends with finish_reason length");
  Expect(Code(s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":16384,"alpha":1}]})") ==
             "bad_steer",
         "generate: a feature outside the SAE is refused");
  // A finite alpha whose alpha * W_dec rounds past float32: refused with a
  // stable code before any engine runs (the engine's last plan stays put).
  s.engine->last_steer = {SteerAdd{3, true, std::vector<float>(kHidden, 1.0F)}};
  Expect(Code(s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":5,"alpha":1e42}]})") ==
                 "bad_steer" &&
             s.engine->last_steer.size() == 1 && s.engine->last_steer[0].layer == 3,
         "generate: alpha 1e42 (alpha * W_dec past float32) is refused as bad_steer "
         "before the engine");
  Expect(Code(s, R"({"op":"generate","text":"hello","steer":[{"layer":2,"l0":"small","feature":5,"alpha":-1e42,"apply_to":"generated"}]})") ==
             "bad_steer",
         "generate: the same for a negative alpha on generated rows");
}

void Limits() {
  Setup none = Make(false);
  Expect(Code(none, R"({"op":"list"})") == "ok",
         "no engine: list still answers");
  const std::string missing =
      Code(none, R"({"op":"encode","text":"x","layer":2,"l0":"small"})");
  Expect(missing.find("not_implemented") != std::string::npos &&
             missing.rfind("error: ", 0) == 0,
         "no engine: encode fails as a server error naming not_implemented");
  Expect(Code(none, R"({"op":"encode","text":"x","layer":9,"l0":"small"})") ==
             "bad_layer",
         "no engine: a bad request is still refused as a request error");
  Setup tight = Make(true, 4);
  Expect(Code(tight, R"({"op":"encode","text":"hello world hello world","layer":2,"l0":"small"})") ==
             "too_long",
         "limits: a prompt over the context is refused");
}

// A params.safetensors written byte by byte.
void WriteParams(const std::filesystem::path& path, const Sae::Tensors& t) {
  struct Item {
    const char* name;
    const std::vector<float>* data;
    std::string shape;
  };
  const std::string in = std::to_string(t.d_in), sae = std::to_string(t.d_sae),
                    out = std::to_string(t.d_out);
  const Item items[] = {{"b_dec", &t.b_dec, "[" + out + "]"},
                        {"b_enc", &t.b_enc, "[" + sae + "]"},
                        {"threshold", &t.threshold, "[" + sae + "]"},
                        {"w_dec", &t.w_dec, "[" + sae + "," + out + "]"},
                        {"w_enc", &t.w_enc, "[" + in + "," + sae + "]"}};
  std::string header = "{";
  std::uint64_t offset = 0;
  for (const Item& item : items) {
    const std::uint64_t bytes = item.data->size() * sizeof(float);
    if (header.size() > 1)
      header += ",";
    header += "\"" + std::string(item.name) + "\":{\"dtype\":\"F32\",\"shape\":" +
              item.shape + ",\"data_offsets\":[" + std::to_string(offset) +
              "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += " ";
  std::ofstream file(path, std::ios::binary);
  const std::uint64_t length = header.size();
  file.write(reinterpret_cast<const char*>(&length), sizeof(length));
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const Item& item : items)
    file.write(reinterpret_cast<const char*>(item.data->data()),
               static_cast<std::streamsize>(item.data->size() * sizeof(float)));
}

void Catalog() {
  static std::atomic<int> serial{0};
  const auto root = std::filesystem::temp_directory_path() /
                    ("gemmascope-catalog-" + std::to_string(::getpid()) + "-" +
                     std::to_string(serial++));
  std::filesystem::remove_all(root);
  const auto good = root / "resid_post" / "layer_1_width_16k_l0_medium";
  const auto wrong = root / "resid_post" / "layer_2_width_16k_l0_small";
  const auto moved = root / "resid_post" / "layer_3_width_16k_l0_small";
  const auto other = root / "resid_post" / "layer_1_width_16k_l0_small";
  for (const auto& dir : {good, wrong, moved, other})
    std::filesystem::create_directories(dir);
  std::filesystem::create_directories(root / "resid_post" / "notes");
  const Sae::Tensors t = Tensors(11);
  for (const auto& dir : {good, wrong, moved, other})
    WriteParams(dir / "params.safetensors", t);
  const auto config = [](const char* hook, const char* model) {
    return std::string(R"({"hf_hook_point_in":")") + hook +
           R"(","hf_hook_point_out":")" + hook +
           R"(","width":16384,"model_name":")" + model +
           R"(","architecture":"jump_relu","l0":33,"affine_connection":false,"type":"sae"})";
  };
  std::ofstream(good / "config.json")
      << config("model.layers.1.output", "google/gemma-3-270m-it");
  std::ofstream(wrong / "config.json")
      << R"({"hf_hook_point_in":"x","width":65536,"architecture":"jump_relu"})";
  // A layer-1 SAE filed under layer 3, and a layer-1 SAE of another base.
  std::ofstream(moved / "config.json")
      << config("model.layers.1.output", "google/gemma-3-270m-it");
  std::ofstream(other / "config.json")
      << config("model.layers.1.output", "google/gemma-3-1b-it");
  const auto has = [](const std::vector<std::string>& notes, const std::string& folder,
                      const std::string& words) {
    for (const auto& n : notes)
      if (n.rfind("resid_post/" + folder + ": ", 0) == 0 && n.find(words) != std::string::npos)
        return true;
    return false;
  };
  std::vector<std::string> skipped;
  const SaeCatalog catalog = SaeCatalog::Scan(root, &skipped);
  Expect(catalog.entries().size() == 2 && skipped.size() == 3 &&
             has(skipped, "layer_2_width_16k_l0_small", "width differs") &&
             has(skipped, "layer_3_width_16k_l0_small", "is layer 1, the folder name layer 3") &&
             has(skipped, "notes", "not a Gemma Scope 2 SAE folder name"),
         "catalog: without a base, a bad name, a width mismatch and a hook of another "
         "layer are skipped with reasons (" + std::to_string(skipped.size()) + ")");
  // With the base (a 270M-shaped config): the SAE of another base too.
  std::string error;
  const auto base = ParseTextConfig(
      R"({"model_type":"gemma3_text","hidden_size":640,"num_hidden_layers":18,
          "num_attention_heads":4,"num_key_value_heads":1,"head_dim":256,
          "intermediate_size":2048,"vocab_size":300,"max_position_embeddings":64,
          "eos_token_id":[1]})",
      &error);
  Expect(base && base->BaseModelName() == "google/gemma-3-270m-it",
         "catalog: the 270M-shaped base names google/gemma-3-270m-it (" + error + ")");
  if (base) {
    std::vector<std::string> notes;
    const SaeCatalog strict = SaeCatalog::Scan(root, &notes, &*base);
    Expect(strict.entries().size() == 1 && notes.size() == 4 &&
               strict.entries()[0].name.Folder() == "resid_post/layer_1_width_16k_l0_medium" &&
               has(notes, "layer_1_width_16k_l0_small",
                   "model_name 'google/gemma-3-1b-it' is not the loaded base"),
           "catalog: with the base, an SAE of another base is skipped too (" +
               std::to_string(notes.size()) + ")");
  }
  // Lazy loading, on a catalog of the one good folder.
  std::filesystem::remove_all(other);
  const SaeCatalog kept = SaeCatalog::Scan(root, nullptr);
  Expect(kept.entries().size() == 1,
         "catalog: one SAE left once the other base's folder is gone");
  if (kept.entries().size() == 1) {
    const SaeName name = kept.entries()[0].name;
    Expect(!kept.Loaded(name), "catalog: nothing loads during the scan");
    const auto sae = kept.Get(name);
    const auto direct = Sae::FromTensors(Tensors(11), Config(1, 33), &error);
    std::vector<float> x(kHidden, 1.5F);
    Expect(sae && kept.Loaded(name) && sae->Encode(x) == direct->Encode(x),
           "catalog: loads on first use, the same parameters as written");
  }
  std::filesystem::remove_all(root);
}

}  // namespace

int main() {
  ListAndTokenize();
  Encode();
  Reconstruct();
  Generate();
  Limits();
  Catalog();
  return gemmascope_test::Finish();
}
