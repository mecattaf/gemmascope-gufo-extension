// SPDX-License-Identifier: MIT
// The tokenizer against Hugging Face `tokenizers` output, written by
// tools/reference/frontend_goldens.py:
//   tokenizer_test tiny   a small synthetic tokenizer.json (no model)
//   tokenizer_test model  the checkpoint's tokenizer.json in
//                         $GUFO_GEMMASCOPE_MODEL (skips without it)
#include <cstring>

#include "src/tokenizer.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;

namespace {

std::vector<TokenId> Ids(const Value& list) {
  std::vector<TokenId> out;
  for (const Value& v : list.items())
    out.push_back(static_cast<TokenId>(v.as_double()));
  return out;
}

std::string Show(const std::vector<TokenId>& ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size() && i < 24; ++i)
    out += (i ? "," : "") + std::to_string(ids[i]);
  return out + (ids.size() > 24 ? ",..." : "");
}

void Check(const Tokenizer& tokenizer, const Value& goldens,
           const std::string& label) {
  std::size_t encode_ok = 0, encode_n = 0, decode_ok = 0, decode_n = 0;
  for (const Value& c : goldens.find("encode")->items()) {
    const std::string text = c.member_str("text");
    const bool special = c.find("add_special_tokens")->as_bool();
    const auto want = Ids(*c.find("ids"));
    const auto got = tokenizer.Encode(text, special);
    ++encode_n;
    if (got == want) {
      ++encode_ok;
    } else {
      Expect(false, label + " encode " + c.member_str("name") + ": got " +
                        Show(got) + " want " + Show(want));
    }
  }
  for (const Value& c : goldens.find("decode")->items()) {
    const auto ids = Ids(*c.find("ids"));
    const bool skip = c.find("skip_special_tokens")->as_bool();
    const std::string want = c.member_str("text");
    const std::string got = tokenizer.Decode(ids, skip);
    ++decode_n;
    if (got == want) {
      ++decode_ok;
    } else {
      Expect(false, label + " decode " + c.member_str("name") + ": got '" +
                        got + "' want '" + want + "'");
    }
  }
  Expect(encode_n > 0 && encode_ok == encode_n,
         label + ": " + std::to_string(encode_ok) + "/" +
             std::to_string(encode_n) + " encodings equal tokenizers'");
  Expect(decode_n > 0 && decode_ok == decode_n,
         label + ": " + std::to_string(decode_ok) + "/" +
             std::to_string(decode_n) + " decodings equal tokenizers'");
}

int Tiny() {
  const auto dir = gemmascope_test::Fixtures() / "tiny_tokenizer";
  std::string error;
  const auto tokenizer = Tokenizer::Load(dir, &error);
  Expect(tokenizer.has_value(), "tiny: loads (" + error + ")");
  if (!tokenizer)
    return gemmascope_test::Finish();
  Check(*tokenizer, gemmascope_test::ReadJson(dir / "goldens.json"), "tiny");
  Expect(tokenizer->IsSpecial(2) && !tokenizer->IsSpecial(30) &&
             tokenizer->prefix_ids() == std::vector<TokenId>{2},
         "tiny: special flags and the <bos> post-processor");
  // Loader checks.
  const auto refused = [&](const std::string& json, const char* word,
                           const char* what) {
    error.clear();
    const bool ok = !Tokenizer::FromJson(json, &error) &&
                    error.find(word) != std::string::npos;
    Expect(ok, std::string("tiny: refuses ") + what + " (" + error + ")");
  };
  const std::string base = gemmascope_test::ReadText(dir / "tokenizer.json");
  const auto replaced = [&](const std::string& from, const std::string& to) {
    std::string out = base;
    const auto at = out.find(from);
    if (at != std::string::npos)
      out.replace(at, from.size(), to);
    return out;
  };
  refused(replaced("\"byte_fallback\": true", "\"byte_fallback\": false"),
          "byte_fallback", "a model without byte fallback");
  refused(replaced("\"MergedWithPrevious\"", "\"Isolated\""), "pre_tokenizer",
          "another pre-tokenizer");
  refused("{", "JSON", "text that is not JSON");
  return gemmascope_test::Finish();
}

int Model() {
  const auto dir = gemmascope_test::RequireDir("GUFO_GEMMASCOPE_MODEL");
  std::string error;
  const auto tokenizer = Tokenizer::Load(dir, &error);
  Expect(tokenizer.has_value(), "model: loads (" + error + ")");
  if (!tokenizer)
    return gemmascope_test::Finish();
  Expect(tokenizer->vocab_size() >= 262144 &&
             tokenizer->TokenIdOf("<start_of_turn>") == 105 &&
             tokenizer->TokenIdOf("<end_of_turn>") == 106 &&
             tokenizer->prefix_ids() == std::vector<TokenId>{2},
         "model: Gemma 3 vocabulary and <bos> post-processor");
  Check(*tokenizer,
        gemmascope_test::ReadJson(gemmascope_test::Fixtures() /
                                  "tokenizer_goldens.json"),
        "model");
  return gemmascope_test::Finish();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "model") == 0)
    return Model();
  return Tiny();
}
