// SPDX-License-Identifier: MIT
// Copyright (c) 2026 gufo contributors
// Copyright (c) 2026 mecattaf
//
// Adapted from gufo's src/models/embedding_gemma2/tokenizer_loader.cpp at
// 06aea4c2a05a199eb053e10a14ec6ee4b858673f (MIT, LICENSES/gufo.txt): the same
// checks, in the same order, over <gufo/ext/json.hpp> instead of gufo's
// private Rust tokenizer_json parser (not part of the extension API). Added
// tokens keep their `special` flag; byte tokens are indexed for Decode.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/tokenizer.hpp"

namespace gufo::models::gemmascope {
namespace {

using json::Value;

constexpr std::uintmax_t kMaximumTokenizerBytes = 512ULL << 20U;
constexpr std::size_t kMaximumTokenId = 1U << 24U;

bool ReadFile(const std::filesystem::path& path, std::string* contents,
              std::string* error) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) {
    *error = "cannot stat " + path.string() + ": " + ec.message();
    return false;
  }
  if (size > kMaximumTokenizerBytes) {
    *error = "unexpectedly large " + path.string();
    return false;
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    *error = "cannot open " + path.string();
    return false;
  }
  contents->resize(static_cast<std::size_t>(size));
  input.read(contents->data(), static_cast<std::streamsize>(size));
  if (!input) {
    *error = "cannot read " + path.string();
    return false;
  }
  return true;
}

const Value* Member(const Value& object, const char* key) {
  const Value* v = object.find(key);
  return (v && !v->is_null()) ? v : nullptr;
}

std::string Str(const Value& object, const char* key) {
  const Value* v = object.find(key);
  return (v && v->is_string()) ? v->str() : std::string();
}

bool Flag(const Value& object, const char* key) {
  const Value* v = object.find(key);
  return v && v->as_bool(false);
}

// The string pattern of a {"String": ...} pattern object.
std::string PatternString(const Value& object) {
  const Value* pattern = object.find("pattern");
  return pattern ? Str(*pattern, "String") : std::string();
}

bool TokenIdValue(const Value& v, std::size_t* id) {
  const std::size_t n = v.as_size(kMaximumTokenId + 1);
  if (n > kMaximumTokenId)
    return false;
  *id = n;
  return true;
}

}  // namespace

struct TokenizerLoader {
  static bool Run(const Value& root, Tokenizer* t, std::string* error);
};

bool TokenizerLoader::Run(const Value& root, Tokenizer* t,
                          std::string* error) {
  if (!root.is_object()) {
    *error = "tokenizer.json is not an object";
    return false;
  }
  if (Member(root, "truncation") || Member(root, "padding")) {
    *error = "truncation and padding are not supported";
    return false;
  }
  const Value* normalizer = Member(root, "normalizer");
  if (!normalizer || Str(*normalizer, "type") != "Replace" ||
      PatternString(*normalizer) != " " ||
      Str(*normalizer, "content") != Tokenizer::kSpaceSymbol) {
    *error = "normalizer must replace ' ' with U+2581";
    return false;
  }
  const Value* pre = Member(root, "pre_tokenizer");
  if (!pre || Str(*pre, "type") != "Split" || PatternString(*pre) != " " ||
      Str(*pre, "behavior") != "MergedWithPrevious" || Flag(*pre, "invert")) {
    *error = "pre_tokenizer must split on ' ' (MergedWithPrevious)";
    return false;
  }
  const Value* model = Member(root, "model");
  if (!model || !model->is_object()) {
    *error = "model is missing";
    return false;
  }
  const Value* vocab = Member(*model, "vocab");
  if (!vocab || !vocab->is_object()) {
    *error = "model.vocab is missing";
    return false;
  }
  if (vocab->empty()) {
    *error = "model.vocab is empty";
    return false;
  }
  std::vector<char> present;
  t->tokens_.reserve(vocab->size());
  present.reserve(vocab->size());
  for (const auto& [token, id_value] : vocab->members()) {
    std::size_t id = 0;
    if (!TokenIdValue(id_value, &id)) {
      *error = "model.vocab has an invalid id for '" + token + "'";
      return false;
    }
    if (id >= t->tokens_.size()) {
      t->tokens_.resize(id + 1);
      present.resize(t->tokens_.size(), 0);
    }
    if (present[id] != 0) {
      *error = "model.vocab repeats id " + std::to_string(id);
      return false;
    }
    present[id] = 1;
    t->tokens_[id] = token;
  }
  if (std::find(present.begin(), present.end(), 0) != present.end()) {
    *error = "model.vocab ids are not contiguous";
    return false;
  }

  std::vector<std::pair<std::size_t, bool>> added_ids;
  if (const Value* added = Member(root, "added_tokens")) {
    if (!added->is_array()) {
      *error = "added_tokens must be an array";
      return false;
    }
    for (const Value& item : added->items()) {
      std::size_t id = 0;
      const Value* id_value = item.find("id");
      const std::string content = Str(item, "content");
      if (!id_value || !TokenIdValue(*id_value, &id) || content.empty()) {
        *error = "invalid added_tokens entry";
        return false;
      }
      if (Flag(item, "single_word")) {
        *error = "added token option 'single_word' is not supported";
        return false;
      }
      if (Flag(item, "lstrip")) {
        *error = "added token option 'lstrip' is not supported";
        return false;
      }
      if (Flag(item, "rstrip")) {
        *error = "added token option 'rstrip' is not supported";
        return false;
      }
      if (Flag(item, "normalized")) {
        *error = "added token option 'normalized' is not supported";
        return false;
      }
      if (id >= t->tokens_.size()) {
        t->tokens_.resize(id + 1);
      }
      if (t->tokens_[id].empty()) {
        t->tokens_[id] = content;
      } else if (t->tokens_[id] != content) {
        *error = "added token '" + content +
                 "' conflicts with vocabulary id " + std::to_string(id);
        return false;
      }
      t->added_.push_back({content, static_cast<TokenId>(id)});
      added_ids.emplace_back(id, Flag(item, "special"));
    }
  }
  std::stable_sort(
      t->added_.begin(), t->added_.end(),
      [](const Tokenizer::AddedToken& a, const Tokenizer::AddedToken& b) {
        return a.content.size() > b.content.size();
      });
  for (const Tokenizer::AddedToken& token : t->added_) {
    t->added_first_byte_[static_cast<unsigned char>(token.content[0])] = true;
  }
  t->special_.assign(t->tokens_.size(), false);
  for (const auto& [id, special] : added_ids) {
    t->special_[id] = special;
  }

  t->ids_.reserve(t->tokens_.size());
  for (std::size_t id = 0; id < t->tokens_.size(); ++id) {
    if (t->tokens_[id].empty()) {
      continue;
    }
    if (!t->ids_.emplace(t->tokens_[id], static_cast<TokenId>(id)).second) {
      *error = "duplicate token '" + t->tokens_[id] + "' in the vocabulary";
      return false;
    }
  }

  if (Str(*model, "type") != "BPE") {
    *error = "model.type must be BPE";
    return false;
  }
  if (Member(*model, "dropout")) {
    *error = "model.dropout is not supported";
    return false;
  }
  if (!Str(*model, "continuing_subword_prefix").empty()) {
    *error = "model.continuing_subword_prefix is not supported";
    return false;
  }
  if (!Str(*model, "end_of_word_suffix").empty()) {
    *error = "model.end_of_word_suffix is not supported";
    return false;
  }
  if (Flag(*model, "ignore_merges")) {
    *error = "model.ignore_merges is not supported";
    return false;
  }
  if (!Flag(*model, "byte_fallback")) {
    *error = "model.byte_fallback must be true";
    return false;
  }
  if (const Value* unk = Member(*model, "unk_token");
      unk && t->ids_.find(unk->str()) == t->ids_.end()) {
    *error = "model.unk_token is not in the vocabulary";
    return false;
  }

  t->byte_of_.assign(t->tokens_.size(), -1);
  for (std::size_t byte = 0; byte < 256; ++byte) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    const std::string name =
        std::string("<0x") + kHex[byte >> 4U] + kHex[byte & 0xFU] + ">";
    const auto it = t->ids_.find(name);
    if (it == t->ids_.end()) {
      *error = "the vocabulary lacks the <0xXX> byte-fallback tokens";
      return false;
    }
    t->byte_tokens_[byte] = it->second;
    t->byte_of_[static_cast<std::size_t>(it->second)] =
        static_cast<std::int16_t>(byte);
  }

  const Value* merges = Member(*model, "merges");
  if (!merges || !merges->is_array()) {
    *error = "model.merges is missing";
    return false;
  }
  t->merges_.reserve(merges->size());
  std::string joined;
  std::uint32_t rank = 0;
  for (const Value& entry : merges->items()) {
    if (!entry.is_array() || entry.size() != 2 ||
        !entry.items()[0].is_string() || !entry.items()[1].is_string()) {
      *error = "invalid model.merges: entry " + std::to_string(rank) +
               " is not a pair of strings";
      return false;
    }
    const std::string& left = entry.items()[0].str();
    const std::string& right = entry.items()[1].str();
    joined = left + right;
    const auto left_it = t->ids_.find(left);
    const auto right_it = t->ids_.find(right);
    const auto joined_it = t->ids_.find(joined);
    if (left_it == t->ids_.end() || right_it == t->ids_.end() ||
        joined_it == t->ids_.end()) {
      *error = "model.merges entry " + std::to_string(rank) +
               " references a token missing from the vocabulary";
      return false;
    }
    // A repeated pair keeps its last entry, as the donor does and as
    // `tokenizers` builds its merge map (collecting into a hash map).
    t->merges_[Tokenizer::PairKey(left_it->second, right_it->second)] =
        Tokenizer::Merge{rank, joined_it->second};
    ++rank;
  }

  // Post-processor: a TemplateProcessing whose `single` template is special
  // tokens around sequence A.
  if (const Value* post = Member(root, "post_processor")) {
    if (Str(*post, "type") != "TemplateProcessing") {
      *error = "post_processor must be a TemplateProcessing";
      return false;
    }
    const Value* single = post->find("single");
    const Value* specials = post->find("special_tokens");
    if (!single || !single->is_array() || !specials ||
        !specials->is_object()) {
      *error = "post_processor needs single and special_tokens";
      return false;
    }
    bool seen_sequence = false;
    for (const Value& piece : single->items()) {
      if (const Value* sequence = piece.find("Sequence")) {
        if (seen_sequence || Str(*sequence, "id") != "A") {
          *error = "post_processor single template must hold sequence A once";
          return false;
        }
        seen_sequence = true;
        continue;
      }
      const Value* special = piece.find("SpecialToken");
      if (!special) {
        *error = "unknown post_processor template piece";
        return false;
      }
      const Value* entry = specials->find(Str(*special, "id"));
      const Value* ids = entry ? entry->find("ids") : nullptr;
      if (!ids || !ids->is_array()) {
        *error = "post_processor special token without ids";
        return false;
      }
      for (const Value& id_value : ids->items()) {
        std::size_t id = 0;
        if (!TokenIdValue(id_value, &id) || id >= t->tokens_.size()) {
          *error = "post_processor special token id out of range";
          return false;
        }
        (seen_sequence ? t->suffix_ids_ : t->prefix_ids_)
            .push_back(static_cast<TokenId>(id));
      }
    }
    if (!seen_sequence) {
      *error = "post_processor single template lacks sequence A";
      return false;
    }
  }
  return true;
}

std::optional<Tokenizer> Tokenizer::FromJson(std::string_view text,
                                             std::string* error) {
  Tokenizer tokenizer;
  std::string message;
  try {
    const Value root = json::parse(text);
    if (TokenizerLoader::Run(root, &tokenizer, &message)) {
      return tokenizer;
    }
  } catch (const std::exception& e) {
    message = std::string("tokenizer.json is not JSON: ") + e.what();
  }
  if (error != nullptr) {
    *error = std::move(message);
  }
  return std::nullopt;
}

std::optional<Tokenizer> Tokenizer::Load(
    const std::filesystem::path& model_dir, std::string* error) {
  const std::filesystem::path path = model_dir / "tokenizer.json";
  std::string contents;
  std::string message;
  if (!ReadFile(path, &contents, &message)) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::nullopt;
  }
  auto tokenizer = FromJson(contents, &message);
  if (!tokenizer && error != nullptr) {
    *error = path.string() + ": " + message;
  }
  return tokenizer;
}

}  // namespace gufo::models::gemmascope
