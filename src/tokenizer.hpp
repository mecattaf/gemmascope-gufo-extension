// SPDX-License-Identifier: MIT
// Copyright (c) 2026 gufo contributors
// Copyright (c) 2026 mecattaf
//
// Adapted from gufo's src/models/embedding_gemma2/tokenizer.hpp at
// 06aea4c2a05a199eb053e10a14ec6ee4b858673f (MIT, LICENSES/gufo.txt): the same
// Gemma SentencePiece-style BPE. Changes: namespace; token ids are signed
// 32-bit; Decode and token texts added; the loader reads tokenizer.json with
// <gufo/ext/json.hpp> instead of gufo's private tokenizer_json parser; added
// tokens keep their `special` flag.
#ifndef GUFO_MODELS_GEMMASCOPE_TOKENIZER_HPP_
#define GUFO_MODELS_GEMMASCOPE_TOKENIZER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::gemmascope {

using TokenId = std::int32_t;

/// The Gemma 3 tokenizer. It reproduces the Hugging Face `tokenizers` output
/// for the checkpoint's tokenizer.json: added tokens in the text match first,
/// leftmost and longest; in the remaining text every space becomes U+2581
/// and the whole string merges as one BPE word (the Split pre-tokenizer then
/// finds no space); bytes of characters missing from the vocabulary fall
/// back to `<0xXX>` tokens. When asked, the post-processor's `<bos>` comes
/// first.
///
/// Only that configuration is accepted. Any other normalizer,
/// pre-tokenizer, model option or post-processor is an error.
class Tokenizer {
public:
  /// Reads and validates `<model_dir>/tokenizer.json`.
  [[nodiscard]] static std::optional<Tokenizer> Load(
      const std::filesystem::path& model_dir, std::string* error = nullptr);
  /// Reads tokenizer.json text (tests).
  [[nodiscard]] static std::optional<Tokenizer> FromJson(
      std::string_view text, std::string* error = nullptr);

  Tokenizer(Tokenizer&&) noexcept = default;
  Tokenizer& operator=(Tokenizer&&) noexcept = default;
  // The vocabulary index points into `tokens_`, so copies are not allowed.
  // Moves keep each string's buffer, so the `string_view` keys stay valid.
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;
  ~Tokenizer() = default;

  /// Encodes UTF-8 `text`. `add_special_tokens` applies the post-processor
  /// template (`<bos>` first for Gemma 3). Added tokens in the text are
  /// always recognized, as `tokenizers` does by default. Invalid UTF-8 never
  /// fails: the offending bytes fall back to byte tokens.
  [[nodiscard]] std::vector<TokenId> Encode(
      std::string_view text, bool add_special_tokens = false) const;

  /// The text of `tokens` as the checkpoint's decoder writes it: U+2581
  /// becomes a space, runs of byte tokens become their bytes (each byte of
  /// an invalid sequence becomes U+FFFD), and with `skip_special` the
  /// special added tokens are left out.
  [[nodiscard]] std::string Decode(std::span<const TokenId> tokens,
                                   bool skip_special = false) const;
  /// One token's vocabulary text as stored (`▁` for a space); empty outside
  /// the vocabulary.
  [[nodiscard]] std::string_view Piece(TokenId token) const noexcept;

  [[nodiscard]] std::size_t vocab_size() const { return tokens_.size(); }
  [[nodiscard]] std::optional<TokenId> TokenIdOf(
      std::string_view token) const;
  /// An added token marked `special` (`<bos>`, `<start_of_turn>`, ...).
  [[nodiscard]] bool IsSpecial(TokenId token) const noexcept;
  /// The ids the post-processor puts first when add_special_tokens is set.
  [[nodiscard]] const std::vector<TokenId>& prefix_ids() const noexcept {
    return prefix_ids_;
  }

private:
  Tokenizer() = default;

  struct Merge {
    std::uint32_t rank{0};
    TokenId new_id{0};
  };

  // U+2581 LOWER ONE EIGHTH BLOCK, the replacement for every ASCII space.
  static constexpr std::string_view kSpaceSymbol = "\xE2\x96\x81";

  struct AddedToken {
    std::string content;
    TokenId id{0};
  };

  [[nodiscard]] static std::uint64_t PairKey(TokenId left, TokenId right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left))
            << 32U) |
           static_cast<std::uint32_t>(right);
  }
  [[nodiscard]] const Merge* FindMerge(TokenId left, TokenId right) const;
  void EncodeSegment(std::string_view text, std::vector<TokenId>* out) const;
  // Length of the added token starting at text[pos], or 0.
  [[nodiscard]] std::size_t MatchAddedToken(std::string_view text,
                                            std::size_t pos,
                                            TokenId* id) const;

  friend struct TokenizerLoader;

  std::vector<std::string> tokens_;
  std::unordered_map<std::string_view, TokenId> ids_;
  std::unordered_map<std::uint64_t, Merge> merges_;
  std::vector<AddedToken> added_;  // longest first
  std::vector<bool> special_;      // per id
  std::vector<std::int16_t> byte_of_;  // per id: the byte of <0xXX>, else -1
  bool added_first_byte_[256]{};
  TokenId byte_tokens_[256]{};
  std::vector<TokenId> prefix_ids_;
  std::vector<TokenId> suffix_ids_;
};

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_TOKENIZER_HPP_
