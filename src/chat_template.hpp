// SPDX-License-Identifier: MIT
// The Gemma 3 chat template and the BOS policy of the decision contract.
#ifndef GUFO_MODELS_GEMMASCOPE_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_GEMMASCOPE_CHAT_TEMPLATE_HPP_

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::gemmascope {

/// One part of a message's content. Text parts are rendered; image parts
/// render the template's `<start_of_image>` marker (the contract refuses
/// them: this extension reads no pictures).
struct ContentPart {
  enum class Kind { kText, kImage } kind{Kind::kText};
  std::string text;
};

struct ChatMessage {
  std::string role;
  /// A string content is one text part with `is_string` set: the template
  /// renders both alike except for the system prefix, which takes a string
  /// whole and a list's first part.
  std::vector<ContentPart> parts;
  bool is_string{true};
};

class TemplateError : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

/// Renders `messages` as the Gemma 3 template does (chat_template.jinja of
/// google/gemma-3-270m-it@ac82b4e8 and gemma-3-27b-it): `<bos>`; a leading
/// system message becomes a prefix of the first turn, its content plus two
/// newlines (not trimmed); then every message as
/// `<start_of_turn>{role}\n{content | trim}<end_of_turn>\n` with
/// role "assistant" written "model"; users on even turns, others on odd
/// turns (else TemplateError, as the template's raise_exception); and with
/// `add_generation_prompt`, `<start_of_turn>model\n`. Jinja's trim is
/// Python's str.strip(): every Unicode whitespace character at either end.
[[nodiscard]] std::string RenderChat(const std::vector<ChatMessage>& messages,
                                     bool add_generation_prompt);

/// Python str.strip() over UTF-8 (the characters str.isspace() accepts).
[[nodiscard]] std::string_view PyStrip(std::string_view text);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_CHAT_TEMPLATE_HPP_
