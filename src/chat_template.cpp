// SPDX-License-Identifier: MIT
#include "src/chat_template.hpp"

#include <cstdint>

namespace gufo::models::gemmascope {
namespace {

// Decodes the UTF-8 character at text[pos]; returns its length (1 for an
// invalid byte, which is never whitespace) and the code point.
std::size_t Decode(std::string_view text, std::size_t pos, char32_t* cp) {
  const auto b0 = static_cast<unsigned char>(text[pos]);
  if (b0 < 0x80) {
    *cp = b0;
    return 1;
  }
  std::size_t length = 0;
  char32_t value = 0;
  if ((b0 & 0xE0U) == 0xC0U) {
    length = 2;
    value = b0 & 0x1FU;
  } else if ((b0 & 0xF0U) == 0xE0U) {
    length = 3;
    value = b0 & 0x0FU;
  } else if ((b0 & 0xF8U) == 0xF0U) {
    length = 4;
    value = b0 & 0x07U;
  } else {
    *cp = 0xFFFFFFFFU;
    return 1;
  }
  if (pos + length > text.size()) {
    *cp = 0xFFFFFFFFU;
    return 1;
  }
  for (std::size_t i = 1; i < length; ++i) {
    const auto b = static_cast<unsigned char>(text[pos + i]);
    if ((b & 0xC0U) != 0x80U) {
      *cp = 0xFFFFFFFFU;
      return 1;
    }
    value = (value << 6U) | (b & 0x3FU);
  }
  *cp = value;
  return length;
}

// Python's str.isspace(): bidirectional type WS, B or S, or category Zs.
bool IsPySpace(char32_t c) {
  switch (c) {
    case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D:
    case 0x1C: case 0x1D: case 0x1E: case 0x1F: case 0x20:
    case 0x85: case 0xA0: case 0x1680:
    case 0x2028: case 0x2029: case 0x202F: case 0x205F: case 0x3000:
      return true;
    default:
      return c >= 0x2000 && c <= 0x200A;
  }
}

}  // namespace

std::string_view PyStrip(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size()) {
    char32_t cp = 0;
    const std::size_t length = Decode(text, begin, &cp);
    if (!IsPySpace(cp))
      break;
    begin += length;
  }
  std::size_t end = text.size();
  while (end > begin) {
    // Step back to the start of the last character.
    std::size_t start = end - 1;
    while (start > begin &&
           (static_cast<unsigned char>(text[start]) & 0xC0U) == 0x80U &&
           end - start < 4)
      --start;
    char32_t cp = 0;
    const std::size_t length = Decode(text, start, &cp);
    if (start + length != end || !IsPySpace(cp))
      break;
    end = start;
  }
  return text.substr(begin, end - begin);
}

std::string RenderChat(const std::vector<ChatMessage>& messages,
                       bool add_generation_prompt) {
  std::string out = "<bos>";
  std::string first_user_prefix;
  std::size_t first = 0;
  if (!messages.empty() && messages[0].role == "system") {
    const ChatMessage& system = messages[0];
    if (system.is_string) {
      first_user_prefix =
          system.parts.empty() ? std::string() : system.parts[0].text;
    } else {
      if (system.parts.empty())
        throw TemplateError("the system message has no content part");
      first_user_prefix = system.parts[0].text;
    }
    first_user_prefix += "\n\n";
    first = 1;
  }
  for (std::size_t i = first; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    const std::size_t index0 = i - first;
    if ((message.role == "user") != (index0 % 2 == 0))
      throw TemplateError(
          "Conversation roles must alternate user/assistant/user/assistant/...");
    const std::string role =
        message.role == "assistant" ? std::string("model") : message.role;
    out += "<start_of_turn>" + role + "\n";
    if (index0 == 0)
      out += first_user_prefix;
    for (const ContentPart& part : message.parts) {
      if (part.kind == ContentPart::Kind::kImage)
        out += "<start_of_image>";
      else
        out += PyStrip(part.text);
    }
    out += "<end_of_turn>\n";
  }
  if (add_generation_prompt)
    out += "<start_of_turn>model\n";
  return out;
}

}  // namespace gufo::models::gemmascope
