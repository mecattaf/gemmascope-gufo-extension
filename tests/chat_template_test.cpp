// SPDX-License-Identifier: MIT
// The Gemma 3 template against transformers' apply_chat_template output
// (tests/fixtures/chat_template_goldens.json, written by
// tools/reference/frontend_goldens.py from google/gemma-3-270m-it's
// chat_template.jinja). No model needed.
#include "src/chat_template.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;

namespace {

std::vector<ChatMessage> Messages(const Value& list) {
  std::vector<ChatMessage> out;
  for (const Value& m : list.items()) {
    ChatMessage message;
    message.role = m.member_str("role");
    const Value& content = *m.find("content");
    if (content.is_string()) {
      message.is_string = true;
      message.parts.push_back({ContentPart::Kind::kText, content.str()});
    } else {
      message.is_string = false;
      for (const Value& part : content.items()) {
        if (part.member_str("type") == "image")
          message.parts.push_back({ContentPart::Kind::kImage, ""});
        else
          message.parts.push_back(
              {ContentPart::Kind::kText, part.member_str("text")});
      }
    }
    out.push_back(std::move(message));
  }
  return out;
}

}  // namespace

int main() {
  const Value goldens = gemmascope_test::ReadJson(
      gemmascope_test::Fixtures() / "chat_template_goldens.json");
  std::size_t checked = 0;
  for (const Value& c : goldens.find("cases")->items()) {
    const std::string name = c.member_str("name");
    const auto messages = Messages(*c.find("messages"));
    const bool generation = c.find("add_generation_prompt")->as_bool();
    if (c.contains("error")) {
      bool threw = false;
      try {
        (void)RenderChat(messages, generation);
      } catch (const TemplateError&) {
        threw = true;
      }
      Expect(threw, name + ": refused like the template");
    } else {
      const std::string got = RenderChat(messages, generation);
      const std::string want = c.member_str("rendered");
      Expect(got == want, name + (got == want ? "" : ": got " + got));
    }
    ++checked;
  }
  Expect(checked >= 20, "at least 20 golden cases (" + std::to_string(checked) + ")");
  Expect(PyStrip("\xE3\x80\x80 a b\t\n\xC2\xA0") == "a b",
         "strip: Python str.strip() whitespace, Unicode included");
  Expect(PyStrip("\xE2\x80\x8B" "a") == "\xE2\x80\x8B" "a",
         "strip: U+200B is not whitespace");
  return gemmascope_test::Finish();
}
