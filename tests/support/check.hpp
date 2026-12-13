// SPDX-License-Identifier: MIT
// Minimal test helpers. The PASS/FAIL line style follows the extension
// tests of twstagg/qwen3-embedding-gufo-extension and gemma4-gufo-extension.
#ifndef GEMMASCOPE_TESTS_CHECK_HPP_
#define GEMMASCOPE_TESTS_CHECK_HPP_

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>

namespace gemmascope_test {

inline int failures = 0;

inline void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

inline std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path.string().c_str());
    std::exit(1);
  }
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

inline gufo::json::Value ReadJson(const std::filesystem::path& path) {
  return gufo::json::parse(ReadText(path));
}

inline std::filesystem::path Fixtures() { return GUFO_GEMMASCOPE_FIXTURES; }

/// The directory an environment variable names, or exit 77 (skip).
inline std::filesystem::path RequireDir(const char* variable) {
  const char* value = std::getenv(variable);
  if (value == nullptr || *value == '\0' ||
      !std::filesystem::is_directory(value)) {
    std::printf("SKIP  set %s to run this test\n", variable);
    std::exit(77);
  }
  return value;
}

/// A metric in short scientific notation ("3.2e-08"), so that small errors
/// are not printed as 0.000000.
inline std::string Sci(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.3g", value);
  return text;
}

inline int Finish() {
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}

}  // namespace gemmascope_test

#endif  // GEMMASCOPE_TESTS_CHECK_HPP_
