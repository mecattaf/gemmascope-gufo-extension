// SPDX-License-Identifier: MIT
// The /v1/systemone request and response bodies of the gemmascope-sae
// decision provider (docs/CONTRACT.md, schemas/*.schema.json).
#ifndef GUFO_MODELS_GEMMASCOPE_CONTRACT_HPP_
#define GUFO_MODELS_GEMMASCOPE_CONTRACT_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "src/chat_template.hpp"
#include "src/sae.hpp"

namespace gufo::models::gemmascope {

inline constexpr std::string_view kContractVersion = "gemmascope/1";

/// Limits the parser enforces.
inline constexpr std::size_t kMaxTopK = 256;
inline constexpr std::size_t kMaxNewTokens = 4096;
inline constexpr std::size_t kMaxSteer = 16;
inline constexpr std::size_t kMaxMessages = 256;
inline constexpr std::size_t kDefaultTopK = 16;
inline constexpr std::size_t kDefaultMaxTokens = 128;

/// A request the provider refuses. what() is "<code>: <reason>"; the host
/// answers HTTP 400 with it (std::invalid_argument).
class ContractError : public std::invalid_argument {
public:
  ContractError(std::string code, std::string reason)
      : std::invalid_argument(code + ": " + reason),
        code_(std::move(code)),
        reason_(std::move(reason)) {}
  [[nodiscard]] const std::string& code() const noexcept { return code_; }
  [[nodiscard]] const std::string& reason() const noexcept { return reason_; }

private:
  std::string code_;
  std::string reason_;
};

/// What the request asks the model to read: chat messages rendered with the
/// Gemma 3 template, or raw text that gets `<bos>` first.
struct Input {
  std::vector<ChatMessage> messages;
  std::optional<std::string> text;
  bool add_generation_prompt{false};
  [[nodiscard]] bool is_chat() const noexcept { return !text.has_value(); }
};

/// Which SAE: site, layer, width label and L0 size.
struct SaeSelector {
  Site site{Site::kResidPost};
  std::uint32_t layer{0};
  std::string width{"16k"};
  std::string l0{"medium"};
  [[nodiscard]] SaeName Name() const;
};

struct EncodeRequest {
  Input input;
  SaeSelector sae;
  std::size_t top_k{kDefaultTopK};
  bool include_bos{false};
};

struct ReconstructRequest {
  Input input;
  SaeSelector sae;
  bool include_bos{false};
};

struct Steer {
  SaeSelector sae;
  std::uint32_t feature{0};
  double alpha{0.0};
  /// "all" (prompt and generated tokens) or "generated".
  std::string apply_to{"all"};
};

struct GenerateRequest {
  Input input;
  std::size_t max_tokens{kDefaultMaxTokens};
  std::vector<Steer> steer;
};

struct ListRequest {};

struct TokenizeRequest {
  Input input;
};

using Request = std::variant<EncodeRequest, ReconstructRequest, GenerateRequest,
                             ListRequest, TokenizeRequest>;

/// Parses and checks a request body on its own: types, ranges, unknown
/// members, mutually exclusive inputs. Throws ContractError. A "model"
/// member is the host's and is ignored.
[[nodiscard]] Request ParseRequest(const json::Value& body);

/// What the loaded model and SAE root offer, to check a parsed request
/// against before running anything.
struct ModelInfo {
  std::string id;
  std::uint32_t num_layers{0};
  std::uint32_t hidden_size{0};
  std::size_t max_context{0};
};

struct SaeAvailability {
  SaeName name;
  double l0_value{0.0};
  std::uint32_t d_sae{0};
  std::string hook;
  bool loaded{false};
};

/// Throws ContractError for a layer outside the model, an SAE the root does
/// not hold (sae_not_found), a site this version does not read
/// (unsupported_site) or, for steering, a feature outside the SAE.
void CheckAgainstModel(const Request& request, const ModelInfo& model,
                       const std::vector<SaeAvailability>& saes);

// ---- Responses -----------------------------------------------------------

/// One token row of an answer.
struct TokenRow {
  std::size_t index{0};
  std::int32_t id{0};
  std::string text;  ///< The token's text as the decoder writes it alone.
};

struct EncodeResult {
  SaeAvailability sae;
  std::vector<std::int32_t> token_ids;  ///< Every token, BOS included.
  std::vector<TokenRow> rows;           ///< The tokens reported.
  std::vector<std::uint32_t> l0;        ///< Per reported row.
  std::vector<std::vector<Feature>> features;  ///< Per reported row.
  double l0_mean{0.0};
};

struct ReconstructResult {
  SaeAvailability sae;
  std::vector<std::int32_t> token_ids;
  std::vector<TokenRow> rows;
  std::vector<std::uint32_t> l0;
  std::vector<double> norm;
  std::vector<double> error_norm;
  double l0_mean{0.0};
  double fvu{0.0};
  std::size_t counted{0};
};

struct GenerateResult {
  std::string text;
  std::vector<std::int32_t> token_ids;  ///< Generated tokens only.
  std::size_t prompt_tokens{0};
  std::string finish_reason;  ///< "stop" or "length"
  std::vector<Steer> steer;
};

struct ListResult {
  ModelInfo model;
  std::vector<SaeAvailability> saes;
};

struct TokenizeResult {
  std::vector<std::int32_t> token_ids;
  std::vector<TokenRow> rows;
  std::string rendered;
};

[[nodiscard]] json::Value EncodeResponse(const EncodeResult& result);
[[nodiscard]] json::Value ReconstructResponse(const ReconstructResult& result);
[[nodiscard]] json::Value GenerateResponse(const GenerateResult& result);
[[nodiscard]] json::Value ListResponse(const ListResult& result);
[[nodiscard]] json::Value TokenizeResponse(const TokenizeResult& result);

/// A float written with its shortest round-trip float spelling (4.25, not
/// 4.25000011920929). NaN and infinities become null.
[[nodiscard]] json::Value FloatValue(float value);
/// A double rounded to 6 significant digits; NaN and infinities become null.
[[nodiscard]] json::Value MetricValue(double value);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_CONTRACT_HPP_
