// SPDX-License-Identifier: MIT
#include "src/sae.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <limits>
#include <stdexcept>
#include <thread>

namespace gufo::models::gemmascope {
namespace {

constexpr std::string_view kSiteNames[] = {"resid_post", "attn_out", "mlp_out",
                                           "transcoder"};

bool ReadAll(const std::filesystem::path& path, std::string* out,
             std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path.string();
    return false;
  }
  in.seekg(0, std::ios::end);
  const auto size = in.tellg();
  if (size < 0) {
    *error = "cannot size " + path.string();
    return false;
  }
  in.seekg(0, std::ios::beg);
  out->resize(static_cast<std::size_t>(size));
  if (size > 0 && !in.read(out->data(), size)) {
    *error = "cannot read " + path.string();
    return false;
  }
  return true;
}

std::optional<std::uint32_t> ParseUint(std::string_view text) {
  std::uint32_t value = 0;
  const auto* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, value);
  if (ec != std::errc{} || ptr != end || text.empty())
    return std::nullopt;
  if (text.size() > 1 && text[0] == '0')
    return std::nullopt;
  return value;
}

}  // namespace

std::string_view SiteName(Site site) noexcept {
  return kSiteNames[static_cast<std::size_t>(site)];
}

std::optional<Site> ParseSite(std::string_view name) noexcept {
  for (std::size_t i = 0; i < std::size(kSiteNames); ++i)
    if (kSiteNames[i] == name)
      return static_cast<Site>(i);
  return std::nullopt;
}

std::string WidthLabel(std::uint32_t width) {
  switch (width) {
    case 16384:
      return "16k";
    case 65536:
      return "65k";
    case 262144:
      return "262k";
    case 524288:
      return "524k";
    case 1048576:
      return "1m";
    default:
      return {};
  }
}

std::optional<std::uint32_t> ParseWidthLabel(std::string_view label) noexcept {
  if (label == "16k")
    return 16384U;
  if (label == "65k")
    return 65536U;
  if (label == "262k")
    return 262144U;
  if (label == "524k")
    return 524288U;
  if (label == "1m")
    return 1048576U;
  return std::nullopt;
}

bool IsL0Label(std::string_view label) noexcept {
  return label == "small" || label == "medium" || label == "big";
}

std::string SaeName::Folder() const {
  std::string out(SiteName(site));
  out += "/layer_" + std::to_string(layer) + "_width_" + WidthLabel(width) +
         "_l0_" + l0;
  if (affine)
    out += "_affine";
  return out;
}

std::optional<SaeName> ParseSaeFolder(std::string_view folder) {
  const auto slash = folder.find('/');
  if (slash == std::string_view::npos)
    return std::nullopt;
  const auto site = ParseSite(folder.substr(0, slash));
  if (!site)
    return std::nullopt;
  std::string_view rest = folder.substr(slash + 1);
  SaeName name;
  name.site = *site;
  constexpr std::string_view kLayer = "layer_";
  if (!rest.starts_with(kLayer))
    return std::nullopt;
  rest.remove_prefix(kLayer.size());
  const auto width_at = rest.find("_width_");
  if (width_at == std::string_view::npos)
    return std::nullopt;
  const auto layer = ParseUint(rest.substr(0, width_at));
  if (!layer)
    return std::nullopt;
  name.layer = *layer;
  rest.remove_prefix(width_at + 7);
  const auto l0_at = rest.find("_l0_");
  if (l0_at == std::string_view::npos)
    return std::nullopt;
  const auto width = ParseWidthLabel(rest.substr(0, l0_at));
  if (!width)
    return std::nullopt;
  name.width = *width;
  rest.remove_prefix(l0_at + 4);
  constexpr std::string_view kAffine = "_affine";
  if (rest.ends_with(kAffine)) {
    if (*site != Site::kTranscoder)
      return std::nullopt;
    name.affine = true;
    rest.remove_suffix(kAffine.size());
  }
  if (!IsL0Label(rest))
    return std::nullopt;
  name.l0 = std::string(rest);
  return name;
}

std::optional<SaeConfig> ParseSaeConfig(std::string_view text,
                                        std::string* error) {
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& e) {
    *error = std::string("SAE config.json is not JSON: ") + e.what();
    return std::nullopt;
  }
  if (!root.is_object()) {
    *error = "SAE config.json is not an object";
    return std::nullopt;
  }
  SaeConfig config;
  config.hook_in = root.member_str("hf_hook_point_in");
  config.hook_out = root.member_str("hf_hook_point_out");
  config.model_name = root.member_str("model_name");
  config.architecture = root.member_str("architecture");
  config.type = root.member_str("type", "sae");
  const json::Value* width = root.find("width");
  if (!width || width->as_size(0) == 0 ||
      width->as_size(0) > std::numeric_limits<std::uint32_t>::max()) {
    *error = "SAE config.json has no valid width";
    return std::nullopt;
  }
  config.width = static_cast<std::uint32_t>(width->as_size(0));
  config.l0 = root.member_double("l0", 0.0);
  if (const json::Value* affine = root.find("affine_connection"))
    config.affine = affine->as_bool(false);
  if (config.architecture != "jump_relu") {
    *error = "unsupported SAE architecture '" + config.architecture +
             "' (only jump_relu)";
    return std::nullopt;
  }
  if (config.hook_in.empty()) {
    *error = "SAE config.json names no hf_hook_point_in";
    return std::nullopt;
  }
  return config;
}

std::unique_ptr<Sae> Sae::FromTensors(Tensors t, SaeConfig config,
                                      std::string* error) {
  const auto fail = [&](const std::string& why) -> std::unique_ptr<Sae> {
    if (error)
      *error = why;
    return nullptr;
  };
  if (t.d_in == 0 || t.d_sae == 0 || t.d_out == 0)
    return fail("SAE dimensions must be positive");
  const std::size_t d_in = t.d_in, d_sae = t.d_sae, d_out = t.d_out;
  if (t.w_enc.size() != d_in * d_sae)
    return fail("w_enc must be [d_in, d_sae]");
  if (t.w_dec.size() != d_sae * d_out)
    return fail("w_dec must be [d_sae, d_out]");
  if (t.b_enc.size() != d_sae || t.threshold.size() != d_sae)
    return fail("b_enc and threshold must have d_sae values");
  if (t.b_dec.size() != d_out)
    return fail("b_dec must have d_out values");
  if (!t.w_skip.empty() && t.w_skip.size() != d_in * d_out)
    return fail("affine_skip_connection must be [d_in, d_out]");
  if (config.width != 0 && config.width != t.d_sae)
    return fail("config.json width " + std::to_string(config.width) +
                " differs from the parameters' " + std::to_string(t.d_sae));
  if (config.affine != !t.w_skip.empty())
    return fail(config.affine
                    ? "affine_connection is set but the skip matrix is absent"
                    : "a skip matrix is present but affine_connection is unset");
  if (t.w_skip.empty() && config.type != "transcoder" && d_in != d_out)
    return fail("an SAE must reconstruct its own input (d_in == d_out)");
  std::unique_ptr<Sae> sae(new Sae());
  sae->t_ = std::move(t);
  sae->config_ = std::move(config);
  return sae;
}

std::unique_ptr<Sae> Sae::Load(const std::filesystem::path& folder,
                               std::string* error) {
  std::string message;
  const auto fail = [&](const std::string& why) -> std::unique_ptr<Sae> {
    if (error)
      *error = folder.string() + ": " + why;
    return nullptr;
  };
  std::string text;
  if (!ReadAll(folder / "config.json", &text, &message))
    return fail(message);
  auto config = ParseSaeConfig(text, &message);
  if (!config)
    return fail(message);

  const std::filesystem::path params = folder / "params.safetensors";
  std::ifstream in(params, std::ios::binary);
  if (!in)
    return fail("cannot open params.safetensors");
  in.seekg(0, std::ios::end);
  const auto file_size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  safetensors::Header header;
  try {
    std::byte prefix[safetensors::kLengthBytes];
    if (!in.read(reinterpret_cast<char*>(prefix), sizeof(prefix)))
      return fail("params.safetensors is shorter than its length prefix");
    const std::uint64_t length = safetensors::HeaderLength(prefix, file_size);
    std::vector<std::byte> bytes(static_cast<std::size_t>(length));
    if (!in.read(reinterpret_cast<char*>(bytes.data()),
                 static_cast<std::streamsize>(length)))
      return fail("cannot read the params.safetensors header");
    header = safetensors::ParseHeader(bytes, file_size);
  } catch (const std::exception& e) {
    return fail(e.what());
  }

  const auto find = [&](std::string_view name) -> const safetensors::Tensor* {
    for (const auto& tensor : header.tensors)
      if (tensor.name == name)
        return &tensor;
    return nullptr;
  };
  const auto read = [&](std::string_view name, std::vector<std::uint64_t> shape,
                        std::vector<float>* out) -> bool {
    const safetensors::Tensor* tensor = find(name);
    if (!tensor) {
      message = "params.safetensors has no " + std::string(name);
      return false;
    }
    if (tensor->dtype != safetensors::Dtype::kF32) {
      message = std::string(name) + " is " +
                std::string(safetensors::Name(tensor->dtype)) +
                ", expected F32";
      return false;
    }
    if (tensor->shape != shape) {
      message = std::string(name) + " has an unexpected shape";
      return false;
    }
    std::uint64_t count = 1;
    for (const auto d : shape)
      count *= d;
    if (tensor->end - tensor->begin != count * sizeof(float)) {
      message = std::string(name) + " has an unexpected byte extent";
      return false;
    }
    out->resize(static_cast<std::size_t>(count));
    in.seekg(static_cast<std::streamoff>(header.payload_offset + tensor->begin));
    if (!in.read(reinterpret_cast<char*>(out->data()),
                 static_cast<std::streamsize>(count * sizeof(float)))) {
      message = "cannot read " + std::string(name);
      return false;
    }
    return true;
  };

  const safetensors::Tensor* w_enc = find("w_enc");
  const safetensors::Tensor* w_dec = find("w_dec");
  if (!w_enc || w_enc->shape.size() != 2 || !w_dec ||
      w_dec->shape.size() != 2)
    return fail("params.safetensors needs 2-D w_enc and w_dec");
  Tensors t;
  t.d_in = static_cast<std::uint32_t>(w_enc->shape[0]);
  t.d_sae = static_cast<std::uint32_t>(w_enc->shape[1]);
  t.d_out = static_cast<std::uint32_t>(w_dec->shape[1]);
  const std::uint64_t d_in = t.d_in, d_sae = t.d_sae, d_out = t.d_out;
  if (!read("w_enc", {d_in, d_sae}, &t.w_enc) ||
      !read("w_dec", {d_sae, d_out}, &t.w_dec) ||
      !read("b_enc", {d_sae}, &t.b_enc) ||
      !read("threshold", {d_sae}, &t.threshold) ||
      !read("b_dec", {d_out}, &t.b_dec))
    return fail(message);
  if (find("affine_skip_connection") &&
      !read("affine_skip_connection", {d_in, d_out}, &t.w_skip))
    return fail(message);
  auto sae = FromTensors(std::move(t), std::move(*config), &message);
  if (!sae)
    return fail(message);
  return sae;
}

std::size_t Sae::Bytes() const noexcept {
  return sizeof(float) * (t_.w_enc.size() + t_.b_enc.size() +
                          t_.threshold.size() + t_.w_dec.size() +
                          t_.b_dec.size() + t_.w_skip.size());
}

void Sae::PreActivations(std::span<const float> x, std::span<double> z) const {
  if (x.size() != t_.d_in || z.size() != t_.d_sae)
    throw std::invalid_argument("PreActivations: wrong vector sizes");
  const std::size_t d_sae = t_.d_sae;
  for (std::size_t j = 0; j < d_sae; ++j)
    z[j] = t_.b_enc[j];
  for (std::size_t i = 0; i < t_.d_in; ++i) {
    const double xi = x[i];
    if (xi == 0.0)
      continue;
    const float* row = t_.w_enc.data() + i * d_sae;
    for (std::size_t j = 0; j < d_sae; ++j)
      z[j] += xi * static_cast<double>(row[j]);
  }
}

SparseCode Sae::Encode(std::span<const float> x) const {
  std::vector<double> z(t_.d_sae);
  PreActivations(x, z);
  SparseCode code;
  for (std::uint32_t j = 0; j < t_.d_sae; ++j) {
    // JumpReLU as SAELens writes it: ReLU(z) * (z > threshold).
    if (z[j] > static_cast<double>(t_.threshold[j]) && z[j] > 0.0)
      code.push_back({j, static_cast<float>(z[j])});
  }
  return code;
}

std::vector<SparseCode> Sae::EncodeRows(std::span<const float> x,
                                        std::size_t tokens,
                                        unsigned threads) const {
  if (x.size() != tokens * t_.d_in)
    throw std::invalid_argument("EncodeRows: wrong input size");
  std::vector<SparseCode> codes(tokens);
  const auto run = [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r)
      codes[r] = Encode(x.subspan(r * t_.d_in, t_.d_in));
  };
  const std::size_t workers =
      std::max<std::size_t>(1, std::min<std::size_t>(threads, tokens));
  if (workers <= 1) {
    run(0, tokens);
    return codes;
  }
  std::vector<std::thread> pool;
  const std::size_t per = (tokens + workers - 1) / workers;
  for (std::size_t w = 0; w < workers; ++w) {
    const std::size_t begin = w * per;
    const std::size_t end = std::min(tokens, begin + per);
    if (begin < end)
      pool.emplace_back(run, begin, end);
  }
  for (auto& thread : pool)
    thread.join();
  return codes;
}

void Sae::Decode(const SparseCode& code, std::span<const float> x,
                 std::span<float> out) const {
  if (out.size() != t_.d_out)
    throw std::invalid_argument("Decode: wrong output size");
  const std::size_t d_out = t_.d_out;
  std::vector<double> acc(d_out);
  for (std::size_t d = 0; d < d_out; ++d)
    acc[d] = t_.b_dec[d];
  for (const Feature& f : code) {
    if (f.id >= t_.d_sae)
      throw std::invalid_argument("Decode: latent out of range");
    const double a = f.act;
    const float* row = t_.w_dec.data() + std::size_t{f.id} * d_out;
    for (std::size_t d = 0; d < d_out; ++d)
      acc[d] += a * static_cast<double>(row[d]);
  }
  if (has_skip()) {
    if (x.size() != t_.d_in)
      throw std::invalid_argument("Decode: a skip transcoder needs its input");
    for (std::size_t i = 0; i < t_.d_in; ++i) {
      const double xi = x[i];
      const float* row = t_.w_skip.data() + i * d_out;
      for (std::size_t d = 0; d < d_out; ++d)
        acc[d] += xi * static_cast<double>(row[d]);
    }
  }
  for (std::size_t d = 0; d < d_out; ++d)
    out[d] = static_cast<float>(acc[d]);
}

std::span<const float> Sae::DecoderRow(std::uint32_t feature) const {
  if (feature >= t_.d_sae)
    throw std::out_of_range("latent " + std::to_string(feature) +
                            " is outside the SAE's " +
                            std::to_string(t_.d_sae));
  return {t_.w_dec.data() + std::size_t{feature} * t_.d_out, t_.d_out};
}

std::vector<Feature> TopK(const SparseCode& code, std::size_t k) {
  std::vector<Feature> sorted = code;
  const auto before = [](const Feature& a, const Feature& b) {
    return a.act != b.act ? a.act > b.act : a.id < b.id;
  };
  if (k == 0 || k >= sorted.size()) {
    std::sort(sorted.begin(), sorted.end(), before);
    return sorted;
  }
  std::partial_sort(sorted.begin(),
                    sorted.begin() + static_cast<std::ptrdiff_t>(k),
                    sorted.end(), before);
  sorted.resize(k);
  return sorted;
}

Reconstruction Reconstruct(const Sae& sae, std::span<const float> x,
                           std::span<const float> target, std::size_t tokens,
                           const std::vector<SparseCode>& codes,
                           const std::vector<bool>& counted) {
  const std::size_t d_in = sae.d_in(), d_out = sae.d_out();
  if (x.size() != tokens * d_in || target.size() != tokens * d_out ||
      codes.size() != tokens || counted.size() != tokens)
    throw std::invalid_argument("Reconstruct: inconsistent sizes");
  Reconstruction r;
  r.l0.resize(tokens);
  r.norm.resize(tokens);
  r.error_norm.resize(tokens);
  std::vector<float> x_hat(d_out);
  std::vector<double> mean(d_out, 0.0);
  double error_sum = 0.0;
  double l0_sum = 0.0;
  for (std::size_t t = 0; t < tokens; ++t) {
    const auto xin = x.subspan(t * d_in, d_in);
    const auto y = target.subspan(t * d_out, d_out);
    sae.Decode(codes[t], xin, x_hat);
    double norm = 0.0, error = 0.0;
    for (std::size_t d = 0; d < d_out; ++d) {
      const double v = y[d];
      const double e = v - static_cast<double>(x_hat[d]);
      norm += v * v;
      error += e * e;
    }
    r.l0[t] = static_cast<std::uint32_t>(codes[t].size());
    r.norm[t] = std::sqrt(norm);
    r.error_norm[t] = std::sqrt(error);
    if (counted[t]) {
      ++r.counted;
      error_sum += error;
      l0_sum += static_cast<double>(codes[t].size());
      for (std::size_t d = 0; d < d_out; ++d)
        mean[d] += y[d];
    }
  }
  if (r.counted == 0) {
    r.l0_mean = std::numeric_limits<double>::quiet_NaN();
    r.fvu = std::numeric_limits<double>::quiet_NaN();
    return r;
  }
  for (auto& m : mean)
    m /= static_cast<double>(r.counted);
  double variance = 0.0;
  for (std::size_t t = 0; t < tokens; ++t) {
    if (!counted[t])
      continue;
    const auto y = target.subspan(t * d_out, d_out);
    for (std::size_t d = 0; d < d_out; ++d) {
      const double e = static_cast<double>(y[d]) - mean[d];
      variance += e * e;
    }
  }
  r.l0_mean = l0_sum / static_cast<double>(r.counted);
  r.fvu = (r.counted < 2 || variance == 0.0)
              ? std::numeric_limits<double>::quiet_NaN()
              : error_sum / variance;
  return r;
}

}  // namespace gufo::models::gemmascope
