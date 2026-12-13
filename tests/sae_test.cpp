// SPDX-License-Identifier: MIT
// T0: the SAE library against a float64 numpy reference on synthetic
// parameters (tests/fixtures/sae_t0, written by tools/reference/sae_t0.py),
// plus edge cases built in memory. No model needed.
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "src/sae.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gufo::json::Value;

namespace {

std::vector<float> Floats(const Value& array) {
  std::vector<float> out;
  for (const Value& v : array.items())
    out.push_back(static_cast<float>(v.as_double()));
  return out;
}

// Compares one synthetic SAE with the numpy reference.
void CheckAgainstReference(const std::string& label, const Value& expected) {
  const auto folder =
      gemmascope_test::Fixtures() / "sae_t0" / expected.member_str("folder");
  std::string error;
  const auto sae = Sae::Load(folder, &error);
  Expect(sae != nullptr, label + ": loads (" + error + ")");
  if (!sae)
    return;
  Expect(sae->d_in() == expected.member_size("d_in") &&
             sae->d_sae() == expected.member_size("d_sae") &&
             sae->d_out() == expected.member_size("d_out"),
         label + ": dimensions");
  Expect(sae->has_skip() == expected.find("affine")->as_bool(),
         label + ": skip connection presence");

  const Value& tokens = *expected.find("tokens");
  const std::size_t n = tokens.size();
  std::vector<float> x, target;
  std::vector<SparseCode> codes;
  double worst_act = 0.0, worst_hat = 0.0;
  bool sets_equal = true, topk_equal = true;
  std::size_t boundary = 0;
  for (const Value& token : tokens.items()) {
    const std::vector<float> xi = Floats(*token.find("x"));
    x.insert(x.end(), xi.begin(), xi.end());
    const std::vector<float> yi = Floats(*token.find("target"));
    target.insert(target.end(), yi.begin(), yi.end());
    const SparseCode code = sae->Encode(xi);
    codes.push_back(code);
    std::set<std::uint32_t> near;
    for (const Value& id : token.find("near_threshold")->items())
      near.insert(static_cast<std::uint32_t>(id.as_double()));
    boundary += near.size();
    std::map<std::uint32_t, double> ref;
    for (const Value& pair : token.find("active")->items())
      ref[static_cast<std::uint32_t>(pair.items()[0].as_double())] =
          pair.items()[1].as_double();
    std::map<std::uint32_t, double> got;
    for (const Feature& f : code)
      got[f.id] = f.act;
    for (const auto& [id, act] : ref) {
      if (near.count(id))
        continue;
      const auto it = got.find(id);
      if (it == got.end()) {
        sets_equal = false;
        continue;
      }
      worst_act = std::max(worst_act, std::fabs(it->second - act) /
                                          std::max(std::fabs(act), 1e-6));
    }
    for (const auto& [id, act] : got)
      if (!near.count(id) && !ref.count(id))
        sets_equal = false;
    // Decode against the reference x_hat (computed from the reference's
    // float32-rounded activations).
    std::vector<float> hat(sae->d_out());
    sae->Decode(code, xi, hat);
    const std::vector<float> ref_hat = Floats(*token.find("x_hat"));
    double num = 0.0, den = 0.0;
    for (std::size_t d = 0; d < hat.size(); ++d) {
      num += (hat[d] - ref_hat[d]) * (hat[d] - ref_hat[d]);
      den += static_cast<double>(ref_hat[d]) * ref_hat[d];
    }
    worst_hat = std::max(worst_hat, std::sqrt(num / std::max(den, 1e-30)));
    std::vector<std::uint32_t> top_ref;
    for (const Value& id : token.find("top5")->items())
      top_ref.push_back(static_cast<std::uint32_t>(id.as_double()));
    std::vector<std::uint32_t> top_got;
    for (const Feature& f : TopK(code, 5))
      top_got.push_back(f.id);
    if (top_got != top_ref)
      topk_equal = false;
  }
  Expect(sets_equal, label + ": active latent sets equal the reference (" +
                         std::to_string(boundary) +
                         " near-threshold latents excluded)");
  Expect(worst_act <= 1e-5,
         label + ": activations within 1e-5 relative (worst " +
             gemmascope_test::Sci(worst_act) + ")");
  Expect(worst_hat <= 1e-5, label + ": x_hat within 1e-5 relative (worst " +
                                gemmascope_test::Sci(worst_hat) + ")");
  Expect(topk_equal, label + ": top-5 ids equal the reference");

  std::vector<bool> counted(n, true);
  const Reconstruction r = Reconstruct(*sae, x, target, n, codes, counted);
  const double fvu = expected.member_double("fvu");
  const double l0 = expected.member_double("l0_mean");
  Expect(std::fabs(r.fvu - fvu) <= 1e-6 * std::max(1.0, fvu),
         label + ": FVU " + std::to_string(r.fvu) + " vs " +
             std::to_string(fvu));
  Expect(std::fabs(r.l0_mean - l0) < 1e-9, label + ": mean L0");

  const auto threaded = sae->EncodeRows(x, n, 4);
  Expect(threaded == codes, label + ": EncodeRows on 4 threads equals Encode");
}

std::unique_ptr<Sae> Tiny(std::vector<float> w_enc, std::vector<float> b_enc,
                          std::vector<float> threshold, std::uint32_t d_in,
                          std::uint32_t d_sae) {
  Sae::Tensors t;
  t.d_in = d_in;
  t.d_sae = d_sae;
  t.d_out = d_in;
  t.w_enc = std::move(w_enc);
  t.b_enc = std::move(b_enc);
  t.threshold = std::move(threshold);
  t.w_dec.assign(std::size_t{d_sae} * d_in, 0.0F);
  for (std::uint32_t j = 0; j < d_sae; ++j)
    t.w_dec[std::size_t{j} * d_in + j % d_in] = 1.0F;
  t.b_dec.assign(d_in, 0.5F);
  SaeConfig config;
  config.width = d_sae;
  config.architecture = "jump_relu";
  config.hook_in = "test";
  std::string error;
  auto sae = Sae::FromTensors(std::move(t), config, &error);
  if (!sae)
    std::printf("FromTensors: %s\n", error.c_str());
  return sae;
}

void EdgeCases() {
  // z = x W_enc + b_enc with x = (1, 0): z_j = W_enc[0][j] + b_enc[j].
  // Latent 0: z == threshold (inactive: strict >). Latent 1: just above.
  // Latent 2: z = -0.5 > threshold -1 but ReLU zeroes it. Latent 3: big.
  const auto sae = Tiny({0.25F, 0.5F, -0.5F, 3.0F,  //
                         9.0F, 9.0F, 9.0F, 9.0F},
                        {0.0F, 0.0F, 0.0F, 0.0F},
                        {0.25F, 0.4999F, -1.0F, 1.0F}, 2, 4);
  Expect(sae != nullptr, "edge: tiny SAE builds");
  if (!sae)
    return;
  const std::vector<float> x = {1.0F, 0.0F};
  const SparseCode code = sae->Encode(x);
  Expect(code.size() == 2 && code[0].id == 1 && code[0].act == 0.5F &&
             code[1].id == 3 && code[1].act == 3.0F,
         "edge: z == threshold is inactive, ReLU applies below zero");
  std::vector<float> hat(2);
  sae->Decode(code, {}, hat);
  // Latent 1 writes dimension 1, latent 3 dimension 1: 0.5 + 0.5 + 3.
  Expect(hat[0] == 0.5F && hat[1] == 4.0F, "edge: decode adds b_dec and rows");
  const auto row = sae->DecoderRow(3);
  Expect(row.size() == 2 && row[1] == 1.0F, "edge: decoder row");
  bool threw = false;
  try {
    (void)sae->DecoderRow(4);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  Expect(threw, "edge: decoder row out of range throws");

  const SparseCode ties = {{7, 1.0F}, {2, 2.0F}, {3, 1.0F}, {9, 2.0F}};
  const auto top = TopK(ties, 3);
  Expect(top.size() == 3 && top[0].id == 2 && top[1].id == 9 &&
             top[2].id == 3,
         "edge: top-k orders by activation, ties by lower id");
  Expect(TopK(ties, 0).size() == 4, "edge: top_k 0 returns every latent");

  // FromTensors rejects inconsistent shapes and config mismatches.
  Sae::Tensors bad;
  bad.d_in = 2;
  bad.d_sae = 2;
  bad.d_out = 2;
  bad.w_enc.assign(3, 0.0F);
  SaeConfig config;
  config.architecture = "jump_relu";
  std::string error;
  Expect(Sae::FromTensors(bad, config, &error) == nullptr &&
             error.find("w_enc") != std::string::npos,
         "edge: wrong w_enc size is refused");

  // Reconstruction aggregates leave out uncounted tokens; one counted token
  // has no variance, so FVU is NaN.
  std::vector<float> xs = {1.0F, 0.0F, 0.0F, 1.0F};
  std::vector<SparseCode> codes = {sae->Encode({xs.data(), 2}),
                                   sae->Encode({xs.data() + 2, 2})};
  const Reconstruction r =
      Reconstruct(*sae, xs, xs, 2, codes, std::vector<bool>{true, false});
  Expect(r.counted == 1 && std::isnan(r.fvu) && r.l0_mean == 2.0,
         "edge: aggregates count only masked-in tokens");
}

void Names() {
  const auto name = ParseSaeFolder("resid_post/layer_31_width_16k_l0_small");
  Expect(name && name->site == Site::kResidPost && name->layer == 31 &&
             name->width == 16384 && name->l0 == "small" && !name->affine,
         "names: resid_post folder parses");
  Expect(name && name->Folder() == "resid_post/layer_31_width_16k_l0_small",
         "names: folder round trip");
  const auto affine =
      ParseSaeFolder("transcoder/layer_16_width_262k_l0_big_affine");
  Expect(affine && affine->affine && affine->width == 262144 &&
             affine->Folder() == "transcoder/layer_16_width_262k_l0_big_affine",
         "names: affine transcoder folder");
  Expect(!ParseSaeFolder("resid_post_all/layer_0_width_16k_l0_small") &&
             !ParseSaeFolder("resid_post/layer_01_width_16k_l0_small") &&
             !ParseSaeFolder("resid_post/layer_1_width_17k_l0_small") &&
             !ParseSaeFolder("resid_post/layer_1_width_16k_l0_tiny") &&
             !ParseSaeFolder("resid_post/layer_1_width_16k_l0_small_affine"),
         "names: malformed folders are refused");
  Expect(WidthLabel(65536) == "65k" && WidthLabel(1048576) == "1m" &&
             WidthLabel(1000).empty(),
         "names: width labels");
  std::string error;
  const auto config = ParseSaeConfig(
      R"({"hf_hook_point_in":"model.layers.12.output","hf_hook_point_out":"model.layers.12.output","width":16384,"model_name":"google/gemma-3-270m-it","architecture":"jump_relu","l0":20,"affine_connection":false,"type":"sae"})",
      &error);
  Expect(config && config->width == 16384 && config->l0 == 20.0 &&
             config->hook_in == "model.layers.12.output",
         "config: the release's config.json parses");
  Expect(!ParseSaeConfig(R"({"width":16,"architecture":"topk","hf_hook_point_in":"x"})",
                         &error) &&
             error.find("topk") != std::string::npos,
         "config: other architectures are refused");
  Expect(!Sae::Load(gemmascope_test::Fixtures() / "no-such-folder", &error),
         "load: a missing folder fails with a reason");
}

}  // namespace

int main() {
  const Value expected =
      gemmascope_test::ReadJson(gemmascope_test::Fixtures() / "sae_t0" /
                                "expected.json");
  for (const auto& [label, value] : expected.find("cases")->members())
    CheckAgainstReference(label, value);
  EdgeCases();
  Names();
  return gemmascope_test::Finish();
}
