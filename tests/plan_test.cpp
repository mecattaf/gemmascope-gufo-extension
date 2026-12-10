// SPDX-License-Identifier: MIT
// Host-side plans of the HIP executor, checked without a GPU: the layer-type
// pattern and the K/V cache layout it implies, the device memory planner
// (the arithmetic of docs/HARDWARE.md), the steering plan validation and
// per-layer summing (alpha = 0 leaves a layer on the unsteered path), and
// the --engine option.
#include <cmath>
#include <limits>

#include "src/config.hpp"
#include "src/device_plan.hpp"
#include "src/engine.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gemmascope_test::Fixtures;
using gemmascope_test::ReadText;

namespace {

TextConfig ConfigFixture(const char* name) {
  std::string why;
  auto c = ParseTextConfig(ReadText(Fixtures() / "configs" / name), &why);
  if (!c) {
    std::fprintf(stderr, "%s: %s\n", name, why.c_str());
    std::exit(1);
  }
  return *c;
}

std::vector<std::uint32_t> FullLayers(const TextConfig& c) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t l = 0; l < c.num_layers; ++l)
    if (!c.IsSliding(l))
      out.push_back(l);
  return out;
}

void Pattern() {
  const TextConfig big = ConfigFixture("gemma-3-27b-it.unsloth-mirror.config.json");
  Expect(FullLayers(big) ==
             std::vector<std::uint32_t>{5, 11, 17, 23, 29, 35, 41, 47, 53, 59},
         "pattern: 27B (no layer_types, pattern 6) has full layers 5, 11, ..., 59");
  const TextConfig small = ConfigFixture("gemma-3-270m-it.config.json");
  Expect(FullLayers(small) == std::vector<std::uint32_t>{5, 11, 17},
         "pattern: 270M lists full layers 5, 11, 17");
  Expect(RingSlots(1024, 512) == 1536 && RingSlots(512, 512) == 1024 &&
             RingSlots(512, 1) == 768 && RingSlots(1024, 16) == 1280,
         "ring: window + rows rounded up to 256");

  const KvLayout kv = PlanKvCache(big, 8192, 512);
  bool shape = kv.layers.size() == 62 && kv.ring == 1536;
  std::size_t at = 0;
  for (std::uint32_t l = 0; l < 62; ++l) {
    const KvLayerLayout& layer = kv.layers[l];
    const bool sliding = big.IsSliding(l);
    shape = shape && layer.ring == sliding &&
            layer.slots == (sliding ? 1536U : 8192U) &&
            layer.bytes_each == std::size_t{layer.slots} * 16 * 128 * 2 &&
            layer.k_offset == at && layer.v_offset == at + layer.bytes_each &&
            layer.k_offset % kDeviceAlign == 0;
    at += 2 * AlignDevice(layer.bytes_each);
  }
  Expect(shape && kv.bytes == at,
         "kv: 27B sliding layers hold 1536-slot rings, full layers 8192 slots");
  Expect(kv.bytes == 1325400064,
         "kv: 27B at 8192 positions is 1,325,400,064 bytes (" +
             std::to_string(kv.bytes) + ")");
  const KvLayout short_kv = PlanKvCache(big, 1024, 512);
  bool linear = true;
  for (const auto& layer : short_kv.layers)
    linear = linear && !layer.ring && layer.slots == 1024;
  Expect(linear, "kv: a context below the ring keeps every layer linear");
  Expect(PlanKvCache(big, 131072, 512).bytes == 11391729664ULL,
         "kv: 27B at 131072 positions is 11,391,729,664 bytes");
}

void Scratch() {
  const TextConfig big = ConfigFixture("gemma-3-27b-it.unsloth-mirror.config.json");
  const ScratchLayout s = PlanScratch(big, 512);
  const std::size_t offsets[] = {s.tokens, s.x,    s.h,    s.q,      s.k,
                                 s.v,      s.attn, s.o,    s.gate,   s.up,
                                 s.half,   s.logits, s.steer, s.overflow};
  bool ordered = true;
  for (std::size_t i = 0; i < std::size(offsets); ++i)
    ordered = ordered && offsets[i] % kDeviceAlign == 0 &&
              (i == 0 || offsets[i] > offsets[i - 1]);
  Expect(ordered, "scratch: every buffer aligned, in order");
  Expect(s.half_bytes == std::size_t{512} * 21504 * 2,
         "scratch: binary16 rows as wide as the down projection's input");
  Expect(s.total == 172014080, "scratch: 27B at 512 rows is 172,014,080 bytes (" +
                                   std::to_string(s.total) + ")");
  Expect(PlanScratch(big, 16).half_bytes == 0,
         "scratch: GEMV-only forwards need no binary16 rows");
}

void Device() {
  DevicePlanInput in;
  in.config = ConfigFixture("gemma-3-27b-it.unsloth-mirror.config.json");
  in.max_context = 8192;
  in.max_rows = 512;
  for (const std::uint32_t layer : {16U, 31U, 40U, 53U})
    in.saes.push_back({"resid_post/layer_" + std::to_string(layer) +
                           "_width_16k_l0_medium",
                       5376, 16384});
  const DevicePlan p = PlanDevice(in);
  std::printf("INFO  27B, 8192 positions, 512-row prefill, four 16k SAEs:\n%s",
              p.Table().c_str());
  Expect(p.weights == 54021401600ULL + 808ULL * kWeightTail,
         "plan: 27B weights 54,021,401,600 bytes + 808 tails");
  Expect(p.rope == 2 * (256 + kWeightTail), "plan: two 64-entry RoPE tables");
  Expect(p.device_total == p.weights + p.rope + p.kv + p.scratch &&
             p.kv == 1325400064 && p.scratch == 172014080,
         "plan: device total = weights + RoPE + K/V + scratch");
  Expect(SaeParameterBytes(5376, 16384, 5376) == 704795648 &&
             SaeParameterBytes(5376, 65536, 5376) == 2819118080ULL &&
             SaeParameterBytes(5376, 262144, 5376) == 11276407808ULL,
         "plan: 27B SAE bytes 0.70 GB (16k), 2.82 GB (65k), 11.28 GB (262k)");
  Expect(p.sae_host == 4 * 704795648ULL &&
             p.encode_macs_per_token == 4ULL * 5376 * 16384,
         "plan: four 16k SAEs hold 2.82 GB and cost 352 M MACs per token");
  Expect(p.unified_total == p.device_total + p.sae_host,
         "plan: unified total adds the host SAE set");
  Expect(p.device_total < 64ULL * 1000 * 1000 * 1000,
         "plan: 27B with 8192 positions stays under 64 GB of device memory");
  Expect(Gigabytes(54021401600ULL) == "54.02 GB (50.31 GiB)", "plan: sizes print");
}

void Steering() {
  const auto vec = [](float v) { return std::vector<float>(8, v); };
  Expect(CheckSteerPlan({}, 8, 4).empty(), "steer: an empty plan is valid");
  Expect(CheckSteerPlan({{3, true, vec(1.0F)}}, 8, 4).empty(),
         "steer: a layer inside the model is valid");
  Expect(!CheckSteerPlan({{4, true, vec(1.0F)}}, 8, 4).empty(),
         "steer: layer 4 of a 4-layer model is refused");
  Expect(!CheckSteerPlan({{0, true, std::vector<float>(7, 1.0F)}}, 8, 4).empty(),
         "steer: a vector of the wrong width is refused");
  auto nan = vec(1.0F);
  nan[3] = std::numeric_limits<float>::quiet_NaN();
  Expect(!CheckSteerPlan({{0, true, nan}}, 8, 4).empty(),
         "steer: a non-finite value is refused");
  auto inf = vec(1.0F);
  inf[0] = std::numeric_limits<float>::infinity();
  Expect(!CheckSteerPlan({{0, false, inf}}, 8, 4).empty(),
         "steer: an infinite value is refused");
  // Each add is finite; generated rows take their sum, 6e38 > FLT_MAX.
  Expect(!CheckSteerPlan({{2, true, vec(3e38F)}, {2, false, vec(3e38F)}}, 8, 4).empty(),
         "steer: adds whose per-layer sum leaves float32 are refused");
  Expect(CheckSteerPlan({{2, true, vec(3e38F)}, {1, false, vec(3e38F)}}, 8, 4).empty(),
         "steer: the same adds at different layers are valid");

  Expect(SteerByLayer({}).empty(), "steer: no adds, no layers");
  Expect(SteerByLayer({{2, true, vec(0.0F)}, {1, false, vec(0.0F)}}).empty(),
         "steer: alpha = 0 vectors leave every layer unsteered");
  const auto cancel = SteerByLayer({{2, true, vec(1.5F)}, {2, true, vec(-1.5F)}});
  Expect(cancel.empty(), "steer: adds that sum to zero leave the layer unsteered");
  const auto mixed = SteerByLayer(
      {{5, true, vec(1.0F)}, {5, false, vec(2.0F)}, {1, false, vec(0.5F)}});
  Expect(mixed.size() == 2 && mixed[0].layer == 1 && mixed[1].layer == 5,
         "steer: layers in increasing order");
  Expect(mixed.size() == 2 && mixed[0].prompt.empty() &&
             mixed[0].generated == vec(0.5F),
         "steer: a generated-only add leaves prompt rows unsteered");
  Expect(mixed.size() == 2 && mixed[1].prompt == vec(1.0F) &&
             mixed[1].generated == vec(3.0F),
         "steer: generated rows take every add, prompt rows the prompt adds");

  Expect(ParseEngineKind("") == EngineKind::kAuto &&
             ParseEngineKind("auto") == EngineKind::kAuto &&
             ParseEngineKind("cpu") == EngineKind::kCpu &&
             ParseEngineKind("hip") == EngineKind::kHip &&
             !ParseEngineKind("gpu").has_value(),
         "engine: --engine takes auto, cpu and hip");
}

}  // namespace

int main() {
  Pattern();
  Scratch();
  Device();
  Steering();
  return gemmascope_test::Finish();
}
