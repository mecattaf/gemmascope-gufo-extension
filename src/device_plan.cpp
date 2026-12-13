// SPDX-License-Identifier: MIT
// RingSlots and the cache arithmetic follow franzmoca/gemma4-gufo-extension
// hip/executor.cpp (RingSlots, CacheBytes, Plan) at a71716a (MIT, Francesco
// Moca; LICENSES/gemma4.txt), reduced to Gemma 3's dense layers: one head
// width for every layer, no derived keys, no drafter or expert scratch.
#include "src/device_plan.hpp"

#include <algorithm>
#include <cstdio>

#include "src/weight_map.hpp"

namespace gufo::models::gemmascope {

std::uint32_t RingSlots(std::uint32_t window, std::uint32_t max_rows) noexcept {
  const std::uint32_t slots = window + max_rows;
  return (slots + 255U) / 256U * 256U;
}

KvLayout PlanKvCache(const TextConfig& c, std::uint32_t max_context,
                     std::uint32_t max_rows) {
  KvLayout out;
  out.max_context = max_context;
  out.ring = RingSlots(c.sliding_window, max_rows);
  const std::size_t row =
      std::size_t{c.num_kv_heads} * c.head_dim * sizeof(std::uint16_t);
  std::size_t at = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    KvLayerLayout layer;
    const bool sliding = c.IsSliding(l);
    layer.ring = sliding && out.ring < max_context;
    layer.slots = sliding ? std::min(out.ring, max_context) : max_context;
    layer.bytes_each = std::size_t{layer.slots} * row;
    layer.k_offset = at;
    at += AlignDevice(layer.bytes_each);
    layer.v_offset = at;
    at += AlignDevice(layer.bytes_each);
    out.layers.push_back(layer);
  }
  out.bytes = at;
  return out;
}

ScratchLayout PlanScratch(const TextConfig& c, std::uint32_t max_rows) {
  ScratchLayout l;
  l.max_rows = max_rows;
  const std::size_t f = sizeof(float);
  const std::size_t rows = max_rows;
  const std::size_t d = c.hidden_size;
  const std::size_t q = std::size_t{c.num_heads} * c.head_dim;
  const std::size_t kv = std::size_t{c.num_kv_heads} * c.head_dim;
  const std::size_t ffn = c.intermediate_size;
  std::size_t at = 0;
  const auto take = [&](std::size_t bytes) {
    const std::size_t here = at;
    at += AlignDevice(bytes);
    return here;
  };
  l.tokens = take(rows * sizeof(std::int32_t));
  l.x = take(rows * d * f);
  l.h = take(rows * d * f);
  l.q = take(rows * q * f);
  l.k = take(rows * kv * f);
  l.v = take(rows * kv * f);
  l.attn = take(rows * q * f);
  l.o = take(rows * d * f);
  l.gate = take(rows * ffn * f);
  l.up = take(rows * ffn * f);
  // Binary16 copies of a prefill projection's input: the widest reduction
  // is the MLP down projection's (ffn), then the attention output's (q).
  l.half_bytes =
      max_rows > kGemvRows ? rows * std::max({d, q, ffn}) * sizeof(std::uint16_t)
                           : 0;
  l.half = take(l.half_bytes);
  l.logits = take(std::size_t{c.vocab_size} * f);
  l.steer = take(2 * std::size_t{c.num_layers} * d * f);
  // [0]: prefill activations narrowed to binary16; [1]: K/V cache values.
  l.overflow = take(2 * sizeof(std::uint32_t));
  l.total = at;
  return l;
}

std::uint64_t SaeParameterBytes(std::uint64_t d_in, std::uint64_t d_sae,
                                std::uint64_t d_out, bool skip) noexcept {
  std::uint64_t floats = d_in * d_sae + d_sae * d_out + 2 * d_sae + d_out;
  if (skip)
    floats += d_in * d_out;
  return floats * sizeof(float);
}

DevicePlan PlanDevice(const DevicePlanInput& in) {
  DevicePlan p;
  const TextConfig& c = in.config;
  for (const WeightEntry& e : ExpectedWeightMap(c).entries)
    p.weights += AlignDevice(e.DeviceBytes()) + kWeightTail;
  p.rope =
      2 * (AlignDevice(std::size_t{c.head_dim / 2} * sizeof(float)) + kWeightTail);
  p.kv = PlanKvCache(c, in.max_context, in.max_rows).bytes;
  p.scratch = PlanScratch(c, in.max_rows).total;
  p.device_total = p.weights + p.rope + p.kv + p.scratch;
  for (const SaeFootprint& s : in.saes) {
    p.sae_host += SaeParameterBytes(s.d_in, s.d_sae, s.d_in);
    p.encode_macs_per_token += std::uint64_t{s.d_in} * s.d_sae;
  }
  p.tap_per_token = std::uint64_t{c.hidden_size} * sizeof(float);
  p.unified_total = p.device_total + p.sae_host;
  return p;
}

std::string Gigabytes(std::uint64_t bytes) {
  char text[64];
  std::snprintf(text, sizeof(text), "%.2f GB (%.2f GiB)",
                static_cast<double>(bytes) / 1e9,
                static_cast<double>(bytes) / 1073741824.0);
  return text;
}

std::string DevicePlan::Table() const {
  std::string out = "| Item | Bytes | Size |\n| --- | ---: | --- |\n";
  const auto row = [&](const char* name, std::uint64_t bytes) {
    out += std::string("| ") + name + " | " + std::to_string(bytes) + " | " +
           Gigabytes(bytes) + " |\n";
  };
  row("weights (binary16 matrices, float32 norms)", weights);
  row("RoPE tables", rope);
  row("K/V caches", kv);
  row("forward scratch", scratch);
  row("device total", device_total);
  row("SAE set on the host (float32)", sae_host);
  row("device + SAE set", unified_total);
  return out;
}

}  // namespace gufo::models::gemmascope
