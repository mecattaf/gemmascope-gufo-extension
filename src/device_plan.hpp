// SPDX-License-Identifier: MIT
// Device memory of the HIP executor, computed on the host so it can be
// checked without a GPU: the weights as the executor keeps them, the
// per-layer K/V caches at the context limit (ring caches for sliding
// layers, as gemma4-gufo-extension's executor sizes them), the forward
// scratch, the steering vectors, and the host-side SAE set that shares the
// unified memory of a Strix Halo. The executor allocates exactly the
// layouts below (src/hip/executor.cpp), so this file is the arithmetic of
// docs/HARDWARE.md.
#ifndef GUFO_MODELS_GEMMASCOPE_DEVICE_PLAN_HPP_
#define GUFO_MODELS_GEMMASCOPE_DEVICE_PLAN_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/config.hpp"

namespace gufo::models::gemmascope {

/// Every device buffer starts on this boundary.
inline constexpr std::size_t kDeviceAlign = 256;
/// Zeroed bytes after every uploaded weight tensor, so vector loads near a
/// row's end stay inside the allocation (gemma4 hip/device_model.cpp
/// kTailMargin).
inline constexpr std::size_t kWeightTail = 4096;
/// Rows of one prefill forward (longer prompts run in chunks of this many).
inline constexpr std::uint32_t kDefaultPrefillRows = 512;
/// Forwards of at most this many rows read binary16 weights with FP32
/// activations (gemma4's batch-invariant binary16 GEMV); wider ones narrow
/// the activations to binary16 for the WMMA GEMM.
inline constexpr std::uint32_t kGemvRows = 16;

[[nodiscard]] constexpr std::size_t AlignDevice(std::size_t n) noexcept {
  return (n + kDeviceAlign - 1) / kDeviceAlign * kDeviceAlign;
}

/// Cache slots of a sliding layer: the window plus the widest forward,
/// rounded up to 256, so no forward overwrites a key still inside a live
/// window (gemma4 hip/executor.cpp RingSlots).
[[nodiscard]] std::uint32_t RingSlots(std::uint32_t window,
                                      std::uint32_t max_rows) noexcept;

/// One layer's binary16 K and V caches, [slots][kv_heads][head_dim] each;
/// a sliding layer's key k lives in slot k % slots when `ring`.
struct KvLayerLayout {
  std::uint32_t slots{0};
  bool ring{false};
  std::size_t k_offset{0};
  std::size_t v_offset{0};
  std::size_t bytes_each{0};  ///< bytes of K (and of V), unaligned
};

struct KvLayout {
  std::uint32_t max_context{0};
  std::uint32_t ring{0};  ///< RingSlots of the config's window
  std::vector<KvLayerLayout> layers;
  std::size_t bytes{0};  ///< one allocation, every layer
};

/// The caches of one session that holds up to `max_context` positions and
/// runs forwards of up to `max_rows` rows.
[[nodiscard]] KvLayout PlanKvCache(const TextConfig& config,
                                   std::uint32_t max_context,
                                   std::uint32_t max_rows);

/// Offsets of the executor's scratch (one allocation). Row buffers hold
/// `max_rows` rows; `half` (binary16 activation rows for the prefill GEMM)
/// exists only when max_rows > kGemvRows; `steer` holds two vectors per
/// layer (prompt rows, generated rows); `overflow` holds two counters of
/// values that left the binary16 range in one forward (prefill activations,
/// K/V cache values).
struct ScratchLayout {
  std::uint32_t max_rows{0};
  std::size_t tokens{0}, x{0}, h{0}, q{0}, k{0}, v{0}, attn{0}, o{0},
      gate{0}, up{0}, half{0}, logits{0}, steer{0}, overflow{0};
  std::size_t half_bytes{0};
  std::size_t total{0};
};

[[nodiscard]] ScratchLayout PlanScratch(const TextConfig& config,
                                        std::uint32_t max_rows);

/// Float32 parameters of one Gemma Scope 2 SAE (W_enc, W_dec, b_enc,
/// threshold, b_dec and, for affine transcoders, W_skip), as src/sae.cpp
/// holds them.
[[nodiscard]] std::uint64_t SaeParameterBytes(std::uint64_t d_in,
                                              std::uint64_t d_sae,
                                              std::uint64_t d_out,
                                              bool skip = false) noexcept;

struct SaeFootprint {
  std::string name;
  std::uint32_t d_in{0};
  std::uint32_t d_sae{0};
};

struct DevicePlanInput {
  TextConfig config;
  std::uint32_t max_context{8192};
  std::uint32_t max_rows{kDefaultPrefillRows};
  /// SAEs held on the host (v0.1 encodes on the host).
  std::vector<SaeFootprint> saes;
};

/// Bytes of one load: device allocations of the executor, and the host
/// memory the same process holds beside them on a unified-memory APU.
struct DevicePlan {
  /// binary16 matrices + float32 norms, each with its kWeightTail
  std::uint64_t weights{0};
  /// the two float32 inverse-frequency tables, each with its kWeightTail
  std::uint64_t rope{0};
  std::uint64_t kv{0};
  std::uint64_t scratch{0};
  std::uint64_t device_total{0};
  std::uint64_t sae_host{0};
  /// Host bytes per prompt token for each tapped layer (float32 rows).
  std::uint64_t tap_per_token{0};
  /// SAE encode cost per token: sum over the SAEs of d_in * d_sae
  /// multiply-adds.
  std::uint64_t encode_macs_per_token{0};
  /// device_total + sae_host.
  std::uint64_t unified_total{0};
  /// A Markdown table of the above, for docs and logs.
  [[nodiscard]] std::string Table() const;
};

[[nodiscard]] DevicePlan PlanDevice(const DevicePlanInput& input);

/// "54.04 GB" (decimal, two decimals) and "50.33 GiB" spellings.
[[nodiscard]] std::string Gigabytes(std::uint64_t bytes);

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_DEVICE_PLAN_HPP_
