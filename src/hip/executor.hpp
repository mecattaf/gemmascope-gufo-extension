// SPDX-License-Identifier: MIT
// One Gemma 3 session on the device: the per-layer binary16 K/V caches and
// the forward over a row chunk, with the residual tap and the steering add.
//
// Transferred from franzmoca/gemma4-gufo-extension hip/executor.{hpp,cpp}
// at a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt) and reduced to the
// dense path: the layer loop (input norm, Q/K/V projections, QkvPost,
// attention, output projection, the fused post-attention norm, GeGLU MLP,
// the post-FFN norm fused with the next layer's input norm), the per-layer
// ring caches of sliding layers (RingSlots), the binary16 GEMV / WMMA GEMM
// split of projections by row count, and the layer tap of
// hip/executor.cpp:1138 (tap_sink_ after PostFeedForwardNorm), here a
// device-to-host copy of the requested layers only. Not transferred: HIP
// graphs, MoE routing, Q8_1 prefill encodings, MTP drafting, verification
// siblings, prefix snapshots, image rows, fused QKV and gate|up.
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_EXECUTOR_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_EXECUTOR_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/device_plan.hpp"
#include "src/engine.hpp"
#include "src/hip/device_model.hpp"

namespace gufo::models::gemmascope::rocm {

/// A prefill projection's binary16 activations left the binary16 range; the
/// same rows run again through the FP32-activation GEMV recover.
class ActivationOverflow : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Where a forward copies one tapped layer: rows x hidden floats at `dst`.
struct TapCopy {
  std::uint32_t layer{0};
  float* dst{nullptr};
};

class Executor {
public:
  /// Caches for `max_context` positions and forwards of up to `max_rows`
  /// rows (as PlanKvCache and PlanScratch lay them out). nullptr with the
  /// reason in `error` when an allocation fails or the shape is unsupported.
  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, std::uint32_t max_context,
      std::uint32_t max_rows, std::string* error);
  ~Executor();
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] std::uint32_t max_rows() const noexcept { return max_rows_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return kv_.max_context;
  }
  /// The next row's position.
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  /// Starts a new sequence at position 0 (the caches are overwritten).
  void Reset() noexcept { position_ = 0; }

  /// Uploads the request's steering once: per layer, the prompt-row and
  /// generated-row vectors (SteerByLayer). Empty clears every add, and
  /// layers without a vector keep the unsteered (fused) path.
  void SetSteering(const std::vector<LayerSteer>& steer);

  /// Runs `tokens` (1 to max_rows()) at positions position() onward and
  /// advances position(). `generated` picks the generated-row steering
  /// vectors instead of the prompt-row ones. Each tap receives the layer's
  /// output rows (after any steering add). With `logits`, the last row's
  /// vocab logits are copied there (resized). Synchronous: returns after
  /// the device finished, throwing ActivationOverflow when a binary16
  /// prefill activation overflowed (checked first: the NaN rows it leaves
  /// also overflow the next layer's K/V), else std::runtime_error when a
  /// K/V value overflowed or a HIP call failed.
  void Forward(std::span<const std::int32_t> tokens, bool generated,
               std::span<const TapCopy> taps, std::vector<float>* logits);

private:
  Executor(const DeviceModel& model, std::uint32_t max_rows);
  /// y = W x over `rows` rows: the GEMV for up to kGemvRows rows, else the
  /// binary16 WMMA GEMM on narrowed activations.
  void Project(const void* w, const float* x, float* y, std::uint32_t rows,
               std::uint32_t m, std::uint32_t k);
  [[nodiscard]] const float* Steer(std::uint32_t layer, bool generated) const;
  template<typename T>
  [[nodiscard]] T* Scratch(std::size_t offset) const {
    return reinterpret_cast<T*>(static_cast<std::uint8_t*>(scratch_) + offset);
  }

  const DeviceModel& model_;
  std::uint32_t max_rows_;
  KvLayout kv_;
  ScratchLayout layout_;
  void* kv_cache_{nullptr};
  void* scratch_{nullptr};
  hipStream_t stream_{nullptr};
  std::uint32_t position_{0};
  /// Per layer: whether the prompt / generated vector is set.
  std::vector<std::uint8_t> steer_prompt_;
  std::vector<std::uint8_t> steer_generated_;
};

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_EXECUTOR_HPP_
