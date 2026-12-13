// SPDX-License-Identifier: MIT
// Gemma 3 weights on the device. Shape from franzmoca/gemma4-gufo-extension
// hip/device_model.{hpp,cpp} at a71716a (MIT, Francesco Moca;
// LICENSES/gemma4.txt): Gufo's bounded disk-to-device WeightUpload pipeline,
// one WeightAllocator placement for the whole load, a 4 KiB zeroed tail
// after every tensor, BF16 matrices rewritten in place as binary16 with an
// overflow count per tensor. Adapted to safetensors: the tensors come from
// the weight map (src/weight_map.hpp) and the shard files the TensorSource
// indexes, not from a GGUF reader; RMSNorm weights are uploaded as float32
// 1 + w (Gemma3RMSNorm) instead of GGUF's stored values; the RoPE inverse
// frequencies of both attention kinds are uploaded as float32 tables.
// Not transferred: the Q8_1/Q4_K prefill copies, fused QKV and gate|up
// views, MoE experts, the MTP drafter and the vision tower.
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_DEVICE_MODEL_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/tensor_source.hpp"

namespace gufo::models::gemmascope::rocm {

/// One decoder layer: binary16 matrices [out][in] and float32 norms.
struct DeviceLayer {
  const float* input_norm{nullptr};
  const void* q{nullptr};
  const void* k{nullptr};
  const void* v{nullptr};
  const float* q_norm{nullptr};
  const float* k_norm{nullptr};
  const void* o{nullptr};
  const float* post_attn_norm{nullptr};
  const float* pre_ffn_norm{nullptr};
  const void* gate{nullptr};
  const void* up{nullptr};
  const void* down{nullptr};
  const float* post_ffn_norm{nullptr};
};

class DeviceModel {
public:
  /// Uploads the text decoder `config` describes from `source` (a
  /// safetensors folder; every matrix BF16 or F16). Returns nullptr with the
  /// reason in `error`, including a BF16 value outside the binary16 range.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const TextConfig& config, const TensorSource& source, std::string* error);
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
  /// binary16 [vocab][hidden].
  [[nodiscard]] const void* embed() const noexcept { return embed_; }
  /// binary16 [vocab][hidden]; embed() when the head is tied.
  [[nodiscard]] const void* head() const noexcept { return head_; }
  [[nodiscard]] const float* final_norm() const noexcept { return final_norm_; }
  /// [head_dim / 2] float32 inverse frequencies of a layer kind.
  [[nodiscard]] const float* inv_freq(bool sliding) const noexcept {
    return sliding ? inv_freq_sliding_ : inv_freq_full_;
  }
  [[nodiscard]] const DeviceLayer& layer(std::uint32_t l) const {
    return layers_.at(l);
  }
  /// Device bytes held, tails included.
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  DeviceModel() = default;
  TextConfig config_;
  const void* embed_{nullptr};
  const void* head_{nullptr};
  const float* final_norm_{nullptr};
  const float* inv_freq_full_{nullptr};
  const float* inv_freq_sliding_{nullptr};
  std::vector<DeviceLayer> layers_;
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
};

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_DEVICE_MODEL_HPP_
