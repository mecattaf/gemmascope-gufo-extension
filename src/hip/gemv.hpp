// SPDX-License-Identifier: MIT
// The binary16 small-batch projection and the BF16 -> binary16 weight
// conversion. Transferred from franzmoca/gemma4-gufo-extension hip/gemv.hpp
// and hip/gemv.hip.cpp at a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt):
// LaunchHalfGemv and ConvertBf16ToHalf as they are; the K-quant, Q4_0 and
// Q8_0 decode projections and the Q8_0 -> Q4_K repack are not transferred
// (Gemma 3's safetensors are BF16).
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_GEMV_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemmascope::rocm {

/// Rows a binary16 small-batch projection takes in one weight pass.
inline constexpr std::uint32_t kMaxHalfGemvRows = 16;

/// y[r][m] = W x[r] for binary16 W ([m][k], k % 8 == 0) and `rows` (1 to
/// kMaxHalfGemvRows) FP32 activation rows: decode projections and the
/// last-row logits. Each row's FMA order depends only on k, so every batch
/// width rounds a row identically. Returns false without launching
/// otherwise.
[[nodiscard]] bool LaunchHalfGemv(const void* w, const float* x, float* y,
                                  std::uint32_t rows, std::uint32_t m,
                                  std::uint32_t k, hipStream_t stream);

/// Rewrites `count` BF16 values as binary16 in place (round to nearest
/// even; exact for every BF16 magnitude from 2^-17 to 65504) and adds the
/// values that leave the binary16 range (or are not finite) to *overflow.
void ConvertBf16ToHalf(void* data, std::size_t count, std::uint32_t* overflow,
                       hipStream_t stream);

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_GEMV_HPP_
