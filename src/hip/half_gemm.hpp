// SPDX-License-Identifier: MIT
// The binary16 dense prefill GEMM. Transferred from
// franzmoca/gemma4-gufo-extension hip/half_gemm.hpp and hip/half_gemm.hip.cpp
// at a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt), which are an
// excerpt of the Gufo fork's feat/gemma (83b764b4)
// src/models/qwen38_flash_next/kernels/rocm/kernels.{hpp,hip.cpp} (MIT, gufo
// contributors; LICENSES/gufo.txt). Kept: NarrowActivations (with an
// overflow count added) and UnquantizedF16Gemm over the dense WMMA kernel's
// binary16-weight path. Not transferred: the Q8_0 and grouped layouts, the
// fused GeGLU epilogue, the routed expert GEMMs and the MTP candidate
// selection.
#ifndef GUFO_MODELS_GEMMASCOPE_HIP_HALF_GEMM_HPP_
#define GUFO_MODELS_GEMMASCOPE_HIP_HALF_GEMM_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemmascope::rocm {

/// Converts `count` floats to binary16 rows for the F16 GEMM, adding the
/// values whose binary16 is not finite to *overflow (when not null).
void NarrowActivations(const float* x, void* out, std::size_t count,
                       std::uint32_t* overflow, hipStream_t stream);

/// F16 activation rows [batch][k] against binary16 weights [m][k], F32
/// accumulation in two K16 chains. out is [batch][m]. Batches from
/// `wide_from` rows take 128 x 128 tiles instead of 64 x 64, with identical
/// results. Unsupported shapes (k % 32 != 0) launch nothing and return
/// false.
bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t wide_from = 1024);

}  // namespace gufo::models::gemmascope::rocm

#endif  // GUFO_MODELS_GEMMASCOPE_HIP_HALF_GEMM_HPP_
