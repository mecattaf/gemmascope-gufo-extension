// SPDX-License-Identifier: MIT
// Row kernels of the Gemma 3 executor (kernels.hpp). Transferred from
// franzmoca/gemma4-gufo-extension hip/kernels.hip.cpp at a71716a (MIT,
// Francesco Moca; LICENSES/gemma4.txt): the DPP lane exchanges and block
// sums, the norm kernels and their fused residual forms, GeGLU and the
// launch shapes, kept as they are; the Q/K/V post-processing is the same
// one-wave-per-(row, head) scheme rewritten for any head width that is a
// multiple of 64 (gemma4 keeps 256 and 512), without the V norm and with
// table RoPE angles (kernels.hpp lists every change). Attention is in
// attention.hip.cpp, which builds with strict floating point.
#include "src/hip/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/hip/half_store.hpp"

namespace gufo::models::gemmascope::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kWaves = kThreads / kWave;

/// v from lane (lane ^ M) through DPP or a cross-row permute instead of an
/// LDS permute.
template<int M>
__device__ __forceinline__ float XorLane(float v) {
  static_assert(M > 0 && M < kWave && (M & (M - 1)) == 0);
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210, 0xfedcba98, false, false));
  } else {
    // row_xmask:M. Every source lane exists; mov_dpp lets the compiler
    // fold the exchange into the following add without an old-value copy.
    return __int_as_float(
        __builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xf, 0xf, true));
  }
}

__device__ __forceinline__ float WaveSum(float v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  return v + XorLane<1>(v);
}

/// Sum over the whole 256-thread block; every thread receives the result.
/// `scratch` holds kWaves floats and is reused only after a barrier.
__device__ inline float BlockSum(float v, float* scratch) {
  v = WaveSum(v);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  __syncthreads();
  if (lane == 0) {
    scratch[wave] = v;
  }
  __syncthreads();
  float total = 0.0F;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    total += scratch[w];
  }
  return total;
}

__device__ inline float RmsScale(float sum_squares, std::uint32_t dim,
                                 float eps) {
  return rsqrtf(sum_squares / static_cast<float>(dim) + eps);
}

// ---------------------------------------------------------------------------
// Embedding and norms
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
    EmbedRowsKernel(const __half* table, const std::int32_t* tokens, float* x,
                    std::uint32_t dim) {
  const std::size_t row = static_cast<std::size_t>(tokens[blockIdx.x]);
  const __half* src = table + row * dim;
  float* dst = x + static_cast<std::size_t>(blockIdx.x) * dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    dst[i] = __half2float(src[i]);
  }
}

__global__ void __launch_bounds__(kThreads)
    ScaleRmsNormKernel(float* x, float scale, const float* weight, float* h,
                       std::uint32_t dim, float eps) {
  __shared__ float scratch[kWaves];
  float* xr = x + static_cast<std::size_t>(blockIdx.x) * dim;
  float* hr = h + static_cast<std::size_t>(blockIdx.x) * dim;
  float ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    const float v = xr[i] * scale;
    xr[i] = v;
    ss += v * v;
  }
  const float r = RmsScale(BlockSum(ss, scratch), dim, eps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    hr[i] = xr[i] * r * weight[i];
  }
}

__global__ void __launch_bounds__(kThreads)
    RmsNormKernel(const float* x, const float* weight, float* y,
                  std::uint32_t dim, float eps) {
  __shared__ float scratch[kWaves];
  const float* xr = x + static_cast<std::size_t>(blockIdx.x) * dim;
  float* yr = y + static_cast<std::size_t>(blockIdx.x) * dim;
  float ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    ss += xr[i] * xr[i];
  }
  const float r = RmsScale(BlockSum(ss, scratch), dim, eps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    const float v = xr[i] * r;
    yr[i] = weight != nullptr ? v * weight[i] : v;
  }
}

/// Elements of a row each thread keeps in registers across the passes of the
/// fused residual norms: element i of thread t is t + i * kBlock, the order
/// of every strided loop here. Rows of up to kRowElements values.
constexpr std::uint32_t kRowElements = 6144;
template<int kBlock>
constexpr std::uint32_t RowRegisters() {
  return kRowElements / kBlock;
}
/// Residual norms of decode rows (one row per block) run 1024 threads;
/// prefill rows keep 256-thread blocks.
constexpr int kWideNormThreads = 1024;
/// Rows at or below this width take the wide norm blocks.
constexpr std::uint32_t kWideNormRows = 16;

/// BlockSum over a kBlock-thread block.
template<int kBlock>
__device__ inline float BlockSumOf(float v, float* scratch) {
  constexpr int kBlockWaves = kBlock / kWave;
  v = WaveSum(v);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  __syncthreads();
  if (lane == 0) {
    scratch[wave] = v;
  }
  __syncthreads();
  float total = 0.0F;
#pragma unroll
  for (int w = 0; w < kBlockWaves; ++w) {
    total += scratch[w];
  }
  return total;
}

/// h = x * r * next_norm for this block's row (thread t holds elements
/// t + kBlock j).
template<int kBlock>
__device__ inline void StoreNormedRow(const float (&xv)[RowRegisters<kBlock>()],
                                      float r, const float* next_norm, float* h,
                                      std::uint32_t dim) {
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * dim;
#pragma unroll
  for (std::uint32_t j = 0; j < RowRegisters<kBlock>(); ++j) {
    const std::uint32_t i = threadIdx.x + j * kBlock;
    if (i < dim) {
      h[base + i] = xv[j] * r * next_norm[i];
    }
  }
}

template<int kBlock>
__global__ void __launch_bounds__(kBlock)
    PostAttentionNormKernel(const float* o, const float* post_norm, float* x,
                            const float* next_norm, float* h, std::uint32_t dim,
                            float eps) {
  constexpr std::uint32_t kRegs = RowRegisters<kBlock>();
  __shared__ float scratch[kBlock / kWave];
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * dim;
  float ov[kRegs];
  float xv[kRegs];
  float ss = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kRegs; ++j) {
    const std::uint32_t i = threadIdx.x + j * kBlock;
    ov[j] = i < dim ? o[base + i] : 0.0F;
    xv[j] = i < dim ? x[base + i] : 0.0F;
    ss += ov[j] * ov[j];
  }
  const float r = RmsScale(BlockSumOf<kBlock>(ss, scratch), dim, eps);
  float ss2 = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kRegs; ++j) {
    const std::uint32_t i = threadIdx.x + j * kBlock;
    if (i < dim) {
      xv[j] = xv[j] + ov[j] * r * post_norm[i];
      x[base + i] = xv[j];
      ss2 += xv[j] * xv[j];
    }
  }
  const float r2 = RmsScale(BlockSumOf<kBlock>(ss2, scratch), dim, eps);
  StoreNormedRow<kBlock>(xv, r2, next_norm, h, dim);
}

template<int kBlock>
__global__ void __launch_bounds__(kBlock)
    PostFeedForwardNormKernel(const float* f, const float* post_norm, float* x,
                              const float* next_norm, float* h,
                              std::uint32_t dim, float eps) {
  constexpr std::uint32_t kRegs = RowRegisters<kBlock>();
  __shared__ float scratch[kBlock / kWave];
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * dim;
  float fv[kRegs];
  float xv[kRegs];
  float ss = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kRegs; ++j) {
    const std::uint32_t i = threadIdx.x + j * kBlock;
    fv[j] = i < dim ? f[base + i] : 0.0F;
    xv[j] = i < dim ? x[base + i] : 0.0F;
    ss += fv[j] * fv[j];
  }
  const float r = RmsScale(BlockSumOf<kBlock>(ss, scratch), dim, eps);
  float ss2 = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kRegs; ++j) {
    const std::uint32_t i = threadIdx.x + j * kBlock;
    if (i < dim) {
      // Gemma 3 has no layer output scale (modeling_gemma3.py:423-429).
      xv[j] = xv[j] + fv[j] * r * post_norm[i];
      x[base + i] = xv[j];
      ss2 += xv[j] * xv[j];
    }
  }
  if (next_norm == nullptr) {
    return;
  }
  const float r2 = RmsScale(BlockSumOf<kBlock>(ss2, scratch), dim, eps);
  StoreNormedRow<kBlock>(xv, r2, next_norm, h, dim);
}

// ---------------------------------------------------------------------------
// Q/K/V post-processing and RoPE
// ---------------------------------------------------------------------------

/// One wave per (row, head), eight heads of a row per block. Lane L holds
/// dims L + 32 j (j < D / 32): the RoPE partner of dim d < D / 2 is
/// d + D / 2, the same lane at j + D / 64, so a head is normalized with one
/// wave sum and rotated without exchanges.
template<int D>
__global__ void __launch_bounds__(kThreads) QkvPostKernel(QkvPostArgs a) {
  static_assert(D % 64 == 0, "the rotation halves must be whole lanes");
  constexpr int P = D / kWave;
  constexpr int kHalf = P / 2;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t head = blockIdx.y * kWaves + threadIdx.x / kWave;
  if (head >= a.heads + a.kv_heads) {
    return;
  }
  const std::uint32_t position = a.first_position + row;
  const auto dim_of = [&](int j) {
    return static_cast<std::uint32_t>(lane + kWave * j);
  };
  float v[P];
  const auto load = [&](const float* src) {
#pragma unroll
    for (int j = 0; j < P; ++j) {
      v[j] = src[dim_of(j)];
    }
  };
  // v = rms(v) * weight, then the NEOX rotation of the float32 angle
  // position * inv_freq[d] (modeling_gemma3.py:208-258).
  const auto norm_rope = [&](const float* weight) {
    float ss = 0.0F;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      ss += v[j] * v[j];
    }
    const float r = RmsScale(WaveSum(ss), D, a.eps);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      v[j] = v[j] * r * weight[dim_of(j)];
    }
    const float pos = static_cast<float>(position);
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const float theta = pos * a.inv_freq[dim_of(j)];
      // Fast-math sinf/cosf become native approximations that lose accuracy
      // for large angles; the OCML routines keep full float accuracy.
      const float c = __ocml_cos_f32(theta);
      const float s = __ocml_sin_f32(theta);
      const float lo = v[j];
      const float hi = v[j + kHalf];
      v[j] = lo * c - hi * s;
      v[j + kHalf] = hi * c + lo * s;
    }
  };
  if (head < a.heads) {
    float* q = a.q + (static_cast<std::size_t>(row) * a.heads + head) * D;
    load(q);
    norm_rope(a.q_norm);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      q[dim_of(j)] = v[j];
    }
    return;
  }
  const std::uint32_t kvh = head - a.heads;
  const std::size_t in = (static_cast<std::size_t>(row) * a.kv_heads + kvh) * D;
  const std::uint32_t slot = a.ring != 0 ? position % a.ring : position;
  const std::size_t cache =
      (static_cast<std::size_t>(slot) * a.kv_heads + kvh) * D;
  auto* k_cache = reinterpret_cast<__half*>(a.k_cache);
  auto* v_cache = reinterpret_cast<__half*>(a.v_cache);
  std::uint32_t outside = 0;
  load(a.k + in);
  norm_rope(a.k_norm);
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const __half h = HalfOf(v[j]);
    outside += __hisinf(h) != 0 || __hisnan(h) ? 1U : 0U;
    k_cache[cache + dim_of(j)] = h;
  }
  // Gemma 3 has no V norm (modeling_gemma3.py:338-339, 356-360).
  load(a.v + in);
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const __half h = HalfOf(v[j]);
    outside += __hisinf(h) != 0 || __hisnan(h) ? 1U : 0U;
    v_cache[cache + dim_of(j)] = h;
  }
  if (outside != 0 && a.overflow != nullptr) {
    atomicAdd(a.overflow, outside);
  }
}

// ---------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------

/// gelu_tanh(x) * u (activations.py GELUTanh, as gemma4's GeGluValue).
__device__ __attribute__((noinline)) float GeGluValue(float x, float u) {
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  constexpr float kCoefA = 0.044715F;
  const float g =
      0.5F * x * (1.0F + tanhf(kSqrt2OverPi * x * (1.0F + kCoefA * x * x)));
  return g * u;
}

__global__ void GeGluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    gate[i] = GeGluValue(gate[i], up[i]);
  }
}

__global__ void __launch_bounds__(kThreads)
    AddRowsKernel(float* x, const float* v, std::uint32_t dim) {
  float* row = x + static_cast<std::size_t>(blockIdx.x) * dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    row[i] += v[i];
  }
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

}  // namespace

void EmbedRows(const void* table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, std::uint32_t dim, hipStream_t stream) {
  EmbedRowsKernel<<<rows, kThreads, 0, stream>>>(
      static_cast<const __half*>(table), tokens, x, dim);
}

void ScaleRmsNorm(float* x, float scale, const float* weight, float* h,
                  std::uint32_t rows, std::uint32_t dim, float eps,
                  hipStream_t stream) {
  ScaleRmsNormKernel<<<rows, kThreads, 0, stream>>>(x, scale, weight, h, dim,
                                                    eps);
}

void RmsNorm(const float* x, const float* weight, float* y, std::uint32_t rows,
             std::uint32_t dim, float eps, hipStream_t stream) {
  RmsNormKernel<<<rows, kThreads, 0, stream>>>(x, weight, y, dim, eps);
}

void PostAttentionNorm(const float* o, const float* post_norm, float* x,
                       const float* next_norm, float* h, std::uint32_t rows,
                       std::uint32_t dim, float eps, hipStream_t stream) {
  if (dim > kRowElements) {
    throw std::invalid_argument("PostAttentionNorm row is too wide");
  }
  if (rows <= kWideNormRows) {
    PostAttentionNormKernel<kWideNormThreads>
        <<<rows, kWideNormThreads, 0, stream>>>(o, post_norm, x, next_norm, h,
                                                dim, eps);
    return;
  }
  PostAttentionNormKernel<kThreads><<<rows, kThreads, 0, stream>>>(
      o, post_norm, x, next_norm, h, dim, eps);
}

void PostFeedForwardNorm(const float* f, const float* post_norm, float* x,
                         const float* next_norm, float* h, std::uint32_t rows,
                         std::uint32_t dim, float eps, hipStream_t stream) {
  if (dim > kRowElements) {
    throw std::invalid_argument("PostFeedForwardNorm row is too wide");
  }
  if (rows <= kWideNormRows) {
    PostFeedForwardNormKernel<kWideNormThreads>
        <<<rows, kWideNormThreads, 0, stream>>>(f, post_norm, x, next_norm, h,
                                                dim, eps);
    return;
  }
  PostFeedForwardNormKernel<kThreads><<<rows, kThreads, 0, stream>>>(
      f, post_norm, x, next_norm, h, dim, eps);
}

void QkvPost(const QkvPostArgs& args, hipStream_t stream) {
  const dim3 grid(args.rows,
                  (args.heads + args.kv_heads + kWaves - 1) / kWaves);
  switch (args.head_dim) {
    case 128:
      QkvPostKernel<128><<<grid, kThreads, 0, stream>>>(args);
      return;
    case 256:
      QkvPostKernel<256><<<grid, kThreads, 0, stream>>>(args);
      return;
    default:
      throw std::invalid_argument("QkvPost supports head_dim 128 and 256");
  }
}

void GeGlu(float* gate, const float* up, std::size_t count,
           hipStream_t stream) {
  GeGluKernel<<<Blocks(count), kThreads, 0, stream>>>(gate, up, count);
}

void AddRows(float* x, const float* v, std::uint32_t rows, std::uint32_t dim,
             hipStream_t stream) {
  AddRowsKernel<<<rows, kThreads, 0, stream>>>(x, v, dim);
}

}  // namespace gufo::models::gemmascope::rocm
