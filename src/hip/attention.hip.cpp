// SPDX-License-Identifier: MIT
// Attention of FP32 queries over the binary16 K/V caches (kernels.hpp).
// Transferred from franzmoca/gemma4-gufo-extension hip/kernels.hip.cpp at
// a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt): the single-pass
// AttentionKernel with its AttendKeys online softmax, MergeWaves and the
// window rule of RowKeys, which gemma4 keeps as the fallback beside its
// WMMA prefill and split decode kernels. Changes: the scores are scaled by
// query_pre_attn_scalar^-0.5 (Gemma 3; gemma4 scales by 1), head_dim 128 is
// instantiated beside 256, and the sibling/drafter/derived-key fields are
// gone, so every row r is position first_position + r. The WMMA prefill
// attention (attention_wmma.hip.cpp) takes only head_dim 256 and 512 with
// even head groups and the split kernels only gemma4's groups, so neither
// fits the 27B (head_dim 128, groups of 2) and neither is transferred;
// UPSTREAM.md and docs/HARDWARE.md list them as throughput follow-ups.
//
// Built with -fno-fast-math -ffp-contract=off (extension.cmake), as gemma4
// builds its attention.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "src/hip/kernels.hpp"

namespace gufo::models::gemmascope::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kWaves = kThreads / kWave;

template<int M>
__device__ __forceinline__ float XorLane(float v) {
  static_assert(M > 0 && M < kWave && (M & (M - 1)) == 0);
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210, 0xfedcba98, false, false));
  } else {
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

struct KeyRange {
  std::uint32_t lo;
  std::uint32_t hi;
};

/// Keys row `row` attends: [position + 1 - window, position] on sliding
/// layers once the window is full, else [0, position].
__device__ inline KeyRange RowKeys(const AttentionArgs& a, std::uint32_t row) {
  const std::uint32_t position = a.first_position + row;
  const std::uint32_t hi = position + 1;
  std::uint32_t lo = 0;
  if (a.window != 0 && position + 1 > a.window) {
    lo = position + 1 - a.window;
  }
  return {lo, hi};
}

/// One wave's online-softmax state over its keys, per lane D/32 values.
template<int D>
struct WaveState {
  static constexpr int kPerLane = D / kWave;
  float m;
  float l;
  float acc[kPerLane];
};

template<int D>
__device__ inline void AttendKeys(const AttentionArgs& a, const float* q_lane,
                                  std::uint32_t kvh, std::uint32_t begin,
                                  std::uint32_t end, WaveState<D>& st) {
  constexpr int P = D / kWave;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const std::size_t stride = static_cast<std::size_t>(a.kv_heads) * D;
  // Keys are assigned to waves by absolute index, so the partition of a
  // chunk never depends on the query batch.
  const std::uint32_t first =
      begin + ((wave - static_cast<int>(begin % kWaves)) + kWaves) % kWaves;
  for (std::uint32_t key = first; key < end; key += kWaves) {
    const std::uint32_t slot = a.ring != 0 ? key % a.ring : key;
    const auto* k = reinterpret_cast<const __half*>(a.k_cache) + slot * stride +
                    kvh * D + lane * P;
    const auto* v = reinterpret_cast<const __half*>(a.v_cache) + slot * stride +
                    kvh * D + lane * P;
    float dot = 0.0F;
#pragma unroll
    for (int i = 0; i < P; ++i) {
      dot += q_lane[i] * __half2float(k[i]);
    }
    // Gemma 3: scores times query_pre_attn_scalar^-0.5
    // (modeling_gemma3.py:318, eager_attention_forward).
    const float s = WaveSum(dot) * a.scale;
    const float m_new = fmaxf(st.m, s);
    const float correction = expf(st.m - m_new);
    const float p = expf(s - m_new);
    st.l = st.l * correction + p;
#pragma unroll
    for (int i = 0; i < P; ++i) {
      st.acc[i] = st.acc[i] * correction + p * __half2float(v[i]);
    }
    st.m = m_new;
  }
}

/// Merges the waves' states in wave order and writes acc / l.
template<int D>
__device__ inline void MergeWaves(const WaveState<D>& st, float* dst) {
  constexpr int P = D / kWave;
  __shared__ float s_m[kWaves];
  __shared__ float s_l[kWaves];
  __shared__ float s_acc[kWaves * D];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  if (lane == 0) {
    s_m[wave] = st.m;
    s_l[wave] = st.l;
  }
#pragma unroll
  for (int i = 0; i < P; ++i) {
    s_acc[wave * D + lane * P + i] = st.acc[i];
  }
  __syncthreads();
  float m = -INFINITY;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    m = fmaxf(m, s_m[w]);
  }
  float l = 0.0F;
  float scale[kWaves];
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    scale[w] = s_m[w] == -INFINITY ? 0.0F : expf(s_m[w] - m);
    l += s_l[w] * scale[w];
  }
  for (int d = threadIdx.x; d < D; d += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      acc += s_acc[w * D + d] * scale[w];
    }
    dst[d] = l > 0.0F ? acc / l : 0.0F;
  }
}

/// Single-pass attention, one block per (head, row).
template<int D>
__global__ void __launch_bounds__(kThreads) AttentionKernel(AttentionArgs a) {
  constexpr int P = D / kWave;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t row = blockIdx.z;
  const std::uint32_t kvh = head / (a.heads / a.kv_heads);
  const KeyRange keys = RowKeys(a, row);
  const int lane = threadIdx.x % kWave;
  const float* qh =
      a.q + (static_cast<std::size_t>(row) * a.heads + head) * D + lane * P;
  float q_lane[P];
#pragma unroll
  for (int i = 0; i < P; ++i) {
    q_lane[i] = qh[i];
  }
  WaveState<D> st;
  st.m = -INFINITY;
  st.l = 0.0F;
#pragma unroll
  for (int i = 0; i < P; ++i) {
    st.acc[i] = 0.0F;
  }
  if (keys.lo < keys.hi) {
    AttendKeys<D>(a, q_lane, kvh, keys.lo, keys.hi, st);
  }
  float* dst = a.out + (static_cast<std::size_t>(row) * a.heads + head) * D;
  MergeWaves<D>(st, dst);
}

}  // namespace

void Attention(const AttentionArgs& args, hipStream_t stream) {
  if (args.kv_heads == 0 || args.heads % args.kv_heads != 0) {
    throw std::invalid_argument("attention heads must group over KV heads");
  }
  if (args.ring != 0 && args.window != 0 && args.ring < args.window + args.rows) {
    throw std::invalid_argument("the ring cache is narrower than window + rows");
  }
  const dim3 grid(1, args.heads, args.rows);
  switch (args.head_dim) {
    case 128:
      AttentionKernel<128><<<grid, kThreads, 0, stream>>>(args);
      return;
    case 256:
      AttentionKernel<256><<<grid, kThreads, 0, stream>>>(args);
      return;
    default:
      throw std::invalid_argument("Attention supports head_dim 128 and 256");
  }
}

}  // namespace gufo::models::gemmascope::rocm
