// SPDX-License-Identifier: MIT
// GPU test (labels gpu;hip;gfx1151; passed on the device 2026-12-13): the executor's
// kernels against double-precision host formulas on random inputs.
//   - EmbedRows, ScaleRmsNorm (h and the scaled x written back),
//     RmsNorm, PostAttentionNorm, PostFeedForwardNorm (with and without the
//     fused next norm), GeGlu, AddRows;
//   - QkvPost (q/k norms, table RoPE at large positions, binary16 caches, a
//     ring slot) and Attention (GQA, sliding window over a ring, full
//     causal) at head_dim 128 (27B) and 256 (270M);
//   - LaunchHalfGemv and UnquantizedF16Gemm against the same binary16
//     weights, and the two agree with each other;
//   - ConvertBf16ToHalf and NarrowActivations count values past 65504.
// Skips (77) when no gfx1151 device is visible. Tolerances are relative to
// the row norm: 2e-6 for FP32 elementwise work, 1e-3 where binary16
// rounding of activations or caches enters.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>

#include "src/hip/engine_hip.hpp"
#include "src/hip/gemv.hpp"
#include "src/hip/half_gemm.hpp"
#include "src/hip/kernels.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using namespace gufo::models::gemmascope::rocm;
using gemmascope_test::Expect;
using gemmascope_test::Sci;

namespace {

std::mt19937 rng(20261210);

std::vector<float> Random(std::size_t n, float scale = 1.0F) {
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (float& x : v)
    x = dist(rng);
  return v;
}

std::uint16_t HalfBits(float v) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(v));
}
float FromHalf(std::uint16_t bits) {
  return static_cast<float>(std::bit_cast<_Float16>(bits));
}
float RoundHalf(float v) { return FromHalf(HalfBits(v)); }

template<typename T>
struct Device {
  T* p{nullptr};
  std::size_t n{0};
  explicit Device(std::size_t count) : n(count) {
    if (hipMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)) != hipSuccess)
      throw std::runtime_error("hipMalloc");
    (void)hipMemset(p, 0, std::max<std::size_t>(count, 1) * sizeof(T));
  }
  explicit Device(const std::vector<T>& v) : Device(v.size()) { Put(v); }
  ~Device() { (void)hipFree(p); }
  void Put(const std::vector<T>& v) {
    (void)hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice);
  }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost);
    return v;
  }
};

/// max over rows of ||a - b|| / ||b||.
double RowError(const std::vector<float>& a, const std::vector<double>& b,
                std::size_t width) {
  double worst = 0.0;
  for (std::size_t r = 0; r < b.size() / width; ++r) {
    double dd = 0, bb = 0;
    for (std::size_t i = r * width; i < (r + 1) * width; ++i) {
      dd += (a[i] - b[i]) * (a[i] - b[i]);
      bb += b[i] * b[i];
    }
    worst = std::max(worst, std::sqrt(dd / std::max(bb, 1e-300)));
  }
  return worst;
}

std::vector<double> HostRms(const std::vector<double>& x, const std::vector<float>& w,
                            std::size_t dim, float eps) {
  std::vector<double> y(x.size());
  for (std::size_t r = 0; r < x.size() / dim; ++r) {
    double ss = 0;
    for (std::size_t i = 0; i < dim; ++i)
      ss += x[r * dim + i] * x[r * dim + i];
    const double s = 1.0 / std::sqrt(ss / dim + eps);
    for (std::size_t i = 0; i < dim; ++i)
      y[r * dim + i] = x[r * dim + i] * s * w[i];
  }
  return y;
}

std::vector<double> Widen(const std::vector<float>& v) { return {v.begin(), v.end()}; }

void Norms() {
  const float eps = 1e-6F;
  for (const std::uint32_t rows : {1U, 3U, 40U}) {
    for (const std::uint32_t dim : {640U, 5376U}) {
      const std::string tag = " rows " + std::to_string(rows) + " dim " + std::to_string(dim);
      const auto x0 = Random(std::size_t{rows} * dim, 3.0F);
      const auto f = Random(std::size_t{rows} * dim, 50.0F);
      auto w1 = Random(dim, 0.2F), w2 = Random(dim, 0.2F);
      for (float& v : w1) v += 1.0F;
      for (float& v : w2) v += 1.0F;
      {
        Device<float> x(x0), h(x0.size()), dw(w1);
        ScaleRmsNorm(x.p, 25.3F, dw.p, h.p, rows, dim, eps, nullptr);
        auto xs = Widen(x0);
        for (double& v : xs) v *= 25.3F;
        const double e = RowError(h.Get(), HostRms(xs, w1, dim, eps), dim);
        Expect(e < 2e-6, "ScaleRmsNorm" + tag + " rel " + Sci(e));
        // x is the residual stream of every later layer: the scaled
        // embedding must be written back.
        const double ex = RowError(x.Get(), xs, dim);
        Expect(ex < 2e-6, "ScaleRmsNorm writes x * scale back to x" + tag + " rel " + Sci(ex));
      }
      for (const bool fused : {true, false}) {
        Device<float> x(x0), h(x0.size()), df(f), dp(w1), dn(w2);
        PostFeedForwardNorm(df.p, dp.p, x.p, fused ? dn.p : nullptr, h.p, rows, dim,
                            eps, nullptr);
        const auto post = HostRms(Widen(f), w1, dim, eps);
        std::vector<double> xr(x0.size());
        for (std::size_t i = 0; i < xr.size(); ++i)
          xr[i] = x0[i] + post[i];
        const double ex = RowError(x.Get(), xr, dim);
        Expect(ex < 2e-6, std::string("PostFeedForwardNorm residual") +
                              (fused ? " fused" : " unfused") + tag + " rel " + Sci(ex));
        if (fused) {
          const double eh = RowError(h.Get(), HostRms(xr, w2, dim, eps), dim);
          Expect(eh < 2e-6, "PostFeedForwardNorm next norm" + tag + " rel " + Sci(eh));
        } else {
          const auto hv = h.Get();
          Expect(std::all_of(hv.begin(), hv.end(), [](float v) { return v == 0.0F; }),
                 "PostFeedForwardNorm without next norm leaves h" + tag);
          // The steered path: add, then RmsNorm.
          const auto steer = Random(dim, 4.0F);
          Device<float> ds(steer);
          AddRows(x.p, ds.p, rows, dim, nullptr);
          RmsNorm(x.p, dn.p, h.p, rows, dim, eps, nullptr);
          for (std::size_t i = 0; i < xr.size(); ++i)
            xr[i] += steer[i % dim];
          const double ea = RowError(x.Get(), xr, dim);
          const double en = RowError(h.Get(), HostRms(xr, w2, dim, eps), dim);
          Expect(ea < 2e-6 && en < 2e-6,
                 "AddRows + RmsNorm" + tag + " rel " + Sci(ea) + ", " + Sci(en));
        }
      }
      {
        Device<float> x(x0), h(x0.size()), dO(f), dp(w1), dn(w2);
        PostAttentionNorm(dO.p, dp.p, x.p, dn.p, h.p, rows, dim, eps, nullptr);
        const auto post = HostRms(Widen(f), w1, dim, eps);
        std::vector<double> xr(x0.size());
        for (std::size_t i = 0; i < xr.size(); ++i)
          xr[i] = x0[i] + post[i];
        const double e = RowError(h.Get(), HostRms(xr, w2, dim, eps), dim);
        Expect(e < 2e-6, "PostAttentionNorm" + tag + " rel " + Sci(e));
      }
    }
  }
}

void Elementwise() {
  const std::uint32_t vocab = 300, dim = 640, rows = 5;
  const auto table = Random(std::size_t{vocab} * dim, 0.05F);
  std::vector<std::uint16_t> bits(table.size());
  for (std::size_t i = 0; i < bits.size(); ++i)
    bits[i] = HalfBits(table[i]);
  const std::vector<std::int32_t> ids = {2, 0, 299, 17, 2};
  Device<std::uint16_t> dt(bits);
  Device<std::int32_t> di(ids);
  Device<float> x(std::size_t{rows} * dim);
  EmbedRows(dt.p, di.p, x.p, rows, dim, nullptr);
  const auto got = x.Get();
  bool same = true;
  for (std::uint32_t r = 0; r < rows; ++r)
    for (std::uint32_t i = 0; i < dim; ++i)
      same = same && got[r * dim + i] == FromHalf(bits[std::size_t(ids[r]) * dim + i]);
  Expect(same, "EmbedRows gathers binary16 rows exactly");

  const auto g = Random(10000, 3.0F), u = Random(10000, 3.0F);
  Device<float> dg(g), du(u);
  GeGlu(dg.p, du.p, g.size(), nullptr);
  const auto out = dg.Get();
  double worst = 0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    const double a = g[i];
    const double want =
        0.5 * a * (1 + std::tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))) * u[i];
    worst = std::max(worst, std::abs(out[i] - want) / std::max(1.0, std::abs(want)));
  }
  Expect(worst < 1e-5, "GeGlu matches gelu_tanh(g) * u (" + Sci(worst) + ")");
}

/// Host attention of one row: q [heads][hd] against binary16 caches.
struct AttnCase {
  std::uint32_t hd, heads, kv_heads, rows, first, window, ring, context;
};

void AttentionCase(const AttnCase& c) {
  const std::string tag = " hd " + std::to_string(c.hd) + " heads " +
                          std::to_string(c.heads) + "/" + std::to_string(c.kv_heads) +
                          " first " + std::to_string(c.first) + " window " +
                          std::to_string(c.window) + " ring " + std::to_string(c.ring);
  const float eps = 1e-6F;
  const float scale = 1.0F / std::sqrt(168.0F);
  const std::uint32_t slots = c.ring != 0 ? c.ring : c.context;
  const std::size_t qd = std::size_t{c.heads} * c.hd, kvd = std::size_t{c.kv_heads} * c.hd;
  // inv_freq as RopeInverseFrequencies builds it (theta 1e6, linear 8).
  std::vector<float> inv(c.hd / 2);
  for (std::uint32_t i = 0; i < c.hd / 2; ++i)
    inv[i] = (1.0F / std::pow(1e6F, float(2 * i) / float(c.hd))) / 8.0F;
  auto qn = Random(c.hd, 0.3F), kn = Random(c.hd, 0.3F);
  for (float& v : qn) v += 1.0F;
  for (float& v : kn) v += 1.0F;
  // Earlier keys are written by an earlier QkvPost over the same caches.
  const std::uint32_t total = c.first + c.rows;
  const auto q_all = Random(std::size_t{total} * qd, 2.0F);
  const auto k_all = Random(std::size_t{total} * kvd, 2.0F);
  const auto v_all = Random(std::size_t{total} * kvd, 2.0F);
  Device<std::uint16_t> kc(std::size_t{slots} * kvd), vc(std::size_t{slots} * kvd);
  Device<float> dqn(qn), dkn(kn), dinv(inv);
  Device<std::uint32_t> overflow(1);
  // Host: normalized, rotated Q and K in double; caches rounded to binary16.
  std::vector<double> qh(std::size_t{total} * qd), kh(std::size_t{total} * kvd);
  const auto norm_rope = [&](const float* src, double* dst, const std::vector<float>& w,
                             std::uint32_t pos) {
    double ss = 0;
    for (std::uint32_t i = 0; i < c.hd; ++i)
      ss += double(src[i]) * src[i];
    const double s = 1.0 / std::sqrt(ss / c.hd + eps);
    std::vector<double> t(c.hd);
    for (std::uint32_t i = 0; i < c.hd; ++i)
      t[i] = src[i] * s * w[i];
    for (std::uint32_t i = 0; i < c.hd / 2; ++i) {
      const float angle = float(pos) * inv[i];
      const double cs = std::cos(double(angle)), sn = std::sin(double(angle));
      dst[i] = t[i] * cs - t[i + c.hd / 2] * sn;
      dst[i + c.hd / 2] = t[i + c.hd / 2] * cs + t[i] * sn;
    }
  };
  for (std::uint32_t p = 0; p < total; ++p) {
    for (std::uint32_t h = 0; h < c.heads; ++h)
      norm_rope(&q_all[(std::size_t{p} * c.heads + h) * c.hd],
                &qh[(std::size_t{p} * c.heads + h) * c.hd], qn, p);
    for (std::uint32_t h = 0; h < c.kv_heads; ++h)
      norm_rope(&k_all[(std::size_t{p} * c.kv_heads + h) * c.hd],
                &kh[(std::size_t{p} * c.kv_heads + h) * c.hd], kn, p);
  }
  // Device: the earlier rows one chunk at a time, then the rows under test.
  std::vector<float> q_out;
  for (std::uint32_t at = 0; at < total;) {
    const std::uint32_t n = at < c.first ? std::min(c.first - at, 64U) : c.rows;
    std::vector<float> q(q_all.begin() + std::size_t{at} * qd,
                         q_all.begin() + std::size_t{at + n} * qd);
    std::vector<float> k(k_all.begin() + std::size_t{at} * kvd,
                         k_all.begin() + std::size_t{at + n} * kvd);
    std::vector<float> v(v_all.begin() + std::size_t{at} * kvd,
                         v_all.begin() + std::size_t{at + n} * kvd);
    Device<float> dq(q), dk(k), dv(v), out(std::size_t{n} * qd);
    QkvPost({dq.p, dk.p, dv.p, dqn.p, dkn.p, dinv.p, kc.p, vc.p, n, c.heads, c.kv_heads,
             c.hd, at, c.ring, eps, overflow.p},
            nullptr);
    if (at >= c.first) {
      q_out = dq.Get();
      Attention({dq.p, kc.p, vc.p, out.p, n, c.heads, c.kv_heads, c.hd, at, c.window,
                 c.ring, scale},
                nullptr);
      const auto got = out.Get();
      std::vector<double> want(got.size());
      const std::uint32_t group = c.heads / c.kv_heads;
      for (std::uint32_t r = 0; r < n; ++r) {
        const std::uint32_t pos = at + r;
        const std::uint32_t lo = c.window != 0 && pos + 1 > c.window ? pos + 1 - c.window : 0;
        for (std::uint32_t h = 0; h < c.heads; ++h) {
          const double* qr = &qh[(std::size_t{pos} * c.heads + h) * c.hd];
          const std::uint32_t kvh = h / group;
          std::vector<double> s;
          double m = -INFINITY;
          for (std::uint32_t key = lo; key <= pos; ++key) {
            double dot = 0;
            for (std::uint32_t i = 0; i < c.hd; ++i)
              dot += qr[i] * RoundHalf(float(kh[(std::size_t{key} * c.kv_heads + kvh) * c.hd + i]));
            s.push_back(dot * scale);
            m = std::max(m, s.back());
          }
          double l = 0;
          for (double& e : s) {
            e = std::exp(e - m);
            l += e;
          }
          for (std::uint32_t i = 0; i < c.hd; ++i) {
            double acc = 0;
            for (std::uint32_t key = lo; key <= pos; ++key)
              acc += s[key - lo] *
                     RoundHalf(v_all[(std::size_t{key} * c.kv_heads + kvh) * c.hd + i]);
            want[(std::size_t{r} * c.heads + h) * c.hd + i] = acc / l;
          }
        }
      }
      const double eq = RowError(q_out, std::vector<double>(qh.begin() + std::size_t{at} * qd,
                                                            qh.begin() + std::size_t{at + n} * qd),
                                 c.hd);
      Expect(eq < 2e-5, "QkvPost Q" + tag + " rel " + Sci(eq));
      const double ea = RowError(got, want, c.hd);
      Expect(ea < 1e-3, "Attention" + tag + " rel " + Sci(ea));
    }
    at += n;
  }
  const auto kv_bits = kc.Get();
  bool k_ok = true;
  for (std::uint32_t p = total > slots ? total - slots : 0; p < total; ++p) {
    const std::uint32_t slot = c.ring != 0 ? p % c.ring : p;
    for (std::size_t i = 0; i < kvd; i += 7)
      k_ok = k_ok && std::abs(FromHalf(kv_bits[std::size_t{slot} * kvd + i]) -
                              kh[std::size_t{p} * kvd + i]) <=
                         1e-3 * std::max(1.0, std::abs(kh[std::size_t{p} * kvd + i]));
  }
  Expect(k_ok, "QkvPost K cache holds rope(rms(k) * k_norm) in binary16" + tag);
  Expect(overflow.Get()[0] == 0, "QkvPost counts no overflow" + tag);
}

void Projections() {
  for (const auto [m, k] : {std::pair<std::uint32_t, std::uint32_t>{640, 2048},
                            {2048, 640}, {1000, 5376}}) {
    const auto w = Random(std::size_t{m} * k, 0.05F);
    std::vector<std::uint16_t> wb(w.size());
    for (std::size_t i = 0; i < w.size(); ++i)
      wb[i] = HalfBits(w[i]);
    Device<std::uint16_t> dw(wb);
    for (const std::uint32_t rows : {1U, 7U, 16U, 40U, 200U}) {
      const auto x = Random(std::size_t{rows} * k, 1.0F);
      Device<float> dx(x), y(std::size_t{rows} * m);
      const bool gemv = rows <= kMaxHalfGemvRows;
      std::vector<double> want(std::size_t{rows} * m);
      for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t i = 0; i < m; ++i) {
          double acc = 0;
          for (std::uint32_t j = 0; j < k; ++j)
            acc += double(FromHalf(wb[std::size_t{i} * k + j])) *
                   (gemv ? x[std::size_t{r} * k + j] : RoundHalf(x[std::size_t{r} * k + j]));
          want[std::size_t{r} * m + i] = acc;
        }
      if (gemv) {
        Expect(LaunchHalfGemv(dw.p, dx.p, y.p, rows, m, k, nullptr), "HalfGemv launches");
      } else {
        Device<std::uint16_t> half(std::size_t{rows} * k);
        Device<std::uint32_t> overflow(1);
        NarrowActivations(dx.p, half.p, x.size(), overflow.p, nullptr);
        Expect(UnquantizedF16Gemm(dw.p, reinterpret_cast<const __half*>(half.p), y.p, rows,
                                  m, k, nullptr, 128),
               "UnquantizedF16Gemm launches");
        Expect(overflow.Get()[0] == 0, "NarrowActivations counts no overflow");
      }
      const double e = RowError(y.Get(), want, m);
      Expect(e < 1e-5, std::string(gemv ? "HalfGemv" : "F16 GEMM") + " " +
                           std::to_string(rows) + "x" + std::to_string(m) + "x" +
                           std::to_string(k) + " rel " + Sci(e));
    }
  }
  // Overflow counters.
  std::vector<std::uint16_t> bf16 = {0x3F80, 0x4780, 0x477F, 0x7F80, 0xC780};
  // 1.0, 65536, 65280, +inf, -65536: three past the binary16 range.
  Device<std::uint16_t> db(bf16);
  Device<std::uint32_t> overflow(1);
  ConvertBf16ToHalf(db.p, bf16.size(), overflow.p, nullptr);
  Expect(overflow.Get()[0] == 3, "ConvertBf16ToHalf counts 3 values past 65504");
  Device<float> big(std::vector<float>{1.0F, 70000.0F, -1e6F, 65504.0F});
  Device<std::uint16_t> half(4);
  Device<std::uint32_t> narrow(1);
  NarrowActivations(big.p, half.p, 4, narrow.p, nullptr);
  Expect(narrow.Get()[0] == 2, "NarrowActivations counts 2 values past 65504");
}

}  // namespace

int main() {
  std::string why;
  if (!HipDevicePresent(&why)) {
    std::printf("SKIP  %s\n", why.c_str());
    return 77;
  }
  Norms();
  Elementwise();
  // 27B shapes: hd 128, 32/16 heads, window 1024 over a 1536-slot ring that
  // has wrapped; 270M shapes: hd 256, 4/1 heads, window 512.
  AttentionCase({128, 32, 16, 1, 1700, 1024, 1536, 0});
  AttentionCase({128, 32, 16, 40, 1500, 1024, 1536, 0});
  AttentionCase({128, 32, 16, 40, 100, 0, 0, 4096});
  AttentionCase({256, 4, 1, 1, 700, 512, 1024, 0});
  AttentionCase({256, 4, 1, 33, 0, 0, 0, 64});
  Projections();
  return gemmascope_test::Finish();
}
