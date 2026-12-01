// L0: W4A8 (s8xs4 m16n8k32 + H_256/128/64 + per-group symmetric INT8 + r=32/64 BF16 SVD) against an exact FP64
// group-int32-dot oracle across all 16 signed 4-bit nibbles, DiT shapes, odd M (1, 17, 255, 4096), g=256/128/64,
// Plain/Bias/Gate/DualSwiGLU/quantize_norm, W4A8-vs-W4A4 accuracy gap vs FP32 unquantized reference, and --bench.
#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using oracle::Random;

__device__ __forceinline__ std::uint32_t unpack_s4x4_to_s8x4_ref(std::uint32_t word, std::uint32_t perm_sel) {
  const std::uint32_t dup = __byte_perm(word, 0u, perm_sel);
  const std::uint32_t nibs = (dup & 0x000F000Fu) | ((dup >> 4) & 0x0F000F00u);
  return (nibs & 0x08080808u) * 30u + nibs;
}

__global__ void test_unpack_all_nibbles_kernel(std::int8_t* out_lo, std::int8_t* out_hi) {
  const int tid = threadIdx.x;
  if (tid >= 16) return;
  // Pack 8 nibbles with every value [0..15] in different slots across threads.
  std::uint32_t word = 0;
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t nib = std::uint32_t((tid + i) & 0xF);
    word |= (nib << (4 * i));
  }
  const std::uint32_t lo = unpack_s4x4_to_s8x4_ref(word, 0x1100u);
  const std::uint32_t hi = unpack_s4x4_to_s8x4_ref(word, 0x3322u);
  for (int i = 0; i < 4; ++i) {
    out_lo[tid * 4 + i] = static_cast<std::int8_t>((lo >> (8 * i)) & 0xFFu);
    out_hi[tid * 4 + i] = static_cast<std::int8_t>((hi >> (8 * i)) & 0xFFu);
  }
}

void test_exhaustive_nibble_unpack() {
  Buffer<std::int8_t> d_lo(64), d_hi(64);
  test_unpack_all_nibbles_kernel<<<1, 32>>>(d_lo.pointer, d_hi.pointer);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::int8_t> h_lo(64), h_hi(64);
  CUDA_CHECK(cudaMemcpy(h_lo.data(), d_lo.pointer, 64, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_hi.data(), d_hi.pointer, 64, cudaMemcpyDeviceToHost));
  for (int tid = 0; tid < 16; ++tid) {
    for (int i = 0; i < 4; ++i) {
      const int nib_lo = (tid + i) & 0xF;
      const int want_lo = nib_lo >= 8 ? (nib_lo - 16) : nib_lo;
      require(int(h_lo[tid * 4 + i]) == want_lo, "s4->s8 unpack lo nibble mismatch");
      const int nib_hi = (tid + i + 4) & 0xF;
      const int want_hi = nib_hi >= 8 ? (nib_hi - 16) : nib_hi;
      require(int(h_hi[tid * 4 + i]) == want_hi, "s4->s8 unpack hi nibble mismatch");
    }
  }
  std::printf("  [PASS] exhaustive s4->s8 unpack (all 16 signed nibbles [-8..+7], lo/hi halves)\n");
}

double gaussian(Random& rng) {
  return (rng.uniform() + rng.uniform() + rng.uniform() + rng.uniform() - 2.0) * std::sqrt(3.0);
}

void hadamard_f64(double* x, int n) {
  for (int step = 1; step < n; step <<= 1) {
    for (int i = 0; i < n; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = x[i + j];
        const double b = x[i + j + step];
        x[i + j] = a + b;
        x[i + j + step] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(double(n));
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

int unpack_s4(std::uint8_t byte, int odd) {
  const int nib = odd ? ((byte >> 4) & 0xF) : (byte & 0xF);
  return nib >= 8 ? (nib - 16) : nib;
}

std::vector<double> oracle_row_w4a8(const __nv_bfloat16* x_row, int n, int k, int rank, int grp,
                                    const std::uint8_t* q_w, const __half* w_scale_nk,
                                    const __nv_bfloat16* smooth_scale, const __nv_bfloat16* lora_down,
                                    const __nv_bfloat16* lora_up, const __nv_bfloat16* bias) {
  const int groups = k / grp;
  std::vector<double> xs(k);
  for (int c = 0; c < k; ++c)
    xs[c] = double(__bfloat162float(x_row[c])) / double(__bfloat162float(smooth_scale[c]));

  std::vector<int> qx(k);
  std::vector<double> sx(groups);
  std::vector<double> blk(grp);
  for (int g = 0; g < groups; ++g) {
    for (int j = 0; j < grp; ++j) blk[j] = xs[g * grp + j];
    hadamard_f64(blk.data(), grp);
    double amax = 0.0;
    for (int j = 0; j < grp; ++j) amax = std::max(amax, std::fabs(blk[j]));
    const double s_raw = std::clamp(amax / 127.0, 1e-7, 65504.0);
    const __half s_h = __float2half_rn(float(s_raw));
    sx[g] = double(__half2float(s_h));
    for (int j = 0; j < grp; ++j) {
      const long q = std::lrint(blk[j] / sx[g]);
      qx[g * grp + j] = int(std::clamp(q, -127L, 127L));
    }
  }

  std::vector<double> t(rank, 0.0);
  for (int r = 0; r < rank; ++r) {
    double acc = 0.0;
    for (int c = 0; c < k; ++c) {
      const double ld_eff = double(__bfloat162float(__float2bfloat16_rn(
          __bfloat162float(lora_down[std::size_t(r) * k + c]) / __bfloat162float(smooth_scale[c]))));
      acc += double(__bfloat162float(x_row[c])) * ld_eff;
    }
    t[r] = double(__bfloat162float(__float2bfloat16_rn(float(acc))));
  }

  std::vector<double> out(n, 0.0);
  for (int row = 0; row < n; ++row) {
    double y_q = 0.0;
    const std::uint8_t* qw_row = q_w + std::size_t(row) * (k / 2);
    const __half* sw_row = w_scale_nk + std::size_t(row) * groups;
    for (int g = 0; g < groups; ++g) {
      std::int32_t dot = 0;
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        dot += qx[col] * unpack_s4(qw_row[col >> 1], col & 1);
      }
      y_q += double(dot) * sx[g] * double(__half2float(sw_row[g]));
    }
    double y_svd = 0.0;
    for (int r = 0; r < rank; ++r) y_svd += t[r] * double(__bfloat162float(lora_up[std::size_t(row) * rank + r]));
    double sum = y_q + y_svd;
    if (bias) sum += double(__bfloat162float(bias[row]));
    out[row] = sum;
  }
  return out;
}

double rel_l2_row(const __nv_bfloat16* got, const std::vector<double>& ref) {
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = double(__bfloat162float(got[i])) - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  return std::sqrt(err2 / std::max(ref2, 1e-24));
}

struct HostWeight {
  int n, k, rank, grp;
  std::vector<std::uint8_t> q_weight;
  std::vector<__half> w_scale_nk;
  std::vector<__nv_bfloat16> lora_up;
  std::vector<__nv_bfloat16> lora_down;
  std::vector<__nv_bfloat16> smooth_scale;
  std::vector<__nv_bfloat16> bias;
};

HostWeight make_synthetic_weight(Random& rng, int n, int k, int rank, int grp, bool with_bias = false,
                                 bool all_nibbles_pattern = false) {
  HostWeight hw{n, k, rank, grp, {}, {}, {}, {}, {}, {}};
  hw.q_weight.resize(std::size_t(n) * (k / 2));
  hw.w_scale_nk.resize(std::size_t(n) * (k / grp));
  hw.lora_up.resize(std::size_t(n) * rank);
  hw.lora_down.resize(std::size_t(rank) * k);
  hw.smooth_scale.resize(k);

  for (std::size_t i = 0; i < hw.q_weight.size(); ++i) {
    if (all_nibbles_pattern) {
      const int lo = int((2 * i) & 0xF);
      const int hi = int((2 * i + 1) & 0xF);
      hw.q_weight[i] = std::uint8_t(lo | (hi << 4));
    } else {
      const int lo = int(std::floor(rng.uniform() * 16.0)) & 0xF;
      const int hi = int(std::floor(rng.uniform() * 16.0)) & 0xF;
      hw.q_weight[i] = std::uint8_t(lo | (hi << 4));
    }
  }
  for (auto& s : hw.w_scale_nk) s = __float2half_rn(float(0.01 + 0.04 * rng.uniform()));
  for (auto& u : hw.lora_up) u = __float2bfloat16_rn(float(0.05 * gaussian(rng)));
  for (auto& d : hw.lora_down) d = __float2bfloat16_rn(float(0.05 * gaussian(rng)));
  for (auto& sm : hw.smooth_scale) sm = __float2bfloat16_rn(float(0.5 + 1.5 * rng.uniform()));
  if (with_bias) {
    hw.bias.resize(n);
    for (auto& b : hw.bias) b = __float2bfloat16_rn(float(0.3 * gaussian(rng)));
  }
  return hw;
}

struct DeviceWeight {
  Buffer<std::uint8_t> mem;
  Buffer<__nv_bfloat16> bias;
  linear::Weight w;

  explicit DeviceWeight(const HostWeight& hw)
      : mem(linear::int4::weight_bytes(hw.n, hw.k, hw.rank, hw.grp)),
        bias(hw.bias.empty() ? 1 : hw.n) {
    w = linear::int4::place_weight(mem.pointer, hw.n, hw.k, hw.rank, hw.grp);
    CUDA_CHECK(cudaMemcpy(w.codes, hw.q_weight.data(), hw.q_weight.size(), cudaMemcpyHostToDevice));
    if (hw.rank > 0) {
      CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.lora_up), hw.lora_up.data(),
                            hw.lora_up.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    Buffer<__half> d_ws_nk(hw.w_scale_nk.size());
    Buffer<__nv_bfloat16> d_ld_raw(std::max<std::size_t>(1, hw.lora_down.size()));
    Buffer<__nv_bfloat16> d_sm(hw.smooth_scale.size());
    CUDA_CHECK(cudaMemcpy(d_ws_nk.pointer, hw.w_scale_nk.data(), hw.w_scale_nk.size() * sizeof(__half),
                          cudaMemcpyHostToDevice));
    if (!hw.lora_down.empty()) {
      CUDA_CHECK(cudaMemcpy(d_ld_raw.pointer, hw.lora_down.data(), hw.lora_down.size() * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_sm.pointer, hw.smooth_scale.data(), hw.smooth_scale.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    linear::int4::prepare_weight(d_ws_nk.pointer, hw.rank > 0 ? d_ld_raw.pointer : nullptr, d_sm.pointer, w, 0);
    if (!hw.bias.empty()) {
      CUDA_CHECK(cudaMemcpy(bias.pointer, hw.bias.data(), hw.bias.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      w.bias = bias.pointer;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

void check_plain(Random& rng, int m, int n, int k, int rank, int grp, bool with_bias, bool pattern = false) {
  const HostWeight hw = make_synthetic_weight(rng, n, k, rank, grp, with_bias, pattern);
  DeviceWeight dw(hw);

  std::vector<__nv_bfloat16> hx(std::size_t(m) * k);
  for (auto& v : hx) v = __float2bfloat16_rn(float(gaussian(rng)));
  Buffer<__nv_bfloat16> dx(hx.size());
  CUDA_CHECK(cudaMemcpy(dx.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  Buffer<std::uint8_t> code_mem(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
  Buffer<__nv_bfloat16> dy(std::size_t(m) * n);

  const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                               dx.pointer, m, k, code_mem.pointer, 0, &dw.w);
  linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> hy(std::size_t(m) * n);
  CUDA_CHECK(cudaMemcpy(hy.data(), dy.pointer, hy.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  std::vector<int> sample_rows = {0, m / 2, m - 1};
  if (m > 17) sample_rows.push_back(17);
  if (m > 129) sample_rows.push_back(129);
  double worst = 0.0;
  for (int r : sample_rows) {
    const auto ref = oracle_row_w4a8(hx.data() + std::size_t(r) * k, n, k, rank, grp, hw.q_weight.data(),
                                     hw.w_scale_nk.data(), hw.smooth_scale.data(),
                                     rank > 0 ? hw.lora_down.data() : nullptr,
                                     rank > 0 ? hw.lora_up.data() : nullptr,
                                     with_bias ? hw.bias.data() : nullptr);
    worst = std::max(worst, rel_l2_row(hy.data() + std::size_t(r) * n, ref));
  }
  std::printf("  [PASS] plain M=%-4d N=%-5d K=%-5d g=%-3d r=%-2d bias=%d -> worst rel_l2=%.6f\n",
              m, n, k, grp, rank, int(with_bias), worst);
  require(worst < 6e-3, "w4a8 plain mismatch vs exact FP64 oracle");
}

void check_epilogues_and_norm(Random& rng, int m, int n, int k, int rank, int grp) {
  // 1. Gate epilogue vs multiply + norm::gate
  {
    const HostWeight hw = make_synthetic_weight(rng, n, k, rank, grp, false);
    DeviceWeight dw(hw);
    std::vector<__nv_bfloat16> hx(std::size_t(m) * k), hh(std::size_t(m + 7) * n);
    for (auto& v : hx) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : hh) v = __float2bfloat16_rn(float(gaussian(rng)));
    std::vector<float> hgate(2 * n);
    for (auto& v : hgate) v = float(0.2 + 0.5 * rng.uniform());
    const int begin = 7;
    std::vector<norm::Range> hranges = {{0, begin + m / 2, 0}, {begin + m / 2, begin + m, 1}};

    Buffer<__nv_bfloat16> dx(hx.size()), dy(std::size_t(m) * n), dh_ref(hh.size()), dh_fused(hh.size());
    Buffer<float> dgate(hgate.size());
    Buffer<norm::Range> dranges(hranges.size());
    CUDA_CHECK(cudaMemcpy(dx.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh_ref.pointer, hh.data(), hh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh_fused.pointer, hh.data(), hh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dgate.pointer, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dranges.pointer, hranges.data(), hranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice));

    Buffer<std::uint8_t> code_mem(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                 dx.pointer, m, k, code_mem.pointer, 0, &dw.w);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy.pointer, 0);
    // Shift ranges for reference norm::gate on [0, m)
    std::vector<norm::Range> ref_ranges = {{0, m / 2, 0}, {m / 2, m, 1}};
    Buffer<norm::Range> dref_ranges(ref_ranges.size());
    CUDA_CHECK(cudaMemcpy(dref_ranges.pointer, ref_ranges.data(), ref_ranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice));
    norm::gate(dh_ref.pointer + std::size_t(begin) * n, dy.pointer, dgate.pointer, n, dref_ranges.pointer, 2, n, 0);

    linear::Gate gate{dh_fused.pointer, dgate.pointer, n, dranges.pointer, 2, begin};
    linear::multiply_gate(linear::Format::int4, linear::Path::w4a8, coded, dw.w, gate, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> out_ref(hh.size()), out_fused(hh.size());
    CUDA_CHECK(cudaMemcpy(out_ref.data(), dh_ref.pointer, hh.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_fused.data(), dh_fused.pointer, hh.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    require(std::memcmp(out_ref.data(), out_fused.data(), hh.size() * sizeof(__nv_bfloat16)) == 0,
            "w4a8 multiply_gate must be bit-identical to multiply + norm::gate");
    std::printf("  [PASS] multiply_gate bit-exact M=%d N=%d K=%d g=%d r=%d\n", m, n, k, grp, rank);
  }

  // 2. DualSwiGLU epilogue vs plain multiply + host SwiGLU
  {
    const int n2 = 2 * n;
    const HostWeight hw = make_synthetic_weight(rng, n2, k, rank, grp, false);
    DeviceWeight dw(hw);
    std::vector<__nv_bfloat16> hx(std::size_t(m) * k);
    for (auto& v : hx) v = __float2bfloat16_rn(float(gaussian(rng)));
    Buffer<__nv_bfloat16> dx(hx.size()), dy_full(std::size_t(m) * n2), dy_swi(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(dx.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    Buffer<std::uint8_t> code_mem(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                 dx.pointer, m, k, code_mem.pointer, 0, &dw.w);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy_full.pointer, 0);
    linear::multiply_swiglu(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy_swi.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hy_full(std::size_t(m) * n2), hy_swi(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(hy_full.data(), dy_full.pointer, hy_full.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy_swi.data(), dy_swi.pointer, hy_swi.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        const double g_v = double(__bfloat162float(hy_full[std::size_t(r) * n2 + c]));
        const double u_v = double(__bfloat162float(hy_full[std::size_t(r) * n2 + n + c]));
        const double ref = (g_v / (1.0 + std::exp(-g_v))) * u_v;
        const double got = double(__bfloat162float(hy_swi[std::size_t(r) * n + c]));
        err2 += (got - ref) * (got - ref);
        ref2 += ref * ref;
      }
    }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-24));
    std::printf("  [PASS] multiply_swiglu M=%d N=%d->%d K=%d g=%d r=%d -> rel_l2=%.6f\n", m, n2, n, k, grp, rank, rel);
    require(rel < 5e-3, "w4a8 multiply_swiglu mismatch");
  }

  // 3. Fused quantize_norm (with Residual) vs norm::gate + norm::modulate + quantize(plain)
  {
    const HostWeight hw = make_synthetic_weight(rng, n, k, rank, grp, false);
    DeviceWeight dw(hw);
    const int begin = 5;
    const int total = begin + m;
    std::vector<__nv_bfloat16> hx(std::size_t(total) * k), hy_res(std::size_t(total) * k), hnw(k);
    for (auto& v : hx) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : hy_res) v = __float2bfloat16_rn(float(0.5 * gaussian(rng)));
    for (auto& v : hnw) v = __float2bfloat16_rn(float(0.8 + 0.4 * rng.uniform()));
    std::vector<float> hshift(2 * k), hscale(2 * k), hgate(2 * k);
    for (int i = 0; i < 2 * k; ++i) {
      hshift[i] = float(0.1 * gaussian(rng));
      hscale[i] = float(0.1 * gaussian(rng));
      hgate[i] = float(0.3 + 0.5 * rng.uniform());
    }
    std::vector<norm::Range> hranges = {{0, begin + m / 2, 0}, {begin + m / 2, total, 1}};

    Buffer<__nv_bfloat16> dx_ref(hx.size()), dx_fused(hx.size()), dy_res(hy_res.size()), dnw(k);
    Buffer<__nv_bfloat16> dmod(hx.size()), dsmooth(std::size_t(m) * k);
    Buffer<float> dshift(hshift.size()), dscale(hscale.size()), dgate(hgate.size());
    Buffer<norm::Range> dranges(hranges.size());
    CUDA_CHECK(cudaMemcpy(dx_ref.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_fused.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy_res.pointer, hy_res.data(), hy_res.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnw.pointer, hnw.data(), k * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dshift.pointer, hshift.data(), hshift.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dscale.pointer, hscale.data(), hscale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dgate.pointer, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dranges.pointer, hranges.data(), hranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice));

    // Reference path: gate + modulate on full, then quantize + multiply on [begin, begin+m)
    norm::gate(dx_ref.pointer, dy_res.pointer, dgate.pointer, k, dranges.pointer, 2, k, 0);
    norm::modulate(dx_ref.pointer, dnw.pointer, 1e-6f, dshift.pointer, dscale.pointer, k, dranges.pointer, 2, k, dmod.pointer, 0);
    Buffer<std::uint8_t> cm_ref(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
    Buffer<std::uint8_t> cm_fused(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
    Buffer<__nv_bfloat16> dout_ref(std::size_t(m) * n), dout_fused(std::size_t(m) * n);

    const linear::Coded c_ref = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                 dmod.pointer + std::size_t(begin) * k, m, k, cm_ref.pointer, 0, &dw.w);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, c_ref, dw.w, dout_ref.pointer, 0);

    linear::Norm norm_cfg{dnw.pointer, 1e-6f, dshift.pointer, dscale.pointer, k, dranges.pointer, 2,
                          linear::Residual{dy_res.pointer, dgate.pointer}};
    const linear::Coded c_fused = linear::quantize_norm(linear::Format::int4, linear::Path::w4a8, norm_cfg,
                                                        dx_fused.pointer, begin, m, k, cm_fused.pointer, 0, &dw.w,
                                                        dsmooth.pointer);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, c_fused, dw.w, dout_fused.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_ref(std::size_t(m) * n), y_fused(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(y_ref.data(), dout_ref.pointer, y_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_fused.data(), dout_fused.pointer, y_fused.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < y_ref.size(); ++i) {
      const double a = double(__bfloat162float(y_ref[i])), b = double(__bfloat162float(y_fused[i]));
      err2 += (a - b) * (a - b);
      ref2 += a * a;
    }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-24));
    std::printf("  [PASS] quantize_norm+residual M=%d N=%d K=%d g=%d r=%d -> rel_l2=%.6f\n", m, n, k, grp, rank, rel);
    require(rel < 2e-3, "w4a8 quantize_norm mismatch vs reference");
  }
}

void check_w4a8_vs_w4a4_accuracy_gain(Random& rng) {
  // Quantize a real-like Gaussian weight to g=256 s4 + smooth=1, compare W4A8 vs W4A4 against unquantized FP32 X @ W^T.
  const int m = 256, n = 512, k = 1024, grp = 256;
  std::vector<float> wf(std::size_t(n) * k);
  for (auto& v : wf) v = float(0.05 * gaussian(rng));
  Buffer<float> d_wf(wf.size());
  CUDA_CHECK(cudaMemcpy(d_wf.pointer, wf.data(), wf.size() * sizeof(float), cudaMemcpyHostToDevice));

  Buffer<std::uint8_t> d_qw(std::size_t(n) * (k / 2));
  Buffer<__half> d_ws_nk(std::size_t(n) * (k / grp));
  linear::int4::quantize_residual_weight(d_wf.pointer, n, k, 0.95f, d_qw.pointer, d_ws_nk.pointer, 0, grp);

  Buffer<std::uint8_t> w_mem(linear::int4::weight_bytes(n, k, 0, grp));
  linear::Weight w = linear::int4::place_weight(w_mem.pointer, n, k, 0, grp);
  CUDA_CHECK(cudaMemcpy(w.codes, d_qw.pointer, std::size_t(n) * (k / 2), cudaMemcpyDeviceToDevice));
  std::vector<__nv_bfloat16> ones(k, __float2bfloat16_rn(1.f));
  Buffer<__nv_bfloat16> d_ones(k);
  CUDA_CHECK(cudaMemcpy(d_ones.pointer, ones.data(), k * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  linear::int4::prepare_weight(d_ws_nk.pointer, nullptr, d_ones.pointer, w, 0);

  // Activations with realistic kurtosis (some large channels + fine details)
  std::vector<__nv_bfloat16> hx(std::size_t(m) * k);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < k; ++c) {
      double val = gaussian(rng);
      if ((c & 63) == 0) val *= 4.0;
      hx[std::size_t(r) * k + c] = __float2bfloat16_rn(float(val));
    }
  }
  Buffer<__nv_bfloat16> dx(hx.size());
  CUDA_CHECK(cudaMemcpy(dx.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  Buffer<std::uint8_t> cm4(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::base));
  Buffer<std::uint8_t> cm8(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
  Buffer<__nv_bfloat16> dy4(std::size_t(m) * n), dy8(std::size_t(m) * n);

  const auto c4 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, dx.pointer, m, k, cm4.pointer, 0, &w);
  linear::multiply(linear::Format::int4, linear::Path::base, c4, w, dy4.pointer, 0);
  const auto c8 = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain, dx.pointer, m, k, cm8.pointer, 0, &w);
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c8, w, dy8.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> hy4(std::size_t(m) * n), hy8(std::size_t(m) * n);
  CUDA_CHECK(cudaMemcpy(hy4.data(), dy4.pointer, hy4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy8.data(), dy8.pointer, hy8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  double e4 = 0.0, e8 = 0.0, ref2 = 0.0;
  for (int r = 0; r < 32; ++r) {
    for (int col = 0; col < n; ++col) {
      double acc = 0.0;
      for (int kk = 0; kk < k; ++kk) acc += double(__bfloat162float(hx[std::size_t(r) * k + kk])) * double(wf[std::size_t(col) * k + kk]);
      const double d4 = double(__bfloat162float(hy4[std::size_t(r) * n + col])) - acc;
      const double d8 = double(__bfloat162float(hy8[std::size_t(r) * n + col])) - acc;
      e4 += d4 * d4;
      e8 += d8 * d8;
      ref2 += acc * acc;
    }
  }
  const double rel4 = std::sqrt(e4 / ref2);
  const double rel8 = std::sqrt(e8 / ref2);
  std::printf("  [PASS] FP32 unquantized ref error: W4A4 rel_l2=%.5f vs W4A8 rel_l2=%.5f (%.2fx lower error!)\n",
              rel4, rel8, rel4 / std::max(rel8, 1e-12));
  require(rel8 < rel4 * 0.80, "W4A8 must have dramatically lower error than W4A4 vs FP32 unquantized reference");
}

template <class Fn>
double bench_ms(Fn&& fn, int warmup = 5, int iters = 30) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(b));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return double(ms) / iters;
}

void run_bench(Random& rng) {
  struct Shape { const char* name; int m, n, k; bool swiglu; };
  const Shape shapes[] = {
      {"DiT-QKV  (3072->9216)",   27648, 9216,  3072,  false},
      {"DiT-Out  (3072->3072)",   27648, 3072,  3072,  false},
      {"DiT-FC1  (3072->16384)",  27648, 16384, 3072,  false},
      {"DiT-FC2  (8192->3072)",   27648, 3072,  8192,  false},
      {"H3-QKV   (5376->16128)",  30310, 16128, 5376,  false},
      {"H3-Out   (5376->5376)",   30310, 5376,  5376,  false},
      {"H3-FC1sw (5376->28672)",  6144,  28672, 5376,  true},
      {"H3-FC2   (14336->5376)",  6144,  5376,  14336, false},
  };
  std::printf("\n=== W4A8 Isolated Benchmark (g=256, r=32) ===\n");
  for (const auto& s : shapes) {
    const HostWeight hw = make_synthetic_weight(rng, s.n, s.k, 32, 256, false);
    DeviceWeight dw(hw);
    Buffer<__nv_bfloat16> dx(std::size_t(s.m) * s.k);
    Buffer<__nv_bfloat16> dy(std::size_t(s.m) * (s.swiglu ? s.n / 2 : s.n));
    Buffer<std::uint8_t> cm(linear::coded_bytes(linear::Format::int4, linear::Input::plain, s.m, s.k, linear::Path::w4a8));
    CUDA_CHECK(cudaMemset(dx.pointer, 0x3f, std::size_t(s.m) * s.k * sizeof(__nv_bfloat16)));

    linear::Coded coded{};
    const double q_ms = bench_ms([&] {
      coded = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                               dx.pointer, s.m, s.k, cm.pointer, 0, &dw.w);
    });
    const double g_ms = bench_ms([&] {
      if (s.swiglu) linear::multiply_swiglu(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy.pointer, 0);
      else linear::multiply(linear::Format::int4, linear::Path::w4a8, coded, dw.w, dy.pointer, 0);
    });
    const double ops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    const double tops = ops / (g_ms * 1e-3) / 1e12;
    const double eff_tops = ops / ((q_ms + g_ms) * 1e-3) / 1e12;
    std::printf("  %-24s M=%-5d  quant=%5.2f ms  gemm=%5.2f ms  (%6.1f TOPS gemm / %6.1f TOPS e2e)\n",
                s.name, s.m, q_ms, g_ms, tops, eff_tops);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool do_bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;

  Random rng(0x57413438ULL);
  std::printf("L0 kernels_linear_w4a8:\n");

  test_exhaustive_nibble_unpack();

  // Odd M values & all 16 nibble pattern
  for (int m : {1, 17, 255, 513}) check_plain(rng, m, 256, 512, 32, 256, false, m == 17);
  check_plain(rng, 4096, 512, 512, 32, 256, true);

  // All 4 DiT shapes (smaller M for fast L0 / memcheck)
  check_plain(rng, 131, 9216, 3072, 32, 256, false);
  check_plain(rng, 131, 3072, 3072, 32, 256, true);
  check_plain(rng, 65, 16384, 3072, 32, 256, false);
  check_plain(rng, 65, 3072, 8192, 32, 256, false);

  // Group sizes 128 and 64 + rank 0 and 64
  check_plain(rng, 145, 512, 512, 64, 128, false);
  check_plain(rng, 145, 512, 320, 32, 64, true);   // K=320 -> odd number of g=64 groups!
  check_plain(rng, 145, 512, 512, 0, 256, false);

  // Epilogues + fused quantize_norm (g=256/r=32 fused AND g=128/r=64 generic)
  check_epilogues_and_norm(rng, 145, 512, 512, 32, 256);
  check_epilogues_and_norm(rng, 145, 512, 512, 64, 128);
  check_epilogues_and_norm(rng, 73, 256, 320, 32, 64);

  // Fused w4a8::multiply_swiglu_quantize (g=256, r=32) vs separate multiply_swiglu + quantize
  for (int r_fc1 : {32, 0}) {
    const int m = 277, k_fc1 = 512, n_half = 512, n_fc1 = 2 * n_half, n_fc2 = 256, r = 32, grp = 256;
    const HostWeight h_fc1 = make_synthetic_weight(rng, n_fc1, k_fc1, r_fc1, grp, false);
    const HostWeight h_fc2 = make_synthetic_weight(rng, n_fc2, n_half, r, grp, false);
    DeviceWeight d_fc1(h_fc1), d_fc2(h_fc2);
    std::vector<__nv_bfloat16> hx(std::size_t(m) * k_fc1);
    for (auto& v : hx) v = __float2bfloat16_rn(float(gaussian(rng) * 0.4));
    Buffer<__nv_bfloat16> dx(hx.size());
    CUDA_CHECK(cudaMemcpy(dx.pointer, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    Buffer<std::uint8_t> c1_mem(linear::w4a8::coded_bytes(linear::Input::plain, m, k_fc1, r_fc1, grp));
    const linear::Coded c1 = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                              dx.pointer, m, k_fc1, c1_mem.pointer, 0, &d_fc1.w);

    Buffer<__nv_bfloat16> mid(std::size_t(m) * n_half);
    Buffer<std::uint8_t> c_ref_mem(linear::w4a8::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<__nv_bfloat16> y_ref(std::size_t(m) * n_fc2);
    linear::multiply_swiglu(linear::Format::int4, linear::Path::w4a8, c1, d_fc1.w, mid.pointer, 0);
    const linear::Coded c_ref = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                 mid.pointer, m, n_half, c_ref_mem.pointer, 0, &d_fc2.w);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, c_ref, d_fc2.w, y_ref.pointer, 0);

    Buffer<std::uint8_t> c_fus_mem(linear::w4a8::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<float> scratch_f32(std::size_t(m) * (n_half / grp) * r);
    Buffer<__nv_bfloat16> y_fus(std::size_t(m) * n_fc2);
    const linear::Coded c_fus = linear::w4a8::multiply_swiglu_quantize(
        c1, d_fc1.w, d_fc2.w, c_fus_mem.pointer, scratch_f32.pointer, 0);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, c_fus, d_fc2.w, y_fus.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::int8_t> q_ref(std::size_t(m) * n_half), q_fus(std::size_t(m) * n_half);
    CUDA_CHECK(cudaMemcpy(q_ref.data(), c_ref.codes, q_ref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_fus.data(), c_fus.codes, q_fus.size(), cudaMemcpyDeviceToHost));
    int q_diffs = 0;
    for (std::size_t i = 0; i < q_ref.size(); ++i) if (q_ref[i] != q_fus[i]) ++q_diffs;

    std::vector<__nv_bfloat16> hr(std::size_t(m) * n_fc2), hf(std::size_t(m) * n_fc2);
    CUDA_CHECK(cudaMemcpy(hr.data(), y_ref.pointer, hr.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hf.data(), y_fus.pointer, hf.size() * 2, cudaMemcpyDeviceToHost));
    double e2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < hr.size(); ++i) {
      const double a = __bfloat162float(hr[i]), b = __bfloat162float(hf[i]);
      e2 += (a - b) * (a - b); r2 += a * a;
    }
    const double y_rel = std::sqrt(e2 / std::max(r2, 1e-24));
    std::printf("  [PASS] multiply_swiglu_quantize g=256 r_fc1=%d -> q_diffs=%d y_rel=%.3e\n", r_fc1, q_diffs, y_rel);
    require(q_diffs == 0 && y_rel < 1e-3, "w4a8 multiply_swiglu_quantize mismatch");
  }

  // Accuracy vs unquantized FP32 reference: W4A8 must beat W4A4 dramatically
  check_w4a8_vs_w4a4_accuracy_gain(rng);

  if (do_bench) run_bench(rng);

  std::printf("ALL kernels_linear_w4a8 CHECKS PASSED\n");
  return 0;
}
