// L0: SVDQuant W4A4 (s4xs4 m16n8k64 + group-128 / group-64 scales + Walsh-Hadamard H_128 / H_64 + r=64 BF16 SVD)
// against an exact FP64 group-int32-dot oracle on synthetic and real calibrated S5-01 weights, plus fused
// quantize_norm, DualSwiGLU, Gate, quantize_residual_weight, break-tests (--break-lora / --break-nibble), and
// 4-shape DiT microbenchmark (--bench).
#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "int8_oracle.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using oracle::Random;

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

int unpack_s4(std::uint8_t byte, int odd, bool break_sign) {
  const int nib = odd ? ((byte >> 4) & 0xF) : (byte & 0xF);
  if (break_sign) return nib;  // intentional bug for break test
  return nib >= 8 ? (nib - 16) : nib;
}

std::vector<double> oracle_row_w4a4(const __nv_bfloat16* x_row, int n, int k, int rank, int grp,
                                    const std::uint8_t* q_w, const __half* w_scale_nk,
                                    const __nv_bfloat16* smooth_scale, const __nv_bfloat16* lora_down,
                                    const __nv_bfloat16* lora_up, const __nv_bfloat16* bias,
                                    bool break_nibble) {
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
    double pmax = 0.0, nmax = 0.0;
    for (int j = 0; j < grp; ++j) {
      pmax = std::max(pmax, blk[j]);
      nmax = std::max(nmax, -blk[j]);
    }
    const double s_raw = std::clamp(std::max(pmax / 7.0, nmax / 8.0), 1e-7, 65504.0);
    const __half s_h = __float2half_rn(float(s_raw));
    sx[g] = double(__half2float(s_h));
    for (int j = 0; j < grp; ++j) {
      const long q = std::lrint(blk[j] / sx[g]);
      qx[g * grp + j] = int(std::clamp(q, -8L, 7L));
    }
  }

  std::vector<double> t(rank, 0.0);
  for (int r = 0; r < rank; ++r) {
    double acc = 0.0;
    for (int c = 0; c < k; ++c) {
      const double xsb = double(__bfloat162float(__float2bfloat16_rn(float(xs[c]))));
      acc += xsb * double(__bfloat162float(lora_down[std::size_t(r) * k + c]));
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
        const int wv = unpack_s4(qw_row[col >> 1], col & 1, break_nibble);
        dot += qx[col] * wv;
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

struct HostWeightW4A4 {
  int n, k, rank, grp;
  std::vector<std::uint8_t> q_weight;
  std::vector<__half> w_scale_nk;
  std::vector<__nv_bfloat16> lora_up;
  std::vector<__nv_bfloat16> lora_down;
  std::vector<__nv_bfloat16> smooth_scale;
  std::vector<__nv_bfloat16> bias;
};

HostWeightW4A4 make_synthetic_weight(Random& rng, int n, int k, int rank, int grp, bool with_bias = false) {
  HostWeightW4A4 w;
  w.n = n; w.k = k; w.rank = rank; w.grp = grp;
  w.q_weight.resize(std::size_t(n) * (k / 2));
  for (auto& b : w.q_weight) {
    const int lo = int(std::floor(rng.uniform() * 16.0)) - 8;
    const int hi = int(std::floor(rng.uniform() * 16.0)) - 8;
    b = static_cast<std::uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
  }
  w.w_scale_nk.resize(std::size_t(n) * (k / grp));
  for (auto& s : w.w_scale_nk) s = __float2half_rn(float(0.005 + 0.03 * rng.uniform()));
  w.lora_up.resize(std::size_t(n) * rank);
  for (auto& v : w.lora_up) v = __float2bfloat16_rn(float(0.08 * gaussian(rng)));
  w.lora_down.resize(std::size_t(rank) * k);
  for (auto& v : w.lora_down) v = __float2bfloat16_rn(float(0.08 * gaussian(rng)));
  w.smooth_scale.resize(k);
  for (auto& v : w.smooth_scale) v = __float2bfloat16_rn(float(0.5 + 1.5 * rng.uniform()));
  if (with_bias) {
    w.bias.resize(n);
    for (auto& v : w.bias) v = __float2bfloat16_rn(float(0.2 * gaussian(rng)));
  }
  return w;
}

struct DeviceWeightW4A4 {
  Buffer<std::uint8_t> mem;
  Buffer<__nv_bfloat16> bias_dev;
  linear::Weight w;

  explicit DeviceWeightW4A4(const HostWeightW4A4& h)
      : mem(linear::int4::weight_bytes(h.n, h.k, h.rank, h.grp)),
        bias_dev(h.bias.empty() ? std::size_t(1) : h.bias.size()) {
    w = linear::int4::place_weight(mem.pointer, h.n, h.k, h.rank, h.grp);
    CUDA_CHECK(cudaMemcpy(w.codes, h.q_weight.data(), h.q_weight.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.lora_up), h.lora_up.data(), h.lora_up.size() * 2,
                          cudaMemcpyHostToDevice));
    Buffer<__half> ws_tmp(h.w_scale_nk);
    Buffer<__nv_bfloat16> ld_tmp(h.lora_down);
    Buffer<__nv_bfloat16> sm_tmp(h.smooth_scale);
    linear::int4::prepare_weight(ws_tmp.pointer, ld_tmp.pointer, sm_tmp.pointer, w, 0);
    if (!h.bias.empty()) {
      CUDA_CHECK(cudaMemcpy(bias_dev.pointer, h.bias.data(), h.bias.size() * 2, cudaMemcpyHostToDevice));
      w.bias = bias_dev.pointer;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

void test_synthetic_shapes(bool break_lora, bool break_nibble) {
  struct Case { const char* name; int m, n, k, r, g; bool bias; };
  const Case cases[] = {
      {"g64_tiny_odd_k",  1,   64,  64,  64,  64, false},
      {"g64_odd_k192",   17,  136, 192,  64,  64, true},
      {"g64_rank32",     64,  256, 256,  32,  64, false},
      {"g128_tiny",       1,  128, 128,  64, 128, false},
      {"g128_non_mult", 131,  256, 512,  64, 128, true},
      {"g128_dit_qkv",  145,  512, 5376, 64, 128, false},
      {"g128_rank32",    64,  256, 256,  32, 128, false},
  };
  Random rng{42};
  for (const auto& c : cases) {
    HostWeightW4A4 hw = make_synthetic_weight(rng, c.n, c.k, c.r, c.g, c.bias);
    DeviceWeightW4A4 dw(hw);
    linear::Weight w_run = dw.w;
    if (break_lora) w_run.lora_up = nullptr;

    std::vector<__nv_bfloat16> x_host(std::size_t(c.m) * c.k);
    for (auto& v : x_host) v = __float2bfloat16_rn(float(gaussian(rng)));
    Buffer<__nv_bfloat16> x_dev(x_host);
    Buffer<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, c.m, c.k, c.r, c.g));
    Buffer<__nv_bfloat16> y_dev(std::size_t(c.m) * c.n);

    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, c.m, c.k, coded_mem.pointer, 0, &w_run);
    linear::multiply(linear::Format::int4, linear::Path::base, coded, w_run, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_host(std::size_t(c.m) * c.n);
    CUDA_CHECK(cudaMemcpy(y_host.data(), y_dev.pointer, y_host.size() * 2, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    const int check_rows = std::min(c.m, 6);
    for (int ri = 0; ri < check_rows; ++ri) {
      const int r = (ri * (c.m - 1)) / std::max(1, check_rows - 1);
      auto ref = oracle_row_w4a4(x_host.data() + std::size_t(r) * c.k, c.n, c.k, c.r, c.g,
                                 hw.q_weight.data(), hw.w_scale_nk.data(), hw.smooth_scale.data(),
                                 hw.lora_down.data(), hw.lora_up.data(),
                                 c.bias ? hw.bias.data() : nullptr, break_nibble);
      max_rel = std::max(max_rel, rel_l2_row(y_host.data() + std::size_t(r) * c.n, ref));
    }
    std::printf("  [synthetic %-14s] m=%-4d n=%-4d k=%-4d r=%-2d g=%-3d rel_l2=%.3e\n",
                c.name, c.m, c.n, c.k, c.r, c.g, max_rel);
    require(max_rel < 6.0e-3, std::string("synthetic oracle mismatch on ") + c.name + ": rel_l2=" + std::to_string(max_rel));
  }
}

void test_fused_ops(bool break_swiglu_quant) {
  Random rng{1337};

  // 1. DualSwiGLU vs plain multiply + silu(gate) * up (both g=128 and g=64)
  for (int grp : {128, 64}) {
    const int m = 133, n_half = 160, n = n_half * 2, k = 512, r = 64;
    HostWeightW4A4 hw = make_synthetic_weight(rng, n, k, r, grp);
    DeviceWeightW4A4 dw(hw);
    std::vector<__nv_bfloat16> x_host(std::size_t(m) * k);
    for (auto& v : x_host) v = __float2bfloat16_rn(float(gaussian(rng)));
    Buffer<__nv_bfloat16> x_dev(x_host);
    Buffer<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, m, k, r, grp));
    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, k, coded_mem.pointer, 0, &dw.w);
    Buffer<__nv_bfloat16> y_full(std::size_t(m) * n);
    Buffer<__nv_bfloat16> y_fused(std::size_t(m) * n_half);
    linear::multiply(linear::Format::int4, linear::Path::base, coded, dw.w, y_full.pointer, 0);
    linear::multiply_swiglu(linear::Format::int4, linear::Path::base, coded, dw.w, y_fused.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hf(std::size_t(m) * n), hs(std::size_t(m) * n_half);
    CUDA_CHECK(cudaMemcpy(hf.data(), y_full.pointer, hf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs.data(), y_fused.pointer, hs.size() * 2, cudaMemcpyDeviceToHost));

    double err2 = 0.0, ref2 = 0.0;
    for (int row = 0; row < m; ++row) {
      for (int c = 0; c < n_half; ++c) {
        const float u = __bfloat162float(hf[std::size_t(row) * n + c]);
        const float g = __bfloat162float(hf[std::size_t(row) * n + n_half + c]);
        const float ref = (u / (1.f + std::exp(-u))) * g;
        const float got = __bfloat162float(hs[std::size_t(row) * n_half + c]);
        err2 += double(got - ref) * double(got - ref);
        ref2 += double(ref) * double(ref);
      }
    }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-24));
    std::printf("  [DualSwiGLU g=%-3d] rel_l2=%.3e\n", grp, rel);
    require(rel < 5.0e-3, "DualSwiGLU mismatch");
  }

  // 2. Gate residual epilogue vs plain multiply + norm::gate (g=128)
  {
    const int m = 160, n = 256, k = 512, r = 64, grp = 128;
    HostWeightW4A4 hw = make_synthetic_weight(rng, n, k, r, grp);
    DeviceWeightW4A4 dw(hw);
    std::vector<__nv_bfloat16> x_host(std::size_t(m) * k), h_init(std::size_t(m) * n);
    for (auto& v : x_host) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : h_init) v = __float2bfloat16_rn(float(gaussian(rng)));
    std::vector<float> gate_tbl(2 * n);
    for (auto& v : gate_tbl) v = float(0.5 * gaussian(rng));
    std::vector<norm::Range> ranges = {{0, 70, 0}, {70, m, 1}};

    Buffer<__nv_bfloat16> x_dev(x_host), h_ref(h_init), h_fused(h_init), y_tmp(std::size_t(m) * n);
    Buffer<float> g_dev(gate_tbl);
    Buffer<norm::Range> r_dev(ranges);
    Buffer<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, m, k, r, grp));
    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, k, coded_mem.pointer, 0, &dw.w);
    linear::multiply(linear::Format::int4, linear::Path::base, coded, dw.w, y_tmp.pointer, 0);
    norm::gate(h_ref.pointer, y_tmp.pointer, g_dev.pointer, n, r_dev.pointer, int(ranges.size()), n, 0);
    linear::Gate gate{h_fused.pointer, g_dev.pointer, n, r_dev.pointer, int(ranges.size()), 0};
    linear::multiply_gate(linear::Format::int4, linear::Path::base, coded, dw.w, gate, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> a(h_init.size()), b(h_init.size());
    CUDA_CHECK(cudaMemcpy(a.data(), h_ref.pointer, a.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), h_fused.pointer, b.size() * 2, cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(&a[i], &b[i], 2) != 0) ++diffs;
    std::printf("  [multiply_gate g=128] bit_diffs=%d / %zu\n", diffs, a.size());
    require(diffs == 0, "multiply_gate bit mismatch");
  }

  // 3. Fused quantize_norm (with residual!) vs separate norm::gate + norm::modulate + quantize (g=128 AND g=64!)
  for (int grp : {128, 64}) {
    const int m = 135, cols = 5376, r = 64;
    HostWeightW4A4 hw = make_synthetic_weight(rng, 256, cols, r, grp);
    DeviceWeightW4A4 dw(hw);
    std::vector<__nv_bfloat16> x_init(std::size_t(m) * cols), y_res(std::size_t(m) * cols), nw(cols);
    for (auto& v : x_init) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : y_res) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : nw) v = __float2bfloat16_rn(float(0.8 + 0.4 * rng.uniform()));
    std::vector<float> sh(cols), sc(cols), gt(cols);
    for (int i = 0; i < cols; ++i) {
      sh[i] = float(0.1 * gaussian(rng));
      sc[i] = float(0.1 * gaussian(rng));
      gt[i] = float(0.3 * gaussian(rng));
    }
    std::vector<norm::Range> ranges = {{0, m, 0}};

    Buffer<__nv_bfloat16> x1(x_init), x2(x_init), y_d(y_res), nw_d(nw), mod_out(std::size_t(m) * cols), sm_out(std::size_t(m) * cols);
    Buffer<float> sh_d(sh), sc_d(sc), gt_d(gt);
    Buffer<norm::Range> r_d(ranges);

    // Reference: separate norm::gate -> norm::modulate -> quantize(plain)
    norm::gate(x1.pointer, y_d.pointer, gt_d.pointer, cols, r_d.pointer, 1, cols, 0);
    norm::modulate(x1.pointer, nw_d.pointer, 1e-6f, sh_d.pointer, sc_d.pointer, cols, r_d.pointer, 1, cols, mod_out.pointer, 0);
    Buffer<std::uint8_t> mem1(linear::int4::coded_bytes(linear::Input::plain, m, cols, r, grp));
    Buffer<std::uint8_t> mem2(linear::int4::coded_bytes(linear::Input::plain, m, cols, r, grp));
    const linear::Coded c1 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                              mod_out.pointer, m, cols, mem1.pointer, 0, &dw.w);

    linear::Norm ncfg{nw_d.pointer, 1e-6f, sh_d.pointer, sc_d.pointer, cols, r_d.pointer, 1,
                      linear::Residual{y_d.pointer, gt_d.pointer}};
    const linear::Coded c2 = linear::quantize_norm(linear::Format::int4, linear::Path::base, ncfg, x2.pointer, 0, m,
                                                   cols, mem2.pointer, 0, &dw.w, sm_out.pointer);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint8_t> q1(std::size_t(m) * (cols / 2)), q2(std::size_t(m) * (cols / 2));
    CUDA_CHECK(cudaMemcpy(q1.data(), c1.codes, q1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q2.data(), c2.codes, q2.size(), cudaMemcpyDeviceToHost));
    int q_diffs = 0, q_big_diffs = 0;
    for (std::size_t i = 0; i < q1.size(); ++i) {
      if (q1[i] != q2[i]) {
        ++q_diffs;
        const int a0 = unpack_s4(q1[i], 0, false), b0 = unpack_s4(q2[i], 0, false);
        const int a1 = unpack_s4(q1[i], 1, false), b1 = unpack_s4(q2[i], 1, false);
        if (std::abs(a0 - b0) > 1 || std::abs(a1 - b1) > 1) ++q_big_diffs;
      }
    }

    std::vector<__nv_bfloat16> t1(std::size_t(m) * r), t2(std::size_t(m) * r);
    CUDA_CHECK(cudaMemcpy(t1.data(), c1.lora_t, t1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t2.data(), c2.lora_t, t2.size() * 2, cudaMemcpyDeviceToHost));
    double terr2 = 0.0, tref2 = 0.0;
    for (std::size_t i = 0; i < t1.size(); ++i) {
      const double a = __bfloat162float(t1[i]), b = __bfloat162float(t2[i]);
      terr2 += (a - b) * (a - b);
      tref2 += a * a;
    }
    const double t_rel = std::sqrt(terr2 / std::max(tref2, 1e-24));
    std::printf("  [quantize_norm g=%-3d] q_code_diffs=%d / %zu | lora_t_rel=%.3e\n", grp, q_diffs, q1.size(), t_rel);
    require(q_big_diffs == 0 && q_diffs < int(q1.size() / 10000), "quantize_norm code mismatch");
    require(t_rel < 2.0e-3, "quantize_norm lora_t mismatch");
  }

  // 4. quantize_residual_weight vs FP64 CPU reference (g=128 AND g=64)
  for (int grp : {128, 64}) {
    const int n = 32, k = 256;
    std::vector<float> res(std::size_t(n) * k);
    for (auto& v : res) v = float(gaussian(rng));
    Buffer<float> res_dev(res);
    Buffer<std::uint8_t> qw_dev(std::size_t(n) * (k / 2));
    Buffer<__half> ws_dev(std::size_t(n) * (k / grp));
    linear::int4::quantize_residual_weight(res_dev.pointer, n, k, 0.90f, qw_dev.pointer, ws_dev.pointer, 0, grp);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint8_t> qw_h(std::size_t(n) * (k / 2));
    std::vector<__half> ws_h(std::size_t(n) * (k / grp));
    CUDA_CHECK(cudaMemcpy(qw_h.data(), qw_dev.pointer, qw_h.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ws_h.data(), ws_dev.pointer, ws_h.size() * 2, cudaMemcpyDeviceToHost));

    int mismatches = 0;
    std::vector<double> blk(grp);
    for (int r = 0; r < n; ++r) {
      for (int g = 0; g < k / grp; ++g) {
        for (int j = 0; j < grp; ++j) blk[j] = double(res[std::size_t(r) * k + g * grp + j]);
        hadamard_f64(blk.data(), grp);
        double pm = 0.0, nm = 0.0;
        for (int j = 0; j < grp; ++j) { pm = std::max(pm, blk[j]); nm = std::max(nm, -blk[j]); }
        const __half sh = __float2half_rn(float(std::clamp(std::max(pm / 7.0, nm / 8.0) * 0.90, 1e-7, 65504.0)));
        const double s = double(__half2float(sh));
        for (int j = 0; j < grp; ++j) {
          const int q_ref = int(std::clamp(std::lrint(blk[j] / s), -8L, 7L));
          const int col = g * grp + j;
          const int q_got = unpack_s4(qw_h[std::size_t(r) * (k / 2) + (col >> 1)], col & 1, false);
          if (std::abs(q_ref - q_got) > 1) ++mismatches;
        }
      }
    }
    std::printf("  [quantize_residual_weight g=%-3d] mismatches=%d\n", grp, mismatches);
    require(mismatches == 0, "quantize_residual_weight mismatch");
  }

  // 5. Fused multiply_swiglu_quantize (fc1 DualSwiGLU -> fc2 INT4 codes + scales + lora_t) vs separate multiply_swiglu + quantize
  {
    const int m = 145, k_fc1 = 256, n_half = 256, n_fc1 = 2 * n_half, n_fc2 = 128, r = 64, grp = 128;
    HostWeightW4A4 h_fc1 = make_synthetic_weight(rng, n_fc1, k_fc1, r, grp);
    HostWeightW4A4 h_fc2 = make_synthetic_weight(rng, n_fc2, n_half, r, grp);
    DeviceWeightW4A4 d_fc1(h_fc1), d_fc2(h_fc2);
    std::vector<__nv_bfloat16> x_h(std::size_t(m) * k_fc1);
    for (auto& v : x_h) v = __float2bfloat16_rn(float(gaussian(rng) * 0.4));
    Buffer<__nv_bfloat16> x_dev(x_h);
    Buffer<std::uint8_t> c_fc1_mem(linear::int4::coded_bytes(linear::Input::plain, m, k_fc1, r, grp));
    const linear::Coded c_fc1 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, k_fc1, c_fc1_mem.pointer, 0, &d_fc1.w);

    Buffer<__nv_bfloat16> mid_dev(std::size_t(m) * n_half);
    Buffer<std::uint8_t> c_ref_mem(linear::int4::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<__nv_bfloat16> y_ref_dev(std::size_t(m) * n_fc2);
    linear::multiply_swiglu(linear::Format::int4, linear::Path::base, c_fc1, d_fc1.w, mid_dev.pointer, 0);
    const linear::Coded c_ref = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 mid_dev.pointer, m, n_half, c_ref_mem.pointer, 0, &d_fc2.w);
    linear::multiply(linear::Format::int4, linear::Path::base, c_ref, d_fc2.w, y_ref_dev.pointer, 0);

    Buffer<std::uint8_t> c_fus_mem(linear::int4::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<float> scratch_f32(std::size_t(m) * (n_half / grp) * r);
    Buffer<__nv_bfloat16> y_fus_dev(std::size_t(m) * n_fc2);
    const linear::Coded c_fus = linear::int4::multiply_swiglu_quantize(
        c_fc1, d_fc1.w, d_fc2.w, c_fus_mem.pointer, scratch_f32.pointer, 0);
    if (break_swiglu_quant) CUDA_CHECK(cudaMemset(const_cast<void*>(c_fus.codes), 0, 64));
    linear::multiply(linear::Format::int4, linear::Path::base, c_fus, d_fc2.w, y_fus_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint8_t> q_ref(std::size_t(m) * (n_half / 2)), q_fus(std::size_t(m) * (n_half / 2));
    CUDA_CHECK(cudaMemcpy(q_ref.data(), c_ref.codes, q_ref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_fus.data(), c_fus.codes, q_fus.size(), cudaMemcpyDeviceToHost));
    int q_diffs = 0;
    for (std::size_t i = 0; i < q_ref.size(); ++i) if (q_ref[i] != q_fus[i]) ++q_diffs;

    std::vector<std::uint16_t> s_ref(std::size_t(n_half / grp) * c_ref.scale_stride),
        s_fus(std::size_t(n_half / grp) * c_fus.scale_stride);
    CUDA_CHECK(cudaMemcpy(s_ref.data(), c_ref.group_scale, s_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_fus.data(), c_fus.group_scale, s_fus.size() * 2, cudaMemcpyDeviceToHost));
    int s_diffs = 0;
    for (std::size_t i = 0; i < s_ref.size(); ++i) if (s_ref[i] != s_fus[i]) ++s_diffs;

    std::vector<__nv_bfloat16> t_ref(std::size_t(m) * r), t_fus(std::size_t(m) * r);
    CUDA_CHECK(cudaMemcpy(t_ref.data(), c_ref.lora_t, t_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t_fus.data(), c_fus.lora_t, t_fus.size() * 2, cudaMemcpyDeviceToHost));
    double te2 = 0.0, tr2 = 0.0;
    for (std::size_t i = 0; i < t_ref.size(); ++i) {
      const double a = __bfloat162float(t_ref[i]), b = __bfloat162float(t_fus[i]);
      te2 += (a - b) * (a - b); tr2 += a * a;
    }
    const double t_rel = std::sqrt(te2 / std::max(tr2, 1e-24));

    std::vector<__nv_bfloat16> y_ref(std::size_t(m) * n_fc2), y_fus(std::size_t(m) * n_fc2);
    CUDA_CHECK(cudaMemcpy(y_ref.data(), y_ref_dev.pointer, y_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_fus.data(), y_fus_dev.pointer, y_fus.size() * 2, cudaMemcpyDeviceToHost));
    double ye2 = 0.0, yr2 = 0.0;
    for (std::size_t i = 0; i < y_ref.size(); ++i) {
      const double a = __bfloat162float(y_ref[i]), b = __bfloat162float(y_fus[i]);
      ye2 += (a - b) * (a - b); yr2 += a * a;
    }
    const double y_rel = std::sqrt(ye2 / std::max(yr2, 1e-24));
    std::printf("  [multiply_swiglu_quantize g=128] q_diffs=%d s_diffs=%d lora_t_rel=%.3e fc2_y_rel=%.3e\n",
                q_diffs, s_diffs, t_rel, y_rel);
    require(q_diffs == 0 && s_diffs == 0, "multiply_swiglu_quantize code/scale mismatch");
    require(t_rel < 2.0e-3 && y_rel < 1.0e-3, "multiply_swiglu_quantize lora_t/fc2 mismatch");
  }
  // 5b. Fused multiply_swiglu_quantize for g=256 / r=32 (both fc1_rank=32 and fc1_rank=0)
  for (int r_fc1 : {32, 0}) {
    const int m = 277, k_fc1 = 512, n_half = 512, n_fc1 = 2 * n_half, n_fc2 = 256, r = 32, grp = 256;
    HostWeightW4A4 h_fc1 = make_synthetic_weight(rng, n_fc1, k_fc1, r_fc1, grp);
    HostWeightW4A4 h_fc2 = make_synthetic_weight(rng, n_fc2, n_half, r, grp);
    DeviceWeightW4A4 d_fc1(h_fc1), d_fc2(h_fc2);
    std::vector<__nv_bfloat16> x_h(std::size_t(m) * k_fc1);
    for (auto& v : x_h) v = __float2bfloat16_rn(float(gaussian(rng) * 0.4));
    Buffer<__nv_bfloat16> x_dev(x_h);
    Buffer<std::uint8_t> c_fc1_mem(linear::int4::coded_bytes(linear::Input::plain, m, k_fc1, r_fc1, grp));
    const linear::Coded c_fc1 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, k_fc1, c_fc1_mem.pointer, 0, &d_fc1.w);

    Buffer<__nv_bfloat16> mid_dev(std::size_t(m) * n_half);
    Buffer<std::uint8_t> c_ref_mem(linear::int4::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<__nv_bfloat16> y_ref_dev(std::size_t(m) * n_fc2);
    linear::multiply_swiglu(linear::Format::int4, linear::Path::base, c_fc1, d_fc1.w, mid_dev.pointer, 0);
    const linear::Coded c_ref = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 mid_dev.pointer, m, n_half, c_ref_mem.pointer, 0, &d_fc2.w);
    linear::multiply(linear::Format::int4, linear::Path::base, c_ref, d_fc2.w, y_ref_dev.pointer, 0);

    Buffer<std::uint8_t> c_fus_mem(linear::int4::coded_bytes(linear::Input::plain, m, n_half, r, grp));
    Buffer<float> scratch_f32(std::size_t(m) * (n_half / grp) * r);
    Buffer<__nv_bfloat16> y_fus_dev(std::size_t(m) * n_fc2);
    const linear::Coded c_fus = linear::int4::multiply_swiglu_quantize(
        c_fc1, d_fc1.w, d_fc2.w, c_fus_mem.pointer, scratch_f32.pointer, 0);
    linear::multiply(linear::Format::int4, linear::Path::base, c_fus, d_fc2.w, y_fus_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> t_ref(std::size_t(m) * r), t_fus(std::size_t(m) * r);
    CUDA_CHECK(cudaMemcpy(t_ref.data(), c_ref.lora_t, t_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t_fus.data(), c_fus.lora_t, t_fus.size() * 2, cudaMemcpyDeviceToHost));
    double te2 = 0.0, tr2 = 0.0;
    for (std::size_t i = 0; i < t_ref.size(); ++i) {
      const double a = __bfloat162float(t_ref[i]), b = __bfloat162float(t_fus[i]);
      te2 += (a - b) * (a - b); tr2 += a * a;
    }
    const double t_rel = std::sqrt(te2 / std::max(tr2, 1e-24));

    std::vector<__nv_bfloat16> y_ref(std::size_t(m) * n_fc2), y_fus(std::size_t(m) * n_fc2);
    CUDA_CHECK(cudaMemcpy(y_ref.data(), y_ref_dev.pointer, y_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_fus.data(), y_fus_dev.pointer, y_fus.size() * 2, cudaMemcpyDeviceToHost));
    double ye2 = 0.0, yr2 = 0.0;
    for (std::size_t i = 0; i < y_ref.size(); ++i) {
      const double a = __bfloat162float(y_ref[i]), b = __bfloat162float(y_fus[i]);
      ye2 += (a - b) * (a - b); yr2 += a * a;
    }
    const double y_rel = std::sqrt(ye2 / std::max(yr2, 1e-24));
    std::printf("  [multiply_swiglu_quantize g=256 r_fc1=%d] lora_t_rel=%.3e fc2_y_rel=%.3e\n", r_fc1, t_rel, y_rel);
    require(t_rel < 3.0e-3 && y_rel < 3.0e-3, "multiply_swiglu_quantize g=256 mismatch");
  }
}

void test_real_checkpoint(const std::filesystem::path& ckpt_path, bool break_lora, bool break_nibble) {
  if (!std::filesystem::exists(ckpt_path)) {
    std::printf("  [real checkpoint] %s not found, skipping real-weight oracle\n", ckpt_path.c_str());
    return;
  }
  Safetensors st(ckpt_path);
  Random rng{2026};
  const char* layers[] = {"blocks.0.attn.qkv_proj", "blocks.33.attn.out_proj", "blocks.24.mlp.fc1", "blocks.49.mlp.fc2"};
  for (const char* lname : layers) {
    const std::string p(lname);
    const TensorView& qw_v = st.at(p + ".q_weight");
    const TensorView& ws_v = st.at(p + ".w_scale");
    const TensorView& lu_v = st.at(p + ".lora_up");
    const TensorView& ld_v = st.at(p + ".lora_down");
    const TensorView& sm_v = st.at(p + ".smooth_scale");

    HostWeightW4A4 hw;
    hw.n = int(qw_v.shape[0]);
    hw.k = int(qw_v.shape[1]) * 2;
    hw.rank = int(lu_v.shape[1]);
    hw.grp = hw.k / int(ws_v.shape[1]);
    hw.q_weight.resize(qw_v.bytes);
    std::memcpy(hw.q_weight.data(), qw_v.data, qw_v.bytes);
    hw.w_scale_nk.resize(ws_v.bytes / 2);
    std::memcpy(hw.w_scale_nk.data(), ws_v.data, ws_v.bytes);
    hw.lora_up.resize(lu_v.bytes / 2);
    std::memcpy(hw.lora_up.data(), lu_v.data, lu_v.bytes);
    hw.lora_down.resize(ld_v.bytes / 2);
    std::memcpy(hw.lora_down.data(), ld_v.data, ld_v.bytes);
    hw.smooth_scale.resize(sm_v.bytes / 2);
    std::memcpy(hw.smooth_scale.data(), sm_v.data, sm_v.bytes);

    const int m = 32;
    const bool is_fc2 = std::string(lname).find("fc2") != std::string::npos;
    std::vector<__nv_bfloat16> x_host(std::size_t(m) * hw.k);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < hw.k; ++c) {
        const double sm = double(__bfloat162float(hw.smooth_scale[c]));
        const double v = gaussian(rng) * sm * (is_fc2 && c % 257 == 3 ? 50.0 : 1.0);
        x_host[std::size_t(r) * hw.k + c] = __float2bfloat16_rn(float(v));
      }
    }

    DeviceWeightW4A4 dw(hw);
    linear::Weight w_run = dw.w;
    if (break_lora) w_run.lora_up = nullptr;

    Buffer<__nv_bfloat16> x_dev(x_host);
    Buffer<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, m, hw.k, hw.rank, hw.grp));
    Buffer<__nv_bfloat16> y_dev(std::size_t(m) * hw.n);
    const linear::Coded coded = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, hw.k, coded_mem.pointer, 0, &w_run);
    linear::multiply(linear::Format::int4, linear::Path::base, coded, w_run, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_host(std::size_t(m) * hw.n);
    CUDA_CHECK(cudaMemcpy(y_host.data(), y_dev.pointer, y_host.size() * 2, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (int r : {0, 15, 31}) {
      auto ref = oracle_row_w4a4(x_host.data() + std::size_t(r) * hw.k, hw.n, hw.k, hw.rank, hw.grp,
                                 hw.q_weight.data(), hw.w_scale_nk.data(), hw.smooth_scale.data(),
                                 hw.lora_down.data(), hw.lora_up.data(), nullptr, break_nibble);
      max_rel = std::max(max_rel, rel_l2_row(y_host.data() + std::size_t(r) * hw.n, ref));
    }
    std::printf("  [real %-24s] [%5d x %5d] g=%-3d rel_l2=%.3e\n", lname, hw.n, hw.k, hw.grp, max_rel);
    require(max_rel < 3.5e-3, std::string("real oracle mismatch on ") + lname + ": rel_l2=" + std::to_string(max_rel));
  }
}

void run_bench(int grp) {
  struct BenchShape { const char* name; int m, n, k; bool swiglu; };
  const BenchShape shapes[] = {
      {"qkv_proj", 30310, 21504, 5376, false},
      {"out_proj", 30310, 5376, 7168, false},
      {"mlp_fc1",  30310, 28672, 5376, true},
      {"mlp_fc2",  30310, 5376, 14336, false},
  };
  constexpr int rank = 64;
  constexpr int warmup = 3;
  constexpr int iters = 15;

  cudaEvent_t ev0, ev1, ev2;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventCreate(&ev2));

  double total_block_ms = 0.0;
  double total_block_flops = 0.0;
  std::printf("\n=== W4A4 SVDQuant (r=64, g=%d, H_%d) DiT 4-Shape Benchmark (M=30310) ===\n", grp, grp);
  std::printf("%-10s %14s %9s %9s %9s %10s %10s\n", "layer", "shape", "quant_ms", "gemm_ms", "total_ms", "gemm_TOPS", "eff_TOPS");

  Random rng{77};
  for (const auto& s : shapes) {
    HostWeightW4A4 hw = make_synthetic_weight(rng, s.n, s.k, rank, grp);
    DeviceWeightW4A4 dw(hw);
    Buffer<__nv_bfloat16> x_dev(std::size_t(s.m) * s.k);
    CUDA_CHECK(cudaMemset(x_dev.pointer, 0x3c, std::size_t(s.m) * s.k * 2));
    Buffer<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, s.m, s.k, rank, grp));
    const int n_out = s.swiglu ? (s.n / 2) : s.n;
    Buffer<__nv_bfloat16> y_dev(std::size_t(s.m) * n_out);

    for (int i = 0; i < warmup; ++i) {
      const linear::Coded c = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                               x_dev.pointer, s.m, s.k, coded_mem.pointer, 0, &dw.w);
      if (s.swiglu) linear::multiply_swiglu(linear::Format::int4, linear::Path::base, c, dw.w, y_dev.pointer, 0);
      else linear::multiply(linear::Format::int4, linear::Path::base, c, dw.w, y_dev.pointer, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    double sum_q = 0.0, sum_g = 0.0;
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(ev0, 0));
      const linear::Coded c = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain,
                                               x_dev.pointer, s.m, s.k, coded_mem.pointer, 0, &dw.w);
      CUDA_CHECK(cudaEventRecord(ev1, 0));
      if (s.swiglu) linear::multiply_swiglu(linear::Format::int4, linear::Path::base, c, dw.w, y_dev.pointer, 0);
      else linear::multiply(linear::Format::int4, linear::Path::base, c, dw.w, y_dev.pointer, 0);
      CUDA_CHECK(cudaEventRecord(ev2, 0));
      CUDA_CHECK(cudaEventSynchronize(ev2));
      float dq = 0.f, dg = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&dq, ev0, ev1));
      CUDA_CHECK(cudaEventElapsedTime(&dg, ev1, ev2));
      sum_q += dq; sum_g += dg;
    }
    const double q_ms = sum_q / iters, g_ms = sum_g / iters, tot_ms = q_ms + g_ms;
    const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    const double g_tops = flops / (g_ms * 1e9);
    const double e_tops = flops / (tot_ms * 1e9);
    total_block_ms += tot_ms;
    total_block_flops += flops;
    char sh[32];
    std::snprintf(sh, sizeof(sh), "%d->%d", s.k, s.n);
    std::printf("%-10s %14s %9.3f %9.3f %9.3f %10.1f %10.1f\n", s.name, sh, q_ms, g_ms, tot_ms, g_tops, e_tops);
  }
  const double total_300_s = (total_block_ms * 300.0) / 1000.0;
  const double eff_tops_all = total_block_flops / (total_block_ms * 1e9);
  std::printf("TOTAL 1 block = %.3f ms | 300 block calls (6 steps x 50 blks) = %.3f s | eff TOPS-eq = %.1f\n",
              total_block_ms, total_300_s, eff_tops_all);
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaEventDestroy(ev2));
}

void run_block_pipeline_bench(int M, const char* tag) {
  constexpr int rank = 64, grp = 128, hidden = 5376, attn_k = 7168, ffn = 14336, chunk = 6144;
  constexpr int warmup = 2, iters = 8;
  Random rng{88};
  DeviceWeightW4A4 w_qkv(make_synthetic_weight(rng, 21504, hidden, rank, grp));
  DeviceWeightW4A4 w_out(make_synthetic_weight(rng, hidden, attn_k, rank, grp));
  DeviceWeightW4A4 w_fc1(make_synthetic_weight(rng, 2 * ffn, hidden, rank, grp));
  DeviceWeightW4A4 w_fc2(make_synthetic_weight(rng, hidden, ffn, rank, grp));

  Buffer<__nv_bfloat16> h_dev(std::size_t(M) * hidden);
  Buffer<__nv_bfloat16> qkv_dev(std::size_t(M) * 21504);
  Buffer<__nv_bfloat16> attn_dev(std::size_t(M) * attn_k);
  Buffer<__nv_bfloat16> y_dev(std::size_t(M) * hidden);
  Buffer<__nv_bfloat16> fc1_buf(std::size_t(chunk) * ffn);
  Buffer<__nv_bfloat16> norm_w(hidden);
  Buffer<float> mod_tbl(6 * hidden);
  norm::Range h_range{0, M, 0};
  Buffer<norm::Range> ranges_dev(std::vector<norm::Range>{h_range});
  CUDA_CHECK(cudaMemset(h_dev.pointer, 0x3c, std::size_t(M) * hidden * 2));
  CUDA_CHECK(cudaMemset(attn_dev.pointer, 0x3c, std::size_t(M) * attn_k * 2));
  CUDA_CHECK(cudaMemset(norm_w.pointer, 0x3f, hidden * 2));
  CUDA_CHECK(cudaMemset(mod_tbl.pointer, 0, 6 * hidden * 4));

  Buffer<std::uint8_t> c_qkv(linear::int4::coded_bytes(linear::Input::plain, M, hidden, rank, grp));
  Buffer<std::uint8_t> c_out(linear::int4::coded_bytes(linear::Input::plain, M, attn_k, rank, grp));
  Buffer<std::uint8_t> c_fc1(linear::int4::coded_bytes(linear::Input::plain, chunk, hidden, rank, grp));
  Buffer<std::uint8_t> c_fc2(linear::int4::coded_bytes(linear::Input::plain, chunk, ffn, rank, grp));

  const linear::Norm norm1{norm_w.pointer, 1e-6f, mod_tbl.pointer, mod_tbl.pointer + hidden, 6 * hidden, ranges_dev.pointer, 1, std::nullopt};
  const linear::Norm norm2{norm_w.pointer, 1e-6f, mod_tbl.pointer + 3 * hidden, mod_tbl.pointer + 4 * hidden, 6 * hidden, ranges_dev.pointer, 1, std::nullopt};
  const linear::Gate gate1{h_dev.pointer, mod_tbl.pointer + 2 * hidden, 6 * hidden, ranges_dev.pointer, 1, 0};
  const linear::Gate gate2{h_dev.pointer, mod_tbl.pointer + 5 * hidden, 6 * hidden, ranges_dev.pointer, 1, 0};

  auto run_fused = [&]() {
    const linear::Coded cq = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm1, h_dev.pointer, 0, M, hidden, c_qkv.pointer, 0, &w_qkv.w, y_dev.pointer);
    linear::multiply(linear::Format::int4, linear::Path::base, cq, w_qkv.w, qkv_dev.pointer, 0);
    const linear::Coded co = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, attn_dev.pointer, M, attn_k, c_out.pointer, 0, &w_out.w);
    linear::multiply_gate(linear::Format::int4, linear::Path::base, co, w_out.w, gate1, 0);
    for (int begin = 0; begin < M; begin += chunk) {
      const int n = std::min(chunk, M - begin);
      const linear::Coded cf1 = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm2, h_dev.pointer, begin, n, hidden, c_fc1.pointer, 0, &w_fc1.w, y_dev.pointer);
      const linear::Coded cf2 = linear::int4::multiply_swiglu_quantize(cf1, w_fc1.w, w_fc2.w, c_fc2.pointer, fc1_buf.pointer, 0);
      linear::Gate g2 = gate2; g2.begin = begin;
      linear::multiply_gate(linear::Format::int4, linear::Path::base, cf2, w_fc2.w, g2, 0);
    }
  };

  auto run_unfused = [&]() {
    const linear::Coded cq = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm1, h_dev.pointer, 0, M, hidden, c_qkv.pointer, 0, &w_qkv.w, y_dev.pointer);
    linear::multiply(linear::Format::int4, linear::Path::base, cq, w_qkv.w, qkv_dev.pointer, 0);
    const linear::Coded co = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, attn_dev.pointer, M, attn_k, c_out.pointer, 0, &w_out.w);
    linear::multiply(linear::Format::int4, linear::Path::base, co, w_out.w, y_dev.pointer, 0);
    norm::gate(h_dev.pointer, y_dev.pointer, mod_tbl.pointer + 2 * hidden, 6 * hidden, ranges_dev.pointer, 1, hidden, 0);
    for (int begin = 0; begin < M; begin += chunk) {
      const int n = std::min(chunk, M - begin);
      const linear::Coded cf1 = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm2, h_dev.pointer, begin, n, hidden, c_fc1.pointer, 0, &w_fc1.w, y_dev.pointer);
      linear::multiply_swiglu(linear::Format::int4, linear::Path::base, cf1, w_fc1.w, fc1_buf.pointer, 0);
      const linear::Coded cf2 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, fc1_buf.pointer, n, ffn, c_fc2.pointer, 0, &w_fc2.w);
      linear::multiply(linear::Format::int4, linear::Path::base, cf2, w_fc2.w, y_dev.pointer + std::size_t(begin) * hidden, 0);
    }
    norm::gate(h_dev.pointer, y_dev.pointer, mod_tbl.pointer + 5 * hidden, 6 * hidden, ranges_dev.pointer, 1, hidden, 0);
  };

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  const double block_flops = 2.0 * double(M) * (21504.0 * hidden + double(hidden) * attn_k + 2.0 * ffn * hidden + double(hidden) * ffn);

  auto measure = [&](auto fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return double(ms) / iters;
  };

  const double ms_unfused = measure(run_unfused);
  const double ms_fused = measure(run_fused);
  std::printf("\n=== DiT Full Block Linear Pipeline (%s, M=%d, chunk=%d) ===\n", tag, M, chunk);
  std::printf("  Unfused (sep SwiGLU+Q+Gate): %7.3f ms/blk | 300 blks = %6.3f s | eff = %6.1f TOPS-eq\n",
              ms_unfused, ms_unfused * 0.3, block_flops / (ms_unfused * 1e9));
  std::printf("  Fused   (SwiGLUQuant+Gate ): %7.3f ms/blk | 300 blks = %6.3f s | eff = %6.1f TOPS-eq (delta = %+.3f ms/blk, %+.3f s/300blks)\n",
              ms_fused, ms_fused * 0.3, block_flops / (ms_fused * 1e9), ms_fused - ms_unfused, (ms_fused - ms_unfused) * 0.3);
  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("kernels_linear_int4", [&] {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw check::Skip{"no CUDA device"};
    bool do_bench = false, break_lora = false, break_nibble = false, break_sq = false;
    const char* ckpt_env = std::getenv("H3_W4A4_CKPT");
    std::filesystem::path ckpt_path = ckpt_env ? std::filesystem::path(ckpt_env) : std::filesystem::path{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--bench") do_bench = true;
      else if (arg == "--break-lora") break_lora = true;
      else if (arg == "--break-nibble") break_nibble = true;
      else if (arg == "--break-swiglu-quant") break_sq = true;
      else if (arg == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    }

    std::printf("=== test_kernels_linear_int4%s%s ===\n",
                break_lora ? " [BREAK-LORA]" : "", break_nibble ? " [BREAK-NIBBLE]" : "");
    test_synthetic_shapes(break_lora, break_nibble);
    if (!break_lora && !break_nibble) test_fused_ops(break_sq);
    if (!ckpt_path.empty()) test_real_checkpoint(ckpt_path, break_lora, break_nibble);
    if (do_bench) {
      run_bench(128);
      run_block_pipeline_bench(30310, "3s 0.92MP");
      run_block_pipeline_bench(92641, "10.1s 0.92MP");
    }
  });
}
