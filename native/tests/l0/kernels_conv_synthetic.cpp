#include "check.h"
#include "kernels/conv/conv.h"
#include "test_gpu_utils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;

namespace {

using conv::Format;

std::vector<__half> rand_f16(std::mt19937_64& rng, std::size_t n, double scale) {
  std::uniform_real_distribution<double> dist(-scale, scale);
  std::vector<__half> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2half_rn(static_cast<float>(dist(rng)));
  return out;
}

// Exact FP64 Conv3d oracle: x is [N, D, H, W, C], w is [K, C, T, R, S] (KCTRS layout as passed to prepare_weight).
std::vector<double> cpu_conv3d(const std::vector<__half>& x, conv::Shape xs, const std::vector<__half>& w,
                               const std::vector<__half>& bias, int K, int T, int R, int S, int st, int shw,
                               const std::vector<__half>* residual) {
  const int od = (xs.d - T) / st + 1;
  const int oh = (xs.h - R) / shw + 1;
  const int ow = (xs.w - S) / shw + 1;
  std::vector<double> out(std::size_t(xs.n) * od * oh * ow * K, 0.0);
  for (int ni = 0; ni < xs.n; ++ni)
    for (int d0 = 0; d0 < od; ++d0)
      for (int h0 = 0; h0 < oh; ++h0)
        for (int w0 = 0; w0 < ow; ++w0) {
          const std::size_t opix = ((std::size_t(ni) * od + d0) * oh + h0) * ow + w0;
          for (int k = 0; k < K; ++k) {
            double acc = static_cast<double>(__half2float(bias[k]));
            for (int dt = 0; dt < T; ++dt)
              for (int dr = 0; dr < R; ++dr)
                for (int ds = 0; ds < S; ++ds) {
                  const std::size_t ipix =
                      (((std::size_t(ni) * xs.d + d0 * st + dt) * xs.h + h0 * shw + dr) * xs.w + w0 * shw + ds) * xs.c;
                  for (int c = 0; c < xs.c; ++c) {
                    const std::size_t widx = ((((std::size_t(k) * xs.c + c) * T + dt) * R + dr) * S + ds);
                    acc += static_cast<double>(__half2float(x[ipix + c])) * static_cast<double>(__half2float(w[widx]));
                  }
                }
            if (residual) acc += static_cast<double>(__half2float((*residual)[opix * K + k]));
            out[opix * K + k] = acc;
          }
        }
  return out;
}

double rel_l2(const std::vector<__half>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double g = static_cast<double>(__half2float(got[i]));
    const double d = g - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

void run_case(const char* name, Format fmt, conv::Shape xs, int K, int T, int R, int S, int st, int shw,
              bool with_res, bool with_moments, double bar, std::mt19937_64& rng) {
  const int od = (xs.d - T) / st + 1;
  const int oh = (xs.h - R) / shw + 1;
  const int ow = (xs.w - S) / shw + 1;
  const std::size_t out_elems = std::size_t(xs.n) * od * oh * ow * K;

  const auto x_h = rand_f16(rng, std::size_t(xs.n) * xs.d * xs.h * xs.w * xs.c, 0.7);
  const auto w_h = rand_f16(rng, std::size_t(K) * xs.c * T * R * S, 0.15);
  const auto b_h = rand_f16(rng, K, 0.25);
  const auto res_h = with_res ? rand_f16(rng, out_elems, 0.5) : std::vector<__half>{};

  const DeviceBuf<__half> dx(x_h), dw(w_h), db(b_h);
  DeviceBuf<__half> dres(with_res ? res_h : std::vector<__half>{__float2half(0.f)});
  DeviceBuf<__half> dy(out_elems);

  DeviceBuf<std::byte> w_mem(conv::weight_bytes(fmt, K, T, R, S, xs.c));
  const conv::Weight wv = conv::weight_at(fmt, w_mem.ptr, K, T, R, S, xs.c);
  conv::prepare_weight(fmt, dw.ptr, db.ptr, K, xs.c, T, R, S, 0, wv, 0);

  DeviceBuf<std::byte> x_mem(conv::prepared_bytes(fmt, xs, {}, xs.c));
  const conv::Input in = conv::prepare(conv::Path::base, fmt, dx.ptr, xs, nullptr, nullptr, nullptr, 0, {}, xs.c,
                                       x_mem.ptr, 0);

  constexpr int groups = 4;
  DeviceBuf<float> moments(with_moments ? (conv::moments_bytes(xs.n * od, groups) / sizeof(float)) : 1);
  if (with_moments) CUDA_CHECK(cudaMemset(moments.ptr, 0, conv::moments_bytes(xs.n * od, groups)));

  conv::convolve(conv::Path::base, fmt, in, wv, st, shw, with_res ? dres.ptr : nullptr, dy.ptr, 0,
                 with_moments ? moments.ptr : nullptr, with_moments ? groups : 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got = dy.download();
  const auto ref = cpu_conv3d(x_h, xs, w_h, b_h, K, T, R, S, st, shw, with_res ? &res_h : nullptr);
  const double err = rel_l2(got, ref);
  std::printf("  %-34s rel_l2=%.4e (bar=%.2e)\n", name, err, bar);
  require(err <= bar, std::string(name) + " rel_l2=" + std::to_string(err) + " > " + std::to_string(bar));

  if (with_moments) {
    const conv::Shape os{xs.n, od, oh, ow, K};
    DeviceBuf<float> fused_stats(conv::stats_bytes(os, groups) / sizeof(float));
    DeviceBuf<float> ref_stats(conv::stats_bytes(os, groups) / sizeof(float));
    conv::finalize_moments(moments.ptr, xs.n * od, groups, oh * ow * (K / groups), 1e-6f, fused_stats.ptr, 0);
    conv::stats(conv::Path::base, dy.ptr, os, groups, 1e-6f, ref_stats.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto fs = fused_stats.download();
    const auto rs = ref_stats.download();
    const std::size_t n_stats = std::size_t(xs.n) * od * groups * 2;
    double max_d = 0.0;
    for (std::size_t i = 0; i < n_stats; ++i) max_d = std::max(max_d, std::abs(double(fs[i]) - double(rs[i])));
    std::printf("    out_moments vs conv::stats max_abs=%.4e\n", max_d);
    require(max_d < 5e-4, std::string(name) + " out_moments mismatch: " + std::to_string(max_d));
  }
}

}  // namespace

int main() {
  return test_gpu::run("kernels_conv_synthetic", [] {
    std::mt19937_64 rng(20261210);
    run_case("fp16_3x3x3_s1", Format::fp16, {1, 4, 9, 11, 32}, 48, 3, 3, 3, 1, 1, false, false, 1.5e-3, rng);
    run_case("fp16_3x3x3_s1_res_moments", Format::fp16, {1, 4, 8, 8, 32}, 64, 3, 3, 3, 1, 1, true, true, 1.5e-3, rng);
    run_case("fp16_3x3x3_s2_2", Format::fp16, {1, 5, 11, 11, 16}, 32, 3, 3, 3, 2, 2, false, false, 1.5e-3, rng);
    run_case("fp16_1x1x1", Format::fp16, {2, 3, 7, 9, 64}, 64, 1, 1, 1, 1, 1, true, false, 1.5e-3, rng);
    run_case("int8_3x3x3_s1", Format::int8, {1, 4, 9, 11, 32}, 48, 3, 3, 3, 1, 1, false, false, 2.5e-2, rng);
    run_case("int8_3x3x3_s1_res_moments", Format::int8, {1, 4, 8, 8, 32}, 64, 3, 3, 3, 1, 1, true, true, 2.5e-2, rng);
    run_case("int8_3x3x3_s2_2", Format::int8, {1, 5, 11, 11, 32}, 48, 3, 3, 3, 2, 2, false, false, 2.5e-2, rng);
    run_case("int8_rot_3x3x3_s1_res", Format::int8_rot, {1, 4, 8, 9, 32}, 64, 3, 3, 3, 1, 1, true, true, 2.5e-2, rng);
  });
}
