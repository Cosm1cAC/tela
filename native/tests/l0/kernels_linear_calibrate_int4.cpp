#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace h3;
using namespace h3::linear;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct CalibHostOut {
  std::vector<std::uint8_t> qw;
  std::vector<__half> ws;
  std::vector<__nv_bfloat16> lu, ld, sm;
  std::vector<double> iter_errs;
  double best_err = 0.0;
};

CalibHostOut run_calibrator(const std::vector<float>& w_host, const std::vector<__nv_bfloat16>& x_rms_host, int n,
                            int k, const h3::linear::int4::CalibrateOptions& opts, int layer_idx, cudaStream_t stream) {
  const int rank = opts.rank, grp = opts.group_size;
  const DeviceBuf<float> d_w(w_host);
  const DeviceBuf<__nv_bfloat16> d_x(x_rms_host);
  DeviceBuf<std::byte> d_out(h3::linear::int4::weight_bytes(n, k, rank, grp));
  h3::linear::int4::Calibrator cal(n, k, rank, opts);
  const auto raw = cal.calibrate_layer(d_w.ptr, d_x.ptr, n, k, layer_idx, h3::linear::int4::place_weight(d_out.ptr, n, k, rank, grp), stream);
  return {test_gpu::download_vec<std::uint8_t>(raw.q_weight, sz(n, k / 2), stream),
          test_gpu::download_vec<__half>(raw.w_scale_nk, sz(n, k / grp), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.lora_up, sz(n, rank), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.lora_down_raw, sz(rank, k), stream),
          test_gpu::download_vec<__nv_bfloat16>(raw.smooth_scale, sz(k), stream),
          cal.last_iter_errors(),
          cal.last_best_error()};
}

std::vector<float> reconstruct_smoothed(const CalibHostOut& out, int n, int k, int rank, int grp) {
  const int groups = k / grp;
  std::vector<float> w_hat(sz(n, k), 0.f);
  std::vector<double> blk(sz(grp));
  for (int row = 0; row < n; ++row) {
    const std::uint8_t* qw_row = out.qw.data() + sz(row, k / 2);
    float* dst = w_hat.data() + sz(row, k);
    for (int g = 0; g < groups; ++g) {
      const double sf = test_gpu::scalar_f64(out.ws[sz(row, groups) + sz(g)]);
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        blk[sz(j)] = static_cast<double>(test_gpu::unpack_s4(qw_row[col >> 1], col & 1)) * sf;
      }
      test_gpu::hadamard_f64(blk.data(), grp);
      for (int j = 0; j < grp; ++j) dst[g * grp + j] = static_cast<float>(blk[sz(j)]);
    }
    for (int r = 0; r < rank; ++r) {
      const float u = __bfloat162float(out.lu[sz(row, rank) + sz(r)]);
      const __nv_bfloat16* ld_r = out.ld.data() + sz(r, k);
      for (int c = 0; c < k; ++c) dst[c] += u * __bfloat162float(ld_r[c]);
    }
  }
  return w_hat;
}

double diag_hessian_rel_err(const std::vector<float>& w_orig, const std::vector<__nv_bfloat16>& x_rms,
                            const CalibHostOut& out, int n, int k, int rank, int grp, double damping) {
  const auto w_hat = reconstruct_smoothed(out, n, k, rank, grp);
  std::vector<double> h(sz(k));
  double sum_h = 0.0;
  for (int c = 0; c < k; ++c) {
    const double d = std::max(test_gpu::scalar_f64(x_rms[sz(c)]), 1e-5) / std::max(test_gpu::scalar_f64(out.sm[sz(c)]), 1e-5);
    h[sz(c)] = d * d;
    sum_h += h[sz(c)];
  }
  const double mean_h = std::max(sum_h / static_cast<double>(k), 1e-30);
  double num = 0.0, den = 0.0;
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) {
      const std::size_t idx = sz(r, k) + sz(c);
      const double ws = static_cast<double>(w_orig[idx]) * test_gpu::scalar_f64(out.sm[sz(c)]);
      const double diff = ws - static_cast<double>(w_hat[idx]), hd = h[sz(c)] + damping * mean_h;
      num += diff * diff * hd;
      den += ws * ws * hd;
    }
  return std::sqrt(num / std::max(den, 1e-30));
}

void check_finite_and_bounded(const CalibHostOut& out, float max_ld_abs) {
  for (auto v : out.ws) require(std::isfinite(__half2float(v)), "non-finite w_scale");
  for (auto v : out.lu) require(std::isfinite(__bfloat162float(v)), "non-finite lora_up");
  float ld_max = 0.f;
  for (auto v : out.ld) {
    const float f = __bfloat162float(v);
    require(std::isfinite(f), "non-finite lora_down");
    ld_max = std::max(ld_max, std::fabs(f));
  }
  for (auto v : out.sm) require(std::isfinite(__bfloat162float(v)), "non-finite smooth_scale");
  require(ld_max <= max_ld_abs, "lora_down blew up: max |lora_down|=" + std::to_string(ld_max) + " > " + std::to_string(max_ld_abs));
}

void test_blowup_regression(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 512;
  Rng rng(101);
  const auto w = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.04);
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c)
    x_rms[sz(c)] = __float2bfloat16_rn(c < 24 ? 54.75f : (c < 64 ? 1.5f : (c < 192 ? 0.08f : 0.003876f)));

  h3::linear::int4::CalibrateOptions base_opts{}, def_opts{};
  base_opts.gamma = 0.f;
  base_opts.iters = 0;
  base_opts.clip_w = 0.90f;
  base_opts.diag_gptq = false;
  const auto out_base = run_calibrator(w, x_rms, k_n, k_k, base_opts, 0, stream);
  const auto out_def = run_calibrator(w, x_rms, k_n, k_k, def_opts, 0, stream);
  check_finite_and_bounded(out_def, 50.f);

  const double err_base = diag_hessian_rel_err(w, x_rms, out_base, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double err_def = diag_hessian_rel_err(w, x_rms, out_def, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double cut_pct = (1.0 - err_def / err_base) * 100.0;
  std::printf("  blowup_14126x: base=%.5f def=%.5f cut=%.1f%%\n", err_base, err_def, cut_pct);
  require(cut_pct >= 25.0, "damped HSVD+DiagGPTQ must cut >=25% error on 14,126x spread");
}

void test_rank_deficient_quasar(cudaStream_t stream) {
  constexpr int k_n = 256, k_k = 512;
  Rng rng(202);
  const auto a = test_gpu::rand_f32_g4(rng, sz(k_n, 12), 0.1), b = test_gpu::rand_f32_g4(rng, sz(12, k_k), 0.1);
  std::vector<float> w(sz(k_n, k_k), 0.f);
  for (int r = 0; r < k_n; ++r)
    for (int j = 0; j < 12; ++j)
      for (int c = 0; c < k_k - 64; ++c) w[sz(r, k_k) + sz(c)] += a[sz(r, 12) + sz(j)] * b[sz(j, k_k) + sz(c)];

  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c) x_rms[sz(c)] = __float2bfloat16_rn(c < k_k - 64 ? 1.0f : 0.0f);

  const auto out = run_calibrator(w, x_rms, k_n, k_k, h3::linear::int4::CalibrateOptions{}, 1, stream);
  check_finite_and_bounded(out, 50.f);
  std::printf("  rank_deficient_quasar: ok (best_err=%.6g)\n", out.best_err);
}

void test_monotonic_and_l2_ablation(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 1024;
  Rng rng(303);
  std::vector<float> w(sz(k_n, k_k));
  for (float& v : w) {
    const double g = test_gpu::gaussian4(rng);
    v = static_cast<float>(0.025 * g * (1.0 + 0.35 * g * g));
  }
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c)
    x_rms[sz(c)] = __float2bfloat16_rn((c % 256 < 16) ? 20.0f : ((c % 256 < 64) ? 2.5f : 0.2f));

  h3::linear::int4::CalibrateOptions l1_opts{}, l1_clip_opts{}, full_opts{}, no_iter_opts{};
  l1_opts.clip_w = 0.90f;
  l1_opts.diag_gptq = false;
  l1_clip_opts.clip_w = 0.0f;
  l1_clip_opts.diag_gptq = false;
  no_iter_opts.iters = 0;

  const auto out_no_iter = run_calibrator(w, x_rms, k_n, k_k, no_iter_opts, 2, stream);
  const auto out_l1 = run_calibrator(w, x_rms, k_n, k_k, l1_opts, 2, stream);
  const auto out_clip = run_calibrator(w, x_rms, k_n, k_k, l1_clip_opts, 2, stream);
  const auto out_full = run_calibrator(w, x_rms, k_n, k_k, full_opts, 2, stream);

  require(out_full.iter_errs.size() == 3, "iters=3 must record 3 iteration errors");
  const double min_iter = *std::min_element(out_full.iter_errs.begin(), out_full.iter_errs.end());
  require(std::fabs(out_full.best_err - min_iter) <= 1e-9 * std::max(min_iter, 1.0), "best_err must match min across iterations");
  require(out_full.iter_errs[2] <= out_full.iter_errs[0] * 1.001, "T=3 alternating loop must improve over T=1");

  const double e_no_iter = diag_hessian_rel_err(w, x_rms, out_no_iter, k_n, k_k, 32, 256, 0.01);
  const double e_l1 = diag_hessian_rel_err(w, x_rms, out_l1, k_n, k_k, 32, 256, 0.01);
  const double e_clip = diag_hessian_rel_err(w, x_rms, out_clip, k_n, k_k, 32, 256, 0.01);
  const double e_full = diag_hessian_rel_err(w, x_rms, out_full, k_n, k_k, 32, 256, 0.01);
  std::printf("  synth_ablation: iters0=%.5f L1=%.5f L1+clip=%.5f L1+clip+DiagGPTQ=%.5f (iters=[%.4g, %.4g, %.4g])\n",
              e_no_iter, e_l1, e_clip, e_full, out_full.iter_errs[0], out_full.iter_errs[1], out_full.iter_errs[2]);
  require(e_full < e_no_iter, "T=3 must beat iters=0");
  require(e_clip <= e_l1 + 1e-5, "10-pt weighted clip search must not regress over fixed 0.90");
  require(e_full < e_clip, "Diag-Hadamard-Block256 GPTQ must strictly beat weighted RTN on non-uniform channels");
}

void test_h3_width_and_guards(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 5376;
  Rng rng(404);
  const auto w = test_gpu::rand_f32_g4(rng, sz(k_n, k_k), 0.03);
  std::vector<__nv_bfloat16> x_rms(sz(k_k));
  for (int c = 0; c < k_k; ++c) x_rms[sz(c)] = __float2bfloat16_rn((c % 256 < 8) ? 18.0f : 0.4f);

  const h3::linear::int4::CalibrateOptions def_opts{};
  const auto out = run_calibrator(w, x_rms, k_n, k_k, def_opts, 3, stream);
  check_finite_and_bounded(out, 50.f);
  require(out.iter_errs.size() == 3 && out.iter_errs[2] <= out.iter_errs[0] * 1.001, "H3-width K=5376 calibration must converge cleanly");

  const DeviceBuf<float> d_w(std::vector<float>(sz(256, 512), 0.01f));
  const DeviceBuf<__nv_bfloat16> d_x(std::vector<__nv_bfloat16>(512u, __float2bfloat16_rn(1.0f)));
  DeviceBuf<std::byte> d_out(h3::linear::int4::weight_bytes(256, 512, 32, 256));
  h3::linear::int4::Calibrator cal(256, 512, 32, def_opts);
  const Weight ok_w = h3::linear::int4::place_weight(d_out.ptr, 256, 512, 32, 256);
  Weight bad_rank = ok_w;
  bad_rank.rank = 64;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 512, 0, bad_rank, stream); }).empty(),
          "rank > calibrator max rank must throw");
  Weight bad_grp = ok_w;
  bad_grp.group_size = 96;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 512, 0, bad_grp, stream); }).empty(),
          "unsupported group_size=96 must throw");
  require(!check::error_of([&] { cal.calibrate_layer(d_w.ptr, d_x.ptr, 256, 384, 0, ok_w, stream); }).empty(),
          "k not divisible by group_size must throw");
  std::printf("  h3_width_5376_and_guards: ok\n");
}

std::vector<float> load_int8_or_bf16_layer(const Safetensors& ckpt, const std::string& pfx, int& n, int& k,
                                           cudaStream_t stream) {
  std::string base = "model.diffusion_model." + pfx;
  if (!ckpt.has(base + ".weight")) base = pfx;
  const std::string key = base + ".weight";
  const TensorView& v = ckpt.at(key);
  n = static_cast<int>(v.shape[0]);
  k = static_cast<int>(v.shape[1]);
  const std::size_t count = sz(n, k);
  std::vector<float> out(count);
  if (v.dtype == Dtype::i8) {
    const TensorView& sv = ckpt.at(key + "_scale");
    bool convrot = false;
    if (ckpt.has(base + ".comfy_quant")) {
      const TensorView& cq = ckpt.at(base + ".comfy_quant");
      const std::string cq_str(reinterpret_cast<const char*>(cq.data), cq.bytes);
      convrot = cq_str.find("convrot") != std::string::npos && cq_str.find("true") != std::string::npos;
    }
    if (convrot) {
      DeviceBuf<std::int8_t> d_codes(count);
      DeviceBuf<float> d_scale(sv.bytes / sizeof(float)), d_out(count);
      d_codes.upload(reinterpret_cast<const std::int8_t*>(v.data), count, stream);
      d_scale.upload(reinterpret_cast<const float*>(sv.data), sv.bytes / sizeof(float), stream);
      linear::int8::dequantize_weight({.codes = d_codes.ptr, .scale = d_scale.ptr, .rows = n, .cols = k}, d_out.ptr, stream);
      return d_out.download(stream);
    }
    std::vector<float> sc(sv.bytes / sizeof(float));
    std::memcpy(sc.data(), sv.data, sv.bytes);
    const auto* q = reinterpret_cast<const std::int8_t*>(v.data);
    for (int r = 0; r < n; ++r) {
      const float s = sc.size() == 1u ? sc[0] : sc[sz(r)];
      for (int c = 0; c < k; ++c) out[sz(r, k) + sz(c)] = static_cast<float>(q[sz(r, k) + sz(c)]) * s;
    }
  } else {
    read_into(ckpt, key, out.data(), count);
  }
  return out;
}

std::vector<float> load_hessian_matrix(const std::filesystem::path& hess_dir, const nlohmann::json& entry, int& dim) {
  dim = entry.at("dim").get<int>();
  const std::size_t tri_len = sz(dim) * sz(dim + 1) / 2u;
  std::ifstream f(hess_dir / entry.at("file").get<std::string>(), std::ios::binary);
  require(bool(f), "cannot open hessian bin");
  f.seekg(entry.at("offset").get<std::int64_t>());
  std::vector<float> tri(tri_len), h(sz(dim, dim));
  f.read(reinterpret_cast<char*>(tri.data()), static_cast<std::streamsize>(tri_len * sizeof(float)));
  require(bool(f), "short read on hessian bin");
  std::size_t idx = 0;
  for (int i = 0; i < dim; ++i)
    for (int j = i; j < dim; ++j) h[sz(i, dim) + sz(j)] = h[sz(j, dim) + sz(i)] = tri[idx++];
  return h;
}

double full_hessian_rel_err_gpu(const std::vector<float>& w_orig, const std::vector<float>& h_raw,
                                const CalibHostOut& out, int n, int k, int rank, int grp, void* blas_ws,
                                std::size_t blas_ws_bytes, cudaStream_t stream) {
  const auto w_hat = reconstruct_smoothed(out, n, k, rank, grp);
  const std::size_t ks = sz(k), nk = sz(n, k);
  std::vector<float> inv_s(ks), hs(ks * ks), ws(nk), err(nk);
  for (std::size_t c = 0; c < ks; ++c) inv_s[c] = 1.f / __bfloat162float(out.sm[c]);
  double diag_sum = 0.0;
  for (std::size_t i = 0; i < ks; ++i) {
    for (std::size_t j = 0; j < ks; ++j) hs[i * ks + j] = h_raw[i * ks + j] * inv_s[i] * inv_s[j];
    diag_sum += std::max(static_cast<double>(hs[i * ks + i]), 0.0);
  }
  const float damp = static_cast<float>(0.01 * std::max(diag_sum / static_cast<double>(k), 1e-12));
  for (std::size_t i = 0; i < ks; ++i) hs[i * ks + i] += damp;
  for (int r = 0; r < n; ++r)
    for (std::size_t c = 0; c < ks; ++c) {
      const std::size_t idx = sz(r) * ks + c;
      ws[idx] = w_orig[idx] * __bfloat162float(out.sm[c]);
      err[idx] = ws[idx] - w_hat[idx];
    }

  const DeviceBuf<float> d_h(hs);
  DeviceBuf<float> d_a(nk), d_b(nk);
  auto quad = [&](const std::vector<float>& mat) {
    d_a.upload(mat, stream);
    sgemm_rm(false, false, n, k, k, 1.f, d_a.ptr, k, d_h.ptr, k, 0.f, d_b.ptr, k, false, blas_ws, blas_ws_bytes, stream);
    const auto mh = d_b.download(stream);
    double sum = 0.0;
    for (std::size_t i = 0; i < mat.size(); ++i) sum += static_cast<double>(mat[i]) * static_cast<double>(mh[i]);
    return sum;
  };
  return std::sqrt(std::max(quad(err), 0.0) / std::max(quad(ws), 1e-30));
}

void run_ablation(const std::filesystem::path& ckpt_path, const std::filesystem::path& scales_path,
                  const std::filesystem::path& hess_dir, cudaStream_t stream) {
  const Safetensors ckpt(ckpt_path), scales(scales_path);
  std::ifstream mf(hess_dir / "manifest.json");
  require(bool(mf), "cannot open manifest.json");
  std::unordered_map<std::string, nlohmann::json> h_map;
  for (const auto& entry : nlohmann::json::parse(mf).at("layers")) h_map[entry.at("name").get<std::string>()] = entry;

  struct Mode {
    const char* name;
    h3::linear::int4::CalibrateOptions opts;
  };
  h3::linear::int4::CalibrateOptions m_base{}, m_l1{}, m_l1_clip{}, m_l2{};
  m_base.gamma = 0.f;
  m_base.iters = 0;
  m_base.clip_w = 0.90f;
  m_base.diag_gptq = false;
  m_l1.clip_w = 0.90f;
  m_l1.diag_gptq = false;
  m_l1_clip.clip_w = 0.0f;
  m_l1_clip.diag_gptq = false;
  const std::vector<Mode> modes = {{"Baseline", m_base}, {"L1", m_l1}, {"L1+clip", m_l1_clip}, {"L1+clip+DiagGPTQ", m_l2}};

  constexpr std::size_t k_ws_bytes = 32ull << 20;
  DeviceBuf<std::byte> d_blas_ws(k_ws_bytes);
  std::vector<double> sum_err(modes.size(), 0.0), sum_ms(modes.size(), 0.0);
  int count = 0;

  for (int b : {0, 15, 30, 49}) {
    for (const char* p : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
      const std::string name = "blocks." + std::to_string(b) + "." + p;
      int n = 0, k = 0, dim = 0;
      const auto w_orig = load_int8_or_bf16_layer(ckpt, name, n, k, stream);
      const auto x_rms = check::read<__nv_bfloat16>(scales, name);
      const auto h_raw = load_hessian_matrix(hess_dir, h_map.at(name), dim);
      require(dim == k, "hessian dim mismatch on " + name);
      std::printf("%-28s", name.c_str());
      for (std::size_t mi = 0; mi < modes.size(); ++mi) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = run_calibrator(w_orig, x_rms, n, k, modes[mi].opts, count, stream);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double err = full_hessian_rel_err_gpu(w_orig, h_raw, out, n, k, modes[mi].opts.rank,
                                                    modes[mi].opts.group_size, d_blas_ws.ptr, k_ws_bytes, stream);
        sum_err[mi] += err;
        sum_ms[mi] += ms;
        std::printf("  %s=%.5f(%.0fms)", modes[mi].name, err, ms);
      }
      std::printf("\n");
      std::fflush(stdout);
      ++count;
    }
  }

  std::printf("\n=== 16-Layer Full-Hessian Summary ===\n");
  const double base_mean = sum_err[0] / static_cast<double>(count);
  for (std::size_t mi = 0; mi < modes.size(); ++mi) {
    const double mean = sum_err[mi] / static_cast<double>(count);
    std::printf("%-18s mean_err=%.5f  cut=%+5.2f%%  16layer_s=%.2f  est_200layer_s=%.1f\n", modes[mi].name, mean,
                (1.0 - mean / base_mean) * 100.0, sum_ms[mi] / 1000.0,
                (sum_ms[mi] / 1000.0) * (200.0 / static_cast<double>(count)));
  }
}

}

int main(int argc, char** argv) {
  return check::run("kernels_linear_calibrate_int4", [&] {
    if (!gpu::supported(Format::int4, gpu::read(0))) throw check::Skip{"unsupported GPU"};
    const auto stream = gpu::Stream::create(false);
    if (argc >= 5 && std::string_view(argv[1]) == "--ablate") {
      run_ablation(argv[2], argv[3], argv[4], stream);
    } else {
      test_blowup_regression(stream);
      test_rank_deficient_quasar(stream);
      test_monotonic_and_l2_ablation(stream);
      test_h3_width_and_guards(stream);
    }
  });
}
