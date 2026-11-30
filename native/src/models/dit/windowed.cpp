// Overlapping MultiDiffusion windowed rendering: per-step O(1)-VRAM window evaluation, double-buffered pinned H2D/D2H,
// pyramid blending, and global LCM/Euler stepping.
#include "models/dit/sampler_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "kernels/embed/embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <stdexcept>
#include <vector>

namespace h3::model {

namespace {

// Slice [C=24, total_t, H, W] -> [24, win_t, H, W] starting at begin_t.
void slice_video_window(const float* src, int total_t, int hw, int begin_t, int win_t, float* dst) {
  const std::size_t frame_f = std::size_t(hw);
  const std::size_t win_ch_f = std::size_t(win_t) * frame_f;
  const std::size_t tot_ch_f = std::size_t(total_t) * frame_f;
  for (int c = 0; c < latent_channels; ++c) {
    const float* from = src + std::size_t(c) * tot_ch_f + std::size_t(begin_t) * frame_f;
    std::memcpy(dst + std::size_t(c) * win_ch_f, from, win_ch_f * sizeof(float));
  }
}

// Slice [32, 2, total_t] -> [32, 2, win_t] starting at begin_t.
void slice_audio_window(const float* src, int total_t, int begin_t, int win_t, float* dst) {
  if (win_t <= 0) return;
  constexpr int lanes = audio_in * audio_streams;
  for (int lane = 0; lane < lanes; ++lane) {
    std::memcpy(dst + std::size_t(lane) * win_t, src + std::size_t(lane) * total_t + begin_t,
                std::size_t(win_t) * sizeof(float));
  }
}

void accum_video_window(const float* win, int win_t, int hw, int begin_t, std::span<const float> weights,
                        float* acc, int total_t) {
  const std::size_t frame_f = std::size_t(hw);
  const std::size_t win_ch_f = std::size_t(win_t) * frame_f;
  const std::size_t tot_ch_f = std::size_t(total_t) * frame_f;
  for (int c = 0; c < latent_channels; ++c) {
    const float* src_c = win + std::size_t(c) * win_ch_f;
    float* dst_c = acc + std::size_t(c) * tot_ch_f;
    for (int j = 0; j < win_t; ++j) {
      const float wt = weights[j];
      const float* src_f = src_c + std::size_t(j) * frame_f;
      float* dst_f = dst_c + std::size_t(begin_t + j) * frame_f;
      for (std::size_t i = 0; i < frame_f; ++i) dst_f[i] += wt * src_f[i];
    }
  }
}

void accum_audio_window(const float* win, int win_t, int begin_t, std::span<const float> weights,
                        float* acc, int total_t) {
  if (win_t <= 0) return;
  constexpr int lanes = audio_in * audio_streams;
  for (int lane = 0; lane < lanes; ++lane) {
    const float* src = win + std::size_t(lane) * win_t;
    float* dst = acc + std::size_t(lane) * total_t + begin_t;
    for (int j = 0; j < win_t; ++j) dst[j] += weights[j] * src[j];
  }
}

double overlap_rel_l1(const float* prev_win, int prev_begin, int prev_len,
                      const float* curr_win, int curr_begin, int curr_len, int hw) {
  const int ov_begin = std::max(prev_begin, curr_begin);
  const int ov_end = std::min(prev_begin + prev_len, curr_begin + curr_len);
  if (ov_end <= ov_begin) return 0.0;
  const int ov_len = ov_end - ov_begin;
  const int prev_off = ov_begin - prev_begin;
  const int curr_off = ov_begin - curr_begin;
  const std::size_t frame_f = std::size_t(hw);
  double diff = 0.0, mag = 0.0;
  for (int c = 0; c < latent_channels; ++c) {
    const float* a_c = prev_win + (std::size_t(c) * prev_len + prev_off) * frame_f;
    const float* b_c = curr_win + (std::size_t(c) * curr_len + curr_off) * frame_f;
    const std::size_t n = std::size_t(ov_len) * frame_f;
    for (std::size_t i = 0; i < n; ++i) {
      diff += std::abs(double(a_c[i]) - double(b_c[i]));
      mag += 0.5 * (std::abs(double(a_c[i])) + std::abs(double(b_c[i])));
    }
  }
  return mag > 1e-12 ? diff / mag : 0.0;
}

// Non-FMA float32 blend matching sampler.cu's __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)).
float blend_f32(float a, float p, float b, float q) {
  const volatile float t0 = a * p;
  const volatile float t1 = b * q;
  return float(t0) + float(t1);
}

std::size_t shared_prefix_len(const std::vector<float>& ref, std::span<const ContextWindow> windows,
                              const std::vector<float>& (*pick)(const ContextWindow&)) {
  std::size_t shared = ref.size();
  for (std::size_t wi = 1; wi < windows.size(); ++wi) {
    const auto& cur = pick(windows[wi]);
    std::size_t k = 0;
    while (k < shared && cur[k] == ref[k]) ++k;
    shared = k;
  }
  return shared;
}

}  // namespace

Request make_window_request(const Request& base, const ContextWindow& win) {
  Request r;
  r.layout = win.layout;
  r.text = base.text;
  r.cond_video = win.cond_video;
  r.cond_audio = win.cond_audio;
  r.visual_aug = base.visual_aug;
  r.audio_aug = base.audio_aug;
  r.video_t = win.video_len;
  r.video_h = base.video_h;
  r.video_w = base.video_w;
  r.audio_t = win.audio_len;
  r.audio_scale = base.audio_scale;
  const std::size_t v_floats = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t a_floats = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.video.assign(v_floats, 0.f);
  r.audio.assign(a_floats, 0.f);
  r.noise_video.assign(v_floats, 0.f);
  r.noise_audio.assign(a_floats, 0.f);
  r.clean_video.assign(v_floats, 0.f);
  r.clean_audio.assign(a_floats, 0.f);
  if (!base.mask_audio.empty()) r.mask_audio.assign(a_floats, detail::is_all(base.mask_audio, 0.f) ? 0.f : 1.f);
  if (!base.mask_video.empty()) r.mask_video.assign(v_floats, 1.f);
  r.sigmas = base.sigmas;
  r.sampler = base.sampler;
  r.shift_video = base.shift_video;
  r.shift_audio = base.shift_audio;
  return r;
}

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream) {
  using detail::upload;
  if (windows.empty()) throw std::runtime_error("sampler: render_windowed requires at least one window");
  if (base.cfg_scale > 1.0f)
    throw std::runtime_error("sampler: render_windowed does not support CFG (--cfg > 1.0); use --cfg 1.0 or increase --window-frames");
  if (!base.dwd_adapter.empty())
    throw std::runtime_error("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or increase --window-frames");
  const int steps = int(base.sigmas.size()) - 1;
  if (steps < 1) throw std::runtime_error("sampler: render_windowed needs at least 2 sigmas");

  const ContextWindow& w0 = windows[0];
  const int win_t = w0.video_len, win_audio_t = w0.audio_len;
  const int hw = base.video_h * base.video_w;
  const std::size_t win_v_floats = std::size_t(latent_channels) * win_t * hw;
  const std::size_t win_a_floats = std::size_t(audio_in) * audio_streams * win_audio_t;
  const std::size_t win_floats = win_v_floats + win_a_floats;

  const Buffers& b = model.buffers;
  if (b.latents.video_floats != win_v_floats || b.latents.floats != win_floats)
    throw std::runtime_error("sampler: arena was not prepared for this window shape");

  bool is_shared_rope = true;
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const ContextWindow& w = windows[wi];
    if (w.layout.rows != w0.layout.rows || w.video_len != win_t || w.audio_len != win_audio_t ||
        w.cond_video.size() != w0.cond_video.size() || w.cond_audio.size() != w0.cond_audio.size())
      throw std::runtime_error("sampler: all context windows must have identical layout dimensions");
    if (int(w.video_weights.size()) != win_t || int(w.audio_weights.size()) != win_audio_t)
      throw std::runtime_error("sampler: context window weight length mismatch");
    if (wi > 0 && w.layout.positions != w0.layout.positions) is_shared_rope = false;
  }

  // Preserve single-window ReblockCache and isolate per-window host ReblockCaches (0 extra GPU VRAM).
  struct RestoreReblock {
    std::unique_ptr<plan::ReblockCache>& slot;
    std::unique_ptr<plan::ReblockCache> saved;
    std::vector<std::unique_ptr<plan::ReblockCache>> per_win;
    cudaStream_t sync_stream = nullptr;
    ~RestoreReblock() {
      if (sync_stream) cudaStreamSynchronize(sync_stream);
      if (slot) slot->sync();
      for (auto& c : per_win)
        if (c) c->sync();
      per_win.clear();
      slot = std::move(saved);
    }
  } restore_reblock{model.plan.reblock_cache, std::move(model.plan.reblock_cache), {}, stream};

  plan::Settings win_attn = attention;
  win_attn.reuse_blocks = 0;
  win_attn.reuse_adaptive = false;
  if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;

  const int text = detail::text_rows(base);
  const bool audio_forced = !base.mask_audio.empty() && detail::is_all(base.mask_audio, 0.f);
  const Request win_req = make_window_request(base, w0);

  upload(b.text_states, base.text, stream);
  if (b.latents.mask != nullptr) {
    upload(b.latents.mask, std::vector<float>(win_v_floats, 1.f), stream);
    upload(b.latents.mask + win_v_floats, std::vector<float>(win_a_floats, audio_forced ? 0.f : 1.f), stream);
    CUDA_CHECK(cudaMemsetAsync(b.latents.clean, 0, win_floats * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(b.latents.noise, 0, win_floats * sizeof(float), stream));
  }
  detail::init_render_tables(model, win_req, win_attn, stream);

  std::unique_ptr<plan::ReblockCache> begin_reblock = std::move(model.plan.reblock_cache);
  if (win_attn.variant == plan::Variant::spark && steps >= 4) {
    const int sparse = plan::spark_sparse_rows(w0.layout);
    const std::size_t per_win_bytes =
        std::size_t(block_count) * round_up(std::size_t(heads) * sparse * sizeof(std::int32_t), std::size_t(256));
    constexpr std::size_t k_reblock_host_cap = std::size_t(4) << 30;
    if (per_win_bytes > 0 && windows.size() * per_win_bytes <= k_reblock_host_cap) {
      restore_reblock.per_win.resize(windows.size());
      restore_reblock.per_win[0] = std::move(begin_reblock);
      for (std::size_t wi = 1; wi < windows.size(); ++wi) {
        restore_reblock.per_win[wi] = std::make_unique<plan::ReblockCache>();
        restore_reblock.per_win[wi]->prepare(block_count, sparse, heads, /*use_stage=*/false);
      }
    }
  }
  begin_reblock.reset();

  // Detect identical leading conditioning prefix across windows (e.g. <Picture 1> ref_img) and upload once.
  const std::size_t shared_cond_v =
      shared_prefix_len(w0.cond_video, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_video; });
  const std::size_t shared_cond_a =
      shared_prefix_len(w0.cond_audio, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_audio; });
  if (shared_cond_v > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_video, w0.cond_video.data(), shared_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (shared_cond_a > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_audio, w0.cond_audio.data(), shared_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
  const std::size_t tail_cond_v = w0.cond_video.size() - shared_cond_v;
  const std::size_t tail_cond_a = w0.cond_audio.size() - shared_cond_a;

  Result result;
  {
    const auto t0 = std::chrono::steady_clock::now();
    run_refiner(model, b.text_states, text, b.text, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    result.refiner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  const std::size_t total_v_floats = base.video.size();
  const std::size_t total_a_floats = base.audio.size();
  std::vector<float> x_video = base.video;
  std::vector<float> x_audio = base.audio;
  std::vector<float> acc_video(total_v_floats, 0.f);
  std::vector<float> acc_audio(total_a_floats, 0.f);
  std::vector<float> w_video(base.video_t, 0.f);
  std::vector<float> w_audio(base.audio_t, 0.f);

  const std::size_t clean_a_slot = (audio_forced && b.latents.mask != nullptr) ? win_a_floats : 0;
  const std::size_t den_a_slot = (!audio_forced) ? win_a_floats : 0;
  const std::size_t slot_floats =
      round_up(win_v_floats + win_a_floats + clean_a_slot + tail_cond_v + tail_cond_a + win_v_floats + den_a_slot,
               std::size_t(64));
  Pinned win_pinned(2 * slot_floats * sizeof(float));
  struct WinSlot {
    float *x_v = nullptr, *x_a = nullptr, *clean_a = nullptr, *cond_v = nullptr, *cond_a = nullptr;
    float *den_v = nullptr, *den_a = nullptr;
    cudaEvent_t h2d_ev = nullptr, d2h_ev = nullptr;
    bool h2d_busy = false;
  };
  struct WinSlotsGuard {
    std::array<WinSlot, 2> s{};
    WinSlotsGuard() {
      for (auto& sl : s) {
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.h2d_ev, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.d2h_ev, cudaEventDisableTiming));
      }
    }
    ~WinSlotsGuard() {
      for (auto& sl : s) {
        if (sl.h2d_ev) cudaEventDestroy(sl.h2d_ev);
        if (sl.d2h_ev) cudaEventDestroy(sl.d2h_ev);
      }
    }
  } slots_guard;
  for (int si = 0; si < 2; ++si) {
    float* p = reinterpret_cast<float*>(win_pinned.data()) + std::size_t(si) * slot_floats;
    WinSlot& sl = slots_guard.s[si];
    sl.x_v = p; p += win_v_floats;
    sl.x_a = p; p += win_a_floats;
    sl.clean_a = p; p += clean_a_slot;
    sl.cond_v = p; p += tail_cond_v;
    sl.cond_a = p; p += tail_cond_a;
    sl.den_v = p; p += win_v_floats;
    sl.den_a = p; p += den_a_slot;
  }
  std::vector<float> prev_den_v(win_v_floats);

  int last_rope_wi = 0;
  for (int step = 0; step < steps; ++step) {
    const auto step_t0 = std::chrono::steady_clock::now();
    std::fill(acc_video.begin(), acc_video.end(), 0.f);
    std::fill(w_video.begin(), w_video.end(), 0.f);
    if (!audio_forced && total_a_floats > 0) {
      std::fill(acc_audio.begin(), acc_audio.end(), 0.f);
      std::fill(w_audio.begin(), w_audio.end(), 0.f);
    }

    double seam_sum = 0.0, seam_max = 0.0;
    int seam_pairs = 0;

    auto retire_window = [&](std::size_t r_wi, int r_slot) {
      const ContextWindow& rwin = windows[r_wi];
      WinSlot& rsl = slots_guard.s[r_slot];
      CUDA_CHECK(cudaEventSynchronize(rsl.d2h_ev));
      if (r_wi > 0) {
        const double l1 = overlap_rel_l1(prev_den_v.data(), windows[r_wi - 1].video_begin, win_t,
                                         rsl.den_v, rwin.video_begin, win_t, hw);
        seam_sum += l1;
        seam_max = std::max(seam_max, l1);
        ++seam_pairs;
      }
      accum_video_window(rsl.den_v, win_t, hw, rwin.video_begin, rwin.video_weights, acc_video.data(), base.video_t);
      for (int j = 0; j < win_t; ++j) w_video[rwin.video_begin + j] += rwin.video_weights[j];
      if (!audio_forced && win_a_floats > 0) {
        accum_audio_window(rsl.den_a, win_audio_t, rwin.audio_begin, rwin.audio_weights, acc_audio.data(), base.audio_t);
        for (int j = 0; j < win_audio_t; ++j) w_audio[rwin.audio_begin + j] += rwin.audio_weights[j];
      }
      if (r_wi + 1 < windows.size()) std::memcpy(prev_den_v.data(), rsl.den_v, win_v_floats * sizeof(float));
    };

    bool has_pending = false;
    std::size_t pending_wi = 0;
    int pending_slot = 0;

    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const int slot = int(wi & 1);
      WinSlot& sl = slots_guard.s[slot];
      const ContextWindow& win = windows[wi];

      if (sl.h2d_busy) CUDA_CHECK(cudaEventSynchronize(sl.h2d_ev));
      slice_video_window(x_video.data(), base.video_t, hw, win.video_begin, win_t, sl.x_v);
      slice_audio_window(x_audio.data(), base.audio_t, win.audio_begin, win_audio_t, sl.x_a);
      if (clean_a_slot > 0)
        slice_audio_window(base.clean_audio.data(), base.audio_t, win.audio_begin, win_audio_t, sl.clean_a);
      if (tail_cond_v > 0)
        std::memcpy(sl.cond_v, win.cond_video.data() + shared_cond_v, tail_cond_v * sizeof(float));
      if (tail_cond_a > 0)
        std::memcpy(sl.cond_a, win.cond_audio.data() + shared_cond_a, tail_cond_a * sizeof(float));

      CUDA_CHECK(cudaMemcpyAsync(b.x, sl.x_v, win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (win_a_floats > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.x + win_v_floats, sl.x_a, win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (clean_a_slot > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.latents.clean + win_v_floats, sl.clean_a, clean_a_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (tail_cond_v > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_video + shared_cond_v, sl.cond_v, tail_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (tail_cond_a > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + shared_cond_a, sl.cond_a, tail_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaEventRecord(sl.h2d_ev, stream));
      sl.h2d_busy = true;

      if (!is_shared_rope && int(wi) != last_rope_wi) {
        upload(b.positions, win.layout.positions, stream);
        embed::build_rope(b.positions, win.layout.rows, model.weights.inv_freq, b.rope, stream);
        last_rope_wi = int(wi);
      }

      if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);
      mask_input(win_req, b.latents, step, b.x, b.x_in, stream);
      evaluate(model, win_req, step, win_attn, b.x_in, b.denoised, stream);
      if (!restore_reblock.per_win.empty()) {
        if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
        restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
      }

      CUDA_CHECK(cudaMemcpyAsync(sl.den_v, b.denoised, win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
      if (den_a_slot > 0)
        CUDA_CHECK(cudaMemcpyAsync(sl.den_a, b.denoised + win_v_floats, den_a_slot * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaEventRecord(sl.d2h_ev, stream));

      if (has_pending) retire_window(pending_wi, pending_slot);
      has_pending = true;
      pending_wi = wi;
      pending_slot = slot;
    }
    if (has_pending) retire_window(pending_wi, pending_slot);

    const std::size_t frame_f = std::size_t(hw);
    for (int c = 0; c < latent_channels; ++c) {
      float* ch = acc_video.data() + std::size_t(c) * base.video_t * frame_f;
      for (int t = 0; t < base.video_t; ++t) {
        const float inv = 1.f / w_video[t];
        float* f = ch + std::size_t(t) * frame_f;
        for (std::size_t i = 0; i < frame_f; ++i) f[i] *= inv;
      }
    }

    if (audio_forced) {
      acc_audio = base.clean_audio;
    } else if (total_a_floats > 0) {
      constexpr int lanes = audio_in * audio_streams;
      for (int lane = 0; lane < lanes; ++lane) {
        float* row = acc_audio.data() + std::size_t(lane) * base.audio_t;
        for (int t = 0; t < base.audio_t; ++t) row[t] /= w_audio[t];
      }
    }

    const float sigma_cur = base.sigmas[step];
    const float sigma_next = base.sigmas[step + 1];
    const StepKind win_kind = detail::step_kind_of(base.sampler);
    if (sigma_next <= 0.f) {
      x_video = acc_video;
      x_audio = acc_audio;
    } else if (win_kind == StepKind::lcm) {
      const std::vector<float>& nv = base.step_noise_video[step];
      for (std::size_t i = 0; i < total_v_floats; ++i)
        x_video[i] = blend_f32(sigma_next, nv[i], 1.f - sigma_next, acc_video[i]);
      if (total_a_floats > 0) {
        const std::vector<float>& na = base.step_noise_audio[step];
        for (std::size_t i = 0; i < total_a_floats; ++i)
          x_audio[i] = blend_f32(sigma_next, na[i], 1.f - sigma_next, acc_audio[i]);
      }
    } else {
      if (!(sigma_cur > 0.f))
        throw std::runtime_error("sampler: render_windowed requires positive sigma_cur for Euler/piFlow step");
      const float dt = sigma_next - sigma_cur;
      for (std::size_t i = 0; i < total_v_floats; ++i)
        x_video[i] = x_video[i] + dt * ((x_video[i] - acc_video[i]) / sigma_cur);
      for (std::size_t i = 0; i < total_a_floats; ++i)
        x_audio[i] = x_audio[i] + dt * ((x_audio[i] - acc_audio[i]) / sigma_cur);
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
    result.step_ms.push_back(ms);
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, acc_video.data(), false,
                                 base.video_t, base.video_h, base.video_w, result.step_ms.back(), stream);
    }
    log("window_step",
        std::format("step={}/{} windows={} ms={:.1f} seam_l1_mean={:.4f} seam_l1_max={:.4f}",
                    step + 1, steps, windows.size(), ms, seam_pairs ? seam_sum / seam_pairs : 0.0, seam_max));
  }

  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  result.video = std::move(x_video);
  result.audio = std::move(x_audio);
  return result;
}

}  // namespace h3::model
