// Live terminal preview HUD runtime: async GPU block ticks (cudaLaunchHostFunc), pinned frame-0 D2H copy,
// background ANSI renderer, atomic stderr output, and RAII terminal/signal restoration.
#include "preview.h"

#include "core/check.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <memory>

namespace h3::cli {
namespace {

using Clock = std::chrono::steady_clock;

volatile sig_atomic_t g_hud_tty_fd = STDERR_FILENO;
bool g_cli_signals_installed = false;
struct sigaction g_prev_sigint {};
struct sigaction g_prev_sigterm {};
bool g_hud_signals_installed = false;

// [Agent] Async-signal-safe cursor restore on Ctrl+C / SIGTERM so an interrupted load, calibration, or render
// immediately stops the process and never leaves the cursor hidden.
void hud_signal_handler(int sig) {
  const int fd = g_hud_tty_fd;
  if (fd >= 0) {
    constexpr char restore[] = "\x1b[?25h\n";
    const ssize_t ignored = ::write(fd, restore, sizeof(restore) - 1);
    (void)ignored;
  }
  ::_exit(128 + sig);
}

void install_signal_handlers(int tty_fd) {
  g_hud_tty_fd = tty_fd;
  if (g_hud_signals_installed || g_cli_signals_installed) return;
  struct sigaction sa {};
  sa.sa_handler = hud_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, &g_prev_sigint);
  ::sigaction(SIGTERM, &sa, &g_prev_sigterm);
  g_hud_signals_installed = true;
}

void restore_signal_handlers() {
  g_hud_tty_fd = g_cli_signals_installed ? STDERR_FILENO : -1;
  if (!g_hud_signals_installed) return;
  ::sigaction(SIGINT, &g_prev_sigint, nullptr);
  ::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
  g_hud_signals_installed = false;
}

double elapsed_sec(Clock::time_point from) {
  return std::chrono::duration<double>(Clock::now() - from).count();
}

}  // namespace

void install_cli_signal_handlers() {
  g_hud_tty_fd = STDERR_FILENO;
  struct sigaction sa {};
  sa.sa_handler = hud_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);
  g_cli_signals_installed = true;
}

void PreviewHud::set_output_name(std::string output_name) {
  std::lock_guard<std::mutex> lock(mu_);
  snap_.output_name = output_name.empty() ? "out.mp4" : std::move(output_name);
}

namespace {

std::string build_kitty_preview_apc(const std::uint8_t* decoded_rgb, int decoded_w, int decoded_h,
                                    const PreviewGrid& grid) {
  if (!decoded_rgb || decoded_w <= 0 || decoded_h <= 0 || grid.cols <= 0 || grid.rows <= 0) return {};
  const auto [kw, kh] = kitty_preview_size(decoded_w, decoded_h, 256);
  if (kw <= 0 || kh <= 0) return {};
  std::vector<std::uint8_t> kitty_rgb(std::size_t(kw) * std::size_t(kh) * 3);
  downsample_rgb_box(decoded_rgb, decoded_w, decoded_h, kitty_rgb.data(), kw, kh);
  return render_kitty_image(kitty_rgb.data(), kw, kh, grid.cols, grid.rows);
}

}  // namespace

PreviewHud::PreviewHud(std::string output_name) {
  snap_.output_name = output_name.empty() ? "out.mp4" : std::move(output_name);
  render_t0_ = stage_t0_ = Clock::now();
  kitty_enabled_ = supports_kitty_graphics();
  preview_rgb_ = make_placeholder_rgb(grid_.px_w(), grid_.px_h());

  saved_stderr_fd_ = ::dup(STDERR_FILENO);
  if (saved_stderr_fd_ >= 0) {
    struct winsize ws {};
    if (::ioctl(saved_stderr_fd_, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40) {
      term_cols_ = int(ws.ws_col);
      term_rows_ = int(ws.ws_row);
    } else {
      term_cols_ = 0;
      term_rows_ = 0;
    }
    const int tty_dup = ::dup(saved_stderr_fd_);
    if (tty_dup >= 0) {
      tty_ = ::fdopen(tty_dup, "wb");
      if (tty_) {
        std::setvbuf(tty_, nullptr, _IONBF, 0);
      } else {
        ::close(tty_dup);
      }
    }
    install_signal_handlers(saved_stderr_fd_);
    // [Agent] Mute intermediate engine log() lines on stderr while the live HUD owns the terminal; restored on finish/dtor.
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      std::fflush(stderr);
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
  }
}

PreviewHud::~PreviewHud() {
  finish();
  for (float*& ptr : pinned_z0_) {
    if (ptr) {
      cudaFreeHost(ptr);
      ptr = nullptr;
    }
  }
}

void PreviewHud::callback(void* ctx, const h3_progress_event* event) {
  if (!ctx || !event) return;
  static_cast<PreviewHud*>(ctx)->on_event(*event);
}

void PreviewHud::ensure_buffers(int video_h, int video_w, int num_frames) {
  if (video_h <= 0 || video_w <= 0 || num_frames <= 0) return;
  const std::size_t floats = std::size_t(num_frames) * std::size_t(24) * std::size_t(video_h) * std::size_t(video_w);
  if (floats > pinned_floats_) {
    if (has_stream_work_ && last_stream_) {
      cudaStreamSynchronize(static_cast<cudaStream_t>(last_stream_));
      has_stream_work_ = false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (float*& ptr : pinned_z0_) {
      if (ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
        ptr = nullptr;
      }
      CUDA_CHECK(cudaHostAlloc(&ptr, floats * sizeof(float), cudaHostAllocDefault));
    }
    pinned_floats_ = floats;
  }
}

void PreviewHud::refresh_vram() {
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    std::lock_guard<std::mutex> lock(mu_);
    snap_.vram_used_bytes = total_b >= free_b ? total_b - free_b : 0;
    snap_.vram_total_bytes = total_b;
  }
}

void PreviewHud::start_worker() {
  if (running_) return;
  running_ = true;
  worker_ = std::thread([this] { worker_loop(); });
}

void PreviewHud::stop_worker() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_) return;
    running_ = false;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void PreviewHud::write_tty(std::string_view data) {
  if (data.empty()) return;
  std::FILE* out = tty_ ? tty_ : stderr;
  const std::size_t written = std::fwrite(data.data(), 1, data.size(), out);
  (void)written;
}

void PreviewHud::restore_terminal() {
  if (has_cal_line_ && !has_drawn_) {
    write_tty("\n");
    has_cal_line_ = false;
  }
  if (has_drawn_) {
    write_tty("\x1b[?25h");
  }
  restore_signal_handlers();
  if (tty_) {
    std::fclose(tty_);
    tty_ = nullptr;
  }
  if (saved_stderr_fd_ >= 0) {
    std::fflush(stderr);
    ::dup2(saved_stderr_fd_, STDERR_FILENO);
    ::close(saved_stderr_fd_);
    saved_stderr_fd_ = -1;
  }
}

void PreviewHud::finish() {
  if (is_finished_) return;
  is_finished_ = true;
  if (has_stream_work_ && last_stream_) {
    // [Agent] Drain any queued cudaLaunchHostFunc callbacks before tearing down this object (no-op after normal sync).
    cudaStreamSynchronize(static_cast<cudaStream_t>(last_stream_));
    has_stream_work_ = false;
  }
  stop_worker();
  restore_terminal();
}

void PreviewHud::on_block_host(const BlockTick& tick) {
  // [Agent] Runs on the CUDA driver callback thread: zero CUDA calls and zero I/O so the GPU stream never stalls.
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || snap_.phase != HudPhase::sample) return;
    snap_.step = tick.step;
    snap_.steps = tick.steps;
    snap_.block = tick.block;
    snap_.blocks = tick.blocks;
    dirty_ = true;
  }
  cv_.notify_one();
}

void PreviewHud::on_step_ready_host(const StepReady& ready) {
  // [Agent] Fired asynchronously after the 354 KiB frame-0 D2H DMA completes on `stream` (0 main-thread sync stall).
  {
    std::lock_guard<std::mutex> lock(mu_);
    active_buf_ = ready.buf_idx;
    has_latent_ = true;
    latent_dirty_ = true;
    latent_h_ = ready.video_h;
    latent_w_ = ready.video_w;
    latent_frames_ = ready.num_frames;
    snap_.step = ready.step;
    snap_.steps = ready.steps > 0 ? ready.steps : snap_.steps;
    snap_.block = snap_.blocks;
    snap_.last_step_ms = ready.step_ms;
    snap_.last_step_idx = ready.step;
    if (ready.dit_ms >= 0.0) snap_.dit_ms = ready.dit_ms;
    dirty_ = true;
  }
  cv_.notify_one();
}

void PreviewHud::on_event(const h3_progress_event& ev) {
  if (is_finished_) return;

  auto copy_common = [&](HudSnapshot& dst) {
    if (ev.gpu_name) dst.gpu_name = ev.gpu_name;
    if (ev.quant) dst.quant = ev.quant;
    dst.cc = ev.cc;
    dst.frames = ev.frames;
    dst.width = ev.width;
    dst.height = ev.height;
    dst.steps = ev.steps > 0 ? ev.steps : 6;
    dst.blocks = ev.blocks > 0 ? ev.blocks : 50;
    dst.resident_blocks = ev.resident_blocks;
    dst.total_blocks = ev.total_blocks > 0 ? ev.total_blocks : 50;
    dst.is_spark = ev.is_spark != 0;
    dst.spark_topk = ev.spark_topk;
    dst.vram_budget_bytes = ev.vram_budget;
    if (ev.packed_rows > 0) dst.packed_rows = ev.packed_rows;
    if (ev.stream_bytes > 0) dst.stream_bytes = ev.stream_bytes;
    if (ev.encode_ms >= 0.0) dst.encode_ms = ev.encode_ms;
    if (ev.dit_ms >= 0.0) dst.dit_ms = ev.dit_ms;
    if (ev.decode_ms >= 0.0) dst.decode_ms = ev.decode_ms;
  };

  switch (ev.stage) {
    case H3_STAGE_CALIBRATE: {
      std::lock_guard<std::mutex> lock(mu_);
      copy_common(snap_);
      snap_.phase = HudPhase::calibrate;
      snap_.block = ev.block;
      snap_.blocks = ev.blocks > 0 ? ev.blocks : 50;
      snap_.calibrate_label = ev.label ? std::string(ev.label) : std::string{};
      const double elapsed_s = ev.stage_ms > 0.0 ? ev.stage_ms / 1000.0 : elapsed_sec(render_t0_);
      snap_.stage_elapsed_s = elapsed_s;
      std::string line = format_calibrate_line(snap_.block, snap_.blocks, elapsed_s, snap_.calibrate_label,
                                               /*is_colour=*/true, 24);
      if (term_cols_ > 0) line = clip_ansi(line, term_cols_);
      write_tty("\r" + line + "\x1b[K");
      has_cal_line_ = true;
      break;
    }
    case H3_STAGE_ENCODE_START: {
      if (has_cal_line_) {
        write_tty("\r\x1b[K");
        has_cal_line_ = false;
      }
      refresh_vram();
      {
        std::lock_guard<std::mutex> lock(mu_);
        copy_common(snap_);
        snap_.phase = HudPhase::encode;
        snap_.has_encode = true;
        snap_.has_decode = true;
        grid_ = preview_grid(ev.video_w, ev.video_h, term_cols_, term_rows_);
        has_grid_ = true;
        has_decoded_rgb_ = false;
        decoded_preview_rgb_.clear();
        kitty_apc_.clear();
        preview_frames_.clear();
        preview_rgb_ = make_placeholder_rgb(grid_.px_w(), grid_.px_h());
        render_t0_ = stage_t0_ = Clock::now();
        dirty_ = true;
      }
      start_worker();
      cv_.notify_one();
      break;
    }
    case H3_STAGE_ENCODE_DONE: {
      {
        std::lock_guard<std::mutex> lock(mu_);
        snap_.encode_ms = ev.encode_ms;
        dirty_ = true;
      }
      cv_.notify_one();
      break;
    }
    case H3_STAGE_SAMPLE_START: {
      if (has_cal_line_) {
        write_tty("\r\x1b[K");
        has_cal_line_ = false;
      }
      ensure_buffers(ev.video_h, ev.video_w);
      refresh_vram();
      {
        std::lock_guard<std::mutex> lock(mu_);
        const bool had_encode = running_;
        copy_common(snap_);
        snap_.phase = HudPhase::sample;
        snap_.step = 0;
        snap_.block = 0;
        if (!had_encode) {
          snap_.has_encode = false;
          snap_.has_decode = false;
          grid_ = preview_grid(ev.video_w, ev.video_h, term_cols_, term_rows_);
          has_grid_ = true;
          has_decoded_rgb_ = false;
          decoded_preview_rgb_.clear();
          kitty_apc_.clear();
          preview_frames_.clear();
          preview_rgb_ = make_placeholder_rgb(grid_.px_w(), grid_.px_h());
          render_t0_ = Clock::now();
        }
        stage_t0_ = Clock::now();
        dirty_ = true;
      }
      start_worker();
      cv_.notify_one();
      break;
    }
    case H3_STAGE_BLOCK: {
      auto* tick = new BlockTick{this, ev.step, ev.steps > 0 ? ev.steps : 6, ev.block, ev.blocks > 0 ? ev.blocks : 50};
      last_stream_ = ev.cuda_stream;
      has_stream_work_ = true;
      auto trampoline = [](void* data) {
        std::unique_ptr<BlockTick> t(static_cast<BlockTick*>(data));
        t->hud->on_block_host(*t);
      };
      const cudaError_t err = cudaLaunchHostFunc(static_cast<cudaStream_t>(ev.cuda_stream), trampoline, tick);
      if (err != cudaSuccess) {
        delete tick;
        CUDA_CHECK(err);
      }
      break;
    }
    case H3_STAGE_STEP_X0: {
      if (!ev.denoised || ev.video_h <= 0 || ev.video_w <= 0 || ev.video_t <= 0) break;
      const std::vector<int> kfs = select_keyframe_indices(ev.video_t);
      const int nframes = int(kfs.size());
      ensure_buffers(ev.video_h, ev.video_w, nframes);
      const int write_idx = next_write_buf_;
      next_write_buf_ = 1 - write_idx;
      const StepReady ready{this, write_idx, ev.step, ev.steps, nframes, ev.video_h, ev.video_w, ev.stage_ms, ev.dit_ms};
      const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w);
      const std::size_t frame_floats = std::size_t(24) * hw;
      if (ev.is_device) {
        const std::size_t hw_bytes = hw * sizeof(float);
        auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
        for (int fi = 0; fi < nframes; ++fi) {
          const std::size_t t_off = std::size_t(kfs[std::size_t(fi)]) * hw;
          CUDA_CHECK(cudaMemcpy2DAsync(pinned_z0_[write_idx] + std::size_t(fi) * frame_floats, hw_bytes,
                                       ev.denoised + t_off, std::size_t(ev.video_t) * hw_bytes, hw_bytes, 24,
                                       cudaMemcpyDeviceToHost, stream));
        }
        auto* ready_heap = new StepReady(ready);
        last_stream_ = ev.cuda_stream;
        has_stream_work_ = true;
        auto x0_trampoline = [](void* data) {
          std::unique_ptr<StepReady> r(static_cast<StepReady*>(data));
          r->hud->on_step_ready_host(*r);
        };
        const cudaError_t err = cudaLaunchHostFunc(stream, x0_trampoline, ready_heap);
        if (err != cudaSuccess) {
          delete ready_heap;
          CUDA_CHECK(err);
        }
      } else {
        const std::size_t stride = std::size_t(ev.video_t) * hw;
        {
          std::lock_guard<std::mutex> lock(mu_);
          for (int fi = 0; fi < nframes; ++fi) {
            float* dst = pinned_z0_[write_idx] + std::size_t(fi) * frame_floats;
            const std::size_t t_off = std::size_t(kfs[std::size_t(fi)]) * hw;
            for (int c = 0; c < 24; ++c) {
              std::memcpy(dst + std::size_t(c) * hw,
                          ev.denoised + std::size_t(c) * stride + t_off, hw * sizeof(float));
            }
          }
        }
        on_step_ready_host(ready);
      }
      break;
    }
    case H3_STAGE_DECODE_START: {
      refresh_vram();
      {
        std::lock_guard<std::mutex> lock(mu_);
        snap_.phase = HudPhase::decode;
        if (ev.dit_ms >= 0.0) snap_.dit_ms = ev.dit_ms;
        stage_t0_ = Clock::now();
        dirty_ = true;
      }
      cv_.notify_one();
      break;
    }
    case H3_STAGE_DECODE_DONE: {
      PreviewGrid target_grid;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_grid_ && ev.decoded_w > 0 && ev.decoded_h > 0) {
          grid_ = preview_grid(ev.decoded_w, ev.decoded_h, term_cols_, term_rows_);
          has_grid_ = true;
        }
        target_grid = grid_;
      }
      std::vector<std::uint8_t> sharp_rgb;
      std::string kitty_apc;
      if (ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
        sharp_rgb.resize(std::size_t(target_grid.px_w()) * std::size_t(target_grid.px_h()) * 3);
        downsample_rgb_box(ev.decoded_rgb, ev.decoded_w, ev.decoded_h,
                           sharp_rgb.data(), target_grid.px_w(), target_grid.px_h());
        if (kitty_enabled_) {
          kitty_apc = build_kitty_preview_apc(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, target_grid);
        }
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        snap_.decode_ms = ev.decode_ms;
        if (!sharp_rgb.empty()) {
          decoded_preview_rgb_ = std::move(sharp_rgb);
          has_decoded_rgb_ = true;
        }
        if (!kitty_apc.empty()) kitty_apc_ = std::move(kitty_apc);
        dirty_ = true;
      }
      cv_.notify_one();
      break;
    }
    case H3_STAGE_DONE: {
      if (has_stream_work_ && last_stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(last_stream_));
        has_stream_work_ = false;
      }
      stop_worker();
      {
        std::lock_guard<std::mutex> lock(mu_);
        copy_common(snap_);
        if (!has_grid_ && ev.decoded_w > 0 && ev.decoded_h > 0) {
          grid_ = preview_grid(ev.decoded_w, ev.decoded_h, term_cols_, term_rows_);
          has_grid_ = true;
        }
        snap_.phase = HudPhase::done;
        snap_.elapsed_s = ev.stage_ms > 0.0 ? ev.stage_ms / 1000.0 : elapsed_sec(render_t0_);
        snap_.stage_elapsed_s = snap_.elapsed_s;
        const std::size_t expected_bytes = std::size_t(grid_.px_w()) * std::size_t(grid_.px_h()) * 3;
        if (has_decoded_rgb_ && decoded_preview_rgb_.size() == expected_bytes) {
          preview_rgb_ = decoded_preview_rgb_;
        } else if (ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
          preview_rgb_.resize(expected_bytes);
          downsample_rgb_box(ev.decoded_rgb, ev.decoded_w, ev.decoded_h,
                             preview_rgb_.data(), grid_.px_w(), grid_.px_h());
          has_decoded_rgb_ = true;
        } else if (has_latent_ && latent_dirty_ && pinned_z0_[active_buf_]) {
          std::vector<std::uint8_t> done_rgb(std::size_t(latent_h_) * std::size_t(latent_w_) * 3);
          project_latent_rgb(pinned_z0_[active_buf_], latent_h_, latent_w_, done_rgb.data());
          preview_rgb_.resize(expected_bytes);
          resize_rgb(done_rgb.data(), latent_w_, latent_h_, preview_rgb_.data(), grid_.px_w(), grid_.px_h());
          latent_dirty_ = false;
        } else if (!preview_frames_.empty()) {
          preview_rgb_ = preview_frames_[0];
        }
        if (kitty_enabled_ && kitty_apc_.empty() && ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
          kitty_apc_ = build_kitty_preview_apc(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, grid_);
        }
        const std::string frame = format_hud(snap_, preview_rgb_.data(), grid_.rows, grid_.cols, term_cols_, has_drawn_);
        write_tty(frame);
        if (kitty_enabled_ && !kitty_apc_.empty()) {
          std::string overlay;
          overlay.reserve(kitty_apc_.size() + 32);
          overlay += std::format("\x1b[{}A\r", grid_.rows);
          overlay += kitty_apc_;
          overlay += std::format("\x1b[{}B\r", grid_.rows);
          write_tty(overlay);
        }
        has_drawn_ = true;
      }
      is_finished_ = true;
      restore_terminal();
      break;
    }
  }
}

void PreviewHud::worker_loop() {
  std::vector<float> local_z0;
  std::vector<std::uint8_t> local_full_rgb, local_placeholder, local_decoded;
  constexpr auto kAnimPeriod = std::chrono::milliseconds(220);
  last_anim_t_ = Clock::now();
  while (true) {
    HudSnapshot local_snap;
    PreviewGrid local_grid;
    bool need_project = false;
    bool use_decoded = false;
    bool anim_tick = false;
    int lh = 0, lw = 0, lframes = 0;

    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait_for(lock, std::chrono::milliseconds(80), [&] { return !running_ || dirty_; });
      if (!running_) break;
      const auto now = Clock::now();
      const bool has_anim = !has_decoded_rgb_ && preview_frames_.size() > 1;
      anim_tick = has_anim && (now - last_anim_t_ >= kAnimPeriod);
      const bool periodic = (snap_.phase == HudPhase::encode || snap_.phase == HudPhase::decode);
      if (!dirty_ && !periodic && !anim_tick) continue;
      dirty_ = false;

      local_snap = snap_;
      local_snap.elapsed_s = elapsed_sec(render_t0_);
      local_snap.stage_elapsed_s = elapsed_sec(stage_t0_);
      local_grid = grid_;

      if (has_decoded_rgb_ && !decoded_preview_rgb_.empty()) {
        local_decoded = decoded_preview_rgb_;
        use_decoded = true;
      } else if (has_latent_ && latent_dirty_ && pinned_z0_[active_buf_] && latent_frames_ > 0) {
        const std::size_t floats =
            std::size_t(latent_frames_) * std::size_t(24) * std::size_t(latent_h_) * std::size_t(latent_w_);
        local_z0.resize(floats);
        std::memcpy(local_z0.data(), pinned_z0_[active_buf_], floats * sizeof(float));
        lh = latent_h_;
        lw = latent_w_;
        lframes = latent_frames_;
        latent_dirty_ = false;
        need_project = true;
      } else if (preview_frames_.empty()) {
        local_placeholder = preview_rgb_;
      }
    }

    // [Agent] Project all keyframes, resize, advance mini-GIF loop, and write unlocked off the GPU critical path.
    if (!use_decoded) {
      if (need_project) {
        const std::size_t frame_floats = std::size_t(24) * std::size_t(lh) * std::size_t(lw);
        const std::size_t px_bytes = std::size_t(local_grid.px_w()) * std::size_t(local_grid.px_h()) * 3;
        local_full_rgb.resize(std::size_t(lh) * std::size_t(lw) * 3);
        preview_frames_.resize(std::size_t(lframes));
        for (int fi = 0; fi < lframes; ++fi) {
          project_latent_rgb(local_z0.data() + std::size_t(fi) * frame_floats, lh, lw, local_full_rgb.data());
          preview_frames_[std::size_t(fi)].resize(px_bytes);
          resize_rgb(local_full_rgb.data(), lw, lh, preview_frames_[std::size_t(fi)].data(), local_grid.px_w(), local_grid.px_h());
        }
        if (anim_idx_ >= preview_frames_.size()) anim_idx_ = 0;
        last_anim_t_ = Clock::now();
      } else if (anim_tick && preview_frames_.size() > 1) {
        anim_idx_ = (anim_idx_ + 1) % preview_frames_.size();
        last_anim_t_ = Clock::now();
      }
    }
    const std::uint8_t* rgb_ptr = use_decoded
                                      ? local_decoded.data()
                                      : (preview_frames_.empty() ? local_placeholder.data() : preview_frames_[anim_idx_].data());
    const std::string frame = format_hud(local_snap, rgb_ptr, local_grid.rows, local_grid.cols, term_cols_, has_drawn_);
    write_tty(frame);
    has_drawn_ = true;
  }
}

}  // namespace h3::cli
