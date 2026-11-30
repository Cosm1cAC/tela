// Live terminal first-frame preview HUD: 3x24 latent-to-RGB projection, half-block TrueColor ANSI encoder,
// Sfumato feathered progress bar, and minimal 5-line monochrome telemetry layout.
#pragma once

#include "core/os.h"
#include "h3/engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::cli {

// Ridge-fitted linear projection from normalized MiniMax-H3 24-ch keyframe latent (t_lat = 0) to RGB24 [0, 255].
// Do NOT apply VAE denormalization before multiplying; b.denoised is already in the normalized space.
inline constexpr float kLatentToRgb[3][24] = {
    {
        -1.835213f, -3.177103f, +52.738117f, +19.085371f, +12.508756f, +15.373006f,
        +3.237653f, +4.915442f, +0.801089f, +27.720369f, -8.543862f, -5.024215f,
        +1.531772f, -1.665910f, -0.918495f, +0.659245f, -1.217809f, -6.498866f,
        -2.112811f, +8.887897f, -0.429358f, -2.619431f, -1.846158f, -0.011538f,
    },
    {
        -18.840019f, +7.827467f, +38.744621f, +4.201261f, +20.023781f, +12.462806f,
        +1.490300f, +4.719649f, -0.107990f, +16.038593f, -6.264716f, -1.815752f,
        +0.693487f, +0.059705f, +0.736981f, -0.545434f, -0.192732f, -4.962089f,
        -1.655858f, +5.800905f, -0.073903f, -4.411370f, +0.367511f, +0.352521f,
    },
    {
        -19.955292f, -1.122087f, +28.098228f, -25.810837f, -1.179084f, -0.111628f,
        -0.177404f, -0.554823f, -0.187241f, +12.384982f, -0.355648f, +3.636992f,
        +3.052049f, -0.943235f, +1.910877f, -1.737679f, +0.455490f, -1.625906f,
        -2.284287f, +4.641186f, +1.770336f, -4.545582f, +1.884891f, +0.421952f,
    },
};

inline constexpr float kLatentToRgbBias[3] = {
    +145.880188f, +138.969955f, +130.376190f,
};

// Preview mode: 0 = auto (on when stderr is a non-dumb TTY), 1 = on (forced), 2 = off.
inline bool is_preview_enabled(int mode, bool is_tty, const char* term) {
  if (mode == H3_PREVIEW_ON) return true;
  if (mode == H3_PREVIEW_OFF) return false;
  if (!is_tty) return false;
  if (term && std::string_view(term) == "dumb") return false;
  return true;
}

inline bool is_preview_enabled(int mode, int fd) {
  const std::string term = os::env_var("TERM");
  return is_preview_enabled(mode, os::is_tty(fd), term.empty() ? nullptr : term.c_str());
}

inline constexpr int kMaxPreviewFrames = 8;

// Select up to `max_frames` evenly-spaced keyframe latent indices (t_lat % 5 == 0, the I-frame tokens of H3 ViT3D VAE).
inline std::vector<int> select_keyframe_indices(int video_t, int max_frames = kMaxPreviewFrames) {
  std::vector<int> all;
  if (video_t <= 0 || max_frames <= 0) return all;
  for (int t = 0; t < video_t; t += 5) all.push_back(t);
  if (all.empty()) all.push_back(0);
  if (int(all.size()) <= max_frames) return all;
  std::vector<int> out;
  out.reserve(std::size_t(max_frames));
  for (int i = 0; i < max_frames; ++i) {
    const int idx = (max_frames == 1) ? 0 : int(std::lround(double(i) * double(all.size() - 1) / double(max_frames - 1)));
    out.push_back(all[std::size_t(std::clamp(idx, 0, int(all.size()) - 1))]);
  }
  return out;
}

struct PreviewGrid {
  int rows = 15;  // terminal character rows (each row = 2 vertical pixels via half-block)
  int cols = 17;  // terminal character columns (= horizontal pixels)
  int px_h() const { return rows * 2; }
  int px_w() const { return cols; }
};

// [Agent] Size the half-block preview to match video_w:video_h (1 cell = 1x2 px), expanding up to 20x44 cells
// (44x40 TrueColor px) when terminal width/height allow, and shrinking cleanly on narrow/short terminals to never wrap.
inline PreviewGrid preview_grid(int video_w, int video_h, int term_cols = 0, int term_rows = 0) {
  constexpr int min_right = 56;
  const bool wide_term = (term_cols >= 92) && (term_rows == 0 || term_rows >= 28);
  int max_rows = wide_term ? 20 : 15;
  if (term_rows > 0) max_rows = std::clamp(std::min(max_rows, term_rows - 10), 12, 20);
  int max_cols = wide_term ? 44 : 40;
  if (term_cols > 0) {
    const int avail = term_cols - 2 - min_right;
    max_cols = (avail >= 12) ? std::min(max_cols, avail) : std::max(8, term_cols / 3);
  }

  PreviewGrid g;
  int rows = max_rows;
  int cols = std::min(17, max_cols);
  if (video_w > 0 && video_h > 0) {
    const double aspect = double(video_w) / double(video_h);
    double raw_cols = double(rows * 2) * aspect;
    if (raw_cols > double(max_cols)) {
      rows = std::clamp(int(std::lround(double(max_cols) / (2.0 * aspect))), 12, max_rows);
      raw_cols = double(rows * 2) * aspect;
    }
    cols = std::clamp(int(std::lround(raw_cols)), std::min(16, max_cols), max_cols);
  }
  g.rows = rows;
  g.cols = cols;
  return g;
}

// Projects normalized planar [24, video_h, video_w] float32 frame-0 latent into RGB24 [video_h, video_w, 3].
inline void project_latent_rgb(const float* z0, int video_h, int video_w, std::uint8_t* rgb_out) {
  const std::size_t hw = std::size_t(video_h) * std::size_t(video_w);
  for (std::size_t idx = 0; idx < hw; ++idx) {
    for (int rgb = 0; rgb < 3; ++rgb) {
      float v = kLatentToRgbBias[rgb];
      const float* row = kLatentToRgb[rgb];
      for (int c = 0; c < 24; ++c) v += row[c] * z0[std::size_t(c) * hw + idx];
      rgb_out[idx * 3 + rgb] = static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f) + 0.5f);
    }
  }
}

// Center-aligned bilinear resize of RGB24 [src_h, src_w, 3] -> [dst_h, dst_w, 3].
inline void resize_rgb(const std::uint8_t* src, int src_w, int src_h, std::uint8_t* dst, int dst_w, int dst_h) {
  if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
  for (int dy = 0; dy < dst_h; ++dy) {
    const float fy = std::clamp((float(dy) + 0.5f) * float(src_h) / float(dst_h) - 0.5f, 0.0f, float(src_h - 1));
    const int y0 = int(std::floor(fy));
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float wy = fy - float(y0);
    for (int dx = 0; dx < dst_w; ++dx) {
      const float fx = std::clamp((float(dx) + 0.5f) * float(src_w) / float(dst_w) - 0.5f, 0.0f, float(src_w - 1));
      const int x0 = int(std::floor(fx));
      const int x1 = std::min(x0 + 1, src_w - 1);
      const float wx = fx - float(x0);
      const std::uint8_t* p00 = src + (std::size_t(y0) * src_w + x0) * 3;
      const std::uint8_t* p01 = src + (std::size_t(y0) * src_w + x1) * 3;
      const std::uint8_t* p10 = src + (std::size_t(y1) * src_w + x0) * 3;
      const std::uint8_t* p11 = src + (std::size_t(y1) * src_w + x1) * 3;
      std::uint8_t* out = dst + (std::size_t(dy) * dst_w + dx) * 3;
      for (int c = 0; c < 3; ++c) {
        const float top = float(p00[c]) * (1.0f - wx) + float(p01[c]) * wx;
        const float bot = float(p10[c]) * (1.0f - wx) + float(p11[c]) * wx;
        const float val = top * (1.0f - wy) + bot * wy;
        out[c] = static_cast<std::uint8_t>(std::clamp(val, 0.0f, 255.0f) + 0.5f);
      }
    }
  }
}

// IEC 61966-2-1 sRGB -> linear-light lookup table for gamma-accurate box-filter downsampling.
inline const std::array<float, 256>& srgb_to_linear_lut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const float u = float(i) / 255.0f;
      t[std::size_t(i)] = (u <= 0.04045f) ? (u / 12.92f) : std::pow((u + 0.055f) / 1.055f, 2.4f);
    }
    return t;
  }();
  return lut;
}

inline std::uint8_t linear_to_srgb_u8(float x) {
  const float c = std::clamp(x, 0.0f, 1.0f);
  const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
  return static_cast<std::uint8_t>(std::clamp(s * 255.0f, 0.0f, 255.0f) + 0.5f);
}

// Gamma-accurate linear-light area/box-filter downsample of RGB24 [src_h, src_w, 3] -> [dst_h, dst_w, 3].
inline void downsample_rgb_box(const std::uint8_t* src, int src_w, int src_h,
                               std::uint8_t* dst, int dst_w, int dst_h) {
  if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
  if (src_w < dst_w || src_h < dst_h) {
    resize_rgb(src, src_w, src_h, dst, dst_w, dst_h);
    return;
  }
  const auto& lut = srgb_to_linear_lut();
  const double sx = double(src_w) / double(dst_w);
  const double sy = double(src_h) / double(dst_h);
  for (int dy = 0; dy < dst_h; ++dy) {
    const double y0 = double(dy) * sy;
    const double y1 = double(dy + 1) * sy;
    const int iy0 = std::max(0, int(std::floor(y0)));
    const int iy1 = std::min(src_h, int(std::ceil(y1)));
    for (int dx = 0; dx < dst_w; ++dx) {
      const double x0 = double(dx) * sx;
      const double x1 = double(dx + 1) * sx;
      const int ix0 = std::max(0, int(std::floor(x0)));
      const int ix1 = std::min(src_w, int(std::ceil(x1)));
      double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0, w_sum = 0.0;
      for (int y = iy0; y < iy1; ++y) {
        const double wy = std::min(double(y + 1), y1) - std::max(double(y), y0);
        const std::uint8_t* row = src + std::size_t(y) * std::size_t(src_w) * 3;
        double row_r = 0.0, row_g = 0.0, row_b = 0.0, row_w = 0.0;
        for (int x = ix0; x < ix1; ++x) {
          const double wx = std::min(double(x + 1), x1) - std::max(double(x), x0);
          const std::uint8_t* px = row + std::size_t(x) * 3;
          row_r += wx * double(lut[px[0]]);
          row_g += wx * double(lut[px[1]]);
          row_b += wx * double(lut[px[2]]);
          row_w += wx;
        }
        acc_r += wy * row_r;
        acc_g += wy * row_g;
        acc_b += wy * row_b;
        w_sum += wy * row_w;
      }
      const double inv = w_sum > 0.0 ? (1.0 / w_sum) : 0.0;
      std::uint8_t* out = dst + (std::size_t(dy) * std::size_t(dst_w) + std::size_t(dx)) * 3;
      out[0] = linear_to_srgb_u8(float(acc_r * inv));
      out[1] = linear_to_srgb_u8(float(acc_g * inv));
      out[2] = linear_to_srgb_u8(float(acc_b * inv));
    }
  }
}

// Quiet dark-grey checkerboard placeholder matching the exact preview footprint before step 0 completes.
inline std::vector<std::uint8_t> make_placeholder_rgb(int w, int h) {
  std::vector<std::uint8_t> rgb(std::size_t(w) * std::size_t(h) * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const bool hi = ((x + y) & 1) != 0;
      const std::size_t off = (std::size_t(y) * w + x) * 3;
      rgb[off + 0] = hi ? 31 : 21;  // lamp-850 (#1f1b18) / lamp-900 (#151210)
      rgb[off + 1] = hi ? 27 : 18;
      rgb[off + 2] = hi ? 24 : 16;
    }
  }
  return rgb;
}

// Standard RFC 4648 base64 encoder (zero dependencies) for Kitty Graphics Protocol payloads.
inline std::string base64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (!data || len == 0) return {};
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t b0 = data[i];
    const std::uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const std::uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const std::uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
    out.push_back((i + 1 < len) ? kAlphabet[(triple >> 6) & 0x3Fu] : '=');
    out.push_back((i + 2 < len) ? kAlphabet[triple & 0x3Fu] : '=');
  }
  return out;
}

inline std::string ascii_lower_copy(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
  }
  return out;
}

// Detects Kitty Graphics Protocol support (Ghostty, Kitty, WezTerm, Konsole) with TELA_PREVIEW_PROTO override.
inline bool supports_kitty_graphics(std::string_view proto, std::string_view kitty_window_id,
                                    std::string_view term_program, std::string_view term,
                                    std::string_view no_color) {
  if (!no_color.empty()) return false;
  const std::string p = ascii_lower_copy(proto);
  if (p == "ansi") return false;
  if (p == "kitty") return true;
  if (!p.empty() && p != "auto") return false;
  if (!kitty_window_id.empty()) return true;
  const std::string tp = ascii_lower_copy(term_program);
  if (tp == "ghostty" || tp == "wezterm" || tp == "kitty" || tp == "konsole") return true;
  const std::string tm = ascii_lower_copy(term);
  return tm.find("kitty") != std::string::npos || tm.find("ghostty") != std::string::npos;
}

inline bool supports_kitty_graphics() {
  return supports_kitty_graphics(os::env_var("TELA_PREVIEW_PROTO"), os::env_var("KITTY_WINDOW_ID"),
                                 os::env_var("TERM_PROGRAM"), os::env_var("TERM"), os::env_var("NO_COLOR"));
}

// Computes aspect-preserving Kitty bitmap dimensions capped at `max_edge` px (default 256: ~145 KiB RGB24, SSH-fast).
inline std::pair<int, int> kitty_preview_size(int decoded_w, int decoded_h, int max_edge = 256) {
  if (decoded_w <= 0 || decoded_h <= 0 || max_edge <= 0) return {0, 0};
  const int long_edge = std::max(decoded_w, decoded_h);
  if (long_edge <= max_edge) return {decoded_w, decoded_h};
  const double scale = double(max_edge) / double(long_edge);
  return {std::max(1, int(std::lround(double(decoded_w) * scale))),
          std::max(1, int(std::lround(double(decoded_h) * scale)))};
}

// Encodes RGB24 [h, w, 3] as chunked Kitty Graphics Protocol APC sequence (<= 4096 base64 bytes per chunk)
// over the exact cell footprint (cols x rows) at the current cursor without advancing it (C=1, q=2).
inline std::string render_kitty_image(const std::uint8_t* rgb, int w, int h, int cols, int rows) {
  if (!rgb || w <= 0 || h <= 0 || cols <= 0 || rows <= 0) return {};
  const std::string b64 = base64_encode(rgb, std::size_t(w) * std::size_t(h) * 3);
  constexpr std::size_t kChunkBytes = 4096;
  std::string out;
  out.reserve(b64.size() + (b64.size() / kChunkBytes + 2) * 48);
  for (std::size_t off = 0; off < b64.size(); off += kChunkBytes) {
    const std::size_t chunk_len = std::min(kChunkBytes, b64.size() - off);
    const int more = (off + chunk_len < b64.size()) ? 1 : 0;
    if (off == 0) {
      out += std::format("\x1b_Ga=T,f=24,s={},v={},c={},r={},C=1,q=2,m={};", w, h, cols, rows, more);
    } else {
      out += std::format("\x1b_Gm={};", more);
    }
    out.append(b64.data() + off, chunk_len);
    out += "\x1b\\";
  }
  return out;
}

// Encodes two vertical pixel rows (y0 upper, y1 lower) into one terminal row of 24-bit TrueColor half-blocks.
inline void encode_halfblock_row(const std::uint8_t* rgb, int w, int y0, int y1, std::string& out) {
  const std::uint8_t* top = rgb + std::size_t(y0) * w * 3;
  const std::uint8_t* bot = rgb + std::size_t(y1) * w * 3;
  for (int x = 0; x < w; ++x) {
    const int i = x * 3;
    out += std::format("\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m\xe2\x96\x80",
                       top[i], top[i + 1], top[i + 2], bot[i], bot[i + 1], bot[i + 2]);
  }
  out += "\x1b[0m";
}

// Feathered Sfumato ramp levels per cell: 0='·', 1='░', 2='▒', 3='▓', 4='█'.
inline std::vector<std::uint8_t> sfumato_levels(float fraction, int width = 24) {
  std::vector<std::uint8_t> lv(std::size_t(std::max(0, width)), 0);
  if (width <= 0) return lv;
  const float f = std::clamp(fraction, 0.0f, 1.0f);
  if (f <= 0.0001f) return lv;
  if (f >= 0.9999f) {
    std::fill(lv.begin(), lv.end(), std::uint8_t(4));
    return lv;
  }
  const float lead = f * float(width);
  for (int i = 0; i < width; ++i) {
    const float d = lead - float(i) - 0.5f;
    if (d > 1.5f) lv[i] = 4;
    else if (d > 0.5f) lv[i] = 3;
    else if (d > -0.5f) lv[i] = 2;
    else if (d > -1.5f) lv[i] = 1;
    else lv[i] = 0;
  }
  return lv;
}

inline std::vector<std::uint8_t> sfumato_encode_levels(int width, double elapsed_s) {
  std::vector<std::uint8_t> lv(std::size_t(std::max(0, width)), 0);
  if (width <= 0) return lv;
  // Smooth ping-pong Sfumato scanner across [0, width-1] so long cold loads visibly breathe without stalling.
  const double span = double(std::max(1, width - 1));
  const double phase = std::fmod(std::max(0.0, elapsed_s) * 10.0, 2.0 * span);
  const double center = (phase <= span) ? phase : (2.0 * span - phase);
  for (int i = 0; i < width; ++i) {
    const double d = std::abs(double(i) - center);
    if (d < 1.2) lv[i] = 4;
    else if (d < 2.4) lv[i] = 3;
    else if (d < 3.6) lv[i] = 2;
    else if (d < 4.8) lv[i] = 1;
    else lv[i] = 0;
  }
  return lv;
}

inline constexpr std::array<std::string_view, 5> kSfumatoGlyphs = {
    "\xc2\xb7", "\xe2\x96\x91", "\xe2\x96\x92", "\xe2\x96\x93", "\xe2\x96\x88",
};

inline std::string sfumato_glyphs(const std::vector<std::uint8_t>& levels) {
  std::string out;
  out.reserve(levels.size() * 3);
  for (std::uint8_t lv : levels) out += kSfumatoGlyphs[std::min<std::size_t>(lv, 4)];
  return out;
}

// Official pure warm-monochrome Sfumato 4-cell shade mark (tokens.css): ZERO cinnabar red.
inline std::string sfumato_mark() {
  return "\x1b[38;2;132;127;122m\xe2\x96\x91"
         "\x1b[38;2;163;157;152m\xe2\x96\x92"
         "\x1b[38;2;200;195;189m\xe2\x96\x93"
         "\x1b[38;2;244;239;231m\xe2\x96\x88\x1b[0m";
}

inline std::string sfumato_bar_from_levels(const std::vector<std::uint8_t>& levels) {
  // Exact Sfumato warm monochrome tokens: smoke-700, smoke-600, smoke-500, smoke-300, bone-100.
  static constexpr std::array<std::string_view, 5> tones = {
      "\x1b[38;2;57;52;49m",     // #393431 smoke-700
      "\x1b[38;2;89;84;80m",     // #595450 smoke-600
      "\x1b[38;2;132;127;122m",  // #847f7a smoke-500
      "\x1b[38;2;200;195;189m",  // #c8c3bd smoke-300
      "\x1b[38;2;244;239;231m",  // #f4efe7 bone-100
  };
  std::string out;
  out.reserve(levels.size() * 24 + 8);
  int prev = -1;
  for (std::uint8_t raw : levels) {
    const int lv = std::min<int>(raw, 4);
    if (lv != prev) {
      out += tones[lv];
      prev = lv;
    }
    out += kSfumatoGlyphs[lv];
  }
  out += "\x1b[0m";
  return out;
}

inline std::string sfumato_bar(float fraction, int width = 24) {
  return sfumato_bar_from_levels(sfumato_levels(fraction, width));
}

// Exact MiniMax-H3 effective step TOPS (50 blocks: W4A4 linear GEMMs 1,168 TOPs + Attention 1,317 TOPs dense / scaled by Spark topk).
inline double effective_tops(int packed_rows, double step_ms, bool is_dense_step = false, float spark_topk = 0.2f) {
  if (packed_rows <= 0 || step_ms <= 0.0) return 0.0;
  const double ratio = double(packed_rows) / 30310.0;
  const double linear_tops = 1168.0 * ratio;
  const double attn_frac = is_dense_step ? 1.0 : std::clamp(0.04 + double(spark_topk), 0.05, 1.0);
  const double attn_tops = 1317.0 * ratio * ratio * attn_frac;
  return (linear_tops + attn_tops) / (step_ms / 1000.0);
}

// Weighted progress fraction across steps accounting for Dense steps (0..1 = 1.5x work) vs Spark steps (2..N-1 = 1.0x).
inline float weighted_step_fraction(int step, int steps, int block, int blocks, bool is_spark) {
  if (steps <= 0) return 0.0f;
  const double blk_f = std::clamp(double(block) / double(std::max(1, blocks)), 0.0, 1.0);
  auto w = [&](int st) { return (is_spark && st < 2) ? 1.5 : 1.0; };
  double total = 0.0, done = 0.0;
  for (int st = 0; st < steps; ++st) {
    const double wt = w(st);
    total += wt;
    if (st < step) done += wt;
    else if (st == step) done += wt * blk_f;
  }
  return float(std::clamp(done / std::max(1e-6, total), 0.0, 1.0));
}

// Clips an ANSI-coloured UTF-8 line to at most max_cols visible terminal columns (assuming 1 col/codepoint).
inline std::string clip_ansi(std::string_view text, int max_cols) {
  if (max_cols <= 0) return {};
  std::string out;
  out.reserve(text.size() + 8);
  int cols = 0;
  bool clipped = false;
  for (std::size_t i = 0; i < text.size();) {
    if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
      const std::size_t start = i;
      i += 2;
      while (i < text.size() && !(text[i] >= '@' && text[i] <= '~')) ++i;
      if (i < text.size()) ++i;
      out.append(text.substr(start, i - start));
      continue;
    }
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    std::size_t len = 1;
    if ((lead & 0xE0) == 0xC0) len = 2;
    else if ((lead & 0xF0) == 0xE0) len = 3;
    else if ((lead & 0xF8) == 0xF0) len = 4;
    if (i + len > text.size()) len = text.size() - i;
    if (cols >= max_cols) {
      clipped = true;
      break;
    }
    out.append(text.substr(i, len));
    i += len;
    ++cols;
  }
  if (clipped) out += "\x1b[0m";
  return out;
}

enum class HudPhase : std::uint8_t { calibrate, encode, sample, decode, done };

struct HudSnapshot {
  HudPhase phase = HudPhase::encode;
  std::string calibrate_label;
  std::string output_name = "out.mp4";
  std::string gpu_name = "GPU";
  std::string quant = "W4A4";
  int cc = 0;
  int frames = 0, width = 0, height = 0;
  int step = 0, steps = 6;       // 0-based active step (or completed steps)
  int block = 0, blocks = 50;    // 0..blocks completed in active step
  int packed_rows = 0;
  int resident_blocks = 50, total_blocks = 50;
  bool is_spark = true;
  float spark_topk = 0.2f;
  bool has_encode = true;
  bool has_decode = true;
  std::size_t vram_used_bytes = 0;
  std::size_t vram_total_bytes = 0;
  std::size_t vram_budget_bytes = 0;
  std::size_t stream_bytes = 0;
  double elapsed_s = 0.0;
  double stage_elapsed_s = 0.0;
  double last_step_ms = 0.0;
  int last_step_idx = -1;
  double encode_ms = -1.0;
  double dit_ms = -1.0;
  double decode_ms = -1.0;
};

// Single-line in-place W4A4 calibration bar (`H3_STAGE_CALIBRATE`) in warm monochrome Sfumato tokens.
inline std::string format_calibrate_line(int block, int blocks, double elapsed_s, std::string_view label = {},
                                         bool is_colour = true, int width = 24) {
  const int total = std::max(1, blocks);
  const int done = std::clamp(block, 0, total);
  const float frac = float(done) / float(total);
  std::string eta_part;
  if (done > 0 && done < total && elapsed_s > 0.05) {
    const double eta_s = std::max(elapsed_s, elapsed_s / double(frac));
    eta_part = std::format(" / ~{:.0f} s", eta_s);
  }
  if (!is_colour) {
    std::string plain = std::format(".:=# calibrate  {}/{} blocks | {:.1f} s{}", done, total, elapsed_s, eta_part);
    if (!label.empty()) plain += std::format(" | {}", label);
    else if (done >= total) plain += " | cached";
    return plain;
  }
  constexpr std::string_view c_pri = "\x1b[38;2;244;239;231m";  // bone-100
  constexpr std::string_view c_mid = "\x1b[38;2;200;195;189m";  // smoke-300
  constexpr std::string_view c_lbl = "\x1b[38;2;132;127;122m";  // smoke-500
  constexpr std::string_view c_dim = "\x1b[38;2;89;84;80m";     // smoke-600
  constexpr std::string_view c_rst = "\x1b[0m";
  const std::string bar = sfumato_bar(frac, width);
  std::string out = std::format("{} {}calibrate{}  {}   {}{}/{}{} {}blocks{} {}\xc2\xb7{} {}{:.1f} s{}{}{}{}",
                                sfumato_mark(), c_pri, c_rst, bar,
                                c_pri, done, total, c_rst, c_lbl, c_rst, c_dim, c_rst,
                                c_pri, elapsed_s, c_rst, c_lbl, eta_part, c_rst);
  if (!label.empty()) {
    out += std::format(" {}\xc2\xb7{} {}{}{}", c_dim, c_rst, c_mid, label, c_rst);
  } else if (done >= total) {
    out += std::format(" {}\xc2\xb7{} {}cached{}", c_dim, c_rst, c_mid, c_rst);
  }
  return out;
}

// Formats the 5 right-side quiet warm-monochrome Sfumato HUD lines (zero boxes/chrome/cinnabar).
inline std::array<std::string, 5> format_hud_lines(const HudSnapshot& s) {
  constexpr std::string_view c_hi = "\x1b[1;38;2;244;239;231m";  // bold bone-100 #f4efe7
  constexpr std::string_view c_pri = "\x1b[38;2;244;239;231m";   // bone-100 #f4efe7
  constexpr std::string_view c_mid = "\x1b[38;2;200;195;189m";   // smoke-300 #c8c3bd
  constexpr std::string_view c_lbl = "\x1b[38;2;132;127;122m";   // smoke-500 #847f7a
  constexpr std::string_view c_dim = "\x1b[38;2;89;84;80m";      // smoke-600 #595450
  constexpr std::string_view c_rst = "\x1b[0m";
  const std::string sep = std::format(" {}\xc2\xb7{} ", c_dim, c_rst);

  const double mp = (s.width > 0 && s.height > 0) ? (double(s.width) * double(s.height) / (1024.0 * 1024.0)) : 0.0;
  std::string line1 = std::format("{} {}tela{}  {}{:.2f} MP{}{}{}f{}{}{} (sm_{}){}{}{}{}",
                                  sfumato_mark(), c_hi, c_rst, c_mid, mp, sep, c_mid, s.frames, sep,
                                  c_mid, s.gpu_name, s.cc, sep, c_mid, s.quant, c_rst);

  // Line 2: stage label + 24-cell warm Sfumato ramp + elapsed / ETA
  std::string stage_lbl;
  std::string bar;
  std::string timing;
  if (s.phase == HudPhase::calibrate) {
    const int total = std::max(1, s.blocks);
    const int done = std::clamp(s.block, 0, total);
    const float frac = float(done) / float(total);
    stage_lbl = std::format("{:<10}", "calibrate");
    bar = sfumato_bar(frac, 24);
    if (done > 0 && done < total && s.stage_elapsed_s > 0.05) {
      const double eta_s = std::max(s.stage_elapsed_s, s.stage_elapsed_s / double(frac));
      timing = std::format("{}{}/{}{} {}{:.1f} s / ~{:.0f} s{}", c_pri, done, total, c_rst,
                           c_lbl, s.stage_elapsed_s, eta_s, c_rst);
    } else {
      timing = std::format("{}{}/{}{} {}{:.1f} s{}", c_pri, done, total, c_rst, c_lbl, s.stage_elapsed_s, c_rst);
    }
  } else if (s.phase == HudPhase::encode) {
    stage_lbl = std::format("{:<10}", "encode");
    bar = sfumato_bar_from_levels(sfumato_encode_levels(24, s.stage_elapsed_s));
    timing = std::format("{}{:5.1f} s{}", c_pri, s.elapsed_s, c_rst);
  } else if (s.phase == HudPhase::sample) {
    const int disp_step = std::clamp(s.step + 1, 1, std::max(1, s.steps));
    stage_lbl = std::format("{:<10}", std::format("step {}/{}", disp_step, std::max(1, s.steps)));
    const float raw_frac = weighted_step_fraction(s.step, s.steps, s.block, s.blocks, s.is_spark);
    const float frac = std::clamp(raw_frac, 0.0f, s.has_decode ? 0.92f : 1.0f);
    bar = sfumato_bar(frac, 24);
    double eta_s = 0.0;
    if (raw_frac >= 0.05f && s.stage_elapsed_s > 0.1) {
      const double dit_est = s.stage_elapsed_s / double(raw_frac);
      const double enc_s = s.encode_ms >= 0.0 ? s.encode_ms / 1000.0 : 0.0;
      const double dec_est = s.has_decode ? std::max(1.0, dit_est * 0.06) : 0.0;
      eta_s = std::max(s.elapsed_s, enc_s + dit_est + dec_est);
    }
    if (eta_s > 0.0) {
      timing = std::format("{}{:5.1f} s{} {}/ ~{:.0f} s{}", c_pri, s.elapsed_s, c_rst, c_lbl, eta_s, c_rst);
    } else {
      timing = std::format("{}{:5.1f} s{}", c_pri, s.elapsed_s, c_rst);
    }
  } else if (s.phase == HudPhase::decode) {
    stage_lbl = std::format("{:<10}", "decode");
    const float frac = 0.90f + 0.07f * (1.0f - std::exp(-float(s.stage_elapsed_s) / 1.5f));
    bar = sfumato_bar(frac, 24);
    timing = std::format("{}{:5.1f} s{}", c_pri, s.elapsed_s, c_rst);
  } else {
    stage_lbl = std::format("{:<10}", std::format("done {}/{}", std::max(1, s.steps), std::max(1, s.steps)));
    bar = sfumato_bar(1.0f, 24);
    timing = std::format("{}{:5.1f} s{}", c_pri, s.elapsed_s, c_rst);
  }
  std::string line2 = std::format("{}{}{} {}   {}", c_pri, stage_lbl, c_rst, bar, timing);

  // Line 3: live VRAM + residency + ring status
  constexpr double gib = 1024.0 * 1024.0 * 1024.0;
  const double used_gb = double(s.vram_used_bytes) / gib;
  const double cap_gb = double(s.vram_budget_bytes > 0 ? s.vram_budget_bytes : s.vram_total_bytes) / gib;
  std::string ring_text;
  if (s.resident_blocks >= s.total_blocks) {
    ring_text = "ring idle";
  } else if (s.last_step_ms > 0.0 && s.stream_bytes > 0) {
    const double gbps = (double(s.stream_bytes) / 1e9) / (s.last_step_ms / 1000.0);
    ring_text = std::format("ring {:.1f} GB/s", gbps);
  } else {
    ring_text = "ring active";
  }
  std::string line3 = std::format("{}{:<10}{} {}{:.1f} / {:.1f} GB{}{}{}/{} res{}{}{}{}",
                                  c_lbl, "vram", c_rst, c_pri, used_gb, cap_gb, sep,
                                  c_mid, s.resident_blocks, s.total_blocks, sep, c_lbl, ring_text, c_rst);

  // Line 4: live attention mode (dense on steps 1..2, spark on steps 3..6) + live s/step + exact effective step TOPS
  const bool active_dense = !s.is_spark || (s.phase == HudPhase::sample && s.step < 2);
  const std::string attn_text = active_dense ? "dense" : std::format("spark {:.0f}%", s.spark_topk * 100.0f);
  const std::string step_text = s.last_step_ms > 0.0 ? std::format("{:.1f} s/step", s.last_step_ms / 1000.0) : "-- s/step";
  const bool last_was_dense = !s.is_spark || (s.last_step_idx >= 0 && s.last_step_idx < 2);
  const double tops = effective_tops(s.packed_rows, s.last_step_ms, last_was_dense, s.spark_topk);
  const std::string tops_text = tops > 0.0 ? std::format("{:.0f} TOPS", tops) : "-- TOPS";
  std::string line4 = std::format("{}{:<10}{} {}{}{}{}{}{}{}{}{}",
                                  c_lbl, "compute", c_rst, c_pri, attn_text, sep, c_mid, step_text, sep, c_pri, tops_text, c_rst);

  // Line 5: output filename + stage timings (smooth live dit timer while sampling)
  auto fmt_stage = [](double ms) -> std::string {
    return ms >= 0.0 ? std::format("{:.1f} s", ms / 1000.0) : "--";
  };
  const double live_dit_ms = (s.phase == HudPhase::sample) ? s.stage_elapsed_s * 1000.0 : s.dit_ms;
  const std::string_view arrow = (s.phase == HudPhase::done) ? "\xe2\x9c\x93" : "\xe2\x86\x92";
  std::string line5 = std::format("{}{} {}{}  {}(enc {} \xc2\xb7 dit {} \xc2\xb7 dec {}){}",
                                  c_pri, arrow, s.output_name, c_rst, c_lbl,
                                  fmt_stage(s.encode_ms), fmt_stage(live_dit_ms), fmt_stage(s.decode_ms), c_rst);

  return {std::move(line1), std::move(line2), std::move(line3), std::move(line4), std::move(line5)};
}

// Formats the full frameless HUD block (rows lines, each ending with \x1b[K\n).
inline std::string format_hud(const HudSnapshot& s, const std::uint8_t* preview_rgb,
                              int preview_rows, int preview_cols, int term_cols = 0, bool is_redraw = false) {
  const std::array<std::string, 5> right = format_hud_lines(s);
  const int top_pad = std::max(0, (preview_rows - 9) / 2);
  const int max_right = term_cols > 0 ? std::max(0, term_cols - preview_cols - 2) : 0;

  std::string out;
  out.reserve(std::size_t(preview_rows) * (std::size_t(preview_cols) * 42 + 128));
  if (is_redraw) {
    out += std::format("\x1b[{}A\r", preview_rows);
  } else {
    out += "\x1b[?25l";
  }
  for (int r = 0; r < preview_rows; ++r) {
    encode_halfblock_row(preview_rgb, preview_cols, r * 2, r * 2 + 1, out);
    const int rel = r - top_pad;
    if (rel >= 0 && rel < 9 && (rel % 2 == 0)) {
      const int idx = rel / 2;
      if (term_cols <= 0 || max_right > 0) {
        out += "  ";
        out += (term_cols > 0) ? clip_ansi(right[idx], max_right) : right[idx];
      }
    }
    out += "\x1b[K\n";
  }
  return out;
}

// Live CLI preview HUD controller: async GPU block ticks (cudaLaunchHostFunc), pinned frame-0 D2H copy,
// off-thread RGB/ANSI formatting, atomic stderr writes, stderr noise suppression, and RAII cursor/signal restore.
// Installs immediate async-signal-safe SIGINT/SIGTERM handler at CLI startup (restores cursor + _exit(128+sig)).
void install_cli_signal_handlers();

class PreviewHud {
 public:
  explicit PreviewHud(std::string output_name);
  ~PreviewHud();
  PreviewHud(const PreviewHud&) = delete;
  PreviewHud& operator=(const PreviewHud&) = delete;

  void set_output_name(std::string output_name);
  void finish();
  static void callback(void* ctx, const h3_progress_event* event);

 private:
  struct BlockTick {
    PreviewHud* hud = nullptr;
    int step = 0;
    int steps = 6;
    int block = 0;
    int blocks = 50;
  };
  struct StepReady {
    PreviewHud* hud = nullptr;
    int buf_idx = 0;
    int step = 0;
    int steps = 6;
    int num_frames = 1;
    int video_h = 0;
    int video_w = 0;
    double step_ms = 0.0;
    double dit_ms = -1.0;
  };

  void on_event(const h3_progress_event& ev);
  void on_block_host(const BlockTick& tick);
  void on_step_ready_host(const StepReady& ready);
  void ensure_buffers(int video_h, int video_w, int num_frames = kMaxPreviewFrames);
  void refresh_vram();
  void start_worker();
  void stop_worker();
  void worker_loop();
  void write_tty(std::string_view data);
  void restore_terminal();

  std::mutex mu_;
  std::condition_variable cv_;
  std::thread worker_;
  bool running_ = false;
  bool dirty_ = false;
  bool is_finished_ = false;
  bool has_drawn_ = false;
  bool has_cal_line_ = false;

  int saved_stderr_fd_ = -1;
  std::FILE* tty_ = nullptr;
  int term_cols_ = 80;
  int term_rows_ = 0;
  bool has_grid_ = false;
  void* last_stream_ = nullptr;
  bool has_stream_work_ = false;

  HudSnapshot snap_;
  PreviewGrid grid_;
  std::chrono::steady_clock::time_point render_t0_{};
  std::chrono::steady_clock::time_point stage_t0_{};

  // Reusable double-buffered pinned host memory for frame-0 latent D2H copy (0 allocations in step loop).
  float* pinned_z0_[2] = {nullptr, nullptr};
  std::size_t pinned_floats_ = 0;
  int active_buf_ = 0;
  int next_write_buf_ = 1;
  bool has_latent_ = false;
  bool latent_dirty_ = false;
  int latent_h_ = 0, latent_w_ = 0, latent_frames_ = 0;

  std::vector<std::uint8_t> preview_rgb_;
  std::vector<std::uint8_t> decoded_preview_rgb_;
  bool has_decoded_rgb_ = false;
  bool kitty_enabled_ = false;
  std::string kitty_apc_;
  std::vector<std::vector<std::uint8_t>> preview_frames_;
  std::size_t anim_idx_ = 0;
  std::chrono::steady_clock::time_point last_anim_t_{};

};

}  // namespace h3::cli
