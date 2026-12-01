// Context-window planning and multi-window packing for long-video MultiDiffusion on MiniMax-H3's 5k+2 temporal grid.
#pragma once

#include "engine/stages.h"

#include <cstddef>
#include <vector>

namespace h3::engine {

// One phase-aligned temporal context window over the full video and audio latent grids.
struct Window {
  int video_begin = 0;      // start latent token (always a multiple of 5 so (1,4,4,4,4) phase stays exact)
  int video_len = 0;        // latent tokens in this window (always 5j + 2)
  int audio_begin = 0;      // start target audio tick
  int audio_len = 0;        // target audio ticks in this window (constant across all windows)
  int ref_audio_begin = 0;  // start reference audio tick
  int ref_audio_len = 0;    // reference audio ticks in this window (constant across all windows)
  double time_origin = 0.0; // global temporal RoPE shift in 40 Hz ticks: time_span(video_begin)
  std::vector<float> video_weights;  // [video_len]: pyramid fusion weight per latent frame
  std::vector<float> audio_weights;  // [audio_len]: pyramid fusion weight per audio tick
};

struct WindowPlan {
  int window_t = 0;   // latent tokens per window (5j + 2)
  int stride_t = 0;   // nominal stride between adjacent windows (multiple of 5, ideally 15)
  int overlap_t = 0;  // nominal overlap (window_t - stride_t)
  bool auto_windowed = false;              // true if auto-mode fell back to MultiDiffusion because single-pass did not fit
  std::size_t est_single_pass_bytes = 0;   // estimated single-pass DiT VRAM requirement (arena + streaming overhead)
  std::vector<Window> windows;

  bool is_windowed() const { return windows.size() > 1; }
};

struct PackedWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  std::vector<__nv_bfloat16> text;  // optional per-window prompt states (empty = use base_request.text)
  int video_t = 0;
  int audio_t = 0;
};

struct WindowPackContext {
  model::Request base_request;        // global x0, noise, clean, mask, step_noise, sigmas, text
  std::vector<PackedWindow> windows;  // one per Window in WindowPlan (identical layout row count)
};

// Snap a requested frame count to a valid MiniMax-H3 latent token count W = 5j + 2 (minimum W = 12 => 39 frames).
int snap_window_tokens(int frames);
// Convert a valid MiniMax-H3 latent token count (5j + 2) to pixel frames (17j + 5) and 40 Hz audio ticks.
int window_pixel_frames(int latent_t);
int window_audio_ticks(int latent_t);
// Normalized Pyramid triangular fusion weights on [0, len), clamped to 1.0 at clip start (is_first) and end (is_last).
std::vector<float> pyramid_weights(int len, bool is_first, bool is_last);

// Build a phase-aligned context window plan. Returns a single-window plan (is_windowed() == false) when total_video_t
// fits without windowing (bypass path).
WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, std::size_t effective_vram_budget,
                        int video_h, int video_w);

// Split a timed H3 prompt (`(at X.X s)` anchors) or ` | `-delimited prompt into per-window prompts aligned to `plan`.
// Returns empty vector when the prompt has no timed beats or ` | ` delimiters (caller reuses the single global prompt).
std::vector<std::string> split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan);

// Pack global latents and per-window condition slices + RoPE layouts sharing one set of pre-augmented references.
WindowPackContext pack_windows(const Encoded& encoded, const h3_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts = {});

// Build the unconditional layout matching a packed conditional layout, swapping only the text segment & cursor offset.
layout::Layout pack_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg);

}  // namespace h3::engine
