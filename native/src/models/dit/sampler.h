// Sampler extensions: FlowMatch Euler, Classifier-Free Guidance, pi-H3 DWD capture, and overlapping MultiDiffusion.
#pragma once

#include "models/dit/dwd_head.h"
#include "models/dit/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace h3::model {

enum class StepKind : std::uint8_t { lcm, euler, piflow };

int noise_count_for(StepKind kind, int steps);

// Optional final-step hidden-state capture for Lakonik/pi-H3 SolH3DWDHead.
struct DwdCapture {
  __nv_bfloat16* video_h = nullptr;  // device [video_rows, hidden]
  float* t_emb = nullptr;            // device [curve_dim]
};

// Optional extra controls for render_ext() (Euler/piFlow override, CFG negative prompt, DWD head decode).
struct RenderExtra {
  std::optional<StepKind> step_override;
  std::span<const __nv_bfloat16> text_uncond;
  const layout::Layout* layout_uncond = nullptr;
  float cfg_scale = 0.f;  // <= 1.0 disables CFG (zero overhead)
  const SolH3DWDHead* dwd_head = nullptr;
  std::filesystem::path dwd_adapter;
  DwdOutput* dwd_out = nullptr;
};

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream);

// FlowMatch Euler step: x = x + (sigma_next - sigma) * (x - denoised) / sigma (or denoised when sigma_next <= 0).
void step_euler(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
                cudaStream_t stream);

// Classifier-Free Guidance: cond[i] = uncond[i] + cfg_scale * (cond[i] - uncond[i]).
void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

Result render_ext(Model& model, const Request& request, const plan::Settings& attention, const RenderExtra& extra,
                  cudaStream_t stream);

// One temporal context window handed from engine::pack_windows to model::render_windowed.
struct ContextWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  int video_begin = 0, video_len = 0;
  int audio_begin = 0, audio_len = 0;
  std::vector<float> video_weights;  // [video_len]
  std::vector<float> audio_weights;  // [audio_len]
  std::vector<__nv_bfloat16> text;   // optional per-window prompt states [win_text_rows * text_dim]; empty = use base.text
  int pin_video_t = 0;               // >0: sequential overlap pinning (pin [0, pin_video_t) to prev window's prediction)
  int pin_audio_t = 0;               // >0: sequential audio overlap pinning when audio is generated
};

// Build a single-window Request template suitable for prepare(model, win, ...) so model.arena sizes strictly O(1).
Request make_window_request(const Request& base, const ContextWindow& win);
Request make_window_request(const Request& base, std::span<const ContextWindow> windows);

// Run per-step overlapping MultiDiffusion across `windows` using the single-window arena prepared for `windows[0]`.
Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream);

}  // namespace h3::model
