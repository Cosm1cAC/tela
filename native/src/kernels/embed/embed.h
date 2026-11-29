// The DiT's edges: latent rows in, the RoPE table, the timestep curve, the final layer and latent rows out.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::embed {

// The model's input, as the reference feeds it: the latent rounded to BF16 (apply_model's cast), then patchified.
// Video latent [24, t, h, w] → rows [t * h/2 * w/2, 96] (patchify_video order).
void patchify(const float* latent, int t, int h, int w, float* rows, cudaStream_t stream);
// Audio latent [32, 2, a] → rows [2a, 32] = bf16(bf16(latent) · bf16(scale)), channel-major (pack_audio; scale = the
// audio carry, multiplied in BF16 as the reference's forward).
void pack_audio(const float* latent, int a, float scale, float* rows, cudaStream_t stream);

// y [n, 5376] = bf16(rows · Wᵀ + b) in FP32 (the patch projections are the checkpoint's FP32 island; W stored BF16; b
// rounded to BF16 first, as the reference holds it).
void project(const float* rows, int n, int k, const __nv_bfloat16* w, const float* b, __nv_bfloat16* y,
             cudaStream_t stream);

// RoPE rotation table [rows, 48, 2, 2] BF16 from positions FP64 [rows, 3] in engine row order (MiniMaxH3Model.rope_freqs
// + rope_rotation_table: FP32 angles and cos/sin, then BF16).
void build_rope(const double* positions, int rows, const float* inv_freq, __nv_bfloat16* out, cudaStream_t stream);

// Curve rows [n, 8]: lerp in the FP32 table [1025, 8] at t clamped to [0, 1] (_time_embedding, curve form).
void sample_curve(const float* table, const float* t, int n, float* out, cudaStream_t stream);

// Final layer on n rows read with one modulation row: RMSNorm, FP32 modulation, head → y FP32 [n, outputs].
void run_head(const __nv_bfloat16* x, int n, const __nv_bfloat16* norm_weight, float eps, const float* shift,
              const float* scale, const __nv_bfloat16* w, const float* b, int outputs, float* y, cudaStream_t stream);
// The denoised video latent from the head's rows [t * h/2 * w/2, 96]: out [24, t, h, w] = x + sigma · bf16(unpatchify(rows)),
// calculate_denoised on the model output, which the reference rounds to BF16 (its output dtype) before the sampler.
void denoise(const float* rows, int t, int h, int w, const float* x, float sigma, float* out,
             cudaStream_t stream);
// [Agent] The denoised audio latent in carried space from audio_head rows [2 * audio_t, 32]: implements MiniMaxH3Model
// FLOW_AV carried-velocity transform and CONST calculate_denoised (matches video denoise when audio_scale == 1).
void denoise_audio(const float* rows, int audio_t, const float* x_audio, float sigma_v, float sigma_a,
                   float audio_scale, float* out, cudaStream_t stream);

}  // namespace h3::embed
