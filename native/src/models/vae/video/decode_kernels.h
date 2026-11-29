// Internal CUDA kernel launch wrappers and architecture constants for the video VAE ViT3D decoder.
#pragma once

#include "models/vae/video/config.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::vae {

inline constexpr int k_dec_layers = 36, k_dec_heads = 32, k_dec_head_dim = 64;
inline constexpr int k_dec_dim = k_dec_heads * k_dec_head_dim;       // 2048
inline constexpr int k_dec_qkv_dim = k_dec_dim * 3;                  // 6144
inline constexpr int k_dec_ff_dim = k_dec_dim * 4;                   // 8192
inline constexpr int k_dec_ff_w1_dim = k_dec_ff_dim * 2;             // 16384
inline constexpr int k_dec_proj_out_dim = k_rgb_channels * k_vae_ratio_t * k_vae_ratio * k_vae_ratio;  // 3072
inline constexpr int k_dec_reg_tokens = 4, k_dec_suffix_tokens = k_dec_reg_tokens + 1;
inline constexpr int k_dec_rope_pairs = 24;
inline constexpr float k_dec_rope_theta = 100.f, k_dec_eps = 1e-5f;

struct StaticWeights {
  float *post_q_w = nullptr, *post_q_b = nullptr;
  float *x_emb_w = nullptr, *x_emb_b = nullptr, *reg_tokens = nullptr;
  float *norm_out_w = nullptr, *norm_out_b = nullptr, *proj_out_b = nullptr;
  __half* proj_out_w = nullptr;
  float *norm1 = nullptr, *norm2 = nullptr, *scale1 = nullptr, *scale2 = nullptr;
};

void launch_build_rope(int B, int T, int H, int W, float2* rope, std::int32_t* segs, cudaStream_t stream);
void launch_embed_norm0_quant(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                              const StaticWeights& sw, __half* x_out, std::int8_t* q_codes, float* q_scale,
                              cudaStream_t stream);
void launch_add_scaled_norm_quant(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                  const float* next_norm, std::int8_t* q_codes, float* q_scale, cudaStream_t stream);

// [Agent] W4A4 (group 64 or 128, rank 0) decoder kernels matching kernels/linear/int4.cu Walsh-Hadamard & nibble layout.
void launch_quantize_weight_w4a4(const float* w_f32, int rows, int cols, int group, std::uint8_t* q_out,
                                 __half* s_out_gn, cudaStream_t stream);
void launch_embed_norm0_quant_int4(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                                   const StaticWeights& sw, int group, __half* x_out, std::uint8_t* q_codes,
                                   __half* q_scale_gn, int scale_stride, cudaStream_t stream);
void launch_add_scaled_norm_quant_int4(int rows, int group, __half* x, const __nv_bfloat16* y, const float* scale,
                                       const float* next_norm, std::uint8_t* q_codes, __half* q_scale_gn,
                                       int scale_stride, cudaStream_t stream);
void launch_quantize_bf16_int4(const __nv_bfloat16* x, int rows, int cols, int group, std::uint8_t* q_codes,
                               __half* q_scale_gn, int scale_stride, cudaStream_t stream);
void launch_swiglu_quant_bf16_int4(const __nv_bfloat16* x_w1, int rows, int half_cols, int group, std::uint8_t* q_codes,
                                   __half* q_scale_gn, int scale_stride, cudaStream_t stream);

// [Agent] Quantized D=64 decoder FlashAttention: single-pass RMSNorm + 3D RoPE + INT8 Q/K + V^T (FP8 E4M3 on sm_89+,
// INT8 u8xs8 on sm_86), runtime-dispatched by compute capability.
std::size_t dec_attn_workspace_bytes(int B, int S);
// [Agent] Optional TileShare gather map for prepare_qkv: maps local (b, r_seg) directly to compact shared QKV rows.
struct TileShareGather {
  const int* tile_yx = nullptr;
  const int* owned_counts = nullptr;
  const std::int16_t* owned_lyx = nullptr;
  int max_owned = 0;
  int tile_offset = 0;
  int T = 0, h_lat = 0, w_lat = 0, th_lat = 0, tw_lat = 0;
};

// [Agent] One covering tile contribution to a unique global spatial patch (y, x) for lock-free TileShare blending.
struct alignas(8) TileCover {
  std::int16_t tile;
  std::int16_t local_yx;
  float weight;
};

void launch_dec_attend_quant(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                             __nv_bfloat16* out, cudaStream_t stream, int t_win = 0,
                             std::uint8_t* q_out = nullptr, __half* s_out = nullptr, int s_out_stride = 0,
                             TileShareGather gather = {});

// [Agent] Fused W4A4 (group=128, rank=0) w1 GEMM + bias + SwiGLU + Walsh-Hadamard H_128 + INT4 quantize for w2,
// eliminating the [M, 16384] BF16 intermediate write/read and standalone swiglu_quant launch.
// [Agent] Fused W4A4 (group=128 input -> group=64 output, rank=0) 128x128x128 3-stage w1 GEMM + bias + SwiGLU +
// Walsh-Hadamard H_64 + INT4 quantize for w2 (zero HBM intermediate, 4 warps = 255 regs/thread -> 0 spills).
void launch_dec_w4a4_swiglu_quant(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                                  const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                                  int M, int N_half, int K, std::uint8_t* q_out, __half* s_out, int s_out_stride,
                                  cudaStream_t stream);

// [Agent] Fused W4A4 (group 64 or 128, rank 0) GEMM + bias + scaled residual add directly into FP16 x
// (x[r,c] = fp16(x[r,c] + (y[r,c] + bias[c]) * scale[c])), eliminating [M, 2048] BF16 HBM roundtrips for out & w2.
void launch_dec_w4a4_res(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                         const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                         const float* scale, int M, int N, int K, int group, __half* x_inout, cudaStream_t stream);

// [Agent] Read-only FP16 x -> RMSNorm -> Walsh-Hadamard H_128 -> packed INT4 + transposed FP16 scales.
void launch_rms_norm_quant_int4(int rows, int group, const __half* x, const float* norm_w,
                                std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride, cudaStream_t stream);

// [Agent] GPU latent denormalization + tile extraction directly into dev_z (eliminates CPU denorm/pack + H2D stalls).
void launch_denorm_pack_tiles(const float* latent, const float* mean, const float* stdv,
                              const int* tile_yx, int B, int t_src, int t0_lat, int ct,
                              int h_lat, int w_lat, int th_lat, int tw_lat, float* dev_z, cudaStream_t stream);
void launch_layernorm_patches(const __half* x, int total_patches, int num_patches, int rows_per_tile,
                              const float* weight, const float* bias, __half* out, cudaStream_t stream);
void launch_unpatchify_kept(const float* proj, const float* bias, const int* kept_frames, int kept_count, int n_tiles,
                            int T, int H, int W, __half* out, cudaStream_t stream, int t_off = 0, int t_cnt = 0);
void launch_tileshare_blend_x_norm_quant_int4(const __half* x_tile, const int* ts_offsets, const TileCover* ts_covers,
                                              int tg, int B, int T, int h_lat, int w_lat, int tile_hw, int rows_per_tile,
                                              int total_tiles, const float* norm_w, float* x_accum_f32, __half* x_shared,
                                              std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride,
                                              cudaStream_t stream);
void launch_unpatchify_tile_f32(const float* proj, const float* bias, int T, int H, int W, float* out,
                                cudaStream_t stream);
void launch_blend_strip_y(const __half* strip, __half* tile, int FC, int th, int tw, int oy, int full_w, int x0,
                          cudaStream_t stream);
void launch_blend_left_x(const __half* left_tail, __half* tile, int FC, int th, int tw, int ox, cudaStream_t stream);
void launch_copy_rect(const __half* src, int sh, int sw, int sy0, int sx0, __half* dst, int dh, int dw, int dy0,
                      int dx0, int FC, int h, int w, cudaStream_t stream);
void launch_blend_temporal(const __half* prev, __half* cur, int ext, int CHW, cudaStream_t stream);
void launch_finalize_frames(const __half* src, int F, int H, int W, std::uint8_t* out_u8, float* out_f32,
                            cudaStream_t stream);

}  // namespace h3::vae
