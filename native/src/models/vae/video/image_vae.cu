// MiniMaxH3ImageVAE 2D ViT decoder: normalized [24, 1, H_lat, W_lat] latents to RGB24 stills via 24L x 1024d FP16
// transformer blocks (16 heads, 2D split-half RoPE over half the head, overlap-64 spatial tiling). Zero persistent VRAM:
// weights live in pinned host memory and execute resident in caller-borrowed scratch (or 2-slot Ring when budget is tight).
#include "models/vae/video/image_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/vae/video/config.h"
#include "models/vae/video/decode_common.cuh"
#include "models/vae/video/decode_kernels.h"
#include "models/vae/video/vae.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::vae {
namespace {

constexpr int k_img_dim = 1024;
constexpr int k_img_heads = 16;
constexpr int k_img_head_dim = 64;
constexpr int k_img_qkv_dim = k_img_dim * 3;      // 3072
constexpr int k_img_ff_dim = k_img_dim * 4;       // 4096
constexpr int k_img_ff_w1_dim = k_img_ff_dim * 2; // 8192
constexpr int k_img_proj_dim = 3 * 16 * 16;       // 768
constexpr int k_img_reg_tokens = 4;
constexpr int k_img_suffix_tokens = k_img_reg_tokens + 1;  // 5
constexpr int k_img_rope_pairs = 16;              // 8 Y + 8 X (rope_dim_ratio = 0.5, rope_dims = 2)
constexpr int k_img_tile_overlap = 64;            // MiniMaxH3ImageVAE default tile_overlap_min
constexpr float k_img_rope_theta = 100.f;
constexpr float k_img_eps = 1e-5f;
constexpr int k_max_tile_batch = 32;
constexpr int k_ring_slots = 2;
constexpr std::size_t k_blas_ws_bytes = 4 * 1024 * 1024;

// Exact LATENTS_MEAN and LATENTS_STD from ComfyUI/comfy/ldm/minimax/vae.py.
constexpr std::array<float, k_latent_channels> k_default_latents_mean = {
    0.858090341091156f,   -0.9606591463088989f, 1.0661640167236328f,  -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

constexpr std::array<float, k_latent_channels> k_default_latents_std = {
    1.2223774194717407f,  1.2767263650894165f,  1.68317747116088865f, 1.7549455165863037f,
    1.5636216402053833f,  2.194143533706665f,   0.96531379222869875f, 1.05698859691619875f,
    0.841948926448822f,   0.7729952931404114f,  1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f,  0.44988900423049925f, 0.7197399735450745f,  0.69362932443618775f,
    2.961095094680786f,   2.7694199085235595f,  3.0496184825897215f,  2.1088054180145265f,
    3.276226282119751f,   3.1627357006073f,     2.28168129920959475f, 2.6127843856811525f,
};

struct ImageStatic {
  float* latents_mean = nullptr;  // [24]
  float* latents_std = nullptr;   // [24]
  float* post_q_w = nullptr;      // [24, 24]
  float* post_q_b = nullptr;      // [24]
  float* x_emb_w = nullptr;       // [1024, 24]
  float* x_emb_b = nullptr;       // [1024]
  float* reg_tokens = nullptr;    // [4, 1024]
  float* norm1 = nullptr;         // [L, 1024]
  float* scale1 = nullptr;        // [L, 1024]
  float* norm2 = nullptr;         // [L, 1024]
  float* scale2 = nullptr;        // [L, 1024]
  float* norm_out_w = nullptr;    // [1024]
  float* norm_out_b = nullptr;    // [1024]
  __half* proj_out_w = nullptr;   // [768, 1024]
  __half* proj_out_b = nullptr;   // [768]
};

struct ImageLayer {
  __half* qkv_w = nullptr;  // [3072, 1024]
  __half* qkv_b = nullptr;  // [3072]
  __half* out_w = nullptr;  // [1024, 1024]
  __half* out_b = nullptr;  // [1024]
  __half* w1_w = nullptr;   // [8192, 1024]
  __half* w1_b = nullptr;   // [8192]
  __half* w2_w = nullptr;   // [1024, 4096]
  __half* w2_b = nullptr;   // [1024]
};

ImageStatic carve_static(Bump& b, int layers) {
  const std::size_t vec_l = std::size_t(layers) * k_img_dim;
  return {
      .latents_mean = b.alloc<float>(k_latent_channels, 64),
      .latents_std = b.alloc<float>(k_latent_channels, 64),
      .post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels, 64),
      .post_q_b = b.alloc<float>(k_latent_channels, 64),
      .x_emb_w = b.alloc<float>(std::size_t(k_img_dim) * k_latent_channels, 64),
      .x_emb_b = b.alloc<float>(k_img_dim, 64),
      .reg_tokens = b.alloc<float>(std::size_t(k_img_reg_tokens) * k_img_dim, 64),
      .norm1 = b.alloc<float>(vec_l, 64),
      .scale1 = b.alloc<float>(vec_l, 64),
      .norm2 = b.alloc<float>(vec_l, 64),
      .scale2 = b.alloc<float>(vec_l, 64),
      .norm_out_w = b.alloc<float>(k_img_dim, 64),
      .norm_out_b = b.alloc<float>(k_img_dim, 64),
      .proj_out_w = b.alloc<__half>(std::size_t(k_img_proj_dim) * k_img_dim, 128),
      .proj_out_b = b.alloc<__half>(k_img_proj_dim, 128),
  };
}

ImageLayer carve_layer(Bump& b) {
  return {
      .qkv_w = b.alloc<__half>(std::size_t(k_img_qkv_dim) * k_img_dim, 128),
      .qkv_b = b.alloc<__half>(k_img_qkv_dim, 128),
      .out_w = b.alloc<__half>(std::size_t(k_img_dim) * k_img_dim, 128),
      .out_b = b.alloc<__half>(k_img_dim, 128),
      .w1_w = b.alloc<__half>(std::size_t(k_img_ff_w1_dim) * k_img_dim, 128),
      .w1_b = b.alloc<__half>(k_img_ff_w1_dim, 128),
      .w2_w = b.alloc<__half>(std::size_t(k_img_dim) * k_img_ff_dim, 128),
      .w2_b = b.alloc<__half>(k_img_dim, 128),
  };
}

// ---- CUDA kernels ---------------------------------------------------------------------------------------------------

// 2D RoPE table [B * S, 16] (cos, sin) and segment offsets [B + 1] for flash::attend.
__global__ void build_rope_2d_kernel(int B, int H, int W, float2* __restrict__ rope, std::int32_t* __restrict__ segs) {
  const int num_patches = H * W;
  const int S = num_patches + k_img_suffix_tokens;
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row <= B) segs[row] = row * S;
  if (row >= B * S) return;

  const int local_r = row % S;
  float2* out = rope + std::size_t(row) * k_img_rope_pairs;
  if (local_r >= num_patches) {
    for (int p = 0; p < k_img_rope_pairs; ++p) out[p] = make_float2(1.f, 0.f);
    return;
  }
  const float coords[2] = {2.f * ((float(local_r / W) + 0.5f) / float(H)) - 1.f,
                           2.f * ((float(local_r % W) + 0.5f) / float(W)) - 1.f};
  for (int axis = 0; axis < 2; ++axis) {
    for (int k = 0; k < 8; ++k) {
      const float angle = 2.f * std::numbers::pi_v<float> * coords[axis] * powf(k_img_rope_theta, -float(k) * 0.125f);
      float s = 0.f, c = 1.f;
      sincosf(angle, &s, &c);
      out[axis * 8 + k] = make_float2(c, s);
    }
  }
}

// post_quant_conv (24->24) + x_embedder (24->1024) + 4 register tokens + 1 zero token -> x [B * S, 1024] FP16.
__global__ void embed_image_tiles_kernel(const float* __restrict__ z, int B, int H, int W,
                                         const float* __restrict__ post_q_w, const float* __restrict__ post_q_b,
                                         const float* __restrict__ x_emb_w, const float* __restrict__ x_emb_b,
                                         const float* __restrict__ reg_tokens, __half* __restrict__ x_out) {
  const int num_patches = H * W;
  const int S = num_patches + k_img_suffix_tokens;
  const int row = int(blockIdx.x);
  if (row >= B * S) return;
  const int b = row / S;
  const int local_r = row % S;
  const int tid = int(threadIdx.x);  // 0..255 (handles 4 channels each -> 1024)

  __shared__ float tok24[k_latent_channels];
  if (local_r < num_patches && tid < k_latent_channels) {
    const std::size_t tile_base = std::size_t(b) * k_latent_channels * num_patches;
    float acc = post_q_b[tid];
    const float* wrow = post_q_w + tid * k_latent_channels;
    for (int c = 0; c < k_latent_channels; ++c)
      acc = fmaf(z[tile_base + std::size_t(c) * num_patches + local_r], wrow[c], acc);
    tok24[tid] = __half2float(__float2half_rn(acc));
  }
  __syncthreads();

  __half* dst = x_out + std::size_t(row) * k_img_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = tid + i * 256;
      const float* wrow = x_emb_w + std::size_t(c) * k_latent_channels;
      float acc = x_emb_b[c];
      for (int k = 0; k < k_latent_channels; ++k) acc = fmaf(tok24[k], wrow[k], acc);
      dst[c] = __float2half_rn(acc);
    }
  } else if (local_r < num_patches + k_img_reg_tokens) {
    const float* reg = reg_tokens + std::size_t(local_r - num_patches) * k_img_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = tid + i * 256;
      dst[c] = __float2half_rn(reg[c]);
    }
  } else {
    const __half zero = __float2half_rn(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[tid + i * 256] = zero;
  }
}

// Per-row RMSNorm (FP16 -> FP16) with FP32 weight, D = 1024 (256 threads x 4 elems).
__global__ void rms_norm_f16_kernel(const __half* __restrict__ x, const float* __restrict__ weight, int rows,
                                    __half* __restrict__ out) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const __half* xr = x + std::size_t(row) * k_img_dim;
  __half* yr = out + std::size_t(row) * k_img_dim;

  float v[4];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __half2float(xr[tid + i * 256]);
    ss = fmaf(v[i], v[i], ss);
  }
  __shared__ float wbuf[8];
  const float inv = rsqrtf(block_reduce_sum_8(ss, wbuf) * (1.f / float(k_img_dim)) + k_img_eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = tid + i * 256;
    yr[c] = __float2half_rn(v[i] * inv * weight[c]);
  }
}

// In-place vectorized FP16 <-> BF16 conversion to feed Tensor Core flash::attend without an extra copy buffer.
__global__ void f16_to_bf16_inplace_kernel(void* buf, std::size_t pairs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  auto* h2 = reinterpret_cast<__half2*>(buf);
  const float2 f = __half22float2(h2[idx]);
  reinterpret_cast<__nv_bfloat162*>(buf)[idx] = __float22bfloat162_rn(f);
}

__global__ void bf16_to_f16_inplace_kernel(void* buf, std::size_t pairs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  auto* b2 = reinterpret_cast<__nv_bfloat162*>(buf);
  const float2 f = __bfloat1622float2(b2[idx]);
  reinterpret_cast<__half2*>(buf)[idx] = __float22half2_rn(f);
}

// Scaled residual update: x[r, c] = fp16(x[r, c] + y[r, c] * scale[c]).
__global__ void add_scaled_f16_kernel(__half* __restrict__ x, const __half* __restrict__ y,
                                      const float* __restrict__ scale, int rows) {
  const std::size_t total = std::size_t(rows) * k_img_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % k_img_dim);
  x[idx] = __float2half_rn(fmaf(__half2float(y[idx]), scale[c], __half2float(x[idx])));
}

// SwiGLU: w1_out [M, 8192] -> mid [M, 4096] FP16 (silu(gate) * up, gate half first).
__global__ void swiglu_f16_kernel(const __half* __restrict__ in, int rows, __half* __restrict__ out) {
  const std::size_t total = std::size_t(rows) * k_img_ff_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t row = idx / k_img_ff_dim;
  const int c = int(idx % k_img_ff_dim);
  const __half* r = in + row * k_img_ff_w1_dim;
  const float gate = __half2float(r[c]);
  const float up = __half2float(r[k_img_ff_dim + c]);
  out[idx] = __float2half_rn((gate / (1.f + expf(-gate))) * up);
}

// LayerNorm over the first `num_patches` rows of each tile -> compact [B * num_patches, 1024] FP16.
__global__ void layernorm_patches_f16_kernel(const __half* __restrict__ x, int total_patches, int num_patches,
                                             int rows_per_tile, const float* __restrict__ weight,
                                             const float* __restrict__ bias, __half* __restrict__ out) {
  const int p = int(blockIdx.x);
  if (p >= total_patches) return;
  const int tile = p / num_patches;
  const int local_r = p % num_patches;
  const int tid = int(threadIdx.x);
  const __half* xr = x + std::size_t(tile * rows_per_tile + local_r) * k_img_dim;
  __half* yr = out + std::size_t(p) * k_img_dim;

  float v[4];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __half2float(xr[tid + i * 256]);
    sum += v[i];
  }
  __shared__ float wbuf_mean[8], wbuf_var[8];
  const float mean = block_reduce_sum_8(sum, wbuf_mean) * (1.f / float(k_img_dim));
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float d = v[i] - mean;
    var = fmaf(d, d, var);
  }
  const float inv = rsqrtf(block_reduce_sum_8(var, wbuf_var) * (1.f / float(k_img_dim)) + k_img_eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = tid + i * 256;
    yr[c] = __float2half_rn(fmaf((v[i] - mean) * inv, weight[c], bias[c]));
  }
}

// Unpatchify proj [B * th_lat * tw_lat, 768] FP16 -> tiles_px [B, 3, th, tw] FP16.
__global__ void unpatchify_image_tiles_kernel(const __half* __restrict__ proj, int B, int th_lat, int tw_lat,
                                              __half* __restrict__ tiles_px) {
  const int th = th_lat * k_vae_ratio;
  const int tw = tw_lat * k_vae_ratio;
  const std::size_t total = std::size_t(B) * k_rgb_channels * th * tw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int px_w = int(rem % tw); rem /= tw;
  const int px_h = int(rem % th); rem /= th;
  const int c = int(rem % k_rgb_channels);
  const int b = int(rem / k_rgb_channels);
  const int lh = px_h >> 4, py = px_h & 15;
  const int lw = px_w >> 4, px = px_w & 15;
  const std::size_t patch_row = (std::size_t(b) * th_lat + lh) * tw_lat + lw;
  const int col = (c * k_vae_ratio + py) * k_vae_ratio + px;
  tiles_px[idx] = proj[patch_row * k_img_proj_dim + col];
}

// ---- Plan & workspace sizing ----------------------------------------------------------------------------------------

struct ImagePlan {
  int h_lat = 0, w_lat = 0;
  int H = 0, W = 0;
  Tiles y_tiles, x_tiles;
  int th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int ny = 0, nx = 0, total_tiles = 0;
  int num_patches = 0, S = 0;
  int B_max = 1;
  bool resident = true;
};

struct ImageWorkspace {
  std::byte* dev_weights = nullptr;
  ImageStatic sw;
  float* dev_latent = nullptr;
  int* dev_tile_yx = nullptr;
  float* dev_z = nullptr;
  float2* dev_rope = nullptr;
  std::int32_t* dev_segs = nullptr;
  __half* dev_x = nullptr;
  __half* dev_norm = nullptr;
  __half* dev_qkv_w1 = nullptr;  // aliased: [M, 3072] qkv OR [M, 8192] w1 OR [B * num_patches, 768] proj
  __half* dev_mid = nullptr;     // aliased: [M, 1024] attn_out OR [M, 4096] swiglu_mid
  __half* dev_tiles_px = nullptr;
  __half* dev_canvas = nullptr;
  __half* dev_strip = nullptr;
  __half* dev_new_strip = nullptr;
  __half* dev_left_tail = nullptr;
  std::uint8_t* dev_out_u8 = nullptr;
  void* dev_blas_ws = nullptr;
};

std::size_t carve_workspace(Bump& b, const ImagePlan& p, std::size_t static_bytes, std::size_t layer_bytes,
                            int layers, ImageWorkspace* ws) {
  const std::size_t weights_bytes = static_bytes + std::size_t(p.resident ? layers : k_ring_slots) * layer_bytes;
  const int M = p.B_max * p.S;
  const int max_oy = p.y_tiles.overlap.empty() ? 0 : *std::max_element(p.y_tiles.overlap.begin(), p.y_tiles.overlap.end());
  const int max_ox = p.x_tiles.overlap.empty() ? 0 : *std::max_element(p.x_tiles.overlap.begin(), p.x_tiles.overlap.end());

  const std::size_t big_elems = std::max<std::size_t>(std::size_t(M) * k_img_ff_w1_dim,
                                                      std::size_t(p.B_max) * p.num_patches * k_img_proj_dim);
  ImageWorkspace out{};
  out.dev_weights = b.alloc<std::byte>(weights_bytes, 256);
  out.dev_latent = b.alloc<float>(std::size_t(k_latent_channels) * p.h_lat * p.w_lat, 256);
  out.dev_tile_yx = b.alloc<int>(std::size_t(p.total_tiles) * 2, 64);
  out.dev_z = b.alloc<float>(std::size_t(p.B_max) * k_latent_channels * p.num_patches, 256);
  out.dev_rope = b.alloc<float2>(std::size_t(M) * k_img_rope_pairs, 256);
  out.dev_segs = b.alloc<std::int32_t>(std::size_t(p.B_max) + 1, 64);
  out.dev_x = b.alloc<__half>(std::size_t(M) * k_img_dim, 256);
  out.dev_norm = b.alloc<__half>(std::size_t(M) * k_img_dim, 256);
  out.dev_qkv_w1 = b.alloc<__half>(big_elems, 256);
  out.dev_mid = b.alloc<__half>(std::size_t(M) * k_img_ff_dim, 256);
  out.dev_tiles_px = b.alloc<__half>(std::size_t(p.B_max) * k_rgb_channels * p.th * p.tw, 256);
  out.dev_canvas = b.alloc<__half>(std::size_t(k_rgb_channels) * p.H * p.W, 256);
  out.dev_strip = max_oy > 0 ? b.alloc<__half>(std::size_t(k_rgb_channels) * max_oy * p.W, 256) : nullptr;
  out.dev_new_strip = max_oy > 0 ? b.alloc<__half>(std::size_t(k_rgb_channels) * max_oy * p.W, 256) : nullptr;
  out.dev_left_tail = max_ox > 0 ? b.alloc<__half>(std::size_t(k_rgb_channels) * p.th * max_ox, 256) : nullptr;
  out.dev_out_u8 = b.alloc<std::uint8_t>(std::size_t(p.H) * p.W * k_rgb_channels, 256);
  out.dev_blas_ws = b.alloc<std::byte>(k_blas_ws_bytes, 256);

  if (ws) {
    Bump sb = Bump::over(out.dev_weights, static_bytes);
    out.sw = carve_static(sb, layers);
    *ws = out;
  }
  return b.bytes(256);
}

ImagePlan make_plan(int h_lat, int w_lat, std::size_t static_bytes, std::size_t layer_bytes, int layers,
                    std::size_t vram_budget, std::size_t capacity = 0) {
  ImagePlan p;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  p.y_tiles = split_tiles(p.H, k_img_tile_overlap, k_tile_size, k_vae_ratio);
  p.x_tiles = split_tiles(p.W, k_img_tile_overlap, k_tile_size, k_vae_ratio);
  p.th = p.y_tiles.length.front();
  p.tw = p.x_tiles.length.front();
  p.th_lat = p.th / k_vae_ratio;
  p.tw_lat = p.tw / k_vae_ratio;
  p.ny = int(p.y_tiles.start.size());
  p.nx = int(p.x_tiles.start.size());
  p.total_tiles = p.ny * p.nx;
  p.num_patches = p.th_lat * p.tw_lat;
  p.S = p.num_patches + k_img_suffix_tokens;

  std::size_t limit = capacity;
  if (vram_budget > 0) {
    const std::size_t budget_cap = std::max<std::size_t>((vram_budget * 3) / 4, std::size_t(256) << 20);
    limit = limit > 0 ? std::min(limit, budget_cap) : budget_cap;
  }

  auto need_for = [&](int b_max, bool resident) {
    ImagePlan cand = p;
    cand.B_max = b_max;
    cand.resident = resident;
    Bump m = Bump::measure();
    return carve_workspace(m, cand, static_bytes, layer_bytes, layers, nullptr);
  };

  const int max_b = std::min(k_max_tile_batch, p.total_tiles);
  if (limit == 0) {
    p.B_max = max_b;
    p.resident = true;
    return p;
  }

  for (bool res : {true, false}) {
    for (int b_cand : {32, 16, 8, 4, 2, 1}) {
      const int b = std::min(b_cand, max_b);
      if (need_for(b, res) <= limit) {
        p.B_max = b;
        p.resident = res;
        return p;
      }
      if (b == 1) break;
    }
  }
  p.B_max = 1;
  p.resident = false;
  return p;
}

void gemm_f16(const __half* w, const __half* x, __half* y, const __half* bias, int m, int n, int k,
              void* ws, cudaStream_t stream) {
  linear::dense_gemm({.w = w,
                      .x = x,
                      .y = y,
                      .bias = bias,
                      .m = m,
                      .n = n,
                      .k = k,
                      .ab_type = CUDA_R_16F,
                      .cd_type = CUDA_R_16F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .workspace = ws,
                      .workspace_bytes = k_blas_ws_bytes},
                     stream);
}

int count_decoder_layers(const Safetensors& st) {
  int n = 0;
  while (st.has("decoder.transformer_blocks." + std::to_string(n) + ".norm1.weight")) ++n;
  return n;
}

}  // namespace

struct ImageDecoder::Impl {
  int layers = 0;
  std::size_t static_bytes = 0;
  std::size_t layer_bytes = 0;
  std::unique_ptr<Pinned> pinned;
  Pieces ring_pieces;
  std::size_t vram_budget = 0;

  explicit Impl(const std::filesystem::path& path) {
    const Safetensors st(path);
    if (!st.has("decoder.proj_out.weight") || !st.has("decoder.x_embedder.weight") ||
        !st.has("post_quant_conv.weight")) {
      throw std::runtime_error(path.string() + ": not a MiniMaxH3ImageVAE checkpoint");
    }
    const TensorView& proj = st.at("decoder.proj_out.weight");
    if (proj.shape.size() != 2 || proj.shape[0] != k_img_proj_dim || proj.shape[1] != k_img_dim) {
      throw std::runtime_error(path.string() + ": expected decoder.proj_out.weight [768, 1024]");
    }
    layers = count_decoder_layers(st);
    if (layers <= 0) throw std::runtime_error(path.string() + ": no decoder.transformer_blocks found");

    Bump ms = Bump::measure();
    (void)carve_static(ms, layers);
    static_bytes = ms.bytes(256);

    Bump ml = Bump::measure();
    (void)carve_layer(ml);
    layer_bytes = ml.bytes(256);

    const std::size_t total_bytes = static_bytes + std::size_t(layers) * layer_bytes;
    pinned = std::make_unique<Pinned>(total_bytes);

    Bump sb = Bump::over(pinned->data(), static_bytes);
    ImageStatic sw = carve_static(sb, layers);
    if (st.has("latents_mean")) read_into(st, "latents_mean", sw.latents_mean, k_latent_channels);
    else std::memcpy(sw.latents_mean, k_default_latents_mean.data(), sizeof(k_default_latents_mean));
    if (st.has("latents_std")) read_into(st, "latents_std", sw.latents_std, k_latent_channels);
    else std::memcpy(sw.latents_std, k_default_latents_std.data(), sizeof(k_default_latents_std));

    read_into(st, "post_quant_conv.weight", sw.post_q_w, std::size_t(k_latent_channels) * k_latent_channels);
    read_into(st, "post_quant_conv.bias", sw.post_q_b, k_latent_channels);
    read_into(st, "decoder.x_embedder.weight", sw.x_emb_w, std::size_t(k_img_dim) * k_latent_channels);
    read_into(st, "decoder.x_embedder.bias", sw.x_emb_b, k_img_dim);
    read_into(st, "decoder.register_tokens", sw.reg_tokens, std::size_t(k_img_reg_tokens) * k_img_dim);
    read_into(st, "decoder.norm_out.weight", sw.norm_out_w, k_img_dim);
    read_into(st, "decoder.norm_out.bias", sw.norm_out_b, k_img_dim);
    read_into(st, "decoder.proj_out.weight", sw.proj_out_w, std::size_t(k_img_proj_dim) * k_img_dim);
    read_into(st, "decoder.proj_out.bias", sw.proj_out_b, k_img_proj_dim);

    ring_pieces.slot_bytes = layer_bytes;
    ring_pieces.copies.resize(std::size_t(layers));
    for (int l = 0; l < layers; ++l) {
      const std::string p = "decoder.transformer_blocks." + std::to_string(l) + ".";
      const std::size_t off = std::size_t(l) * k_img_dim;
      read_into(st, p + "norm1.weight", sw.norm1 + off, k_img_dim);
      read_into(st, p + "scale1", sw.scale1 + off, k_img_dim);
      read_into(st, p + "norm2.weight", sw.norm2 + off, k_img_dim);
      read_into(st, p + "scale2", sw.scale2 + off, k_img_dim);

      std::byte* host_l = pinned->data() + static_bytes + std::size_t(l) * layer_bytes;
      Bump lb = Bump::over(host_l, layer_bytes);
      ImageLayer lw = carve_layer(lb);
      read_into(st, p + "attn.to_qkv.weight", lw.qkv_w, std::size_t(k_img_qkv_dim) * k_img_dim);
      read_into(st, p + "attn.to_qkv.bias", lw.qkv_b, k_img_qkv_dim);
      read_into(st, p + "attn.to_out.weight", lw.out_w, std::size_t(k_img_dim) * k_img_dim);
      read_into(st, p + "attn.to_out.bias", lw.out_b, k_img_dim);
      read_into(st, p + "ff.w1.weight", lw.w1_w, std::size_t(k_img_ff_w1_dim) * k_img_dim);
      read_into(st, p + "ff.w1.bias", lw.w1_b, k_img_ff_w1_dim);
      read_into(st, p + "ff.w2.weight", lw.w2_w, std::size_t(k_img_dim) * k_img_ff_dim);
      read_into(st, p + "ff.w2.bias", lw.w2_b, k_img_dim);
      ring_pieces.copies[std::size_t(l)] = {{.host = host_l, .offset = 0, .bytes = layer_bytes}};
    }
  }
};

bool ImageDecoder::is_image_vae_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return false;
  try {
    const Safetensors st(path);
    if (!st.has("decoder.proj_out.weight") || !st.has("decoder.transformer_blocks.0.attn.to_qkv.weight")) return false;
    const auto& proj = st.at("decoder.proj_out.weight").shape;
    const auto& qkv = st.at("decoder.transformer_blocks.0.attn.to_qkv.weight").shape;
    return proj.size() == 2 && proj[0] == k_img_proj_dim && proj[1] == k_img_dim &&
           qkv.size() == 2 && qkv[0] == k_img_qkv_dim && qkv[1] == k_img_dim;
  } catch (...) {
    return false;
  }
}

ImageDecoder::ImageDecoder(const std::filesystem::path& checkpoint) : impl_(std::make_unique<Impl>(checkpoint)) {}
ImageDecoder::~ImageDecoder() = default;

int ImageDecoder::num_layers() const { return impl_->layers; }
int ImageDecoder::dim() const { return k_img_dim; }
void ImageDecoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget = bytes; }

std::size_t ImageDecoder::scratch_bytes(int h_lat, int w_lat) const {
  if (h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("ImageDecoder::scratch_bytes: non-positive dimensions");
  const ImagePlan p = make_plan(h_lat, w_lat, impl_->static_bytes, impl_->layer_bytes, impl_->layers, impl_->vram_budget);
  Bump m = Bump::measure();
  return carve_workspace(m, p, impl_->static_bytes, impl_->layer_bytes, impl_->layers, nullptr);
}

std::vector<std::uint8_t> ImageDecoder::decode(const float* latent, int h_lat, int w_lat,
                                               void* scratch, std::size_t scratch_size, cudaStream_t stream) const {
  if (!latent || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("ImageDecoder::decode: invalid input");
  if (!scratch || scratch_size == 0) throw std::invalid_argument("ImageDecoder::decode: missing scratch");

  const ImagePlan p =
      make_plan(h_lat, w_lat, impl_->static_bytes, impl_->layer_bytes, impl_->layers, impl_->vram_budget, scratch_size);
  Bump bump = Bump::over(scratch, scratch_size);
  ImageWorkspace ws{};
  const std::size_t need = carve_workspace(bump, p, impl_->static_bytes, impl_->layer_bytes, impl_->layers, &ws);
  if (need > scratch_size) {
    throw std::runtime_error("ImageDecoder::decode: scratch " + std::to_string(scratch_size) +
                             " < required " + std::to_string(need));
  }

  // Copy static weights (and all 24 layers if resident) asynchronously from pinned host memory.
  const std::size_t up_bytes = p.resident ? impl_->pinned->size() : impl_->static_bytes;
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_weights, impl_->pinned->data(), up_bytes, cudaMemcpyHostToDevice, stream));

  // Upload latent [24, 1, h_lat, w_lat] and tile (y0_lat, x0_lat) coordinates.
  const std::size_t lat_bytes = std::size_t(k_latent_channels) * h_lat * w_lat * sizeof(float);
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_latent, latent, lat_bytes, cudaMemcpyHostToDevice, stream));
  std::vector<int> tile_yx(std::size_t(p.total_tiles) * 2);
  for (int i = 0; i < p.ny; ++i) {
    for (int j = 0; j < p.nx; ++j) {
      const int idx = i * p.nx + j;
      tile_yx[std::size_t(idx) * 2] = p.y_tiles.start[std::size_t(i)] / k_vae_ratio;
      tile_yx[std::size_t(idx) * 2 + 1] = p.x_tiles.start[std::size_t(j)] / k_vae_ratio;
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_tile_yx, tile_yx.data(), tile_yx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));

  // Build 2D RoPE table + segment offsets once for B_max tiles (shorter trailing batch reads first B segments).
  const int max_rows = p.B_max * p.S;
  build_rope_2d_kernel<<<blocks_for(std::size_t(max_rows) + 1, 256), 256, 0, stream>>>(
      p.B_max, p.th_lat, p.tw_lat, ws.dev_rope, ws.dev_segs);
  CUDA_CHECK(cudaGetLastError());

  // Sequential tile-blending state across batches (exact match to ComfyUI MiniMaxH3VideoVAE.tiled_decode).
  int out_y = 0, out_x = 0, tile_h_row = 0;
  __half* strip = ws.dev_strip;
  __half* new_strip = ws.dev_new_strip;

  for (int tg = 0; tg < p.total_tiles; tg += p.B_max) {
    const int B = std::min(p.B_max, p.total_tiles - tg);
    const int M = B * p.S;

    // 1. Denormalize + extract tiles [B, 24, 1, th_lat, tw_lat] -> embed -> x [M, 1024] FP16.
    launch_denorm_pack_tiles(ws.dev_latent, ws.sw.latents_mean, ws.sw.latents_std, ws.dev_tile_yx + tg * 2, B,
                             /*t_src=*/1, /*t0_lat=*/0, /*ct=*/1, h_lat, w_lat, p.th_lat, p.tw_lat, ws.dev_z, stream);
    embed_image_tiles_kernel<<<M, 256, 0, stream>>>(ws.dev_z, B, p.th_lat, p.tw_lat, ws.sw.post_q_w, ws.sw.post_q_b,
                                                    ws.sw.x_emb_w, ws.sw.x_emb_b, ws.sw.reg_tokens, ws.dev_x);
    CUDA_CHECK(cudaGetLastError());

    // 2. 24 Transformer blocks.
    std::unique_ptr<Ring> ring;
    if (!p.resident) {
      ring = std::make_unique<Ring>(impl_->ring_pieces, k_ring_slots, ws.dev_weights + impl_->static_bytes, stream);
      ring->prefetch();
    }
    const std::size_t qkv_pairs = std::size_t(M) * (k_img_qkv_dim / 2);
    const std::size_t out_pairs = std::size_t(M) * (k_img_dim / 2);
    for (int l = 0; l < impl_->layers; ++l) {
      const std::byte* l_ptr =
          p.resident ? (ws.dev_weights + impl_->static_bytes + std::size_t(l) * impl_->layer_bytes) : ring->acquire(l);
      Bump lb = Bump::over(const_cast<std::byte*>(l_ptr), impl_->layer_bytes);
      const ImageLayer lw = carve_layer(lb);
      const std::size_t v_off = std::size_t(l) * k_img_dim;

      // Attention: norm1 -> to_qkv -> Tensor Core flash::attend (RMSNorm + 2D RoPE) -> to_out -> scaled residual.
      rms_norm_f16_kernel<<<M, 256, 0, stream>>>(ws.dev_x, ws.sw.norm1 + v_off, M, ws.dev_norm);
      gemm_f16(lw.qkv_w, ws.dev_norm, ws.dev_qkv_w1, lw.qkv_b, M, k_img_qkv_dim, k_img_dim, ws.dev_blas_ws, stream);
      f16_to_bf16_inplace_kernel<<<blocks_for(qkv_pairs, 256), 256, 0, stream>>>(ws.dev_qkv_w1, qkv_pairs);
      auto* qkv_bf16 = reinterpret_cast<__nv_bfloat16*>(ws.dev_qkv_w1);
      auto* attn_bf16 = reinterpret_cast<__nv_bfloat16*>(ws.dev_mid);
      flash::attend({.q = qkv_bf16,
                     .k = qkv_bf16 + k_img_head_dim,
                     .v = qkv_bf16 + 2 * k_img_head_dim,
                     .row_stride = k_img_qkv_dim,
                     .head_stride = 3 * k_img_head_dim,
                     .rows = M,
                     .q_heads = k_img_heads,
                     .kv_heads = k_img_heads,
                     .head_dim = k_img_head_dim,
                     .norm = flash::Norm::rms,
                     .eps = k_img_eps,
                     .rope = ws.dev_rope,
                     .rope_pairs = k_img_rope_pairs,
                     .mask = flash::Mask::full,
                     .segments = ws.dev_segs,
                     .segment_count = B,
                     .out = attn_bf16},
                    stream);
      bf16_to_f16_inplace_kernel<<<blocks_for(out_pairs, 256), 256, 0, stream>>>(ws.dev_mid, out_pairs);
      gemm_f16(lw.out_w, ws.dev_mid, ws.dev_norm, lw.out_b, M, k_img_dim, k_img_dim, ws.dev_blas_ws, stream);
      add_scaled_f16_kernel<<<blocks_for(std::size_t(M) * k_img_dim, 256), 256, 0, stream>>>(
          ws.dev_x, ws.dev_norm, ws.sw.scale1 + v_off, M);

      // FFN: norm2 -> w1 -> swiglu -> w2 -> scaled residual.
      rms_norm_f16_kernel<<<M, 256, 0, stream>>>(ws.dev_x, ws.sw.norm2 + v_off, M, ws.dev_norm);
      gemm_f16(lw.w1_w, ws.dev_norm, ws.dev_qkv_w1, lw.w1_b, M, k_img_ff_w1_dim, k_img_dim, ws.dev_blas_ws, stream);
      swiglu_f16_kernel<<<blocks_for(std::size_t(M) * k_img_ff_dim, 256), 256, 0, stream>>>(
          ws.dev_qkv_w1, M, ws.dev_mid);
      gemm_f16(lw.w2_w, ws.dev_mid, ws.dev_norm, lw.w2_b, M, k_img_dim, k_img_ff_dim, ws.dev_blas_ws, stream);
      add_scaled_f16_kernel<<<blocks_for(std::size_t(M) * k_img_dim, 256), 256, 0, stream>>>(
          ws.dev_x, ws.dev_norm, ws.sw.scale2 + v_off, M);
      CUDA_CHECK(cudaGetLastError());

      if (ring) ring->release(l);
    }

    // 3. norm_out -> proj_out [768, 1024] -> unpatchify [B, 3, th, tw] FP16.
    const int total_patches = B * p.num_patches;
    layernorm_patches_f16_kernel<<<total_patches, 256, 0, stream>>>(
        ws.dev_x, total_patches, p.num_patches, p.S, ws.sw.norm_out_w, ws.sw.norm_out_b, ws.dev_norm);
    gemm_f16(ws.sw.proj_out_w, ws.dev_norm, ws.dev_qkv_w1, ws.sw.proj_out_b, total_patches, k_img_proj_dim, k_img_dim,
             ws.dev_blas_ws, stream);
    unpatchify_image_tiles_kernel<<<blocks_for(std::size_t(B) * k_rgb_channels * p.th * p.tw, 256), 256, 0, stream>>>(
        ws.dev_qkv_w1, B, p.th_lat, p.tw_lat, ws.dev_tiles_px);
    CUDA_CHECK(cudaGetLastError());

    // 4. Blend each tile in this batch sequentially into dev_canvas.
    const std::size_t tile_elems = std::size_t(k_rgb_channels) * p.th * p.tw;
    for (int bi = 0; bi < B; ++bi) {
      const int t_idx = tg + bi;
      const int i = t_idx / p.nx;
      const int j = t_idx % p.nx;
      if (j == 0) out_x = 0;
      __half* tile = ws.dev_tiles_px + std::size_t(bi) * tile_elems;
      if (i > 0) {
        const int oy = p.y_tiles.overlap[std::size_t(i - 1)];
        launch_blend_strip_y(strip, tile, k_rgb_channels, p.th, p.tw, oy, p.W, p.x_tiles.start[std::size_t(j)], stream);
      }
      if (j > 0) {
        const int ox = p.x_tiles.overlap[std::size_t(j - 1)];
        launch_blend_left_x(ws.dev_left_tail, tile, k_rgb_channels, p.th, p.tw, ox, stream);
      }
      int w_keep = p.tw;
      if (j < p.nx - 1) {
        const int ox = p.x_tiles.overlap[std::size_t(j)];
        launch_copy_rect(tile, p.th, p.tw, 0, p.tw - ox, ws.dev_left_tail, p.th, ox, 0, 0, k_rgb_channels, p.th, ox, stream);
        w_keep = p.tw - ox;
      }
      int h_keep = p.th;
      if (i < p.ny - 1) {
        const int oy = p.y_tiles.overlap[std::size_t(i)];
        launch_copy_rect(tile, p.th, p.tw, p.th - oy, 0, new_strip, oy, p.W, 0, out_x, k_rgb_channels, oy, w_keep, stream);
        h_keep = p.th - oy;
      }
      launch_copy_rect(tile, p.th, p.tw, 0, 0, ws.dev_canvas, p.H, p.W, out_y, out_x, k_rgb_channels, h_keep, w_keep, stream);
      tile_h_row = h_keep;
      out_x += w_keep;
      if (j == p.nx - 1) {
        std::swap(strip, new_strip);
        out_y += tile_h_row;
      }
    }
  }

  // 5. ImageNet un-normalize, clamp [0, 1], round to RGB24 -> host vector.
  launch_finalize_frames(ws.dev_canvas, /*F=*/1, p.H, p.W, ws.dev_out_u8, nullptr, stream);
  std::vector<std::uint8_t> out_u8(std::size_t(p.H) * p.W * k_rgb_channels);
  CUDA_CHECK(cudaMemcpyAsync(out_u8.data(), ws.dev_out_u8, out_u8.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out_u8;
}

}  // namespace h3::vae
