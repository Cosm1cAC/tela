// SolH3DWDHead: Lakonik/pi-H3 direct pixel decoder (MiniMaxH3DWDNormOut + 8-block NonCausalViT3DDecoder).
#include "models/dit/dwd_head.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <set>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

constexpr int k_dit_hidden = 5376;
constexpr int k_t_dim = 8;
constexpr int k_dim = 2048;
constexpr int k_heads = 32;
constexpr int k_head_dim = 64;
constexpr int k_qkv_dim = k_dim * 3;   // 6144
constexpr int k_ff_dim = k_dim * 4;    // 8192
constexpr int k_ff_w1 = k_ff_dim * 2;  // 16384
constexpr int k_expand_dim = 4 * k_dim;
constexpr int k_patch = 16;
constexpr int k_patch_t = 4;
constexpr int k_first_t = 1;
constexpr int k_first_proj_dim = 3 * k_first_t * k_patch * k_patch;  // 768
constexpr int k_proj_dim = 3 * k_patch_t * k_patch * k_patch;        // 3072
constexpr int k_reg_tokens = 4;
constexpr int k_global = k_reg_tokens + 1;  // 5
constexpr int k_block_t = 5;
constexpr int k_window = 16;
constexpr int k_time_shift = 2;
constexpr int k_ring = 2;
constexpr int k_rope_pairs = 24;  // 8 per axis (t, y, x)
constexpr float k_rope_theta = 100.f;
constexpr float k_dit_norm_eps = 1e-6f;
constexpr float k_dec_eps = 1e-5f;

// Sol's affine RGB color codec: raw * std + mean -> [-1, 1] (sol_h3.py).
__device__ __constant__ float k_color_mean[3] = {-0.03f, -0.088f, -0.188f};
__device__ __constant__ float k_color_std[3] = {0.458f, 0.448f, 0.45f};

std::unordered_set<std::string_view> name_set(const Safetensors& st) {
  return {st.names().begin(), st.names().end()};
}

// ---- Device kernels ------------------------------------------------------------------------------------------------

// Compute (scale[0..D-1], shift[0..D-1]) = linear(silu(t_emb[0..7])).
__global__ void dwd_norm_out_params_kernel(const float* __restrict__ t_emb, const float* __restrict__ w,
                                           const float* __restrict__ b, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(b[col]);
  const float* w_row = w + std::size_t(col) * k_t_dim;
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    const float s = tk / (1.f + expf(-tk));
    acc = fma(double(s), double(w_row[k]), acc);
  }
  out[col] = __double2float_rn(acc);
}

// Affine-free LayerNorm modulated by (scale, shift) matching MiniMaxH3DWDNormOut.
__global__ void dwd_norm_out_apply_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_shift,
                                          int rows, __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dit_hidden;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dit_hidden;

  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) sum += __bfloat162float(xr[c]);
  __shared__ float s_buf[8];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = v / float(k_dit_hidden);
  }
  __syncthreads();
  const float mean = s_buf[0];

  float var = 0.f;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    var += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = rsqrtf(v / float(k_dit_hidden) + k_dit_norm_eps);
  }
  __syncthreads();
  const float inv_std = s_buf[0];

  const float* scale = scale_shift;
  const float* shift = scale_shift + k_dit_hidden;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) {
    const float xn = (__bfloat162float(xr[c]) - mean) * inv_std;
    yr[c] = __float2bfloat16_rn(xn * (1.f + scale[c]) + shift[c]);
  }
}

// Permute feature_expand output [n_b, ph, pw, 2, 2, D] -> block rows [n_b, 2*ph, 2*pw, D].
__global__ void expand_permute_kernel(const __nv_bfloat16* __restrict__ src, int n_b, int ph, int pw,
                                      __nv_bfloat16* __restrict__ dst) {
  const int H = ph * 2, W = pw * 2;
  const std::size_t total = std::size_t(n_b) * H * W * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % k_dim);
  std::size_t rem = idx / k_dim;
  const int x = int(rem % W);
  rem /= W;
  const int y = int(rem % H);
  const int t = int(rem / H);
  const int py = y >> 1, ey = y & 1;
  const int px = x >> 1, ex = x & 1;
  const std::size_t src_row = (std::size_t(t) * ph + py) * pw + px;
  const int src_col = ((ey * 2 + ex) * k_dim) + d;
  dst[idx] = src[src_row * k_expand_dim + src_col];
}

// Per-row RMSNorm (BF16 -> BF16) with FP32 weight.
__global__ void rms_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight, int rows,
                                     __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dim;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dim;
  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sum += v * v;
  }
  __shared__ float s_buf[8];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = rsqrtf(v / float(k_dim) + k_dec_eps);
  }
  __syncthreads();
  const float inv = s_buf[0];
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x)
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * weight[c]);
}

// Residual update: x[r, c] += scale[c] * y[r, c].
__global__ void add_scaled_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                       const float* __restrict__ scale, int rows) {
  const std::size_t total = std::size_t(rows) * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % k_dim);
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + scale[c] * __bfloat162float(y[idx]));
}

// Build window-local 3D RoPE table (cos, sin) for one block [0..len_b) of shift (s, st).
// Global rows [n_b*H*W .. len_b) receive identity (cos=1, sin=0).
__global__ void build_block_rope_kernel(int t0, int n_b, int H, int W, int shift_s, int shift_t,
                                        float2* __restrict__ rope) {
  const int tok_rows = n_b * H * W;
  const int total_rows = tok_rows + k_global;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_rows * k_rope_pairs) return;
  const int row = idx / k_rope_pairs;
  const int pair = idx % k_rope_pairs;
  if (row >= tok_rows) {
    rope[idx] = make_float2(1.f, 0.f);
    return;
  }
  const int x = row % W;
  const int rem = row / W;
  const int y = rem % H;
  const int t = t0 + rem / H;
  const int axis = pair / 8;
  const int freq_i = pair % 8;
  float coord = 0.f;
  if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
  else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  const float inv_freq = powf(k_rope_theta, -float(freq_i) / 8.f);
  const float angle = 2.f * std::numbers::pi_v<float> * coord * inv_freq;
  float s = 0.f, c = 1.f;
  sincosf(angle, &s, &c);
  rope[idx] = make_float2(c, s);
}

// Split QKV [rows, 32, 3*64] into Q, K, V [rows, 32, 64] in ring slot, applying per-head affine-free RMSNorm + 3D split-half RoPE.
__global__ void split_rms_rope_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope,
                                          int rows, __nv_bfloat16* __restrict__ q_dst, __nv_bfloat16* __restrict__ k_dst,
                                          __nv_bfloat16* __restrict__ v_dst) {
  const int rh = blockIdx.x;  // 0 .. rows * k_heads - 1
  if (rh >= rows * k_heads) return;
  const int lane = threadIdx.x;  // 0..31, handles d=lane and d=lane+32
  const int row = rh / k_heads;
  const int head = rh % k_heads;
  const __nv_bfloat16* base = qkv + std::size_t(row) * k_qkv_dim + std::size_t(head) * (3 * k_head_dim);
  const std::size_t dst_off = std::size_t(rh) * k_head_dim;

  // V: straight copy
  v_dst[dst_off + lane] = base[2 * k_head_dim + lane];
  v_dst[dst_off + lane + 32] = base[2 * k_head_dim + lane + 32];

  // Q and K: RMSNorm (64 dims) + split-half RoPE on first 48 dims (pair p rotates (p, p + 24)).
  const float2* rp = rope + std::size_t(row) * k_rope_pairs;
  for (int which = 0; which < 2; ++which) {
    const __nv_bfloat16* src = base + which * k_head_dim;
    __nv_bfloat16* dst = (which == 0 ? q_dst : k_dst) + dst_off;
    float a = __bfloat162float(src[lane]);
    float b = __bfloat162float(src[lane + 32]);
    float ss = a * a + b * b;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / float(k_head_dim) + k_dec_eps);
    a *= inv;
    b *= inv;

    // Put normalized values in warp-visible shared array for clean split-half (p, p + 24) pairing.
    __shared__ float s_val[64];
    s_val[lane] = a;
    s_val[lane + 32] = b;
    __syncwarp();
    float out_lo = s_val[lane];
    float out_hi = s_val[lane + 32];
    if (lane < k_rope_pairs) {
      const float2 cs = rp[lane];
      const float x0 = s_val[lane], x1 = s_val[lane + k_rope_pairs];
      out_lo = x0 * cs.x - x1 * cs.y;
    }
    if (lane >= k_rope_pairs && lane < 2 * k_rope_pairs) {
      const int p = lane - k_rope_pairs;
      const float2 cs = rp[p];
      const float x0 = s_val[p], x1 = s_val[p + k_rope_pairs];
      out_lo = x0 * cs.y + x1 * cs.x;
    }
    if (lane + 32 < 2 * k_rope_pairs) {
      const int p = lane + 32 - k_rope_pairs;
      const float2 cs = rp[p];
      const float x0 = s_val[p], x1 = s_val[p + k_rope_pairs];
      out_hi = x0 * cs.y + x1 * cs.x;
    }
    dst[lane] = __float2bfloat16_rn(out_lo);
    dst[lane + 32] = __float2bfloat16_rn(out_hi);
    __syncwarp();
  }
}

struct WindowDesc {
  int q_off, q_len;
  int k_off, k_len;
};

// [Agent] Rectangular indexed FlashAttention-2 (head_dim=64, 4 warps/CTA, ~9 KB SMEM, 0 spills): handles both
// spatial-temporal windows (Nq <= 1280, Nk = Nq + 5..10) and global tokens (Nq = 5, Nk = block_rows) in one kernel.
__global__ void __launch_bounds__(128)
dwd_indexed_attn_kernel(const __nv_bfloat16* __restrict__ q_ring, const __nv_bfloat16* __restrict__ k_ring,
                        const __nv_bfloat16* __restrict__ v_ring, const int* __restrict__ q_idx,
                        const int* __restrict__ k_idx, const WindowDesc* __restrict__ descs,
                        const int* __restrict__ tile_win, const int* __restrict__ tile_q0, int total_tiles,
                        __nv_bfloat16* __restrict__ out_ring) {
  const int tile = blockIdx.x;
  const int head = blockIdx.y;
  if (tile >= total_tiles) return;

  const WindowDesc desc = descs[tile_win[tile]];
  const int q_base = tile_q0[tile];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_local = q_base + warp;
  const bool valid_q = q_local < desc.q_len;

  __shared__ float s_q[4][k_head_dim];
  __shared__ __nv_bfloat16 s_k[32][k_head_dim];
  __shared__ __nv_bfloat16 s_v[32][k_head_dim];
  __shared__ float s_p[4][32];

  const int q_slot = valid_q ? q_idx[desc.q_off + q_local] : 0;
  if (valid_q) {
    const __nv_bfloat16* qp = q_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    s_q[warp][lane] = __bfloat162float(qp[lane]);
    s_q[warp][lane + 32] = __bfloat162float(qp[lane + 32]);
  }

  float m_i = -1e30f;
  float l_i = 0.f;
  float o0 = 0.f, o1 = 0.f;
  constexpr float scale = 0.125f;  // 1 / sqrt(64)

  for (int k0 = 0; k0 < desc.k_len; k0 += 32) {
    // 128 threads load 32 rows x 64 bf16 (each thread loads 16 bf16 = 32 bytes for K and V).
    const int k_rows = min(32, desc.k_len - k0);
    for (int r = warp; r < k_rows; r += 4) {
      const int ks = k_idx[desc.k_off + k0 + r];
      const std::size_t off = (std::size_t(ks) * k_heads + head) * k_head_dim;
      s_k[r][lane] = k_ring[off + lane];
      s_k[r][lane + 32] = k_ring[off + lane + 32];
      s_v[r][lane] = v_ring[off + lane];
      s_v[r][lane + 32] = v_ring[off + lane + 32];
    }
    __syncthreads();

    if (valid_q) {
      float score = -1e30f;
      if (lane < k_rows) {
        float dot = 0.f;
        const float* qr = s_q[warp];
        const __nv_bfloat16* kr = s_k[lane];
#pragma unroll 8
        for (int d = 0; d < k_head_dim; ++d) dot = fmaf(qr[d], __bfloat162float(kr[d]), dot);
        score = dot * scale;
      }
      float m_tile = score;
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
      const float m_new = fmaxf(m_i, m_tile);
      const float alpha = expf(m_i - m_new);
      const float p = (lane < k_rows) ? expf(score - m_new) : 0.f;
      s_p[warp][lane] = p;
      float l_tile = p;
      for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
      o0 *= alpha;
      o1 *= alpha;
      l_i = l_i * alpha + l_tile;
      m_i = m_new;
      __syncwarp();
      for (int j = 0; j < k_rows; ++j) {
        const float pj = s_p[warp][j];
        o0 = fmaf(pj, __bfloat162float(s_v[j][lane]), o0);
        o1 = fmaf(pj, __bfloat162float(s_v[j][lane + 32]), o1);
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = l_i > 0.f ? 1.f / l_i : 0.f;
    __nv_bfloat16* dst = out_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    dst[lane] = __float2bfloat16_rn(o0 * inv_l);
    dst[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
  }
}

// LayerNorm with affine (weight, bias) for SolH3DWDHead::norm_out.
__global__ void layer_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                       const float* __restrict__ b, int rows, __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dim;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dim;
  __shared__ float s_buf[8];
  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) sum += __bfloat162float(xr[c]);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = v / float(k_dim);
  }
  __syncthreads();
  const float mean = s_buf[0];

  float var = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    var += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = rsqrtf(v / float(k_dim) + k_dec_eps);
  }
  __syncthreads();
  const float inv = s_buf[0];
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x)
    yr[c] = __float2bfloat16_rn((__bfloat162float(xr[c]) - mean) * inv * w[c] + b[c]);
}

// Unpatchify [n_lat, H, W, 3, pt, 16, 16] BF16 -> RGB24 [n_lat * pt, 16*H, 16*W, 3] with Sol color decode.
__global__ void unpatchify_sol_rgb_kernel(const __nv_bfloat16* __restrict__ patches, int n_lat, int H, int W, int pt,
                                          std::uint8_t* __restrict__ rgb_out) {
  const int img_h = H * k_patch, img_w = W * k_patch;
  const int total_f = n_lat * pt;
  const std::size_t total = std::size_t(total_f) * img_h * img_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;
  const int px = int(pix % img_w);
  std::size_t rem = pix / img_w;
  const int py = int(rem % img_h);
  const int pf = int(rem / img_h);

  const int lt = pf / pt, ft = pf % pt;
  const int ly = py / k_patch, fy = py % k_patch;
  const int lx = px / k_patch, fx = px % k_patch;
  const std::size_t row = (std::size_t(lt) * H + ly) * W + lx;
  const int row_dim = 3 * pt * k_patch * k_patch;
  const __nv_bfloat16* pr = patches + row * row_dim;

  std::uint8_t* out = rgb_out + pix * 3;
  for (int c = 0; c < 3; ++c) {
    const int col = (((c * pt + ft) * k_patch + fy) * k_patch) + fx;
    float v = __bfloat162float(pr[col]) * k_color_std[c] + k_color_mean[c];
    v = fminf(fmaxf(v, -1.f), 1.f);
    const float u = (v * 0.5f + 0.5f) * 255.f;
    out[c] = std::uint8_t(min(max(int(rintf(u)), 0), 255));
  }
}

// ---- Geometry builder mirroring NonCausalViT3DDecoder._build_geometry ----------------------------------------------

struct ShiftSchedule {
  int shift_s = 0, shift_t = 0;
  // For each native block b: windows executed once block b's QKV enters the ring, and blocks finished after b.
  struct BlockStep {
    std::vector<int> q_idx, k_idx;
    std::vector<WindowDesc> descs;
    std::vector<int> tile_win, tile_q0;
    std::vector<int> blocks_done;
  };
  std::vector<BlockStep> steps;
};

struct DwdGeometry {
  int T = 0, H = 0, W = 0, nb = 0, slot_rows = 0, total_rows = 0;
  std::vector<int> row_start;  // [nb + 1]
  std::array<ShiftSchedule, 2> shifts;
};

std::vector<std::pair<int, int>> axis_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

DwdGeometry build_geometry(int T, int H, int W) {
  DwdGeometry g;
  g.T = T;
  g.H = H;
  g.W = W;
  const int HW = H * W;
  g.nb = (T + k_block_t - 1) / k_block_t;
  g.slot_rows = k_block_t * HW + k_global;
  g.row_start.resize(g.nb + 1);
  for (int b = 0; b <= g.nb; ++b) g.row_start[b] = std::min(b * k_block_t, T) * HW + b * k_global;
  g.total_rows = g.row_start[g.nb];

  auto slot_of = [&](int t, int y, int x) -> int {
    const int b = t / k_block_t;
    const int local_t = t - b * k_block_t;
    return (b % k_ring) * g.slot_rows + local_t * HW + y * W + x;
  };
  auto gslot_of = [&](int b, int s) -> int {
    const int len_b = g.row_start[b + 1] - g.row_start[b];
    return (b % k_ring) * g.slot_rows + (len_b - k_global) + s;
  };

  const std::array<std::pair<int, int>, 2> shift_cfg = {{{0, 0}, {k_window / 2, k_time_shift}}};
  for (int si = 0; si < 2; ++si) {
    ShiftSchedule& sched = g.shifts[si];
    sched.shift_s = shift_cfg[si].first;
    sched.shift_t = shift_cfg[si].second;
    sched.steps.resize(g.nb);
    std::vector<int> done_at(g.nb, 0);

    for (auto [t_lo, t_hi] : axis_spans(T, sched.shift_t, k_block_t)) {
      std::set<int> blk_set = {t_lo / k_block_t, (t_hi - 1) / k_block_t};
      std::vector<int> blks(blk_set.begin(), blk_set.end());
      const int trigger_b = blks.back();
      auto& step = sched.steps[trigger_b];

      std::vector<int> gk;
      gk.reserve(blks.size() * k_global);
      for (int b : blks)
        for (int s = 0; s < k_global; ++s) gk.push_back(gslot_of(b, s));

      for (auto [y_lo, y_hi] : axis_spans(H, sched.shift_s, k_window)) {
        for (auto [x_lo, x_hi] : axis_spans(W, sched.shift_s, k_window)) {
          const int q_off = int(step.q_idx.size());
          const int k_off = int(step.k_idx.size());
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) {
                const int sl = slot_of(t, y, x);
                step.q_idx.push_back(sl);
                step.k_idx.push_back(sl);
              }
          const int q_len = int(step.q_idx.size()) - q_off;
          step.k_idx.insert(step.k_idx.end(), gk.begin(), gk.end());
          const int k_len = int(step.k_idx.size()) - k_off;
          const int win_id = int(step.descs.size());
          step.descs.push_back({q_off, q_len, k_off, k_len});
          for (int q0 = 0; q0 < q_len; q0 += 4) {
            step.tile_win.push_back(win_id);
            step.tile_q0.push_back(q0);
          }
        }
      }
      for (int b : blks) done_at[b] = std::max(done_at[b], trigger_b);
    }

    // Add each block's 5 global queries attending to its own full block.
    for (int b = 0; b < g.nb; ++b) {
      auto& step = sched.steps[b];
      const int len_b = g.row_start[b + 1] - g.row_start[b];
      const int s0 = (b % k_ring) * g.slot_rows;
      const int q_off = int(step.q_idx.size());
      const int k_off = int(step.k_idx.size());
      for (int s = 0; s < k_global; ++s) step.q_idx.push_back(gslot_of(b, s));
      for (int r = 0; r < len_b; ++r) step.k_idx.push_back(s0 + r);
      const int win_id = int(step.descs.size());
      step.descs.push_back({q_off, k_global, k_off, len_b});
      for (int q0 = 0; q0 < k_global; q0 += 4) {
        step.tile_win.push_back(win_id);
        step.tile_q0.push_back(q0);
      }
      for (int c = 0; c < g.nb; ++c)
        if (done_at[c] == b) step.blocks_done.push_back(c);
    }
  }
  return g;
}

}  // namespace

struct SolH3DWDHead::Impl {
  struct BlockWeights {
    linear::Weight qkv, out, w1, w2;
    linear::Format qkv_fmt = linear::Format::bf16;
    linear::Format out_fmt = linear::Format::bf16;
    linear::Format w1_fmt = linear::Format::bf16;
    linear::Format w2_fmt = linear::Format::bf16;
    float *norm1 = nullptr, *norm2 = nullptr, *scale1 = nullptr, *scale2 = nullptr;
  };

  Arena weights_arena;
  float *dwd_norm_w = nullptr, *dwd_norm_b = nullptr;
  __nv_bfloat16* reg_tokens = nullptr;  // [4, 2048]
  linear::Weight feature_expand;        // BF16 [8192, 5376]
  linear::Weight first_proj_out;        // BF16 [768, 2048]
  linear::Weight proj_out;              // BF16 [3072, 2048]
  float *norm_out_w = nullptr, *norm_out_b = nullptr;
  std::vector<BlockWeights> blocks;
  bool any_int8 = false;
};

SolH3DWDHead::SolH3DWDHead(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SolH3DWDHead::~SolH3DWDHead() = default;
int SolH3DWDHead::num_layers() const { return int(impl_->blocks.size()); }
bool SolH3DWDHead::is_int8() const { return impl_->any_int8; }

bool SolH3DWDHead::is_dwd_file(const std::filesystem::path& path) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    Safetensors st(path);
    const auto names = name_set(st);
    return names.contains("dwd_norm_out.linear.weight") && names.contains("dwd_pixel_refiner.register_tokens");
  } catch (...) {
    return false;
  }
}

int SolH3DWDHead::output_frames(int video_t) {
  if (video_t <= 0) return 0;
  int frames = 0;
  for (int rem = video_t; rem > 0; rem -= k_block_t) {
    const int n = std::min(k_block_t, rem);
    frames += k_first_t + (n - 1) * k_patch_t;
  }
  return frames;
}

std::unique_ptr<SolH3DWDHead> SolH3DWDHead::open(const std::filesystem::path& path, cudaStream_t stream) {
  Safetensors st(path);
  const auto names = name_set(st);
  const auto has = [&](const std::string& key) { return names.contains(key); };
  if (!has("dwd_norm_out.linear.weight") || !has("dwd_pixel_refiner.register_tokens"))
    throw std::runtime_error("dwd_head: missing SolH3DWDHead tensors in " + path.string());

  int max_blk = -1;
  for (int i = 0; i < 64; ++i) {
    if (has("dwd_pixel_refiner.blocks." + std::to_string(i) + ".norm1.weight")) max_blk = i;
    else break;
  }
  if (max_blk < 0) throw std::runtime_error("dwd_head: no dwd_pixel_refiner.blocks.* found in " + path.string());
  const int num_layers = max_blk + 1;

  auto impl = std::make_unique<Impl>();
  impl->blocks.resize(num_layers);

  // Pass 1: measure total device weight bytes.
  auto is_int8_lin = [&](const std::string& prefix) {
    return has(prefix + ".comfy_quant") && st.at(prefix + ".weight").dtype == Dtype::i8;
  };
  auto measure_lin = [&](Bump& b, const std::string& prefix, int rows, int cols, bool int8) {
    if (int8) {
      b.alloc<std::int8_t>(std::size_t(rows) * cols, 256);
      b.alloc<float>(rows, 256);
    } else {
      b.alloc<__nv_bfloat16>(std::size_t(rows) * cols, 256);
    }
    if (has(prefix + ".bias")) b.alloc<__nv_bfloat16>(rows, 256);
  };

  Bump measure = Bump::measure();
  measure.alloc<float>(std::size_t(2) * k_dit_hidden * k_t_dim, 256);
  measure.alloc<float>(std::size_t(2) * k_dit_hidden, 256);
  measure.alloc<__nv_bfloat16>(std::size_t(k_reg_tokens) * k_dim, 256);
  measure_lin(measure, "dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden, false);
  measure_lin(measure, "dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim, false);
  measure_lin(measure, "dwd_pixel_refiner.proj_out", k_proj_dim, k_dim, false);
  measure.alloc<float>(k_dim, 256);
  measure.alloc<float>(k_dim, 256);
  for (int i = 0; i < num_layers; ++i) {
    const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
    measure.alloc<float>(k_dim, 256);
    measure.alloc<float>(k_dim, 256);
    measure.alloc<float>(k_dim, 256);
    measure.alloc<float>(k_dim, 256);
    measure_lin(measure, p + "attn.to_qkv", k_qkv_dim, k_dim, is_int8_lin(p + "attn.to_qkv"));
    measure_lin(measure, p + "attn.to_out", k_dim, k_dim, is_int8_lin(p + "attn.to_out"));
    measure_lin(measure, p + "ff.w1", k_ff_w1, k_dim, is_int8_lin(p + "ff.w1"));
    measure_lin(measure, p + "ff.w2", k_dim, k_ff_dim, is_int8_lin(p + "ff.w2"));
  }
  impl->weights_arena.resize(measure.bytes());

  // Pass 2: upload weights into arena.
  Bump alloc = Bump::over(impl->weights_arena.at(0), impl->weights_arena.capacity());
  auto put_f32 = [&](const std::string& key) -> float* {
    const std::vector<float> host = read_as<float>(st, key);
    float* dev = alloc.alloc<float>(host.size(), 256);
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    return dev;
  };
  auto put_bf16 = [&](const std::string& key) -> __nv_bfloat16* {
    const std::vector<__nv_bfloat16> host = read_as<__nv_bfloat16>(st, key);
    __nv_bfloat16* dev = alloc.alloc<__nv_bfloat16>(host.size(), 256);
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    return dev;
  };
  auto put_lin = [&](const std::string& prefix, int rows, int cols, linear::Format& fmt_out) -> linear::Weight {
    linear::Weight w{};
    w.rows = rows;
    w.cols = cols;
    if (is_int8_lin(prefix)) {
      fmt_out = linear::Format::int8;
      impl->any_int8 = true;
      const TensorView& wt = st.at(prefix + ".weight");
      const std::vector<float> sc = read_as<float>(st, prefix + ".weight_scale");
      auto* codes = alloc.alloc<std::int8_t>(std::size_t(rows) * cols, 256);
      auto* scale = alloc.alloc<float>(rows, 256);
      CUDA_CHECK(cudaMemcpyAsync(codes, wt.data, std::size_t(rows) * cols, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scale, sc.data(), std::size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
      w.codes = codes;
      w.scale = scale;
    } else {
      fmt_out = linear::Format::bf16;
      w.codes = put_bf16(prefix + ".weight");
    }
    if (has(prefix + ".bias")) w.bias = put_bf16(prefix + ".bias");
    return w;
  };

  impl->dwd_norm_w = put_f32("dwd_norm_out.linear.weight");
  impl->dwd_norm_b = put_f32("dwd_norm_out.linear.bias");
  impl->reg_tokens = put_bf16("dwd_pixel_refiner.register_tokens");
  linear::Format dummy_fmt = linear::Format::bf16;
  impl->feature_expand = put_lin("dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden, dummy_fmt);
  impl->first_proj_out = put_lin("dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim, dummy_fmt);
  impl->proj_out = put_lin("dwd_pixel_refiner.proj_out", k_proj_dim, k_dim, dummy_fmt);
  impl->norm_out_w = put_f32("dwd_pixel_refiner.norm_out.weight");
  impl->norm_out_b = put_f32("dwd_pixel_refiner.norm_out.bias");

  for (int i = 0; i < num_layers; ++i) {
    const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
    auto& blk = impl->blocks[i];
    blk.norm1 = put_f32(p + "norm1.weight");
    blk.norm2 = put_f32(p + "norm2.weight");
    blk.scale1 = put_f32(p + "scale1");
    blk.scale2 = put_f32(p + "scale2");
    blk.qkv = put_lin(p + "attn.to_qkv", k_qkv_dim, k_dim, blk.qkv_fmt);
    blk.out = put_lin(p + "attn.to_out", k_dim, k_dim, blk.out_fmt);
    blk.w1 = put_lin(p + "ff.w1", k_ff_w1, k_dim, blk.w1_fmt);
    blk.w2 = put_lin(p + "ff.w2", k_dim, k_ff_dim, blk.w2_fmt);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  log("dwd_head", std::format("loaded SolH3DWDHead layers={} format={} weights_mib={:.1f}",
                              num_layers, impl->any_int8 ? "int8_convrot" : "bf16",
                              double(impl->weights_arena.capacity()) / (1024.0 * 1024.0)));
  return std::unique_ptr<SolH3DWDHead>(new SolH3DWDHead(std::move(impl)));
}

DwdOutput SolH3DWDHead::decode(const __nv_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat,
                               int video_w_lat, Arena& scratch, cudaStream_t stream) const {
  if (video_t <= 0 || video_h_lat <= 0 || video_w_lat <= 0 || (video_h_lat % 2) || (video_w_lat % 2))
    throw std::runtime_error("dwd_head: video latent dimensions must be positive with even H, W");

  const int ph = video_h_lat / 2, pw = video_w_lat / 2;
  const int T = video_t, H = video_h_lat, W = video_w_lat, HW = H * W;
  const int dit_rows = T * ph * pw;
  const DwdGeometry geo = build_geometry(T, H, W);
  const int max_block_rows = geo.slot_rows;
  const int max_block_dit_rows = k_block_t * ph * pw;
  const int total_frames = output_frames(T);
  const int out_h = H * k_patch, out_w = W * k_patch;
  const std::size_t frame_bytes = std::size_t(out_h) * out_w * 3;

  // Find max index/descriptor buffer sizes across all shifts and steps.
  std::size_t max_q_idx = 1, max_k_idx = 1, max_descs = 1, max_tiles = 1;
  for (int si = 0; si < 2; ++si) {
    for (const auto& step : geo.shifts[si].steps) {
      max_q_idx = std::max(max_q_idx, step.q_idx.size());
      max_k_idx = std::max(max_k_idx, step.k_idx.size());
      max_descs = std::max(max_descs, step.descs.size());
      max_tiles = std::max(max_tiles, step.tile_win.size());
    }
  }

  // Size scratch arena cleanly.
  const std::size_t coded_max = std::max({
      linear::coded_bytes(linear::Format::bf16, linear::Input::plain, max_block_dit_rows, k_dit_hidden),
      linear::coded_bytes(linear::Format::int8, linear::Input::plain, max_block_rows, k_dim),
      linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, max_block_rows, k_ff_dim),
      linear::coded_bytes(linear::Format::bf16, linear::Input::swiglu, max_block_rows, k_ff_dim),
  });
  const std::size_t proj_buf_elems = std::max({
      std::size_t(max_block_dit_rows) * k_expand_dim,
      std::size_t(max_block_rows) * k_qkv_dim,
      std::size_t(max_block_rows) * k_ff_w1,
      std::size_t(k_block_t * HW) * k_proj_dim,
  });

  Bump m = Bump::measure();
  m.alloc<__nv_bfloat16>(std::size_t(geo.total_rows) * k_dim, 256);      // x [total_rows, 2048]
  m.alloc<float>(std::size_t(2) * k_dit_hidden, 256);                    // scale_shift
  m.alloc<__nv_bfloat16>(std::size_t(dit_rows) * k_dit_hidden, 256);     // normed_h
  m.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);  // q_ring
  m.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);  // k_ring
  m.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);  // v_ring
  m.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);  // out_ring
  m.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256);      // x_norm
  m.alloc<__nv_bfloat16>(proj_buf_elems, 256);                           // proj_buf (expand / qkv / w1 / proj_out)
  m.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256);      // y_tmp
  m.alloc<std::byte>(coded_max, 256);                                    // coded
  m.alloc<float2>(std::size_t(max_block_rows) * k_rope_pairs, 256);      // rope
  m.alloc<int>(max_q_idx, 256);
  m.alloc<int>(max_k_idx, 256);
  m.alloc<WindowDesc>(max_descs, 256);
  m.alloc<int>(max_tiles, 256);
  m.alloc<int>(max_tiles, 256);
  m.alloc<std::uint8_t>(std::size_t(k_first_t + (k_block_t - 1) * k_patch_t) * frame_bytes, 256);  // block rgb

  if (scratch.capacity() < m.bytes()) scratch.resize(m.bytes());
  Bump a = Bump::over(scratch.at(0), scratch.capacity());
  auto* x = a.alloc<__nv_bfloat16>(std::size_t(geo.total_rows) * k_dim, 256);
  auto* scale_shift = a.alloc<float>(std::size_t(2) * k_dit_hidden, 256);
  auto* normed_h = a.alloc<__nv_bfloat16>(std::size_t(dit_rows) * k_dit_hidden, 256);
  auto* q_ring = a.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);
  auto* key_ring = a.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);
  auto* v_ring = a.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);
  auto* out_ring = a.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256);
  auto* x_norm = a.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256);
  auto* proj_buf = a.alloc<__nv_bfloat16>(proj_buf_elems, 256);
  auto* y_tmp = a.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256);
  auto* coded = a.alloc<std::byte>(coded_max, 256);
  auto* rope = a.alloc<float2>(std::size_t(max_block_rows) * k_rope_pairs, 256);
  auto* d_q_idx = a.alloc<int>(max_q_idx, 256);
  auto* d_k_idx = a.alloc<int>(max_k_idx, 256);
  auto* d_descs = a.alloc<WindowDesc>(max_descs, 256);
  auto* d_tile_win = a.alloc<int>(max_tiles, 256);
  auto* d_tile_q0 = a.alloc<int>(max_tiles, 256);
  auto* d_rgb = a.alloc<std::uint8_t>(std::size_t(k_first_t + (k_block_t - 1) * k_patch_t) * frame_bytes, 256);

  // 1. MiniMaxH3DWDNormOut
  dwd_norm_out_params_kernel<<<blocks_for(2 * k_dit_hidden, 256), 256, 0, stream>>>(
      t_emb, impl_->dwd_norm_w, impl_->dwd_norm_b, scale_shift);
  dwd_norm_out_apply_kernel<<<dit_rows, 256, 0, stream>>>(video_h, scale_shift, dit_rows, normed_h);
  CUDA_CHECK(cudaGetLastError());

  // 2. SolH3DWDHead::expand
  for (int b = 0; b < geo.nb; ++b) {
    const int t0 = b * k_block_t;
    const int n_b = std::min(k_block_t, T - t0);
    const int r0 = geo.row_start[b];
    const int r1 = geo.row_start[b + 1];
    const int b_dit_rows = n_b * ph * pw;
    const __nv_bfloat16* src_b = normed_h + std::size_t(t0 * ph * pw) * k_dit_hidden;
    const linear::Coded c = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain,
                                             src_b, b_dit_rows, k_dit_hidden, coded, stream);
    linear::multiply(linear::Format::bf16, linear::Path::base, c, impl_->feature_expand, proj_buf, stream);
    const std::size_t elems = std::size_t(n_b) * H * W * k_dim;
    expand_permute_kernel<<<blocks_for(elems, 256), 256, 0, stream>>>(
        proj_buf, n_b, ph, pw, x + std::size_t(r0) * k_dim);
    // Global rows: 4 register_tokens + 1 zero row.
    __nv_bfloat16* g_dst = x + std::size_t(r1 - k_global) * k_dim;
    CUDA_CHECK(cudaMemcpyAsync(g_dst, impl_->reg_tokens,
                               std::size_t(k_reg_tokens) * k_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(g_dst + std::size_t(k_reg_tokens) * k_dim, 0,
                               std::size_t(k_dim) * sizeof(__nv_bfloat16), stream));
  }
  CUDA_CHECK(cudaGetLastError());

  // 3. SolH3DWDHead::refine (8 NonCausalViT3DDecoder layers, ring = 2)
  auto run_lin = [&](linear::Format fmt, linear::Input in_kind, const __nv_bfloat16* in, int rows,
                     const linear::Weight& w, __nv_bfloat16* out) {
    const linear::Coded c = linear::quantize(fmt, linear::Path::base, in_kind, in, rows, w.cols, coded, stream);
    linear::multiply(fmt, linear::Path::base, c, w, out, stream);
  };

  for (int li = 0; li < int(impl_->blocks.size()); ++li) {
    const auto& blk = impl_->blocks[li];
    const auto& sched = geo.shifts[li & 1];

    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
      const int len_b = r1 - r0;
      const int n_b = (len_b - k_global) / HW;
      const int s0 = (b % k_ring) * geo.slot_rows;

      rms_norm_bf16_kernel<<<len_b, 256, 0, stream>>>(x + std::size_t(r0) * k_dim, blk.norm1, len_b, x_norm);
      run_lin(blk.qkv_fmt, linear::Input::plain, x_norm, len_b, blk.qkv, proj_buf);

      build_block_rope_kernel<<<blocks_for(len_b * k_rope_pairs, 256), 256, 0, stream>>>(
          b * k_block_t, n_b, H, W, sched.shift_s, sched.shift_t, rope);
      split_rms_rope_qkv_kernel<<<len_b * k_heads, 32, 0, stream>>>(
          proj_buf, rope, len_b,
          q_ring + std::size_t(s0) * k_dim,
          key_ring + std::size_t(s0) * k_dim,
          v_ring + std::size_t(s0) * k_dim);

      const auto& step = sched.steps[b];
      if (!step.tile_win.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_q_idx, step.q_idx.data(), step.q_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_k_idx, step.k_idx.data(), step.k_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_descs, step.descs.data(), step.descs.size() * sizeof(WindowDesc), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tile_win, step.tile_win.data(), step.tile_win.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tile_q0, step.tile_q0.data(), step.tile_q0.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        const int total_tiles = int(step.tile_win.size());
        dwd_indexed_attn_kernel<<<dim3(total_tiles, k_heads), 128, 0, stream>>>(
            q_ring, key_ring, v_ring, d_q_idx, d_k_idx, d_descs, d_tile_win, d_tile_q0, total_tiles, out_ring);
      }

      for (int c_blk : step.blocks_done) {
        const int c0 = geo.row_start[c_blk], c1 = geo.row_start[c_blk + 1];
        const int len_c = c1 - c0;
        const int cs = (c_blk % k_ring) * geo.slot_rows;
        __nv_bfloat16* xc = x + std::size_t(c0) * k_dim;
        // Post-attention out_proj + scaled residual
        run_lin(blk.out_fmt, linear::Input::plain, out_ring + std::size_t(cs) * k_dim, len_c, blk.out, y_tmp);
        add_scaled_bf16_kernel<<<blocks_for(std::size_t(len_c) * k_dim, 256), 256, 0, stream>>>(
            xc, y_tmp, blk.scale1, len_c);
        // FFN: norm2 -> w1 -> swiglu -> w2 + scaled residual
        rms_norm_bf16_kernel<<<len_c, 256, 0, stream>>>(xc, blk.norm2, len_c, x_norm);
        run_lin(blk.w1_fmt, linear::Input::plain, x_norm, len_c, blk.w1, proj_buf);
        run_lin(blk.w2_fmt, linear::Input::swiglu, proj_buf, len_c, blk.w2, y_tmp);
        add_scaled_bf16_kernel<<<blocks_for(std::size_t(len_c) * k_dim, 256), 256, 0, stream>>>(
            xc, y_tmp, blk.scale2, len_c);
      }
      CUDA_CHECK(cudaGetLastError());
    }
  }

  // 4. norm_out + first_frame_proj_out / proj_out + Sol color decode -> RGB24
  DwdOutput out;
  out.frame_count = total_frames;
  out.width = out_w;
  out.height = out_h;
  out.frames.resize(std::size_t(total_frames) * frame_bytes);

  int f_cursor = 0;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
    const int tok_rows = r1 - r0 - k_global;
    const int n_b = tok_rows / HW;
    layer_norm_bf16_kernel<<<tok_rows, 256, 0, stream>>>(
        x + std::size_t(r0) * k_dim, impl_->norm_out_w, impl_->norm_out_b, tok_rows, x_norm);

    // First latent of each block -> 1 pixel frame
    run_lin(linear::Format::bf16, linear::Input::plain, x_norm, HW, impl_->first_proj_out, proj_buf);
    unpatchify_sol_rgb_kernel<<<blocks_for(std::size_t(out_h) * out_w, 256), 256, 0, stream>>>(
        proj_buf, 1, H, W, k_first_t, d_rgb);
    int block_frames = k_first_t;

    // Remaining latents of block -> 4 pixel frames each
    if (n_b > 1) {
      const int rem_rows = (n_b - 1) * HW;
      run_lin(linear::Format::bf16, linear::Input::plain, x_norm + std::size_t(HW) * k_dim, rem_rows,
              impl_->proj_out, proj_buf);
      const int rem_f = (n_b - 1) * k_patch_t;
      unpatchify_sol_rgb_kernel<<<blocks_for(std::size_t(rem_f) * out_h * out_w, 256), 256, 0, stream>>>(
          proj_buf, n_b - 1, H, W, k_patch_t, d_rgb + frame_bytes);
      block_frames += rem_f;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(out.frames.data() + std::size_t(f_cursor) * frame_bytes, d_rgb,
                               std::size_t(block_frames) * frame_bytes, cudaMemcpyDeviceToHost, stream));
    f_cursor += block_frames;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace h3::model
