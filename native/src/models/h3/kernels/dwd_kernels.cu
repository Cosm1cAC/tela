#include "models/h3/kernels/dwd_kernels.h"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <cstddef>
#include <numbers>

namespace h3::model::dwd {
namespace {

__device__ __constant__ float k_color_mean[3] = {-0.03f, -0.088f, -0.188f};
__device__ __constant__ float k_color_std[3] = {0.458f, 0.448f, 0.45f};

__global__ void project_norm_params_kernel(const float* __restrict__ t_emb, const float* __restrict__ weight,
                                           const float* __restrict__ bias, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(bias[col]);
  const float* w_row = weight + std::size_t(col) * k_t_dim;
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    acc = fma(double(tk / (1.f + expf(-tk))), double(w_row[k]), acc);
  }
  out[col] = __double2float_rn(acc);
}

__global__ void expand_permute_kernel(const __nv_bfloat16* __restrict__ src, int n_b, int ph, int pw,
                                      __nv_bfloat16* __restrict__ dst) {
  const int h = ph * 2, w = pw * 2;
  const std::size_t total = std::size_t(n_b) * h * w * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % k_dim);
  std::size_t rem = idx / k_dim;
  const int x = int(rem % w);
  rem /= w;
  const int y = int(rem % h);
  const int t = int(rem / h);
  const std::size_t src_row = (std::size_t(t) * ph + (y >> 1)) * pw + (x >> 1);
  const int src_col = (((y & 1) * 2 + (x & 1)) * k_dim) + d;
  dst[idx] = src[src_row * k_expand_dim + src_col];
}

__global__ void build_block_rope_kernel(int t0, int n_b, int h, int w, int shift_s, int shift_t,
                                        float2* __restrict__ rope) {
  const int tok_rows = n_b * h * w;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (tok_rows + k_global) * k_rope_pairs) return;
  const int row = idx / k_rope_pairs, pair = idx % k_rope_pairs;
  if (row >= tok_rows) {
    rope[idx] = make_float2(1.f, 0.f);
    return;
  }
  const int x = row % w, rem = row / w, y = rem % h, t = t0 + rem / h;
  const int axis = pair / 8, freq_i = pair % 8;
  float coord = 0.f;
  if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
  else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  const float angle = 2.f * std::numbers::pi_v<float> * coord * powf(k_rope_theta, -float(freq_i) / 8.f);
  float s = 0.f, c = 1.f;
  sincosf(angle, &s, &c);
  rope[idx] = make_float2(c, s);
}

__global__ void split_rms_rope_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope,
                                          int rows, __nv_bfloat16* __restrict__ q_dst,
                                          __nv_bfloat16* __restrict__ k_dst, __nv_bfloat16* __restrict__ v_dst) {
  const int rh = blockIdx.x;
  if (rh >= rows * k_heads) return;
  const int lane = threadIdx.x, row = rh / k_heads, head = rh % k_heads;
  const __nv_bfloat16* base = qkv + std::size_t(row) * k_qkv_dim + std::size_t(head) * (3 * k_head_dim);
  const std::size_t dst_off = std::size_t(rh) * k_head_dim;

  v_dst[dst_off + lane] = base[2 * k_head_dim + lane];
  v_dst[dst_off + lane + 32] = base[2 * k_head_dim + lane + 32];

  const float2* rp = rope + std::size_t(row) * k_rope_pairs;
  for (int which = 0; which < 2; ++which) {
    const __nv_bfloat16* src = base + which * k_head_dim;
    __nv_bfloat16* dst = (which == 0 ? q_dst : k_dst) + dst_off;
    const float a = __bfloat162float(src[lane]), b = __bfloat162float(src[lane + 32]);
    float ss = a * a + b * b;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / float(k_head_dim) + k_dec_eps);

    __shared__ float s_val[64];
    s_val[lane] = a * inv;
    s_val[lane + 32] = b * inv;
    __syncwarp();
    float out_lo = s_val[lane], out_hi = s_val[lane + 32];
    if (lane < k_rope_pairs) {
      const float2 cs = rp[lane];
      out_lo = s_val[lane] * cs.x - s_val[lane + k_rope_pairs] * cs.y;
    } else if (lane < 2 * k_rope_pairs) {
      const int p = lane - k_rope_pairs;
      const float2 cs = rp[p];
      out_lo = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    if (lane + 32 < 2 * k_rope_pairs) {
      const int p = lane + 32 - k_rope_pairs;
      const float2 cs = rp[p];
      out_hi = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    dst[lane] = __float2bfloat16_rn(out_lo);
    dst[lane + 32] = __float2bfloat16_rn(out_hi);
    __syncwarp();
  }
}

__global__ void __launch_bounds__(128)
indexed_attn_kernel(const __nv_bfloat16* __restrict__ q_ring, const __nv_bfloat16* __restrict__ k_ring,
                    const __nv_bfloat16* __restrict__ v_ring, const int* __restrict__ q_idx,
                    const int* __restrict__ k_idx, const WindowDesc* __restrict__ descs,
                    const int* __restrict__ tile_win, const int* __restrict__ tile_q0, int total_tiles,
                    __nv_bfloat16* __restrict__ out_ring) {
  const int tile = blockIdx.x, head = blockIdx.y;
  if (tile >= total_tiles) return;

  const WindowDesc desc = descs[tile_win[tile]];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q_local = tile_q0[tile] + warp;
  const bool valid_q = q_local < desc.q_len;

  __shared__ float s_q[4][k_head_dim], s_p[4][32];
  __shared__ __nv_bfloat16 s_k[32][k_head_dim], s_v[32][k_head_dim];

  const int q_slot = valid_q ? q_idx[desc.q_off + q_local] : 0;
  if (valid_q) {
    const __nv_bfloat16* qp = q_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    s_q[warp][lane] = __bfloat162float(qp[lane]);
    s_q[warp][lane + 32] = __bfloat162float(qp[lane + 32]);
  }

  float m_i = -1e30f, l_i = 0.f, o0 = 0.f, o1 = 0.f;
  constexpr float k_scale = 0.125f;

  for (int k0 = 0; k0 < desc.k_len; k0 += 32) {
    const int k_rows = min(32, desc.k_len - k0);
    for (int r = warp; r < k_rows; r += 4) {
      const std::size_t off = (std::size_t(k_idx[desc.k_off + k0 + r]) * k_heads + head) * k_head_dim;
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
        score = dot * k_scale;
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

__global__ void unpatchify_rgb_kernel(const __nv_bfloat16* __restrict__ patches, int n_lat, int h, int w, int pt,
                                      std::uint8_t* __restrict__ rgb_out) {
  const int img_h = h * k_patch, img_w = w * k_patch;
  const std::size_t total = std::size_t(n_lat * pt) * img_h * img_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;
  const int px = int(pix % img_w);
  std::size_t rem = pix / img_w;
  const int py = int(rem % img_h), pf = int(rem / img_h);
  const std::size_t row = (std::size_t(pf / pt) * h + (py / k_patch)) * w + (px / k_patch);
  const __nv_bfloat16* pr = patches + row * (3 * pt * k_patch * k_patch);
  std::uint8_t* out = rgb_out + pix * 3;
  for (int c = 0; c < 3; ++c) {
    const int col = (((c * pt + (pf % pt)) * k_patch + (py % k_patch)) * k_patch) + (px % k_patch);
    const float v = fminf(fmaxf(__bfloat162float(pr[col]) * k_color_std[c] + k_color_mean[c], -1.f), 1.f);
    out[c] = std::uint8_t(min(max(int(rintf((v * 0.5f + 0.5f) * 255.f)), 0), 255));
  }
}

}

void project_norm_params(const float* t_emb, const float* weight, const float* bias, float* out,
                         cudaStream_t stream) {
  project_norm_params_kernel<<<blocks_for(2 * k_dit_hidden, 256), 256, 0, stream>>>(t_emb, weight, bias, out);
  CUDA_CHECK(cudaGetLastError());
}

void expand_permute(const __nv_bfloat16* src, int n_b, int ph, int pw, __nv_bfloat16* dst,
                    cudaStream_t stream) {
  if (n_b <= 0 || ph <= 0 || pw <= 0) return;
  const std::size_t total = std::size_t(n_b) * (ph * 2) * (pw * 2) * k_dim;
  expand_permute_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src, n_b, ph, pw, dst);
  CUDA_CHECK(cudaGetLastError());
}

void build_block_rope(int t0, int n_b, int h, int w, int shift_s, int shift_t, float2* rope,
                      cudaStream_t stream) {
  const int total = (n_b * h * w + k_global) * k_rope_pairs;
  if (total <= 0) return;
  build_block_rope_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(t0, n_b, h, w, shift_s, shift_t, rope);
  CUDA_CHECK(cudaGetLastError());
}

void split_rms_rope_qkv(const __nv_bfloat16* qkv, const float2* rope, int rows,
                        __nv_bfloat16* q_dst, __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                        cudaStream_t stream) {
  if (rows <= 0) return;
  split_rms_rope_qkv_kernel<<<rows * k_heads, 32, 0, stream>>>(qkv, rope, rows, q_dst, k_dst, v_dst);
  CUDA_CHECK(cudaGetLastError());
}

void indexed_attend(const __nv_bfloat16* q_ring, const __nv_bfloat16* k_ring,
                    const __nv_bfloat16* v_ring, const int* q_idx, const int* k_idx,
                    const WindowDesc* descs, const int* tile_win, const int* tile_q0,
                    int total_tiles, __nv_bfloat16* out_ring, cudaStream_t stream) {
  if (total_tiles <= 0) return;
  indexed_attn_kernel<<<dim3(total_tiles, k_heads), 128, 0, stream>>>(
      q_ring, k_ring, v_ring, q_idx, k_idx, descs, tile_win, tile_q0, total_tiles, out_ring);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_rgb(const __nv_bfloat16* patches, int n_lat, int h, int w, int pt,
                    std::uint8_t* rgb_out, cudaStream_t stream) {
  if (n_lat <= 0 || h <= 0 || w <= 0 || pt <= 0) return;
  const std::size_t total = std::size_t(n_lat * pt) * (h * k_patch) * (w * k_patch);
  unpatchify_rgb_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(patches, n_lat, h, w, pt, rgb_out);
  CUDA_CHECK(cudaGetLastError());
}

}
