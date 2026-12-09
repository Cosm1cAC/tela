#include "kernels/sm70/sm70_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/conv/conv.h"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::sm70::conv3d {
namespace {

using namespace nvcuda;
using h3::conv::Format;
using h3::conv::Input;
using h3::conv::Path;
using h3::conv::Shape;
using h3::conv::Weight;

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kStride = kBK + 8;  // 40 halves = 80 B
constexpr int kThreads = 128;     // 4 warps: 2x2 warp grid, each 32x32 (2x2 WMMA 16x16 tiles)

struct ConvSmem {
  int row_n[kBM];
  int row_d0[kBM];
  int row_h0[kBM];
  int row_w0[kBM];
  union {
    struct {
      alignas(128) __half A[kBM * kStride];  // 64 * 40 * 2 = 5,120 B
      alignas(128) __half B[kBN * kStride];  // 64 * 40 * 2 = 5,120 B
    } main;
    alignas(128) float epi[kBM * (kBN + 4)];  // 64 * 68 * 4 = 17,408 B
  };
};
static_assert(sizeof(ConvSmem) <= 24576);

template <bool IsInt8, bool EmitMoments>
__global__ void __launch_bounds__(kThreads, 3)
conv3d_sm70_kernel(const void* __restrict__ x_codes, const float* __restrict__ x_scale, int N, int D, int H, int W,
                   int C, const void* __restrict__ w_codes, const float* __restrict__ w_scale,
                   const float* __restrict__ bias, int K, int T, int R, int S, int stride_t, int stride_hw,
                   const __half* __restrict__ residual, __half* __restrict__ y, float* __restrict__ out_moments,
                   int out_groups) {
  __shared__ ConvSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..1 -> 32 rows
  const int wn = warp & 1;   // 0..1 -> 32 cols

  const int Z = (D - T) / stride_t + 1;
  const int P = (H - R) / stride_hw + 1;
  const int Q = (W - S) / stride_hw + 1;
  const int pq = P * Q;
  const int zpq = Z * pq;
  const int M = N * zpq;

  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  if (bm >= M || bn >= K) return;

  // Precompute (n, d0, h0, w0) for the 64 output spatial rows of this CTA
  if (tid < kBM) {
    const int row = bm + tid;
    if (row < M) {
      const int q = row % Q;
      int tmp = row / Q;
      const int p = tmp % P;
      tmp /= P;
      const int z = tmp % Z;
      const int n = tmp / Z;
      sm.row_n[tid] = n;
      sm.row_d0[tid] = z * stride_t;
      sm.row_h0[tid] = p * stride_hw;
      sm.row_w0[tid] = q * stride_hw;
    } else {
      sm.row_n[tid] = -1;
      sm.row_d0[tid] = 0;
      sm.row_h0[tid] = 0;
      sm.row_w0[tid] = 0;
    }
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(acc[mi][ni], 0.0f);

  const int taps = T * R * S;
  const std::size_t w_row_stride = std::size_t(taps) * C;

  for (int t = 0; t < T; ++t) {
    for (int r_f = 0; r_f < R; ++r_f) {
      for (int s_f = 0; s_f < S; ++s_f) {
        const int tap = (t * R + r_f) * S + s_f;
        for (int c0 = 0; c0 < C; c0 += kBK) {
          // Load A (64 x 32): 2048 elems -> 128 threads * 16 elems (4 vec4s)
          for (int idx = tid; idx < (kBM * (kBK / 4)); idx += kThreads) {
            const int lr = idx >> 3;        // 0..63
            const int lc = (idx & 7) << 2;  // 0, 4, ..., 28
            const int n = sm.row_n[lr];
            __half* dst = sm.main.A + lr * kStride + lc;
            if (n >= 0) {
              const std::size_t pix =
                  ((std::size_t(n) * D + (sm.row_d0[lr] + t)) * H + (sm.row_h0[lr] + r_f)) * W + (sm.row_w0[lr] + s_f);
              const std::size_t base = pix * C + c0 + lc;
              if constexpr (IsInt8) {
                const auto* xp = static_cast<const std::int8_t*>(x_codes) + base;
                if (c0 + lc + 3 < C) {
                  const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(xp);
                  *reinterpret_cast<__half2*>(dst) =
                      __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(w & 0xffu))),
                                     __int2half_rn(int(static_cast<std::int8_t>((w >> 8) & 0xffu))));
                  *reinterpret_cast<__half2*>(dst + 2) =
                      __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((w >> 16) & 0xffu))),
                                     __int2half_rn(int(static_cast<std::int8_t>((w >> 24) & 0xffu))));
                } else {
                  for (int i = 0; i < 4; ++i)
                    dst[i] = (c0 + lc + i < C) ? __int2half_rn(int(xp[i])) : __float2half(0.f);
                }
              } else {
                const auto* xp = static_cast<const __half*>(x_codes) + base;
                if (c0 + lc + 3 < C) {
                  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(xp);
                } else {
                  for (int i = 0; i < 4; ++i) dst[i] = (c0 + lc + i < C) ? xp[i] : __float2half(0.f);
                }
              }
            } else {
              const __half2 z = __float2half2_rn(0.f);
              *reinterpret_cast<__half2*>(dst) = z;
              *reinterpret_cast<__half2*>(dst + 2) = z;
            }
          }

          // Load B (64 x 32): weight[bn + lr, tap, c0..c0+31]
          for (int idx = tid; idx < (kBN * (kBK / 4)); idx += kThreads) {
            const int lr = idx >> 3;
            const int lc = (idx & 7) << 2;
            const int gk = bn + lr;
            __half* dst = sm.main.B + lr * kStride + lc;
            if (gk < K) {
              const std::size_t base = std::size_t(gk) * w_row_stride + std::size_t(tap) * C + c0 + lc;
              if constexpr (IsInt8) {
                const auto* wp = static_cast<const std::int8_t*>(w_codes) + base;
                if (c0 + lc + 3 < C) {
                  const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(wp);
                  *reinterpret_cast<__half2*>(dst) =
                      __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(w & 0xffu))),
                                     __int2half_rn(int(static_cast<std::int8_t>((w >> 8) & 0xffu))));
                  *reinterpret_cast<__half2*>(dst + 2) =
                      __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((w >> 16) & 0xffu))),
                                     __int2half_rn(int(static_cast<std::int8_t>((w >> 24) & 0xffu))));
                } else {
                  for (int i = 0; i < 4; ++i)
                    dst[i] = (c0 + lc + i < C) ? __int2half_rn(int(wp[i])) : __float2half(0.f);
                }
              } else {
                const auto* wp = static_cast<const __half*>(w_codes) + base;
                if (c0 + lc + 3 < C) {
                  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(wp);
                } else {
                  for (int i = 0; i < 4; ++i) dst[i] = (c0 + lc + i < C) ? wp[i] : __float2half(0.f);
                }
              }
            } else {
              const __half2 z = __float2half2_rn(0.f);
              *reinterpret_cast<__half2*>(dst) = z;
              *reinterpret_cast<__half2*>(dst + 2) = z;
            }
          }
          __syncthreads();

#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
              wmma::load_matrix_sync(fa[mi], sm.main.A + (wm * 32 + mi * 16) * kStride + ks * 16, kStride);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
              wmma::load_matrix_sync(fb[ni], sm.main.B + (wn * 32 + ni * 16) * kStride + ks * 16, kStride);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
              for (int ni = 0; ni < 2; ++ni) wmma::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
          }
          __syncthreads();
        }
      }
    }
  }

  // Store accumulators into sm.epi[64][68]
  constexpr int kEpiLD = kBN + 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      wmma::store_matrix_sync(sm.epi + (wm * 32 + mi * 16) * kEpiLD + (wn * 32 + ni * 16), acc[mi][ni], kEpiLD,
                              wmma::mem_row_major);
    }
  }
  __syncthreads();

  // Epilogue: scale + bias + residual -> __half + optional GroupNorm moments (per frame, per group)
  const int per_group = EmitMoments ? (K / out_groups) : 1;
  for (int idx = tid; idx < kBM * kBN; idx += kThreads) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int row = bm + lr;
    const int col = bn + lc;
    if (row >= M || col >= K) continue;
    float v = sm.epi[lr * kEpiLD + lc];
    const float sc = IsInt8 ? (x_scale[row / zpq] * w_scale[col]) : 1.f;
    const float b = bias ? bias[col] : 0.f;
    v = fmaf(v, sc, b);
    const std::size_t at = std::size_t(row) * K + col;
    if (residual) v += __half2float(residual[at]);
    const __half yh = __float2half_rn(v);
    y[at] = yh;
    if constexpr (EmitMoments) {
      const float yf = __half2float(yh);
      const int frame = row / pq;
      const int grp = col / per_group;
      const std::size_t m_idx = (std::size_t(frame) * out_groups + grp) * 2;
      atomicAdd(&out_moments[m_idx], yf);
      atomicAdd(&out_moments[m_idx + 1], yf * yf);
    }
  }
}

}  // namespace

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream, float* out_moments, int out_groups) {
  H3_CHECK(path == Path::base || path == Path::fast, "convolve: unsupported path " + std::to_string(int(path)));
  const Shape in = x.shape;
  const bool is_int8 = (format == Format::int8 || format == Format::int8_rot);
  const int align = is_int8 ? 16 : 8;
  H3_CHECK(in.c == w.c && in.c % align == 0 && w.k % 8 == 0,
           "convolve: channels must match, input c a multiple of " + std::to_string(align) +
               ", and k a multiple of 8");
  H3_CHECK(stride_t > 0 && stride_hw > 0 && in.d >= w.t && in.h >= w.r && in.w >= w.s,
           "convolve: invalid stride or spatial extent smaller than filter");
  H3_CHECK(reinterpret_cast<std::uintptr_t>(y) % 16 == 0 &&
               (!residual || reinterpret_cast<std::uintptr_t>(residual) % 16 == 0),
           "convolve: y and residual must be 16-byte aligned");
  if (is_int8) H3_CHECK(x.scale && w.scale, "convolve: int8 requires x.scale and w.scale");

  const int z = (in.d - w.t) / stride_t + 1;
  const int p = (in.h - w.r) / stride_hw + 1;
  const int q = (in.w - w.s) / stride_hw + 1;
  if (in.n <= 0 || z <= 0 || p <= 0 || q <= 0 || w.k <= 0) return;

  const bool emit = out_moments != nullptr && out_groups > 0;
  if (emit) {
    H3_CHECK(w.k % out_groups == 0 && (w.k / out_groups == 4 || (w.k / out_groups) % 8 == 0),
             "convolve: out_moments requires k/out_groups == 4 or a multiple of 8");
    CUDA_CHECK(cudaMemsetAsync(out_moments, 0, h3::conv::moments_bytes(in.n * z, out_groups), stream));
  }

  const int M = in.n * z * p * q;
  const dim3 grid(div_up(w.k, kBN), div_up(M, kBM));
  if (is_int8) {
    if (emit)
      conv3d_sm70_kernel<true, true><<<grid, kThreads, 0, stream>>>(
          x.codes, x.scale, in.n, in.d, in.h, in.w, in.c, w.codes, w.scale, w.bias, w.k, w.t, w.r, w.s, stride_t,
          stride_hw, residual, y, out_moments, out_groups);
    else
      conv3d_sm70_kernel<true, false><<<grid, kThreads, 0, stream>>>(
          x.codes, x.scale, in.n, in.d, in.h, in.w, in.c, w.codes, w.scale, w.bias, w.k, w.t, w.r, w.s, stride_t,
          stride_hw, residual, y, nullptr, 0);
  } else {
    if (emit)
      conv3d_sm70_kernel<false, true><<<grid, kThreads, 0, stream>>>(
          x.codes, nullptr, in.n, in.d, in.h, in.w, in.c, w.codes, nullptr, w.bias, w.k, w.t, w.r, w.s, stride_t,
          stride_hw, residual, y, out_moments, out_groups);
    else
      conv3d_sm70_kernel<false, false><<<grid, kThreads, 0, stream>>>(
          x.codes, nullptr, in.n, in.d, in.h, in.w, in.c, w.codes, nullptr, w.bias, w.k, w.t, w.r, w.s, stride_t,
          stride_hw, residual, y, nullptr, 0);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::sm70::conv3d
