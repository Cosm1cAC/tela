#include "kernels/sm70/sm70_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace h3::sm70::bf16_gemm {
namespace {

using namespace nvcuda;
using h3::linear::DenseGemm;

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kStride = kBK + 8;  // 40 halves = 80 B
constexpr int kThreads = 128;     // 4 warps: 2x2 warp grid, each 32x32 (2x2 WMMA tiles)

struct Bf16GemmSmem {
  alignas(128) float s_amax[4];
  union {
    struct {
      alignas(128) __half A[kBM * kStride];  // 5,120 B
      alignas(128) __half B[kBN * kStride];  // 5,120 B
      alignas(128) float tmp[4][16 * 32];    // 8,192 B (for dynamic tile rescaling when |v| > 16384)
    } main;
    alignas(128) float epi[kBM * (kBN + 4)];  // 17,408 B
  };
};
static_assert(sizeof(Bf16GemmSmem) <= 24576);

template <bool TransX, bool TransW, bool OutF32>
__global__ void __launch_bounds__(kThreads, 3)
bf16_gemm_sm70_kernel(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, void* __restrict__ Y,
                      const void* __restrict__ bias, int M, int N, int K, std::int64_t ldx, std::int64_t ldw,
                      std::int64_t ldy, std::int64_t stride_x, std::int64_t stride_w, std::int64_t stride_y,
                      float alpha, float beta) {
  __shared__ Bf16GemmSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..1 -> 32 rows
  const int wn = warp & 1;   // 0..1 -> 32 cols

  const int b = int(blockIdx.z);
  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  if (bm >= M || bn >= N) return;

  const __nv_bfloat16* Xb = X + std::int64_t(b) * stride_x;
  const __nv_bfloat16* Wb = W + std::int64_t(b) * stride_w;

  // Per-lane FP32 accumulators for 32x32 warp tile (1024 / 32 = 32 floats)
  // Layout: acc[mi][rh][r] for mi in 0..1, rh in 0..1, r in 0..7, col = wn*32 + lane.
  float acc[2][2][8];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int r = 0; r < 8; ++r) acc[mi][rh][r] = 0.f;

  for (int k0 = 0; k0 < K; k0 += kBK) {
    // Pass 1: find max abs in this K-tile for X and W so BF16->FP16 never overflows (> 16384)
    float local_ax = 0.f, local_aw = 0.f;
    for (int idx = tid; idx < kBM * kBK; idx += kThreads) {
      const int lr = idx >> 5, lc = idx & 31;
      const int gr = bm + lr, gk = k0 + lc;
      if (gr < M && gk < K) {
        const float v = __bfloat162float(TransX ? Xb[std::int64_t(gk) * ldx + gr] : Xb[std::int64_t(gr) * ldx + gk]);
        local_ax = fmaxf(local_ax, fabsf(v));
      }
    }
    for (int idx = tid; idx < kBN * kBK; idx += kThreads) {
      const int lr = idx >> 5, lc = idx & 31;
      const int gn = bn + lr, gk = k0 + lc;
      if (gn < N && gk < K) {
        const float v = __bfloat162float(TransW ? Wb[std::int64_t(gn) * ldw + gk] : Wb[std::int64_t(gk) * ldw + gn]);
        local_aw = fmaxf(local_aw, fabsf(v));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_ax = fmaxf(local_ax, __shfl_xor_sync(0xffffffffu, local_ax, off));
      local_aw = fmaxf(local_aw, __shfl_xor_sync(0xffffffffu, local_aw, off));
    }
    if (lane == 0) sm.s_amax[warp] = local_ax;
    __syncthreads();
    const float max_x = fmaxf(fmaxf(sm.s_amax[0], sm.s_amax[1]), fmaxf(sm.s_amax[2], sm.s_amax[3]));
    __syncthreads();
    if (lane == 0) sm.s_amax[warp] = local_aw;
    __syncthreads();
    const float max_w = fmaxf(fmaxf(sm.s_amax[0], sm.s_amax[1]), fmaxf(sm.s_amax[2], sm.s_amax[3]));

    const float sx = (max_x > 16384.f) ? (max_x / 16384.f) : 1.f;
    const float sw = (max_w > 16384.f) ? (max_w / 16384.f) : 1.f;
    const float inv_sx = (sx > 1.f) ? (1.f / sx) : 1.f;
    const float inv_sw = (sw > 1.f) ? (1.f / sw) : 1.f;
    const float tile_scale = sx * sw;

    // Load A and B into smem as safe FP16
    for (int idx = tid; idx < kBM * kBK; idx += kThreads) {
      const int lr = idx >> 5, lc = idx & 31;
      const int gr = bm + lr, gk = k0 + lc;
      float v = 0.f;
      if (gr < M && gk < K) {
        v = __bfloat162float(TransX ? Xb[std::int64_t(gk) * ldx + gr] : Xb[std::int64_t(gr) * ldx + gk]) * inv_sx;
      }
      sm.main.A[lr * kStride + lc] = __float2half_rn(v);
    }
    for (int idx = tid; idx < kBN * kBK; idx += kThreads) {
      const int lr = idx >> 5, lc = idx & 31;
      const int gn = bn + lr, gk = k0 + lc;
      float v = 0.f;
      if (gn < N && gk < K) {
        v = __bfloat162float(TransW ? Wb[std::int64_t(gn) * ldw + gk] : Wb[std::int64_t(gk) * ldw + gn]) * inv_sw;
      }
      sm.main.B[lr * kStride + lc] = __float2half_rn(v);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> t_acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(t_acc[mi][ni], 0.0f);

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
        for (int ni = 0; ni < 2; ++ni) wmma::mma_sync(t_acc[mi][ni], fa[mi], fb[ni], t_acc[mi][ni]);
    }

    float* wtmp = sm.main.tmp[warp];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      wmma::store_matrix_sync(wtmp + 0, t_acc[mi][0], 32, wmma::mem_row_major);
      wmma::store_matrix_sync(wtmp + 16, t_acc[mi][1], 32, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
#pragma unroll
        for (int r = 0; r < 8; ++r)
          acc[mi][rh][r] = fmaf(wtmp[(rh * 8 + r) * 32 + lane], tile_scale, acc[mi][rh][r]);
      __syncwarp();
    }
    __syncthreads();
  }

  constexpr int kEpiLD = kBN + 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int r = 0; r < 8; ++r) sm.epi[(wm * 32 + mi * 16 + rh * 8 + r) * kEpiLD + (wn * 32 + lane)] = acc[mi][rh][r];
  __syncthreads();

  for (int idx = tid; idx < kBM * kBN; idx += kThreads) {
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = bm + lr, gc = bn + lc;
    if (gr >= M || gc >= N) continue;
    float v = sm.epi[lr * kEpiLD + lc] * alpha;
    const std::int64_t y_off = std::int64_t(b) * stride_y + std::int64_t(gr) * ldy + gc;
    if constexpr (OutF32) {
      float* yp = static_cast<float*>(Y) + y_off;
      if (beta != 0.f) v = fmaf(beta, *yp, v);
      if (bias) v += static_cast<const float*>(bias)[gc];
      *yp = v;
    } else {
      __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(Y) + y_off;
      if (beta != 0.f) v = fmaf(beta, __bfloat162float(*yp), v);
      if (bias) v += __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[gc]);
      *yp = __float2bfloat16_rn(v);
    }
  }
}

}  // namespace

bool try_run(const DenseGemm& g, cudaStream_t stream) {
  if (g.ab_type != CUDA_R_16BF || (g.cd_type != CUDA_R_16BF && g.cd_type != CUDA_R_32F)) return false;
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : (g.trans_w ? g.k : g.n);
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : (g.trans_x ? g.m : g.k);
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  const int batches = g.batches > 0 ? g.batches : 1;
  const dim3 grid(div_up(g.n, kBN), div_up(g.m, kBM), batches);

  auto launch = [&]<bool TX, bool TW, bool F32>() {
    bf16_gemm_sm70_kernel<TX, TW, F32><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(g.x), static_cast<const __nv_bfloat16*>(g.w), g.y, g.bias, g.m, g.n, g.k,
        ldx, ldw, ldy, g.stride_x, g.stride_w, g.stride_y, g.alpha, g.beta);
    CUDA_CHECK(cudaGetLastError());
  };
  const bool f32 = (g.cd_type == CUDA_R_32F);
  if (!g.trans_x && g.trans_w) {
    if (f32) launch.template operator()<false, true, true>();
    else launch.template operator()<false, true, false>();
  } else if (!g.trans_x && !g.trans_w) {
    if (f32) launch.template operator()<false, false, true>();
    else launch.template operator()<false, false, false>();
  } else if (g.trans_x && g.trans_w) {
    if (f32) launch.template operator()<true, true, true>();
    else launch.template operator()<true, true, false>();
  } else {
    if (f32) launch.template operator()<true, false, true>();
    else launch.template operator()<true, false, false>();
  }
  return true;
}

}  // namespace h3::sm70::bf16_gemm
