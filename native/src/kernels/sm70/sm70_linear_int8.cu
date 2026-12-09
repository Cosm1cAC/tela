#include "kernels/sm70/sm70_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/linear/convrot.cuh"
#include "kernels/norm/find_mod.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::sm70::linear_int8 {
namespace {

using namespace nvcuda;
using h3::linear::Coded;
using h3::linear::Gate;
using h3::linear::Weight;
using h3::linear::int8::CodedBuf;

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kPad = 8;
constexpr int kSmemStride = kBK + kPad;  // 40 halves = 80 B (16B aligned, bank-conflict-friendly)
constexpr int kThreads = 256;            // 8 warps: 4 along M (32 each), 2 along N (64 each)

constexpr int kSwiBM = 128;
constexpr int kSwiBN = 64;  // 64 gate + 64 up cols per CTA

constexpr int kSqBM = 32;
constexpr int kSqBN = 64;  // 4 sub-tiles -> 256 cols = 1 convrot group

struct GemmSmem {
  union {
    struct {
      alignas(128) __half A[2][kBM * kSmemStride];
      alignas(128) __half B[2][kBN * kSmemStride];
    } main;
    // 8 warps * 16 rows * 64 cols * 4 B = 32,768 B <= 40,960 B mainloop SMEM
    alignas(128) float epi[8][16 * 64];
  };
};
static_assert(sizeof(GemmSmem) <= 45056);

__device__ __forceinline__ void load_s8_tile_to_f16(const std::int8_t* __restrict__ src, int rows_total, int K,
                                                    int row_base, int k_base, int tile_rows, __half* __restrict__ dst,
                                                    int tid, int num_threads) {
  // Each thread loads 4 elements per step when unaligned or 16 elements when aligned.
  // Total elements = tile_rows * kBK.
  const int total_vecs4 = (tile_rows * kBK) >> 2;  // 4 elems per vec4
  const bool k_full = (k_base + kBK <= K) && ((K & 3) == 0);
  for (int idx = tid; idx < total_vecs4; idx += num_threads) {
    const int r = idx >> 3;        // 8 vec4s per 32-col row
    const int c = (idx & 7) << 2;  // 0, 4, 8, ..., 28
    const int gr = row_base + r;
    const int gc = k_base + c;
    __half* out = dst + r * kSmemStride + c;
    if (gr < rows_total && (k_full || gc + 3 < K)) {
      const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(src + std::size_t(gr) * K + gc);
      const std::int8_t b0 = static_cast<std::int8_t>(w & 0xffu);
      const std::int8_t b1 = static_cast<std::int8_t>((w >> 8) & 0xffu);
      const std::int8_t b2 = static_cast<std::int8_t>((w >> 16) & 0xffu);
      const std::int8_t b3 = static_cast<std::int8_t>((w >> 24) & 0xffu);
      *reinterpret_cast<__half2*>(out) = __halves2half2(__int2half_rn(int(b0)), __int2half_rn(int(b1)));
      *reinterpret_cast<__half2*>(out + 2) = __halves2half2(__int2half_rn(int(b2)), __int2half_rn(int(b3)));
    } else if (gr < rows_total) {
      __half h[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i] = (gc + i < K) ? __int2half_rn(int(src[std::size_t(gr) * K + gc + i])) : __float2half(0.f);
      }
      *reinterpret_cast<__half2*>(out) = __halves2half2(h[0], h[1]);
      *reinterpret_cast<__half2*>(out + 2) = __halves2half2(h[2], h[3]);
    } else {
      const __half2 z = __float2half2_rn(0.f);
      *reinterpret_cast<__half2*>(out) = z;
      *reinterpret_cast<__half2*>(out + 2) = z;
    }
  }
}

template <bool IsGate>
__global__ void __launch_bounds__(kThreads, 2)
int8_gemm_sm70_kernel(int M, int N, int K, const std::int8_t* __restrict__ A, const float* __restrict__ x_scale,
                      const std::int8_t* __restrict__ W, const float* __restrict__ w_scale,
                      const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y, Gate gate) {
  __shared__ GemmSmem smem;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 -> 32 rows each
  const int wn = warp & 1;   // 0..1 -> 64 cols each

  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  if (bm >= M || bn >= N) return;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) wmma::fill_fragment(acc[mi][ni], 0.0f);

  const int num_k_tiles = (K + kBK - 1) / kBK;
  if (num_k_tiles > 0) {
    load_s8_tile_to_f16(A, M, K, bm, 0, kBM, smem.main.A[0], tid, kThreads);
    load_s8_tile_to_f16(W, N, K, bn, 0, kBN, smem.main.B[0], tid, kThreads);
    __syncthreads();
  }

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_s8_tile_to_f16(A, M, K, bm, (kt + 1) * kBK, kBM, smem.main.A[nxt], tid, kThreads);
      load_s8_tile_to_f16(W, N, K, bn, (kt + 1) * kBK, kBN, smem.main.B[nxt], tid, kThreads);
    }

    const __half* sA = smem.main.A[cur];
    const __half* sB = smem.main.B[cur];

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        wmma::load_matrix_sync(fa[mi], sA + (wm * 32 + mi * 16) * kSmemStride + ks * 16, kSmemStride);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        wmma::load_matrix_sync(fb[ni], sB + (wn * 64 + ni * 16) * kSmemStride + ks * 16, kSmemStride);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          wmma::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: each warp writes 16x64 floats into smem.epi[warp], then 32 lanes emit 16 rows x 64 cols
  float* w_epi = smem.epi[warp];
  const int warp_n0 = bn + wn * 64;
  float ws[2], bv[2];
  const int c0 = warp_n0 + lane * 2;
  ws[0] = (c0 < N) ? w_scale[c0] : 0.f;
  ws[1] = (c0 + 1 < N) ? w_scale[c0 + 1] : 0.f;
  if (bias) {
    bv[0] = (c0 < N) ? __bfloat162float(bias[c0]) : 0.f;
    bv[1] = (c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.f;
  } else {
    bv[0] = bv[1] = 0.f;
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      wmma::store_matrix_sync(w_epi + ni * 16, acc[mi][ni], 64, wmma::mem_row_major);
    }
    __syncwarp();
    const int r_base = bm + wm * 32 + mi * 16;
    for (int r = 0; r < 16; ++r) {
      const int gr = r_base + r;
      if (gr >= M) break;
      const float xs = x_scale[gr];
      const float p0 = __fmul_rn(__fmul_rn(w_epi[r * 64 + lane * 2 + 0], xs), ws[0]);
      const float p1 = __fmul_rn(__fmul_rn(w_epi[r * 64 + lane * 2 + 1], xs), ws[1]);
      const float v0 = bias ? __fadd_rn(p0, bv[0]) : p0;
      const float v1 = bias ? __fadd_rn(p1, bv[1]) : p1;
      if constexpr (!IsGate) {
        __nv_bfloat16* dst = Y + std::size_t(gr) * N + c0;
        if (c0 + 1 < N && ((reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u)) {
          *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
        } else {
          if (c0 < N) dst[0] = __float2bfloat16_rn(v0);
          if (c0 + 1 < N) dst[1] = __float2bfloat16_rn(v1);
        }
      } else {
        const float y0 = __bfloat162float(__float2bfloat16_rn(v0));
        const float y1 = __bfloat162float(__float2bfloat16_rn(v1));
        const int h_row = gate.begin + gr;
        int mod = 0;
        if (lane == 0) mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, h_row);
        mod = __shfl_sync(0xffffffffu, mod, 0);
        const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + c0;
        __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * N + c0;
        if (c0 + 1 < N) {
          const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr));
          const float2 gv = *reinterpret_cast<const float2*>(g_ptr);
          *reinterpret_cast<__nv_bfloat162*>(h_ptr) =
              __floats2bfloat162_rn(fmaf(y0, gv.x, hv.x), fmaf(y1, gv.y, hv.y));
        } else if (c0 < N) {
          h_ptr[0] = __float2bfloat16_rn(fmaf(y0, g_ptr[0], __bfloat162float(h_ptr[0])));
        }
      }
    }
    __syncwarp();
  }
}

__device__ __forceinline__ float silu_mul(float g, float u) {
  return (g / (1.0f + expf(-g))) * u;
}

struct SwiSmem {
  union {
    struct {
      alignas(128) __half A[2][kSwiBM * kSmemStride];
      alignas(128) __half Bg[2][kSwiBN * kSmemStride];
      alignas(128) __half Bu[2][kSwiBN * kSmemStride];
    } main;
    // 8 warps * 16 rows * 64 floats (32 gate + 32 up) = 32,768 B <= 40,960 B
    alignas(128) float epi[8][16 * 64];
  };
};
static_assert(sizeof(SwiSmem) <= 45056);

__global__ void __launch_bounds__(kThreads, 2)
int8_swiglu_sm70_kernel(int M, int H, int K, const std::int8_t* __restrict__ A, const float* __restrict__ x_scale,
                        const std::int8_t* __restrict__ W, const float* __restrict__ w_scale,
                        const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y) {
  __shared__ SwiSmem smem;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 -> 32 rows each
  const int wn = warp & 1;   // 0..1 -> 32 cols each (both gate & up!)

  const int bm = int(blockIdx.y) * kSwiBM;
  const int bn = int(blockIdx.x) * kSwiBN;
  if (bm >= M || bn >= H) return;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> ag[2][2], au[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      wmma::fill_fragment(ag[mi][ni], 0.0f);
      wmma::fill_fragment(au[mi][ni], 0.0f);
    }

  const std::int8_t* W_up = W + std::size_t(H) * K;
  const int num_k_tiles = (K + kBK - 1) / kBK;
  if (num_k_tiles > 0) {
    load_s8_tile_to_f16(A, M, K, bm, 0, kSwiBM, smem.main.A[0], tid, kThreads);
    load_s8_tile_to_f16(W, H, K, bn, 0, kSwiBN, smem.main.Bg[0], tid, kThreads);
    load_s8_tile_to_f16(W_up, H, K, bn, 0, kSwiBN, smem.main.Bu[0], tid, kThreads);
    __syncthreads();
  }

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_s8_tile_to_f16(A, M, K, bm, (kt + 1) * kBK, kSwiBM, smem.main.A[nxt], tid, kThreads);
      load_s8_tile_to_f16(W, H, K, bn, (kt + 1) * kBK, kSwiBN, smem.main.Bg[nxt], tid, kThreads);
      load_s8_tile_to_f16(W_up, H, K, bn, (kt + 1) * kBK, kSwiBN, smem.main.Bu[nxt], tid, kThreads);
    }
    const __half* sA = smem.main.A[cur];
    const __half* sBg = smem.main.Bg[cur];
    const __half* sBu = smem.main.Bu[cur];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbg[2], fbu[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        wmma::load_matrix_sync(fa[mi], sA + (wm * 32 + mi * 16) * kSmemStride + ks * 16, kSmemStride);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        wmma::load_matrix_sync(fbg[ni], sBg + (wn * 32 + ni * 16) * kSmemStride + ks * 16, kSmemStride);
        wmma::load_matrix_sync(fbu[ni], sBu + (wn * 32 + ni * 16) * kSmemStride + ks * 16, kSmemStride);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          wmma::mma_sync(ag[mi][ni], fa[mi], fbg[ni], ag[mi][ni]);
          wmma::mma_sync(au[mi][ni], fa[mi], fbu[ni], au[mi][ni]);
        }
      }
    }
    __syncthreads();
  }

  float* w_epi = smem.epi[warp];  // 16 x 64: cols [0..31]=gate, cols [32..63]=up
  const int col = bn + wn * 32 + lane;
  const float wsg = (col < H) ? w_scale[col] : 0.f;
  const float wsu = (col < H) ? w_scale[H + col] : 0.f;
  const float bg = (bias && col < H) ? __bfloat162float(bias[col]) : 0.f;
  const float bu = (bias && col < H) ? __bfloat162float(bias[H + col]) : 0.f;

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    wmma::store_matrix_sync(w_epi + 0, ag[mi][0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(w_epi + 16, ag[mi][1], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(w_epi + 32, au[mi][0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(w_epi + 48, au[mi][1], 64, wmma::mem_row_major);
    __syncwarp();
    const int r_base = bm + wm * 32 + mi * 16;
    for (int r = 0; r < 16; ++r) {
      const int gr = r_base + r;
      if (gr >= M) break;
      const float xs = x_scale[gr];
      const float gv = __fadd_rn(__fmul_rn(__fmul_rn(w_epi[r * 64 + lane], xs), wsg), bg);
      const float uv = __fadd_rn(__fmul_rn(__fmul_rn(w_epi[r * 64 + 32 + lane], xs), wsu), bu);
      if (col < H) Y[std::size_t(gr) * H + col] = __float2bfloat16_rn(silu_mul(gv, uv));
    }
    __syncwarp();
  }
}

__device__ __forceinline__ std::uint32_t pack_s8x4_fast(float a, float b, float c, float d) {
  const std::uint32_t lo = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(a)),
                                       static_cast<std::uint32_t>(__float2int_rn(b)), 0x0040);
  const std::uint32_t hi = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(c)),
                                       static_cast<std::uint32_t>(__float2int_rn(d)), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

struct SqSmem {
  alignas(128) __nv_bfloat16 sX[kSqBM * 256];  // 32 * 256 * 2 = 16,384 B
  union {
    struct {
      alignas(128) __half A[2][kSqBM * kSmemStride];   // 2 * 32 * 40 * 2 = 5,120 B
      alignas(128) __half Bg[2][kSqBN * kSmemStride];  // 2 * 64 * 40 * 2 = 10,240 B
      alignas(128) __half Bu[2][kSqBN * kSmemStride];  // 2 * 64 * 40 * 2 = 10,240 B
    } main;
    // 8 warps: 2 warps along M (16 rows each) x 4 warps along N (16 cols each) -> 8 * 16 * 32 * 4 = 16,384 B
    alignas(128) float epi[8][16 * 32];
    alignas(128) float rot[16 * h3::linear::k_convrot_group16_smem_stride];
  };
};
static_assert(sizeof(SqSmem) <= 45056);

template <bool EmitAct>
__global__ void __launch_bounds__(kThreads, 2)
int8_swiglu_quant_sm70_kernel(int M, int H, int K, const std::int8_t* __restrict__ A, const float* __restrict__ x_scale,
                              const std::int8_t* __restrict__ W, const float* __restrict__ w_scale,
                              const __nv_bfloat16* __restrict__ bias, std::int8_t* __restrict__ fc2_codes,
                              unsigned* __restrict__ row_peak_u32, float* __restrict__ group_peak,
                              __nv_bfloat16* __restrict__ act_out) {
  __shared__ SqSmem smem;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;  // 0..1 -> 16 rows each (total 32)
  const int wn = warp & 3;   // 0..3 -> 16 cols each (total 64 per sub-tile)

  const int bm = int(blockIdx.y) * kSqBM;
  const int tg = int(blockIdx.x);
  const int n_groups = H >> 8;
  if (bm >= M || tg >= n_groups) return;

  const std::int8_t* W_up = W + std::size_t(H) * K;
  const int num_k_tiles = (K + kBK - 1) / kBK;

  for (int sub = 0; sub < 4; ++sub) {
    const int bn = tg * 256 + sub * kSqBN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> ag, au;
    wmma::fill_fragment(ag, 0.0f);
    wmma::fill_fragment(au, 0.0f);

    if (num_k_tiles > 0) {
      load_s8_tile_to_f16(A, M, K, bm, 0, kSqBM, smem.main.A[0], tid, kThreads);
      load_s8_tile_to_f16(W, H, K, bn, 0, kSqBN, smem.main.Bg[0], tid, kThreads);
      load_s8_tile_to_f16(W_up, H, K, bn, 0, kSqBN, smem.main.Bu[0], tid, kThreads);
      __syncthreads();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
      const int cur = kt & 1;
      const int nxt = cur ^ 1;
      if (kt + 1 < num_k_tiles) {
        load_s8_tile_to_f16(A, M, K, bm, (kt + 1) * kBK, kSqBM, smem.main.A[nxt], tid, kThreads);
        load_s8_tile_to_f16(W, H, K, bn, (kt + 1) * kBK, kSqBN, smem.main.Bg[nxt], tid, kThreads);
        load_s8_tile_to_f16(W_up, H, K, bn, (kt + 1) * kBK, kSqBN, smem.main.Bu[nxt], tid, kThreads);
      }
      const __half* sA = smem.main.A[cur];
      const __half* sBg = smem.main.Bg[cur];
      const __half* sBu = smem.main.Bu[cur];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbg, fbu;
        wmma::load_matrix_sync(fa, sA + (wm * 16) * kSmemStride + ks * 16, kSmemStride);
        wmma::load_matrix_sync(fbg, sBg + (wn * 16) * kSmemStride + ks * 16, kSmemStride);
        wmma::load_matrix_sync(fbu, sBu + (wn * 16) * kSmemStride + ks * 16, kSmemStride);
        wmma::mma_sync(ag, fa, fbg, ag);
        wmma::mma_sync(au, fa, fbu, au);
      }
      __syncthreads();
    }

    float* w_epi = smem.epi[warp];  // 16 x 32: [0..15]=gate, [16..31]=up
    wmma::store_matrix_sync(w_epi + 0, ag, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(w_epi + 16, au, 32, wmma::mem_row_major);
    __syncwarp();

    const int c_in_16 = lane & 15;
    const int r_half = lane >> 4;  // 0 or 1
    const int col = bn + wn * 16 + c_in_16;
    const float wsg = w_scale[col];
    const float wsu = w_scale[H + col];
    const float bg = bias ? __bfloat162float(bias[col]) : 0.f;
    const float bu = bias ? __bfloat162float(bias[H + col]) : 0.f;

    for (int r0 = 0; r0 < 16; r0 += 2) {
      const int r_loc = r0 + r_half;
      const int r_tile = wm * 16 + r_loc;
      const int gr = bm + r_tile;
      if (gr < M) {
        const float xs = x_scale[gr];
        const float gv = __fadd_rn(__fmul_rn(__fmul_rn(w_epi[r_loc * 32 + c_in_16], xs), wsg), bg);
        const float uv = __fadd_rn(__fmul_rn(__fmul_rn(w_epi[r_loc * 32 + 16 + c_in_16], xs), wsu), bu);
        const __nv_bfloat16 yv = __float2bfloat16_rn(silu_mul(gv, uv));
        smem.sX[r_tile * 256 + sub * 64 + wn * 16 + c_in_16] = yv;
        if constexpr (EmitAct) act_out[std::size_t(gr) * H + col] = yv;
      }
    }
    __syncthreads();
  }

  // ConvRot + groupwise quantize on the 32 x 256 tile in smem.sX (16 half-warps -> 2 passes of 16 rows)
  const int sub_hw = lane >> 4;
  const int t16 = lane & 15;
  const int hw = warp * 2 + sub_hw;
  const unsigned half_mask = sub_hw == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm_rot = smem.rot + hw * h3::linear::k_convrot_group16_smem_stride;

  for (int pass = 0; pass < 2; ++pass) {
    const int r_tile = pass * 16 + hw;
    const int gr = bm + r_tile;
    if (gr < M) {
      float v[16];
      const __nv_bfloat16* sp = &smem.sX[r_tile * 256 + t16 * 16];
      const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(sp);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float2 f = __bfloat1622float2(p2[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
      }
      h3::linear::rotate_group16(v, sm_rot, t16, half_mask);
      float g_peak = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) g_peak = fmaxf(g_peak, fabsf(v[j]));
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) g_peak = fmaxf(g_peak, __shfl_xor_sync(half_mask, g_peak, off));
      if (t16 == 0) {
        atomicMax(row_peak_u32 + gr, __float_as_uint(g_peak));
        group_peak[std::size_t(gr) * n_groups + tg] = g_peak;
      }
      const float inv_g = 127.f / fmaxf(g_peak, 1e-30f);
      std::int8_t* dst = fc2_codes + std::size_t(gr) * H + tg * 256 + t16 * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(
          pack_s8x4_fast(v[0] * inv_g, v[1] * inv_g, v[2] * inv_g, v[3] * inv_g),
          pack_s8x4_fast(v[4] * inv_g, v[5] * inv_g, v[6] * inv_g, v[7] * inv_g),
          pack_s8x4_fast(v[8] * inv_g, v[9] * inv_g, v[10] * inv_g, v[11] * inv_g),
          pack_s8x4_fast(v[12] * inv_g, v[13] * inv_g, v[14] * inv_g, v[15] * inv_g));
    }
  }
}

__global__ void __launch_bounds__(256, 4)
finalize_swiglu_quant_sm70_kernel(int rows, int h, std::int8_t* __restrict__ codes, float* __restrict__ scale,
                                  const unsigned* __restrict__ row_peak_u32, const float* __restrict__ group_peak) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const float r_peak = __uint_as_float(row_peak_u32[row]);
  const float top = fmaxf(r_peak, 1e-30f);
  if (tid == 0) scale[row] = top / 127.f;
  if (!(r_peak > 0.f)) return;
  const float inv_r = 1.f / r_peak;
  const int n_groups = h >> 8;
  const int chunks = h >> 4;
  auto* row_u4 = reinterpret_cast<uint4*>(codes + std::size_t(row) * h);
  const float* gp = group_peak + std::size_t(row) * n_groups;
  for (int ch = tid; ch < chunks; ch += 256) {
    const float g_peak = gp[ch >> 4];
    if (g_peak <= 0.f || g_peak == r_peak) continue;
    const float ratio = g_peak * inv_r;
    const uint4 raw = row_u4[ch];
    const auto* b = reinterpret_cast<const std::int8_t*>(&raw);
    row_u4[ch] = make_uint4(
        pack_s8x4_fast(float(b[0]) * ratio, float(b[1]) * ratio, float(b[2]) * ratio, float(b[3]) * ratio),
        pack_s8x4_fast(float(b[4]) * ratio, float(b[5]) * ratio, float(b[6]) * ratio, float(b[7]) * ratio),
        pack_s8x4_fast(float(b[8]) * ratio, float(b[9]) * ratio, float(b[10]) * ratio, float(b[11]) * ratio),
        pack_s8x4_fast(float(b[12]) * ratio, float(b[13]) * ratio, float(b[14]) * ratio, float(b[15]) * ratio));
  }
}

}  // namespace

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " +
                             std::to_string(w.cols));
  if (x.rows == 0 || w.rows == 0) return;
  const dim3 grid(div_up(w.rows, kBN), div_up(x.rows, kBM));
  int8_gemm_sm70_kernel<false><<<grid, kThreads, 0, stream>>>(
      x.rows, w.rows, w.cols, static_cast<const std::int8_t*>(x.codes), x.scale,
      static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, Gate{});
  CUDA_CHECK(cudaGetLastError());
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) +
                             " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0)
    throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
      throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0 || w.rows == 0) return;
  const dim3 grid(div_up(w.rows, kBN), div_up(x.rows, kBM));
  int8_gemm_sm70_kernel<true><<<grid, kThreads, 0, stream>>>(
      x.rows, w.rows, w.cols, static_cast<const std::int8_t*>(x.codes), x.scale,
      static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, nullptr, gate);
  CUDA_CHECK(cudaGetLastError());
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) +
                             " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0)
    throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  const int h = w.rows / 2;
  const dim3 grid(div_up(h, kSwiBN), div_up(x.rows, kSwiBM));
  int8_swiglu_sm70_kernel<<<grid, kThreads, 0, stream>>>(
      x.rows, h, w.cols, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes),
      w.scale, w.bias, y);
  CUDA_CHECK(cudaGetLastError());
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_codes_mem, void* scratch_f32,
                               cudaStream_t stream, __nv_bfloat16* act_out) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu_quantize: x.cols != w.cols");
  if (w.rows % 512 != 0)
    throw std::invalid_argument("int8 multiply_swiglu_quantize: weight rows must be a multiple of 512");
  if (w.cols % 16 != 0)
    throw std::invalid_argument("int8 multiply_swiglu_quantize: weight cols must be a multiple of 16");
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  const CodedBuf out = h3::linear::int8::coded_at(fc2_codes_mem, m, h);
  if (m == 0) return out.view();
  auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_f32);
  const std::size_t peak_bytes = round_up(std::size_t(m) * sizeof(unsigned), std::size_t(256));
  auto* row_peak_u32 = reinterpret_cast<unsigned*>(scratch_bytes);
  auto* group_peak = reinterpret_cast<float*>(scratch_bytes + peak_bytes);
  CUDA_CHECK(cudaMemsetAsync(row_peak_u32, 0, std::size_t(m) * sizeof(unsigned), stream));

  const dim3 grid(h >> 8, div_up(m, kSqBM));
  if (act_out) {
    int8_swiglu_quant_sm70_kernel<true><<<grid, kThreads, 0, stream>>>(
        m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes), w.scale,
        w.bias, out.codes, row_peak_u32, group_peak, act_out);
  } else {
    int8_swiglu_quant_sm70_kernel<false><<<grid, kThreads, 0, stream>>>(
        m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes), w.scale,
        w.bias, out.codes, row_peak_u32, group_peak, nullptr);
  }
  CUDA_CHECK(cudaGetLastError());
  finalize_swiglu_quant_sm70_kernel<<<m, 256, 0, stream>>>(m, h, out.codes, out.scale, row_peak_u32, group_peak);
  CUDA_CHECK(cudaGetLastError());
  return out.view();
}

}  // namespace h3::sm70::linear_int8
