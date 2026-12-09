#include "kernels/sm70/sm70_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/int4_common.cuh"
#include "kernels/norm/find_mod.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::sm70 {
namespace {

using namespace nvcuda;
using h3::linear::Coded;
using h3::linear::Gate;
using h3::linear::SwiGLUBranch;
using h3::linear::Weight;
using h3::linear::int4::detail::EpilogueKind;
using h3::linear::int4::detail::kMaxSwiGLUBranches;
using h3::linear::int4::detail::SwiGLUQuantArgs;
using h3::linear::int4::detail::load_inv_smooth;
using h3::linear::int4::detail::plan_swiglu_quant;
using h3::linear::int4::detail::quantize_group_pack;
using h3::linear::int4::detail::quantize_group_s8_pack;
using h3::linear::int4::detail::validate_gemm_args;
using h3::linear::int4::detail::walsh_hadamard;
using h3::linear::int4::detail::walsh_hadamard_unscaled;

// Tile sizes designed to fit <= 48 KB SMEM (2 CTAs/SM on V100 96 KB SMEM) with zero register spills.
constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 64;       // Matches smallest GroupSize=64 cleanly (and divides 128, 256)
constexpr int kStride = 72;   // 64 + 8 halves = 144 B (16B aligned, avoids bank conflicts)
constexpr int kThreads = 128; // 4 warps: 2 along M (32 rows each), 2 along N (32 cols each)

struct W4GemmSmem {
  union {
    struct {
      alignas(128) __half A[kBM * kStride];   // 64 * 72 * 2 = 9,216 B
      alignas(128) __half B[kBN * kStride];   // 64 * 72 * 2 = 9,216 B
      alignas(128) float sA[kBM];             // 256 B
      alignas(128) float sB[kBN];             // 256 B
      alignas(128) float tmp[4][16 * 32];     // 4 warps * 512 * 4 = 8,192 B (per-group WMMA dump)
    } main;
    // DualSwiGLU: B holds 32 gate + 32 up (kBN=64), or for Plain/Gate holds 64 output cols.
    alignas(128) float epi[kBM * (kBN + 4)];  // 64 * 68 * 4 = 17,408 B
  };
};
static_assert(sizeof(W4GemmSmem) <= 32768);

__device__ __forceinline__ __half2 unpack_s4_byte_to_h2(std::uint8_t b) {
  const int lo = static_cast<int>(static_cast<std::int8_t>(b << 4)) >> 4;
  const int hi = static_cast<int>(static_cast<std::int8_t>(b)) >> 4;
  return __halves2half2(__int2half_rn(lo), __int2half_rn(hi));
}

template <bool ActIsInt4>
__device__ __forceinline__ void load_act_k64(const void* __restrict__ q_x, int M, int K, int bm, int k0,
                                             __half* __restrict__ dst, int tid) {
  if constexpr (ActIsInt4) {
    // 64 rows * 32 bytes/row = 2048 bytes; 128 threads -> 16 bytes (32 s4 elems) per thread
    const auto* src = static_cast<const std::uint8_t*>(q_x);
    const int k_bytes = K >> 1;
    for (int idx = tid; idx < (kBM * 8); idx += kThreads) {  // 8 uint32 (32 bytes = 64 s4) per row
      const int r = idx >> 3;
      const int w4 = idx & 7;  // 4 bytes = 8 s4 elements
      const int gr = bm + r;
      __half* out = dst + r * kStride + w4 * 8;
      if (gr < M) {
        const std::uint32_t word =
            *reinterpret_cast<const std::uint32_t*>(src + std::size_t(gr) * k_bytes + (k0 >> 1) + w4 * 4);
        *reinterpret_cast<__half2*>(out + 0) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>(word & 0xffu));
        *reinterpret_cast<__half2*>(out + 2) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 8) & 0xffu));
        *reinterpret_cast<__half2*>(out + 4) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 16) & 0xffu));
        *reinterpret_cast<__half2*>(out + 6) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 24) & 0xffu));
      } else {
        const __half2 z = __float2half2_rn(0.f);
        *reinterpret_cast<__half2*>(out + 0) = z;
        *reinterpret_cast<__half2*>(out + 2) = z;
        *reinterpret_cast<__half2*>(out + 4) = z;
        *reinterpret_cast<__half2*>(out + 6) = z;
      }
    }
  } else {
    const auto* src = static_cast<const std::int8_t*>(q_x);
    for (int idx = tid; idx < (kBM * 16); idx += kThreads) {  // 16 uint32 (64 int8) per row
      const int r = idx >> 4;
      const int w4 = idx & 15;
      const int gr = bm + r;
      __half* out = dst + r * kStride + w4 * 4;
      if (gr < M) {
        const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(src + std::size_t(gr) * K + k0 + w4 * 4);
        const std::int8_t b0 = static_cast<std::int8_t>(w & 0xffu);
        const std::int8_t b1 = static_cast<std::int8_t>((w >> 8) & 0xffu);
        const std::int8_t b2 = static_cast<std::int8_t>((w >> 16) & 0xffu);
        const std::int8_t b3 = static_cast<std::int8_t>((w >> 24) & 0xffu);
        *reinterpret_cast<__half2*>(out + 0) = __halves2half2(__int2half_rn(int(b0)), __int2half_rn(int(b1)));
        *reinterpret_cast<__half2*>(out + 2) = __halves2half2(__int2half_rn(int(b2)), __int2half_rn(int(b3)));
      } else {
        const __half2 z = __float2half2_rn(0.f);
        *reinterpret_cast<__half2*>(out + 0) = z;
        *reinterpret_cast<__half2*>(out + 2) = z;
      }
    }
  }
}

template <bool IsDual>
__device__ __forceinline__ int map_w_row(int bn, int n_half, int r) {
  if constexpr (IsDual) return (r < 32) ? (bn + r) : (n_half + bn + (r - 32));
  else return bn + r;
}

template <bool IsDual>
__device__ __forceinline__ bool valid_w_row(int bn, int N, int n_half, int r) {
  if constexpr (IsDual) return (r < 32) ? (bn + r < n_half) : (bn + (r - 32) < n_half);
  else return (bn + r) < N;
}

template <bool IsDual>
__device__ __forceinline__ void load_weight_s4_k64(const std::uint8_t* __restrict__ q_w, int N, int K, int bn, int k0,
                                                   __half* __restrict__ dst, int tid) {
  const int n_half = N >> 1;
  const int k_bytes = K >> 1;
  for (int idx = tid; idx < (kBN * 8); idx += kThreads) {
    const int r = idx >> 3;
    const int w4 = idx & 7;
    __half* out = dst + r * kStride + w4 * 8;
    if (valid_w_row<IsDual>(bn, N, n_half, r)) {
      const int gr = map_w_row<IsDual>(bn, n_half, r);
      const std::uint32_t word =
          *reinterpret_cast<const std::uint32_t*>(q_w + std::size_t(gr) * k_bytes + (k0 >> 1) + w4 * 4);
      *reinterpret_cast<__half2*>(out + 0) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>(word & 0xffu));
      *reinterpret_cast<__half2*>(out + 2) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 8) & 0xffu));
      *reinterpret_cast<__half2*>(out + 4) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 16) & 0xffu));
      *reinterpret_cast<__half2*>(out + 6) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 24) & 0xffu));
    } else {
      const __half2 z = __float2half2_rn(0.f);
      *reinterpret_cast<__half2*>(out + 0) = z;
      *reinterpret_cast<__half2*>(out + 2) = z;
      *reinterpret_cast<__half2*>(out + 4) = z;
      *reinterpret_cast<__half2*>(out + 6) = z;
    }
  }
}

// Accumulates low-rank BF16 branch (mid[M, R] @ up[N, R]^T) into float epi[64][68] (or register tile) safely in FP32.
template <bool IsDual>
__device__ __forceinline__ void add_lowrank_to_epi(float* __restrict__ epi, int epi_ld,
                                                   const __nv_bfloat16* __restrict__ mid,
                                                   const __nv_bfloat16* __restrict__ up, int M, int N, int R, int bm,
                                                   int bn, int tid) {
  if (R <= 0 || !mid || !up) return;
  const int n_half = N >> 1;
  // 64 * 64 = 4096 outputs, 128 threads -> 32 outputs per thread; R is typically 32 or 64.
  for (int idx = tid; idx < kBM * kBN; idx += kThreads) {
    const int r = idx >> 6;
    const int c = idx & 63;
    const int gr = bm + r;
    if (gr >= M || !valid_w_row<IsDual>(bn, N, n_half, c)) continue;
    const int gc = map_w_row<IsDual>(bn, n_half, c);
    const __nv_bfloat16* mp = mid + std::size_t(gr) * R;
    const __nv_bfloat16* up_p = up + std::size_t(gc) * R;
    float sum = 0.f;
    for (int k = 0; k < R; k += 2) {
      const float2 m2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(mp + k));
      const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(up_p + k));
      sum = fmaf(m2.x, u2.x, fmaf(m2.y, u2.y, sum));
    }
    epi[r * epi_ld + c] += sum;
  }
}

template <bool ActIsInt4, bool IsDual, int GroupSize>
__device__ __forceinline__ void run_w4_wmma_tile(W4GemmSmem& sm, const void* q_x, const __half* s_x,
                                                 const std::uint8_t* q_w, const __half* w_scale, int M, int N, int K,
                                                 int s_x_stride, int w_scale_stride, int bm, int bn, int tid, int warp,
                                                 int lane, float (&out_acc)[2][2][8]) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  constexpr int kSubTiles = GroupSize / kBK;
  const int wm = warp >> 1;  // 0..1 -> 32 rows
  const int wn = warp & 1;   // 0..1 -> 32 cols
  const int n_half = N >> 1;

  // Each thread holds 2 (mi) x 2 (ni) x 8 floats = 32 floats corresponding to 32x32 warp tile (1024 / 32 = 32 floats/lane!)
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 8; ++e) out_acc[mi][ni][e] = 0.f;

  const int num_groups = K / GroupSize;
  for (int g = 0; g < num_groups; ++g) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> g_acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(g_acc[mi][ni], 0.0f);

    if (tid < kBM) {
      const int gr = bm + tid;
      sm.main.sA[tid] = (gr < M) ? __half2float(s_x[std::size_t(g) * s_x_stride + gr]) : 0.f;
    } else {
      const int c = tid - kBM;
      sm.main.sB[c] = valid_w_row<IsDual>(bn, N, n_half, c)
                          ? __half2float(w_scale[std::size_t(g) * w_scale_stride + map_w_row<IsDual>(bn, n_half, c)])
                          : 0.f;
    }

#pragma unroll
    for (int sub = 0; sub < kSubTiles; ++sub) {
      const int k0 = g * GroupSize + sub * kBK;
      load_act_k64<ActIsInt4>(q_x, M, K, bm, k0, sm.main.A, tid);
      load_weight_s4_k64<IsDual>(q_w, N, K, bn, k0, sm.main.B, tid);
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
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
          for (int ni = 0; ni < 2; ++ni) wmma::mma_sync(g_acc[mi][ni], fa[mi], fb[ni], g_acc[mi][ni]);
      }
      __syncthreads();
    }

    // Scale group accumulator by sA[r] * sB[c] into out_acc (via tiny 2 KB/warp sm.main.tmp[warp])
    float* wtmp = sm.main.tmp[warp];  // 16 x 32 floats
    const int c_base = wn * 32;
    const float sb = sm.main.sB[c_base + lane];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      wmma::store_matrix_sync(wtmp + 0, g_acc[mi][0], 32, wmma::mem_row_major);
      wmma::store_matrix_sync(wtmp + 16, g_acc[mi][1], 32, wmma::mem_row_major);
      __syncwarp();
      // 32 lanes cover 32 cols; iterate 16 rows in 2 chunks of 8 -> store in out_acc[mi][0..1][0..7]
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int lr = rh * 8 + r;
          const float sa = sm.main.sA[wm * 32 + mi * 16 + lr];
          out_acc[mi][rh][r] = fmaf(wtmp[lr * 32 + lane], sa * sb, out_acc[mi][rh][r]);
        }
      }
      __syncwarp();
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float silu_mul(float g, float u) {
  return __fdividef(g, 1.0f + __expf(-g)) * u;
}

struct W4GemmArgs {
  const void* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, w_scale_stride, rank;
};

template <bool ActIsInt4, EpilogueKind Epilogue, int GroupSize, bool HasBias>
__global__ void __launch_bounds__(kThreads, 2) w4_gemm_sm70_kernel(W4GemmArgs a) {
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  __shared__ W4GemmSmem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * (kDual ? 32 : kBN);
  const int n_half = a.N >> 1;
  if (bm >= a.M || (kDual ? (bn >= n_half) : (bn >= a.N))) return;

  float acc[2][2][8];
  run_w4_wmma_tile<ActIsInt4, kDual, GroupSize>(sm, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, a.N, a.K, a.s_x_stride,
                                                a.w_scale_stride, bm, bn, tid, warp, lane, acc);

  // Write acc into sm.epi[64][68]
  constexpr int kEpiLD = kBN + 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int lr = wm * 32 + mi * 16 + rh * 8 + r;
        const int lc = wn * 32 + lane;
        sm.epi[lr * kEpiLD + lc] = acc[mi][rh][r];
      }
    }
  }
  __syncthreads();

  if (a.rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
    add_lowrank_to_epi<kDual>(sm.epi, kEpiLD, a.lora_t, a.lora_up, a.M, a.N, a.rank, bm, bn, tid);
    __syncthreads();
  }

  if constexpr (kDual) {
    // 64 rows x 32 cols output (cols 0..31 = gate, cols 32..63 = up)
    for (int idx = tid; idx < kBM * 32; idx += kThreads) {
      const int r = idx >> 5;
      const int c = idx & 31;
      const int gr = bm + r;
      const int gc = bn + c;
      if (gr < a.M && gc < n_half) {
        const float gv = sm.epi[r * kEpiLD + c];
        const float uv = sm.epi[r * kEpiLD + 32 + c];
        a.y[std::size_t(gr) * n_half + gc] = __float2bfloat16_rn(silu_mul(gv, uv));
      }
    }
  } else if constexpr (Epilogue == EpilogueKind::Plain) {
    for (int idx = tid; idx < kBM * kBN; idx += kThreads) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int gr = bm + r;
      const int gc = bn + c;
      if (gr < a.M && gc < a.N) {
        float v = sm.epi[r * kEpiLD + c];
        if constexpr (HasBias) v += __bfloat162float(a.bias[gc]);
        a.y[std::size_t(gr) * a.N + gc] = __float2bfloat16_rn(v);
      }
    }
  } else {
    // Gate epilogue: gate.h[begin + gr, gc] += (v + bias) * gate.table[mod, gc]
    for (int r = warp; r < kBM; r += 4) {
      const int gr = bm + r;
      if (gr >= a.M) continue;
      const int h_row = a.gate.begin + gr;
      int mod = 0;
      if (lane == 0) mod = norm::find_mod(a.gate.ranges, a.gate.count, a.gate.row_mod, h_row);
      mod = __shfl_sync(0xffffffffu, mod, 0);
      const float* g_row = a.gate.table + std::size_t(mod) * a.gate.stride;
      __nv_bfloat16* h_row_ptr = a.gate.h + std::size_t(h_row) * a.N;
#pragma unroll
      for (int c_off = 0; c_off < kBN; c_off += 32) {
        const int c = c_off + lane;
        const int gc = bn + c;
        if (gc < a.N) {
          float v = sm.epi[r * kEpiLD + c];
          if constexpr (HasBias) v += __bfloat162float(a.bias[gc]);
          const float yv = __bfloat162float(__float2bfloat16_rn(v));
          const float h_cur = __bfloat162float(h_row_ptr[gc]);
          h_row_ptr[gc] = __float2bfloat16_rn(fmaf(yv, g_row[gc], h_cur));
        }
      }
    }
  }
}

// SwiGLU + quantize + fc2.lora_down kernel for both w4a8 (g=256, r=32) and int4 (g=128,r=64 or g=256,r=32).
// Processes kBM_SQ=32 rows x GroupSize cols per CTA, keeping total SMEM <= 44 KB!
constexpr int kSqBM = 32;

struct W4SqSmem {
  alignas(128) __nv_bfloat16 sX[kSqBM * 256];  // up to 32 * 256 * 2 = 16,384 B
  union {
    struct {
      alignas(128) __half A[kSqBM * kStride];  // 32 * 72 * 2 = 4,608 B
      alignas(128) __half B[kBN * kStride];    // 64 * 72 * 2 = 9,216 B
      alignas(128) float sA[kSqBM];            // 128 B
      alignas(128) float sB[kBN];              // 256 B
      alignas(128) float tmp[4][16 * 32];      // 8,192 B
    } main;
    alignas(128) float epi[kSqBM * (kBN + 4)];  // 32 * 68 * 4 = 8,704 B
  };
};
static_assert(sizeof(W4SqSmem) <= 45056);

template <bool ActIsInt4, int GroupSize, int Rank, bool EmitAct>
__global__ void __launch_bounds__(kThreads, 2)
w4_swiglu_quant_sm70_kernel(SwiGLUQuantArgs<std::conditional_t<ActIsInt4, std::uint8_t, std::int8_t>> a) {
  static_assert(GroupSize == 128 || GroupSize == 256);
  constexpr int kSubTiles = GroupSize / kBK;
  constexpr int kOutSubTiles = GroupSize / 32;  // 4 for g=128, 8 for g=256
  constexpr int kEpiLD = kBN + 4;

  __shared__ W4SqSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..1 -> 16 rows each (total 32)
  const int wn = warp & 1;   // 0..1 -> 32 cols each (wn=0: gate, wn=1: up)

  const int bm = int(blockIdx.y) * kSqBM;
  const int tg = int(blockIdx.x);
  const int bn_grp = tg * GroupSize;
  const int N = a.N_half * 2;
  if (bm >= a.M || bn_grp >= a.N_half) return;

  // Step 1: Compute 32 x GroupSize SwiGLU output into sm.sX[32][GroupSize]
  for (int out_sub = 0; out_sub < kOutSubTiles; ++out_sub) {
    const int bn = bn_grp + out_sub * 32;

    float acc[2][8];  // 16 rows x 32 cols per warp -> 512 / 32 = 16 floats/lane
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int r = 0; r < 8; ++r) acc[rh][r] = 0.f;

    const int num_groups = a.K / GroupSize;
    for (int g = 0; g < num_groups; ++g) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> g_acc[2];
      wmma::fill_fragment(g_acc[0], 0.0f);
      wmma::fill_fragment(g_acc[1], 0.0f);

      if (tid < kSqBM) {
        const int gr = bm + tid;
        sm.main.sA[tid] = (gr < a.M) ? __half2float(a.s_x[std::size_t(g) * a.s_x_stride + gr]) : 0.f;
      } else if (tid >= 64) {
        const int c = tid - 64;
        sm.main.sB[c] = valid_w_row<true>(bn, N, a.N_half, c)
                            ? __half2float(a.w_scale[std::size_t(g) * N + map_w_row<true>(bn, a.N_half, c)])
                            : 0.f;
      }

#pragma unroll
      for (int sub = 0; sub < kSubTiles; ++sub) {
        const int k0 = g * GroupSize + sub * kBK;
        // Load 32 x 64 activation tile
        if constexpr (ActIsInt4) {
          const auto* src = static_cast<const std::uint8_t*>(a.q_x);
          const int k_bytes = a.K >> 1;
          for (int idx = tid; idx < (kSqBM * 8); idx += kThreads) {
            const int r = idx >> 3, w4 = idx & 7, gr = bm + r;
            __half* out = sm.main.A + r * kStride + w4 * 8;
            if (gr < a.M) {
              const std::uint32_t word =
                  *reinterpret_cast<const std::uint32_t*>(src + std::size_t(gr) * k_bytes + (k0 >> 1) + w4 * 4);
              *reinterpret_cast<__half2*>(out + 0) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>(word & 0xffu));
              *reinterpret_cast<__half2*>(out + 2) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 8) & 0xffu));
              *reinterpret_cast<__half2*>(out + 4) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 16) & 0xffu));
              *reinterpret_cast<__half2*>(out + 6) = unpack_s4_byte_to_h2(static_cast<std::uint8_t>((word >> 24) & 0xffu));
            } else {
              const __half2 z = __float2half2_rn(0.f);
              *reinterpret_cast<__half2*>(out + 0) = z;
              *reinterpret_cast<__half2*>(out + 2) = z;
              *reinterpret_cast<__half2*>(out + 4) = z;
              *reinterpret_cast<__half2*>(out + 6) = z;
            }
          }
        } else {
          const auto* src = static_cast<const std::int8_t*>(a.q_x);
          for (int idx = tid; idx < (kSqBM * 16); idx += kThreads) {
            const int r = idx >> 4, w4 = idx & 15, gr = bm + r;
            __half* out = sm.main.A + r * kStride + w4 * 4;
            if (gr < a.M) {
              const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(src + std::size_t(gr) * a.K + k0 + w4 * 4);
              const std::int8_t b0 = static_cast<std::int8_t>(w & 0xffu);
              const std::int8_t b1 = static_cast<std::int8_t>((w >> 8) & 0xffu);
              const std::int8_t b2 = static_cast<std::int8_t>((w >> 16) & 0xffu);
              const std::int8_t b3 = static_cast<std::int8_t>((w >> 24) & 0xffu);
              *reinterpret_cast<__half2*>(out + 0) = __halves2half2(__int2half_rn(int(b0)), __int2half_rn(int(b1)));
              *reinterpret_cast<__half2*>(out + 2) = __halves2half2(__int2half_rn(int(b2)), __int2half_rn(int(b3)));
            } else {
              const __half2 z = __float2half2_rn(0.f);
              *reinterpret_cast<__half2*>(out + 0) = z;
              *reinterpret_cast<__half2*>(out + 2) = z;
            }
          }
        }
        load_weight_s4_k64<true>(a.q_w, N, a.K, bn, k0, sm.main.B, tid);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
          wmma::load_matrix_sync(fa, sm.main.A + (wm * 16) * kStride + ks * 16, kStride);
          wmma::load_matrix_sync(fb0, sm.main.B + (wn * 32 + 0) * kStride + ks * 16, kStride);
          wmma::load_matrix_sync(fb1, sm.main.B + (wn * 32 + 16) * kStride + ks * 16, kStride);
          wmma::mma_sync(g_acc[0], fa, fb0, g_acc[0]);
          wmma::mma_sync(g_acc[1], fa, fb1, g_acc[1]);
        }
        __syncthreads();
      }

      float* wtmp = sm.main.tmp[warp];
      wmma::store_matrix_sync(wtmp + 0, g_acc[0], 32, wmma::mem_row_major);
      wmma::store_matrix_sync(wtmp + 16, g_acc[1], 32, wmma::mem_row_major);
      __syncwarp();
      const float sb = sm.main.sB[wn * 32 + lane];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int lr = rh * 8 + r;
          const float sa = sm.main.sA[wm * 16 + lr];
          acc[rh][r] = fmaf(wtmp[lr * 32 + lane], sa * sb, acc[rh][r]);
        }
      }
      __syncwarp();
      __syncthreads();
    }

    // Store warp accumulators to sm.epi[32][68]
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int lr = wm * 16 + rh * 8 + r;
        const int lc = wn * 32 + lane;
        sm.epi[lr * kEpiLD + lc] = acc[rh][r];
      }
    }
    __syncthreads();

    // Add fc1 SVDQuant low-rank branch + optional extra LoRA branches
    auto add_lr32 = [&](const __nv_bfloat16* mid, const __nv_bfloat16* up, int R) {
      if (R <= 0 || !mid || !up) return;
      for (int idx = tid; idx < kSqBM * kBN; idx += kThreads) {
        const int r = idx >> 6, c = idx & 63, gr = bm + r;
        if (gr >= a.M || !valid_w_row<true>(bn, N, a.N_half, c)) continue;
        const int gc = map_w_row<true>(bn, a.N_half, c);
        const __nv_bfloat16* mp = mid + std::size_t(gr) * R;
        const __nv_bfloat16* up_p = up + std::size_t(gc) * R;
        float sum = 0.f;
        for (int k = 0; k < R; k += 2) {
          const float2 m2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(mp + k));
          const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(up_p + k));
          sum = fmaf(m2.x, u2.x, fmaf(m2.y, u2.y, sum));
        }
        sm.epi[r * kEpiLD + c] += sum;
      }
    };
    if (a.fc1_rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
      add_lr32(a.lora_t, a.lora_up, a.fc1_rank);
    }
    for (int bi = 0; bi < a.branch_count; ++bi) {
      add_lr32(a.branches[bi].mid, a.branches[bi].up, a.branches[bi].rank);
    }
    __syncthreads();

    // Compute SwiGLU -> sm.sX[32][GroupSize] (+ optional act_out)
    for (int idx = tid; idx < kSqBM * 32; idx += kThreads) {
      const int r = idx >> 5, c = idx & 31;
      const int gr = bm + r, gc = bn + c;
      if (gr < a.M && gc < a.N_half) {
        const __nv_bfloat16 yv = __float2bfloat16_rn(silu_mul(sm.epi[r * kEpiLD + c], sm.epi[r * kEpiLD + 32 + c]));
        sm.sX[r * GroupSize + out_sub * 32 + c] = yv;
        if constexpr (EmitAct) a.act_out[std::size_t(gr) * a.N_half + gc] = yv;
      }
    }
    __syncthreads();
  }

  // Step 2: Quantize sm.sX[32][GroupSize] -> fc2_codes + fc2_s_x
  // For GroupSize=256: 32 lanes = 1 full warp per row (8 elems/lane).
  // For GroupSize=128: 16 lanes = 1 half-warp per row (8 elems/lane).
  if constexpr (GroupSize == 256) {
    float inv_sm[8];
    load_inv_smooth(a.fc2_smooth, bn_grp + lane * 8, inv_sm);
    for (int r = warp; r < kSqBM; r += 4) {
      const int gr = bm + r;
      if (gr >= a.M) continue;
      float v[8];
      const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&sm.sX[r * 256 + lane * 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p2[j]);
        v[2 * j] = f.x * inv_sm[2 * j];
        v[2 * j + 1] = f.y * inv_sm[2 * j + 1];
      }
      __half s_h;
      if constexpr (ActIsInt4) {
        walsh_hadamard<256>(v, lane);
        const std::uint32_t pk = quantize_group_pack<256>(v, 1.f, s_h);
        *reinterpret_cast<std::uint32_t*>(a.fc2_codes + std::size_t(gr) * (a.N_half >> 1) + (bn_grp >> 1) +
                                          lane * 4) = pk;
      } else {
        walsh_hadamard_unscaled<256>(v, lane);
        const uint2 pk = quantize_group_s8_pack<256, true>(v, s_h);
        *reinterpret_cast<uint2*>(a.fc2_codes + std::size_t(gr) * a.N_half + bn_grp + lane * 8) = pk;
      }
      if (lane == 0) a.fc2_s_x[std::size_t(tg) * a.fc2_s_stride + gr] = s_h;
    }
  } else {
    // GroupSize == 128 (int4 only): 8 half-warps across 4 warps
    const int hw = warp * 2 + (lane >> 4);
    const int l16 = lane & 15;
    float inv_sm[8];
    load_inv_smooth(a.fc2_smooth, bn_grp + l16 * 8, inv_sm);
    for (int r = hw; r < kSqBM; r += 8) {
      const int gr = bm + r;
      if (gr >= a.M) continue;
      float v[8];
      const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&sm.sX[r * 128 + l16 * 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p2[j]);
        v[2 * j] = f.x * inv_sm[2 * j];
        v[2 * j + 1] = f.y * inv_sm[2 * j + 1];
      }
      __half s_h;
      walsh_hadamard<128>(v, l16);
      const std::uint32_t pk = quantize_group_pack<128>(v, 1.f, s_h);
      *reinterpret_cast<std::uint32_t*>(a.fc2_codes + std::size_t(gr) * (a.N_half >> 1) + (bn_grp >> 1) + l16 * 4) =
          pk;
      if (l16 == 0) a.fc2_s_x[std::size_t(tg) * a.fc2_s_stride + gr] = s_h;
    }
  }

  // Step 3: Compute fc2_lora_down partial: sX[32, GroupSize] @ fc2_lora_down[Rank, bn_grp..bn_grp+GroupSize-1]^T
  // For Rank=32 (g=256): write directly to part_base = fc2_lora_t_f32 + tg * M * 32.
  // For Rank=64 (g=128): atomicAdd to fc2_lora_t_f32 + gr * 64 + rk.
  for (int idx = tid; idx < kSqBM * Rank; idx += kThreads) {
    const int r = idx / Rank;
    const int rk = idx - r * Rank;
    const int gr = bm + r;
    if (gr >= a.M) continue;
    const __nv_bfloat16* xp = &sm.sX[r * GroupSize];
    const __nv_bfloat16* lp = a.fc2_lora_down + std::size_t(rk) * a.N_half + bn_grp;
    float sum = 0.f;
    for (int c = 0; c < GroupSize; c += 2) {
      const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp + c));
      const float2 l2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(lp + c));
      sum = fmaf(x2.x, l2.x, fmaf(x2.y, l2.y, sum));
    }
    if constexpr (GroupSize == 256) {
      a.fc2_lora_t_f32[std::size_t(tg) * std::size_t(a.M) * Rank + std::size_t(gr) * Rank + rk] = sum;
    } else {
      atomicAdd(&a.fc2_lora_t_f32[std::size_t(gr) * Rank + rk], sum);
    }
  }
}

__global__ void cast_f32_to_bf16_sm70_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                             int total) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void reduce_lora_t_r32_sm70_kernel(const float* __restrict__ partials, __nv_bfloat16* __restrict__ dst,
                                              int rows, int g_tiles) {
  const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = rows * 32;
  if (idx >= total) return;
  const std::size_t stride = std::size_t(rows) * 32;
  float sum = 0.f;
  for (int tg = 0; tg < g_tiles; ++tg) sum += partials[std::size_t(tg) * stride + idx];
  dst[idx] = __float2bfloat16_rn(sum);
}

template <bool ActIsInt4, EpilogueKind Epilogue>
void launch_w4_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream,
                    const char* tag) {
  if (x.rows == 0 || w.rows == 0) {
    H3_CHECK(x.cols == w.cols, std::string(tag) + ": activations have " + std::to_string(x.cols) +
                                   " cols, weight has " + std::to_string(w.cols));
    return;
  }
  const int grp = validate_gemm_args<Epilogue>(x, w, tag);
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  const int n_tiles = kDual ? div_up(w.rows / 2, 32) : div_up(w.rows, kBN);
  const int m_tiles = div_up(x.rows, kBM);
  const dim3 grid(n_tiles, m_tiles);
  W4GemmArgs args{
      x.codes,
      x.group_scale,
      x.lora_t,
      static_cast<const std::uint8_t*>(w.codes),
      w.w_scale,
      w.lora_up,
      w.bias,
      y,
      gate,
      x.rows,
      w.rows,
      w.cols,
      x.scale_stride,
      w.scale_stride > 0 ? w.scale_stride : w.rows,
      w.rank,
  };
  auto run = [&]<int G, bool HasBias>() {
    w4_gemm_sm70_kernel<ActIsInt4, Epilogue, G, HasBias><<<grid, kThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
  };
  auto run_bias = [&]<bool HasBias>() {
    if (grp == 256) run.template operator()<256, HasBias>();
    else if (grp == 128) run.template operator()<128, HasBias>();
    else run.template operator()<64, HasBias>();
  };
  if constexpr (!kDual) {
    if (w.bias != nullptr) {
      run_bias.template operator()<true>();
      return;
    }
  }
  run_bias.template operator()<false>();
}

}  // namespace

namespace linear_w4a8 {

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4_gemm<false, EpilogueKind::Plain>(x, w, y, Gate{}, stream, "w4a8 gemm");
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_w4_gemm<false, EpilogueKind::Gate>(x, w, nullptr, gate, stream, "w4a8 gemm");
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4_gemm<false, EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream, "w4a8 gemm");
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream, const SwiGLUBranch* branches, int branch_count,
                               __nv_bfloat16* act_out) {
  auto plan = plan_swiglu_quant<std::int8_t, false>(x, fc1, fc2, fc2_codes_mem, scratch_f32, branches, branch_count,
                                                    act_out, "w4a8 multiply_swiglu_quantize");
  const int rows = plan.args.M;
  if (rows > 0) {
    const dim3 grid(plan.g_tiles, div_up(rows, kSqBM));
    if (act_out)
      w4_swiglu_quant_sm70_kernel<false, 256, 32, true><<<grid, kThreads, 0, stream>>>(plan.args);
    else
      w4_swiglu_quant_sm70_kernel<false, 256, 32, false><<<grid, kThreads, 0, stream>>>(plan.args);
    CUDA_CHECK(cudaGetLastError());
    reduce_lora_t_r32_sm70_kernel<<<div_up(rows * 32, 256), 256, 0, stream>>>(plan.args.fc2_lora_t_f32, plan.lora_t,
                                                                              rows, plan.g_tiles);
    CUDA_CHECK(cudaGetLastError());
  }
  return plan.coded;
}

}  // namespace linear_w4a8

namespace linear_int4 {

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4_gemm<true, EpilogueKind::Plain>(x, w, y, Gate{}, stream, "int4 gemm");
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_w4_gemm<true, EpilogueKind::Gate>(x, w, nullptr, gate, stream, "int4 gemm");
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4_gemm<true, EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream, "int4 gemm");
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream, const SwiGLUBranch* branches, int branch_count,
                               __nv_bfloat16* act_out) {
  auto plan = plan_swiglu_quant<std::uint8_t, true>(x, fc1, fc2, fc2_codes_mem, scratch_f32, branches, branch_count,
                                                    act_out, "int4 multiply_swiglu_quantize");
  const int rows = plan.args.M;
  if (rows > 0) {
    const dim3 grid(plan.g_tiles, div_up(rows, kSqBM));
    if (plan.is_g128) {
      CUDA_CHECK(cudaMemsetAsync(plan.args.fc2_lora_t_f32, 0, std::size_t(rows) * fc2.rank * sizeof(float), stream));
      w4_swiglu_quant_sm70_kernel<true, 128, 64, false><<<grid, kThreads, 0, stream>>>(plan.args);
      CUDA_CHECK(cudaGetLastError());
      const int total = rows * fc2.rank;
      cast_f32_to_bf16_sm70_kernel<<<div_up(total, 256), 256, 0, stream>>>(plan.args.fc2_lora_t_f32, plan.lora_t,
                                                                           total);
      CUDA_CHECK(cudaGetLastError());
    } else {
      if (act_out)
        w4_swiglu_quant_sm70_kernel<true, 256, 32, true><<<grid, kThreads, 0, stream>>>(plan.args);
      else
        w4_swiglu_quant_sm70_kernel<true, 256, 32, false><<<grid, kThreads, 0, stream>>>(plan.args);
      CUDA_CHECK(cudaGetLastError());
      reduce_lora_t_r32_sm70_kernel<<<div_up(rows * 32, 256), 256, 0, stream>>>(plan.args.fc2_lora_t_f32, plan.lora_t,
                                                                                rows, plan.g_tiles);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  return plan.coded;
}

}  // namespace linear_int4

}  // namespace h3::sm70
