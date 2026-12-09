#include "kernels/sm70/sm70_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/common/launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::sm70::attn {
namespace {

using namespace nvcuda;
using h3::attn::DenseOperands;
using h3::attn::head_dim;
using h3::attn::key_of;
using h3::attn::load_head_row;
using h3::attn::pack_s8x4;
using h3::attn::Path;
using h3::attn::rotate;
using h3::attn::Source;
using h3::attn::tile;

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kDenseScaleLog2 = 0.08838834764831845f * kLog2E;

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

// ============================================================================
// 1. DiT Dense Attention (head_dim = 128, Path::mma_int8 / Path::mma_int8_f16)
// ============================================================================
// 4 warps = 128 threads -> Br = 64 Q rows, Bc = 64 K/V keys per tile.
// Total SMEM = ~50.6 KB (fits inside V100 96 KB opt-in SMEM with configure_smem).
constexpr int kDenseWarps = 4;
constexpr int kDenseThreads = kDenseWarps * 32;
constexpr int kDenseBr = kDenseWarps * 16;  // 64
constexpr int kDenseBc = tile;              // 64
constexpr int kDenseD = head_dim;           // 128
constexpr int kDenseDStride = kDenseD + 8;  // 136 halves (272 B)
constexpr int kDenseBcStride = kDenseBc + 8; // 72 halves (144 B)

struct DenseAttnSmem {
  alignas(128) __half sQ[kDenseBr * kDenseDStride];       // 64 * 136 * 2 = 17,408 B
  alignas(128) __half sP[kDenseWarps][16 * kDenseBcStride]; // 4 * 16 * 72 * 2 = 9,216 B
  alignas(128) float sO_tmp[kDenseWarps][16 * 16];        // 4 * 256 * 4 = 4,096 B
  alignas(128) float q_scale[kDenseBr];                   // 256 B
  alignas(128) float2 k_scale[kDenseBc];                  // 512 B
  alignas(128) float v_peak[kDenseD];                     // 512 B
  alignas(128) float m_row[kDenseWarps][16];              // 256 B
  alignas(128) float l_row[kDenseWarps][16];              // 256 B
  alignas(128) float alpha_row[kDenseWarps][16];          // 256 B
  union {
    alignas(128) __half sK[kDenseBc * kDenseDStride];     // 64 * 136 * 2 = 17,408 B
    alignas(128) float sS[kDenseWarps][16 * (kDenseBc + 4)]; // 4 * 16 * 68 * 4 = 17,408 B
    alignas(128) __half sV_f16[kDenseBc * kDenseDStride]; // 64 * 136 * 2 = 17,408 B (row-major [Bc, D])
    alignas(128) __half sV_i8t[kDenseD * kDenseBcStride]; // 128 * 72 * 2 = 18,432 B (col-major [D, Bc])
  };
};
static_assert(sizeof(DenseAttnSmem) <= 65536);

template <bool VIsInt8>
__global__ void __launch_bounds__(kDenseThreads, 1)
dense_attn_sm70_kernel(Source src, const std::int32_t* __restrict__ order, DenseOperands ops, int rows, int tiles,
                       int heads, int out_heads, __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<DenseAttnSmem*>(smem_raw);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int block_row0 = int(blockIdx.x) * kDenseBr;
  const int warp_row0 = block_row0 + warp * 16;

  // Stage 1: Load 16 Q rows per warp into sm.sQ (as exact __half from int8) and sm.q_scale
  bool any_query = false;
  if (ops.q != nullptr) {
    for (int i = 0; i < 16; ++i) {
      const int r = warp_row0 + i;
      float qs_i = -1.f;
      std::uint32_t word = 0u;
      if (r < rows) {
        qs_i = ops.q_scale[std::size_t(h) * rows + r];
        if (qs_i >= 0.f) {
          any_query = true;
          word = *reinterpret_cast<const std::uint32_t*>(ops.q + (std::size_t(h) * rows + r) * kDenseD + 4 * lane);
        }
      }
      __half* qdst = sm.sQ + (warp * 16 + i) * kDenseDStride + 4 * lane;
      *reinterpret_cast<__half2*>(qdst + 0) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(word & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((word >> 8) & 0xffu))));
      *reinterpret_cast<__half2*>(qdst + 2) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((word >> 16) & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((word >> 24) & 0xffu))));
      if (lane == 0) sm.q_scale[warp * 16 + i] = qs_i;
    }
  } else {
    for (int i = 0; i < 16; ++i) {
      const int r = warp_row0 + i;
      const int e = r < rows ? (order ? order[std::size_t(h) * rows + r] : r) : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (e >= 0 && e < src.queries) {
        any_query = true;
        load_head_row(src.q, src.q_norm, src, e, h, lane, x);
      }
      rotate(x, lane);
      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      const std::uint32_t word = pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      __half* qdst = sm.sQ + (warp * 16 + i) * kDenseDStride + 4 * lane;
      *reinterpret_cast<__half2*>(qdst + 0) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(word & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((word >> 8) & 0xffu))));
      *reinterpret_cast<__half2*>(qdst + 2) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((word >> 16) & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((word >> 24) & 0xffu))));
      if (lane == 0) sm.q_scale[warp * 16 + i] = (e >= 0 && e < src.queries) ? a * (kDenseScaleLog2 / 127.f) : -1.f;
    }
  }
  if (lane < 16) {
    sm.m_row[warp][lane] = neg_inf();
    sm.l_row[warp][lane] = 0.f;
  }
  if (!__syncthreads_or(any_query)) return;

  // Per-lane output accumulators: 16 rows x 128 cols across 32 lanes -> each lane owns 4 cols * 16 rows?
  // With 16x16 sO_tmp (8 passes of 16 cols): 32 lanes = 2 rows/step * 16 cols -> lane owns col = lane & 15, rows = (lane>>4) + 2*k (8 rows per tile * 8 tiles = 64 floats!).
  float o_acc[8][8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt)
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) o_acc[dt][rr] = 0.f;

  const std::int8_t* k_head = ops.k + std::size_t(h) * tiles * (kDenseBc * kDenseD);
  const float2* ks_head = ops.k_scale + std::size_t(h) * tiles * kDenseBc;
  const std::uint8_t* v_head_i8 = VIsInt8
                                      ? (static_cast<const std::uint8_t*>(ops.v) + std::size_t(h) * tiles * (kDenseD * kDenseBc))
                                      : nullptr;
  const __half* v_head_f16 = !VIsInt8
                                 ? (static_cast<const __half*>(ops.v) + std::size_t(h) * tiles * (kDenseBc * kDenseD))
                                 : nullptr;
  const float* vp_head = VIsInt8 ? (ops.v_peak + std::size_t(h) * tiles * kDenseD) : nullptr;

  const int c_in_16 = lane & 15;
  const int r_parity = lane >> 4;  // 0 or 1

  for (int t = 0; t < tiles; ++t) {
    // Load K tile [64, 128] int8 -> sm.sK[key, 0..127] as __half
    // Note: prepare.cu permutes K by slot_of(key) only for 8-bit V paths (mma_int8); mma_int8_f16 stores K unpermuted!
    const std::int8_t* k_tile = k_head + std::size_t(t) * (kDenseBc * kDenseD);
    for (int idx = tid; idx < (kDenseBc * (kDenseD / 4)); idx += kDenseThreads) {
      const int slot = idx >> 5;       // 0..63
      const int d4 = (idx & 31) << 2;  // 0, 4, ..., 124
      const int key = VIsInt8 ? key_of(slot) : slot;
      const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(k_tile + slot * kDenseD + d4);
      __half* dst = sm.sK + key * kDenseDStride + d4;
      *reinterpret_cast<__half2*>(dst + 0) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(w & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((w >> 8) & 0xffu))));
      *reinterpret_cast<__half2*>(dst + 2) =
          __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((w >> 16) & 0xffu))),
                         __int2half_rn(int(static_cast<std::int8_t>((w >> 24) & 0xffu))));
    }
    if (tid < kDenseBc) {
      sm.k_scale[VIsInt8 ? key_of(tid) : tid] = ks_head[std::size_t(t) * kDenseBc + tid];
    }
    __syncthreads();

    // Compute S[16, 64] = Q[16, 128] @ K[64, 128]^T using Volta WMMA FP16->FP32
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wmma::fill_fragment(s_frag[nt], 0.0f);

    const __half* q_warp = sm.sQ + (warp * 16) * kDenseDStride;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
      wmma::load_matrix_sync(fq, q_warp + kc * 16, kDenseDStride);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
        wmma::load_matrix_sync(fk, sm.sK + (nt * 16) * kDenseDStride + kc * 16, kDenseDStride);
        wmma::mma_sync(s_frag[nt], fq, fk, s_frag[nt]);
      }
    }
    __syncthreads();  // Done reading sm.sK, safe to write sm.sS in union!

    constexpr int kSLD = kDenseBc + 4;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      wmma::store_matrix_sync(sm.sS[warp] + nt * 16, s_frag[nt], kSLD, wmma::mem_row_major);
    }
    __syncwarp();

    // Online softmax per warp row r in [0..15]: 32 lanes handle 2 keys each (lane and lane+32)
    for (int r = 0; r < 16; ++r) {
      const float qs = sm.q_scale[warp * 16 + r];
      if (qs < 0.f) {
        if (lane == 0) sm.alpha_row[warp][r] = 1.f;
        sm.sP[warp][r * kDenseBcStride + lane] = __float2half(0.f);
        sm.sP[warp][r * kDenseBcStride + lane + 32] = __float2half(0.f);
        continue;
      }
      const float2 ks0 = sm.k_scale[lane];
      const float2 ks1 = sm.k_scale[lane + 32];
      const float x0 = (ks0.y < -1e37f) ? neg_inf() : (sm.sS[warp][r * kSLD + lane] * qs * ks0.x);
      const float x1 = (ks1.y < -1e37f) ? neg_inf() : (sm.sS[warp][r * kSLD + lane + 32] * qs * ks1.x);
      float rmax = fmaxf(x0, x1);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

      const float m_old = sm.m_row[warp][r];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old == neg_inf()) ? 0.f : exp2f(m_old - m_new);
      const float p0 = (m_new == neg_inf()) ? 0.f : exp2f(x0 - m_new);
      const float p1 = (m_new == neg_inf()) ? 0.f : exp2f(x1 - m_new);
      float rsum = p0 + p1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);

      constexpr float kPScale = 32768.f;
      sm.sP[warp][r * kDenseBcStride + lane] = __float2half_rn(p0 * kPScale);
      sm.sP[warp][r * kDenseBcStride + lane + 32] = __float2half_rn(p1 * kPScale);
      if (lane == 0) {
        sm.m_row[warp][r] = m_new;
        sm.l_row[warp][r] = fmaf(sm.l_row[warp][r], alpha, rsum);
        sm.alpha_row[warp][r] = alpha;
      }
    }
    __syncthreads();  // Done reading sm.sS, safe to load V into union!

    // Load V tile into union
    if constexpr (VIsInt8) {
      // ops.v is [128, 64] int8 -> cast into sm.sV_i8t[128][72] (col-major for [64, 128]!)
      const auto* v_tile = reinterpret_cast<const std::int8_t*>(v_head_i8 + std::size_t(t) * (kDenseD * kDenseBc));
      for (int idx = tid; idx < (kDenseD * (kDenseBc / 4)); idx += kDenseThreads) {
        const int d = idx >> 4;          // 0..127
        const int k4 = (idx & 15) << 2;  // 0, 4, ..., 60
        const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(v_tile + d * kDenseBc + k4);
        __half* dst = sm.sV_i8t + d * kDenseBcStride + k4;
        *reinterpret_cast<__half2*>(dst + 0) =
            __halves2half2(__int2half_rn(int(static_cast<std::int8_t>(w & 0xffu))),
                           __int2half_rn(int(static_cast<std::int8_t>((w >> 8) & 0xffu))));
        *reinterpret_cast<__half2*>(dst + 2) =
            __halves2half2(__int2half_rn(int(static_cast<std::int8_t>((w >> 16) & 0xffu))),
                           __int2half_rn(int(static_cast<std::int8_t>((w >> 24) & 0xffu))));
      }
      if (tid < kDenseD) sm.v_peak[tid] = vp_head[std::size_t(t) * kDenseD + tid];
    } else {
      // ops.v is [64, 128] __half row-major -> copy into sm.sV_f16[64][136]
      const __half* v_tile = v_head_f16 + std::size_t(t) * (kDenseBc * kDenseD);
      for (int idx = tid; idx < (kDenseBc * (kDenseD / 8)); idx += kDenseThreads) {
        const int k = idx >> 4;          // 0..63
        const int d8 = (idx & 15) << 3;  // 0, 8, ..., 120
        *reinterpret_cast<uint4*>(sm.sV_f16 + k * kDenseDStride + d8) =
            *reinterpret_cast<const uint4*>(v_tile + k * kDenseD + d8);
      }
    }
    __syncthreads();

    // Compute O += P[16, 64] @ V[64, 128] in 8 passes of 16 output dims
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
      wmma::fill_fragment(o_frag, 0.0f);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
        wmma::load_matrix_sync(fp, sm.sP[warp] + kk * 16, kDenseBcStride);
        if constexpr (VIsInt8) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fv;
          wmma::load_matrix_sync(fv, sm.sV_i8t + (dt * 16) * kDenseBcStride + kk * 16, kDenseBcStride);
          wmma::mma_sync(o_frag, fp, fv, o_frag);
        } else {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
          wmma::load_matrix_sync(fv, sm.sV_f16 + (kk * 16) * kDenseDStride + dt * 16, kDenseDStride);
          wmma::mma_sync(o_frag, fp, fv, o_frag);
        }
      }
      wmma::store_matrix_sync(sm.sO_tmp[warp], o_frag, 16, wmma::mem_row_major);
      __syncwarp();
      const float vp = VIsInt8 ? sm.v_peak[dt * 16 + c_in_16] : 1.f;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const int r = rr * 2 + r_parity;
        o_acc[dt][rr] = fmaf(o_acc[dt][rr], sm.alpha_row[warp][r], sm.sO_tmp[warp][r * 16 + c_in_16] * vp);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  // Final normalize and store __nv_bfloat16 output
  constexpr float kPScale = 32768.f;
  constexpr float kVScale = (VIsInt8 ? (1.f / 127.f) : 1.f) / kPScale;
#pragma unroll
  for (int rr = 0; rr < 8; ++rr) {
    const int r = rr * 2 + r_parity;
    const int gr = warp_row0 + r;
    const int e = gr < rows ? (order ? order[std::size_t(h) * rows + gr] : gr) : -1;
    if (e < 0 || e >= src.queries) continue;
    const float inv_l = (sm.l_row[warp][r] > 0.f) ? (kVScale / sm.l_row[warp][r]) : 0.f;
    __nv_bfloat16* dst = out + std::size_t(e) * (out_heads * kDenseD) + h * kDenseD;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      dst[dt * 16 + c_in_16] = __float2bfloat16_rn(o_acc[dt][rr] * inv_l);
    }
  }
}

// ============================================================================
// 2. General FlashAttention (D = 64 or 128, BF16 / FP16, full or causal, GQA, segments)
//    Used by h3::flash::attend on sm_70 when no exotic prefix/key_bias is active.
// ============================================================================
constexpr int kFlashWarps = 4;
constexpr int kFlashThreads = kFlashWarps * 32;
constexpr int kFlashBr = kFlashWarps * 16;  // 64
constexpr int kFlashBc = 64;

template <int D>
struct FlashSmem {
  static constexpr int kDStride = D + 8;
  static constexpr int kBcStride = kFlashBc + 8;
  alignas(128) __half sQ[kFlashBr * kDStride];
  alignas(128) __half sP[kFlashWarps][16 * kBcStride];
  alignas(128) float sO_tmp[kFlashWarps][16 * 16];
  alignas(128) float q_scale[kFlashBr];
  alignas(128) float k_scale[kFlashBc];
  alignas(128) float m_row[kFlashWarps][16];
  alignas(128) float l_row[kFlashWarps][16];
  alignas(128) float alpha_row[kFlashWarps][16];
  alignas(128) int seg_info[4];
  union {
    alignas(128) __half sK[kFlashBc * kDStride];
    alignas(128) float sS[kFlashWarps][16 * (kFlashBc + 4)];
    alignas(128) __half sV[kFlashBc * kDStride];
  };
};

template <class T>
__device__ __forceinline__ float load_elem_f32(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(*p);
  else return __half2float(*p);
}

template <class T>
__device__ __forceinline__ T store_elem_f32(float v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
  else return __float2half_rn(v);
}

// Safely converts a BF16/FP16 row of length D into FP16 with dynamic down-scaling if |max| > 16384 (prevents FP16 Inf/NaN).
template <int D, class T>
__device__ __forceinline__ float load_row_safe_f16(const T* __restrict__ src, __half* __restrict__ dst, int lane) {
  constexpr int kElems = D / 32;  // 2 for D=64, 4 for D=128
  float vals[kElems];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    vals[i] = load_elem_f32(src + lane * kElems + i);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = (amax > 16384.f) ? (amax / 16384.f) : 1.f;
  const float inv = (scale > 1.f) ? (1.f / scale) : 1.f;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    dst[lane * kElems + i] = __float2half_rn(vals[i] * inv);
  }
  return scale;
}

template <int D, bool IsCausal, class T>
__global__ void __launch_bounds__(kFlashThreads, 1)
flash_attn_sm70_kernel(h3::flash::Args a, int max_tiles) {
  using S = FlashSmem<D>;
  constexpr int kDTiles = D / 16;  // 4 for D=64, 8 for D=128
  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = IsCausal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * kFlashBr;
  if (a.segments != nullptr && a.segment_count > 1) {
    if (tid == 0) {
      int acc = 0, sb = 0, se = 0, ql = -1;
      for (int s = 0; s < a.segment_count; ++s) {
        const int b = a.segments[s];
        const int e = a.segments[s + 1];
        const int nt = (e - b + kFlashBr - 1) / kFlashBr;
        if (tile_idx < acc + nt) {
          sb = b;
          se = e;
          ql = (tile_idx - acc) * kFlashBr;
          break;
        }
        acc += nt;
      }
      sm.seg_info[0] = sb;
      sm.seg_info[1] = se;
      sm.seg_info[2] = ql;
    }
    __syncthreads();
    seg_begin = sm.seg_info[0];
    seg_end = sm.seg_info[1];
    q_local0 = sm.seg_info[2];
    if (q_local0 < 0) return;
  }

  const int seg_q_rows = seg_end - seg_begin;
  const int seg_kv_rows = (a.segments != nullptr && a.segment_count > 1) ? seg_q_rows : a.kv_rows;
  const int kv_begin = (a.segments != nullptr && a.segment_count > 1) ? seg_begin : 0;
  if (q_local0 >= seg_q_rows) return;

  const T* q_ptr = reinterpret_cast<const T*>(a.q) + std::size_t(h) * a.head_stride;
  const T* k_ptr = reinterpret_cast<const T*>(a.k) + std::size_t(kv_h) * a.kv_head_stride;
  const T* v_ptr = reinterpret_cast<const T*>(a.v) + std::size_t(kv_h) * a.kv_head_stride;
  T* out_ptr = reinterpret_cast<T*>(a.out) + std::size_t(h) * D;

  // Load 16 Q rows per warp
  for (int i = 0; i < 16; ++i) {
    const int ql = q_local0 + warp * 16 + i;
    __half* qdst = sm.sQ + (warp * 16 + i) * S::kDStride;
    if (ql < seg_q_rows) {
      const float qs = load_row_safe_f16<D, T>(q_ptr + std::size_t(seg_begin + ql) * a.row_stride, qdst, lane);
      if (lane == 0) sm.q_scale[warp * 16 + i] = qs;
    } else {
      for (int c = lane; c < D; c += 32) qdst[c] = __float2half(0.f);
      if (lane == 0) sm.q_scale[warp * 16 + i] = 0.f;
    }
  }
  if (lane < 16) {
    sm.m_row[warp][lane] = neg_inf();
    sm.l_row[warp][lane] = 0.f;
  }
  __syncthreads();

  float o_acc[kDTiles][8];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt)
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) o_acc[dt][rr] = 0.f;

  const float scale_log2 = (1.f / sqrtf(float(D))) * kLog2E;
  const int max_kv_row = IsCausal ? min(seg_kv_rows, q_local0 + kFlashBr) : seg_kv_rows;
  const int n_tiles = (max_kv_row + kFlashBc - 1) / kFlashBc;
  const int c_in_16 = lane & 15;
  const int r_parity = lane >> 4;

  for (int t = 0; t < n_tiles; ++t) {
    const int k0 = t * kFlashBc;
    // Load 64 K rows (16 rows per warp)
    for (int i = 0; i < 16; ++i) {
      const int kr = warp * 16 + i;
      const int kl = k0 + kr;
      __half* kdst = sm.sK + kr * S::kDStride;
      if (kl < max_kv_row) {
        const float ks = load_row_safe_f16<D, T>(k_ptr + std::size_t(kv_begin + kl) * a.kv_row_stride, kdst, lane);
        if (lane == 0) sm.k_scale[kr] = ks;
      } else {
        for (int c = lane; c < D; c += 32) kdst[c] = __float2half(0.f);
        if (lane == 0) sm.k_scale[kr] = 0.f;
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) wmma::fill_fragment(s_frag[nt], 0.0f);

    const __half* q_warp = sm.sQ + (warp * 16) * S::kDStride;
#pragma unroll
    for (int kc = 0; kc < kDTiles; ++kc) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
      wmma::load_matrix_sync(fq, q_warp + kc * 16, S::kDStride);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
        wmma::load_matrix_sync(fk, sm.sK + (nt * 16) * S::kDStride + kc * 16, S::kDStride);
        wmma::mma_sync(s_frag[nt], fq, fk, s_frag[nt]);
      }
    }
    __syncthreads();

    constexpr int kSLD = kFlashBc + 4;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      wmma::store_matrix_sync(sm.sS[warp] + nt * 16, s_frag[nt], kSLD, wmma::mem_row_major);
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
      const int ql = q_local0 + warp * 16 + r;
      if (ql >= seg_q_rows) {
        if (lane == 0) sm.alpha_row[warp][r] = 1.f;
        sm.sP[warp][r * S::kBcStride + lane] = __float2half(0.f);
        sm.sP[warp][r * S::kBcStride + lane + 32] = __float2half(0.f);
        continue;
      }
      const float qs = sm.q_scale[warp * 16 + r] * scale_log2;
      const int kl0 = k0 + lane;
      const int kl1 = k0 + lane + 32;
      const bool ok0 = (kl0 < seg_kv_rows) && (!IsCausal || kl0 <= ql);
      const bool ok1 = (kl1 < seg_kv_rows) && (!IsCausal || kl1 <= ql);
      float x0 = ok0 ? (sm.sS[warp][r * kSLD + lane] * qs * sm.k_scale[lane]) : neg_inf();
      float x1 = ok1 ? (sm.sS[warp][r * kSLD + lane + 32] * qs * sm.k_scale[lane + 32]) : neg_inf();
      if (a.key_bias != nullptr) {
        const int q_global = seg_begin + ql;
        if (q_global >= a.bias_row0 && q_global < a.bias_row1) {
          if (ok0) x0 += a.key_bias[kl0] * kLog2E;
          if (ok1) x1 += a.key_bias[kl1] * kLog2E;
        }
      }

      float rmax = fmaxf(x0, x1);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

      const float m_old = sm.m_row[warp][r];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old == neg_inf()) ? 0.f : exp2f(m_old - m_new);
      const float p0 = (m_new == neg_inf()) ? 0.f : exp2f(x0 - m_new);
      const float p1 = (m_new == neg_inf()) ? 0.f : exp2f(x1 - m_new);
      float rsum = p0 + p1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);

      constexpr float kFlashPScale = 32768.f;
      sm.sP[warp][r * S::kBcStride + lane] = __float2half_rn(p0 * kFlashPScale);
      sm.sP[warp][r * S::kBcStride + lane + 32] = __float2half_rn(p1 * kFlashPScale);
      if (lane == 0) {
        sm.m_row[warp][r] = m_new;
        sm.l_row[warp][r] = fmaf(sm.l_row[warp][r], alpha, rsum);
        sm.alpha_row[warp][r] = alpha;
      }
    }
    __syncthreads();

    // Load V tile [64, D] with per-tile max scale (single scalar v_tile_scale for whole tile so PV stays exact!)
    float v_max = 0.f;
    for (int i = 0; i < 16; ++i) {
      const int vr = warp * 16 + i;
      const int kl = k0 + vr;
      if (kl < max_kv_row) {
        const T* vp = v_ptr + std::size_t(kv_begin + kl) * a.kv_row_stride;
        for (int c = lane; c < D; c += 32) v_max = fmaxf(v_max, fabsf(load_elem_f32(vp + c)));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffffu, v_max, off));
    if (lane == 0) sm.k_scale[warp] = v_max;
    __syncthreads();
    const float tile_vmax = fmaxf(fmaxf(sm.k_scale[0], sm.k_scale[1]), fmaxf(sm.k_scale[2], sm.k_scale[3]));
    const float v_scale = (tile_vmax > 16384.f) ? (tile_vmax / 16384.f) : 1.f;
    const float v_inv = (v_scale > 1.f) ? (1.f / v_scale) : 1.f;

    for (int i = 0; i < 16; ++i) {
      const int vr = warp * 16 + i;
      const int kl = k0 + vr;
      __half* vdst = sm.sV + vr * S::kDStride;
      if (kl < max_kv_row) {
        const T* vp = v_ptr + std::size_t(kv_begin + kl) * a.kv_row_stride;
        for (int c = lane; c < D; c += 32) vdst[c] = __float2half_rn(load_elem_f32(vp + c) * v_inv);
      } else {
        for (int c = lane; c < D; c += 32) vdst[c] = __float2half(0.f);
      }
    }
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
      wmma::fill_fragment(o_frag, 0.0f);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
        wmma::load_matrix_sync(fp, sm.sP[warp] + kk * 16, S::kBcStride);
        wmma::load_matrix_sync(fv, sm.sV + (kk * 16) * S::kDStride + dt * 16, S::kDStride);
        wmma::mma_sync(o_frag, fp, fv, o_frag);
      }
      wmma::store_matrix_sync(sm.sO_tmp[warp], o_frag, 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const int r = rr * 2 + r_parity;
        o_acc[dt][rr] = fmaf(o_acc[dt][rr], sm.alpha_row[warp][r], sm.sO_tmp[warp][r * 16 + c_in_16] * v_scale);
      }
      __syncwarp();
    }
    __syncthreads();
  }

#pragma unroll
  for (int rr = 0; rr < 8; ++rr) {
    const int r = rr * 2 + r_parity;
    const int ql = q_local0 + warp * 16 + r;
    if (ql >= seg_q_rows) continue;
    constexpr float kFlashPScale = 32768.f;
    const float inv_l = (sm.l_row[warp][r] > 0.f) ? ((1.f / kFlashPScale) / sm.l_row[warp][r]) : 0.f;
    T* dst = out_ptr + std::size_t(seg_begin + ql) * (std::size_t(a.q_heads) * D);
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      dst[dt * 16 + c_in_16] = store_elem_f32<T>(o_acc[dt][rr] * inv_l);
    }
  }
}

}  // namespace

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               __nv_bfloat16* out, cudaStream_t stream, int out_heads, int kv_rows) {
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  const int tiles = div_up(eff_kv, tile);
  if (rows <= 0 || heads <= 0 || tiles <= 0) return;
  const dim3 grid(div_up(rows, kDenseBr), heads);
  constexpr int kBytes = int(sizeof(DenseAttnSmem));
  if (path == Path::mma_int8_f16) {
    h3::kernels::configure_smem<dense_attn_sm70_kernel<false>, true>(kBytes);
    dense_attn_sm70_kernel<false><<<grid, kDenseThreads, kBytes, stream>>>(src, order, ops, rows, tiles, heads,
                                                                           eff_out_heads, out);
  } else if (path == Path::mma_int8) {
    h3::kernels::configure_smem<dense_attn_sm70_kernel<true>, true>(kBytes);
    dense_attn_sm70_kernel<true><<<grid, kDenseThreads, kBytes, stream>>>(src, order, ops, rows, tiles, heads,
                                                                          eff_out_heads, out);
  } else {
    throw std::runtime_error("sm70 dense attention supports mma_int8 and mma_int8_f16 only");
  }
  CUDA_CHECK(cudaGetLastError());
}

void attend_flash(const h3::flash::Args& a, cudaStream_t stream) {
  const bool is_causal = (a.mask == h3::flash::Mask::causal);
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int total_tiles = (a.rows + segs * (kFlashBr - 1)) / kFlashBr;
  if (total_tiles <= 0 || a.q_heads <= 0) return;
  const dim3 grid(total_tiles, a.q_heads);

  auto launch = [&]<int D, bool Causal, class T>() {
    constexpr int kBytes = int(sizeof(FlashSmem<D>));
    h3::kernels::configure_smem<flash_attn_sm70_kernel<D, Causal, T>, true>(kBytes);
    flash_attn_sm70_kernel<D, Causal, T><<<grid, kFlashThreads, kBytes, stream>>>(a, total_tiles);
    CUDA_CHECK(cudaGetLastError());
  };

  if (a.dtype == h3::flash::Dtype::bf16) {
    if (a.head_dim == 64) {
      if (is_causal) launch.template operator()<64, true, __nv_bfloat16>();
      else launch.template operator()<64, false, __nv_bfloat16>();
    } else {
      if (is_causal) launch.template operator()<128, true, __nv_bfloat16>();
      else launch.template operator()<128, false, __nv_bfloat16>();
    }
  } else {
    if (a.head_dim == 64) {
      if (is_causal) launch.template operator()<64, true, __half>();
      else launch.template operator()<64, false, __half>();
    } else {
      if (is_causal) launch.template operator()<128, true, __half>();
      else launch.template operator()<128, false, __half>();
    }
  }
}

void gqa_prefill(const h3::kernels::GqaPrefill&, cudaStream_t) {
  // Handled directly by gqa_prefill.cu with sm_70 MMA shims (Qwen3-VL prefill is tiny vs DiT).
}

}  // namespace h3::sm70::attn
