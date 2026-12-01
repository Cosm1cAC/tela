// Shared SVDQuant W4A4 constants, Walsh-Hadamard + INT4 quantize helpers, PTX tensor-core primitives, and internal launch declarations.
#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace h3::linear::int4::detail {

inline constexpr unsigned kAllLanes = 0xffffffffu;
inline constexpr int kBM = 128;
inline constexpr int kBN = 128;
inline constexpr int kBK = 128;  // 64 bytes/row = 4 x 16B chunks (half of group-256, 1 group-128, or 2 group-64)
inline constexpr int kStages = 2;
inline constexpr int kThreads = 128;  // 4 warps: 2 along M (WM=64), 2 along N (WN=64); 2 CTAs/SM
inline constexpr int kRankTile = 64;
inline constexpr int kSwizzleGroup = 8;

enum class EpilogueKind : std::uint8_t { Plain, Gate, DualSwiGLU };

inline int align_stride(int rows) { return round_up(rows, 8); }

struct Bump {
  std::uint8_t* base;
  std::size_t off = 0;

  template <class T>
  T* take(std::size_t count) {
    void* ptr = base + off;
    off = round_up(off + count * sizeof(T), std::size_t(128));
    return static_cast<T*>(ptr);
  }
};

template <class Kernel>
inline int configure_smem(Kernel kernel, std::size_t bytes, std::atomic<std::uint64_t>& configured_mask) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
  if (bit == 0 || (configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    if (bit != 0) configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
  return dev;
}

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ unsigned subgroup_mask() {
  const unsigned lane_id = threadIdx.x & 31u;
  if constexpr (GroupSize == 256) return kAllLanes;
  else if constexpr (GroupSize == 128) return 0xffffu << (lane_id & 16u);
  else return 0xffu << (lane_id & 24u);
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  // Bits 0..2 run in registers (0 shuffles); bits 3..5 (H_64), 3..6 (H_128), or 3..7 (H_256) via __shfl_xor_sync.
  hadamard_local8(v);
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(grp_mask, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
  constexpr float kNorm = (GroupSize == 256) ? 0.0625f : ((GroupSize == 128) ? 0.08838834764831845f : 0.125f);
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t quantize_group_pack(const float (&v)[8], float clip_ratio,
                                                                    __half& scale_out) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  float s_raw = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f)) * clip_ratio;
  s_raw = fminf(fmaxf(s_raw, 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);

  // Bit-exact CVT-free IEEE-754 round-to-nearest-even via 1.5 * 2^23 (0x4B400000): low 4 bits of
  // float(x + 12582912.0f) equal two's-complement s4(rint(x)) for x in [-8, 7], avoiding XU F2I stalls.
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float clamped = fminf(fmaxf(v[j] * inv_s, -8.f), 7.f);
    const std::uint32_t q = __float_as_uint(__fadd_rn(clamped, 12582912.0f)) & 0xFu;
    packed |= (q << (4 * j));
  }
  return packed;
}

__device__ __forceinline__ void pack_bf16_8(const float (&v)[8], uint4& raw) {
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
}

__device__ __forceinline__ void load_floats8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ int find_mod(const norm::Range* ranges, int count, int row) {
  for (int i = 0; i < count; ++i) {
    if (row >= ranges[i].begin && row < ranges[i].end) return ranges[i].mod;
  }
  return 0;
}

__device__ __forceinline__ void load_inv_smooth(const __nv_bfloat16* __restrict__ smooth, int offset, float (&inv_sm)[8]) {
  if (smooth) {
    float sm[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(smooth + offset), sm);
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = 1.f / sm[j];
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = 1.f;
  }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t& r0, std::uint32_t& r1, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2,
                                                   std::uint32_t& r3, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_s4_m16n8k64_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                            std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                            std::uint32_t b1) {
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_s4_m16n8k64_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                           std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                           std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                           std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                         std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                         std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k32_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                     std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                     std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                     std::uint32_t b1) {
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_s8_m16n8k32_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                    std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                    std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 9-instruction SWAR signed 4-bit -> signed 8-bit unpack of 8 consecutive nibbles [n0..n7] into two uint32_t words.
__device__ __forceinline__ void unpack_s4x8_to_s8x8(std::uint32_t w, std::uint32_t& out_lo, std::uint32_t& out_hi) {
  const std::uint32_t w_hi = w >> 4;
  const std::uint32_t even = w & 0x0F0F0F0Fu;
  const std::uint32_t odd = w_hi & 0x0F0F0F0Fu;
  const std::uint32_t se_even = (w & 0x08080808u) * 30u + even;
  const std::uint32_t se_odd = (w_hi & 0x08080808u) * 30u + odd;
  out_lo = __byte_perm(se_even, se_odd, 0x5140u);
  out_hi = __byte_perm(se_even, se_odd, 0x7362u);
}

__device__ __forceinline__ void unpack_and_store_b32(uint4 packed, std::int8_t* dst0, std::int8_t* dst1) {
  uint4 u0, u1;
  unpack_s4x8_to_s8x8(packed.x, u0.x, u0.y);
  unpack_s4x8_to_s8x8(packed.y, u0.z, u0.w);
  unpack_s4x8_to_s8x8(packed.z, u1.x, u1.y);
  unpack_s4x8_to_s8x8(packed.w, u1.z, u1.w);
  *reinterpret_cast<uint4*>(dst0) = u0;
  *reinterpret_cast<uint4*>(dst1) = u1;
}

__device__ __forceinline__ int swizzle64_offset(int row, int chunk) {
  return (row * 4 + (chunk ^ ((row >> 1) & 3))) * 16;
}

__device__ __forceinline__ int swizzle128_offset(int row, int chunk) {
  return (row * 8 + (chunk ^ (row & 7))) * 16;
}

__device__ __forceinline__ int swz_bf16_64(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 64 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ int swz_bf16_128(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 128 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ void map_cta_swizzle(int linear_cta, int m_tiles, int n_tiles, bool n_serpentine,
                                                       int& tile_m, int& tile_n) {
  if (n_serpentine) {
    // Small-L2 GPUs (6 MiB) prefer N-grouped serpentine order to keep B weights hot across M-tiles.
    const int group_ctas = kSwizzleGroup * m_tiles;
    const int group_id = linear_cta / group_ctas;
    const int first_n = group_id * kSwizzleGroup;
    const int gn = min(kSwizzleGroup, n_tiles - first_n);
    const int in_group = linear_cta - group_id * group_ctas;
    tile_n = first_n + (in_group % gn);
    tile_m = in_group / gn;
    if (group_id & 1) tile_m = m_tiles - 1 - tile_m;
  } else {
    const int group_ctas = kSwizzleGroup * n_tiles;
    const int group_id = linear_cta / group_ctas;
    const int first_m = group_id * kSwizzleGroup;
    const int gm = min(kSwizzleGroup, m_tiles - first_m);
    const int in_group = linear_cta - group_id * group_ctas;
    tile_m = first_m + (in_group % gm);
    tile_n = in_group / gm;
  }
}

// Shared rank-32 BF16 lora_down MMA epilogue writing deterministic split-K FP32 partials [tg, M, 32] (8 warps, BM=128).
__device__ __forceinline__ void epilogue_lora_down_r32(const __nv_bfloat16* sX0, const __nv_bfloat16* sX1,
                                                       const __nv_bfloat16* sL0, const __nv_bfloat16* sL1,
                                                       float* fc2_lora_t_f32, int M, int bm, int tg, int warp,
                                                       int lane) {
  constexpr int kR32 = 32;
  const int lwm = warp >> 1, lwn = warp & 1, gid = lane >> 2, t4 = lane & 3;
  const int b_r = lwn * 16 + (lane & 7) + ((lane & 16) >> 1);
  const int b_c = ((lane >> 3) & 1) << 3;
  float lacc[2][2][4] = {{{0.f}}};
#pragma unroll
  for (int half_k = 0; half_k < 2; ++half_k) {
    const __nv_bfloat16* sXh = (half_k == 0) ? sX0 : sX1;
    const __nv_bfloat16* sLh = (half_k == 0) ? sL0 : sL1;
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ar = lwm * 32 + mi * 16 + (lane & 15);
        const int ac = ks * 16 + ((lane >> 4) << 3);
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sXh[swz_bf16_128(ar, ac)]);
      }
      std::uint32_t b00, b10, b01, b11;
      ldmatrix_x4(b00, b10, b01, b11, &sLh[swz_bf16_128(b_r, ks * 16 + b_c)]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16_m16n8k16(lacc[mi][0][0], lacc[mi][0][1], lacc[mi][0][2], lacc[mi][0][3], a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
        mma_bf16_m16n8k16(lacc[mi][1][0], lacc[mi][1][1], lacc[mi][1][2], lacc[mi][1][3], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
      }
    }
  }
  float* part_base = fc2_lora_t_f32 + std::size_t(tg) * std::size_t(M) * kR32;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + lwm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = lwn * 16 + ni * 8 + t4 * 2;
      if (r0 < M) *reinterpret_cast<float2*>(part_base + std::size_t(r0) * kR32 + c0) = make_float2(lacc[mi][ni][0], lacc[mi][ni][1]);
      if (r1 < M) *reinterpret_cast<float2*>(part_base + std::size_t(r1) * kR32 + c0) = make_float2(lacc[mi][ni][2], lacc[mi][ni][3]);
    }
  }
}

bool use_n_serpentine_swizzle(int dev);
void run_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t, cudaStream_t stream);
void launch_reduce_lora_t_r32(const float* partials, __nv_bfloat16* dst, int rows, int g_tiles, cudaStream_t stream);

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream);

}  // namespace h3::linear::int4::detail
