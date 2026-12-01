// Device code the Spark kernels share: the INT8 operand layouts, the row loaders/quantizers and the route kernel's tile body.
// Each function keeps Spark's operation order, which is what makes the output Spark's bits.
#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace h3::attn::spark {

constexpr float neg = -3.0e38f;     // a dead key's bias: finite, so neg - neg is 0 where -inf would give NaN
constexpr float fp8_v_max = 0.98f;  // 4 * 64 * 256 * 0.98 = 64,225 < 65,504 FP16 max (arXiv:2606.06521)
constexpr float masked = -1.0e37f;  // scores at or below this belong to dead keys (neg lands here)
constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;  // 1/sqrt(128) * log2(e): scores are in log2 units
constexpr int staged_stride = head_dim + 8;  // elements per staged BF16 row: keeps the 16-byte stores aligned

// The contraction axis is permuted so each lane's two MMA operand words come from one 8-byte load. It is applied
// to the d axis of q, k and the pooled k, and to the key axis of V^T. K's rows also move (key_of, in phases.h) so the
// u8 P operand needs no shuffle; V^T's keys do not. Notice permute_dim(4*lane + j) == permute_dim(4*lane) + j for j in 0..3,
// so a warp quantizing 4 channels per lane writes one aligned 32-bit word directly to its permuted position.
__host__ __device__ __forceinline__ int permute_dim(int d) {
  const int chunk = d >> 5, rem = d & 31, half = rem >> 4, r2 = rem & 15;
  return chunk * 32 + 8 * (r2 >> 2) + 4 * half + (r2 & 3);
}

// XOR swizzle of a staged pooled-K tile (64 rows of 128 B), in 16-byte chunks.
__device__ __forceinline__ int swizzle_k(int row) { return (row & 3) * 2; }

__device__ __forceinline__ std::int8_t to_int8(float x, float inverse) {
  return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inverse))));
}

__device__ __forceinline__ uint32_t pack_clamped_s8x4(float a, float b, float c, float d, float inv) {
  const uint32_t qa = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(a, inv)));
  const uint32_t qb = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(b, inv)));
  const uint32_t qc = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(c, inv)));
  const uint32_t qd = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(d, inv)));
  return qa | (qb << 8) | (qc << 16) | (qd << 24);
}

__device__ __forceinline__ uint32_t s8x4_to_e4m3x4(uint32_t w) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = fp8_v_max / 127.0f;
  return ptx::pack_e4m3(float(static_cast<std::int8_t>(w & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * s,
                        float(static_cast<std::int8_t>(w >> 24)) * s);
#else
  (void)w;
  __trap();
  return 0;
#endif
}

// Kernel row t of head h -> Spark-order row s via reblock permutation -> engine row e via optional plan.order.
__device__ __forceinline__ int map_row(int t, const std::int32_t* permutation, const std::int32_t* order, int rows,
                                       int video_tokens, int head) {
  const int s = t < video_tokens ? permutation[std::size_t(head) * video_tokens + t] : t;
  return order ? order[std::size_t(head) * rows + s] : s;
}

// 128-thread reductions, one thread per channel: every thread gets the result and `scratch` is free on return.
__device__ __forceinline__ float max_of_block(float x, float* scratch) {
  const int d = threadIdx.x;
  scratch[d] = x;
  __syncthreads();
  for (int w = 64; w; w >>= 1) {
    if (d < w) scratch[d] = fmaxf(scratch[d], scratch[d + w]);
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

// The tile's mean row (the query centroid) quantized like a row of pooled keys; one thread per channel, which gets its
// channel of the mean back. `scratch` holds bytes on return: sync before reusing it.
__device__ __forceinline__ float quantize_centroid(const __nv_bfloat16* staged, int len, float* scratch, std::int8_t* centroid,
                                                   float* centroid_scale) {
  const int d = threadIdx.x;
  float c = 0.f;
#pragma unroll 4
  for (int t = 0; t < len; ++t) c += __bfloat162float(staged[t * staged_stride + d]);
  c /= static_cast<float>(len);
  const float scale = fmaxf(max_of_block(fabsf(c), scratch) / 127.0f, 1e-8f);
  char* bytes = reinterpret_cast<char*>(scratch);
  bytes[permute_dim(d)] = static_cast<char>(to_int8(c, 1.f / scale));
  __syncthreads();
  if (d < head_dim / 16) reinterpret_cast<uint4*>(centroid)[d] = reinterpret_cast<const uint4*>(bytes)[d];
  if (d == 0) *centroid_scale = scale;
  return c;
}

// ---- the route kernel's tile body ----
// One warp owns 16 query rows: g = lane >> 2 picks rows g and g + 8, qd = lane & 3 the column pair. The K tile is 64 x 128 int8.

constexpr int k_chunks = head_dim / 32;  // int8 k-chunks of S = Q Kᵀ
constexpr int score_tiles = tile / 8;    // n8 tiles of a score row
constexpr int k_row = head_dim;          // bytes per K tile row

__device__ __forceinline__ void mma_s8(std::int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// S = Q Kᵀ: the warp's 16 rows against the tile's 64 keys, int32 accumulators.
__device__ __forceinline__ void tile_qk(const std::int8_t* k_tile, const uint32_t (&qa)[k_chunks][4], int g, int qd,
                                        std::int32_t (&s_acc)[score_tiles][4]) {
#pragma unroll
  for (int nt = 0; nt < score_tiles; ++nt) {
    s_acc[nt][0] = 0, s_acc[nt][1] = 0, s_acc[nt][2] = 0, s_acc[nt][3] = 0;
    const int r = nt * 8 + g;
    const std::int8_t* krow = k_tile + r * k_row + ((qd & 1) << 3);
    const int swizzle = swizzle_k(r), high = qd >> 1;
#pragma unroll
    for (int kc = 0; kc < k_chunks; ++kc) {
      const uint2 kb = *reinterpret_cast<const uint2*>(krow + (((kc * 2 + high) ^ swizzle) << 4));
      const uint32_t b[2] = {kb.x, kb.y};
      mma_s8(s_acc[nt], qa[kc], b);
    }
  }
}

// ---- cp.async ----

// .ca keeps the source in L1: for the pooled keys every query tile of a head reads again
__device__ __forceinline__ void copy_async16_cached(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
}
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void wait_copies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

}  // namespace h3::attn::spark
