#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define H3_MMA_ATTR __device__ __forceinline__
#else
#define H3_MMA_ATTR static __device__ __noinline__
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
H3_MMA_ATTR void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                   uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int col0 = (t4 * 2) * 4;
  const int col1 = (t4 * 2 + 1) * 4;
  auto to_f2 = [](uint32_t u) -> float2 {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = gid * 4 + q;
    const int lb0 = col0 + q;
    const int lb1 = col1 + q;
    const float2 a0 = to_f2(__shfl_sync(0xffffffffu, a[0], la));
    const float2 a1 = to_f2(__shfl_sync(0xffffffffu, a[1], la));
    const float2 a2 = to_f2(__shfl_sync(0xffffffffu, a[2], la));
    const float2 a3 = to_f2(__shfl_sync(0xffffffffu, a[3], la));
    const float2 b0_c0 = to_f2(__shfl_sync(0xffffffffu, b0, lb0));
    const float2 b1_c0 = to_f2(__shfl_sync(0xffffffffu, b1, lb0));
    const float2 b0_c1 = to_f2(__shfl_sync(0xffffffffu, b0, lb1));
    const float2 b1_c1 = to_f2(__shfl_sync(0xffffffffu, b1, lb1));
    d[0] = fmaf(a0.x, b0_c0.x, fmaf(a0.y, b0_c0.y, fmaf(a2.x, b1_c0.x, fmaf(a2.y, b1_c0.y, d[0]))));
    d[1] = fmaf(a0.x, b0_c1.x, fmaf(a0.y, b0_c1.y, fmaf(a2.x, b1_c1.x, fmaf(a2.y, b1_c1.y, d[1]))));
    d[2] = fmaf(a1.x, b0_c0.x, fmaf(a1.y, b0_c0.y, fmaf(a3.x, b1_c0.x, fmaf(a3.y, b1_c0.y, d[2]))));
    d[3] = fmaf(a1.x, b0_c1.x, fmaf(a1.y, b0_c1.y, fmaf(a3.x, b1_c1.x, fmaf(a3.y, b1_c1.y, d[3]))));
  }
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
H3_MMA_ATTR void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int col0 = (t4 * 2) * 4;
  const int col1 = (t4 * 2 + 1) * 4;
  auto to_f2 = [](uint32_t u) -> float2 {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = gid * 4 + q;
    const int lb0 = col0 + q;
    const int lb1 = col1 + q;
    const float2 a0 = to_f2(__shfl_sync(0xffffffffu, a[0], la));
    const float2 a1 = to_f2(__shfl_sync(0xffffffffu, a[1], la));
    const float2 a2 = to_f2(__shfl_sync(0xffffffffu, a[2], la));
    const float2 a3 = to_f2(__shfl_sync(0xffffffffu, a[3], la));
    const float2 b0_c0 = to_f2(__shfl_sync(0xffffffffu, b0, lb0));
    const float2 b1_c0 = to_f2(__shfl_sync(0xffffffffu, b1, lb0));
    const float2 b0_c1 = to_f2(__shfl_sync(0xffffffffu, b0, lb1));
    const float2 b1_c1 = to_f2(__shfl_sync(0xffffffffu, b1, lb1));
    d[0] = fmaf(a0.x, b0_c0.x, fmaf(a0.y, b0_c0.y, fmaf(a2.x, b1_c0.x, fmaf(a2.y, b1_c0.y, d[0]))));
    d[1] = fmaf(a0.x, b0_c1.x, fmaf(a0.y, b0_c1.y, fmaf(a2.x, b1_c1.x, fmaf(a2.y, b1_c1.y, d[1]))));
    d[2] = fmaf(a1.x, b0_c0.x, fmaf(a1.y, b0_c0.y, fmaf(a3.x, b1_c0.x, fmaf(a3.y, b1_c0.y, d[2]))));
    d[3] = fmaf(a1.x, b0_c1.x, fmaf(a1.y, b0_c1.y, fmaf(a3.x, b1_c1.x, fmaf(a3.y, b1_c1.y, d[3]))));
  }
#endif
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); volatile stops sm_120 fragment hoisting spills.
H3_MMA_ATTR void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int col0 = (t4 * 2) * 4;
  const int col1 = (t4 * 2 + 1) * 4;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = gid * 4 + q;
    const int lb0 = col0 + q;
    const int lb1 = col1 + q;
    const int a0 = static_cast<int>(__shfl_sync(0xffffffffu, a[0], la));
    const int a1 = static_cast<int>(__shfl_sync(0xffffffffu, a[1], la));
    const int a2 = static_cast<int>(__shfl_sync(0xffffffffu, a[2], la));
    const int a3 = static_cast<int>(__shfl_sync(0xffffffffu, a[3], la));
    const int b0_c0 = static_cast<int>(__shfl_sync(0xffffffffu, b0, lb0));
    const int b1_c0 = static_cast<int>(__shfl_sync(0xffffffffu, b1, lb0));
    const int b0_c1 = static_cast<int>(__shfl_sync(0xffffffffu, b0, lb1));
    const int b1_c1 = static_cast<int>(__shfl_sync(0xffffffffu, b1, lb1));
    d[0] = __dp4a(a2, b1_c0, __dp4a(a0, b0_c0, d[0]));
    d[1] = __dp4a(a2, b1_c1, __dp4a(a0, b0_c1, d[1]));
    d[2] = __dp4a(a3, b1_c0, __dp4a(a1, b0_c0, d[2]));
    d[3] = __dp4a(a3, b1_c1, __dp4a(a1, b0_c1, d[3]));
  }
#endif
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const uint32_t word_off = static_cast<uint32_t>(lane & 3) * 4u;
  const uint32_t a0 = __shfl_sync(0xffffffffu, addr, gid);
  const uint32_t a1 = __shfl_sync(0xffffffffu, addr, 8 + gid);
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r[0]) : "r"(a0 + word_off) : "memory");
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r[1]) : "r"(a1 + word_off) : "memory");
#endif
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const uint32_t word_off = static_cast<uint32_t>(lane & 3) * 4u;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t row_addr = __shfl_sync(0xffffffffu, addr, m * 8 + gid);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r[m]) : "r"(row_addr + word_off) : "memory");
  }
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  const int lane = threadIdx.x & 31;
  const uint32_t col_off = static_cast<uint32_t>(lane >> 2) * 2u;
  const int r0 = (lane & 3) * 2;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t a0 = __shfl_sync(0xffffffffu, addr, m * 8 + r0);
    const uint32_t a1 = __shfl_sync(0xffffffffu, addr, m * 8 + r0 + 1);
    unsigned short lo, hi;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(a0 + col_off) : "memory");
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(a1 + col_off) : "memory");
    r[m] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (src_bytes == 16) {
    v = *static_cast<const uint4*>(gmem_src);
  } else if (src_bytes > 0) {
    auto* dst_b = reinterpret_cast<uint8_t*>(&v);
    const auto* src_b = static_cast<const uint8_t*>(gmem_src);
    for (int i = 0; i < src_bytes && i < 16; ++i) dst_b[i] = src_b[i];
  }
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint32_t v = 0u;
  if (src_bytes >= 4) {
    v = *static_cast<const uint32_t*>(gmem_src);
  } else if (src_bytes > 0) {
    auto* dst_b = reinterpret_cast<uint8_t*>(&v);
    const auto* src_b = static_cast<const uint8_t*>(gmem_src);
    for (int i = 0; i < src_bytes; ++i) dst_b[i] = src_b[i];
  }
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_dst), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint2 v = make_uint2(0u, 0u);
  if (src_bytes >= 8) {
    v = *static_cast<const uint2*>(gmem_src);
  } else if (src_bytes > 0) {
    auto* dst_b = reinterpret_cast<uint8_t*>(&v);
    const auto* src_b = static_cast<const uint8_t*>(gmem_src);
    for (int i = 0; i < src_bytes; ++i) dst_b[i] = src_b[i];
  }
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(smem_dst), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
  cp_async8(smem_addr(smem_dst), gmem_src, 8);
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

#undef H3_MMA_ATTR
}  // namespace h3::kernels
