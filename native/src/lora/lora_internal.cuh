// Shared BF16 low-rank GEMM, SwiGLU strip materialization, and BF16 vector packing for branch.cu and ref_branch.cu.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::lora::detail {

inline constexpr std::size_t kBlasWsBytes = std::size_t(4) << 20;

__device__ __forceinline__ uint4 pack8_bf16(const float (&v)[8]) {
  uint4 raw;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return raw;
}

// Materializes silu(gate) * up for rows [row_begin, row_begin + row_count) into [row_count, cols] BF16.
void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream);

// Row-major y [m, n] (ldy) = alpha * x [m, k] (ldx) * w^T [k, n] + beta * y [m, n] in BF16 with FP32 accumulation.
void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_size,
               cudaStream_t stream);

}  // namespace h3::lora::detail
