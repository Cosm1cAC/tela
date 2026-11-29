// How a linear reads its input row: plain, or the SwiGLU of the FC1 output. The one implementation, used by every format's
// quantizer and by lora::branch.
#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>

#include <cstddef>

namespace h3::linear {

// ComfyUI's SwiGLU, silu(gate) * up, in FP32.
__device__ inline float swiglu(float gate, float up) { return gate / (1.f + __expf(-gate)) * up; }

// Element `col` of input row `row`; for swiglu, x has 2 * cols columns, gate half first.
__device__ inline float read_input(Input input, const __nv_bfloat16* x, int row, int col, int cols) {
  if (input == Input::plain) return __bfloat162float(x[std::size_t(row) * cols + col]);
  const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
  return swiglu(__bfloat162float(r[col]), __bfloat162float(r[cols + col]));
}

__device__ inline void unpack_bf16(uint4 raw, float (&v)[8]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    v[2 * i] = pair.x, v[2 * i + 1] = pair.y;
  }
}

// Elements col .. col + 7 of input row `row` as one 16-byte load per half: the same values as read_input, eight at a time.
// col is a multiple of 8 and x 16-byte aligned.
__device__ inline void read_input8(Input input, const __nv_bfloat16* x, int row, int col, int cols, float (&v)[8]) {
  if (input == Input::plain) return unpack_bf16(*reinterpret_cast<const uint4*>(x + std::size_t(row) * cols + col), v);
  const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
  float up[8];
  unpack_bf16(*reinterpret_cast<const uint4*>(r + col), v);
  unpack_bf16(*reinterpret_cast<const uint4*>(r + cols + col), up);
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = swiglu(v[k], up[k]);
}

}  // namespace h3::linear
