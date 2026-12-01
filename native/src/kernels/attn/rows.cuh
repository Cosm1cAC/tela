// One head row of q or k as attention sees it: RMSNorm + split-half RoPE on the fly, FP32, 4 channels per lane.
#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>

namespace h3::attn {

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&x)[4]) {
  x[0] = __uint_as_float(u.x << 16);
  x[1] = __uint_as_float(u.x & 0xffff0000u);
  x[2] = __uint_as_float(u.y << 16);
  x[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&x)[4]) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// Four values already scaled into [-127, 127], rounded to nearest, as one word of INT8 codes (first value lowest).
__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
  const uint32_t lo = __byte_perm(__float2int_rn(a), __float2int_rn(b), 0x0040);
  const uint32_t hi = __byte_perm(__float2int_rn(c), __float2int_rn(d), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

// RMSNorm + split-half RoPE in place on 4 channels owned by `lane` of a 32-lane warp (engine row `e`).
// RoPE rotates pairs (c, c + 48), c < 48, by [[cos, -sin], [sin, cos]], so lanes 0-11 trade with 12-23 in one shuffle
// and lanes 24-31 (channels 96-127) pass through. Nothing is rounded between the norm and the rotation.
__device__ __forceinline__ void apply_norm_rope(float (&x)[4], const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                                float eps, int e, int lane) {
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / head_dim) + eps);
  float w[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(norm + 4 * lane), w);
  float n[4], m[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) n[i] = x[i] * r * w[i];
  const int partner = lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = __shfl_sync(0xffffffffu, n[i], partner);
  if (lane >= 24) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = n[i];
    return;
  }
  // four pairs x [2][2] BF16 = 32 bytes; lanes 0-11 take row 0 of each matrix (cos, -sin), lanes 12-23 row 1 (sin, cos)
  const uint4* t = reinterpret_cast<const uint4*>(rope + e * 192LL + 16 * (lane % 12));
  const uint4 t0 = t[0], t1 = t[1];
  const uint32_t words[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
  const bool is_low = lane < 12;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t row = is_low ? words[2 * i] : words[2 * i + 1];
    const float a = __uint_as_float(row << 16), b = __uint_as_float(row & 0xffff0000u);
    x[i] = is_low ? a * n[i] + b * m[i] : a * m[i] + b * n[i];
  }
}

// The whole warp reads engine row e of head h; lane l gets channels 4l..4l+3.
__device__ __forceinline__ void load_head_row(const __nv_bfloat16* base, const __nv_bfloat16* norm, const Source& src,
                                              int e, int h, int lane, float (&x)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(base + e * src.row_stride + h * src.head_stride + 4 * lane), x);
  if (src.input != Input::qkv || (src.reuse_tail && e >= src.queries)) return;
  apply_norm_rope(x, norm, src.rope, src.eps, e, lane);
}

// q and k rotated by H D before INT8 quantization: D a fixed +-1 diagonal, H the 128-point Walsh-Hadamard matrix
// scaled by 1/sqrt(128), so H D is orthogonal and every q.k is unchanged, while an outlier channel is spread over all 128
// and stops flattening the other codes of its row (comfy-kitchen's INT8 attention does the same). Channel c = 4 lane + i:
// the transform's two low bits are inside a lane, the five high ones across lanes (one shuffle each).
__device__ __forceinline__ void rotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;  // one fixed sign per channel
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * lane + i;
    if ((c < 64 ? lo >> c : hi >> (c - 64)) & 1) x[i] = -x[i];
  }
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= 0.08838834764831845f;
}

}  // namespace h3::attn
