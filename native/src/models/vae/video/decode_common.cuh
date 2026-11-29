// Shared device helpers for the video VAE ViT3D decoder CUDA translation units.
#pragma once

#include "models/vae/video/decode_kernels.h"

#include <cstdint>

namespace h3::vae {

inline constexpr unsigned k_all_lanes = 0xffffffffu;

__device__ __forceinline__ float block_reduce_sum_8(float val, float (&wbuf)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_all_lanes, val, off);
  if (lane == 0) wbuf[warp] = val;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total += wbuf[w];
  return total;
}

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4, v[4] = b0 - b4;
  v[1] = b1 + b5, v[5] = b1 - b5;
  v[2] = b2 + b6, v[6] = b2 - b6;
  v[3] = b3 + b7, v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ unsigned subgrp_mask() {
  const unsigned lane = threadIdx.x & 31u;
  return (GroupSize == 128) ? (0xffffu << (lane & 16u)) : (0xffu << (lane & 24u));
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard_w4(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128);
  hadamard_local8(v);
  const unsigned gm = subgrp_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 128) ? 8 : 4;
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(gm, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
  constexpr float kNorm = (GroupSize == 128) ? 0.08838834764831845f : 0.125f;
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t pack_int4_group(const float (&v)[8], float clip, __half& scale_out) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned gm = subgrp_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 128) ? 8 : 4;
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(gm, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(gm, nmax, mask));
  }
  float s_raw = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f)) * clip;
  s_raw = fminf(fmaxf(s_raw, 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = max(-8, min(7, __float2int_rn(v[j] * inv_s)));
    packed |= (static_cast<std::uint32_t>(q & 0xF) << (4 * j));
  }
  return packed;
}

}  // namespace h3::vae
