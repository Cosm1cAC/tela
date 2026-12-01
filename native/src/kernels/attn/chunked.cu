// Chunked QKV single-pass attention producers for Dense and Spark (Even reblock + Odd cached-reblock).
#include "kernels/attn/chunked.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/attn/spark/reblock.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <stdexcept>

namespace h3::attn::chunked {
namespace {

constexpr int warps = 8, threads = warps * 32;
constexpr int vt_stride = tile / 4 + 1;  // 17 uint32 words per channel: bank-conflict-free 64x128 transpose
constexpr float fp8_v_max = 0.98f;
constexpr float dense_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

__host__ __device__ constexpr bool is_8bit(Path path) { return path != Path::mma_int8_f16; }
__host__ __device__ constexpr float dense_v_max(Path path) { return path == Path::mma_fp8 ? fp8_v_max : 127.f; }

__device__ __forceinline__ std::uint8_t dense_v_code(Path path, float x) {
  if (path == Path::mma_fp8) {
    const float clamped = fmaxf(-fp8_v_max, fminf(fp8_v_max, x));
    return __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
  }
  return std::uint8_t(std::int8_t(max(-127, min(127, __float2int_rn(x)))));
}

__device__ __forceinline__ std::int8_t s8_to_e4m3(std::int8_t q) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = fp8_v_max / 127.0f;
  return static_cast<std::int8_t>(ptx::pack_e4m3(float(q) * s, 0.f, 0.f, 0.f) & 0xffu);
#else
  (void)q;
  __trap();
  return 0;
#endif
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

__device__ __forceinline__ float e4m3_to_s8_unit(std::int8_t b) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(hr)) * (127.0f / fp8_v_max);
}

// Loads raw Q or K from L2-hot qkv_chunk at local row `local_r`, applies RMSNorm + split-half RoPE at global row `e`.
__device__ __forceinline__ void load_chunk_qk(const __nv_bfloat16* qkv_chunk, int qk_part, int local_r, int e, int h,
                                              int heads, const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                              float eps, int lane, float (&x)[4]) {
  const long long width = 1LL * heads * head_dim;
  const long long off = 1LL * local_r * 3 * width + 1LL * qk_part * width + h * head_dim + 4 * lane;
  unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_chunk + off), x);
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

__device__ __forceinline__ void reduce_vpeak_cta(float (&v_smem)[4][head_dim], const float (&top)[4],
                                                 float* dst, int tid, int warp, int lane) {
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp - 4][4 * lane + c] = fmaxf(v_smem[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float pk = fmaxf(fmaxf(v_smem[0][tid], v_smem[1][tid]), fmaxf(v_smem[2][tid], v_smem[3][tid]));
    const unsigned int bits = __float_as_uint(pk);
    if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(dst + tid), bits);
  }
}

// ---- Extract reuse KV directly from L2-hot qkv_chunk ----

__global__ void __launch_bounds__(warps * 32)
    extract_reuse_kv_chunk_kernel(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* k_norm,
                                  const __nv_bfloat16* rope, float eps, int chunk_r0, int e_begin, int active_rows,
                                  int heads, __nv_bfloat16* k_out, __nv_bfloat16* v_out) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= heads) return;
  const int e = e_begin + r;
  const int local_r = e - chunk_r0;
  const std::size_t dst = (std::size_t(e - active_rows) * heads + h) * head_dim + 4 * lane;
  float x[4];
  load_chunk_qk(qkv_chunk, 1, local_r, e, h, heads, k_norm, rope, eps, lane, x);
  *reinterpret_cast<uint2*>(k_out + dst) = pack_bf16x4(x);
  const long long width = 1LL * heads * head_dim;
  *reinterpret_cast<uint2*>(v_out + dst) =
      *reinterpret_cast<const uint2*>(qkv_chunk + (1LL * local_r * 3 + 2) * width + h * head_dim + 4 * lane);
}

// ---- Chunk-0 deterministic K-mean (and optional V-peak) estimator ----

__global__ void __launch_bounds__(warps * 32)
    chunk0_k_tile_sum_kernel(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                             float eps, int chunk_len, int heads, float* tile_sums, float* v_peak_out) {
  const int t = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float smem[warps][head_dim];
  __shared__ float vsmem[warps][head_dim];
  const int r0 = t * tile, len = min(tile, chunk_len - r0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float vtop[4] = {0.f, 0.f, 0.f, 0.f};
  const long long width = 1LL * heads * head_dim;
  for (int i = warp; i < len; i += warps) {
    const int e = r0 + i;
    float x[4];
    load_chunk_qk(qkv_chunk, 1, e, e, h, heads, k_norm, rope, eps, lane, x);
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] += x[c];
    if (v_peak_out) {
      float v[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_chunk + (1LL * e * 3 + 2) * width + h * head_dim + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) vtop[c] = fmaxf(vtop[c], fabsf(v[c]));
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    smem[warp][4 * lane + c] = acc[c];
    if (v_peak_out) vsmem[warp][4 * lane + c] = vtop[c];
  }
  __syncthreads();
  if (tid < head_dim) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) sum += smem[w][tid];
    tile_sums[(std::size_t(h) * gridDim.x + t) * head_dim + tid] = sum;
    if (v_peak_out) {
      float mx = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) mx = fmaxf(mx, vsmem[w][tid]);
      atomicMax(reinterpret_cast<unsigned int*>(v_peak_out + h * head_dim + tid), __float_as_uint(mx));
    }
  }
}

__global__ void __launch_bounds__(head_dim)
    chunk0_k_reduce_kernel(const float* tile_sums, int n_tiles, int chunk_len, float* k_mean_out,
                           float* v_scale_out, const float* v_peak_in, float v_div, float mult) {
  const int h = blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  for (int t = 0; t < n_tiles; ++t) sum += tile_sums[(std::size_t(h) * n_tiles + t) * head_dim + d];
  k_mean_out[h * head_dim + d] = sum / float(chunk_len);
  if (v_scale_out && v_peak_in) {
    const float pk = fmaxf(v_peak_in[h * head_dim + d] * mult, 1e-6f);
    v_scale_out[h * head_dim + d] = pk / v_div;
  }
}

__global__ void __launch_bounds__(head_dim)
    init_stats_from_lagged_kernel(const float* lagged_k_mean, const float* lagged_v_peak, float* dst_k_mean,
                                  float* dst_v_scale, float v_div, float mult) {
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (dst_k_mean) dst_k_mean[idx] = lagged_k_mean[idx];
  if (dst_v_scale) dst_v_scale[idx] = fmaxf(lagged_v_peak[idx] * mult, 1e-6f) / v_div;
}

// =====================================================================================================================
// CHUNKED DENSE KERNELS
// =====================================================================================================================

template <Path path, bool fast_v>
__global__ void __launch_bounds__(warps * 32)
    dense_scatter_chunk_kernel(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                               const __nv_bfloat16* rope, float eps, int chunk_r0, int chunk_len, int rows, int queries,
                               int heads, int tiles, const std::int32_t* dense_inv, DenseOperands ops,
                               __nv_bfloat16* v_bf16_tmp, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, chunk_len - blk_r0);
  const long long width = 1LL * heads * head_dim;
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  float4 inv_vs{};
  if constexpr (fast_v) {
    const float4 vs = *reinterpret_cast<const float4*>(ops.v_scale + h * head_dim + 4 * lane);
    inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  }
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = chunk_r0 + local_r;
    const int r = dense_inv[std::size_t(h) * rows + e];
    const int t = r / tile, key = r % tile;
    const int slot = is_8bit(path) ? slot_of(key) : key;

    if (e < queries) {
      float qx[4];
      load_chunk_qk(qkv_chunk, 0, local_r, e, h, heads, q_norm, rope, eps, lane, qx);
      rotate(qx, lane);
      float a = fmaxf(fmaxf(fabsf(qx[0]), fabsf(qx[1])), fmaxf(fabsf(qx[2]), fabsf(qx[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<uint32_t*>(ops.q + (std::size_t(h) * rows + r) * head_dim + 4 * lane) =
          pack_s8x4(qx[0] * inv, qx[1] * inv, qx[2] * inv, qx[3] * inv);
      if (lane == 0) ops.q_scale[std::size_t(h) * rows + r] = a * (dense_scale_log2 / 127.f);
    } else {
      if (lane == 0) ops.q_scale[std::size_t(h) * rows + r] = -1.f;
    }

    {
      float kx[4];
      load_chunk_qk(qkv_chunk, 1, local_r, e, h, heads, k_norm, rope, eps, lane, kx);
      kx[0] -= mean.x, kx[1] -= mean.y, kx[2] -= mean.z, kx[3] -= mean.w;
      rotate(kx, lane);
      float a = fmaxf(fmaxf(fabsf(kx[0]), fabsf(kx[1])), fmaxf(fabsf(kx[2]), fabsf(kx[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
      const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
      *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) =
          pack_s8x4(kx[0] * inv, kx[1] * inv, kx[2] * inv, kx[3] * inv);
      if (lane == 0) ops.k_scale[at] = make_float2(scale, -12582912.f * scale);
    }

    const uint2 vraw = *reinterpret_cast<const uint2*>(qkv_chunk + (1LL * local_r * 3 + 2) * width + h * head_dim + 4 * lane);
    float v[4];
    unpack_bf16x4(vraw, v);
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    if constexpr (fast_v) {
      const uint32_t w = static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[0] * inv_vs.x)) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[1] * inv_vs.y)) << 8) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[2] * inv_vs.z)) << 16) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[3] * inv_vs.w)) << 24);
      unsigned char* dst = static_cast<unsigned char*>(ops.v) + ((std::size_t(h) * tiles + t) * tile + key) * head_dim + 4 * lane;
      *reinterpret_cast<uint32_t*>(dst) = w;
    } else {
      *reinterpret_cast<uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane) = vraw;
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

template <Path path, bool fast_v>
__global__ void __launch_bounds__(warps * 32)
    dense_scatter_tail_kernel(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, int active_rows, int rows,
                              int heads, int tiles, const std::int32_t* dense_inv, DenseOperands ops,
                              __nv_bfloat16* v_bf16_tmp, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int reusable = rows - active_rows;
  const int len = min(tile, reusable - blk_r0);
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  float4 inv_vs{};
  if constexpr (fast_v) {
    const float4 vs = *reinterpret_cast<const float4*>(ops.v_scale + h * head_dim + 4 * lane);
    inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  }
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int r_tail = blk_r0 + i;
    const int e = active_rows + r_tail;
    const int r = dense_inv[std::size_t(h) * rows + e];
    const int t = r / tile, key = r % tile;
    const int slot = is_8bit(path) ? slot_of(key) : key;
    const std::size_t src_at = (std::size_t(r_tail) * heads + h) * head_dim + 4 * lane;

    if (lane == 0) ops.q_scale[std::size_t(h) * rows + r] = -1.f;

    float kx[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(k_in + src_at), kx);
    kx[0] -= mean.x, kx[1] -= mean.y, kx[2] -= mean.z, kx[3] -= mean.w;
    rotate(kx, lane);
    float a = fmaxf(fmaxf(fabsf(kx[0]), fabsf(kx[1])), fmaxf(fabsf(kx[2]), fabsf(kx[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) =
        pack_s8x4(kx[0] * inv, kx[1] * inv, kx[2] * inv, kx[3] * inv);
    if (lane == 0) ops.k_scale[at] = make_float2(scale, -12582912.f * scale);

    const uint2 vraw = *reinterpret_cast<const uint2*>(v_in + src_at);
    float v[4];
    unpack_bf16x4(vraw, v);
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    if constexpr (fast_v) {
      const uint32_t w = static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[0] * inv_vs.x)) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[1] * inv_vs.y)) << 8) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[2] * inv_vs.z)) << 16) |
                         (static_cast<uint32_t>(dense_v_code(Path::mma_fp8, v[3] * inv_vs.w)) << 24);
      unsigned char* dst = static_cast<unsigned char*>(ops.v) + ((std::size_t(h) * tiles + t) * tile + key) * head_dim + 4 * lane;
      *reinterpret_cast<uint32_t*>(dst) = w;
    } else {
      *reinterpret_cast<uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane) = vraw;
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

__global__ void __launch_bounds__(head_dim)
    dense_save_stats_kernel(const float* src_k_mean, const float* v_peak_next, float* ops_v_scale,
                            float* lagged_k_mean, float* lagged_v_peak, bool write_ops_vscale, float v_div) {
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (lagged_k_mean && src_k_mean) lagged_k_mean[idx] = src_k_mean[idx];
  const float pk = v_peak_next[idx];
  if (lagged_v_peak) lagged_v_peak[idx] = pk;
  if (write_ops_vscale && ops_v_scale) ops_v_scale[idx] = pk > 0.f ? pk / v_div : 1.f;
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_pad_last_tile_kernel(int rows, int tiles, DenseOperands ops) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = tiles - 1;
  const int rem = rows - t * tile;
  for (int key = rem + warp; key < tile; key += warps) {
    const int slot = is_8bit(path) ? slot_of(key) : key;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) = 0u;
    if (lane == 0) ops.k_scale[at] = make_float2(0.f, -3e38f);
  }
}

// Converts v_bf16_tmp ([rows, heads, 128] BF16 engine order) into ops.v ([heads, tiles, ...] kernel order).
template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_quantize_v_from_bf16_kernel(const __nv_bfloat16* v_bf16_tmp, const std::int32_t* dense_order, int rows,
                                      int heads, int tiles, DenseOperands ops) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = t * tile, len = min(tile, rows - t0);
  if constexpr (path == Path::mma_int8_f16) {
    for (int key = warp; key < tile; key += warps) {
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (key < len) {
        const int e = dense_order[std::size_t(h) * rows + t0 + key];
        unpack_bf16x4(*reinterpret_cast<const uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane), v);
      }
      const __half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
      *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + (std::size_t(h) * tiles * tile + t0 + key) * head_dim + 4 * lane) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
    return;
  } else {
    __shared__ __align__(16) union {
      __nv_bfloat16 sv[tile * head_dim];
      uint32_t vt[head_dim * vt_stride];
    } smem;
    for (int key = warp; key < tile; key += warps) {
      uint2 vraw = make_uint2(0u, 0u);
      if (key < len) {
        const int e = dense_order[std::size_t(h) * rows + t0 + key];
        vraw = *reinterpret_cast<const uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane);
      }
      *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
    }
    __syncthreads();
    uint32_t vq[tile / 4];
    if (tid < head_dim) {
      float inv_v;
      if constexpr (path == Path::mma_fp8) {
        inv_v = 1.f / ops.v_scale[h * head_dim + tid];
      } else {
        float peak = 0.f;
        for (int i = 0; i < len; ++i) peak = fmaxf(peak, fabsf(__bfloat162float(smem.sv[i * head_dim + tid])));
        ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + tid] = peak;
        inv_v = peak > 0.f ? 127.f / peak : 0.f;
      }
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) {
        uint32_t word = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = g * 4 + j;
          const float vf = i < len ? __bfloat162float(smem.sv[i * head_dim + tid]) : 0.f;
          const uint32_t q = static_cast<uint32_t>(dense_v_code(path, vf * inv_v));
          word |= q << (j * 8);
        }
        vq[g] = word;
      }
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
    }
    __syncthreads();
    unsigned char* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
    const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int ch = rep * 64 + c_sub;
      const uint32_t* p = smem.vt + ch * vt_stride + q4 * 4;
      *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  }
}

// In-place 64x128 -> 128x64 byte transpose for one E4M3 V tile (fast single-pass dense).
__global__ void __launch_bounds__(warps * 32)
    dense_transpose_v_inplace_kernel(unsigned char* v_buf, int rows, int tiles) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x;
  const int len = min(tile, rows - t * tile);
  __shared__ __align__(16) unsigned char s_in[tile * head_dim];  // 8,192 B
  __shared__ __align__(16) uint32_t s_vt[head_dim * vt_stride];  // 8,704 B

  unsigned char* tile_ptr = v_buf + (std::size_t(h) * tiles + t) * (tile * head_dim);
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int idx = rep * threads + tid;
    const int r = idx >> 3;
    const uint4 w = r < len ? reinterpret_cast<const uint4*>(tile_ptr)[idx] : make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(s_in)[idx] = w;
  }
  __syncthreads();
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      const uint32_t b0 = s_in[(g * 4 + 0) * head_dim + tid];
      const uint32_t b1 = s_in[(g * 4 + 1) * head_dim + tid];
      const uint32_t b2 = s_in[(g * 4 + 2) * head_dim + tid];
      const uint32_t b3 = s_in[(g * 4 + 3) * head_dim + tid];
      s_vt[tid * vt_stride + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
  __syncthreads();
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = s_vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(tile_ptr + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

// =====================================================================================================================
// CHUNKED SPARK KERNELS (ODD = cached reblock direct scatter, EVEN = engine-order pack + reblock + gather)
// =====================================================================================================================

__global__ void __launch_bounds__(256)
    build_spark_inv_perm_kernel(const std::int32_t* query_perm, const std::int32_t* key_perm, const std::int32_t* order,
                                int rows, int video_tokens, std::int32_t* inv_q, std::int32_t* inv_k) {
  const int h = blockIdx.y;
  const int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= rows) return;
  const int eq = spark::map_row(pos, query_perm, order, rows, video_tokens, h);
  inv_q[std::size_t(h) * rows + eq] = pos;
  if (inv_k) {
    const int ek = spark::map_row(pos, key_perm, order, rows, video_tokens, h);
    inv_k[std::size_t(h) * rows + ek] = pos;
  }
}

// ODD SPARK: L2-hot single-pass scatter straight into permuted b.q, b.k, and tile-row-major b.v_t.
template <bool is_fp8_v>
__global__ void __launch_bounds__(warps * 32)
    spark_odd_scatter_chunk_kernel(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* q_norm,
                                   const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, int chunk_r0,
                                   int chunk_len, spark::Dims dims, const std::int32_t* inv_q, const std::int32_t* inv_k,
                                   spark::Buffers b, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, chunk_len - blk_r0);
  const long long width = 1LL * dims.heads * head_dim;
  const float4 km = *reinterpret_cast<const float4*>(b.k_mean + h * head_dim + 4 * lane);
  const float4 vs = *reinterpret_cast<const float4*>(b.v_scale + h * head_dim + 4 * lane);
  const float4 inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = chunk_r0 + local_r;
    const int pos_q = inv_q[std::size_t(h) * dims.rows + e];
    const int pos_k = inv_k ? inv_k[std::size_t(h) * dims.rows + e] : pos_q;

    {
      float qx[4] = {0.f, 0.f, 0.f, 0.f};
      if (e < dims.queries) {
        load_chunk_qk(qkv_chunk, 0, local_r, e, h, dims.heads, q_norm, rope, eps, lane, qx);
        unpack_bf16x4(pack_bf16x4(qx), qx);
      }
      float a = fmaxf(fmaxf(fabsf(qx[0]), fabsf(qx[1])), fmaxf(fabsf(qx[2]), fabsf(qx[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.q_scale[std::size_t(h) * dims.rows + pos_q] = scale;
      const float inv = 1.f / scale;
      *reinterpret_cast<uint32_t*>(b.q + (std::size_t(h) * dims.rows + pos_q) * head_dim + spark::permute_dim(4 * lane)) =
          spark::pack_clamped_s8x4(qx[0], qx[1], qx[2], qx[3], inv);
    }

    {
      float kx[4];
      load_chunk_qk(qkv_chunk, 1, local_r, e, h, dims.heads, k_norm, rope, eps, lane, kx);
      unpack_bf16x4(pack_bf16x4(kx), kx);
      float diff[4] = {kx[0] - km.x, kx[1] - km.y, kx[2] - km.z, kx[3] - km.w};
      float a = fmaxf(fmaxf(fabsf(diff[0]), fabsf(diff[1])), fmaxf(fabsf(diff[2]), fabsf(diff[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      const int kb = pos_k / tile, p = slot_of(pos_k % tile);
      const std::size_t k_at = (std::size_t(h) * dims.tiles + kb) * tile + p;
      if (lane == 0) b.k_scale[k_at] = make_float2(scale, 0.f);
      const float inv = 1.f / scale;
      *reinterpret_cast<uint32_t*>(b.k + k_at * head_dim + spark::permute_dim(4 * lane)) =
          spark::pack_clamped_s8x4(diff[0], diff[1], diff[2], diff[3], inv);
    }

    {
      float v[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_chunk + (1LL * local_r * 3 + 2) * width + h * head_dim + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      uint32_t w = static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[0], inv_vs.x))) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[1], inv_vs.y))) << 8) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[2], inv_vs.z))) << 16) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[3], inv_vs.w))) << 24);
      if constexpr (is_fp8_v) w = s8x4_to_e4m3x4(w);
      const int kb = pos_k / tile, s = pos_k % tile;
      std::int8_t* v_dst = b.v_t + ((std::size_t(h) * dims.tiles + kb) * tile + s) * head_dim + 4 * lane;
      *reinterpret_cast<uint32_t*>(v_dst) = w;
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

template <bool is_fp8_v>
__global__ void __launch_bounds__(warps * 32)
    spark_odd_scatter_tail_kernel(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, int active_rows,
                                  spark::Dims dims, const std::int32_t* inv_q, const std::int32_t* inv_k,
                                  spark::Buffers b, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int reusable = dims.rows - active_rows;
  const int len = min(tile, reusable - blk_r0);
  const float4 km = *reinterpret_cast<const float4*>(b.k_mean + h * head_dim + 4 * lane);
  const float4 vs = *reinterpret_cast<const float4*>(b.v_scale + h * head_dim + 4 * lane);
  const float4 inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int r_tail = blk_r0 + i;
    const int e = active_rows + r_tail;
    const int pos_q = inv_q[std::size_t(h) * dims.rows + e];
    const int pos_k = inv_k ? inv_k[std::size_t(h) * dims.rows + e] : pos_q;
    const std::size_t src_at = (std::size_t(r_tail) * dims.heads + h) * head_dim + 4 * lane;

    if (lane == 0) b.q_scale[std::size_t(h) * dims.rows + pos_q] = 1e-8f;
    *reinterpret_cast<uint32_t*>(b.q + (std::size_t(h) * dims.rows + pos_q) * head_dim + spark::permute_dim(4 * lane)) = 0u;

    float kx[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(k_in + src_at), kx);
    float diff[4] = {kx[0] - km.x, kx[1] - km.y, kx[2] - km.z, kx[3] - km.w};
    float a = fmaxf(fmaxf(fabsf(diff[0]), fabsf(diff[1])), fmaxf(fabsf(diff[2]), fabsf(diff[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float scale = fmaxf(a / 127.0f, 1e-8f);
    const int kb = pos_k / tile, p = slot_of(pos_k % tile);
    const std::size_t k_at = (std::size_t(h) * dims.tiles + kb) * tile + p;
    if (lane == 0) b.k_scale[k_at] = make_float2(scale, 0.f);
    const float inv = 1.f / scale;
    *reinterpret_cast<uint32_t*>(b.k + k_at * head_dim + spark::permute_dim(4 * lane)) =
        spark::pack_clamped_s8x4(diff[0], diff[1], diff[2], diff[3], inv);

    float v[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(v_in + src_at), v);
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    uint32_t w = static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[0], inv_vs.x))) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[1], inv_vs.y))) << 8) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[2], inv_vs.z))) << 16) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[3], inv_vs.w))) << 24);
    if constexpr (is_fp8_v) w = s8x4_to_e4m3x4(w);
    std::int8_t* v_dst = b.v_t + ((std::size_t(h) * dims.tiles + kb) * tile + (pos_k % tile)) * head_dim + 4 * lane;
    *reinterpret_cast<uint32_t*>(v_dst) = w;
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

// Deterministic centroid from already-quantized b.q + b.q_scale (1 CTA per query tile, head).
__global__ void __launch_bounds__(head_dim)
    spark_centroid_from_q_kernel(spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) float scratch[head_dim];
  const int qb = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int t0 = qb * tile, len = min(tile, dims.rows - t0);
  const int pd = spark::permute_dim(d);
  float c = 0.f;
#pragma unroll 4
  for (int t = 0; t < len; ++t) {
    const std::size_t row = std::size_t(h) * dims.rows + (t0 + t);
    c += float(b.q[row * head_dim + pd]) * b.q_scale[row];
  }
  c /= float(len);
  const float cscale = fmaxf(spark::max_of_block(fabsf(c), scratch) / 127.0f, 1e-8f);
  char* bytes = reinterpret_cast<char*>(scratch);
  bytes[pd] = static_cast<char>(spark::to_int8(c, 1.f / cscale));
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * dims.tiles + qb;
  if (d < head_dim / 16)
    reinterpret_cast<uint4*>(b.centroid + tile_of_head * head_dim)[d] = reinterpret_cast<const uint4*>(bytes)[d];
  if (d == 0) b.centroid_scale[tile_of_head] = cscale;
  b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + d] = c;
}

__global__ void __launch_bounds__(head_dim)
    spark_reduce_anchor_kernel(spark::Dims dims, spark::Buffers b) {
  const int h = blockIdx.x, d = threadIdx.x;
  float qsum = 0.f;
  const int vtiles = (dims.video_tokens + tile - 1) / tile;
  for (int qb = 0; qb < vtiles; ++qb) {
    const int len = min(tile, dims.video_tokens - qb * tile);
    qsum = fmaf(b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + d], float(len), qsum);
  }
  b.anchor[h * head_dim + d] = qsum / float(dims.video_tokens);
  for (int n = dims.tiles; n < dims.padded; ++n) {
    b.pool_k[(std::size_t(h) * dims.padded + n) * head_dim + d] = 0;
    if (d == 0) b.pool_scale[std::size_t(h) * dims.padded + n] = 0.f;
  }
}

// ODD SPARK Phase 2: reads 1-byte b.k + 1-byte row-major b.v_t, computes summary_k, pool_k, pool_mean, summary_v,
// and transposes b.v_t [64, 128] -> [128, 64] IN-PLACE.
template <bool is_fp8_v>
__global__ void __launch_bounds__(threads)
    spark_summarize_transpose_quantized_kernel(spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    unsigned char v_in[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ float scores[tile];
  __shared__ float k_mean_s[head_dim];
  __shared__ float anchor_s[head_dim];
  __shared__ float reduce[head_dim];
  __shared__ float smax, sden, slm;

  const int kb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, dims.rows - t0);

  float km_d = 0.f, a_d = 0.f;
  if (tid < head_dim) {
    km_d = b.k_mean[h * head_dim + tid];
    a_d = b.anchor[h * head_dim + tid];
    k_mean_s[tid] = km_d;
    anchor_s[tid] = a_d;
  }
  __syncthreads();

  const std::size_t k_first = (std::size_t(h) * dims.tiles + kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      const float sc = b.k_scale[k_first + p].x;
      const uint32_t w = *reinterpret_cast<const uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane));
      float x[4];
      x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc + k_mean_s[4 * lane + 0];
      x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc + k_mean_s[4 * lane + 1];
      x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc + k_mean_s[4 * lane + 2];
      x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc + k_mean_s[4 * lane + 3];
      *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = pack_bf16x4(x);
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, spark::neg);
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)) = 0u;
    }
  }
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    float dot = 0.f;
    const __nv_bfloat16* row = smem.bf16 + i * head_dim;
#pragma unroll
    for (int c = lane; c < head_dim; c += 32) dot = fmaf(__bfloat162float(row[c]), anchor_s[c], dot);
#pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[i] = dot * spark::scale_log2;
  }
  __syncthreads();
  if (tid < 32) {
    float m = tid < len ? scores[tid] : spark::neg;
    if (tid + 32 < len) m = fmaxf(m, scores[tid + 32]);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (tid == 0) smax = m;
  }
  __syncthreads();
  if (tid < len) scores[tid] = exp2f(scores[tid] - smax);
  __syncthreads();
  if (tid == 0) {
    float den = 0.f;
#pragma unroll 4
    for (int i = 0; i < len; ++i) den += scores[i];
    sden = den;
  }
  __syncthreads();

  float sk = 0.f, pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  if (tid < head_dim) {
#pragma unroll 4
    for (int i = 0; i < len; ++i) {
      const float kf = __bfloat162float(smem.bf16[i * head_dim + tid]);
      sk = fmaf(scores[i], kf, sk);
      pm_acc += kf;
    }
    sk /= sden;
    sk_bf = __float2bfloat16(sk);
    reduce[tid] = a_d * sk;
    b.pool_mean[(std::size_t(h) * dims.padded + kb) * head_dim + tid] = pm_acc / float(len);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] += reduce[tid + width];
    __syncthreads();
  }
  if (tid == 0) slm = smax + log2f(sden) - reduce[0] * spark::scale_log2;
  __syncthreads();

  float px = 0.f;
  if (tid < head_dim) {
    px = pm_acc / float(len) - km_d;
    reduce[tid] = fabsf(px);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float pscale = fmaxf(reduce[0] / 127.0f, 1e-12f);
  if (tid == 0) b.pool_scale[std::size_t(h) * dims.padded + kb] = pscale;
  if (tid < head_dim)
    b.pool_k[(std::size_t(h) * dims.padded + kb) * head_dim + spark::permute_dim(tid)] = spark::to_int8(px, 1.f / pscale);
  __syncthreads();

  float xk = 0.f;
  if (tid < head_dim) {
    xk = __bfloat162float(sk_bf) - km_d;
    reduce[tid] = fabsf(xk);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float k_scale = fmaxf(reduce[0] / 127.f, 1e-8f);
  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  if (tid < head_dim)
    b.summary_k[(std::size_t(h) * dims.padded + physical) * head_dim + spark::permute_dim(tid)] =
        spark::to_int8(xk, 1.f / k_scale);
  if (tid == 0) b.summary_scale[std::size_t(h) * dims.padded + physical] = make_float2(k_scale, slm);
  __syncthreads();

  // Phase 3: Load 1-byte row-major b.v_t tile (8 KB) into smem.v_in, compute summary_v, transpose IN-PLACE.
  std::int8_t* v_tile = b.v_t + (std::size_t(h) * dims.tiles + kb) * (head_dim * tile);
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int idx = rep * threads + tid;
    const int r = idx >> 3;
    const uint4 w = r < len ? reinterpret_cast<const uint4*>(v_tile)[idx] : make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(smem.v_in)[idx] = w;
  }
  __syncthreads();

  uint32_t vq[tile / 4];
  if (tid < head_dim) {
    float sv_unit = 0.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = g * 4 + j;
        const std::int8_t vb = i < len ? static_cast<std::int8_t>(smem.v_in[i * head_dim + tid]) : std::int8_t(0);
        if (i < len) {
          const float vf_u = is_fp8_v ? e4m3_to_s8_unit(vb) : float(vb);
          sv_unit = fmaf(scores[i], vf_u, sv_unit);
        }
        word |= static_cast<uint32_t>(static_cast<std::uint8_t>(vb)) << (j * 8);
      }
      vq[g] = word;
    }
    sv_unit /= sden;
    std::int8_t sv_q = spark::to_int8(sv_unit, 1.f);
    if constexpr (is_fp8_v) sv_q = s8_to_e4m3(sv_q);
    std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (dims.padded / tile) + (kb / tile)) * head_dim + tid) * tile;
    sv_row[kb % tile] = sv_q;
    if (kb == dims.tiles - 1) {
      const int rem = dims.tiles % tile;
      if (rem != 0) {
        for (int col = rem; col < tile; ++col) sv_row[col] = 0;
      }
    }
  }
  __syncthreads();
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
  }
  __syncthreads();
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = smem.vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(v_tile + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

__global__ void __launch_bounds__(head_dim)
    spark_update_lagged_stats_kernel(const float* pool_mean, int tiles, int padded, const float* v_peak_next,
                                     float* lagged_k_mean, float* lagged_v_peak) {
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int kb = 0; kb < tiles; ++kb) ksum += pool_mean[(std::size_t(h) * padded + kb) * head_dim + d];
  lagged_k_mean[h * head_dim + d] = ksum / float(tiles);
  lagged_v_peak[h * head_dim + d] = v_peak_next[h * head_dim + d];
}

// ---- EVEN SPARK: pack engine-order 8-bit Q/K/V + BF16 Q_samples -> reblock_chunked -> gather ----

template <bool is_fp8_v>
__global__ void __launch_bounds__(warps * 32)
    spark_even_pack_chunk_kernel(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 const __nv_bfloat16* rope, float eps, int chunk_r0, int chunk_len, int queries,
                                 int heads, const std::int32_t* sample_slot, const float* v_peak_lagged,
                                 std::int8_t* q_eng, float* q_scale_eng, __nv_bfloat16* q_samples_bf16,
                                 std::int8_t* k_eng, float* k_scale_eng, std::int8_t* v_eng, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, chunk_len - blk_r0);
  const long long width = 1LL * heads * head_dim;
  const float4 vp = *reinterpret_cast<const float4*>(v_peak_lagged + h * head_dim + 4 * lane);
  const float inv0 = 127.f / fmaxf(vp.x * v_headroom, 1e-6f);
  const float inv1 = 127.f / fmaxf(vp.y * v_headroom, 1e-6f);
  const float inv2 = 127.f / fmaxf(vp.z * v_headroom, 1e-6f);
  const float inv3 = 127.f / fmaxf(vp.w * v_headroom, 1e-6f);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = chunk_r0 + local_r;
    const std::size_t row_h = std::size_t(e) * heads + h;

    {
      float qx[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 packed = make_uint2(0u, 0u);
      if (e < queries) {
        load_chunk_qk(qkv_chunk, 0, local_r, e, h, heads, q_norm, rope, eps, lane, qx);
        packed = pack_bf16x4(qx);
        unpack_bf16x4(packed, qx);
      }
      const int slot = sample_slot[e];
      if (slot >= 0) {
        *reinterpret_cast<uint2*>(q_samples_bf16 + (std::size_t(slot) * heads + h) * head_dim + 4 * lane) = packed;
      }
      float a = fmaxf(fmaxf(fabsf(qx[0]), fabsf(qx[1])), fmaxf(fabsf(qx[2]), fabsf(qx[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) q_scale_eng[row_h] = scale;
      const float inv = 1.f / scale;
      *reinterpret_cast<uint32_t*>(q_eng + row_h * head_dim + spark::permute_dim(4 * lane)) =
          spark::pack_clamped_s8x4(qx[0], qx[1], qx[2], qx[3], inv);
    }

    {
      float kx[4];
      load_chunk_qk(qkv_chunk, 1, local_r, e, h, heads, k_norm, rope, eps, lane, kx);
      unpack_bf16x4(pack_bf16x4(kx), kx);
      float a = fmaxf(fmaxf(fabsf(kx[0]), fabsf(kx[1])), fmaxf(fabsf(kx[2]), fabsf(kx[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) k_scale_eng[row_h] = scale;
      const float inv = 1.f / scale;
      *reinterpret_cast<uint32_t*>(k_eng + row_h * head_dim + 4 * lane) =
          spark::pack_clamped_s8x4(kx[0], kx[1], kx[2], kx[3], inv);
    }

    {
      float v[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_chunk + (1LL * local_r * 3 + 2) * width + h * head_dim + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      uint32_t w = static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[0], inv0))) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[1], inv1))) << 8) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[2], inv2))) << 16) |
                   (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[3], inv3))) << 24);
      if constexpr (is_fp8_v) w = s8x4_to_e4m3x4(w);
      *reinterpret_cast<uint32_t*>(v_eng + row_h * head_dim + 4 * lane) = w;
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

template <bool is_fp8_v>
__global__ void __launch_bounds__(warps * 32)
    spark_even_pack_tail_kernel(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, int active_rows, int rows,
                                int heads, const std::int32_t* sample_slot, const float* v_peak_lagged,
                                std::int8_t* q_eng, float* q_scale_eng, __nv_bfloat16* q_samples_bf16,
                                std::int8_t* k_eng, float* k_scale_eng, std::int8_t* v_eng, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int reusable = rows - active_rows;
  const int len = min(tile, reusable - blk_r0);
  const float4 vp = *reinterpret_cast<const float4*>(v_peak_lagged + h * head_dim + 4 * lane);
  const float inv0 = 127.f / fmaxf(vp.x * v_headroom, 1e-6f);
  const float inv1 = 127.f / fmaxf(vp.y * v_headroom, 1e-6f);
  const float inv2 = 127.f / fmaxf(vp.z * v_headroom, 1e-6f);
  const float inv3 = 127.f / fmaxf(vp.w * v_headroom, 1e-6f);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int r_tail = blk_r0 + i;
    const int e = active_rows + r_tail;
    const std::size_t row_h = std::size_t(e) * heads + h;
    const std::size_t src_at = (std::size_t(r_tail) * heads + h) * head_dim + 4 * lane;

    if (lane == 0) q_scale_eng[row_h] = 1e-8f;
    *reinterpret_cast<uint32_t*>(q_eng + row_h * head_dim + spark::permute_dim(4 * lane)) = 0u;
    const int slot = sample_slot[e];
    if (slot >= 0) {
      *reinterpret_cast<uint2*>(q_samples_bf16 + (std::size_t(slot) * heads + h) * head_dim + 4 * lane) = make_uint2(0u, 0u);
    }

    float kx[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(k_in + src_at), kx);
    float a = fmaxf(fmaxf(fabsf(kx[0]), fabsf(kx[1])), fmaxf(fabsf(kx[2]), fabsf(kx[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float scale = fmaxf(a / 127.0f, 1e-8f);
    if (lane == 0) k_scale_eng[row_h] = scale;
    const float inv = 1.f / scale;
    *reinterpret_cast<uint32_t*>(k_eng + row_h * head_dim + 4 * lane) =
        spark::pack_clamped_s8x4(kx[0], kx[1], kx[2], kx[3], inv);

    float v[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(v_in + src_at), v);
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    uint32_t w = static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[0], inv0))) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[1], inv1))) << 8) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[2], inv2))) << 16) |
                 (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[3], inv3))) << 24);
    if constexpr (is_fp8_v) w = s8x4_to_e4m3x4(w);
    *reinterpret_cast<uint32_t*>(v_eng + row_h * head_dim + 4 * lane) = w;
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

// EVEN SPARK Phase 2: gathers q_eng -> b.q + b.q_scale + b.centroid + b.centroid_scale + b.centroid_mean.
__global__ void __launch_bounds__(threads)
    spark_even_gather_q_kernel(const std::int8_t* q_eng, const float* q_scale_eng, const std::int32_t* query_perm,
                               const std::int32_t* order, spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];  // 16,384 B (5 CTAs/SM)
  __shared__ __align__(16) float scratch[head_dim];
  const int qb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, dims.rows - t0);
  const int pd4 = spark::permute_dim(4 * lane);

  for (int t = warp; t < len; t += warps) {
    const int e = spark::map_row(t0 + t, query_perm, order, dims.rows, dims.video_tokens, h);
    const std::size_t src_row = std::size_t(e) * dims.heads + h;
    const std::size_t dst_row = std::size_t(h) * dims.rows + (t0 + t);
    const float sc = q_scale_eng[src_row];
    const uint32_t w = *reinterpret_cast<const uint32_t*>(q_eng + src_row * head_dim + pd4);
    *reinterpret_cast<uint32_t*>(b.q + dst_row * head_dim + pd4) = w;
    if (lane == 0) b.q_scale[dst_row] = sc;
    float qx[4] = {
        float(static_cast<std::int8_t>(w & 0xffu)) * sc,
        float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc,
        float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc,
        float(static_cast<std::int8_t>(w >> 24)) * sc,
    };
    *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = pack_bf16x4(qx);
  }
  __syncthreads();
  float c = 0.f;
  if (tid < head_dim) {
#pragma unroll 4
    for (int t = 0; t < len; ++t) c += __bfloat162float(staged[t * head_dim + tid]);
    c /= float(len);
    scratch[tid] = fabsf(c);
  }
  __syncthreads();
  for (int w = 64; w; w >>= 1) {
    if (tid < w) scratch[tid] = fmaxf(scratch[tid], scratch[tid + w]);
    __syncthreads();
  }
  const float cscale = fmaxf(scratch[0] / 127.0f, 1e-8f);
  __syncthreads();
  char* bytes = reinterpret_cast<char*>(scratch);
  if (tid < head_dim) bytes[spark::permute_dim(tid)] = static_cast<char>(spark::to_int8(c, 1.f / cscale));
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * dims.tiles + qb;
  if (tid < head_dim / 16)
    reinterpret_cast<uint4*>(b.centroid + tile_of_head * head_dim)[tid] = reinterpret_cast<const uint4*>(bytes)[tid];
  if (tid == 0) b.centroid_scale[tile_of_head] = cscale;
  if (tid < head_dim) b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + tid] = c;
}

// EVEN SPARK Phase 3: gathers k_eng + v_eng (from b.attn) through key_perm -> b.k, b.pool_k, b.summary_k/v, b.v_t.
template <bool is_fp8_v>
__global__ void __launch_bounds__(threads)
    spark_even_gather_summarize_kv_kernel(const std::int8_t* k_eng, const float* k_scale_eng, const std::int8_t* v_eng,
                                          const std::int32_t* key_perm, const std::int32_t* order, spark::Dims dims,
                                          spark::Buffers b) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    unsigned char v_in[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ float scores[tile];
  __shared__ int e_row[tile];
  __shared__ float k_mean_s[head_dim];
  __shared__ float anchor_s[head_dim];
  __shared__ float reduce[head_dim];
  __shared__ float smax, sden, slm;

  const int kb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, dims.rows - t0);

  float km_d = 0.f, a_d = 0.f;
  if (tid < head_dim) {
    km_d = b.k_mean[h * head_dim + tid];
    a_d = b.anchor[h * head_dim + tid];
    k_mean_s[tid] = km_d;
    anchor_s[tid] = a_d;
  }
  __syncthreads();

  const std::size_t k_first = (std::size_t(h) * dims.tiles + kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      const int e = spark::map_row(t0 + s, key_perm, order, dims.rows, dims.video_tokens, h);
      if (lane == 0) e_row[s] = e;
      const std::size_t src_row = std::size_t(e) * dims.heads + h;
      const float sc = k_scale_eng[src_row];
      const uint32_t w = *reinterpret_cast<const uint32_t*>(k_eng + src_row * head_dim + 4 * lane);
      float x[4];
      x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
      x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
      x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
      x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
      *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = pack_bf16x4(x);
      float diff[4] = {x[0] - k_mean_s[4 * lane + 0], x[1] - k_mean_s[4 * lane + 1],
                       x[2] - k_mean_s[4 * lane + 2], x[3] - k_mean_s[4 * lane + 3]};
      float a = fmaxf(fmaxf(fabsf(diff[0]), fabsf(diff[1])), fmaxf(fabsf(diff[2]), fabsf(diff[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float ksc = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.k_scale[k_first + p] = make_float2(ksc, 0.f);
      const float inv = 1.f / ksc;
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)) =
          spark::pack_clamped_s8x4(diff[0], diff[1], diff[2], diff[3], inv);
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, spark::neg);
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)) = 0u;
    }
  }
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    float dot = 0.f;
    const __nv_bfloat16* row = smem.bf16 + i * head_dim;
#pragma unroll
    for (int c = lane; c < head_dim; c += 32) dot = fmaf(__bfloat162float(row[c]), anchor_s[c], dot);
#pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[i] = dot * spark::scale_log2;
  }
  __syncthreads();
  if (tid < 32) {
    float m = tid < len ? scores[tid] : spark::neg;
    if (tid + 32 < len) m = fmaxf(m, scores[tid + 32]);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (tid == 0) smax = m;
  }
  __syncthreads();
  if (tid < len) scores[tid] = exp2f(scores[tid] - smax);
  __syncthreads();
  if (tid == 0) {
    float den = 0.f;
#pragma unroll 4
    for (int i = 0; i < len; ++i) den += scores[i];
    sden = den;
  }
  __syncthreads();

  float sk = 0.f, pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  if (tid < head_dim) {
#pragma unroll 4
    for (int i = 0; i < len; ++i) {
      const float kf = __bfloat162float(smem.bf16[i * head_dim + tid]);
      sk = fmaf(scores[i], kf, sk);
      pm_acc += kf;
    }
    sk /= sden;
    sk_bf = __float2bfloat16(sk);
    reduce[tid] = a_d * sk;
    b.pool_mean[(std::size_t(h) * dims.padded + kb) * head_dim + tid] = pm_acc / float(len);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] += reduce[tid + width];
    __syncthreads();
  }
  if (tid == 0) slm = smax + log2f(sden) - reduce[0] * spark::scale_log2;
  __syncthreads();

  float px = 0.f;
  if (tid < head_dim) {
    px = pm_acc / float(len) - km_d;
    reduce[tid] = fabsf(px);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float pscale = fmaxf(reduce[0] / 127.0f, 1e-12f);
  if (tid == 0) b.pool_scale[std::size_t(h) * dims.padded + kb] = pscale;
  if (tid < head_dim)
    b.pool_k[(std::size_t(h) * dims.padded + kb) * head_dim + spark::permute_dim(tid)] = spark::to_int8(px, 1.f / pscale);
  __syncthreads();

  float xk = 0.f;
  if (tid < head_dim) {
    xk = __bfloat162float(sk_bf) - km_d;
    reduce[tid] = fabsf(xk);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float k_scale = fmaxf(reduce[0] / 127.f, 1e-8f);
  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  if (tid < head_dim)
    b.summary_k[(std::size_t(h) * dims.padded + physical) * head_dim + spark::permute_dim(tid)] =
        spark::to_int8(xk, 1.f / k_scale);
  if (tid == 0) b.summary_scale[std::size_t(h) * dims.padded + physical] = make_float2(k_scale, slm);
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    const int e = e_row[i];
    *reinterpret_cast<uint32_t*>(smem.v_in + i * head_dim + 4 * lane) =
        *reinterpret_cast<const uint32_t*>(v_eng + (std::size_t(e) * dims.heads + h) * head_dim + 4 * lane);
  }
  __syncthreads();

  uint32_t vq[tile / 4];
  if (tid < head_dim) {
    float sv_unit = 0.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = g * 4 + j;
        const std::int8_t vb = i < len ? static_cast<std::int8_t>(smem.v_in[i * head_dim + tid]) : std::int8_t(0);
        if (i < len) {
          const float vf_u = is_fp8_v ? e4m3_to_s8_unit(vb) : float(vb);
          sv_unit = fmaf(scores[i], vf_u, sv_unit);
        }
        word |= static_cast<uint32_t>(static_cast<std::uint8_t>(vb)) << (j * 8);
      }
      vq[g] = word;
    }
    sv_unit /= sden;
    std::int8_t sv_q = spark::to_int8(sv_unit, 1.f);
    if constexpr (is_fp8_v) sv_q = s8_to_e4m3(sv_q);
    std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (dims.padded / tile) + (kb / tile)) * head_dim + tid) * tile;
    sv_row[kb % tile] = sv_q;
    if (kb == dims.tiles - 1) {
      const int rem = dims.tiles % tile;
      if (rem != 0) {
        for (int col = rem; col < tile; ++col) sv_row[col] = 0;
      }
    }
  }
  __syncthreads();
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
  }
  __syncthreads();
  std::int8_t* v_dst = b.v_t + (std::size_t(h) * dims.tiles + kb) * (head_dim * tile);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = smem.vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

}  // namespace

// =====================================================================================================================
// HOST API
// =====================================================================================================================

std::size_t dense_workspace_bytes(Path path, int rows, int heads) {
  const std::size_t base = round_up(dense_bytes(path, rows, heads), 256);
  const std::size_t q_bytes = round_up(std::size_t(heads) * rows * head_dim, 256);
  const std::size_t qs_bytes = round_up(std::size_t(heads) * rows * sizeof(float), 256);
  return base + q_bytes + qs_bytes;
}

std::size_t spark_workspace_bytes(int rows, int sparse_rows, int heads) {
  const spark::Dims dims = spark::make_dims(rows, rows, heads, std::max(1, sparse_rows), 0.2f);
  const spark::Buffers b0 = spark::carve(nullptr, dims);
  const std::size_t inv_bytes = 2 * round_up(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
  const std::size_t odd_total = round_up(b0.bytes, 256) + inv_bytes;

  const std::size_t rb_bytes = sparse_rows >= 17 * tile ? round_up(reblock_bytes(sparse_rows, heads), 256) : 0;
  const std::size_t vt_off = reinterpret_cast<std::uintptr_t>(b0.v_t);
  const std::size_t even_q_off = std::max(rb_bytes, vt_off);
  const int sample_cnt = std::max(1, sparse_rows / tile);
  const std::size_t q_eng_b = round_up(std::size_t(rows) * heads * head_dim, 256);
  const std::size_t sc_b = round_up(std::size_t(rows) * heads * sizeof(float), 256);
  const std::size_t qs_bf16_b = round_up(std::size_t(sample_cnt) * heads * head_dim * sizeof(__nv_bfloat16), 256);
  const std::size_t even_total = even_q_off + q_eng_b + 2 * sc_b + qs_bf16_b;
  return std::max(odd_total, even_total);
}

void extract_reuse_kv_chunk(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                            float eps, int chunk_r0, int chunk_len, int active_rows, int rows, int heads,
                            __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int e0 = std::max(chunk_r0, active_rows);
  const int e1 = std::min(chunk_r0 + chunk_len, rows);
  if (e1 <= e0) return;
  const int reusable = rows - active_rows;
  __nv_bfloat16* v_out = reuse_kv + std::size_t(reusable) * heads * head_dim;
  extract_reuse_kv_chunk_kernel<<<dim3(e1 - e0, div_up(heads, warps)), warps * 32, 0, stream>>>(
      qkv_chunk, k_norm, rope, eps, chunk_r0, e0, active_rows, heads, reuse_kv, v_out);
  CUDA_CHECK(cudaGetLastError());
}

DenseCtx dense_begin(Path path, int rows, int queries, int heads, bool has_lagged, void* workspace,
                     const std::int32_t* dense_order, const std::int32_t* dense_inv, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, __nv_bfloat16* attn_buf,
                     float* lagged_k_mean, float* lagged_v_peak, float* v_peak_next, cudaStream_t stream) {
  DenseCtx ctx;
  ctx.path = path;
  ctx.rows = rows;
  ctx.queries = queries;
  ctx.heads = heads;
  ctx.tiles = div_up(rows, tile);
  ctx.fast_lagged = has_lagged && (path == Path::mma_fp8);
  ctx.ops = carve_dense(path, workspace, rows, heads);
  char* tail = static_cast<char*>(workspace) + round_up(dense_bytes(path, rows, heads), 256);
  ctx.ops.q = reinterpret_cast<std::int8_t*>(tail);
  tail += round_up(std::size_t(heads) * rows * head_dim, 256);
  ctx.ops.q_scale = reinterpret_cast<float*>(tail);
  ctx.dense_order = dense_order;
  ctx.dense_inv = dense_inv;
  ctx.q_norm = q_norm;
  ctx.k_norm = k_norm;
  ctx.rope = rope;
  ctx.eps = eps;
  ctx.v_bf16_tmp = attn_buf;
  ctx.lagged_k_mean = lagged_k_mean;
  ctx.lagged_v_peak = lagged_v_peak;
  ctx.v_peak_next = v_peak_next;

  CUDA_CHECK(cudaMemsetAsync(v_peak_next, 0, std::size_t(heads) * head_dim * sizeof(float), stream));
  if (ctx.fast_lagged) {
    init_stats_from_lagged_kernel<<<heads, head_dim, 0, stream>>>(lagged_k_mean, lagged_v_peak, ctx.ops.k_mean,
                                                                  ctx.ops.v_scale, dense_v_max(Path::mma_fp8), v_headroom);
    CUDA_CHECK(cudaGetLastError());
  }
  return ctx;
}

void dense_consume_chunk(const DenseCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
  if (chunk_r0 == 0 && !ctx.fast_lagged) {
    const int n_tiles = div_up(chunk_len, tile);
    chunk0_k_tile_sum_kernel<<<dim3(n_tiles, ctx.heads), warps * 32, 0, stream>>>(
        qkv_chunk, ctx.k_norm, ctx.rope, ctx.eps, chunk_len, ctx.heads, ctx.ops.k_sum, nullptr);
    CUDA_CHECK(cudaGetLastError());
    chunk0_k_reduce_kernel<<<ctx.heads, head_dim, 0, stream>>>(ctx.ops.k_sum, n_tiles, chunk_len, ctx.ops.k_mean,
                                                               nullptr, nullptr, 1.f, 1.f);
    CUDA_CHECK(cudaGetLastError());
  }
  const dim3 grid(div_up(chunk_len, tile), ctx.heads);
  if (ctx.fast_lagged) {
    dense_scatter_chunk_kernel<Path::mma_fp8, true><<<grid, warps * 32, 0, stream>>>(
        qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.rows, ctx.queries, ctx.heads,
        ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next);
  } else {
    switch (ctx.path) {
      case Path::mma_fp8:
        dense_scatter_chunk_kernel<Path::mma_fp8, false><<<grid, warps * 32, 0, stream>>>(
            qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.rows, ctx.queries, ctx.heads,
            ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next);
        break;
      case Path::mma_int8:
        dense_scatter_chunk_kernel<Path::mma_int8, false><<<grid, warps * 32, 0, stream>>>(
            qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.rows, ctx.queries, ctx.heads,
            ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next);
        break;
      case Path::mma_int8_f16:
        dense_scatter_chunk_kernel<Path::mma_int8_f16, false><<<grid, warps * 32, 0, stream>>>(
            qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.rows, ctx.queries, ctx.heads,
            ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next);
        break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.rows - ctx.queries;
  if (reusable <= 0) return;
  const __nv_bfloat16* v_in = reuse_kv + std::size_t(reusable) * ctx.heads * head_dim;
  const dim3 grid(div_up(reusable, tile), ctx.heads);
  if (ctx.fast_lagged) {
    dense_scatter_tail_kernel<Path::mma_fp8, true><<<grid, warps * 32, 0, stream>>>(
        reuse_kv, v_in, ctx.queries, ctx.rows, ctx.heads, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp,
        ctx.v_peak_next);
  } else {
    switch (ctx.path) {
      case Path::mma_fp8:
        dense_scatter_tail_kernel<Path::mma_fp8, false><<<grid, warps * 32, 0, stream>>>(
            reuse_kv, v_in, ctx.queries, ctx.rows, ctx.heads, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp,
            ctx.v_peak_next);
        break;
      case Path::mma_int8:
        dense_scatter_tail_kernel<Path::mma_int8, false><<<grid, warps * 32, 0, stream>>>(
            reuse_kv, v_in, ctx.queries, ctx.rows, ctx.heads, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp,
            ctx.v_peak_next);
        break;
      case Path::mma_int8_f16:
        dense_scatter_tail_kernel<Path::mma_int8_f16, false><<<grid, warps * 32, 0, stream>>>(
            reuse_kv, v_in, ctx.queries, ctx.rows, ctx.heads, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp,
            ctx.v_peak_next);
        break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream) {
  if (ctx.rows < ctx.tiles * tile) {
    switch (ctx.path) {
      case Path::mma_fp8:
        dense_pad_last_tile_kernel<Path::mma_fp8><<<ctx.heads, warps * 32, 0, stream>>>(ctx.rows, ctx.tiles, ctx.ops);
        break;
      case Path::mma_int8:
        dense_pad_last_tile_kernel<Path::mma_int8><<<ctx.heads, warps * 32, 0, stream>>>(ctx.rows, ctx.tiles, ctx.ops);
        break;
      case Path::mma_int8_f16:
        dense_pad_last_tile_kernel<Path::mma_int8_f16><<<ctx.heads, warps * 32, 0, stream>>>(ctx.rows, ctx.tiles, ctx.ops);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
  }
  dense_save_stats_kernel<<<ctx.heads, head_dim, 0, stream>>>(
      ctx.ops.k_mean, ctx.v_peak_next, ctx.ops.v_scale, ctx.lagged_k_mean, ctx.lagged_v_peak,
      !ctx.fast_lagged && ctx.path == Path::mma_fp8, dense_v_max(ctx.path));
  CUDA_CHECK(cudaGetLastError());

  if (ctx.fast_lagged) {
    dense_transpose_v_inplace_kernel<<<dim3(ctx.heads, ctx.tiles), warps * 32, 0, stream>>>(
        static_cast<unsigned char*>(ctx.ops.v), ctx.rows, ctx.tiles);
    CUDA_CHECK(cudaGetLastError());
  } else {
    const dim3 grid(ctx.heads, ctx.tiles);
    switch (ctx.path) {
      case Path::mma_fp8:
        dense_quantize_v_from_bf16_kernel<Path::mma_fp8><<<grid, warps * 32, 0, stream>>>(
            ctx.v_bf16_tmp, ctx.dense_order, ctx.rows, ctx.heads, ctx.tiles, ctx.ops);
        break;
      case Path::mma_int8:
        dense_quantize_v_from_bf16_kernel<Path::mma_int8><<<grid, warps * 32, 0, stream>>>(
            ctx.v_bf16_tmp, ctx.dense_order, ctx.rows, ctx.heads, ctx.tiles, ctx.ops);
        break;
      case Path::mma_int8_f16:
        dense_quantize_v_from_bf16_kernel<Path::mma_int8_f16><<<grid, warps * 32, 0, stream>>>(
            ctx.v_bf16_tmp, ctx.dense_order, ctx.rows, ctx.heads, ctx.tiles, ctx.ops);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
  }

  Source src{};
  src.queries = ctx.queries;
  run_dense(ctx.path, src, ctx.dense_order, ctx.rows, ctx.heads, ctx.ops, shape, out, stream);
}

// ---- Chunked Spark Host API ----

SparkCtx spark_begin(Path path, int rows, int queries, int heads, int video_tokens, float topk, bool odd_cached,
                     bool has_lagged, void* workspace, __nv_bfloat16* attn_buf, const std::int32_t* order,
                     const std::int32_t* q_samples, const std::int32_t* sample_slot, int sample_count,
                     std::int32_t* query_perm, std::int32_t* key_perm, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, float* lagged_k_mean,
                     float* lagged_v_peak, float* v_peak_next, cudaStream_t stream) {
  SparkCtx ctx;
  ctx.path = path;
  ctx.is_fp8_v = (path == Path::mma_fp8) && ptx::device_has_fp8();
  ctx.odd_cached = odd_cached;
  ctx.has_lagged = has_lagged;
  ctx.dims = spark::make_dims(rows, queries, heads, video_tokens, topk);
  ctx.b = spark::carve(workspace, ctx.dims);
  ctx.workspace = workspace;
  ctx.order = order;
  ctx.q_samples = q_samples;
  ctx.sample_slot = sample_slot;
  ctx.sample_count = sample_count;
  ctx.query_perm = query_perm;
  ctx.key_perm = key_perm;
  ctx.q_norm = q_norm;
  ctx.k_norm = k_norm;
  ctx.rope = rope;
  ctx.eps = eps;
  ctx.lagged_k_mean = lagged_k_mean;
  ctx.lagged_v_peak = lagged_v_peak;
  ctx.v_peak_next = v_peak_next;

  CUDA_CHECK(cudaMemsetAsync(v_peak_next, 0, std::size_t(heads) * head_dim * sizeof(float), stream));

  if (odd_cached) {
    char* tail = static_cast<char*>(workspace) + round_up(ctx.b.bytes, 256);
    const std::size_t inv_b = round_up(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
    ctx.inv_q = reinterpret_cast<std::int32_t*>(tail);
    ctx.inv_k = (query_perm != key_perm) ? reinterpret_cast<std::int32_t*>(tail + inv_b) : nullptr;
    build_spark_inv_perm_kernel<<<dim3(div_up(rows, 256), heads), 256, 0, stream>>>(
        query_perm, key_perm, order, rows, video_tokens, ctx.inv_q, ctx.inv_k);
    CUDA_CHECK(cudaGetLastError());
    if (has_lagged) {
      init_stats_from_lagged_kernel<<<heads, head_dim, 0, stream>>>(lagged_k_mean, lagged_v_peak, ctx.b.k_mean,
                                                                    ctx.b.v_scale, 127.0f, v_headroom);
      CUDA_CHECK(cudaGetLastError());
    }
  } else {
    const std::size_t rb_bytes = round_up(reblock_bytes(video_tokens, heads), 256);
    const std::size_t vt_off = reinterpret_cast<std::uintptr_t>(ctx.b.v_t) - reinterpret_cast<std::uintptr_t>(workspace);
    char* p = static_cast<char*>(workspace) + std::max(rb_bytes, vt_off);
    ctx.q_eng = reinterpret_cast<std::int8_t*>(p);
    p += round_up(std::size_t(rows) * heads * head_dim, 256);
    ctx.q_scale_eng = reinterpret_cast<float*>(p);
    p += round_up(std::size_t(rows) * heads * sizeof(float), 256);
    ctx.k_scale_eng = reinterpret_cast<float*>(p);
    p += round_up(std::size_t(rows) * heads * sizeof(float), 256);
    ctx.q_samples_bf16 = reinterpret_cast<__nv_bfloat16*>(p);
    ctx.k_eng = reinterpret_cast<std::int8_t*>(attn_buf);
    ctx.v_eng = ctx.k_eng + std::size_t(rows) * heads * head_dim;
  }
  return ctx;
}

void spark_consume_chunk(const SparkCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
  if (chunk_r0 == 0 && !ctx.has_lagged) {
    const int n_tiles = div_up(chunk_len, tile);
    CUDA_CHECK(cudaMemsetAsync(ctx.lagged_v_peak, 0, std::size_t(ctx.dims.heads) * head_dim * sizeof(float), stream));
    chunk0_k_tile_sum_kernel<<<dim3(n_tiles, ctx.dims.heads), warps * 32, 0, stream>>>(
        qkv_chunk, ctx.k_norm, ctx.rope, ctx.eps, chunk_len, ctx.dims.heads, ctx.b.pool_mean, ctx.lagged_v_peak);
    CUDA_CHECK(cudaGetLastError());
    chunk0_k_reduce_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.b.pool_mean, n_tiles, chunk_len, ctx.lagged_k_mean,
        ctx.odd_cached ? ctx.b.v_scale : nullptr, ctx.lagged_v_peak, 127.0f, 2.0f);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.odd_cached) {
      CUDA_CHECK(cudaMemcpyAsync(ctx.b.k_mean, ctx.lagged_k_mean, std::size_t(ctx.dims.heads) * head_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }
  const dim3 grid(div_up(chunk_len, tile), ctx.dims.heads);
  if (ctx.odd_cached) {
    if (ctx.is_fp8_v) {
      spark_odd_scatter_chunk_kernel<true><<<grid, warps * 32, 0, stream>>>(
          qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.dims, ctx.inv_q, ctx.inv_k,
          ctx.b, ctx.v_peak_next);
    } else {
      spark_odd_scatter_chunk_kernel<false><<<grid, warps * 32, 0, stream>>>(
          qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.dims, ctx.inv_q, ctx.inv_k,
          ctx.b, ctx.v_peak_next);
    }
  } else {
    if (ctx.is_fp8_v) {
      spark_even_pack_chunk_kernel<true><<<grid, warps * 32, 0, stream>>>(
          qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.dims.queries, ctx.dims.heads,
          ctx.sample_slot, ctx.lagged_v_peak, ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16, ctx.k_eng,
          ctx.k_scale_eng, ctx.v_eng, ctx.v_peak_next);
    } else {
      spark_even_pack_chunk_kernel<false><<<grid, warps * 32, 0, stream>>>(
          qkv_chunk, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.dims.queries, ctx.dims.heads,
          ctx.sample_slot, ctx.lagged_v_peak, ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16, ctx.k_eng,
          ctx.k_scale_eng, ctx.v_eng, ctx.v_peak_next);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.dims.rows - ctx.dims.queries;
  if (reusable <= 0) return;
  const __nv_bfloat16* v_in = reuse_kv + std::size_t(reusable) * ctx.dims.heads * head_dim;
  const dim3 grid(div_up(reusable, tile), ctx.dims.heads);
  if (ctx.odd_cached) {
    if (ctx.is_fp8_v) {
      spark_odd_scatter_tail_kernel<true><<<grid, warps * 32, 0, stream>>>(
          reuse_kv, v_in, ctx.dims.queries, ctx.dims, ctx.inv_q, ctx.inv_k, ctx.b, ctx.v_peak_next);
    } else {
      spark_odd_scatter_tail_kernel<false><<<grid, warps * 32, 0, stream>>>(
          reuse_kv, v_in, ctx.dims.queries, ctx.dims, ctx.inv_q, ctx.inv_k, ctx.b, ctx.v_peak_next);
    }
  } else {
    if (ctx.is_fp8_v) {
      spark_even_pack_tail_kernel<true><<<grid, warps * 32, 0, stream>>>(
          reuse_kv, v_in, ctx.dims.queries, ctx.dims.rows, ctx.dims.heads, ctx.sample_slot, ctx.lagged_v_peak,
          ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.v_peak_next);
    } else {
      spark_even_pack_tail_kernel<false><<<grid, warps * 32, 0, stream>>>(
          reuse_kv, v_in, ctx.dims.queries, ctx.dims.rows, ctx.dims.heads, ctx.sample_slot, ctx.lagged_v_peak,
          ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.v_peak_next);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream) {
  const Domain domain{.rows = ctx.order, .samples = ctx.q_samples, .video_tokens = ctx.dims.video_tokens,
                      .heads = ctx.dims.heads};
  reblock_chunked(ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, domain, ctx.workspace, ctx.key_perm, stream);
}

void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream) {
  if (ctx.odd_cached) {
    spark_centroid_from_q_kernel<<<dim3(ctx.dims.tiles, ctx.dims.heads), head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.is_fp8_v) {
      spark_summarize_transpose_quantized_kernel<true><<<dim3(ctx.dims.tiles, ctx.dims.heads), threads, 0, stream>>>(
          ctx.dims, ctx.b);
    } else {
      spark_summarize_transpose_quantized_kernel<false><<<dim3(ctx.dims.tiles, ctx.dims.heads), threads, 0, stream>>>(
          ctx.dims, ctx.b);
    }
    CUDA_CHECK(cudaGetLastError());
  } else {
    init_stats_from_lagged_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.lagged_k_mean, ctx.lagged_v_peak, ctx.b.k_mean, ctx.b.v_scale, 127.0f, v_headroom);
    CUDA_CHECK(cudaGetLastError());
    spark_even_gather_q_kernel<<<dim3(ctx.dims.tiles, ctx.dims.heads), threads, 0, stream>>>(
        ctx.q_eng, ctx.q_scale_eng, ctx.query_perm, ctx.order, ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.is_fp8_v) {
      spark_even_gather_summarize_kv_kernel<true><<<dim3(ctx.dims.tiles, ctx.dims.heads), threads, 0, stream>>>(
          ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.key_perm, ctx.order, ctx.dims, ctx.b);
    } else {
      spark_even_gather_summarize_kv_kernel<false><<<dim3(ctx.dims.tiles, ctx.dims.heads), threads, 0, stream>>>(
          ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.key_perm, ctx.order, ctx.dims, ctx.b);
    }
    CUDA_CHECK(cudaGetLastError());
  }

  spark_update_lagged_stats_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
      ctx.b.pool_mean, ctx.dims.tiles, ctx.dims.padded, ctx.v_peak_next, ctx.lagged_k_mean, ctx.lagged_v_peak);
  CUDA_CHECK(cudaGetLastError());

  spark::route(ctx.dims, ctx.b, stream);
  spark::run_exact(ctx.dims, ctx.query_perm, ctx.order, ctx.b, out, ctx.path, stream, /*v_already_fp8=*/ctx.is_fp8_v);
}

}  // namespace h3::attn::chunked
