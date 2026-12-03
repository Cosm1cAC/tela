#include "kernels/norm/norm.h"

#include "core/check.h"
#include "core/math.h"

#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::norm {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int vector_width = 8;
constexpr int max_vectors = 24;

struct Floats8 {
  float v[vector_width];
};

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }

template <class T>
__device__ __forceinline__ T from_f32(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
  else return __float2half_rn(v);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
  if (lane == 0) shared[wid] = val;
  __syncthreads();
  if (wid == 0) {
    float total = (lane < (block_threads / warp_size)) ? shared[lane] : 0.f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
    if (lane == 0) shared[0] = total;
  }
  __syncthreads();
  return shared[0];
}

__device__ __forceinline__ int find_mod(const Range* ranges, int count, int row) {
  for (int r = 0; r < count; ++r)
    if (row >= ranges[r].begin && row < ranges[r].end) return ranges[r].mod;
  return 0;
}

__device__ Floats8 unpack(uint4 raw) {
  Floats8 out;
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    out.v[2 * i] = pair.x;
    out.v[2 * i + 1] = pair.y;
  }
  return out;
}

__device__ uint4 pack(const Floats8& in) {
  uint4 raw;
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(in.v[2 * i], in.v[2 * i + 1]);
  return raw;
}

__device__ Floats8 load_floats(const float* p) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}

__global__ void project_kernel(const float* __restrict__ curve, int n, const uint4* __restrict__ w,
                               const float* __restrict__ bias, int outputs, float* __restrict__ out) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= outputs) return;
  const Floats8 weights = unpack(w[column]);
  const double b = bias[column];
  for (int row = 0; row < n; ++row) {
    const Floats8 c = load_floats(curve + std::size_t(row) * vector_width);
    double sum = b;
    for (int k = 0; k < vector_width; ++k) sum = fma(double(c.v[k]), double(weights.v[k]), sum);
    out[std::size_t(row) * outputs + column] = __double2float_rn(sum);
  }
}

__global__ void __launch_bounds__(block_threads)
modulate_kernel(const uint4* __restrict__ x, const uint4* __restrict__ weight, float eps, const float* shift,
                const float* scale, int stride, const Range* ranges, int count, int width, uint4* __restrict__ out) {
  const int vectors = width / vector_width, lane = threadIdx.x % warp_size;
  const int warp = blockIdx.x * (block_threads / warp_size) + threadIdx.x / warp_size;
  const int warps = gridDim.x * (block_threads / warp_size);
  for (int r = 0; r < count; ++r) {
    const Range range = ranges[r];
    const float* row_shift = shift + std::size_t(range.mod) * stride;
    const float* row_scale = scale + std::size_t(range.mod) * stride;
    for (int row = range.begin + warp; row < range.end; row += warps) {
      const uint4* in = x + std::size_t(row) * vectors;
      uint4 held[max_vectors];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < max_vectors; ++i) {
        if (lane + i * warp_size >= vectors) continue;
        held[i] = in[lane + i * warp_size];
        const Floats8 a = unpack(held[i]);
        for (int k = 0; k < vector_width; ++k) sum = fmaf(a.v[k], a.v[k], sum);
      }
      for (int offset = warp_size / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
      const float inverse = rsqrtf(sum / float(width) + eps);
#pragma unroll
      for (int i = 0; i < max_vectors; ++i) {
        const int v = lane + i * warp_size;
        if (v >= vectors) continue;
        const Floats8 a = unpack(held[i]), g = unpack(weight[v]);
        const Floats8 sh = load_floats(row_shift + v * vector_width), sc = load_floats(row_scale + v * vector_width);
        Floats8 result;
        for (int k = 0; k < vector_width; ++k) result.v[k] = fmaf(a.v[k] * inverse * g.v[k], 1.f + sc.v[k], sh.v[k]);
        out[std::size_t(row) * vectors + v] = pack(result);
      }
    }
  }
}

__global__ void __launch_bounds__(block_threads)
gate_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float* gate, int stride, const Range* ranges,
            int count, int width) {
  const std::size_t vectors = width / vector_width;
  const std::size_t thread = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t threads = std::size_t(gridDim.x) * blockDim.x;
  for (int r = 0; r < count; ++r) {
    const Range range = ranges[r];
    const float* row_gate = gate + std::size_t(range.mod) * stride;
    for (std::size_t i = std::size_t(range.begin) * vectors + thread; i < std::size_t(range.end) * vectors; i += threads) {
      const Floats8 a = unpack(x[i]), b = unpack(y[i]), g = load_floats(row_gate + (i % vectors) * vector_width);
      Floats8 result;
      for (int k = 0; k < vector_width; ++k) result.v[k] = fmaf(b.v[k], g.v[k], a.v[k]);
      x[i] = pack(result);
    }
  }
}

template <class ActT, class WeightT, bool CenterMean>
__global__ void __launch_bounds__(block_threads)
row_norm_kernel(const ActT* x, const WeightT* __restrict__ weight, const WeightT* __restrict__ bias,
                int rows, int cols, float eps, ActT* out) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const ActT* xr = x + std::size_t(row) * cols;
  ActT* yr = out + std::size_t(row) * cols;
  __shared__ float shared[block_threads / warp_size];

  float mean = 0.f;
  if constexpr (CenterMean) {
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += block_threads) sum += to_f32(xr[c]);
    mean = block_reduce_sum(sum, shared) / float(cols);
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float d = to_f32(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(block_reduce_sum(ss, shared) / float(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float w = weight ? to_f32(weight[c]) : 1.f;
    if constexpr (CenterMean) {
      const float b = bias ? to_f32(bias[c]) : 0.f;
      yr[c] = from_f32<ActT>(fmaf((to_f32(xr[c]) - mean) * inv, w, b));
    } else {
      yr[c] = from_f32<ActT>(to_f32(xr[c]) * inv * w);
    }
  }
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_vec2_kernel(__nv_bfloat162* __restrict__ dst, const __nv_bfloat162* __restrict__ src,
                             std::size_t pairs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= pairs) return;
  const float2 a = __bfloat1622float2(dst[i]);
  const float2 b = __bfloat1622float2(src[i]);
  dst[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

template <bool CenterMean>
__global__ void __launch_bounds__(block_threads)
ada_norm_kernel(__nv_bfloat16* h, const __nv_bfloat16* __restrict__ res_y, const float* __restrict__ res_gate,
                const __nv_bfloat16* __restrict__ weight, float eps, const float* __restrict__ shift,
                const float* __restrict__ scale, int stride, const Range* __restrict__ ranges, int count,
                int row_begin, int row_count, int cols, __nv_bfloat16* out) {
  const int local = int(blockIdx.x);
  if (local >= row_count) return;
  const int row = row_begin + local;
  const std::size_t mod_off = (ranges && count > 0) ? (std::size_t(find_mod(ranges, count, row)) * stride) : 0;
  __nv_bfloat16* hr = h + std::size_t(row) * cols;
  __nv_bfloat16* yr = out + std::size_t(local) * cols;
  __shared__ float shared[block_threads / warp_size];

  if (res_y) {
    const __nv_bfloat16* ry = res_y + std::size_t(row) * cols;
    const float* rg = res_gate ? (res_gate + mod_off) : nullptr;
    for (int c = threadIdx.x; c < cols; c += block_threads) {
      const float g = rg ? rg[c] : 1.f;
      hr[c] = __float2bfloat16_rn(fmaf(__bfloat162float(ry[c]), g, __bfloat162float(hr[c])));
    }
    __syncthreads();
  }

  float mean = 0.f;
  if constexpr (CenterMean) {
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += block_threads) sum += __bfloat162float(hr[c]);
    mean = block_reduce_sum(sum, shared) / float(cols);
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float d = __bfloat162float(hr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(block_reduce_sum(ss, shared) / float(cols) + eps);
  const float* row_shift = shift ? (shift + mod_off) : nullptr;
  const float* row_scale = scale ? (scale + mod_off) : nullptr;

  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float w = weight ? __bfloat162float(weight[c]) : 1.f;
    const float sh = row_shift ? row_shift[c] : 0.f;
    const float sc = row_scale ? row_scale[c] : 0.f;
    const float normed = (__bfloat162float(hr[c]) - mean) * inv * w;
    yr[c] = __float2bfloat16_rn(fmaf(normed, 1.f + sc, sh));
  }
}

__global__ void __launch_bounds__(block_threads)
gate_broadcast_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                      const float* __restrict__ scale, int stride, const Range* __restrict__ ranges, int count,
                      int row_begin, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) return;
  const int local = int(i / std::size_t(cols));
  const int c = int(i % std::size_t(cols));
  const std::size_t mod_off = (ranges && count > 0) ? (std::size_t(find_mod(ranges, count, row_begin + local)) * stride) : 0;
  const float g = scale ? scale[mod_off + c] : 1.f;
  h[i] = __float2bfloat16_rn(fmaf(__bfloat162float(y[i]), g, __bfloat162float(h[i])));
}

enum class ActKind : int { gelu_tanh, gelu_exact, silu };

template <ActKind Kind>
__device__ __forceinline__ float apply_act(float x) {
  if constexpr (Kind == ActKind::gelu_tanh) {
    constexpr float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
  } else if constexpr (Kind == ActKind::gelu_exact) {
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
  } else {
    return x / (1.0f + expf(-x));
  }
}

template <class T, ActKind Kind>
__global__ void __launch_bounds__(block_threads)
act_inplace_kernel(T* __restrict__ x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) x[i] = from_f32<T>(apply_act<Kind>(to_f32(x[i])));
}

template <class Kernel>
int resident_blocks_cached(Kernel kernel) {
  static std::atomic<int> cached[16]{};
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  if (device >= 0 && device < 16) {
    const int n = cached[device].load(std::memory_order_relaxed);
    if (n > 0) return n;
  }
  int sms = 0, per_sm = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, reinterpret_cast<const void*>(kernel), block_threads, 0));
  const int blocks = sms * (per_sm > 0 ? per_sm : 1);
  if (device >= 0 && device < 16) cached[device].store(blocks, std::memory_order_relaxed);
  return blocks;
}

void require_vectors(const void* pointer, const char* name, int width) {
  if (width % vector_width != 0 || reinterpret_cast<std::uintptr_t>(pointer) % 16 != 0)
    throw std::invalid_argument(std::string("norm: ") + name + " needs a width of a multiple of 8 and a 16-byte aligned pointer");
}

template <bool CenterMean, class ActT, class WeightT>
void launch_row_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,
                     float eps, ActT* out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  row_norm_kernel<ActT, WeightT, CenterMean><<<rows, block_threads, 0, stream>>>(
      x, weight, bias, rows, cols, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

template <class T, ActKind Kind>
void launch_act(T* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  act_inplace_kernel<T, Kind><<<blocks_for(count, block_threads), block_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

}

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream) {
  require_vectors(curve, "curve", vector_width);
  require_vectors(w, "w", vector_width);
  project_kernel<<<blocks_for(outputs, block_threads), block_threads, 0, stream>>>(
      curve, n, reinterpret_cast<const uint4*>(w), bias, outputs, out);
  CUDA_CHECK(cudaGetLastError());
}

void modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
              const float* scale, int stride, const Range* ranges, int count, int width, __nv_bfloat16* out,
              cudaStream_t stream) {
  require_vectors(x, "x", width);
  require_vectors(weight, "weight", width);
  require_vectors(out, "out", width);
  require_vectors(shift, "shift", width);
  require_vectors(scale, "scale", width);
  if (width > max_vectors * warp_size * vector_width)
    throw std::invalid_argument("norm: modulate holds rows up to 6144 wide");
  modulate_kernel<<<resident_blocks_cached(modulate_kernel), block_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(weight), eps, shift, scale,
      stride, ranges, count, width, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
          int width, cudaStream_t stream) {
  require_vectors(x, "x", width);
  require_vectors(y, "y", width);
  require_vectors(gate, "gate", width);
  gate_kernel<<<resident_blocks_cached(gate_kernel), block_threads, 0, stream>>>(
      reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(y), gate, stride, ranges, count, width);
  CUDA_CHECK(cudaGetLastError());
}

#define H3_DEFINE_RMS_NORM(ActT, WeightT)                                                           \
  void rms_norm(const ActT* x, const WeightT* weight, int rows, int cols, float eps, ActT* out,     \
                cudaStream_t stream) {                                                              \
    launch_row_norm<false>(x, weight, static_cast<const WeightT*>(nullptr), rows, cols, eps, out,   \
                           stream);                                                                 \
  }
H3_DEFINE_RMS_NORM(__nv_bfloat16, __nv_bfloat16)
H3_DEFINE_RMS_NORM(__half, __half)
H3_DEFINE_RMS_NORM(__nv_bfloat16, float)
H3_DEFINE_RMS_NORM(__half, float)
#undef H3_DEFINE_RMS_NORM

#define H3_DEFINE_LAYER_NORM(ActT, WeightT)                                                         \
  void layer_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,    \
                  float eps, ActT* out, cudaStream_t stream) {                                      \
    launch_row_norm<true>(x, weight, bias, rows, cols, eps, out, stream);                           \
  }
H3_DEFINE_LAYER_NORM(__nv_bfloat16, __nv_bfloat16)
H3_DEFINE_LAYER_NORM(__nv_bfloat16, __half)
H3_DEFINE_LAYER_NORM(__nv_bfloat16, float)
H3_DEFINE_LAYER_NORM(__half, __nv_bfloat16)
H3_DEFINE_LAYER_NORM(__half, __half)
H3_DEFINE_LAYER_NORM(__half, float)
H3_DEFINE_LAYER_NORM(float, __nv_bfloat16)
H3_DEFINE_LAYER_NORM(float, __half)
H3_DEFINE_LAYER_NORM(float, float)
#undef H3_DEFINE_LAYER_NORM

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const bool aligned4 = (reinterpret_cast<std::uintptr_t>(dst) % 4 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(src) % 4 == 0) && ((count & 1u) == 0);
  if (aligned4) {
    const std::size_t pairs = count >> 1;
    add_inplace_bf16_vec2_kernel<<<blocks_for(pairs, block_threads), block_threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(dst), reinterpret_cast<const __nv_bfloat162*>(src), pairs);
  } else {
    add_inplace_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(dst, src, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void ada_norm_slice(__nv_bfloat16* h, const __nv_bfloat16* res_y, const float* res_gate, const __nv_bfloat16* weight,
                    float eps, const float* shift, const float* scale, int stride, const Range* ranges, int count,
                    int row_begin, int row_count, int cols, bool center_mean, __nv_bfloat16* out, cudaStream_t stream) {
  if (row_count <= 0 || cols <= 0) return;
  if (center_mean) {
    ada_norm_kernel<true><<<row_count, block_threads, 0, stream>>>(
        h, res_y, res_gate, weight, eps, shift, scale, stride, ranges, count, row_begin, row_count, cols, out);
  } else {
    ada_norm_kernel<false><<<row_count, block_threads, 0, stream>>>(
        h, res_y, res_gate, weight, eps, shift, scale, stride, ranges, count, row_begin, row_count, cols, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rms_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                       const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  ada_norm_slice(const_cast<__nv_bfloat16*>(x), nullptr, nullptr, weight, eps, shift, scale, 0, nullptr, 0, 0, rows,
                 cols, false, out, stream);
}

void layer_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                         const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  ada_norm_slice(const_cast<__nv_bfloat16*>(x), nullptr, nullptr, weight, eps, shift, scale, 0, nullptr, 0, 0, rows,
                 cols, true, out, stream);
}

void gate_broadcast(__nv_bfloat16* h, const __nv_bfloat16* y, const float* scale, int rows, int cols,
                    cudaStream_t stream, int stride, const Range* ranges, int count, int row_begin) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t total = std::size_t(rows) * cols;
  gate_broadcast_kernel<<<blocks_for(total, block_threads), block_threads, 0, stream>>>(
      h, y, scale, stride, ranges, count, row_begin, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

#define H3_DEFINE_ACT(Name)                                                      \
  void Name(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {          \
    launch_act<__nv_bfloat16, ActKind::Name>(x, count, stream);                  \
  }                                                                              \
  void Name(float* x, std::size_t count, cudaStream_t stream) {                  \
    launch_act<float, ActKind::Name>(x, count, stream);                          \
  }
H3_DEFINE_ACT(gelu_tanh)
H3_DEFINE_ACT(gelu_exact)
H3_DEFINE_ACT(silu)
#undef H3_DEFINE_ACT

}
