// AdaLN projection, RMSNorm + modulation and gated residual kernels.
#include "kernels/norm/norm.h"

#include "core/check.h"
#include "core/math.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace h3::norm {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int vector_width = 8;  // BF16 values per 16-byte load
constexpr int max_vectors = 24;  // per lane, in modulate: rows up to 24 * 32 * 8 = 6144 wide

struct Floats8 {
  float v[vector_width];
};

__device__ Floats8 unpack(uint4 raw) {
  Floats8 out;
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    out.v[2 * i] = pair.x, out.v[2 * i + 1] = pair.y;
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

// One thread per output column: the column's 8 weights are one 16-byte load, and every row of the curve (a few
// rows, read as broadcasts) reuses them. The products and the sum run in FP64 and round once to FP32, which lands closer to
// the reference's FP32 matmul than a plain FP32 FMA chain does, and the extra FP64 work is hidden by the memory traffic. The
// order is fixed (bias, then k ascending), so a rerun is bit-identical.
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

// A warp takes a row at a time and keeps it in registers (up to 24 16-byte vectors per lane, so rows up to 6144
// wide): one read of x from memory, then the sum of squares, then the output. The ranges are on the device, so no host
// code knows how many rows each holds: the grid is the warps the card keeps resident, and each walks every range with a
// stride of the whole grid. Everything runs in FP32 and the result is rounded once to BF16, where the reference rounds
// after the norm, after the weight, after the scale and after the shift.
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

// The same walk as modulate, one thread per 8-value vector: a pure stream, x read once and written once. The gate
// stays FP32 (the reference rounds it to BF16 first) and the product-sum is rounded once.
__global__ void __launch_bounds__(block_threads)
gate_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float* gate, int stride, const Range* ranges,
            int count, int width) {
  const std::size_t vectors = width / vector_width;
  const std::size_t thread = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x, threads = std::size_t(gridDim.x) * blockDim.x;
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

// The grid is the blocks that fit on the card at once, so every warp gets rows from the first range to the last
// and there is no second wave of blocks to leave the card half empty at the end. Each launcher asks once per process
// (per device), so no launch pays for the occupancy query and multi-GPU switches stay accurate.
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

}  // namespace

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream) {
  require_vectors(curve, "curve", vector_width);
  require_vectors(w, "w", vector_width);
  project_kernel<<<blocks_for(outputs, block_threads), block_threads, 0, stream>>>(curve, n, reinterpret_cast<const uint4*>(w), bias,
                                                                                    outputs, out);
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
  if (width > max_vectors * warp_size * vector_width) throw std::invalid_argument("norm: modulate holds rows up to 6144 wide");
  const int grid = resident_blocks_cached(modulate_kernel);
  modulate_kernel<<<grid, block_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(weight), eps,
                                                      shift, scale, stride, ranges, count, width, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
          int width, cudaStream_t stream) {
  require_vectors(x, "x", width);
  require_vectors(y, "y", width);
  require_vectors(gate, "gate", width);
  const int grid = resident_blocks_cached(gate_kernel);
  gate_kernel<<<grid, block_threads, 0, stream>>>(reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(y), gate, stride, ranges,
                                                  count, width);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::norm
