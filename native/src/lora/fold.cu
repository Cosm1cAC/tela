// Fold LoRAs into a weight at load, in flag order, with ComfyUI's patch roundings.
#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <stdexcept>
#include <string>

namespace h3::lora {

namespace {

constexpr int lanes = 16;                     // threads per side of a block
constexpr int per_lane = 4;                   // each thread owns a 4 x 4 grid of the tile, spaced `lanes` apart
constexpr int tile = lanes * per_lane;        // a block's output tile: tile x tile weights
constexpr int chunk = 32;                     // rank values staged in shared memory at a time
constexpr int threads = lanes * lanes;

__device__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// [Agent] One LoRA on the weight, as ComfyUI's lowvram patch does it in BF16, for INT8 and BF16 weights alike (the BF16
// refiner weights too: their goldens are bit-equal this way and not when the patch runs in FP32). The weight is rounded to
// BF16 (it already is after an earlier patch), the product B.A is summed in FP32 and rounded to BF16 (what torch.mm returns),
// scaled and rounded again, and added to the weight with a last rounding. The product is a small tiled matrix multiply
// that stays in registers, so no weight-sized BF16 scratch is needed. `w` holds FP32 values that are BF16 after a patch.
__global__ void __launch_bounds__(threads)
    patch(float* w, const __nv_bfloat16* a, const __nv_bfloat16* b, int rows, int cols, int rank, float scale) {
  __shared__ float shared_a[chunk][tile];      // A [k, c] for this tile's columns
  __shared__ float shared_b[chunk][tile + 1];  // B [r, k] for this tile's rows, stored [k][r]; the pad spreads the stores over the banks
  const int row0 = blockIdx.y * tile, col0 = blockIdx.x * tile, thread = threadIdx.y * lanes + threadIdx.x;
  float sum[per_lane][per_lane] = {};
  for (int k0 = 0; k0 < rank; k0 += chunk) {
    for (int i = thread; i < chunk * tile; i += threads) {
      const int k = i / tile, c = i % tile;
      shared_a[k][c] = k0 + k < rank && col0 + c < cols ? __bfloat162float(a[std::size_t(k0 + k) * cols + col0 + c]) : 0.f;
    }
    for (int i = thread; i < tile * chunk; i += threads) {
      const int r = i / chunk, k = i % chunk;
      shared_b[k][r] = k0 + k < rank && row0 + r < rows ? __bfloat162float(b[std::size_t(row0 + r) * rank + k0 + k]) : 0.f;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < chunk; ++k) {
      float x[per_lane], y[per_lane];
#pragma unroll
      for (int i = 0; i < per_lane; ++i) x[i] = shared_b[k][threadIdx.y + i * lanes], y[i] = shared_a[k][threadIdx.x + i * lanes];
#pragma unroll
      for (int i = 0; i < per_lane; ++i)
#pragma unroll
        for (int j = 0; j < per_lane; ++j) sum[i][j] = fmaf(x[i], y[j], sum[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < per_lane; ++i) {
    const int r = row0 + threadIdx.y + i * lanes;
#pragma unroll
    for (int j = 0; j < per_lane; ++j) {
      const int c = col0 + threadIdx.x + j * lanes;
      if (r >= rows || c >= cols) continue;
      float& value = w[std::size_t(r) * cols + c];
      value = round_bf16(round_bf16(value) + round_bf16(scale * round_bf16(sum[i][j])));
    }
  }
}

}  // namespace

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream) {
  for (const Factors& f : factors) {
    if (f.rank < 1 || !f.a || !f.b) throw std::runtime_error("lora fold: factors with rank " + std::to_string(f.rank) + " or no data");
    patch<<<dim3(div_up(cols, tile), div_up(rows, tile)), dim3(lanes, lanes), 0, stream>>>(w, f.a, f.b, rows, cols, f.rank, f.scale);
    CUDA_CHECK(cudaGetLastError());
  }
}

std::uint32_t seed_of(std::string_view key) {
  // [Agent] CRC-32 as comfy.utils.string_to_seed writes it out bit by bit: reflected polynomial 0xEDB88320, start and end
  // with all ones. The table-free loop is plenty for a few hundred short keys.
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const char byte : key) {
    crc ^= static_cast<unsigned char>(byte);
    for (int bit = 0; bit < 8; ++bit) crc = crc & 1 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
  }
  return crc ^ 0xFFFFFFFFu;
}

}  // namespace h3::lora
