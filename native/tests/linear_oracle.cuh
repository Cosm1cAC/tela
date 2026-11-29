// What the linear tests share: device buffers, and the FP64 oracle of y = x·Wᵀ (+ bias) on BF16 operands with the error of
// up to two outputs against it.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "core/check.h"

namespace oracle {

template <class T>
struct Device {
  T* pointer = nullptr;
  explicit Device(std::size_t count) { CUDA_CHECK(cudaMalloc(&pointer, count * sizeof(T))); }
  ~Device() { cudaFree(pointer); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

constexpr int groups = 8;    // the outputs' columns are split into this many groups, to measure how much an error moves between them
constexpr int row_step = 4;  // the oracle checks every 4th row of x: an FP64 dot product per output is the slow part

struct Error {
  double rel = 0;     // relative L2 over every checked output
  double spread = 0;  // standard deviation of the groups' relative L2
};
struct Errors {
  Error a, b;
};

__global__ void error_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* a,
                             const __nv_bfloat16* b, int m, int n, int k, double* sums) {
  const std::size_t warp = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32, rows = (m + row_step - 1) / row_step;
  if (warp >= std::size_t(rows) * n) return;
  const int row = int(warp / n) * row_step, col = int(warp % n);
  double dot = 0;
  for (int i = lane; i < k; i += 32) dot += double(__bfloat162float(x[std::size_t(row) * k + i])) * double(__bfloat162float(w[std::size_t(col) * k + i]));
  for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_down_sync(~0u, dot, offset);
  if (lane != 0) return;
  if (bias) dot += double(__bfloat162float(bias[col]));
  const std::size_t at = std::size_t(row) * n + col;
  const double mine = double(__bfloat162float(a[at]));
  // [Agent] With no second output, the second error is the floor of any BF16 result: the oracle rounded once to nearest.
  const double other = b ? double(__bfloat162float(b[at])) : double(__bfloat162float(__float2bfloat16_rn(float(dot))));
  double* group = sums + (col * groups / n) * 3;
  atomicAdd(group + 0, (mine - dot) * (mine - dot));
  atomicAdd(group + 1, (other - dot) * (other - dot));
  atomicAdd(group + 2, dot * dot);
}

// x [m, k], w [n, k], bias [n] or null; a and b [m, n]; b null = the correctly rounded oracle.
inline Errors compare(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* a,
                      const __nv_bfloat16* b, int m, int n, int k) {
  Device<double> sums(groups * 3);
  CUDA_CHECK(cudaMemset(sums.pointer, 0, groups * 3 * sizeof(double)));
  const std::size_t warps = std::size_t((m + row_step - 1) / row_step) * n;
  error_kernel<<<unsigned((warps * 32 + 255) / 256), 256>>>(x, w, bias, a, b, m, n, k, sums.pointer);
  CUDA_CHECK(cudaGetLastError());
  double host[groups * 3];
  CUDA_CHECK(cudaMemcpy(host, sums.pointer, sizeof host, cudaMemcpyDeviceToHost));

  // [Agent] Both outputs are scored over all checked entries, and again per column group: the groups' standard deviation is
  // how much an error of this kind moves from one slice of the output to another, which is the room a comparison gets.
  Errors result;
  double total[3] = {0, 0, 0}, rel[2][groups];
  int used = 0;
  for (int g = 0; g < groups; ++g) {
    if (host[g * 3 + 2] == 0) continue;
    for (int j = 0; j < 3; ++j) total[j] += host[g * 3 + j];
    for (int j = 0; j < 2; ++j) rel[j][used] = std::sqrt(host[g * 3 + j] / host[g * 3 + 2]);
    ++used;
  }
  Error* errors[2] = {&result.a, &result.b};
  for (int j = 0; j < 2; ++j) {
    double mean = 0, square = 0;
    for (int g = 0; g < used; ++g) mean += rel[j][g] / used;
    for (int g = 0; g < used; ++g) square += (rel[j][g] - mean) * (rel[j][g] - mean) / used;
    *errors[j] = {std::sqrt(total[j] / total[2]), std::sqrt(square)};
  }
  return result;
}

}  // namespace oracle
