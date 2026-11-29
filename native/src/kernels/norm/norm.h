// The AdaLN side of a block: modulation vectors from the curve, RMSNorm + modulation per row range, gated residual.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::norm {

// Rows [begin, end) read modulation row `mod`.
struct Range {
  int begin = 0, end = 0, mod = 0;
};

// [Agent] AdaLN vectors FP32 [n, outputs] = curve · Wᵀ + bias, curve FP32 [n, 8], W BF16 [outputs, 8], bias FP32 holding the
// checkpoint's FP16 bias rounded to BF16 (the reference's tables match bit for bit only so; AdalnProj, curve form). The
// sum runs in FP64 and rounds once: the reference's FP32 matmul is closer to exact than a plain FP32 chain.
void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream);

// [Agent] Modulation row m of a table starts at table + m * stride. The AdaLN projection writes a block's six tables
// interleaved (row m holds shift, scale, gate of the attention, then of the MLP), so each table is a pointer into it with
// stride 6 * width; stride 0 makes every row the same vector (the refiner's norms with zero shift and scale).
// out = RMSNorm(x; weight, eps) * (1 + scale[mod]) + shift[mod] on the ranges. x, out [rows, width]; ranges device
// [count], sorted by begin.
void modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift, const float* scale, int stride,
              const Range* ranges, int count, int width, __nv_bfloat16* out, cudaStream_t stream);
// x += y * gate[mod] on the ranges, in place.
void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count, int width,
          cudaStream_t stream);

}  // namespace h3::norm
