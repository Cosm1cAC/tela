// The video encoder's 3D convolutions: per-frame group-norm statistics, the prepare pass that writes a convolution's
// padded input, and the implicit-GEMM convolution. Activations are FP16 NDHWC. Every convolution reads an input its
// prepare pass already padded, so the convolution itself never pads.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::conv {

// The implementation of this family's kernels, chosen by gpu::pick from a hardware fact.
enum class Path : std::uint8_t { base, fast };  // fast: 4x-strided magnitude estimation for int8_rot

// The operands' format. Accumulation is FP32 (fp16) or INT32 (int8); the output is FP16 in both.
enum class Format : std::uint8_t {
  fp16,      // FP16 activations and weights, as the reference's cuDNN convolution
  int8,      // INT8 activations with one FP32 scale per batch item, INT8 weights with one FP32 scale per output channel
  int8_rot,  // INT8 with orthogonal Walsh-Hadamard rotation (ConvRot) along input channels (power-of-2 C <= 256)
};

// An NDHWC tensor's extents [n, d, h, w, c]; n is a batch of independent tile-clips.
struct Shape {
  int n = 0, d = 0, h = 0, w = 0, c = 0;
};

// What prepare writes around every frame: `front` zero frames (the causal temporal padding) and reflected rows/columns.
struct Pad {
  int front = 0, top = 0, bottom = 0, left = 0, right = 0;
};

// A convolution's input in its format, as prepare wrote it; an fp16 input may also be a raw activation (no copy).
struct Input {
  const void* codes = nullptr;   // [n, d, h, w, c]
  const float* scale = nullptr;  // int8: [n]; null for fp16
  Shape shape;
};

// A weight after load: codes [k, t, r, s, c] (CUTLASS's KTRSC), FP32 bias [k], int8 only: FP32 scale [k].
struct Weight {
  void* codes = nullptr;
  float* scale = nullptr;
  float* bias = nullptr;
  int k = 0, t = 0, r = 0, s = 0, c = 0;
};

// Per-frame GroupNorm statistics of x, the reference's TemporalIsolatedGroupNorm: FP32 [n * d, groups, 2] = (mean, rstd),
// the variance taken about the mean.
std::size_t stats_bytes(Shape x, int groups);
void stats(Path path, const __half* x, Shape shape, int groups, float eps, float* out, cudaStream_t stream);

// The next convolution's input: silu(GroupNorm(x) * gamma + beta) when `stats` is non-null, else x as it is; padded by
// `pad`; channels zero-filled up to `channels`; coded in `format` (int8: one scale per item n, its largest magnitude / 127,
// codes rounded to nearest).
std::size_t prepared_bytes(Format format, Shape x, Pad pad, int channels);
Input prepare(Path path, Format format, const __half* x, Shape shape, const float* stats, const __half* gamma,
              const __half* beta, int groups, Pad pad, int channels, void* memory, cudaStream_t stream);

// [Agent] Fused GroupNorm moments emitted by convolve() into FP32 [frames, groups, 2] = (sum, sum_sq), finalized into
// the same FP32 [frames, groups, 2] = (mean, rstd) buffer that prepare() consumes, eliminating the standalone stats pass.
std::size_t moments_bytes(int frames, int groups);
void finalize_moments(const float* moments, int frames, int groups, int count_per_group, float eps, float* out,
                      cudaStream_t stream);

// y [n, z, p, q, k] = conv(x, w) * scales + bias (+ residual, the shape of y), in FP32, rounded once to FP16. stride_t
// steps over frames, stride_hw over rows and columns; z = (d - t) / stride_t + 1 and alike. When `out_moments` is
// non-null, per-frame GroupNorm (sum, sum_sq) over the rounded FP16 y is accumulated in the epilogue.
void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream,
              float* out_moments = nullptr, int out_groups = 0);

// Load time: a stored FP16 weight [k, c, t, r, s] (PyTorch's layout) and its bias into `out`'s format. Only temporal taps
// [t_begin, t) are kept (a single frame keeps the last one, as the reference's causal_zero path); channels are
// zero-filled up to out.c.
std::size_t weight_bytes(Format format, int k, int t, int r, int s, int c);
Weight weight_at(Format format, void* memory, int k, int t, int r, int s, int c);
void prepare_weight(Format format, const __half* w, const __half* bias, int k, int c, int t, int r, int s, int t_begin,
                    const Weight& out, cudaStream_t stream);

}  // namespace h3::conv
