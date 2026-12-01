// Weight format: how a linear layer's weight is stored and how y = x·Wᵀ runs on it. One file per format; linear.cpp
// dispatches on the format and the path, the model never names either.
#pragma once

#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace h3::linear {

enum class Format : std::uint8_t {
  int8,  // int8 codes of rows rotated by a 256-wide Hadamard (convrot), FP32 scale per row; activations coded alike per row
  bf16,  // BF16 rows, no scale (the token refiner and condition_proj)
  int4,  // HSVDQuant W4A4/W4A8: packed signed s4 [-8,+7] with group-256/128/64 FP16 scales, Walsh-Hadamard H_g, SmoothQuant, BF16 SVD
};
inline constexpr std::pair<std::string_view, Format> format_names[] = {
    {"int8", Format::int8}, {"bf16", Format::bf16}, {"int4", Format::int4}};

// Execution path within a format (`w4a8` runs INT4 weights with INT8 activations on the same Format::int4 layout).
enum class Path : std::uint8_t { base, w4a8 };
inline constexpr std::pair<std::string_view, Path> path_names[] = {{"base", Path::base}, {"w4a8", Path::w4a8}};

inline constexpr bool is_quantized(Format format) { return format == Format::int8 || format == Format::int4; }

// A weight in device memory: `rows` outputs by `cols` inputs; its format is the caller's (the profile's or the file's).
struct Weight {
  void* codes = nullptr;                       // [rows, cols] (int4: uint8 [rows, cols/2], low nibble = even col)
  float* scale = nullptr;                      // [rows]; null for bf16 and int4
  const __nv_bfloat16* bias = nullptr;         // [rows]; null when the layer has none (only condition_proj has one)
  int rows = 0, cols = 0;
  // SVDQuant W4A4/W4A8 fields (null / 0 for int8 & bf16). Device w_scale is stored transposed [cols/group_size, rows]
  // for coalesced GEMM loads, and lora_down holds L_down / smooth_scale so plain inputs avoid writing X_smooth.
  const __half* w_scale = nullptr;             // [cols/group_size, rows] FP16
  const __nv_bfloat16* lora_up = nullptr;      // [rows, rank] BF16
  const __nv_bfloat16* lora_down = nullptr;    // [rank, cols] BF16 (effective L_down / smooth_scale)
  const __nv_bfloat16* smooth_scale = nullptr; // [cols] BF16
  int rank = 0;
  int group_size = 0;
};

// How the activation side reads x; input.cuh holds the one implementation every quantizer and lora::branch use.
enum class Input : std::uint8_t {
  plain,   // x [rows, cols]
  swiglu,  // x [rows, 2 * cols], the FC1 output: silu(gate half) * up half, as ComfyUI's linear_input_act(fc2, x, "swiglu")
};

// Activations coded for one format, in caller memory of coded_bytes() bytes (bf16 plain: a view of x, no copy).
struct Coded {
  const void* codes = nullptr;              // [rows, cols] (int4: uint8 [rows, cols/2])
  const float* scale = nullptr;             // [rows] (int8)
  int rows = 0, cols = 0;
  // SVDQuant W4A4/W4A8 fields (null / 0 for int8 & bf16).
  const __half* group_scale = nullptr;      // [cols/group_size, scale_stride] FP16
  const __nv_bfloat16* lora_t = nullptr;    // [rows, rank] BF16 (X_smooth @ L_down^T)
  int scale_stride = 0;                     // padded row stride (>= rows, multiple of 8)
  int rank = 0;
  int group_size = 0;
};

// The AdaLN norm a block puts in front of qkv and fc1, run by the quantizer in the same pass: first, when there is a
// residual, x += y * gate[mod] written back to x (norm::gate), then RMSNorm(x; weight, eps) * (1 + scale[mod]) + shift[mod]
// (norm::modulate), with their values and roundings, so the codes equal those of gate, modulate, then quantize(plain).
struct Residual {
  const __nv_bfloat16* y = nullptr;  // [rows, cols], the sublayer's output
  const float* gate = nullptr;       // a modulation table, as shift and scale
};
struct Norm {
  const __nv_bfloat16* weight = nullptr;  // [cols]
  float eps = 0;
  const float *shift = nullptr, *scale = nullptr;  // modulation tables: row m starts at table + m * stride (norm.h)
  int stride = 0;
  const norm::Range* ranges = nullptr;  // device [count]; every row quantized lies in one
  int count = 0;
  std::optional<Residual> residual;
};

// The gated residual a block applies after out and fc2: h row begin + i += bf16(y row i) * gate[mod], y = x·Wᵀ (+ bias)
// as multiply() makes it, all in the GEMM's epilogue (norm::gate's expression and rounding), so y never reaches memory.
struct Gate {
  __nv_bfloat16* h = nullptr;           // [>= begin + rows, w.rows]
  const float* table = nullptr;         // a modulation table: row m starts at table + m * stride (norm.h)
  int stride = 0;
  const norm::Range* ranges = nullptr;  // device [count]; every row of [begin, begin + rows) lies in one
  int count = 0, begin = 0;
};

std::size_t weight_bytes(Format format, int rows, int cols);  // codes + scales (+ SVDQuant tables), as the heap allocates them
std::size_t coded_bytes(Format format, Input input, int rows, int cols, Path path = Path::base);
Coded quantize(Format format, Path path, Input input, const __nv_bfloat16* x, int rows, int cols, void* memory,
               cudaStream_t stream, const Weight* w = nullptr);
// Rows [begin, begin + rows) of x through `norm`, coded into coded_bytes(format, Input::plain, rows, cols) bytes (code row i
// is x row begin + i). Formats whose plain input is a view of x (bf16) have no fused form and throw.
// For Format::int4, `w` provides smooth_scale and lora_down, and `smooth_out` [rows, cols] BF16 holds the normalized rows
// for computing lora_t = X_norm @ L_down_eff^T.
Coded quantize_norm(Format format, Path path, const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, const Weight* w = nullptr, __nv_bfloat16* smooth_out = nullptr);
// y [x.rows, w.rows] in BF16, through the format's dequantizing epilogue, which also adds w.bias when there is one (one
// rounding to BF16, as cuBLAS's bias epilogue in the reference).
void multiply(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
// Fused multiply + gated residual into gate.h[gate.begin .. gate.begin + x.rows); bf16 throws.
void multiply_gate(Format format, Path path, const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
// Fused FC1 multiply + SwiGLU: w has 2 * H rows (gate half, then up half, H a multiple of 128); writes silu(gate) * up
// [x.rows, H] in BF16 directly, halving intermediate memory traffic before FC2's quantizer. bf16 throws.
void multiply_swiglu(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

// Load time. `w` holds the weight's values in FP32 (exact for BF16 and for dequantized INT8).
void quantize_weight(Format format, const float* w, std::optional<std::uint64_t> seed, const Weight& out,
                     cudaStream_t stream);
void dequantize_weight(Format format, const Weight& w, float* out, cudaStream_t stream);

// The formats' entry points, one file each (int8.cu, bf16.cu, int4.cu); the functions above dispatch to them.
namespace int8 {
// Writable view over a coded_bytes(Input::plain, rows, cols) buffer.
struct CodedBuf {
  std::int8_t* codes = nullptr;
  float* scale = nullptr;
  int rows = 0, cols = 0;
  Coded view() const { return {codes, scale, rows, cols}; }
};
std::size_t coded_bytes(Input input, int rows, int cols);
CodedBuf coded_at(void* memory, int rows, int cols);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream);
void dequantize_weight(const Weight& w, float* out, cudaStream_t stream);
}  // namespace int8

namespace bf16 {
std::size_t coded_bytes(Input input, int rows, int cols);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void quantize_weight(const float* w, const Weight& out, cudaStream_t stream);
void dequantize_weight(const Weight& w, float* out, cudaStream_t stream);
}  // namespace bf16

namespace int4 {
inline constexpr int max_rank = 64;
inline constexpr int default_rank = 32;
inline constexpr int default_group_size = 256;
inline constexpr int group_size = default_group_size;

std::size_t weight_bytes(int rows, int cols, int rank = default_rank, int group = default_group_size);
Weight place_weight(void* memory, int rows, int cols, int rank = default_rank, int group = default_group_size);
// Prepare loaded disk-order tensors (w_scale_nk [rows, cols/group] FP16, lora_down_raw [rank, cols] BF16,
// smooth_scale [cols] BF16) into device-optimal layout inside `out` (transposed w_scale [cols/group, rows], folded
// lora_down_eff = bf16(lora_down_raw / smooth_scale)). `q_weight`, `lora_up`, `smooth_scale` are copied or already in place.
void prepare_weight(const __half* w_scale_nk, const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                    const Weight& out, cudaStream_t stream);

// Default group=64 sizes the upper bound covering g=64, g=128, and g=256 W4A4 checkpoints.
std::size_t coded_bytes(Input input, int rows, int cols, int rank = max_rank, int group = 64);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
// Fused FC1 DualSwiGLU -> FC2 smooth + H_{128,256} + INT4 quantize + lora_down in one pass (eliminates [M, N/2] BF16 HBM roundtrip).
Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream);
// Rotate [rows, cols] FP32 by Walsh-Hadamard H_{group} (64, 128, or 256) and quantize per-(row, group) to signed
// [-8,+7] with clip_ratio (0.90) -> packed uint8 [rows, cols/2] and disk-order FP16 scales [rows, cols/group].
void quantize_residual_weight(const float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                              __half* w_scale_nk, cudaStream_t stream, int group = default_group_size);
// Same Hadamard + INT4 quantization as quantize_residual_weight, additionally overwriting `residual` in-place
// with `residual - dequant_H(q_weight, w_scale_nk)` (exact quantization error) for zero-extra-VRAM coupled HSVDQuant.
void quantize_residual_weight_err(float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                                  __half* w_scale_nk, cudaStream_t stream, int group = default_group_size);
void add_dequant_residual_weight(float* residual, int rows, int cols, const std::uint8_t* q_weight,
                                 const __half* w_scale_nk, cudaStream_t stream, int group = default_group_size);
}  // namespace int4

namespace w4a8 {
// W4A8: reads the exact same int4 SVDQuant Weight (s4 packed qweight + FP16 w_scale + BF16 smooth + r-rank SVD)
// while quantizing activations to per-group symmetric INT8 after Walsh-Hadamard H_g and running native s8xs8->s32 MMA.
std::size_t coded_bytes(Input input, int rows, int cols, int rank = int4::max_rank, int group = 64);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream);
}  // namespace w4a8

}  // namespace h3::linear
