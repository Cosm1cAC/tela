// The LM layer on stacked rows: the shared prefix (when computed in this pass), then every clip of the batch. Every op
// but attention is per row, so the rows share one set of GEMMs; attention runs once on the prefix (storing its K/V) and
// once on the clips (reading it), each clip a causal segment.
#pragma once

#include "kernels/linear/linear.h"
#include "models/text/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::text_encoder {

inline constexpr int mlp_chunk = 4096;  // rows per gate_up -> down pass: per-row ops, so no change in bits

struct Rows {
  int rows = 0;                            // stacked rows: [0, prefix_rows) the computed prefix, then the clips
  int prefix_rows = 0;                     // rows of the prefix computed in this pass (0 when the cache holds it)
  int cached_rows = 0;                     // the prefix's row count (its K/V are read by every clip)
  const std::int32_t* segments = nullptr;  // device [clips + 1]: the clips' row offsets, counted from row prefix_rows
  int clips = 0;
  const float2* rope = nullptr;            // [rows, 64]
};

// [Agent] Optional PCRG saliency tap (null on normal encodes): captures head-averaged causal attention from prompt
// queries [prompt_begin, clip_rows) to every prefix+clip key at layers 24 and 40 (arXiv:2611.22717v3).
struct AttnCapture {
  int prompt_begin = 0;   // offset inside clip 0 (counted from row prefix_rows)
  int clip_rows = 0;      // row count of clip 0
  float* l24 = nullptr;   // device [cached_rows + clip_rows], zero-initialized
  float* l40 = nullptr;   // device [cached_rows + clip_rows], zero-initialized
};

struct Scratch {
  // [Agent] Residual stream `h` stays FP32 across all 50 layers (matching ComfyUI's FP32 activations) and converts to
  // BF16 once at output; keeping it in BF16 adds per-layer rounding error that fails the teacher-forced bar.
  float* h;                                           // [rows, 5120] FP32 residual
  __nv_bfloat16 *normed, *qkv, *attn, *out, *gate_up;  // [rows, 5120] · [rows, 10240] · [rows, 8192] · [rows, 5120] · [mlp_chunk, 25600]
  void* coded;                                        // linear::coded_bytes(int8, max(rows x 8192, mlp_chunk x 25600))
  __nv_bfloat16* prefix_kv;                           // [layers, 2, 8, cached_rows, 128]
  std::int8_t* w_unpack = nullptr;                    // [2 * ffn * hidden] scratch for NF4 -> INT8 unpack (null for INT8)
  const AttnCapture* capture = nullptr;               // optional PCRG attention saliency tap
};

enum class Scatter : std::uint8_t { copy, add };
void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream);
void rms_norm_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                   cudaStream_t stream);
void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);
void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream);
void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream);
void run_layer(int index, const Layer& w, const Rows& rows, const Scratch& s, cudaStream_t stream);
void run_layer_w4(int index, const LayerW4& w, const Rows& rows, const Scratch& s, cudaStream_t stream);

}  // namespace h3::text_encoder
