// BF16 flash attention for the encoders and decoders: causal grouped-query attention (the text encoder's prefill: the
// shared prefix, then every clip of a batch reading its K/V) and full attention inside segments (the vision tower's
// pictures, the video decoder's tiles). q, k, v are read in place through strides; the prepare phase applies the
// per-head RMSNorm and the split-half RoPE to q and k in their own buffer, so no model copies its projection.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::flash {

enum class Mask : std::uint8_t {
  causal,  // a row attends to every prefix key and to the rows of its segment up to itself
  full,    // a row attends to every row of its segment (no prefix)
};

enum class Norm : std::uint8_t {
  none,        // q and k as they come (the vision tower)
  rms,         // x * rsqrt(mean(x^2) + eps) per head, no weight (the video decoder)
  rms_weight,  // the same times q_norm / k_norm (the text encoder)
};

struct Args {
  // [Agent] Row r of head h starts at q + r * row_stride + h * head_stride (k and v alike, kv heads for k and v), which
  // covers [q heads | k heads | v heads] rows (text, vision) and per-head [q | k | v] rows (video decoder) without a copy.
  __nv_bfloat16* q = nullptr;  // normed and roped in place by the prepare phase
  __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  int rows = 0, q_heads = 0, kv_heads = 0, head_dim = 0;  // head_dim 64, 72 or 128; q head h reads kv head h / (q_heads / kv_heads)
  Norm norm = Norm::none;
  const __nv_bfloat16* q_norm = nullptr;  // Norm::rms_weight: [head_dim]
  const __nv_bfloat16* k_norm = nullptr;
  float eps = 0;
  const float2* rope = nullptr;  // [rows, rope_pairs] (cos, sin) at the row's absolute position; null = no RoPE
  int rope_pairs = 0;            // pair j rotates x[j] and x[j + rope_pairs]; dims from 2 * rope_pairs on pass through
  Mask mask = Mask::causal;
  // [Agent] Query and key tiles start at each segment's first row (a segment's last tile is partial and masked), so a
  // row's result depends only on its segment and the prefix, never on where the segment sits in the call: a clip is
  // bit-identical alone or in a batch, a decoder tile alone or among 24.
  const std::int32_t* segments = nullptr;  // device [segment_count + 1] row offsets, first 0, last rows; null = one segment
  int segment_count = 1;
  const __nv_bfloat16* prefix = nullptr;   // causal: device [2, kv_heads, prefix_rows, head_dim], K then V after norm + RoPE
  int prefix_rows = 0;
  __nv_bfloat16* kv_out = nullptr;         // optional: device [2, kv_heads, rows, head_dim], this call's K and V after
                                           // norm + RoPE (how the text encoder caches its prefix)
  __nv_bfloat16* out = nullptr;            // [rows, q_heads * head_dim]
};

void attend(const Args& args, cudaStream_t stream);

}  // namespace h3::flash
