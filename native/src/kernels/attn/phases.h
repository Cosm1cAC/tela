// The stages inside attend(): phase A (prepare) and the kernels per path, for attn.cu and the L0 tests.
#pragma once

#include "core/config.h"
#include "kernels/attn/attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn {

using model::head_dim;

// What a call's q and k rows already went through: the qkv projection as it comes (attend), or what a reference kernel
// received, so the L0 tests feed the dumps and judge the kernel on the reference's own input.
enum class Input : std::uint8_t {
  qkv,      // raw projection: RMSNorm + RoPE run here, and the dense paths take k's mean out
  normed,   // after RMSNorm + RoPE (what Spark receives)
  centred,  // after RMSNorm + RoPE, k minus its mean over rows (what Lean hands Sage)
};

// Where one call's q, k and v rows live: row e of head h starts at base + e * row_stride + h * head_stride.
struct Source {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  Input input = Input::qkv;
  const __nv_bfloat16* q_norm = nullptr;  // [128], read for Input::qkv
  const __nv_bfloat16* k_norm = nullptr;  // [128]
  const __nv_bfloat16* rope = nullptr;    // [rows, 48, 2, 2], engine row order
  float eps = 0;
  int queries = 0;                        // engine rows [0, queries) have q (Rows::active_rows)
  bool reuse_tail = false;                // when true with Input::qkv, engine rows [queries, rows) already hold post-RoPE K
};

// The dense paths' operands in kernel row order, tile by tile (64 rows), written by prepare_dense. K is shared by every
// dense path; V's format is the path's P·V format.
struct DenseOperands {
  std::int8_t* k = nullptr;   // [heads, tiles, 64, 128], minus the head's mean over rows, one scale per row;
                              // 8-bit P·V paths: the rows of each tile in key_slot order
  float2* k_scale = nullptr;  // [heads, tiles, 64] per stored row: (scale, -1.5 * 2^23 * scale); rows past the last
                              // key (0, -3e38), so their P is 0 with no mask
  void* v = nullptr;         // mma_int8_f16: FP16 [heads, tiles, 64, 128]; mma_fp8 / mma_int8: E4M3 / INT8 V^T
                             // [heads, tiles, 128, 64]
  float* k_sum = nullptr;    // [heads, tiles, 128]: each tile's sum of k, for the mean
  float* k_mean = nullptr;   // [heads, 128]
  float* v_peak = nullptr;   // 8-bit P·V paths: [heads, tiles, 128], each tile's max |v| per channel (mma_int8: its
                             // V scale is v_peak / 127, per tile)
  float* v_scale = nullptr;  // FP8 P·V path: [heads, 128], max |v| / fp8_v_max per channel (unused by mma_int8)
  std::int8_t* q = nullptr;  // optional pre-quantized rotated Q [heads, rows, 128] INT8 (chunked QKV path)
  float* q_scale = nullptr;  // optional pre-quantized Q scale [heads, rows] (scale_log2 * a / 127, or -1 inactive)
};

// The key slot of logical key `key` inside its 64-key tile on the 8-bit P·V paths: the score layout gives a
// lane keys 2t, 2t + 1 of two n-tiles, and the 8-bit A operand wants 4 consecutive keys, so K's rows are stored so that
// those two n-tiles hold them (Spark's key relabelling). key_of is the inverse.
__host__ __device__ constexpr int key_of(int slot) {
  return 16 * (slot >> 4) + 4 * ((slot & 7) >> 1) + 2 * ((slot >> 3) & 1) + (slot & 1);
}
__host__ __device__ constexpr int slot_of(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}

// A dense launch: warps per CTA (16 query rows each) and cp.async stages, each one K tile + one V tile.
struct Shape {
  int warps = 4, stages = 2;
};


// The Source attend() reads: the qkv projection, normed and roped on the fly.
Source source(const Args& args, int queries);

// From the device facts: the shape whose CTAs fill an SM's shared memory with the most warps.
Shape pick_shape(Path path, const Device& device);
std::size_t dense_bytes(Path path, int rows, int heads);
DenseOperands carve_dense(Path path, void* workspace, int rows, int heads);
void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream);
void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream);

// What one Spark call takes besides the rows: the default render's mode only (query-granularity tail, reweighted summaries,
// float32 anchor, sinks [video_tokens / 64, tiles)).
struct SparkArgs {
  int rows = 0, heads = 0;
  int video_tokens = 0;                             // rows [0, video_tokens) are the sparse domain, the rest are exact
  float topk = 0;                                   // the share of the video key tiles a query tile routes
  const std::int32_t* query_permutation = nullptr;  // device [heads, video_tokens]: source row of each kernel row
  const std::int32_t* key_permutation = nullptr;    // same shape
};

// Spark's call on one block's rows in Spark's order (src.input == Input::normed): out is [rows, heads * 128], in that order
// again (what spark_attn returns). Bit-identical to Spark's sm_86 kernels. The workspace is spark_bytes(rows, heads).
std::size_t spark_bytes(int rows, int heads);
void run_spark(const Source& src, const SparkArgs& a, void* workspace, __nv_bfloat16* out, cudaStream_t stream);

}  // namespace h3::attn
