// Spark's workspace and the launch of each of its stages: what spark.cu carves and the stage files fill.
#pragma once

#include "kernels/attn/phases.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::spark {

// One call's sizes. Rows are tiles of 64; padded is the tile count rounded up to 64, the group the route reads at a time.
struct Dims {
  int rows = 0, queries = 0, heads = 0, video_tokens = 0;
  int tiles = 0, padded = 0, words = 0;  // words: 32-bit words of a tile's bitmap over the key tiles
  int topk = 0;                          // key tiles a video query tile keeps besides the sinks
  int sink_first = 0;                    // key tiles from here on are always exact: the video's last tile and every other row
};

// Every array one call touches, in kernel row order (the head's rows after the reblock permutation).
struct Buffers {
  std::int8_t* q = nullptr;               // [heads, rows, 128] INT8, dims permuted
  float* q_scale = nullptr;               // [heads, rows]
  std::int8_t* k = nullptr;               // [heads, tiles * 64, 128] INT8, centred, rows in key_of order, dims permuted
  float2* k_scale = nullptr;              // [heads, tiles * 64] (scale, bias)
  std::int8_t* v_t = nullptr;             // [heads, tiles, 128, 64] INT8 or E4M3: contiguous 8 KB V^T tiles
  float* v_scale = nullptr;               // [heads, 128]
  float* pool_mean = nullptr;             // [heads, padded, 128] the mean k of each key tile
  float* k_mean = nullptr;                // [heads, 128] the mean of those means
  std::int8_t* pool_k = nullptr;          // [heads, padded, 128] the means centred and as INT8, dims permuted
  float* pool_scale = nullptr;            // [heads, padded]
  std::int8_t* centroid = nullptr;        // [heads, tiles, 128] each query tile's mean q as INT8, dims permuted
  float* centroid_scale = nullptr;        // [heads, tiles]
  float* centroid_mean = nullptr;         // [heads, padded, 128] the same mean in FP32
  float* anchor = nullptr;                // [heads, 128] the mean q over the video rows
  std::int8_t* summary_k = nullptr;       // [heads, padded, 128] each key tile's anchor-weighted mean k, like pool_k
  float2* summary_scale = nullptr;        // [heads, padded] (k scale, log of the tile's weight), in key_of order
  std::int8_t* summary_v = nullptr;       // [heads, padded / 64, 128, 64] INT8 or E4M3: contiguous 8 KB summary V^T tiles
  std::uint16_t* keys = nullptr;          // [heads, tiles, tiles] FP16 scores, then each query tile's exact key tiles, ascending
  std::int32_t* key_count = nullptr;      // [heads, tiles]
  std::uint32_t* unrouted = nullptr;      // [heads, tiles, words] bitmap of the key tiles a query tile reads as summaries
  std::size_t bytes = 0;                  // the workspace this layout needs
};

// With a null base only `bytes` is meaningful: spark_bytes asks for it.
Dims make_dims(int rows, int queries, int heads, int video_tokens, float topk);
Buffers carve(void* workspace, const Dims& dims);

// Fused Spark entry reading directly through an optional [heads, rows] engine-row map (nullptr = identity, Spark order).
// Accepts both Input::normed (L0 dumps) and Input::qkv (production: fused RMSNorm + RoPE + scatter epilogue).
void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       cudaStream_t stream);
void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       Path path, cudaStream_t stream);

void quantize(const Source& src, const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* key_permutation,
              const std::int32_t* order, const Buffers& buffers, cudaStream_t stream);
// Production Input::qkv fast producer for head slice [h0, h0 + g_heads): fuses quantize_q + exact V peak +
// sampled K-mean in one pass, deferring exact pool_k quantization to quantize_and_summarize_kv.
void quantize_qkv_fast(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                       const std::int32_t* order, const Buffers& buffers, int h0, int g_heads, cudaStream_t stream);
void quantize_and_summarize_kv(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                               const std::int32_t* order, const Buffers& buffers, cudaStream_t stream,
                               bool is_fp8_v = false, bool fuse_pool = false, int h0 = 0, int g_heads = -1);
void route(const Dims& dims, const Buffers& buffers, cudaStream_t stream);
void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& buffers,
               __nv_bfloat16* out, cudaStream_t stream);
void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& buffers,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8 = false);

}  // namespace h3::attn::spark
