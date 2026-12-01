// Chunked QKV single-pass attention producers for Dense and Spark (Even reblock + Odd cached-reblock):
// eliminates the full [rows, 12288] BF16 QKV scratch (2.0-3.4 GiB at 15-25 s) by consuming L2-hot [C, 12288] chunks
// straight from the QKV GEMM into compact 8-bit operands with lagged per-block K-mean and V-peak statistics.
#pragma once

#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::chunked {

// Per-block lagged statistics (k_mean [heads, 128] + v_peak [heads, 128], both FP32) plus scratch v_peak_next.
constexpr std::size_t stats_floats_per_slot(int heads) { return std::size_t(heads) * head_dim * 2; }
constexpr float v_headroom = 1.08f;  // 8% headroom over previous step peak prevents 1-step V clipping

// Workspace bytes required for chunked dense (DenseOperands + pre-quantized rotated Q [heads, rows, 128] + q_scale).
std::size_t dense_workspace_bytes(Path path, int rows, int heads);

// Workspace bytes required for chunked Spark (Spark buffers + odd inv_perm OR even reblock + q_eng + scales + q_samples).
std::size_t spark_workspace_bytes(int rows, int sparse_rows, int heads);

// Extract reusable tail rows overlapping [chunk_r0, chunk_r0 + chunk_len) directly from L2-hot qkv_chunk into reuse_kv.
void extract_reuse_kv_chunk(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                            float eps, int chunk_r0, int chunk_len, int active_rows, int rows, int heads,
                            __nv_bfloat16* reuse_kv, cudaStream_t stream);

// ---- Chunked Dense ----

struct DenseCtx {
  Path path = Path::mma_fp8;
  int rows = 0, queries = 0, heads = 0, tiles = 0;
  bool fast_lagged = false;  // true when path==mma_fp8 && has_lagged (single-pass V without b.attn round-trip)
  DenseOperands ops{};
  const std::int32_t* dense_order = nullptr;  // [heads, rows]
  const std::int32_t* dense_inv = nullptr;    // [heads, rows]
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  __nv_bfloat16* v_bf16_tmp = nullptr;  // b.attn when !fast_lagged
  float* lagged_k_mean = nullptr;       // [heads, 128] in b.qkv_stats
  float* lagged_v_peak = nullptr;       // [heads, 128] in b.qkv_stats
  float* v_peak_next = nullptr;         // [heads, 128] scratch
};

DenseCtx dense_begin(Path path, int rows, int queries, int heads, bool has_lagged, void* workspace,
                     const std::int32_t* dense_order, const std::int32_t* dense_inv, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, __nv_bfloat16* attn_buf,
                     float* lagged_k_mean, float* lagged_v_peak, float* v_peak_next, cudaStream_t stream);

void dense_consume_chunk(const DenseCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream);

// ---- Chunked Spark ----

struct SparkCtx {
  Path path = Path::mma_fp8;
  bool is_fp8_v = false;
  bool odd_cached = false;  // true: ReblockCache hit -> direct scatter into Spark buffers; false: even -> pack + reblock
  bool has_lagged = false;
  spark::Dims dims{};
  spark::Buffers b{};
  void* workspace = nullptr;
  const std::int32_t* order = nullptr;        // [heads, rows]
  const std::int32_t* q_samples = nullptr;    // [sample_count]
  const std::int32_t* sample_slot = nullptr;  // [rows]
  int sample_count = 0;
  std::int32_t* query_perm = nullptr;
  std::int32_t* key_perm = nullptr;
  std::int32_t* inv_q = nullptr;  // odd: [heads, rows]
  std::int32_t* inv_k = nullptr;  // odd: [heads, rows]
  // Even Spark staging (100% disjoint from reblock_ws and Spark prefix buffers):
  std::int8_t* q_eng = nullptr;         // [rows, heads, 128] INT8 (dims permuted)
  float* q_scale_eng = nullptr;         // [rows, heads]
  float* k_scale_eng = nullptr;         // [rows, heads]
  __nv_bfloat16* q_samples_bf16 = nullptr;  // [sample_count, heads, 128]
  std::int8_t* k_eng = nullptr;         // [rows, heads, 128] INT8 in b.attn first half
  std::int8_t* v_eng = nullptr;         // [rows, heads, 128] INT8/E4M3 in b.attn second half
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  float* lagged_k_mean = nullptr;  // [heads, 128]
  float* lagged_v_peak = nullptr;  // [heads, 128]
  float* v_peak_next = nullptr;    // [heads, 128]
};

SparkCtx spark_begin(Path path, int rows, int queries, int heads, int video_tokens, float topk, bool odd_cached,
                     bool has_lagged, void* workspace, __nv_bfloat16* attn_buf, const std::int32_t* order,
                     const std::int32_t* q_samples, const std::int32_t* sample_slot, int sample_count,
                     std::int32_t* query_perm, std::int32_t* key_perm, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, float* lagged_k_mean,
                     float* lagged_v_peak, float* v_peak_next, cudaStream_t stream);

void spark_consume_chunk(const SparkCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

// Even Spark only: runs reblock_chunked from packed q_samples_bf16 + k_eng -> key_perm.
void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream);

// Finishes Spark producer (centroid/anchor/summarize/transpose/lagged stats), runs route() + run_exact() -> out.
void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream);

}  // namespace h3::attn::chunked
