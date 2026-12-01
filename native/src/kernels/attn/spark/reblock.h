// Spark's reblock planner: for every head, the permutation of the sparse rows that puts similar keys into the same 64-row block.
#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::attn {

// The sparse rows a call plans over (guide and target video on one grid, in grid order); every pointer is device memory.
struct Domain {
  const std::int32_t* rows = nullptr;     // [video_tokens]: the Source's engine row of each sparse row
  const std::int32_t* samples = nullptr;  // [video_tokens / 64]: sparse rows of the metric's q sample (reblock_samples)
  int video_tokens = 0, heads = 0;
};

// The sparse rows the metric samples q at: uniform midpoints of the grid's 3-D Hilbert order. The grid is (frames, rows,
// columns) of one Cartesian segment, or (1, 1, video_tokens) when guide and target do not share one. Host, once per render.
std::vector<std::int32_t> reblock_samples(std::array<int, 3> grid);

std::size_t reblock_bytes(int video_tokens, int heads);

// The metric: per head the lower Cholesky factor of the ridged second moment of q at the sample, [heads, 128, 128] BF16.
void reblock_factor(const Source& src, const Domain& domain, __nv_bfloat16* factor, cudaStream_t stream);

// Writes key_permutation [heads, video_tokens] (the sparse row of each reblocked position) and copies it to
// query_permutation: q reuses k's layout. `factor` null: computed here with reblock_factor.
void reblock(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
             std::int32_t* key_permutation, cudaStream_t stream);

// Chunked QKV reblock: reads pre-gathered post-RoPE BF16 Q samples [count, heads, 128] and per-row INT8
// post-RoPE K [rows, heads, 128] + scale [rows, heads] (engine row order), avoiding a full [rows, 12288] QKV buffer.
void reblock_chunked(const __nv_bfloat16* q_samples, const std::int8_t* k_int8, const float* k_scale,
                     const Domain& domain, void* scratch, std::int32_t* key_permutation, cudaStream_t stream);

}  // namespace h3::attn
