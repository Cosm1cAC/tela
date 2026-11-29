// Reference-row reuse helpers for attention: extract post-RoPE BF16 K/V tails on anchor steps,
// fill post-RoPE qkv (live active rows + cached tail) on reuse steps, and compact Spark query permutations.
#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::attn {

// Anchor step: compute post-RoPE BF16 K and copy BF16 V for engine rows [active_rows, rows) into
// reuse_kv [2, rows - active_rows, heads, 128] without modifying src.
void extract_reuse_kv(const Source& src, int active_rows, int rows, int heads, __nv_bfloat16* reuse_kv,
                      cudaStream_t stream);

// Reuse step: RMSNorm + RoPE active rows [0, active_rows) of Q and K in-place into qkv, zero Q for
// [active_rows, rows), and scatter cached post-RoPE K and V from reuse_kv into qkv[active_rows, rows).
void fill_reuse_qkv(const Source& src, int active_rows, int rows, int heads, const __nv_bfloat16* reuse_kv,
                    __nv_bfloat16* qkv, cudaStream_t stream);

// Spark reuse step: stably partition each head's key_permutation [heads, sparse_rows] into query_permutation
// so active sparse rows (order[h, p] < active_rows) come first and inactive ones last, preserving tile locality.
void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               cudaStream_t stream);

}  // namespace h3::attn
