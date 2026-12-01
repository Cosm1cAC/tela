// Attention for one DiT block: raw qkv rows in, attention rows out, computing what a Plan says. The plan seam (src/plan)
// makes the Plans; docs/attention.md details the kernel.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace h3::attn {

inline constexpr int tile = 64;  // rows per query and key tile

// The kernel path, named by its P·V instruction; QK is INT8 in all three. gpu::pick chooses dense and sparse paths by fact.
enum class Path : std::uint8_t {
  mma_int8_f16,  // INT8 QK + FP16 P·V, FP16 accumulate per tile: dense without FP8 hardware
  mma_fp8,       // INT8 QK + e4m3 P·V, FP16 accumulate per tile: dense on has_fp8
  mma_int8,      // INT8 QK + u8 x s8 P·V: dense & Spark on Ampere (sm_86); fallback on FP8 GPUs
};
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16}, {"mma_fp8", Path::mma_fp8}, {"mma_int8", Path::mma_int8}};

// Which key tiles each query tile reads.
enum class Keys : std::uint8_t {
  all,     // every key tile
  routed,  // the kernel's route phase writes the lists (Spark: top-k per query tile) and corrects the rest with its tail
  listed,  // the plan wrote the lists (e.g. a static table loaded from a file); unlisted tiles are skipped
};

// What the block's reusable rows' K/V do this step (the reuse hook; none on the default render).
enum class Reuse : std::uint8_t {
  none,   // every row computed, nothing kept
  store,  // every row computed; plan::make caches the reusable rows' post-RoPE K/V
  load,   // rows from active_rows on were not computed; plan::make fills their post-RoPE K/V into qkv
};

// Decided before norm1 for the whole block: the GEMMs, the MLP and the attention queries run on engine rows
// [0, active_rows); the reusable rows' K/V are computed, stored or loaded.
struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

// The kernel works in kernel row order, defined only by `order`: kernel row r of head h reads engine row
// order[h * rows + r], so each plan reproduces the order its reference kernel used. Key tiles per query tile are CSR lists in
// kernel tile order; a query tile with any computed row runs whole, and rows past active_rows have no q and no stored output.
struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;      // device [heads, rows]: engine row of each kernel row
  const std::int32_t* inverse = nullptr;    // device [heads, rows]: kernel row of each engine row
  int sparse_rows = 0;                      // Keys::routed: the first sparse_rows kernel rows are routed, the rest exact
  float topk = 0, tau = 0;                  // Keys::routed
  const std::int32_t* query_permutation = nullptr;  // Keys::routed: device [heads, sparse_rows], Spark's reblock per head
  const std::int32_t* key_permutation = nullptr;    // (q reuses k's); the order above is Spark's row order before it
  std::int32_t* tile_offsets = nullptr;     // routed / listed: device [heads, query tiles + 1] into tile_keys
  std::int32_t* tile_keys = nullptr;        // routed / listed: device key-tile indices; routed: written by the kernel
  Rows rows;
};

// The device facts the kernels size their launches from: gpu::Facts' values, passed down because kernels never query
// the device.
struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;  // shared memory per SM, bytes
  std::size_t l2 = 0;           // L2 bytes
};

struct Args {
  const __nv_bfloat16* qkv = nullptr;     // [active_rows, 3 * heads * 128], engine row order: the qkv projection
  const __nv_bfloat16* q_norm = nullptr;  // [128]
  const __nv_bfloat16* k_norm = nullptr;  // [128]
  const __nv_bfloat16* rope = nullptr;    // [rows, 48, 2, 2], engine row order
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;                              // from gpu::Profile (dense or sparse by the plan's keys)
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __nv_bfloat16* out = nullptr;           // [rows, heads * 128], engine row order
};

std::size_t workspace_bytes(Path path, int rows, int heads);
// q/k RMSNorm + RoPE + quantization run inside, so every plan reads the same input.
void attend(const Args& args, const Plan& plan, cudaStream_t stream);

}  // namespace h3::attn
