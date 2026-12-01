// Attention variant: per block and step, which rows the block computes and the attention Plan; a base variant (dense or
// Spark) with the optional reuse hook around it, plus LCM-safe x0-space step-cache helpers (tea, taylor).
#pragma once

#include "kernels/attn/attn.h"
#include "layout/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace h3::plan {

class ReuseCache;
class ReblockCache;
struct AdaptiveBoundary;

enum class Variant : std::uint8_t { dense, spark };
enum class StepCache : std::uint8_t { off, reuse, tea, taylor };

// The seam's settings and their defaults: dense attention, Spark an add-on (`spark` on, as the default preset sets it,
// with the workflow's Spark-H3 "fidelity" values below), step cache off; engine::Options holds them.
struct Settings {
  Variant variant = Variant::dense;
  float warmup = 0.2f;    // spark: share of the render's steps that run dense first: ceil(steps * warmup)
  int min_rows = 12288;   // spark: fewer packed rows than this run dense
  float topk = 0.2f;      // spark: share of key tiles each query tile computes exactly, in (0, 1)
  float tau = 1.f;        // spark: retained for option compatibility (Spark's routed kernel uses tau = 1)
  StepCache step_cache = StepCache::off;  // step cache mode: off, reuse, tea, taylor
  int reuse_blocks = 0;   // reuse: blocks [0, reuse_blocks) skip reusable rows (nominal 30 when adaptive); 0 = off
  int reuse_anchor = 0;   // reuse: anchor step that computes and stores reference K/V (default 0)
  bool reuse_adaptive = false;  // step-cache=reuse: adaptive schedule 0/24/30/36/36/36 (0 extra device VRAM)
  bool reuse_explicit = false;  // true when user set --reuse on / --reuse-blocks N explicitly (stacks with tea/taylor)
  float tea_threshold = 0.22f;  // step-cache=tea: skip eligible late step when previous x0_hat rel L1 <= threshold
  float taylor_alpha = -0.15f;  // step-cache=taylor: damped x0 forecast (1 + alpha)*x_{k-1} - alpha*x_{k-2}
  int qkv_chunk = -1;           // -1 = auto (4096 when rows > 32768, else off), 0 = off, >0 = explicit rows
  bool operator==(const Settings&) const = default;
};

// Resolves settings.qkv_chunk against sequence length and GPU L2 cache size; returns 0 when unchunked.
int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t l2_bytes);

// Where one call is in the render.
struct Position {
  int step = 0, steps = 0, block = 0;
  const layout::Layout* layout = nullptr;
};

// Arena-backed device buffers for x0-space step caching (7.6 MiB for tea, 15.2 MiB for taylor at 0.92 MP; null when off).
struct StepCacheState {
  float* prev_denoised = nullptr;
  float* prev2_denoised = nullptr;
  std::size_t video_floats = 0;
};

// What the seam keeps for the engine's lifetime: the reuse hook's K/V and boundary-h cache (null when reuse is off),
// pinned-host boundary buffers for adaptive reuse depths, and arena pointers for x0-space step caching.
struct Resources {
  std::unique_ptr<ReuseCache> cache;
  std::unique_ptr<AdaptiveBoundary> adaptive_boundaries;
  std::unique_ptr<ReblockCache> reblock_cache;
  StepCacheState step_cache;

  Resources();
  ~Resources();
  Resources(Resources&&) noexcept;
  Resources& operator=(Resources&&) noexcept;
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;
};

Resources open(const Settings& settings);  // at h3_open and when settings change
void close(Resources& resources);
void sync(const Resources& resources);     // waits for any async reuse copies to finish

// First engine row of the contiguous reusable tail (guide + sheet + ref_audio when no cond/cond_audio intervenes,
// else layout.reusable_begin).
int reusable_begin(const layout::Layout& layout);
// Maximum block depth stored on the anchor step (36 for adaptive reuse, else reuse_blocks).
int reuse_max_blocks(const Settings& settings);
// Per-step reuse depth: adaptive 0/24/30/36/36/36 when reuse_adaptive is on (anchor stores 36), else flat reuse_blocks.
int reuse_blocks_for_step(const Settings& settings, int step, int steps);
// Per-(step, block) row decision: {S, none} when reuse is off / past step depth / before anchor, {S, store} on anchor,
// {S - R, load} on reuse steps.
attn::Rows decide_rows(const Settings& settings, const Position& at);

// LCM-safe x0-space step-cache primitives (used by sampler.cpp and unit-tested directly against FP64 oracles).
float rel_l1_distance(const float* curr, const float* prev, std::size_t count);
void forecast_x0(const float* prev, const float* prev2, float* out, std::size_t count, float alpha);
bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1 = 0.f, bool check_audio = false);

// Device memory the seam keeps for the whole render (one whole-render arena slot), and scratch for one call.
std::size_t state_bytes(const Settings& settings, const layout::Layout& layout, int heads);
std::size_t scratch_bytes(const Settings& settings, const layout::Layout& layout, int heads);

// At render start: per-render tables (the base order, Spark's prefix order) into `state`; grows `resources` if needed.
void begin(const Settings& settings, const layout::Layout& layout, int heads, Resources& resources, void* state,
           cudaStream_t stream);
// Before norm1 of every block: the block's rows. With reuse on, it also keeps the block-boundary hidden state:
// on the anchor step it stores the reusable rows of h entering the boundary block(s), and on a reuse step it writes them
// back into h at that step's reuse depth, because blocks before it never updated those rows.
attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void* state,
                       __nv_bfloat16* h, cudaStream_t stream);
// After the qkv multiply: the base variant's plan with `rows` and the reuse cache applied. The maker may read args.qkv,
// the norm weights and rope raw.
attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream);
// After attend(): the seam's chance to fill rows its plan left unwritten. Dense, Spark and reuse leave none.
void finish(const Settings& settings, const Position& at, const attn::Plan& plan, Resources& resources, void* state,
            __nv_bfloat16* out, cudaStream_t stream);

// Applies one option of this seam ("spark" on/off, "spark-topk", "spark-tau", "spark-warmup", "spark-min-rows",
// "step-cache", "step-cache-thresh", "step-cache-alpha", "qkv-chunk", "reuse" on/off, "reuse-blocks", "reuse-anchor",
// "reuse-schedule"); false when the key is not ours; a bad value throws naming the key.
bool set(Settings& settings, std::string_view key, std::string_view value);
// How many of a render's first steps run dense under Spark: ceil(steps * warmup), the workflow's rule.
int warmup_steps(const Settings& settings, int steps);

// The base makers, one file each.
// The dense plan's tables as `begin` uploads them: [order | inverse], each [heads, rows], ComfyUI's packed order for every head.
std::vector<std::int32_t> dense_order(const layout::Layout& layout, int heads);
attn::Plan make_dense(const Position& at, const attn::Args& args, void* state);
int spark_sparse_rows(const layout::Layout& layout);
attn::Plan make_spark(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                      ReblockCache* reblock_cache, void* state, void* scratch, cudaStream_t stream);
// Spark's row order as ComfyUI rows: the guide's and the target's video rows first (the sparse domain, sparse_rows of
// them, each segment in grid order), then every other row in ComfyUI's order. begin uploads it as engine rows.
struct SparkOrder {
  std::vector<std::int32_t> rows;
  int sparse_rows = 0;
};
SparkOrder spark_order(const layout::Layout& layout);
// Spark's tables after the dense ones in `state`: its order [heads, rows] (engine rows) and the planner's q samples.
std::size_t spark_state_bytes(const layout::Layout& layout, int heads);
std::size_t spark_scratch_bytes(const layout::Layout& layout, int heads);
void begin_spark(const layout::Layout& layout, int heads, void* state, cudaStream_t stream);
struct SparkTables {
  const std::int32_t* order = nullptr;        // [heads, rows]
  const std::int32_t* q_samples = nullptr;    // [sample_count]
  const std::int32_t* sample_slot = nullptr;  // [rows]: -1 or 0..sample_count-1
  int sparse_rows = 0, sample_count = 0;
};
SparkTables spark_tables(const layout::Layout& layout, int heads, const void* spark_state);
bool is_dense_step(const Settings& settings, const Position& at);
std::size_t dense_state_bytes(const layout::Layout& layout, int heads);
int reusable_begin_row(const layout::Layout& layout);

}  // namespace h3::plan
