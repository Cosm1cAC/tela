// The seam's dispatch: warm-up and small inputs run dense, otherwise the configured variant; reuse wraps either,
// and LCM-safe x0-space step-cache primitives support tea and damped taylor modes.
#include "plan/plan.h"

#include "core/check.h"
#include "core/config.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/ring.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::plan {

// Pinned host buffers for the two intermediate block-boundary snapshots (blocks 24 and 30) used by adaptive
// per-step reuse (0/24/30/36/36/36). Block 36 uses ReuseCache's built-in boundary buffer; device VRAM stays 1-slot (176 MiB).
struct AdaptiveBoundary {
  std::unique_ptr<Pinned> h24, h30;
  std::size_t bytes = 0;

  void prepare(std::size_t boundary_bytes, std::size_t copy_bytes) {
    bytes = copy_bytes;
    if (boundary_bytes == 0) return;
    if (!h24 || h24->size() < boundary_bytes) h24 = std::make_unique<Pinned>(boundary_bytes);
    if (!h30 || h30->size() < boundary_bytes) h30 = std::make_unique<Pinned>(boundary_bytes);
  }
};

namespace {

using parse::fail;
using parse::number;

constexpr int default_reuse_blocks = 30;
constexpr int adaptive_step1_blocks = 24;
constexpr int adaptive_step2_blocks = 30;
constexpr int adaptive_max_blocks = 36;

bool is_dense(const Settings& settings, const Position& at) {
  return settings.variant == Variant::dense || at.step < warmup_steps(settings, at.steps) || at.layout->rows < settings.min_rows;
}



}  // namespace

Resources::Resources() = default;
Resources::~Resources() = default;
Resources::Resources(Resources&&) noexcept = default;
Resources& Resources::operator=(Resources&&) noexcept = default;

// The product is taken in float, like the float setting itself, so a typed 0.2 on 5 steps is exactly 1 dense step
// (Python's double gives 1 too) and not 1.0000000149 rounded up to 2.
int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t) {
  if (settings.qkv_chunk == 0) return 0;
  if (settings.qkv_chunk > 0) return rows > settings.qkv_chunk ? settings.qkv_chunk : 0;
  return rows > 32768 ? 4096 : 0;
}

bool is_dense_step(const Settings& settings, const Position& at) { return is_dense(settings, at); }
std::size_t dense_state_bytes(const layout::Layout& layout, int heads) {
  return 2 * std::size_t(heads) * layout.rows * sizeof(std::int32_t);
}
int reusable_begin_row(const layout::Layout& layout) { return reusable_begin(layout); }

int warmup_steps(const Settings& settings, int steps) { return int(std::ceil(float(steps) * settings.warmup)); }

// Without cond/cond_audio segments (all ref2va renders), layout::regroup places guide immediately before sheet and
// ref_audio at the end of engine row order, so guide + sheet + ref_audio form one contiguous reusable tail. When cond or
// cond_audio intervenes, only layout.reusable_begin (sheet + ref_audio) is contiguous with the end.
int reusable_begin(const layout::Layout& layout) {
  int tail = layout.reusable_begin;
  bool has_cond = false;
  for (const layout::Segment& s : layout.segments)
    if (s.kind == layout::Kind::cond || s.kind == layout::Kind::cond_audio) has_cond = true;
  if (!has_cond) {
    for (const layout::Segment& s : layout.segments)
      if (s.kind == layout::Kind::ref_img && s.t > 1)
        tail = std::min(tail, int(layout.engine_row[s.begin]));
  }
  return tail;
}

int reuse_max_blocks(const Settings& settings) {
  if (settings.reuse_blocks <= 0) return 0;
  return settings.reuse_adaptive ? std::min(adaptive_max_blocks, model::block_count) : settings.reuse_blocks;
}

// Adaptive per-step ref-row reuse schedule (STEP-CACHE-SPEC.md Section 2 Mode 2):
// anchor step stores blocks [0, 36); step +1 reuses 24, step +2 reuses 30, steps +3.. reuses 36.
int reuse_blocks_for_step(const Settings& settings, int step, int) {
  if (settings.reuse_blocks <= 0 || step < settings.reuse_anchor) return 0;
  if (!settings.reuse_adaptive) return settings.reuse_blocks;
  const int rel = step - settings.reuse_anchor;
  if (rel == 0) return reuse_max_blocks(settings);
  if (rel == 1) return std::min(adaptive_step1_blocks, model::block_count);
  if (rel == 2) return std::min(adaptive_step2_blocks, model::block_count);
  return reuse_max_blocks(settings);
}

attn::Rows decide_rows(const Settings& settings, const Position& at) {
  const layout::Layout& layout = *at.layout;
  const int tail = reusable_begin(layout);
  const int depth = reuse_blocks_for_step(settings, at.step, at.steps);
  if (depth <= 0 || at.block >= depth || tail >= layout.rows || at.step < settings.reuse_anchor)
    return {layout.rows, attn::Reuse::none};
  if (at.step == settings.reuse_anchor) return {layout.rows, attn::Reuse::store};
  return {tail, attn::Reuse::load};
}

float rel_l1_distance(const float* curr, const float* prev, std::size_t count) {
  double diff = 0.0, ref = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    diff += std::abs(double(curr[i]) - double(prev[i]));
    ref += std::abs(double(prev[i]));
  }
  return float(diff / (ref + 1e-8));
}

void forecast_x0(const float* prev, const float* prev2, float* out, std::size_t count, float alpha) {
  // MMSE damped x0 forecaster for stochastic LCM (STEP-CACHE-SPEC.md Section 2 Mode 4):
  // x0_pred = (1 + alpha) * x0_{k-1} - alpha * x0_{k-2}. Default alpha = -0.15 yields 0.85 * x0_3 + 0.15 * x0_2,
  // damping negatively-correlated LCM noise (cos(Delta_k, Delta_{k-1}) ~= -0.20) instead of amplifying it.
  const double w1 = 1.0 + double(alpha);
  const double w2 = -double(alpha);
  for (std::size_t i = 0; i < count; ++i) out[i] = float(w1 * double(prev[i]) + w2 * double(prev2[i]));
}

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1, bool check_audio) {
  if (steps < 5) return false;
  if (steps >= 12) {
    // Multi-step Euler/PiFlow safety rails (e.g. 25-step base FL2VA):
    // protect 24% warmup (structure) and 20% cooldown (A/V lip-sync lock), cap consecutive skips at 2,
    // and gate both video and audio x0-space relative L1 distances against tea_threshold.
    const int warmup = int(std::lround(0.24 * steps));
    const int cooldown = int(std::lround(0.20 * steps));
    if (step < warmup || step >= steps - cooldown || consec_skips >= 2 || !have_metric) return false;
    if (settings.step_cache == StepCache::taylor && !have_prev2) return false;
    if (settings.step_cache != StepCache::tea && settings.step_cache != StepCache::taylor) return false;
    const bool v_ok = last_rel_l1 <= settings.tea_threshold;
    const bool a_ok = !check_audio || last_audio_rel_l1 <= settings.tea_threshold;
    return v_ok && a_ok;
  }
  // Hard 6-step LCM safety rails: never skip warmup steps 0..2, never skip the final step (steps - 1) which
  // performs full 50-block detail cleanup at sigma_5 = 0.333333, and never skip two consecutive steps.
  if (step < 3 || step >= steps - 1 || consec_skips > 0) return false;
  if (settings.step_cache == StepCache::tea) return have_metric && last_rel_l1 <= settings.tea_threshold;
  if (settings.step_cache == StepCache::taylor) return have_prev2 && step == steps - 2;
  return false;
}

Resources open(const Settings& settings) {
  Resources resources;
  if (settings.variant == Variant::spark) resources.reblock_cache = std::make_unique<ReblockCache>();
  if (reuse_max_blocks(settings) > 0) {
    resources.cache = std::make_unique<ReuseCache>();
    if (settings.reuse_adaptive) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
  }
  return resources;
}

void close(Resources& resources) {
  resources.cache.reset();
  resources.adaptive_boundaries.reset();
  resources.reblock_cache.reset();
  resources.step_cache = {};
}

void sync(const Resources& resources) {
  if (resources.cache) CUDA_CHECK(cudaStreamSynchronize(resources.cache->copy_stream()));
  if (resources.reblock_cache) resources.reblock_cache->sync();
}

// state: the dense tables [order | inverse], then Spark's (spark.cu) when Spark is on, then the single-slot
// reuse K/V staging buffer when reuse is on; scratch: Spark's per-call permutations. Nothing allocated per call.
std::size_t state_bytes(const Settings& settings, const layout::Layout& layout, int heads) {
  std::size_t bytes = dense_state_bytes(layout, heads) + (settings.variant == Variant::spark ? spark_state_bytes(layout, heads) : 0);
  if (reuse_max_blocks(settings) > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0) bytes = round_up(bytes, 256) + ReuseCache::slot_bytes(reusable, heads);
  }
  return bytes;
}

std::size_t scratch_bytes(const Settings& settings, const layout::Layout& layout, int heads) {
  return settings.variant == Variant::spark ? spark_scratch_bytes(layout, heads) : 0;
}

void begin(const Settings& settings, const layout::Layout& layout, int heads, Resources& resources, void* state,
           cudaStream_t stream) {
  const std::vector<std::int32_t> tables = dense_order(layout, heads);
  // The source is pageable memory: the runtime stages it before this call returns, so the vector may die here.
  CUDA_CHECK(cudaMemcpyAsync(state, tables.data(), tables.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  std::size_t used = dense_state_bytes(layout, heads);
  if (settings.variant == Variant::spark) {
    begin_spark(layout, heads, static_cast<char*>(state) + used, stream);
    if (!resources.reblock_cache) resources.reblock_cache = std::make_unique<ReblockCache>();
    resources.reblock_cache->prepare(model::block_count, spark_sparse_rows(layout), heads);
    used += spark_state_bytes(layout, heads);
  }
  const int max_blocks = reuse_max_blocks(settings);
  if (max_blocks > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0) {
      if (!resources.cache) throw std::runtime_error("plan::begin: reuse enabled without an open ReuseCache");
      resources.cache->prepare(max_blocks, reusable, heads, static_cast<char*>(state) + round_up(used, 256), stream);
      if (settings.reuse_adaptive) {
        if (!resources.adaptive_boundaries) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
        const std::size_t h_bytes = std::size_t(reusable) * model::hidden * sizeof(__nv_bfloat16);
        resources.adaptive_boundaries->prepare(ReuseCache::boundary_bytes(reusable), h_bytes);
      }
    }
  }
}

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void*, __nv_bfloat16* h,
                       cudaStream_t stream) {
  const attn::Rows rows = decide_rows(settings, at);
  const int max_blocks = reuse_max_blocks(settings);
  if (max_blocks > 0 && resources.cache != nullptr) {
    const int tail = reusable_begin(*at.layout);
    if (tail < at.layout->rows) {
      __nv_bfloat16* h_tail = h != nullptr ? h + std::size_t(tail) * model::hidden : nullptr;
      const int depth = reuse_blocks_for_step(settings, at.step, at.steps);
      if (at.step == settings.reuse_anchor) {
        if (settings.reuse_adaptive && resources.adaptive_boundaries && h_tail != nullptr) {
          // Copy intermediate boundary snapshots on compute stream so block 24/30 residual writes never race.
          if (at.block == adaptive_step1_blocks)
            CUDA_CHECK(cudaMemcpyAsync(resources.adaptive_boundaries->h24->data(), h_tail,
                                       resources.adaptive_boundaries->bytes, cudaMemcpyDeviceToHost, stream));
          else if (at.block == adaptive_step2_blocks)
            CUDA_CHECK(cudaMemcpyAsync(resources.adaptive_boundaries->h30->data(), h_tail,
                                       resources.adaptive_boundaries->bytes, cudaMemcpyDeviceToHost, stream));
        }
        if (at.block == max_blocks && h_tail != nullptr) resources.cache->store_boundary(h_tail, stream);
      } else if (at.step > settings.reuse_anchor && depth > 0) {
        if (at.block == 0) {
          resources.cache->begin_load_step(stream);
        } else if (at.block == depth && h_tail != nullptr) {
          if (settings.reuse_adaptive && depth == adaptive_step1_blocks && resources.adaptive_boundaries)
            CUDA_CHECK(cudaMemcpyAsync(h_tail, resources.adaptive_boundaries->h24->data(),
                                       resources.adaptive_boundaries->bytes, cudaMemcpyHostToDevice, stream));
          else if (settings.reuse_adaptive && depth == adaptive_step2_blocks && resources.adaptive_boundaries)
            CUDA_CHECK(cudaMemcpyAsync(h_tail, resources.adaptive_boundaries->h30->data(),
                                       resources.adaptive_boundaries->bytes, cudaMemcpyHostToDevice, stream));
          else if (depth == max_blocks)
            resources.cache->load_boundary(h_tail, stream);
        }
      }
    }
  }
  return rows;
}

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream) {
  if (rows.reuse == attn::Reuse::store) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse store without an open ReuseCache");
    const int tail = reusable_begin(*at.layout);
    __nv_bfloat16* slot = resources.cache->acquire_store(at.block, stream);
    attn::extract_reuse_kv(attn::source(args, args.rows), tail, args.rows, args.heads, slot, stream);
    resources.cache->commit_store(at.block, stream);
  } else if (rows.reuse == attn::Reuse::load) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse load without an open ReuseCache");
    const __nv_bfloat16* slot = resources.cache->acquire_load(at.block, stream);
    attn::fill_reuse_qkv(attn::source(args, rows.active_rows), rows.active_rows, args.rows, args.heads, slot,
                         const_cast<__nv_bfloat16*>(args.qkv), stream);
    resources.cache->release_load(at.block, stream, at.block + 1 < reuse_blocks_for_step(settings, at.step, at.steps));
  }
  attn::Plan plan = is_dense(settings, at)
                        ? make_dense(at, args, state)
                        : make_spark(settings, at, rows, args, resources.reblock_cache.get(),
                                     static_cast<char*>(state) + dense_state_bytes(*at.layout, args.heads), scratch,
                                     stream);
  plan.rows = rows;
  return plan;
}

void finish(const Settings&, const Position&, const attn::Plan&, Resources& resources, void*, __nv_bfloat16*,
            cudaStream_t stream) {
  // Ensure any async D2H of key_permutation from b.plan_scratch completes before later sublayers reuse the arena slot.
  if (resources.reblock_cache) resources.reblock_cache->wait_d2h(stream);
}

bool set(Settings& settings, std::string_view key, std::string_view value) {
  if (key == "spark") {
    if (value.empty() || value == "on" || value == "1") settings.variant = Variant::spark;
    else if (value == "off" || value == "0") settings.variant = Variant::dense;
    else fail(key, value, "on or off");
  } else if (key == "spark-warmup" || key == "spark_warmup") {
    const float warmup = number<float>(key, value, value);
    if (!(warmup >= 0.f && warmup <= 1.f)) fail(key, value, "must be in [0, 1]");
    settings.warmup = warmup;
  } else if (key == "spark-min-rows" || key == "spark_min_rows") {
    const int min_rows = number<int>(key, value, value);
    if (min_rows < 0) fail(key, value, "must be 0 or more");
    settings.min_rows = min_rows;
  } else if (key == "spark-topk" || key == "spark_topk") {
    const float topk = number<float>(key, value, value);
    if (!(topk > 0.f && topk < 1.f)) fail(key, value, "must be in (0, 1)");
    settings.topk = topk;
  } else if (key == "spark-tau" || key == "spark_tau") {
    // Retained for option/CLI compatibility; Spark's routed kernel uses fixed tau = 1.
    const float tau = number<float>(key, value, value);
    if (!(tau > 0.f && tau < std::numeric_limits<float>::infinity())) fail(key, value, "must be positive and finite");
    settings.tau = tau;
  } else if (key == "step-cache" || key == "step_cache") {
    if (value == "off") {
      settings.step_cache = StepCache::off;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = false;
      settings.reuse_explicit = false;
    } else if (value == "reuse") {
      settings.step_cache = StepCache::reuse;
      if (!settings.reuse_explicit) {
        settings.reuse_blocks = default_reuse_blocks;
        settings.reuse_adaptive = true;
      }
    } else if (value == "tea") {
      settings.step_cache = StepCache::tea;
      if (!settings.reuse_explicit) {
        settings.reuse_blocks = 0;
        settings.reuse_adaptive = false;
      }
    } else if (value == "taylor") {
      settings.step_cache = StepCache::taylor;
      if (!settings.reuse_explicit) {
        settings.reuse_blocks = 0;
        settings.reuse_adaptive = false;
      }
    } else if (value == "reuse+tea") {
      settings.step_cache = StepCache::tea;
      if (!settings.reuse_explicit) {
        settings.reuse_blocks = default_reuse_blocks;
        settings.reuse_adaptive = true;
      }
    } else if (value == "reuse+taylor") {
      settings.step_cache = StepCache::taylor;
      if (!settings.reuse_explicit) {
        settings.reuse_blocks = default_reuse_blocks;
        settings.reuse_adaptive = true;
      }
    } else {
      fail(key, value, "off, reuse, tea, taylor, reuse+tea or reuse+taylor");
    }
  } else if (key == "step-cache-thresh" || key == "step_cache_thresh") {
    const float thresh = number<float>(key, value, value);
    if (!(thresh > 0.f && std::isfinite(thresh))) fail(key, value, "must be positive and finite");
    settings.tea_threshold = thresh;
  } else if (key == "step-cache-alpha" || key == "step_cache_alpha") {
    const float alpha = number<float>(key, value, value);
    if (!(std::isfinite(alpha) && alpha >= -1.f && alpha <= 2.f)) fail(key, value, "must be finite and in [-1, 2]");
    settings.taylor_alpha = alpha;
  } else if (key == "qkv-chunk" || key == "qkv_chunk") {
    if (value == "auto") {
      settings.qkv_chunk = -1;
    } else if (value == "off" || value == "0" || value == "false") {
      settings.qkv_chunk = 0;
    } else {
      const int n = number<int>(key, value, value);
      if (n < 64 || (n % 64) != 0) fail(key, value, "must be auto, off, or a positive multiple of 64");
      settings.qkv_chunk = n;
    }
  } else if (key == "reuse-schedule" || key == "reuse_schedule") {
    if (value == "adaptive") {
      settings.reuse_adaptive = true;
      settings.reuse_explicit = false;
      settings.reuse_blocks = default_reuse_blocks;
      if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    } else if (value == "flat") {
      settings.reuse_adaptive = false;
      settings.reuse_explicit = true;
      settings.reuse_blocks = settings.reuse_blocks > 0 ? settings.reuse_blocks : default_reuse_blocks;
      if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    } else {
      fail(key, value, "adaptive or flat");
    }
  } else if (key == "reuse") {
    if (value.empty() || value == "on" || value == "1") {
      settings.reuse_explicit = true;
      settings.reuse_adaptive = false;
      settings.reuse_blocks = settings.reuse_blocks > 0 ? settings.reuse_blocks : default_reuse_blocks;
      if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    } else if (value == "off" || value == "0") {
      settings.reuse_explicit = false;
      settings.reuse_adaptive = false;
      settings.reuse_blocks = 0;
      if (settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
    } else {
      fail(key, value, "on or off");
    }
  } else if (key == "reuse-blocks" || key == "reuse_blocks") {
    const int reuse_blocks = number<int>(key, value, value);
    if (reuse_blocks < 0 || reuse_blocks > model::block_count)
      fail(key, value, "must be in [0, " + std::to_string(model::block_count) + "]");
    settings.reuse_blocks = reuse_blocks;
    settings.reuse_adaptive = false;
    settings.reuse_explicit = reuse_blocks > 0;
    if (reuse_blocks > 0 && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (reuse_blocks == 0 && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (key == "reuse-anchor" || key == "reuse_anchor") {
    const int reuse_anchor = number<int>(key, value, value);
    if (reuse_anchor < 0) fail(key, value, "must be 0 or more");
    settings.reuse_anchor = reuse_anchor;
  } else {
    return false;
  }
  return true;
}

}  // namespace h3::plan
