// Reference-row K/V cache: pinned host store (h3::Pinned), single-slot device staging buffer, copy stream and events.
#include "plan/cache.h"

#include "core/check.h"
#include "core/config.h"
#include "core/math.h"

#include <stdexcept>
#include <string>

namespace h3::plan {

namespace {
std::size_t raw_kv_bytes(int reusable_rows, int heads) {
  return 2 * std::size_t(reusable_rows) * std::size_t(heads) * model::head_dim * sizeof(__nv_bfloat16);
}
}  // namespace

ReuseCache::ReuseCache() {
  try {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&step_sync_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&h_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&h_done_, cudaEventDisableTiming));
  } catch (...) {
    if (ready_) cudaEventDestroy(ready_);
    if (done_) cudaEventDestroy(done_);
    if (step_sync_) cudaEventDestroy(step_sync_);
    if (h_ready_) cudaEventDestroy(h_ready_);
    if (h_done_) cudaEventDestroy(h_done_);
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

ReuseCache::~ReuseCache() {
  if (copy_) cudaStreamSynchronize(copy_);
  if (ready_) cudaEventDestroy(ready_);
  if (done_) cudaEventDestroy(done_);
  if (step_sync_) cudaEventDestroy(step_sync_);
  if (h_ready_) cudaEventDestroy(h_ready_);
  if (h_done_) cudaEventDestroy(h_done_);
  if (copy_) cudaStreamDestroy(copy_);
}

std::size_t ReuseCache::slot_bytes(int reusable_rows, int heads) {
  if (reusable_rows <= 0 || heads <= 0) return 0;
  return round_up(raw_kv_bytes(reusable_rows, heads), 256);
}

// [Agent] One device staging slot suffices for full overlap: fill_reuse_qkv consumes the slot before attention starts,
// releasing it so H2D(block + 1) hides behind the rest of the block's compute while halving VRAM vs a 2-slot ring.

std::size_t ReuseCache::boundary_bytes(int reusable_rows) {
  if (reusable_rows <= 0) return 0;
  return round_up(std::size_t(reusable_rows) * model::hidden * sizeof(__nv_bfloat16), 256);
}

void ReuseCache::prepare(int blocks, int reusable_rows, int heads, void* ring_device, cudaStream_t compute) {
  if (blocks <= 0 || reusable_rows <= 0 || heads <= 0) {
    blocks_ = 0;
    slot_ = nullptr;
    return;
  }
  if (!ring_device) throw std::runtime_error("reuse cache: null device staging buffer");
  copy_bytes_ = raw_kv_bytes(reusable_rows, heads);
  slot_bytes_ = slot_bytes(reusable_rows, heads);
  h_bytes_ = std::size_t(reusable_rows) * model::hidden * sizeof(__nv_bfloat16);
  const std::size_t need = std::size_t(blocks) * slot_bytes_ + boundary_bytes(reusable_rows);
  if (!pinned_ || pinned_->size() < need) {
    CUDA_CHECK(cudaStreamSynchronize(copy_));
    pinned_ = std::make_unique<Pinned>(need);
  }
  blocks_ = blocks;
  slot_ = static_cast<std::byte*>(ring_device);
  CUDA_CHECK(cudaEventRecord(step_sync_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, step_sync_));
}

__nv_bfloat16* ReuseCache::acquire_store(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: store block " + std::to_string(block) + " out of range");
  if (block >= 1) CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
  return reinterpret_cast<__nv_bfloat16*>(slot_);
}

void ReuseCache::commit_store(int block, cudaStream_t compute) {
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
  CUDA_CHECK(cudaMemcpyAsync(host_slot(block), slot_, copy_bytes_, cudaMemcpyDeviceToHost, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
}

void ReuseCache::store_boundary(const __nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  CUDA_CHECK(cudaEventRecord(h_ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, h_ready_));
  CUDA_CHECK(cudaMemcpyAsync(host_h(), h_tail, h_bytes_, cudaMemcpyDeviceToHost, copy_));
  CUDA_CHECK(cudaEventRecord(h_done_, copy_));
}

void ReuseCache::load_boundary(__nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  CUDA_CHECK(cudaStreamWaitEvent(compute, h_done_));
  CUDA_CHECK(cudaMemcpyAsync(h_tail, host_h(), h_bytes_, cudaMemcpyHostToDevice, compute));
}

void ReuseCache::issue_prefetch(int block) {
  CUDA_CHECK(cudaMemcpyAsync(slot_, host_slot(block), copy_bytes_, cudaMemcpyHostToDevice, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
}

void ReuseCache::begin_load_step(cudaStream_t compute) {
  if (blocks_ <= 0) return;
  // [Agent] Wait for `compute` to finish any prior use of `slot_`; `copy_` is FIFO, so every anchor-step D2H has
  // already landed in host memory before prefetch(0) reads host_slot(0).
  CUDA_CHECK(cudaEventRecord(step_sync_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, step_sync_));
  issue_prefetch(0);
}

const __nv_bfloat16* ReuseCache::acquire_load(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: load block " + std::to_string(block) + " out of range");
  CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
  return reinterpret_cast<const __nv_bfloat16*>(slot_);
}

void ReuseCache::release_load(int block, cudaStream_t compute, bool prefetch_next) {
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  if (prefetch_next && block + 1 < blocks_) {
    CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
    issue_prefetch(block + 1);
  }
}


ReblockCache::ReblockCache() {
  try {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_, cudaEventDisableTiming));
  } catch (...) {
    if (ready_) cudaEventDestroy(ready_);
    if (done_) cudaEventDestroy(done_);
    if (d2h_done_) cudaEventDestroy(d2h_done_);
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

ReblockCache::~ReblockCache() {
  if (copy_) cudaStreamSynchronize(copy_);
  if (dev_stage_) cudaFree(dev_stage_);
  if (ready_) cudaEventDestroy(ready_);
  if (done_) cudaEventDestroy(done_);
  if (d2h_done_) cudaEventDestroy(d2h_done_);
  if (copy_) cudaStreamDestroy(copy_);
}

void ReblockCache::prepare(int blocks, int sparse, int heads, bool use_stage) {
  CUDA_CHECK(cudaStreamSynchronize(copy_));
  perm_bytes_ = std::size_t(heads) * sparse * sizeof(std::int32_t);
  slot_stride_ = round_up(perm_bytes_, 256);
  const std::size_t need = std::size_t(blocks) * slot_stride_;
  if (need > 0 && (!pinned_ || pinned_->size() < need)) pinned_ = std::make_unique<Pinned>(need);
  if (!use_stage) {
    if (dev_stage_) {
      cudaFree(dev_stage_);
      dev_stage_ = nullptr;
      dev_stage_bytes_ = 0;
    }
  } else if (perm_bytes_ > dev_stage_bytes_) {
    if (dev_stage_) {
      cudaFree(dev_stage_);
      dev_stage_ = nullptr;
      dev_stage_bytes_ = 0;
    }
    if (cudaMalloc(&dev_stage_, perm_bytes_) == cudaSuccess) {
      dev_stage_bytes_ = perm_bytes_;
    } else {
      cudaGetLastError();  // graceful fallback to direct compute-stream H2D if VRAM is completely tight
    }
  }
  blocks_ = blocks;
  sparse_ = sparse;
  heads_ = heads;
  cached_step_.assign(blocks, -1);
  prefetched_block_ = -1;
  d2h_pending_ = false;
}

void ReblockCache::wait_d2h(cudaStream_t compute) {
  if (d2h_pending_) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, d2h_done_));
    d2h_pending_ = false;
  }
}

bool ReblockCache::can_reuse(int block, int step, int sparse, int heads) const {
  return sparse == sparse_ && heads == heads_ && block >= 0 && block < int(cached_step_.size()) &&
         cached_step_[block] == step - 1;
}

void ReblockCache::issue_prefetch_unlocked(int block) {
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_, slot(block), perm_bytes_, cudaMemcpyHostToDevice, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
  prefetched_block_ = block;
}

void ReblockCache::store_async(int block, int step, const std::int32_t* dev_perm, cudaStream_t compute) {
  if (block < 0 || block >= int(cached_step_.size()) || perm_bytes_ == 0) return;
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
  CUDA_CHECK(cudaMemcpyAsync(slot(block), dev_perm, perm_bytes_, cudaMemcpyDeviceToHost, copy_));
  cached_step_[block] = step;
  prefetched_block_ = -1;
  CUDA_CHECK(cudaEventRecord(d2h_done_, copy_));
  d2h_pending_ = true;
  // [Agent] On the last block of an even Spark step, immediately prefetch block 0's permutation into dev_stage_
  // on copy_ (FIFO after D2H) so even block 0 of the next odd Spark step starts with zero H2D bubble.
  if (dev_stage_ && block == blocks_ - 1 && blocks_ > 0 && cached_step_[0] == step) {
    issue_prefetch_unlocked(0);
  }
}

void ReblockCache::load_async(int block, int step, std::int32_t* dev_perm, cudaStream_t compute) {
  if (dev_stage_ && prefetched_block_ == block) {
    // [Agent] H2D into dev_stage_ already overlapped behind the previous block's attend+MLP+QKV; fast D2D copy (~6 us).
    CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, dev_stage_, perm_bytes_, cudaMemcpyDeviceToDevice, compute));
    prefetched_block_ = -1;
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, slot(block), perm_bytes_, cudaMemcpyHostToDevice, compute));
  }
  if (dev_stage_ && step >= 0 && block + 1 < blocks_ && can_reuse(block + 1, step, sparse_, heads_)) {
    CUDA_CHECK(cudaEventRecord(ready_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
    issue_prefetch_unlocked(block + 1);
  }
}

void ReblockCache::load_async(int block, std::int32_t* dev_perm, cudaStream_t compute) {
  load_async(block, -1, dev_perm, compute);
}

void ReblockCache::sync() const {
  if (copy_) CUDA_CHECK(cudaStreamSynchronize(copy_));
}

}  // namespace h3::plan
