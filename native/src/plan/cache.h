// Reference-row K/V cache: one pinned host arena (h3::Pinned), a single-slot device staging buffer inside plan_state,
// a non-blocking copy stream, and CUDA events so D2H stores and H2D prefetches overlap compute.
#pragma once

#include "core/ring.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace h3::plan {

class ReuseCache {
 public:
  ReuseCache();
  ~ReuseCache();
  ReuseCache(const ReuseCache&) = delete;
  ReuseCache& operator=(const ReuseCache&) = delete;

  // Aligned single-block K/V tail size (also the single-slot device staging size) and block-boundary h size.
  static std::size_t slot_bytes(int reusable_rows, int heads);
  static std::size_t boundary_bytes(int reusable_rows);

  // Sizes/grows the pinned host buffer before a render (never inside the step loop) and binds the device slot.
  void prepare(int blocks, int reusable_rows, int heads, void* slot_device, cudaStream_t compute);

  // Anchor step: wait for the slot to finish any earlier D2H, then commit async D2H after extract_reuse_kv.
  __nv_bfloat16* acquire_store(int block, cudaStream_t compute);
  void commit_store(int block, cudaStream_t compute);

  // Block-boundary hidden state at block == reuse_blocks: store on anchor step, restore on reuse steps.
  void store_boundary(const __nv_bfloat16* h_tail, cudaStream_t compute);
  void load_boundary(__nv_bfloat16* h_tail, cudaStream_t compute);

  // Reuse step: prefetch block 0 at step start, wait before reading slot, release slot and prefetch block + 1.
  void begin_load_step(cudaStream_t compute);
  const __nv_bfloat16* acquire_load(int block, cudaStream_t compute);
  void release_load(int block, cudaStream_t compute, bool prefetch_next = true);

  std::size_t host_bytes() const { return pinned_ ? pinned_->size() : 0; }
  cudaStream_t copy_stream() const { return copy_; }
  std::size_t copy_bytes() const { return copy_bytes_; }

 private:
  std::unique_ptr<Pinned> pinned_;
  cudaStream_t copy_ = nullptr;
  cudaEvent_t ready_ = nullptr;      // compute -> copy: slot written (store) or consumed (load)
  cudaEvent_t done_ = nullptr;       // copy -> compute: slot D2H finished (store) or H2D finished (load)
  cudaEvent_t step_sync_ = nullptr;  // compute -> copy: render/step boundary before copy touches slot
  cudaEvent_t h_ready_ = nullptr;    // compute -> copy: boundary h ready for D2H
  cudaEvent_t h_done_ = nullptr;     // copy -> compute: boundary h D2H finished
  std::byte* slot_ = nullptr;
  int blocks_ = 0;
  std::size_t slot_bytes_ = 0, copy_bytes_ = 0, h_bytes_ = 0;

  std::byte* host_slot(int block) const { return pinned_->data() + std::size_t(block) * slot_bytes_; }
  std::byte* host_h() const { return pinned_->data() + std::size_t(blocks_) * slot_bytes_; }
  void issue_prefetch(int block);
};


// Pinned-host cross-step cache for Spark reblock permutations (1 ~5.8 MiB device staging slot): even Spark steps compute
// reblock() and async-D2H key_permutation behind attend(); odd Spark steps restore it via H2D, halving reblock cost.
class ReblockCache {
 public:
  ReblockCache();
  ~ReblockCache();
  ReblockCache(const ReblockCache&) = delete;
  ReblockCache& operator=(const ReblockCache&) = delete;

  void prepare(int blocks, int sparse, int heads, bool use_stage = true);
  void wait_d2h(cudaStream_t compute);
  bool can_reuse(int block, int step, int sparse, int heads) const;
  void store_async(int block, int step, const std::int32_t* dev_perm, cudaStream_t compute);
  void load_async(int block, std::int32_t* dev_perm, cudaStream_t compute);
  void load_async(int block, int step, std::int32_t* dev_perm, cudaStream_t compute);
  void sync() const;

 private:
  void* slot(int block) const { return pinned_->data() + std::size_t(block) * slot_stride_; }
  void issue_prefetch_unlocked(int block);

  std::unique_ptr<Pinned> pinned_;
  std::vector<int> cached_step_;
  std::int32_t* dev_stage_ = nullptr;  // 1-slot device staging buffer (~5.8 MiB) for async H2D prefetch behind compute
  std::size_t dev_stage_bytes_ = 0;
  cudaStream_t copy_ = nullptr;
  cudaEvent_t ready_ = nullptr;
  cudaEvent_t done_ = nullptr;
  cudaEvent_t d2h_done_ = nullptr;
  std::size_t perm_bytes_ = 0, slot_stride_ = 0;
  int blocks_ = 0, sparse_ = 0, heads_ = 0;
  int prefetched_block_ = -1;
  bool d2h_pending_ = false;
};

}  // namespace h3::plan
