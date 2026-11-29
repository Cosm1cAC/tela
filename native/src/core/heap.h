// Device memory that lives as long as the engine: one CUDA virtual-address range filled back to back, parked to pinned
// host memory and restored at the same addresses.
#pragma once

#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace h3 {

// [Agent] One reserved range backed by physical memory 2 MiB at a time (CUDA virtual memory management), as ingine's
// DeviceHeap: no per-tensor cudaMalloc rounding, nothing freed one by one. Because everything lives in this one range,
// park() is one copy of the used bytes to the host plus releasing the physical pages, and restore() maps new pages at the
// same addresses, so every pointer handed out stays valid and nothing is rebuilt. A second Heap is a second, separately
// resettable range (the branch LoRAs' factors, reset when the branch list changes).
class Heap {
 public:
  Heap() = default;
  ~Heap();
  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;

  void* alloc(std::size_t bytes, std::size_t align = 256);  // contents undefined, like cudaMalloc
  void* alloc_unmapped(std::size_t bytes, std::size_t align = 256);  // reserves VA + pinned host tail without mapping VRAM
  void reserve_host(std::size_t bytes);  // pre-allocates hugepage pinned host backing to avoid growth copies
  void align_granularity();  // pads used() up to the current VMM chunk boundary so the next alloc starts a fresh chunk
  void reset();  // unmaps and releases every piece; the range is empty again (used() == 0)
  void set_resident(std::size_t keep_bytes, cudaStream_t stream);  // keeps [0, keep_bytes) mapped, snapshots host once
  void park(cudaStream_t stream);
  void restore(cudaStream_t stream);
  std::size_t used() const { return used_; }
  std::size_t mapped() const { return mapped_; }
  std::size_t granularity() const { return granularity_; }
  std::uintptr_t base_address() const { return base_; }
  const std::byte* host_at(std::size_t offset) const;
  std::byte* host_mut_at(std::size_t offset);
  bool is_parked() const { return is_parked_; }

 private:
  static constexpr std::size_t k_no_tail = std::numeric_limits<std::size_t>::max();
  void ensure_reserved();
  void ensure_host(std::size_t bytes);

  std::uintptr_t base_ = 0;
  std::size_t reserved_ = 0, mapped_ = 0, virtual_mapped_ = 0, used_ = 0, granularity_ = 0;
  std::size_t tail_start_ = k_no_tail;  // [tail_start_, used_) is populated directly in pinned host RAM
  int device_ = 0;
  std::vector<unsigned long long> handles_;  // CUmemGenericAllocationHandle per mapped piece
  std::vector<std::size_t> sizes_;
  std::unique_ptr<Pinned> host_;             // 2 MiB hugepage pinned host backing for park/stream
  bool is_parked_ = false;
  bool host_valid_ = false;
};

}  // namespace h3
