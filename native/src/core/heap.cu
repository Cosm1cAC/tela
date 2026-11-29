// Engine-lifetime device memory: reserve, map, park, restore.
#include "core/heap.h"

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include "core/check.h"
#include "core/math.h"

namespace h3 {
namespace {

void check_driver(CUresult result, const char* what) {
  if (result == CUDA_SUCCESS) return;
  const char* name = "unknown error";
  cuGetErrorName(result, &name);
  throw std::runtime_error(std::string("Heap: ") + what + " failed: " + name);
}

CUmemAllocationProp device_prop(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

// [Agent] Physical pages for `size` bytes mapped read-write at `address`. If any step fails the pages made so far are
// given back, so a failed call leaves the range exactly as it was.
CUmemGenericAllocationHandle map_pages(std::uintptr_t address, std::size_t size, int device) {
  const CUmemAllocationProp prop = device_prop(device);
  CUmemGenericAllocationHandle handle = 0;
  check_driver(cuMemCreate(&handle, size, &prop, 0), "physical allocation");
  CUresult result = cuMemMap(CUdeviceptr(address), size, 0, handle, 0);
  if (result != CUDA_SUCCESS) {
    cuMemRelease(handle);
    check_driver(result, "map");
  }
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  result = cuMemSetAccess(CUdeviceptr(address), size, &access, 1);
  if (result != CUDA_SUCCESS) {
    cuMemUnmap(CUdeviceptr(address), size);
    cuMemRelease(handle);
    check_driver(result, "access");
  }
  return handle;
}

// [Agent] Pieces sit back to back from `base`, so each one's address is the sum of the sizes before it. Waiting for the
// device first means no kernel is still reading what is unmapped.
void unmap_pages(std::uintptr_t base, std::vector<unsigned long long>& handles, const std::vector<std::size_t>& sizes) {
  if (handles.empty()) return;
  cudaDeviceSynchronize();
  std::size_t at = 0;
  for (std::size_t i = 0; i < handles.size(); ++i) {
    cuMemUnmap(CUdeviceptr(base + at), sizes[i]);
    cuMemRelease(CUmemGenericAllocationHandle(handles[i]));
    at += sizes[i];
  }
  handles.clear();
}

}  // namespace

Heap::~Heap() {
  reset();
  if (base_ != 0) cuMemAddressFree(CUdeviceptr(base_), reserved_);
}

void Heap::ensure_reserved() {
  if (base_ != 0) return;
  CUDA_CHECK(cudaGetDevice(&device_));
  const CUmemAllocationProp prop = device_prop(device_);
  check_driver(cuMemGetAllocationGranularity(&granularity_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  // [Agent] Virtual address space only (zero physical VRAM until mapped): reserve at least 48 GiB so 8/12/16 GB GPUs
  // can assign contiguous VAs to host-backed weight tails (up to 39 GiB BF16) for Ring pointer rebasing.
  constexpr std::size_t min_va = std::size_t(48) << 30;
  reserved_ = round_up(std::max(total, min_va), granularity_);
  CUdeviceptr address = 0;
  check_driver(cuMemAddressReserve(&address, reserved_, granularity_, 0, 0), "address reserve");
  base_ = std::uintptr_t(address);
}

// [Agent] Back host_ with 2 MiB-aligned hugepage Pinned memory rather than cudaMallocHost: avoids 4 KiB page-table
// fragmentation (which stalls kcompactd when text_encoder opens 24 GiB Pinned) and eliminates PCIe IOTLB thrashing.
void Heap::ensure_host(std::size_t bytes) {
  if (host_ && bytes <= host_->size()) return;
  auto next = std::make_unique<Pinned>(bytes);
  if (host_) {
    if (host_valid_ && used_ > 0) {
      std::memcpy(next->data(), host_->data(), used_);
    } else if (tail_start_ < used_) {
      std::memcpy(next->data() + tail_start_, host_->data() + tail_start_, used_ - tail_start_);
    }
  }
  host_ = std::move(next);
}

void Heap::reserve_host(std::size_t bytes) {
  if (bytes > 0) ensure_host(bytes);
}

void* Heap::alloc(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap: alloc while parked or partially unmapped");
  ensure_reserved();
  // Align the address itself, not just the offset, so an alignment above the granularity still holds.
  const std::size_t offset = round_up(base_ + used_, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  if (end > mapped_) {
    const std::size_t size = round_up(end - mapped_, granularity_);
    handles_.push_back(map_pages(base_ + mapped_, size, device_));
    sizes_.push_back(size);
    mapped_ += size;
    virtual_mapped_ += size;
  }
  used_ = end;
  host_valid_ = false;
  return reinterpret_cast<void*>(base_ + offset);
}

// [Agent] Advances VA offsets and VMM chunk records without mapping physical GPU pages, backing [tail_start_, used_)
// directly in hugepage pinned host memory so low-VRAM loads never touch GPU memory for streamed blocks.
void* Heap::alloc_unmapped(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_) throw std::logic_error("Heap: alloc_unmapped while parked");
  ensure_reserved();
  if (tail_start_ == k_no_tail) {
    if (handles_.size() < sizes_.size()) throw std::logic_error("Heap: alloc_unmapped on partially unmapped heap");
    used_ = mapped_;
    tail_start_ = mapped_;
  }
  const std::size_t offset = round_up(base_ + used_, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  if (end > virtual_mapped_) {
    const std::size_t size = round_up(end - virtual_mapped_, granularity_);
    sizes_.push_back(size);
    virtual_mapped_ += size;
  }
  ensure_host(end);
  used_ = end;
  return reinterpret_cast<void*>(base_ + offset);
}

void Heap::align_granularity() {
  if (is_parked_) throw std::logic_error("Heap: align_granularity while parked");
  if (handles_.size() < sizes_.size() && tail_start_ == k_no_tail)
    throw std::logic_error("Heap: align_granularity while partially unmapped");
  if (used_ == 0) return;
  // [Agent] Every alloc/alloc_unmapped records chunks in multiples of granularity_, so setting used_ = virtual_mapped_
  // guarantees the next block starts a fresh VMM chunk at an exact index boundary in handles_/sizes_.
  used_ = virtual_mapped_;
  if (tail_start_ == k_no_tail) host_valid_ = false;
}

void Heap::reset() {
  unmap_pages(base_, handles_, sizes_);
  handles_.clear(), sizes_.clear();
  mapped_ = virtual_mapped_ = used_ = 0;
  tail_start_ = k_no_tail;
  is_parked_ = false;
  host_valid_ = false;
}

const std::byte* Heap::host_at(std::size_t offset) const {
  if (!host_ || offset > used_ || (!host_valid_ && offset < tail_start_))
    throw std::logic_error("Heap: host_at requires a valid host snapshot");
  return host_->data() + offset;
}

std::byte* Heap::host_mut_at(std::size_t offset) {
  if (!host_ || offset > host_->size() || offset < tail_start_)
    throw std::logic_error("Heap: host_mut_at requires an offset inside the unmapped host tail");
  return host_->data() + offset;
}

// [Agent] Maps or unmaps whole tail VMM chunks so [0, keep_bytes) stays resident at its original virtual addresses.
// Snapshots [0, mapped_) to pinned host RAM once on the first unmap (preserving any direct-to-host tail already in host_);
// subsequent parks/shrinks skip D2H completely.
void Heap::set_resident(std::size_t keep_bytes, cudaStream_t stream) {
  if (used_ == 0) {
    is_parked_ = false;
    return;
  }
  const std::size_t target = std::min(used_, keep_bytes);
  std::size_t keep_chunks = 0, target_mapped = 0;
  while (keep_chunks < sizes_.size() && target_mapped < target) target_mapped += sizes_[keep_chunks++];
  const std::size_t cur = handles_.size();
  if (cur == keep_chunks) {
    is_parked_ = (mapped_ == 0 && used_ > 0);
    return;
  }
  if (keep_chunks < cur) {
    if (!host_valid_) {
      if (cur < sizes_.size() && tail_start_ > mapped_)
        throw std::logic_error("Heap: cannot snapshot partially unmapped heap");
      ensure_host(used_);
      const std::size_t snap_bytes = std::min(mapped_, used_);
      if (snap_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host_->data(), reinterpret_cast<void*>(base_), snap_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      host_valid_ = true;
    }
    cudaDeviceSynchronize();
    std::size_t at = target_mapped;
    for (std::size_t i = keep_chunks; i < cur; ++i) {
      cuMemUnmap(CUdeviceptr(base_ + at), sizes_[i]);
      cuMemRelease(CUmemGenericAllocationHandle(handles_[i]));
      at += sizes_[i];
    }
    handles_.resize(keep_chunks);
    mapped_ = target_mapped;
  } else {
    const std::size_t old_mapped = mapped_;
    if (!host_ || (!host_valid_ && old_mapped < tail_start_))
      throw std::logic_error("Heap: cannot restore without a valid host snapshot");
    std::size_t at = old_mapped;
    try {
      for (std::size_t i = cur; i < keep_chunks; ++i) {
        handles_.push_back(map_pages(base_ + at, sizes_[i], device_));
        at += sizes_[i];
      }
    } catch (...) {
      std::size_t undo = old_mapped;
      for (std::size_t i = cur; i < handles_.size(); ++i) {
        cuMemUnmap(CUdeviceptr(base_ + undo), sizes_[i]);
        cuMemRelease(CUmemGenericAllocationHandle(handles_[i]));
        undo += sizes_[i];
      }
      handles_.resize(cur);
      throw;
    }
    mapped_ = at;
    const std::size_t copy_end = std::min(mapped_, used_);
    if (copy_end > old_mapped) {
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + old_mapped),
                                 host_->data() + old_mapped, copy_end - old_mapped,
                                 cudaMemcpyHostToDevice, stream));
    }
  }
  is_parked_ = (mapped_ == 0 && used_ > 0);
}

void Heap::park(cudaStream_t stream) { set_resident(0, stream); }

void Heap::restore(cudaStream_t stream) { set_resident(used_, stream); }

}  // namespace h3
