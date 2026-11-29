// Weights held in pinned host memory for the engine's lifetime and streamed into a ring of equal device slots on a copy
// stream, one piece at a time in the order a model uses them. The text encoder (vision groups, then 50 layers) and the
// video decoder (its layers) each build their pieces and their typed views over a slot; this file only moves bytes.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace h3 {

// One copy of a piece: `bytes` from `host` (inside the pinned region) to `offset` inside the slot.
struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
};

// [Agent] One 2 MiB-aligned anonymous region, hugepage-advised and registered with CUDA: pinned copies run at full
// PCIe link bandwidth (more than 2x pageable memory), and registering a file mapping in place is unsupported here, so
// weights are copied in once at open.
class Pinned {
 public:
  explicit Pinned(std::size_t bytes);
  ~Pinned();
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

// What a model hands the ring: per piece its copies, and the slot size (its largest piece).
struct Pieces {
  std::vector<std::vector<Copy>> copies;
  std::size_t slot_bytes = 0;
};

// [Agent] Piece p lives in slot p % slots. The copy stream runs ahead by itself: the first `slots` pieces are enqueued
// at once, and piece q as soon as release(q - slots) has recorded on the compute stream that its slot is free (the copy
// waits for that event). acquire(p) makes the compute stream wait for p's copy; pieces are released in order, and
// acquiring a piece whose slot is still held throws. The link stays busy whenever a slot is free.
class Ring {
 public:
  Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute);  // device: slots * pieces.slot_bytes
  ~Ring();
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  const std::byte* slot(int piece) const { return device_ + std::size_t(piece % slots_) * pieces_.slot_bytes; }  // no wait
  void prefetch() { issue(); }
  const std::byte* acquire(int piece);
  void release(int piece);

 private:
  const Pieces& pieces_;
  int slots_;
  std::byte* device_;
  cudaStream_t compute_, copy_ = nullptr;
  std::vector<cudaEvent_t> copied_, freed_;
  int issued_ = 0, released_ = 0;
  void issue();
};

}  // namespace h3
