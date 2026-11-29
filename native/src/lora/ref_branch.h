// Ref-row-only double-buffered streamed branch LoRA (CodecOPSD): applies ONLY to visual reference rows [ref_begin, ref_end)
// while streaming BF16 factors from pinned host RAM (0 MiB persistent VRAM, ~51 MiB 2-slot device staging in the DiT arena).
#pragma once

#include "core/config.h"
#include "core/ring.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace h3::lora {

// Device pointers for one block's active ref-row LoRA weights inside a staging slot (null if absent, e.g. block 49 Q/O/MLP).
struct RefPair {
  const __nv_bfloat16* a = nullptr;  // [rank, cols]
  const __nv_bfloat16* b = nullptr;  // [rows, rank]
  int rows = 0, cols = 0, rank = 0;
  float scale = 0.f;
  explicit operator bool() const { return a != nullptr && b != nullptr && rank > 0; }
};

struct RefBlock {
  RefPair q, k, v, out, fc1, fc2;
  bool has_qkv() const { return bool(q) || bool(k) || bool(v); }
  bool has_mlp() const { return bool(fc1) || bool(fc2); }
};

class RefBranch {
 public:
  static std::unique_ptr<RefBranch> open(const std::filesystem::path& file, float strength = 1.f);
  ~RefBranch();
  RefBranch(const RefBranch&) = delete;
  RefBranch& operator=(const RefBranch&) = delete;

  // Device arena bytes needed for double-buffered weights + strip scratch for ref_rows visual reference rows.
  std::size_t scratch_bytes(int ref_rows) const;
  bool has_block(int block) const { return block >= 0 && block < model::block_count && blocks_[block].bytes > 0; }
  bool has_mlp(int block) const { return block >= 0 && block < model::block_count && (blocks_[block].slots[4].rank > 0 || blocks_[block].slots[5].rank > 0); }
  const std::filesystem::path& path() const { return path_; }
  float strength() const { return strength_; }
  std::size_t host_bytes() const { return pinned_ ? pinned_->size() : 0; }

  // Double-buffer acquire/release around one DiT block; scratch is Buffers::ref_branch_scratch.
  RefBlock acquire(int block, void* scratch, cudaStream_t compute);
  void release(int block, cudaStream_t compute);
  void sync() const;

  // Reference-row-only linear additions (never touch rows outside [ref_begin, ref_end)).
  // add_qkv: computes norm1 ONLY on [ref_begin, ref_end) (no residual) and accumulates Q/K/V LoRAs into qkv[ref_begin:ref_end].
  void add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
               __nv_bfloat16* qkv, void* scratch, cudaStream_t stream) const;
  // add_out: accumulates attn.to_out LoRA from attn[ref_begin:ref_end] into y[ref_begin:ref_end].
  void add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
               __nv_bfloat16* y, void* scratch, cudaStream_t stream) const;
  // add_fc1: for MLP chunk [chunk_begin, chunk_begin + chunk_rows), computes norm2 (without residual, since quantize_norm
  // already applied it to h) on the intersection with [ref_begin, ref_end) and accumulates into fc1_chunk.
  void add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin, int chunk_rows,
               int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch, cudaStream_t stream) const;
  // add_fc2: computes SwiGLU of fc1_chunk on the intersection with [ref_begin, ref_end) and accumulates into y_chunk.
  void add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
               int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream) const;

 private:
  RefBranch() = default;

  struct SlotMeta {
    std::size_t a_off = 0, b_off = 0;
    int rows = 0, cols = 0, rank = 0;
    float scale = 0.f;
  };
  struct BlockMeta {
    std::size_t host_off = 0;
    std::size_t bytes = 0;
    std::array<SlotMeta, 6> slots{};  // 0:q, 1:k, 2:v, 3:out, 4:fc1, 5:fc2
  };

  void start_prefetch(int first_block, std::byte* ring_base, cudaStream_t compute);
  void issue_copy(int block, int slot_idx, std::byte* ring_base);

  std::filesystem::path path_;
  float strength_ = 1.f;
  std::unique_ptr<Pinned> pinned_;
  std::array<BlockMeta, model::block_count> blocks_{};
  std::size_t slot_bytes_ = 0;
  int max_rank_ = 0;

  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t copied_[2] = {nullptr, nullptr};
  cudaEvent_t freed_[2] = {nullptr, nullptr};
  cudaEvent_t start_ev_ = nullptr;
  std::byte* ring_base_ = nullptr;
  int prefetched_[2] = {-1, -1};
};

}  // namespace h3::lora
