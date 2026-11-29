// The text encoder's weights in host memory (pinned when RAM allows, pageable fallback otherwise) and its pieces for
// core/ring.h: vision V0..V{k-1} (3 pieces for INT8, 5 balanced pieces for W4), then layers 0-49, with typed slot views.
#pragma once

#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/text/config.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace h3::text_encoder {

inline constexpr int slots = 3;
inline constexpr int vision_pieces = 3;
inline constexpr int vision_pieces_w4 = 5;
inline constexpr int pieces = vision_pieces + layers;
inline constexpr int w4_group = 32;

enum class WeightPrecision : std::uint8_t { int8, int4 };

// [Agent] 2 MiB-aligned anonymous host mapping without cudaHostRegister: used when pinning the full checkpoint would
// exceed 60% of physical RAM (16-32 GB desktops), paired with a small reusable pinned bounce buffer during streaming.
class Pageable {
 public:
  explicit Pageable(std::size_t bytes);
  ~Pageable();
  Pageable(const Pageable&) = delete;
  Pageable& operator=(const Pageable&) = delete;
  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

// The host copy of every piece's tensors (25.6 GB INT8 or 14.9 GB W4, filled once at open) and the copies list into it.
struct Host {
  std::unique_ptr<Pinned> region;
  std::unique_ptr<Pageable> pageable;
  Pieces pieces;
  WeightPrecision precision = WeightPrecision::int8;
  int vision_piece_count = vision_pieces;

  bool is_pinned() const { return region != nullptr; }
  std::byte* data() const { return region ? region->data() : pageable ? pageable->data() : nullptr; }
  std::size_t size() const { return region ? region->size() : pageable ? pageable->size() : 0; }
};

struct Layer {
  linear::Weight qkv, o, gate_up, down;  // Format::int8
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

// [Agent] Group-32 asymmetric uint4 [0..15] view of a ConvRot INT8 linear: 16 nibble bytes + 2 param bytes
// ({int8 lo, uint8 span}) per 32 weights (4.50 bits/param = 274 MB/layer vs 488 MB INT8), unpacked to INT8 in VRAM.
struct W4Linear {
  const std::uint8_t* codes = nullptr;    // [rows, cols / 2]
  const std::uint16_t* params = nullptr;  // [rows, cols / w4_group]: low byte = int8 lo, high byte = uint8 span
  float* scale = nullptr;                 // [rows] original ConvRot per-row FP32 scale
  int rows = 0, cols = 0;
};

struct LayerW4 {
  W4Linear qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct VisionBlock {
  linear::Weight qkv, proj, fc1, fc2;  // Format::bf16, each with its bias
  const __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr, *norm2_w = nullptr, *norm2_b = nullptr;
};
struct Merger {
  linear::Weight fc1, fc2;  // Format::bf16 with bias
  const __nv_bfloat16 *norm_w = nullptr, *norm_b = nullptr;
};
struct Vision {
  linear::Weight patch;
  const __nv_bfloat16* pos = nullptr;
  VisionBlock blocks[vision_blocks];
  Merger deepstack[3], merger;
};

Host load(const Safetensors& checkpoint);
Host load_w4(const Safetensors& checkpoint, const std::filesystem::path& checkpoint_path = {});
Layer layer_at(const std::byte* slot);
LayerW4 layer_w4_at(const std::byte* slot);
Vision vision_at(std::span<const std::byte* const> slot_ptrs);
Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2);

}  // namespace h3::text_encoder
