// Internal load state and helpers shared between weights.cpp and weights_w4a4.cpp.
#pragma once

#include "models/dit/model.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace h3::model::detail {

inline constexpr std::string_view root = "model.diffusion_model.";

class PinnedUploader;

struct Load {
  const std::filesystem::path& path;
  const Safetensors& file;
  const lora::Stack& stack;
  Heap& heap;
  cudaStream_t stream;
  PinnedUploader* uploader = nullptr;
  std::string_view root = detail::root;
  const std::filesystem::path* overlay_path = nullptr;
  const Safetensors* overlay = nullptr;
  std::string_view overlay_root = "";
  mutable std::size_t overlay_hits = 0;
  float* values = nullptr;   // load scratch: one linear's values in FP32
  void* stage = nullptr;     // load scratch: a stored linear that is folded or converted, before it becomes FP32
  void* factors = nullptr;   // load scratch: the fold LoRA factors of one linear
  // [Agent] When loading an unmapped tail block i >= R, block_stage points to a single-block GPU staging buffer while
  // heap.alloc_unmapped() reserves virtual addresses + pinned host tail without mapping physical GPU pages.
  std::byte* block_stage = nullptr;
  std::size_t block_base_offset = 0;
  std::size_t block_stage_bytes = 0;

  void* alloc(std::size_t bytes, std::size_t align = 256) const {
    if (!block_stage) return heap.alloc(bytes, align);
    void* va = heap.alloc_unmapped(bytes, align);
    const std::size_t intra = std::uintptr_t(va) - (heap.base_address() + block_base_offset);
    if (intra + bytes > block_stage_bytes)
      throw std::runtime_error("model::load: unmapped block exceeds single-block staging buffer");
    return block_stage + intra;
  }
};

struct ResolvedTensor {
  const Safetensors* file = nullptr;
  const std::filesystem::path* path = nullptr;
  std::string name;
};

std::string_view detect_root(const Safetensors& file);
std::string_view detect_overlay_root(const Safetensors& file);
std::string strip_diffusion_prefix(std::string_view key);
ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit = true);

const TensorView& expect(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                         Dtype dtype, const std::vector<std::int64_t>& shape);
const TensorView& expect_float(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                               const std::vector<std::int64_t>& shape);
void upload(const Load& l, void* to, const void* from, std::size_t bytes);
void drain_uploader(const Load& l);

template <class T>
const T* put(const Load& l, const std::string& name, const std::vector<std::int64_t>& shape) {
  constexpr Dtype target_dtype = std::is_same_v<T, float> ? Dtype::f32 : Dtype::bf16;
  const ResolvedTensor res = resolve_tensor(l, name);
  const TensorView& view = expect_float(*res.file, *res.path, res.name, shape);
  std::size_t count = 1;
  for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
  const std::size_t bytes = count * sizeof(T);
  void* to = l.alloc(bytes);
  if (view.dtype == target_dtype) {
    upload(l, to, view.data, view.bytes);
  } else {
    std::vector<T> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    upload(l, to, converted.data(), bytes);
  }
  return static_cast<const T*>(to);
}

const float* put_adaln_bias(const Load& l, const std::string& name, std::int64_t count);
linear::Weight place(void* memory, linear::Format format, int rows, int cols);
linear::Format check_linear(const Load& l, const lora::Linear& linear);
void check_counts(const Load& l);
void load_folded_fp32(const Load& l, const lora::Linear& linear);
std::size_t block_header_bytes();
void load_block_header(const Load& l, int i, Block& block);
void finish_block(Model& model, Load& l, int i, std::byte* stage_buf);
int pick_resident_blocks(std::size_t effective_budget, std::size_t non_block_bytes,
                         const std::array<std::size_t, block_count>& aligned_block_bytes,
                         std::size_t max_block_raw, std::size_t scratch_full, std::size_t scratch_stream);

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                     bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, std::chrono::steady_clock::time_point t_load_start);

}  // namespace h3::model::detail
