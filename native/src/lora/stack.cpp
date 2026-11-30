// Open LoRA files, check their keys and shapes against the model, read one linear's factors.
#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace h3::lora {

namespace {

constexpr std::size_t alignment = 256;  // every factor starts on a 256-byte boundary, as the heap hands memory out
constexpr std::string_view down_suffix = ".lora_A.weight", up_suffix = ".lora_B.weight", alpha_suffix = ".alpha";
constexpr std::string_view dm_prefix = "diffusion_model.";

bool ends_with(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

bool has(const Safetensors& map, std::string_view name) { return map.has(name); }

std::string name_of(std::string_view key, std::string_view suffix) { return std::string(key) + std::string(suffix); }

std::string shape_text(const TensorView& view) {
  std::string text = "[";
  for (std::size_t i = 0; i < view.shape.size(); ++i) text += (i ? ", " : "") + std::to_string(view.shape[i]);
  return text + "]";
}

// alpha is a one-element tensor; the files that carry it store it as F32, F16 or BF16.
float alpha_value(const TensorView& view) {
  if (view.bytes == 0) throw std::runtime_error("an empty alpha tensor");
  switch (view.dtype) {
    case Dtype::f32: return *reinterpret_cast<const float*>(view.data);
    case Dtype::f16: return __half2float(*reinterpret_cast<const __half*>(view.data));
    case Dtype::bf16: return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(view.data));
    default: throw std::runtime_error("an alpha tensor that is not F32, F16 or BF16");
  }
}

bool is_factor_dtype(Dtype dtype) { return dtype == Dtype::bf16 || dtype == Dtype::f16; }

// LakonLab pi-H3 DWD adapter files bundle SolH3DWDHead (`dwd_*`) and full-weight replacement tensors (`adaln_proj.*`,
// `final_layer.*`, and full-rank ConvRot INT8/BF16 linear overrides such as `blocks.46..49.*`) alongside LoRA factors.
// Those non-LoRA tensors are applied by SolH3DWDHead and model::load()'s adapter overlay, so lora::open skips them
// cleanly while still rejecting unknown/foreign tensor names.
bool is_adapter_overlay_tensor(std::string_view name, const std::unordered_map<std::string, const Linear*>& by_key) {
  if (name.starts_with("dwd_")) return true;
  std::string_view bare = name;
  if (bare.starts_with("model.")) bare.remove_prefix(6);
  if (bare.starts_with(dm_prefix)) bare.remove_prefix(dm_prefix.size());
  if (bare.starts_with("final_layer.")) return true;
  if (bare.starts_with("blocks.") && bare.find(".adaln_proj.") != std::string_view::npos) return true;
  for (std::string_view sfx : {std::string_view(".weight"), std::string_view(".weight_scale"), std::string_view(".comfy_quant")}) {
    if (ends_with(bare, sfx)) {
      const std::string_view stem = bare.substr(0, bare.size() - sfx.size());
      if (by_key.contains(std::string(dm_prefix) + std::string(stem))) return true;
    }
  }
  return false;
}

// Resolve a canonical `diffusion_model.*` linear key against a safetensors file that may omit the prefix (`blocks.*`).
std::optional<std::string> find_file_key(const Safetensors& map, std::string_view key) {
  if (has(map, name_of(key, down_suffix))) return std::string(key);
  if (key.starts_with(dm_prefix)) {
    const std::string_view bare = key.substr(dm_prefix.size());
    if (has(map, name_of(bare, down_suffix))) return std::string(bare);
  }
  return std::nullopt;
}

// What one file says about one linear: A [rank, cols] and B [rows, rank], BF16 or F16.
void check_factors(const File& file, const Safetensors& map, const Linear& linear, std::string_view file_key) {
  const std::string where = file.path.string() + ": key '" + std::string(file_key) + "': ";
  const std::string need = "the linear is " + std::to_string(linear.rows) + " x " + std::to_string(linear.cols);
  if (!has(map, name_of(file_key, up_suffix))) throw std::runtime_error(where + "lora_A has no lora_B");
  const TensorView& a = map.at(name_of(file_key, down_suffix));
  const TensorView& b = map.at(name_of(file_key, up_suffix));
  if (!is_factor_dtype(a.dtype) || !is_factor_dtype(b.dtype))
    throw std::runtime_error(where + "the factors are not BF16 or F16");
  if (a.shape.size() != 2 || a.shape[0] < 1 || a.shape[1] != linear.cols)
    throw std::runtime_error(where + "lora_A is " + shape_text(a) + ", " + need + ", so it needs [rank, " + std::to_string(linear.cols) + "]");
  if (b.shape.size() != 2 || b.shape[0] != linear.rows || b.shape[1] != a.shape[0])
    throw std::runtime_error(where + "lora_B is " + shape_text(b) + ", " + need + " and lora_A is " + shape_text(a) + ", so it needs [" +
                             std::to_string(linear.rows) + ", " + std::to_string(a.shape[0]) + "]");
}

}  // namespace

Stack open(std::span<const File> files, std::span<const Linear> linears) {
  std::unordered_map<std::string, const Linear*> by_key;
  for (const Linear& linear : linears) by_key.emplace(linear.key, &linear);
  Stack stack{.files = {files.begin(), files.end()}};
  for (const File& file : files) {
    const Safetensors& map = stack.maps.emplace_back(file.path);
    for (const std::string& name : map.names()) {
      const std::string_view suffix = ends_with(name, down_suffix) ? down_suffix : ends_with(name, up_suffix) ? up_suffix
                                    : ends_with(name, alpha_suffix) ? alpha_suffix : std::string_view();
      if (suffix.empty()) {
        if (is_adapter_overlay_tensor(name, by_key)) continue;
        throw std::runtime_error(file.path.string() + ": tensor '" + name + "' is not <key>.lora_A.weight, <key>.lora_B.weight or <key>.alpha");
      }
      const std::string raw_key = name.substr(0, name.size() - suffix.size());
      auto linear = by_key.find(raw_key);
      if (linear == by_key.end() && !raw_key.starts_with(dm_prefix)) {
        linear = by_key.find(std::string(dm_prefix) + raw_key);
      }
      if (linear == by_key.end()) throw std::runtime_error(file.path.string() + ": key '" + raw_key + "' names no linear of the model");
      if (suffix == down_suffix) check_factors(file, map, *linear->second, raw_key);
      else if (!has(map, name_of(raw_key, down_suffix)))
        throw std::runtime_error(file.path.string() + ": key '" + raw_key + "': '" + name + "' has no lora_A");
      if (suffix == alpha_suffix) alpha_value(map.at(name));
    }
  }
  return stack;
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    if (stack.files[i].apply != apply) continue;
    const auto fkey = find_file_key(stack.maps[i], key);
    if (!fkey) continue;
    bytes += round_up(stack.maps[i].at(name_of(*fkey, down_suffix)).bytes, alignment) +
             round_up(stack.maps[i].at(name_of(*fkey, up_suffix)).bytes, alignment);
  }
  return bytes;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory, cudaStream_t stream) {
  std::vector<Factors> factors;
  auto* at = static_cast<std::byte*>(memory);
  // [Agent] Copying out of the file's mapping (or temporary host vector for F16->BF16 cast) is a pageable copy: CUDA
  // waits for the stream's earlier work and has staged the bytes by the time the call returns.
  auto upload = [&](const TensorView& view) {
    if (view.dtype == Dtype::bf16) {
      CUDA_CHECK(cudaMemcpyAsync(at, view.data, view.bytes, cudaMemcpyHostToDevice, stream));
    } else {
      const std::size_t count = view.bytes / sizeof(__half);
      const auto* src = reinterpret_cast<const __half*>(view.data);
      std::vector<__nv_bfloat16> conv(count);
      for (std::size_t k = 0; k < count; ++k) conv[k] = __float2bfloat16_rn(__half2float(src[k]));
      CUDA_CHECK(cudaMemcpyAsync(at, conv.data(), view.bytes, cudaMemcpyHostToDevice, stream));
    }
    const auto* device = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(view.bytes, alignment);
    return device;
  };
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const Safetensors& map = stack.maps[i];
    if (stack.files[i].apply != apply) continue;
    const auto fkey = find_file_key(map, key);
    if (!fkey) continue;
    const TensorView& a = map.at(name_of(*fkey, down_suffix));
    const TensorView& b = map.at(name_of(*fkey, up_suffix));
    const int rank = int(a.shape[0]);
    // ComfyUI: scale = strength * alpha / rank with the file's alpha, strength alone when the file has none.
    const double ratio = has(map, name_of(*fkey, alpha_suffix)) ? alpha_value(map.at(name_of(*fkey, alpha_suffix))) / double(rank) : 1.0;
    factors.push_back({.a = upload(a), .b = upload(b), .rank = rank, .out_rows = int(b.shape[0]), .scale = float(double(stack.files[i].strength) * ratio)});
  }
  return factors;
}

}  // namespace h3::lora
