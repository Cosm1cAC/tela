// Open LoRA files, check their keys and shapes against the model, read one linear's factors.
#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::lora {
namespace {

constexpr std::size_t alignment = 256;  // every factor starts on a 256-byte boundary, as the heap hands memory out
constexpr std::string_view down_suffix = ".lora_A.weight", up_suffix = ".lora_B.weight", alpha_suffix = ".alpha";
constexpr std::string_view model_prefix = "model.", dm_prefix = "diffusion_model.";

std::string shape_text(const TensorView& view) {
  std::string text = "[";
  for (std::size_t i = 0; i < view.shape.size(); ++i) text += (i ? ", " : "") + std::to_string(view.shape[i]);
  return text + "]";
}

float read_alpha(const Safetensors& map, std::string_view name) {
  float value = 0.f;
  read_into(map, name, &value, 1);
  return value;
}

std::optional<float> metadata_alpha(const Safetensors& map, const std::filesystem::path& path) {
  const auto it = map.metadata().find("lora_alpha");
  if (it == map.metadata().end() || it->second.empty()) return std::nullopt;
  try {
    std::size_t end = 0;
    const float v = std::stof(it->second, &end);
    if (end != it->second.size()) throw std::invalid_argument("trailing characters");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid __metadata__.lora_alpha '" + it->second + "'");
  }
}

bool is_factor_dtype(Dtype dtype) { return dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32; }

// LakonLab pi-H3 DWD adapter files bundle SolH3DWDHead (`dwd_*`) and full-weight DiT replacement tensors alongside
// LoRA factors. Skip those valid DiT overlay tensors while still rejecting unknown/foreign tensor names.
bool is_adapter_overlay_tensor(std::string_view name, const std::unordered_map<std::string, const Linear*>& by_key) {
  if (name.starts_with("dwd_")) return true;
  std::string_view bare = name;
  if (bare.starts_with(model_prefix)) bare.remove_prefix(model_prefix.size());
  if (bare.starts_with(dm_prefix)) bare.remove_prefix(dm_prefix.size());
  if (bare == "adaln_t_table" || bare == "rope.inv_freq" || bare == "condition_proj.bias" ||
      bare == "token_refiner.final_norm.weight" || bare.starts_with("final_layer.") ||
      bare.starts_with("video_patch_proj.") || bare.starts_with("audio_patch_proj."))
    return true;
  if (bare.starts_with("blocks.") &&
      (bare.find(".adaln_proj.") != std::string_view::npos || bare.ends_with(".norm1.weight") ||
       bare.ends_with(".norm2.weight") || bare.ends_with(".attn.q_norm.weight") || bare.ends_with(".attn.k_norm.weight")))
    return true;
  if (bare.starts_with("token_refiner.blocks.") &&
      (bare.ends_with(".norm1.weight") || bare.ends_with(".norm2.weight") ||
       bare.ends_with(".attn.q_norm.weight") || bare.ends_with(".attn.k_norm.weight")))
    return true;
  for (std::string_view sfx : {std::string_view(".weight"), std::string_view(".weight_scale"), std::string_view(".comfy_quant")}) {
    if (bare.ends_with(sfx)) {
      const std::string_view stem = bare.substr(0, bare.size() - sfx.size());
      if (by_key.contains(std::string(dm_prefix) + std::string(stem))) return true;
    }
  }
  return false;
}

// Resolve canonical `diffusion_model.*` against keys stored as `diffusion_model.*`, `model.diffusion_model.*`, or bare `blocks.*`.
std::optional<std::string> find_file_key(const Safetensors& map, std::string_view key) {
  if (map.has(std::string(key) + std::string(down_suffix))) return std::string(key);
  const std::string with_model = std::string(model_prefix) + std::string(key);
  if (map.has(with_model + std::string(down_suffix))) return with_model;
  if (key.starts_with(dm_prefix)) {
    const std::string_view bare = key.substr(dm_prefix.size());
    if (map.has(std::string(bare) + std::string(down_suffix))) return std::string(bare);
  }
  return std::nullopt;
}

std::size_t bf16_bytes(const TensorView& v) {
  return std::size_t(v.shape[0]) * static_cast<std::size_t>(v.shape[1]) * sizeof(__nv_bfloat16);
}

// What one file says about one linear: A [rank, cols] and B [rows, rank], BF16, F16 or F32.
void check_factors(const File& file, const Safetensors& map, const Linear& linear, std::string_view file_key) {
  const std::string where = file.path.string() + ": key '" + std::string(file_key) + "': ";
  const std::string need = "the linear is " + std::to_string(linear.rows) + " x " + std::to_string(linear.cols);
  const std::string up_name = std::string(file_key) + std::string(up_suffix);
  if (!map.has(up_name)) throw std::runtime_error(where + "lora_A has no lora_B");
  const TensorView& a = map.at(std::string(file_key) + std::string(down_suffix));
  const TensorView& b = map.at(up_name);
  if (!is_factor_dtype(a.dtype) || !is_factor_dtype(b.dtype))
    throw std::runtime_error(where + "the factors are not BF16, F16 or F32");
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
    (void)metadata_alpha(map, file.path);
    for (const std::string& name : map.names()) {
      const std::string_view sv(name);
      const std::string_view suffix = sv.ends_with(down_suffix) ? down_suffix : sv.ends_with(up_suffix) ? up_suffix
                                    : sv.ends_with(alpha_suffix) ? alpha_suffix : std::string_view();
      if (suffix.empty()) {
        if (is_adapter_overlay_tensor(sv, by_key)) continue;
        throw std::runtime_error(file.path.string() + ": tensor '" + name + "' is not <key>.lora_A.weight, <key>.lora_B.weight or <key>.alpha");
      }
      const std::string_view raw_key = sv.substr(0, sv.size() - suffix.size());
      std::string_view canonical = raw_key;
      if (canonical.starts_with(model_prefix)) canonical.remove_prefix(model_prefix.size());
      auto linear = by_key.find(std::string(canonical));
      if (linear == by_key.end() && !canonical.starts_with(dm_prefix))
        linear = by_key.find(std::string(dm_prefix) + std::string(canonical));
      if (linear == by_key.end())
        throw std::runtime_error(file.path.string() + ": key '" + std::string(raw_key) + "' names no linear of the model");
      if (suffix == down_suffix) check_factors(file, map, *linear->second, raw_key);
      else if (!map.has(std::string(raw_key) + std::string(down_suffix)))
        throw std::runtime_error(file.path.string() + ": key '" + std::string(raw_key) + "': '" + name + "' has no lora_A");
      if (suffix == alpha_suffix) read_alpha(map, name);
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
    bytes += round_up(bf16_bytes(stack.maps[i].at(*fkey + std::string(down_suffix))), alignment) +
             round_up(bf16_bytes(stack.maps[i].at(*fkey + std::string(up_suffix))), alignment);
  }
  return bytes;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory, cudaStream_t stream) {
  std::vector<Factors> factors;
  auto* at = static_cast<std::byte*>(memory);
  // Copying out of the file's mapping (or temporary host vector for F16/F32->BF16 cast) is a pageable copy:
  // CUDA waits for the stream's earlier work and has staged the bytes by the time the call returns.
  auto upload = [&](const Safetensors& map, const std::string& name, const TensorView& view) {
    const std::size_t count = std::size_t(view.shape[0]) * static_cast<std::size_t>(view.shape[1]);
    const std::size_t dev_bytes = count * sizeof(__nv_bfloat16);
    if (view.dtype == Dtype::bf16) {
      CUDA_CHECK(cudaMemcpyAsync(at, view.data, dev_bytes, cudaMemcpyHostToDevice, stream));
    } else {
      std::vector<__nv_bfloat16> conv(count);
      read_into(map, name, conv.data(), count);
      CUDA_CHECK(cudaMemcpyAsync(at, conv.data(), dev_bytes, cudaMemcpyHostToDevice, stream));
    }
    const auto* device = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(dev_bytes, alignment);
    return device;
  };
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const Safetensors& map = stack.maps[i];
    if (stack.files[i].apply != apply) continue;
    const auto fkey = find_file_key(map, key);
    if (!fkey) continue;
    const std::string a_name = *fkey + std::string(down_suffix);
    const std::string b_name = *fkey + std::string(up_suffix);
    const std::string alpha_name = *fkey + std::string(alpha_suffix);
    const TensorView& a = map.at(a_name);
    const TensorView& b = map.at(b_name);
    const int rank = int(a.shape[0]);
    // ComfyUI/diffusers: scale = strength * alpha / rank (per-layer .alpha -> __metadata__.lora_alpha -> rank).
    double alpha = double(rank);
    if (map.has(alpha_name)) alpha = read_alpha(map, alpha_name);
    else if (const auto meta = metadata_alpha(map, stack.files[i].path)) alpha = *meta;
    factors.push_back({.a = upload(map, a_name, a), .b = upload(map, b_name, b), .rank = rank, .out_rows = int(b.shape[0]),
                       .scale = float(double(stack.files[i].strength) * (alpha / double(rank)))});
  }
  return factors;
}

}  // namespace h3::lora
