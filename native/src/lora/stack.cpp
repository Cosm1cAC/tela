// Open LoRA files, check their keys and shapes against the model, read one linear's factors.
#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace h3::lora {

namespace {

constexpr std::size_t alignment = 256;  // every factor starts on a 256-byte boundary, as the heap hands memory out
constexpr std::string_view down_suffix = ".lora_A.weight", up_suffix = ".lora_B.weight", alpha_suffix = ".alpha";

bool ends_with(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

bool has(const Safetensors& map, const std::string& name) { return std::ranges::find(map.names(), name) != map.names().end(); }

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

// What one file says about one linear: A [rank, cols] and B [rows, rank], both BF16.
void check_factors(const File& file, const Safetensors& map, const Linear& linear) {
  const std::string where = file.path.string() + ": key '" + linear.key + "': ";
  const std::string need = "the linear is " + std::to_string(linear.rows) + " x " + std::to_string(linear.cols);
  if (!has(map, name_of(linear.key, up_suffix))) throw std::runtime_error(where + "lora_A has no lora_B");
  const TensorView& a = map.at(name_of(linear.key, down_suffix));
  const TensorView& b = map.at(name_of(linear.key, up_suffix));
  if (a.dtype != Dtype::bf16 || b.dtype != Dtype::bf16) throw std::runtime_error(where + "the factors are not BF16");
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
      if (suffix.empty())
        throw std::runtime_error(file.path.string() + ": tensor '" + name + "' is not <key>.lora_A.weight, <key>.lora_B.weight or <key>.alpha");
      const std::string key = name.substr(0, name.size() - suffix.size());
      const auto linear = by_key.find(key);
      if (linear == by_key.end()) throw std::runtime_error(file.path.string() + ": key '" + key + "' names no linear of the model");
      if (suffix == down_suffix) check_factors(file, map, *linear->second);
      else if (!has(map, name_of(key, down_suffix))) throw std::runtime_error(file.path.string() + ": key '" + key + "': '" + name + "' has no lora_A");
      if (suffix == alpha_suffix) alpha_value(map.at(name));
    }
  }
  return stack;
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    if (stack.files[i].apply != apply || !has(stack.maps[i], name_of(key, down_suffix))) continue;
    bytes += round_up(stack.maps[i].at(name_of(key, down_suffix)).bytes, alignment) + round_up(stack.maps[i].at(name_of(key, up_suffix)).bytes, alignment);
  }
  return bytes;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory, cudaStream_t stream) {
  std::vector<Factors> factors;
  auto* at = static_cast<std::byte*>(memory);
  // [Agent] Copying out of the file's mapping is a pageable copy: CUDA waits for the stream's earlier work (the previous
  // fold that still reads this scratch) and has staged the bytes by the time the call returns.
  auto upload = [&](const TensorView& view) {
    CUDA_CHECK(cudaMemcpyAsync(at, view.data, view.bytes, cudaMemcpyHostToDevice, stream));
    const auto* device = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(view.bytes, alignment);
    return device;
  };
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const Safetensors& map = stack.maps[i];
    if (stack.files[i].apply != apply || !has(map, name_of(key, down_suffix))) continue;
    const TensorView& a = map.at(name_of(key, down_suffix));
    const TensorView& b = map.at(name_of(key, up_suffix));
    const int rank = int(a.shape[0]);
    // ComfyUI: scale = strength * alpha / rank with the file's alpha, strength alone when the file has none.
    const double ratio = has(map, name_of(key, alpha_suffix)) ? alpha_value(map.at(name_of(key, alpha_suffix))) / double(rank) : 1.0;
    factors.push_back({.a = upload(a), .b = upload(b), .rank = rank, .out_rows = int(b.shape[0]), .scale = float(double(stack.files[i].strength) * ratio)});
  }
  return factors;
}

}  // namespace h3::lora
