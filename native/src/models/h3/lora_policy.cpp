#include "models/h3/lora_policy.h"

#include "core/safetensors.h"

#include <string>

namespace h3::model {
namespace {

bool is_lora_tensor_name(std::string_view sv) noexcept {
  return sv.ends_with(".lora_A.weight") || sv.ends_with(".lora_B.weight") ||
         sv.ends_with(".lora_down.weight") || sv.ends_with(".lora_up.weight") ||
         sv.ends_with(".alpha");
}

bool is_dit_overlay_tensor_name(std::string_view name) noexcept {
  if (name.starts_with("dwd_") || is_lora_tensor_name(name)) return false;
  const std::string_view bare = lora::strip_prefixes(name);
  if (bare == "adaln_t_table" || bare == "rope.inv_freq" || bare == "time_embedder.table") return true;
  static constexpr std::string_view k_prefixes[] = {
      "blocks.", "token_refiner.", "final_layer.", "video_patch_proj.", "audio_patch_proj.",
      "condition_proj.", "transformer_blocks.", "norm_out.", "proj_out.", "audio_proj_out.",
      "proj_in.", "audio_proj_in.", "context_embedder.",
  };
  for (std::string_view p : k_prefixes)
    if (bare.starts_with(p)) return true;
  return false;
}

template <class Pred>
bool any_tensor_name(const std::filesystem::path& path, Pred&& pred) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names())
      if (pred(std::string_view(name))) return true;
  } catch (...) {}
  return false;
}

}

std::optional<lora::Alias> h3_lora_alias(std::string_view raw_key) {
  const std::string_view bare = lora::strip_prefixes(raw_key);
  if (bare == "context_embedder") return lora::Alias{"condition_proj", 0, false};

  std::string_view out_prefix;
  std::string_view rest;
  if (bare.starts_with("transformer_blocks.")) {
    out_prefix = "blocks.";
    rest = bare.substr(std::string_view("transformer_blocks.").size());
  } else if (bare.starts_with("token_refiner.refiner_blocks.")) {
    out_prefix = "token_refiner.blocks.";
    rest = bare.substr(std::string_view("token_refiner.refiner_blocks.").size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);
  std::string_view mapped;
  bool swap = false;
  if (tail == ".attn.to_qkv") mapped = ".attn.qkv_proj";
  else if (tail == ".attn.to_out.0") mapped = ".attn.out_proj";
  else if (tail == ".ff.net.0.proj") {
    mapped = ".mlp.fc1";
    swap = true;
  } else if (tail == ".ff.net.2") mapped = ".mlp.fc2";
  else return std::nullopt;

  std::string target;
  target.reserve(out_prefix.size() + idx.size() + mapped.size());
  target.append(out_prefix).append(idx).append(mapped);
  return lora::Alias{std::move(target), 0, swap};
}

bool is_h3_overlay_tensor(std::string_view tensor_name) {
  return tensor_name.starts_with("dwd_") || is_dit_overlay_tensor_name(tensor_name);
}

lora::KeyPolicy lora_policy() noexcept { return {&h3_lora_alias, &is_h3_overlay_tensor}; }

bool has_dit_overlay_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, is_dit_overlay_tensor_name);
}

bool has_dit_adapter_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, [](std::string_view name) {
    return is_dit_overlay_tensor_name(name) || (!name.starts_with("dwd_") && is_lora_tensor_name(name));
  });
}

}
