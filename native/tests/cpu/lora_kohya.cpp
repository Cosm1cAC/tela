// CPU unit tests for Civitai Kohya LoRA key-alias and .lora_down/.lora_up + .alpha loading in lora/stack.cpp.
#include "check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/dit/model.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() / (std::string("h3_test_") + name + "_" + std::to_string(os::process_id()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

std::string error_of(auto&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_tensors(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const auto& b : bufs)
    views.push_back({b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  write_safetensors(path, views);
}

void add_bf16(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c) {
  out.push_back({name, Dtype::bf16, {r, c}, std::vector<std::byte>(std::size_t(r) * std::size_t(c) * 2)});
}

void add_alpha_f32(std::vector<TensorBuf>& out, const std::string& name, float value, bool scalar = true) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, Dtype::f32, scalar ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1}, std::move(b)});
}

std::size_t expected_pair_bytes(std::int64_t rows, std::int64_t cols, std::int64_t rank) {
  return round_up(std::size_t(rank) * std::size_t(cols) * 2, std::size_t(256)) +
         round_up(std::size_t(rows) * std::size_t(rank) * 2, std::size_t(256));
}

}  // namespace

int main() {
  return check::run("lora_kohya", [] {
    using check::require;
    const TempDir tmp("lora_kohya");
    const std::vector<lora::Linear> linears = model::linears();

    // 1. Raw Civitai Kohya LoRA (blocks + token_refiner_blocks, .lora_down/.lora_up + scalar/.alpha).
    const fs::path kohya_path = tmp.dir / "instapic_kohya.safetensors";
    {
      constexpr std::int64_t r = 16;
      std::vector<TensorBuf> bufs;
      // blocks.0.attn.qkv_proj [21504, 5376]
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight", 21504, r);
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_qkv_proj.alpha", 16.0f, true);
      // blocks.0.attn.out_proj [5376, 7168]
      add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_down.weight", r, 7168);
      add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_up.weight", 5376, r);
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_out_proj.alpha", 8.0f, false);
      // blocks.49.mlp.fc1 [28672, 5376] and fc2 [5376, 14336]
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc1.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc1.lora_up.weight", 28672, r);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc2.lora_down.weight", r, 14336);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc2.lora_up.weight", 5376, r);
      // token_refiner.blocks.1.attn.qkv_proj [21504, 5376]
      add_bf16(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.lora_up.weight", 21504, r);
      add_alpha_f32(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.alpha", 16.0f, true);
      write_tensors(kohya_path, bufs);

      const std::vector<lora::File> files = {{kohya_path, 0.8f, lora::Apply::branch}};
      const lora::Stack stack = lora::open(files, linears);
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.0.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r),
              "Kohya blocks.0.attn.qkv_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.0.attn.out_proj") ==
                  expected_pair_bytes(5376, 7168, r),
              "Kohya blocks.0.attn.out_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.49.mlp.fc1") ==
                  expected_pair_bytes(28672, 5376, r),
              "Kohya blocks.49.mlp.fc1 factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.49.mlp.fc2") ==
                  expected_pair_bytes(5376, 14336, r),
              "Kohya blocks.49.mlp.fc2 factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.token_refiner.blocks.1.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r),
              "Kohya token_refiner.blocks.1.attn.qkv_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.1.attn.qkv_proj") == 0,
              "unpatched block must report 0 bytes");
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.qkv_proj") == 0,
              "wrong Apply mode must report 0 bytes");
    }

    // 2. Mixed stack: Diffusers (.lora_A/.lora_B) + Kohya (.lora_down/.lora_up) patching the same linear.
    const fs::path diffusers_path = tmp.dir / "diffusers.safetensors";
    {
      constexpr std::int64_t r_diff = 8;
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", r_diff, 5376);
      add_bf16(bufs, "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", 21504, r_diff);
      write_tensors(diffusers_path, bufs);

      const std::vector<lora::File> files = {
          {diffusers_path, 1.0f, lora::Apply::fold},
          {kohya_path, 0.5f, lora::Apply::fold},
      };
      const lora::Stack stack = lora::open(files, linears);
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r_diff) + expected_pair_bytes(21504, 5376, 16),
              "mixed Diffusers + Kohya stack sums factor_bytes");
    }

    // 3. Error validation on malformed Kohya LoRAs.
    {
      const fs::path bad_key = tmp.dir / "bad_key.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_99_attn_qkv_proj.lora_down.weight", 8, 5376);
      add_bf16(bufs, "lora_unet_blocks_99_attn_qkv_proj.lora_up.weight", 21504, 8);
      write_tensors(bad_key, bufs);
      const std::string err = error_of([&] {
        const std::vector<lora::File> f = {{bad_key, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears);
      });
      require(err.find("names no linear") != std::string::npos, "unknown Kohya block must throw, got: " + err);
    }
    {
      const fs::path bad_shape = tmp.dir / "bad_shape.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_0_mlp_fc2.lora_down.weight", 8, 5376);  // wrong cols (needs 14336)
      add_bf16(bufs, "lora_unet_blocks_0_mlp_fc2.lora_up.weight", 5376, 8);
      write_tensors(bad_shape, bufs);
      const std::string err = error_of([&] {
        const std::vector<lora::File> f = {{bad_shape, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears);
      });
      require(err.find("14336") != std::string::npos, "mismatched Kohya shape must throw, got: " + err);
    }
    {
      const fs::path missing_up = tmp.dir / "missing_up.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", 8, 5376);
      write_tensors(missing_up, bufs);
      const std::string err = error_of([&] {
        const std::vector<lora::File> f = {{missing_up, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears);
      });
      require(err.find(".lora_up.weight") != std::string::npos, "missing lora_up must throw, got: " + err);
    }
    {
      const fs::path orphan_alpha = tmp.dir / "orphan_alpha.safetensors";
      std::vector<TensorBuf> bufs;
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_qkv_proj.alpha", 16.0f, true);
      write_tensors(orphan_alpha, bufs);
      const std::string err = error_of([&] {
        const std::vector<lora::File> f = {{orphan_alpha, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears);
      });
      require(err.find("has no lora_A or lora_down") != std::string::npos, "orphan alpha must throw, got: " + err);
    }
  });
}
