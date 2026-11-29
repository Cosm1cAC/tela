// CPU unit tests for self-contained W4A4 checkpoint detection & W4A4StreamWriter metadata/byte-count invariants.
#include "check.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/dit/model.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::error_of;
using check::require;

namespace {

struct TempDir {
  fs::path dir;
  TempDir() {
    dir = fs::temp_directory_path() / "h3_test_w4a4_ckpt";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_tiny_st(const fs::path& p, const std::vector<std::string>& names) {
  std::vector<float> buf(4, 1.f);
  std::vector<std::pair<std::string, TensorView>> entries;
  for (const std::string& name : names) {
    entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                        .data = reinterpret_cast<const std::byte*>(buf.data()), .bytes = 16}});
  }
  write_safetensors(p, entries);
}

nlohmann::json read_metadata(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  require(bool(f), "cannot reopen " + p.string());
  std::uint64_t hdr_len = 0;
  f.read(reinterpret_cast<char*>(&hdr_len), 8);
  std::string hdr(hdr_len, '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
  const auto j = nlohmann::json::parse(hdr);
  return j.at("__metadata__");
}

}  // namespace

int main() {
  return check::run("model_w4a4_checkpoint", [] {
    TempDir tmp;

    // 1. Base INT8/BF16 checkpoint (no W4A4 block tensors).
    {
      const fs::path p = tmp.dir / "base.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight"});
      const Safetensors st(p);
      require(!model::has_w4a4_blocks(st), "base checkpoint must not report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "base checkpoint must not report is_self_contained_w4a4");
    }

    // 2. Sidecar-only W4A4 file (block tensors without non-block tensors).
    {
      const fs::path p = tmp.dir / "sidecar.safetensors";
      write_tiny_st(p, {"blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.w_scale"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "sidecar must report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "sidecar must NOT report is_self_contained_w4a4");
    }

    // 3. Self-contained W4A4 file (unprefixed block tensors + non-block tensors).
    {
      const fs::path p = tmp.dir / "self_unprefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained unprefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained unprefixed must report is_self_contained_w4a4");
    }

    // 4. Self-contained W4A4 file (prefixed model.diffusion_model.blocks.* + non-block tensors).
    {
      const fs::path p = tmp.dir / "self_prefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained prefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained prefixed must report is_self_contained_w4a4");
    }

    // 5. W4A4StreamWriter self-contained round-trip (pure CPU via write_host, zero CUDA calls).
    {
      const fs::path p = tmp.dir / "streamed_self.safetensors";
      const std::vector<float> adaln = {1.5f, -2.5f, 3.25f, 4.75f};
      const std::vector<std::uint16_t> norm_bf16 = {0x3f80u, 0x4000u};
      const std::vector<std::uint16_t> cond_bf16 = {0x3f80u, 0xbf80u, 0x4000u, 0xc000u};
      const std::vector<linear::int4::RawTensorSpec> prefix = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, adaln.size() * sizeof(float)},
          {"model.diffusion_model.token_refiner.final_norm.weight", "BF16", {2}, norm_bf16.size() * 2},
          {"model.diffusion_model.condition_proj.weight", "BF16", {2, 2}, cond_bf16.size() * 2},
      };
      const int n = 8, k = 256, r = 32, g = 256;
      const std::vector<linear::int4::LayerSpec> layers = {{"blocks.0.attn.qkv_proj", n, k, r}};
      std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2), 0x3Au);
      std::vector<std::uint16_t> ws(std::size_t(n) * (k / g), 0x3C00u);
      std::vector<std::uint16_t> lu(std::size_t(n) * r, 0x3F80u);
      std::vector<std::uint16_t> ld(std::size_t(r) * k, 0xBF80u);
      std::vector<std::uint16_t> sm(std::size_t(k), 0x3F80u);

      linear::int4::W4A4StreamWriter writer(p, prefix, layers, r, g, "tela_w4a4_v1", true);
      writer.write_host(adaln.data(), adaln.size() * sizeof(float));
      writer.write_host(norm_bf16.data(), norm_bf16.size() * 2);
      writer.write_host(cond_bf16.data(), cond_bf16.size() * 2);
      writer.write_host(qw.data(), qw.size());
      writer.write_host(ws.data(), ws.size() * 2);
      writer.write_host(lu.data(), lu.size() * 2);
      writer.write_host(ld.data(), ld.size() * 2);
      writer.write_host(sm.data(), sm.size() * 2);
      writer.finish();

      const Safetensors st(p);
      require(model::is_self_contained_w4a4(st), "W4A4StreamWriter output must be detected as self-contained W4A4");
      const auto meta = read_metadata(p);
      require(meta.at("format") == "tela_w4a4_v1", "metadata format mismatch");
      require(meta.at("self_contained") == "true", "metadata self_contained mismatch");
      require(meta.at("group_size") == "256", "metadata group_size mismatch");
      require(meta.at("rank") == "32", "metadata rank mismatch");

      const TensorView& v_ad = st.at("model.diffusion_model.adaln_t_table");
      require(v_ad.bytes == adaln.size() * sizeof(float) && std::memcmp(v_ad.data, adaln.data(), v_ad.bytes) == 0,
              "adaln_t_table bytes mismatch");
      const TensorView& v_qw = st.at("blocks.0.attn.qkv_proj.q_weight");
      require(v_qw.bytes == qw.size() && std::memcmp(v_qw.data, qw.data(), v_qw.bytes) == 0,
              "q_weight bytes mismatch");
    }

    // 6. Truncated stream must throw on finish() and leave no final file behind.
    {
      const fs::path p = tmp.dir / "truncated.safetensors";
      const std::vector<linear::int4::RawTensorSpec> prefix = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, 16},
      };
      const std::string err = error_of([&] {
        linear::int4::W4A4StreamWriter writer(p, prefix, {}, 32, 256, "tela_w4a4_v1", true);
        writer.finish();  // wrote 0 of 16 bytes
      });
      require(err.find("byte count mismatch") != std::string::npos, "expected byte count mismatch error, got: " + err);
      require(!fs::exists(p), "failed finish() must not publish truncated file");
    }
  });
}
