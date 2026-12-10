#include "check.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::error_of;
using check::require;

namespace {

void write_tiny_st(const fs::path& p, const std::vector<std::string>& names) {
  std::vector<float> buf(4, 1.f);
  std::vector<std::pair<std::string, TensorView>> entries;
  for (const std::string& name : names) {
    entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                        .data = reinterpret_cast<const std::byte*>(buf.data()), .bytes = 16}});
  }
  write_safetensors(p, entries);
}

}  // namespace

int main() {
  return check::run("model_w4a4_checkpoint", [] {
    check::ScratchDir tmp("w4a4_ckpt");

    {
      const fs::path p = tmp.dir / "base.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight"});
      const Safetensors st(p);
      require(!model::has_w4a4_blocks(st), "base checkpoint must not report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "base checkpoint must not report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "sidecar.safetensors";
      write_tiny_st(p, {"blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.w_scale"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "sidecar must report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "sidecar must NOT report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_unprefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained unprefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained unprefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_prefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained prefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained prefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "streamed_self.safetensors";
      const std::vector<float> adaln = {1.5f, -2.5f, 3.25f, 4.75f};
      const std::vector<std::uint16_t> norm_bf16 = {0x3f80u, 0x4000u};
      const std::vector<std::uint16_t> cond_bf16 = {0x3f80u, 0xbf80u, 0x4000u, 0xc000u};
      const int n = 8, k = 256, r = 32, g = 256;
      std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2), 0x3Au);
      std::vector<std::uint16_t> ws(std::size_t(n) * (k / g), 0x3C00u);
      std::vector<std::uint16_t> lu(std::size_t(n) * r, 0x3F80u);
      std::vector<std::uint16_t> ld(std::size_t(r) * k, 0xBF80u);
      std::vector<std::uint16_t> sm(std::size_t(k), 0x3F80u);
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, adaln.size() * sizeof(float)},
          {"model.diffusion_model.token_refiner.final_norm.weight", "BF16", {2}, norm_bf16.size() * 2},
          {"model.diffusion_model.condition_proj.weight", "BF16", {2, 2}, cond_bf16.size() * 2},
          {"blocks.0.attn.qkv_proj.q_weight", "U8", {n, k / 2}, qw.size()},
          {"blocks.0.attn.qkv_proj.w_scale", "F16", {n, k / g}, ws.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_up", "BF16", {n, r}, lu.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_down", "BF16", {r, k}, ld.size() * 2},
          {"blocks.0.attn.qkv_proj.smooth", "BF16", {k}, sm.size() * 2},
      };
      const std::vector<std::pair<std::string, std::string>> meta_in = {
          {"format", "tela_w4a4_v1"}, {"self_contained", "true"}, {"group_size", "256"}, {"rank", "32"},
      };
      SafetensorsStreamWriter writer(p, specs, meta_in);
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
      require(model::is_self_contained_w4a4(st), "SafetensorsStreamWriter output must be detected as self-contained W4A4");
      const auto& meta = st.metadata();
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

    {
      const fs::path p = tmp.dir / "truncated.safetensors";
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, 16},
      };
      const std::string err = error_of([&] {
        SafetensorsStreamWriter writer(p, specs);
        writer.finish();
      });
      require(err.find("byte count mismatch") != std::string::npos, "expected byte count mismatch error, got: " + err);
      require(!fs::exists(p), "failed finish() must not publish truncated file");
    }

    {
      using model::detail::Int8QuantKind;
      using model::detail::parse_comfy_quant_int8;
      require(parse_comfy_quant_int8(R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})") ==
                  Int8QuantKind::convrot_256,
              "canonical convrot_256 comfy_quant must parse");
      require(parse_comfy_quant_int8(
                  R"({"format": "int8_tensorwise", "orig_dtype": "torch.bfloat16", "convrot": true, "convrot_groupsize": 256, "per_row": true})") ==
                  Int8QuantKind::convrot_256,
              "community extended convrot_256 comfy_quant must parse");
      require(parse_comfy_quant_int8(
                  R"({"format": "int8_tensorwise", "orig_dtype": "torch.bfloat16", "per_row": true})") ==
                  Int8QuantKind::plain_per_row,
              "plain per-row int8 comfy_quant must parse as plain_per_row");
      require(parse_comfy_quant_int8(
                  R"({"format": "int8_tensorwise", "convrot": false, "per_row": true})") ==
                  Int8QuantKind::plain_per_row,
              "convrot:false int8 comfy_quant must parse as plain_per_row");
      require(parse_comfy_quant_int8(
                  R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 128})") ==
                  Int8QuantKind::invalid,
              "non-256 convrot_groupsize must be rejected");
      require(parse_comfy_quant_int8(R"({"format": "asym_w4a8_int8", "group_size": 16})") == Int8QuantKind::invalid,
              "non-int8_tensorwise format must be rejected");
      require(parse_comfy_quant_int8(R"({"format": "int8_tensorwise", "per_row": false})") == Int8QuantKind::invalid,
              "per_row:false must be rejected");
      require(parse_comfy_quant_int8("not json") == Int8QuantKind::invalid, "malformed JSON must be rejected");

      const fs::path p = tmp.dir / "community_convrot.safetensors";
      const std::string cq_rot =
          R"({"format": "int8_tensorwise", "orig_dtype": "torch.bfloat16", "convrot": true, "convrot_groupsize": 256, "per_row": true})";
      const std::string cq_plain =
          R"({"format": "int8_tensorwise", "orig_dtype": "torch.bfloat16", "per_row": true})";
      const std::string cq_bad = R"({"format": "asym_w4a8_int8"})";
      std::vector<std::int8_t> w_rot(2 * 256, 5);
      std::vector<float> s_rot = {0.25f, 0.5f};
      std::vector<std::int8_t> w_ad = {10, -20, 30, -40, 0, 50, -60, 70, -1, 2, -3, 4, -5, 6, -7, 8};
      std::vector<float> s_ad = {0.1f, 0.5f};
      std::vector<float> adaln_tbl(8, 1.f);
      const std::vector<std::pair<std::string, TensorView>> entries = {
          {"adaln_t_table", {Dtype::f32, {8}, reinterpret_cast<const std::byte*>(adaln_tbl.data()), 32}},
          {"blocks.0.attn.qkv_proj.weight",
           {Dtype::i8, {2, 256}, reinterpret_cast<const std::byte*>(w_rot.data()), w_rot.size()}},
          {"blocks.0.attn.qkv_proj.weight_scale",
           {Dtype::f32, {2, 1}, reinterpret_cast<const std::byte*>(s_rot.data()), s_rot.size() * sizeof(float)}},
          {"blocks.0.attn.qkv_proj.comfy_quant",
           {Dtype::u8, {std::int64_t(cq_rot.size())}, reinterpret_cast<const std::byte*>(cq_rot.data()), cq_rot.size()}},
          {"blocks.0.adaln_proj.linear.weight",
           {Dtype::i8, {2, 8}, reinterpret_cast<const std::byte*>(w_ad.data()), w_ad.size()}},
          {"blocks.0.adaln_proj.linear.weight_scale",
           {Dtype::f32, {2, 1}, reinterpret_cast<const std::byte*>(s_ad.data()), s_ad.size() * sizeof(float)}},
          {"blocks.0.adaln_proj.linear.comfy_quant",
           {Dtype::u8, {std::int64_t(cq_plain.size())}, reinterpret_cast<const std::byte*>(cq_plain.data()),
            cq_plain.size()}},
          {"blocks.0.mlp.fc1.weight",
           {Dtype::i8, {2, 256}, reinterpret_cast<const std::byte*>(w_rot.data()), w_rot.size()}},
          {"blocks.0.mlp.fc1.weight_scale",
           {Dtype::f32, {2, 1}, reinterpret_cast<const std::byte*>(s_rot.data()), s_rot.size() * sizeof(float)}},
          {"blocks.0.mlp.fc1.comfy_quant",
           {Dtype::u8, {std::int64_t(cq_bad.size())}, reinterpret_cast<const std::byte*>(cq_bad.data()), cq_bad.size()}},
      };
      write_safetensors(p, entries);
      const Safetensors st(p);
      lora::Stack empty_stack;
      Heap dummy_heap;
      std::optional<Safetensors> no_overlay;
      const model::detail::Load l = model::detail::make_load(p, st, empty_stack, dummy_heap, nullptr, {}, no_overlay);

      const lora::Linear qkv_lin{"diffusion_model.blocks.0.attn.qkv_proj", 2, 256, 0, lora::BranchKind::kernel, false};
      require(model::detail::check_linear(l, qkv_lin) == linear::Format::int8,
              "community extended convrot_256 layer must resolve as Format::int8");

      const lora::Linear adaln_lin{"diffusion_model.blocks.0.adaln_proj.linear", 2, 8, 0, lora::BranchKind::shadow_fold,
                                   true};
      require(model::detail::check_linear(l, adaln_lin) == linear::Format::bf16,
              "plain per-row int8 adaln layer must resolve as Format::bf16");

      std::vector<__nv_bfloat16> host_tmp;
      const model::detail::Bf16Materialized mat =
          model::detail::materialize_bf16_linear(l, adaln_lin, nullptr, nullptr, host_tmp);
      require(mat.kind == model::detail::Bf16Source::host_buf && host_tmp.size() == 16,
              "plain per-row int8 adaln must materialize into host BF16 buffer");
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 8; ++c) {
          const float expected = __bfloat162float(__float2bfloat16_rn(float(w_ad[std::size_t(r) * 8 + c]) * s_ad[r]));
          const float actual = __bfloat162float(host_tmp[std::size_t(r) * 8 + c]);
          require(std::fabs(actual - expected) < 1e-6f, "plain per-row int8 BF16 dequant value mismatch");
        }
      }

      const lora::Linear bad_lin{"diffusion_model.blocks.0.mlp.fc1", 2, 256, 0, lora::BranchKind::kernel, false};
      const std::string bad_err = error_of([&] { (void)model::detail::check_linear(l, bad_lin); });
      require(bad_err.find("not supported INT8 format") != std::string::npos,
              "unsupported comfy_quant must throw, got: " + bad_err);
    }
  });
}
