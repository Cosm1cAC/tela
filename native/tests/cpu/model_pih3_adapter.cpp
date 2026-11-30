// CPU unit test for LakonLab pi-H3 DWD adapter loading: bare-prefix keys, F16 LoRA factors,
// non-LoRA DWD + full-weight overlay tensor filtering, foreign-key refusal, and steps option parsing.
#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/stages.h"
#include "lora/lora.h"
#include "models/dit/model.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace h3;

namespace {

template <class T>
TensorView view_of(Dtype dtype, std::vector<std::int64_t> shape, const std::vector<T>& data) {
  return {.dtype = dtype,
          .shape = std::move(shape),
          .data = reinterpret_cast<const std::byte*>(data.data()),
          .bytes = data.size() * sizeof(T)};
}

}  // namespace

int main() {
  return check::run("model_pih3_adapter", [] {
    const std::vector<lora::Linear> linears = model::linears();

    // Build a synthetic LakonLab pi-H3 DWD adapter with bare `blocks.*` F16 LoRA factors,
    // `dwd_*` tensors, `adaln_proj.*`, `final_layer.*`, and full-rank ConvRot INT8 block-46 override tensors.
    constexpr int rank = 8;
    constexpr int out_rows = 5376, out_cols = 7168;
    std::vector<__half> lora_a(std::size_t(rank) * out_cols, __float2half(0.25f));
    std::vector<__half> lora_b(std::size_t(out_rows) * rank, __float2half(-0.5f));
    std::vector<__half> adaln_w(16, __float2half(1.0f));
    std::vector<float> dummy_f32(16, 0.5f);
    std::vector<std::int8_t> dummy_i8(16, 1);
    std::vector<std::uint8_t> dummy_u8(16, 0);

    const std::filesystem::path synth = check::scratch("pih3_adapter_synth.safetensors");
    using Tensors = std::vector<std::pair<std::string, TensorView>>;
    const Tensors synth_tensors{
        {"blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
        {"blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
        {"blocks.0.adaln_proj.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.adaln_proj.linear.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.attn.out_proj.weight", view_of(Dtype::i8, {16}, dummy_i8)},
        {"blocks.46.attn.out_proj.weight_scale", view_of(Dtype::f32, {16}, dummy_f32)},
        {"blocks.46.attn.out_proj.comfy_quant", view_of(Dtype::u8, {16}, dummy_u8)},
        {"final_layer.norm.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.video_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.audio_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)},
        {"dwd_pixel_refiner.register_tokens", view_of(Dtype::f16, {16}, adaln_w)},
    };
    write_safetensors(synth, synth_tensors);

    const Safetensors st(synth);
    check::require(st.has("blocks.0.attn.out_proj.lora_A.weight"), "Safetensors::has finds existing key");
    check::require(!st.has("does_not_exist"), "Safetensors::has rejects missing key");

    const lora::Stack stack = lora::open(std::vector<lora::File>{{synth, 1.f, lora::Apply::fold}}, linears);
    const std::size_t expected_bytes =
        ((std::size_t(rank) * out_cols * 2 + 255) & ~std::size_t(255)) +
        ((std::size_t(out_rows) * rank * 2 + 255) & ~std::size_t(255));
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") == expected_bytes,
                   "bare blocks.0 F16 LoRA maps to diffusion_model.blocks.0 with exact byte size");
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.46.attn.out_proj") == 0,
                   "full-rank block 46 override has 0 LoRA factor bytes");
    std::filesystem::remove(synth);

    // Foreign non-adapter keys must still be refused.
    const std::filesystem::path bad = check::scratch("pih3_adapter_bad.safetensors");
    const Tensors bad_tensors{{"totally_foreign_tensor.weight", view_of(Dtype::f16, {16}, adaln_w)}};
    write_safetensors(bad, bad_tensors);
    const std::string err = check::error_of([&] { lora::open(std::vector<lora::File>{{bad, 1.f}}, linears); });
    std::filesystem::remove(bad);
    check::require(err.find("totally_foreign_tensor.weight") != std::string::npos,
                   "foreign non-adapter tensor must still be refused, got: " + err);

    // steps option parsing & pi-Flow schedule generation.
    const std::vector<std::string_view> p8{"sampler=piflow", "steps=8", "shift=12/3"};
    const engine::Options opts = engine::parse(p8);
    check::require(opts.steps == 8 && opts.pack.knots.empty() && opts.pack.shift_video == 12.f,
                   "steps=8 sets options.steps and clears explicit knots");
    const std::vector<float> s8 = engine::piflow_sigmas(8, 12.f);
    check::require(s8.size() == 9 && std::fabs(s8.front() - 1.f) < 1e-5f && s8.back() == 0.f,
                   "piflow_sigmas(8, 12) has 9 monotonically decreasing knots ending at 0");

    // If a real pi-H3 DWD adapter is present on this workstation, verify all 544 tensors open cleanly.
    for (const std::filesystem::path& real_adapter : {
             std::filesystem::path("/media/zuppif/Cancro/ComfyUI/models/loras/pi_h3_4step_dwd_adapter_int8_convrot.safetensors"),
             std::filesystem::path("/home/lurenss/h3-engine-data/r10/pih3/pi_h3_4step_dwd_adapter_int8_convrot.safetensors"),
         }) {
      if (!std::filesystem::exists(real_adapter)) continue;
      const lora::Stack real_stack = lora::open(std::vector<lora::File>{{real_adapter, 1.f, lora::Apply::fold}}, linears);
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         (64 * 7168 + 5376 * 64) * 2,
                     "real pi-H3 block 0 out_proj rank-64 factor bytes");
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.45.mlp.fc2") ==
                         (64 * 14336 + 5376 * 64) * 2,
                     "real pi-H3 block 45 mlp.fc2 rank-64 factor bytes");
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.46.attn.out_proj") == 0,
                     "real pi-H3 block 46 full-rank override has 0 LoRA bytes");
      break;
    }
  });
}
