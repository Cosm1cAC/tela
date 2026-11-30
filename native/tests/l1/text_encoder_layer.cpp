#include "check.h"
// L1: one LM layer teacher-forced on R3-CAP's dumps of the reference encode: layers 0, 1, 48, 49 at crush 0.5 and 0.92 MP,
// the layer's dumped input in, our output against te-4's FP32 oracle of the same layer on the same input.
// The layer runs the engine's own path: the sheet's prefix as one causal call that stores its K/V, then the
// clip's rows reading it, so the test also proves the split changes nothing the bar can see. The bar is the reference's
// own distance to the oracle (te-4) + the measured BF16 GEMM-output floor (docs/text_encoder.md §5).
#include "../text_encoder_test.h"
#include "core/check.h"
#include "core/ring.h"
#include "models/text/config.h"
#include "models/text/layer.h"
#include "models/text/tokens.h"
#include "models/text/weights.h"

#include <cstdio>

namespace {

using namespace h3;
using namespace h3::text_encoder;

template <class T>
T* device(std::size_t count) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return static_cast<T*>(p);
}

template <class T>
T* put(const std::vector<T>& host) {
  T* p = device<T>(host.size());
  CUDA_CHECK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

void run_case(const char* name, const Host& host, cudaStream_t stream) {
  const Safetensors dump(check::data(std::string("r3cap/") + name + "/text.safetensors"));
  const Safetensors oracle(check::data(std::string("R3-TE/oracle/") + name + ".safetensors"));
  const auto ids = check::read<std::int32_t>(dump, "lm.input_ids");
  const auto is_vision = check::read<std::uint8_t>(dump, "lm.visual_pos_mask");
  const auto spans = check::read<std::int32_t>(dump, "lm.image_spans");  // [5, 2]: start, size
  const int rows = int(ids.size()), prefix = spans[0] + spans[1] + 1;   // through the sheet's vision_end token
  check::require(ids[prefix - 1] == vision_end, std::string(name) + ": the sheet span does not end at a vision_end token");

  Tokens tokens;
  tokens.ids = ids;
  const TensorView& position = dump.at("lm.position_ids");
  for (std::size_t i = 0; i < position.bytes / 8; ++i) tokens.positions.push_back(float(reinterpret_cast<const std::int64_t*>(position.data)[i]));
  const std::vector<std::int32_t> segments{0, rows - prefix};
  const Rows r{.rows = rows, .prefix_rows = prefix, .cached_rows = prefix, .segments = put(segments), .clips = 1,
               .rope = put(rope(tokens))};
  const int chunk = std::min(rows, mlp_chunk);
  const Scratch s{device<float>(std::size_t(rows) * hidden), device<__nv_bfloat16>(std::size_t(rows) * hidden),
                  device<__nv_bfloat16>(std::size_t(rows) * qkv_rows), device<__nv_bfloat16>(std::size_t(rows) * q_heads * head_dim),
                  device<__nv_bfloat16>(std::size_t(rows) * hidden), device<__nv_bfloat16>(std::size_t(chunk) * 2 * ffn),
                  device<std::byte>(std::max(linear::coded_bytes(linear::Format::int8, linear::Input::plain, rows, q_heads * head_dim),
                                             linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, chunk, ffn))),
                  device<__nv_bfloat16>(std::size_t(2) * kv_heads * prefix * head_dim)};
  std::byte* slot = device<std::byte>(host.pieces.slot_bytes);

  bool is_pass = true;
  for (int layer : {0, 1, 48, 49}) {
    const std::string key = "lm.layer" + std::to_string(layer);
    const auto in_fp32 = check::read<float>(dump, key + ".in");
    CUDA_CHECK(cudaMemcpy(s.h, in_fp32.data(), in_fp32.size() * sizeof(float), cudaMemcpyHostToDevice));
    const Pieces one{{host.pieces.copies[vision_pieces + layer]}, host.pieces.slot_bytes};
    Ring ring(one, 1, slot, stream);
    run_layer(0, layer_at(ring.acquire(0)), r, s, stream);
    ring.release(0);
    std::vector<float> got(std::size_t(rows) * hidden);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), s.h, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto want = check::read<float>(oracle, "layer" + std::to_string(layer) + ".oracle");
    const auto ours = te_test::rel_l2(got, want, is_vision, hidden);
    const auto vs_ref = te_test::rel_l2(got, check::read<float>(dump, key + ".out"), is_vision, hidden);
    const double ref_err = te_test::bar(name, "layer" + std::to_string(layer), "all");
    // Measured BF16 delta-output floor over ComfyUI's FP32 int8_mm output is ~1.0e-4 (layer0: 1.74e-3 vs 1.64e-3,
    // layer48: 1.18e-3 vs 1.12e-3); allow +1.5e-4 spread per docs/text_encoder.md §5.
    const double limit = ref_err + 1.5e-4;
    const bool ok = ours.all <= limit;
    std::printf("%s layer %d: ours to oracle %.3e (vision %.3e, text %.3e) | ref %.3e (bar %.3e, ratio %.3f) | ours to ref %.3e  %s\n",
                name, layer, ours.all, ours.vision, ours.text, ref_err, limit, ours.all / ref_err, vs_ref.all, ok ? "pass" : "FAIL");
    is_pass = is_pass && ok;
  }
  check::require(is_pass, std::string(name) + ": a layer is farther from the FP32 oracle than the reference + spread");
}

}  // namespace

int main() {
  return check::run("text_encoder_layer", [] {
    const Safetensors file(te_test::checkpoint());
    const Host host = load(file);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const char* name : te_test::cases) run_case(name, host, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
