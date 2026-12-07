#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "int8_oracle.h"
#include "lora/lora.h"
#include "lora/ref_branch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
using check::require;
using oracle::Buffer;

constexpr int r1 = 3, c1 = 4, r2 = 8, c2 = 4, rows = r1 * r2, cols = c1 * c2;
constexpr const char* key = "diffusion_model.blocks.0.attn.out_proj";
constexpr const char* fc1_key = "diffusion_model.blocks.0.mlp.fc1";
constexpr const char* diffusers_fc1 = "transformer.transformer_blocks.0.ff.net.0.proj";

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

std::vector<float> add_bf16(std::vector<TensorBuf>& out, const std::string& name, int r, int c,
                            const std::vector<float>& values) {
  require(values.size() == std::size_t(r) * std::size_t(c), "the test wrote a wrong-sized factor");
  std::vector<float> stored(values.size());
  std::vector<__nv_bfloat16> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    half[i] = __float2bfloat16_rn(values[i]);
    stored[i] = __bfloat162float(half[i]);
  }
  std::vector<std::byte> raw(half.size() * sizeof(__nv_bfloat16));
  std::memcpy(raw.data(), half.data(), raw.size());
  out.push_back({name, Dtype::bf16, {r, c}, std::move(raw)});
  return stored;
}

void add_alpha(std::vector<TensorBuf>& out, const std::string& name, float value) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, Dtype::f32, {}, std::move(b)});
}

std::size_t padded(std::size_t n) { return round_up(n, std::size_t(256)); }

float q(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

float fold_one(float stored, float delta, float scale) { return q(q(stored) + q(scale * q(delta))); }

float kron_at(const std::vector<float>& w1, const std::vector<float>& w2, int r, int c) {
  const int i = r / r2, j = r % r2, k = c / c2, l = c % c2;
  return w1[std::size_t(i) * c1 + k] * w2[std::size_t(j) * c2 + l];
}

float worst_difference(cudaStream_t stream, const lora::Stack& stack, std::string_view linear_key, float strength,
                       const std::vector<float>& stored, const std::vector<float>& w1, const std::vector<float>& w2,
                       bool swap_halves = false) {
  const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::fold, linear_key);
  require(bytes > 0, "a kron file has no fold factors");
  Buffer<std::uint8_t> scratch(bytes);
  Buffer<float> weight(stored.size());
  CUDA_CHECK(cudaMemcpyAsync(weight.pointer, stored.data(), stored.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  const auto factors = lora::read_factors(stack, lora::Apply::fold, linear_key, scratch.pointer, stream);
  require(factors.size() == 1 && factors[0].w1 != nullptr && factors[0].rank == 0, "the kron factors did not read back");
  const int full_rows = int(stored.size() / cols);
  lora::fold(weight.pointer, full_rows, cols, factors, stream);
  std::vector<float> got(stored.size());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), weight.pointer, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  float worst = 0.f;
  for (int r = 0; r < full_rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const std::size_t at = std::size_t(r) * cols + c;
      const int local = r - factors[0].row_offset;
      const int src = swap_halves ? (local + rows / 2) % rows : local;
      const float want = local >= 0 && local < rows ? fold_one(stored[at], kron_at(w1, w2, src, c), strength)
                                                   : stored[at];
      require(std::isfinite(got[at]), "non-finite folded weight");
      worst = std::max(worst, std::fabs(got[at] - want));
    }
  return worst;
}

std::vector<float> factors(int r, int c, std::uint64_t seed, float spread) {
  oracle::Random rng(seed);
  std::vector<float> out(std::size_t(r) * std::size_t(c));
  for (float& v : out) v = float(rng.gaussian()) * spread;
  return out;
}

void verify_branch_order(const fs::path& thin, const fs::path& kron, std::span<const lora::Linear> linears) {
  constexpr auto mode = lora::Apply::branch;
  const std::vector<lora::File> files{{thin, 0.25f, mode}, {kron, 0.5f, mode}, {thin, 0.75f, mode}};
  auto stack = lora::open(files, linears);
  const auto host = lora::read_host(stack, mode, key);
  const auto bytes = lora::factor_bytes(stack, mode, key);
  constexpr auto elem = sizeof(__nv_bfloat16);
  require(bytes == 2 * (padded(cols * elem) + padded(rows * elem)) +
                       padded(r1 * c1 * elem) + padded(r2 * c2 * elem),
          "mixed branch factor bytes differ");
  require(host.size() == 3 && host[0].rank == 1 && host[1].r1 == r1 && host[2].rank == 1 &&
              host[0].scale == 0.25f && host[1].scale == 0.5f && host[2].scale == 0.75f,
          "mixed branch host factors lost adapter order");
  Buffer<std::uint8_t> scratch(bytes);
  PinnedUploader uploader("lora_test", 1 << 20, 1);
  const auto device = lora::read_factors(stack, mode, key, scratch.pointer, nullptr, &uploader);
  uploader.drain();
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  require(device.size() == 3 && device[0].rank == 1 && device[1].w1 && device[1].w2 && device[2].rank == 1 &&
              device[0].scale == 0.25f && device[1].scale == 0.5f && device[2].scale == 0.75f,
          "mixed branch device factors lost adapter order");

  stack.files[1].strength = 0.f;
  const auto grouped = lora::read_host(stack, mode, key);
  require(grouped.size() == 1 && grouped[0].rank == 8 && grouped[0].w1.empty(),
          "disabled LoKr prevented ordinary LoRA grouping");
}

}

int main() {
  return check::run("lora_lokr_fold", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const check::ScratchDir tmp("lora_lokr_fold");
    const std::vector<lora::Linear> linears = {{key, rows, cols}, {fc1_key, rows + 2, cols}};

    std::vector<TensorBuf> bufs;
    const std::vector<float> w1 = add_bf16(bufs, std::string(key) + ".lokr_w1", r1, c1, factors(r1, c1, 0x10C0A7, 0.02f));
    const std::vector<float> w2 = add_bf16(bufs, std::string(key) + ".lokr_w2", r2, c2, factors(r2, c2, 0x2E45, 0.02f));
    add_alpha(bufs, std::string(key) + ".alpha", 1.f);
    const fs::path kron_path = tmp.dir / "lokr.safetensors";
    write_tensors(kron_path, bufs);
    const lora::RefDims ref_dims{.blocks = 1, .hidden = cols, .ffn = rows, .heads = 1, .head_dim = cols};
    const auto ref_error = check::error_of([&] { lora::RefBranch::open(kron_path, ref_dims); });
    require(ref_error.find("LoKr supports :fold and :branch only.") != std::string::npos,
            "ref mode must report unsupported LoKr even when the adapter has alpha metadata");

    const lora::Stack stack = lora::open(std::vector<lora::File>{{kron_path, 1.f}}, linears);
    require(lora::factor_bytes(stack, lora::Apply::fold, key) ==
                padded(std::size_t(r1) * c1 * 2) + padded(std::size_t(r2) * c2 * 2),
            "factor_bytes does not count the kron factors");

    const std::vector<lora::HostFactors> host = lora::read_host(stack, lora::Apply::fold, key);
    require(host.size() == 1, "read_host does not report the kron factors");
    require(host[0].r1 == r1 && host[0].c1 == c1 && host[0].r2 == r2 && host[0].c2 == c2, "read_host lost the kron shape");
    require(host[0].w1.size() == std::size_t(r1) * c1 && host[0].w2.size() == std::size_t(r2) * c2,
            "read_host copied the wrong number of values");
    for (std::size_t i = 0; i < w1.size(); ++i) require(__bfloat162float(host[0].w1[i]) == w1[i], "read_host w1 differs");
    for (std::size_t i = 0; i < w2.size(); ++i) require(__bfloat162float(host[0].w2[i]) == w2[i], "read_host w2 differs");

    std::vector<float> stored = factors(rows, cols, 0x5EED, 3.f);
    for (std::size_t i = 0; i < stored.size(); ++i) stored[i] += (i % 7 == 0) ? 0.5f : -0.25f;

    constexpr cudaStream_t stream = nullptr;
    require(worst_difference(stream, stack, key, 1.f, stored, w1, w2) == 0.f, "the kron fold at strength 1 differs");
    const lora::Stack half = lora::open(std::vector<lora::File>{{kron_path, 0.5f}}, linears);
    require(worst_difference(stream, half, key, 0.5f, stored, w1, w2) == 0.f, "the kron fold at strength 0.5 differs");

    std::vector<TensorBuf> fc1;
    add_bf16(fc1, std::string(diffusers_fc1) + ".lokr_w1", r1, c1, w1);
    add_bf16(fc1, std::string(diffusers_fc1) + ".lokr_w2", r2, c2, w2);
    const fs::path fc1_path = tmp.dir / "diffusers.safetensors";
    write_tensors(fc1_path, fc1);
    const lora::KeyPolicy diffusers_policy{.alias = [](std::string_view name) -> std::optional<lora::Alias> {
      if (name == lora::strip_prefixes(diffusers_fc1)) return lora::Alias{fc1_key, 1, true};
      return std::nullopt;
    }};
    const auto diffusers = lora::open(std::vector<lora::File>{{fc1_path, 0.5f}}, linears, diffusers_policy);
    const auto diffusers_host = lora::read_host(diffusers, lora::Apply::fold, fc1_key);
    require(diffusers_host.size() == 1 && diffusers_host[0].row_offset == 1 && diffusers_host[0].swap_kron_halves,
            "lost the Diffusers row slice or gate/up permutation");
    const auto padded_stored = factors(rows + 2, cols, 0x5EED, 3.f);
    require(worst_difference(stream, diffusers, fc1_key, 0.5f, padded_stored, w1, w2, true) == 0.f,
            "the sliced Diffusers fc1 fold differs after swapping gate/up rows");

    std::vector<TensorBuf> thin;
    add_bf16(thin, std::string(key) + ".lora_A.weight", 1, cols, factors(1, cols, 0xA, 0.02f));
    add_bf16(thin, std::string(key) + ".lora_B.weight", rows, 1, factors(rows, 1, 0xB, 0.02f));
    const fs::path thin_path = tmp.dir / "lora.safetensors";
    write_tensors(thin_path, thin);
    const auto mixed = lora::open(std::vector<lora::File>{{kron_path}, {thin_path}}, linears);
    Buffer<std::uint8_t> mixed_scratch(lora::factor_bytes(mixed, lora::Apply::fold, key));
    const auto ordered = lora::read_factors(mixed, lora::Apply::fold, key, mixed_scratch.pointer, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(ordered.size() == 2 && ordered[0].w1 && ordered[1].rank == 1, "mixed factors lost adapter order");
    verify_branch_order(thin_path, kron_path, linears);

    std::vector<TensorBuf> wide;
    add_bf16(wide, std::string(key) + ".lokr_w1", r1, c1, factors(r1, c1, 0x10C0A7, 0.02f));
    add_bf16(wide, std::string(key) + ".lokr_w2", r2, 5, factors(r2, 5, 0x2E45, 0.02f));
    const fs::path wide_path = tmp.dir / "wide.safetensors";
    write_tensors(wide_path, wide);
    const std::string shape_error = check::error_of([&] { lora::open(std::vector<lora::File>{{wide_path, 1.f}}, linears); });
    require(shape_error.find(", the linear is 24 x 16") != std::string::npos,
            "a mis-shaped kron must name the linear, got: " + shape_error);

    std::vector<TensorBuf> lone;
    add_bf16(lone, std::string(key) + ".lokr_w2", r2, c2, factors(r2, c2, 0x2E45, 0.02f));
    const fs::path lone_path = tmp.dir / "lone.safetensors";
    write_tensors(lone_path, lone);
    const std::string pair_error = check::error_of([&] { lora::open(std::vector<lora::File>{{lone_path, 1.f}}, linears); });
    require(pair_error.find("lokr_w2") != std::string::npos && pair_error.find("has no .lokr_w1") != std::string::npos,
            "a lone lokr_w2 must be refused, got: " + pair_error);

    std::printf("kron fold matches the oracle at strengths 1.0 and 0.5 and with Diffusers gate/up order\n");
  });
}
