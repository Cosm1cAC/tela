// L0: the dense attention paths against the FP64 oracle on S1-01's dumps and attn-1's stress inputs. Per head, a path's
// rel L2 must not exceed the reference kernel's (Sage) plus the BF16 rounding floor of the output. Prints each case's
// output hash (the bit-lock against our previous build). H3_BENCH=1 times the launch shapes at 0.92 MP instead.
#include "attn_oracle.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace h3;

const fs::path data = std::getenv("H3_DATA") ? fs::path(std::getenv("H3_DATA")) : fs::path("/media/zuppif/Cancro/h3-engine-data");
const fs::path dumps = data / "S1-01/h5-dumps/crush05-dump/dump";
const fs::path goldens = data / "pattn1/goldens";

struct Device {
  template <class T>
  static T* alloc(std::size_t count) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    return static_cast<T*>(p);
  }
};

float bf16(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// One case on the device: q, k, v as [heads, rows, 128] BF16, normed and k centred: Sage's own input.
// [Agent] k as the case's reference kernel received it: Lean centres k before Sage on the 3090, stock Sage on the 4090
// gets it uncentred, so our phase A centres it there. A goldens inputs file says which with an `is_centred` tensor.
struct Case {
  std::string name;
  int heads = 0, rows = 0;
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr;
  attn::Input input = attn::Input::centred;
};

Case upload(const std::string& name, const Safetensors& file) {
  const TensorView& q = file.at("q");
  Case c{name, int(q.shape[1]), int(q.shape[2])};
  auto put = [&](const char* key) {
    const TensorView& t = file.at(key);
    auto* d = Device::alloc<__nv_bfloat16>(t.bytes / 2);
    CUDA_CHECK(cudaMemcpy(d, t.data, t.bytes, cudaMemcpyHostToDevice));
    return d;
  };
  c.q = put("q"), c.k = put("k"), c.v = put("v");
  const auto& names = file.names();
  if (std::find(names.begin(), names.end(), "is_centred") != names.end() &&
      *reinterpret_cast<const std::int32_t*>(file.at("is_centred").data) == 0)
    c.input = attn::Input::normed;
  return c;
}

// [Agent] For a GPU without the 0.92 MP dump: the same shape, seeded Gaussian rows (k centred like Sage's input), so a
// timing exists everywhere; the bench prints which input it ran.
Case synthetic(int heads, int rows) {
  Case c{"synthetic_092mp", heads, rows};
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  std::vector<__nv_bfloat16> host(n);
  std::uint64_t state = 0x9E3779B97F4A7C15ull;
  auto gauss = [&] {
    auto next = [&] {
      state ^= state << 13, state ^= state >> 7, state ^= state << 17;
      return (double(state >> 11) + 0.5) * 0x1p-53;
    };
    return float(std::sqrt(-2 * std::log(next())) * std::cos(6.283185307179586 * next()));
  };
  auto put = [&] {
    for (auto& x : host) x = __float2bfloat16(gauss());
    auto* d = Device::alloc<__nv_bfloat16>(n);
    CUDA_CHECK(cudaMemcpy(d, host.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
  };
  c.q = put(), c.k = put(), c.v = put();
  return c;
}

void release(Case& c) {
  CUDA_CHECK(cudaFree(c.q));
  CUDA_CHECK(cudaFree(c.k));
  CUDA_CHECK(cudaFree(c.v));
}

// Runs one path on the case: phase A, then the kernel in `shape`; returns the output [rows, heads * 128] on the device.
struct Run {
  attn::Source src;
  std::int32_t* order = nullptr;
  void* workspace = nullptr;
  attn::DenseOperands ops;
  __nv_bfloat16* out = nullptr;
};

Run prepare_run(attn::Path path, const Case& c) {
  Run r;
  r.src = {.q = c.q, .k = c.k, .v = c.v, .row_stride = attn::head_dim, .head_stride = 1LL * c.rows * attn::head_dim,
           .input = c.input, .queries = c.rows};
  std::vector<std::int32_t> order(std::size_t(c.heads) * c.rows);
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = std::int32_t(i % c.rows);
  r.order = Device::alloc<std::int32_t>(order.size());
  CUDA_CHECK(cudaMemcpy(r.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice));
  r.workspace = Device::alloc<char>(attn::dense_bytes(path, c.rows, c.heads));
  r.ops = attn::carve_dense(path, r.workspace, c.rows, c.heads);
  r.out = Device::alloc<__nv_bfloat16>(std::size_t(c.rows) * c.heads * attn::head_dim);
  return r;
}

void launch(attn::Path path, const Case& c, const Run& r, attn::Shape shape) {
  attn::prepare_dense(path, r.src, r.order, c.rows, c.heads, r.ops, nullptr);
  attn::run_dense(path, r.src, r.order, c.rows, c.heads, r.ops, shape, r.out, nullptr);
}

void release(Run& r) {
  CUDA_CHECK(cudaFree(r.order));
  CUDA_CHECK(cudaFree(r.workspace));
  CUDA_CHECK(cudaFree(r.out));
}

std::uint64_t fnv1a(const std::vector<std::uint16_t>& x) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::uint16_t v : x) {
    h = (h ^ (v & 0xff)) * 1099511628211ull;
    h = (h ^ (v >> 8)) * 1099511628211ull;
  }
  return h;
}

// rel L2 of [queries, 128] values against the oracle's head
double rel_l2(const double* want, int queries, auto&& got) {
  double diff = 0, norm = 0;
  for (int i = 0; i < queries; ++i)
    for (int d = 0; d < attn::head_dim; ++d) {
      const double w = want[std::size_t(i) * attn::head_dim + d], e = got(i, d) - w;
      diff += e * e, norm += w * w;
    }
  return std::sqrt(diff / norm);
}

const std::vector<attn::Shape> shapes = {{4, 3}, {8, 3}, {8, 4}};

// [Agent] The bar per head is Sage's own error plus the floor of a BF16 output (the oracle rounded to BF16): both
// outputs are BF16, so differences below that floor are rounding, not kernel error.
int check(attn::Path path, const Case& c, const fs::path& oracle_file, const fs::path& ref_file, attn::Shape shape) {
  const Safetensors oracle(oracle_file), ref(ref_file);
  const TensorView& rows_t = oracle.at("rows");
  const int queries = int(rows_t.shape[0]);
  const auto* rows = reinterpret_cast<const std::int32_t*>(rows_t.data);
  const auto* want = reinterpret_cast<const double*>(oracle.at("oracle").data);
  // [Agent] The reference of each path is the GPU's own dense kernel in ComfyUI: Sage's Triton kernel (INT8 QK, FP16 P·V)
  // for mma_int8_f16, Sage's sm_89 FP8 kernel for mma_fp8 (attn-1's 4090 arm).
  // mma_int8 (u8 x s8 P·V) is another precision class: its bar is comfy-kitchen's INT8 attention, the class's reference.
  const std::string arm = path == attn::Path::mma_fp8 ? "arm_sage_fp8" : path == attn::Path::mma_int8 ? "arm_kitchen_int8" : "arm_sage_lean";
  const bool has_arm = std::find(ref.names().begin(), ref.names().end(), arm) != ref.names().end();
  const auto* sage = has_arm ? reinterpret_cast<const std::uint16_t*>(ref.at(arm).data) : nullptr;

  Run r = prepare_run(path, c);
  launch(path, c, r, shape);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::uint16_t> out(std::size_t(c.rows) * c.heads * attn::head_dim), other(out.size());
  CUDA_CHECK(cudaMemcpy(out.data(), r.out, out.size() * 2, cudaMemcpyDeviceToHost));
  // [Agent] A row's arithmetic does not depend on the launch shape (same tiles, same order, same per-lane ops), so every
  // shape the bench may time must give the picked shape's bits.
  int failed = 0;
  for (attn::Shape s : shapes) {
    if (s.warps == shape.warps && s.stages == shape.stages) continue;
    launch(path, c, r, s);
    CUDA_CHECK(cudaMemcpy(other.data(), r.out, other.size() * 2, cudaMemcpyDeviceToHost));
    if (other != out) {
      ++failed;
      std::printf("  %s: shape %dx%d differs from %dx%d\n", c.name.c_str(), s.warps, s.stages, shape.warps, shape.stages);
    }
  }
  release(r);

  std::vector<double> ours(c.heads), bar(c.heads);
  for (int h = 0; h < c.heads; ++h) {
    const double* w = want + std::size_t(h) * queries * attn::head_dim;
    ours[h] = rel_l2(w, queries, [&](int i, int d) {
      return double(bf16(out[(std::size_t(rows[i]) * c.heads + h) * attn::head_dim + d]));
    });
    if (!has_arm) continue;
    const double sage_err = rel_l2(w, queries, [&](int i, int d) {
      return double(bf16(sage[(std::size_t(h) * queries + i) * attn::head_dim + d]));
    });
    const double floor = rel_l2(w, queries, [&](int i, int d) {
      return double(float(__nv_bfloat16(float(w[std::size_t(i) * attn::head_dim + d]))));
    });
    bar[h] = sage_err + floor;
    if (!(ours[h] <= bar[h])) {
      ++failed;
      std::printf("  %s head %d: rel L2 %.3e > bar %.3e (Sage %.3e + floor %.3e)\n", c.name.c_str(), h, ours[h], bar[h], sage_err, floor);
    }
  }
  auto median = [](std::vector<double> x) {
    std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
    return x[x.size() / 2];
  };
  const char* label = path == attn::Path::mma_fp8 ? "mma_fp8" : path == attn::Path::mma_int8 ? "mma_int8" : "mma_int8_f16";
  if (!has_arm) {
    std::printf("%s %s: rows %d heads %d: rel L2 median %.3e max %.3e; not judged, no %s yet; hash %016llx\n", label,
                c.name.c_str(), c.rows, c.heads, median(ours), *std::max_element(ours.begin(), ours.end()), arm.c_str(),
                (unsigned long long)fnv1a(out));
    return 0;
  }
  std::printf("%s %s: rows %d heads %d: rel L2 median %.3e max %.3e, bar median %.3e; %d of %d heads over; hash %016llx\n", label,
              c.name.c_str(), c.rows, c.heads, median(ours), *std::max_element(ours.begin(), ours.end()), median(bar), failed,
              c.heads, (unsigned long long)fnv1a(out));
  return failed;
}

// Times every launch shape on the 0.92 MP dump: phase A and the kernel, 2 warm-up calls, then calls for ~3 s per shape.
Case tile_from_file(const std::string& name, const Safetensors& file, int target_rows) {
  const TensorView& q = file.at("q");
  const int heads = int(q.shape[1]), src_rows = int(q.shape[2]);
  Case c{name, heads, target_rows};
  auto put = [&](const char* key) {
    const TensorView& t = file.at(key);
    const auto* src = reinterpret_cast<const std::uint16_t*>(t.data);
    std::vector<std::uint16_t> dst(std::size_t(heads) * target_rows * attn::head_dim);
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < target_rows; ++r)
        std::memcpy(&dst[(std::size_t(h) * target_rows + r) * attn::head_dim],
                    &src[(std::size_t(h) * src_rows + (r % src_rows)) * attn::head_dim], attn::head_dim * 2);
    auto* d = Device::alloc<__nv_bfloat16>(dst.size());
    CUDA_CHECK(cudaMemcpy(d, dst.data(), dst.size() * 2, cudaMemcpyHostToDevice));
    return d;
  };
  c.q = put("q"), c.k = put("k"), c.v = put("v");
  const auto& names = file.names();
  if (std::find(names.begin(), names.end(), "is_centred") != names.end() &&
      *reinterpret_cast<const std::int32_t*>(file.at("is_centred").data) == 0)
    c.input = attn::Input::normed;
  return c;
}

void bench(attn::Path path, const gpu::Facts& facts) {
  const fs::path file = data / "S1-01/h3-nsys/crush092-nsys/dump/step0/block0.safetensors";
  const fs::path real05 = goldens / "dense_s0_b0.inputs.safetensors";
  const int want_rows = std::getenv("H3_ROWS") ? std::atoi(std::getenv("H3_ROWS")) : 0;
  Case c = [&] {
    if (want_rows > 0 && fs::exists(file)) return tile_from_file("real_tiled_" + std::to_string(want_rows), Safetensors(file), want_rows);
    if (want_rows > 0 && fs::exists(real05)) return tile_from_file("real05_tiled_" + std::to_string(want_rows), Safetensors(real05), want_rows);
    if (fs::exists(file)) return upload("dense_092mp_b0", Safetensors(file));
    if (fs::exists(real05)) return tile_from_file("real05_tiled_30310", Safetensors(real05), 30310);
    return synthetic(56, want_rows > 0 ? want_rows : 30310);
  }();
  // [Agent] H3_HEADS=8 times the first heads only: a profiler replays each launch many times, and a 56-head launch
  // instrumented that way outlives the display watchdog.
  if (const char* heads = std::getenv("H3_HEADS")) c.heads = std::min(c.heads, std::atoi(heads));
  Run r = prepare_run(path, c);
  const double flops = 4.0 * c.rows * double(c.rows) * attn::head_dim * c.heads;
  cudaEvent_t a, b, e;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventCreate(&e));
  const attn::Shape pick = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
  std::printf("bench %s: rows %d heads %d, picked shape %dx%d\n", c.name.c_str(), c.rows, c.heads, pick.warps, pick.stages);
  // [Agent] Two repeats, the shapes in a fresh random order each time, so clock drift and heat do not favour one.
  // [Agent] H3_SHAPE=8x3 times one shape only (a profiler run wants exactly one kind of launch).
  std::vector<attn::Shape> order = shapes;
  if (const char* only = std::getenv("H3_SHAPE")) {
    const attn::Shape one{std::atoi(only), std::atoi(std::strchr(only, 'x') + 1)};
    order = {one};
  }
  std::srand(unsigned(std::time(nullptr)));
  for (int repeat = 0; repeat < 2; ++repeat) {
    for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[std::size_t(std::rand()) % i]);
    for (attn::Shape shape : order) {
      for (int i = 0; i < 2; ++i) launch(path, c, r, shape);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto t0 = std::chrono::system_clock::now();
      double prep = 0, kern = 0;
      int calls = 0;
      while (std::chrono::duration<double>(std::chrono::system_clock::now() - t0).count() < 2.0) {
        CUDA_CHECK(cudaEventRecord(a));
        attn::prepare_dense(path, r.src, r.order, c.rows, c.heads, r.ops, nullptr);
        CUDA_CHECK(cudaEventRecord(b));
        attn::run_dense(path, r.src, r.order, c.rows, c.heads, r.ops, shape, r.out, nullptr);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms_a, ms_b;
        CUDA_CHECK(cudaEventElapsedTime(&ms_a, a, b));
        CUDA_CHECK(cudaEventElapsedTime(&ms_b, b, e));
        prep += ms_a, kern += ms_b, ++calls;
      }
      const double t_start = std::chrono::duration<double>(t0.time_since_epoch()).count();
      const double t_end = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
      std::printf("bench %s shape %dx%d: calls %d, phase A %.3f ms, kernel %.3f ms (%.1f TOPS-eq), window %.3f-%.3f\n",
                  path == attn::Path::mma_fp8 ? "mma_fp8" : path == attn::Path::mma_int8 ? "mma_int8" : "mma_int8_f16", shape.warps, shape.stages, calls, prep / calls,
                  kern / calls, flops / (kern / calls * 1e-3) * 1e-12, t_start, t_end);
    }
  }
  release(r);
  release(c);
}

}  // namespace

int main() {
  const gpu::Facts facts = gpu::read(0);
  if (!fs::exists(goldens) && !std::getenv("H3_BENCH")) {
    std::fprintf(stderr, "skipped: %s is missing (attn-1's goldens)\n", goldens.c_str());
    return 77;
  }
  // [Agent] Every dense path this GPU supports, so one command fills both GPUs' cells.
  int failed = 0;
  for (attn::Path path : {attn::Path::mma_int8_f16, attn::Path::mma_fp8, attn::Path::mma_int8}) {
    if (!gpu::supported(path, facts)) continue;
    if (const char* only_path = std::getenv("H3_PATH")) {
      const char* pname = path == attn::Path::mma_fp8 ? "mma_fp8" : path == attn::Path::mma_int8 ? "mma_int8" : "mma_int8_f16";
      if (std::strcmp(only_path, pname) != 0) continue;
    }
    const attn::Shape shape = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
    auto run = [&](const std::string& name, const fs::path& inputs) {
      const fs::path oracle = goldens / (name + ".oracle.safetensors"), ref = goldens / (name + ".ref.safetensors");
      if (!fs::exists(inputs) || !fs::exists(oracle) || !fs::exists(ref)) {
        std::printf("%s: skipped, %s or its goldens are missing\n", name.c_str(), inputs.c_str());
        return;
      }
      Case c = upload(name, Safetensors(inputs));
      failed += check(path, c, oracle, ref, shape);
      release(c);
    };
    if (std::getenv("H3_BENCH")) {
      bench(path, facts);
      continue;
    }
    for (int block : {0, 1, 24, 49}) {
      const std::string name = "dense_s0_b" + std::to_string(block);
      const fs::path own = goldens / (name + ".inputs.safetensors");
      run(name, fs::exists(own) ? own : dumps / "step0" / ("block" + std::to_string(block) + ".safetensors"));
    }
    for (const char* stress : {"long_real", "long_noise", "sink12"})
      run(std::string("stress_") + stress, goldens / ("stress_" + std::string(stress) + ".inputs.safetensors"));
  }
  return failed ? 1 : 0;
}
