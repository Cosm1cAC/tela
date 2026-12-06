#include "test_gpu_utils.h"

#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "gpu/profile.h"
#include "h3/engine.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/lora_policy.h"
#include "models/h3/pipeline.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
constexpr std::size_t k_mib = std::size_t(1) << 20;

using test_gpu::VramScope;

void write_raw(const fs::path& path, std::string_view data) {
  std::FILE* f = os::open_file_write(path);
  check::require(f != nullptr && std::fwrite(data.data(), 1, data.size(), f) == data.size(), "write: " + path.string());
  std::fclose(f);
}

void test_heap_va_lifecycle() {
  int cur_dev = -1;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  const VramScope baseline;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  {
    Heap heap;
    check::require(heap.base_address() == 0 && heap.reserved() == 0 && heap.device() == -1, "fresh Heap must be empty");

    constexpr std::size_t k_words = (4 * k_mib) / sizeof(std::uint32_t);
    std::vector<std::uint32_t> pattern(k_words), got(k_words);
    for (std::size_t i = 0; i < k_words; ++i) pattern[i] = static_cast<std::uint32_t>(i * 2654435761u + 17u);

    auto* p0 = static_cast<std::uint32_t*>(heap.alloc(4 * k_mib));
    CUDA_CHECK(cudaMemcpyAsync(p0, pattern.data(), 4 * k_mib, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::uintptr_t base0 = heap.base_address();
    check::require(base0 != 0 && heap.reserved() > 0 && heap.mapped() >= 4 * k_mib && heap.device() == cur_dev,
                   "Heap::alloc must reserve VA and map pages");

    heap.align_granularity();
    const std::size_t tail = heap.used();
    heap.reserve_host(tail + 2 * k_mib, tail);
    (void)heap.alloc_unmapped(2 * k_mib);
    std::memset(heap.host_mut_at(tail), 0x5A, 2 * k_mib);

    heap.reset();
    check::require(heap.used() == 0 && heap.mapped() == 0 && !heap.has_host() && heap.base_address() == base0 &&
                       heap.device() == cur_dev && Pinned::total_pinned_bytes() == baseline.pins0,
                   "same-device Heap::reset must preserve VA and free pages + pins");
    (void)heap.alloc(2 * k_mib);
    check::require(heap.base_address() == base0, "post-reset alloc must reuse VA");

    heap.release_va();
    heap.release_va();
    check::require(heap.base_address() == 0 && heap.reserved() == 0 && heap.mapped() == 0 && heap.device() == -1 &&
                       !heap.has_host(),
                   "Heap::release_va must free VA and pages idempotently");
    baseline.check_clean("Heap::release_va");

    auto* p2 = static_cast<std::uint32_t*>(heap.alloc(4 * k_mib));
    check::require(heap.base_address() != 0 && heap.device() == cur_dev, "Heap must re-reserve VA after release_va");
    CUDA_CHECK(cudaMemcpyAsync(p2, pattern.data(), 4 * k_mib, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    heap.park(stream);
    check::require(heap.is_parked() && heap.mapped() == 0, "park must unmap pages");
    heap.restore(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(got.data(), p2, 4 * k_mib, cudaMemcpyDeviceToHost));
    check::require(!heap.is_parked() && got == pattern, "re-reserved Heap corrupted across park/restore");
  }

  baseline.check_clean("~Heap");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_graph_cache_blas_and_overlap() {
  model::DitGraphCache cache;
  const model::WarmShapeKey s1{.rows = 1024, .qkv_chunk = 0, .swiglu_chunk = 2048};
  cache.mark_warmed(s1);
  cache.clear();
  check::require(cache.entries.empty() && cache.warmed_shapes.empty() && !cache.is_warmed(s1) && cache.clock == 0,
                 "DitGraphCache::clear must clear entries and warmed_shapes");
  cache.mark_warmed(s1);
  static_cast<model::GraphCache<model::GraphKey, model::GraphPerfSnapshot, model::k_max_graph_entries,
                                model::WarmShapeKey>&>(cache)
      .clear();
  check::require(cache.warmed_shapes.empty() && !cache.is_warmed(s1), "base GraphCache::clear must clear warmed_shapes");

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  constexpr int k_dim = 16;
  constexpr std::size_t k_elems = std::size_t(k_dim) * k_dim, k_bytes = k_elems * sizeof(float);
  std::vector<float> h_a(k_elems, 0.f), h_b(k_elems, 0.f), h_c(k_elems, 0.f);
  for (int i = 0; i < k_dim; ++i) h_a[std::size_t(i) * k_dim + i] = 2.f, h_b[std::size_t(i) * k_dim + i] = 3.f;
  Arena arena;
  arena.resize(3 * k_bytes + 4096);
  auto *d_a = reinterpret_cast<float*>(arena.at(0)), *d_b = reinterpret_cast<float*>(arena.at(k_bytes)),
       *d_c = reinterpret_cast<float*>(arena.at(2 * k_bytes));
  CUDA_CHECK(cudaMemcpyAsync(d_a, h_a.data(), k_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), k_bytes, cudaMemcpyHostToDevice, stream));
  linear::sgemm_rm(false, false, k_dim, k_dim, k_dim, 1.f, d_a, k_dim, d_b, k_dim, 0.f, d_c, k_dim, false, nullptr, 0,
                   stream);
  CUDA_CHECK(cudaMemcpyAsync(h_c.data(), d_c, k_bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int i = 0; i < int(k_elems); ++i)
    check::require(std::fabs(h_c[i] - ((i / k_dim == i % k_dim) ? 6.f : 0.f)) < 1e-4f, "cuBLASLt GEMM mismatch");
  arena.release();
  CUDA_CHECK(cudaStreamDestroy(stream));

  std::atomic<int> ov_a{0}, ov_b{0};
  int saw_a = 0, saw_b = 0;
  auto make_enc = [](std::atomic<int>& active, bool enable, int& saw) {
    engine::Encoders enc{};
    enc.prepare = [](const h3_inputs&, const engine::Geometry&, bool, bool, bool, bool, bool) {};
    enc.should_overlap = [enable] { return enable; };
    enc.set_overlap = [&active](bool on) { active.fetch_add(on ? 1 : -1, std::memory_order_acq_rel); };
    enc.prompt = [&active, &saw](const h3_inputs&, const engine::Geometry&) {
      saw = active.load(std::memory_order_acquire);
      return engine::Prompt{std::vector<__nv_bfloat16>(std::size_t(4) * model::text_dim), std::vector<std::uint8_t>(4, 1)};
    };
    enc.sheets = [](const h3_inputs&, const engine::Geometry& g) {
      const int h = g.sheets[0].height / 16, w = g.sheets[0].width / 16;
      return std::vector<engine::Sheet>{{std::vector<float>(std::size_t(24) * h * w, 1.f), h, w, {}}};
    };
    return enc;
  };
  std::vector<std::uint8_t> rgb(std::size_t(64) * 64 * 3, 42);
  h3_inputs in{};
  in.prompt = "overlap", in.sheet = rgb.data(), in.sheet_width = 64, in.sheet_height = 64, in.width = 64, in.height = 64,
  in.frames = 1;
  engine::PackSettings ps{};
  ps.audio_mode = engine::AudioMode::none;
  const engine::Geometry g = engine::geometry(in, ps);
  engine::Cache ca("a", make_enc(ov_a, true, saw_a)), cb("b", make_enc(ov_b, false, saw_b));
  (void)ca.refresh(in, g), (void)cb.refresh(in, g);
  check::require(saw_a == 1 && ov_a.load() == 0 && saw_b == 0 && ov_b.load() == 0, "Cache overlap must be per-instance");
}

void test_engine_rollback_and_free_vram() {
  int cur_dev = -1;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  const VramScope baseline;

  const fs::path bad_hdr = check::scratch("lifecycle_corrupt_hdr.safetensors"),
                 stub_a = check::scratch("lifecycle_stub_a.safetensors"),
                 stub_b = check::scratch("lifecycle_stub_b.safetensors"),
                 bad_lora = check::scratch("lifecycle_bad_lora.safetensors"),
                 ok_lora = check::scratch("lifecycle_ok_lora.safetensors");
  write_raw(bad_hdr, "not safetensors"), write_raw(bad_lora, "bad lora");
  {
    constexpr int k_rank = 4, k_cols = model::heads * model::head_dim;
    std::vector<std::uint16_t> w(64, 0x3f80), a(std::size_t(k_rank) * k_cols, 0x3c00),
        b(std::size_t(model::hidden) * k_rank, 0x3c00);
    auto tv = [](const std::vector<std::uint16_t>& v, std::vector<std::int64_t> shape) {
      return TensorView{Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(v.data()), v.size() * 2};
    };
    const std::vector<std::pair<std::string, TensorView>> h3_stub{{"blocks.0.attn.qkv_proj.weight", tv(w, {8, 8})}};
    write_safetensors(stub_a, h3_stub), write_safetensors(stub_b, h3_stub);
    write_safetensors(ok_lora, std::vector<std::pair<std::string, TensorView>>{
                                   {"blocks.0.attn.out_proj.lora_A.weight", tv(a, {k_rank, k_cols})},
                                   {"blocks.0.attn.out_proj.lora_B.weight", tv(b, {model::hidden, k_rank})}});
  }

  const std::string opt_bad_hdr = "checkpoint=" + bad_hdr.string(), opt_stub_b = "checkpoint=" + stub_b.string(),
                    opt_bad_lora = "lora=" + bad_lora.string() + ":1.0:branch",
                    opt_ok_lora = "lora=" + ok_lora.string() + ":1.0:branch";
  const char *a_bad_hdr[] = {opt_bad_hdr.c_str()}, *a_stub_b[] = {opt_stub_b.c_str()},
             *a_bad_lora[] = {opt_bad_lora.c_str()}, *a_ok_lora[] = {opt_ok_lora.c_str()};
  check::require(h3_open(a_bad_hdr, 1) == nullptr && std::strlen(h3_error(nullptr)) > 0, "failed h3_open");
  baseline.check_clean("failed h3_open");
  check::require(h3_open(a_stub_b, 1) == nullptr && std::strlen(h3_error(nullptr)) > 0, "mid-load failed h3_open");
  baseline.check_clean("mid-load failed h3_open");

  struct LocalModelPipeline final : engine::Pipeline {
    model::Model model;
    fs::path ckpt;
    bool* destroyed = nullptr;

    explicit LocalModelPipeline(fs::path c, bool* d) : ckpt(std::move(c)), destroyed(d) {}
    void release_model() {
      model.graph_cache.reset();
      plan::close(model.plan);
      model.arena.release();
      model.branch_heap.release_va();
      model.ref_lora.reset();
      model.refiner_pinned.reset();
      model.heap.release_va();
    }
    ~LocalModelPipeline() override {
      release_model();
      if (destroyed) *destroyed = true;
    }
    engine::ModelSpec spec() const override { return {"h3", model::block_count, 32, 24, 24.f, true, true}; }
    engine::RenderMeta meta() const override { return {}; }
    void configure(const engine::Options& opts, const gpu::Profile&, cudaStream_t stream, h3_progress_fn,
                   void*) override {
      if (opts.checkpoint != ckpt) {
        release_model();
        throw std::runtime_error("simulated mid-load failure");
      }
      if (!opts.loras.empty()) {
        const lora::Stack stack = lora::open(opts.loras, model::linears(), model::lora_policy());
        model.branch_heap.reset();
        std::size_t bytes = 0;
        for (const auto& [name, entries] : stack.by_target)
          if (name.starts_with("diffusion_model."))
            bytes += lora::factor_bytes(stack, lora::Apply::branch, name);
        if (bytes > 0) (void)model.branch_heap.alloc(bytes);
        gpu::sync_setup(stream);
      }
    }
    engine::RenderResult render(const h3_inputs&, cudaStream_t, h3_progress_fn, void*) override { return {}; }
    void free_vram(cudaStream_t stream) override {
      model.graph_cache.reset();
      model.arena.release();
      if (model.heap.mapped() > 0) model.heap.park(stream, HostPin::unpinned);
      if (model.branch_heap.mapped() > 0) model.branch_heap.park(stream, HostPin::unpinned);
      model.heap.unpin_host();
      model.branch_heap.unpin_host();
      gpu::sync_setup(stream);
    }
  };

  bool pipe_destroyed = false;
  {
    auto e = std::make_unique<h3_engine>();
    e->options.device = cur_dev, e->options.checkpoint = stub_a, e->gpu_name = "test-gpu";
    e->profile = gpu::pick(gpu::read(cur_dev), {});
    e->family = engine::probe_family_path(stub_a);
    CUDA_CHECK(cudaStreamCreate(&e->stream));

    auto pipe = std::make_unique<LocalModelPipeline>(stub_a, &pipe_destroyed);
    auto* p = pipe.get();
    p->model.profile = e->profile;
    p->model.plan = plan::open(plan::Settings{});
    (void)p->model.heap.alloc(4 * k_mib);
    p->model.heap.align_granularity();
    const std::size_t tail = p->model.heap.used();
    p->model.heap.reserve_host(tail + 2 * k_mib, tail);
    (void)p->model.heap.alloc_unmapped(2 * k_mib), (void)p->model.branch_heap.alloc(2 * k_mib);
    p->model.arena.resize(4 * k_mib), p->model.refiner_pinned = Pinned::unpinned(k_mib);
    p->model.graph_cache = std::make_unique<model::DitGraphCache>();
    p->model.graph_cache->mark_warmed(model::WarmShapeKey{.rows = 512});
    e->pipeline = std::move(pipe);
    e->last_result.frames.assign(2 * k_mib, 0x7f), e->is_ready = true;

    check::require(h3_free_vram(e.get()) == 0 && !p->model.graph_cache && e->last_result.frames.empty() &&
                       p->model.heap.is_parked() && p->model.heap.mapped() == 0 &&
                       p->model.branch_heap.is_parked() && p->model.arena.capacity() == 0,
                   "h3_free_vram must clear graphs, results, arena, and park heaps");
    baseline.check_clean("h3_free_vram");

    p->model.heap.restore(e->stream), p->model.branch_heap.restore(e->stream), p->model.arena.resize(4 * k_mib);
    p->model.graph_cache = std::make_unique<model::DitGraphCache>();
    check::require(h3_set(e.get(), a_bad_lora, 1) == 1 && e->is_ready, "bad branch LoRA must keep ready state");
    check::require(h3_set(e.get(), a_ok_lora, 1) == 0 && e->is_ready && p->model.branch_heap.mapped() > 0,
                   std::string("valid branch LoRA failed: ") + h3_error(e.get()));
    check::require(h3_set(e.get(), a_bad_hdr, 1) == 1 && e->is_ready, "pre-load reject must keep ready state");
    check::require(h3_set(e.get(), a_stub_b, 1) == 1 && p->model.heap.base_address() == 0 &&
                       p->model.branch_heap.base_address() == 0 && p->model.arena.capacity() == 0 &&
                       !p->model.graph_cache && !p->model.refiner_pinned && !p->model.ref_lora,
                   "mid-load failed h3_set must roll back all VRAM/VA cleanly");
    e->is_ready = false;
    e->pipeline.reset();
    e->family = nullptr;
    check::require(pipe_destroyed && e->stream != nullptr, "rollback must keep stream alive");
    baseline.check_clean("mid-load failed h3_set");

    h3_inputs in{};
    h3_outputs out{};
    check::require(h3_render(e.get(), &in, &out) == 1, "h3_render after failed h3_set must fail");

    const std::string real_ckpt = os::env_var("H3_LIFECYCLE_CHECKPOINT");
    if (!real_ckpt.empty() && fs::is_regular_file(real_ckpt)) {
      const std::string opt_ckpt = "checkpoint=" + real_ckpt;
      const char* a_rec[] = {opt_ckpt.c_str(), "lora=none"};
      check::require(h3_set(e.get(), a_rec, 2) == 0 && e->is_ready && h3_free_vram(e.get()) == 0,
                     std::string("valid h3_set recovery failed: ") + h3_error(e.get()));
      baseline.check_clean("h3_free_vram after recovery");
    } else {
      Heap rec_heap;
      (void)rec_heap.alloc(2 * k_mib);
      check::require(rec_heap.base_address() != 0 && rec_heap.mapped() >= 2 * k_mib, "post-rollback alloc");
    }
  }

  baseline.check_clean("~h3_engine");
  for (const fs::path& p : {bad_hdr, stub_a, stub_b, bad_lora, ok_lora}) { std::error_code ec; fs::remove(p, ec); }
}

}

int main() {
  return test_gpu::run("core_heap_lifecycle", [] {
    test_heap_va_lifecycle();
    test_graph_cache_blas_and_overlap();
    test_engine_rollback_and_free_vram();
  });
}
