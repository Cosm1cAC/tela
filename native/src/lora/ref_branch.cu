// Ref-row-only double-buffered streamed branch LoRA (CodecOPSD).
// Shares BF16 low-rank GEMM, SwiGLU strip materialization, and BF16 packing with branch.cu via lora_internal.cuh.
#include "lora/ref_branch.h"
#include "lora/lora_internal.cuh"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/input.cuh"

#include <algorithm>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace h3::lora {
namespace {

using model::block_count;
using model::ffn;
using model::head_dim;
using model::heads;
using model::hidden;

constexpr std::size_t align_bytes = 256;
constexpr int strip_max = 1024;
constexpr int inner_dim = heads * head_dim;  // 7168
constexpr int qkv_dim = 3 * inner_dim;       // 21504
constexpr int norm_threads = 256, warp_size = 32, vec_width = 8, max_vecs = 24;

struct TargetSpec {
  const char* suffix;
  int out_rows, in_cols;
};

constexpr std::array<TargetSpec, 6> targets = {{
    {"attn.to_q", inner_dim, hidden},
    {"attn.to_k", inner_dim, hidden},
    {"attn.to_v", inner_dim, hidden},
    {"attn.to_out.0", hidden, inner_dim},
    {"ff.net.0.proj", 2 * ffn, hidden},
    {"ff.net.2", hidden, ffn},
}};

__device__ __forceinline__ void load_f8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Computes RMSNorm(h[row]; weight, eps) * (1 + scale[mod]) + shift[mod] ONLY for rows [row_begin, row_begin + row_count),
// matching kernels/norm/norm.cu::modulate_kernel bit-for-bit without touching non-reference rows.
__global__ void __launch_bounds__(norm_threads)
    norm_slice_kernel(const uint4* __restrict__ h, const uint4* __restrict__ weight, float eps,
                      const float* __restrict__ shift, const float* __restrict__ scale, int stride,
                      const norm::Range* __restrict__ ranges, int range_count, int row_begin, int row_count,
                      int width, uint4* __restrict__ out) {
  const int vectors = width / vec_width;
  const int lane = threadIdx.x % warp_size;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / warp_size;
  const int warps = (gridDim.x * blockDim.x) / warp_size;

  for (int local = warp; local < row_count; local += warps) {
    const int row = row_begin + local;
    int mod = 0;
    for (int r = 0; r < range_count; ++r) {
      if (row >= ranges[r].begin && row < ranges[r].end) { mod = ranges[r].mod; break; }
    }
    const float* row_shift = shift + std::size_t(mod) * stride;
    const float* row_scale = scale + std::size_t(mod) * stride;

    uint4 held[max_vecs];
    float sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < max_vecs; ++i) {
      const int v = lane + i * warp_size;
      if (v >= vectors) continue;
      held[i] = h[std::size_t(row) * vectors + v];
      float a[8];
      linear::unpack_bf16(held[i], a);
      for (int k = 0; k < vec_width; ++k) sum_sq = fmaf(a[k], a[k], sum_sq);
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2)
      sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, sum_sq, 0) / float(width) + eps);
#pragma unroll
    for (int i = 0; i < max_vecs; ++i) {
      const int v = lane + i * warp_size;
      if (v >= vectors) continue;
      float a[8], g[8], sh[8], sc[8], res[8];
      linear::unpack_bf16(held[i], a);
      linear::unpack_bf16(weight[v], g);
      load_f8(row_shift + v * vec_width, sh);
      load_f8(row_scale + v * vec_width, sc);
      for (int k = 0; k < vec_width; ++k) res[k] = fmaf(a[k] * inv * g[k], 1.f + sc[k], sh[k]);
      out[std::size_t(local) * vectors + v] = detail::pack8_bf16(res);
    }
  }
}

void launch_norm_slice(const linear::Norm& norm, const __nv_bfloat16* h, int r0, int m, __nv_bfloat16* dst,
                       cudaStream_t stream) {
  const int grid = std::min(256, std::max(1, (m + (norm_threads / warp_size) - 1) / (norm_threads / warp_size)));
  norm_slice_kernel<<<grid, norm_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(h), reinterpret_cast<const uint4*>(norm.weight), norm.eps,
      norm.shift, norm.scale, norm.stride, norm.ranges, norm.count, r0, m, hidden, reinterpret_cast<uint4*>(dst));
  CUDA_CHECK(cudaGetLastError());
}

void add_pair(const RefPair& p, const __nv_bfloat16* x, int rows, std::int64_t ldx, __nv_bfloat16* y, std::int64_t ldy,
              __nv_bfloat16* mid, void* ws, cudaStream_t stream) {
  if (!p || rows <= 0) return;
  detail::bf16_gemm(x, p.a, mid, rows, p.rank, p.cols, ldx, p.rank, 1.f, 0.f, ws, detail::kBlasWsBytes, stream);
  detail::bf16_gemm(mid, p.b, y, rows, p.rows, p.rank, p.rank, ldy, p.scale, 1.f, ws, detail::kBlasWsBytes, stream);
}

struct ScratchView {
  std::byte* ring = nullptr;
  __nv_bfloat16* act = nullptr;  // [strip_max, ffn]
  __nv_bfloat16* mid = nullptr;  // [strip_max, max_rank]
  void* blas_ws = nullptr;
};

ScratchView carve_scratch(Bump& b, std::size_t slot_bytes, int max_rank) {
  return {
      .ring = b.alloc<std::byte>(2 * round_up(slot_bytes, align_bytes), align_bytes),
      .act = b.alloc<__nv_bfloat16>(std::size_t(strip_max) * ffn, align_bytes),
      .mid = b.alloc<__nv_bfloat16>(std::size_t(strip_max) * std::max(1, max_rank), align_bytes),
      .blas_ws = b.alloc<std::byte>(detail::kBlasWsBytes, align_bytes),
  };
}

}  // namespace

std::unique_ptr<RefBranch> RefBranch::open(const std::filesystem::path& file, float strength) {
  auto rb = std::unique_ptr<RefBranch>(new RefBranch());
  rb->path_ = file;
  rb->strength_ = strength;
  rb->piece_index_.fill(-1);

  const Safetensors st(file);
  std::optional<float> meta_alpha;
  if (const auto it = st.metadata().find("lora_alpha"); it != st.metadata().end() && !it->second.empty())
    meta_alpha = std::stof(it->second);

  std::unordered_set<std::string> consumed;
  struct CopyJob {
    std::string a_name, b_name;
    std::size_t host_a_off = 0, host_b_off = 0, a_elems = 0, b_elems = 0;
  };
  std::vector<CopyJob> jobs;

  std::size_t total_host = 0;
  for (int b = 0; b < block_count; ++b) {
    BlockMeta& bm = rb->blocks_[b];
    bm.host_off = total_host;
    std::size_t off = 0;
    for (int s = 0; s < 6; ++s) {
      const std::string key = "transformer_blocks." + std::to_string(b) + "." + targets[s].suffix;
      const std::string a_name = key + ".lora_A.weight", b_name = key + ".lora_B.weight", alpha_name = key + ".alpha";
      if (!st.has(a_name)) continue;
      if (!st.has(b_name)) throw std::runtime_error(file.string() + ": missing " + b_name);
      const TensorView& va = st.at(a_name);
      const TensorView& vb = st.at(b_name);
      if (va.shape.size() != 2 || vb.shape.size() != 2)
        throw std::runtime_error(file.string() + ": non-2D LoRA tensor at " + key);
      const int rank = int(va.shape[0]);
      if (rank < 1 || va.shape[1] != targets[s].in_cols || vb.shape[0] != targets[s].out_rows || vb.shape[1] != rank)
        throw std::runtime_error(file.string() + ": shape mismatch at " + key);
      float alpha = meta_alpha.value_or(float(rank));
      if (st.has(alpha_name)) {
        read_into(st, alpha_name, &alpha, 1);
        consumed.insert(alpha_name);
      }
      consumed.insert(a_name);
      consumed.insert(b_name);

      SlotMeta& sm = bm.slots[s];
      sm = {.a_off = off, .rows = targets[s].out_rows, .cols = targets[s].in_cols, .rank = rank,
            .scale = strength * alpha / float(rank)};
      off = round_up(off + std::size_t(rank) * sm.cols * sizeof(__nv_bfloat16), align_bytes);
      sm.b_off = off;
      off = round_up(off + std::size_t(sm.rows) * rank * sizeof(__nv_bfloat16), align_bytes);
      rb->max_rank_ = std::max(rb->max_rank_, rank);
      jobs.push_back({a_name, b_name, bm.host_off + sm.a_off, bm.host_off + sm.b_off,
                      std::size_t(rank) * sm.cols, std::size_t(sm.rows) * rank});
    }
    bm.bytes = off;
    rb->slot_bytes_ = std::max(rb->slot_bytes_, off);
    total_host += off;
  }

  for (const std::string& name : st.names())
    if (!consumed.contains(name))
      throw std::runtime_error(file.string() + ": unexpected tensor '" + name + "' in ref-row LoRA");
  if (total_host == 0)
    throw std::runtime_error(file.string() + ": contains no MiniMax-H3 transformer_blocks LoRA weights");

  // Convert F32/F16/BF16 factors once into one 2 MiB-aligned pinned host buffer (0 MiB persistent VRAM).
  rb->pinned_ = std::make_unique<Pinned>(total_host);
  const int n_threads = std::min<int>(8, std::max<int>(1, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> workers;
  std::mutex err_mu;
  std::exception_ptr worker_err;
  for (int t = 0; t < n_threads; ++t) {
    workers.emplace_back([&, t] {
      try {
        for (std::size_t i = std::size_t(t); i < jobs.size(); i += std::size_t(n_threads)) {
          const CopyJob& j = jobs[i];
          read_into(st, j.a_name, reinterpret_cast<__nv_bfloat16*>(rb->pinned_->data() + j.host_a_off), j.a_elems);
          read_into(st, j.b_name, reinterpret_cast<__nv_bfloat16*>(rb->pinned_->data() + j.host_b_off), j.b_elems);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(err_mu);
        if (!worker_err) worker_err = std::current_exception();
      }
    });
  }
  for (std::thread& w : workers) w.join();
  if (worker_err) std::rethrow_exception(worker_err);

  rb->pieces_.slot_bytes = round_up(rb->slot_bytes_, align_bytes);
  for (int b = 0; b < block_count; ++b) {
    if (rb->blocks_[b].bytes == 0) continue;
    rb->piece_index_[b] = int(rb->pieces_.copies.size());
    rb->pieces_.copies.push_back({Copy{.host = rb->pinned_->data() + rb->blocks_[b].host_off, .offset = 0, .bytes = rb->blocks_[b].bytes}});
  }
  return rb;
}

RefBranch::~RefBranch() = default;

std::size_t RefBranch::scratch_bytes(int ref_rows) const {
  if (ref_rows <= 0 || slot_bytes_ == 0) return 0;
  Bump b = Bump::measure();
  carve_scratch(b, slot_bytes_, max_rank_);
  return b.bytes();
}

RefBlock RefBranch::acquire(int block, void* scratch, cudaStream_t compute) {
  if (!has_block(block)) return {};
  const int idx = piece_index_[block];
  auto* ring_base = static_cast<std::byte*>(scratch);
  if (!ring_ || ring_base_ != ring_base || idx != ring_next_) {
    ring_.reset();
    const Pieces* active = &pieces_;
    if (idx > 0) {
      sub_pieces_ = {{pieces_.copies.begin() + idx, pieces_.copies.end()}, pieces_.slot_bytes};
      active = &sub_pieces_;
    }
    ring_ = std::make_unique<Ring>(*active, 2, ring_base, compute);
    ring_->prefetch();
    ring_base_ = ring_base;
    ring_start_ = idx;
    ring_next_ = idx;
  }
  const std::byte* slot_ptr = ring_->acquire(idx - ring_start_);
  const BlockMeta& bm = blocks_[block];
  auto make_pair = [&](int s) -> RefPair {
    const SlotMeta& sm = bm.slots[s];
    if (sm.rank == 0) return {};
    return {reinterpret_cast<const __nv_bfloat16*>(slot_ptr + sm.a_off),
            reinterpret_cast<const __nv_bfloat16*>(slot_ptr + sm.b_off), sm.rows, sm.cols, sm.rank, sm.scale};
  };
  return {make_pair(0), make_pair(1), make_pair(2), make_pair(3), make_pair(4), make_pair(5)};
}

void RefBranch::sync() const {
  ring_.reset();
  ring_next_ = -1;
}

void RefBranch::release(int block, cudaStream_t compute) {
  (void)compute;
  if (!has_block(block)) return;
  const int idx = piece_index_[block];
  if (ring_ && idx == ring_next_) {
    ring_->release(idx - ring_start_);
    ++ring_next_;
  }
}

void RefBranch::add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
                        __nv_bfloat16* qkv, void* scratch, cudaStream_t stream, int qkv_row_offset) const {
  if (!blk.has_qkv() || ref_end <= ref_begin) return;
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_bytes_, max_rank_);
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    launch_norm_slice(norm1, h, r0, m, sv.act, stream);
    __nv_bfloat16* qkv_row = qkv + std::size_t(r0 - qkv_row_offset) * qkv_dim;
    add_pair(blk.q, sv.act, m, hidden, qkv_row, qkv_dim, sv.mid, sv.blas_ws, stream);
    add_pair(blk.k, sv.act, m, hidden, qkv_row + inner_dim, qkv_dim, sv.mid, sv.blas_ws, stream);
    add_pair(blk.v, sv.act, m, hidden, qkv_row + 2 * inner_dim, qkv_dim, sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                        __nv_bfloat16* y, void* scratch, cudaStream_t stream) const {
  if (!blk.out || ref_end <= ref_begin) return;
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_bytes_, max_rank_);
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    add_pair(blk.out, attn + std::size_t(r0) * inner_dim, m, inner_dim, y + std::size_t(r0) * hidden, hidden,
             sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch, cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc1 || r_hi <= r_lo) return;
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_bytes_, max_rank_);
  for (int r0 = r_lo; r0 < r_hi; r0 += strip_max) {
    const int m = std::min(strip_max, r_hi - r0);
    launch_norm_slice(norm2, h, r0, m, sv.act, stream);
    add_pair(blk.fc1, sv.act, m, hidden, fc1_chunk + std::size_t(r0 - chunk_begin) * (2 * ffn), 2 * ffn,
             sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc2 || r_hi <= r_lo) return;
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_bytes_, max_rank_);
  for (int r0 = r_lo; r0 < r_hi; r0 += strip_max) {
    const int m = std::min(strip_max, r_hi - r0);
    detail::swiglu_strip(fc1_chunk, r0 - chunk_begin, m, ffn, sv.act, stream);
    add_pair(blk.fc2, sv.act, m, ffn, y_chunk + std::size_t(r0 - chunk_begin) * hidden, hidden,
             sv.mid, sv.blas_ws, stream);
  }
}

}  // namespace h3::lora
