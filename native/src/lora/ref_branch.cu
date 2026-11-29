// Ref-row-only double-buffered streamed branch LoRA (CodecOPSD).
// Shares BF16 low-rank GEMM, SwiGLU strip materialization, and BF16 packing with branch.cu via lora_internal.cuh.
#include "lora/ref_branch.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/input.cuh"

#include <nlohmann/json.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <fstream>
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

struct TargetSpec {
  const char* suffix;
  int out_rows;
  int in_cols;
};

constexpr std::array<TargetSpec, 6> targets = {{
    {"attn.to_q", inner_dim, hidden},
    {"attn.to_k", inner_dim, hidden},
    {"attn.to_v", inner_dim, hidden},
    {"attn.to_out.0", hidden, inner_dim},
    {"ff.net.0.proj", 2 * ffn, hidden},
    {"ff.net.2", hidden, ffn},
}};

std::optional<float> read_metadata_alpha(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("ref_branch: cannot open " + file.string());
  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
  if (!in || header_len == 0 || header_len > (std::uint64_t(64) << 20))
    throw std::runtime_error("ref_branch: invalid safetensors header in " + file.string());
  std::string json_text(header_len, '\0');
  in.read(json_text.data(), static_cast<std::streamsize>(header_len));
  if (!in) throw std::runtime_error("ref_branch: truncated safetensors header in " + file.string());
  const auto header = nlohmann::json::parse(json_text);
  if (header.contains("__metadata__") && header["__metadata__"].is_object()) {
    const auto& meta = header["__metadata__"];
    if (meta.contains("lora_alpha")) {
      const auto& val = meta["lora_alpha"];
      if (val.is_string()) return std::stof(val.get<std::string>());
      if (val.is_number()) return val.get<float>();
    }
  }
  return std::nullopt;
}

float alpha_from_tensor(const TensorView& v) {
  if (v.bytes == 0) throw std::runtime_error("ref_branch: empty alpha tensor");
  switch (v.dtype) {
    case Dtype::f32: return *reinterpret_cast<const float*>(v.data);
    case Dtype::f16: return __half2float(*reinterpret_cast<const __half*>(v.data));
    case Dtype::bf16: return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(v.data));
    default: throw std::runtime_error("ref_branch: unsupported alpha dtype");
  }
}

constexpr int norm_threads = 256;
constexpr int warp_size = 32;
constexpr int vec_width = 8;
constexpr int max_vecs = 24;  // up to 24 * 32 * 8 = 6144 (> hidden=5376)

__device__ __forceinline__ void load_f8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// [Agent] Computes RMSNorm(h[row]; weight, eps) * (1 + scale[mod]) + shift[mod] ONLY for rows [row_begin, row_begin + row_count),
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
      if (row >= ranges[r].begin && row < ranges[r].end) {
        mod = ranges[r].mod;
        break;
      }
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
  std::byte* ring;
  __nv_bfloat16* act;  // [strip_max, ffn]
  __nv_bfloat16* mid;  // [strip_max, max_rank]
  void* blas_ws;
};

ScratchView slice_scratch(void* base, std::size_t slot_bytes, int max_rank) {
  auto* p = static_cast<std::byte*>(base);
  ScratchView v{};
  v.ring = p;
  p += 2 * round_up(slot_bytes, align_bytes);
  v.act = reinterpret_cast<__nv_bfloat16*>(p);
  p += round_up(std::size_t(strip_max) * ffn * sizeof(__nv_bfloat16), align_bytes);
  v.mid = reinterpret_cast<__nv_bfloat16*>(p);
  p += round_up(std::size_t(strip_max) * std::max(1, max_rank) * sizeof(__nv_bfloat16), align_bytes);
  v.blas_ws = p;
  return v;
}

}  // namespace

std::unique_ptr<RefBranch> RefBranch::open(const std::filesystem::path& file, float strength) {
  auto rb = std::unique_ptr<RefBranch>(new RefBranch());
  rb->path_ = file;
  rb->strength_ = strength;

  const std::optional<float> meta_alpha = read_metadata_alpha(file);
  const Safetensors st(file);
  std::unordered_set<std::string> present(st.names().begin(), st.names().end());
  std::unordered_set<std::string> consumed;

  struct CopyJob {
    std::string a_name, b_name;
    std::size_t host_a_off = 0, host_b_off = 0;
    std::size_t a_elems = 0, b_elems = 0;
  };
  std::vector<CopyJob> jobs;

  std::size_t total_host = 0;
  for (int b = 0; b < block_count; ++b) {
    BlockMeta& bm = rb->blocks_[b];
    bm.host_off = total_host;
    std::size_t off = 0;
    for (int s = 0; s < 6; ++s) {
      const std::string key = "transformer_blocks." + std::to_string(b) + "." + targets[s].suffix;
      const std::string a_name = key + ".lora_A.weight";
      const std::string b_name = key + ".lora_B.weight";
      const std::string alpha_name = key + ".alpha";
      if (!present.contains(a_name)) continue;
      if (!present.contains(b_name))
        throw std::runtime_error(file.string() + ": missing " + b_name);
      const TensorView& va = st.at(a_name);
      const TensorView& vb = st.at(b_name);
      if (va.shape.size() != 2 || vb.shape.size() != 2)
        throw std::runtime_error(file.string() + ": non-2D LoRA tensor at " + key);
      const int rank = int(va.shape[0]);
      if (rank < 1 || va.shape[1] != targets[s].in_cols || vb.shape[0] != targets[s].out_rows || vb.shape[1] != rank)
        throw std::runtime_error(file.string() + ": shape mismatch at " + key);
      float alpha = meta_alpha.value_or(float(rank));
      if (present.contains(alpha_name)) {
        alpha = alpha_from_tensor(st.at(alpha_name));
        consumed.insert(alpha_name);
      }
      consumed.insert(a_name);
      consumed.insert(b_name);

      SlotMeta& sm = bm.slots[s];
      sm.rows = targets[s].out_rows;
      sm.cols = targets[s].in_cols;
      sm.rank = rank;
      sm.scale = strength * alpha / float(rank);
      sm.a_off = off;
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

  // [Agent] Convert F32/F16/BF16 factors once into one 2 MiB-aligned pinned host buffer (0 MiB persistent VRAM).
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

  CUDA_CHECK(cudaStreamCreateWithFlags(&rb->copy_stream_, cudaStreamNonBlocking));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&rb->copied_[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&rb->freed_[i], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&rb->start_ev_, cudaEventDisableTiming));
  return rb;
}

RefBranch::~RefBranch() {
  if (copy_stream_) cudaStreamSynchronize(copy_stream_);
  if (start_ev_) cudaEventDestroy(start_ev_);
  for (int i = 0; i < 2; ++i) {
    if (copied_[i]) cudaEventDestroy(copied_[i]);
    if (freed_[i]) cudaEventDestroy(freed_[i]);
  }
  if (copy_stream_) cudaStreamDestroy(copy_stream_);
}

std::size_t RefBranch::scratch_bytes(int ref_rows) const {
  if (ref_rows <= 0 || slot_bytes_ == 0) return 0;
  return 2 * round_up(slot_bytes_, align_bytes) +
         round_up(std::size_t(strip_max) * ffn * sizeof(__nv_bfloat16), align_bytes) +
         round_up(std::size_t(strip_max) * std::max(1, max_rank_) * sizeof(__nv_bfloat16), align_bytes) +
         detail::kBlasWsBytes;
}

void RefBranch::issue_copy(int block, int slot_idx, std::byte* ring_base) {
  const BlockMeta& bm = blocks_[block];
  std::byte* dst = ring_base + std::size_t(slot_idx) * round_up(slot_bytes_, align_bytes);
  CUDA_CHECK(cudaMemcpyAsync(dst, pinned_->data() + bm.host_off, bm.bytes, cudaMemcpyHostToDevice, copy_stream_));
  CUDA_CHECK(cudaEventRecord(copied_[slot_idx], copy_stream_));
  prefetched_[slot_idx] = block;
}

void RefBranch::start_prefetch(int first_block, std::byte* ring_base, cudaStream_t compute) {
  CUDA_CHECK(cudaEventRecord(start_ev_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, start_ev_));
  ring_base_ = ring_base;
  prefetched_[0] = prefetched_[1] = -1;
  if (first_block < block_count && blocks_[first_block].bytes > 0)
    issue_copy(first_block, first_block & 1, ring_base);
  if (first_block + 1 < block_count && blocks_[first_block + 1].bytes > 0)
    issue_copy(first_block + 1, (first_block + 1) & 1, ring_base);
}

RefBlock RefBranch::acquire(int block, void* scratch, cudaStream_t compute) {
  if (!has_block(block)) return {};
  auto* ring_base = static_cast<std::byte*>(scratch);
  const int slot_idx = block & 1;
  if (ring_base_ != ring_base || prefetched_[slot_idx] != block) start_prefetch(block, ring_base, compute);
  CUDA_CHECK(cudaStreamWaitEvent(compute, copied_[slot_idx]));
  const std::byte* slot_ptr = ring_base + std::size_t(slot_idx) * round_up(slot_bytes_, align_bytes);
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
  if (copy_stream_) CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
}

void RefBranch::release(int block, cudaStream_t compute) {
  if (!has_block(block)) return;
  const int slot_idx = block & 1;
  CUDA_CHECK(cudaEventRecord(freed_[slot_idx], compute));
  prefetched_[slot_idx] = -1;
  if (block + 2 < block_count && blocks_[block + 2].bytes > 0) {
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, freed_[slot_idx]));
    issue_copy(block + 2, slot_idx, ring_base_);
  }
  if (block == block_count - 1) prefetched_[0] = prefetched_[1] = -1;
}

void RefBranch::add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
                        __nv_bfloat16* qkv, void* scratch, cudaStream_t stream) const {
  if (!blk.has_qkv() || ref_end <= ref_begin) return;
  const ScratchView sv = slice_scratch(scratch, slot_bytes_, max_rank_);
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    launch_norm_slice(norm1, h, r0, m, sv.act, stream);
    __nv_bfloat16* qkv_row = qkv + std::size_t(r0) * qkv_dim;
    if (blk.q) add_pair(blk.q, sv.act, m, hidden, qkv_row, qkv_dim, sv.mid, sv.blas_ws, stream);
    if (blk.k) add_pair(blk.k, sv.act, m, hidden, qkv_row + inner_dim, qkv_dim, sv.mid, sv.blas_ws, stream);
    if (blk.v) add_pair(blk.v, sv.act, m, hidden, qkv_row + 2 * inner_dim, qkv_dim, sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                        __nv_bfloat16* y, void* scratch, cudaStream_t stream) const {
  if (!blk.out || ref_end <= ref_begin) return;
  const ScratchView sv = slice_scratch(scratch, slot_bytes_, max_rank_);
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    add_pair(blk.out, attn + std::size_t(r0) * inner_dim, m, inner_dim, y + std::size_t(r0) * hidden, hidden,
             sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch, cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin);
  const int r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc1 || r_hi <= r_lo) return;
  const ScratchView sv = slice_scratch(scratch, slot_bytes_, max_rank_);
  for (int r0 = r_lo; r0 < r_hi; r0 += strip_max) {
    const int m = std::min(strip_max, r_hi - r0);
    launch_norm_slice(norm2, h, r0, m, sv.act, stream);
    __nv_bfloat16* dst = fc1_chunk + std::size_t(r0 - chunk_begin) * (2 * ffn);
    add_pair(blk.fc1, sv.act, m, hidden, dst, 2 * ffn, sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin);
  const int r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc2 || r_hi <= r_lo) return;
  const ScratchView sv = slice_scratch(scratch, slot_bytes_, max_rank_);
  for (int r0 = r_lo; r0 < r_hi; r0 += strip_max) {
    const int m = std::min(strip_max, r_hi - r0);
    detail::swiglu_strip(fc1_chunk, r0 - chunk_begin, m, ffn, sv.act, stream);
    __nv_bfloat16* dst = y_chunk + std::size_t(r0 - chunk_begin) * hidden;
    add_pair(blk.fc2, sv.act, m, ffn, dst, hidden, sv.mid, sv.blas_ws, stream);
  }
}

}  // namespace h3::lora
