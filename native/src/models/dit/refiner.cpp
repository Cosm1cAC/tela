// condition_proj and the token refiner, once per render: the text encoder's states become the text rows every step reads.
#include "models/dit/model.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cstddef>

namespace h3::model {
namespace {

struct TempDevice {
  std::byte* ptr = nullptr;
  cudaStream_t stream = nullptr;
  ~TempDevice() {
    if (ptr) {
      if (stream) cudaStreamSynchronize(stream);
      cudaFree(ptr);
    }
  }
  TempDevice() = default;
  TempDevice(const TempDevice&) = delete;
  TempDevice& operator=(const TempDevice&) = delete;
};

}  // namespace

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const linear::Format format = linear::Format::bf16;  // the refiner keeps its stored format; only the blocks take the profile's
  __nv_bfloat16* x = b.h;
  run_linear(model, format, w.condition, w.condition_branch, states, rows, b.codes_qkv, x, stream);

  // The refiner's norms carry no modulation and its residuals no gate: zero shift and scale and a gate of one, at
  // stride 0, make modulate a plain RMSNorm and gate a plain x += y, so the refiner needs no kernels of its own. Its
  // attention reads no RoPE (an identity rotation) and keeps the text rows in order (an identity plan).
  const attn::Plan plan{.keys = attn::Keys::all, .order = b.text_order, .inverse = b.text_order,
                        .rows = {rows, attn::Reuse::none}};
  const auto ws_base = reinterpret_cast<std::uintptr_t>(b.attn_workspace);
  const auto qkv_at = reinterpret_cast<std::uintptr_t>(b.qkv);
  const std::size_t prefix_bytes =
      qkv_at > ws_base && qkv_at - ws_base < b.attn_workspace_bytes ? qkv_at - ws_base : b.attn_workspace_bytes;

  if (!model.refiner_pinned) {
    for (const RefinerBlock& block : w.refiner) {
      norm::modulate(x, block.norm1, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h1, stream);
      run_linear(model, format, block.qkv, block.branch[0], b.h1, rows, b.codes_qkv, b.qkv, stream);
      const attn::Args args{.qkv = b.qkv, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.text_rope, .eps = eps,
                            .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                            .path = model.profile.precision.dense,
                            .workspace = b.attn_workspace, .workspace_bytes = prefix_bytes, .out = b.attn};
      attn::attend(args, plan, stream);
      run_linear(model, format, block.out, block.branch[1], b.attn, rows, b.codes_out, b.y, stream);
      norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
      norm::modulate(x, block.norm2, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h2, stream);
      run_mlp(model, format, block.fc1, block.fc2, block.branch[2], block.branch[3], b.h2, rows, b.y, stream);
      norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
    }
    norm::modulate(x, w.refiner_norm, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, text, stream);
    return;
  }

  // Offloaded refiner: stream each BF16 linear (max 294 MiB for fc1) through the idle stream_ring buffer when
  // available (0 MiB extra VRAM on 8/12 GB GPUs) or a short-lived temporary buffer freed right after run_refiner().
  using bf16 = __nv_bfloat16;
  const std::size_t n1_bytes = round_up(std::size_t(hidden) * sizeof(bf16), 256);
  const std::size_t qk_bytes = round_up(std::size_t(head_dim) * sizeof(bf16), 256);
  const std::size_t norm_bytes = 2 * n1_bytes + 2 * qk_bytes;
  std::size_t max_lin_bytes = 0;
  for (const RefinerBlock& block : w.refiner)
    for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
      max_lin_bytes = std::max(max_lin_bytes, linear::weight_bytes(format, lw->rows, lw->cols));
  const std::size_t stage_bytes = norm_bytes + max_lin_bytes;

  TempDevice temp;
  std::byte* stage = nullptr;
  if (b.stream_ring != nullptr && model.stream_pieces.slot_bytes * 2 >= stage_bytes) {
    stage = static_cast<std::byte*>(b.stream_ring);
  } else {
    void* raw = nullptr;
    CUDA_CHECK(cudaMalloc(&raw, stage_bytes));
    temp.ptr = static_cast<std::byte*>(raw);
    temp.stream = stream;
    stage = temp.ptr;
  }

  auto* d_norm1 = reinterpret_cast<bf16*>(stage);
  auto* d_norm2 = reinterpret_cast<bf16*>(stage + n1_bytes);
  auto* d_q_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes);
  auto* d_k_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes + qk_bytes);
  std::byte* d_lin = stage + norm_bytes;

  auto stage_linear = [&](const linear::Weight& hw) {
    const std::size_t bytes = linear::weight_bytes(format, hw.rows, hw.cols);
    CUDA_CHECK(cudaMemcpyAsync(d_lin, hw.codes, bytes, cudaMemcpyHostToDevice, stream));
    linear::Weight dw = hw;
    dw.codes = d_lin;
    return dw;
  };

  const linear::Path path = model.profile.precision.linear;
  for (const RefinerBlock& block : w.refiner) {
    CUDA_CHECK(cudaMemcpyAsync(d_norm1, block.norm1, std::size_t(hidden) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_norm2, block.norm2, std::size_t(hidden) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_q_norm, block.q_norm, std::size_t(head_dim) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k_norm, block.k_norm, std::size_t(head_dim) * sizeof(bf16), cudaMemcpyHostToDevice, stream));

    norm::modulate(x, d_norm1, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h1, stream);
    run_linear(model, format, stage_linear(block.qkv), block.branch[0], b.h1, rows, b.codes_qkv, b.qkv, stream);
    const attn::Args args{.qkv = b.qkv, .q_norm = d_q_norm, .k_norm = d_k_norm, .rope = b.text_rope, .eps = eps,
                          .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                          .path = model.profile.precision.dense,
                          .workspace = b.attn_workspace, .workspace_bytes = prefix_bytes, .out = b.attn};
    attn::attend(args, plan, stream);
    run_linear(model, format, stage_linear(block.out), block.branch[1], b.attn, rows, b.codes_out, b.y, stream);
    norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
    norm::modulate(x, d_norm2, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h2, stream);
    for (int begin = 0; begin < rows; begin += mlp_rows) {
      const int n = std::min(mlp_rows, rows - begin);
      bf16* out = b.y + std::size_t(begin) * block.fc2.rows;
      run_linear(model, format, stage_linear(block.fc1), block.branch[2],
                 b.h2 + std::size_t(begin) * block.fc1.cols, n, b.codes_fc1, b.fc1, stream);
      const linear::Weight fc2 = stage_linear(block.fc2);
      const linear::Coded coded =
          linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
      linear::multiply(format, path, coded, fc2, out, stream);
      if (!block.branch[3].empty())
        lora::branch(block.branch[3], linear::Input::swiglu, b.fc1, n, fc2.cols, out, b.branch_scratch, stream);
    }
    norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
  }
  norm::modulate(x, w.refiner_norm, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, text, stream);
}

}  // namespace h3::model
