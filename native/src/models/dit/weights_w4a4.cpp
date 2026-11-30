// W4A4 SVDQuant weight loading (self-contained checkpoints, SHA-256 sidecar cache, on-the-fly GPU calibration)
// and single-file self-contained W4A4 checkpoint export.
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/dit/weights_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::model {

namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using linear::Format;

std::optional<std::string_view> w4a4_block_prefix(const Safetensors& file) {
  if (file.has("blocks.0.attn.qkv_proj.q_weight")) return std::string_view("");
  if (file.has("model.diffusion_model.blocks.0.attn.qkv_proj.q_weight")) return detail::root;
  return std::nullopt;
}

const char* dtype_name(Dtype d) {
  switch (d) {
    case Dtype::f32: return "F32";
    case Dtype::f16: return "F16";
    case Dtype::bf16: return "BF16";
    case Dtype::i8: return "I8";
    case Dtype::u8: return "U8";
    case Dtype::i32: return "I32";
    case Dtype::i64: return "I64";
    case Dtype::f64: return "F64";
  }
  throw std::runtime_error("weights: unknown dtype");
}

using detail::strip_diffusion_prefix;

struct W4LayerViews {
  const TensorView* qw = nullptr;
  const TensorView* ws = nullptr;
  const TensorView* lu = nullptr;
  const TensorView* ld = nullptr;
  const TensorView* sm = nullptr;
  int rank = 0;
  int grp = 0;
};

W4LayerViews inspect_w4_layer(const Safetensors& w4_file, const std::filesystem::path& w4_path,
                              std::string_view w4_prefix, const linear::int4::LayerSpec& sp) {
  const std::string pfx = std::string(w4_prefix) + sp.prefix;
  const TensorView& qw_v = w4_file.at(pfx + ".q_weight");
  const TensorView& ws_v = w4_file.at(pfx + ".w_scale");
  const TensorView& lu_v = w4_file.at(pfx + ".lora_up");
  const TensorView& ld_v = w4_file.at(pfx + ".lora_down");
  const TensorView& sm_v = w4_file.at(pfx + ".smooth_scale");
  if (qw_v.dtype != Dtype::u8 || ws_v.dtype != Dtype::f16 || lu_v.dtype != Dtype::bf16 ||
      ld_v.dtype != Dtype::bf16 || sm_v.dtype != Dtype::bf16)
    throw std::runtime_error(w4_path.string() + ": unexpected dtype on " + pfx);
  if (lu_v.shape.size() != 2 || ld_v.shape.size() != 2 || qw_v.shape.size() != 2 ||
      ws_v.shape.size() != 2 || sm_v.shape.size() != 1)
    throw std::runtime_error(w4_path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t rank64 = lu_v.shape[1];
  if (rank64 <= 0 || rank64 > linear::int4::max_rank || (rank64 % 8) != 0)
    throw std::runtime_error(w4_path.string() + ": invalid W4A4 rank " + std::to_string(rank64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = int(rank64);
  const int grp = (ws_v.shape[1] > 0 && sp.k % ws_v.shape[1] == 0) ? int(sp.k / ws_v.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(w4_path.string() + ": unsupported w_scale group size on " + pfx);
  if (qw_v.shape[0] != sp.n || qw_v.shape[1] != sp.k / 2 ||
      ws_v.shape[0] != sp.n || ws_v.shape[1] != sp.k / grp ||
      lu_v.shape[0] != sp.n || ld_v.shape[0] != rank || ld_v.shape[1] != sp.k ||
      sm_v.shape[0] != sp.k)
    throw std::runtime_error(w4_path.string() + ": tensor shape mismatch on " + pfx);
  return {&qw_v, &ws_v, &lu_v, &ld_v, &sm_v, rank, grp};
}

const TensorView& expect_act_scale(const Safetensors& act_file, const std::filesystem::path& act_path,
                                   const linear::int4::LayerSpec& sp) {
  const TensorView& act_v = act_file.at(sp.prefix);
  if (act_v.dtype != Dtype::bf16 || act_v.shape.size() != 1 || act_v.shape[0] != sp.k)
    throw std::runtime_error(act_path.string() + ": unexpected shape/dtype for " + sp.prefix);
  return act_v;
}

std::vector<linear::int4::LayerSpec> build_calib_specs(const std::vector<lora::Linear>& linears, int& max_n, int& max_k,
                                                       int& max_rank) {
  const std::size_t count = std::size_t(block_count) * 4;
  std::vector<linear::int4::LayerSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int r = linear::int4::calibration_rank_for_block(int(idx / 4), block_count);
    max_n = std::max(max_n, linears[idx].rows);
    max_k = std::max(max_k, linears[idx].cols);
    max_rank = std::max(max_rank, r);
    specs.push_back({strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, r});
  }
  return specs;
}

// Bare relative names of the 23 global + 300 block non-linear tensors copied during self-contained W4A4 export.
std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {
      "adaln_t_table",
      "rope.inv_freq",
      "video_patch_proj.weight",
      "video_patch_proj.bias",
      "audio_patch_proj.weight",
      "audio_patch_proj.bias",
      "final_layer.norm.weight",
      "final_layer.adaln_proj.linear.weight",
      "final_layer.adaln_proj.linear.bias",
      "final_layer.video_out.weight",
      "final_layer.video_out.bias",
      "final_layer.audio_out.weight",
      "final_layer.audio_out.bias",
      "token_refiner.final_norm.weight",
      "condition_proj.bias",
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
  }
  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
    names.push_back(at + "adaln_proj.linear.weight");
    names.push_back(at + "adaln_proj.linear.bias");
  }
  return names;
}

}  // namespace

bool has_w4a4_blocks(const Safetensors& file) { return w4a4_block_prefix(file).has_value(); }

bool is_self_contained_w4a4(const Safetensors& file) {
  const std::string r(detail::detect_root(file));
  return has_w4a4_blocks(file) && file.has(r + "adaln_t_table") &&
         file.has(r + "token_refiner.final_norm.weight") &&
         file.has(r + "condition_proj.weight");
}

namespace detail {

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                     bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  const auto t_w4 = Clock::now();
  Weights& w = model.weights;
  const std::size_t gran = model.heap.granularity();
  const std::size_t hdr_bytes = block_header_bytes();
  const bool load_from_self = self_contained && w4a4.w4a4_weights.empty();

  std::filesystem::path cache_path;
  std::filesystem::path act_scales_path;
  std::string cache_key = load_from_self ? "self_contained" : "explicit";
  if (load_from_self) {
    cache_path = checkpoint;
  } else if (!w4a4.w4a4_weights.empty()) {
    cache_path = w4a4.w4a4_weights;
    if (!std::filesystem::exists(cache_path))
      throw std::runtime_error("w4a4 weights not found: " + cache_path.string());
    if (!w4a4.fold_loras.empty())
      log("w4a4", "note: using explicit --w4a4-weights; fold --lora entries are not re-applied");
  } else {
    act_scales_path = linear::int4::find_act_scales(w4a4.act_scales);
    linear::int4::CacheKeyInputs kin{
        .checkpoint = checkpoint, .fold_loras = {}, .act_scales = act_scales_path, .adapter_overlay = w4a4.adapter_overlay};
    for (const lora::File& lf : w4a4.fold_loras) {
      const std::uint64_t fsz = std::filesystem::exists(lf.path) ? std::filesystem::file_size(lf.path) : 0;
      kin.fold_loras.push_back({lf.path.filename().string(), lf.strength, fsz});
    }
    cache_key = linear::int4::compute_cache_key(kin);
    cache_path = linear::int4::default_cache_path(cache_key);
  }

  int max_n = 0, max_k = 0, max_rank = 0;
  const std::vector<linear::int4::LayerSpec> specs = build_calib_specs(linears, max_n, max_k, max_rank);

  if (load_from_self || std::filesystem::exists(cache_path)) {
    std::optional<Safetensors> sidecar_owner;
    if (!load_from_self) sidecar_owner.emplace(cache_path);
    const Safetensors& w4_file = load_from_self ? l.file : *sidecar_owner;
    const auto w4_pfx_opt = w4a4_block_prefix(w4_file);
    if (!w4_pfx_opt)
      throw std::runtime_error(cache_path.string() + ": missing W4A4 block tensors (blocks.0.attn.qkv_proj.q_weight)");
    const std::string_view w4_pfx = *w4_pfx_opt;

    std::vector<W4LayerViews> views;
    views.reserve(std::size_t(block_count) * 4);
    std::array<std::size_t, block_count> aligned_bytes{};
    std::size_t max_block_raw = 0, total_logical = w.non_block_bytes;
    for (int i = 0; i < block_count; ++i) {
      std::size_t raw = hdr_bytes;
      for (int j = 0; j < 4; ++j) {
        const auto& sp = specs[std::size_t(i) * 4 + j];
        const W4LayerViews v = inspect_w4_layer(w4_file, cache_path, w4_pfx, sp);
        views.push_back(v);
        raw = round_up(raw, std::size_t(256)) + linear::int4::weight_bytes(sp.n, sp.k, v.rank, v.grp);
      }
      max_block_raw = std::max(max_block_raw, raw);
      aligned_bytes[i] = round_up(raw, gran);
      total_logical += aligned_bytes[i];
    }
    const std::size_t tmp_bytes = std::size_t(max_n) * (max_k / 64) * sizeof(__half) +
                                  std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16) +
                                  std::size_t(max_k) * sizeof(bf16) + (std::size_t(8) << 20);
    const int resident = pick_resident_blocks(effective_budget, w.non_block_bytes, aligned_bytes, max_block_raw,
                                              tmp_bytes, tmp_bytes + round_up(max_block_raw, gran));
    std::byte* stage_buf = nullptr;
    if (resident < block_count) {
      model.heap.reserve_host(total_logical);
      stage_buf = static_cast<std::byte*>(scratch.alloc(max_block_raw, 256));
    }

    auto* d_wscale_tmp = static_cast<__half*>(scratch.alloc(std::size_t(max_n) * (max_k / 64) * sizeof(__half)));
    auto* d_dn_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16)));
    auto* d_sm_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));

    for (int i = 0; i < block_count; ++i) {
      model.heap.align_granularity();
      w.block_offset[i] = model.heap.used();
      if (i >= resident) {
        l.block_stage = stage_buf;
        l.block_base_offset = w.block_offset[i];
        l.block_stage_bytes = max_block_raw;
      }
      Block& block = w.blocks[i];
      load_block_header(l, i, block);
      std::size_t lin_idx = std::size_t(i) * 4;
      for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2}) {
        const auto& sp = specs[lin_idx];
        const W4LayerViews& v = views[lin_idx++];
        linear::Weight out = linear::int4::place_weight(
            l.alloc(linear::int4::weight_bytes(sp.n, sp.k, v.rank, v.grp)), sp.n, sp.k, v.rank, v.grp);
        upload(l, out.codes, v.qw->data, v.qw->bytes);
        upload(l, const_cast<bf16*>(out.lora_up), v.lu->data, v.lu->bytes);
        upload(l, d_wscale_tmp, v.ws->data, v.ws->bytes);
        upload(l, d_dn_tmp, v.ld->data, v.ld->bytes);
        upload(l, d_sm_tmp, v.sm->data, v.sm->bytes);
        linear::int4::prepare_weight(d_wscale_tmp, d_dn_tmp, d_sm_tmp, out, l.stream);
        *weight = out;
      }
      finish_block(model, l, i, stage_buf);
    }
    drain_uploader(l);
    CUDA_CHECK(cudaStreamSynchronize(l.stream));
    const double secs = std::chrono::duration<double>(Clock::now() - (load_from_self ? t_load_start : t_w4)).count();
    const double gb = double(std::filesystem::file_size(cache_path)) / 1e9;
    if (load_from_self) {
      log("w4a4", std::format("self-contained ({:.1f} GB · loaded in {:.2f} s · {})", gb, secs,
                              checkpoint.filename().string()));
    } else {
      log("w4a4", std::format("cache hit (key={} · {:.1f} GB · loaded in {:.2f} s · {})", cache_key, gb, secs,
                              cache_path.filename().string()));
    }
    return resident;
  }

  const int calib_grp = linear::int4::calibration_group_size();
  std::array<std::size_t, block_count> aligned_bytes{};
  std::size_t max_block_raw = 0, total_logical = w.non_block_bytes;
  for (int i = 0; i < block_count; ++i) {
    std::size_t raw = hdr_bytes;
    for (int j = 0; j < 4; ++j) {
      const auto& sp = specs[std::size_t(i) * 4 + j];
      raw = round_up(raw, std::size_t(256)) + linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp);
    }
    max_block_raw = std::max(max_block_raw, raw);
    aligned_bytes[i] = round_up(raw, gran);
    total_logical += aligned_bytes[i];
  }
  const std::size_t calib_scratch = blk_value_bytes + blk_stage_bytes + blk_factor_bytes + (std::size_t(128) << 20);
  const int resident = pick_resident_blocks(effective_budget, w.non_block_bytes, aligned_bytes, max_block_raw,
                                            calib_scratch, calib_scratch + round_up(max_block_raw, gran));
  if (!w4a4.on_calibrate) {
    log("w4a4", std::format("cache miss (key={}) · calibrating {} blocks (HSVDQuant r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                            cache_key, block_count, max_rank, calib_grp, calib_grp, resident, block_count));
  }

  l.values = static_cast<float*>(scratch.alloc(blk_value_bytes));
  l.stage = scratch.alloc(blk_stage_bytes);
  if (blk_factor_bytes > 0) l.factors = scratch.alloc(blk_factor_bytes);
  std::byte* stage_buf = nullptr;
  if (resident < block_count) {
    model.heap.reserve_host(total_logical);
    stage_buf = static_cast<std::byte*>(scratch.alloc(max_block_raw, 256));
  }

  const Safetensors act_file(act_scales_path);
  auto* d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
  linear::int4::Calibrator calibrator(max_n, max_k, max_rank);
  linear::int4::W4A4StreamWriter writer(cache_path, specs, max_rank);

  for (int i = 0; i < block_count; ++i) {
    model.heap.align_granularity();
    w.block_offset[i] = model.heap.used();
    if (i >= resident) {
      l.block_stage = stage_buf;
      l.block_base_offset = w.block_offset[i];
      l.block_stage_bytes = max_block_raw;
    }
    Block& block = w.blocks[i];
    load_block_header(l, i, block);
    std::size_t lin_idx = std::size_t(i) * 4;
    for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2}) {
      const std::size_t cur_idx = lin_idx++;
      const auto& sp = specs[cur_idx];
      load_folded_fp32(l, linears[cur_idx]);
      const TensorView& act_v = expect_act_scale(act_file, act_scales_path, sp);
      upload(l, d_x_rms, act_v.data, act_v.bytes);
      linear::Weight out = linear::int4::place_weight(
          l.alloc(linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp)), sp.n, sp.k, sp.rank, calib_grp);
      const auto raw = calibrator.calibrate_layer(l.values, d_x_rms, sp.n, sp.k, int(cur_idx), out, l.stream);
      writer.write_layer(sp, raw, l.stream);
      *weight = out;
    }
    finish_block(model, l, i, stage_buf);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_w4).count();
    if (w4a4.on_calibrate) {
      w4a4.on_calibrate(i + 1, block_count, elapsed_ms, cache_key);
    } else if ((i + 1) % 10 == 0) {
      log("w4a4", std::format("calibrating [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
    }
  }
  writer.finish();
  drain_uploader(l);
  CUDA_CHECK(cudaStreamSynchronize(l.stream));
  const double secs = std::chrono::duration<double>(Clock::now() - t_w4).count();
  const double gb = double(std::filesystem::file_size(cache_path)) / 1e9;
  log("w4a4", std::format("calibrated & cached (key={} · {:.1f} GB · {:.2f} s · {})", cache_key, gb, secs,
                          cache_path.string()));
  return resident;
}

}  // namespace detail

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  const bool file_has_w4 = has_w4a4_blocks(file);
  const bool file_self_contained = is_self_contained_w4a4(file);
  if (file_has_w4 && !file_self_contained) {
    throw std::runtime_error(checkpoint.string() + ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint");
  }
  if (file_self_contained && w4a4.w4a4_weights.empty()) {
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already a self-contained W4A4 model");
  }

  std::optional<Safetensors> overlay_owner;
  if (!w4a4.adapter_overlay.empty()) overlay_owner.emplace(w4a4.adapter_overlay);

  Heap dummy_heap;
  detail::Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = dummy_heap,
      .stream = stream,
      .root = detail::detect_root(file),
      .overlay_path = overlay_owner ? &w4a4.adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detail::detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  detail::check_counts(l);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  const bool use_sidecar = !w4a4.w4a4_weights.empty();

  std::size_t max_value_bytes = 0, max_stage_bytes = 0, max_factor_bytes = 0, max_ref_bf16_bytes = 0;
  bool needs_ref_gpu = false;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (use_sidecar && i < block_linear_count) continue;
    const lora::Linear& lin = linears[i];
    const Format stored = detail::check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count) {
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
    } else if (fbytes > 0 || stored != Format::bf16) {
      needs_ref_gpu = true;
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
      max_ref_bf16_bytes = std::max(max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  std::vector<detail::ResolvedTensor> verbatim_resolved;
  verbatim_resolved.reserve(verbatim_rel.size());
  std::vector<linear::int4::RawTensorSpec> prefix_specs;
  prefix_specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count));
  for (const std::string& rel : verbatim_rel) {
    detail::ResolvedTensor res = detail::resolve_tensor(l, rel);
    const TensorView& v = res.file->at(res.name);
    prefix_specs.push_back({std::string(detail::root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    verbatim_resolved.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const std::string name = "model." + lin.key + ".weight";
    const std::uint64_t bytes = std::uint64_t(lin.rows) * lin.cols * sizeof(bf16);
    prefix_specs.push_back({name, "BF16", {lin.rows, lin.cols}, bytes});
  }

  std::optional<Safetensors> sidecar_owner;
  std::vector<W4LayerViews> sidecar_views;
  std::vector<linear::int4::LayerSpec> specs;
  int max_n = 0, max_k = 0, max_rank = 0;
  int group_size = linear::int4::calibration_group_size();

  if (use_sidecar) {
    if (!std::filesystem::exists(w4a4.w4a4_weights))
      throw std::runtime_error("export_self_contained_w4a4: w4a4 weights not found: " + w4a4.w4a4_weights.string());
    sidecar_owner.emplace(w4a4.w4a4_weights);
    const auto pfx_opt = w4a4_block_prefix(*sidecar_owner);
    if (!pfx_opt)
      throw std::runtime_error(w4a4.w4a4_weights.string() + ": missing W4A4 block tensors");
    specs.reserve(block_linear_count);
    sidecar_views.reserve(block_linear_count);
    group_size = 0;
    for (std::size_t idx = 0; idx < block_linear_count; ++idx) {
      linear::int4::LayerSpec sp{strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, 0};
      const W4LayerViews v = inspect_w4_layer(*sidecar_owner, w4a4.w4a4_weights, *pfx_opt, sp);
      if (group_size == 0)
        group_size = v.grp;
      else if (v.grp != group_size)
        throw std::runtime_error(w4a4.w4a4_weights.string() + ": mixed W4A4 group sizes (" +
                                 std::to_string(group_size) + " vs " + std::to_string(v.grp) + ")");
      sp.rank = v.rank;
      max_n = std::max(max_n, sp.n);
      max_k = std::max(max_k, sp.k);
      max_rank = std::max(max_rank, v.rank);
      specs.push_back(std::move(sp));
      sidecar_views.push_back(v);
    }
  } else {
    specs = build_calib_specs(linears, max_n, max_k, max_rank);
  }

  linear::int4::W4A4StreamWriter writer(out_path, prefix_specs, specs, max_rank, group_size, "tela_w4a4_v1", true);

  for (const detail::ResolvedTensor& res : verbatim_resolved) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }

  Heap scratch;
  if (needs_ref_gpu || !use_sidecar) {
    l.values = static_cast<float*>(scratch.alloc(max_value_bytes));
    l.stage = scratch.alloc(max_stage_bytes);
    if (max_factor_bytes > 0) l.factors = scratch.alloc(max_factor_bytes);
  }
  void* d_ref_out = needs_ref_gpu ? scratch.alloc(max_ref_bf16_bytes) : nullptr;
  std::vector<std::byte> host_ref_buf(needs_ref_gpu ? max_ref_bf16_bytes : 0);

  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const Format stored = detail::check_linear(l, lin);
    const std::string rel = strip_diffusion_prefix(lin.key);
    const bool is_patched = lora::factor_bytes(stack, lora::Apply::fold, lin.key) > 0;
    if (!is_patched && stored == Format::bf16) {
      const detail::ResolvedTensor res = detail::resolve_tensor(l, rel + ".weight");
      const TensorView& v = res.file->at(res.name);
      writer.write_host(v.data, v.bytes);
    } else {
      detail::load_folded_fp32(l, lin);
      const linear::Weight dev_out = detail::place(d_ref_out, Format::bf16, lin.rows, lin.cols);
      linear::quantize_weight(Format::bf16, l.values,
                              is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                              dev_out, stream);
      const std::size_t bytes = std::size_t(lin.rows) * lin.cols * sizeof(bf16);
      CUDA_CHECK(cudaMemcpyAsync(host_ref_buf.data(), dev_out.codes, bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      writer.write_host(host_ref_buf.data(), bytes);
    }
  }

  const std::string label = out_path.filename().string();
  if (use_sidecar) {
    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const W4LayerViews& v = sidecar_views[std::size_t(i) * 4 + j];
        writer.write_host(v.qw->data, v.qw->bytes);
        writer.write_host(v.ws->data, v.ws->bytes);
        writer.write_host(v.lu->data, v.lu->bytes);
        writer.write_host(v.ld->data, v.ld->bytes);
        writer.write_host(v.sm->data, v.sm->bytes);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
    }
  } else {
    const std::filesystem::path act_scales_path = linear::int4::find_act_scales(w4a4.act_scales);
    const Safetensors act_file(act_scales_path);
    auto* d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
    std::size_t max_w4_bytes = 0;
    for (const auto& sp : specs)
      max_w4_bytes = std::max(max_w4_bytes, linear::int4::weight_bytes(sp.n, sp.k, sp.rank, group_size));
    void* d_w4_layer = scratch.alloc(max_w4_bytes, 256);
    linear::int4::Calibrator calibrator(max_n, max_k, max_rank);

    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const std::size_t cur_idx = std::size_t(i) * 4 + j;
        const auto& sp = specs[cur_idx];
        detail::load_folded_fp32(l, linears[cur_idx]);
        const TensorView& act_v = expect_act_scale(act_file, act_scales_path, sp);
        CUDA_CHECK(cudaMemcpyAsync(d_x_rms, act_v.data, act_v.bytes, cudaMemcpyHostToDevice, stream));
        const linear::Weight out = linear::int4::place_weight(d_w4_layer, sp.n, sp.k, sp.rank, group_size);
        const auto raw = calibrator.calibrate_layer(l.values, d_x_rms, sp.n, sp.k, int(cur_idx), out, stream);
        writer.write_layer(sp, raw, stream);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) {
        w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
      } else if ((i + 1) % 10 == 0) {
        log("w4a4", std::format("exporting [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  log("w4a4", std::format("exported self-contained ({:.2f} GB · g={} · r={} · {:.2f} s · {})", gb, group_size,
                          max_rank, secs, out_path.string()));
}

}  // namespace h3::model
