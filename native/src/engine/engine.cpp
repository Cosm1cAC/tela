// Pure C++ engine orchestration: option resolution, weight/LoRA/codec lifecycle, encode -> pack -> sample -> decode,
// VRAM parking/eviction, and checkpoint quantization (extern "C" boundary lives in c_api.cpp).
#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "engine/banner.h"
#include "engine/pack.h"
#include "engine/request.h"
#include "engine/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/dit/sampler.h"
#include "models/vae/video/vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine::detail {

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

std::size_t effective_budget_bytes(const h3_engine& e) {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const std::size_t hw_budget =
      free_b + e.model.arena.capacity() + e.model.heap.mapped() + e.model.branch_heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  if (e.options.vram_budget == 0) return hw_budget;
  const std::size_t cap = e.options.vram_budget > ctx_overhead ? e.options.vram_budget - ctx_overhead : 0;
  return std::min(hw_budget, cap);
}

void park_heaps(h3_engine& e) {
  e.model.arena.release();
  if (e.model.heap.used() > 0 && !e.model.heap.is_parked()) e.model.heap.park(e.stream);
  if (e.model.branch_heap.used() > 0 && !e.model.branch_heap.is_parked()) e.model.branch_heap.park(e.stream);
}

template <class Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

// One fwrite keeps banners/render lines atomic against other threads' log lines without adding a core::log prefix.
void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

fs::path resolve(const fs::path& file, const fs::path& models, const char* folder) {
  return file.is_relative() && !models.empty() ? models / folder / file : file;
}

fs::path default_models_dir() {
  if (const std::string env = os::env_var("H3_MODELS"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) {
    const fs::path comfy = home / "ComfyUI" / "models";
    std::error_code ec;
    if (fs::is_directory(comfy, ec)) return comfy;
  }
  return {};
}

Options resolved(Options options) {
  if (options.models.empty()) options.models = default_models_dir();
  if (options.checkpoint.empty()) options.checkpoint = find_default_checkpoint(options.models);
  if (options.checkpoint.empty()) throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = resolve(options.checkpoint, options.models, "diffusion_models");
  options.text_encoder = resolve(options.text_encoder, options.models, "text_encoders");
  options.video_vae = resolve(options.video_vae, options.models, "vae");
  options.video_vae_decode = resolve(options.video_vae_decode, options.models, "vae");
  if (options.image_vae == "auto") {
    options.image_vae = find_default_image_vae(options.models);
  } else if (!options.image_vae.empty() && !fs::exists(options.image_vae)) {
    options.image_vae = resolve(options.image_vae, options.models, "vae");
  }
  options.audio_vae = resolve(options.audio_vae, options.models, "vae");
  if (!options.tokenizer.empty()) options.tokenizer = resolve(options.tokenizer, options.models, "text_encoders");
  if (!options.w4a4_weights.empty() && !fs::exists(options.w4a4_weights))
    options.w4a4_weights = resolve(options.w4a4_weights, options.models, "diffusion_models");
  if (!options.dwd_adapter.empty() && !fs::exists(options.dwd_adapter)) {
    const fs::path dm = resolve(options.dwd_adapter, options.models, "diffusion_models");
    options.dwd_adapter = fs::exists(dm) ? dm : resolve(options.dwd_adapter, options.models, "loras");
  }
  for (lora::File& file : options.loras) file.path = resolve(file.path, options.models, "loras");
  if (options.codec_opsd.is_enabled && !options.codec_opsd.lora.empty())
    options.codec_opsd.lora = resolve(options.codec_opsd.lora, options.models, "loras");
  if (options.pack.knots.empty()) {
    if (options.pack.sampler == model::Sampler::piflow) {
      const int n = options.steps > 0 ? options.steps : 4;
      options.pack.knots = piflow_sigmas(n, options.pack.shift_video);
    } else if (options.steps > 0) {
      options.pack.knots.reserve(std::size_t(options.steps) + 1);
      const float s = options.pack.shift_video;
      for (int i = 0; i < options.steps; ++i) {
        const float t = 1.f - float(i) / float(options.steps);
        options.pack.knots.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      options.pack.knots.push_back(0.f);
    } else {
      options.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    }
  }
  return options;
}

Options parse_options(const char* const* pairs, int count, const Options& base) {
  if (count < 0 || (count > 0 && !pairs)) throw std::runtime_error("options: a negative count or a missing list");
  std::vector<std::string_view> view;
  view.reserve(std::size_t(count) + 1);
  int scan_from = 0;
  bool has_reset = false;
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    const std::string_view p(pairs[i]);
    if (p.substr(0, p.find('=')) == "reset") { has_reset = true; scan_from = i + 1; }
  }
  bool has_preset_or_ckpt = (!has_reset && !base.checkpoint.empty());
  for (int i = scan_from; i < count; ++i) {
    const std::string_view p(pairs[i]);
    const std::string_view k = p.substr(0, p.find('='));
    if (k == "preset" || k == "checkpoint") { has_preset_or_ckpt = true; break; }
  }
  std::string auto_preset_pair;
  if (!has_preset_or_ckpt) {
    if (const fs::path def_preset = find_default_preset(os::executable_dir()); !def_preset.empty())
      auto_preset_pair = "preset=" + def_preset.string();
  }
  for (int i = 0; i < count; ++i) {
    if (i == scan_from && !auto_preset_pair.empty()) view.emplace_back(auto_preset_pair);
    view.emplace_back(pairs[i]);
  }
  if (scan_from == count && !auto_preset_pair.empty()) view.emplace_back(auto_preset_pair);
  return resolved(parse(view, base));
}

bool has_dit_adapter_tensors(const fs::path& path) {
  if (path.empty() || !fs::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names()) {
      if (name.starts_with("blocks.") || name.starts_with("diffusion_model.blocks.") ||
          name.starts_with("model.diffusion_model.blocks.") || name.starts_with("final_layer.") ||
          name.starts_with("model.diffusion_model.final_layer.")) {
        return true;
      }
    }
  } catch (...) {
  }
  return false;
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

std::vector<lora::File> effective_loras(const Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit) {
    const bool already = std::any_of(files.begin(), files.end(),
                                     [&](const lora::File& f) { return same_file_path(f.path, options.dwd_adapter); });
    if (!already) files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  }
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& file : all)
    if (file.apply == apply) files.push_back(file);
  return files;
}

std::vector<lora::File> loras_with(const Options& options, lora::Apply apply) {
  return loras_with(std::span<const lora::File>(options.loras), apply);
}

bool same(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const Options& a, const Options& b) {
  return a.text_encoder == b.text_encoder && a.video_vae == b.video_vae && a.video_vae_decode == b.video_vae_decode &&
         a.image_vae == b.image_vae && a.audio_vae == b.audio_vae && a.tokenizer == b.tokenizer && a.is_vae_encode_int8 == b.is_vae_encode_int8 &&
         a.is_vae_decode_int4 == b.is_vae_decode_int4 && a.is_text_int4 == b.is_text_int4 &&
         a.vram_budget == b.vram_budget;
}

// Enable Step-0 KV caching across all 50 blocks on the PCRG CACHE-KV tail unless caller explicitly configured reuse.
plan::Settings effective_attention(const Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse;
    s.reuse_blocks = model::block_count;
    s.reuse_anchor = 0;
    s.reuse_adaptive = false;
  }
  return s;
}

// Anti-sink p95-clipped [0, 1] normalization so 1-2 Qwen attention-sink tokens never crush subject/face saliency.
std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)];
  const float hi = sorted[std::min(n - 1, (n * 95) / 100)];
  const float span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f)
    for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void check_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + file.string());
}

std::string identity_of(const Options& options) {
  std::string id = options.checkpoint.string() + "|" + options.models.string() + "|" + options.text_encoder.string() + "|" +
                   options.video_vae.string() + "|" + options.video_vae_decode.string() + "|" + options.image_vae.string() + "|" +
                   options.audio_vae.string() + "|" + options.tokenizer.string();
  if (options.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (options.is_vae_decode_int4) id += "|vae_dec_int4=1";
  if (options.is_text_int4) id += "|text_int4=1";
  if (!options.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + options.codec_opsd.ref_mask.string();
  if (options.codec_opsd.mode == RefTokensMode::pcrg) {
    id += "|pcrg=1";
  } else if (options.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (options.codec_opsd.video_drop ? std::to_string(*options.codec_opsd.video_drop) : std::string("threshold"));
    id += "|vlm=" + std::string(options.codec_opsd.is_vlm_drop ? "1" : "0");
  }
  return id;
}

Codecs& ensure_codecs(h3_engine& e) {
  if (!e.codecs) {
    e.codecs = std::make_unique<Codecs>(CodecPaths{
        .text_encoder = e.options.text_encoder,
        .video_vae = e.options.video_vae,
        .video_vae_decode = e.options.video_vae_decode,
        .image_vae = e.options.image_vae,
        .audio_vae = e.options.audio_vae,
        .tokenizer = e.options.tokenizer,
        .models = e.options.models,
        .is_vae_encode_int8 = e.options.is_vae_encode_int8,
        .is_vae_decode_int4 = e.options.is_vae_decode_int4,
        .is_text_int4 = e.options.is_text_int4,
        .vram_budget = e.options.vram_budget,
    });
    configure_codecs(*e.codecs, e.options.vram_budget, e.options.is_preload_codecs);
  }
  return *e.codecs;
}

Cache make_cache(h3_engine& e) {
  Encoders encoders{
      .prepare = [&e](const h3_inputs& in, const Geometry& g, bool need_guide, bool need_sound) {
        ensure_codecs(e).start_prep(in, g, need_guide, need_sound);
      },
      .prompt = [&e](const h3_inputs& in, const Geometry& g) {
        const bool cap = (e.active_prompt_frames == 0) && (e.options.codec_opsd.mode == RefTokensMode::pcrg);
        Geometry pg = g;
        if (e.active_prompt_frames > 0 && pg.guide_frames > e.active_prompt_frames)
          pg.guide_frames = e.active_prompt_frames;
        return ensure_codecs(e).encode_prompt(in, pg, e.model.arena, e.stream, e.options.is_cache, e.active_gazes, cap);
      },
      .sheets = [&e](const h3_inputs& in, const Geometry& g) {
        return ensure_codecs(e).encode_sheets(in, g, e.model.arena, e.stream);
      },
      .guide = [&e](const h3_inputs& in, const Geometry& g) {
        return ensure_codecs(e).encode_guide(in, g, e.model.arena, e.stream);
      },
      .sound = [&e](const h3_inputs& in, const Geometry& g) {
        return ensure_codecs(e).encode_sound(in, g, e.model.arena, e.stream);
      },
  };
  return Cache(identity_of(e.options), std::move(encoders));
}

model::CalibrateProgress make_calibrate_cb(h3_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           std::size_t vram_budget, cudaStream_t stream, std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    h3_progress_event ev{};
    ev.stage = H3_STAGE_CALIBRATE;
    ev.block = done;
    ev.blocks = total;
    ev.total_blocks = total;
    ev.cc = cc;
    ev.gpu_name = gpu_name.c_str();
    ev.quant = "W4A4";
    ev.vram_budget = vram_budget;
    ev.stage_ms = elapsed_ms;
    ev.encode_ms = -1.0;
    ev.dit_ms = -1.0;
    ev.decode_ms = -1.0;
    ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

void load_weights(h3_engine& e) {
  check_file(e.options.checkpoint, "checkpoint");
  for (const lora::File& file : e.options.loras) check_file(file.path, "LoRA");
  if (!e.options.dwd_adapter.empty()) check_file(e.options.dwd_adapter, "DWD adapter");
  e.is_ready = false;
  const bool dwd_has_dit = has_dit_adapter_tensors(e.options.dwd_adapter);
  const std::vector<lora::File> eff_loras = effective_loras(e.options, dwd_has_dit);
  e.stack = lora::open(eff_loras, model::linears());
  e.model.vram_budget = e.options.vram_budget;
  const std::vector<lora::File> fold_loras = loras_with(std::span<const lora::File>(eff_loras), lora::Apply::fold);
  model::W4A4LoadOptions w4a4_opts{
      .w4a4_weights = e.options.w4a4_weights,
      .act_scales = {},
      .fold_loras = fold_loras,
      .adapter_overlay = dwd_has_dit ? e.options.dwd_adapter : fs::path{},
      .vram_budget = e.options.vram_budget,
      .on_calibrate = {},
  };
  if (dwd_has_dit) {
    log("dwd_adapter", std::format("folding DiT adapter overlay + LoRA from {}", e.options.dwd_adapter.filename().string()));
  }
  if (e.progress_fn && e.model.profile.precision.weights == linear::Format::int4 && e.options.w4a4_weights.empty()) {
    std::string cal_key;
    try {
      const fs::path act = linear::int4::find_act_scales({});
      linear::int4::CacheKeyInputs key_in{
          .checkpoint = e.options.checkpoint, .fold_loras = {}, .act_scales = act, .adapter_overlay = w4a4_opts.adapter_overlay};
      for (const lora::File& lf : fold_loras) {
        std::error_code ec;
        const auto sz = fs::file_size(lf.path, ec);
        key_in.fold_loras.push_back({lf.path.filename().string(), lf.strength, ec ? 0ull : std::uint64_t(sz)});
      }
      cal_key = linear::int4::compute_cache_key(key_in);
    } catch (...) {
      // Cache key probe is advisory; model::load handles authoritative validation.
    }
    w4a4_opts.on_calibrate = make_calibrate_cb(e.progress_fn, e.progress_ctx, e.model.profile.facts.cc, e.gpu_name,
                                               e.options.vram_budget, e.stream, std::move(cal_key));
  }
  model::load(e.model, e.options.checkpoint, e.stack, e.stream, w4a4_opts);
  if (!loras_with(e.options, lora::Apply::branch).empty()) model::attach_branches(e.model, e.stack, e.stream);
  e.model.ref_lora.reset();
  if (e.options.codec_opsd.is_enabled && !e.options.codec_opsd.lora.empty()) {
    check_file(e.options.codec_opsd.lora, "CodecOPSD LoRA");
    e.model.ref_lora = lora::RefBranch::open(e.options.codec_opsd.lora, e.options.codec_opsd.lora_strength);
    log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", e.options.codec_opsd.lora.filename().string(),
                                  double(e.model.ref_lora->host_bytes()) / (1024.0 * 1024.0)));
  }
  e.cache = make_cache(e);
  e.is_ready = true;
}

std::string short_gpu_name(int device) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  std::string gpu = props.name;
  if (gpu.starts_with("NVIDIA GeForce ")) gpu.erase(0, 15);
  return gpu;
}

const char* quant_label(const gpu::Precision& p) {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
  }
  return "W4A4";
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies)
    for (const Copy& c : copies) total += c.bytes;
  return total;
}

void write_banner(const h3_engine& e, double ready_s) {
  const PackSettings& pack = e.options.pack;
  write_text(banner({.model = e.options.checkpoint.stem().string(),
                     .ready_s = ready_s,
                     .gpu = e.gpu_name,
                     .profile = e.model.profile,
                     .power_limit_w = {},
                     .loras = e.options.loras,
                     .attention = e.options.attention,
                     .dense_steps = pack.knots.empty() ? 0 : plan::warmup_steps(e.options.attention, int(pack.knots.size()) - 1),
                     .weights_bytes = e.model.heap.used(),
                     .arena_bytes = e.model.arena.capacity(),
                     .peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity(),
                     .vram_bytes = e.model.profile.facts.vram,
                     .is_colour = has_colour(2),
                     .resident_blocks = e.model.resident_blocks,
                     .total_blocks = model::block_count}));
}

model::Request pack_with_pcrg(const Encoded& encoded, const h3_inputs& eff, const Geometry& geometry,
                              const Options& options) {
  Encoded pruned = encoded;
  const int ph = pruned.guide.h / 2, pw = pruned.guide.w / 2, cells = ph * pw;
  const std::vector<float> r_map = pcrg_redundancy_scores(pruned.guide.latent, pruned.guide.t, pruned.guide.h, pruned.guide.w);

  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const PcrgAssignment asgn = pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  pruned.guide.keep.resize(std::size_t(pruned.guide.t) * cells);
  pruned.guide.cache.resize(std::size_t(pruned.guide.t) * cells);
  for (int tf = 0; tf < pruned.guide.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), pruned.guide.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), pruned.guide.cache.begin() + std::size_t(tf) * cells);
  }
  if (!options.codec_opsd.ref_mask.empty()) {
    const std::vector<std::uint8_t> rmask =
        load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, ph, pw, geometry.guide_frames);
    for (std::size_t i = 0; i < rmask.size(); ++i)
      if (rmask[i] && !pruned.guide.keep[i]) pruned.guide.keep[i] = pruned.guide.cache[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells,
                          req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_with_codec_gaze(const Encoded& encoded, const GazeSet& gazes, double gaze_ms,
                                    const h3_inputs& eff, const Geometry& geometry, const Options& options) {
  Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < pruned.sheets.size(); ++i) pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  pruned.guide.keep = gazes.guide.keep;
  if (!options.codec_opsd.ref_mask.empty()) {
    const std::vector<std::uint8_t> rmask =
        load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, pruned.guide.h / 2, pruned.guide.w / 2,
                      geometry.guide_frames);
    for (std::size_t i = 0; i < std::min(rmask.size(), pruned.guide.keep.size()); ++i)
      if (rmask[i]) pruned.guide.keep[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0;
  for (const Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gazes.guide.kept_count(), gazes.guide.total_count(),
                                int(pruned.prompt.tags.size()), req.layout.rows,
                                req.layout.ref_video_begin, req.layout.ref_video_end));
  return req;
}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  if (in.guide != nullptr || in.guide_frames > 0) {
    if (!in.guide || in.guide_frames <= 0 || in.guide_width <= 0 || in.guide_height <= 0)
      throw std::runtime_error("inputs: the guide is missing or empty");
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet != nullptr || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i) {
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
    }
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  if (in.audio && (in.audio_samples <= 0 || in.audio_rate <= 0 || in.audio_channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
  if (std::isnan(in.cfg_scale) || std::isinf(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

}  // namespace

h3_engine* open(const char* const* pairs, int count, h3_progress_fn progress_fn, void* progress_ctx) {
  const auto start = Clock::now();
  auto e = std::make_unique<h3_engine>();
  e->options = parse_options(pairs, count, {});
  e->progress_fn = progress_fn;
  e->progress_ctx = progress_ctx;
  CUDA_CHECK(cudaSetDevice(e->options.device));
  e->gpu_name = short_gpu_name(e->options.device);
  e->model.profile = gpu::pick(gpu::read(e->options.device), e->options.overrides);
  CUDA_CHECK(cudaStreamCreate(&e->stream));
  e->model.plan = plan::open(effective_attention(e->options));
  load_weights(*e);
  if (e->options.is_preload_codecs) ensure_codecs(*e);
  if (e->options.preview != PreviewMode::on && !progress_fn) write_banner(*e, since_ms(start) / 1000);
  return e.release();
}

void set(h3_engine& e, const char* const* pairs, int count) {
  const Options next = parse_options(pairs, count, e.options);
  CUDA_CHECK(cudaSetDevice(next.device));
  const gpu::Profile profile = e.options.device == next.device && !e.is_ready ? e.model.profile : gpu::pick(gpu::read(next.device), next.overrides);

  const bool is_reload = !e.is_ready || next.checkpoint != e.options.checkpoint || next.device != e.options.device ||
                         next.w4a4_weights != e.options.w4a4_weights || next.dwd_adapter != e.options.dwd_adapter ||
                         profile.precision.weights != e.model.profile.precision.weights ||
                         !same(loras_with(next, lora::Apply::fold), loras_with(e.options, lora::Apply::fold));
  const bool is_rebranch = !same(loras_with(next, lora::Apply::branch), loras_with(e.options, lora::Apply::branch));
  const bool is_replan = !(effective_attention(next) == effective_attention(e.options));
  const bool is_recodecs = !same_codecs(next, e.options);
  const bool is_ref_lora_changed = next.codec_opsd.is_enabled != e.options.codec_opsd.is_enabled ||
                                   next.codec_opsd.lora != e.options.codec_opsd.lora ||
                                   next.codec_opsd.lora_strength != e.options.codec_opsd.lora_strength;
  const bool is_recache = is_recodecs || identity_of(next) != identity_of(e.options);

  e.model.profile = profile;
  if (next.device != e.options.device) {
    CUDA_CHECK(cudaSetDevice(e.options.device));
    e.codecs.reset();
    e.model.arena.release();
    plan::close(e.model.plan);
    if (e.stream) {
      CUDA_CHECK(cudaStreamDestroy(e.stream));
      e.stream = nullptr;
    }
    CUDA_CHECK(cudaSetDevice(next.device));
    e.gpu_name = short_gpu_name(next.device);
    CUDA_CHECK(cudaStreamCreate(&e.stream));
    e.model.plan = plan::open(effective_attention(next));
  } else {
    if (is_replan) {
      plan::close(e.model.plan);
      e.model.plan = plan::open(effective_attention(next));
    }
    if (is_recodecs) e.codecs.reset();
  }

  const Options before = e.options;
  e.options = next;
  e.model.vram_budget = next.vram_budget;
  try {
    if (is_reload) {
      load_weights(e);
    } else {
      if (is_rebranch) {
        const bool dwd_has_dit = has_dit_adapter_tensors(e.options.dwd_adapter);
        e.stack = lora::open(effective_loras(e.options, dwd_has_dit), model::linears());
        model::attach_branches(e.model, e.stack, e.stream);
      }
      if (is_ref_lora_changed) {
        std::unique_ptr<lora::RefBranch> next_ref_lora;
        if (!e.options.codec_opsd.lora.empty() &&
            (e.options.codec_opsd.is_enabled || e.options.codec_opsd.lora.filename() != "codecopsd_minimax_h3_ref2va.safetensors")) {
          check_file(e.options.codec_opsd.lora, "Ref LoRA");
          next_ref_lora = lora::RefBranch::open(e.options.codec_opsd.lora, e.options.codec_opsd.lora_strength);
        }
        e.model.ref_lora = std::move(next_ref_lora);
      }
      if (is_recache) e.cache = make_cache(e);
    }
  } catch (...) {
    e.options = before;
    e.model.vram_budget = before.vram_budget;
    if (is_reload) e.is_ready = false;
    throw;
  }
}

void render(h3_engine& e, const h3_inputs& in, h3_outputs& out) {
  if (!e.is_ready) throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  check_inputs(in);
  CUDA_CHECK(cudaSetDevice(e.options.device));
  const auto start = Clock::now();
  out = {};

  model::Request request;
  Geometry geometry;
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0;
  std::string name = "render";
  h3_inputs eff = in;
  if (eff.cfg_scale <= 0.f && e.options.cfg_scale > 0.f) eff.cfg_scale = e.options.cfg_scale;
  if (!eff.prompt_neg && !e.options.prompt_neg.empty()) eff.prompt_neg = e.options.prompt_neg.c_str();
  PackSettings eff_pack = e.options.pack;
  if (eff_pack.audio_mode == AudioMode::forced && !eff.audio && !e.options.has_explicit_audio_mode)
    eff_pack.audio_mode = AudioMode::generate;
  if (eff_pack.audio_mode == AudioMode::none)
    eff.audio = nullptr, eff.audio_samples = 0, eff.audio_rate = 0, eff.audio_channels = 0;

  WindowPlan wplan;
  WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;

  const plan::Settings eff_attn = effective_attention(e.options);
  struct ProgressRelay {
    h3_progress_fn fn = nullptr;
    void* ctx = nullptr;
    h3_progress_event base{};
    void emit(h3_stage stage, double stage_ms = 0.0) {
      if (!fn) return;
      h3_progress_event ev = base;
      ev.stage = stage;
      ev.stage_ms = stage_ms;
      fn(ctx, &ev);
    }
  };
  ProgressRelay relay;
  if (e.progress_fn) {
    relay.fn = e.progress_fn;
    relay.ctx = e.progress_ctx;
    relay.base.steps = e.options.pack.knots.size() > 1 ? int(e.options.pack.knots.size()) - 1 : 6;
    relay.base.blocks = model::block_count;
    relay.base.resident_blocks = e.model.resident_blocks;
    relay.base.total_blocks = model::block_count;
    relay.base.is_spark = eff_attn.variant == plan::Variant::spark ? 1 : 0;
    relay.base.spark_topk = eff_attn.topk;
    relay.base.cc = e.model.profile.facts.cc;
    relay.base.gpu_name = e.gpu_name.c_str();
    relay.base.quant = quant_label(e.model.profile.precision);
    relay.base.vram_budget = e.options.vram_budget;
    relay.base.encode_ms = -1.0;
    relay.base.dit_ms = -1.0;
    relay.base.decode_ms = -1.0;
    relay.base.cuda_stream = e.stream;
  }

  if (eff.request) {
    request = read_request(eff.request);
    name = fs::path(eff.request).parent_path().filename().string();
  } else {
    geometry = engine::geometry(eff, eff_pack);
    if (geometry.frames == 1) {
      eff_pack.audio_mode = AudioMode::none;
      eff.audio = nullptr, eff.audio_samples = 0, eff.audio_rate = 0, eff.audio_channels = 0;
    }
    if (relay.fn) {
      relay.base.frames = geometry.frames;
      relay.base.width = geometry.width;
      relay.base.height = geometry.height;
      relay.base.video_t = geometry.video_t;
      relay.base.video_h = geometry.height / 16;
      relay.base.video_w = geometry.width / 16;
      relay.emit(H3_STAGE_ENCODE_START);
    }
    Codecs& codecs = ensure_codecs(e);
    const std::size_t eff_budget = effective_budget_bytes(e);
    wplan = plan_windows(geometry.video_t, geometry.audio_t, geometry.reference_t, e.options.window_frames,
                         e.options.window_overlap, eff_budget, geometry.height / 16, geometry.width / 16);

    auto mark = Clock::now();
    std::optional<GazeSet> gazes;
    double gaze_ms = 0;
    const bool has_guide = geometry.guide_frames > 0;
    const bool is_pcrg = has_guide && (e.options.codec_opsd.mode == RefTokensMode::pcrg);
    if (!wplan.is_windowed() && has_guide && e.options.codec_opsd.is_enabled && !is_pcrg) {
      const auto g0 = Clock::now();
      gazes = codecs.gaze(eff, geometry, e.options.codec_opsd);
      gaze_ms = since_ms(g0);
    }

    const int prompt_frames =
        wplan.is_windowed() ? std::min(geometry.guide_frames, window_pixel_frames(wplan.window_t)) : geometry.guide_frames;
    const std::size_t guide_scratch = codecs.guide_scratch_bytes(geometry);
    const std::size_t text_vram = (std::size_t(2200) << 20) + std::size_t(prompt_frames / 24) * (std::size_t(40) << 20);
    const std::size_t audio_vram = (eff.audio && geometry.audio_t > 0) ? (std::size_t(750) << 20) : 0;
    const std::size_t codec_vram = std::max({guide_scratch, text_vram, audio_vram});
    const std::size_t resident_vram = e.model.heap.mapped() + e.model.branch_heap.mapped();
    constexpr std::size_t safety = std::size_t(512) << 20;
    if (!e.model.heap.is_parked() &&
        (geometry.guide_frames > 80 || resident_vram + codec_vram + safety > eff_budget)) {
      park_heaps(e);
    }

    e.active_gazes = (gazes && e.options.codec_opsd.is_vlm_drop) ? &*gazes : nullptr;
    e.active_prompt_frames = wplan.is_windowed() ? window_pixel_frames(wplan.window_t) : 0;
    Cache::Result encoded = [&] {
      ScopeGuard cleanup{[&] {
        e.active_gazes = nullptr;
        e.active_prompt_frames = 0;
        codecs.clear_prep();
      }};
      return e.cache.refresh(eff, geometry, !e.options.is_cache);
    }();
    out.encode_ms = since_ms(mark);
    out.is_cache_hit = encoded.is_hit;
    if (relay.fn) {
      relay.base.encode_ms = out.encode_ms;
      relay.emit(H3_STAGE_ENCODE_DONE, out.encode_ms);
    }
    prompt_ms = encoded.prompt_ms, sheet_ms = encoded.sheet_ms, guide_ms = encoded.guide_ms, sound_ms = encoded.sound_ms;

    std::optional<Encoded> enc_cfg;
    const Encoded* pack_src = &encoded.encoded;
    if (eff.cfg_scale > 1.0f) {
      const auto neg_t0 = Clock::now();
      h3_inputs neg_in = eff;
      neg_in.prompt = eff.prompt_neg ? eff.prompt_neg : "";
      Geometry neg_geom = geometry;
      if (wplan.is_windowed()) {
        const int cap_frames = window_pixel_frames(wplan.window_t);
        if (neg_geom.guide_frames > cap_frames) neg_geom.guide_frames = cap_frames;
      }
      enc_cfg = encoded.encoded;
      enc_cfg->prompt_neg = codecs.encode_prompt(
          neg_in, neg_geom, e.model.arena, e.stream, /*use_prefix_cache=*/true,
          (gazes && e.options.codec_opsd.is_vlm_drop) ? &*gazes : nullptr, /*capture_saliency=*/false);
      prompt_ms += since_ms(neg_t0);
      out.encode_ms += since_ms(neg_t0);
      pack_src = &*enc_cfg;
    }

    mark = Clock::now();
    if (!wplan.is_windowed()) {
      Options pack_opts = e.options;
      pack_opts.pack = eff_pack;
      if (is_pcrg) request = pack_with_pcrg(*pack_src, eff, geometry, pack_opts);
      else if (gazes) request = pack_with_codec_gaze(*pack_src, *gazes, gaze_ms, eff, geometry, pack_opts);
      else request = pack(*pack_src, eff, eff_pack);
      request.dwd_adapter = e.options.dwd_adapter;
    } else {
      log("context_window",
          std::format("total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={}",
                      geometry.video_t, geometry.frames, wplan.window_t, window_pixel_frames(wplan.window_t),
                      wplan.stride_t, wplan.overlap_t, wplan.windows.size(),
                      e.options.is_window_rope_global ? "global" : "local"));
      wpacked = pack_windows(*pack_src, eff, eff_pack, wplan, e.options.is_window_rope_global);
      wpacked.base_request.dwd_adapter = e.options.dwd_adapter;
      ctx_windows.reserve(wplan.windows.size());
      for (std::size_t wi = 0; wi < wplan.windows.size(); ++wi) {
        ctx_windows.push_back(model::ContextWindow{
            .layout = std::move(wpacked.windows[wi].layout),
            .cond_video = std::move(wpacked.windows[wi].cond_video),
            .cond_audio = std::move(wpacked.windows[wi].cond_audio),
            .video_begin = wplan.windows[wi].video_begin,
            .video_len = wplan.windows[wi].video_len,
            .audio_begin = wplan.windows[wi].audio_begin,
            .audio_len = wplan.windows[wi].audio_len,
            .video_weights = wplan.windows[wi].video_weights,
            .audio_weights = wplan.windows[wi].audio_weights,
        });
      }
      request.video_t = wpacked.base_request.video_t;
      request.video_h = wpacked.base_request.video_h;
      request.video_w = wpacked.base_request.video_w;
      request.audio_t = wpacked.base_request.audio_t;
      request.audio_scale = wpacked.base_request.audio_scale;
    }
    out.pack_ms = since_ms(mark);
  }

  auto mark = Clock::now();
  if (e.model.branch_heap.is_parked()) e.model.branch_heap.restore(e.stream);
  model::Progress dit_progress{};
  auto attach_progress = [&](int packed_rows, int steps) {
    if (!relay.fn) return;
    relay.base.steps = steps;
    relay.base.frames = vae::Decoder::output_frames(request.video_t);
    relay.base.width = request.video_w * 16;
    relay.base.height = request.video_h * 16;
    relay.base.video_t = request.video_t;
    relay.base.video_h = request.video_h;
    relay.base.video_w = request.video_w;
    relay.base.packed_rows = packed_rows;
    relay.base.resident_blocks = e.model.resident_blocks;
    relay.base.stream_bytes = streamed_bytes(e.model);
    relay.emit(H3_STAGE_SAMPLE_START);
    dit_progress.ctx = &relay;
    dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t s) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_BLOCK;
      ev.step = step;
      ev.steps = steps_;
      ev.block = block;
      ev.blocks = blocks;
      ev.cuda_stream = s;
      r->fn(r->ctx, &ev);
    };
    dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                                 int vt, int vh, int vw, double step_ms, cudaStream_t s) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_STEP_X0;
      ev.step = step;
      ev.steps = steps_;
      ev.video_t = vt;
      ev.video_h = vh;
      ev.video_w = vw;
      ev.stage_ms = step_ms;
      ev.denoised = denoised;
      ev.is_device = is_device ? 1 : 0;
      ev.cuda_stream = s;
      r->fn(r->ctx, &ev);
    };
    e.model.progress = &dit_progress;
  };
  ScopeGuard detach_progress{[&] { e.model.progress = nullptr; }};

  if (!wplan.is_windowed()) {
    const bool has_dwd = !request.dwd_adapter.empty();
    const std::size_t stage_bytes =
        (in.request || has_dwd) ? 0
                                : ensure_codecs(e).decode_scratch_bytes(request.video_t, request.video_h, request.video_w, request.audio_t, eff_pack.audio_mode);
    model::prepare(e.model, request, eff_attn, stage_bytes, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);

    attach_progress(request.layout.rows, std::max(1, int(request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render(e.model, request, eff_attn, e.stream);
    out.sample_ms = since_ms(mark);
  } else {
    plan::Settings win_attn = eff_attn;
    win_attn.reuse_blocks = 0;
    win_attn.reuse_adaptive = false;
    if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;
    const model::Request win0_req = model::make_window_request(wpacked.base_request, ctx_windows[0]);
    model::prepare(e.model, win0_req, win_attn, /*stage_bytes=*/0, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);

    attach_progress(ctx_windows[0].layout.rows, std::max(1, int(wpacked.base_request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render_windowed(e.model, wpacked.base_request, ctx_windows, win_attn, e.stream);
    out.sample_ms = since_ms(mark);
  }
  e.model.progress = nullptr;
  const std::size_t dit_peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity();

  if (!in.request) {
    Codecs& codecs = ensure_codecs(e);
    const std::size_t decode_scratch =
        e.result.dwd_frames.empty()
            ? codecs.decode_scratch_bytes(request.video_t, request.video_h, request.video_w, request.audio_t, eff_pack.audio_mode)
            : ((eff_pack.audio_mode == AudioMode::generate && request.audio_t > 0) ? (std::size_t(512) << 20) : 0);
    const std::size_t dec_resident = e.model.heap.mapped() + e.model.branch_heap.mapped();
    if (decode_scratch > e.model.arena.capacity() &&
        dec_resident + decode_scratch + (std::size_t(256) << 20) > effective_budget_bytes(e)) {
      park_heaps(e);
    }
    if (relay.fn) {
      relay.base.dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
      relay.emit(H3_STAGE_DECODE_START);
    }
    mark = Clock::now();
    e.decoded = codecs.decode(e.result, request, eff, geometry, e.model.arena, e.stream, eff_pack.audio_mode);
    out.decode_ms = since_ms(mark);
    if (relay.fn) {
      relay.base.decode_ms = out.decode_ms;
      if (!e.decoded.frames.empty() && e.decoded.frame_count > 0 && e.decoded.width > 0 && e.decoded.height > 0) {
        const int preview_idx = e.decoded.frame_count / 2;  // frame 0 for still, middle frame for video
        const std::size_t frame_bytes = std::size_t(e.decoded.width) * std::size_t(e.decoded.height) * 3;
        if (std::size_t(preview_idx + 1) * frame_bytes <= e.decoded.frames.size()) {
          relay.base.decoded_rgb = e.decoded.frames.data() + std::size_t(preview_idx) * frame_bytes;
          relay.base.decoded_w = e.decoded.width;
          relay.base.decoded_h = e.decoded.height;
        }
      }
      relay.emit(H3_STAGE_DECODE_DONE, out.decode_ms);
    }
    out.frames = e.decoded.frames.data(), out.frame_count = e.decoded.frame_count, out.width = e.decoded.width, out.height = e.decoded.height;
    out.audio = e.decoded.audio.data(), out.audio_samples = int(e.decoded.audio.size() / 2), out.audio_rate = e.decoded.audio_rate;
  }
  out.peak_bytes = std::max(dit_peak_bytes, e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity());

  if (e.model.profile.residency == gpu::Residency::park) park_heaps(e);

  out.latent = e.result.video.data(), out.latent_floats = e.result.video.size();
  out.step_ms = e.result.step_ms.data(), out.steps = int(e.result.step_ms.size());

  const double dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
  const double total_ms = since_ms(start);
  if (!in.request && !relay.fn) {
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f}",
                              prompt_ms, sheet_ms, guide_ms, sound_ms, out.pack_ms, out.restore_ms, out.sample_ms,
                              out.decode_ms));
  }
  if (relay.fn) {
    relay.base.dit_ms = dit_ms;
    relay.emit(H3_STAGE_DONE, total_ms);
  }

  const int frames = vae::Decoder::output_frames(request.video_t);
  RenderLine line{.name = name,
                  .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                  .megapixels = double(request.video_h) * 16 * request.video_w * 16 / (1024.0 * 1024.0),
                  .total_s = total_ms / 1000,
                  .dit_s = dit_ms / 1000, .encode_s = {}, .decode_s = {}, .joules = {}, .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000, line.decode_s = out.decode_ms / 1000, line.vae = e.decoded.vae_label;
  write_text(render_line(line));
}

void free_vram(h3_engine& e) {
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
  park_heaps(e);
  e.codecs.reset();
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path,
                         h3_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path) throw std::runtime_error("h3_quantize_checkpoint: out_path must not be empty");
  const Options opts = parse_options(options, count, {});
  check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& lf : opts.loras) check_file(lf.path, "LoRA");
  CUDA_CHECK(cudaSetDevice(opts.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  const int cc = prop.major * 10 + prop.minor;
  const std::string gpu_name = prop.name;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  ScopeGuard destroy_stream{[&] {
    if (stream) cudaStreamDestroy(stream);
  }};
  if (!opts.dwd_adapter.empty()) check_file(opts.dwd_adapter, "DWD adapter");
  const bool dwd_has_dit = has_dit_adapter_tensors(opts.dwd_adapter);
  const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
  const lora::Stack stack = lora::open(eff_loras, model::linears());
  model::W4A4LoadOptions w4a4_opts{
      .w4a4_weights = opts.w4a4_weights,
      .act_scales = {},
      .fold_loras = loras_with(std::span<const lora::File>(eff_loras), lora::Apply::fold),
      .adapter_overlay = dwd_has_dit ? opts.dwd_adapter : fs::path{},
      .vram_budget = opts.vram_budget,
      .on_calibrate = make_calibrate_cb(fn, ctx, cc, gpu_name, opts.vram_budget, stream,
                                        fs::path(out_path).filename().string()),
  };
  model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace h3::engine::detail
