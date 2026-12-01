// Options: every engine setting, by value from the structs that own their defaults; parse() applies "key=value" pairs.
#pragma once

#include "engine/codecopsd.h"
#include "engine/stages.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

inline constexpr std::string_view vae_fp16_file = "minimax_h3_video_vae_fp16.safetensors";
inline constexpr std::string_view vae_int8_file = "minimax_h3_video_vae_int8_convrot.safetensors";
inline constexpr std::string_view ostris_image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view minimax_image_vae_file = "minimax_h3_image_vae_fp16.safetensors";

enum class PreviewMode : std::uint8_t { auto_, on, off };
enum class WindowBlend : std::uint8_t { auto_, average, pin };

struct Options {
  std::filesystem::path checkpoint;  // required (or auto-discovered via default preset / models dir)
  std::filesystem::path models;      // a ComfyUI-style models/ folder: diffusion_models/, loras/, text_encoders/, vae/
  std::filesystem::path text_encoder = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";  // relative -> models/text_encoders
  std::filesystem::path video_vae = vae_fp16_file;          // relative -> models/vae
  std::filesystem::path video_vae_decode = vae_int8_file;   // relative -> models/vae
  std::filesystem::path image_vae = "auto";                 // auto (ostris -> minimax in models/vae), off/none, or file (stills only)
  std::filesystem::path audio_vae = "minimax_h3_audio_vae_fp32.safetensors";               // relative -> models/vae
  std::filesystem::path tokenizer;     // empty = auto-discover native/assets/qwen2-tokenizer
  std::filesystem::path w4a4_weights;  // optional pre-calibrated h3_svdquant_w4a4_v1 .safetensors override
  std::vector<lora::File> loras;     // lora=file[:strength[:fold|branch|ref]], repeatable, in order; a new list replaces the old
  int device = 0;
  bool is_cache = true;              // exact input encode cache + text-encoder sheet prefix KV cache (encode_cache=off forces fresh encode)
  bool is_vae_encode_int8 = true;    // ConvRot INT8 video VAE encoder for levels 0-1 (default true; quant=vae-enc=fp16 for FP16)
  bool is_vae_decode_int4 = true;    // W4A4 + quantized-attn video VAE decoder (default true; quant=vae-dec=int8 to override)
  bool is_text_int4 = false;         // Qwen3-VL 32B 4-bit weight streaming (default false = int8; quant=text=int4 enables W4)
  bool is_preload_codecs = false;    // open text/video/audio codecs eagerly at h3_open (used by `h3 serve` for 0s cold start)
  std::size_t vram_budget = 0;       // 0 = auto (free VRAM minus OS headroom); explicit bytes via vram_budget=8gb|12gb|16gb
  int window_frames = 0;             // 0 = auto (full seq if fits, else MultiDiffusion window); explicit 17k+5 frame window
  int window_overlap = 0;            // 0 = auto (12 latent tokens = 39 frames); explicit overlap frames
  bool is_window_rope_global = false;// false = window-local relative RoPE (0..W-1); true = global temporal RoPE
  WindowBlend window_blend = WindowBlend::auto_;  // auto (pin for T2V/I2V, average for --guide V2V), average, or pin
  PreviewMode preview = PreviewMode::auto_;  // CLI live terminal preview HUD: auto (TTY), on, or off
  float cfg_scale = 0.0f;            // default CFG scale (<= 1.0 disables CFG)
  std::string prompt_neg;            // default negative prompt for CFG
  std::string sampler_name = "lcm";  // requested sampler name: lcm | euler | piflow
  int steps = 0;                     // 0 = sampler default (4 for piflow, 6-knot default otherwise); >0 builds shifted schedule
  std::filesystem::path dwd_adapter; // optional pi-H3 DWD adapter safetensors path
  bool has_explicit_audio_mode = false;     // true if caller explicitly passed audio=...
  bool has_explicit_knots = false;          // true if caller explicitly passed knots=... or steps=...
  bool has_explicit_sampler = false;        // true if caller explicitly passed sampler=...
  bool has_explicit_cfg = false;            // true if caller explicitly passed cfg=...
  bool has_explicit_image_vae = false;      // true if caller explicitly passed image_vae=...
  bool has_explicit_megapixels = false;     // true if caller explicitly passed megapixels=... (or --size <N>mp)
  bool has_explicit_vram_budget = false;    // true if caller explicitly passed vram_budget=...
  bool has_explicit_preload_codecs = false; // true if caller explicitly passed preload_codecs=...
  gpu::Overrides overrides;          // quant=, weights=, linear=, dense=, sparse=, residency=; unset fields come from gpu::pick
  plan::Settings attention;
  PackSettings pack;
  CodecOpsdSettings codec_opsd;
};

// Auto-discover presets/default.txt relative to the executable, cwd, or compiled asset root. Returns empty path if absent.
std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir = {});

// Auto-discover a MiniMax-H3 checkpoint in models_dir/diffusion_models (prefers self-contained W4A4 over INT8/BF16).
std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir);

// Auto-discover a 2D MiniMaxH3ImageVAE checkpoint in models_dir/vae (prefers ostris_h3_image_vae_fp16 to eliminate
// the 16x16 ViT patch-boundary grid at identical decode speed, falling back to official minimax_h3_image_vae_fp16).
std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir);

// Fill unset models, vram_budget, and preload_codecs from env vars / ~/.tela/models defaults (explicit flags win).
void apply_env_defaults(Options& options);

// parse() owns checkpoint, models, codec paths, lora, device, encode_cache (alias: cache), quant=<part>=<type>,
// ref_tokens=full|codec[:drop]|pcrg[:drop[:sigma]], cfg, prompt_neg, sampler, the overrides, pack's keys (knots, shift,
// megapixels) and preset (a file of such lines), and offers every other key to plan::set.
Options parse(std::span<const std::string_view> pairs, Options options = {});

// Applies zero-boilerplate defaults for PDD checkpoints (pdd_steps > 1) without overriding explicit caller flags.
// Image-only PDD checkpoints (!has_audio) also default target resolution to 16 MP (4096x4096 T2I, 3552x4736 at 3:4).
void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio);

}  // namespace h3::engine
