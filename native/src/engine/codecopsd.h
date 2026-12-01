// Reference-token pruning & tiering: CodecOPSD (H.264 MV+residual) and Training-Free PCRG (arXiv:2611.22717v3,
// 3-tier Keep / Cache-KV / Prune from local 3x3 VAE latent redundancy + Qwen3-VL Layer-24/40 attention saliency).
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace h3::engine {

inline constexpr std::string_view k_default_ref_lora = "codecopsd_minimax_h3_ref2va.safetensors";

enum class RefTokensMode : std::uint8_t {
  full,   // 100% exact reference tokens every step (default)
  codec,  // H.264 MV+residual pruning (CodecOPSD)
  pcrg,   // training-free 3-tier Keep / Cache-KV / Prune (PCRG)
};

// Reference-token settings owned by engine::Options; off (RefTokensMode::full) by default so baseline renders stay bit-identical.
struct CodecOpsdSettings {
  RefTokensMode mode = RefTokensMode::full;
  bool is_enabled = false;
  bool is_vlm_drop = true;           // prune VLM vision tokens (matching codecopsd_minimax_h3_ref2va.safetensors)
  std::optional<float> video_drop;   // nullopt = threshold only; 0.70f default for codec / pcrg
  float pcrg_sigma = 0.40f;          // PCRG saliency threshold g > sigma -> CACHE-KV, else PRUNE
  std::filesystem::path ref_mask;    // optional generic binary/luma mask video or image (pixel > 127 -> never pruned)
  std::filesystem::path lora = k_default_ref_lora;  // empty = training-free
  float lora_strength = 1.f;
};

// Per-reference token keep masks on the MiniMax-H3 token grid [t_tok, h_tok, w_tok] (32x32 px per token).
struct Gaze {
  std::vector<std::uint8_t> keep;      // 1 = keep for DiT, 0 = drop
  std::vector<std::uint8_t> vlm_keep;  // 1 = keep for VLM (superset of keep); empty when !want_vlm
  int t_tok = 0, h_tok = 0, w_tok = 0;

  int kept_count() const;
  int total_count() const { return t_tok * h_tok * w_tok; }
};

// PCRG 3-tier assignment on one spatial patch grid [ph, pw] (32x32 px per cell).
enum class PcrgTier : std::uint8_t { prune = 0, cache = 1, keep = 2 };

struct PcrgAssignment {
  std::vector<PcrgTier> tiers;           // [ph * pw]
  std::vector<std::uint8_t> keep_mask;   // [ph * pw]: 1 for KEEP or CACHE-KV (survives into DiT), 0 for PRUNE
  std::vector<std::uint8_t> cache_mask;  // [ph * pw]: 1 for CACHE-KV (Step-0 KV cached, skipped on later steps)
  int ph = 0, pw = 0;
  int keep_count = 0, cache_count = 0, prune_count = 0;
};

// First pixel frame of each MiniMax-H3 token frame (17-frame clips: 1 + 4x4).
std::vector<int> frame_groups(int num_frames);

// Frame indices sampled by Qwen3-VL at sample_fps from a video at fps (rounded, deduplicated).
std::vector<int> sampled_frames(int num_frames, double fps = 24.0, double sample_fps = 2.0);

// Exact H.264 codec gazer on uint8 RGB24 [t, h, w, 3] (t == 1: image, t > 1: video).
// Non-multiple-of-32 dimensions are reflect-padded on the bottom/right without repeating the edge pixel.
Gaze codec_gaze(const std::uint8_t* rgb, int t, int h, int w, std::optional<float> video_drop, bool want_vlm = true,
                const std::filesystem::path& ffmpeg_path = {});

// Resamples a single [h_in, w_in] binary mask onto [h_out, w_out] by logical-OR over overlapping input cells.
std::vector<std::uint8_t> or_resize(std::span<const std::uint8_t> keep, int h_in, int w_in, int h_out, int w_out);

// Maps one sheet's vlm_keep onto Qwen3-VL's merged vision grid [mh, mw].
std::vector<std::uint8_t> sheet_vlm_keep(const Gaze& sheet_gaze, int mh, int mw);

// Maps the guide video's vlm_keep onto Qwen3-VL's merged vision grid [blocks, mh, mw] (24 fps -> 2 fps paired blocks).
std::vector<std::uint8_t> guide_vlm_keep(const Gaze& guide_gaze, int guide_frames, int mh, int mw, int blocks,
                                         double fps = 24.0, double sample_fps = 2.0);

// PCRG Eqs. 5-10: local temporal-variance + spatial-edge redundancy r in [0, 1] on VAE latent [24, t, lh, lw] -> [lh/2, lw/2].
std::vector<float> pcrg_redundancy_scores(std::span<const float> latent, int t, int lh, int lw);

// PCRG local 3x3 non-overlapping block ranking: marks top floor(rho * block_size) cells (at most block_size - 1) as redundant.
std::vector<std::uint8_t> pcrg_block_rank(std::span<const float> r_map, int ph, int pw, float rho = 0.70f);

// PCRG 3-tier assignment from redundancy r_map and VLM saliency g_map (both [ph * pw] in [0, 1]),
// with 1-cell geometric closing over active KEEP tokens (r <= p30) promoting adjacent smooth interiors to CACHE-KV.
PcrgAssignment pcrg_assign(std::span<const float> r_map, std::span<const float> g_map, int ph, int pw,
                           float rho = 0.70f, float sigma = 0.40f);

// Downsamples an RGB24 mask [t, h, w, 3] (pixel > 127 -> protected) onto the guide token grid [target_t, target_h, target_w].
std::vector<std::uint8_t> ref_mask_from_rgb(const std::uint8_t* rgb, int t, int h, int w, int target_t, int target_h,
                                            int target_w, int guide_frames = 0);

// Reads an optional --ref-mask video or image and downsamples it onto the guide token grid [target_t, target_h, target_w].
std::vector<std::uint8_t> load_ref_mask(const std::filesystem::path& path, int target_t, int target_h, int target_w,
                                        int guide_frames);

}  // namespace h3::engine
