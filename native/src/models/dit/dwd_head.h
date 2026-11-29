// SolH3DWDHead: VAE-decoder-free direct pixel prediction for Lakonik/pi-H3 (arXiv:2611.22287).
// Matches Lakonik/ComfyUI-piFlow (minimax_h3_dwd.py + sol_h3.py): MiniMaxH3DWDNormOut + 8-block NonCausalViT3DDecoder
// with block-major rows, 16x16x5 shifted window attention + 5 global tokens/block, and dual frame-0/frame-1..4 pixel heads.
#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::model {

struct DwdOutput {
  std::vector<std::uint8_t> frames;  // RGB24 [frame_count, height, width]
  int frame_count = 0, width = 0, height = 0;
};

class SolH3DWDHead {
 public:
  // Returns true if `path` is a safetensors file containing LakonLab SolH3DWDHead weights.
  static bool is_dwd_file(const std::filesystem::path& path);

  // Number of output frames produced for `video_t` latent frames (1 + (n_b - 1) * 4 per 5-latent block).
  static int output_frames(int video_t);

  // Load dwd_norm_out.* and dwd_pixel_refiner.* (supports both ConvRot INT8 and dense FP16/BF16 blocks).
  static std::unique_ptr<SolH3DWDHead> open(const std::filesystem::path& path, cudaStream_t stream);

  ~SolH3DWDHead();
  SolH3DWDHead(const SolH3DWDHead&) = delete;
  SolH3DWDHead& operator=(const SolH3DWDHead&) = delete;

  int num_layers() const;
  bool is_int8() const;

  // Decode final DiT video hidden states `video_h` ([video_t * (video_h_lat/2) * (video_w_lat/2), 5376] BF16 on device)
  // modulated by `t_emb` ([8] FP32 on device) directly to RGB24 frames, bypassing the 36-block Video VAE Decoder.
  DwdOutput decode(const __nv_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat, int video_w_lat,
                   Arena& scratch, cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit SolH3DWDHead(std::unique_ptr<Impl> impl);
};

}  // namespace h3::model
