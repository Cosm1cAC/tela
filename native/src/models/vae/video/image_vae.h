// MiniMaxH3ImageVAE decoder: 24L x 1024d 2D ViT still-image decoder (FP16/BF16 safetensors).
// Strictly single-frame (T == 1): supports official minimax_h3_image_vae_fp16 and ostris_h3_image_vae_fp16.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::vae {

class ImageDecoder {
 public:
  // Inspect safetensors header only: true iff file contains a 2D MiniMaxH3ImageVAE decoder (proj_out [768, 1024]).
  static bool is_image_vae_file(const std::filesystem::path& path);

  explicit ImageDecoder(const std::filesystem::path& checkpoint);
  ~ImageDecoder();
  ImageDecoder(const ImageDecoder&) = delete;
  ImageDecoder& operator=(const ImageDecoder&) = delete;

  int num_layers() const;
  int dim() const;

  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int h_lat, int w_lat) const;

  // Normalized latent [24, 1, h_lat, w_lat] FP32 -> RGB24 [h_lat * 16, w_lat * 16, 3].
  std::vector<std::uint8_t> decode(const float* latent, int h_lat, int w_lat,
                                   void* scratch, std::size_t scratch_size, cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::vae
