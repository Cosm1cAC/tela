// The video VAE: pixels to latents (the 3D causal CNN encoder) and latents to frames (the ViT decoder), both tiled as the
// reference.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::vae {

// The pictures the encoders read, as the reference makes them (DESIGN.md §3 encode): RGB24 rows in, RGB24 rows out. Both
// go through 8 bit exactly where the reference does, so the result is its pixels, not similar ones.
// The guide: the workflow's ImageScale "area" to the feed size (feed_w x feed_h), rounded down to 8 bit, then the H3
// node's Lanczos to the canvas (w x h). frames: [count, height, width, 3]; returns [count, h, w, 3].
std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h);
// The sheet: the H3 node's Lanczos to the canvas (w x h). rgb: [height, width, 3]; returns [h, w, 3].
std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h);

// Spatial tiling along one axis, matching MiniMaxH3VideoVAE.split_tiles (vae.py).
struct Tiles {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> overlap;
};
Tiles split_tiles(int input_len, int tile_overlap_min, int tile_size = 256, int vae_ratio = 16);

// Encoder convolution precision: fp16 matches the reference cuDNN path; int8_levels01 runs 3x3x3 convs across levels 0-5
// in block-256 ConvRot INT8 with fast FP16-accum 1x1/conv_in MMA and fused GroupNorm moments.
enum class EncodePrecision : std::uint8_t {
  fp16,
  int8_levels01,
};

// One layer's output on tile (0, 0) of temporal chunk 0, laid out [c, t, h, w] FP16 (test probe).
struct EncodeTap {
  std::string name;
  int c = 0, t = 0, h = 0, w = 0;
  std::vector<__half> values;
};

// The 3D causal CNN encoder (minimax_h3_video_vae_{fp16,int8_convrot}.safetensors). Holds weights in pinned host memory
// (zero persistent VRAM) and runs inside caller-borrowed device scratch.
class Encoder {
 public:
  explicit Encoder(const std::filesystem::path& checkpoint,
                   EncodePrecision precision = EncodePrecision::fp16);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  static int latent_frames(int frames);
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int frames, int height, int width) const;

  // RGB24 [height, width, 3] -> normalized sheet latent [24, 1, height/16, width/16] FP32.
  std::vector<float> encode_sheet(const std::uint8_t* rgb, int height, int width,
                                  void* scratch, std::size_t scratch_size, cudaStream_t stream) const;

  // RGB24 [count, height, width, 3] -> normalized guide latent [24, latent_frames(count), height/16, width/16] FP32.
  std::vector<float> encode_guide(const std::uint8_t* frames, int count, int height, int width,
                                  void* scratch, std::size_t scratch_size, cudaStream_t stream,
                                  std::vector<EncodeTap>* taps = nullptr) const;

  // FP16 [-1, 1] [3, count, height, width] (ComfyUI model_in) -> normalized latent [24, latent_t, h/16, w/16] FP32.
  std::vector<float> encode_model_in(const __half* model_in, int count, int height, int width,
                                     void* scratch, std::size_t scratch_size, cudaStream_t stream,
                                     std::vector<EncodeTap>* taps = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Single-tile block and raw-pixel outputs for oracle testing (matches oracle-c092-int8-{free,teacher}.safetensors).
struct DecodeTap {
  std::vector<float> blocks;  // [36, rows, 2048] FP32
  std::vector<float> pixels;  // [3, t * 4, h * 16, w * 16] FP32 (raw, before ImageNet un-normalization)
};

// Decoder linear precision: int8 runs the checkpoint's ConvRot INT8 weights; int4 re-quantizes transformer linears to
// Walsh-Hadamard W4A4 (g=128 qkv/w1/w2, g=64 out) at load time (zero persistent VRAM, 2x smaller weights, native s4xs4 Tensor Cores).
enum class DecodePrecision : std::uint8_t {
  int8,
  int4,
};

// The 36-layer ViT3D decoder (minimax_h3_video_vae_int8_convrot.safetensors). Holds weights in pinned host memory
// (zero persistent VRAM) and runs inside caller-borrowed device scratch (resident across chunks when scratch fits).
class Decoder {
 public:
  explicit Decoder(const std::filesystem::path& checkpoint, DecodePrecision precision = DecodePrecision::int8);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static int output_frames(int latent_t);
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int t, int h, int w) const;

  // Normalized latent [24, t, h, w] FP32 -> RGB24 [output_frames(t), h*16, w*16, 3] uint8.
  // Optional frames_f32 receives finalized [0, 1] FP32 frames in the same [frames, h*16, w*16, 3] layout.
  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w,
                                   void* scratch, std::size_t scratch_size, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

  // Single post_quant_conv tile [24, t, h, w] FP32 -> all 36 block outputs and raw pixels (test probe).
  DecodeTap decode_tile(const float* post_quant_z, int t, int h, int w,
                        void* scratch, std::size_t scratch_size, cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::vae
