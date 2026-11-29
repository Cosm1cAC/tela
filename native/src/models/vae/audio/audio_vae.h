// The audio VAE: DAC encoder (clip sound -> reference and target latents) and BigVGAN decoder (generated audio latent ->
// 32 kHz stereo waveform). One 32 kHz resample serves both encoder crops. Called only by engine/codecs.cpp.
#pragma once

#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::audio_vae {

constexpr int sample_rate = 32000;
constexpr int step_samples = 800;  // samples one latent step covers
constexpr int streams = 2;         // stereo: both channels go through the mono network
constexpr int channels = 32;       // latent channels

// Planar stereo at 32 kHz.
struct Wave {
  int count = 0;
  std::vector<float> samples;  // [2, count]
};

// The clip's sound as the reference resamples it: torchaudio's `functional.resample` defaults (sinc_interp_hann, lowpass
// filter width 6, rolloff 0.99), in FP32. pcm: [count, channels] interleaved, one or two channels (mono is copied to both).
Wave resample(const float* pcm, int count, int channels, int rate);

// A run of whole steps of a Wave: step_samples * steps samples from first_sample, zeros past the end.
struct Crop {
  int first_sample = 0, steps = 0;
};

// The reference rows: the VAE wrapper's centred crop of the whole clip to a multiple of step_samples.
Crop reference_crop(int count);

// The arithmetic of the convolutions and linear layers: FP32 throughout, or FP32 storage with TF32 tensor-core products
// (ComfyUI's cuDNN convolutions run TF32).
enum class Math : std::uint8_t { fp32, tf32 };

// The packed weight layout shared by device-resident Model and pinned-host HostModel; layers hold offsets in floats.
using Offset = std::size_t;
struct Layer {                  // y = conv(x) + bias; a linear layer is taps 1
  Offset weight = 0, bias = 0;  // weight [taps, out, in]
  int out = 0, in = 0, taps = 0;
};
struct Norm {
  Offset gamma = 0, beta = 0;
};
struct Unit {  // Snake, conv k7 (dilation), Snake, conv k1, residual
  Offset alpha_a = 0, alpha_b = 0;
  Layer wide, narrow;
  int dilation = 0;
};
struct Block {  // three units, Snake, the strided conv that doubles the channels
  Unit units[3];
  Offset alpha = 0;
  Layer down;
  int stride = 0;
};
struct Layout {
  Layer stem;
  Block blocks[5];
  Offset alpha = 0;
  Layer last;
  Norm norm1, norm2, norm3, norm_mlp;
  Layer qkv;                  // 2048 -> 3 * 2048; the bias is [q bias, zeros, v bias]
  Layer attn_proj, proj;      // 32 -> 32 on the head-pooled attention; 2048 -> 32 on norm3
  Layer gate_up, down;        // the GeGLU MLP: 32 -> 2 * 64 (gate rows, then up rows), 64 -> 32
  Layer mean_proj;
  Offset latents_mean = 0, latents_std = 0;
  std::size_t weight_bytes = 0;
  Math math = Math::fp32;
};

// Device-resident weights, one allocation.
struct Model : Layout {
  float* device = nullptr;

  explicit Model(const std::filesystem::path& checkpoint, Math math = Math::fp32);  // throws on a missing file or a tensor of another shape
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
};

// [Agent] Pinned-host packed weights (0 MiB persistent VRAM): loaded and repacked once from disk, then copied H2D into
// the front of the caller's borrowed scratch arena at encode time.
struct HostModel : Layout {
  std::unique_ptr<Pinned> pinned;

  explicit HostModel(const std::filesystem::path& checkpoint, Math math = Math::fp32);
  ~HostModel();
  HostModel(const HostModel&) = delete;
  HostModel& operator=(const HostModel&) = delete;
};

// [Agent] BigVGAN decoder layout (32 kHz stereo vocoder: dec_in_proj -> conv_pre -> 7 upsample stages x 3 AMPBlock1 ->
// activation_post -> conv_post). Packed in pinned host memory (0 MiB persistent VRAM) and loaded lazily on first
// --audio generate render.
struct AntiAliasAct {
  Offset alpha = 0;        // exp(log_alpha) [ch]
  Offset inv_beta = 0;     // 1 / (exp(log_beta) + 1e-9) [ch]
  Offset up_filter = 0;    // [12]
  Offset down_filter = 0;  // [12]
};
struct AmpBlock {
  AntiAliasAct acts[6];
  Layer convs1[3];
  Layer convs2[3];
  int kernel = 0;
};
struct UpStage {
  Layer up;  // ConvTranspose1d packed as [taps, out, in]
  int stride = 0;
  AmpBlock resblocks[3];
};
struct DecoderLayout {
  Layer dec_in_proj;  // 32 -> 2048, k=1
  Layer conv_pre;     // 2048 -> 1024, k=7
  UpStage stages[7];  // strides (5,5,2,2,2,2,2), channels 1024 -> 512 -> ... -> 8
  AntiAliasAct act_post;
  Offset conv_post_weight = 0;  // [8, 7] (1 output channel, no bias)
  Offset latents_mean = 0, latents_std = 0;
  std::size_t weight_bytes = 0;
  Math math = Math::fp32;
};

struct DecoderHostModel : DecoderLayout {
  std::unique_ptr<Pinned> pinned;

  explicit DecoderHostModel(const std::filesystem::path& checkpoint, Math math = Math::fp32);
  ~DecoderHostModel();
  DecoderHostModel(const DecoderHostModel&) = delete;
  DecoderHostModel& operator=(const DecoderHostModel&) = delete;
};

// Device memory one encode of `steps` steps needs (activations, the zero halos the convolutions read, cuBLASLt's workspace).
std::size_t scratch_bytes(int steps);
// Device memory one encode of `steps` steps with `HostModel` needs (packed weights + activation scratch).
std::size_t scratch_bytes(const HostModel& model, int steps);

// Device memory one decode of `steps` latent steps needs (packed decoder weights + BigVGAN activation scratch).
std::size_t decode_scratch_bytes(const DecoderHostModel& model, int steps);

// One stage's activations on the host, [2, rows, cols], for the tests that check stage by stage.
struct Stage {
  std::string name;
  int rows = 0, cols = 0;
  std::vector<float> values;
};

// The latent [32, 2, steps] of the crop of `wave`, in FP32, normalised by the model's latent mean and std. `scratch` is
// scratch_bytes(steps) bytes of device memory. Waits for the stream. `stages`, when given, receives each stage's output
// (a test's probe, it waits on the stream at each).
std::vector<float> encode(const Model& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages = nullptr);

// Same as above, copying `model`'s pinned weights into the front of `scratch` (`scratch_bytes(model, crop.steps)` bytes).
std::vector<float> encode(const HostModel& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages = nullptr);

// Encodes multiple crops (e.g. reference + target) with a single H2D weight upload into `scratch`
// (`scratch_bytes(model, max_steps)` bytes).
std::vector<std::vector<float>> encode(const HostModel& model, const Wave& wave, const std::vector<Crop>& crops,
                                       void* scratch, cudaStream_t stream);

// Decodes a normalized audio latent [32, 2, steps] FP32 into interleaved stereo PCM [steps * 800, 2] at 32 kHz clamped
// to [-1, 1]. `scratch` is decode_scratch_bytes(model, steps) bytes of device memory. Waits for the stream.
std::vector<float> decode(const DecoderHostModel& model, const float* latent, int steps, void* scratch,
                          cudaStream_t stream);

}  // namespace h3::audio_vae
