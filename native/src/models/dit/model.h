// The H3 DiT: DiT input tensors in, final latent out. Its weights, its request, and this folder's functions in call order.
#pragma once

#include "core/arena.h"
#include "core/config.h"
#include "core/heap.h"
#include "core/ring.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "layout/layout.h"
#include "lora/lora.h"
#include "lora/ref_branch.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {

enum class Sampler : std::uint8_t {
  lcm,     // x = denoised, then re-noised to the next sigma with that step's noise (k-diffusion sample_lcm)
  euler,   // standard FlowMatch Euler sampler (base MiniMax-H3 + optional CFG)
  piflow,  // pi-Flow v2 2-step / 4-step sampler (with optional pi-H3 DWD pixel head)
};
inline constexpr std::pair<std::string_view, Sampler> sampler_names[] = {
    {"lcm", Sampler::lcm}, {"euler", Sampler::euler}, {"piflow", Sampler::piflow}};
int noise_count(Sampler sampler, int steps);   // step noises the sampler consumes (lcm: steps - 1)

// The DiT's input for one render, in host memory: what the engine's pack stage builds and request.safetensors holds.
struct Request {
  layout::Layout layout;
  std::vector<__nv_bfloat16> text;   // [text rows, 5120], Qwen3-VL layer-50 states
  std::vector<float> cond_video;     // [video condition rows, 96]: patchified references after noise augmentation, ComfyUI order
  std::vector<float> cond_audio;     // [audio condition rows, 32], ComfyUI order
  float visual_aug = 0, audio_aug = 0;  // the condition rows' timestep pins
  std::vector<float> video;          // [24, video_t, video_h, video_w]: x0 = noise_scaling(sigma_0, noise, clean)
  int video_t = 0, video_h = 0, video_w = 0;
  std::vector<float> audio;          // [32, 2, audio_t]
  int audio_t = 0;
  float audio_scale = 1;             // the sampler carries audio on the video schedule; 1 = none
  std::vector<float> noise_video, noise_audio;  // the initial noise: masked rows are re-noised from it every step
  std::vector<float> clean_video, clean_audio;  // the latent before noise: masked rows end on it
  std::vector<float> mask_video, mask_audio;    // denoise masks, latent-shaped; empty = generate everything (0 = pinned/forced, 1 = generated)
  std::vector<std::vector<float>> step_noise_video, step_noise_audio;  // noise_count(sampler, steps) each
  std::vector<float> sigmas;         // steps + 1
  Sampler sampler = Sampler::lcm;
  float shift_video = 0, shift_audio = 0;
  std::vector<__nv_bfloat16> text_uncond;   // optional negative-prompt states for CFG (empty = off)
  layout::Layout layout_uncond;             // layout for text_uncond pass (rows == 0 = off)
  float cfg_scale = 0.f;                    // <= 1.0 disables CFG
  std::filesystem::path dwd_adapter;        // optional pi-H3 DWD adapter safetensors (empty = off)
};

struct Result {
  std::vector<float> video, audio;   // the final latents
  double refiner_ms = 0;
  std::vector<double> step_ms;
  std::vector<std::uint8_t> dwd_frames;     // optional RGB24 [dwd_frame_count, dwd_height, dwd_width] from DWD head
  int dwd_frame_count = 0, dwd_width = 0, dwd_height = 0;
};

struct Block {
  linear::Weight qkv, out, fc1, fc2;                     // profile.weights
  std::array<std::span<const lora::Factors>, 4> branch;  // per linear, in that order; empty unless a branch LoRA patches it
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  const __nv_bfloat16* adaln = nullptr;       // [6 * 3 * hidden, curve_dim]
  const float* adaln_bias = nullptr;          // the FP16 bias rounded to BF16 at load, held in FP32 (as the reference)
};

struct RefinerBlock {
  linear::Weight qkv, out, fc1, fc2;  // Format::bf16
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct Weights {
  std::array<Block, block_count> blocks;
  std::array<RefinerBlock, refiner_block_count> refiner;
  linear::Weight condition;  // Format::bf16, with its bias
  std::span<const lora::Factors> condition_branch;
  const __nv_bfloat16* refiner_norm = nullptr;
  const __nv_bfloat16 *video_patch = nullptr, *audio_patch = nullptr;
  const float *video_patch_bias = nullptr, *audio_patch_bias = nullptr;
  const float* curve_table = nullptr;  // [curve_rows, curve_dim]
  const float* inv_freq = nullptr;     // [rope_freqs]
  const __nv_bfloat16 *head_norm = nullptr, *head_adaln = nullptr;
  const float* head_adaln_bias = nullptr;  // FP16 in the checkpoint, rounded to BF16 at load, held in FP32
  bool has_audio = true;
  int pdd_steps = 1;
  std::vector<float> pdd_sigmas;
  std::vector<float> video_head_raw_w;
  std::vector<float> video_head_raw_b;
  const __nv_bfloat16 *video_head = nullptr, *audio_head = nullptr;
  const float *video_head_bias = nullptr, *audio_head_bias = nullptr;
  __nv_bfloat16* video_head_dyn = nullptr;
  float* video_head_dyn_bias = nullptr;
  std::vector<lora::Factors> branch_factors;  // what the branch spans point into (device data in the branch heap)
  std::array<std::size_t, block_count> block_offset{};  // byte offset of each block inside model.heap
  std::array<std::size_t, block_count> block_bytes{};   // byte size of each block inside model.heap
  std::size_t non_block_bytes = 0;                      // bytes before blocks[0] (always kept resident)
};

// The request's latent tensors on the device, each packed like the latent (video, then audio). render() uploads them;
// a test may point them at its own.
struct Latents {
  float* noise = nullptr;       // the initial noise: masked elements are re-noised from it every step
  float* clean = nullptr;       // the latent before noise: masked elements end on it
  float* mask = nullptr;        // the denoise mask; null = every element generated
  float* step_noise = nullptr;  // [noise_count, floats]
  std::size_t video_floats = 0, floats = 0;
};

// Every device buffer of one render, placed in the one arena by prepare() by lifetime: the request's tensors
// and the render's tables live the whole render, the block scratch only in the block phase that uses it, so buffers
// whose phases never meet share bytes. The refiner runs through the same phases before step 0, on the text rows.
// Pointers stay valid until the next prepare().
struct Buffers {
  // The request, uploaded at render start.
  Latents latents;
  __nv_bfloat16* text_states = nullptr;  // [text rows, text_dim], the refiner's input
  float *cond_video = nullptr, *cond_audio = nullptr;
  double* positions = nullptr;           // [rows, 3], engine order: the RoPE table's input
  float* curve_t = nullptr;              // [steps, timesteps]: the curve's input
  // The render's tables, made at render start.
  float *x = nullptr, *x_in = nullptr, *denoised = nullptr;  // packed latents
  __nv_bfloat16* text = nullptr;   // [text rows, hidden]: the refined text
  __nv_bfloat16* rope = nullptr;   // [rows, 48, 2, 2], engine order
  float* curve = nullptr;          // [steps, timesteps, curve_dim]: every step's curve rows
  norm::Range* ranges = nullptr;   // [steps, ranges]: every step's modulation ranges
  int timesteps = 0, range_count = 0;   // the per-step capacity of curve and ranges
  void* plan_state = nullptr;
  // The refiner's attention reads no RoPE and keeps its row order: an identity rotation and an identity order.
  __nv_bfloat16* text_rope = nullptr;   // [text rows, 48, 2, 2]
  std::int32_t* text_order = nullptr;   // [heads, text rows]
  norm::Range* text_range = nullptr;    // {0, text rows, 0}
  float *zeros = nullptr, *ones = nullptr;  // [hidden]: neutral modulation (stride 0) for the refiner's norms and sums
  // Scratch.
  __nv_bfloat16* h = nullptr;      // [rows, hidden]: the hidden state (the refiner's on the text rows)
  float *video_rows = nullptr, *audio_rows = nullptr;  // the target latents as rows, before the patch projections
  __nv_bfloat16 *h1 = nullptr, *qkv = nullptr, *attn = nullptr, *y = nullptr, *h2 = nullptr, *fc1 = nullptr;
  void *codes_qkv = nullptr, *codes_out = nullptr, *codes_fc1 = nullptr, *codes_fc2 = nullptr;
  float *adaln = nullptr, *head_adaln = nullptr, *head_rows = nullptr;
  void *attn_workspace = nullptr, *plan_scratch = nullptr, *branch_scratch = nullptr, *ref_branch_scratch = nullptr;
  void* stream_ring = nullptr;  // double-buffered block ring when resident_blocks < block_count
  std::size_t attn_workspace_bytes = 0;
  int swiglu_chunk = mlp_rows;
  int qkv_chunk = 0;          // >0 when chunked QKV single-pass producer is active (b.qkv holds [qkv_chunk, 12288])
  int qkv_cfg_branch = 0;     // 0 = cond, 1 = uncond (indexes lagged stats slot)
  float* qkv_stats = nullptr;        // [block_count * 2, 2, heads, 128] FP32 lagged (k_mean, v_peak)
  float* qkv_v_peak_next = nullptr;  // [heads, 128] FP32 per-block scratch for next-step v_peak
  std::array<bool, block_count * 2> qkv_stats_valid{};
};

struct Progress {
  void* ctx = nullptr;
  // Fired every 5 blocks (and on the final block) from evaluate(); never sync `stream` synchronously here.
  void (*on_block)(void* ctx, int step, int steps, int block, int blocks, cudaStream_t stream) = nullptr;
  // Fired once per step after denoised x0-hat is ready (planar [24, video_t, video_h, video_w] float32).
  void (*on_step_x0)(void* ctx, int step, int steps, const float* denoised, bool is_device,
                     int video_t, int video_h, int video_w, double step_ms, cudaStream_t stream) = nullptr;
};

struct Model {
  gpu::Profile profile;
  Heap heap;         // weights
  Heap branch_heap;  // branch LoRA factors; recreated when the branch list changes
  Arena arena;       // the render's activations, the request's tensors and the plan's state
  Buffers buffers;   // where prepare() placed them
  plan::Resources plan;  // the plan seam's engine-lifetime state
  Weights weights;
  std::size_t vram_budget = 0;  // active VRAM ceiling in bytes (0 = auto)
  int resident_blocks = block_count;  // blocks [0, resident_blocks) resident in heap; [resident_blocks, 50) streamed
  Progress* progress = nullptr;
  Pieces stream_pieces;
  std::unique_ptr<Pinned> refiner_pinned;  // non-null when token_refiner (1,470 MiB BF16) is offloaded to pinned RAM
  std::unique_ptr<lora::RefBranch> ref_lora;  // CodecOPSD ref-row-only streamed branch LoRA (null when off)
};

// The model linears as LoRA files name them: what lora::open checks keys and shapes against.
std::vector<lora::Linear> linears();

// Optional 50-block W4A4 calibration progress callback (done in 1..total, elapsed_ms, cache/checkpoint label).
using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

// Optional W4A4 SVDQuant checkpoint override, activation RMS scales path, and fold LoRA list for cache key.
struct W4A4LoadOptions {
  std::filesystem::path w4a4_weights;
  std::filesystem::path act_scales;
  std::vector<lora::File> fold_loras;
  std::filesystem::path adapter_overlay;  // optional full-weight replacement overlay (e.g. LakonLab pi-H3 DWD adapter)
  std::size_t vram_budget = 0;  // 0 = auto (cudaMemGetInfo free - headroom); >0 = explicit VRAM ceiling in bytes
  CalibrateProgress on_calibrate;  // null = fall back to periodic stdout log lines
};

// PDD stacked output head config and exact ComfyUI _pdd_head span/blend math.
struct PddConfig {
  int steps = 1;
  std::vector<float> sigmas;
};
struct PddSpan {
  int start = 0;
  int stop = 1;
};
PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows = 0);
PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next);
void blend_pdd_head(std::span<const float> raw, std::size_t stride, std::span<const float> grid,
                    int start, int stop, float* out);

// Inspects an opened checkpoint safetensors without touching GPU memory.
bool has_w4a4_blocks(const Safetensors& file);
bool is_self_contained_w4a4(const Safetensors& file);

// Streams the checkpoint block by block into model.heap: stored weight -> FP32 load scratch -> fold -> quantize to
// profile.weights; unpatched weights in the profile's format are copied as stored. Auto-detects self-contained W4A4
// checkpoints (0 s calibration). Load scratch is freed on return.
void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4 = {});

// Exports ONE self-contained W4A4 .safetensors (~11.9 GB, 0 s calibration on direct load):
// copies all non-block tensors (applying any :fold LoRAs to token_refiner/condition_proj in BF16) plus all 200 W4A4
// block linears (copied from `w4a4.w4a4_weights` if provided, else calibrated on GPU from `checkpoint` + `:fold` LoRAs).
void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4 = {});

// Uploads the branch LoRAs' factors into a fresh branch heap and points the blocks' branch spans at them.
void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream);

// Places the render's arena slots for this request and settings, resizes the arena to the peak and fills
// model.buffers. Before a render or in h3_set, never inside one. Throws on a request the engine cannot run yet.
// The stages around the DiT (the encoders before it, the decoders after it) borrow the whole arena while the DiT
// is idle, so the arena is never smaller than `stage_bytes`, the most scratch any of them asks for.
void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream = nullptr);

// One step's AdaLN inputs, as _forward: the sorted unique timesteps, every segment's modulation row in engine row order
// (t_row(seg_t[kind]) * 3 + tag, text split into tag runs; sorted by begin), and the timestep rows of the two target
// streams.
struct Modulation {
  std::vector<float> timesteps;
  std::vector<norm::Range> ranges;
  int video_t = 0, audio_t = 0;
};
Modulation assign_modulation(const Request& request, float sigma);
// time_shift_sigma: a sigma of one shift's schedule on the other's (the audio stream's sigma from the video's).
float shift_sigma(float sigma, float from, float to);

// condition_proj + the token refiner: text states [rows, text_dim] -> refined text [rows, hidden]; scratch from buffers.
void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream);
// Shifts every non-null weight pointer in `src` by `new_base - old_base` (for streamed block copies in a Ring slot).
Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base);
// One DiT block on h in place; reads the step's curve rows, ranges and the RoPE table from model.buffers.
void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream);
void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream);
// What the refiner and the blocks share, writing y from x on `rows` rows: one linear layer (quantize, multiply, the
// branch LoRAs), and the SwiGLU MLP in mlp_rows chunks.
void run_linear(const Model& model, linear::Format format, const linear::Weight& w, std::span<const lora::Factors> branch,
                const __nv_bfloat16* x, int rows, void* codes, __nv_bfloat16* y, cudaStream_t stream);
void run_mlp(const Model& model, linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2,
             std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
             const __nv_bfloat16* x, int rows, __nv_bfloat16* y, cudaStream_t stream);
// One model evaluation at step i: the denoised latents from x_in (velocity, audio carry, calculate_denoised).
void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream);
// Latents on the device are one packed buffer per tensor: video, then audio.
// The denoise masks around a step, for every sampler: before the model, masked rows are re-noised from the initial noise
// (x*m + scale_latent_inpaint(...)*(1-m)); after it, the denoised output keeps the clean latent on masked rows.
// No mask: x_in = x, and mask_output leaves denoised as it is.
void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in, cudaStream_t stream);
void mask_output(const Latents& latents, float* denoised, cudaStream_t stream);
// The lcm step on device latents: x = denoised, re-noised to the next sigma with that step's noise.
void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream);
// The render: upload the request into the arena, run the refiner, the steps and the sampler, return the final latents.
Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}  // namespace h3::model
