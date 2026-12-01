// In-engine C++/CUDA SVDQuant W4A4 auto-calibration + SHA-256 hash cache (zero Python, zero cuSOLVER).
// Produces and caches h3_hsvdquant_w4a4_v3_g256 checkpoints (r=32, group=256, Walsh-Hadamard H_256, RMS SmoothQuant, coupled diagonal-Hessian HSVDQuant, [-8,+7], clip_w=0.90).
#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::linear::int4 {

// Optional 50-block progress callback (done in 1..total, elapsed_ms, label/key).
using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

struct CacheLoraEntry {
  std::string name;      // filename
  float strength = 0.f;
  std::uint64_t size = 0;
  std::filesystem::path path = {};  // when present and readable, hashed via head/tail content
};

struct CacheKeyInputs {
  std::filesystem::path checkpoint;
  std::vector<CacheLoraEntry> fold_loras;
  std::filesystem::path act_scales;
  std::filesystem::path adapter_overlay;
};

int calibration_group_size();
int calibration_rank_for_block(int block_idx, int total_blocks);

// Computes 16-hex-char (sha256[:16]) cache key from base checkpoint id, ordered fold LoRAs (content-hashed when path exists),
// act_scales hash, and active calibration contract.
std::string compute_cache_key(const CacheKeyInputs& in);

// Resolves $TELA_CACHE/$H3_CACHE/w4a4/<key>.safetensors (default ~/.cache/h3/w4a4/<key>.safetensors).
std::filesystem::path default_cache_path(std::string_view key);

// Discovers native/assets/h3-act-scales.safetensors from preferred path or standard fallbacks.
std::filesystem::path find_act_scales(const std::filesystem::path& preferred);

// Reusable GPU + host scratch for calibrating all 200 DiT block linears in sequence (zero per-layer allocs).
class Calibrator {
 public:
  Calibrator(int max_n, int max_k, int rank = default_rank);
  ~Calibrator();
  Calibrator(const Calibrator&) = delete;
  Calibrator& operator=(const Calibrator&) = delete;

  // Calibrates one folded FP32 weight `w_fp32` [n, k] (modified in place!) using `x_rms_bf16` [k] (device BF16).
  // Outputs disk-format tensors on device: q_weight [n, k/2], w_scale_nk [n, k/g], lora_up [n, r], lora_down_raw [r, k],
  // smooth_scale [k], AND prepares `out` (already placed in model.heap) for immediate execution.
  struct RawDeviceOut {
    std::uint8_t* q_weight = nullptr;
    __half* w_scale_nk = nullptr;
    __nv_bfloat16* lora_up = nullptr;
    __nv_bfloat16* lora_down_raw = nullptr;
    __nv_bfloat16* smooth_scale = nullptr;
  };
  RawDeviceOut calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k, int layer_idx,
                               const Weight& heap_out, cudaStream_t stream);

 private:
  int max_n_ = 0, max_k_ = 0, rank_ = 64, q_ = 80;
  float* d_r_ = nullptr;        // [max(max_n, max_k), q]
  float* d_y_ = nullptr;        // [max_n, q]
  float* d_q_ = nullptr;        // [max_n, q]
  float* d_z_ = nullptr;        // [max_k, q]
  float* d_b_ = nullptr;        // [q, max_k]
  float* d_small_ = nullptr;    // [q, q] + [q, r] + [r, q]
  float* d_up_f32_ = nullptr;   // [max_n, r]
  float* d_dn_f32_ = nullptr;   // [r, max_k]
  float* d_wrms_ = nullptr;     // [max_k]
  float* d_hweight_ = nullptr;  // [max_k] diagonal Hessian weight d^gamma
  float* d_rnorm_ = nullptr;    // [rank_] rank-1 balancing norms
  __half* d_wscale_nk_ = nullptr;      // [max_n, max_k/group]
  __nv_bfloat16* d_dn_raw_ = nullptr;  // [r, max_k]
  void* d_blas_ws_ = nullptr;
  std::size_t blas_ws_bytes_ = 0;
};

// Streaming atomic .safetensors writer: writes JSON header up front and streams layer bytes sequentially (<200 MB host RAM).
struct LayerSpec {
  std::string prefix;  // e.g. "blocks.0.attn.qkv_proj"
  int n = 0, k = 0;
  int rank = default_rank;
};

// Raw host tensor entry streamed ahead of W4A4 block linears in a self-contained checkpoint.
struct RawTensorSpec {
  std::string name;
  const char* dtype = "BF16";  // safetensors dtype string ("F32", "F16", "BF16", "I8", "U8", ...)
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0;
};

class W4A4StreamWriter {
 public:
  // Sidecar W4A4 writer (200 block linears only, h3_svdquant_w4a4_v1).
  W4A4StreamWriter(const std::filesystem::path& final_path, const std::vector<LayerSpec>& layers,
                   int rank = default_rank);

  // Self-contained W4A4 writer: `prefix_tensors` (written via write_host) followed by `layers` (written via
  // write_layer from GPU or write_host from an existing W4A4 sidecar), with format="tela_w4a4_v1", self_contained="true".
  W4A4StreamWriter(const std::filesystem::path& final_path, const std::vector<RawTensorSpec>& prefix_tensors,
                   const std::vector<LayerSpec>& layers, int rank, int group_size,
                   std::string_view format = "tela_w4a4_v1", bool self_contained = true,
                   const std::vector<std::pair<std::string, std::string>>& extra_meta = {});

  ~W4A4StreamWriter();
  W4A4StreamWriter(const W4A4StreamWriter&) = delete;
  W4A4StreamWriter& operator=(const W4A4StreamWriter&) = delete;

  // Streams raw host bytes for the next tensor (prefix tensor or pre-calibrated W4A4 tensor).
  void write_host(const void* host_ptr, std::size_t bytes);
  // Streams one layer's 5 device tensors (in exact layer order matching `layers`) to disk.
  void write_layer(const LayerSpec& spec, const Calibrator::RawDeviceOut& raw, cudaStream_t stream);
  // Flushes, verifies exact byte count, closes, and atomically renames temp file to final_path.
  void finish();

 private:
  std::filesystem::path final_path_, tmp_path_;
  int rank_ = 32;
  int group_size_ = default_group_size;
  std::uint64_t expected_bytes_ = 0;
  std::uint64_t bytes_written_ = 0;
  std::FILE* fp_ = nullptr;
  std::vector<char> io_buf_;
  void* host_stage_ = nullptr;
  std::size_t host_stage_bytes_ = 0;
  bool finished_ = false;

  void init_stream(const std::vector<RawTensorSpec>& prefix_tensors, const std::vector<LayerSpec>& layers,
                   std::string_view format, bool self_contained,
                   const std::vector<std::pair<std::string, std::string>>& extra_meta);
  void write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream);
};

}  // namespace h3::linear::int4
