// S4-00: Real hardware ceilings & precision/tile/swizzle microbenchmark (DRAM, W8A8, W4A8, W4A4, FP8).
// Measures sustained throughput (GB/s, TOPS), SM clock, power (W), W/TOPS, and temperature via NVML.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <nvml.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm_universal.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call) do {                                                                 \
  cudaError_t _e = (call);                                                                    \
  if (_e != cudaSuccess) {                                                                    \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    std::exit(1);                                                                             \
  }                                                                                           \
} while (0)

#define CUBLAS_CHECK(call) do {                                                               \
  cublasStatus_t _s = (call);                                                                 \
  if (_s != CUBLAS_STATUS_SUCCESS) {                                                          \
    std::fprintf(stderr, "cuBLASLt error %s:%d: %d\n", __FILE__, __LINE__, int(_s));          \
    std::exit(1);                                                                             \
  }                                                                                           \
} while (0)

// ---------------- NVML power/clock sampler ----------------
struct PowerStats {
  double mean_w = 0, max_w = 0, mean_sm_mhz = 0, mean_mem_mhz = 0, max_temp = 0;
  int samples = 0;
};

struct NvmlSampler {
  nvmlDevice_t dev{};
  bool ok = false;
  std::atomic<bool> stop_flag{false};
  std::thread th;
  PowerStats stats{};
  std::string gpu_name;
  unsigned power_limit_w = 0;

  NvmlSampler() {
    if (nvmlInit_v2() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex_v2(0, &dev) == NVML_SUCCESS) {
      ok = true;
      char name[128] = {};
      nvmlDeviceGetName(dev, name, sizeof(name));
      gpu_name = name;
      unsigned mw = 0;
      if (nvmlDeviceGetEnforcedPowerLimit(dev, &mw) == NVML_SUCCESS) power_limit_w = mw / 1000;
    }
  }
  ~NvmlSampler() {
    if (ok) nvmlShutdown();
  }

  void start() {
    stats = {};
    if (!ok) return;
    stop_flag.store(false);
    th = std::thread([this]() {
      double sum_w = 0, sum_sm = 0, sum_mem = 0;
      while (!stop_flag.load()) {
        unsigned mw = 0, sm = 0, mem = 0, temp = 0;
        if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) {
          double w = mw * 1e-3;
          sum_w += w;
          if (w > stats.max_w) stats.max_w = w;
        }
        if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &sm) == NVML_SUCCESS) sum_sm += sm;
        if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &mem) == NVML_SUCCESS) sum_mem += mem;
        if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
          if (double(temp) > stats.max_temp) stats.max_temp = double(temp);
        }
        stats.samples++;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
      if (stats.samples > 0) {
        stats.mean_w = sum_w / stats.samples;
        stats.mean_sm_mhz = sum_sm / stats.samples;
        stats.mean_mem_mhz = sum_mem / stats.samples;
      }
    });
  }

  PowerStats stop() {
    if (!ok) return {};
    stop_flag.store(true);
    if (th.joinable()) th.join();
    return stats;
  }
};

// ---------------- DRAM copy kernel (vectorized 16B streaming) ----------------
__global__ void stream_copy_kernel(int4* __restrict__ dst, const int4* __restrict__ src, size_t n) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  size_t stride = gridDim.x * size_t(blockDim.x);
  for (; i < n; i += stride) {
    dst[i] = src[i];
  }
}

// ---------------- Result record ----------------
struct BenchRow {
  std::string group;
  std::string name;
  int M = 0, K = 0, N = 0;
  double ms = 0;
  double metric = 0;  // TOPS or GB/s
  std::string unit;
  PowerStats pwr;
  double w_per_tops = 0;
};

template <class Fn>
double time_sustained_ms(Fn&& fn, cudaStream_t stream, NvmlSampler& nvml, double target_ms, PowerStats& out_pwr) {
  // Warmup
  for (int i = 0; i < 4; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Probe single iter
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, stream));
  fn();
  CUDA_CHECK(cudaEventRecord(e1, stream));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float probe_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&probe_ms, e0, e1));
  int iters = std::max(5, std::min(500, int(std::ceil(target_ms / std::max(0.05f, probe_ms)))));

  // Brief settle warmup so power cap engages before measurement
  int settle = std::max(2, iters / 4);
  for (int i = 0; i < settle; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  nvml.start();
  CUDA_CHECK(cudaEventRecord(e0, stream));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(e1, stream));
  CUDA_CHECK(cudaEventSynchronize(e1));
  out_pwr = nvml.stop();

  float total_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return double(total_ms) / iters;
}

// ---------------- Exact engine EVT INT8 GEMM (matches native/src/kernels/linear/int8.cu) ----------------
template <class Tile, class WarpTile, int SwizzleN, int Stages>
struct EngineEvtGemm {
  using Output = cutlass::bfloat16_t;
  using Layout = cutlass::layout::RowMajor;
  static constexpr int align = 16;
  static constexpr int align_out = 8;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, WarpTile, Output, align_out, 1>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, cute::Stride<cute::_1, cute::_0, int32_t>>;
  using ColumnScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Output, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Times = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Plus = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
                                                                cute::Stride<int64_t, cute::_1, int64_t>>;
  using ByRow = cutlass::epilogue::threadblock::Sm80EVT<Times, Accumulator, RowScale>;
  using ByColumn = cutlass::epilogue::threadblock::Sm80EVT<Times, ByRow, ColumnScale>;
  using WithBias = cutlass::epilogue::threadblock::Sm80EVT<Plus, ByColumn, Bias>;
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, WithBias>;
  using Adapter = cutlass::gemm::device::GemmUniversalAdapter<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      std::int8_t, Layout, cutlass::ComplexTransform::kNone, align,
      std::int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, align,
      Output, Layout, align_out, std::int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, Epilogue,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, Stages,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel>;

  static bool run(int M, int K, int N, const int8_t* A, const int8_t* B,
                  const float* rs, const float* cs, const cutlass::bfloat16_t* bias,
                  cutlass::bfloat16_t* D, cudaStream_t stream, NvmlSampler& nvml,
                  double target_ms, double& out_ms, PowerStats& out_pwr) {
    typename Epilogue::Arguments epi{
        {{{ {}, {rs, float(1), {cute::_1{}, cute::_0{}, 0}}, {} },
          {cs, float(1), {cute::_0{}, cute::_1{}, 0}}, {}},
         {bias, Output(0), {cute::_0{}, cute::_1{}, 0}}, {}},
        {D, {int64_t(N), cute::_1{}, int64_t(M) * N}}};
    typename Adapter::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1, epi,
        A, B, nullptr, nullptr, int64_t(M) * K, int64_t(K) * N, 0, 0, K, K, 0, 0);
    Adapter gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) return false;
    if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return false;
    out_ms = time_sustained_ms([&]() {
      if (gemm.run(stream) != cutlass::Status::kSuccess) { std::fprintf(stderr, "EVT run failed\n"); std::exit(1); }
    }, stream, nvml, target_ms, out_pwr);
    return true;
  }
};

// ---------------- Plain CUTLASS GemmUniversal runner (W8A8 / W4A8 / W4A4 / FP8) ----------------
template <class ElementA, class ElementB, class ElementC, class ElementAcc,
          class ArchTag, class Tile, class WarpTile, class Inst,
          int AlignA, int AlignB, int SwizzleN, int Stages, class MathOp>
struct PlainGemm {
  using EpilogueOp = cutlass::epilogue::thread::LinearCombination<ElementC, 128 / cutlass::sizeof_bits<ElementC>::value, ElementAcc, float>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmUniversal<
      ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, AlignA,
      ElementB, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, AlignB,
      ElementC, cutlass::layout::RowMajor, ElementAcc,
      cutlass::arch::OpClassTensorOp, ArchTag,
      Tile, WarpTile, Inst, EpilogueOp,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, Stages,
      MathOp>::GemmKernel;
  using Gemm = cutlass::gemm::device::GemmUniversalBase<Kernel>;

  static bool run(int M, int K, int N, const void* A, const void* B, void* D,
                  cudaStream_t stream, NvmlSampler& nvml, double target_ms,
                  double& out_ms, PowerStats& out_pwr) {
    typename Gemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1,
        {1.0f, 0.0f}, A, B, D, D,
        int64_t(M) * K, int64_t(K) * N, int64_t(M) * N, int64_t(M) * N,
        int64_t(K), int64_t(K), int64_t(N), int64_t(N));
    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) return false;
    if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return false;
    out_ms = time_sustained_ms([&]() {
      if (gemm.run(stream) != cutlass::Status::kSuccess) { std::fprintf(stderr, "Gemm run failed\n"); std::exit(1); }
    }, stream, nvml, target_ms, out_pwr);
    return true;
  }
};

#if defined(ENABLE_FP8_SM89)
// ---------------- cuBLASLt FP8 runner (sm_89 only) ----------------
bool run_cublaslt_fp8(cublasLtHandle_t lt, int M, int K, int N,
                      const void* A_f8, const void* B_f8, void* D_bf16,
                      const float* scale_a, const float* scale_b,
                      void* workspace, size_t ws_bytes, bool fast_accum,
                      cudaStream_t stream, NvmlSampler& nvml, double target_ms,
                      double& out_ms, PowerStats& out_pwr) {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
  int8_t fa = fast_accum ? 1 : 0;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_b, sizeof(scale_b)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_a, sizeof(scale_a)));

  // Compute D^T (N x M, col-major) = B^T (N x K, T of K x N) * A^T (K x M, col-major)
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, N, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, M, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M, N));

  cublasLtMatmulPreference_t pref = nullptr;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

  cublasLtMatmulHeuristicResult_t heur[8];
  int found = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layD, pref, 8, heur, &found);
  if (st != CUBLAS_STATUS_SUCCESS || found == 0) {
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC); cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);
    return false;
  }

  // Pick fastest among top heuristic algos
  float alpha = 1.0f, beta = 0.0f;
  int best = 0;
  double best_probe = 1e9;
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < std::min(found, 4); ++i) {
    if (cublasLtMatmul(lt, desc, &alpha, B_f8, layA, A_f8, layB, &beta, D_bf16, layC, D_bf16, layD,
                       &heur[i].algo, workspace, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int r = 0; r < 3; ++r)
      CUBLAS_CHECK(cublasLtMatmul(lt, desc, &alpha, B_f8, layA, A_f8, layB, &beta, D_bf16, layC, D_bf16, layD,
                                  &heur[i].algo, workspace, ws_bytes, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (ms < best_probe) { best_probe = ms; best = i; }
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));

  out_ms = time_sustained_ms([&]() {
    CUBLAS_CHECK(cublasLtMatmul(lt, desc, &alpha, B_f8, layA, A_f8, layB, &beta, D_bf16, layC, D_bf16, layD,
                                &heur[best].algo, workspace, ws_bytes, stream));
  }, stream, nvml, target_ms, out_pwr);

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB);
  cublasLtMatrixLayoutDestroy(layC); cublasLtMatrixLayoutDestroy(layD);
  cublasLtMatmulDescDestroy(desc);
  return true;
}
#endif

int main(int argc, char** argv) {
  std::string json_path;
  double sustain_ms = 600.0;
  double sweep_ms = 220.0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    else if (std::strcmp(argv[i], "--sustain-ms") == 0 && i + 1 < argc) sustain_ms = std::atof(argv[++i]);
    else if (std::strcmp(argv[i], "--sweep-ms") == 0 && i + 1 < argc) sweep_ms = std::atof(argv[++i]);
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  NvmlSampler nvml;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  std::printf("GPU: %s (sm_%d%d, SMs=%d, L2=%.1f MiB, Cap=%u W)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.l2CacheSize / (1024.0 * 1024.0), nvml.power_limit_w);

  std::vector<BenchRow> rows;
  auto record = [&](const std::string& group, const std::string& name, int M, int K, int N,
                    double ms, double metric, const std::string& unit, const PowerStats& pwr) {
    BenchRow r{group, name, M, K, N, ms, metric, unit, pwr, (unit == "TOPS" && metric > 0) ? pwr.mean_w / metric : 0.0};
    rows.push_back(r);
    std::printf("%-10s %-34s %5dx%5dx%5d | %7.3f ms | %7.2f %-4s | %4.0f MHz | %5.1f W (%.3f W/T) | %2.0f C\n",
                group.c_str(), name.c_str(), M, K, N, ms, metric, unit.c_str(),
                pwr.mean_sm_mhz, pwr.mean_w, r.w_per_tops, pwr.max_temp);
    std::fflush(stdout);
  };

  // 1. Sustained DRAM bandwidth (256 MB copy = 512 MB traffic)
  {
    const size_t bytes = 256ull << 20;
    void *src = nullptr, *dst = nullptr;
    CUDA_CHECK(cudaMalloc(&src, bytes));
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    CUDA_CHECK(cudaMemset(src, 0x5a, bytes));
    CUDA_CHECK(cudaMemset(dst, 0x00, bytes));
    PowerStats pwr;
    double ms_copy = time_sustained_ms([&]() {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }, stream, nvml, sustain_ms, pwr);
    record("DRAM", "cudaMemcpyD2D_256MB", 0, 0, 0, ms_copy, (2.0 * bytes) / (ms_copy * 1e6), "GB/s", pwr);

    size_t n16 = bytes / 16;
    int blocks = prop.multiProcessorCount * 8;
    double ms_kern = time_sustained_ms([&]() {
      stream_copy_kernel<<<blocks, 256, 0, stream>>>(static_cast<int4*>(dst), static_cast<const int4*>(src), n16);
    }, stream, nvml, sustain_ms, pwr);
    record("DRAM", "stream_copy_int4_256MB", 0, 0, 0, ms_kern, (2.0 * bytes) / (ms_kern * 1e6), "GB/s", pwr);
    CUDA_CHECK(cudaFree(src));
    CUDA_CHECK(cudaFree(dst));
  }

  // Allocate max GEMM buffers for M=30310, max K=14336, max N=28672
  const int M_dit = 30310;
  const size_t max_A = size_t(M_dit) * 14336;
  const size_t max_B = size_t(14336) * 28672;
  const size_t max_D = size_t(M_dit) * 28672 * 2;  // bf16
  void *dA = nullptr, *dB = nullptr, *dD = nullptr;
  float *dRS = nullptr, *dCS = nullptr, *dScaleOne = nullptr;
  cutlass::bfloat16_t *dBias = nullptr;
  void *dWS = nullptr;
  const size_t ws_bytes = 64ull << 20;
  CUDA_CHECK(cudaMalloc(&dA, max_A));
  CUDA_CHECK(cudaMalloc(&dB, max_B));
  CUDA_CHECK(cudaMalloc(&dD, max_D));
  CUDA_CHECK(cudaMalloc(&dRS, M_dit * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dCS, 28672 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dBias, 28672 * sizeof(cutlass::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&dScaleOne, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dWS, ws_bytes));
  CUDA_CHECK(cudaMemset(dA, 0x11, max_A));
  CUDA_CHECK(cudaMemset(dB, 0x22, max_B));
  CUDA_CHECK(cudaMemset(dD, 0x00, max_D));
  CUDA_CHECK(cudaMemset(dRS, 0x3f, M_dit * sizeof(float)));
  CUDA_CHECK(cudaMemset(dCS, 0x3f, 28672 * sizeof(float)));
  CUDA_CHECK(cudaMemset(dBias, 0x00, 28672 * sizeof(cutlass::bfloat16_t)));
  float one = 1.0f;
  CUDA_CHECK(cudaMemcpy(dScaleOne, &one, sizeof(float), cudaMemcpyHostToDevice));

  struct Shape { const char* tag; int M, K, N; };
  const Shape shapes[] = {
      {"qkv", M_dit, 5376, 7168},
      {"out", M_dit, 5376, 5376},
      {"fc1", M_dit, 5376, 28672},
      {"fc2", M_dit, 14336, 5376},
  };

  auto tops_of = [](int M, int K, int N, double ms) {
    return (2.0 * double(M) * double(K) * double(N)) / (ms * 1e9);
  };

#if defined(ENABLE_FP8_SM89)
  cublasLtHandle_t lt = nullptr;
  CUBLAS_CHECK(cublasLtCreate(&lt));
#endif

  // 2. Sustained Precision Ceiling comparison on all 4 DiT shapes
  for (const auto& s : shapes) {
    double ms = 0; PowerStats pwr;
    // W8A8 Engine EVT (current DiT kernel: 128x256x64, Swizzle<8>, Stages=3)
    if (EngineEvtGemm<cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 8, 3>::run(
            s.M, s.K, s.N, static_cast<const int8_t*>(dA), static_cast<const int8_t*>(dB),
            dRS, dCS, dBias, static_cast<cutlass::bfloat16_t*>(dD), stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("W8A8_EVT_128x256_sw8_st3_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }

    // W8A8 Plain (no EVT overhead check)
    if (PlainGemm<int8_t, int8_t, cutlass::bfloat16_t, int32_t, cutlass::arch::Sm80,
                  cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                  cutlass::gemm::GemmShape<16, 8, 32>, 16, 16, 8, 3, cutlass::arch::OpMultiplyAddSaturate>::run(
            s.M, s.K, s.N, dA, dB, dD, stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("W8A8_Plain_128x256_sw8_st3_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }

    // W4A8 Mixed-Input (s8 A x s4 B upcasted in registers -> s8x s8 MMA)
    if (PlainGemm<int8_t, cutlass::int4b_t, cutlass::bfloat16_t, int32_t, cutlass::arch::Sm80,
                  cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                  cutlass::gemm::GemmShape<16, 8, 32>, 16, 32, 8, 3, cutlass::arch::OpMultiplyAddMixedInputUpcast>::run(
            s.M, s.K, s.N, dA, dB, dD, stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("W4A8_Mixed_128x256_sw8_st3_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }

    // W4A4 (s4 x s4, m16n8k64)
    if (PlainGemm<cutlass::int4b_t, cutlass::int4b_t, cutlass::bfloat16_t, int32_t, cutlass::arch::Sm80,
                  cutlass::gemm::GemmShape<128, 256, 128>, cutlass::gemm::GemmShape<64, 64, 128>,
                  cutlass::gemm::GemmShape<16, 8, 64>, 32, 32, 8, 3, cutlass::arch::OpMultiplyAddSaturate>::run(
            s.M, s.K, s.N, dA, dB, dD, stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("W4A4_128x256_sw8_st3_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }

#if defined(ENABLE_FP8_SM89)
    // FP8 cuBLASLt FastAccum=1 (Ada 660T mode) & FastAccum=0 (330T true FP32 acc)
    if (run_cublaslt_fp8(lt, s.M, s.K, s.N, dA, dB, dD, dScaleOne, dScaleOne, dWS, ws_bytes, true,
                         stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("FP8_cuBLASLt_FastAcc1_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }
    if (run_cublaslt_fp8(lt, s.M, s.K, s.N, dA, dB, dD, dScaleOne, dScaleOne, dWS, ws_bytes, false,
                         stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("FP8_cuBLASLt_FastAcc0_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }
    // CUTLASS Sm89 FP8 (F32 acc & F16 acc)
    if (PlainGemm<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t, float, cutlass::arch::Sm89,
                  cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                  cutlass::gemm::GemmShape<16, 8, 32>, 16, 16, 8, 3, cutlass::arch::OpMultiplyAdd>::run(
            s.M, s.K, s.N, dA, dB, dD, stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("FP8_CUTLASS_F32acc_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }
    if (PlainGemm<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t, cutlass::half_t, cutlass::arch::Sm89,
                  cutlass::gemm::GemmShape<128, 256, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
                  cutlass::gemm::GemmShape<16, 8, 32>, 16, 16, 8, 3, cutlass::arch::OpMultiplyAdd>::run(
            s.M, s.K, s.N, dA, dB, dD, stream, nvml, sustain_ms, ms, pwr)) {
      record("PREC", std::string("FP8_CUTLASS_F16acc_") + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
    }
#endif
  }

  // 3. CUTLASS INT8 Tile + Stages + Swizzle sweep on FC1 (5376->28672) and FC2 (14336->5376) and QKV (5376->7168)
  const Shape sweep_shapes[] = {
      {"qkv", M_dit, 5376, 7168},
      {"fc1", M_dit, 5376, 28672},
      {"fc2", M_dit, 14336, 5376},
  };
  for (const auto& s : sweep_shapes) {
    auto run_evt = [&](const char* label, auto tag_fn) {
      double ms = 0; PowerStats pwr;
      if (tag_fn(s.M, s.K, s.N, ms, pwr)) {
        record("SWEEP", std::string(label) + "_" + s.tag, s.M, s.K, s.N, ms, tops_of(s.M, s.K, s.N, ms), "TOPS", pwr);
      }
    };
#define RUN_EVT_CFG(LABEL, TM, TN, TK, WM, WN, WK, SW, ST) \
    run_evt(LABEL, [&](int M, int K, int N, double& ms, PowerStats& pwr) { \
      return EngineEvtGemm<cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>, SW, ST>::run( \
          M, K, N, static_cast<const int8_t*>(dA), static_cast<const int8_t*>(dB), \
          dRS, dCS, dBias, static_cast<cutlass::bfloat16_t*>(dD), stream, nvml, sweep_ms, ms, pwr); \
    })

    // Swizzle sweep on current tile 128x256x64 st3
    RUN_EVT_CFG("T128x256x64_st3_sw1", 128, 256, 64, 64, 64, 64, 1, 3);
    RUN_EVT_CFG("T128x256x64_st3_sw2", 128, 256, 64, 64, 64, 64, 2, 3);
    RUN_EVT_CFG("T128x256x64_st3_sw4", 128, 256, 64, 64, 64, 64, 4, 3);
    RUN_EVT_CFG("T128x256x64_st3_sw8", 128, 256, 64, 64, 64, 64, 8, 3);
    // Stages=4 on 128x256x64
    RUN_EVT_CFG("T128x256x64_st4_sw4", 128, 256, 64, 64, 64, 64, 4, 4);
    RUN_EVT_CFG("T128x256x64_st4_sw8", 128, 256, 64, 64, 64, 64, 8, 4);
    // 256x128x64 (st3 & st4)
    RUN_EVT_CFG("T256x128x64_st3_sw1", 256, 128, 64, 64, 64, 64, 1, 3);
    RUN_EVT_CFG("T256x128x64_st3_sw4", 256, 128, 64, 64, 64, 64, 4, 3);
    RUN_EVT_CFG("T256x128x64_st3_sw8", 256, 128, 64, 64, 64, 64, 8, 3);
    RUN_EVT_CFG("T256x128x64_st4_sw8", 256, 128, 64, 64, 64, 64, 8, 4);
    // 128x128x64 (st3 & st4)
    RUN_EVT_CFG("T128x128x64_st3_sw1", 128, 128, 64, 64, 64, 64, 1, 3);
    RUN_EVT_CFG("T128x128x64_st3_sw4", 128, 128, 64, 64, 64, 64, 4, 3);
    RUN_EVT_CFG("T128x128x64_st3_sw8", 128, 128, 64, 64, 64, 64, 8, 3);
    RUN_EVT_CFG("T128x128x64_st4_sw4", 128, 128, 64, 64, 64, 64, 4, 4);
    RUN_EVT_CFG("T128x128x64_st4_sw8", 128, 128, 64, 64, 64, 64, 8, 4);
    // 128x128x128 (higher K-tile, fewer barriers)
    RUN_EVT_CFG("T128x128x128_st3_sw4", 128, 128, 128, 64, 64, 64, 4, 3);
    RUN_EVT_CFG("T128x128x128_st3_sw8", 128, 128, 128, 64, 64, 64, 8, 3);
#undef RUN_EVT_CFG
  }

  // Write JSON if requested
  if (!json_path.empty()) {
    std::ofstream f(json_path);
    f << "{\n";
    f << "  \"gpu\": \"" << prop.name << "\",\n";
    f << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n";
    f << "  \"sms\": " << prop.multiProcessorCount << ",\n";
    f << "  \"l2_mib\": " << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n";
    f << "  \"power_limit_w\": " << nvml.power_limit_w << ",\n";
    f << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      f << "    {\"group\": \"" << r.group << "\", \"name\": \"" << r.name
        << "\", \"M\": " << r.M << ", \"K\": " << r.K << ", \"N\": " << r.N
        << ", \"ms\": " << r.ms << ", \"metric\": " << r.metric << ", \"unit\": \"" << r.unit
        << "\", \"mean_sm_mhz\": " << r.pwr.mean_sm_mhz << ", \"mean_mem_mhz\": " << r.pwr.mean_mem_mhz
        << ", \"mean_w\": " << r.pwr.mean_w << ", \"max_w\": " << r.pwr.max_w
        << ", \"w_per_tops\": " << r.w_per_tops << ", \"max_temp_c\": " << r.pwr.max_temp << "}"
        << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }

#if defined(ENABLE_FP8_SM89)
  CUBLAS_CHECK(cublasLtDestroy(lt));
#endif
  CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dD));
  CUDA_CHECK(cudaFree(dRS)); CUDA_CHECK(cudaFree(dCS)); CUDA_CHECK(cudaFree(dBias));
  CUDA_CHECK(cudaFree(dScaleOne)); CUDA_CHECK(cudaFree(dWS));
  CUDA_CHECK(cudaStreamDestroy(stream));
  return 0;
}
