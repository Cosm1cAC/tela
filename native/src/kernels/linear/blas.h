// Shared cuBLASLt handle, RAII descriptors, and dense row-major GEMM: y [m, n] = x [m, k] * w^T [k, n] (+ bias) (+ beta * y).
#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::linear {

void check_blas(cublasStatus_t status, const char* what);
cublasLtHandle_t blas_handle();

// Row-major dense GEMM (optionally strided-batched, with optional bias epilogue and beta accumulation).
// Zero ldx/ldy default to k/n; zero min_align skips the alignment preference attribute.
struct DenseGemm {
  const void* w = nullptr;        // [n, k] row-major (shared across batches)
  const void* x = nullptr;        // [m, k] row-major (or strided by ldx, stride_x)
  void* y = nullptr;              // [m, n] row-major (or strided by ldy, stride_y)
  const void* bias = nullptr;     // [n] in cd_type (null = no bias)
  int m = 0, n = 0, k = 0;
  cudaDataType ab_type = CUDA_R_32F;
  cudaDataType cd_type = CUDA_R_32F;
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  std::int64_t ldx = 0, stride_x = 0;
  std::int64_t ldy = 0, stride_y = 0;
  int batches = 1;
  float beta = 0.f;
  std::uint32_t min_align = 0;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
};

void dense_gemm(const DenseGemm& g, cudaStream_t stream);

}  // namespace h3::linear
