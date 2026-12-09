#pragma once

#include "kernels/attn/gqa_prefill.h"
#include "kernels/attn/phases.h"
#include "kernels/conv/conv.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::sm70 {

namespace linear_int8 {
void multiply(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const h3::linear::Coded& x, const h3::linear::Weight& w, const h3::linear::Gate& gate,
                   cudaStream_t stream);
void multiply_swiglu(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
h3::linear::Coded multiply_swiglu_quantize(const h3::linear::Coded& x, const h3::linear::Weight& w, void* fc2_codes_mem,
                                           void* scratch_f32, cudaStream_t stream, __nv_bfloat16* act_out = nullptr);
}  // namespace linear_int8

namespace linear_w4a8 {
void multiply(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const h3::linear::Coded& x, const h3::linear::Weight& w, const h3::linear::Gate& gate,
                   cudaStream_t stream);
void multiply_swiglu(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
h3::linear::Coded multiply_swiglu_quantize(const h3::linear::Coded& x, const h3::linear::Weight& fc1,
                                           const h3::linear::Weight& fc2, void* fc2_codes_mem, void* scratch_f32,
                                           cudaStream_t stream, const h3::linear::SwiGLUBranch* branches = nullptr,
                                           int branch_count = 0, __nv_bfloat16* act_out = nullptr);
}  // namespace linear_w4a8

namespace linear_int4 {
void multiply(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const h3::linear::Coded& x, const h3::linear::Weight& w, const h3::linear::Gate& gate,
                   cudaStream_t stream);
void multiply_swiglu(const h3::linear::Coded& x, const h3::linear::Weight& w, __nv_bfloat16* y, cudaStream_t stream);
h3::linear::Coded multiply_swiglu_quantize(const h3::linear::Coded& x, const h3::linear::Weight& fc1,
                                           const h3::linear::Weight& fc2, void* fc2_codes_mem, void* scratch_f32,
                                           cudaStream_t stream, const h3::linear::SwiGLUBranch* branches = nullptr,
                                           int branch_count = 0, __nv_bfloat16* act_out = nullptr);
}  // namespace linear_int4

namespace conv3d {
void convolve(h3::conv::Path path, h3::conv::Format format, const h3::conv::Input& x, const h3::conv::Weight& w,
              int stride_t, int stride_hw, const __half* residual, __half* y, cudaStream_t stream,
              float* out_moments = nullptr, int out_groups = 0);
}  // namespace conv3d

namespace bf16_gemm {
bool try_run(const h3::linear::DenseGemm& g, cudaStream_t stream);
}  // namespace bf16_gemm

namespace attn {
void run_dense(h3::attn::Path path, const h3::attn::Source& src, const std::int32_t* order, int rows, int heads,
               const h3::attn::DenseOperands& ops, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0,
               int kv_rows = 0);
void attend_flash(const h3::flash::Args& a, cudaStream_t stream);
void gqa_prefill(const h3::kernels::GqaPrefill& a, cudaStream_t stream);
}  // namespace attn

}  // namespace h3::sm70
