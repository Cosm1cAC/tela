#pragma once

#include "core/check.h"
#include "models/h3/dit_sampler.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace h3::model::detail {

struct DitScratchBytes {
  std::size_t attn_scratch = 0;
  std::size_t out_scratch = 0;
  std::size_t mlp_scratch = 0;
  std::size_t attn_ws = 0;
  int swiglu_chunk = mlp_rows;
  int qkv_chunk = 0;
  bool needs_full_y = false;
};

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, const layout::Layout& layout,
                                    const layout::Layout* layout_uncond);

StepKind step_kind_of(Sampler sampler);
int text_rows(const Request& request);
bool is_all(const std::vector<float>& values, float value);

template <class T>
void upload(T* to, const std::vector<T>& from, cudaStream_t stream) {
  if (from.empty()) return;
  CUDA_CHECK(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream);
void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
