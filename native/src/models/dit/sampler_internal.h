// Internal helpers shared between sampler.cpp and windowed.cpp.
#pragma once

#include "core/check.h"
#include "models/dit/sampler.h"

#include <cuda_runtime.h>

#include <vector>

namespace h3::model::detail {

StepKind step_kind_of(Sampler sampler);
int text_rows(const Request& request);
bool is_all(const std::vector<float>& values, float value);

template <class T>
void upload(T* to, const std::vector<T>& from, cudaStream_t stream) {
  if (from.empty()) return;
  CUDA_CHECK(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

// Uploads per-render RoPE, AdaLN curve/range tables, identity refiner tables, and calls plan::begin().
void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}  // namespace h3::model::detail
