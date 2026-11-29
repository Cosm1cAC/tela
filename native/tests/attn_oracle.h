// FP64 reference for H3's attention: the oracle every attention kernel's L0 test is judged against.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace h3::oracle {

inline constexpr int head_dim = 128;

template <class T>
double to_double(T x) {
  if constexpr (std::is_arithmetic_v<T>) {
    return static_cast<double>(x);
  } else {
    return static_cast<double>(static_cast<float>(x));  // __nv_bfloat16 and __half convert to float exactly
  }
}

template <class T>
std::vector<double> widen(const T* x, std::size_t count) {
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = to_double(x[i]);
  return out;
}

// o = softmax(scale * q kᵀ) v for one head: q, k, v are [rows, 128] row-major, any element type that converts to double.
// Returns [n, 128], n = query_rows.size() (those rows of q, in that order), or rows when query_rows is empty.
// Everything is double and the softmax is the textbook one (row max out, one division at the end), so no kernel's
// rounding order is copied: the error of a kernel against this is the kernel's own.
template <class T>
std::vector<double> exact(const T* q, const T* k, const T* v, int rows, double scale, std::span<const int> query_rows = {}) {
  const auto keys = widen(k, std::size_t(rows) * head_dim);
  const auto values = widen(v, std::size_t(rows) * head_dim);
  const std::size_t count = query_rows.empty() ? std::size_t(rows) : query_rows.size();
  std::vector<double> out(count * head_dim);
  std::vector<double> score(rows), query(head_dim);
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t row = query_rows.empty() ? i : std::size_t(query_rows[i]);
    for (int d = 0; d < head_dim; ++d) query[d] = to_double(q[row * head_dim + d]);
    double peak = -INFINITY;
    for (int j = 0; j < rows; ++j) {
      double dot = 0;
      for (int d = 0; d < head_dim; ++d) dot += query[d] * keys[std::size_t(j) * head_dim + d];
      score[j] = scale * dot;
      peak = std::max(peak, score[j]);
    }
    double sum = 0;
    double* o = &out[i * head_dim];
    for (int j = 0; j < rows; ++j) {
      const double weight = std::exp(score[j] - peak);
      sum += weight;
      for (int d = 0; d < head_dim; ++d) o[d] += weight * values[std::size_t(j) * head_dim + d];
    }
    for (int d = 0; d < head_dim; ++d) o[d] /= sum;
  }
  return out;
}

}  // namespace h3::oracle
