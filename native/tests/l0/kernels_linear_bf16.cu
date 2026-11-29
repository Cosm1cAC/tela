// BF16 linear against an FP64 oracle at the refiner's and condition_proj's shapes: the GEMM's error must not exceed the
// floor of any BF16 result, the SwiGLU activation and the weight conversions must match simple references, and a hash of
// two outputs locks the bits of this build.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "linear_oracle.cuh"

namespace {

using check::require;
using h3::linear::Coded;
using h3::linear::Input;
using h3::linear::Weight;
using oracle::Device;

struct Shape {
  const char* name;
  int n, k;
  bool has_bias;
};
constexpr Shape shapes[] = {{"condition_proj", 5376, 5120, true}, {"qkv", 21504, 5376, false}, {"out", 5376, 7168, false},
                            {"fc1", 28672, 5376, false},          {"fc2", 5376, 14336, false}};
constexpr int crush_rows = 2462;  // the text rows of the 0.5 MP crush render

// The bits of the two outputs hashed below on this card's compute capability. A change here is a change of the build's numbers.
constexpr std::uint64_t bit_lock_86 = 0x83495f275071718bull;

__global__ void fill_kernel(__nv_bfloat16* out, std::size_t count, std::uint32_t seed, float scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  std::uint32_t h = std::uint32_t(i) * 2654435761u ^ seed;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  out[i] = __float2bfloat16_rn((float(h) / 2147483648.f - 1.f) * scale);
}

void fill(__nv_bfloat16* out, std::size_t count, std::uint32_t seed, float scale) {
  fill_kernel<<<unsigned((count + 255) / 256), 256>>>(out, count, seed, scale);
  CUDA_CHECK(cudaGetLastError());
}

std::uint64_t hash_bytes(const __nv_bfloat16* device, std::size_t count) {
  std::vector<__nv_bfloat16> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  std::uint64_t hash = 1469598103934665603ull;
  for (const auto& value : host) {
    std::uint16_t bits;
    std::memcpy(&bits, &value, 2);
    hash = (hash ^ (bits & 0xff)) * 1099511628211ull;
    hash = (hash ^ (bits >> 8)) * 1099511628211ull;
  }
  return hash;
}

// Inputs scaled so every output has unit variance, then one multiply and the oracle's verdict.
struct Case {
  Device<__nv_bfloat16> x, w, bias, y;
  Weight weight;
  int rows;
  Case(const Shape& shape, int rows_, std::uint32_t seed)
      : x(std::size_t(rows_) * shape.k), w(std::size_t(shape.n) * shape.k), bias(shape.n), y(std::size_t(rows_) * shape.n), rows(rows_) {
    fill(x.pointer, std::size_t(rows) * shape.k, seed, 1.7320508f);
    fill(w.pointer, std::size_t(shape.n) * shape.k, seed + 1, 1.7320508f / std::sqrt(float(shape.k)));
    fill(bias.pointer, shape.n, seed + 2, 1.7320508f);
    weight = {w.pointer, nullptr, shape.has_bias ? bias.pointer : nullptr, shape.n, shape.k};
  }
  void multiply() const {
    const Coded coded = h3::linear::bf16::quantize(Input::plain, x.pointer, rows, weight.cols, nullptr, nullptr);
    h3::linear::bf16::multiply(coded, weight, y.pointer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

void check_gemm(const Shape& shape, int rows) {
  const Case c(shape, rows, 7);
  c.multiply();
  const oracle::Errors e = oracle::compare(c.x.pointer, c.w.pointer, c.weight.bias, c.y.pointer, nullptr, rows, shape.n, shape.k);
  std::printf("  %-14s rows=%-5d rel L2 vs FP64: ours %.4e, correctly rounded %.4e (+ spread %.1e)\n", shape.name, rows, e.a.rel, e.b.rel, e.b.spread);
  require(e.a.rel <= e.b.rel + e.b.spread, std::string(shape.name) + " rows=" + std::to_string(rows) + ": error above the floor of a BF16 result");
}

void check_swiglu() {
  const int rows = 37, cols = 14336;
  const std::size_t n = std::size_t(rows) * cols;
  Device<__nv_bfloat16> x(2 * n), memory(n);
  fill(x.pointer, 2 * n, 11, 6.f);
  require(h3::linear::bf16::coded_bytes(Input::plain, rows, cols) == 0, "a plain view needs no memory");
  require(h3::linear::bf16::coded_bytes(Input::swiglu, rows, cols) == n * 2, "swiglu coded bytes");
  require(h3::linear::bf16::quantize(Input::plain, x.pointer, rows, cols, nullptr, nullptr).codes == x.pointer, "plain must be a view of x");

  const Coded coded = h3::linear::bf16::quantize(Input::swiglu, x.pointer, rows, cols, memory.pointer, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> in(2 * n), out(n);
  CUDA_CHECK(cudaMemcpy(in.data(), x.pointer, 2 * n * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out.data(), coded.codes, n * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const double gate = __bfloat162float(in[std::size_t(r) * 2 * cols + c]), up = __bfloat162float(in[std::size_t(r) * 2 * cols + cols + c]);
      const double want = gate / (1.0 + std::exp(-gate)) * up, got = __bfloat162float(out[std::size_t(r) * cols + c]);
      worst = std::max(worst, std::abs(got - want) / std::max(std::abs(want), 1e-30));
    }
  std::printf("  swiglu         worst relative error vs FP64 %.3e (half a BF16 step is %.3e)\n", worst, std::ldexp(1.0, -8));
  require(worst <= std::ldexp(1.0, -8) * 1.001, "swiglu is more than half a BF16 step from the oracle");
}

// Round to nearest even on the bits: add half a step, plus one more when the kept bit is odd.
std::uint16_t round_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return std::uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

void check_weight_conversion() {
  const int rows = 64, cols = 5120;
  const std::size_t n = std::size_t(rows) * cols;
  std::vector<float> values(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t h = std::uint32_t(i) * 2654435761u;
    h ^= h >> 15;
    std::uint32_t bits = h;
    // [Agent] Every 4th value sits exactly halfway between two BF16 numbers (low 16 bits 0x8000), the case where rounding
    // to nearest even and any other rule disagree.
    if (i % 4 == 0) bits = (bits & 0xffff0000u) | 0x8000u;
    bits = (bits & 0x807fffffu) | 0x3f000000u;  // keep sign and mantissa, exponent 2^-1: no inf or nan
    std::memcpy(&values[i], &bits, 4);
  }
  Device<float> w(n), back(n);
  Device<__nv_bfloat16> codes(n);
  CUDA_CHECK(cudaMemcpy(w.pointer, values.data(), n * 4, cudaMemcpyHostToDevice));
  const Weight weight{codes.pointer, nullptr, nullptr, rows, cols};
  std::vector<std::uint16_t> first(n);
  h3::linear::bf16::quantize_weight(w.pointer, weight, nullptr);
  CUDA_CHECK(cudaMemcpy(first.data(), codes.pointer, n * 2, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < n; ++i) require(first[i] == round_bits(values[i]), "weight " + std::to_string(i) + " is not rounded to nearest even");

  h3::linear::bf16::dequantize_weight(weight, back.pointer, nullptr);
  std::vector<float> widened(n);
  CUDA_CHECK(cudaMemcpy(widened.data(), back.pointer, n * 4, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t bits = std::uint32_t(first[i]) << 16;
    float want;
    std::memcpy(&want, &bits, 4);
    require(widened[i] == want, "dequantize at " + std::to_string(i));
  }
  std::printf("  weights        %zu values: nearest-even bits, widening exact\n", n);
}

void check_errors() {
  const Case c(shapes[0], 8, 3);
  const Coded coded{c.x.pointer, nullptr, 8, shapes[0].k - 8};
  require(check::error_of([&] { h3::linear::bf16::multiply(coded, c.weight, c.y.pointer, nullptr); }).find("columns") != std::string::npos,
          "a column mismatch must throw");
  const Coded good{c.x.pointer, nullptr, 8, shapes[0].k};
  require(check::error_of([&] { h3::linear::bf16::multiply(good, c.weight, c.y.pointer + 1, nullptr); }).find("aligned") != std::string::npos,
          "a misaligned y must throw");
}

// One FNV-1a hash over the bytes of the cases' outputs.
std::uint64_t hash_outputs(std::initializer_list<const Case*> cases) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const Case* c : cases) {
    c->multiply();
    hash = (hash ^ hash_bytes(c->y.pointer, std::size_t(c->rows) * c->weight.rows)) * 1099511628211ull;
  }
  return hash;
}

// The same inputs through the same code twice must give the same bits, and on a locked card the bits of the locked build.
// Two row counts of fc2 are in it because cuBLASLt picks another kernel, and so another summation order, for each.
void check_bit_lock() {
  const Case condition(shapes[0], 300, 21), fc2(shapes[4], 300, 22), fc2_small(shapes[4], 37, 23);
  const std::uint64_t hash = hash_outputs({&condition, &fc2, &fc2_small});
  require(hash == hash_outputs({&condition, &fc2, &fc2_small}), "the same inputs gave different bits on a second run");

  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
  std::printf("  bit lock       cc %d.%d hash %016llx\n", major, minor, static_cast<unsigned long long>(hash));
  if (major * 10 + minor == 86) require(hash == bit_lock_86, "the bits changed against the locked build (a change of numbers, not a bug fix, rewrites the lock)");
}

}  // namespace

int main() {
  return check::run("kernels_linear_bf16", [] {
    for (const Shape& shape : shapes)
      for (int rows : {crush_rows, 37, 1}) check_gemm(shape, rows);
    check_swiglu();
    check_weight_conversion();
    check_errors();
    check_bit_lock();
  });
}
