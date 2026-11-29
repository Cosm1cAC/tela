// L0: the INT8 linear on random tensors at the four block shapes and M in {1, 64, 4096}, against the FP64 oracle. The bar is
// the floor of any per-row INT8 quantizer (the oracle with nearest rounding in double, rounded once to BF16): ours must
// land within 2 % of it, which is also inside the reference kernel's error on the real tensors (the L1 test). Also: the weight
// codes' round trip, the bias path, the zero row, and a bit-lock hash of our own outputs.
#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using oracle::Random;

struct Shape {
  const char* name;
  int n, k;
  bool is_swiglu;  // the input row is the FC1 output, 2 * k wide
};
constexpr Shape shapes[] = {{"qkv", 21504, 5376, false}, {"out", 5376, 7168, false}, {"fc1", 28672, 5376, false}, {"fc2", 5376, 14336, true}};
constexpr int row_counts[] = {1, 64, 4096};
constexpr double floor_margin = 1.02;
constexpr int checked_rows = 8;  // the oracle is the slow part: this many rows of each case, evenly spaced

// The hash of this build's outputs on lock_case(); a change that is not meant to alter our numerics must keep it.
constexpr std::uint64_t locked_hash = 0xd330409edd5e6473ull;

double gaussian(Random& random) { return (random.uniform() + random.uniform() + random.uniform() + random.uniform() - 2) * std::sqrt(3.0); }

// Activations as the DiT has them: every row has its own size, and a few channels are 15 times larger than the rest.
std::vector<__nv_bfloat16> random_rows(Random& random, int rows, int cols, bool has_zero_row) {
  std::vector<__nv_bfloat16> x(std::size_t(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const double size = has_zero_row && r == 0 ? 0 : 0.1 + 3 * random.uniform();
    for (int c = 0; c < cols; ++c) x[std::size_t(r) * cols + c] = __float2bfloat16_rn(float(size * gaussian(random) * (c % 97 == 5 ? 15 : 1)));
  }
  return x;
}

struct Weights {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
  std::optional<Buffer<std::int8_t>> device_codes;
  std::optional<Buffer<float>> device_scale;
  int rows, cols;

  Weights(Random& random, int rows_, int cols_) : codes(std::size_t(rows_) * cols_), scale(rows_), rows(rows_), cols(cols_) {
    for (std::int8_t& c : codes) c = std::int8_t(std::lround(std::clamp(30 * gaussian(random), -127.0, 127.0)));
    for (float& s : scale) s = float((0.5 + random.uniform()) * 1e-3);
    device_codes.emplace(codes), device_scale.emplace(scale);
  }
  linear::Weight view(const __nv_bfloat16* bias = nullptr) const {
    return {.codes = device_codes->pointer, .scale = device_scale->pointer, .bias = bias, .rows = rows, .cols = cols};
  }
};

std::vector<double> to_double(const __nv_bfloat16* row, int cols) {
  std::vector<double> out(cols);
  for (int c = 0; c < cols; ++c) out[c] = double(__bfloat162float(row[c]));
  return out;
}

struct Errors {
  double ours, floor;
};

// One case: quantize, multiply, and score the checked rows. Returns our error and the floor's, both against the oracle.
Errors score(const Weights& weights, const Shape& shape, int m, Random& random, const std::vector<__nv_bfloat16>& bias_host, const std::string& label) {
  const int cols_in = shape.is_swiglu ? 2 * shape.k : shape.k;
  const linear::Input input = shape.is_swiglu ? linear::Input::swiglu : linear::Input::plain;
  const std::vector<__nv_bfloat16> x = random_rows(random, m, cols_in, m > 1);
  Buffer<__nv_bfloat16> device_x(x);
  Buffer<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, shape.k));
  Buffer<__nv_bfloat16> y(std::size_t(m) * shape.n);
  std::optional<Buffer<__nv_bfloat16>> device_bias;
  if (!bias_host.empty()) device_bias.emplace(bias_host);
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.pointer, m, shape.k, memory.pointer, 0);
  linear::multiply(linear::Format::int8, linear::Path::base, coded, weights.view(device_bias ? device_bias->pointer : nullptr), y.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const int count = std::min(m, checked_rows);
  std::vector<std::vector<double>> rows;
  std::vector<double> got;
  for (int i = 0; i < count; ++i) {
    const int r = int(std::int64_t(i) * m / count);
    std::vector<double> row = to_double(&x[std::size_t(r) * cols_in], cols_in);
    rows.push_back(shape.is_swiglu ? oracle::swiglu(row) : row);
    std::vector<__nv_bfloat16> out(shape.n);
    CUDA_CHECK(cudaMemcpy(out.data(), y.pointer + std::size_t(r) * shape.n, shape.n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (const __nv_bfloat16& v : out) got.push_back(double(__bfloat162float(v)));
    if (m > 1 && r == 0 && bias_host.empty()) require(std::all_of(out.begin(), out.end(), [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }), label + ": the all-zero row did not give zeros");
  }
  std::vector<double> bias;
  for (const __nv_bfloat16& b : bias_host) bias.push_back(double(__bfloat162float(b)));
  const oracle::Products reference = oracle::products(rows, weights.codes.data(), weights.scale.data(), shape.n, shape.k, bias);
  const Errors errors{oracle::rel_l2(got, reference.exact), oracle::rel_l2(reference.floor, reference.exact)};
  std::printf("  %-8s m=%-5d  ours %.4e  floor %.4e  ratio %.4f  (ours vs floor %.2e)\n", label.c_str(), m, errors.ours, errors.floor, errors.ours / errors.floor,
              oracle::rel_l2(got, reference.floor));
  return errors;
}

// The bias is added before the one rounding to BF16 (only condition_proj has one, in BF16 rows; the path is shared).
void test_bias(Random& random) {
  const Shape narrow{"bias", 1024, 5376, false};
  const Weights weights(random, narrow.n, narrow.k);
  std::vector<__nv_bfloat16> bias(narrow.n);
  for (__nv_bfloat16& b : bias) b = __float2bfloat16_rn(float(5 * gaussian(random)));
  const Errors errors = score(weights, narrow, 100, random, bias, "bias");
  require(errors.ours <= floor_margin * errors.floor, "bias: error above the INT8 floor");
}

void test_linear(Random& random) {
  for (const Shape& shape : shapes) {
    const Weights weights(random, shape.n, shape.k);
    for (int m : row_counts) {
      const Errors errors = score(weights, shape, m, random, {}, shape.name);
      require(errors.ours <= floor_margin * errors.floor, std::string(shape.name) + " m=" + std::to_string(m) + ": error above the INT8 floor");
    }
  }
}

// ---- weight codes: quantize_weight and dequantize_weight

struct Round {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
};

Round code_weights(const Buffer<float>& w, std::optional<std::uint64_t> seed, int rows, int cols, Buffer<std::int8_t>& codes, Buffer<float>& scale) {
  const linear::Weight out{.codes = codes.pointer, .scale = scale.pointer, .rows = rows, .cols = cols};
  linear::quantize_weight(linear::Format::int8, w.pointer, seed, out, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return {codes.download(), scale.download()};
}

void test_weight_round_trip(Random& random) {
  for (int cols : {5376, 14336}) {
    const int rows = cols == 5376 ? 96 : 24;
    std::vector<float> w(std::size_t(rows) * cols);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = float(0.02 * gaussian(random) * (i % cols % 61 == 3 ? 8 : 1));
    const Buffer<float> device_w(w);
    Buffer<std::int8_t> codes(w.size());
    Buffer<float> scale(rows);
    const std::string tag = "cols=" + std::to_string(cols) + " ";

    const Round nearest = code_weights(device_w, std::nullopt, rows, cols, codes, scale);
    const Round seeded = code_weights(device_w, 77, rows, cols, codes, scale);
    require(code_weights(device_w, 77, rows, cols, codes, scale).codes == seeded.codes, tag + "the same seed gave different codes");
    require(code_weights(device_w, 78, rows, cols, codes, scale).codes != seeded.codes, tag + "another seed gave the same codes");

    for (const Round* round : {&nearest, &seeded}) {
      const bool is_seeded = round == &seeded;
      double largest = 0, sum = 0;
      for (int r = 0; r < rows; ++r) {
        const std::vector<double> rotated = oracle::rotate(std::vector<double>(w.begin() + std::size_t(r) * cols, w.begin() + std::size_t(r + 1) * cols));
        double peak = 0;
        for (double v : rotated) peak = std::max(peak, std::fabs(v));
        const double step = peak / 127;
        require(std::fabs(round->scale[r] - step) <= 1e-6 * step, tag + "row scale is not largest rotated magnitude / 127");
        for (int c = 0; c < cols; ++c) {
          const double off = double(round->codes[std::size_t(r) * cols + c]) - rotated[c] / step;
          largest = std::max(largest, std::fabs(off)), sum += off;
        }
      }
      const double count = double(rows) * cols;
      std::printf("  weights %s%s  largest code error %.4f step, mean %.2e step\n", tag.c_str(), is_seeded ? "seeded " : "nearest", largest, sum / count);
      require(largest <= (is_seeded ? 1.0 : 0.5) + 2e-3, tag + "a code is farther than the rounding allows from the rotated weight");
      if (is_seeded) require(std::fabs(sum / count) <= 5 * 0.5 / std::sqrt(count), tag + "stochastic rounding is biased");
    }
    std::size_t differing = 0;
    for (std::size_t i = 0; i < w.size(); ++i) differing += nearest.codes[i] != seeded.codes[i];
    require(differing > w.size() / 10, tag + "seeded codes barely differ from nearest: no noise was added");

    // Dequantize: the oracle un-rotates code x scale, and the round trip stays within one INT8 step (rms per row).
    for (const Round* round : {&nearest, &seeded}) {
      CUDA_CHECK(cudaMemcpy(codes.pointer, round->codes.data(), round->codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(scale.pointer, round->scale.data(), round->scale.size() * sizeof(float), cudaMemcpyHostToDevice));
      Buffer<float> back(w.size());
      linear::dequantize_weight(linear::Format::int8, {.codes = codes.pointer, .scale = scale.pointer, .rows = rows, .cols = cols}, back.pointer, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const std::vector<float> got = back.download();
      for (int r = 0; r < rows; ++r) {
        std::vector<double> coded(cols);
        for (int c = 0; c < cols; ++c) coded[c] = double(round->codes[std::size_t(r) * cols + c]) * double(round->scale[r]);
        const std::vector<double> want = oracle::rotate(coded);
        double widest = 0, error = 0;
        for (double v : want) widest = std::max(widest, std::fabs(v));
        for (int c = 0; c < cols; ++c) {
          const double g = got[std::size_t(r) * cols + c];
          require(std::fabs(g - want[c]) <= 1e-5 * widest, tag + "dequantize differs from the oracle's un-rotation");
          error += (g - w[std::size_t(r) * cols + c]) * (g - w[std::size_t(r) * cols + c]);
        }
        require(std::sqrt(error / cols) <= round->scale[r], tag + "the round trip moved a row by more than one INT8 step (rms)");
      }
    }
  }
}

// ---- bit-lock

struct Hash {
  std::uint64_t value = 0xcbf29ce484222325ull;
  void add(const void* data, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) value = (value ^ static_cast<const std::uint8_t*>(data)[i]) * 0x100000001b3ull;
  }
  template <class T>
  void add(const std::vector<T>& v) { add(v.data(), v.size() * sizeof(T)); }
};

// Weights from FP32 (nearest, and seeded), their dequantization, then a plain and a SwiGLU linear through the real entry points.
std::uint64_t lock_case() {
  Random random(20261127);
  Hash hash;
  auto weights = [&](int rows, int cols, std::optional<std::uint64_t> seed) {
    std::vector<float> w(std::size_t(rows) * cols);
    for (float& v : w) v = float(0.02 * gaussian(random));
    const Buffer<float> device_w(w);
    auto codes = std::make_unique<Buffer<std::int8_t>>(w.size());
    auto scale = std::make_unique<Buffer<float>>(rows);
    const linear::Weight out{.codes = codes->pointer, .scale = scale->pointer, .rows = rows, .cols = cols};
    linear::quantize_weight(linear::Format::int8, device_w.pointer, seed, out, 0);
    Buffer<float> back(w.size());
    linear::dequantize_weight(linear::Format::int8, out, back.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    hash.add(codes->download()), hash.add(scale->download()), hash.add(back.download());
    return std::pair{std::move(codes), std::move(scale)};
  };
  auto run = [&](linear::Input input, int m, int n, int k, std::optional<std::uint64_t> seed) {
    auto [codes, scale] = weights(n, k, seed);
    const std::vector<__nv_bfloat16> x = random_rows(random, m, input == linear::Input::swiglu ? 2 * k : k, true);
    const Buffer<__nv_bfloat16> device_x(x);
    Buffer<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, k));
    Buffer<__nv_bfloat16> y(std::size_t(m) * n);
    const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.pointer, m, k, memory.pointer, 0);
    linear::multiply(linear::Format::int8, linear::Path::base, coded, {.codes = codes->pointer, .scale = scale->pointer, .rows = n, .cols = k}, y.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::int8_t> host_codes(std::size_t(m) * k);
    std::vector<float> host_scale(m);
    CUDA_CHECK(cudaMemcpy(host_codes.data(), coded.codes, host_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_scale.data(), coded.scale, m * sizeof(float), cudaMemcpyDeviceToHost));
    hash.add(host_codes), hash.add(host_scale), hash.add(y.download());
  };
  run(linear::Input::plain, 100, 1000, 5376, std::nullopt);
  run(linear::Input::swiglu, 70, 512, 14336, 12345);
  return hash.value;
}

// ---- speed (printed, never asserted): the real block shapes at the production row count, and at the MLP's chunk

template <class T>
void fill_random(Buffer<T>& buffer, Random& random) {
  const std::size_t pool = std::min<std::size_t>(buffer.count, std::size_t(1) << 22);
  std::vector<T> host(pool);
  for (T& v : host) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) v = __float2bfloat16_rn(float(gaussian(random)));
    else v = T(std::lround(std::clamp(30 * gaussian(random), -127.0, 127.0)));
  }
  for (std::size_t at = 0; at < buffer.count; at += pool)
    CUDA_CHECK(cudaMemcpy(buffer.pointer + at, host.data(), std::min(pool, buffer.count - at) * sizeof(T), cudaMemcpyHostToDevice));
}

// [Agent] The 3090 is power-bound: a few calls run at boost clock and look faster than the minutes of GEMMs of a render do. So
// the call runs back to back for `seconds`, in samples of about 5 ms each, and the median of the second half is kept, once the
// clocks have settled. Returns milliseconds per call.
template <class Call>
double sustained_ms(Call&& call, double seconds) {
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  auto time_calls = [&](int count) {
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < count; ++i) call();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  };
  time_calls(1);
  const int count = std::max(1, int(5.0 / time_calls(1)));
  std::vector<double> samples;
  for (double total = 0; total < seconds * 1e3;) {
    samples.push_back(time_calls(count) / count);
    total += samples.back() * count;
  }
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  std::sort(samples.begin() + samples.size() / 2, samples.end());
  return samples[samples.size() / 2 + (samples.size() - samples.size() / 2) / 2];
}

void print_speed(Random& random) {
  for (int m : {30310, 4096}) {
    for (const Shape& shape : shapes) {
      const int cols_in = shape.is_swiglu ? 2 * shape.k : shape.k;
      const linear::Input input = shape.is_swiglu ? linear::Input::swiglu : linear::Input::plain;
      Buffer<__nv_bfloat16> x(std::size_t(m) * cols_in), y(std::size_t(m) * shape.n);
      Buffer<std::int8_t> w(std::size_t(shape.n) * shape.k);
      Buffer<float> scale(shape.n);
      Buffer<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, shape.k));
      fill_random(x, random), fill_random(w, random);
      CUDA_CHECK(cudaMemset(scale.pointer, 0, shape.n * sizeof(float)));
      const linear::Weight weight{.codes = w.pointer, .scale = scale.pointer, .rows = shape.n, .cols = shape.k};
      linear::Coded coded;
      const double quantize_ms = sustained_ms([&] { coded = linear::quantize(linear::Format::int8, linear::Path::base, input, x.pointer, m, shape.k, memory.pointer, 0); }, 0.5);
      const double multiply_ms = sustained_ms([&] { linear::multiply(linear::Format::int8, linear::Path::base, coded, weight, y.pointer, 0); }, 2.5);
      std::printf("  speed %-4s m=%-6d quantize %7.0f us   multiply %8.0f us  %6.1f TOPS\n", shape.name, m, quantize_ms * 1e3, multiply_ms * 1e3,
                  2.0 * m * shape.n * shape.k / (multiply_ms * 1e-3) / 1e12);
    }
  }
}

}  // namespace

int main() {
  return check::run("kernels_linear_int8", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    Random random(20261127);
    test_weight_round_trip(random);
    test_bias(random);
    const std::uint64_t hash = lock_case();
    std::printf("  bit-lock %016llx\n", static_cast<unsigned long long>(hash));
    require(hash == locked_hash, "bit-lock: this build's outputs differ from the locked ones");
    test_linear(random);
    print_speed(random);
  });
}
