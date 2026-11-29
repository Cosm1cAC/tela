// L0: linear::quantize_norm and linear::multiply_gate against the kernels they fuse, on seeded random tensors.
// Both must be 100% byte-equal to the unfused sequence (gate + modulate + quantize, and multiply + gate), including
// mid-tensor chunks, uneven modulation ranges, outlier channels, zero rows, and BF16 refusal.
#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using oracle::Random;
using bf16 = __nv_bfloat16;

constexpr float eps = 1e-5f;

std::vector<bf16> rows_of(Random& random, int rows, int cols, double base, bool has_zero_row) {
  std::vector<bf16> x(std::size_t(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const double size = has_zero_row && r == rows / 2 ? 0 : base * (0.1 + 3 * random.uniform());
    for (int c = 0; c < cols; ++c) x[std::size_t(r) * cols + c] = __float2bfloat16_rn(float(size * random.gaussian() * (c % 97 == 5 ? 15 : 1)));
  }
  return x;
}

std::vector<float> floats(Random& random, std::size_t n, double scale) {
  std::vector<float> v(n);
  for (float& f : v) f = float(scale * (2 * random.uniform() - 1));
  return v;
}

// [Agent] Ranges as a step has them: uneven segments, each on its own modulation row, covering every row of the tensor.
std::vector<norm::Range> ranges_of(Random& random, int rows, int tables) {
  std::vector<norm::Range> out;
  for (int begin = 0; begin < rows;) {
    const int end = std::min(rows, begin + 1 + int(random.uniform() * rows / 3));
    out.push_back({begin, end, int(random.uniform() * tables)});
    begin = end;
  }
  return out;
}

struct Case {
  int rows, cols, begin, count;  // the call codes rows [begin, begin + count) of a tensor of `rows` rows
  bool has_residual;
};

void check_case(const Case& c, Random& random) {
  const int tables = 12, stride = 6 * c.cols;
  const std::vector<bf16> h_host = rows_of(random, c.rows, c.cols, 1.0, true), y_host = rows_of(random, c.rows, c.cols, 0.5, false);
  const std::vector<bf16> weight_host = rows_of(random, 1, c.cols, 0.3, false);
  const std::vector<float> table_host = floats(random, std::size_t(tables) * stride, 0.2);
  const std::vector<norm::Range> range_host = ranges_of(random, c.rows, tables);
  const Buffer<bf16> y(y_host), weight(weight_host);
  const Buffer<float> table(table_host);
  const Buffer<norm::Range> ranges(range_host);
  Buffer<bf16> h_fused(h_host), h_unfused(h_host), normed(std::size_t(c.rows) * c.cols);
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.count, c.cols);
  Buffer<std::uint8_t> fused(bytes), unfused(bytes);
  const int count = int(range_host.size());
  const float *shift = table.pointer + 3 * c.cols, *scale = table.pointer + 4 * c.cols, *gate = table.pointer + 2 * c.cols;

  if (c.has_residual) norm::gate(h_unfused.pointer, y.pointer, gate, stride, ranges.pointer, count, c.cols, 0);
  norm::modulate(h_unfused.pointer, weight.pointer, eps, shift, scale, stride, ranges.pointer, count, c.cols, normed.pointer, 0);
  linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, normed.pointer + std::size_t(c.begin) * c.cols, c.count,
                   c.cols, unfused.pointer, 0);

  linear::Norm norm{.weight = weight.pointer, .eps = eps, .shift = shift, .scale = scale, .stride = stride, .ranges = ranges.pointer, .count = count};
  if (c.has_residual) norm.residual = linear::Residual{.y = y.pointer, .gate = gate};
  const linear::Coded coded = linear::quantize_norm(linear::Format::int8, linear::Path::base, norm, h_fused.pointer, c.begin, c.count, c.cols, fused.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(coded.codes == fused.pointer && coded.rows == c.count && coded.cols == c.cols, "quantize_norm returned a view of other memory");

  const std::string name = "rows " + std::to_string(c.rows) + " cols " + std::to_string(c.cols) + " [" + std::to_string(c.begin) + ", +" +
                           std::to_string(c.count) + ")" + (c.has_residual ? " with residual" : "");
  const std::vector<std::uint8_t> a = fused.download(), b = unfused.download();
  std::size_t differing = 0;
  for (std::size_t i = 0; i < a.size(); ++i) differing += a[i] != b[i];
  // Only the rows the call covers were updated by the fused residual; the unfused gate updated every row.
  const std::vector<bf16> hf = h_fused.download(), hu = h_unfused.download();
  const std::size_t first = std::size_t(c.begin) * c.cols, last = first + std::size_t(c.count) * c.cols;
  const bool is_h_equal = !c.has_residual ? std::memcmp(hf.data(), h_host.data(), hf.size() * 2) == 0
                                          : std::memcmp(hf.data() + first, hu.data() + first, (last - first) * 2) == 0;
  std::printf("  %-48s codes+scales differing bytes %zu of %zu, h %s\n", name.c_str(), differing, a.size(), is_h_equal ? "equal" : "DIFFERS");
  require(differing == 0, name + ": codes or scales differ from gate + modulate + quantize");
  require(is_h_equal, name + ": the updated rows differ from norm::gate's");
}

struct GateCase {
  int total_rows, n, k, begin, count;
};

void check_gate_case(const GateCase& c, Random& random) {
  const int tables = 12, stride = 6 * c.n;
  const std::vector<bf16> h_host = rows_of(random, c.total_rows, c.n, 1.0, true);
  const std::vector<bf16> x_host = rows_of(random, c.count, c.k, 0.5, false);
  const std::vector<float> w_host = floats(random, std::size_t(c.n) * c.k, 0.05);
  const std::vector<float> table_host = floats(random, std::size_t(tables) * stride, 0.2);
  const std::vector<norm::Range> range_host = ranges_of(random, c.total_rows, tables);

  const Buffer<bf16> x_dev(x_host);
  const Buffer<float> w_fp32(w_host), table(table_host);
  const Buffer<norm::Range> ranges(range_host);
  Buffer<std::uint8_t> w_buf(linear::weight_bytes(linear::Format::int8, c.n, c.k));
  const std::size_t w_codes_bytes = (std::size_t(c.n) * c.k + 255) / 256 * 256;
  linear::Weight w{.codes = w_buf.pointer, .scale = reinterpret_cast<float*>(w_buf.pointer + w_codes_bytes), .bias = nullptr, .rows = c.n, .cols = c.k};
  linear::quantize_weight(linear::Format::int8, w_fp32.pointer, std::nullopt, w, 0);

  Buffer<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.count, c.k));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_dev.pointer, c.count, c.k, x_codes.pointer, 0);

  Buffer<bf16> h_fused(h_host), h_unfused(h_host), y_full(std::size_t(c.total_rows) * c.n);
  const float* gate_table = table.pointer + 5 * c.n;
  const int count = int(range_host.size());

  linear::multiply(linear::Format::int8, linear::Path::base, coded, w, y_full.pointer + std::size_t(c.begin) * c.n, 0);
  norm::gate(h_unfused.pointer, y_full.pointer, gate_table, stride, ranges.pointer, count, c.n, 0);

  const linear::Gate gate{.h = h_fused.pointer, .table = gate_table, .stride = stride, .ranges = ranges.pointer, .count = count, .begin = c.begin};
  linear::multiply_gate(linear::Format::int8, linear::Path::base, coded, w, gate, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<bf16> hf = h_fused.download(), hu = h_unfused.download();
  const std::size_t first = std::size_t(c.begin) * c.n, last = first + std::size_t(c.count) * c.n;
  std::size_t diff_covered = 0, diff_outside = 0;
  for (std::size_t i = 0; i < hf.size(); ++i) {
    const std::uint16_t a = *reinterpret_cast<const std::uint16_t*>(&hf[i]);
    const std::uint16_t b = *reinterpret_cast<const std::uint16_t*>((i >= first && i < last) ? &hu[i] : &h_host[i]);
    if (a != b) (i >= first && i < last ? diff_covered : diff_outside)++;
  }
  const std::string name = "multiply_gate n=" + std::to_string(c.n) + " k=" + std::to_string(c.k) + " [" + std::to_string(c.begin) + ", +" + std::to_string(c.count) + ")/" + std::to_string(c.total_rows);
  std::printf("  %-48s covered diff %zu, outside diff %zu\n", name.c_str(), diff_covered, diff_outside);
  require(diff_covered == 0, name + ": covered rows differ from multiply + norm::gate");
  require(diff_outside == 0, name + ": rows outside [begin, begin + count) were modified");
}

struct SwiGLUCase {
  int m, h, k;
  bool with_bias;
};

void check_swiglu_case(const SwiGLUCase& c, Random& random) {
  const std::vector<bf16> x_host = rows_of(random, c.m, c.k, 0.5, true);
  const std::vector<float> w_host = floats(random, std::size_t(2 * c.h) * c.k, 0.05);
  const std::vector<bf16> bias_host = c.with_bias ? rows_of(random, 1, 2 * c.h, 0.2, false) : std::vector<bf16>{};

  const Buffer<bf16> x_dev(x_host);
  const Buffer<float> w_fp32(w_host);
  Buffer<std::uint8_t> w_buf(linear::weight_bytes(linear::Format::int8, 2 * c.h, c.k));
  const std::size_t w_codes_bytes = (std::size_t(2 * c.h) * c.k + 255) / 256 * 256;
  std::optional<Buffer<bf16>> bias_dev;
  if (c.with_bias) bias_dev.emplace(bias_host);
  linear::Weight w{.codes = w_buf.pointer, .scale = reinterpret_cast<float*>(w_buf.pointer + w_codes_bytes),
                   .bias = bias_dev ? bias_dev->pointer : nullptr, .rows = 2 * c.h, .cols = c.k};
  linear::quantize_weight(linear::Format::int8, w_fp32.pointer, std::nullopt, w, 0);

  Buffer<std::uint8_t> x_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, c.m, c.k));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                               x_dev.pointer, c.m, c.k, x_codes.pointer, 0);
  Buffer<bf16> y_fused(std::size_t(c.m) * c.h);
  linear::multiply_swiglu(linear::Format::int8, linear::Path::base, coded, w, y_fused.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // [Agent] Exact FP64 oracle over sampled rows (including zero row and tail rows): exact int32 dot on gate and up halves,
  // FP64 dequant + bias + silu(gate) * up, rounded once to BF16. Proves both halves, pointer shift, and FP32 epilogue.
  const std::vector<std::uint8_t> w_bytes = w_buf.download(), x_bytes = x_codes.download();
  const auto* w_q = reinterpret_cast<const std::int8_t*>(w_bytes.data());
  const auto* w_s = reinterpret_cast<const float*>(w_bytes.data() + w_codes_bytes);
  const auto* x_q = reinterpret_cast<const std::int8_t*>(x_bytes.data());
  const std::size_t x_codes_bytes = (std::size_t(c.m) * c.k + 255) / 256 * 256;
  const auto* x_s = reinterpret_cast<const float*>(x_bytes.data() + x_codes_bytes);
  const std::vector<bf16> hf = y_fused.download();

  std::vector<int> check_rows;
  for (int i = 0; i < std::min(c.m, 6); ++i) check_rows.push_back(int(std::int64_t(i) * c.m / std::min(c.m, 6)));
  if (c.m > 1 && check_rows.back() != c.m - 1) check_rows.push_back(c.m - 1);
  if (c.m > 2) check_rows.push_back(c.m / 2);

  double num = 0, den = 0, max_abs = 0, max_mag = 0;
  for (int r : check_rows) {
    const std::int8_t* xr = x_q + std::size_t(r) * c.k;
    const double xs = double(x_s[r]);
    for (int col = 0; col < c.h; ++col) {
      const std::int8_t* wg = w_q + std::size_t(col) * c.k;
      const std::int8_t* wu = w_q + std::size_t(c.h + col) * c.k;
      std::int64_t dg = 0, du = 0;
      for (int kk = 0; kk < c.k; ++kk) dg += std::int32_t(xr[kk]) * std::int32_t(wg[kk]), du += std::int32_t(xr[kk]) * std::int32_t(wu[kk]);
      const double g = double(dg) * xs * double(w_s[col]) + (c.with_bias ? double(__bfloat162float(bias_host[col])) : 0.0);
      const double u = double(du) * xs * double(w_s[c.h + col]) + (c.with_bias ? double(__bfloat162float(bias_host[c.h + col])) : 0.0);
      const bf16 want = __float2bfloat16_rn(float((g / (1.0 + std::exp(-g))) * u));
      const bf16 got = hf[std::size_t(r) * c.h + col];
      const double wf = __bfloat162float(want), gf = __bfloat162float(got);
      const double diff = std::fabs(wf - gf);
      num += diff * diff, den += wf * wf;
      max_abs = std::max(max_abs, diff), max_mag = std::max(max_mag, std::fabs(wf));
    }
  }
  const double err = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  const std::string name = "multiply_swiglu m=" + std::to_string(c.m) + " h=" + std::to_string(c.h) + " k=" + std::to_string(c.k) +
                           (c.with_bias ? " bias" : "");
  std::printf("  %-48s rel_l2 %.2e, max_abs %.2e\n", name.c_str(), err, max_abs);
  require(err <= 1e-5 && max_abs <= std::max(1e-5, 1e-2 * max_mag), name + ": differs from FP64 exact SwiGLU oracle");
}


// [Agent] Proves block.out fused multiply_gate -> residual-free quantize_norm2 is 100% byte-equal (updated h AND
// quantized FC1 codes+scales) to unfused multiply -> quantize_norm2(with residual), across chunked mid-tensor slices.
void check_out_gate_norm_case(int total_rows, int n, int k, int chunk, Random& random) {
  const int tables = 12, stride = 6 * n;
  const std::vector<bf16> h_host = rows_of(random, total_rows, n, 1.0, true);
  const std::vector<bf16> attn_host = rows_of(random, total_rows, k, 0.5, false);
  const std::vector<bf16> norm_w_host = rows_of(random, 1, n, 0.3, false);
  const std::vector<float> w_host = floats(random, std::size_t(n) * k, 0.05);
  const std::vector<float> table_host = floats(random, std::size_t(tables) * stride, 0.2);
  const std::vector<norm::Range> range_host = ranges_of(random, total_rows, tables);

  const Buffer<bf16> attn_dev(attn_host), norm_w(norm_w_host);
  const Buffer<float> w_fp32(w_host), table(table_host);
  const Buffer<norm::Range> ranges(range_host);
  Buffer<std::uint8_t> w_buf(linear::weight_bytes(linear::Format::int8, n, k));
  const std::size_t w_codes_bytes = (std::size_t(n) * k + 255) / 256 * 256;
  linear::Weight w{.codes = w_buf.pointer, .scale = reinterpret_cast<float*>(w_buf.pointer + w_codes_bytes), .bias = nullptr, .rows = n, .cols = k};
  linear::quantize_weight(linear::Format::int8, w_fp32.pointer, std::nullopt, w, 0);

  Buffer<std::uint8_t> attn_codes(linear::coded_bytes(linear::Format::int8, linear::Input::plain, total_rows, k));
  const linear::Coded coded_attn = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                                    attn_dev.pointer, total_rows, k, attn_codes.pointer, 0);
  const int count = int(range_host.size());
  const float *gate_tbl = table.pointer + 2 * n, *shift_tbl = table.pointer + 3 * n, *scale_tbl = table.pointer + 4 * n;

  // Unfused: multiply(out -> y) + quantize_norm(with residual y) per chunk
  Buffer<bf16> h_unfused(h_host), y_dev(std::size_t(total_rows) * n);
  linear::multiply(linear::Format::int8, linear::Path::base, coded_attn, w, y_dev.pointer, 0);
  const linear::Norm norm_res{.weight = norm_w.pointer, .eps = eps, .shift = shift_tbl, .scale = scale_tbl, .stride = stride,
                              .ranges = ranges.pointer, .count = count, .residual = linear::Residual{.y = y_dev.pointer, .gate = gate_tbl}};

  // Fused: multiply_gate(out -> h) + quantize_norm(no residual) per chunk
  Buffer<bf16> h_fused(h_host);
  const linear::Gate attn_gate{.h = h_fused.pointer, .table = gate_tbl, .stride = stride, .ranges = ranges.pointer, .count = count, .begin = 0};
  linear::multiply_gate(linear::Format::int8, linear::Path::base, coded_attn, w, attn_gate, 0);
  const linear::Norm norm_nores{.weight = norm_w.pointer, .eps = eps, .shift = shift_tbl, .scale = scale_tbl, .stride = stride,
                                .ranges = ranges.pointer, .count = count, .residual = std::nullopt};

  const std::size_t max_bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, chunk, n);
  Buffer<std::uint8_t> fc1_u(max_bytes), fc1_f(max_bytes);
  std::size_t diff_codes = 0;
  for (int beg = 0; beg < total_rows; beg += chunk) {
    const int m = std::min(chunk, total_rows - beg);
    const std::size_t cb = linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, n);
    linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_res, h_unfused.pointer, beg, m, n, fc1_u.pointer, 0);
    linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_nores, h_fused.pointer, beg, m, n, fc1_f.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<std::uint8_t> vu = fc1_u.download(), vf = fc1_f.download();
    for (std::size_t i = 0; i < cb; ++i) diff_codes += vu[i] != vf[i];
  }
  const std::vector<bf16> hu = h_unfused.download(), hf = h_fused.download();
  const bool h_eq = std::memcmp(hu.data(), hf.data(), hu.size() * sizeof(bf16)) == 0;
  const std::string name = "out_gate+norm2 rows=" + std::to_string(total_rows) + " chunk=" + std::to_string(chunk);
  std::printf("  %-48s codes+scales diff %zu, h %s\n", name.c_str(), diff_codes, h_eq ? "equal" : "DIFFERS");
  require(diff_codes == 0, name + ": fused out_gate + residual-free quantize_norm2 differs from unfused");
  require(h_eq, name + ": updated h differs from unfused");
}

}  // namespace

int main() {
  return check::run("kernels_linear_norm", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    Random random(20261127);
    const Case cases[] = {
        {1, 5376, 0, 1, false},         {300, 5376, 0, 300, false},    {300, 5376, 0, 300, true},   {4096, 5376, 0, 4096, true},
        {9000, 5376, 4096, 4096, true}, {9000, 5376, 8192, 808, true}, {700, 1024, 0, 700, true},   {700, 1024, 100, 37, false},
    };
    for (const Case& c : cases) check_case(c, random);
    const GateCase gate_cases[] = {
        {1, 5376, 14336, 0, 1},       {300, 5376, 14336, 0, 300},  {4096, 5376, 14336, 0, 4096},
        {9000, 5376, 14336, 4096, 4096}, {300, 5376, 7168, 0, 300},
    };
    for (const GateCase& gc : gate_cases) check_gate_case(gc, random);
    const std::string refusal = check::error_of([] {
      linear::quantize_norm(linear::Format::bf16, linear::Path::base, {}, nullptr, 0, 1, 256, nullptr, 0);
    });
    require(!refusal.empty(), "bf16 quantize_norm must refuse");
    const std::string gate_refusal = check::error_of([] {
      linear::multiply_gate(linear::Format::bf16, linear::Path::base, {}, {}, {}, 0);
    });
    require(!gate_refusal.empty(), "bf16 multiply_gate must refuse");
    const SwiGLUCase swiglu_cases[] = {
        {1, 512, 256, false}, {64, 512, 256, true}, {277, 14336, 5376, false}, {277, 8192, 2048, true}, {4096, 8192, 2048, true},
    };
    for (const SwiGLUCase& sc : swiglu_cases) check_swiglu_case(sc, random);
    check_out_gate_norm_case(6500, 5376, 7168, 6144, random);
    check_out_gate_norm_case(300, 5376, 7168, 256, random);
    const std::string swiglu_bf16_refusal = check::error_of([] {
      linear::multiply_swiglu(linear::Format::bf16, linear::Path::base, {}, {}, nullptr, 0);
    });
    require(!swiglu_bf16_refusal.empty(), "bf16 multiply_swiglu must refuse");
    const std::string swiglu_shape_refusal = check::error_of([] {
      linear::multiply_swiglu(linear::Format::int8, linear::Path::base, {.rows = 1, .cols = 256}, {.rows = 128, .cols = 256}, nullptr, 0);
    });
    require(!swiglu_shape_refusal.empty(), "multiply_swiglu must refuse weight rows not a multiple of 256");
  });
}
