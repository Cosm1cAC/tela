#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using Bf = __nv_bfloat16;

float as_float(Bf x) { return __bfloat162float(x); }
float bf16(float x) { return as_float(__float2bfloat16_rn(x)); }

std::vector<Bf> samples(std::size_t size, int salt) {
  std::vector<Bf> values(size);
  for (std::size_t i = 0; i < size; ++i)
    values[i] = __float2bfloat16_rn(float(int((i * 19 + i / 7 + salt) % 17) - 8) * .0625f);
  return values;
}

void verify(int rows, int r1, int c1, int r2, int c2, bool swap_halves, bool mixed, int offset = 0) {
  const int cols = c1 * c2, factor_out = r1 * r2, out = factor_out + 2 * offset, begin = 2;
  const auto w1 = samples(std::size_t(r1) * c1, 0), w2 = samples(std::size_t(r2) * c2, 1);
  const auto a = samples(cols, 2), b = samples(factor_out, 3);
  const auto input = samples(std::size_t(rows) * cols, 4);
  const auto initial = samples(std::size_t(rows + begin + 1) * out, 5);
  Buffer<Bf> dw1(w1), dw2(w2), da(a), db(b), dx(input), dy(initial), dh(initial);
  std::vector<lora::Factors> factors{{.out_rows = factor_out, .scale = -0.5f, .row_offset = offset,
                                      .w1 = dw1.pointer, .w2 = dw2.pointer,
                                      .r1 = r1, .c1 = c1, .r2 = r2, .c2 = c2,
                                      .swap_kron_halves = swap_halves}};
  if (mixed) factors.push_back({.a = da.pointer, .b = db.pointer, .rank = 1, .out_rows = factor_out, .scale = .75f,
                               .row_offset = offset});

  std::vector<float> gates(std::size_t(out) * 2);
  for (std::size_t i = 0; i < gates.size(); ++i) gates[i] = float(int(i % 11) - 5) * .25f;
  std::vector<std::int32_t> row_mod(rows + begin + 1);
  for (int i = 0; i < int(row_mod.size()); ++i) row_mod[i] = (i + 1) % 2;
  Buffer<float> dg(gates);
  Buffer<std::int32_t> dm(row_mod);
  const linear::Gate gate{.h = dh.pointer, .table = dg.pointer, .stride = out, .begin = begin, .row_mod = dm.pointer};

  Buffer<std::uint8_t> plain(lora::branch_scratch_bytes(factors, rows, cols, linear::Input::plain, false, out));
  Buffer<std::uint8_t> gated(lora::branch_scratch_bytes(factors, rows, cols, linear::Input::plain, true, out));
  lora::branch(factors, linear::Input::plain, dx.pointer, rows, cols, dy.pointer, plain.pointer, nullptr, out);
  lora::branch_gate(factors, linear::Input::plain, dx.pointer, rows, cols, gate, gated.pointer, nullptr, out);

  const auto plain_out = dy.download(), gated_out = dh.download();
  for (int n = 0; n < rows; ++n) {
    const Bf* x = input.data() + std::size_t(n) * cols;
    float thin_mid = 0.f;
    if (mixed) {
      for (int k = 0; k < cols; ++k) thin_mid = std::fma(as_float(x[k]), as_float(a[k]), thin_mid);
      thin_mid = .75f * bf16(thin_mid);
    }
    for (int o = 0; o < out; ++o) {
      const std::size_t index = std::size_t(n) * out + o;
      const std::size_t gated_index = index + std::size_t(begin) * out;
      const int local = o - offset;
      if (local < 0 || local >= factor_out) {
        require(as_float(plain_out[index]) == as_float(initial[index]), "LoKr changed a column outside its slice");
        require(as_float(gated_out[gated_index]) == as_float(initial[gated_index]), "gate changed a column outside its slice");
        continue;
      }
      const int src = swap_halves ? (local + factor_out / 2) % factor_out : local;
      float sum = 0.f;
      for (int k = 0; k < c1; ++k) {
        float mid = 0.f;
        for (int j = 0; j < c2; ++j)
          mid = std::fma(as_float(x[k * c2 + j]), as_float(w2[(src % r2) * c2 + j]), mid);
        sum = std::fma(as_float(w1[(src / r2) * c1 + k]), bf16(mid), sum);
      }
      float plain_value = bf16(std::fma(-.5f, sum, as_float(initial[index])));
      float delta = bf16(-.5f * sum);
      if (mixed) {
        plain_value = bf16(std::fma(thin_mid, as_float(b[local]), plain_value));
        delta = bf16(std::fma(thin_mid, as_float(b[local]), delta));
      }
      const float gain = gates[std::size_t(row_mod[begin + n]) * out + o];
      const float gated_value = bf16(std::fma(gain, delta, as_float(initial[gated_index])));
      require(as_float(plain_out[index]) == plain_value, "LoKr branch output differs");
      require(as_float(gated_out[gated_index]) == gated_value, "gated LoKr branch output differs");
    }
  }
  for (int o = 0; o < begin * out; ++o)
    require(as_float(gated_out[o]) == as_float(initial[o]), "gate modified a preceding row");

  const lora::Factors disabled{.out_rows = factor_out, .w1 = dw1.pointer, .w2 = dw2.pointer,
                               .r1 = r1, .c1 = c1, .r2 = r2, .c2 = c2};
  require(lora::branch_scratch_bytes({&disabled, 1}, rows, cols) == 0, "zero strength reserves workspace");
  if (cols % 8 == 0) {
    Buffer<Bf> fc1(samples(std::size_t(rows) * cols * 2, 6));
    Buffer<Bf> activated(input.size()), explicit_out(initial), implicit_out(initial);
    Buffer<std::uint8_t> swiglu(lora::branch_scratch_bytes(factors, rows, cols, linear::Input::swiglu, false, out));
    lora::swiglu_strip(fc1.pointer, 0, rows, cols, activated.pointer, nullptr);
    lora::branch(factors, linear::Input::plain, activated.pointer, rows, cols, explicit_out.pointer, plain.pointer, nullptr, out);
    lora::branch(factors, linear::Input::swiglu, fc1.pointer, rows, cols, implicit_out.pointer, swiglu.pointer, nullptr, out);
    const auto want = explicit_out.download(), got = implicit_out.download();
    require(std::memcmp(want.data(), got.data(), got.size() * sizeof(Bf)) == 0, "LoKr SwiGLU input differs");
  }

  const bool pair_aligned = offset == 0 && r1 % 2 == 0 && r2 % 8 == 0;
  std::vector<lora::Factors> fc1_factors;
  if (mixed) fc1_factors.push_back(factors.back());
  fc1_factors.push_back(factors.front());
  fc1_factors.back().scale = -.53f;
  fc1_factors.push_back(disabled);
  Buffer<Bf> fc1_ref(initial), fc1_fused(initial);
  Buffer<Bf> act_ref(std::size_t(rows) * out / 2), act_fused(std::size_t(rows) * out / 2);
  Buffer<std::uint8_t> fc1_ws(lora::branch_scratch_bytes(fc1_factors, rows, cols, linear::Input::plain, false, out));
  const bool fused = lora::try_branch_swiglu(fc1_factors, dx.pointer, rows, cols, fc1_fused.pointer,
                                             act_fused.pointer, fc1_ws.pointer, nullptr, out);
  require(fused == pair_aligned, "unexpected LoKr fc1 fusion eligibility");
  if (fused) {
    lora::branch(fc1_factors, linear::Input::plain, dx.pointer, rows, cols, fc1_ref.pointer, fc1_ws.pointer, nullptr, out);
    lora::swiglu_strip(fc1_ref.pointer, 0, rows, out / 2, act_ref.pointer, nullptr);
    const auto want = act_ref.download(), got = act_fused.download();
    require(std::memcmp(want.data(), got.data(), got.size() * sizeof(Bf)) == 0, "LoKr fc1 fusion changes BF16 output");
  }
  if (mixed) {
    require(!lora::try_branch_swiglu(factors, dx.pointer, rows, cols, fc1_fused.pointer,
                                      act_fused.pointer, fc1_ws.pointer, nullptr, out),
            "LoKr fused before a later active adapter");
  }
}

void verify_aligned_stack() {
  constexpr int rows = 4, width = 16, rank = 8;
  const auto zero = __float2bfloat16_rn(0.f);
  const auto one = __float2bfloat16_rn(1.f);
  std::vector<Bf> a(rank * width, zero), b(width * rank, zero), w2(rank * rank, zero);
  a[0] = one;
  for (int col = 0; col < width; ++col) b[col * rank] = one;
  for (int col = 0; col < rank; ++col) w2[col * rank + col] = one;
  Buffer<Bf> da(a), db(b), dw1(std::vector<Bf>{one, zero, zero, one}), dw2(w2);
  Buffer<Bf> x(std::vector<Bf>(rows * width, one)), y(std::vector<Bf>(rows * width, zero));
  const lora::Factors stack[] = {
      {.a = da.pointer, .b = db.pointer, .rank = rank, .out_rows = width, .scale = 0.5f},
      {.out_rows = width, .scale = 1.f, .w1 = dw1.pointer, .w2 = dw2.pointer, .r1 = 2, .c1 = 2, .r2 = rank, .c2 = rank},
      {.a = da.pointer, .b = db.pointer, .rank = rank, .out_rows = width, .scale = 0.25f},
  };
  Buffer<std::uint8_t> scratch(lora::branch_scratch_bytes(stack, rows, width, linear::Input::plain, false, width));
  lora::branch(stack, linear::Input::plain, x.pointer, rows, width, y.pointer, scratch.pointer, nullptr, width);
  for (const Bf value : y.download()) require(as_float(value) == 1.75f, "aligned LoRA branch skipped LoKr");
}

void verify_oracle(int rows, int r1, int c1, int r2, int c2, bool swap_halves, int offset = 0) {
  const int cols = c1 * c2, factor_out = r1 * r2, out = factor_out + 2 * offset, begin = 2;
  const auto w1 = samples(std::size_t(r1) * c1, 7), w2 = samples(std::size_t(r2) * c2, 11);
  const auto input = samples(std::size_t(rows) * cols, 13);
  const auto initial = samples(std::size_t(rows + begin + 1) * out, 17);
  const auto zero_init = std::vector<Bf>(std::size_t(rows + begin + 1) * out, __float2bfloat16_rn(0.f));
  Buffer<Bf> dw1(w1), dw2(w2), dx(input), dy_acc(initial), dy_zero(zero_init), dh(initial);
  const lora::Factors f{.out_rows = factor_out,
                        .scale = -0.5f,
                        .row_offset = offset,
                        .w1 = dw1.pointer,
                        .w2 = dw2.pointer,
                        .r1 = r1,
                        .c1 = c1,
                        .r2 = r2,
                        .c2 = c2,
                        .swap_kron_halves = swap_halves};
  const std::vector<lora::Factors> factors{f};
  const std::vector<lora::Factors> two_factors{f, f};

  std::vector<float> gates(std::size_t(out) * 2);
  for (std::size_t i = 0; i < gates.size(); ++i) gates[i] = float(int(i % 11) - 5) * .25f;
  std::vector<std::int32_t> row_mod(rows + begin + 1);
  for (int i = 0; i < int(row_mod.size()); ++i) row_mod[i] = (i + 1) % 2;
  Buffer<float> dg(gates);
  Buffer<std::int32_t> dm(row_mod);
  Buffer<Bf> dh2(initial);
  const linear::Gate gate{.h = dh.pointer, .table = dg.pointer, .stride = out, .begin = begin, .row_mod = dm.pointer};
  const linear::Gate gate2{.h = dh2.pointer, .table = dg.pointer, .stride = out, .begin = begin, .row_mod = dm.pointer};

  Buffer<std::uint8_t> plain_ws(lora::branch_scratch_bytes(factors, rows, cols, linear::Input::plain, false, out));
  Buffer<std::uint8_t> gated_ws(lora::branch_scratch_bytes(factors, rows, cols, linear::Input::plain, true, out));
  Buffer<std::uint8_t> gated2_ws(lora::branch_scratch_bytes(two_factors, rows, cols, linear::Input::plain, true, out));
  lora::branch(factors, linear::Input::plain, dx.pointer, rows, cols, dy_acc.pointer, plain_ws.pointer, nullptr, out);
  lora::branch(factors, linear::Input::plain, dx.pointer, rows, cols, dy_zero.pointer, plain_ws.pointer, nullptr, out);
  lora::branch_gate(factors, linear::Input::plain, dx.pointer, rows, cols, gate, gated_ws.pointer, nullptr, out);
  lora::branch_gate(two_factors, linear::Input::plain, dx.pointer, rows, cols, gate2, gated2_ws.pointer, nullptr, out);

  const auto acc_out = dy_acc.download(), zero_out = dy_zero.download(), gated_out = dh.download(),
             gated2_out = dh2.download();
  double err_sq[4]{}, ref_sq[4]{};
  for (int n = 0; n < rows; ++n) {
    const Bf* x = input.data() + std::size_t(n) * cols;
    std::vector<double> mid(std::size_t(c1) * r2, 0.0);
    for (int k = 0; k < c1; ++k)
      for (int i2 = 0; i2 < r2; ++i2) {
        double s = 0.0;
        for (int j = 0; j < c2; ++j) s += double(as_float(x[k * c2 + j])) * double(as_float(w2[i2 * c2 + j]));
        mid[std::size_t(k) * r2 + i2] = s;
      }
    for (int o = 0; o < out; ++o) {
      const std::size_t idx = std::size_t(n) * out + o;
      const std::size_t gidx = idx + std::size_t(begin) * out;
      const int local = o - offset;
      if (local < 0 || local >= factor_out) {
        require(as_float(acc_out[idx]) == as_float(initial[idx]), "LoKr TC changed a column outside its slice");
        require(as_float(gated_out[gidx]) == as_float(initial[gidx]), "LoKr TC gate changed a column outside its slice");
        continue;
      }
      const int src = swap_halves ? (local + factor_out / 2) % factor_out : local;
      const int src_i1 = src / r2, src_i2 = src % r2;
      double sum = 0.0, l1 = 0.0;
      for (int k = 0; k < c1; ++k) {
        const double term = double(as_float(w1[src_i1 * c1 + k])) * mid[std::size_t(k) * r2 + src_i2];
        sum += term;
        l1 += std::abs(term);
      }
      const double delta = -0.5 * sum;
      const double base_acc = double(as_float(initial[idx]));
      const double base_gated = double(as_float(initial[gidx]));
      const double gain = double(gates[std::size_t(row_mod[begin + n]) * out + o]);
      const double refs[4] = {base_acc + delta, delta, base_gated + gain * delta, base_gated + gain * (2.0 * delta)};
      const double gots[4] = {double(as_float(acc_out[idx])), double(as_float(zero_out[idx])),
                              double(as_float(gated_out[gidx])), double(as_float(gated2_out[gidx]))};
      const double l1_delta = 0.5 * l1;
      const double scales[4] = {std::abs(base_acc) + l1_delta, l1_delta,
                                std::abs(base_gated) + std::abs(gain) * l1_delta,
                                std::abs(base_gated) + 2.0 * std::abs(gain) * l1_delta};
      for (int m = 0; m < 4; ++m) {
        const double err = std::abs(gots[m] - refs[m]);
        err_sq[m] += err * err;
        ref_sq[m] += refs[m] * refs[m];
        require(err <= std::max(1e-3, 0.02 * scales[m]), "LoKr TC element error exceeds BF16 bound");
      }
    }
  }
  for (int m = 0; m < 4; ++m) {
    const double rel_l2 = std::sqrt(err_sq[m]) / std::max(1e-6, std::sqrt(ref_sq[m]));
    require(rel_l2 <= 0.005, "LoKr TC relative L2 error exceeded BF16 bound");
  }

  if (offset == 0 && r1 % 2 == 0 && r2 % 8 == 0) {
    Buffer<Bf> fc1_ref(initial), fc1_fused(initial);
    Buffer<Bf> act_ref(std::size_t(rows) * out / 2), act_fused(std::size_t(rows) * out / 2);
    require(lora::try_branch_swiglu(factors, dx.pointer, rows, cols, fc1_fused.pointer, act_fused.pointer,
                                    plain_ws.pointer, nullptr, out),
            "expected LoKr TC fc1 swiglu fusion");
    lora::branch(factors, linear::Input::plain, dx.pointer, rows, cols, fc1_ref.pointer, plain_ws.pointer, nullptr, out);
    lora::swiglu_strip(fc1_ref.pointer, 0, rows, out / 2, act_ref.pointer, nullptr);
    const auto want = act_ref.download(), got = act_fused.download();
    require(std::memcmp(want.data(), got.data(), got.size() * sizeof(Bf)) == 0, "LoKr TC fc1 fusion differs from branch+swiglu");
  }
}

void verify_scratch_shrink() {
  const lora::Factors f{.out_rows = 28672,
                        .scale = 1.f,
                        .w1 = reinterpret_cast<const Bf*>(std::uintptr_t(256)),
                        .w2 = reinterpret_cast<const Bf*>(std::uintptr_t(512)),
                        .r1 = 8,
                        .c1 = 8,
                        .r2 = 3584,
                        .c2 = 672};
  const std::size_t got = lora::branch_scratch_bytes({&f, 1}, 4096, 5376, linear::Input::plain, false, 28672);
  const std::size_t old_mid = std::size_t(1536) * 28672 * sizeof(Bf);
  require(got < old_mid / 2, "W1-first did not shrink expanding LoKr scratch");
}

}

int main() {
  return check::run("lora_lokr_branch", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    verify(1541, 8, 8, 16, 16, false, false);
    verify(7, 4, 3, 8, 5, true, true);
    verify(5, 3, 3, 6, 5, true, true);
    verify(7, 4, 3, 8, 5, true, true, 3);
    verify_aligned_stack();
    verify_oracle(5, 8, 8, 64, 16, false);
    verify_oracle(5, 8, 8, 64, 16, true);
    verify_oracle(5, 16, 16, 32, 16, false);
    verify_oracle(5, 16, 16, 32, 16, true);
    verify_oracle(5, 16, 16, 16, 32, true, 8);
    verify_oracle(4, 32, 32, 32, 16, true);
    verify_oracle(4, 32, 32, 16, 32, false, 4);
    verify_oracle(3, 64, 64, 84, 112, false);
    verify_oracle(3, 64, 64, 84, 112, true);
    verify_oracle(3, 64, 112, 84, 128, false);
    verify_oracle(3, 128, 64, 32, 20, true);
    verify_oracle(4, 20, 19, 13, 11, true, 3);
    verify_scratch_shrink();
  });
}
