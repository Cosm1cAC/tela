// What the text encoder's L1 tests share: R3-CAP's dumps of the reference encode (crush at 0.5 and 0.92 MP), te-4's
// FP32 oracle and the reference's distance to it (the bars), and rel L2 by row group.
#pragma once

#include "check.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace te_test {

inline const char* const cases[] = {"crush-05mp", "crush-092mp"};

// The 32B checkpoint: $H3_TE_CHECKPOINT, else the 3090's ComfyUI copy; a missing one skips the test.
inline std::filesystem::path checkpoint() {
  if (const char* path = std::getenv("H3_TE_CHECKPOINT")) {
    if (std::filesystem::exists(path)) return path;
    throw check::Skip{std::string("no text encoder checkpoint at ") + path};
  }
  const std::filesystem::path cancro =
      "/media/zuppif/Cancro/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
  if (std::filesystem::exists(cancro)) return cancro;
  if (const char* home = std::getenv("HOME")) {
    const std::filesystem::path local =
        std::filesystem::path(home) / "ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
    if (std::filesystem::exists(local)) return local;
  }
  throw check::Skip{"no text encoder checkpoint at " + cancro.string()};
}

// Files of this source tree (the tokenizer assets, te-4's bar file, the eval prompts).
inline std::filesystem::path repo(const std::filesystem::path& relative) {
  return std::filesystem::path(__FILE__).lexically_normal().parent_path().parent_path().parent_path() / relative;
}

// [Agent] te-4's bar file: per case, per test ("layer0", "layer1", "layer48", "layer49", "final"), the reference's rel
// L2 to the FP32 oracle over all rows ("all"), the vision rows and the text rows.
inline double bar(const std::string& name, const std::string& test, const std::string& group) {
  std::ifstream file(repo("results/R3-TE/reference-errors.json"));
  if (!file) throw check::Skip{"no results/R3-TE/reference-errors.json (te-4)"};
  return nlohmann::json::parse(file).at(name).at(test).at(group).get<double>();
}

struct Distance {
  double all = 0, vision = 0, text = 0;
};

// rel L2 of got against want ([rows, width]), over all rows and split by the dump's vision mask.
template <class A, class B>
Distance rel_l2(const std::vector<A>& got, const std::vector<B>& want, const std::vector<std::uint8_t>& is_vision, int width) {
  double d[3] = {}, n[3] = {};
  for (std::size_t r = 0; r < is_vision.size(); ++r)
    for (int c = 0; c < width; ++c) {
      const std::size_t i = r * width + c;
      const double a = float(got[i]), b = float(want[i]), e = (a - b) * (a - b), w = b * b;
      d[0] += e, n[0] += w;
      d[is_vision[r] ? 1 : 2] += e, n[is_vision[r] ? 1 : 2] += w;
    }
  return {std::sqrt(d[0] / n[0]), std::sqrt(d[1] / n[1]), std::sqrt(d[2] / n[2])};
}

inline std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& x) {
  std::vector<__nv_bfloat16> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = __float2bfloat16(x[i]);
  return out;
}

}  // namespace te_test
