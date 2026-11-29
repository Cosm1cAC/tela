// GPU profile: the facts read from the device and every per-GPU choice picked from them, in one place.
#pragma once

#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace h3::gpu {

struct Facts {
  int cc = 0;                   // compute capability, major * 10 + minor
  int sms = 0;
  std::size_t l2 = 0;           // L2 bytes
  std::size_t smem_per_sm = 0;  // shared memory per SM, bytes
  std::size_t smem = 0;         // opt-in shared memory per block, bytes
  std::size_t vram = 0;         // device memory, bytes
  bool has_fp8 = false;         // hardware E4M3 conversion and FP8 tensor-core math (compute capability 8.9 and up)
};

enum class Support : std::uint8_t {
  tested,    // the gates ran on this GPU: compute capability 8.6 and 8.9
  untested,  // built, expected to work, untested (no hardware): e.g. compute capability 12.0
};

enum class Residency : std::uint8_t {
  keep,  // weights stay on the GPU between renders
  park,  // weights go to pinned host memory after a render and come back before the next
};
inline constexpr std::pair<std::string_view, Residency> residency_names[] = {{"keep", Residency::keep}, {"park", Residency::park}};

// The precision class: every numerics choice of a render. Two runs of one class must give the same bits build to build;
// regression hashes and L1 goldens are keyed by it.
struct Precision {
  linear::Format weights;  // every block linear
  linear::Path linear;
  attn::Path dense;        // dense attention
  attn::Path sparse;       // Spark attention
};
std::string name(const Precision& precision);  // e.g. "int8.base.mma_int8_f16.mma_int8"

// One optional per Profile choice: a test pins its precision class with them, a user forces a choice.
struct Overrides {
  std::optional<linear::Format> weights;
  std::optional<linear::Path> linear;
  std::optional<attn::Path> dense, sparse;
  std::optional<Residency> residency;
};

// [Agent] Every choice is a rule on a hardware fact, never on a GPU name, so a GPU we never ran lands on the paths its
// facts call for (the 5090 takes the FP8 dense path through has_fp8) with no code of its own. Kernels never query the
// device; the model passes them these values. DESIGN.md "Adding a GPU" lists what a new GPU would add.
struct Profile {
  Facts facts;
  Support support;
  Precision precision;
  Residency residency;
};

Facts read(int device);
attn::Device device(const Facts& facts);  // the facts the attention kernel sizes its launches from
Profile pick(const Facts& facts, const Overrides& overrides);  // pure; an override is taken if supported, else it throws

// Whether this GPU can run a path: the one rule pick and every test use (a test of an unsupported path exits 77).
bool supported(linear::Format format, const Facts& facts);
bool supported(linear::Path path, const Facts& facts);
bool supported(attn::Path path, const Facts& facts);

}  // namespace h3::gpu
