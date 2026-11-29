// What every test shares: a failed check throws its message, a missing input skips naming it, and run() turns the test
// body into the exit code ctest reads (0 pass, 1 fail, 77 skip).
#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace check {

struct Skip {
  std::string reason;
};

inline void require(bool is_ok, const std::string& message) {
  if (!is_ok) throw std::runtime_error(message);
}

// What a call throws, or "" when it returns.
inline std::string error_of(auto&& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "";
}

// A file under $H3_DATA (the 3090's data folder by default); a missing one skips the test, naming the path.
inline std::filesystem::path data(const std::filesystem::path& relative) {
  const char* root = std::getenv("H3_DATA");
  const std::filesystem::path path = std::filesystem::path(root ? root : "/media/zuppif/Cancro/h3-engine-data") / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

// A tensor of a .safetensors file copied into a vector; its dtype must be T's.
template <class T>
std::vector<T> read(const h3::Safetensors& file, const std::string& name) {
  using h3::Dtype;
  constexpr Dtype dtype = std::is_same_v<T, float> ? Dtype::f32 : std::is_same_v<T, double> ? Dtype::f64
                        : std::is_same_v<T, __nv_bfloat16> ? Dtype::bf16 : std::is_same_v<T, __half> ? Dtype::f16
                        : std::is_same_v<T, std::int8_t> ? Dtype::i8 : std::is_same_v<T, std::int32_t> ? Dtype::i32 : std::is_same_v<T, std::int64_t> ? Dtype::i64 : Dtype::u8;
  const h3::TensorView& view = file.at(name);
  require(view.dtype == dtype, name + ": not the dtype the test reads it as");
  std::vector<T> out(view.bytes / sizeof(T));
  std::memcpy(out.data(), view.data, view.bytes);
  return out;
}

// A file of this test process under $H3_DATA/tmp (never /tmp: the 3090's root disk is full). Tests of other worktrees
// run at the same time in that folder, so the name carries the process id.
inline std::filesystem::path scratch(const std::string& name) { return data("tmp") / (std::to_string(::getpid()) + "-" + name); }

// The checkpoint: $H3_CHECKPOINT, else the 3090's ComfyUI copy; a missing one skips the test.
inline std::filesystem::path checkpoint() {
  const char* path = std::getenv("H3_CHECKPOINT");
  const std::filesystem::path file = path ? path
      : "/media/zuppif/Cancro/ComfyUI/models/diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors";
  if (!std::filesystem::exists(file)) throw Skip{"no checkpoint at " + file.string()};
  return file;
}

template <class Body>
int run(const char* name, Body&& body) {
  try {
    body();
    std::printf("%s ok\n", name);
    return 0;
  } catch (const Skip& skip) {
    std::printf("%s skipped: %s\n", name, skip.reason.c_str());
    return 77;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s FAILED: %s\n", name, error.what());
    return 1;
  }
}

}  // namespace check
