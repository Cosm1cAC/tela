// What every test shares: a failed check throws its message, a missing input skips naming it, and run() turns the test
// body into the exit code ctest reads (0 pass, 1 fail, 77 skip).
#pragma once

#include "core/os.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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

// Optional $H3_DATA root (empty when unset).
inline std::filesystem::path data_root() {
  const std::string root = h3::os::env_var("H3_DATA");
  return root.empty() ? std::filesystem::path{} : std::filesystem::path(root);
}

// A file under $H3_DATA; unset $H3_DATA or a missing file skips the test, naming the path.
inline std::filesystem::path data(const std::filesystem::path& relative) {
  const std::filesystem::path root = data_root();
  if (root.empty()) throw Skip{"H3_DATA is not set (needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

// Model root: $TELA_MODELS -> $H3_MODELS -> ~/.tela/models -> ~/ComfyUI/models.
inline std::filesystem::path models_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = h3::os::env_var("TELA_MODELS"); !env.empty()) return fs::path(env);
  if (const std::string env = h3::os::env_var("H3_MODELS"); !env.empty()) return fs::path(env);
  if (const fs::path home = h3::os::home_dir(); !home.empty()) {
    std::error_code ec;
    if (const fs::path tela = home / ".tela" / "models"; fs::is_directory(tela, ec)) return tela;
    if (const fs::path comfy = home / "ComfyUI" / "models"; fs::is_directory(comfy, ec)) return comfy;
  }
  return {};
}

// A file under models_dir(); a missing one skips the test.
inline std::filesystem::path model(const std::filesystem::path& relative) {
  const std::filesystem::path root = models_dir();
  if (root.empty()) throw Skip{"models dir not found (set TELA_MODELS / H3_MODELS or populate ~/.tela/models; needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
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

// Scratch file for this test process: $H3_DATA/tmp when $H3_DATA is set, else temp_directory_path()/tela-test.
inline std::filesystem::path scratch(const std::string& name) {
  const std::filesystem::path root = data_root();
  const std::filesystem::path dir = root.empty() ? (std::filesystem::temp_directory_path() / "tela-test") : (root / "tmp");
  std::filesystem::create_directories(dir);
  return dir / (std::to_string(h3::os::process_id()) + "-" + name);
}

// The DiT checkpoint: $H3_CHECKPOINT, else under models_dir(); a missing one skips the test.
inline std::filesystem::path checkpoint() {
  if (const std::string env = h3::os::env_var("H3_CHECKPOINT"); !env.empty()) {
    const std::filesystem::path file(env);
    if (!std::filesystem::exists(file)) throw Skip{"no checkpoint at " + file.string()};
    return file;
  }
  return model("diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors");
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
