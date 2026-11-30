// Shared parsing, string, GPU-name, and default-path helpers used across engine, CLI, doctor, and serve.
#pragma once

#include "core/os.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace h3::parse {

// Every error of every seam reads "key=value: reason", so the user always sees which setting was wrong.
[[noreturn]] inline void fail(std::string_view key, std::string_view value, const std::string& why) {
  throw std::runtime_error(std::string(key) + "=" + std::string(value) + ": " + why);
}

// One number read from `text`, the whole value or one piece of it (`value` is what the error shows). A float must be finite.
template <class T>
T number(std::string_view key, std::string_view value, std::string_view text) {
  T parsed{};
  const char* end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, parsed);
  if (error != std::errc{} || stop != end)
    fail(key, value, "'" + std::string(text) + "' is not " + (std::is_integral_v<T> ? "a whole number" : "a number"));
  if constexpr (std::is_floating_point_v<T>)
    if (!std::isfinite(parsed)) fail(key, value, "'" + std::string(text) + "' is not finite");
  return parsed;
}

// An enum's names live in one table next to the enum, as {text, choice} pairs. `named` reads the table to parse
// (`text` is the whole value, or one piece of it), `name_of` reads it to print, so the two can never disagree.
template <class T, std::size_t N>
T named(std::string_view key, std::string_view value, const std::pair<std::string_view, T> (&names)[N],
        std::optional<std::string_view> text = std::nullopt) {
  std::string wanted = "must be one of";
  for (const auto& [name, choice] : names) {
    if (text.value_or(value) == name) return choice;
    wanted += " " + std::string(name);
  }
  fail(key, value, wanted);
}

template <class T, std::size_t N>
std::string_view name_of(const std::pair<std::string_view, T> (&names)[N], T choice) {
  for (const auto& [name, known] : names)
    if (known == choice) return name;
  return "?";
}

inline std::string ascii_lower(std::string_view text) {
  std::string out(text);
  for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

inline std::size_t parse_byte_env(const char* name) {
  const std::string s = ascii_lower(os::env_var(name));
  if (s.empty()) return 0;
  char* end = nullptr;
  const double val = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || !std::isfinite(val) || val <= 0.0) return 0;
  while (*end == ' ') ++end;
  if (std::strcmp(end, "gb") == 0 || std::strcmp(end, "gib") == 0 || std::strcmp(end, "g") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 30));
  if (std::strcmp(end, "mb") == 0 || std::strcmp(end, "mib") == 0 || std::strcmp(end, "m") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 20));
  return static_cast<std::size_t>(val);
}

inline std::string clean_gpu_name(std::string_view raw) {
  if (raw.starts_with("NVIDIA GeForce ")) raw.remove_prefix(15);
  return std::string(raw);
}

inline std::filesystem::path default_models_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = os::env_var("H3_MODELS"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) {
    const fs::path comfy = home / "ComfyUI" / "models";
    std::error_code ec;
    if (fs::is_directory(comfy, ec)) return comfy;
  }
  return {};
}

inline std::filesystem::path default_cache_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = os::env_var("H3_CACHE"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "h3";
  return fs::temp_directory_path() / "h3";
}

}  // namespace h3::parse
