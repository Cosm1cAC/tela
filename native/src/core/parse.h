// What every "key=value" parser shares: one error shape, one number reader, and the enum name tables.
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace h3::parse {

// [Agent] Every error of every seam reads "key=value: reason", so the user always sees which setting was wrong.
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

// [Agent] An enum's names live in one table next to the enum, as {text, choice} pairs. `named` reads the table to parse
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

}  // namespace h3::parse
