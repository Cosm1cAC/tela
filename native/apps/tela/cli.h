#pragma once

#include "engine/media.h"
#include "h3/engine.h"
#include "serve.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::cli {

std::string usage_text();

[[noreturn]] inline void usage(const std::string& problem) {
  throw std::runtime_error(problem + "\n" + usage_text());
}

template <class T>
T parse_flag_int(std::string_view flag, std::string_view value) {
  T out = 0;
  if (!read_integer(value, out))
    usage("--" + std::string(flag) + " must be a valid integer, got '" + std::string(value) + "'");
  return out;
}

inline float parse_flag_float(std::string_view flag, std::string_view value) {
  float out = 0.f;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    usage("--" + std::string(flag) + " must be a finite number, got '" + std::string(value) + "'");
  return out;
}

struct FlagCursor {
  const std::vector<std::string>& args;
  std::size_t i = 0;
  bool short_o = true;

  bool done() const { return i >= args.size(); }
  bool peek() const { return i < args.size() && !args[i].starts_with("--") && (!short_o || args[i] != "-o"); }
  std::pair<std::string, std::optional<std::string>> next() {
    std::string raw = args[i++];
    if (short_o && raw == "-o") return {"output", std::nullopt};
    if (!raw.starts_with("--") || raw.size() == 2) usage("unexpected " + raw);
    raw.erase(0, 2);
    if (const std::size_t eq = raw.find('='); eq != std::string::npos) return {raw.substr(0, eq), raw.substr(eq + 1)};
    return {std::move(raw), std::nullopt};
  }
  std::string need(std::string_view k, const std::optional<std::string>& eq) {
    if (eq) return *eq;
    if (!peek()) usage("missing value for --" + std::string(k));
    return args[i++];
  }
  std::string opt(const std::optional<std::string>& eq) { return eq ? *eq : (peek() ? args[i++] : std::string("on")); }
};

inline int requested_preview_mode(const std::vector<std::string>& options) {
  int mode = H3_PREVIEW_AUTO;
  for (const std::string& o : options) {
    if (!o.starts_with("preview=")) continue;
    const std::string v = ascii_lower(o.substr(8));
    mode = v == "auto" ? H3_PREVIEW_AUTO : (v == "off" || v == "0" || v == "false") ? H3_PREVIEW_OFF : H3_PREVIEW_ON;
  }
  return mode;
}

inline void push_engine_opt(std::vector<std::string>& opts, std::string key, const std::string& value) {
  std::replace(key.begin(), key.end(), '_', '-');
  opts.push_back(key + "=" + value);
}

inline bool parse_video_encode_flag(std::string_view key, const std::optional<std::string>& eq, FlagCursor& cur,
                                    engine::VideoEncodeOptions& opt, bool& has_crf) {
  if (key == "crf") { opt.crf = parse_flag_int<int>(key, cur.need(key, eq)); has_crf = true; return true; }
  if (key == "pix-fmt") { opt.pix_fmt = ascii_lower(cur.need(key, eq)); return true; }
  return false;
}

inline void resolve_video_encode(engine::VideoEncodeOptions& opt, bool has_crf) {
  try {
    if (!has_crf) opt.crf = engine::default_video_crf();
    engine::validate_video_encode(opt);
  } catch (const std::exception& e) { usage(e.what()); }
}

namespace render { int run(const std::vector<std::string>& args); }
namespace quantize { int run(const std::vector<std::string>& args); }
namespace refmod { int run(const std::vector<std::string>& args); }
namespace http { int run(const std::vector<std::string>& args); }

}
