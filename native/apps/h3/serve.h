// Shared CLI/serve request parsing, ref/size/prompt helpers, and POSIX HTTP/JSON daemon interface.
#pragma once

#include "engine/media.h"
#include "h3/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace h3::cli {

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 8765;
  int device = 0;
  std::vector<std::string> engine_options;
};

struct HttpRequest {
  std::string method, path, body;
  std::size_t content_length = 0;
  bool has_content_length = false;
};

struct RenderJob {
  std::vector<std::string> refs;
  std::string prompt, prompt_neg, size, audio, sampler, out;
  float cfg = 0.0f;
  int width = 0, height = 0, frames = 0;
  std::uint64_t seed = 0;
  std::vector<std::string> options;
};

struct SizeSpec {
  bool is_wh = false;
  double mp = 0;
  std::string mp_text;
  int w = 0, h = 0;
};

struct SheetRef {
  std::filesystem::path path;
  double mp = 0;  // 0 = default (output pixel area or sheet_megapixels)
};

enum class RefKind : std::uint8_t { image, video, audio };

struct ParsedRef {
  RefKind kind = RefKind::image;
  std::filesystem::path path;
  double mp = 0;
  std::string guide_mp_text;
};

struct OwnedOutput {
  std::vector<std::uint8_t> frames;
  std::vector<float> audio;
  h3_outputs meta{};
  h3_outputs view() const {
    h3_outputs v = meta;
    v.frames = frames.data();
    v.audio = audio.empty() ? nullptr : audio.data();
    v.audio_samples = int(audio.size() / 2);
    return v;
  }
};

inline std::string ascii_lower(std::string_view text) {
  std::string out(text);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

inline bool is_audio_mode_word(std::string_view value) {
  const std::string l = ascii_lower(value);
  return l == "forced" || l == "generate" || l == "none";
}

inline bool is_decimal(std::string_view text) {
  if (!text.empty() && text.front() == '-') text.remove_prefix(1);
  bool has_digit = false, has_dot = false;
  for (char c : text) {
    if (c >= '0' && c <= '9') has_digit = true;
    else if (c == '.' && !has_dot) has_dot = true;
    else return false;
  }
  return has_digit;
}

template <class T>
inline bool read_integer(std::string_view text, T& out) {
  if (text.empty()) return false;
  std::string_view digits = text;
  if constexpr (std::is_signed_v<T>)
    if (digits.front() == '-') digits.remove_prefix(1);
  if (digits.empty() || !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return false;
  const auto [stop, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc{} && stop == text.data() + text.size();
}

// Match only explicit <float>mp or <int>x<int> so colons inside file paths stay intact.
inline std::optional<SizeSpec> parse_size(std::string_view text) {
  if (text.size() > 2 && ascii_lower(text.substr(text.size() - 2)) == "mp") {
    const std::string_view num = text.substr(0, text.size() - 2);
    double val = 0;
    if (!is_decimal(num)) return std::nullopt;
    const auto [stop, ec] = std::from_chars(num.data(), num.data() + num.size(), val);
    if (ec != std::errc{} || stop != num.data() + num.size() || !std::isfinite(val)) return std::nullopt;
    return SizeSpec{.is_wh = false, .mp = val, .mp_text = std::string(num), .w = 0, .h = 0};
  }
  const std::size_t x = text.find_first_of("xX");
  if (x != std::string_view::npos && text.find_first_of("xX", x + 1) == std::string_view::npos) {
    int w = 0, h = 0;
    if (read_integer(text.substr(0, x), w) && read_integer(text.substr(x + 1), h))
      return SizeSpec{.is_wh = true, .mp = 0, .mp_text = {}, .w = w, .h = h};
  }
  return std::nullopt;
}

inline bool has_ext(std::string_view ext, std::initializer_list<std::string_view> list) {
  return std::find(list.begin(), list.end(), ext) != list.end();
}

inline ParsedRef parse_ref_spec(const std::string& spec) {
  std::string path_str = spec;
  std::optional<SizeSpec> size;
  if (const std::size_t colon = spec.rfind(':'); colon != std::string::npos) {
    if ((size = parse_size(std::string_view(spec).substr(colon + 1)))) path_str = spec.substr(0, colon);
  }
  if (path_str.empty()) throw std::runtime_error("--ref is missing a file path in '" + spec + "'");
  const std::filesystem::path path(path_str);
  const std::string ext = ascii_lower(path.extension().string());

  if (has_ext(ext, {".png", ".jpg", ".jpeg", ".webp", ".bmp"})) {
    double mp = 0;
    if (size) {
      if (!size->is_wh) {
        if (size->mp <= 0) throw std::runtime_error("--ref image size must be positive, got '" + spec + "'");
        mp = size->mp;
      } else {
        if (size->w <= 0 || size->h <= 0 || size->w % 32 || size->h % 32)
          throw std::runtime_error("--ref image dimensions must be positive multiples of 32, got '" + spec + "'");
        mp = double(size->w) * size->h / (1024.0 * 1024.0);
      }
    }
    return {RefKind::image, path, mp, {}};
  }
  if (has_ext(ext, {".mp4", ".mov", ".mkv", ".webm", ".avi"})) {
    std::string mp_text;
    if (size) {
      if (size->is_wh) throw std::runtime_error("--ref video size must be <float>mp, got '" + spec + "'");
      if (size->mp <= 0) throw std::runtime_error("--ref video size must be positive, got '" + spec + "'");
      mp_text = size->mp_text;
    }
    return {RefKind::video, path, 0, std::move(mp_text)};
  }
  if (has_ext(ext, {".wav", ".mp3", ".flac", ".ogg", ".m4a"})) {
    if (size) throw std::runtime_error("--ref audio does not take a :<size> suffix, got '" + spec + "'");
    return {RefKind::audio, path, 0, {}};
  }
  throw std::runtime_error(
      "unsupported --ref extension '" + ext + "' for '" + path_str +
      "' (supported: images .png .jpg .jpeg .webp .bmp; video .mp4 .mov .mkv .webm .avi; audio .wav .mp3 .flac .ogg .m4a)");
}

inline void apply_size_spec(const std::string& value, int& width, int& height, std::vector<std::string>& options,
                            const char* label = "--size") {
  const std::optional<SizeSpec> sz = parse_size(value);
  if (!sz) throw std::runtime_error(std::string(label) + " must be <float>mp or <int>x<int>, got '" + value + "'");
  if (!sz->is_wh) {
    if (sz->mp <= 0) throw std::runtime_error(std::string(label) + " megapixels must be positive, got '" + value + "'");
    width = height = 0;
    options.push_back("megapixels=" + sz->mp_text);
  } else {
    if (sz->w <= 0 || sz->h <= 0 || sz->w % 32 || sz->h % 32)
      throw std::runtime_error(std::string(label) + " dimensions must be positive multiples of 32, got '" + value + "'");
    width = sz->w, height = sz->h;
  }
}

inline std::string resolve_prompt_text(const std::string& value) {
  auto read_file = [](const std::filesystem::path& file) {
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) throw std::runtime_error("cannot read " + file.string() + " (directory)");
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read " + file.string());
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    const auto end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) text.clear();
    else text.erase(end + 1);
    return text;
  };
  if (!value.empty() && value.front() == '@') {
    if (value.size() == 1) throw std::runtime_error("--prompt '@' is missing a file path");
    return read_file(std::filesystem::path(value.substr(1)));
  }
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) return read_file(std::filesystem::path(value));
  return value;
}

inline bool is_image_output_ext(const std::filesystem::path& path) {
  return has_ext(ascii_lower(path.extension().string()), {".png", ".jpg", ".jpeg", ".webp"});
}

inline void write_output_media(const h3_outputs& outputs, const std::filesystem::path& path) {
  if (is_image_output_ext(path)) engine::write_image(outputs, path);
  else engine::write_clip(outputs, path);
}

inline h3_inputs build_inputs(const engine::Clip& clip, const std::vector<h3_picture>& sheet_views,
                              const std::string& prompt, bool has_external_audio, const engine::Pcm& sound,
                              int width, int height, int frames, std::uint64_t seed,
                              const std::string& prompt_neg = {}, float cfg_scale = 0.0f) {
  h3_inputs in{};
  if (!clip.frames.empty() && clip.count > 0) {
    in.guide = clip.frames.data();
    in.guide_frames = clip.count;
    in.guide_width = clip.width;
    in.guide_height = clip.height;
    in.guide_fps = 24.f;
  }
  if (!sheet_views.empty()) {
    in.sheet = sheet_views[0].rgb;
    in.sheet_width = sheet_views[0].width;
    in.sheet_height = sheet_views[0].height;
    in.sheets = sheet_views.data();
    in.sheet_count = int(sheet_views.size());
  }
  in.prompt = prompt.c_str();
  in.prompt_neg = prompt_neg.empty() ? nullptr : prompt_neg.c_str();
  in.cfg_scale = cfg_scale;
  const std::vector<float>& pcm = has_external_audio ? sound.samples : clip.audio;
  in.audio = pcm.empty() ? nullptr : pcm.data();
  in.audio_samples = int(pcm.size() / 2), in.audio_rate = has_external_audio ? sound.rate : clip.audio_rate, in.audio_channels = 2;
  in.width = width, in.height = height, in.frames = frames, in.seed = seed;
  return in;
}

inline OwnedOutput copy_output(const h3_outputs& out) {
  OwnedOutput owned;
  const std::size_t fbytes = std::size_t(out.frame_count) * out.width * out.height * 3;
  owned.frames.assign(out.frames, out.frames + fbytes);
  if (out.audio && out.audio_samples > 0)
    owned.audio.assign(out.audio, out.audio + std::size_t(out.audio_samples) * 2);
  owned.meta = out;
  return owned;
}

inline std::pair<std::string, int> parse_listen_addr(std::string_view spec) {
  if (spec.empty()) throw std::runtime_error("--listen is empty");
  std::string host = "127.0.0.1";
  std::string_view port_sv = spec;
  if (const std::size_t colon = spec.rfind(':'); colon != std::string_view::npos) {
    if (const std::string_view h = spec.substr(0, colon); !h.empty()) host = std::string(h);
    port_sv = spec.substr(colon + 1);
  }
  if (port_sv.empty()) throw std::runtime_error("--listen is missing a port in '" + std::string(spec) + "'");
  int port = 0;
  if (!read_integer(port_sv, port) || port <= 0 || port > 65535)
    throw std::runtime_error("--listen port must be in 1..65535, got '" + std::string(spec) + "'");
  return {host, port};
}

inline HttpRequest parse_http_request(std::string_view raw) {
  const std::size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string_view::npos) throw std::runtime_error("incomplete HTTP headers");
  const std::string_view head = raw.substr(0, hdr_end);
  const std::size_t line_end = head.find("\r\n");
  const std::string_view req_line = line_end == std::string_view::npos ? head : head.substr(0, line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 == sp1 + 1)
    throw std::runtime_error("malformed HTTP request line");

  HttpRequest req;
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (const std::size_t q = target.find('?'); q != std::string_view::npos) target = target.substr(0, q);
  req.path = std::string(target);

  for (std::size_t pos = line_end == std::string_view::npos ? head.size() : line_end + 2; pos < head.size();) {
    const std::size_t next = head.find("\r\n", pos);
    const std::string_view line = next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
    pos = next == std::string_view::npos ? head.size() : next + 2;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string name = ascii_lower(line.substr(0, colon));
    std::string_view val = line.substr(colon + 1);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
    if (name == "transfer-encoding") throw std::runtime_error("Transfer-Encoding is not supported; send Content-Length");
    if (name == "content-length") {
      if (!read_integer(val, req.content_length)) throw std::runtime_error("invalid Content-Length header");
      req.has_content_length = true;
    }
  }
  req.body = std::string(raw.substr(hdr_end + 4));
  return req;
}

inline RenderJob parse_render_json(std::string_view json_body) {
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_body);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("invalid JSON: ") + e.what());
  }
  if (!j.is_object()) throw std::runtime_error("render payload must be a JSON object");

  auto req_str = [&](const char* key, const char* desc) -> std::string {
    if (!j.contains(key) || !j[key].is_string() || j[key].get<std::string>().empty())
      throw std::runtime_error(std::string("render payload requires non-empty '") + key + "' " + desc);
    return j[key].get<std::string>();
  };
  auto opt_int = [&](const char* key, int& dst) {
    if (!j.contains(key) || j[key].is_null()) return;
    if (!j[key].is_number_integer()) throw std::runtime_error(std::string("'") + key + "' must be an integer");
    dst = j[key].get<int>();
  };
  auto read_str_array = [&](const char* key, std::vector<std::string>& dst, bool required) {
    if (!j.contains(key) || j[key].is_null()) {
      if (required) throw std::runtime_error(std::string("render payload requires non-empty '") + key + "' array");
      return;
    }
    if (!j[key].is_array() || (required && j[key].empty()))
      throw std::runtime_error(required ? std::string("render payload requires non-empty '") + key + "' array"
                                        : std::string("'") + key + "' must be an array of \"key=value\" strings");
    for (const auto& item : j[key]) {
      if (!item.is_string() || item.get<std::string>().empty())
        throw std::runtime_error(std::string("each entry in '") + key + "' must be a non-empty string");
      dst.push_back(item.get<std::string>());
    }
  };

  RenderJob job;
  read_str_array("refs", job.refs, false);
  job.prompt = req_str("prompt", "string");
  job.out = req_str("out", "path");
  if (j.contains("prompt_neg") && !j["prompt_neg"].is_null()) {
    if (!j["prompt_neg"].is_string()) throw std::runtime_error("'prompt_neg' must be a string");
    job.prompt_neg = j["prompt_neg"].get<std::string>();
  }
  if (j.contains("cfg") && !j["cfg"].is_null()) {
    if (!j["cfg"].is_number()) throw std::runtime_error("'cfg' must be a non-negative number");
    const double v = j["cfg"].get<double>();
    if (!std::isfinite(v) || v < 0.0) throw std::runtime_error("'cfg' must be finite and >= 0");
    job.cfg = static_cast<float>(v);
  }
  if (j.contains("sampler") && !j["sampler"].is_null()) {
    if (!j["sampler"].is_string() || j["sampler"].get<std::string>().empty())
      throw std::runtime_error("'sampler' must be a non-empty string (lcm|euler|piflow)");
    const std::string s = ascii_lower(j["sampler"].get<std::string>());
    if (s != "lcm" && s != "euler" && s != "piflow")
      throw std::runtime_error("'sampler' must be one of lcm, euler, or piflow, got '" + s + "'");
    job.sampler = s;
    job.options.push_back("sampler=" + job.sampler);
  }
  if (j.contains("dwd_adapter") && !j["dwd_adapter"].is_null()) {
    if (!j["dwd_adapter"].is_string()) throw std::runtime_error("'dwd_adapter' must be a path string");
    if (const std::string p = j["dwd_adapter"].get<std::string>(); !p.empty()) job.options.push_back("dwd_adapter=" + p);
  }
  if (j.contains("image_vae") && !j["image_vae"].is_null()) {
    if (!j["image_vae"].is_string()) throw std::runtime_error("'image_vae' must be \"auto\", \"off\", or a path string");
    if (const std::string p = j["image_vae"].get<std::string>(); !p.empty()) job.options.push_back("image_vae=" + p);
  }
  if (j.contains("size") && !j["size"].is_null()) {
    if (!j["size"].is_string()) throw std::runtime_error("'size' must be a string (e.g. \"0.92mp\" or \"736x1312\")");
    job.size = j["size"].get<std::string>();
  }
  opt_int("width", job.width);
  opt_int("height", job.height);
  opt_int("frames", job.frames);
  if (job.width < 0 || job.height < 0 || job.frames < 0)
    throw std::runtime_error("'width', 'height', and 'frames' must be non-negative");
  if (j.contains("seed") && !j["seed"].is_null()) {
    if (!j["seed"].is_number_unsigned() && !(j["seed"].is_number_integer() && j["seed"].get<std::int64_t>() >= 0))
      throw std::runtime_error("'seed' must be a non-negative integer");
    job.seed = j["seed"].get<std::uint64_t>();
  }
  if (j.contains("audio") && !j["audio"].is_null()) {
    if (!j["audio"].is_string()) throw std::runtime_error("'audio' must be a string (forced|generate|none)");
    job.audio = j["audio"].get<std::string>();
    if (!job.audio.empty() && !is_audio_mode_word(job.audio))
      throw std::runtime_error("'audio' must be forced, generate, or none, got '" + job.audio + "'");
  }
  if (j.contains("ref_mask") && !j["ref_mask"].is_null()) {
    if (!j["ref_mask"].is_string()) throw std::runtime_error("'ref_mask' must be a path string");
    if (const std::string m = j["ref_mask"].get<std::string>(); !m.empty()) job.options.push_back("ref_mask=" + m);
  }
  if (j.contains("vram_budget") && !j["vram_budget"].is_null()) {
    if (!j["vram_budget"].is_string()) throw std::runtime_error("'vram_budget' must be a string (e.g. \"8gb\", \"auto\")");
    if (const std::string v = j["vram_budget"].get<std::string>(); !v.empty()) job.options.push_back("vram_budget=" + v);
  }
  if (j.contains("window_frames") && !j["window_frames"].is_null()) {
    if (!j["window_frames"].is_number_integer()) throw std::runtime_error("'window_frames' must be an integer");
    job.options.push_back("window_frames=" + std::to_string(j["window_frames"].get<int>()));
  }
  if (j.contains("window_overlap") && !j["window_overlap"].is_null()) {
    if (!j["window_overlap"].is_number_integer()) throw std::runtime_error("'window_overlap' must be an integer");
    job.options.push_back("window_overlap=" + std::to_string(j["window_overlap"].get<int>()));
  }
  if (j.contains("window_rope") && !j["window_rope"].is_null()) {
    if (!j["window_rope"].is_string()) throw std::runtime_error("'window_rope' must be \"local\" or \"global\"");
    if (const std::string r = j["window_rope"].get<std::string>(); !r.empty()) job.options.push_back("window_rope=" + r);
  }
  read_str_array("options", job.options, false);
  return job;
}

int run_serve(const ServeConfig& cfg);

}  // namespace h3::cli
