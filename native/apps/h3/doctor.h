// `tela doctor`: 1-second monochrome Sfumato environment diagnostic (GPU, VRAM, resident blocks, models, W4A4 cache, ffmpeg).
#pragma once

#include "core/os.h"
#include "engine/banner.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "h3/engine.h"
#include "kernels/linear/calibrate_int4.h"
#include "serve.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace h3::cli {

struct DoctorFileEntry {
  std::string name;
  std::string tag;  // e.g. "W4A4", "INT8", "BF16"
  std::uint64_t bytes = 0;
};

struct DoctorReport {
  bool cuda_ok = false;
  int device = 0;
  std::string gpu_name;
  int cc = 0;
  std::string support_status = "unknown";
  int driver_version = 0;
  int runtime_version = 0;
  std::uint64_t vram_free_bytes = 0;
  std::uint64_t vram_total_bytes = 0;
  std::array<std::pair<int, int>, 5> resident_by_gb = {{{6, 0}, {8, 0}, {12, 0}, {16, 0}, {24, 0}}};

  std::uint64_t ram_total_bytes = 0;
  std::uint64_t ram_avail_bytes = 0;

  bool ffmpeg_ok = false;
  std::string ffmpeg_version;
  bool ffprobe_ok = false;

  std::filesystem::path models_dir;
  std::vector<DoctorFileEntry> checkpoints;
  bool has_text_encoder = false;
  bool has_video_vae_enc = false;
  bool has_video_vae_dec = false;
  std::string video_vae_dec_file;
  std::string image_vae_file;
  bool has_audio_vae = false;

  std::filesystem::path preset_path;
  std::filesystem::path act_scales_path;
  std::filesystem::path cache_dir;
  bool cache_writable = false;
  std::vector<DoctorFileEntry> cache_keys;

  bool is_healthy() const {
    return cuda_ok && ffmpeg_ok && !models_dir.empty() && !checkpoints.empty();
  }
};

// Matches weights.cpp pick_resident_blocks math for W4A4 DiT (50 blocks x ~212 MiB; refiner pinned on <= 16 GB).
inline int estimate_resident_blocks(int budget_gb) {
  constexpr std::int64_t mib = 1024ll * 1024ll;
  constexpr std::int64_t ctx_overhead = 450ll * mib;
  constexpr std::int64_t block_bytes = 212ll * mib;
  const std::int64_t total = std::int64_t(budget_gb) * 1024ll * mib;
  const std::int64_t eff = total - ctx_overhead;
  const std::int64_t non_block = (budget_gb <= 16) ? (350ll * mib) : (1820ll * mib);
  const std::int64_t full_reserve = (budget_gb <= 18) ? (3277ll * mib) : (1536ll * mib);
  if (non_block + 50ll * block_bytes + full_reserve <= eff) return 50;
  const std::int64_t stream_reserve = full_reserve + 2ll * block_bytes;
  const std::int64_t avail = eff - non_block - stream_reserve;
  if (avail <= 0) return 0;
  return int(std::clamp<std::int64_t>(avail / block_bytes, 0, 50));
}

inline std::string probe_command_line(const char* cmd) {
  std::FILE* fp = os::popen_cmd(cmd, "r");
  if (!fp) return {};
  char buf[256] = {};
  std::string line;
  if (std::fgets(buf, sizeof(buf), fp)) {
    line = buf;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  }
  const int rc = os::pclose_cmd(fp);
  return rc == 0 ? line : std::string{};
}

inline bool is_dir_writable(const std::filesystem::path& dir) {
  std::error_code ec;
  const auto probe = dir / (".tela_probe_" + std::to_string(os::process_id()));
  if (std::ofstream out(probe, std::ios::binary); out.is_open()) {
    out.close();
    std::filesystem::remove(probe, ec);
    return true;
  }
  return false;
}

inline std::filesystem::path doctor_models_dir(const std::filesystem::path& explicit_dir) {
  namespace fs = std::filesystem;
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::string env = os::env_var("H3_MODELS"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) {
    const fs::path comfy = home / "ComfyUI" / "models";
    std::error_code ec;
    if (fs::is_directory(comfy, ec)) return comfy;
  }
  return {};
}

inline std::filesystem::path doctor_cache_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = os::env_var("H3_CACHE"); !env.empty()) return fs::path(env) / "w4a4";
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "h3" / "w4a4";
  return fs::temp_directory_path() / "h3" / "w4a4";
}

inline std::string checkpoint_tag(std::string_view filename) {
  const std::string low = ascii_lower(filename);
  if (low.find("w4a4") != std::string::npos) return "W4A4";
  if (low.find("w4a8") != std::string::npos) return "W4A8";
  if (low.find("int8") != std::string::npos) return "INT8";
  if (low.find("fp8") != std::string::npos) return "FP8";
  return "BF16";
}

inline DoctorReport collect_doctor_report(int device = 0, const std::filesystem::path& models_override = {}) {
  namespace fs = std::filesystem;
  DoctorReport r;
  r.device = device;
  for (auto& [gb, blocks] : r.resident_by_gb) blocks = estimate_resident_blocks(gb);

  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && device >= 0 && device < count) {
    if (cudaSetDevice(device) == cudaSuccess) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        r.cuda_ok = true;
        r.gpu_name = prop.name;
        if (r.gpu_name.starts_with("NVIDIA GeForce ")) r.gpu_name.erase(0, 15);
        r.cc = prop.major * 10 + prop.minor;
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          r.vram_free_bytes = free_b;
          r.vram_total_bytes = total_b;
        }
        (void)cudaDriverGetVersion(&r.driver_version);
        (void)cudaRuntimeGetVersion(&r.runtime_version);
        const gpu::Profile prof = gpu::pick(gpu::read(device), {});
        r.support_status = prof.support == gpu::Support::tested ? "supported" : "untested";
      }
    }
  }

  r.ram_total_bytes = os::host_mem_total_bytes();
  r.ram_avail_bytes = os::host_mem_available_bytes();

  r.ffmpeg_version = probe_command_line("ffmpeg -version 2>&1");
  r.ffmpeg_ok = !r.ffmpeg_version.empty();
  r.ffprobe_ok = !probe_command_line("ffprobe -version 2>&1").empty();

  r.preset_path = engine::find_default_preset(os::executable_dir());
  try { r.act_scales_path = linear::int4::find_act_scales({}); } catch (...) {}

  r.models_dir = doctor_models_dir(models_override);
  if (!r.models_dir.empty()) {
    std::error_code ec;
    const fs::path dm = r.models_dir / "diffusion_models";
    if (fs::is_directory(dm, ec)) {
      for (const auto& entry : fs::directory_iterator(dm, ec)) {
        std::error_code f_ec;
        if (!fs::is_regular_file(entry.path(), f_ec)) continue;
        const std::string name = entry.path().filename().string();
        const std::string low = ascii_lower(name);
        if (!low.ends_with(".safetensors") || low.find("h3") == std::string::npos) continue;
        const auto sz = fs::file_size(entry.path(), f_ec);
        r.checkpoints.push_back({name, checkpoint_tag(name), f_ec ? 0ull : std::uint64_t(sz)});
      }
      std::sort(r.checkpoints.begin(), r.checkpoints.end(),
                [](const DoctorFileEntry& a, const DoctorFileEntry& b) { return a.name < b.name; });
    }
    const engine::Options def{};
    r.has_text_encoder = fs::is_regular_file(r.models_dir / "text_encoders" / def.text_encoder, ec);
    r.has_video_vae_enc = fs::is_regular_file(r.models_dir / "vae" / def.video_vae, ec);
    r.has_video_vae_dec = fs::is_regular_file(r.models_dir / "vae" / def.video_vae_decode, ec);
    if (r.has_video_vae_dec) r.video_vae_dec_file = def.video_vae_decode.filename().string();
    if (const fs::path img_vae = engine::find_default_image_vae(r.models_dir); !img_vae.empty())
      r.image_vae_file = img_vae.filename().string();
    r.has_audio_vae = fs::is_regular_file(r.models_dir / "vae" / def.audio_vae, ec);
  }

  r.cache_dir = doctor_cache_dir();
  {
    std::error_code ec;
    if (fs::is_directory(r.cache_dir, ec)) {
      r.cache_writable = is_dir_writable(r.cache_dir);
      for (const auto& entry : fs::directory_iterator(r.cache_dir, ec)) {
        std::error_code f_ec;
        if (!fs::is_regular_file(entry.path(), f_ec)) continue;
        const std::string name = entry.path().filename().string();
        if (!name.ends_with(".safetensors")) continue;
        const auto sz = fs::file_size(entry.path(), f_ec);
        r.cache_keys.push_back({entry.path().stem().string(), "W4A4", f_ec ? 0ull : std::uint64_t(sz)});
      }
      std::sort(r.cache_keys.begin(), r.cache_keys.end(),
                [](const DoctorFileEntry& a, const DoctorFileEntry& b) { return a.name < b.name; });
    } else if (r.cache_dir.has_parent_path()) {
      fs::path probe = r.cache_dir.parent_path();
      while (!probe.empty() && !fs::exists(probe, ec) && probe != probe.parent_path()) probe = probe.parent_path();
      r.cache_writable = !probe.empty() && is_dir_writable(probe);
    }
  }
  return r;
}

inline nlohmann::json doctor_to_json(const DoctorReport& r) {
  nlohmann::json res_map = nlohmann::json::object();
  for (const auto& [gb, blks] : r.resident_by_gb) res_map[std::to_string(gb) + "gb"] = blks;
  nlohmann::json ckpts = nlohmann::json::array();
  for (const auto& c : r.checkpoints) ckpts.push_back({{"name", c.name}, {"format", c.tag}, {"bytes", c.bytes}});
  nlohmann::json keys = nlohmann::json::array();
  for (const auto& k : r.cache_keys) keys.push_back({{"key", k.name}, {"bytes", k.bytes}});
  return nlohmann::json{
      {"ok", r.is_healthy()},
      {"abi_version", h3_abi_version()},
      {"gpu", {{"ok", r.cuda_ok},
               {"device", r.device},
               {"name", r.gpu_name},
               {"cc", r.cc},
               {"support", r.support_status},
               {"vram_free_mb", r.vram_free_bytes >> 20},
               {"vram_total_mb", r.vram_total_bytes >> 20},
               {"driver_version", r.driver_version},
               {"runtime_version", r.runtime_version},
               {"max_resident_blocks", res_map}}},
      {"host", {{"ram_total_mb", r.ram_total_bytes >> 20}, {"ram_avail_mb", r.ram_avail_bytes >> 20}}},
      {"media", {{"ffmpeg", r.ffmpeg_ok}, {"ffprobe", r.ffprobe_ok}, {"version", r.ffmpeg_version}}},
      {"assets", {{"default_preset", r.preset_path.string()}, {"act_scales", r.act_scales_path.string()}}},
      {"models", {{"dir", r.models_dir.string()},
                  {"checkpoints", ckpts},
                  {"text_encoder", r.has_text_encoder},
                  {"video_vae_enc", r.has_video_vae_enc},
                  {"video_vae_dec", r.has_video_vae_dec},
                  {"video_vae_dec_file", r.video_vae_dec_file},
                  {"image_vae", r.image_vae_file},
                  {"audio_vae", r.has_audio_vae}}},
      {"cache", {{"dir", r.cache_dir.string()}, {"writable", r.cache_writable}, {"keys", keys}}},
  };
}

inline std::string format_doctor_text(const DoctorReport& r, bool is_colour) {
  constexpr std::string_view c_s500 = "\x1b[38;2;132;127;122m";
  constexpr std::string_view c_s400 = "\x1b[38;2;163;157;152m";
  constexpr std::string_view c_s300 = "\x1b[38;2;200;195;189m";
  constexpr std::string_view c_bone = "\x1b[38;2;244;239;231m";
  constexpr std::string_view c_bold = "\x1b[1;38;2;244;239;231m";
  constexpr std::string_view c_rst = "\x1b[0m";
  const std::string_view sep = is_colour ? " \xc2\xb7 " : " | ";
  const std::string mark = is_colour
                               ? std::format("  {}\xe2\x96\x91{}\xe2\x96\x92{}\xe2\x96\x93{}\xe2\x96\x88{}  ",
                                             c_s500, c_s400, c_s300, c_bone, c_rst)
                               : std::string("  .:=#  ");
  constexpr std::string_view blank = "        ";

  auto fmt_gb = [](std::uint64_t b) { return std::format("{:.1f} GB", double(b) / (1024.0 * 1024.0 * 1024.0)); };
  auto row = [&](int idx, std::string_view label, const std::string& value) {
    const std::string_view g = (idx < 4) ? std::string_view(mark) : blank;
    if (is_colour) return std::format("{}{}{:<10}{}  {}{}{}\n", g, c_s500, label, c_rst, c_bone, value, c_rst);
    return std::format("{}{:<10}  {}\n", g, label, value);
  };

  std::string out;
  if (is_colour) {
    out += std::format("{}{}sfumato \xc2\xb7 tela doctor{}  {}v0.1.0 (abi v{}){}\n",
                       mark, c_bold, c_rst, c_s400, h3_abi_version(), c_rst);
  } else {
    out += std::format("{}sfumato - tela doctor  v0.1.0 (abi v{})\n", mark, h3_abi_version());
  }

  const std::string gpu_str =
      r.cuda_ok ? std::format("{} (sm_{}){}{} / {} free{}{}",
                              r.gpu_name, r.cc, sep, fmt_gb(r.vram_free_bytes), fmt_gb(r.vram_total_bytes), sep,
                              r.support_status)
                : std::string("not detected (CUDA device unavailable)");
  out += row(1, "gpu", gpu_str);

  std::string res_str;
  for (std::size_t i = 0; i < r.resident_by_gb.size(); ++i) {
    if (i > 0) res_str += sep;
    res_str += std::format("{}GB {}/50", r.resident_by_gb[i].first, r.resident_by_gb[i].second);
  }
  out += row(2, "residency", res_str);

  const std::string host_str =
      r.ram_total_bytes > 0 ? std::format("{} / {} free RAM", fmt_gb(r.ram_avail_bytes), fmt_gb(r.ram_total_bytes))
                            : std::string("unknown");
  out += row(3, "host", host_str);

  const std::string models_str =
      r.models_dir.empty()
          ? std::string("not found (set H3_MODELS or pass --models <dir>)")
          : std::format("{}{}{} H3 checkpoints{}text={} vae_enc={} vae_dec={} image_vae={} audio={}",
                        r.models_dir.string(), sep, r.checkpoints.size(), sep,
                        r.has_text_encoder ? "ok" : "missing", r.has_video_vae_enc ? "ok" : "missing",
                        r.has_video_vae_dec ? (r.video_vae_dec_file.empty() ? "ok" : r.video_vae_dec_file) : "missing",
                        r.image_vae_file.empty() ? "none" : r.image_vae_file,
                        r.has_audio_vae ? "ok" : "missing");
  out += row(4, "models", models_str);

  if (!r.checkpoints.empty()) {
    std::string ckpt_list;
    const std::size_t show = std::min<std::size_t>(r.checkpoints.size(), 4);
    for (std::size_t i = 0; i < show; ++i) {
      if (i > 0) ckpt_list += sep;
      ckpt_list += std::format("{} [{} {}]", r.checkpoints[i].name, r.checkpoints[i].tag, fmt_gb(r.checkpoints[i].bytes));
    }
    if (r.checkpoints.size() > show) ckpt_list += std::format(" (+{} more)", r.checkpoints.size() - show);
    out += row(5, "weights", ckpt_list);
  }

  std::uint64_t cache_bytes = 0;
  for (const auto& k : r.cache_keys) cache_bytes += k.bytes;
  std::string cache_str = std::format("{}{}{}{}{} keys ({})", r.cache_dir.string(), sep,
                                      r.cache_writable ? "writable" : "read-only", sep, r.cache_keys.size(), fmt_gb(cache_bytes));
  if (!r.cache_keys.empty()) {
    cache_str += " [";
    const std::size_t show = std::min<std::size_t>(r.cache_keys.size(), 3);
    for (std::size_t i = 0; i < show; ++i) {
      if (i > 0) cache_str += ", ";
      cache_str += r.cache_keys[i].name;
    }
    if (r.cache_keys.size() > show) cache_str += ", ...";
    cache_str += "]";
  }
  out += row(6, "w4a4 cache", cache_str);

  const std::string preset_str = r.preset_path.empty() ? "none" : r.preset_path.string();
  const std::string scales_str = r.act_scales_path.empty() ? "missing" : r.act_scales_path.filename().string();
  out += row(7, "assets", std::format("preset={}{}act_scales={}", preset_str, sep, scales_str));

  const std::string ff_short = r.ffmpeg_ok ? r.ffmpeg_version.substr(0, r.ffmpeg_version.find(" Copyright")) : "missing";
  out += row(8, "media", std::format("ffmpeg={} ({}ffprobe={})", r.ffmpeg_ok ? "ok" : "missing",
                                     r.ffmpeg_ok ? ff_short + std::string(sep) : std::string{},
                                     r.ffprobe_ok ? "ok" : "missing"));
  return out;
}

inline int run_doctor(const std::vector<std::string>& args) {
  bool as_json = false;
  int device = 0;
  std::filesystem::path models_dir;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--json") {
      as_json = true;
    } else if (args[i] == "--device" && i + 1 < args.size()) {
      if (!read_integer(args[++i], device) || device < 0)
        throw std::runtime_error("doctor: --device must be a non-negative integer");
    } else if (args[i] == "--models" && i + 1 < args.size()) {
      models_dir = args[++i];
    } else {
      throw std::runtime_error("doctor: unknown flag '" + args[i] + "' (supported: --json, --device <n>, --models <dir>)");
    }
  }
  const DoctorReport report = collect_doctor_report(device, models_dir);
  if (as_json) {
    const std::string s = doctor_to_json(report).dump(2) + "\n";
    std::fwrite(s.data(), 1, s.size(), stdout);
  } else {
    const std::string s = format_doctor_text(report, engine::has_colour(1));
    std::fwrite(s.data(), 1, s.size(), stdout);
  }
  return report.is_healthy() ? 0 : 1;
}

}  // namespace h3::cli
