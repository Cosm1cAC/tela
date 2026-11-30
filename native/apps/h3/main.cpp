// tela / h3: the Sfumato inference engine CLI (render, serve, doctor, quantize).
#include "core/log.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "engine/media.h"
#include "h3/engine.h"
#include "preview.h"
#include "serve.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;

namespace {

struct Cli {
  std::vector<fs::path> guides;
  std::vector<cli::SheetRef> sheets;
  fs::path audio, output;
  std::string prompt, prompt_neg, request;
  bool has_prompt = false;
  float cfg = 0.0f;
  std::uint64_t seed = 0;
  int width = 0, height = 0, frames = 0;
  std::vector<std::string> options;  // "key=value" for h3_open_ex
};

struct QuantizeCli {
  fs::path input, output;
  std::vector<std::string> options;
};

std::string usage_text() {
  return
      "usage: tela render [--ref <path>[:<size>] ...] --prompt <text|@file> [--prompt-neg <text|@file>] [--cfg <float>] [--sampler <lcm|euler|piflow>] [--size <0.92mp|WxH>] [--audio forced|generate|none] [--lora none|file[:s[:fold|branch|ref]]] [--ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]]] [--ref-mask <path>] [--dwd-adapter <path>] [--image-vae auto|off|path] [--frames n] [--seed n|-1] [-o out.mp4|out.png|folder/] [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela render --request request.safetensors -o latent.safetensors [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela serve [--models <dir>] [--checkpoint <file> | --preset <file>] [--port 8765 | --listen 127.0.0.1:8765] [--key value ...]\n"
      "       tela doctor [--json] [--device <n>] [--models <dir>]\n"
      "       tela quantize --in <checkpoint> -o <out.safetensors> [--lora ...] [--models <dir>] [--device <n>]\n"
      "       tela --version\n"
      "quant: repeatable --quant <part>=<type> (dit=bf16|int8|int4|w4a8, dense=bf16|f16|fp8|int8, sparse=fp8|int8, vae-enc=int8|fp16, vae-dec=int4|int8, text=int8|int4, audio=fp32)\n"
      "output: omit -o (or pass a folder) to auto-name inside $TELA_OUTPUT_DIR (default: ~/tela-output/)\n"
      "vram:  --vram-budget <auto|6gb|8gb|12gb|16gb|24gb|<MiB>mb|<GiB>gb> [--window-frames <0|n>] [--window-overlap <0|n>] [--window-rope local|global]\n"
      "hud:   --preview <auto|on|off> (default auto: live monochrome Sfumato preview HUD on TTY stderr)\n"
      "env:   H3_MODELS (default ~/ComfyUI/models if present), H3_CACHE (default ~/.cache/h3 for W4A4 auto-calibration)";
}

[[noreturn]] void usage(const std::string& problem) {
  throw std::runtime_error(problem + "\n" + usage_text());
}

template <class T>
T parse_flag_int(std::string_view flag, std::string_view value) {
  T out = 0;
  if (!cli::read_integer(value, out)) usage("--" + std::string(flag) + " must be a valid integer, got '" + std::string(value) + "'");
  return out;
}

float parse_flag_float(std::string_view flag, std::string_view value) {
  float out = 0.f;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    usage("--" + std::string(flag) + " must be a finite number, got '" + std::string(value) + "'");
  return out;
}

int requested_preview_mode(const std::vector<std::string>& options) {
  int mode = H3_PREVIEW_AUTO;
  for (const std::string& opt : options) {
    if (!opt.starts_with("preview=")) continue;
    const std::string val = cli::ascii_lower(opt.substr(8));
    if (val == "auto") mode = H3_PREVIEW_AUTO;
    else if (val.empty() || val == "on" || val == "1" || val == "true") mode = H3_PREVIEW_ON;
    else if (val == "off" || val == "0" || val == "false") mode = H3_PREVIEW_OFF;
  }
  return mode;
}

void apply_ref(Cli& cli, const std::string& spec) {
  const cli::ParsedRef ref = cli::parse_ref_spec(spec);
  if (ref.kind == cli::RefKind::image) {
    cli.sheets.push_back({ref.path, ref.mp});
  } else if (ref.kind == cli::RefKind::video) {
    cli.guides.push_back(ref.path);
    if (!ref.guide_mp_text.empty()) cli.options.push_back("guide_megapixels=" + ref.guide_mp_text);
  } else {
    cli.audio = ref.path;
  }
}

void push_engine_opt(std::vector<std::string>& opts, std::string key, const std::string& value) {
  std::replace(key.begin(), key.end(), '-', '_');
  opts.push_back(key + "=" + value);
}

// A flag takes the next word as its value unless that word is another flag; engine keys use underscores.
Cli parse(const std::vector<std::string>& args) {
  Cli cli;
  std::vector<fs::path> list;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string key = args[i];
    if (key == "-o") key = "--output";
    if (key.rfind("--", 0) != 0) usage("unexpected " + key);
    key = key.substr(2);
    const bool has_value = i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0 && args[i + 1] != "-o";
    const auto need_value = [&]() -> const std::string& {
      if (!has_value) usage("missing value for --" + key);
      return args[++i];
    };
    if (key == "ref") apply_ref(cli, need_value());
    else if (key == "prompt") { cli.prompt = cli::resolve_prompt_text(need_value()); cli.has_prompt = true; }
    else if (key == "prompt-neg" || key == "prompt_neg") cli.prompt_neg = cli::resolve_prompt_text(need_value());
    else if (key == "cfg" || key == "cfg-scale" || key == "cfg_scale") {
      cli.cfg = parse_flag_float(key, need_value());
      if (cli.cfg < 0.f) usage("--cfg must be 0 or more");
    } else if (key == "size") {
      try { cli::apply_size_spec(need_value(), cli.width, cli.height, cli.options); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (key == "guide") cli.guides.push_back(need_value());
    else if (key == "guides") list.push_back(need_value());
    else if (key == "sheet") cli.sheets.push_back({need_value(), 0});
    else if (key == "audio") {
      const std::string& val = need_value();
      if (cli::is_audio_mode_word(val)) cli.options.push_back("audio=" + cli::ascii_lower(val));
      else cli.audio = val;
    } else if (key == "output") cli.output = need_value();
    else if (key == "request") cli.request = need_value();
    else if (key == "seed") {
      const std::string& val = need_value();
      if (val == "-1" || val == "random") {
        std::random_device rd;
        cli.seed = (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
      } else {
        cli.seed = parse_flag_int<std::uint64_t>(key, val);
      }
    }
    else if (key == "width") cli.width = parse_flag_int<int>(key, need_value());
    else if (key == "height") cli.height = parse_flag_int<int>(key, need_value());
    else if (key == "frames") cli.frames = parse_flag_int<int>(key, need_value());
    else push_engine_opt(cli.options, key, has_value ? args[++i] : "on");
  }
  for (const fs::path& file : list) {
    std::ifstream in(file);
    if (!in) usage("cannot read " + file.string());
    for (std::string line; std::getline(in, line);)
      if (const auto first = line.find_first_not_of(" \t\r"); first != std::string::npos && line[first] != '#')
        cli.guides.push_back(line.substr(first, line.find_last_not_of(" \t\r") - first + 1));
  }
  if (cli.output.empty() && !cli.request.empty()) usage("-o is missing");
  return cli;
}

cli::ServeConfig parse_serve(const std::vector<std::string>& args) {
  cli::ServeConfig cfg;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string key = args[i];
    if (key.rfind("--", 0) != 0) usage("unexpected " + key);
    key = key.substr(2);
    const bool has_value = i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0;
    const auto need_value = [&]() -> const std::string& {
      if (!has_value) usage("missing value for --" + key);
      return args[++i];
    };
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, need_value());
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") {
      std::tie(cfg.host, cfg.port) = cli::parse_listen_addr(need_value());
    } else if (key == "device") {
      const std::string& val = need_value();
      cfg.device = parse_flag_int<int>(key, val);
      cfg.engine_options.push_back("device=" + val);
    } else {
      push_engine_opt(cfg.engine_options, key, has_value ? args[++i] : "on");
    }
  }
  return cfg;
}

QuantizeCli parse_quantize(const std::vector<std::string>& args) {
  QuantizeCli q;
  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string key = args[i];
    if (key == "-o") key = "--output";
    if (key.rfind("--", 0) != 0) usage("unexpected " + key);
    key = key.substr(2);
    const bool has_value = i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0 && args[i + 1] != "-o";
    const auto need_value = [&]() -> const std::string& {
      if (!has_value) usage("missing value for --" + key);
      return args[++i];
    };
    if (key == "in" || key == "checkpoint") {
      q.input = need_value();
      q.options.push_back("checkpoint=" + q.input.string());
    } else if (key == "output") {
      q.output = need_value();
    } else {
      push_engine_opt(q.options, key, has_value ? args[++i] : "on");
    }
  }
  if (q.input.empty()) usage("quantize: --in <checkpoint> is missing");
  if (q.output.empty()) usage("quantize: -o <out.safetensors> is missing");
  return q;
}

struct Engine {
  h3_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, h3_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& option : options) pairs.push_back(option.c_str());
    handle = h3_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(h3_error(nullptr));
  }
  ~Engine() { h3_close(handle); }
  Engine(const Engine&) = delete;
  h3_outputs render(const h3_inputs& inputs) const {
    h3_outputs outputs{};
    if (h3_render(handle, &inputs, &outputs)) throw std::runtime_error(h3_error(handle));
    return outputs;
  }
};

struct ScopedPreview {
  h3_engine* handle = nullptr;
  std::unique_ptr<cli::PreviewHud> hud;
  ScopedPreview(h3_engine* h, const std::string& output_name) : handle(h) {
    if (cli::is_preview_enabled(h3_preview_mode(h), 2)) {
      hud = std::make_unique<cli::PreviewHud>(output_name);
      h3_set_progress(h, cli::PreviewHud::callback, hud.get());
    }
  }
  ~ScopedPreview() {
    if (hud) {
      h3_set_progress(handle, nullptr, nullptr);
      hud->finish();
    }
  }
  bool is_active() const { return hud != nullptr; }
};

void render_request(const Cli& cli) {
  const Safetensors request(cli.request);
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  const bool want_preview = cli::is_preview_enabled(requested_preview_mode(cli.options), 2);
  std::unique_ptr<cli::PreviewHud> open_hud;
  if (want_preview) open_hud = std::make_unique<cli::PreviewHud>(cli.output.filename().string());
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  h3_inputs inputs{};
  inputs.request = cli.request.c_str();
  h3_outputs out{};
  if (open_hud) {
    out = engine.render(inputs);
    h3_set_progress(engine.handle, nullptr, nullptr);
    open_hud->finish();
  } else {
    ScopedPreview preview(engine.handle, cli.output.filename().string());
    out = engine.render(inputs);
  }
  const std::vector<std::int64_t> shape = {24, scalar("video_t"), scalar("video_h"), scalar("video_w")};
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)};
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}});
}

fs::path default_output_dir() {
  if (const char* env = std::getenv("TELA_OUTPUT_DIR"); env && *env) return fs::path(env);
  const fs::path home = os::home_dir();
  return home.empty() ? fs::path("tela-output") : (home / "tela-output");
}

std::string timestamp_stem(std::uint64_t seed) {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
#if defined(_WIN32)
  localtime_s(&tm_buf, &now);
#else
  localtime_r(&now, &tm_buf);
#endif
  char buf[32]{};
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
  return std::string("tela_") + buf + "_s" + std::to_string(seed);
}

std::vector<fs::path> outputs_of(const Cli& cli) {
  const fs::path out = cli.output.empty() ? default_output_dir() : cli.output;
  if (cli.guides.size() <= 1) {
    const std::string raw = out.string();
    const bool trailing_sep = !raw.empty() && (raw.back() == '/' || raw.back() == '\\');
    const bool treat_as_dir = cli.output.empty() || trailing_sep || fs::is_directory(out) || !out.has_extension();
    if (treat_as_dir) {
      fs::create_directories(out);
      const char* ext = (cli.frames == 1) ? ".png" : ".mp4";
      return {out / (timestamp_stem(cli.seed) + ext)};
    }
    if (const fs::path parent = out.parent_path(); !parent.empty()) fs::create_directories(parent);
    return {out};
  }
  std::vector<fs::path> files;
  std::set<std::string> stems;
  for (const fs::path& guide : cli.guides) {
    if (!stems.insert(guide.stem().string()).second)
      throw std::runtime_error("two guides are named " + guide.stem().string() + ": a batch names its files after them");
    files.push_back(out / (guide.stem().string() + ".mp4"));
  }
  fs::create_directories(out);
  return files;
}

void render_clips(const Cli& cli) {
  if (!cli.has_prompt || cli.prompt.empty()) usage("--prompt is missing");
  for (const fs::path& guide : cli.guides)
    if (!fs::exists(guide)) throw std::runtime_error("no such guide " + guide.string());
  for (const cli::SheetRef& s : cli.sheets)
    if (!fs::exists(s.path)) throw std::runtime_error("no such reference image " + s.path.string());
  if (!cli.audio.empty() && !fs::exists(cli.audio))
    throw std::runtime_error("no such audio " + cli.audio.string());
  const std::vector<fs::path> files = outputs_of(cli);
  const std::size_t run_count = std::max<std::size_t>(1, cli.guides.size());

  // Overlap initial ffmpeg reads with DiT weight loading, and overlap clip i+1 read + clip i encode with GPU render.
  struct InitialMedia {
    std::vector<engine::Picture> sheets;
    engine::Pcm sound;
    engine::Clip first_clip;
  };
  auto init_fut = std::async(std::launch::async, [&] {
    InitialMedia m;
    m.sheets.reserve(cli.sheets.size());
    for (const cli::SheetRef& s : cli.sheets) m.sheets.push_back(engine::read_picture(s.path));
    if (!cli.audio.empty()) m.sound = engine::read_pcm(cli.audio);
    if (!cli.guides.empty()) m.first_clip = engine::read_clip(cli.guides[0]);
    return m;
  });

  // [Agent] When live preview HUD is enabled, attach it before h3_open_ex so H3_STAGE_CALIBRATE renders the smooth
  // monochrome Sfumato calibration bar and seamlessly transitions into encode -> sample -> decode.
  const bool want_open_hud = cli::is_preview_enabled(requested_preview_mode(cli.options), 2);
  std::unique_ptr<cli::PreviewHud> shared_hud;
  if (want_open_hud) shared_hud = std::make_unique<cli::PreviewHud>(files[0].filename().string());

  const Engine engine(cli.options, shared_hud ? cli::PreviewHud::callback : nullptr, shared_hud.get());
  InitialMedia init = init_fut.get();
  std::vector<h3_picture> sheet_views;
  sheet_views.reserve(cli.sheets.size());
  for (std::size_t i = 0; i < cli.sheets.size(); ++i)
    sheet_views.push_back({init.sheets[i].rgb.data(), init.sheets[i].width, init.sheets[i].height, cli.sheets[i].mp});

  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };

  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      const engine::Clip clip = (i == 0) ? std::move(init.first_clip) : next_clip_fut.get();
      if (i + 1 < cli.guides.size()) {
        const fs::path next_guide = cli.guides[i + 1];
        next_clip_fut = std::async(std::launch::async, [next_guide] { return engine::read_clip(next_guide); });
      }
      int eff_frames = cli.frames;
      if (eff_frames == 0 && cli::is_image_output_ext(files[i])) eff_frames = 1;
      const h3_inputs inputs = cli::build_inputs(clip, sheet_views, cli.prompt, !cli.audio.empty(), init.sound,
                                                 cli.width, cli.height, eff_frames, cli.seed, cli.prompt_neg, cli.cfg);
      h3_outputs out{};
      bool had_preview = false;
      if (i == 0 && shared_hud) {
        had_preview = true;
        shared_hud->set_output_name(files[i].filename().string());
        out = engine.render(inputs);
        h3_set_progress(engine.handle, nullptr, nullptr);
        shared_hud->finish();
        shared_hud.reset();
      } else {
        ScopedPreview preview(engine.handle, files[i].filename().string());
        had_preview = preview.is_active();
        out = engine.render(inputs);
      }
      flush_write();
      if (files[i].has_parent_path()) fs::create_directories(files[i].parent_path());
      if (i + 1 < run_count) {
        auto owned = std::make_shared<cli::OwnedOutput>(cli::copy_output(out));
        const fs::path dst = files[i];
        pending_write = std::async(std::launch::async, [owned, dst] { cli::write_output_media(owned->view(), dst); });
      } else {
        cli::write_output_media(out, files[i]);
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = i < cli.guides.size() ? cli.guides[i].string() : "none";
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + files[i].string() + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      }
    }
    flush_write();
  } catch (...) {
    if (shared_hud) {
      h3_set_progress(engine.handle, nullptr, nullptr);
      shared_hud->finish();
    }
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

int run_quantize(const QuantizeCli& q) {
  std::vector<const char*> ptrs;
  ptrs.reserve(q.options.size());
  for (const std::string& o : q.options) ptrs.push_back(o.c_str());
  const bool want_hud = cli::is_preview_enabled(requested_preview_mode(q.options), 2);
  std::unique_ptr<cli::PreviewHud> hud;
  if (want_hud) hud = std::make_unique<cli::PreviewHud>(q.output.filename().string());
  const std::string out_str = q.output.string();
  const int rc = h3_quantize_checkpoint(ptrs.data(), int(ptrs.size()), out_str.c_str(),
                                        hud ? cli::PreviewHud::callback : nullptr, hud.get());
  if (hud) hud->finish();
  if (rc != 0) throw std::runtime_error(h3_error(nullptr));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  cli::install_cli_signal_handlers();
  try {
    if (argc < 2) usage("the command is `render`, `serve`, `doctor`, or `quantize`");
    const std::string cmd(argv[1]);
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela 0.1.0 (abi v%u)\n", h3_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela 0.1.0 (abi v%u)\n%s\n", h3_abi_version(), usage_text().c_str());
      return 0;
    }
    const std::vector<std::string> rest(argv + 2, argv + argc);
    if (cmd == "render") {
      const Cli cli = parse(rest);
      if (cli.request.empty()) render_clips(cli);
      else render_request(cli);
      return 0;
    }
    if (cmd == "serve") return cli::run_serve(parse_serve(rest));
    if (cmd == "doctor") return cli::run_doctor(rest);
    if (cmd == "quantize") return run_quantize(parse_quantize(rest));
    usage("the command is `render`, `serve`, `doctor`, or `quantize`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}
