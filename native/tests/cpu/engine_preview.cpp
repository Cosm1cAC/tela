// CPU unit tests for CLI live first-frame preview HUD (--preview on|off|auto, 3x24 latent-to-RGB matrix,
// bilinear resize & aspect grid, half-block TrueColor ANSI encoder, Sfumato bar, and 5-line monochrome HUD).
#include "check.h"
#include "engine/options.h"
#include "preview.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::require;

namespace {

engine::Options parse_opts(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

std::string strip_ansi(const std::string& text) {
  return std::regex_replace(text, std::regex("\x1b\\[[0-9;?]*[A-Za-z]"), "");
}

int utf8_cols(std::string_view text) {
  int cols = 0;
  for (std::size_t i = 0; i < text.size();) {
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    if ((lead & 0xE0) == 0xC0) i += 2;
    else if ((lead & 0xF0) == 0xE0) i += 3;
    else if ((lead & 0xF8) == 0xF0) i += 4;
    else ++i;
    ++cols;
  }
  return cols;
}

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) {
      lines.push_back(text.substr(pos));
      break;
    }
    lines.push_back(text.substr(pos, nl - pos));
    pos = nl + 1;
  }
  return lines;
}

void test_preview_option_and_tty() {
  const engine::Options def{};
  require(def.preview == engine::PreviewMode::auto_, "default preview must be auto");
  require(parse_opts({"preview=on"}).preview == engine::PreviewMode::on, "preview=on");
  require(parse_opts({"preview=ON"}).preview == engine::PreviewMode::on, "preview=ON");
  require(parse_opts({"preview=1"}).preview == engine::PreviewMode::on, "preview=1");
  require(parse_opts({"preview=off"}).preview == engine::PreviewMode::off, "preview=off");
  require(parse_opts({"preview=0"}).preview == engine::PreviewMode::off, "preview=0");
  require(parse_opts({"preview=auto"}, parse_opts({"preview=on"})).preview == engine::PreviewMode::auto_, "preview=auto");

  const std::string bad = check::error_of([] { (void)parse_opts({"preview=bogus"}); });
  require(bad.find("preview") != std::string::npos, "bad preview must name option: " + bad);

  // Mode resolution (0=auto, 1=on, 2=off)
  require(cli::is_preview_enabled(0, true, "xterm-256color"), "auto on TTY -> enabled");
  require(!cli::is_preview_enabled(0, false, "xterm-256color"), "auto on pipe -> disabled");
  require(!cli::is_preview_enabled(0, true, "dumb"), "auto on TERM=dumb -> disabled");
  require(cli::is_preview_enabled(1, false, "dumb"), "on forced even when piped/dumb");
  require(!cli::is_preview_enabled(2, true, "xterm-256color"), "off forced even on TTY");

  int pipe_fds[2];
  require(::pipe(pipe_fds) == 0, "pipe");
  require(!cli::is_preview_enabled(0, pipe_fds[1]), "auto on real pipe fd -> disabled");
  require(cli::is_preview_enabled(1, pipe_fds[1]), "on on real pipe fd -> enabled");
  ::close(pipe_fds[0]);
  ::close(pipe_fds[1]);
}

void test_latent_to_rgb_matrix() {
  constexpr int H = 4, W = 5, HW = H * W;
  std::vector<float> z0(std::size_t(24) * HW, 0.0f);
  std::vector<std::uint8_t> rgb(std::size_t(HW) * 3, 0);

  // Zero latent -> exact rounded bias (+145.88, +138.97, +130.38 -> 146, 139, 130)
  cli::project_latent_rgb(z0.data(), H, W, rgb.data());
  for (int i = 0; i < HW; ++i) {
    require(rgb[i * 3 + 0] == 146 && rgb[i * 3 + 1] == 139 && rgb[i * 3 + 2] == 130,
            "zero latent must match rounded kLatentToRgbBias");
  }

  // Deterministic multi-channel latent covering all 24 channels + clamping extremes vs FP64 oracle
  for (int c = 0; c < 24; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const int idx = y * W + x;
        float val = std::sin(float(c * 13 + idx * 7)) * 2.2f;
        if (idx == 0) val = (c == 2) ? 8.0f : 0.0f;    // force >255 saturation
        if (idx == 1) val = (c == 2) ? -8.0f : 0.0f;   // force <0 clamping
        z0[std::size_t(c) * HW + idx] = val;
      }
    }
  }
  cli::project_latent_rgb(z0.data(), H, W, rgb.data());

  // Independent FP64 oracle verification
  for (int idx = 0; idx < HW; ++idx) {
    for (int ch = 0; ch < 3; ++ch) {
      double acc = double(cli::kLatentToRgbBias[ch]);
      for (int c = 0; c < 24; ++c) acc += double(cli::kLatentToRgb[ch][c]) * double(z0[std::size_t(c) * HW + idx]);
      const auto expected = static_cast<std::uint8_t>(std::clamp(acc, 0.0, 255.0) + 0.5);
      require(rgb[idx * 3 + ch] == expected, "3x24 projection mismatch at idx=" + std::to_string(idx));
    }
  }
  require(rgb[0] == 255 && rgb[1] == 255 && rgb[2] == 255, "upper saturation clamp");
  require(rgb[3] == 0 && rgb[4] == 0 && rgb[5] == 0, "lower zero clamp");
}

void test_grid_and_resize() {
  const cli::PreviewGrid portrait = cli::preview_grid(46, 82, 120);
  require(portrait.rows >= 12 && portrait.rows <= 16, "portrait rows in [12, 16]");
  require(portrait.cols >= 16 && portrait.cols <= 40, "portrait cols in [16, 40]");
  const double p_ratio = double(portrait.px_w()) / double(portrait.px_h());
  require(std::abs(p_ratio - (46.0 / 82.0)) < 0.04, "portrait aspect preserved");

  const cli::PreviewGrid landscape = cli::preview_grid(82, 46, 120);
  require(landscape.rows >= 12 && landscape.rows <= 16 && landscape.cols == 40, "landscape clamped to 40 cols");

  const cli::PreviewGrid narrow = cli::preview_grid(82, 46, 74);
  require(narrow.cols + 2 + 56 <= 74, "narrow terminal shrinks preview to prevent wrap");

  // Bilinear resize preserves constant image and interpolates midpoint
  std::vector<std::uint8_t> src = {
      0, 100, 200,  200, 100, 0,
      0, 100, 200,  200, 100, 0,
  };
  std::vector<std::uint8_t> dst(3, 0);
  cli::resize_rgb(src.data(), 2, 2, dst.data(), 1, 1);
  require(dst[0] == 100 && dst[1] == 100 && dst[2] == 100, "bilinear midpoint exact");
}

void test_halfblock_ansi() {
  // 2x2 RGB24 image: top row (10,20,30), (40,50,60); bottom row (70,80,90), (100,110,120)
  const std::vector<std::uint8_t> rgb = {
      10, 20, 30,   40, 50, 60,
      70, 80, 90,   100, 110, 120,
  };
  std::string out;
  cli::encode_halfblock_row(rgb.data(), 2, 0, 1, out);
  const std::string expected =
      "\x1b[38;2;10;20;30m\x1b[48;2;70;80;90m\xe2\x96\x80"
      "\x1b[38;2;40;50;60m\x1b[48;2;100;110;120m\xe2\x96\x80"
      "\x1b[0m";
  require(out == expected, "half-block TrueColor ANSI exact encoding");
}

void test_sfumato_bar() {
  const std::string g0 = cli::sfumato_glyphs(cli::sfumato_levels(0.0f, 24));
  const std::string g50 = cli::sfumato_glyphs(cli::sfumato_levels(0.5f, 24));
  const std::string g100 = cli::sfumato_glyphs(cli::sfumato_levels(1.0f, 24));

  require(utf8_cols(g0) == 24 && g0 == "························", "0% bar all dots");
  require(utf8_cols(g50) == 24 && g50 == "██████████▓▒░···········", "50% Sfumato exact feather");
  require(utf8_cols(g100) == 24 && g100 == "████████████████████████", "100% bar all solid");

  int prev_energy = -1;
  for (int t = 0; t <= 60; ++t) {
    const auto lv = cli::sfumato_levels(float(t) / 60.0f, 24);
    require(lv.size() == 24, "sfumato width always 24");
    int energy = 0;
    for (std::uint8_t v : lv) energy += int(v);
    require(energy >= prev_energy, "sfumato fill energy monotonic");
    prev_energy = energy;
  }

  const std::string ansi50 = cli::sfumato_bar(0.5f, 24);
  require(ansi50.ends_with("\x1b[0m"), "sfumato_bar resets SGR");
  require(strip_ansi(ansi50) == g50, "sfumato_bar visible glyphs match sfumato_glyphs");
}

void test_full_hud_layout() {
  require(std::abs(cli::effective_tops(30310, 3500.0, false, 0.2f) - ((1168.0 + 1317.0 * 0.24) / 3.5)) < 1e-4, "effective Spark TOPS at 0.92 MP");
  require(std::abs(cli::effective_tops(30310, 5300.0, true, 0.2f) - ((1168.0 + 1317.0) / 5.3)) < 1e-4, "effective Dense TOPS at 0.92 MP");

  const cli::PreviewGrid grid = cli::preview_grid(46, 82, 100);
  const auto ph = cli::make_placeholder_rgb(grid.px_w(), grid.px_h());

  cli::HudSnapshot s;
  s.phase = cli::HudPhase::sample;
  s.output_name = "crush.mp4";
  s.gpu_name = "RTX 4090";
  s.quant = "W4A4";
  s.cc = 89;
  s.frames = 73;
  s.width = 736;
  s.height = 1312;
  s.step = 2;
  s.steps = 6;
  s.block = 50;
  s.blocks = 50;
  s.packed_rows = 30310;
  s.resident_blocks = 50;
  s.total_blocks = 50;
  s.is_spark = true;
  s.spark_topk = 0.2f;
  s.vram_used_bytes = std::size_t(7.0 * 1024.0 * 1024.0 * 1024.0);
  s.vram_total_bytes = std::size_t(24.0 * 1024.0 * 1024.0 * 1024.0);
  s.elapsed_s = 14.7;
  s.stage_elapsed_s = 12.7;
  s.last_step_ms = 3500.0;
  s.encode_ms = 1900.0;
  s.dit_ms = 12700.0;

  const std::string first = cli::format_hud(s, ph.data(), grid.rows, grid.cols, 100, /*is_redraw=*/false);
  const std::string redraw = cli::format_hud(s, ph.data(), grid.rows, grid.cols, 100, /*is_redraw=*/true);
  require(first.starts_with("\x1b[?25l"), "first frame hides cursor");
  require(redraw.starts_with("\x1b[" + std::to_string(grid.rows) + "A\r"), "redraw moves cursor up exact rows");

  const std::string plain = strip_ansi(first);
  const auto lines = split_lines(plain);
  require(int(lines.size()) == grid.rows, "exact HUD row count");
  for (const char* forbidden : {"┌", "┐", "└", "┘", "│", "─", "╭", "╮", "╰", "╯"}) {
    require(plain.find(forbidden) == std::string::npos, "zero ASCII box chrome allowed");
  }
  require(plain.find("\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93\xe2\x96\x88 tela  0.92 MP \xc2\xb7 73f \xc2\xb7 RTX 4090 (sm_89) \xc2\xb7 W4A4") != std::string::npos,
          "line 1 Sfumato tela lockup: " + plain);
  // Warm monochrome Sfumato mark & bar tokens (ZERO cinnabar red)
  require(first.find("\x1b[38;2;132;127;122m\xe2\x96\x91") != std::string::npos, "HUD mark smoke-500");
  require(first.find("\x1b[38;2;244;239;231m\xe2\x96\x88") != std::string::npos, "HUD mark/bar bone-100");
  for (const char* cinnabar : {"238;75;43", "247;111;77", "204;54;30"}) {
    require(first.find(cinnabar) == std::string::npos, std::string("HUD must contain ZERO cinnabar: ") + cinnabar);
  }
  const std::string exp_bar = cli::sfumato_glyphs(cli::sfumato_levels(cli::weighted_step_fraction(s.step, s.steps, s.block, s.blocks, s.is_spark), 24));
  require(plain.find("step 3/6   " + exp_bar) != std::string::npos, "line 2 step + bar");
  require(plain.find("7.0 / 24.0 GB · 50/50 res · ring idle") != std::string::npos, "line 3 vram + idle ring");
  require(plain.find("spark 20% · 3.5 s/step · 424 TOPS") != std::string::npos, "line 4 compute + live TOPS");
  require(plain.find("→ crush.mp4  (enc 1.9 s · dit 12.7 s · dec --)") != std::string::npos, "line 5 output + timings");

  // Streaming ring mode + done phase + tight terminal width never wraps
  s.phase = cli::HudPhase::done;
  s.resident_blocks = 19;
  s.stream_bytes = std::size_t(7) * 1000 * 1000 * 1000;
  s.vram_budget_bytes = std::size_t(8) << 30;
  s.decode_ms = 1300.0;
  const cli::PreviewGrid tight = cli::preview_grid(46, 82, 74);
  const auto ph_tight = cli::make_placeholder_rgb(tight.px_w(), tight.px_h());
  const std::string done_txt = strip_ansi(cli::format_hud(s, ph_tight.data(), tight.rows, tight.cols, 74, true));
  require(done_txt.find("done 6/6") != std::string::npos, "done label");
  require(done_txt.find("19/50 res") != std::string::npos, "streamed residency");
  require(done_txt.find("✓ crush.mp4") != std::string::npos, "done checkmark");
  for (const std::string& ln : split_lines(done_txt)) {
    require(utf8_cols(ln) <= 74, "tight terminal line never wraps: cols=" + std::to_string(utf8_cols(ln)));
  }
}

}  // namespace

int main() {
  return check::run("engine_preview", [] {
    test_preview_option_and_tty();
    test_latent_to_rgb_matrix();
    test_grid_and_resize();
    test_halfblock_ansi();
    test_sfumato_bar();
    test_full_hud_layout();
    // H3_STAGE_CALIBRATE formatting (warm monochrome Sfumato bar, ETA, cache key label, plain ASCII fallback)
    {
      const std::string cal_col = cli::format_calibrate_line(28, 50, 5.2, "a1b2c3d4", /*is_colour=*/true, 24);
      const std::string cal_plain = strip_ansi(cal_col);
      require(cal_plain.starts_with("\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93\xe2\x96\x88 calibrate  "), "cal prefix: " + cal_plain);
      require(cal_plain.find("28/50 blocks \xc2\xb7 5.2 s / ~9 s \xc2\xb7 a1b2c3d4") != std::string::npos,
              "cal ETA + key: " + cal_plain);
      require(cal_col.find("238;75;43") == std::string::npos, "zero cinnabar in calibrate bar");
      require(cal_col.find("[38;2;57;52;49m") != std::string::npos, "smoke-700 track tone");
      require(cal_col.find("[38;2;244;239;231m") != std::string::npos, "bone-100 fill tone");

      const std::string cal_done = strip_ansi(cli::format_calibrate_line(50, 50, 9.1, {}, true, 24));
      require(cal_done.find("50/50 blocks \xc2\xb7 9.1 s \xc2\xb7 cached") != std::string::npos,
              "cal done cached: " + cal_done);

      const std::string cal_ascii = cli::format_calibrate_line(10, 50, 2.0, "deadbeef", /*is_colour=*/false, 24);
      require(cal_ascii.find('') == std::string::npos &&
                  cal_ascii == ".:=# calibrate  10/50 blocks | 2.0 s / ~10 s | deadbeef",
              "cal plain ASCII fallback: " + cal_ascii);

      cli::HudSnapshot cs;
      cs.phase = cli::HudPhase::calibrate;
      cs.block = 25;
      cs.blocks = 50;
      cs.stage_elapsed_s = 4.5;
      const auto clines = cli::format_hud_lines(cs);
      const std::string c2 = strip_ansi(clines[1]);
      require(c2.find("calibrate") != std::string::npos && c2.find("25/50") != std::string::npos,
              "HudPhase::calibrate line 2: " + c2);
    }
    {
      const auto k3s = h3::cli::select_keyframe_indices(22);
      require(k3s == std::vector<int>({0, 5, 10, 15, 20}), "3s selects all 5 I-frame keyframes");
      const auto k6s = h3::cli::select_keyframe_indices(42);
      require(k6s.size() == 8 && k6s.front() == 0 && k6s.back() == 40, "6s selects 8 evenly spaced keyframes");
      for (int t : k6s) require(t % 5 == 0, "every selected preview frame is a t%5==0 keyframe");
      const auto k1 = h3::cli::select_keyframe_indices(1);
      require(k1 == std::vector<int>({0}), "1-frame clip selects frame 0");
    }
  });
}
