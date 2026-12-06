#include "check.h"
#include "preview.h"

#include <cmath>
#include <cstdint>
#include <regex>
#include <string>
#include <vector>

using namespace h3;
using check::require;

namespace {

std::string strip_ansi(const std::string& text) {
  return std::regex_replace(text, std::regex("\x1b\\[[0-9;?]*[A-Za-z]"), "");
}

}

int main() {
  return check::run("engine_preview_hud", [] {
    {
      cli::PreviewHud hud("qwen_image.png");
      std::vector<std::uint8_t> rgb(std::size_t(32) * 32 * 3, 180);

      h3_progress_event ev{};
      ev.stage = H3_STAGE_STEP_X0;
      ev.step = 3;
      ev.steps = 20;
      ev.blocks = 28;
      ev.total_blocks = 28;
      ev.denoised = nullptr;
      ev.decoded_rgb = rgb.data();
      ev.decoded_w = 32;
      ev.decoded_h = 32;
      ev.latent_channels = 16;
      ev.step_tflops = 180.0;
      ev.stage_ms = 500.0;
      ev.dit_ms = 2000.0;

      cli::PreviewHud::callback(&hud, &ev);
      const cli::HudSnapshot snap = hud.snapshot();
      const bool has_rgb = hud.has_decoded_preview();
      hud.finish();

      require(has_rgb, "Branch 1 direct RGB24 preview sets has_decoded_rgb");
      require(snap.step == 3 && snap.steps == 20 && std::fabs(snap.last_step_ms - 500.0) < 1e-6 &&
                  std::fabs(snap.step_tflops - 180.0) < 1e-6 && std::fabs(snap.dit_ms - 2000.0) < 1e-6,
              "Branch 1 updates step, timing, and step_tflops");
      const auto lines = cli::format_hud_lines(snap);
      const std::string line4 = strip_ansi(lines[3]);
      require(line4.find("360 TOPS") != std::string::npos,
              "format_hud_lines uses step_tflops / last_step_s -> 360 TOPS, got: " + line4);
    }

    {
      cli::PreviewHud hud("h3_video.mp4");
      constexpr int H = 4, W = 4, T = 1;
      std::vector<float> z24(std::size_t(24) * T * H * W, 0.25f);

      h3_progress_event ev{};
      ev.stage = H3_STAGE_STEP_X0;
      ev.step = 2;
      ev.steps = 6;
      ev.video_t = T;
      ev.video_h = H;
      ev.video_w = W;
      ev.denoised = z24.data();
      ev.is_device = 0;
      ev.latent_channels = 24;
      ev.stage_ms = 400.0;
      ev.dit_ms = 1200.0;
      ev.step_tflops = 160.0;

      cli::PreviewHud::callback(&hud, &ev);
      const cli::HudSnapshot snap = hud.snapshot();
      const bool has_rgb = hud.has_decoded_preview();
      hud.finish();

      require(!has_rgb, "Branch 2 24-ch path does not set decoded_rgb");
      require(snap.step == 2 && snap.steps == 6 && std::fabs(snap.last_step_ms - 400.0) < 1e-6 &&
                  std::fabs(snap.step_tflops - 160.0) < 1e-6 && std::fabs(snap.dit_ms - 1200.0) < 1e-6,
              "Branch 2 host 24-ch latent updates snapshot cleanly");
    }

    {
      cli::PreviewHud hud("krea_16ch.png");
      constexpr int H = 8, W = 8, T = 1;
      std::vector<float> z16(std::size_t(16) * T * H * W, 0.5f);

      h3_progress_event ev{};
      ev.stage = H3_STAGE_STEP_X0;
      ev.step = 4;
      ev.steps = 28;
      ev.video_t = T;
      ev.video_h = H;
      ev.video_w = W;
      ev.denoised = z16.data();
      ev.is_device = 0;
      ev.decoded_rgb = nullptr;
      ev.latent_channels = 16;
      ev.stage_ms = 250.0;
      ev.dit_ms = 1000.0;

      cli::PreviewHud::callback(&hud, &ev);
      const cli::HudSnapshot snap = hud.snapshot();
      hud.finish();

      require(snap.step == 4 && snap.steps == 28 && std::fabs(snap.last_step_ms - 250.0) < 1e-6 &&
                  std::fabs(snap.dit_ms - 1000.0) < 1e-6,
              "Branch 3 16-ch denoised skips 24-ch projection (zero ASan OOB) and updates timing");
    }

    {
      cli::PreviewHud hud("timing_only.png");
      h3_progress_event ev{};
      ev.stage = H3_STAGE_STEP_X0;
      ev.step = 5;
      ev.steps = 10;
      ev.denoised = nullptr;
      ev.decoded_rgb = nullptr;
      ev.stage_ms = 125.0;
      ev.dit_ms = 750.0;

      cli::PreviewHud::callback(&hud, &ev);
      const cli::HudSnapshot snap = hud.snapshot();
      hud.finish();

      require(snap.step == 5 && snap.steps == 10 && std::fabs(snap.last_step_ms - 125.0) < 1e-6 &&
                  std::fabs(snap.dit_ms - 750.0) < 1e-6,
              "Branch 3 null denoised and null decoded_rgb still advances timing");
    }
  });
}
