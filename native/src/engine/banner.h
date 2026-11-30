// What the engine prints: one aligned monochrome Sfumato block when ready, one line after every render. Both take
// plain values and return text, so they need no GPU; h3_open and h3_render log them through stderr.
#pragma once

#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace h3::engine {

struct Banner {
  std::string model;                  // "Singularity v1.3 INT8"
  double ready_s = 0;
  std::string gpu;                    // "RTX 3090"
  gpu::Profile profile;               // compute capability, support, precision class, residency
  std::optional<int> power_limit_w;   // unset when the card does not report it
  std::vector<lora::File> loras;      // shown by file stem
  plan::Settings attention;           // dense, or Spark (--spark) with its settings; reuse blocks
  int dense_steps = 0;                // Spark's warm-up steps that run dense
  std::size_t weights_bytes = 0, arena_bytes = 0, peak_bytes = 0, vram_bytes = 0;
  bool is_colour = false;             // has_colour() of the stream the text goes to
  int resident_blocks = 0, total_blocks = 0;  // optional residency ratio when > 0
};

struct RenderLine {
  std::string name;                   // the request or the output's name
  double output_s = 0;                // seconds of video the render made (<= 0 for still image)
  double megapixels = 0;
  double total_s = 0;
  double dit_s = 0;
  std::optional<double> encode_s, decode_s;  // unset when the stage did not run
  std::optional<double> joules;
  int frames = 0;                     // optional frame count (1 => still image formatting)
  std::string vae;                    // optional decoded VAE label
};

// Colour only when the stream is a terminal and NO_COLOR is unset.
bool has_colour(int fd);

std::string banner(const Banner& banner);
std::string render_line(const RenderLine& line);

}  // namespace h3::engine
