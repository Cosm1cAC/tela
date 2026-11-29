// Each step's timesteps and modulation rows per row range (_forward's seg_t / unique_t / t_row / tag runs).
#include "models/dit/model.h"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>

namespace h3::model {

namespace {

// [Agent] The timestep a fully preserved row is clamped at, as MiniMaxH3Model (VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP). The
// condition rows themselves sit at the request's own values.
constexpr float visual_pin = 0.999f, audio_pin = 1.f;

// AdaLN modality tag of a segment (SEG_TAG): video 0, text 1, audio 2.
int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

// [Agent] A denoise mask value m puts a row at sigma m * stream sigma, labelled 1 - that, clamped at the pin. The rows
// of one stream share a modulation row only if they share the label, so every value must give the same one (forced
// audio: all zero, the label is the pin). A mask that makes the labels differ per row would need per-row modulation,
// which the engine does not have. No mask, or one that generates everything, leaves the stream on its own timestep.
std::optional<float> masked_timestep(std::span<const float> mask, float sigma, float pin) {
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return std::nullopt;
  const auto label = [&](float m) { return std::min(1.f - m * sigma, pin); };
  const float first = label(mask.front());
  if (!std::all_of(mask.begin(), mask.end(), [&](float m) { return label(m) == first; }))
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  return first;
}

}  // namespace

float shift_sigma(float sigma, float from, float to) {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

Modulation assign_modulation(const Request& request, float sigma) {
  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  const float video = masked_timestep(request.mask_video, sigma_v, std::max(t_v, visual_pin)).value_or(t_v);
  const float audio = masked_timestep(request.mask_audio, 1.f - t_a, std::max(t_a, audio_pin)).value_or(t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = request.layout;
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  // [Agent] One range per segment, in engine rows; the text splits wherever its tag changes (vision pads carry the
  // video tag). Modulation row = timestep row * 3 + tag. Sorting by begin puts the ranges in row order.
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin], base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + segment.end - segment.begin, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < segment.end - segment.begin; ++row)
      if (row + 1 == segment.end - segment.begin || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  return mod;
}

}  // namespace h3::model
