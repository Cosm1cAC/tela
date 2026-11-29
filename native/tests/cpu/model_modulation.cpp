// Each step's timesteps and modulation ranges against ComfyUI's _forward on the capture: the six steps of crush at 0.5 MP,
// then what the forced-audio mask and a per-row mask do.
#include "check.h"
#include "core/safetensors.h"
#include "engine/request.h"
#include "engine/stages.h"
#include "models/dit/model.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

using namespace h3;

namespace {

}  // namespace

int main() {
  return check::run("model_modulation", [] {
    model::Request r = engine::read_request(check::data("p01/crush-05mp/request.safetensors"));
    const Safetensors steps(check::data("p01/crush-05mp/steps.safetensors"));
    const std::vector<layout::Segment>& segments = r.layout.segments;

    // The engine row of every ComfyUI row, turned around: a range in engine rows is a run of one segment, so its two
    // ends map back to the ComfyUI range it came from.
    std::vector<int> comfy_row(r.layout.rows);
    for (int row = 0; row < r.layout.rows; ++row) comfy_row[r.layout.engine_row[row]] = row;
    const auto video = std::find_if(segments.begin(), segments.end(), [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
    const auto audio = std::find_if(segments.begin(), segments.end(), [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });

    const int step_count = int(r.sigmas.size()) - 1;
    check::require(step_count == 6, "the capture has 6 steps");
    for (int step = 0; step < step_count; ++step) {
      const std::string name = "step" + std::to_string(step);
      const model::Modulation mod = model::assign_modulation(r, r.sigmas[step]);
      const auto unique_t = check::read<double>(steps, name + ".unique_t");
      check::require(mod.timesteps.size() == unique_t.size(), name + ": " + std::to_string(unique_t.size()) + " distinct timesteps");
      // ComfyUI's unique_t holds Python floats; the model reads them as float32, and so does the engine.
      for (std::size_t i = 0; i < unique_t.size(); ++i)
        check::require(mod.timesteps[i] == float(unique_t[i]), name + ": timestep " + std::to_string(i));

      const auto golden = check::read<std::int32_t>(steps, name + ".mod_segments");
      std::vector<std::array<int, 3>> got;
      int row = 0;
      for (const norm::Range& range : mod.ranges) {
        check::require(range.begin == row, name + ": the ranges tile the rows in engine order");
        row = range.end;
        got.push_back({comfy_row[range.begin], comfy_row[range.end - 1] + 1, range.mod});
      }
      check::require(row == r.layout.rows, name + ": the ranges end at the last row");
      std::sort(got.begin(), got.end());
      check::require(got.size() * 3 == golden.size(), name + ": " + std::to_string(golden.size() / 3) + " ranges, got " + std::to_string(got.size()));
      for (std::size_t i = 0; i < got.size(); ++i)
        check::require(got[i][0] == golden[3 * i] && got[i][1] == golden[3 * i + 1] && got[i][2] == golden[3 * i + 2],
                       name + ": range " + std::to_string(i) + " is [" + std::to_string(got[i][0]) + ", " + std::to_string(got[i][1]) + ") at modulation row " + std::to_string(got[i][2]));
      // The target streams' timestep rows are the golden's modulation rows of their segments, over 3.
      for (std::size_t i = 0; i < golden.size(); i += 3) {
        if (golden[i] == video->begin) check::require(mod.video_t == golden[i + 2] / 3, name + ": video_t");
        if (golden[i] == audio->begin) check::require(mod.audio_t == golden[i + 2] / 3, name + ": audio_t");
      }
    }

    // Without the forced-audio mask the audio rows sit on the audio schedule, not on the pin: at step 1 that is the second
    // timestep (0.1) instead of the last (1.0).
    r.mask_audio.assign(r.mask_audio.size(), 1.f);
    const model::Modulation free_audio = model::assign_modulation(r, r.sigmas[1]);
    const auto audio_range = std::find_if(free_audio.ranges.begin(), free_audio.ranges.end(), [&](const norm::Range& range) { return range.end - range.begin == audio->end - audio->begin; });
    check::require(free_audio.audio_t == 1 && audio_range->mod == 1 * 3 + 2, "an unmasked audio stream is on its own timestep");

    // A mask of different levels per row cannot be one modulation row.
    r.mask_video[0] = 0.5f;
    const std::string error = check::error_of([&] { model::assign_modulation(r, r.sigmas[1]); });
    check::require(error.find("per-row") != std::string::npos, "a per-row video mask throws, got \"" + error + "\"");
  });
}
