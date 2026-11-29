// The packed sequence of one render: segments with PackedLayout's kinds and grids, positions, and the engine's row order.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace h3::layout {

// PackedLayout's segment kinds. In prose: the sheet is a ref_img segment, the guide a ref_img segment with t > 1, its
// sound a ref_audio segment, the target audio and video the audio and video segments.
enum class Kind : std::uint8_t { text, cond, cond_audio, ref_img, ref_audio, audio, video };

struct Segment {
  int begin = 0, end = 0;  // rows in ComfyUI's packed order
  Kind kind;
  int t = 0, h = 0, w = 0;  // the row grid of video-like segments (latent frames x patch rows x patch columns); 0 otherwise
  bool is_sparse = false;   // true when pruned (e.g. CodecOPSD): 1 <= end - begin <= t * h * w
};

// [Agent] The engine stores rows grouped by kind, ComfyUI's order inside each group: text, audio, video, the guide
// (ref_img with t > 1, routed by Spark), cond, cond_audio, then the sheet (ref_img with t == 1) and ref_audio. The sheet
// and the reference audio are the rows the reuse hook may skip, so they form one tail and skipping them is a shorter row
// count. The guide stays out of the tail because Spark routes it; it joins only if its rows are measured reusable. Rows
// are independent in every op but attention, which reads them through plan-made orders, so the grouping changes no math.
struct Layout {
  int rows = 0;
  std::vector<Segment> segments;     // ComfyUI's order
  std::vector<double> positions;     // [rows, 3] (t, h, w), engine row order
  std::vector<std::uint8_t> tags;    // AdaLN modality tag per text row (1 text, 0 vision pad)
  std::vector<std::int32_t> engine_row;  // [rows]
  int reusable_begin = 0;            // first engine row of the reusable tail (sheet, ref_audio)
  int ref_video_begin = 0, ref_video_end = 0;  // contiguous engine-row span of visual references (guide + sheet)
};

// Regroups ComfyUI-ordered segments and positions into the engine's order. Throws on a layout the model cannot run.
Layout regroup(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags);

}  // namespace h3::layout
