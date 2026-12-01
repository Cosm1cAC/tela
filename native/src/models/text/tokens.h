// The H3 presentation: the prompt and the pictures become the token sequence the LM reads, the rows the vision tower
// fills, the AdaLN tags and the MRoPE table, as comfy/text_encoders/minimax.py and qwen_vl.py build them.
#pragma once

#include "models/text/encoder.h"
#include "models/text/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace h3::text_encoder {

// One vision span: its patch grid (t = 1 always: the sheet fills both temporal slots, a guide block is 2 frames).
struct Grid {
  int h = 0, w = 0;  // patches (multiples of 2); the span holds h * w / 4 merged rows
};

struct Tokens {
  std::vector<std::int32_t> ids;     // [rows]; vision rows hold 0, the vision tower fills them
  std::vector<Grid> grids;           // per span in this Tokens slice (sheets in prefix, guide blocks in clip)
  std::vector<std::int32_t> vision;  // row of each merged vision row, spans in order (where merged and DeepStack land)
  std::vector<std::uint8_t> tags;    // [rows]: 0 on vision rows and their start/end tokens, 1 elsewhere
  std::vector<float> positions;      // [3, rows]: T, H, W, exactly qwen2vl_mrope_position_ids
  float next = 0;                    // the position the row after the last resumes at
};

// Text segments are tokenized one at a time, as the reference does. The prefix is "<Picture 1>: " + span 1,
// "<Picture 2>: " + span 2, ..., for all reference pictures in order (no separator between them, matching
// MiniMaxH3Tokenizer); a clip is "<Audio 1>: " when the guide has its soundtrack, "<Video 1>: ", then per 2-frame block
// "<T.T seconds>" (the mean of the block's two 2 fps timestamps, printf "%.1f") and its span, then the prompt with
// ComfyUI's "\(" -> "(" and "\)" -> ")". A clip's rows count from its own first row; its positions are absolute, resuming
// at the prefix's (qwen2vl_mrope_position_ids' offset = prefix.position - prefix.rows).
Tokens present(const Tokenizer& tokenizer, std::span<const Picture> sheets,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Picture& sheet,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Clip& clip, int prefix_rows, float prefix_position);

// [rows, 64] (cos, sin) for the LM's interleaved MRoPE: the angle is FP32 inv_freq times the FP32 position as the
// reference computes it, its cos and sin taken in double and rounded once.
std::vector<float2> rope(const Tokens& tokens);

}  // namespace h3::text_encoder
