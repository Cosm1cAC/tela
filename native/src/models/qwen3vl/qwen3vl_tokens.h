#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "models/common/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace h3::text_encoder {


struct Tokens {
  std::vector<std::int32_t> ids;
  std::vector<Grid> grids;
  std::vector<std::int32_t> vision;
  std::vector<std::uint8_t> tags;
  std::vector<float> positions;
  float next = 0;
};

Tokens present(const Tokenizer& tokenizer, std::span<const Picture> sheets,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Picture& sheet,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Clip& clip, int prefix_rows, float prefix_position);

std::vector<float2> rope(const Tokens& tokens);

}
