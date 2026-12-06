#pragma once

#include <cstdint>
#include <vector>

namespace h3::plan {

struct Segment {
  int begin = 0;
  int end = 0;
  bool is_sparse = false;
};

struct Layout {
  int rows = 0;
  std::vector<Segment> segments;
  std::vector<std::int32_t> engine_row;
  int reusable_begin = 0;
};

}
