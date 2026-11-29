// The encoder cache: encode's last output per piece (prompt, sheet, guide, sound), each kept with the exact bytes it was
// made from. A render whose inputs give a piece the same bytes gets the stored piece; only the changed pieces are encoded.
#pragma once

#include "engine/stages.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace h3::engine {

// One encoder per piece, called by Cache on a miss. Optional prepare runs before the piece loop to overlap CPU work.
struct Encoders {
  std::function<void(const h3_inputs&, const Geometry&, bool need_guide, bool need_sound)> prepare;
  std::function<Prompt(const h3_inputs&, const Geometry&)> prompt;
  std::function<std::vector<Sheet>(const h3_inputs&, const Geometry&)> sheets;
  std::function<Guide(const h3_inputs&, const Geometry&)> guide;
  std::function<Sound(const h3_inputs&, const Geometry&)> sound;
};

class Cache {
 public:
  // `identity` names what the encoders run on (their weight files, path and size); a piece made by other encoders never hits.
  explicit Cache(std::string identity = {}, Encoders encoders = {}) : identity_(std::move(identity)), encoders_(std::move(encoders)) {}

  struct Result {
    const Encoded& encoded;  // valid until the next refresh
    bool is_hit;             // every piece came from the cache
    double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0;
  };
  // Brings every piece up to date with the inputs and logs which pieces hit. A piece whose encoder throws stays as it was.
  // When `is_bypass` is true, every piece encodes fresh without reading or writing cache keys.
  Result refresh(const h3_inputs& inputs, const Geometry& geometry, bool is_bypass = false);

 private:
  enum Piece { prompt, sheet, guide, sound, piece_count };
  using Bytes = std::shared_ptr<const std::vector<std::uint8_t>>;
  struct PromptKey {
    std::vector<std::uint8_t> header;
    Bytes sheet_bytes;
    Bytes guide_bytes;
    bool empty() const { return header.empty(); }
    bool matches(const PromptKey& o) const {
      if (header != o.header) return false;
      const bool s_ok = (sheet_bytes == o.sheet_bytes) || (sheet_bytes && o.sheet_bytes && *sheet_bytes == *o.sheet_bytes);
      const bool g_ok = (guide_bytes == o.guide_bytes) || (guide_bytes && o.guide_bytes && *guide_bytes == *o.guide_bytes);
      return s_ok && g_ok;
    }
  };
  std::string identity_;
  Encoders encoders_;
  Encoded encoded_;
  PromptKey prompt_key_;
  std::array<Bytes, piece_count> keys_;  // slots 1..3 hold sheet, guide, sound exact byte keys
};

}  // namespace h3::engine
