// Qwen2's byte-level BPE as transformers' Qwen2Tokenizer runs it for the reference: added tokens split first, NFC, the
// pre-tokenizer regex, bytes to unicode, merges by rank, ids from vocab.json.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::text_encoder {

class Tokenizer {
 public:
  // dir holds vocab.json, merges.txt and tokenizer_config.json (its added tokens); H3's extra tokens (<d>, </d>,
  // <|cutoff|>, <|lyrics_start|>, <|lyrics_end|>, <|caption_start|>, <|caption_end|> = 151669-151675) are added here.
  explicit Tokenizer(const std::filesystem::path& dir);
  std::vector<std::int32_t> encode(std::string_view text) const;

 private:
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::unordered_map<std::string, int> ranks_;              // "left right" -> merge rank
  std::vector<std::pair<std::string, std::int32_t>> added_;  // longest first
};

}  // namespace h3::text_encoder
