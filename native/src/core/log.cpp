// One log line per event to stderr.
#include "core/log.h"

#include <cstdio>
#include <string>

namespace h3 {

void log(std::string_view word, std::string_view fields) {
  // [Agent] Build the whole line first and write it with one fwrite, so lines from two threads never interleave.
  std::string line(word);
  if (!fields.empty()) {
    line += ' ';
    line += fields;
  }
  line += '\n';
  std::fwrite(line.data(), 1, line.size(), stderr);
}

}  // namespace h3
