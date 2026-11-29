// One log line per event to stderr: "<word> key=value ...", with the words of DESIGN.md section 8.
#pragma once

#include <string_view>

namespace h3 {

void log(std::string_view word, std::string_view fields);

}  // namespace h3
