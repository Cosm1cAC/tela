#include "engine/banner.h"

#include "core/os.h"

#include <array>
#include <cstdlib>
#include <format>
#include <string_view>

namespace h3::engine {
namespace {

constexpr int label_width = 9;  // "attention"
constexpr int mark_rows = 5;

// Official Sfumato warm monochrome tokens (tokens.css): ZERO cinnabar on the brand mark.
constexpr std::string_view c_smoke600 = "\x1b[38;2;89;84;80m";     // #595450
constexpr std::string_view c_smoke500 = "\x1b[38;2;132;127;122m";  // #847f7a
constexpr std::string_view c_smoke400 = "\x1b[38;2;163;157;152m";  // #a39d98
constexpr std::string_view c_smoke300 = "\x1b[38;2;200;195;189m";  // #c8c3bd
constexpr std::string_view c_bone100 = "\x1b[38;2;244;239;231m";   // #f4efe7
constexpr std::string_view c_bone_bold = "\x1b[1;38;2;244;239;231m";
constexpr std::string_view c_reset = "\x1b[0m";

std::string scale_text(double scale) {
  std::string text = std::format("{:g}", scale);
  return text.find('.') == std::string::npos ? text + ".0" : text;
}

template <class Item>
std::string join(const std::vector<Item>& items, std::string_view sep, auto&& text) {
  std::string joined;
  for (const Item& item : items) {
    if (!joined.empty()) joined += sep;
    joined += text(item);
  }
  return joined;
}

std::string gb(std::size_t bytes) { return std::format("{:.1f} GB", double(bytes) / 1e9); }

// 5-row x 10-col pure-monochrome Bayer dither-to-solid square matching sfumato-mark-dark.svg (1:1 visual aspect).
// Even rows (0,2,4): `· ░ ▒ ▓███`  |  Odd rows (1,3): ` ░ ▒ ▓████`
std::string bayer_row_colour(int row) {
  if ((row & 1) == 0) {
    return std::format("  {}\xc2\xb7 {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                       c_smoke600, c_smoke500, c_smoke400, c_smoke300, c_bone100, c_reset);
  }
  return std::format("   {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                     c_smoke500, c_smoke400, c_smoke300, c_bone100, c_reset);
}

std::string_view bayer_row_ascii(int row) {
  return (row & 1) == 0 ? std::string_view("  . : = +###   ") : std::string_view("   : = +####   ");
}

}  // namespace

bool has_colour(int fd) { return os::is_tty(fd) && os::env_var("NO_COLOR").empty(); }

std::string banner(const Banner& b) {
  const std::string_view sep = b.is_colour ? " \xc2\xb7 " : " | ";
  const bool is_untested = b.profile.support == gpu::Support::untested;
  const std::string gpu =
      std::format("{} (sm_{}, {}){}{}{}{}", b.gpu, b.profile.facts.cc, gb(b.vram_bytes),
                  is_untested ? " untested: built, expected to work" : "", sep, gpu::name(b.profile.precision),
                  b.power_limit_w ? std::format("{}{} W", sep, *b.power_limit_w) : "");

  std::string residency_text = b.profile.residency == gpu::Residency::park ? "parked" : "resident";
  if (b.total_blocks > 0) {
    if (b.resident_blocks < b.total_blocks) {
      residency_text = std::format("streamed ({}/{})", b.resident_blocks, b.total_blocks);
    } else if (b.profile.residency != gpu::Residency::park) {
      residency_text = std::format("resident ({}/{})", b.resident_blocks, b.total_blocks);
    }
  }
  const std::string weights = std::format("{}{}{} {}", b.model, sep, gb(b.weights_bytes), residency_text);
  const std::string loras = b.loras.empty() ? "none" : join(b.loras, sep, [](const lora::File& l) {
    return std::format("{} {} {}", l.path.stem().string(), scale_text(l.strength),
                       l.apply == lora::Apply::fold ? "fold" : "branch");
  });
  const plan::Settings& a = b.attention;
  const std::string attention =
      (a.variant == plan::Variant::spark
           ? std::format("Spark fidelity{}top-k {:.0f} %{}{} dense steps", sep, a.topk * 100, sep, b.dense_steps)
           : std::string("dense")) +
      (a.reuse_blocks > 0 ? std::format("{}reuse blocks 0-{}", sep, a.reuse_blocks - 1) : "");
  const std::string memory =
      std::format("{} of {} in use{}arena {}", gb(b.peak_bytes), gb(b.vram_bytes), sep, gb(b.arena_bytes));

  const std::array<std::pair<std::string_view, std::string>, 5> fields = {{
      {"gpu", gpu},
      {"weights", weights},
      {"LoRAs", loras},
      {"attention", attention},
      {"memory", memory},
  }};

  // [Agent] 5-row x 10-col pure-monochrome Bayer dither-to-solid square on rows 0..4 (15-col gutter including margins),
  // plain 7-bit ASCII fallback when not a TTY or NO_COLOR is set; ZERO cinnabar red anywhere on the mark.
  constexpr std::string_view blank = "               ";  // 15 spaces
  auto gutter = [&](int row) -> std::string {
    if (row >= mark_rows) return std::string(blank);
    return b.is_colour ? bayer_row_colour(row) : std::string(bayer_row_ascii(row));
  };

  std::string text;
  if (b.is_colour) {
    text += std::format("{}{}sfumato \xc2\xb7 tela v0.1{}  {}ready in {:.1f} s{}\n",
                        gutter(0), c_bone_bold, c_reset, c_smoke400, b.ready_s, c_reset);
  } else {
    text += std::format("{}sfumato - tela v0.1  ready in {:.1f} s\n", gutter(0), b.ready_s);
  }

  for (std::size_t i = 0; i < fields.size(); ++i) {
    const std::string g = gutter(int(i + 1));
    const auto& [label, value] = fields[i];
    if (b.is_colour) {
      text += std::format("{}{}{:<{}}{}  {}{}{}", g, c_smoke500, label, label_width, c_reset,
                          c_bone100, value, c_reset);
    } else {
      text += std::format("{}{:<{}}  {}", g, label, label_width, value);
    }
    if (i + 1 < fields.size()) text += "\n";
  }
  return text;
}

std::string render_line(const RenderLine& r) {
  std::string stages = std::format("DiT {:.1f}", r.dit_s);
  double other = r.total_s - r.dit_s;
  if (r.encode_s) stages += std::format(" \xc2\xb7 encode {:.1f}", *r.encode_s), other -= *r.encode_s;
  if (r.decode_s) stages += std::format(" \xc2\xb7 decode {:.1f}", *r.decode_s), other -= *r.decode_s;
  stages += std::format(" \xc2\xb7 other {:.1f}", other);
  const bool is_still = r.frames == 1 || r.output_s <= 0.0;
  std::string line = is_still
                         ? std::format("render \xc2\xb7 {} \xc2\xb7 still at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.megapixels, r.total_s, stages)
                         : std::format("render \xc2\xb7 {} \xc2\xb7 {:.1f} s at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.output_s, r.megapixels, r.total_s, stages);
  if (r.joules) line += std::format(" \xc2\xb7 {:.1f} kJ", *r.joules / 1000);
  if (!is_still) line += std::format(" \xc2\xb7 {:.1f} s per output second", r.total_s / r.output_s);
  if (!r.vae.empty()) line += std::format(" \xc2\xb7 vae {}", r.vae);
  return line;
}

}  // namespace h3::engine
