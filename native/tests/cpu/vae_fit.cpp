#include "check.h"
// vae::fit_guide and fit_sheet give the reference's bytes: crush's first 8 guide frames through ImageScale "area" and the
// H3 node's Lanczos, and the sheet through the Lanczos, made by the reference's own code (native/tools/capture/vae_fit_golden.py, branch
// r3vae) into $H3_DATA/r3vae/fit.
#include "models/vae/video/vae.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::filesystem::path data() {
  const std::filesystem::path root = check::data_root();
  return root.empty() ? std::filesystem::path{} : (root / "r3vae" / "fit");
}

std::vector<std::uint8_t> load(const std::string& name) {
  std::ifstream f(data() / name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

bool same(const char* what, const std::vector<std::uint8_t>& ours, const std::vector<std::uint8_t>& ref) {
  std::size_t differ = ours.size() == ref.size() ? 0 : ref.size();
  for (std::size_t i = 0; i < ref.size() && i < ours.size(); ++i) differ += ours[i] != ref[i];
  std::printf("%s: %zu of %zu bytes differ\n", what, differ, ref.size());
  return differ == 0;
}

}  // namespace

int main() {
  if (!std::filesystem::exists(data() / "guide_fit.u8")) {
    std::printf("missing %s\n", data().string().c_str());
    return 77;
  }
  const auto guide = load("guide_in.u8"), sheet = load("sheet_in.u8");
  bool ok = same("guide feed (area)", h3::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 368, 656), load("guide_fed.u8"));
  ok &= same("guide canvas (area, Lanczos)", h3::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 384, 640), load("guide_fit.u8"));
  ok &= same("sheet canvas (Lanczos)", h3::vae::fit_sheet(sheet.data(), 2836, 3544, 864, 1088), load("sheet_fit.u8"));
  return ok ? 0 : 1;
}
