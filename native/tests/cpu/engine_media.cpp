// The ffmpeg media code on real files: the crush clip decodes to the frames and sound the reference loader gives, an
// mp4 written from them reads back as the same clip, and a picture and a tone made with known values come back with those
// values. Each failure the CLI can meet (no file, no sound track, an odd frame size) throws naming it.
#include "check.h"
#include "engine/media.h"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace h3;
namespace fs = std::filesystem;

namespace {

void run(const std::string& command) {
  check::require(std::system(command.c_str()) == 0, "failed: " + command);
}

double psnr(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  return 10 * std::log10(255.0 * 255.0 * n / std::max(sum, 1e-9));
}

double rms(const float* x, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
  return std::sqrt(sum / n);
}

}  // namespace

int main() {
  return check::run("engine_media", [] {
    const fs::path dir = check::scratch("media");
    fs::create_directories(dir);

    // The crush clip: 93 frames at 30 fps become int(93 / 30 * 24) = 74 at 24 fps (the reference loader's count), 3.09 s of stereo sound at its own 48 kHz.
    const engine::Clip clip = engine::read_clip(check::data("S1-01/input/crush-guide-3s.mp4"));
    std::printf("clip: %d frames of %dx%d, %d sound samples at %d Hz (%.4f s)\n", clip.count, clip.width, clip.height, clip.audio_samples, clip.audio_rate, double(clip.audio_samples) / clip.audio_rate);
    check::require(clip.count == 74 && clip.width == 720 && clip.height == 1280, "the crush clip is 74 frames of 720x1280");
    check::require(clip.audio_rate == 48000 && std::abs(double(clip.audio_samples) / clip.audio_rate - 3.0933) < 0.01, "the crush clip's sound is 3.0933 s at 48 kHz");
    check::require(clip.frames.size() == std::size_t(74) * 720 * 1280 * 3 && clip.audio.size() == std::size_t(clip.audio_samples) * 2, "the buffers do not match the counts");

    // [Agent] The reference loads the guide with OpenCV, which on a 30 fps clip repeats and skips source frames in its own
    // pattern. The dumps are OpenCV's frames through VideoHelperSuite's loop (tools/capture/cv2_frames.py); ours must be the
    // same bytes, on both clip shapes, so the guide the VAE sees is the reference's.
    for (const char* name : {"crush", "aqm"}) {
      const engine::Clip ours = name == std::string("crush") ? clip : engine::read_clip(check::data(std::string("S1-01/input/") + name + "-guide-3s.mp4"));
      std::ifstream in(check::data(std::string("r3sound/") + name + "-cv2.rgb"), std::ios::binary);
      const std::vector<char> theirs((std::istreambuf_iterator<char>(in)), {});
      bool is_same = theirs.size() == ours.frames.size() && std::memcmp(theirs.data(), ours.frames.data(), theirs.size()) == 0;
      std::printf("%s: %d frames, %zu bytes%s OpenCV's\n", name, ours.count, theirs.size(), is_same ? " equal" : " differ from");
      check::require(is_same, std::string(name) + ": the decoded frames differ from OpenCV's (sizes " + std::to_string(ours.frames.size()) + " and " + std::to_string(theirs.size()) + ")");
    }

    // Written as an mp4 and read back: the same frames within the codec's loss, the same sound.
    const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
    h3_outputs out{};
    out.frames = clip.frames.data(), out.frame_count = 73, out.width = clip.width, out.height = clip.height;
    out.audio = clip.audio.data(), out.audio_samples = clip.audio_samples, out.audio_rate = clip.audio_rate;
    const fs::path mp4 = dir / "roundtrip.mp4";
    engine::write_clip(out, mp4);
    check::require(!fs::exists(fs::path(mp4).concat(".f32")), "the sound's temporary file was left behind");
    const engine::Clip back = engine::read_clip(mp4);
    double worst = 1e9, total = 0;
    for (int i = 0; i < 73; ++i) {
      const double p = psnr(clip.frames.data() + i * frame_bytes, back.frames.data() + i * frame_bytes, frame_bytes);
      worst = std::min(worst, p), total += p;
    }
    const double sound_ratio = rms(back.audio.data(), back.audio.size()) / rms(clip.audio.data(), clip.audio.size());
    std::printf("mp4: %d frames, PSNR mean %.1f dB worst %.1f dB; sound %d samples, rms ratio %.3f\n", back.count, total / 73, worst, back.audio_samples, sound_ratio);
    check::require(back.count == 73 && back.width == clip.width && back.height == clip.height, "the mp4 reads back as another clip");
    // A re-encode of a compressed clip at crf 19 keeps every frame above 30 dB; a shifted frame, swapped channels or a wrong colour range fall far under it.
    check::require(worst > 30.0, "an mp4 frame is " + std::to_string(worst) + " dB from the original");
    check::require(std::abs(back.audio_samples - clip.audio_samples) < 4800 && back.audio_rate == clip.audio_rate && std::abs(sound_ratio - 1) < 0.1, "the sound changed in the mp4");
    // Without sound, no audio track is written.
    out.audio_samples = 0;
    engine::write_clip(out, dir / "silent.mp4");
    check::require(engine::read_clip(dir / "silent.mp4").audio.empty(), "a clip written without sound has a track");

    // A picture of one known colour comes back exact, and the size is the picture's.
    run("ffmpeg -v error -y -f lavfi -i 'color=c=0x336699:s=64x48,format=rgb24' -frames:v 1 '" + (dir / "color.png").string() + "'");
    const engine::Picture picture = engine::read_picture(dir / "color.png");
    bool is_exact = picture.width == 64 && picture.height == 48 && picture.rgb.size() == 64 * 48 * 3;
    for (std::size_t i = 0; is_exact && i < picture.rgb.size(); i += 3) is_exact = picture.rgb[i] == 0x33 && picture.rgb[i + 1] == 0x66 && picture.rgb[i + 2] == 0x99;
    check::require(is_exact, "a 64x48 picture of #336699 did not read back exact");

    // A 440 Hz mono tone at 48 kHz for one second stays at 48 kHz: 48000 stereo samples, both channels equal, and 440 cycles.
    run("ffmpeg -v error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=1' -ac 1 '" + (dir / "tone.wav").string() + "'");
    const engine::Pcm tone = engine::read_pcm(dir / "tone.wav");
    int crossings = 0;
    bool is_stereo = true;
    for (int i = 0; i < tone.count; ++i) {
      is_stereo = is_stereo && tone.samples[2 * i] == tone.samples[2 * i + 1];
      if (i && (tone.samples[2 * i - 2] < 0) != (tone.samples[2 * i] < 0)) ++crossings;
    }
    std::printf("tone: %d samples at %d Hz, %d zero crossings (%.1f Hz)\n", tone.count, tone.rate, crossings, crossings / 2.0);
    check::require(std::abs(tone.count - 48000) <= 2 && tone.rate == 48000 && is_stereo && std::abs(crossings / 2.0 - 440) <= 2, "the tone did not read back as 1 s of 440 Hz at 48 kHz, both channels equal");

    // The CLI's failures.
    check::require(check::error_of([&] { engine::read_clip(dir / "missing.mp4"); }).find("missing.mp4") != std::string::npos, "a missing file is not named");
    run("ffmpeg -v error -y -i '" + mp4.string() + "' -an -c:v copy '" + (dir / "video-only.mp4").string() + "'");
    check::require(check::error_of([&] { engine::read_pcm(dir / "video-only.mp4"); }).find("no audio") != std::string::npos, "a file without sound is not refused as a sound");
    out.audio_samples = 0, out.width = 721;
    check::require(!check::error_of([&] { engine::write_clip(out, dir / "odd.mp4"); }).empty(), "an odd frame size was written as h264");
    fs::remove_all(dir);
  });
}
