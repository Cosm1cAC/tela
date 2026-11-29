// ffmpeg and ffprobe subprocesses, started without a shell so a path never needs quoting.
#include "engine/media.h"

#include <spawn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <mutex>

#include <cerrno>
#include <future>
#include <sstream>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace h3::engine {

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("media: " + what); }

// A child process with a pipe on its stdin and/or stdout; the other end belongs to this process.
class Process {
 public:
  Process(const Args& args, bool is_input_piped, bool is_output_piped) : name_(args.at(0)) {
    int in[2] = {-1, -1}, out[2] = {-1, -1};
    const auto close_pipes = [&] {
      for (int fd : {in[0], in[1], out[0], out[1]})
        if (fd >= 0) close(fd);
    };
    if ((is_input_piped && pipe2(in, O_CLOEXEC)) || (is_output_piped && pipe2(out, O_CLOEXEC))) {
      close_pipes();
      fail("pipe failed");
    }
    std::vector<char*> argv;
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    // [Agent] Use posix_spawnp (CLONE_VFORK | CLONE_VM on glibc) instead of fork(): once the engine holds ~29 GB of
    // pinned CUDA host memory, fork() copies its page tables and stalls ~8 s per ffmpeg/ffprobe call.
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
      close_pipes();
      fail("posix_spawn_file_actions_init failed");
    }
    if (is_input_piped) {
      posix_spawn_file_actions_adddup2(&actions, in[0], 0);
      posix_spawn_file_actions_addclose(&actions, in[0]);
      posix_spawn_file_actions_addclose(&actions, in[1]);
    }
    if (is_output_piped) {
      posix_spawn_file_actions_adddup2(&actions, out[1], 1);
      posix_spawn_file_actions_addclose(&actions, out[0]);
      posix_spawn_file_actions_addclose(&actions, out[1]);
    }
    const int rc = posix_spawnp(&pid_, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) {
      close_pipes();
      pid_ = 0;
      fail(name_ + ": posix_spawnp failed (" + std::strerror(rc) + ")");
    }
    if (is_input_piped) close(in[0]), in_ = in[1];
    if (is_output_piped) close(out[1]), out_ = out[0];
  }
  Process(const Process&) = delete;
  ~Process() {
    if (in_ >= 0) close(in_);
    if (out_ >= 0) close(out_);
    while (pid_ > 0 && waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
  }

  void write_all(const void* data, std::size_t bytes) const {
    const auto* p = static_cast<const char*>(data);
    while (bytes) {
      const ssize_t n = write(in_, p, bytes);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail(name_ + " stopped reading its input");
      p += n, bytes -= std::size_t(n);
    }
  }
  std::vector<std::uint8_t> read_all() const {
    std::vector<std::uint8_t> out;
    std::uint8_t chunk[1 << 16];
    for (;;) {
      const ssize_t n = read(out_, chunk, sizeof chunk);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR) continue;
        fail("reading " + name_ + " failed");
      }
      out.insert(out.end(), chunk, chunk + n);
    }
    return out;
  }
  // Waits for the exit and throws when it was not 0; its own message went to our stderr.
  void finish() {
    if (in_ >= 0) close(in_), in_ = -1;
    int status = 0;
    pid_t rc = -1;
    do {
      rc = waitpid(pid_, &status, 0);
    } while (rc < 0 && errno == EINTR);
    pid_ = 0;
    if (rc < 0 || !WIFEXITED(status) || WEXITSTATUS(status))
      fail(name_ + " failed (status " + std::to_string(status) + ")");
  }

 private:
  std::string name_;
  pid_t pid_ = 0;
  int in_ = -1, out_ = -1;
};

std::vector<std::uint8_t> capture(const Args& args) {
  Process process(args, false, true);
  std::vector<std::uint8_t> out = process.read_all();
  process.finish();
  return out;
}

Args ffmpeg(const fs::path& input, const Args& output_options) {
  Args args = {"ffmpeg", "-v", "error", "-nostdin", "-i", input.string()};
  args.insert(args.end(), output_options.begin(), output_options.end());
  args.push_back("-");
  return args;
}

std::pair<int, int> probe_size(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto text = capture({"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", file.string()});
  int w = 0, h = 0;
  if (std::sscanf(std::string(text.begin(), text.end()).c_str(), "%d,%d", &w, &h) != 2 || w <= 0 || h <= 0) fail(file.string() + " has no video or picture stream");
  return {w, h};
}

std::string probe(const fs::path& file, const char* stream, const char* entry) {
  const auto text = capture({"ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", std::string("stream=") + entry, "-of", "csv=p=0", file.string()});
  return std::string(text.begin(), text.end());
}

bool has_sound(const fs::path& file) {
  return !probe(file, "a:0", "codec_type").empty();
}

std::vector<float> read_stereo_pcm(const fs::path& file) {
  const auto bytes = capture(ffmpeg(file, {"-vn", "-ac", "2", "-f", "f32le"}));
  std::vector<float> pcm(bytes.size() / sizeof(float));
  std::memcpy(pcm.data(), bytes.data(), pcm.size() * sizeof(float));
  if (pcm.size() % 2) pcm.pop_back();
  return pcm;
}

// The sound at the file's own sample rate, as the reference loader gives it (the H3 node turns mono into stereo the same way).
std::vector<float> read_stereo(const fs::path& file, int* rate) {
  *rate = std::atoi(probe(file, "a:0", "sample_rate").c_str());
  if (*rate <= 0) fail(file.string() + " has no audio sample rate");
  return read_stereo_pcm(file);
}

// [Agent] The reference loads the guide with OpenCV and picks the 24 fps frames itself: it keeps a clock, grabs a source
// frame whenever the clock is behind, and emits the current frame each time a 1/24 s step fits. On a 30 fps clip that
// repeats and skips source frames in a pattern (0, 2, 3, 4, 5, 7, ...), which ffmpeg's fps filter orders differently on 19
// of 74 frames. So ffmpeg decodes every source frame (its RGB conversion is OpenCV's, byte for byte) and this picks them by
// the loader's own clock. `fps` is the stream's average frame rate, as OpenCV reads it.
std::vector<int> pick_frames(int source_frames, double fps) {
  const double base = 1 / fps, step = 1 / 24.0;
  std::vector<int> picked;
  int current = 0;
  double clock = step;
  for (;;) {
    if (clock < step) {
      if (++current >= source_frames) break;
      clock += base;
    }
    if (clock < step) continue;
    clock -= step;
    picked.push_back(current);
  }
  return picked;
}

std::vector<std::uint8_t> read_rgb(const fs::path& file, int width, int height, int* count, const Args& filter) {
  Args options = filter;
  options.insert(options.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24"});
  std::vector<std::uint8_t> rgb = capture(ffmpeg(file, options));
  const std::size_t frame = std::size_t(width) * height * 3;
  if (rgb.empty() || rgb.size() % frame) fail(file.string() + ": ffmpeg gave " + std::to_string(rgb.size()) + " bytes, not whole " + std::to_string(width) + "x" + std::to_string(height) + " frames");
  *count = int(rgb.size() / frame);
  return rgb;
}

}  // namespace

struct ClipProbe {
  int width = 0, height = 0;
  double fps = 0;
  bool has_audio = false;
  int audio_rate = 0;
};

// [Agent] Single ffprobe invocation for video dimensions, frame rate, and optional audio sample rate (replaces 4 separate
// ffprobe subprocess spawns per clip). Uses default key=value output so stream fields are unambiguous.
ClipProbe probe_clip(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto raw = capture({"ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate", "-of",
                            "default=noprint_wrappers=1", file.string()});
  ClipProbe p;
  std::string section;
  bool got_video = false, got_audio = false;
  double avg_fps = 0, r_fps = 0;
  auto parse_rate = [](const std::string& v) -> double {
    int num = 0, den = 0;
    return (std::sscanf(v.c_str(), "%d/%d", &num, &den) == 2 && num > 0 && den > 0) ? double(num) / den : 0.0;
  };
  std::istringstream in(std::string(raw.begin(), raw.end()));
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq), val = line.substr(eq + 1);
    if (key == "codec_type") {
      section = val;
      if (val == "video" && !got_video) got_video = true;
      else if (val == "audio" && !got_audio) { got_audio = true; p.has_audio = true; }
      else section.clear();  // only inspect v:0 and a:0
    } else if (section == "video") {
      if (key == "width") p.width = std::atoi(val.c_str());
      else if (key == "height") p.height = std::atoi(val.c_str());
      else if (key == "avg_frame_rate" && avg_fps <= 0) avg_fps = parse_rate(val);
      else if (key == "r_frame_rate" && r_fps <= 0) r_fps = parse_rate(val);
    } else if (section == "audio") {
      if (key == "sample_rate") p.audio_rate = std::atoi(val.c_str());
    }
  }
  if (!got_video || p.width <= 0 || p.height <= 0) fail(file.string() + " has no video or picture stream");
  p.fps = avg_fps > 0 ? avg_fps : r_fps;
  if (p.fps <= 0) fail(file.string() + " has no frame rate");
  if (p.has_audio && p.audio_rate <= 0) fail(file.string() + " has no audio sample rate");
  return p;
}

Clip read_clip(const fs::path& video) {
  const ClipProbe info = probe_clip(video);
  Clip clip;
  clip.width = info.width;
  clip.height = info.height;

  // [Agent] Overlap audio ffmpeg decode with video ffmpeg decode on a worker thread.
  std::future<std::vector<float>> audio_fut;
  if (info.has_audio) {
    audio_fut = std::async(std::launch::async, [&] { return read_stereo_pcm(video); });
  }
  int source_frames = 0;
  std::vector<std::uint8_t> source = read_rgb(video, clip.width, clip.height, &source_frames, {});
  const std::vector<int> picked = pick_frames(source_frames, info.fps);
  bool is_identity = int(picked.size()) == source_frames;
  for (int k = 0; is_identity && k < source_frames; ++k)
    if (picked[k] != k) is_identity = false;
  if (is_identity) {
    clip.frames = std::move(source);
    clip.count = source_frames;
  } else {
    const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
    clip.frames.reserve(picked.size() * frame_bytes);
    for (const int i : picked) {
      clip.frames.insert(clip.frames.end(), source.begin() + std::size_t(i) * frame_bytes,
                         source.begin() + std::size_t(i + 1) * frame_bytes);
      ++clip.count;
    }
  }
  if (info.has_audio) {
    clip.audio = audio_fut.get();
    clip.audio_rate = info.audio_rate;
    clip.audio_samples = int(clip.audio.size() / 2);
  }
  return clip;
}

Picture read_picture(const fs::path& image) {
  Picture picture;
  std::tie(picture.width, picture.height) = probe_size(image);
  int count = 0;
  picture.rgb = read_rgb(image, picture.width, picture.height, &count, {});
  if (count != 1) fail(image.string() + " is not one picture");
  return picture;
}

Pcm read_pcm(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  if (!has_sound(file)) fail(file.string() + " has no audio");
  Pcm pcm;
  pcm.samples = read_stereo(file, &pcm.rate);
  pcm.count = int(pcm.samples.size() / 2);
  return pcm;
}

void write_clip(const h3_outputs& out, const fs::path& mp4) {
  if (out.frame_count <= 0 || out.width % 2 || out.height % 2) fail("the frames must be a positive, even size to encode as h264");
  // [Agent] ffmpeg reads the frames from its stdin and the sound from a file next to the output: two pipes into one ffmpeg
  // can deadlock when it waits on one while this process blocks writing the other. The file goes when the encode ends.
  const fs::path sound = fs::path(mp4).concat(".f32");
  const bool is_sound = out.audio_samples > 0;
  Args args = {"ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", std::to_string(out.width) + "x" + std::to_string(out.height), "-r", "24", "-i", "-"};
  if (is_sound) {
    std::FILE* file = std::fopen(sound.c_str(), "wb");
    if (!file) fail("cannot write " + sound.string());
    const std::size_t floats = std::size_t(out.audio_samples) * 2;
    const bool is_written = std::fwrite(out.audio, sizeof(float), floats, file) == floats;
    std::fclose(file);
    if (!is_written) {
      fs::remove(sound);
      fail("cannot write " + sound.string());
    }
    args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(out.audio_rate), "-ac", "2", "-i", sound.string(), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4.string()});

  // Ignore SIGPIPE once process-wide (thread-safe vs concurrent save/restore): a dead ffmpeg is a write() error.
  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, [] { std::signal(SIGPIPE, SIG_IGN); });
  try {
    Process process(args, true, false);
    process.write_all(out.frames, std::size_t(out.frame_count) * out.width * out.height * 3);
    process.finish();
  } catch (...) {
    if (is_sound) fs::remove(sound);
    throw;
  }
  if (is_sound) fs::remove(sound);
}

void write_image(const h3_outputs& out, const fs::path& image) {
  if (!out.frames || out.frame_count < 1 || out.width <= 0 || out.height <= 0)
    fail("no image frame to write");
  std::string ext = image.extension().string();
  for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
  Args args = {"ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", std::to_string(out.width) + "x" + std::to_string(out.height),
               "-i", "-", "-frames:v", "1"};
  if (ext == ".png") {
    args.insert(args.end(), {"-c:v", "png"});
  } else if (ext == ".jpg" || ext == ".jpeg") {
    args.insert(args.end(), {"-q:v", "2"});
  } else if (ext == ".webp") {
    args.insert(args.end(), {"-c:v", "libwebp", "-quality", "95"});
  } else {
    fail("unsupported image extension '" + ext + "' (wanted .png, .jpg, .jpeg, or .webp)");
  }
  args.push_back(image.string());

  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, [] { std::signal(SIGPIPE, SIG_IGN); });
  Process process(args, true, false);
  process.write_all(out.frames, std::size_t(out.width) * out.height * 3);
  process.finish();
}

}  // namespace h3::engine
