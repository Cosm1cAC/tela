// h3 serve: persistent local HTTP/JSON render daemon over raw POSIX TCP sockets.
#include "serve.h"

#include "engine/media.h"
#include "h3/engine.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k_max_headers = 64u << 10;
constexpr std::size_t k_max_body = 16u << 20;
constexpr int k_max_workers = 64;

struct BadRequestError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct FdGuard {
  int fd = -1;
  explicit FdGuard(int f) : fd(f) {}
  ~FdGuard() { if (fd >= 0) ::close(fd); }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
};

volatile std::sig_atomic_t g_stop = 0;
void handle_signal(int) { g_stop = 1; }

double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

void write_all_fd(int fd, std::string_view data) {
  const char* p = data.data();
  for (std::size_t left = data.size(); left > 0;) {
    const ssize_t n = ::send(fd, p, left, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    p += n, left -= std::size_t(n);
  }
}

void send_json(int fd, int status, const char* reason, const nlohmann::json& body) {
  const std::string payload = body.dump();
  const std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(payload.size()) +
                           "\r\nConnection: close\r\n\r\n" + payload;
  write_all_fd(fd, resp);
}

HttpRequest read_http(int fd) {
  std::string buf;
  buf.reserve(4096);
  char chunk[4096];
  std::size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    const ssize_t n = ::recv(fd, chunk, sizeof chunk, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("client closed connection before headers completed");
    buf.append(chunk, std::size_t(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > k_max_headers && hdr_end == std::string::npos) throw std::runtime_error("HTTP headers too large");
  }
  HttpRequest req = parse_http_request(buf);
  if (req.method == "POST" && req.path != "/free" && !req.has_content_length)
    throw std::runtime_error("POST request requires Content-Length header");
  if (req.content_length > k_max_body) throw std::runtime_error("HTTP body exceeds 16 MiB limit");
  while (req.body.size() < req.content_length) {
    const ssize_t n = ::recv(fd, chunk, sizeof chunk, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("client closed connection before body completed");
    req.body.append(chunk, std::size_t(n));
    if (req.body.size() > k_max_body) throw std::runtime_error("HTTP body exceeds 16 MiB limit");
  }
  if (req.has_content_length && req.body.size() > req.content_length) req.body.resize(req.content_length);
  return req;
}

struct ServerState {
  h3_engine* engine = nullptr;
  int device = 0;
  bool preload_codecs = true;
  std::string gpu_name;
  std::vector<std::string> base_options, last_options;
  std::mutex render_mu;
  std::atomic<std::uint64_t> renders{0};
};

struct ParsedRefs {
  std::vector<SheetRef> sheets;
  fs::path guide, audio;
  std::vector<std::string> extra_options;
};

ParsedRefs parse_refs(const std::vector<std::string>& refs) {
  ParsedRefs out;
  for (const std::string& spec : refs) {
    const ParsedRef ref = parse_ref_spec(spec);
    if (ref.kind == RefKind::image) {
      out.sheets.push_back({ref.path, ref.mp});
    } else if (ref.kind == RefKind::video) {
      if (!out.guide.empty()) throw std::runtime_error("POST /render accepts one guide video per request");
      out.guide = ref.path;
      if (!ref.guide_mp_text.empty()) out.extra_options.push_back("guide_megapixels=" + ref.guide_mp_text);
    } else {
      out.audio = ref.path;
    }
  }
  return out;
}

nlohmann::json execute_render(ServerState& st, const RenderJob& job) {
  const auto wall_t0 = Clock::now();
  ParsedRefs refs;
  std::string prompt, prompt_neg;
  std::vector<std::string> eff_options = st.base_options;
  int width = job.width, height = job.height;
  const fs::path out_path(job.out);
  int frames = job.frames;
  if (frames == 0 && is_image_output_ext(out_path)) frames = 1;
  try {
    refs = parse_refs(job.refs);
    prompt = resolve_prompt_text(job.prompt);
    if (!job.prompt_neg.empty()) prompt_neg = resolve_prompt_text(job.prompt_neg);
    eff_options.insert(eff_options.end(), refs.extra_options.begin(), refs.extra_options.end());
    if (!job.size.empty()) apply_size_spec(job.size, width, height, eff_options, "size");
  } catch (const std::exception& e) {
    throw BadRequestError(e.what());
  }
  if (prompt.empty()) throw BadRequestError("resolved prompt is empty");
  if (!job.audio.empty()) eff_options.push_back("audio=" + job.audio);
  eff_options.insert(eff_options.end(), job.options.begin(), job.options.end());

  // Decode media inputs before locking GPU so queued requests overlap ffmpeg read with active GPU work.
  const auto io_in_t0 = Clock::now();
  std::vector<engine::Picture> sheet_imgs;
  sheet_imgs.reserve(refs.sheets.size());
  for (const SheetRef& s : refs.sheets) sheet_imgs.push_back(engine::read_picture(s.path));
  std::vector<h3_picture> sheet_views;
  sheet_views.reserve(refs.sheets.size());
  for (std::size_t i = 0; i < refs.sheets.size(); ++i)
    sheet_views.push_back({sheet_imgs[i].rgb.data(), sheet_imgs[i].width, sheet_imgs[i].height, refs.sheets[i].mp});
  const engine::Clip clip = refs.guide.empty() ? engine::Clip{} : engine::read_clip(refs.guide);
  const engine::Pcm sound = refs.audio.empty() ? engine::Pcm{} : engine::read_pcm(refs.audio);
  const double io_in_ms = since_ms(io_in_t0);

  const h3_inputs inputs = build_inputs(clip, sheet_views, prompt, !refs.audio.empty(), sound,
                                        width, height, frames, job.seed, prompt_neg, job.cfg);

  OwnedOutput owned;
  double dit_ms = 0;
  {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (eff_options != st.last_options) {
      std::vector<const char*> ptrs;
      ptrs.reserve(eff_options.size() + 1);
      ptrs.push_back("reset=on");
      for (const std::string& o : eff_options) ptrs.push_back(o.c_str());
      if (h3_set(st.engine, ptrs.data(), int(ptrs.size()))) {
        st.last_options.clear();
        throw std::runtime_error(h3_error(st.engine));
      }
      st.last_options = eff_options;
    }
    h3_outputs out{};
    if (h3_render(st.engine, &inputs, &out)) throw std::runtime_error(h3_error(st.engine));
    if (out.step_ms && out.steps > 0) dit_ms = std::accumulate(out.step_ms, out.step_ms + out.steps, 0.0);
    owned = copy_output(out);
    st.renders.fetch_add(1, std::memory_order_relaxed);
  }

  // Write output mp4 outside GPU mutex so queued requests start immediately on GPU.
  const auto io_out_t0 = Clock::now();
  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  const h3_outputs view = owned.view();
  write_output_media(view, out_path);
  const double io_out_ms = since_ms(io_out_t0), wall_ms = since_ms(wall_t0);

  return nlohmann::json{
      {"ok", true},
      {"out", job.out},
      {"wall_ms", wall_ms},
      {"dit_ms", dit_ms},
      {"encode_ms", view.encode_ms},
      {"pack_ms", view.pack_ms},
      {"restore_ms", view.restore_ms},
      {"sample_ms", view.sample_ms},
      {"decode_ms", view.decode_ms},
      {"io_ms", io_in_ms + io_out_ms},
      {"cache_hit", view.is_cache_hit != 0},
      {"frames", view.frame_count},
      {"width", view.width},
      {"height", view.height},
      {"audio_samples", view.audio_samples},
      {"audio_rate", view.audio_rate},
  };
}

void handle_client(int client_fd, ServerState& st) {
  FdGuard fd_guard{client_fd};
  timeval tv{.tv_sec = 30, .tv_usec = 0};
  ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  try {
    const HttpRequest req = read_http(client_fd);
    if (req.method == "GET" && req.path == "/health") {
      std::size_t free_b = 0, total_b = 0;
      (void)cudaSetDevice(st.device);
      (void)cudaMemGetInfo(&free_b, &total_b);
      send_json(client_fd, 200, "OK",
                {{"ok", true},
                 {"ready", true},
                 {"abi_version", h3_abi_version()},
                 {"gpu", st.gpu_name},
                 {"vram_free_mb", std::uint64_t(free_b >> 20)},
                 {"vram_total_mb", std::uint64_t(total_b >> 20)},
                 {"preload_codecs", st.preload_codecs},
                 {"renders", st.renders.load(std::memory_order_relaxed)}});
    } else if (req.method == "POST" && req.path == "/free") {
      std::lock_guard<std::mutex> lock(st.render_mu);
      if (h3_free_vram(st.engine)) {
        send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", h3_error(st.engine)}});
      } else {
        std::size_t free_b = 0, total_b = 0;
        (void)cudaSetDevice(st.device);
        (void)cudaMemGetInfo(&free_b, &total_b);
        send_json(client_fd, 200, "OK",
                  {{"ok", true},
                   {"vram_free_mb", std::uint64_t(free_b >> 20)},
                   {"vram_total_mb", std::uint64_t(total_b >> 20)}});
      }
    } else if (req.method == "POST" && req.path == "/render") {
      RenderJob job;
      try {
        job = parse_render_json(req.body);
      } catch (const std::exception& e) {
        send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
        return;
      }
      try {
        send_json(client_fd, 200, "OK", execute_render(st, job));
      } catch (const BadRequestError& e) {
        send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
      } catch (const std::exception& e) {
        send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}});
      }
    } else {
      send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "not found"}});
    }
  } catch (const std::exception& e) {
    send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
  }
}

}  // namespace

int run_serve(const ServeConfig& cfg) {
  std::signal(SIGPIPE, SIG_IGN);
  struct sigaction sa{};
  sa.sa_handler = handle_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // no SA_RESTART so accept() unblocks immediately on SIGINT/SIGTERM
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  g_stop = 0;

  const auto start = Clock::now();
  ServerState st;
  st.device = cfg.device;
  // Preload codecs by default for 0s warm renders, placed BEFORE user options so --preload-codecs off still works.
  st.base_options.push_back("preload_codecs=on");
  for (const std::string& opt : cfg.engine_options) {
    if (opt == "preload_codecs=off" || opt == "preload_codecs=0" || opt == "preload_codecs=false") st.preload_codecs = false;
    else if (opt == "preload_codecs=on" || opt == "preload_codecs=1" || opt == "preload_codecs=true") st.preload_codecs = true;
  }
  st.base_options.insert(st.base_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());
  st.last_options = st.base_options;

  std::vector<const char*> ptrs;
  ptrs.reserve(st.base_options.size());
  for (const std::string& o : st.base_options) ptrs.push_back(o.c_str());
  st.engine = h3_open(ptrs.data(), int(ptrs.size()));
  if (!st.engine) throw std::runtime_error(h3_error(nullptr));

  struct EngineGuard {
    h3_engine*& ptr;
    ~EngineGuard() { if (ptr) h3_close(ptr); }
  } eng_guard{st.engine};

  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess) {
    st.gpu_name = props.name;
    if (st.gpu_name.starts_with("NVIDIA GeForce ")) st.gpu_name.erase(0, 15);
  } else {
    st.gpu_name = "CUDA GPU";
  }

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) throw std::runtime_error(std::string("serve: socket() failed: ") + std::strerror(errno));
  FdGuard fd_guard{listen_fd};

  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(cfg.port));
  if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("serve: invalid IPv4 listen address '" + cfg.host + "'");
  if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("serve: bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " + std::strerror(errno));
  if (::listen(listen_fd, 64) != 0)
    throw std::runtime_error(std::string("serve: listen() failed: ") + std::strerror(errno));

  std::fprintf(stderr, "tela serve: listening on %s:%d gpu=%s ready_s=%.2f\n", cfg.host.c_str(), cfg.port,
               st.gpu_name.c_str(), since_ms(start) / 1000.0);
  std::fflush(stderr);

  std::mutex workers_mu;
  std::condition_variable workers_cv;
  int active_workers = 0;

  while (!g_stop) {
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const int client_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd < 0) {
      if (errno == EINTR) continue;
      if (g_stop) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    {
      std::lock_guard<std::mutex> lk(workers_mu);
      if (active_workers >= k_max_workers) {
        send_json(client_fd, 503, "Service Unavailable", {{"ok", false}, {"error", "server busy"}});
        ::close(client_fd);
        continue;
      }
      ++active_workers;
    }
    try {
      std::thread([client_fd, &st, &workers_mu, &workers_cv, &active_workers] {
        try { handle_client(client_fd, st); } catch (...) {}
        std::lock_guard<std::mutex> lk(workers_mu);
        --active_workers;
        workers_cv.notify_all();
      }).detach();
    } catch (...) {
      ::close(client_fd);
      std::lock_guard<std::mutex> lk(workers_mu);
      --active_workers;
      workers_cv.notify_all();
    }
  }

  {
    std::unique_lock<std::mutex> lk(workers_mu);
    workers_cv.wait(lk, [&] { return active_workers == 0; });
  }
  std::fprintf(stderr, "tela serve: shutdown complete (renders=%llu)\n",
               static_cast<unsigned long long>(st.renders.load(std::memory_order_relaxed)));
  std::fflush(stderr);
  return 0;
}

}  // namespace h3::cli
