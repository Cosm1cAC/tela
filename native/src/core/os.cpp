// Cross-platform OS boundary (Linux + Windows): all OS-specific headers stay inside this translation unit.
#include "core/os.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <fstream>
#  include <fcntl.h>
#  include <spawn.h>
#  include <sys/ioctl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace h3::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHugePage = std::size_t(2) << 20;

// [Agent] H3_HOST_RAM_MB overrides reported host RAM so 16-32 GB low-RAM paths can be tested on 64 GB lab boxes.
std::size_t host_mem_override_bytes() noexcept {
  const std::string env = env_var("H3_HOST_RAM_MB");
  if (env.empty()) return 0;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str() || mb <= 0) return 0;
  return static_cast<std::size_t>(mb) << 20;
}

#ifndef _WIN32
std::size_t os_page_size() noexcept {
  static const std::size_t page = [] {
    const long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t(4096);
  }();
  return page;
}

std::size_t round_up_page(std::size_t bytes) noexcept {
  const std::size_t pg = os_page_size();
  return (bytes + pg - 1) / pg * pg;
}

struct LinuxMemInfo {
  std::size_t total = 0;
  std::size_t available = 0;
};

LinuxMemInfo read_proc_meminfo() noexcept {
  LinuxMemInfo info;
  try {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("MemTotal:", 0) == 0) info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
      else if (line.rfind("MemAvailable:", 0) == 0) info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
      if (info.total > 0 && info.available > 0) break;
    }
  } catch (...) {
  }
  return info;
}
#else
std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("os: MultiByteToWideChar failed");
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

// [Agent] Windows CreateProcessW passes a single command line parsed by CommandLineToArgvW; quoting per Microsoft CRT
// rules preserves spaces, tabs, quotes, and trailing backslashes without invoking cmd.exe.
std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (std::size_t i = 0; i < arg.size();) {
    std::size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
    if (i == arg.size()) {
      out.append(slashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(slashes, L'\\');
      out.push_back(arg[i]);
    }
    ++i;
  }
  out.push_back(L'"');
  return out;
}
#endif

}  // namespace

// ---- MappedFile -----------------------------------------------------------------------------------------------------

MappedFile::MappedFile(const fs::path& path) {
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw std::runtime_error(path.string() + ": cannot open (win32 error " + std::to_string(GetLastError()) + ")");
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": cannot stat (win32 error " + std::to_string(err) + ")");
  }
  size_ = static_cast<std::size_t>(li.QuadPart);
  if (size_ == 0) {
    CloseHandle(file);
    return;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": CreateFileMappingW failed (win32 error " + std::to_string(err) + ")");
  }
  void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": MapViewOfFile failed (win32 error " + std::to_string(err) + ")");
  }
  data_ = static_cast<const std::byte*>(view);
  file_handle_ = file;
  map_handle_ = map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error(path.string() + ": not a regular file");
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    return;
  }
  void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);  // the mapping outlives the file descriptor
  if (view == MAP_FAILED) {
    size_ = 0;
    throw std::runtime_error(path.string() + ": cannot map: " + std::strerror(err));
  }
  data_ = static_cast<const std::byte*>(view);
  fd_ = -1;
#endif
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr))
#else
      fd_(std::exchange(other.fd_, -1))
#endif
{
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  map_handle_ = std::exchange(other.map_handle_, nullptr);
#else
  fd_ = std::exchange(other.fd_, -1);
#endif
  return *this;
}

void MappedFile::close() noexcept {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_) {
    ::munmap(const_cast<std::byte*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
  if (data_ && size_ > 0) ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
#endif
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
  (void)offset;
  (void)bytes;
#else
  if (!data_ || size_ == 0 || offset >= size_) return;
  const std::size_t pg = os_page_size();
  const std::size_t begin = (offset + pg - 1) / pg * pg;
  const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
  if (begin < end) ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#endif
}

// ---- Hugepage-aligned host RAM --------------------------------------------------------------------------------------

void* alloc_hugepage(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_hugepage: size must be nonzero");
#ifdef _WIN32
  // [Agent] VirtualAlloc returns 64 KiB-aligned addresses; adding kHugePage (2 MiB) guarantees at least 64 KiB of
  // headroom before the 2 MiB-aligned start so the original base pointer can be stashed at start[-1] for VirtualFree.
  const std::size_t span = bytes + kHugePage;
  void* raw = VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!raw) throw std::runtime_error("alloc_hugepage: VirtualAlloc of " + std::to_string(span) + " bytes failed");
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + kHugePage) & ~(std::uintptr_t(kHugePage) - 1);
  reinterpret_cast<void**>(start)[-1] = raw;
  return reinterpret_cast<void*>(start);
#else
  // [Agent] Map one huge page more than needed and trim both page-aligned ends so the region starts on a 2 MiB
  // boundary and Linux transparent hugepages can back it cleanly (fewer faults and faster cudaHostRegister).
  const std::size_t mapped = round_up_page(bytes);
  const std::size_t span = mapped + kHugePage;
  void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) throw std::runtime_error("alloc_hugepage: mmap of " + std::to_string(span) + " bytes failed");
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + kHugePage - 1) & ~(std::uintptr_t(kHugePage) - 1);
  if (start > base) ::munmap(raw, start - base);
  if (base + span > start + mapped) ::munmap(reinterpret_cast<void*>(start + mapped), base + span - start - mapped);
  void* ptr = reinterpret_cast<void*>(start);
  ::madvise(ptr, mapped, MADV_HUGEPAGE);
  return ptr;
#endif
}

void free_hugepage(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
#ifdef _WIN32
  (void)bytes;
  void* raw = reinterpret_cast<void**>(ptr)[-1];
  VirtualFree(raw, 0, MEM_RELEASE);
#else
  if (bytes == 0) return;
  ::munmap(ptr, round_up_page(bytes));
#endif
}

// ---- Host memory, TTY, paths, env, process --------------------------------------------------------------------------

std::size_t host_mem_total_bytes() noexcept {
  if (const std::size_t over = host_mem_override_bytes(); over > 0) return over;
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  return GlobalMemoryStatusEx(&st) ? static_cast<std::size_t>(st.ullTotalPhys) : 0;
#else
  return read_proc_meminfo().total;
#endif
}

std::size_t host_mem_available_bytes() noexcept {
  const std::size_t over = host_mem_override_bytes();
  std::size_t avail = 0;
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) avail = static_cast<std::size_t>(st.ullAvailPhys);
#else
  avail = read_proc_meminfo().available;
#endif
  if (over > 0) return avail > 0 ? std::min(avail, over) : over;
  return avail;
}

bool is_tty(int fd) noexcept {
  if (fd < 0) return false;
#ifdef _WIN32
  return ::_isatty(fd) != 0;
#else
  return ::isatty(fd) != 0;
#endif
}

int terminal_cols(int fd) noexcept {
  if (fd < 0) return 0;
#ifdef _WIN32
  HANDLE h = INVALID_HANDLE_VALUE;
  if (fd == 1) h = GetStdHandle(STD_OUTPUT_HANDLE);
  else if (fd == 2) h = GetStdHandle(STD_ERROR_HANDLE);
  else {
    const std::intptr_t osf = ::_get_osfhandle(fd);
    if (osf != -1) h = reinterpret_cast<HANDLE>(osf);
  }
  if (h == INVALID_HANDLE_VALUE || h == nullptr) return 0;
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (!GetConsoleScreenBufferInfo(h, &info)) return 0;
  const int cols = int(info.srWindow.Right) - int(info.srWindow.Left) + 1;
  return cols > 0 ? cols : 0;
#else
  struct winsize ws {};
  if (::ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return int(ws.ws_col);
  return 0;
#endif
}

fs::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#else
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return (!ec && !exe.empty()) ? exe.parent_path() : fs::path{};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
  if (const std::string p = env_var("USERPROFILE"); !p.empty()) return fs::path(p);
  const std::string drive = env_var("HOMEDRIVE"), path = env_var("HOMEPATH");
  if (!drive.empty() && !path.empty()) return fs::path(drive + path);
  return {};
#else
  const std::string p = env_var("HOME");
  return p.empty() ? fs::path{} : fs::path(p);
#endif
}

std::string env_var(const char* name) {
  if (!name || !*name) return {};
#ifdef _WIN32
  char* buf = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
  std::string out(buf);
  std::free(buf);
  return out;
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string{};
#endif
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

bool is_executable(const fs::path& path) noexcept {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
#ifdef _WIN32
  return true;
#else
  return ::access(path.c_str(), X_OK) == 0;
#endif
}

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept {
  if (!cmd || !mode) return nullptr;
#ifdef _WIN32
  return ::_popen(cmd, mode);
#else
  return ::popen(cmd, mode);
#endif
}

int pclose_cmd(std::FILE* pipe) noexcept {
  if (!pipe) return -1;
#ifdef _WIN32
  return ::_pclose(pipe);
#else
  const int status = ::pclose(pipe);
  if (status < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes) {
  if (args.empty()) throw std::invalid_argument("run_subprocess_stdin: empty argv");
  if (stdin_bytes > 0 && !stdin_data) throw std::invalid_argument("run_subprocess_stdin: null stdin_data");
#ifdef _WIN32
  std::wstring cmdline;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(args[i]));
  }
  SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE child_rd = nullptr, parent_wr = nullptr;
  if (!CreatePipe(&child_rd, &parent_wr, &sa, 0))
    throw std::runtime_error("run_subprocess_stdin: CreatePipe failed");
  SetHandleInformation(parent_wr, HANDLE_FLAG_INHERIT, 0);

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = child_rd;
  si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  CloseHandle(child_rd);
  if (!ok) {
    const DWORD err = GetLastError();
    CloseHandle(parent_wr);
    throw std::runtime_error("run_subprocess_stdin: CreateProcessW failed (win32 error " + std::to_string(err) + ")");
  }

  std::exception_ptr write_err;
  try {
    const auto* p = static_cast<const std::uint8_t*>(stdin_data);
    for (std::size_t sent = 0; sent < stdin_bytes;) {
      const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(stdin_bytes - sent, std::size_t(64) << 20));
      DWORD wrote = 0;
      if (!WriteFile(parent_wr, p + sent, chunk, &wrote, nullptr) || wrote == 0)
        throw std::runtime_error("run_subprocess_stdin: WriteFile failed (win32 error " + std::to_string(GetLastError()) + ")");
      sent += wrote;
    }
  } catch (...) {
    write_err = std::current_exception();
  }
  CloseHandle(parent_wr);

  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  if (write_err) std::rethrow_exception(write_err);
  return static_cast<int>(code);
#else
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  int pipefd[2];
  if (::pipe(pipefd) != 0) throw std::runtime_error("run_subprocess_stdin: pipe() failed");

  // [Agent] Use posix_spawnp (vfork-based) instead of fork() to avoid CUDA page-table COW stalls (~38 s vs <1 ms).
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  if (pipefd[0] != STDIN_FILENO) {
    posix_spawn_file_actions_adddup2(&actions, pipefd[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipefd[0]);
  }
  posix_spawn_file_actions_addclose(&actions, pipefd[1]);

  pid_t pid = -1;
  const int spawn_rc = ::posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (spawn_rc != 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    throw std::runtime_error("run_subprocess_stdin: posix_spawnp failed: " + std::string(std::strerror(spawn_rc)));
  }
  ::close(pipefd[0]);
  static const bool sigpipe_ignored = (std::signal(SIGPIPE, SIG_IGN), true);
  (void)sigpipe_ignored;

  std::exception_ptr write_err;
  try {
    const auto* p = static_cast<const std::uint8_t*>(stdin_data);
    for (std::size_t sent = 0; sent < stdin_bytes;) {
      const ssize_t n = ::write(pipefd[1], p + sent, stdin_bytes - sent);
      if (n > 0) sent += static_cast<std::size_t>(n);
      else if (n < 0 && errno == EINTR) continue;
      else throw std::runtime_error("run_subprocess_stdin: write failed: " + std::string(std::strerror(errno)));
    }
  } catch (...) {
    write_err = std::current_exception();
  }
  ::close(pipefd[1]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  if (write_err) std::rethrow_exception(write_err);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

}  // namespace h3::os
