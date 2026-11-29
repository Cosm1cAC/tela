// Cross-platform OS primitives (Linux + Windows): mmap, 2 MiB hugepage RAM, host RAM queries, TTY, subprocess, paths.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::os {

class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  void advise_sequential() const noexcept;
  void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

 private:
  void close() noexcept;
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

// 2 MiB-aligned anonymous host RAM (MADV_HUGEPAGE on Linux, VirtualAlloc on Windows).
void* alloc_hugepage(std::size_t bytes);
void free_hugepage(void* ptr, std::size_t bytes) noexcept;

std::size_t host_mem_available_bytes() noexcept;
std::size_t host_mem_total_bytes() noexcept;
bool is_tty(int fd) noexcept;
int terminal_cols(int fd) noexcept;
std::filesystem::path executable_dir();
std::filesystem::path home_dir();
std::string env_var(const char* name);
std::uint64_t process_id() noexcept;
bool is_executable(const std::filesystem::path& path) noexcept;

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept;
int pclose_cmd(std::FILE* pipe) noexcept;

// Direct argv subprocess without a shell, piping `stdin_data` to child stdin and returning its exit code (-1 on signal).
int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes);

}  // namespace h3::os
