#pragma once

#include "core/cuda_raii.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace h3 {

class PinnedUploader {
 public:
  static constexpr std::size_t k_default_slot_bytes = std::size_t(64) << 20;
  static constexpr std::size_t k_min_chunk_bytes = std::size_t(256) << 10;
  static constexpr std::size_t k_parallel_min_bytes = std::size_t(4) << 20;
  static constexpr std::size_t k_headroom_bytes = std::size_t(512) << 20;
  static constexpr int k_default_threads = 4;

  explicit PinnedUploader(const char* note_tag = "uploader_unpinned",
                          std::size_t slot_bytes = k_default_slot_bytes,
                          int threads = k_default_threads);
  ~PinnedUploader() noexcept;
  PinnedUploader(const PinnedUploader&) = delete;
  PinnedUploader& operator=(const PinnedUploader&) = delete;

  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream);
  void drain() noexcept;
  bool ready() const noexcept { return ready_; }

 private:
  void copy_fast(std::byte* dst, const std::byte* src, std::size_t bytes);
  void worker_loop(int tid);
  void release() noexcept;

  std::size_t slot_bytes_ = k_default_slot_bytes;
  int threads_ = k_default_threads;
  std::unique_ptr<Pinned> buf_[2];
  gpu::Event done_[2];
  bool in_flight_[2] = {false, false};
  int slot_ = 0;
  bool ready_ = false;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::byte* job_dst_ = nullptr;
  const std::byte* job_src_ = nullptr;
  std::size_t job_bytes_ = 0;
  std::uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

}
