#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <utility>

namespace h3::gpu {

class Stream {
 public:
  Stream() = default;
  explicit Stream(bool non_blocking, bool drain_on_destroy = false) : drain_(drain_on_destroy) {
    if (non_blocking)
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    else
      CUDA_CHECK(cudaStreamCreate(&stream_));
  }
  ~Stream() noexcept { reset(); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& o) noexcept : stream_(std::exchange(o.stream_, nullptr)), drain_(std::exchange(o.drain_, false)) {}
  Stream& operator=(Stream&& o) noexcept {
    if (this != &o) {
      reset();
      stream_ = std::exchange(o.stream_, nullptr);
      drain_ = std::exchange(o.drain_, false);
    }
    return *this;
  }

  static Stream create(bool non_blocking = true, bool drain_on_destroy = false) {
    return Stream(non_blocking, drain_on_destroy);
  }

  void reset() noexcept {
    if (stream_) {
      if (drain_) drain_teardown(stream_);
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    drain_ = false;
  }

  cudaStream_t get() const noexcept { return stream_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }
  operator cudaStream_t() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool drain_ = false;
};

class Event {
 public:
  Event() = default;
  explicit Event(unsigned flags) { CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags)); }
  ~Event() noexcept { reset(); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&& o) noexcept : event_(std::exchange(o.event_, nullptr)) {}
  Event& operator=(Event&& o) noexcept {
    if (this != &o) {
      reset();
      event_ = std::exchange(o.event_, nullptr);
    }
    return *this;
  }

  static Event create(unsigned flags = cudaEventDisableTiming) { return Event(flags); }

  void reset() noexcept {
    if (event_) {
      cudaEventDestroy(event_);
      event_ = nullptr;
    }
  }

  void record(cudaStream_t s) const { CUDA_CHECK(cudaEventRecord(event_, s)); }
  void wait_on(cudaStream_t s) const { CUDA_CHECK(cudaStreamWaitEvent(s, event_)); }
  void sync() const { CUDA_CHECK(cudaEventSynchronize(event_)); }
  void sync_nothrow() const noexcept {
    if (event_) cudaEventSynchronize(event_);
  }

  cudaEvent_t get() const noexcept { return event_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }
  operator cudaEvent_t() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(cudaStream_t s) noexcept : stream_(s) {}
  ~StreamSyncGuard() noexcept { sync(); }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;

  void dismiss() noexcept { synced_ = true; }
  void sync() noexcept {
    if (synced_) return;
    synced_ = true;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream_, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone)
      drain_teardown(stream_);
  }

 private:
  cudaStream_t stream_ = nullptr;
  bool synced_ = false;
};

}
