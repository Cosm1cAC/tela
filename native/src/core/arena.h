// Device memory that lives at most one render: buffers placed by lifetime in one allocation, sized before the render.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace h3 {

// One buffer and the first and last phase that use it, in the render's phase order (step * phases_per_step + phase).
// A buffer used across steps (the request's tensors, a plan's per-block state) spans the whole render.
struct Slot {
  std::size_t bytes = 0;
  int first = 0, last = 0;
};

struct Placement {
  std::vector<std::size_t> offsets;  // one per slot
  std::size_t peak = 0;
};

// [Agent] Largest first, ties by `first` ascending, each at the lowest aligned offset that overlaps no placed slot whose
// phase range intersects its own. The tie rule makes equal-size slots stack in time order, so the peak equals the most
// bytes alive at one phase whenever all slots have one size.
Placement place(std::span<const Slot> slots, std::size_t align = 256);

class Arena {
 public:
  Arena() = default;
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Re-allocates when the placed peak changes, up or down (a switched-off big branch LoRA gives its scratch back).
  // Called before a render or in h3_set, never inside a render.
  void resize(std::size_t bytes);
  void release();  // after a parked render: activations are dead between renders
  std::byte* at(std::size_t offset) const { return base_ + offset; }
  std::size_t capacity() const { return capacity_; }  // bytes allocated now (the engine reports it)

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
};

}  // namespace h3
