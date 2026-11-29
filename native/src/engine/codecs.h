// Runtime VRAM budget, host-RAM lifecycle, and async encode overlap controls for engine::Codecs.
#pragma once

#include <cstddef>

namespace h3::engine {

class Codecs;

// [Agent] Sets the active VRAM ceiling (bytes, 0 = auto) and whether codecs stay resident across renders (h3 serve).
// Propagates vram_budget to text_encoder, vae::Encoder, and vae::Decoder and applies host-RAM eviction immediately.
void configure_codecs(Codecs& codecs, std::size_t vram_budget, bool is_preload_codecs);

// [Agent] Returns true when VRAM headroom (>= 7.5 GiB free and >= 18 GiB total/budget) allows running
// Qwen3-VL encode_prompt concurrently with Video/Audio VAE encode on an independent non-blocking CUDA stream.
bool should_overlap_encode();

// [Agent] Marks whether encode_prompt is executing concurrently with VAE encoders (skips DiT arena.release()
// and routes text_encoder::encode onto Codecs' dedicated non-blocking prompt_stream).
void set_encode_overlap(bool active);

}  // namespace h3::engine
