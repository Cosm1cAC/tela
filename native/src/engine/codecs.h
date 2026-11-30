// Async encode overlap controls shared between engine::Cache and engine::Codecs.
#pragma once

namespace h3::engine {

// Returns true when VRAM headroom (>= 7.5 GiB free and >= 18 GiB total/budget) allows running
// Qwen3-VL encode_prompt concurrently with Video/Audio VAE encode on an independent non-blocking CUDA stream.
bool should_overlap_encode();

// Marks whether encode_prompt is executing concurrently with VAE encoders (skips DiT arena.release()
// and routes text_encoder::encode onto Codecs' dedicated non-blocking prompt_stream).
void set_encode_overlap(bool active);

}  // namespace h3::engine
