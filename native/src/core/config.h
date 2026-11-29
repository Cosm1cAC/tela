// The H3 DiT's constants, one table for the kernels and the model; weights.cpp checks every shape-bearing one against the
// checkpoint at load.
#pragma once

namespace h3::model {

inline constexpr int block_count = 50;
inline constexpr int refiner_block_count = 2;
inline constexpr int hidden = 5376;
inline constexpr int heads = 56;
inline constexpr int head_dim = 128;
inline constexpr int ffn = 14336;          // FC1 writes 2 * ffn (SwiGLU halves)
inline constexpr int text_dim = 5120;      // Qwen3-VL layer-50 states
inline constexpr int latent_channels = 24; // video latent channels
inline constexpr int patch = 2;           // a video token is a 2 x 2 cell of the latent
inline constexpr int video_in = latent_channels * patch * patch;  // 96
inline constexpr int audio_in = 32;        // audio latent channels
inline constexpr int audio_streams = 2;    // stereo: the audio latent is [32, 2, steps]
inline constexpr int curve_dim = 8;        // AdaLN curve basis
inline constexpr int curve_rows = 1025;
inline constexpr int rope_freqs = 16;      // per axis (t, h, w): rotation dim 96 of 128
inline constexpr int modalities = 3;       // AdaLN tags: video 0, text 1, audio 2
inline constexpr int mlp_rows = 4096;      // MLP row chunk (the workflow's chunked feed-forward)
inline constexpr float eps = 1e-5f;        // norm, qk norm and final norm
inline constexpr float shift_video = 12.f; // the model's sigma shifts (MiniMaxH3Model defaults)
inline constexpr float shift_audio = 3.f;

}  // namespace h3::model
