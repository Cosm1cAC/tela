// One model evaluation: the step's input rows, 50 blocks, the final layer, the denoised latents.
#include "models/dit/sampler.h"

#include "core/check.h"
#include "kernels/embed/embed.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace h3::model {

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream) {
  evaluate_with_capture(model, request, step, attention, x_in, denoised, nullptr, stream);
}

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const layout::Layout& layout = request.layout;
  const float sigma = request.sigmas[step];
  const Modulation mod = assign_modulation(request, sigma);
  const float* x_audio = x_in + b.latents.video_floats;

  // [Agent] The sampler carries the audio scaled onto the video schedule; the model reads the stream's own latent, so
  // the audio rows are packed times the carry sigma_a / sigma_v (MiniMaxH3Model.forward).
  const float sigma_v = std::max(sigma, 1e-6f);
  const float carry =
      request.audio_scale == 1.f ? 1.f : shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x_in, request.video_t, request.video_h, request.video_w, b.video_rows, stream);
  if (request.audio_t > 0) embed::pack_audio(x_audio, request.audio_t, carry, b.audio_rows, stream);

  // [Agent] Every segment's rows go to its engine rows: the refined text, the condition rows (in ComfyUI's order, as the request
  // holds them), the two targets.
  int cond_video = 0, cond_audio = 0;
  for (const layout::Segment& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    __nv_bfloat16* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in, w.video_patch,
                       w.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in, w.audio_patch,
                       w.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        embed::project(b.audio_rows, n, audio_in, w.audio_patch, w.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.video_patch, w.video_patch_bias, to, stream);
        break;
    }
  }

  const int steps = int(request.sigmas.size()) - 1;
  std::optional<Ring> ring;
  if (model.resident_blocks < block_count) {
    if (b.stream_ring == nullptr ||
        model.stream_pieces.copies.size() != std::size_t(block_count - model.resident_blocks)) {
      throw std::logic_error("evaluate: stream_ring or stream_pieces not prepared for streamed blocks");
    }
    ring.emplace(model.stream_pieces, 2, static_cast<std::byte*>(b.stream_ring), stream);
    ring->prefetch();  // start copying blocks [R, R+1] while resident blocks [0..R-1] execute
  }
  for (int block = 0; block < block_count; ++block) {
    const plan::Position at{.step = step, .steps = steps, .block = block, .layout = &layout};
    if (block < model.resident_blocks) {
      run_block(model, w.blocks[block], at, mod, attention, b.h, stream);
    } else {
      const int piece = block - model.resident_blocks;
      const std::byte* slot = ring->acquire(piece);
      const Block local = rebase_block(w.blocks[block], model.heap.base_address() + w.block_offset[block], std::uintptr_t(slot));
      run_block(model, local, at, mod, attention, b.h, stream);
      ring->release(piece);
    }
    if (model.progress && model.progress->on_block && (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, step, steps, block + 1, block_count, stream);
    }
  }

  // [Agent] Always run the video head; run the audio head only when audio is generated (not forced all-0 mask),
  // preserving 0-diff parity and zero extra work in forced-audio mode.
  const auto video = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::video; });
  const float* curve = b.curve + std::size_t(step) * b.timesteps * curve_dim;
  if (capture != nullptr) {
    const int v_rows = video->end - video->begin;
    const __nv_bfloat16* vh = b.h + std::size_t(layout.engine_row[video->begin]) * hidden;
    if (capture->video_h)
      CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    if (capture->t_emb)
      CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                 std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  norm::project_adaln(curve, int(mod.timesteps.size()), w.head_adaln, w.head_adaln_bias,
                      2 * hidden, b.head_adaln, stream);
  const float* shift = b.head_adaln + std::size_t(mod.video_t) * 2 * hidden;
  embed::run_head(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, video->end - video->begin,
                  w.head_norm, eps, shift, shift + hidden, w.video_head, w.video_head_bias, video_in, b.head_rows, stream);
  embed::denoise(b.head_rows, request.video_t, request.video_h, request.video_w, x_in, sigma, denoised, stream);
  if (request.audio_t > 0) {
    const bool audio_forced =
        !request.mask_audio.empty() && std::all_of(request.mask_audio.begin(), request.mask_audio.end(), [](float m) { return m == 0.f; });
    if (audio_forced) {
      CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                                 (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      const auto audio = std::find_if(layout.segments.begin(), layout.segments.end(),
                                      [](const layout::Segment& segment) { return segment.kind == layout::Kind::audio; });
      const float* ashift = b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden;
      embed::run_head(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, audio->end - audio->begin,
                      w.head_norm, eps, ashift, ashift + hidden, w.audio_head, w.audio_head_bias, audio_in, b.head_rows, stream);
      const float sigma_a = request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
      embed::denoise_audio(b.head_rows, request.audio_t, x_audio, sigma, sigma_a, request.audio_scale,
                           denoised + b.latents.video_floats, stream);
    }
  }
}

}  // namespace h3::model
