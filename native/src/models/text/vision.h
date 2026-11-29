// The vision tower: the sheet and the guide's 2-frame blocks in, per picture the merged rows and the three DeepStack
// features out, as the LM reads them (BF16, spans in presentation order).
#pragma once

#include "core/ring.h"
#include "models/text/encoder.h"
#include "models/text/tokens.h"
#include "models/text/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <span>

namespace h3::text_encoder {

// One span to encode: the sheet (one picture in both temporal slots) or a guide block (two consecutive frames).
struct Span {
  Picture first, second;  // second == first for the sheet and for the odd-count pad
  Grid grid;
};

// Device memory of one call, from vision_bytes(); outputs are [merged rows, 5120] each, spans back to back.
struct VisionOut {
  __nv_bfloat16* merged = nullptr;
  __nv_bfloat16* deepstack[3] = {};
};

std::size_t vision_bytes(std::span<const Span> spans);  // scratch for the patches, the FP32 residual and the block buffers
// [Agent] Takes the ring, not a view: it acquires V0, runs the patch embed, blocks 0-8 and DeepStack merger 0, and
// releases V0 before acquiring V1, so LM layer 0's copy lands in V0's slot while blocks 9-26 run (same for V1 and V2).
void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream);
void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream);

}  // namespace h3::text_encoder
