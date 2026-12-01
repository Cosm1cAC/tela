// The vision tower: the sheet and the guide's 2-frame blocks in, per picture the merged rows and the three DeepStack
// features out, as the LM reads them (BF16, spans in presentation order).
#pragma once

#include "core/ring.h"
#include "models/text/encoder.h"
#include "models/text/tokens.h"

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

// Device outputs of one vision call (allocated by caller); outputs are [merged rows, 5120] each, spans back to back.
struct VisionOut {
  __nv_bfloat16* merged = nullptr;
  __nv_bfloat16* deepstack[3] = {};
};

std::size_t vision_bytes(std::span<const Span> spans);  // scratch for the patches, the FP32 residual and the block buffers
void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream);
// Streams the vision tower pieces (3 for INT8, 5 for W4) through `ring`, releasing each piece as it finishes.
void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream);

}  // namespace h3::text_encoder
