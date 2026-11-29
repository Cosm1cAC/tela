// The reblock planner's test hooks, defined next to reblock() and absent from its public header. Both are null in a render.
//   margin  [heads, video_tokens, 2], initialised to +inf by the caller: for every row, the smallest distance between its
//           score and a tree cutoff at the root and below it, so near-ties can be told from real differences;
//   teacher a permutation like key_permutation: every node below the root takes its rows from it instead of from the level
//           above, so a level is judged on the reference's own membership (one row flipped at a near-tie changes every
//           landmark below it).
#pragma once

#include "kernels/attn/spark/reblock.h"

namespace h3::attn {

void reblock_probed(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
                    std::int32_t* key_permutation, float* margin, const std::int32_t* teacher, cudaStream_t stream);

}  // namespace h3::attn
