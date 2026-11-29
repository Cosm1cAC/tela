// Native PTX s8xs4 W4A8 GEMM (128x256x64 CTA, WM=64xWN=64, 4-stage cp.async A+B_s4 + 2-stage unpacked B_s8):
// Streams packed s4 weights from DRAM via 4-stage cp.async.cg.16 (2x lower weight DRAM bandwidth than INT8, 256 ops/B
// arithmetic intensity, zero blocking LDG stalls), unpacks B_s4->B_s8 cooperatively from SMEM once per CTA (9-instr
// 8-nibble SWAR -> STS.128), and executes 64 back-to-back ldmatrix_x4 + mma.m16n8k32.s32.s8.s8 per K-tile with full
// group-256 INT32 accumulation (1 rescale per 256 K into 1/64-scaled __half2), fused BF16 SVD residual, and
// Plain/Bias/Gate/DualSwiGLU epilogues — 0 register spills across all 15 instantiations on sm_86 and sm_89.
#include "kernels/linear/int4_common.cuh"

#include <atomic>
#include <stdexcept>
#include <string>

namespace h3::linear::w4a8 {
namespace {

using namespace int4::detail;

constexpr int kBM_W4A8 = 128;
constexpr int kBN_W4A8 = 256;
constexpr int kBK_W4A8 = 64;        // 64 bytes/row = 4 x 16B chunks -> swizzle64_offset for A and unpacked B_s8
constexpr int kStages_W4A8 = 4;     // 4-stage cp.async for A (8KB) + B_s4 (8KB) -> zero DRAM stall
constexpr int kThreads_W4A8 = 256;  // 8 warps: 2 along M (WM=64 -> 4 m16), 4 along N (WN=64 -> 8 n8)

struct SmemMainloopW4A8 {
  alignas(128) std::int8_t A[kStages_W4A8][kBM_W4A8 * kBK_W4A8];            // 32,768 B (4 x 8 KB)
  alignas(128) std::uint8_t B_s4[kStages_W4A8][kBN_W4A8 * (kBK_W4A8 / 2)];  // 32,768 B (4 x 8 KB, linear 32B/row)
  alignas(128) std::int8_t B_s8[2][kBN_W4A8 * kBK_W4A8];                    // 32,768 B (2 x 16 KB, swizzle64_offset)
};  // 98,304 B (96 KB)

struct SmemSvdW4A8 {
  alignas(128) __nv_bfloat16 T[kBM_W4A8 * kRankTile];    // 16,384 B
  alignas(128) __nv_bfloat16 Lup[kBN_W4A8 * kRankTile];  // 32,768 B
};

struct SmemEpilogueW4A8 {
  alignas(128) __nv_bfloat16 plain[kBM_W4A8 * (kBN_W4A8 + 8)];  // 67,584 B
};

union SmemUnionW4A8 {
  SmemMainloopW4A8 main;
  SmemSvdW4A8 svd;
  SmemEpilogueW4A8 epi;
};

constexpr std::size_t kSmemBytesW4A8 = sizeof(SmemUnionW4A8);
static_assert(kSmemBytesW4A8 == 98304 && kSmemBytesW4A8 <= 101376);

__device__ __forceinline__ void mma_s8_m16n8k32_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                     std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                     std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                     std::uint32_t b1) {
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_s8_m16n8k32_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                    std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                    std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// [Agent] 9-instruction SWAR signed 4-bit -> signed 8-bit unpack of 8 consecutive nibbles [n0..n7] into two
// uint32_t registers: lo=[s8(n0..n3)], hi=[s8(n4..n7)]. (w & 0x08080808)*30 + (w & 0x0F0F0F0F) sign-extends
// 4 nibbles in 1 IMAD with independent mask ops and zero cross-byte carry; __byte_perm restores K-order.
__device__ __forceinline__ void unpack_s4x8_to_s8x8(std::uint32_t w, std::uint32_t& out_lo, std::uint32_t& out_hi) {
  const std::uint32_t w_hi = w >> 4;
  const std::uint32_t even = w & 0x0F0F0F0Fu;
  const std::uint32_t odd = w_hi & 0x0F0F0F0Fu;
  const std::uint32_t se_even = (w & 0x08080808u) * 30u + even;
  const std::uint32_t se_odd = (w_hi & 0x08080808u) * 30u + odd;
  out_lo = __byte_perm(se_even, se_odd, 0x5140u);
  out_hi = __byte_perm(se_even, se_odd, 0x7362u);
}

__device__ __forceinline__ void unpack_and_store_b32(uint4 packed, std::int8_t* dst0, std::int8_t* dst1) {
  uint4 u0, u1;
  unpack_s4x8_to_s8x8(packed.x, u0.x, u0.y);
  unpack_s4x8_to_s8x8(packed.y, u0.z, u0.w);
  unpack_s4x8_to_s8x8(packed.z, u1.x, u1.y);
  unpack_s4x8_to_s8x8(packed.w, u1.z, u1.w);
  *reinterpret_cast<uint4*>(dst0) = u0;
  *reinterpret_cast<uint4*>(dst1) = u1;
}

__device__ __forceinline__ void map_cta_swizzle_w4a8(int linear_cta, int m_tiles, int n_tiles, bool n_serpentine,
                                                     int& tile_m, int& tile_n) {
  if (n_serpentine) {
    // [Agent] BN=256 is 2x wider than int4's BN=128, so group 4 N-tiles (1024 cols) to fit 6 MiB L2 on sm_86.
    constexpr int kGrpN = 4;
    const int group_ctas = kGrpN * m_tiles;
    const int group_id = linear_cta / group_ctas;
    const int first_n = group_id * kGrpN;
    const int gn = min(kGrpN, n_tiles - first_n);
    const int in_group = linear_cta - group_id * group_ctas;
    tile_n = first_n + (in_group % gn);
    tile_m = in_group / gn;
    if (group_id & 1) tile_m = m_tiles - 1 - tile_m;
  } else {
    map_cta_swizzle(linear_cta, m_tiles, n_tiles, false, tile_m, tile_n);
  }
}

struct W4A8GemmArgs {
  const std::int8_t* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, rank;
  bool n_serpentine;
};

template <EpilogueKind Epilogue, int GroupSize, bool HasBias = false>
__global__ void __launch_bounds__(kThreads_W4A8, 1)
    gemm_w4a8_kernel(W4A8GemmArgs a) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnionW4A8& sm = *reinterpret_cast<SmemUnionW4A8*>(smem_raw);

  const int N_half = a.N >> 1;
  const int n_tiles_total =
      (Epilogue == EpilogueKind::DualSwiGLU) ? ((N_half + 127) / 128) : ((a.N + kBN_W4A8 - 1) / kBN_W4A8);
  const int m_tiles_total = (a.M + kBM_W4A8 - 1) / kBM_W4A8;
  int tile_m = 0, tile_n = 0;
  map_cta_swizzle_w4a8(blockIdx.x, m_tiles_total, n_tiles_total, a.n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM_W4A8;
  const int bn = (Epilogue == EpilogueKind::DualSwiGLU) ? (tile_n * 128) : (tile_n * kBN_W4A8);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;  // 0..1 (WM = 64 -> 4 m16 tiles)
  const int wn = warp & 3;   // 0..3 (WN = 64 -> 8 n8 tiles)
  const int gid = lane >> 2; // 0..7
  const int t4 = lane & 3;   // 0..3

  const int k_bytes = a.K >> 1;
  constexpr int kTilesPerGroup = GroupSize / kBK_W4A8;  // 4 (g256), 2 (g128), 1 (g64)
  const int num_k_tiles = a.K / kBK_W4A8;
  const int num_groups = a.K / GroupSize;

  auto global_n_row = [&](int r) -> int {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return (r < 128) ? (bn + r) : (N_half + bn + (r - 128));
    else
      return bn + r;
  };
  auto valid_n_row = [&](int r) -> bool {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return (r < 128) ? (bn + r < N_half) : (bn + (r - 128) < N_half);
    else
      return (bn + r) < a.N;
  };

  // Precomputed cooperative load/unpack offsets (256 threads: 2 x 16B for A, 2 x 16B for B_s4).
  const int a_r0 = tid >> 2, a_c = tid & 3;
  const int a_smem_0 = swizzle64_offset(a_r0, a_c);
  const int a_smem_1 = swizzle64_offset(a_r0 + 64, a_c);
  const bool a_v0 = (bm + a_r0) < a.M;
  const bool a_v1 = (bm + a_r0 + 64) < a.M;
  const std::int8_t* a_gptr0 = a.q_x + std::size_t(min(bm + a_r0, a.M - 1)) * a.K + a_c * 16;
  const std::int8_t* a_gptr1 = a.q_x + std::size_t(min(bm + a_r0 + 64, a.M - 1)) * a.K + a_c * 16;

  const int b_r0 = tid >> 1, b_r1 = b_r0 + 128, b_h = tid & 1;
  const bool b_v0 = valid_n_row(b_r0);
  const bool b_v1 = valid_n_row(b_r1);
  const std::uint8_t* b_gptr0 = a.q_w + std::size_t(min(global_n_row(b_r0), a.N - 1)) * k_bytes + b_h * 16;
  const std::uint8_t* b_gptr1 = a.q_w + std::size_t(min(global_n_row(b_r1), a.N - 1)) * k_bytes + b_h * 16;
  const int bs4_off0 = tid * 16;
  const int bs4_off1 = (tid + 256) * 16;
  const int bs8_0a = swizzle64_offset(b_r0, b_h * 2);
  const int bs8_0b = swizzle64_offset(b_r0, b_h * 2 + 1);
  const int bs8_1a = swizzle64_offset(b_r1, b_h * 2);
  const int bs8_1b = swizzle64_offset(b_r1, b_h * 2 + 1);

  auto issue_stage = [&](int kt, int st) {
    cp_async_cg_16(sm.main.A[st] + a_smem_0, a_gptr0 + kt * kBK_W4A8, a_v0);
    cp_async_cg_16(sm.main.A[st] + a_smem_1, a_gptr1 + kt * kBK_W4A8, a_v1);
    cp_async_cg_16(sm.main.B_s4[st] + bs4_off0, b_gptr0 + kt * 32, b_v0);
    cp_async_cg_16(sm.main.B_s4[st] + bs4_off1, b_gptr1 + kt * 32, b_v1);
    cp_async_commit();
  };

  auto unpack_stage = [&](int st_src, int st_dst) {
    const uint4 p0 = *reinterpret_cast<const uint4*>(sm.main.B_s4[st_src] + bs4_off0);
    const uint4 p1 = *reinterpret_cast<const uint4*>(sm.main.B_s4[st_src] + bs4_off1);
    unpack_and_store_b32(p0, sm.main.B_s8[st_dst] + bs8_0a, sm.main.B_s8[st_dst] + bs8_0b);
    unpack_and_store_b32(p1, sm.main.B_s8[st_dst] + bs8_1a, sm.main.B_s8[st_dst] + bs8_1b);
  };

  __half2 acc_h2[4][8][2];
  const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

  // 4-stage cp.async prologue: land kt=0 and kt=1, unpack B_s4[0]->B_s8[0], launch kt=2 in flight.
  if (num_k_tiles > 0) {
    issue_stage(0, 0);
    if (num_k_tiles > 1) issue_stage(1, 1);
    cp_async_wait<0>();
    __syncthreads();
    unpack_stage(0, 0);
    if (num_k_tiles > 2) issue_stage(2, 2);
  }
  __syncthreads();

  std::int32_t d[4][8][4];

#pragma unroll 1
  for (int g = 0; g < num_groups; ++g) {
#pragma unroll
    for (int sub = 0; sub < kTilesPerGroup; ++sub) {
      const int kt = g * kTilesPerGroup + sub;
      const int st = kt & 3;
      const int st_b = kt & 1;

      if (kt + 3 < num_k_tiles) issue_stage(kt + 3, (kt + 3) & 3);

      const std::int8_t* sA_cur = sm.main.A[st];
      const std::int8_t* sB_cur = sm.main.B_s8[st_b];

      // ks=0: 32 back-to-back IMMA.16832.S8.S8.
      {
        std::uint32_t fa[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sA_cur + swizzle64_offset(ra, lane >> 4));
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          std::uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11, sB_cur + swizzle64_offset(br, (lane >> 3) & 1));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (sub == 0) {
              mma_s8_m16n8k32_zero(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                   fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
              mma_s8_m16n8k32_zero(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                   fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
            } else {
              mma_s8_m16n8k32_acc(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                  fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
              mma_s8_m16n8k32_acc(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                  fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
            }
          }
        }
      }

      // Unpack B_s4[kt+1] (already landed in SMEM!) -> B_s8[(kt+1)&1] with zero DRAM latency.
      if (kt + 1 < num_k_tiles) unpack_stage((kt + 1) & 3, st_b ^ 1);

      // ks=1: 32 back-to-back IMMA.16832.S8.S8.
      {
        std::uint32_t fa[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sA_cur + swizzle64_offset(ra, 2 + (lane >> 4)));
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          std::uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11, sB_cur + swizzle64_offset(br, 2 + ((lane >> 3) & 1)));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            mma_s8_m16n8k32_acc(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
            mma_s8_m16n8k32_acc(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
          }
        }
      }

      if (kt + 2 < num_k_tiles) {
        if (kt + 3 < num_k_tiles) cp_async_wait<1>();
        else cp_async_wait<0>();
      }
      __syncthreads();
    }

    // Rescale ONCE per group (via L1-cached __ldg, 0 SMEM used, FP32 scale before 1/64-scaled __half2 accumulate).
    const __half* sx_grp = a.s_x + std::size_t(g) * a.s_x_stride;
    const __half* sw_grp = a.w_scale + std::size_t(g) * a.N;
    float sx[4][2];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = bm + wm * 64 + mi * 16 + gid;
      sx[mi][0] = (r0 < a.M) ? (__half2float(__ldg(&sx_grp[r0])) * (1.f / 64.f)) : 0.f;
      sx[mi][1] = (r0 + 8 < a.M) ? (__half2float(__ldg(&sx_grp[r0 + 8])) * (1.f / 64.f)) : 0.f;
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int b_base;
      if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
        b_base = (ni < 4) ? (wn * 32 + ni * 8) : (128 + wn * 32 + (ni - 4) * 8);
      else
        b_base = wn * 64 + ni * 8;
      const int n_col = global_n_row(b_base) + t4 * 2;
      const bool n_ok = valid_n_row(b_base);
      const float2 sw = n_ok ? __half22float2(__ldg(reinterpret_cast<const __half2*>(&sw_grp[n_col])))
                             : make_float2(0.f, 0.f);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const float s0 = sx[mi][0], s1 = sx[mi][1];
        const __half2 v01 = __floats2half2_rn(float(d[mi][ni][0]) * (s0 * sw.x), float(d[mi][ni][1]) * (s0 * sw.y));
        const __half2 v23 = __floats2half2_rn(float(d[mi][ni][2]) * (s1 * sw.x), float(d[mi][ni][3]) * (s1 * sw.y));
        acc_h2[mi][ni][0] = __hadd2(acc_h2[mi][ni][0], v01);
        acc_h2[mi][ni][1] = __hadd2(acc_h2[mi][ni][1], v23);
      }
    }
  }

  // Unpack 1/64-scaled __half2 accumulators back to FP32 (reusing dead int32 d[4][8][4] registers).
  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(acc_h2[mi][ni][0]);
      const float2 f23 = __half22float2(acc_h2[mi][ni][1]);
      acc[mi][ni][0] = f01.x * 64.f;
      acc[mi][ni][1] = f01.y * 64.f;
      acc[mi][ni][2] = f23.x * 64.f;
      acc[mi][ni][3] = f23.y * 64.f;
    }
  }

  // Fused BF16 SVD epilogue: acc += T[128, rank] @ Lup[256, rank]^T.
  if (a.rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
    std::uint8_t* sT_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.T);
    std::uint8_t* sL_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.Lup);
    if (a.rank == 32) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * kThreads_W4A8;
        const int row = idx >> 2, chunk = idx & 3;
        const int g_row = bm + row;
        const bool pred = (g_row < a.M);
        cp_async_cg_16(sT_ptr + swizzle64_offset(row, chunk),
                       a.lora_t + std::size_t(min(g_row, a.M - 1)) * 32 + chunk * 8, pred);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kThreads_W4A8;
        const int row = idx >> 2, chunk = idx & 3;
        const int g_row = global_n_row(row);
        const bool pred = valid_n_row(row);
        cp_async_cg_16(sL_ptr + swizzle64_offset(row, chunk),
                       a.lora_up + std::size_t(min(g_row, a.N - 1)) * 32 + chunk * 8, pred);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        std::uint32_t ta[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          const int ca = ks * 2 + (lane >> 4);
          ldmatrix_x4(ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], sT_ptr + swizzle64_offset(ra, ca));
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          const int bc = ks * 2 + ((lane >> 3) & 1);
          std::uint32_t lb00, lb10, lb01, lb11;
          ldmatrix_x4(lb00, lb10, lb01, lb11, sL_ptr + swizzle64_offset(br, bc));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                              ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb00, lb10);
            mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                              ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb01, lb11);
          }
        }
      }
      __syncthreads();
    } else {
      for (int r0 = 0; r0 < a.rank; r0 += kRankTile) {
        const int r_rem = min(kRankTile, a.rank - r0);
        const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int idx = tid + it * kThreads_W4A8;
          const int row = idx >> 3, chunk = idx & 7;
          const int g_row = bm + row;
          const bool pred = (g_row < a.M) && (chunk < r_chunks);
          cp_async_cg_16(sT_ptr + swizzle128_offset(row, chunk),
                         a.lora_t + std::size_t(min(g_row, a.M - 1)) * a.rank + (pred ? r0 + chunk * 8 : 0), pred);
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          const int idx = tid + it * kThreads_W4A8;
          const int row = idx >> 3, chunk = idx & 7;
          const int g_row = global_n_row(row);
          const bool pred = valid_n_row(row) && (chunk < r_chunks);
          cp_async_cg_16(sL_ptr + swizzle128_offset(row, chunk),
                         a.lora_up + std::size_t(min(g_row, a.N - 1)) * a.rank + (pred ? r0 + chunk * 8 : 0), pred);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        const int k_steps = (r_rem + 15) >> 4;
#pragma unroll 1
        for (int ks = 0; ks < k_steps; ++ks) {
          std::uint32_t ta[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int ra = wm * 64 + mi * 16 + (lane & 15);
            const int ca = ks * 2 + (lane >> 4);
            ldmatrix_x4(ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], sT_ptr + swizzle128_offset(ra, ca));
          }
#pragma unroll
          for (int ni2 = 0; ni2 < 4; ++ni2) {
            int b_base;
            if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
              b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
            else
              b_base = wn * 64 + ni2 * 16;
            const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
            const int bc = ks * 2 + ((lane >> 3) & 1);
            std::uint32_t lb00, lb10, lb01, lb11;
            ldmatrix_x4(lb00, lb10, lb01, lb11, sL_ptr + swizzle128_offset(br, bc));
            const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb00, lb10);
              mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb01, lb11);
            }
          }
        }
        __syncthreads();
      }
    }
  }

  // Coalesced BF16 epilogue through SMEM.
  if constexpr (Epilogue == EpilogueKind::DualSwiGLU) {
    constexpr int kLD = 136;
    __nv_bfloat16* sC = sm.epi.plain;
    const int n_out = N_half;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int c = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads_W4A8;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < a.M && g_col < n_out)
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * n_out + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
    }
  } else {
    constexpr int kLD = kBN_W4A8 + 8;
    __nv_bfloat16* sC = sm.epi.plain;
    const int warp_n = bn + wn * 64;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
        if constexpr (HasBias) {
          const int c0 = warp_n + ni * 8 + t4 * 2;
          if (c0 + 1 < a.N) {
            const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a.bias + c0));
            v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
          }
        }
        const int c = wn * 64 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(v2, v3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * kThreads_W4A8;
      const int r = idx >> 5, c = (idx & 31) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row >= a.M || g_col >= a.N) continue;
      if constexpr (Epilogue == EpilogueKind::Plain) {
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * a.N + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
      } else {
        const int h_row = a.gate.begin + g_row;
        const int mod = find_mod(a.gate.ranges, a.gate.count, h_row);
        const float* g_ptr = a.gate.table + std::size_t(mod) * a.gate.stride + g_col;
        __nv_bfloat16* h_ptr = a.gate.h + std::size_t(h_row) * a.N + g_col;
        float yv[8], hv[8], gv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(sC + r * kLD + c), yv);
        unpack_bf16(*reinterpret_cast<const uint4*>(h_ptr), hv);
        load_floats8(g_ptr, gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] += yv[k] * gv[k];
        uint4 out_u;
        pack_bf16_8(hv, out_u);
        *reinterpret_cast<uint4*>(h_ptr) = out_u;
      }
    }
  }
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias>
void dispatch_w4a8_impl(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  static std::atomic<std::uint64_t> smem_configured_mask{0};
  const int dev = configure_smem(gemm_w4a8_kernel<Epilogue, GroupSize, HasBias>, kSmemBytesW4A8, smem_configured_mask);
  const int m_tiles = (x.rows + kBM_W4A8 - 1) / kBM_W4A8;
  const int n_tiles =
      (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 127) / 128) : ((w.rows + kBN_W4A8 - 1) / kBN_W4A8);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  W4A8GemmArgs args{static_cast<const std::int8_t*>(x.codes), x.group_scale, x.lora_t,
                    static_cast<const std::uint8_t*>(w.codes), w.w_scale, w.lora_up, w.bias, y, gate,
                    x.rows, w.rows, w.cols, x.scale_stride, w.rank, use_n_serpentine_swizzle(dev)};
  gemm_w4a8_kernel<Epilogue, GroupSize, HasBias><<<grid, kThreads_W4A8, kSmemBytesW4A8, stream>>>(args);
  CUDA_CHECK(cudaGetLastError());
}

template <EpilogueKind Epilogue, int GroupSize>
void dispatch_w4a8_group(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if constexpr (Epilogue != EpilogueKind::DualSwiGLU) {
    if (w.bias != nullptr) {
      dispatch_w4a8_impl<Epilogue, GroupSize, true>(x, w, y, gate, stream);
      return;
    }
  }
  dispatch_w4a8_impl<Epilogue, GroupSize, false>(x, w, y, gate, stream);
}

template <EpilogueKind Epilogue>
void launch_w4a8_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("w4a8 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.rows == 0 || w.rows == 0) return;
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (w.cols % grp != 0)
    throw std::runtime_error("w4a8 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by " +
                             std::to_string(grp));
  const int n_align = (Epilogue == EpilogueKind::DualSwiGLU) ? 16 : 8;
  if (w.rows % n_align != 0)
    throw std::runtime_error("w4a8 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by " +
                             std::to_string(n_align));
  if (w.rank % 8 != 0)
    throw std::runtime_error("w4a8 gemm: rank (" + std::to_string(w.rank) + ") must be divisible by 8");

  if (grp == 256) dispatch_w4a8_group<Epilogue, 256>(x, w, y, gate, stream);
  else if (grp == 128) dispatch_w4a8_group<Epilogue, 128>(x, w, y, gate, stream);
  else dispatch_w4a8_group<Epilogue, 64>(x, w, y, gate, stream);
}

}  // namespace

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4a8_gemm<EpilogueKind::Plain>(x, w, y, Gate{}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_w4a8_gemm<EpilogueKind::Gate>(x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_w4a8_gemm<EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream);
}

}  // namespace h3::linear::w4a8
