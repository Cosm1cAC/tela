// Fused W4A8 FC1 DualSwiGLU -> FC2 smooth + H_256 + symmetric INT8 quantize + r=32 lora_down.
// Matches gemm_w4a8_kernel's exact BM=128 x BN=256 x BK=64 CTA (8 warps: 2x4 -> WM=64, WN=64) with 2-stage
// A + B_s4 + B_s8 (64 KB) + sX0[128*128] BF16 (32 KB) + sSc[128] FP16 (256 B) = 98,560 B (<= 101,376 B),
// eliminating the [M, N_half] BF16 HBM roundtrip and separate w4a8::quantize launch.
#include "kernels/linear/int4_common.cuh"

#include <atomic>
#include <stdexcept>

namespace h3::linear::w4a8 {
namespace {

using namespace int4::detail;

constexpr int kBM_W4A8_SQ = 128;
constexpr int kBN_W4A8_SQ = 256;
constexpr int kBK_W4A8_SQ = 64;
constexpr int kThreads_W4A8_SQ = 256;
constexpr int kRank32_W4A8 = 32;

struct MainSmemW4A8SQ {
  alignas(128) std::int8_t A[2][kBM_W4A8_SQ * kBK_W4A8_SQ];            // 16,384 B (2 x 8 KB)
  alignas(128) std::uint8_t B_s4[2][kBN_W4A8_SQ * (kBK_W4A8_SQ / 2)];  // 16,384 B (2 x 8 KB)
  alignas(128) std::int8_t B_s8[2][kBN_W4A8_SQ * kBK_W4A8_SQ];         // 32,768 B (2 x 16 KB)
};  // 65,536 B

constexpr std::size_t kW4A8SwiGLUQuantSmem =
    sizeof(MainSmemW4A8SQ) + kBM_W4A8_SQ * 128 * sizeof(__nv_bfloat16) + kBM_W4A8_SQ * sizeof(__half);
static_assert(sizeof(MainSmemW4A8SQ) == 65536 && kW4A8SwiGLUQuantSmem == 98560 && kW4A8SwiGLUQuantSmem <= 101376);

struct W4A8SwiGLUQuantArgs {
  const std::int8_t* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* fc2_smooth;
  const __nv_bfloat16* fc2_lora_down;
  std::int8_t* fc2_codes;
  __half* fc2_s_x;
  float* fc2_lora_t_f32;
  int M, N_half, K, s_x_stride, fc2_s_stride, fc1_rank;
  bool n_serpentine;
};

__device__ __forceinline__ void mma_s8_m16n8k32_zero_sq(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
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

__device__ __forceinline__ void mma_s8_m16n8k32_acc_sq(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                       std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                       std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                       std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void unpack_s4x8_to_s8x8_sq(std::uint32_t w, std::uint32_t& out_lo, std::uint32_t& out_hi) {
  const std::uint32_t w_hi = w >> 4;
  const std::uint32_t even = w & 0x0F0F0F0Fu;
  const std::uint32_t odd = w_hi & 0x0F0F0F0Fu;
  const std::uint32_t se_even = (w & 0x08080808u) * 30u + even;
  const std::uint32_t se_odd = (w_hi & 0x08080808u) * 30u + odd;
  out_lo = __byte_perm(se_even, se_odd, 0x5140u);
  out_hi = __byte_perm(se_even, se_odd, 0x7362u);
}

__device__ __forceinline__ void unpack_and_store_b32_sq(uint4 packed, std::int8_t* dst0, std::int8_t* dst1) {
  uint4 u0, u1;
  unpack_s4x8_to_s8x8_sq(packed.x, u0.x, u0.y);
  unpack_s4x8_to_s8x8_sq(packed.y, u0.z, u0.w);
  unpack_s4x8_to_s8x8_sq(packed.z, u1.x, u1.y);
  unpack_s4x8_to_s8x8_sq(packed.w, u1.z, u1.w);
  *reinterpret_cast<uint4*>(dst0) = u0;
  *reinterpret_cast<uint4*>(dst1) = u1;
}

__device__ __forceinline__ uint2 quantize_group_s8_pack_256(const float (&v)[8], __half& scale_out) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) amax = fmaxf(amax, __shfl_xor_sync(kAllLanes, amax, mask));
  const float s_raw = fminf(fmaxf(amax * (1.f / 127.f), 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);
  std::uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float c0 = fminf(fmaxf(v[j] * inv_s, -127.f), 127.f);
    const std::uint32_t q0 = __float_as_uint(__fadd_rn(c0, 12582912.0f)) & 0xFFu;
    lo |= (q0 << (8 * j));
    const float c1 = fminf(fmaxf(v[j + 4] * inv_s, -127.f), 127.f);
    const std::uint32_t q1 = __float_as_uint(__fadd_rn(c1, 12582912.0f)) & 0xFFu;
    hi |= (q1 << (8 * j));
  }
  return make_uint2(lo, hi);
}

__global__ void __launch_bounds__(kThreads_W4A8_SQ, 1)
    gemm_w4a8_swiglu_quant256_r32_kernel(W4A8SwiGLUQuantArgs a) {
  extern __shared__ std::uint8_t smem_raw[];

  int tm = 0, tg = 0;
  map_cta_swizzle(blockIdx.x, (a.M + kBM_W4A8_SQ - 1) / kBM_W4A8_SQ, a.N_half / 256, a.n_serpentine, tm, tg);
  const int bm = tm * kBM_W4A8_SQ;
  const int bn_grp = tg * 256;

  auto& main = *reinterpret_cast<MainSmemW4A8SQ*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;  // 0..1 (WM = 64 -> 4 m16)
  const int wn = warp & 3;   // 0..3 (WN = 64 -> 4 gate + 4 up n8)
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int N = a.N_half * 2;
  const int k_bytes = a.K >> 1;
  const int num_groups = a.K >> 8;
  const int num_k_tiles = a.K / kBK_W4A8_SQ;

  const int a_r0 = tid >> 2, a_c = tid & 3;
  const int a_smem_0 = swizzle64_offset(a_r0, a_c);
  const int a_smem_1 = swizzle64_offset(a_r0 + 64, a_c);
  const bool a_v0 = (bm + a_r0) < a.M;
  const bool a_v1 = (bm + a_r0 + 64) < a.M;

  const int b_r0 = tid >> 1, b_r1 = b_r0 + 128, b_h = tid & 1;
  const int bs4_off0 = tid * 16;
  const int bs4_off1 = (tid + 256) * 16;
  const int bs8_0a = swizzle64_offset(b_r0, b_h * 2);
  const int bs8_0b = swizzle64_offset(b_r0, b_h * 2 + 1);
  const int bs8_1a = swizzle64_offset(b_r1, b_h * 2);
  const int bs8_1b = swizzle64_offset(b_r1, b_h * 2 + 1);

#pragma unroll 1
  for (int sub_out = 0; sub_out < 2; ++sub_out) {
    const int bn = bn_grp + sub_out * 128;
    auto global_n_row = [&](int r) -> int { return (r < 128) ? (bn + r) : (a.N_half + bn + (r - 128)); };

    auto issue_stage = [&](int kt, int st) {
      cp_async_cg_16(main.A[st] + a_smem_0,
                     a.q_x + std::size_t(min(bm + a_r0, a.M - 1)) * a.K + kt * kBK_W4A8_SQ + a_c * 16, a_v0);
      cp_async_cg_16(main.A[st] + a_smem_1,
                     a.q_x + std::size_t(min(bm + a_r0 + 64, a.M - 1)) * a.K + kt * kBK_W4A8_SQ + a_c * 16, a_v1);
      cp_async_cg_16(main.B_s4[st] + bs4_off0,
                     a.q_w + std::size_t(global_n_row(b_r0)) * k_bytes + kt * 32 + b_h * 16, true);
      cp_async_cg_16(main.B_s4[st] + bs4_off1,
                     a.q_w + std::size_t(global_n_row(b_r1)) * k_bytes + kt * 32 + b_h * 16, true);
      cp_async_commit();
    };

    auto unpack_stage = [&](int st_src, int st_dst) {
      const uint4 p0 = *reinterpret_cast<const uint4*>(main.B_s4[st_src] + bs4_off0);
      const uint4 p1 = *reinterpret_cast<const uint4*>(main.B_s4[st_src] + bs4_off1);
      unpack_and_store_b32_sq(p0, main.B_s8[st_dst] + bs8_0a, main.B_s8[st_dst] + bs8_0b);
      unpack_and_store_b32_sq(p1, main.B_s8[st_dst] + bs8_1a, main.B_s8[st_dst] + bs8_1b);
    };

    __half2 acc_h2[4][8][2];
    const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

    if (num_k_tiles > 0) {
      issue_stage(0, 0);
      if (num_k_tiles > 1) {
        issue_stage(1, 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      unpack_stage(0, 0);
      __syncthreads();
    }

    std::int32_t d[4][8][4];

#pragma unroll 1
    for (int g = 0; g < num_groups; ++g) {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int kt = g * 4 + sub;
        const int st = kt & 1;
        const std::int8_t* sA_cur = main.A[st];
        const std::int8_t* sB_cur = main.B_s8[st];

        // ks = 0
        {
          std::uint32_t fa[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int ra = wm * 64 + mi * 16 + (lane & 15);
            ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sA_cur + swizzle64_offset(ra, lane >> 4));
          }
#pragma unroll
          for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
            const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
            std::uint32_t b00, b10, b01, b11;
            ldmatrix_x4(b00, b10, b01, b11, sB_cur + swizzle64_offset(br, (lane >> 3) & 1));
            const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              if (sub == 0) {
                mma_s8_m16n8k32_zero_sq(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                        fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
                mma_s8_m16n8k32_zero_sq(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                        fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
              } else {
                mma_s8_m16n8k32_acc_sq(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                       fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
                mma_s8_m16n8k32_acc_sq(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                       fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
              }
            }
          }
        }

        // ks = 1
        {
          std::uint32_t fa[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int ra = wm * 64 + mi * 16 + (lane & 15);
            ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sA_cur + swizzle64_offset(ra, 2 + (lane >> 4)));
          }
#pragma unroll
          for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
            const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
            std::uint32_t b00, b10, b01, b11;
            ldmatrix_x4(b00, b10, b01, b11, sB_cur + swizzle64_offset(br, 2 + ((lane >> 3) & 1)));
            const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              mma_s8_m16n8k32_acc_sq(d[mi][n0][0], d[mi][n0][1], d[mi][n0][2], d[mi][n0][3],
                                     fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b00, b10);
              mma_s8_m16n8k32_acc_sq(d[mi][n1][0], d[mi][n1][1], d[mi][n1][2], d[mi][n1][3],
                                     fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b01, b11);
            }
          }
        }

        if (kt + 1 < num_k_tiles) {
          cp_async_wait<0>();
          __syncthreads();
          unpack_stage(st ^ 1, st ^ 1);
          if (kt + 2 < num_k_tiles) issue_stage(kt + 2, st);
          __syncthreads();
        } else {
          __syncthreads();
        }
      }

      const __half* sx_grp = a.s_x + std::size_t(g) * a.s_x_stride;
      const __half* sw_grp = a.w_scale + std::size_t(g) * N;
      float sx[4][2];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = bm + wm * 64 + mi * 16 + gid;
        sx[mi][0] = (r0 < a.M) ? (__half2float(__ldg(&sx_grp[r0])) * (1.f / 64.f)) : 0.f;
        sx[mi][1] = (r0 + 8 < a.M) ? (__half2float(__ldg(&sx_grp[r0 + 8])) * (1.f / 64.f)) : 0.f;
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int b_base = (ni < 4) ? (wn * 32 + ni * 8) : (128 + wn * 32 + (ni - 4) * 8);
        const int n_col = global_n_row(b_base) + t4 * 2;
        const float2 sw = __half22float2(__ldg(reinterpret_cast<const __half2*>(&sw_grp[n_col])));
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

    if (a.fc1_rank == kRank32_W4A8 && a.lora_t != nullptr && a.lora_up != nullptr) {
      std::uint8_t* sT_ptr = smem_raw;
      std::uint8_t* sL_ptr = smem_raw + 8192;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * kThreads_W4A8_SQ;
        const int row = idx >> 2, chunk = idx & 3;
        const int g_row = bm + row;
        cp_async_cg_16(sT_ptr + swizzle64_offset(row, chunk),
                       a.lora_t + std::size_t(min(g_row, a.M - 1)) * kRank32_W4A8 + chunk * 8, g_row < a.M);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kThreads_W4A8_SQ;
        const int row = idx >> 2, chunk = idx & 3;
        cp_async_cg_16(sL_ptr + swizzle64_offset(row, chunk),
                       a.lora_up + std::size_t(global_n_row(row)) * kRank32_W4A8 + chunk * 8, true);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

#pragma unroll 1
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
          const int b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (128 + wn * 32 + (ni2 - 2) * 16);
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
    }

    __nv_bfloat16* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub_out == 0 ? sizeof(MainSmemW4A8SQ) : 0));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int col = wn * 32 + ni * 8 + t4 * 2;
        const int c_blk = col >> 3, c_in = col & 7;
        *reinterpret_cast<__nv_bfloat162*>(sX_dst + r0 * 128 + ((c_blk ^ (r0 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sX_dst + r1 * 128 + ((c_blk ^ (r1 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* sX0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + sizeof(MainSmemW4A8SQ));
  __nv_bfloat16* sX1 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __nv_bfloat16* sL0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  __nv_bfloat16* sL1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 40960);
  __half* sSc = reinterpret_cast<__half*>(smem_raw + sizeof(MainSmemW4A8SQ) + 32768);

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * kThreads_W4A8_SQ;
    const int r = idx >> 4, c = (idx & 15) << 3;
    cp_async_cg_16(&sL0[swz_bf16_128(r, c)], a.fc2_lora_down + std::size_t(r) * a.N_half + bn_grp + c, true);
    cp_async_cg_16(&sL1[swz_bf16_128(r, c)], a.fc2_lora_down + std::size_t(r) * a.N_half + bn_grp + 128 + c, true);
  }
  cp_async_commit();

  float inv_sm[8];
  load_inv_smooth(a.fc2_smooth, bn_grp + lane * 8, inv_sm);
  const __nv_bfloat16* sX_src = (lane < 16) ? sX0 : sX1;
  const int c_x = (lane & 15) << 3;

#pragma unroll 1
  for (int ri = 0; ri < 16; ++ri) {
    const int lr = warp + ri * 8;
    const int g_row = bm + lr;
    float v[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(sX_src + swz_bf16_128(lr, c_x)), v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    walsh_hadamard<256>(v, lane);
    __half s_h;
    const uint2 pk = quantize_group_s8_pack_256(v, s_h);
    if (g_row < a.M) {
      *reinterpret_cast<uint2*>(a.fc2_codes + std::size_t(g_row) * a.N_half + bn_grp + lane * 8) = pk;
      if (lane == 0) sSc[lr] = s_h;
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (tid < kBM_W4A8_SQ && bm + tid < a.fc2_s_stride)
    a.fc2_s_x[std::size_t(bn_grp >> 8) * a.fc2_s_stride + bm + tid] = (bm + tid < a.M) ? sSc[tid] : __float2half(0.f);

  const int lwm = warp >> 1;
  const int lwn = warp & 1;
  const int b_r = lwn * 16 + (lane & 7) + ((lane & 16) >> 1);
  const int b_c = ((lane >> 3) & 1) << 3;
  float lacc[2][2][4] = {{{0.f}}};

#pragma unroll
  for (int half_k = 0; half_k < 2; ++half_k) {
    const __nv_bfloat16* sXh = (half_k == 0) ? sX0 : sX1;
    const __nv_bfloat16* sLh = (half_k == 0) ? sL0 : sL1;
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ar = lwm * 32 + mi * 16 + (lane & 15);
        const int ac = ks * 16 + ((lane >> 4) << 3);
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sXh[swz_bf16_128(ar, ac)]);
      }
      std::uint32_t b00, b10, b01, b11;
      ldmatrix_x4(b00, b10, b01, b11, &sLh[swz_bf16_128(b_r, ks * 16 + b_c)]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16_m16n8k16(lacc[mi][0][0], lacc[mi][0][1], lacc[mi][0][2], lacc[mi][0][3], a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
        mma_bf16_m16n8k16(lacc[mi][1][0], lacc[mi][1][1], lacc[mi][1][2], lacc[mi][1][3], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + lwm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = lwn * 16 + ni * 8 + t4 * 2;
      if (r0 < a.M) {
        atomicAdd(a.fc2_lora_t_f32 + std::size_t(r0) * kRank32_W4A8 + c0, lacc[mi][ni][0]);
        atomicAdd(a.fc2_lora_t_f32 + std::size_t(r0) * kRank32_W4A8 + c0 + 1, lacc[mi][ni][1]);
      }
      if (r1 < a.M) {
        atomicAdd(a.fc2_lora_t_f32 + std::size_t(r1) * kRank32_W4A8 + c0, lacc[mi][ni][2]);
        atomicAdd(a.fc2_lora_t_f32 + std::size_t(r1) * kRank32_W4A8 + c0 + 1, lacc[mi][ni][3]);
      }
    }
  }
}

__global__ void w4a8_cast_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i + 1 < n) {
    *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(src[i], src[i + 1]);
  } else if (i < n) {
    dst[i] = __float2bfloat16_rn(src[i]);
  }
}

}  // namespace

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream) {
  if (x.cols != fc1.cols)
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: x.cols != fc1.cols");
  if (fc1.group_size != 256 || fc2.group_size != 256 || fc2.rank != 32 || (fc1.rank != 0 && fc1.rank != 32))
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: requires g=256 and r=32");
  if (fc1.rows != 2 * fc2.cols || fc2.cols % 256 != 0 || fc1.cols % 256 != 0 || fc2.lora_down == nullptr ||
      fc1.bias != nullptr)
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: invalid dimensions, lora_down, or bias");

  const int rows = x.rows;
  const int cols = fc2.cols;
  const int stride = align_stride(rows);
  Bump bump{static_cast<std::uint8_t*>(fc2_codes_mem)};
  auto* codes = bump.take<std::int8_t>(std::size_t(rows) * cols);
  auto* s_x = bump.take<__half>(std::size_t(cols / 256) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * fc2.rank);

  if (rows > 0) {
    static std::atomic<std::uint64_t> smem_configured_mask{0};
    const int dev = configure_smem(gemm_w4a8_swiglu_quant256_r32_kernel, kW4A8SwiGLUQuantSmem, smem_configured_mask);

    auto* lora_t_f32 = static_cast<float*>(scratch_f32);
    CUDA_CHECK(cudaMemsetAsync(lora_t_f32, 0, std::size_t(rows) * kRank32_W4A8 * sizeof(float), stream));

    const int m_tiles = (rows + kBM_W4A8_SQ - 1) / kBM_W4A8_SQ;
    const int g_tiles = cols / 256;
    const int grid = m_tiles * g_tiles;
    W4A8SwiGLUQuantArgs args{
        .q_x = static_cast<const std::int8_t*>(x.codes),
        .s_x = x.group_scale,
        .lora_t = x.lora_t,
        .q_w = static_cast<const std::uint8_t*>(fc1.codes),
        .w_scale = fc1.w_scale,
        .lora_up = fc1.lora_up,
        .fc2_smooth = fc2.smooth_scale,
        .fc2_lora_down = fc2.lora_down,
        .fc2_codes = codes,
        .fc2_s_x = s_x,
        .fc2_lora_t_f32 = lora_t_f32,
        .M = rows,
        .N_half = cols,
        .K = fc1.cols,
        .s_x_stride = x.scale_stride,
        .fc2_s_stride = stride,
        .fc1_rank = fc1.rank,
        .n_serpentine = use_n_serpentine_swizzle(dev),
    };
    gemm_w4a8_swiglu_quant256_r32_kernel<<<grid, kThreads_W4A8_SQ, kW4A8SwiGLUQuantSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());

    const int total = rows * kRank32_W4A8;
    w4a8_cast_f32_to_bf16_kernel<<<((total + 1) / 2 + 255) / 256, 256, 0, stream>>>(lora_t_f32, lora_t, total);
    CUDA_CHECK(cudaGetLastError());
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, fc2.rank, 256};
}

}  // namespace h3::linear::w4a8
