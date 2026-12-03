#include "models/h3/kernels/audio_vae_kernels.cuh"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::audio_vae {

namespace {

template <bool IsMax>
__device__ float block_reduce(float value, float* shared) {
  for (int off = 16; off > 0; off /= 2) {
    const float other = __shfl_xor_sync(0xffffffffu, value, off);
    value = IsMax ? fmaxf(value, other) : (value + other);
  }
  __syncthreads();
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  float acc = IsMax ? shared[0] : 0.f;
  for (int w = IsMax ? 1 : 0; w < k_audio_block / 32; ++w) acc = IsMax ? fmaxf(acc, shared[w]) : (acc + shared[w]);
  return acc;
}

__global__ void __launch_bounds__(k_audio_block)
stem_kernel(const float* __restrict__ wave, int length, const float* __restrict__ weight,
            const float* __restrict__ bias, Act y) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * length * y.cols) return;
  const int o = int(i % y.cols), t = int(i / y.cols % length), s = int(i / y.cols / length);
  float sum = bias[o];
  for (int j = 0; j < 7; ++j) {
    const int at = t + j - 3;
    if (at >= 0 && at < length) sum += weight[j * y.cols + o] * wave[std::size_t(s) * length + at];
  }
  y.at(s, t)[o] = sum;
}

__global__ void __launch_bounds__(k_audio_block)
snake_kernel(Act x, Act y, const float* __restrict__ alpha) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * x.rows * x.cols) return;
  const int c = int(i % x.cols), r = int(i / x.cols % x.rows), s = int(i / x.cols / x.rows);
  const float v = x.at(s, r)[c], a = alpha[c], t = sinf(a * v);
  y.at(s, r)[c] = t * t * (1.f / (a + 1e-9f)) + v;
}

__global__ void __launch_bounds__(k_audio_block, 2)
attention_kernel(const float* __restrict__ qkv, float* __restrict__ pooled, int steps) {
  extern __shared__ float scores[];
  __shared__ float query[k_head_dim], shared[k_audio_block / 32];
  const int n = int(blockIdx.x), stream = int(blockIdx.y), d = int(threadIdx.x);
  const float* q_row = qkv + (std::size_t(stream) * steps + n) * 3 * k_width;
  float total = 0.f;
  for (int h = 0; h < k_heads; ++h) {
    query[d] = q_row[h * k_head_dim + d];
    __syncthreads();
    for (int j = d; j <= n; j += k_audio_block) {
      const float* key = qkv + (std::size_t(stream) * steps + j) * 3 * k_width + k_width + h * k_head_dim;
      float dot = 0.f;
      for (int e = 0; e < k_head_dim; ++e) dot += query[e] * key[e];
      scores[j] = dot * 0.0625f;
    }
    __syncthreads();
    float most = -INFINITY;
    for (int j = d; j <= n; j += k_audio_block) most = fmaxf(most, scores[j]);
    most = block_reduce<true>(most, shared);
    float sum = 0.f;
    for (int j = d; j <= n; j += k_audio_block) {
      scores[j] = expf(scores[j] - most);
      sum += scores[j];
    }
    const float denom = block_reduce<false>(sum, shared);
    float out = 0.f;
    for (int j = 0; j <= n; ++j)
      out += scores[j] * qkv[(std::size_t(stream) * steps + j) * 3 * k_width + 2 * k_width + h * k_head_dim + d];
    total += out / denom;
    __syncthreads();
  }
  for (int offset = 4; offset > 0; offset /= 2) total += __shfl_down_sync(0xffffffffu, total, offset, 8);
  if (d % 8 == 0) pooled[(std::size_t(stream) * steps + n) * channels + d / 8] = total / float(k_heads * 8);
}

__global__ void __launch_bounds__(k_audio_block)
gate_kernel(const float* __restrict__ gate_up, float* __restrict__ y, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= count) return;
  const std::size_t row = i / (2 * channels), c = i % (2 * channels);
  const float g = gate_up[row * 4 * channels + c], u = gate_up[row * 4 * channels + 2 * channels + c];
  y[i] = 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

__global__ void __launch_bounds__(k_audio_block)
latent_kernel(const float* __restrict__ z, const float* __restrict__ mean, const float* __restrict__ stddev,
              float* __restrict__ latent, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(channels) * streams * steps) return;
  const int t = int(i % steps), s = int(i / steps % streams), c = int(i / steps / streams);
  latent[i] = (z[(std::size_t(s) * steps + t) * channels + c] - mean[c]) / stddev[c];
}

__global__ void __launch_bounds__(k_audio_block)
unnorm_kernel(const float* __restrict__ latent, const float* __restrict__ mean, const float* __restrict__ stddev,
              float* __restrict__ out, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * steps * channels) return;
  const int c = int(i % channels), t = int(i / channels % steps), s = int(i / (std::size_t(channels) * steps));
  out[i] = latent[(std::size_t(c) * streams + s) * steps + t] * stddev[c] + mean[c];
}

__global__ void __launch_bounds__(k_audio_block)
upsample_snake_kernel(Act x, const float* __restrict__ filter, const float* __restrict__ alpha,
                      const float* __restrict__ inv_beta, float* __restrict__ up) {
  const int out_rows = x.rows * 2;
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * out_rows * x.cols) return;
  const int c = int(i % x.cols), u = int(i / x.cols % out_rows), s = int(i / (std::size_t(x.cols) * out_rows));
  const float* base = x.at(s);
  const int q = u >> 1;
  float sum = 0.f;
  if ((u & 1) == 0) {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int f = 2 * idx + 1;
      sum += base[std::size_t(min(max(q + (5 - f) / 2, 0), x.rows - 1)) * x.cols + c] * filter[f];
    }
  } else {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx)
      sum += base[std::size_t(min(max(q + 3 - idx, 0), x.rows - 1)) * x.cols + c] * filter[2 * idx];
  }
  const float val = sum * 2.f, sn = sinf(alpha[c] * val);
  up[i] = val + (sn * sn) * inv_beta[c];
}

__global__ void __launch_bounds__(k_audio_block)
downsample_kernel(const float* __restrict__ up, const float* __restrict__ filter, Act y) {
  const int up_rows = y.rows * 2;
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * y.rows * y.cols) return;
  const int c = int(i % y.cols), q = int(i / y.cols % y.rows), s = int(i / (std::size_t(y.cols) * y.rows));
  const float* base = up + std::size_t(s) * up_rows * y.cols;
  float sum = 0.f;
#pragma unroll
  for (int f = 0; f < 12; ++f) sum += base[std::size_t(min(max(2 * q + f - 5, 0), up_rows - 1)) * y.cols + c] * filter[f];
  y.at(s, q)[c] = sum;
}

template <bool Add>
__global__ void __launch_bounds__(k_audio_block) act_combine_kernel(Act x, float scale, Act y) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * y.rows * y.cols) return;
  const int c = int(i % y.cols), t = int(i / y.cols % y.rows), s = int(i / (std::size_t(y.cols) * y.rows));
  if constexpr (Add) y.at(s, t)[c] += x.at(s, t)[c];
  else y.at(s, t)[c] = x.at(s, t)[c] * scale;
}

__global__ void __launch_bounds__(k_audio_block)
conv_post_kernel(Act x, const float* __restrict__ weight, float* __restrict__ pcm) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(streams) * x.rows) return;
  const int t = int(i % x.rows), s = int(i / x.rows);
  float sum = 0.f;
  for (int c = 0; c < 8; ++c)
    for (int tap = 0; tap < 7; ++tap) sum += x.at(s, t + tap - 3)[c] * weight[c * 7 + tap];
  pcm[std::size_t(t) * streams + s] = fminf(fmaxf(sum, -1.f), 1.f);
}

}

void launch_stem(const float* wave, int length, const float* weight, const float* bias, Act y, cudaStream_t stream) {
  stem_kernel<<<blocks_for(std::size_t(streams) * length * y.cols, k_audio_block), k_audio_block, 0, stream>>>(
      wave, length, weight, bias, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_snake(Act x, Act y, const float* alpha, cudaStream_t stream) {
  snake_kernel<<<blocks_for(std::size_t(streams) * x.rows * x.cols, k_audio_block), k_audio_block, 0, stream>>>(
      x, y, alpha);
  CUDA_CHECK(cudaGetLastError());
}

void launch_attention(const float* qkv, float* pooled, int steps, cudaStream_t stream) {
  const std::size_t smem_bytes = std::size_t(steps) * sizeof(float);
  int dev = 0, max_optin_bytes = 0, max_default_bytes = 0;
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_default_bytes, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  CUDA_CHECK(cudaFuncGetAttributes(&attr, attention_kernel));
  const std::size_t max_block_bytes = std::size_t(std::max(0, std::max(max_optin_bytes, max_default_bytes)));
  const std::size_t max_dyn_bytes = max_block_bytes > attr.sharedSizeBytes ? max_block_bytes - attr.sharedSizeBytes : 0;
  if (smem_bytes > max_dyn_bytes) {
    throw std::runtime_error("audio_vae::encode: steps=" + std::to_string(steps) +
                             " exceeds attention_kernel SMEM limit (" +
                             std::to_string(max_dyn_bytes / sizeof(float)) + ")");
  }
  if (smem_bytes + attr.sharedSizeBytes > std::size_t(std::max(0, max_default_bytes)))
    CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));
  attention_kernel<<<dim3(steps, streams), k_audio_block, smem_bytes, stream>>>(qkv, pooled, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_gate(const float* gate_up, float* y, std::size_t count, cudaStream_t stream) {
  gate_kernel<<<blocks_for(count, k_audio_block), k_audio_block, 0, stream>>>(gate_up, y, count);
  CUDA_CHECK(cudaGetLastError());
}

void launch_latent(const float* z, const float* mean, const float* stddev, float* latent, int steps,
                   cudaStream_t stream) {
  latent_kernel<<<blocks_for(std::size_t(channels) * streams * steps, k_audio_block), k_audio_block, 0, stream>>>(
      z, mean, stddev, latent, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unnorm(const float* latent, const float* mean, const float* stddev, float* out, int steps,
                   cudaStream_t stream) {
  unnorm_kernel<<<blocks_for(std::size_t(streams) * steps * channels, k_audio_block), k_audio_block, 0, stream>>>(
      latent, mean, stddev, out, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_upsample_snake(Act x, const float* filter, const float* alpha, const float* inv_beta, float* up,
                           cudaStream_t stream) {
  upsample_snake_kernel<<<blocks_for(std::size_t(streams) * x.rows * 2 * x.cols, k_audio_block), k_audio_block, 0,
                          stream>>>(x, filter, alpha, inv_beta, up);
  CUDA_CHECK(cudaGetLastError());
}

void launch_downsample(const float* up, const float* filter, Act y, cudaStream_t stream) {
  downsample_kernel<<<blocks_for(std::size_t(streams) * y.rows * y.cols, k_audio_block), k_audio_block, 0, stream>>>(
      up, filter, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_act(Act x, Act y, cudaStream_t stream) {
  act_combine_kernel<true><<<blocks_for(std::size_t(streams) * y.rows * y.cols, k_audio_block), k_audio_block, 0,
                             stream>>>(x, 1.f, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_scale_act(Act x, float scale, Act y, cudaStream_t stream) {
  act_combine_kernel<false><<<blocks_for(std::size_t(streams) * y.rows * y.cols, k_audio_block), k_audio_block, 0,
                              stream>>>(x, scale, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_conv_post(Act x, const float* weight, float* pcm, cudaStream_t stream) {
  conv_post_kernel<<<blocks_for(std::size_t(streams) * x.rows, k_audio_block), k_audio_block, 0, stream>>>(
      x, weight, pcm);
  CUDA_CHECK(cudaGetLastError());
}

}
