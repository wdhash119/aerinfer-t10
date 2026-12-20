// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_glue.cu — M3-1 私有 glue kernel 实现（见 gpu_glue.hpp 的语义与 provenance）。
// 全部 sm_75 朴素实现（正确性优先，M3-1 瓶颈在权重/传输不在这些小算子）；无 fast math。
#include "gpu_glue.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "pt10/types.hpp"

namespace pt10::model::glue {
namespace {

constexpr int kThreads = 256;

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw Error(Error::Code::Device, what, cudaGetErrorString(err));
}

__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = gate[i];
  const float silu = g / (1.0f + expf(-g));
  y[i] = silu * up[i];
}

__global__ void add_scaled_dev_kernel(float* __restrict__ y, const float* __restrict__ x,
                                      const float* __restrict__ scale_dev, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float s = scale_dev[0];
  y[i] += s * x[i];
}

__global__ void zero_fill_kernel(float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = 0.0f;
}

__global__ void deinterleave_qgate_kernel(const float* __restrict__ src, float* __restrict__ q,
                                          float* __restrict__ gate, long long heads,
                                          long long head_dim) {
  const long long total = heads * head_dim;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long h = i / head_dim;
  const long long d = i % head_dim;
  const long long base = h * 2 * head_dim;
  q[i] = src[base + d];
  gate[i] = src[base + head_dim + d];
}

__global__ void expand_heads_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                    long long group, long long head_dim, long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long dst_h = i / head_dim;
  const long long d = i % head_dim;
  const long long src_h = dst_h / group;
  dst[i] = src[src_h * head_dim + d];
}

__global__ void cast_bf16_to_f32_kernel(const std::uint16_t* __restrict__ src, float* __restrict__ dst,
                                        long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
  dst[i] = __uint_as_float(bits);
}

__global__ void cast_f16_to_f32_kernel(const std::uint16_t* __restrict__ src, float* __restrict__ dst,
                                       long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const __half h = __ushort_as_half(src[i]);
  dst[i] = __half2float(h);
}

__global__ void gdn_conv1d_silu_kernel(const float* __restrict__ cur, const float* __restrict__ hist,
                                       const float* __restrict__ w, const float* __restrict__ bias,
                                       long long conv_ch, long long K, float* __restrict__ y) {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_ch) return;
  float acc = (bias != nullptr) ? bias[c] : 0.0f;
  for (long long j = 0; j < K; ++j) {
    const float xval = (j + 1 < K) ? hist[j * conv_ch + c] : cur[c];
    acc += w[c * K + j] * xval;
  }
  y[c] = acc / (1.0f + expf(-acc));
}

__global__ void gdn_hist_shift_kernel(float* __restrict__ hist, const float* __restrict__ cur,
                                      long long conv_ch, long long K) {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_ch) return;
  for (long long j = 0; j + 1 < K; ++j) {
    hist[j * conv_ch + c] = (j + 2 < K) ? hist[(j + 1) * conv_ch + c] : cur[c];
  }
}

__global__ void broadcast_row_kernel(const float* __restrict__ row, float* __restrict__ dst,
                                     long long reps, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= reps * n) return;
  dst[i] = row[i % n];
}

// M8-5（T-44）：按行号把 x 写出到 out（MoE 批处理 slot-major 暂存）。不做范围校验：
// row_idx 由 host 侧构造（slot*ntok + token），调用方保证唯一且在 [0, n_rows) 内。
__global__ void scatter_store_rows_kernel(const float* __restrict__ x, float* __restrict__ out,
                                          const int* __restrict__ row_idx, long long cols) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long dst = (long long)row_idx[j];
  out[dst * cols + c] = x[j * cols + c];
}

// M8-5（T-44）：逐行加权累加，显式 fmaf 以匹配 add_scaled_dev_kernel 的 FFMA 口径
// （add_scaled_dev_kernel 的 `y += s * x` 在 -fmad=true 下编译为 FFMA）。
__global__ void add_scaled_rows_dev_kernel(float* __restrict__ y, const float* __restrict__ x,
                                           const float* __restrict__ scale_rows, long long cols) {
  const long long t = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long off = t * cols + c;
  y[off] = fmaf(scale_rows[t], x[off], y[off]);
}

// M29：float4 向量化版 add_scaled_rows_dev（保持逐元素 fmaf 口径）。
__global__ void add_scaled_rows_dev_vec4_kernel(float4* __restrict__ y4,
                                                const float4* __restrict__ x4,
                                                const float* __restrict__ scale_rows,
                                                long long cols4) {
  const long long t = (long long)blockIdx.x;
  const long long c4 = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c4 >= cols4) return;
  const float s = scale_rows[t];
  const long long off = t * cols4 + c4;
  float4 yv = y4[off];
  const float4 xv = x4[off];
  yv.x = fmaf(s, xv.x, yv.x);
  yv.y = fmaf(s, xv.y, yv.y);
  yv.z = fmaf(s, xv.z, yv.z);
  yv.w = fmaf(s, xv.w, yv.w);
  y4[off] = yv;
}

// M29：单遍融合 k=0..top_k-1 槽位加权累加，float4 向量化且升序 fmaf 逐位对齐。
__global__ void add_scaled_slots_dev_vec4_kernel(float4* __restrict__ y4,
                                                 const float4* __restrict__ yslot4,
                                                 const float* __restrict__ wslot,
                                                 long long top_k, long long m, long long cols4) {
  const long long t = (long long)blockIdx.x;
  const long long c4 = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c4 >= cols4) return;
  const long long stride4 = m * cols4;
  const long long off = t * cols4 + c4;
  float4 acc = y4[off];
  for (long long k = 0; k < top_k; ++k) {
    const float s = wslot[k * m + t];
    if (s == 0.0f) continue;
    const float4 xv = yslot4[k * stride4 + off];
    acc.x = fmaf(s, xv.x, acc.x);
    acc.y = fmaf(s, xv.y, acc.y);
    acc.z = fmaf(s, xv.z, acc.z);
    acc.w = fmaf(s, xv.w, acc.w);
  }
  y4[off] = acc;
}

__global__ void add_scaled_slots_dev_kernel(float* __restrict__ y,
                                            const float* __restrict__ yslot,
                                            const float* __restrict__ wslot, long long top_k,
                                            long long m, long long cols) {
  const long long t = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long stride = m * cols;
  const long long off = t * cols + c;
  float acc = y[off];
  for (long long k = 0; k < top_k; ++k) {
    const float s = wslot[k * m + t];
    if (s == 0.0f) continue;
    acc = fmaf(s, yslot[k * stride + off], acc);
  }
  y[off] = acc;
}

inline int grid_for(long long total) { return (int)((total + kThreads - 1) / kThreads); }

}  // namespace

void silu_mul(const float* gate, const float* up, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "glue::silu_mul: n must be > 0");
  silu_mul_kernel<<<grid_for(n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      gate, up, y, (long long)n);
  ck(cudaGetLastError(), "glue::silu_mul launch");
}

void add_scaled_dev(float* y, const float* x, const float* scale_dev, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "glue::add_scaled_dev: n must be > 0");
  add_scaled_dev_kernel<<<grid_for(n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      y, x, scale_dev, (long long)n);
  ck(cudaGetLastError(), "glue::add_scaled_dev launch");
}

void zero_fill(float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "glue::zero_fill: n must be > 0");
  zero_fill_kernel<<<grid_for(n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      y, (long long)n);
  ck(cudaGetLastError(), "glue::zero_fill launch");
}

void deinterleave_qgate(const float* src, float* q, float* gate, std::int64_t heads,
                        std::int64_t head_dim, void* stream) {
  if (heads <= 0 || head_dim <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::deinterleave_qgate: invalid geometry");
  deinterleave_qgate_kernel<<<grid_for(heads * head_dim), kThreads, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
      src, q, gate, (long long)heads, (long long)head_dim);
  ck(cudaGetLastError(), "glue::deinterleave_qgate launch");
}

void expand_heads(const float* src, float* dst, std::int64_t src_heads, std::int64_t dst_heads,
                  std::int64_t head_dim, void* stream) {
  if (src_heads <= 0 || dst_heads <= 0 || dst_heads % src_heads != 0 || head_dim <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::expand_heads: invalid geometry");
  const long long group = dst_heads / src_heads;
  const long long total = dst_heads * head_dim;
  expand_heads_kernel<<<grid_for(total), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      src, dst, group, (long long)head_dim, total);
  ck(cudaGetLastError(), "glue::expand_heads launch");
}

void cast_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "glue::cast_bf16_to_f32: n must be > 0");
  cast_bf16_to_f32_kernel<<<grid_for(n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      src, dst, (long long)n);
  ck(cudaGetLastError(), "glue::cast_bf16_to_f32 launch");
}

void cast_f16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "glue::cast_f16_to_f32: n must be > 0");
  cast_f16_to_f32_kernel<<<grid_for(n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      src, dst, (long long)n);
  ck(cudaGetLastError(), "glue::cast_f16_to_f32 launch");
}

void gdn_conv1d_silu(const float* cur, const float* hist, const float* w, const float* bias,
                     std::int64_t conv_ch, std::int64_t K, float* y, void* stream) {
  if (conv_ch <= 0 || K <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::gdn_conv1d_silu: invalid geometry");
  gdn_conv1d_silu_kernel<<<grid_for(conv_ch), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      cur, hist, w, bias, (long long)conv_ch, (long long)K, y);
  ck(cudaGetLastError(), "glue::gdn_conv1d_silu launch");
}

void gdn_hist_shift(float* hist, const float* cur, std::int64_t conv_ch, std::int64_t K,
                    void* stream) {
  if (conv_ch <= 0 || K <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::gdn_hist_shift: invalid geometry");
  if (K <= 1) return;
  gdn_hist_shift_kernel<<<grid_for(conv_ch), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      hist, cur, (long long)conv_ch, (long long)K);
  ck(cudaGetLastError(), "glue::gdn_hist_shift launch");
}

void broadcast_row(const float* row, float* dst, std::int64_t reps, std::int64_t n, void* stream) {
  if (reps <= 0 || n <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::broadcast_row: invalid geometry");
  broadcast_row_kernel<<<grid_for(reps * n), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      row, dst, (long long)reps, (long long)n);
  ck(cudaGetLastError(), "glue::broadcast_row launch");
}

void scatter_store_rows(const float* x, float* out, const std::int32_t* row_idx, std::int64_t m,
                        std::int64_t cols, void* stream) {
  if (m <= 0 || cols <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::scatter_store_rows: invalid geometry");
  const unsigned gy = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
  dim3 grid((unsigned)m, gy);
  scatter_store_rows_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      x, out, reinterpret_cast<const int*>(row_idx), (long long)cols);
  ck(cudaGetLastError(), "glue::scatter_store_rows launch");
}

void add_scaled_rows_dev(float* y, const float* x, const float* scale_rows, std::int64_t m,
                         std::int64_t cols, void* stream) {
  if (m <= 0 || cols <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::add_scaled_rows_dev: invalid geometry");
  const bool aligned = ((cols & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0);
  if (aligned) {
    const long long cols4 = cols >> 2;
    const unsigned gy = (unsigned)(((unsigned long long)cols4 + kThreads - 1) / kThreads);
    dim3 grid((unsigned)m, gy);
    add_scaled_rows_dev_vec4_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x), scale_rows, cols4);
  } else {
    const unsigned gy = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
    dim3 grid((unsigned)m, gy);
    add_scaled_rows_dev_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        y, x, scale_rows, (long long)cols);
  }
  ck(cudaGetLastError(), "glue::add_scaled_rows_dev launch");
}

void add_scaled_slots_dev(float* y, const float* yslot, const float* wslot, std::int64_t top_k,
                          std::int64_t m, std::int64_t cols, void* stream) {
  if (top_k <= 0 || m <= 0 || cols <= 0)
    throw Error(Error::Code::InvalidArgument, "glue::add_scaled_slots_dev: invalid geometry");
  const bool aligned = ((cols & 3) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(yslot) & 15u) == 0);
  if (aligned) {
    const long long cols4 = cols >> 2;
    const unsigned gy = (unsigned)(((unsigned long long)cols4 + kThreads - 1) / kThreads);
    dim3 grid((unsigned)m, gy);
    add_scaled_slots_dev_vec4_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(yslot), wslot,
        (long long)top_k, (long long)m, cols4);
  } else {
    const unsigned gy = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
    dim3 grid((unsigned)m, gy);
    add_scaled_slots_dev_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        y, yslot, wslot, (long long)top_k, (long long)m, (long long)cols);
  }
  ck(cudaGetLastError(), "glue::add_scaled_slots_dev launch");
}

}  // namespace pt10::model::glue
