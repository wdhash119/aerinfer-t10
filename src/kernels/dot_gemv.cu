// SPDX-License-Identifier: Apache-2.0
// 自写：dot / GEMV（fp32 与 GGUF 块量化权重直读）+ 块反量化。面向 sm_75（T10）的 B=1 decode 路径。
// 无 fast math；块解码公式全部取自 block_decode.hpp（与 CPU 参考实现同一份代码，逐位一致）。
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "block_decode.hpp"

namespace pt10::kernels {
namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

// ---------------------------------------------------------------------------
// dot_f32：单 block 归约（保持确定性加法顺序：线程内顺序和 + 固定树归约）。
// ---------------------------------------------------------------------------
__global__ void dot_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, long long n, float* out) {
  const int tid = threadIdx.x;
  float acc = 0.0f;
  for (long long i = tid; i < n; i += blockDim.x) acc = fmaf(a[i], b[i], acc);
  __shared__ float red[kThreads];
  red[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  if (tid == 0) *out = red[0];
}

__device__ __forceinline__ float warp_partial_f32(const float* __restrict__ wr, const float* __restrict__ x,
                                                  long long cols, int lane) {
  float acc = 0.0f;
  if ((cols & 3) == 0) {
    for (long long i = lane * 4; i < cols; i += 128) {
      const float4 wv = *reinterpret_cast<const float4*>(wr + i);
      const float4 xv = *reinterpret_cast<const float4*>(x + i);
      acc = fmaf(wv.x, xv.x, acc);
      acc = fmaf(wv.y, xv.y, acc);
      acc = fmaf(wv.z, xv.z, acc);
      acc = fmaf(wv.w, xv.w, acc);
    }
  } else {
    for (long long i = lane; i < cols; i += 32) acc = fmaf(wr[i], x[i], acc);
  }
  return warp_reduce_sum(acc);
}

__global__ void gemv_f32_kernel(const float* __restrict__ w, const float* __restrict__ x, long long rows,
                                long long cols, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  if (row >= rows) return;
  const float acc = warp_partial_f32(w + row * cols, x, cols, lane);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// gemv_quant：每个 warp 负责一个输出行；lane 按元素位置分工。
// ---------------------------------------------------------------------------
template <DType DT>
__device__ __forceinline__ float quant_row_dot(const void* __restrict__ wrow, const float* __restrict__ x,
                                               long long cols, int lane);

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q8_0>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 32;
  const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(wrow);
  float acc = 0.0f;
  for (long long b = 0; b < nb; ++b) {
    const float d = pt10_half_to_float(blk[b].d);
    const long long e = b * 32 + lane;
    acc = fmaf(d * (float)blk[b].qs[lane], x[e], acc);
  }
  return warp_reduce_sum(acc);
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q4_0>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 32;
  const BlockQ4_0* blk = reinterpret_cast<const BlockQ4_0*>(wrow);
  float acc = 0.0f;
  const int byte = lane & 15;
  const int high = lane >> 4;
  for (long long b = 0; b < nb; ++b) {
    const float d = pt10_half_to_float(blk[b].d);
    const uint8_t qb = blk[b].qs[byte];
    const int q = (high ? (int)(qb >> 4) : (int)(qb & 0x0Fu)) - 8;
    const long long e = b * 32 + lane;
    acc = fmaf(d * (float)q, x[e], acc);
  }
  return warp_reduce_sum(acc);
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q4_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(wrow);
  float acc = 0.0f;
  for (long long k = 0; k < nb; ++k) {
    const float d = pt10_half_to_float(blk[k].d);
    const float mn = pt10_half_to_float(blk[k].dmin);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint8_t sc0, mm0, sc1, mm1;
      q4k_scale_min(blk[k].scales, 2 * c + 0, sc0, mm0);
      q4k_scale_min(blk[k].scales, 2 * c + 1, sc1, mm1);
      const float d1 = d * (float)sc0;
      const float m1 = mn * (float)mm0;
      const float d2 = d * (float)sc1;
      const float m2 = mn * (float)mm1;
      const uint8_t qv = blk[k].qs[c * 32 + lane];
      const long long e0 = k * 256 + c * 64 + lane;
      const float w0 = d1 * (float)(int)(qv & 0x0Fu) - m1;
      const float w1 = d2 * (float)(int)(qv >> 4) - m2;
      acc = fmaf(w0, x[e0], acc);
      acc = fmaf(w1, x[e0 + 32], acc);
    }
  }
  return warp_reduce_sum(acc);
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q5_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(wrow);
  float acc = 0.0f;
  for (long long k = 0; k < nb; ++k) {
    const float d = pt10_half_to_float(blk[k].d);
    const float mn = pt10_half_to_float(blk[k].dmin);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint8_t sc0, mm0, sc1, mm1;
      q4k_scale_min(blk[k].scales, 2 * c + 0, sc0, mm0);
      q4k_scale_min(blk[k].scales, 2 * c + 1, sc1, mm1);
      const float d1 = d * (float)sc0;
      const float m1 = mn * (float)mm0;
      const float d2 = d * (float)sc1;
      const float m2 = mn * (float)mm1;
      const uint8_t qv = blk[k].qs[c * 32 + lane];
      const uint8_t qhb = blk[k].qh[lane];
      const int lo = (int)(qv & 0x0Fu) + ((qhb & (1u << (2 * c))) ? 16 : 0);
      const int hi = (int)(qv >> 4) + ((qhb & (2u << (2 * c))) ? 16 : 0);
      const long long e0 = k * 256 + c * 64 + lane;
      const float w0 = d1 * (float)lo - m1;
      const float w1 = d2 * (float)hi - m2;
      acc = fmaf(w0, x[e0], acc);
      acc = fmaf(w1, x[e0 + 32], acc);
    }
  }
  return warp_reduce_sum(acc);
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q6_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(wrow);
  float acc = 0.0f;
  for (long long k = 0; k < nb; ++k) {
    const float d = pt10_half_to_float(blk[k].d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* ql = blk[k].ql + h * 64;
      const uint8_t* qh = blk[k].qh + h * 32;
      const int8_t* sc = blk[k].scales + h * 8;
      const int is = lane >> 4;
      const int q1 = (int)((ql[lane + 0] & 0x0Fu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
      const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
      const int q3 = (int)((ql[lane + 0] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
      const int q4 = (int)((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
      const long long base = k * 256 + h * 128 + lane;
      const float w1 = d * (float)sc[is + 0] * (float)q1;
      const float w2 = d * (float)sc[is + 2] * (float)q2;
      const float w3 = d * (float)sc[is + 4] * (float)q3;
      const float w4 = d * (float)sc[is + 6] * (float)q4;
      acc = fmaf(w1, x[base], acc);
      acc = fmaf(w2, x[base + 32], acc);
      acc = fmaf(w3, x[base + 64], acc);
      acc = fmaf(w4, x[base + 96], acc);
    }
  }
  return warp_reduce_sum(acc);
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::IQ4_NL>(const void* __restrict__ wrow,
                                                              const float* __restrict__ x, long long cols,
                                                              int lane) {
  const long long nb = cols / 32;
  const BlockIQ4_NL* blk = reinterpret_cast<const BlockIQ4_NL*>(wrow);
  float acc = 0.0f;
  const int byte = lane & 15;
  const int high = lane >> 4;
  for (long long b = 0; b < nb; ++b) {
    const float d = pt10_half_to_float(blk[b].d);
    const uint8_t qb = blk[b].qs[byte];
    const int nib = high ? (int)(qb >> 4) : (int)(qb & 0x0Fu);
    const long long e = b * 32 + lane;
    acc = fmaf(d * (float)iq4nl_value(nib), x[e], acc);
  }
  return warp_reduce_sum(acc);
}

template <DType DT>
__global__ void gemv_quant_kernel(const void* __restrict__ w, const float* __restrict__ x, long long rows,
                                  long long cols, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  if (row >= rows) return;
  const std::size_t block_bytes = gguf_block_bytes(DT);
  const long long block_elems = gguf_block_elements(DT);
  const std::size_t row_bytes = (std::size_t)(cols / block_elems) * block_bytes;
  const void* wrow = reinterpret_cast<const uint8_t*>(w) + (std::size_t)row * row_bytes;
  const float acc = quant_row_dot<DT>(wrow, x, cols, lane);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// 整行反量化：每线程一块，写 BE 个 float。
// ---------------------------------------------------------------------------
template <DType DT>
__global__ void dequant_row_kernel(const void* __restrict__ w, long long nblocks, float* __restrict__ out,
                                   long long cols) {
  const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const std::size_t block_bytes = gguf_block_bytes(DT);
  const long long block_elems = gguf_block_elements(DT);
  float tmp[256];
  const void* p = reinterpret_cast<const uint8_t*>(w) + (std::size_t)b * block_bytes;
  dequant_block(DT, p, tmp);
  if (cols < 0) return;
  const long long row = b / (cols / block_elems);
  const long long blk_in_row = b % (cols / block_elems);
  float* dst = out + row * cols + blk_in_row * block_elems;
  for (long long i = 0; i < block_elems; ++i) dst[i] = tmp[i];
}

bool supported_dtype(DType dt) {
  return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K ||
         dt == DType::Q6_K || dt == DType::IQ4_NL;
}

}  // namespace

std::size_t gemv_block_bytes(DType dtype) { return gguf_block_bytes(dtype); }

std::int64_t gemv_block_elements(DType dtype) { return (std::int64_t)gguf_block_elements(dtype); }

void dot_f32(const float* a, const float* b, std::int64_t n, float* out, void* stream) {
  if (n <= 0) {
    throw Error(Error::Code::InvalidArgument, "dot_f32: n must be > 0");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dot_f32_kernel<<<1, kThreads, 0, s>>>(a, b, (long long)n, out);
  ck(cudaGetLastError(), "dot_f32 launch");
}

void gemv_f32(const float* w, const float* x, std::int64_t rows, std::int64_t cols, float* y, void* stream) {
  if (rows <= 0 || cols <= 0) {
    throw Error(Error::Code::InvalidArgument, "gemv_f32: rows/cols must be > 0");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  gemv_f32_kernel<<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
  ck(cudaGetLastError(), "gemv_f32 launch");
}

void gemv_quant(const void* w, DType dtype, std::int64_t rows, std::int64_t cols, const float* x, float* y,
                void* stream) {
  if (rows <= 0 || cols <= 0) {
    throw Error(Error::Code::InvalidArgument, "gemv_quant: rows/cols must be > 0");
  }
  if (!supported_dtype(dtype)) {
    throw Error(Error::Code::Unsupported, "gemv_quant: unsupported dtype id " + std::to_string((int)dtype));
  }
  const long long be = gemv_block_elements(dtype);
  if (cols % be != 0) {
    throw Error(Error::Code::InvalidArgument, "gemv_quant: cols must be a multiple of block elements");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  switch (dtype) {
    case DType::Q8_0:
      gemv_quant_kernel<DType::Q8_0><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    case DType::Q4_0:
      gemv_quant_kernel<DType::Q4_0><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    case DType::Q4_K:
      gemv_quant_kernel<DType::Q4_K><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    case DType::Q5_K:
      gemv_quant_kernel<DType::Q5_K><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    case DType::Q6_K:
      gemv_quant_kernel<DType::Q6_K><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    case DType::IQ4_NL:
      gemv_quant_kernel<DType::IQ4_NL><<<grid, kThreads, 0, s>>>(w, x, (long long)rows, (long long)cols, y);
      break;
    default:
      break;
  }
  ck(cudaGetLastError(), "gemv_quant launch");
}

void dequant_row(const void* w, DType dtype, std::int64_t n, float* out, void* stream) {
  if (!supported_dtype(dtype)) {
    throw Error(Error::Code::Unsupported, "dequant_row: unsupported dtype id " + std::to_string((int)dtype));
  }
  const long long be = gemv_block_elements(dtype);
  if (n <= 0 || n % be != 0) {
    throw Error(Error::Code::InvalidArgument, "dequant_row: n must be a positive multiple of block elements");
  }
  const long long nblocks = n / be;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((nblocks + 127) / 128);
  switch (dtype) {
    case DType::Q8_0:
      dequant_row_kernel<DType::Q8_0><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    case DType::Q4_0:
      dequant_row_kernel<DType::Q4_0><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    case DType::Q4_K:
      dequant_row_kernel<DType::Q4_K><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    case DType::Q5_K:
      dequant_row_kernel<DType::Q5_K><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    case DType::Q6_K:
      dequant_row_kernel<DType::Q6_K><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    case DType::IQ4_NL:
      dequant_row_kernel<DType::IQ4_NL><<<grid, 128, 0, s>>>(w, nblocks, out, n);
      break;
    default:
      break;
  }
  ck(cudaGetLastError(), "dequant_row launch");
}

}  // namespace pt10::kernels
