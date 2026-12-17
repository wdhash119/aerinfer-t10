// SPDX-License-Identifier: Apache-2.0
// 自写（照配方重写）：MMQ 路线 —— 激活量化为 Q8_1 块（llama.cpp 布局：fp16 d、fp16 s、32×int8，36B），
// 权重按 GGUF 块直读，Q8_0/Q4_0 走 dp4a 整数精确点积、K-quant（Q4_K/Q5_K/Q6_K）走 fp32 反量化 FMA。
// 配方思路来自 shale engine/src/poly/mmq.cu（MIT）与 ggml-cuda 的 dp4a 路径，本文件为照配方重写，未复制其模板机器。
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#include "block_decode.hpp"

namespace pt10::kernels {
namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;
constexpr int kQ81BlocksPerByte = 36;
constexpr int kQ81PadBlocks = 128;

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

__device__ __forceinline__ int ld_i32_unaligned(const int8_t* p) {
  const uint32_t u = (uint32_t)(uint8_t)p[0] | ((uint32_t)(uint8_t)p[1] << 8) |
                     ((uint32_t)(uint8_t)p[2] << 16) | ((uint32_t)(uint8_t)p[3] << 24);
  return (int)u;
}

// ---------------------------------------------------------------------------
// 激活量化：每个线程一个 32 值 Q8_1 块。
//   d = amax / 127, q = roundf(x / d) clamp [-127,127], s = (sum q) * d
//   d / s 以 fp16 存储（round-to-nearest-even）。
// ---------------------------------------------------------------------------
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, BlockQ8_1* __restrict__ xq, long long nblocks) {
  const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const float* xb = x + b * 32;
  float amax = 0.0f;
  for (int j = 0; j < 32; ++j) {
    const float v = fabsf(xb[j]);
    amax = v > amax ? v : amax;
  }
  const float d = amax / 127.0f;
  const float id = amax == 0.0f ? 0.0f : 1.0f / d;
  int sum = 0;
  BlockQ8_1* blk = xq + b;
  for (int j = 0; j < 32; ++j) {
    int q = (int)roundf(xb[j] * id);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    blk->qs[j] = (int8_t)q;
    sum += q;
  }
  blk->d = __half_as_ushort(__float2half(d));
  blk->s = __half_as_ushort(__float2half((float)sum * d));
}

// ---------------------------------------------------------------------------
// mmvq：每个 warp 负责 W 的一行，输出 M 行激活的点积。
// ---------------------------------------------------------------------------
template <DType DT, int M>
__device__ __forceinline__ void mmvq_row(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                         long long cols, int lane, float (&acc)[M]);

template <int M>
__device__ __forceinline__ void mmvq_row_q8_0(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nblocks = cols / 32;
  const BlockQ8_0* wr = reinterpret_cast<const BlockQ8_0*>(wrow);
  for (long long b0 = 0; b0 < nblocks; b0 += 4) {
    const int blkidx = (int)(b0 + (lane >> 3));
    if (blkidx >= nblocks) continue;
    const int sub = lane & 7;
    const BlockQ8_0* blk = wr + blkidx;
    const float wd = pt10_half_to_float(blk->d);
    const int wv = ld_i32_unaligned(blk->qs + sub * 4);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nblocks + blkidx;
      const float xd = pt10_half_to_float(xb->d);
      const int xv = *reinterpret_cast<const int*>(xb->qs + sub * 4);
      const int d = __dp4a(wv, xv, 0);
      acc[t] += (float)d * wd * xd;
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q4_0(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nblocks = cols / 32;
  const BlockQ4_0* wr = reinterpret_cast<const BlockQ4_0*>(wrow);
  for (long long b0 = 0; b0 < nblocks; b0 += 4) {
    const int blkidx = (int)(b0 + (lane >> 3));
    if (blkidx >= nblocks) continue;
    const int sub = lane & 7;
    const BlockQ4_0* blk = wr + blkidx;
    const float wd = pt10_half_to_float(blk->d);
    const int high = sub >> 2;
    const uint8_t* p = blk->qs + (sub & 3) * 4;
    uint32_t wpack = 0;
    for (int i = 0; i < 4; ++i) {
      const int nib = high ? (int)(p[i] >> 4) : (int)(p[i] & 0x0Fu);
      const int8_t q = (int8_t)(nib - 8);
      wpack |= ((uint32_t)(uint8_t)q) << (8 * i);
    }
    const int wv = (int)wpack;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nblocks + blkidx;
      const float xd = pt10_half_to_float(xb->d);
      const int xv = *reinterpret_cast<const int*>(xb->qs + sub * 4);
      const int d = __dp4a(wv, xv, 0);
      acc[t] += (float)d * wd * xd;
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q4_k(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 256;
  const long long xnb = cols / 32;
  const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(wrow);
  for (long long k = 0; k < nb; ++k) {
    const float d = pt10_half_to_float(blk[k].d);
    const float mn = pt10_half_to_float(blk[k].dmin);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint8_t sc0, mm0, sc1, mm1;
      q4k_scale_min(blk[k].scales, 2 * c + 0, sc0, mm0);
      q4k_scale_min(blk[k].scales, 2 * c + 1, sc1, mm1);
      const float w0 = d * (float)sc0 * (float)(int)(blk[k].qs[c * 32 + lane] & 0x0Fu) - mn * (float)mm0;
      const float w1 = d * (float)sc1 * (float)(int)(blk[k].qs[c * 32 + lane] >> 4) - mn * (float)mm1;
      const long long xb0 = k * 8 + c * 2;
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const BlockQ8_1* b0 = xq + (long long)t * xnb + xb0;
        const BlockQ8_1* b1 = b0 + 1;
        acc[t] += w0 * ((float)b0->qs[lane] * pt10_half_to_float(b0->d));
        acc[t] += w1 * ((float)b1->qs[lane] * pt10_half_to_float(b1->d));
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q5_k(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 256;
  const long long xnb = cols / 32;
  const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(wrow);
  for (long long k = 0; k < nb; ++k) {
    const float d = pt10_half_to_float(blk[k].d);
    const float mn = pt10_half_to_float(blk[k].dmin);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint8_t sc0, mm0, sc1, mm1;
      q4k_scale_min(blk[k].scales, 2 * c + 0, sc0, mm0);
      q4k_scale_min(blk[k].scales, 2 * c + 1, sc1, mm1);
      const uint8_t qv = blk[k].qs[c * 32 + lane];
      const uint8_t qhb = blk[k].qh[lane];
      const int lo = (int)(qv & 0x0Fu) + ((qhb & (1u << (2 * c))) ? 16 : 0);
      const int hi = (int)(qv >> 4) + ((qhb & (2u << (2 * c))) ? 16 : 0);
      const float w0 = d * (float)sc0 * (float)lo - mn * (float)mm0;
      const float w1 = d * (float)sc1 * (float)hi - mn * (float)mm1;
      const long long xb0 = k * 8 + c * 2;
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const BlockQ8_1* b0 = xq + (long long)t * xnb + xb0;
        const BlockQ8_1* b1 = b0 + 1;
        acc[t] += w0 * ((float)b0->qs[lane] * pt10_half_to_float(b0->d));
        acc[t] += w1 * ((float)b1->qs[lane] * pt10_half_to_float(b1->d));
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q6_k(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 256;
  const long long xnb = cols / 32;
  const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(wrow);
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
      const float w1 = d * (float)sc[is + 0] * (float)q1;
      const float w2 = d * (float)sc[is + 2] * (float)q2;
      const float w3 = d * (float)sc[is + 4] * (float)q3;
      const float w4 = d * (float)sc[is + 6] * (float)q4;
      const long long xb0 = k * 8 + h * 4;
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const BlockQ8_1* b0 = xq + (long long)t * xnb + xb0;
        acc[t] += w1 * ((float)b0[0].qs[lane] * pt10_half_to_float(b0[0].d));
        acc[t] += w2 * ((float)b0[1].qs[lane] * pt10_half_to_float(b0[1].d));
        acc[t] += w3 * ((float)b0[2].qs[lane] * pt10_half_to_float(b0[2].d));
        acc[t] += w4 * ((float)b0[3].qs[lane] * pt10_half_to_float(b0[3].d));
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_iq4_nl(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                                long long cols, int lane, float (&acc)[M]) {
  const long long nblocks = cols / 32;
  const BlockIQ4_NL* wr = reinterpret_cast<const BlockIQ4_NL*>(wrow);
  const int byte = lane & 15;
  const int high = lane >> 4;
  for (long long b = 0; b < nblocks; ++b) {
    const BlockIQ4_NL* blk = wr + b;
    const float wd = pt10_half_to_float(blk->d);
    const uint8_t qb = blk->qs[byte];
    const int nib = high ? (int)(qb >> 4) : (int)(qb & 0x0Fu);
    const float wv = wd * (float)iq4nl_value(nib);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nblocks + b;
      acc[t] += wv * ((float)xb->qs[lane] * pt10_half_to_float(xb->d));
    }
  }
}

template <DType DT, int M>
__global__ void mmvq_kernel(const void* __restrict__ w, long long w_rows, long long w_cols,
                            const BlockQ8_1* __restrict__ xq, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  if (row >= w_rows) return;
  const long long be = gguf_block_elements(DT);
  const std::size_t bb = gguf_block_bytes(DT);
  const std::size_t row_bytes = (std::size_t)(w_cols / be) * bb;
  const void* wrow = reinterpret_cast<const uint8_t*>(w) + (std::size_t)row * row_bytes;
  float acc[M];
#pragma unroll
  for (int t = 0; t < M; ++t) acc[t] = 0.0f;
  if (DT == DType::Q8_0) {
    mmvq_row_q8_0<M>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q4_0) {
    mmvq_row_q4_0<M>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q4_K) {
    mmvq_row_q4_k<M>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q5_K) {
    mmvq_row_q5_k<M>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::IQ4_NL) {
    mmvq_row_iq4_nl<M>(wrow, xq, w_cols, lane, acc);
  } else {
    // 语义提示（T-11，注释级，不改行为）：这个 else 专给 Q6_K，不是「其余 dtype 的兜底」。
    // 上面的启动器 launch_mmvq_m 只对 Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL 六种实例化，
    // 而 mmvq() 在入口已经用 gguf_block_elements(dtype)==0 拒掉了其余全部 dtype
    // （Error::Unsupported），所以走到这里的 DT 只可能是 Q6_K。新增 dtype 时必须同时
    // 补上面五条分支，不能依赖这个 else 兜住，否则会被当成 Q6_K 静默错算。
    mmvq_row_q6_k<M>(wrow, xq, w_cols, lane, acc);
  }
#pragma unroll
  for (int t = 0; t < M; ++t) {
    const float total = warp_reduce_sum(acc[t]);
    if (lane == 0) y[(long long)t * w_rows + row] = total;
  }
}

template <int M>
void launch_mmvq_m(const void* w, DType dtype, long long w_rows, long long w_cols, const BlockQ8_1* xq, float* y,
                   cudaStream_t s) {
  const int grid = (int)((w_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  switch (dtype) {
    case DType::Q8_0:
      mmvq_kernel<DType::Q8_0, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    case DType::Q4_0:
      mmvq_kernel<DType::Q4_0, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    case DType::Q4_K:
      mmvq_kernel<DType::Q4_K, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    case DType::Q5_K:
      mmvq_kernel<DType::Q5_K, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    case DType::Q6_K:
      mmvq_kernel<DType::Q6_K, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    case DType::IQ4_NL:
      mmvq_kernel<DType::IQ4_NL, M><<<grid, kThreads, 0, s>>>(w, w_rows, w_cols, xq, y);
      break;
    default:
      break;
  }
  ck(cudaGetLastError(), "mmvq launch");
}

}  // namespace

std::size_t mmq_q8_1_bytes(std::int64_t cols, std::int64_t rows) {
  if (cols <= 0 || rows <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument, "mmq_q8_1_bytes: cols must be >0 and multiple of 32, rows >0");
  }
  const long long nblocks = cols / 32;
  return (std::size_t)(rows * nblocks + kQ81PadBlocks) * kQ81BlocksPerByte;
}

void mmq_quantize_q8_1(const float* x, void* xq, std::int64_t cols, std::int64_t rows, void* stream) {
  if (cols <= 0 || rows <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument, "mmq_quantize_q8_1: cols must be >0 and multiple of 32, rows >0");
  }
  const long long nblocks = rows * (cols / 32);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // 尾部 128 块余量清零，避免读到未初始化内存。
  ck(cudaMemsetAsync(reinterpret_cast<uint8_t*>(xq) + (std::size_t)nblocks * kQ81BlocksPerByte, 0,
                     (std::size_t)kQ81PadBlocks * kQ81BlocksPerByte, s),
     "mmq q8_1 zero tail");
  const int grid = (int)((nblocks + 127) / 128);
  quantize_q8_1_kernel<<<grid, 128, 0, s>>>(x, reinterpret_cast<BlockQ8_1*>(xq), nblocks);
  ck(cudaGetLastError(), "mmq_quantize_q8_1 launch");
}

void mmvq(const void* w, DType dtype, std::int64_t w_rows, std::int64_t w_cols, const void* xq, std::int64_t m,
          float* y, void* stream) {
  if (w_rows <= 0 || w_cols <= 0 || m < 1 || m > 8) {
    throw Error(Error::Code::InvalidArgument, "mmvq: invalid rows/cols/m (m in [1,8])");
  }
  const long long be = gguf_block_elements(dtype);
  if (be == 0) {
    throw Error(Error::Code::Unsupported, "mmvq: unsupported dtype id " + std::to_string((int)dtype));
  }
  if (w_cols % be != 0) {
    throw Error(Error::Code::InvalidArgument, "mmvq: cols must be a multiple of block elements");
  }
  const BlockQ8_1* xqp = reinterpret_cast<const BlockQ8_1*>(xq);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (m) {
    case 1: launch_mmvq_m<1>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 2: launch_mmvq_m<2>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 3: launch_mmvq_m<3>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 4: launch_mmvq_m<4>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 5: launch_mmvq_m<5>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 6: launch_mmvq_m<6>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 7: launch_mmvq_m<7>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    case 8: launch_mmvq_m<8>(w, dtype, w_rows, w_cols, xqp, y, s); break;
    default: break;
  }
}

}  // namespace pt10::kernels
