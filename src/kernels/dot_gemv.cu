// SPDX-License-Identifier: Apache-2.0
// 自写：dot / GEMV（fp32 与 GGUF 块量化权重直读）+ 块反量化。面向 sm_75（T10）的 B=1 decode 路径。
// 无 fast math；块解码公式全部取自 block_decode.hpp（与 CPU 参考实现同一份代码，逐位一致）。
//
// M3-2（T-2，worker-kernel）吞吐重构（配方参考，未复制代码行）：
//   - ninfer-t10 src/ops/linear/gguf/ggml_bridge_vec.cuh（Apache-2.0）：warp 行映射 +
//     每 slice 一次解码成寄存器里的权重字再与激活点积；本文件据此改写为「每 lane 每次迭代
//     处理 8 个连续/成组元素、float4 激活载入、多累加器 ILP、4 字节权重载入」。
//   - llama.cpp ggml-cuda vec_dot 配方（经 ninfer-t10 与 PORTING.md 既有口径转述）：K-quant
//     每 64 元素组共享一组 scale/min，先解到寄存器再乘加；IQ4_NL 码表寄存器合成。
//   - references/shale（MIT）：仅借设计（warp 内多 lane 分工、多累加器），未复制代码。
// 数值口径：权重按 float 解码后与 fp32 激活 FMA；归约顺序从「单累加器顺序加」改为
// 「每组 8 个独立累加器、末尾树合并」，仍满足 pt10_test_kernels 的 norm_rel < 1e-4 门。
#include "kernels.hpp"

#include <cuda_fp16.h>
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

__device__ __forceinline__ uint16_t ld_u16(const void* p) {
  return __ldg(reinterpret_cast<const unsigned short*>(p));
}

__device__ __forceinline__ uint32_t ld_u32_aligned(const void* p) {
  return __ldg(reinterpret_cast<const uint32_t*>(p));
}

// 2 字节对齐地址上的 4 字节载入（GGUF 块头 2B 的 d/dmin 使块内 payload 至少 2B 对齐，
// 但块步长 34/18/210 不保证 4B 对齐）；两条 u16 载入合成为一个字，比 4 条字节载入少一半指令。
__device__ __forceinline__ uint32_t ld_u32_even(const void* p) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
  const uint32_t lo = (uint32_t)ld_u16(b);
  const uint32_t hi = (uint32_t)ld_u16(b + 2);
  return lo | (hi << 16);
}

__device__ __forceinline__ float half_at(const void* p) { return pt10_half_to_float(ld_u16(p)); }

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
// gemv_quant（M3-2 向量化）：每个 warp 负责一个输出行；每个 lane 每次迭代处理 8 个元素
// （两个 float4 激活载入），用 8 个独立累加器保 ILP，末尾树合并后做 warp 归约。
//   - Q8_0：8 lane/块（每 lane 8B int8，2×float4），每 warp 迭代 8 块（8 个 32 值块）。
//   - Q4_0 / IQ4_NL：4 lane/块（每 lane 4B nibble → 8 值，低 nibble 4 个 + 高 nibble 4 个，
//     分别对应元素 4*sub..+3 与 16+4*sub..+3），每 warp 迭代 8 块。
//   - Q4_K / Q5_K / Q6_K：32 lane/块（每 lane 4B 权重字 → 8 值），每 warp 迭代 1 个 256 值块，
//     scale/min 在寄存器里一次解出（每 64 元素组一组），Q5_K 的 4 位高位由 qh 字移位掩码展开。
// ---------------------------------------------------------------------------
template <DType DT>
__device__ __forceinline__ float quant_row_dot(const void* __restrict__ wrow, const float* __restrict__ x,
                                               long long cols, int lane);

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q8_0>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;  // 8 blocks per warp iteration
  const int sub = lane & 3;   // 8 bytes per lane per block
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ8_0);
    const float d = half_at(blk);
    const uint32_t w0 = ld_u32_even(blk + 2 + sub * 8);
    const uint32_t w1 = ld_u32_even(blk + 2 + sub * 8 + 4);
    const long long e = b * 32 + sub * 8;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 4);
    a0 = fmaf(d * (float)(int8_t)(w0 & 0xFFu), x0.x, a0);
    a1 = fmaf(d * (float)(int8_t)((w0 >> 8) & 0xFFu), x0.y, a1);
    a2 = fmaf(d * (float)(int8_t)((w0 >> 16) & 0xFFu), x0.z, a2);
    a3 = fmaf(d * (float)(int8_t)((w0 >> 24) & 0xFFu), x0.w, a3);
    a4 = fmaf(d * (float)(int8_t)(w1 & 0xFFu), x1.x, a4);
    a5 = fmaf(d * (float)(int8_t)((w1 >> 8) & 0xFFu), x1.y, a5);
    a6 = fmaf(d * (float)(int8_t)((w1 >> 16) & 0xFFu), x1.z, a6);
    a7 = fmaf(d * (float)(int8_t)((w1 >> 24) & 0xFFu), x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q4_0>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;  // 8 blocks per warp iteration
  const int sub = lane & 3;   // 4 bytes -> 8 nibble values
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ4_0);
    const float d = half_at(blk);
    const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
    const long long e = b * 32 + sub * 4;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 16);
    a0 = fmaf(d * (float)((int)(w & 0x0Fu) - 8), x0.x, a0);
    a1 = fmaf(d * (float)((int)((w >> 8) & 0x0Fu) - 8), x0.y, a1);
    a2 = fmaf(d * (float)((int)((w >> 16) & 0x0Fu) - 8), x0.z, a2);
    a3 = fmaf(d * (float)((int)((w >> 24) & 0x0Fu) - 8), x0.w, a3);
    a4 = fmaf(d * (float)((int)((w >> 4) & 0x0Fu) - 8), x1.x, a4);
    a5 = fmaf(d * (float)((int)((w >> 12) & 0x0Fu) - 8), x1.y, a5);
    a6 = fmaf(d * (float)((int)((w >> 20) & 0x0Fu) - 8), x1.z, a6);
    a7 = fmaf(d * (float)((int)((w >> 28) & 0x0Fu) - 8), x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::IQ4_NL>(const void* __restrict__ wrow,
                                                              const float* __restrict__ x, long long cols,
                                                              int lane) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;
  const int sub = lane & 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockIQ4_NL);
    const float d = half_at(blk);
    const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
    const long long e = b * 32 + sub * 4;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 16);
    a0 = fmaf(d * (float)iq4nl_value((int)(w & 0x0Fu)), x0.x, a0);
    a1 = fmaf(d * (float)iq4nl_value((int)((w >> 8) & 0x0Fu)), x0.y, a1);
    a2 = fmaf(d * (float)iq4nl_value((int)((w >> 16) & 0x0Fu)), x0.z, a2);
    a3 = fmaf(d * (float)iq4nl_value((int)((w >> 24) & 0x0Fu)), x0.w, a3);
    a4 = fmaf(d * (float)iq4nl_value((int)((w >> 4) & 0x0Fu)), x1.x, a4);
    a5 = fmaf(d * (float)iq4nl_value((int)((w >> 12) & 0x0Fu)), x1.y, a5);
    a6 = fmaf(d * (float)iq4nl_value((int)((w >> 20) & 0x0Fu)), x1.z, a6);
    a7 = fmaf(d * (float)iq4nl_value((int)((w >> 28) & 0x0Fu)), x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q4_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(wrow);
  const int j = lane >> 3;    // 64-element group (4 groups)
  const int sub = lane & 7;   // 4-byte chunk inside the group's 32 qs bytes
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long k = 0; k < nb; ++k) {
    const BlockQ4_K* bk = blk + k;
    const uint32_t qw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qs) + lane);
    uint8_t sc0, mm0, sc1, mm1;
    q4k_scale_min(bk->scales, 2 * j + 0, sc0, mm0);
    q4k_scale_min(bk->scales, 2 * j + 1, sc1, mm1);
    const float d = half_at(&bk->d);
    const float mn = half_at(&bk->dmin);
    const float d1 = d * (float)sc0;
    const float m1 = mn * (float)mm0;
    const float d2 = d * (float)sc1;
    const float m2 = mn * (float)mm1;
    const long long e = k * 256 + j * 64 + sub * 4;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 32);
    a0 = fmaf(d1 * (float)(int)(qw & 0x0Fu) - m1, x0.x, a0);
    a1 = fmaf(d1 * (float)(int)((qw >> 8) & 0x0Fu) - m1, x0.y, a1);
    a2 = fmaf(d1 * (float)(int)((qw >> 16) & 0x0Fu) - m1, x0.z, a2);
    a3 = fmaf(d1 * (float)(int)((qw >> 24) & 0x0Fu) - m1, x0.w, a3);
    a4 = fmaf(d2 * (float)(int)((qw >> 4) & 0x0Fu) - m2, x1.x, a4);
    a5 = fmaf(d2 * (float)(int)((qw >> 12) & 0x0Fu) - m2, x1.y, a5);
    a6 = fmaf(d2 * (float)(int)((qw >> 20) & 0x0Fu) - m2, x1.z, a6);
    a7 = fmaf(d2 * (float)(int)((qw >> 28) & 0x0Fu) - m2, x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q5_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(wrow);
  const int j = lane >> 3;
  const int sub = lane & 7;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long k = 0; k < nb; ++k) {
    const BlockQ5_K* bk = blk + k;
    const uint32_t qw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qs) + lane);
    const uint32_t qhw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qh) + sub);
    const uint32_t lo_bits = (qhw >> (2 * j)) & 0x01010101u;
    const uint32_t hi_bits = (qhw >> (2 * j + 1)) & 0x01010101u;
    uint8_t sc0, mm0, sc1, mm1;
    q4k_scale_min(bk->scales, 2 * j + 0, sc0, mm0);
    q4k_scale_min(bk->scales, 2 * j + 1, sc1, mm1);
    const float d = half_at(&bk->d);
    const float mn = half_at(&bk->dmin);
    const float d1 = d * (float)sc0;
    const float m1 = mn * (float)mm0;
    const float d2 = d * (float)sc1;
    const float m2 = mn * (float)mm1;
    const long long e = k * 256 + j * 64 + sub * 4;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 32);
    a0 = fmaf(d1 * (float)((int)(qw & 0x0Fu) + (((lo_bits) & 1u) ? 16 : 0)) - m1, x0.x, a0);
    a1 = fmaf(d1 * (float)((int)((qw >> 8) & 0x0Fu) + (((lo_bits >> 8) & 1u) ? 16 : 0)) - m1, x0.y, a1);
    a2 = fmaf(d1 * (float)((int)((qw >> 16) & 0x0Fu) + (((lo_bits >> 16) & 1u) ? 16 : 0)) - m1, x0.z, a2);
    a3 = fmaf(d1 * (float)((int)((qw >> 24) & 0x0Fu) + (((lo_bits >> 24) & 1u) ? 16 : 0)) - m1, x0.w, a3);
    a4 = fmaf(d2 * (float)((int)((qw >> 4) & 0x0Fu) + (((hi_bits) & 1u) ? 16 : 0)) - m2, x1.x, a4);
    a5 = fmaf(d2 * (float)((int)((qw >> 12) & 0x0Fu) + (((hi_bits >> 8) & 1u) ? 16 : 0)) - m2, x1.y, a5);
    a6 = fmaf(d2 * (float)((int)((qw >> 20) & 0x0Fu) + (((hi_bits >> 16) & 1u) ? 16 : 0)) - m2, x1.z, a6);
    a7 = fmaf(d2 * (float)((int)((qw >> 28) & 0x0Fu) + (((hi_bits >> 24) & 1u) ? 16 : 0)) - m2, x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q6_K>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x, long long cols,
                                                            int lane) {
  const long long nb = cols / 256;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int h = lane >> 4;        // 128-element half of the 256 block
  const int p = (lane & 15) * 4;  // 4-byte chunk offset within the half's 64 ql bytes
  const int isel = (p & 16) ? 1 : 0;
  const int sbase = h * 8 + isel;
  const int slo = (p < 32) ? sbase : sbase + 2;
  const int shi = (p < 32) ? sbase + 4 : sbase + 6;
  const int sh_lo = (p < 32) ? 0 : 2;
  const int sh_hi = (p < 32) ? 4 : 6;
  const int qh_off = 128 + h * 32 + (p & 31);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (long long k = 0; k < nb; ++k) {
    const uint8_t* bk = base + (std::size_t)k * sizeof(BlockQ6_K);
    const uint32_t qw = ld_u32_even(bk + h * 64 + p);
    const uint32_t qhw = ld_u32_even(bk + qh_off);
    const int8_t* sc = reinterpret_cast<const int8_t*>(bk + 192);
    const float d = half_at(bk + 208);
    const float dl = d * (float)sc[slo];
    const float dh = d * (float)sc[shi];
    const long long e = k * 256 + h * 128 + p;
    const float4 x0 = *reinterpret_cast<const float4*>(x + e);
    const float4 x1 = *reinterpret_cast<const float4*>(x + e + 64);
    const int ql0 = (int)(qw & 0xFFu), ql1 = (int)((qw >> 8) & 0xFFu);
    const int ql2 = (int)((qw >> 16) & 0xFFu), ql3 = (int)((qw >> 24) & 0xFFu);
    const int qh0 = (int)(qhw & 0xFFu), qh1 = (int)((qhw >> 8) & 0xFFu);
    const int qh2 = (int)((qhw >> 16) & 0xFFu), qh3 = (int)((qhw >> 24) & 0xFFu);
    a0 = fmaf(dl * (float)(((ql0 & 0x0F) | (((qh0 >> sh_lo) & 3) << 4)) - 32), x0.x, a0);
    a1 = fmaf(dl * (float)(((ql1 & 0x0F) | (((qh1 >> sh_lo) & 3) << 4)) - 32), x0.y, a1);
    a2 = fmaf(dl * (float)(((ql2 & 0x0F) | (((qh2 >> sh_lo) & 3) << 4)) - 32), x0.z, a2);
    a3 = fmaf(dl * (float)(((ql3 & 0x0F) | (((qh3 >> sh_lo) & 3) << 4)) - 32), x0.w, a3);
    a4 = fmaf(dh * (float)(((ql0 >> 4) | (((qh0 >> sh_hi) & 3) << 4)) - 32), x1.x, a4);
    a5 = fmaf(dh * (float)(((ql1 >> 4) | (((qh1 >> sh_hi) & 3) << 4)) - 32), x1.y, a5);
    a6 = fmaf(dh * (float)(((ql2 >> 4) | (((qh2 >> sh_hi) & 3) << 4)) - 32), x1.z, a6);
    a7 = fmaf(dh * (float)(((ql3 >> 4) | (((qh3 >> sh_hi) & 3) << 4)) - 32), x1.w, a7);
  }
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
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
  const float acc = warp_reduce_sum(quant_row_dot<DT>(wrow, x, cols, lane));
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// M19-1：warp 协作整块反量化（1 warp = 1 block，0 局部内存栈溢出，100% 合并写）。
// 支持直出 float（dequant_row，与 block_decode.hpp 逐位一致）与 __half（dequant_row_f16）。
// ---------------------------------------------------------------------------
template <typename OutT>
__device__ __forceinline__ OutT to_dequant_out(float v);

template <>
__device__ __forceinline__ float to_dequant_out<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __half to_dequant_out<__half>(float v) {
  return __float2half_rn(v);
}

// M40: Q8_0 -> __half 专用 vec8 反量化（4 线程/块，1 warp 并发处理 8 个 Q8_0 块，grid 再减半）。
// 4× uint16_t (__ldg) 读取 8 个 int8，输出端按 uint4 (8× __half, STG.E.128 16B) 合并写出。
__global__ void dequant_q8_0_vec8_f16_kernel(const BlockQ8_0* __restrict__ w, long long nblocks,
                                             __half* __restrict__ out) {
  const long long b = (long long)blockIdx.x * (kWarpsPerBlock * 8) + (threadIdx.x >> 2);
  if (b >= nblocks) return;
  const int sub = threadIdx.x & 3;  // 0..3，每线程处理 8 元素
  const BlockQ8_0* blk = w + b;
  const float d = pt10_half_to_float(ld_u16(&blk->d));
  const int8_t* qs = blk->qs + sub * 8;
  const uint16_t q01 = ld_u16(qs + 0);
  const uint16_t q23 = ld_u16(qs + 2);
  const uint16_t q45 = ld_u16(qs + 4);
  const uint16_t q67 = ld_u16(qs + 6);
  const __half2 h01 = __floats2half2_rn(PT10_FMUL(d, (float)(int8_t)(q01 & 0xFFu)),
                                        PT10_FMUL(d, (float)(int8_t)(q01 >> 8)));
  const __half2 h23 = __floats2half2_rn(PT10_FMUL(d, (float)(int8_t)(q23 & 0xFFu)),
                                        PT10_FMUL(d, (float)(int8_t)(q23 >> 8)));
  const __half2 h45 = __floats2half2_rn(PT10_FMUL(d, (float)(int8_t)(q45 & 0xFFu)),
                                        PT10_FMUL(d, (float)(int8_t)(q45 >> 8)));
  const __half2 h67 = __floats2half2_rn(PT10_FMUL(d, (float)(int8_t)(q67 & 0xFFu)),
                                        PT10_FMUL(d, (float)(int8_t)(q67 >> 8)));
  uint4 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h01);
  u.y = *reinterpret_cast<const uint32_t*>(&h23);
  u.z = *reinterpret_cast<const uint32_t*>(&h45);
  u.w = *reinterpret_cast<const uint32_t*>(&h67);
  *reinterpret_cast<uint4*>(out + b * 32 + sub * 8) = u;
}

// M34: Q8_0 专用向量化反量化（8 线程/块，1 warp 并发处理 4 个 Q8_0 块）。
// sizeof(BlockQ8_0) == 34，故 blk->qs 仅保证 2 字节对齐；用 2× uint16_t (__ldg) 读取 4 个 int8，
// 输出端按 uint2 (4× __half, 8B) / float4 (4× float, 16B) 合并写出，grid 规模缩减 4×。
template <typename OutT>
__global__ void dequant_q8_0_vec4_kernel(const BlockQ8_0* __restrict__ w, long long nblocks,
                                         OutT* __restrict__ out) {
  const long long b = (long long)blockIdx.x * (kWarpsPerBlock * 4) + (threadIdx.x >> 3);
  if (b >= nblocks) return;
  const int sub = threadIdx.x & 7;  // 0..7，每线程处理 4 元素
  const BlockQ8_0* blk = w + b;
  const float d = pt10_half_to_float(ld_u16(&blk->d));
  const uint16_t q01 = ld_u16(blk->qs + sub * 4);
  const uint16_t q23 = ld_u16(blk->qs + sub * 4 + 2);
  const float v0 = PT10_FMUL(d, (float)(int8_t)(q01 & 0xFFu));
  const float v1 = PT10_FMUL(d, (float)(int8_t)(q01 >> 8));
  const float v2 = PT10_FMUL(d, (float)(int8_t)(q23 & 0xFFu));
  const float v3 = PT10_FMUL(d, (float)(int8_t)(q23 >> 8));
  OutT* dst = out + b * 32 + sub * 4;
  if constexpr (sizeof(OutT) == 2) {
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst) = u;
  } else {
    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
  }
}

template <DType DT, typename OutT>
__global__ void dequant_warp_kernel(const void* __restrict__ w, long long nblocks,
                                    OutT* __restrict__ out) {
  const long long b = (long long)blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (b >= nblocks) return;
  const int l = threadIdx.x & 31;

  if constexpr (DT == DType::Q8_0) {
    const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(w) + b;
    OutT* dst = out + b * 32;
    const float d = pt10_half_to_float(blk->d);
    dst[l] = to_dequant_out<OutT>(PT10_FMUL(d, (float)blk->qs[l]));
  } else if constexpr (DT == DType::Q4_0) {
    const BlockQ4_0* blk = reinterpret_cast<const BlockQ4_0*>(w) + b;
    OutT* dst = out + b * 32;
    const float d = pt10_half_to_float(blk->d);
    const uint8_t q = blk->qs[l & 15];
    const int v = (l < 16) ? ((int)(q & 0x0Fu) - 8) : ((int)(q >> 4) - 8);
    dst[l] = to_dequant_out<OutT>(PT10_FMUL(d, (float)v));
  } else if constexpr (DT == DType::IQ4_NL) {
    const BlockIQ4_NL* blk = reinterpret_cast<const BlockIQ4_NL*>(w) + b;
    OutT* dst = out + b * 32;
    const float d = pt10_half_to_float(blk->d);
    const uint8_t q = blk->qs[l & 15];
    const int idx = (l < 16) ? (int)(q & 0x0Fu) : (int)(q >> 4);
    dst[l] = to_dequant_out<OutT>(PT10_FMUL(d, (float)iq4nl_value(idx)));
  } else if constexpr (DT == DType::Q4_K) {
    const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(w) + b;
    OutT* dst = out + b * 256;
    const float d = pt10_half_to_float(ld_u16(&blk->d));
    const float mn = pt10_half_to_float(ld_u16(&blk->dmin));
    uint8_t sc_buf[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) sc_buf[i] = __ldg(&blk->scales[i]);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint8_t sc, m;
      q4k_scale_min(sc_buf, g * 2 + 0, sc, m);
      const float d1 = PT10_FMUL(d, (float)sc);
      const float m1 = PT10_FMUL(mn, (float)m);
      q4k_scale_min(sc_buf, g * 2 + 1, sc, m);
      const float d2 = PT10_FMUL(d, (float)sc);
      const float m2 = PT10_FMUL(mn, (float)m);
      const uint8_t q = __ldg(&blk->qs[g * 32 + l]);
      dst[g * 64 + l] = to_dequant_out<OutT>(PT10_FSUB(PT10_FMUL(d1, (float)(int)(q & 0x0Fu)), m1));
      dst[g * 64 + 32 + l] =
          to_dequant_out<OutT>(PT10_FSUB(PT10_FMUL(d2, (float)(int)(q >> 4)), m2));
    }
  } else if constexpr (DT == DType::Q5_K) {
    const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(w) + b;
    OutT* dst = out + b * 256;
    const float d = pt10_half_to_float(ld_u16(&blk->d));
    const float mn = pt10_half_to_float(ld_u16(&blk->dmin));
    const uint8_t qhv = __ldg(&blk->qh[l]);
    uint8_t sc_buf[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) sc_buf[i] = __ldg(&blk->scales[i]);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint8_t sc, m;
      q4k_scale_min(sc_buf, g * 2 + 0, sc, m);
      const float d1 = PT10_FMUL(d, (float)sc);
      const float m1 = PT10_FMUL(mn, (float)m);
      q4k_scale_min(sc_buf, g * 2 + 1, sc, m);
      const float d2 = PT10_FMUL(d, (float)sc);
      const float m2 = PT10_FMUL(mn, (float)m);
      const uint8_t q = __ldg(&blk->qs[g * 32 + l]);
      const uint32_t u1 = 1u << (g * 2);
      const uint32_t u2 = 2u << (g * 2);
      const int v1 = (int)(q & 0x0Fu) + ((qhv & u1) ? 16 : 0);
      const int v2 = (int)(q >> 4) + ((qhv & u2) ? 16 : 0);
      dst[g * 64 + l] = to_dequant_out<OutT>(PT10_FSUB(PT10_FMUL(d1, (float)v1), m1));
      dst[g * 64 + 32 + l] = to_dequant_out<OutT>(PT10_FSUB(PT10_FMUL(d2, (float)v2), m2));
    }
  } else if constexpr (DT == DType::Q6_K) {
    const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(w) + b;
    OutT* dst = out + b * 256;
    const float d = pt10_half_to_float(ld_u16(&blk->d));
    const int is = l >> 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* ql = blk->ql + h * 64;
      const uint8_t* qh = blk->qh + h * 32;
      const int8_t* sc = blk->scales + h * 8;
      const uint8_t ql0 = __ldg(&ql[l]);
      const uint8_t ql32 = __ldg(&ql[l + 32]);
      const uint8_t qhv = __ldg(&qh[l]);
      const int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
      const int q2 = (int)((ql32 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
      const int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
      const int q4 = (int)((ql32 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
      OutT* o = dst + h * 128;
      o[l + 0] = to_dequant_out<OutT>(PT10_FMUL(PT10_FMUL(d, (float)__ldg(&sc[is + 0])), (float)q1));
      o[l + 32] = to_dequant_out<OutT>(PT10_FMUL(PT10_FMUL(d, (float)__ldg(&sc[is + 2])), (float)q2));
      o[l + 64] = to_dequant_out<OutT>(PT10_FMUL(PT10_FMUL(d, (float)__ldg(&sc[is + 4])), (float)q3));
      o[l + 96] = to_dequant_out<OutT>(PT10_FMUL(PT10_FMUL(d, (float)__ldg(&sc[is + 6])), (float)q4));
    }
  }
}

// M40-v2: Q4_K / Q5_K -> __half 专用 vec4 反量化（1 warp/block，ZERO loop，uint32 读 + uint2 写）。
__device__ __forceinline__ uint2 pack_f4_to_u2(float v0, float v1, float v2, float v3) {
  const __half2 h01 = __floats2half2_rn(v0, v1);
  const __half2 h23 = __floats2half2_rn(v2, v3);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h01);
  u.y = *reinterpret_cast<const uint32_t*>(&h23);
  return u;
}

__device__ __forceinline__ void q4k_load_scale_min_pair_ldg(const uint8_t* __restrict__ s,
                                                              int g, float d, float mn, float& d1,
                                                              float& m1, float& d2, float& m2) {
  const int j0 = g * 2;
  uint32_t sc0, m0, sc1, m1i;
  if (g < 2) {
    sc0 = __ldg(&s[j0]) & 63u;
    m0 = __ldg(&s[j0 + 4]) & 63u;
    sc1 = __ldg(&s[j0 + 1]) & 63u;
    m1i = __ldg(&s[j0 + 5]) & 63u;
  } else {
    const uint32_t hi0 = __ldg(&s[j0 + 4]);
    const uint32_t lo0 = __ldg(&s[j0 - 4]);
    const uint32_t mid0 = __ldg(&s[j0]);
    sc0 = (hi0 & 0x0Fu) | ((lo0 >> 6) << 4);
    m0 = (hi0 >> 4) | ((mid0 >> 6) << 4);
    const uint32_t hi1 = __ldg(&s[j0 + 5]);
    const uint32_t lo1 = __ldg(&s[j0 - 3]);
    const uint32_t mid1 = __ldg(&s[j0 + 1]);
    sc1 = (hi1 & 0x0Fu) | ((lo1 >> 6) << 4);
    m1i = (hi1 >> 4) | ((mid1 >> 6) << 4);
  }
  d1 = PT10_FMUL(d, (float)sc0);
  m1 = PT10_FMUL(mn, (float)m0);
  d2 = PT10_FMUL(d, (float)sc1);
  m2 = PT10_FMUL(mn, (float)m1i);
}

__global__ void dequant_q4k_f16_vec4_kernel(const BlockQ4_K* __restrict__ w, long long nblocks,
                                            __half* __restrict__ out) {
  const long long b = (long long)blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (b >= nblocks) return;
  const int l = threadIdx.x & 31;
  const int g = l >> 3;        // 0..3
  const int idx = (l & 7) * 4; // 0,4,...,28
  const BlockQ4_K* blk = w + b;
  const float d = pt10_half_to_float(ld_u16(&blk->d));
  const float mn = pt10_half_to_float(ld_u16(&blk->dmin));
  float d1, m1, d2, m2;
  q4k_load_scale_min_pair_ldg(blk->scales, g, d, mn, d1, m1, d2, m2);

  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + g * 32 + idx));
  const uint32_t b0 = (q4 >> 0) & 0xFFu;
  const uint32_t b1 = (q4 >> 8) & 0xFFu;
  const uint32_t b2 = (q4 >> 16) & 0xFFu;
  const uint32_t b3 = (q4 >> 24) & 0xFFu;

  __half* dst = out + b * 256 + g * 64 + idx;
  *reinterpret_cast<uint2*>(dst) = pack_f4_to_u2(
      PT10_FSUB(PT10_FMUL(d1, (float)(int)(b0 & 0x0Fu)), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)(int)(b1 & 0x0Fu)), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)(int)(b2 & 0x0Fu)), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)(int)(b3 & 0x0Fu)), m1));
  *reinterpret_cast<uint2*>(dst + 32) = pack_f4_to_u2(
      PT10_FSUB(PT10_FMUL(d2, (float)(int)(b0 >> 4)), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)(int)(b1 >> 4)), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)(int)(b2 >> 4)), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)(int)(b3 >> 4)), m2));
}

__global__ void dequant_q5k_f16_vec4_kernel(const BlockQ5_K* __restrict__ w, long long nblocks,
                                            __half* __restrict__ out) {
  const long long b = (long long)blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (b >= nblocks) return;
  const int l = threadIdx.x & 31;
  const int g = l >> 3;        // 0..3
  const int idx = (l & 7) * 4; // 0,4,...,28
  const BlockQ5_K* blk = w + b;
  const float d = pt10_half_to_float(ld_u16(&blk->d));
  const float mn = pt10_half_to_float(ld_u16(&blk->dmin));
  float d1, m1, d2, m2;
  q4k_load_scale_min_pair_ldg(blk->scales, g, d, mn, d1, m1, d2, m2);

  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + g * 32 + idx));
  const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(blk->qh + idx));
  const uint32_t u1 = 1u << (g * 2);
  const uint32_t u2 = 2u << (g * 2);

  const uint32_t b0 = (q4 >> 0) & 0xFFu, h0 = (qh4 >> 0) & 0xFFu;
  const uint32_t b1 = (q4 >> 8) & 0xFFu, h1 = (qh4 >> 8) & 0xFFu;
  const uint32_t b2 = (q4 >> 16) & 0xFFu, h2 = (qh4 >> 16) & 0xFFu;
  const uint32_t b3 = (q4 >> 24) & 0xFFu, h3 = (qh4 >> 24) & 0xFFu;

  __half* dst = out + b * 256 + g * 64 + idx;
  *reinterpret_cast<uint2*>(dst) = pack_f4_to_u2(
      PT10_FSUB(PT10_FMUL(d1, (float)((int)(b0 & 0x0Fu) + ((h0 & u1) ? 16 : 0))), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)((int)(b1 & 0x0Fu) + ((h1 & u1) ? 16 : 0))), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)((int)(b2 & 0x0Fu) + ((h2 & u1) ? 16 : 0))), m1),
      PT10_FSUB(PT10_FMUL(d1, (float)((int)(b3 & 0x0Fu) + ((h3 & u1) ? 16 : 0))), m1));
  *reinterpret_cast<uint2*>(dst + 32) = pack_f4_to_u2(
      PT10_FSUB(PT10_FMUL(d2, (float)((int)(b0 >> 4) + ((h0 & u2) ? 16 : 0))), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)((int)(b1 >> 4) + ((h1 & u2) ? 16 : 0))), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)((int)(b2 >> 4) + ((h2 & u2) ? 16 : 0))), m2),
      PT10_FSUB(PT10_FMUL(d2, (float)((int)(b3 >> 4) + ((h3 & u2) ? 16 : 0))), m2));
}

__global__ void dequant_q6k_f16_vec2_kernel(const BlockQ6_K* __restrict__ w, long long nblocks,
                                            __half* __restrict__ out) {
  const long long b = (long long)blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (b >= nblocks) return;
  const int l = threadIdx.x & 31;
  const int h = l >> 4;        // 0..1
  const int idx = (l & 15) * 2; // 0,2,...,30
  const int is = idx >> 4;     // 0 or 1 (same for idx and idx+1)
  const BlockQ6_K* blk = w + b;
  const float d = pt10_half_to_float(ld_u16(&blk->d));
  const uint8_t* ql = blk->ql + h * 64;
  const uint8_t* qh = blk->qh + h * 32;
  const int8_t* sc = blk->scales + h * 8;
  const float d0 = PT10_FMUL(d, (float)__ldg(&sc[is + 0]));
  const float d2 = PT10_FMUL(d, (float)__ldg(&sc[is + 2]));
  const float d4 = PT10_FMUL(d, (float)__ldg(&sc[is + 4]));
  const float d6 = PT10_FMUL(d, (float)__ldg(&sc[is + 6]));

  const uint16_t ql0_p = ld_u16(ql + idx);
  const uint16_t ql32_p = ld_u16(ql + idx + 32);
  const uint16_t qh_p = ld_u16(qh + idx);

  const uint32_t ql0_a = ql0_p & 0xFFu, ql0_b = ql0_p >> 8;
  const uint32_t ql32_a = ql32_p & 0xFFu, ql32_b = ql32_p >> 8;
  const uint32_t qh_a = qh_p & 0xFFu, qh_b = qh_p >> 8;

  const int q1a = (int)((ql0_a & 0x0Fu) | (((qh_a >> 0) & 3u) << 4)) - 32;
  const int q1b = (int)((ql0_b & 0x0Fu) | (((qh_b >> 0) & 3u) << 4)) - 32;
  const int q2a = (int)((ql32_a & 0x0Fu) | (((qh_a >> 2) & 3u) << 4)) - 32;
  const int q2b = (int)((ql32_b & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32;
  const int q3a = (int)((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32;
  const int q3b = (int)((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32;
  const int q4a = (int)((ql32_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32;
  const int q4b = (int)((ql32_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32;

  __half2* o = reinterpret_cast<__half2*>(out + b * 256 + h * 128 + idx);
  o[0] = __floats2half2_rn(PT10_FMUL(d0, (float)q1a), PT10_FMUL(d0, (float)q1b));
  o[16] = __floats2half2_rn(PT10_FMUL(d2, (float)q2a), PT10_FMUL(d2, (float)q2b));
  o[32] = __floats2half2_rn(PT10_FMUL(d4, (float)q3a), PT10_FMUL(d4, (float)q3b));
  o[48] = __floats2half2_rn(PT10_FMUL(d6, (float)q4a), PT10_FMUL(d6, (float)q4b));
}

bool supported_dtype(DType dt) {
  return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K ||
         dt == DType::Q6_K || dt == DType::IQ4_NL;
}

template <typename OutT>
void launch_dequant_row(const void* w, DType dtype, std::int64_t n, OutT* out, void* stream,
                        const char* tag) {
  if (!supported_dtype(dtype)) {
    throw Error(Error::Code::Unsupported,
                std::string(tag) + ": unsupported dtype id " + std::to_string((int)dtype));
  }
  const long long be = gemv_block_elements(dtype);
  if (n <= 0 || n % be != 0) {
    throw Error(Error::Code::InvalidArgument,
                std::string(tag) + ": n must be a positive multiple of block elements");
  }
  const long long nblocks = n / be;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((nblocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
  switch (dtype) {
    case DType::Q8_0: {
      if constexpr (sizeof(OutT) == 2) {
        if ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u) {
          const long long q8_grid = (nblocks + kWarpsPerBlock * 8 - 1) / (kWarpsPerBlock * 8);
          dequant_q8_0_vec8_f16_kernel<<<(int)q8_grid, kThreads, 0, s>>>(
              reinterpret_cast<const BlockQ8_0*>(w), nblocks, reinterpret_cast<__half*>(out));
          break;
        }
      }
      const long long q8_grid = (nblocks + kWarpsPerBlock * 4 - 1) / (kWarpsPerBlock * 4);
      dequant_q8_0_vec4_kernel<OutT><<<(int)q8_grid, kThreads, 0, s>>>(
          reinterpret_cast<const BlockQ8_0*>(w), nblocks, out);
      break;
    }
    case DType::Q4_0:
      dequant_warp_kernel<DType::Q4_0, OutT><<<grid, kThreads, 0, s>>>(w, nblocks, out);
      break;
    case DType::Q4_K:
      if constexpr (sizeof(OutT) == 2) {
        if ((reinterpret_cast<std::uintptr_t>(w) & 3u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) {
          dequant_q4k_f16_vec4_kernel<<<grid, kThreads, 0, s>>>(
              reinterpret_cast<const BlockQ4_K*>(w), nblocks, reinterpret_cast<__half*>(out));
          break;
        }
      }
      dequant_warp_kernel<DType::Q4_K, OutT><<<grid, kThreads, 0, s>>>(w, nblocks, out);
      break;
    case DType::Q5_K:
      if constexpr (sizeof(OutT) == 2) {
        if ((reinterpret_cast<std::uintptr_t>(w) & 3u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) {
          dequant_q5k_f16_vec4_kernel<<<grid, kThreads, 0, s>>>(
              reinterpret_cast<const BlockQ5_K*>(w), nblocks, reinterpret_cast<__half*>(out));
          break;
        }
      }
      dequant_warp_kernel<DType::Q5_K, OutT><<<grid, kThreads, 0, s>>>(w, nblocks, out);
      break;
    case DType::Q6_K:
      if constexpr (sizeof(OutT) == 2) {
        if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u) {
          dequant_q6k_f16_vec2_kernel<<<grid, kThreads, 0, s>>>(
              reinterpret_cast<const BlockQ6_K*>(w), nblocks, reinterpret_cast<__half*>(out));
          break;
        }
      }
      dequant_warp_kernel<DType::Q6_K, OutT><<<grid, kThreads, 0, s>>>(w, nblocks, out);
      break;
    case DType::IQ4_NL:
      dequant_warp_kernel<DType::IQ4_NL, OutT><<<grid, kThreads, 0, s>>>(w, nblocks, out);
      break;
    default:
      break;
  }
  ck(cudaGetLastError(), tag);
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
  launch_dequant_row<float>(w, dtype, n, out, stream, "dequant_row");
}

void dequant_row_f16(const void* w, DType dtype, std::int64_t n, void* out_f16, void* stream) {
  launch_dequant_row<__half>(w, dtype, n, static_cast<__half*>(out_f16), stream, "dequant_row_f16");
}

}  // namespace pt10::kernels
