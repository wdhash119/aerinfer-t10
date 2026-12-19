// SPDX-License-Identifier: Apache-2.0
// 自写（照配方重写）：MMQ 路线 —— 激活量化为 Q8_1 块（llama.cpp 布局：fp16 d、fp16 s、32×int8，36B），
// 权重按 GGUF 块直读。M3-2（T-2，worker-kernel）起 6 种 dtype 全部走 dp4a 整数点积 + 寄存器权重字：
//   - Q8_0/Q4_0/IQ4_NL：8 lane 块组（每 lane 8 值：两个 4 字节激活字 × 两个 int8 权重字）；
//   - Q4_K/Q5_K：每 4 字节 qs 字展开 8 个 4/5-bit 值成 int8 字，q*x 用 dp4a，min 项用
//     dp4a(0x01010101, x) 求 4 元素整数和（等价 float 反量化后点积：Σ(d*q-m)*x*d_x）；
//   - Q6_K：q ∈ [-32,31] 直接 int8 打包，无 min 项，d*sc 在寄存器里一次解出。
// 配方来源：shale engine/src/poly/mmq.cu（MIT）与 ggml-cuda mmq-vec-dot.cuh 的 dp4a 路径
// （经 ninfer-t10 src/ops/linear/gguf/ggml_bridge_vec.cuh Apache-2.0 同款公式转述）；本文件为
// 照配方重写，未复制其模板机器。IQ4_NL 码表由 block_decode.hpp 寄存器合成（无 local 数组查表）。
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

__device__ __forceinline__ uint16_t ld_u16(const void* p) {
  return __ldg(reinterpret_cast<const unsigned short*>(p));
}

__device__ __forceinline__ float half_at(const void* p) { return pt10_half_to_float(ld_u16(p)); }

// 通用地址（global/shared 均可）读 half：fused 路径的 Q8_1 块在共享内存，不能用 __ldg（只对
// global 地址合法；对共享地址会走 global 路径读到 0x0）。fp16→fp32 逐位同 half_at。
__device__ __forceinline__ float half_at_generic(const void* p) {
  return pt10_half_to_float(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ld_u32_aligned(const void* p) {
  return __ldg(reinterpret_cast<const uint32_t*>(p));
}

__device__ __forceinline__ uint32_t ld_u32_even(const void* p) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
  const uint32_t lo = (uint32_t)ld_u16(b);
  const uint32_t hi = (uint32_t)ld_u16(b + 2);
  return lo | (hi << 16);
}

__device__ __forceinline__ int pack_i8(int a, int b, int c, int d) {
  return (int)(((uint32_t)(uint8_t)(int8_t)a) | ((uint32_t)(uint8_t)(int8_t)b << 8) |
               ((uint32_t)(uint8_t)(int8_t)c << 16) | ((uint32_t)(uint8_t)(int8_t)d << 24));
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
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;  // 8 blocks per warp iteration
  const int sub = lane & 3;   // 8 elements per lane per block
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ8_0);
    const float wd = half_at(blk);
    const uint32_t w0 = ld_u32_even(blk + 2 + sub * 8);
    const uint32_t w1 = ld_u32_even(blk + 2 + sub * 8 + 4);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nb + b;
      const float xd = half_at_generic(&xb->d);
      const int x0 = *reinterpret_cast<const int*>(xb->qs + sub * 8);
      const int x1 = *reinterpret_cast<const int*>(xb->qs + sub * 8 + 4);
      const int d0 = __dp4a((int)w0, x0, 0);
      const int d1 = __dp4a((int)w1, x1, 0);
      acc[t] += (float)(d0 + d1) * wd * xd;
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q4_0(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;
  const int sub = lane & 3;
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ4_0);
    const float wd = half_at(blk);
    const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
    const int wlo = pack_i8((int)(w & 0x0Fu) - 8, (int)((w >> 8) & 0x0Fu) - 8,
                            (int)((w >> 16) & 0x0Fu) - 8, (int)((w >> 24) & 0x0Fu) - 8);
    const int whi = pack_i8((int)((w >> 4) & 0x0Fu) - 8, (int)((w >> 12) & 0x0Fu) - 8,
                            (int)((w >> 20) & 0x0Fu) - 8, (int)((w >> 28) & 0x0Fu) - 8);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nb + b;
      const float xd = half_at_generic(&xb->d);
      const int xl = *reinterpret_cast<const int*>(xb->qs + sub * 4);
      const int xh = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
      const int d = __dp4a(wlo, xl, 0) + __dp4a(whi, xh, 0);
      acc[t] += (float)d * wd * xd;
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_iq4_nl(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                                long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;
  const int sub = lane & 3;
  for (long long b0 = 0; b0 < nb; b0 += 8) {
    const long long b = b0 + grp;
    if (b >= nb) continue;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockIQ4_NL);
    const float wd = half_at(blk);
    const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
    const int wlo = pack_i8(iq4nl_value((int)(w & 0x0Fu)), iq4nl_value((int)((w >> 8) & 0x0Fu)),
                            iq4nl_value((int)((w >> 16) & 0x0Fu)), iq4nl_value((int)((w >> 24) & 0x0Fu)));
    const int whi = pack_i8(iq4nl_value((int)((w >> 4) & 0x0Fu)), iq4nl_value((int)((w >> 12) & 0x0Fu)),
                            iq4nl_value((int)((w >> 20) & 0x0Fu)), iq4nl_value((int)((w >> 28) & 0x0Fu)));
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * nb + b;
      const float xd = half_at_generic(&xb->d);
      const int xl = *reinterpret_cast<const int*>(xb->qs + sub * 4);
      const int xh = *reinterpret_cast<const int*>(xb->qs + 16 + sub * 4);
      const int d = __dp4a(wlo, xl, 0) + __dp4a(whi, xh, 0);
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
  const int j = lane >> 3;    // 64-element group
  const int sub = lane & 7;   // 4-byte chunk inside group's 32 qs bytes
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
    const int wlo = pack_i8((int)(qw & 0x0Fu), (int)((qw >> 8) & 0x0Fu), (int)((qw >> 16) & 0x0Fu),
                            (int)((qw >> 24) & 0x0Fu));
    const int whi = pack_i8((int)((qw >> 4) & 0x0Fu), (int)((qw >> 12) & 0x0Fu), (int)((qw >> 20) & 0x0Fu),
                            (int)((qw >> 28) & 0x0Fu));
    const long long b_lo = k * 8 + 2 * j;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * xnb + b_lo;
      const float xdl = half_at_generic(&xb->d);
      const float xdh = half_at_generic(&xb[1].d);
      const int xl = *reinterpret_cast<const int*>(xb->qs + 4 * sub);
      const int xh = *reinterpret_cast<const int*>(xb[1].qs + 4 * sub);
      const int ql = __dp4a(wlo, xl, 0);
      const int sl = __dp4a(0x01010101, xl, 0);
      const int qh = __dp4a(whi, xh, 0);
      const int sh = __dp4a(0x01010101, xh, 0);
      acc[t] += xdl * (d1 * (float)ql - m1 * (float)sl);
      acc[t] += xdh * (d2 * (float)qh - m2 * (float)sh);
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q5_k(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 256;
  const long long xnb = cols / 32;
  const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(wrow);
  const int j = lane >> 3;
  const int sub = lane & 7;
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
    const int wlo = pack_i8((int)(qw & 0x0Fu) + (int)((lo_bits & 1u) << 4),
                            (int)((qw >> 8) & 0x0Fu) + (int)(((lo_bits >> 8) & 1u) << 4),
                            (int)((qw >> 16) & 0x0Fu) + (int)(((lo_bits >> 16) & 1u) << 4),
                            (int)((qw >> 24) & 0x0Fu) + (int)(((lo_bits >> 24) & 1u) << 4));
    const int whi = pack_i8((int)((qw >> 4) & 0x0Fu) + (int)((hi_bits & 1u) << 4),
                            (int)((qw >> 12) & 0x0Fu) + (int)(((hi_bits >> 8) & 1u) << 4),
                            (int)((qw >> 20) & 0x0Fu) + (int)(((hi_bits >> 16) & 1u) << 4),
                            (int)((qw >> 28) & 0x0Fu) + (int)(((hi_bits >> 24) & 1u) << 4));
    const long long b_lo = k * 8 + 2 * j;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb = xq + (long long)t * xnb + b_lo;
      const float xdl = half_at_generic(&xb->d);
      const float xdh = half_at_generic(&xb[1].d);
      const int xl = *reinterpret_cast<const int*>(xb->qs + 4 * sub);
      const int xh = *reinterpret_cast<const int*>(xb[1].qs + 4 * sub);
      const int ql = __dp4a(wlo, xl, 0);
      const int sl = __dp4a(0x01010101, xl, 0);
      const int qh = __dp4a(whi, xh, 0);
      const int sh = __dp4a(0x01010101, xh, 0);
      acc[t] += xdl * (d1 * (float)ql - m1 * (float)sl);
      acc[t] += xdh * (d2 * (float)qh - m2 * (float)sh);
    }
  }
}

template <int M>
__device__ __forceinline__ void mmvq_row_q6_k(const void* __restrict__ wrow, const BlockQ8_1* __restrict__ xq,
                                              long long cols, int lane, float (&acc)[M]) {
  const long long nb = cols / 256;
  const long long xnb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int h = lane >> 4;
  const int p = (lane & 15) * 4;
  const int isel = (p & 16) ? 1 : 0;
  const int sbase = h * 8 + isel;
  const int slo = (p < 32) ? sbase : sbase + 2;
  const int shi = (p < 32) ? sbase + 4 : sbase + 6;
  const int sh_lo = (p < 32) ? 0 : 2;
  const int sh_hi = (p < 32) ? 4 : 6;
  const int qh_off = 128 + h * 32 + (p & 31);
  const int xoff = p & 31;
  for (long long k = 0; k < nb; ++k) {
    const uint8_t* bk = base + (std::size_t)k * sizeof(BlockQ6_K);
    const uint32_t qw = ld_u32_even(bk + h * 64 + p);
    const uint32_t qhw = ld_u32_even(bk + qh_off);
    const int8_t* sc = reinterpret_cast<const int8_t*>(bk + 192);
    const float d = half_at(bk + 208);
    const float dl = d * (float)sc[slo];
    const float dh = d * (float)sc[shi];
    const int ql0 = (int)(qw & 0xFFu), ql1 = (int)((qw >> 8) & 0xFFu);
    const int ql2 = (int)((qw >> 16) & 0xFFu), ql3 = (int)((qw >> 24) & 0xFFu);
    const int qh0 = (int)(qhw & 0xFFu), qh1 = (int)((qhw >> 8) & 0xFFu);
    const int qh2 = (int)((qhw >> 16) & 0xFFu), qh3 = (int)((qhw >> 24) & 0xFFu);
    const int wlo = pack_i8(((ql0 & 0x0F) | (((qh0 >> sh_lo) & 3) << 4)) - 32,
                            ((ql1 & 0x0F) | (((qh1 >> sh_lo) & 3) << 4)) - 32,
                            ((ql2 & 0x0F) | (((qh2 >> sh_lo) & 3) << 4)) - 32,
                            ((ql3 & 0x0F) | (((qh3 >> sh_lo) & 3) << 4)) - 32);
    const int whi = pack_i8(((ql0 >> 4) | (((qh0 >> sh_hi) & 3) << 4)) - 32,
                            ((ql1 >> 4) | (((qh1 >> sh_hi) & 3) << 4)) - 32,
                            ((ql2 >> 4) | (((qh2 >> sh_hi) & 3) << 4)) - 32,
                            ((ql3 >> 4) | (((qh3 >> sh_hi) & 3) << 4)) - 32);
    const long long b_lo = k * 8 + h * 4 + (p >> 5);
    const long long b_hi = b_lo + 2;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const BlockQ8_1* xb0 = xq + (long long)t * xnb + b_lo;
      const BlockQ8_1* xb1 = xq + (long long)t * xnb + b_hi;
      const float xdl = half_at_generic(&xb0->d);
      const float xdh = half_at_generic(&xb1->d);
      const int xl = *reinterpret_cast<const int*>(xb0->qs + xoff);
      const int xh = *reinterpret_cast<const int*>(xb1->qs + xoff);
      acc[t] += dl * xdl * (float)__dp4a(wlo, xl, 0);
      acc[t] += dh * xdh * (float)__dp4a(whi, xh, 0);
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
    // 上面的启动器 launch_mmvq_m 只对六种集合实例化，而 mmvq() 在入口已经用
    // gguf_block_elements(dtype)==0 拒掉了其余全部 dtype（Error::Unsupported），所以走到这里的
    // DT 只可能是 Q6_K。新增 dtype 时必须同时补上面五条分支，不能依赖这个 else 兜住。
    mmvq_row_q6_k<M>(wrow, xq, w_cols, lane, acc);
  }
#pragma unroll
  for (int t = 0; t < M; ++t) {
    const float total = warp_reduce_sum(acc[t]);
    if (lane == 0) y[(long long)t * w_rows + row] = total;
  }
}

// ---------------------------------------------------------------------------
// M13-TrackB（T-25）：fused m=1 decode DP4A 入口。一个 block（256 线程 = 8 warp，每 warp 一行）
// 先在共享内存里把 x（fp32）量化成 Q8_1 块图（4 线程协作一个 32 值块：8 标量/线程 +
// shfl_xor(1,2) 取 amax/sum；算术与 quantize_q8_1_kernel 逐位同口径），随后各 warp 复用
// 共享 Q8_1 走既有 mmvq_row_*（与 mmvq(m=1, 同一 xq) 逐位一致），不产生额外量化 launch。
// 权重 dtype 与行/列契约同 mmvq（cols 为 32 及以上块的整数倍）。
// ---------------------------------------------------------------------------
template <DType DT>
__global__ __launch_bounds__(kThreads) void mmvq_fused_m1_kernel(
    const void* __restrict__ w, long long w_rows, long long w_cols, const float* __restrict__ x,
    float* __restrict__ y) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  BlockQ8_1* xq = reinterpret_cast<BlockQ8_1*>(smem_raw);
  const long long nb = w_cols / 32;
  const int tid = threadIdx.x;
  for (long long b0 = 0; b0 < nb; b0 += 64) {
    const long long b = b0 + (tid >> 2);
    const int sub = tid & 3;
    if (b < nb) {
      const float* xb = x + b * 32 + sub * 8;
      float v[8];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = xb[j];
        const float av = fabsf(v[j]);
        amax = av > amax ? av : amax;
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      const float d = amax / 127.0f;
      const float id = amax == 0.0f ? 0.0f : 1.0f / d;
      int q[8];
      int sum = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int qi = (int)roundf(v[j] * id);
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        q[j] = qi;
        sum += qi;
      }
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
      BlockQ8_1* blk = xq + b;
      uint32_t p0 = (uint32_t)(uint8_t)(int8_t)q[0] | ((uint32_t)(uint8_t)(int8_t)q[1] << 8) |
                    ((uint32_t)(uint8_t)(int8_t)q[2] << 16) | ((uint32_t)(uint8_t)(int8_t)q[3] << 24);
      uint32_t p1 = (uint32_t)(uint8_t)(int8_t)q[4] | ((uint32_t)(uint8_t)(int8_t)q[5] << 8) |
                    ((uint32_t)(uint8_t)(int8_t)q[6] << 16) | ((uint32_t)(uint8_t)(int8_t)q[7] << 24);
      uint32_t* dst = reinterpret_cast<uint32_t*>(blk->qs + sub * 8);
      dst[0] = p0;
      dst[1] = p1;
      if (sub == 0) {
        blk->d = __half_as_ushort(__float2half(d));
        blk->s = __half_as_ushort(__float2half((float)sum * d));
      }
    }
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  if (row >= w_rows) return;
  const long long be = gguf_block_elements(DT);
  const std::size_t bb = gguf_block_bytes(DT);
  const std::size_t row_bytes = (std::size_t)(w_cols / be) * bb;
  const void* wrow = reinterpret_cast<const uint8_t*>(w) + (std::size_t)row * row_bytes;
  float acc[1] = {0.0f};
  if (DT == DType::Q8_0) {
    mmvq_row_q8_0<1>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q4_0) {
    mmvq_row_q4_0<1>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q4_K) {
    mmvq_row_q4_k<1>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::Q5_K) {
    mmvq_row_q5_k<1>(wrow, xq, w_cols, lane, acc);
  } else if (DT == DType::IQ4_NL) {
    mmvq_row_iq4_nl<1>(wrow, xq, w_cols, lane, acc);
  } else {
    mmvq_row_q6_k<1>(wrow, xq, w_cols, lane, acc);
  }
  const float total = warp_reduce_sum(acc[0]);
  if (lane == 0) y[row] = total;
}

template <DType DT>
void launch_mmvq_fused_m1(const void* w, long long w_rows, long long w_cols, const float* x, float* y,
                          cudaStream_t s) {
  const int grid = (int)((w_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const std::size_t smem = (std::size_t)(w_cols / 32) * (std::size_t)kQ81BlocksPerByte;
  if (smem > 48u * 1024u) {
    throw Error(Error::Code::InvalidArgument,
                "mmvq_fused: cols too large for shared-memory Q8_1 cache", std::to_string(w_cols));
  }
  mmvq_fused_m1_kernel<DT><<<grid, kThreads, smem, s>>>(w, w_rows, w_cols, x, y);
  ck(cudaGetLastError(), "mmvq_fused launch");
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

// M13-TrackB（T-25）：decode m=1 轻量 Q8_1 量化入口（逐位同 mmq_quantize_q8_1 的每块算术，
// 但不做 128 块尾部清零，也不需要 pad 字节；mmvq/mma 只读 nb=cols/32 块）。由 PT10_MMVQ=1
// 在共享激活处调用一次，再喂给 mmvq(m=1)。
std::size_t mmvq_xq_bytes(std::int64_t cols) {
  if (cols <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument, "mmvq_xq_bytes: cols must be >0 and multiple of 32");
  }
  return (std::size_t)(cols / 32) * (std::size_t)kQ81BlocksPerByte;
}

void mmvq_quantize_x(const float* x, void* xq, std::int64_t cols, void* stream) {
  if (cols <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument, "mmvq_quantize_x: cols must be >0 and multiple of 32");
  }
  const long long nblocks = cols / 32;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((nblocks + 127) / 128);
  quantize_q8_1_kernel<<<grid, 128, 0, s>>>(x, reinterpret_cast<BlockQ8_1*>(xq), nblocks);
  ck(cudaGetLastError(), "mmvq_quantize_x launch");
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

void mmvq_fused(const void* w, DType dtype, std::int64_t w_rows, std::int64_t w_cols, const float* x,
                float* y, void* stream) {
  if (w_rows <= 0 || w_cols <= 0 || x == nullptr || y == nullptr || w == nullptr) {
    throw Error(Error::Code::InvalidArgument, "mmvq_fused: invalid rows/cols/pointer");
  }
  const long long be = gguf_block_elements(dtype);
  if (be == 0) {
    throw Error(Error::Code::Unsupported, "mmvq_fused: unsupported dtype id " + std::to_string((int)dtype));
  }
  if (w_cols % 32 != 0 || w_cols % be != 0) {
    throw Error(Error::Code::InvalidArgument,
                "mmvq_fused: cols must be a multiple of 32 and block elements");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DType::Q8_0: launch_mmvq_fused_m1<DType::Q8_0>(w, w_rows, w_cols, x, y, s); break;
    case DType::Q4_0: launch_mmvq_fused_m1<DType::Q4_0>(w, w_rows, w_cols, x, y, s); break;
    case DType::Q4_K: launch_mmvq_fused_m1<DType::Q4_K>(w, w_rows, w_cols, x, y, s); break;
    case DType::Q5_K: launch_mmvq_fused_m1<DType::Q5_K>(w, w_rows, w_cols, x, y, s); break;
    case DType::Q6_K: launch_mmvq_fused_m1<DType::Q6_K>(w, w_rows, w_cols, x, y, s); break;
    case DType::IQ4_NL: launch_mmvq_fused_m1<DType::IQ4_NL>(w, w_rows, w_cols, x, y, s); break;
    default: break;
  }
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
