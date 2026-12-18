// SPDX-License-Identifier: Apache-2.0
// MoE 批处理内核（M8-1 / 看板 T-36，owner: worker-moe-kernels）。
//
// 定位：N=2056 长上下文实测（M7-4/T-34）MoE 占 182.2 s（80.8%），单 token 路径每 token 每层
// 调 8×3 小 gemv_quant + 逐 token host 路由同步（route_syncs=82,240）。本文件提供 additive 的
// 多 token 批处理内核，供单卡 fast（T-37）与 TP（T-38）路径做 token 按专家分组批处理：
//   - gpu_gemv_f32_multi / gpu_gemv_quant_multi：权重块一次解码后复用于连续 T 个 token，
//     每个 (t,r) 的算术与归约顺序与单 token gemv_f32 / gemv_quant **逐条同构**（同一 warp
//     行映射、同一 per-lane 累加器顺序与 warp shuffle 归约树），因此结果逐位相同（测试实测）。
//   - gpu_moe_route_multi：每 token 一个 block，block 内路由算法与 gpu_ops.cu 的 moe_route_kernel
//     逐行同构（同打分/group/top-k/tie-break/renorm 语义；未写出槽位保持调用方原值，不写 -1）。
//   - gpu_gather_rows_f32 / gpu_scatter_add_rows_f32 / gpu_add_scaled_rows_f32：按行索引搬运、
//     加权累加（scatter_add 要求同一调用内 idx 唯一；gather/scatter 在 host 侧对 device idx 做
//     同步镜像校验，越界/重复抛 Error{InvalidArgument}，校验语义见 gpu_ops.hpp）。
//
// 性能结构（gemv multi）：
//   - 每个 block 512 线程 = 16 warp，每 warp 负责一行权重；同一 block 内 16 个 warp 共享同一
//     token tile，先把 [T, chunk] 激活块协作载入 shared（float4 对齐 + 32-float 块内旋转 swizzle，
//     消除 warp 内 8-way bank conflict），再各自从 shared 读激活；权重块只读一次复用于 T 个
//     token。相比「每 token 调一次 gemv」：权重读字节降为 1/T 且只发射 1 个 kernel。
//   - block 线性序 = rb * tok_tiles + tb（row-block 外层、token-tile 内层）：同一 row-block 的
//     16 行权重（KB 级）在一整轮 token tile 扫描中留在 L1/L2，不必每个 token tile 都回 DRAM。
//   - 逐位一致性不受 tiling 影响：shared 只存放原始 fp32 激活（不做量化/重排数值），每
//     (t, r) 的 fmaf 序列与 warp shuffle 归约树与单 token 核完全相同。
//
// 数值口径：默认不开 fast math；逐元素乘加在 gemv 路径与 dot_gemv.cu 同式（fmaf），
// scatter/add_scaled 用显式 __fmul_rn/__fadd_rn（与 gpu_ops.cu 的 add_scaled_dev 同序）。
//
// provenance：全部自写，SPDX Apache-2.0；块解码公式取自同目录 block_decode.hpp（项目自有，
// 与 CPU 参考/CUDA 解码同源），未引入第三方代码行。

#include "gpu_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "block_decode.hpp"
#include "kernels.hpp"
#include "pt10/types.hpp"

namespace pt10::kernels {
namespace {

using pt10::Error;

constexpr int kWarpsPerBlock = 8;  // 路由/行搬运等小核与既有代码同口径
constexpr int kThreads = kWarpsPerBlock * 32;
// 批量 GEMV 的 block 形状：16 warp（512 线程），每 warp 一行权重，block 内共享激活 tile。
constexpr int kMultiWarps = 16;
constexpr int kMultiThreads = kMultiWarps * 32;
// 量化批量 GEMV：token tile T=4，激活 chunk 1024 列（16 KiB shared）。
constexpr int kQuantTile = 8;
constexpr int kQuantChunk = 1024;
// fp32 批量 GEMV：token tile T=8，激活 chunk 512 列（16 KiB shared，cols%4!=0 走标量）。
constexpr int kF32Tile = 8;
constexpr int kF32Chunk = 512;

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

// 2 字节对齐地址上的 4 字节载入（与 dot_gemv.cu 同实现：块步长 34/18/210 不保证 4B 对齐）。
__device__ __forceinline__ uint32_t ld_u32_even(const void* p) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
  const uint32_t lo = (uint32_t)ld_u16(b);
  const uint32_t hi = (uint32_t)ld_u16(b + 2);
  return lo | (hi << 16);
}

__device__ __forceinline__ float half_at(const void* p) { return pt10_half_to_float(ld_u16(p)); }

// shared 激活的 32-float 块内 XOR swizzle（保持 float4 连续/对齐）：奇数 32-float 块把
// float4 组下标异或 5（即块内 float 下标异或 20，bit2|bit4），偶数块不换。对各 dtype 的
// lane 映射都使每个 8-lane wavefront 的 8 个 float4 落在 8 个不同 bank 组（LDS.128 最优
// 4 cycle/warp）：Q8_0 q&7={sub*2}、Q4_0/IQ4_NL q&7={sub}、K-quant q&7={sub 0..7}。
// 逻辑位置 c（chunk 内列号）→ 物理下标；对 c 为 4 的倍数时 swz_phys(c) == swz_q(c)*4。
__device__ __forceinline__ long long swz_phys(long long c) {
  const long long blk = c >> 5;
  const long long within = c & 31;
  return (blk << 5) + (within ^ ((blk & 1) ? 20 : 0));
}

// 同一映射的 float4 单元版本：c 必须 4-对齐；返回 float4 下标（编译器可判定 16B 对齐，
// 保证 128-bit shared load）。blk 每 +8（一个 chunk 的下一块迭代）parity 不变 → 偏移 +64。
__device__ __forceinline__ long long swz_q(long long c) {
  const long long q = c >> 2;
  const long long blk = q >> 3;  // 32-float 块号
  return (blk << 3) + ((q & 7) ^ ((blk & 1) ? 5 : 0));
}

// 把一块解码出的 8 个权重值（wv0..wv7）一次读入寄存器，再分别乘到 T 个 token 的两段
// float4 激活上（x 为 shared 激活 float4 基址、xstride = chunk float4 行距；o0_/o1_ 为该
// lane 当前权重块对应的 shared float4 偏移，已含 swizzle；每迭代 +64 float4 由调用方维护）。
#define QT_ACCUM_TILE(w0_, w1_, w2_, w3_, w4_, w5_, w6_, w7_, o0_, o1_) \
  do {                                                                  \
    const float4* p0 = x + (o0_);                                       \
    const float4* p1 = x + (o1_);                                       \
    _Pragma("unroll") for (int t = 0; t < T; ++t) {                     \
      if (Full || t < nt) {                                             \
        const float4 xa = p0[(long long)t * xstride];                   \
        const float4 xb = p1[(long long)t * xstride];                   \
        a[t][0] = fmaf(w0_, xa.x, a[t][0]);                             \
        a[t][1] = fmaf(w1_, xa.y, a[t][1]);                             \
        a[t][2] = fmaf(w2_, xa.z, a[t][2]);                             \
        a[t][3] = fmaf(w3_, xa.w, a[t][3]);                             \
        a[t][4] = fmaf(w4_, xb.x, a[t][4]);                             \
        a[t][5] = fmaf(w5_, xb.y, a[t][5]);                             \
        a[t][6] = fmaf(w6_, xb.z, a[t][6]);                             \
        a[t][7] = fmaf(w7_, xb.w, a[t][7]);                             \
      }                                                                 \
    }                                                                   \
  } while (0)

__device__ __forceinline__ float tile_finalize(const float (&a)[8]) {
  return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// ---------------------------------------------------------------------------
// fp32 批量 GEMV：block = 16 warp（16 行），shared 激活 chunk 512 列，token tile T=8。
// 每 (t,r) 的 fmaf 序列与 gemv_f32 相同（chunk 512 是 128 step 的整数倍，列遍历顺序不变）。
// ---------------------------------------------------------------------------
template <int T, bool Full>
__global__ __launch_bounds__(kMultiThreads) void gemv_f32_multi_kernel(
    const float* __restrict__ w, const float* __restrict__ x, long long rows, long long cols,
    long long m, float* __restrict__ y, long long tile_base, long long tok_tiles) {
  __shared__ __align__(16) float xs[T * kF32Chunk];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long row_blocks = (rows + kMultiWarps - 1) / kMultiWarps;
  const long long rb = (long long)blockIdx.x % row_blocks;
  const long long tb = tile_base + (long long)blockIdx.x / row_blocks;
  const long long row = rb * kMultiWarps + warp;
  const long long t0 = tb * T;
  if (!Full && t0 >= m) return;
  const int nt = Full ? T : (int)((m - t0) < T ? (m - t0) : T);
  const bool active = row < rows;
  const float* wr = active ? (w + row * cols) : nullptr;
  const long long qlane = swz_q((long long)lane * 4);
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;
  for (long long c0 = 0; c0 < cols; c0 += kF32Chunk) {
    const long long chunk = (cols - c0) < kF32Chunk ? (cols - c0) : kF32Chunk;
    if ((chunk & 3) == 0) {
      const long long cq = chunk >> 2;
      if (chunk == kF32Chunk) {
        constexpr long long kCq = kF32Chunk >> 2;  // 128
        for (long long i = tid; i < (long long)nt * kCq; i += kMultiThreads) {
          const int t = (int)(i >> 7);
          const long long q = i & (kCq - 1);
          const float4 v =
              *reinterpret_cast<const float4*>(x + (t0 + t) * cols + c0 + (q << 2));
          float* d = xs + t * kF32Chunk + (swz_q(q << 2) << 2);
          d[0] = v.x;
          d[1] = v.y;
          d[2] = v.z;
          d[3] = v.w;
        }
      } else {
        for (long long i = tid; i < (long long)nt * cq; i += kMultiThreads) {
          const int t = (int)(i / cq);
          const long long q = i - (long long)t * cq;
          const float4 v =
              *reinterpret_cast<const float4*>(x + (t0 + t) * cols + c0 + (q << 2));
          float* d = xs + t * kF32Chunk + (swz_q(q << 2) << 2);
          d[0] = v.x;
          d[1] = v.y;
          d[2] = v.z;
          d[3] = v.w;
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        const float* src = x + (t0 + t) * cols + c0;
        float* dst = xs + t * kF32Chunk;
        for (long long c = tid; c < chunk; c += kMultiThreads) dst[swz_phys(c)] = src[c];
      }
    }
    __syncthreads();
    if (active) {
      if ((cols & 3) == 0) {
        const float4* xs4 = reinterpret_cast<const float4*>(xs);
        for (long long i = lane * 4, o = qlane; i < chunk; i += 128, o += 32) {
          const float4 wv = *reinterpret_cast<const float4*>(wr + c0 + i);
          const float4* p0 = xs4 + o;
#pragma unroll
          for (int t = 0; t < T; ++t) {
            if (Full || t < nt) {
              const float4 xv = p0[(long long)t * (kF32Chunk / 4)];
              acc[t] = fmaf(wv.x, xv.x, acc[t]);
              acc[t] = fmaf(wv.y, xv.y, acc[t]);
              acc[t] = fmaf(wv.z, xv.z, acc[t]);
              acc[t] = fmaf(wv.w, xv.w, acc[t]);
            }
          }
        }
      } else {
        for (long long i = lane; i < chunk; i += 32) {
          const float wv = wr[c0 + i];
          const long long sz = swz_phys(i);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            if (Full || t < nt) acc[t] = fmaf(wv, xs[t * kF32Chunk + sz], acc[t]);
          }
        }
      }
    }
    __syncthreads();
  }
  if (active) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (Full || t < nt) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) y[(t0 + t) * rows + row] = v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 量化批量 GEMV：按 dtype 特化，block = 16 warp（16 行），token tile T=4，shared chunk 1024。
// 每个 chunk 内：协作载入 [nt, chunk] 激活到 shared（swizzle）→ 每 warp 从 shared 读激活、
// 从 global 读自己那一行的权重块（每块只解码一次，复用 T 个 token）→ 累加到 a[T][8]。
// chunk 遍历按块索引递增，故每个 lane 的累加顺序与 quant_row_dot<DT> 完全相同（逐位一致）。
// ---------------------------------------------------------------------------
template <DType DT, int T>
struct QuantTile;

template <int T>
struct QuantTile<DType::Q8_0, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const long long b0_start = c0 / 32;
    const long long b1 = c1 / 32;
    const long long o0_init = swz_q((long long)grp * 32 + sub * 8);
    const long long o1_init = swz_q((long long)grp * 32 + sub * 8 + 4);
    long long o0 = o0_init, o1 = o1_init;
    for (long long b0 = b0_start; b0 < b1; b0 += 8) {
      const long long b = b0 + grp;
      if (b >= b1) continue;
      const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ8_0);
      const float d = half_at(blk);
      const uint32_t w0 = ld_u32_even(blk + 2 + sub * 8);
      const uint32_t w1 = ld_u32_even(blk + 2 + sub * 8 + 4);
      const float wv0 = d * (float)(int8_t)(w0 & 0xFFu);
      const float wv1 = d * (float)(int8_t)((w0 >> 8) & 0xFFu);
      const float wv2 = d * (float)(int8_t)((w0 >> 16) & 0xFFu);
      const float wv3 = d * (float)(int8_t)((w0 >> 24) & 0xFFu);
      const float wv4 = d * (float)(int8_t)(w1 & 0xFFu);
      const float wv5 = d * (float)(int8_t)((w1 >> 8) & 0xFFu);
      const float wv6 = d * (float)(int8_t)((w1 >> 16) & 0xFFu);
      const float wv7 = d * (float)(int8_t)((w1 >> 24) & 0xFFu);
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

template <int T>
struct QuantTile<DType::Q4_0, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const long long b0_start = c0 / 32;
    const long long b1 = c1 / 32;
    const long long o0_init = swz_q((long long)grp * 32 + sub * 4);
    const long long o1_init = swz_q((long long)grp * 32 + sub * 4 + 16);
    long long o0 = o0_init, o1 = o1_init;
    for (long long b0 = b0_start; b0 < b1; b0 += 8) {
      const long long b = b0 + grp;
      if (b >= b1) continue;
      const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ4_0);
      const float d = half_at(blk);
      const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
      const float wv0 = d * (float)((int)(w & 0x0Fu) - 8);
      const float wv1 = d * (float)((int)((w >> 8) & 0x0Fu) - 8);
      const float wv2 = d * (float)((int)((w >> 16) & 0x0Fu) - 8);
      const float wv3 = d * (float)((int)((w >> 24) & 0x0Fu) - 8);
      const float wv4 = d * (float)((int)((w >> 4) & 0x0Fu) - 8);
      const float wv5 = d * (float)((int)((w >> 12) & 0x0Fu) - 8);
      const float wv6 = d * (float)((int)((w >> 20) & 0x0Fu) - 8);
      const float wv7 = d * (float)((int)((w >> 28) & 0x0Fu) - 8);
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

template <int T>
struct QuantTile<DType::IQ4_NL, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const long long b0_start = c0 / 32;
    const long long b1 = c1 / 32;
    const long long o0_init = swz_q((long long)grp * 32 + sub * 4);
    const long long o1_init = swz_q((long long)grp * 32 + sub * 4 + 16);
    long long o0 = o0_init, o1 = o1_init;
    for (long long b0 = b0_start; b0 < b1; b0 += 8) {
      const long long b = b0 + grp;
      if (b >= b1) continue;
      const uint8_t* blk = base + (std::size_t)b * sizeof(BlockIQ4_NL);
      const float d = half_at(blk);
      const uint32_t w = ld_u32_even(blk + 2 + sub * 4);
      const float wv0 = d * (float)iq4nl_value((int)(w & 0x0Fu));
      const float wv1 = d * (float)iq4nl_value((int)((w >> 8) & 0x0Fu));
      const float wv2 = d * (float)iq4nl_value((int)((w >> 16) & 0x0Fu));
      const float wv3 = d * (float)iq4nl_value((int)((w >> 24) & 0x0Fu));
      const float wv4 = d * (float)iq4nl_value((int)((w >> 4) & 0x0Fu));
      const float wv5 = d * (float)iq4nl_value((int)((w >> 12) & 0x0Fu));
      const float wv6 = d * (float)iq4nl_value((int)((w >> 20) & 0x0Fu));
      const float wv7 = d * (float)iq4nl_value((int)((w >> 28) & 0x0Fu));
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

template <int T>
struct QuantTile<DType::Q4_K, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
    const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(wrow);
    const int j = lane >> 3;
    const int sub = lane & 7;
    const long long k0 = c0 / 256;
    const long long k1 = c1 / 256;
    const long long o0_init = swz_q((long long)j * 64 + sub * 4);
    const long long o1_init = swz_q((long long)j * 64 + sub * 4 + 32);
    long long o0 = o0_init, o1 = o1_init;
    for (long long k = k0; k < k1; ++k) {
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
      const float wv0 = d1 * (float)(int)(qw & 0x0Fu) - m1;
      const float wv1 = d1 * (float)(int)((qw >> 8) & 0x0Fu) - m1;
      const float wv2 = d1 * (float)(int)((qw >> 16) & 0x0Fu) - m1;
      const float wv3 = d1 * (float)(int)((qw >> 24) & 0x0Fu) - m1;
      const float wv4 = d2 * (float)(int)((qw >> 4) & 0x0Fu) - m2;
      const float wv5 = d2 * (float)(int)((qw >> 12) & 0x0Fu) - m2;
      const float wv6 = d2 * (float)(int)((qw >> 20) & 0x0Fu) - m2;
      const float wv7 = d2 * (float)(int)((qw >> 28) & 0x0Fu) - m2;
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

template <int T>
struct QuantTile<DType::Q5_K, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
    const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(wrow);
    const int j = lane >> 3;
    const int sub = lane & 7;
    const long long k0 = c0 / 256;
    const long long k1 = c1 / 256;
    const long long o0_init = swz_q((long long)j * 64 + sub * 4);
    const long long o1_init = swz_q((long long)j * 64 + sub * 4 + 32);
    long long o0 = o0_init, o1 = o1_init;
    for (long long k = k0; k < k1; ++k) {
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
      const float wv0 = d1 * (float)((int)(qw & 0x0Fu) + (((lo_bits) & 1u) ? 16 : 0)) - m1;
      const float wv1 = d1 * (float)((int)((qw >> 8) & 0x0Fu) + (((lo_bits >> 8) & 1u) ? 16 : 0)) - m1;
      const float wv2 = d1 * (float)((int)((qw >> 16) & 0x0Fu) + (((lo_bits >> 16) & 1u) ? 16 : 0)) - m1;
      const float wv3 = d1 * (float)((int)((qw >> 24) & 0x0Fu) + (((lo_bits >> 24) & 1u) ? 16 : 0)) - m1;
      const float wv4 = d2 * (float)((int)((qw >> 4) & 0x0Fu) + (((hi_bits) & 1u) ? 16 : 0)) - m2;
      const float wv5 = d2 * (float)((int)((qw >> 12) & 0x0Fu) + (((hi_bits >> 8) & 1u) ? 16 : 0)) - m2;
      const float wv6 = d2 * (float)((int)((qw >> 20) & 0x0Fu) + (((hi_bits >> 16) & 1u) ? 16 : 0)) - m2;
      const float wv7 = d2 * (float)((int)((qw >> 28) & 0x0Fu) + (((hi_bits >> 24) & 1u) ? 16 : 0)) - m2;
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

template <int T>
struct QuantTile<DType::Q6_K, T> {
  template <bool Full>
  static __device__ __forceinline__ void dot_chunk(const void* __restrict__ wrow, long long c0,
                                                   long long c1,
                                                   const float4* __restrict__ x, int nt, int lane,
                                                   float (&a)[T][8]) {
    constexpr long long xstride = kQuantChunk / 4;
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
    const long long k0 = c0 / 256;
    const long long k1 = c1 / 256;
    const long long o0_init = swz_q((long long)h * 128 + p);
    const long long o1_init = swz_q((long long)h * 128 + p + 64);
    long long o0 = o0_init, o1 = o1_init;
    for (long long k = k0; k < k1; ++k) {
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
      const float wv0 = dl * (float)(((ql0 & 0x0F) | (((qh0 >> sh_lo) & 3) << 4)) - 32);
      const float wv1 = dl * (float)(((ql1 & 0x0F) | (((qh1 >> sh_lo) & 3) << 4)) - 32);
      const float wv2 = dl * (float)(((ql2 & 0x0F) | (((qh2 >> sh_lo) & 3) << 4)) - 32);
      const float wv3 = dl * (float)(((ql3 & 0x0F) | (((qh3 >> sh_lo) & 3) << 4)) - 32);
      const float wv4 = dh * (float)(((ql0 >> 4) | (((qh0 >> sh_hi) & 3) << 4)) - 32);
      const float wv5 = dh * (float)(((ql1 >> 4) | (((qh1 >> sh_hi) & 3) << 4)) - 32);
      const float wv6 = dh * (float)(((ql2 >> 4) | (((qh2 >> sh_hi) & 3) << 4)) - 32);
      const float wv7 = dh * (float)(((ql3 >> 4) | (((qh3 >> sh_hi) & 3) << 4)) - 32);
      QT_ACCUM_TILE(wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7, o0, o1);
      o0 += 64;
      o1 += 64;
    }
  }
};

#undef QT_ACCUM_TILE

template <DType DT, int T, bool Full>
__global__ __launch_bounds__(kMultiThreads) void gemv_quant_multi_kernel(
    const void* __restrict__ w, const float* __restrict__ x, long long rows, long long cols,
    long long m, float* __restrict__ y, long long tile_base, long long tok_tiles) {
  __shared__ __align__(16) float xs[T * kQuantChunk];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long row_blocks = (rows + kMultiWarps - 1) / kMultiWarps;
  const long long rb = (long long)blockIdx.x % row_blocks;
  const long long tb = tile_base + (long long)blockIdx.x / row_blocks;
  const long long row = rb * kMultiWarps + warp;
  const long long t0 = tb * T;
  if (!Full && t0 >= m) return;
  const int nt = Full ? T : (int)((m - t0) < T ? (m - t0) : T);
  const bool active = row < rows;
  const std::size_t block_bytes = gguf_block_bytes(DT);
  const long long block_elems = gguf_block_elements(DT);
  const std::size_t row_bytes = (std::size_t)(cols / block_elems) * block_bytes;
  const void* wrow =
      active ? (reinterpret_cast<const uint8_t*>(w) + (std::size_t)row * row_bytes) : nullptr;
  float a[T][8];
#pragma unroll
  for (int t = 0; t < T; ++t) {
#pragma unroll
    for (int k = 0; k < 8; ++k) a[t][k] = 0.f;
  }
  const float4* xs4 = reinterpret_cast<const float4*>(xs);
  for (long long c0 = 0; c0 < cols; c0 += kQuantChunk) {
    const long long chunk = (cols - c0) < kQuantChunk ? (cols - c0) : kQuantChunk;
    const long long cq = chunk >> 2;  // chunk 是块元素数倍数（>=32），必为 4 的倍数
    if (chunk == kQuantChunk) {
      constexpr int kShift = (kQuantChunk == 1024) ? 8 : 7;
      constexpr long long kCq = kQuantChunk >> 2;
      for (long long i = tid; i < (long long)nt * kCq; i += kMultiThreads) {
        const int t = (int)(i >> kShift);
        const long long q = i & (kCq - 1);
        const float4 v = *reinterpret_cast<const float4*>(x + (t0 + t) * cols + c0 + (q << 2));
        float* d = xs + t * kQuantChunk + (swz_q(q << 2) << 2);
        d[0] = v.x;
        d[1] = v.y;
        d[2] = v.z;
        d[3] = v.w;
      }
    } else {
      for (long long i = tid; i < (long long)nt * cq; i += kMultiThreads) {
        const int t = (int)(i / cq);
        const long long q = i - (long long)t * cq;
        const float4 v = *reinterpret_cast<const float4*>(x + (t0 + t) * cols + c0 + (q << 2));
        float* d = xs + t * kQuantChunk + (swz_q(q << 2) << 2);
        d[0] = v.x;
        d[1] = v.y;
        d[2] = v.z;
        d[3] = v.w;
      }
    }
    __syncthreads();
    if (active) {
      QuantTile<DT, T>::template dot_chunk<Full>(wrow, c0, c0 + chunk, xs4, nt, lane, a);
    }
    __syncthreads();
  }
  if (active) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (Full || t < nt) {
        const float v = warp_reduce_sum(tile_finalize(a[t]));
        if (lane == 0) y[(t0 + t) * rows + row] = v;
      }
    }
  }
}

// full-tile 内核（无 per-token 分支、无 64-bit 除法）+ 可选尾部 1 个 token tile（Full=false）。
template <DType DT>
void launch_quant_multi_dt(const void* w, long long rows, long long cols, const float* x,
                           long long m, float* y, cudaStream_t s) {
  constexpr int T = kQuantTile;
  const long long row_blocks = (rows + kMultiWarps - 1) / kMultiWarps;
  const long long full_tiles = m / T;
  const long long rem = m - full_tiles * T;
  if (full_tiles > 0) {
    const unsigned long long grid = (unsigned long long)row_blocks * (unsigned long long)full_tiles;
    gemv_quant_multi_kernel<DT, T, true><<<(unsigned)grid, kMultiThreads, 0, s>>>(
        w, x, rows, cols, m, y, 0, full_tiles);
  }
  if (rem > 0) {
    gemv_quant_multi_kernel<DT, T, false><<<(unsigned)row_blocks, kMultiThreads, 0, s>>>(
        w, x, rows, cols, m, y, full_tiles, 1);
  }
}

bool supported_dtype(DType dt) {
  return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K ||
         dt == DType::Q6_K || dt == DType::IQ4_NL;
}

// ---------------------------------------------------------------------------
// MoE 路由批量：每 token 一个 block（blockIdx.x = token）。block 内算法与 gpu_ops.cu 的
// moe_route_kernel 逐行同构，保证每 token 输出（含 tie-break / renorm）与单 token 版一致。
// ---------------------------------------------------------------------------
__global__ void moe_route_multi_kernel(const float* __restrict__ logits_all, long long n_experts,
                                       long long top_k, long long n_group, long long topk_group,
                                       int sigmoid_score, int renorm,
                                       int* __restrict__ sel_expert_all,
                                       float* __restrict__ sel_weight_all) {
  const long long tok = (long long)blockIdx.x;
  const float* __restrict__ score_in = logits_all + tok * n_experts;
  int* __restrict__ sel_expert = sel_expert_all + tok * top_k;
  float* __restrict__ sel_weight = sel_weight_all + tok * top_k;

  extern __shared__ unsigned char sh_raw[];
  float* s = (float*)sh_raw;
  unsigned char* p_order = sh_raw + ((n_experts * (long long)sizeof(float) + 3) & ~3LL);
  int* order = (int*)p_order;
  unsigned char* p_elig = p_order + ((n_experts * (long long)sizeof(int) + 3) & ~3LL);
  char* eligible = (char*)p_elig;
  unsigned char* p_grp = p_elig + ((n_experts * (long long)sizeof(char) + 3) & ~3LL);
  float* group_score = (float*)p_grp;

  const long long tid = threadIdx.x;

  // 1) 打分（同 moe_route_kernel：sigmoid 或 softmax 稳定归一）
  for (long long e = tid; e < n_experts; e += blockDim.x) {
    s[e] = sigmoid_score ? (1.0f / (1.0f + expf(-score_in[e]))) : score_in[e];
  }
  __syncthreads();
  if (sigmoid_score == 0) {
    __shared__ float red_max[kThreads];
    float local_max = -INFINITY;
    for (long long e = tid; e < n_experts; e += blockDim.x) local_max = fmaxf(local_max, s[e]);
    red_max[tid] = local_max;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
      if (tid < st) red_max[tid] = fmaxf(red_max[tid], red_max[tid + st]);
      __syncthreads();
    }
    const float max_logit = red_max[0];
    float sum = 0.0f;
    for (long long e = tid; e < n_experts; e += blockDim.x) {
      s[e] = expf(s[e] - max_logit);
      sum += s[e];
    }
    __shared__ float red[kThreads];
    red[tid] = sum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
      if (tid < st) red[tid] += red[tid + st];
      __syncthreads();
    }
    if (red[0] > 0.0f) {
      for (long long e = tid; e < n_experts; e += blockDim.x) s[e] /= red[0];
    }
  }
  __syncthreads();

  // 2) group 约束（同 moe_route_kernel：组内 top-2 之和，稳定排序取前 topk_group 组）
  for (long long e = tid; e < n_experts; e += blockDim.x) eligible[e] = 1;
  __syncthreads();
  if (n_group > 0 && topk_group > 0 && n_group <= n_experts && n_experts % n_group == 0 &&
      topk_group <= n_group) {
    const long long group_size = n_experts / n_group;
    for (long long g = tid; g < n_group; g += blockDim.x) {
      float best = -INFINITY, second = -INFINITY;
      for (long long i = 0; i < group_size; ++i) {
        const float v = s[g * group_size + i];
        if (v > best) {
          second = best;
          best = v;
        } else if (v > second) {
          second = v;
        }
      }
      group_score[g] = (group_size >= 2) ? (best + second) : best;
    }
    __syncthreads();
    if (tid == 0) {
      int ord[256];
      for (long long g = 0; g < n_group; ++g) ord[g] = (int)g;
      for (long long a = 1; a < n_group; ++a) {
        for (long long b = a; b > 0; --b) {
          const int ia = ord[b], ib = ord[b - 1];
          const bool swap = group_score[ia] > group_score[ib] ||
                            (group_score[ia] == group_score[ib] && ia < ib);
          if (!swap) break;
          ord[b] = ib;
          ord[b - 1] = ia;
        }
      }
      for (long long g = 0; g < n_group; ++g) group_score[g] = -INFINITY;
      for (long long i = 0; i < topk_group && i < n_group; ++i) group_score[ord[i]] = 0.0f;
    }
    __syncthreads();
    for (long long g = tid; g < n_group; g += blockDim.x) {
      if (group_score[g] < 0.0f) {
        for (long long i = 0; i < group_size; ++i) eligible[g * group_size + i] = 0;
      }
    }
  }
  __syncthreads();

  // 3) 稳定排序：分数降序、同分 expert 升序（同 moe_route_kernel 选择排序）
  for (long long e = tid; e < n_experts; e += blockDim.x) order[e] = (int)e;
  __syncthreads();
  if (tid == 0) {
    for (long long a = 0; a < n_experts; ++a) {
      long long best_i = a;
      for (long long b = a + 1; b < n_experts; ++b) {
        const int ea = order[best_i], eb = order[b];
        if (s[eb] > s[ea] || (s[eb] == s[ea] && eb < ea)) best_i = b;
      }
      const int tmp = order[a];
      order[a] = order[best_i];
      order[best_i] = tmp;
    }
  }
  __syncthreads();

  // 4) top-k（eligible 过滤）+ renormalize；未写槽位不修改（与 gpu_moe_route 一致）
  if (tid == 0) {
    long long count = 0;
    for (long long i = 0; i < n_experts && count < top_k; ++i) {
      const int e = order[i];
      if (!eligible[e]) continue;
      sel_expert[count] = e;
      sel_weight[count] = s[e];
      ++count;
    }
    if (renorm && count > 0) {
      float sum = 0.0f;
      for (long long i = 0; i < count; ++i) sum += sel_weight[i];
      if (sum > 0.0f) {
        for (long long i = 0; i < count; ++i) sel_weight[i] /= sum;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 行搬运 / 加权累加
// ---------------------------------------------------------------------------
__global__ void gather_rows_f32_kernel(const float* __restrict__ X, long long cols,
                                       const int* __restrict__ idx, float* __restrict__ Y) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long src = (long long)idx[j];
  Y[j * cols + c] = X[src * cols + c];
}

__global__ void scatter_add_rows_f32_kernel(float* __restrict__ Y, long long cols,
                                            const float* __restrict__ X,
                                            const int* __restrict__ idx,
                                            const float* __restrict__ scale) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long dst = (long long)idx[j];
  const float s = scale[j];
  const long long off = dst * cols + c;
  Y[off] = __fadd_rn(Y[off], __fmul_rn(s, X[j * cols + c]));
}

__global__ void add_scaled_rows_f32_kernel(float* __restrict__ Y, long long cols,
                                           const float* __restrict__ X,
                                           const float* __restrict__ scale) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const float s = scale[j];
  const long long off = j * cols + c;
  Y[off] = __fadd_rn(Y[off], __fmul_rn(s, X[off]));
}

// gather/scatter 的 idx 校验：把 device idx 镜像到 host（stream 同步）后检查范围；
// scatter 额外检查同一调用内 idx 互不重复。校验失败抛 Error{InvalidArgument}，
// 失败时不发射 kernel。语义见 gpu_ops.hpp 声明注释。
void validate_idx_host(const int32_t* idx, long long m, long long n_rows, bool check_unique,
                       cudaStream_t s, const char* what) {
  std::vector<int32_t> host((std::size_t)m);
  ck(cudaMemcpyAsync(host.data(), idx, (std::size_t)m * sizeof(int32_t), cudaMemcpyDeviceToHost, s),
     what);
  ck(cudaStreamSynchronize(s), what);
  for (long long j = 0; j < m; ++j) {
    const int32_t v = host[(std::size_t)j];
    if (v < 0 || v >= n_rows) {
      throw Error(Error::Code::InvalidArgument,
                  std::string(what) + ": idx out of range [0, n_rows)",
                  "j=" + std::to_string(j) + " idx=" + std::to_string((long long)v) +
                      " n_rows=" + std::to_string(n_rows));
    }
  }
  if (check_unique) {
    std::vector<int32_t> sorted = host;
    std::sort(sorted.begin(), sorted.end());
    for (long long j = 1; j < m; ++j) {
      if (sorted[(std::size_t)j] == sorted[(std::size_t)j - 1]) {
        throw Error(Error::Code::InvalidArgument,
                    std::string(what) + ": duplicate idx in one call",
                    "idx=" + std::to_string((long long)sorted[(std::size_t)j]));
      }
    }
  }
}

}  // namespace

// ===========================================================================
// 公共 API（声明见 gpu_ops.hpp）
// ===========================================================================

void gpu_gemv_f32_multi(const float* W, std::int64_t rows, std::int64_t cols, const float* X,
                        std::int64_t m, float* Y, void* stream) {
  if (rows <= 0 || cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_gemv_f32_multi: rows/cols must be > 0 and m >= 0");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  constexpr int T = kF32Tile;
  const long long row_blocks = ((long long)rows + kMultiWarps - 1) / kMultiWarps;
  const long long full_tiles = (long long)m / T;
  const long long rem = (long long)m - full_tiles * T;
  if (full_tiles > 0) {
    const unsigned long long grid = (unsigned long long)row_blocks * (unsigned long long)full_tiles;
    gemv_f32_multi_kernel<T, true><<<(unsigned)grid, kMultiThreads, 0, s>>>(
        W, X, (long long)rows, (long long)cols, (long long)m, Y, 0, full_tiles);
  }
  if (rem > 0) {
    gemv_f32_multi_kernel<T, false><<<(unsigned)row_blocks, kMultiThreads, 0, s>>>(
        W, X, (long long)rows, (long long)cols, (long long)m, Y, full_tiles, 1);
  }
  ck(cudaGetLastError(), "gpu_gemv_f32_multi launch");
}

void gpu_gemv_quant_multi(const void* W, DType dtype, std::int64_t rows, std::int64_t cols,
                          const float* X, std::int64_t m, float* Y, void* stream) {
  if (rows <= 0 || cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_gemv_quant_multi: rows/cols must be > 0 and m >= 0");
  }
  if (!supported_dtype(dtype)) {
    throw Error(Error::Code::Unsupported,
                "gpu_gemv_quant_multi: unsupported dtype id " + std::to_string((int)dtype));
  }
  const long long be = gguf_block_elements(dtype);
  if (cols % be != 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_gemv_quant_multi: cols must be a multiple of block elements");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DType::Q8_0:
      launch_quant_multi_dt<DType::Q8_0>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    case DType::Q4_0:
      launch_quant_multi_dt<DType::Q4_0>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    case DType::Q4_K:
      launch_quant_multi_dt<DType::Q4_K>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    case DType::Q5_K:
      launch_quant_multi_dt<DType::Q5_K>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    case DType::Q6_K:
      launch_quant_multi_dt<DType::Q6_K>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    case DType::IQ4_NL:
      launch_quant_multi_dt<DType::IQ4_NL>(W, (long long)rows, (long long)cols, X, (long long)m, Y, s);
      break;
    default:
      break;
  }
  ck(cudaGetLastError(), "gpu_gemv_quant_multi launch");
}

void gpu_moe_route_multi(const float* logits, std::int64_t m, std::int64_t n_experts,
                         std::int64_t top_k, bool sigmoid_score, std::int64_t n_group,
                         std::int64_t topk_group, bool renorm, std::int32_t* sel_expert,
                         float* sel_weight, void* stream) {
  if (m < 0 || n_experts <= 0 || top_k <= 0 || n_experts > 4096 || n_group > 256) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_moe_route_multi: invalid geometry (m>=0, n_experts<=4096, n_group<=256)");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const auto align4 = [](std::size_t x) { return (x + 3) & ~std::size_t(3); };
  const std::size_t sh_bytes =
      align4((std::size_t)n_experts * 4) + align4((std::size_t)n_experts * 4) +
      align4((std::size_t)n_experts) + align4((std::size_t)(n_group > 0 ? n_group : 1) * 4);
  moe_route_multi_kernel<<<(unsigned)m, kThreads, sh_bytes, s>>>(
      logits, (long long)n_experts, (long long)top_k, (long long)n_group, (long long)topk_group,
      sigmoid_score ? 1 : 0, renorm ? 1 : 0, sel_expert, sel_weight);
  ck(cudaGetLastError(), "gpu_moe_route_multi launch");
}

void gpu_gather_rows_f32(const float* X, std::int64_t n_rows, std::int64_t cols,
                         const int32_t* idx, std::int64_t m, float* Y, void* stream) {
  if (n_rows <= 0 || cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_gather_rows_f32: n_rows/cols must be > 0 and m >= 0");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  validate_idx_host(idx, (long long)m, (long long)n_rows, false, s, "gpu_gather_rows_f32");
  const unsigned grid_y = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
  dim3 grid((unsigned)m, grid_y);
  gather_rows_f32_kernel<<<grid, kThreads, 0, s>>>(X, (long long)cols,
                                                   reinterpret_cast<const int*>(idx), Y);
  ck(cudaGetLastError(), "gpu_gather_rows_f32 launch");
}

void gpu_scatter_add_rows_f32(float* Y, std::int64_t n_rows, std::int64_t cols, const float* X,
                              const int32_t* idx, const float* scale, std::int64_t m,
                              void* stream) {
  if (n_rows <= 0 || cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_scatter_add_rows_f32: n_rows/cols must be > 0 and m >= 0");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  validate_idx_host(idx, (long long)m, (long long)n_rows, true, s, "gpu_scatter_add_rows_f32");
  const unsigned grid_y = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
  dim3 grid((unsigned)m, grid_y);
  scatter_add_rows_f32_kernel<<<grid, kThreads, 0, s>>>(Y, (long long)cols, X,
                                                        reinterpret_cast<const int*>(idx), scale);
  ck(cudaGetLastError(), "gpu_scatter_add_rows_f32 launch");
}

void gpu_add_scaled_rows_f32(float* Y, std::int64_t m, std::int64_t cols, const float* X,
                             const float* scale, void* stream) {
  if (cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_add_scaled_rows_f32: cols must be > 0 and m >= 0");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const unsigned grid_y = (unsigned)(((unsigned long long)cols + kThreads - 1) / kThreads);
  dim3 grid((unsigned)m, grid_y);
  add_scaled_rows_f32_kernel<<<grid, kThreads, 0, s>>>(Y, (long long)cols, X, scale);
  ck(cudaGetLastError(), "gpu_add_scaled_rows_f32 launch");
}

}  // namespace pt10::kernels
