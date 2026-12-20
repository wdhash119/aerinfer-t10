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
// 性能结构（gemv multi，M9-2/T-49 重写；详细标定见 PORTING.md §10）：
//   - 量化 block = 12 warp（384 线程，T=6、Rw=2、覆盖 24 行；每线程 ≤168 寄存器）；
//     f32 block = 16 warp（512 线程，T=4、Rw=2、覆盖 32 行；每线程 ≤128 寄存器）。
//     每个 warp 负责 Rw=2 行权重，同一 block 的 warp 共享同一 token tile：先把 [T, chunk]
//     原始 fp32 激活协作载入 shared（float4 对齐 + 32-float 块内 XOR swizzle，消除 8-way
//     bank conflict），再从 shared 读激活。每个 x 在同一 warp 内复用于 Rw=2 行 → 每 FMA 的
//     激活读取字节从 4B 降到 2B；权重块解码后复用于 T 个 token。
//   - L2 分组序（核内实现）：外层按 token-tile 分组（组内 X 子集 ≤ 2.5 MiB，实测本卡 L2 =
//     4 MiB），组内 row-block 外层、tile 内层：同一 row-block 的 24/32 行权重连续被组内
//     各 tile 复用，同时整个 X 子集跨全部 row-block 留在 L2。
//   - 逐位一致性不受 tiling 影响：shared 只存放原始 fp32 激活（不做量化/重排数值）；每
//     (t, r) 的 fmaf 序列、per-lane 8 累加器与 warp shuffle 归约树与单 token 核完全相同；
//     权重解码表达式与 dot_gemv.cu 同式（等价整数位重排在测试中逐位验证）。
//
// 数值口径：默认不开 fast math；逐元素乘加在 gemv 路径与 dot_gemv.cu 同式（fmaf），
// scatter/add_scaled 用显式 __fmul_rn/__fadd_rn（与 gpu_ops.cu 的 add_scaled_dev 同序）。
//
// provenance：全部自写，SPDX Apache-2.0；块解码公式取自同目录 block_decode.hpp（项目自有，
// 与 CPU 参考/CUDA 解码同源），未引入第三方代码行。

#include "gpu_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
// M9-2（T-49）批量 GEMV（M8-1 的吞吐重构；实测本卡 L1/shared 吞吐上限 64B/cycle/SM，
// M8-1 的 dot 已 100% 顶到该上限，详见 PORTING.md §10）：
//   - 每 warp Rw=2 行：把每 FMA 的激活读取字节从 4B 降到 2B；权重解码后复用于 T 个 token。
//   - 每 warp 权重块 2 行并行载入（Raw 预取下轮次，解码当前轮次），隐藏访存延迟；K-quant
//     块头 16B 一次 uint4 通读，scale/min 与 nibble/bit 重排用字节并行整数运算（逐位等价）。
//   - 量化：block=12 warp（384 线程，≤168 寄存器），T=6、Rw=2、覆盖 24 行，chunk 1024
//     （24 KiB shared）。f32：block=16 warp（512 线程，≤128 寄存器），T=4、Rw=2、覆盖 32 行，
//     chunk 512（8 KiB shared）。
constexpr int kQuantWarps = 12;
constexpr int kQuantThreads = kQuantWarps * 32;
constexpr int kQuantRowsPerWarp = 2;
constexpr int kQuantRowsPerBlock = kQuantWarps * kQuantRowsPerWarp;
constexpr int kQuantTile = 6;
constexpr int kQuantChunk = 1024;
// fp32 批量 GEMV：block=16 warp（512 线程），每 warp Rw=2 行、覆盖 32 行；
// token tile T=4，chunk 512 列（8 KiB shared）。
constexpr int kF32Warps = 16;
constexpr int kF32Threads = kF32Warps * 32;
constexpr int kF32RowsPerWarp = 2;
constexpr int kF32RowsPerBlock = kF32Warps * kF32RowsPerWarp;
constexpr int kF32Tile = 4;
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

// shared 激活的 32-float 块内 XOR swizzle（保持 float4 连续/对齐）：奇数 32-float 块把
// float4 组下标异或 5（即块内 float 下标异或 20，bit2|bit4），偶数块不换。对各 dtype 的
// lane 映射都使每个 8-lane wavefront 的 8 个 float4 落在 8 个不同 bank 组（LDS.128 最优）。
// 逻辑位置 c（chunk 内列号）→ 物理下标；对 c 为 4 的倍数时 swz_phys_i(c) == swz_q_i(c)*4。
__device__ __forceinline__ int swz_phys_i(int c) {
  const int blk = c >> 5;
  const int within = c & 31;
  return (blk << 5) + (within ^ ((blk & 1) ? 20 : 0));
}

// 同一映射的 float4 单元版本：c 必须 4-对齐（chunk 内 float 列号），返回 float4 下标
// （编译器可判定 16B 对齐，保证 128-bit shared load）。blk 每 +8（一个 chunk 的下一块迭代）
// parity 不变 → 偏移 +64 float4。
__device__ __forceinline__ int swz_q_i(int c) {
  const int q = c >> 2;
  const int blk = q >> 3;  // 32-float 块号
  return (blk << 3) + ((q & 7) ^ ((blk & 1) ? 5 : 0));
}

// K-quant 块头 12 字节 scales 的 3 个 u32（s0/s1/s2 = 偏移 0/4/8）：对 lane 的 j=lane>>3
// 一次取出 idx=2j 与 2j+1 两组 (scale, min)。等价 block_decode.hpp q4k_scale_min 的分支公式
// （同字节/位拼接），用 __byte_perm 按 j 选 16-bit 半字 + 无分支 SEL，避免 warp 内分歧与
// 逐字节动态移位：
//   j<2 (idx<4): sc0=s0[k0]&63, mm0=s1[k0]&63, sc1=s0[k1]&63, mm1=s1[k1]&63
//   j>=2:        sc = (s2&15)|((s0>>6)<<4), mm = (s2>>4)|((s1>>6)<<4)（k0/k1 对应 idx-4）
__device__ __forceinline__ void scale_min_pairs(uint32_t s0, uint32_t s1, uint32_t s2, int j,
                                                uint8_t& sc0, uint8_t& mm0, uint8_t& sc1,
                                                uint8_t& mm1) {
  const uint32_t t = (uint32_t)(j & 1) * 0x2222u;
  const uint32_t sel_a = 0x5140u | t;  // [s0k0, s1k0, s0k1, s1k1]（k0=2*(j&1)）
  const uint32_t sel_b = 0x1100u | t;  // [s2k0, s2k0, s2k1, s2k1]
  const uint32_t pack_lo = __byte_perm(s0, s1, sel_a);
  const uint32_t pack_s2 = __byte_perm(s2, s2, sel_b);
  const uint32_t lo_val = pack_lo & 0x3F3F3F3Fu;
  const uint32_t lowv = pack_s2 & 0x0F0F0F0Fu;            // [a&F, a&F, b&F, b&F]
  const uint32_t highv = (pack_s2 >> 4) & 0x0F0F0F0Fu;    // [a>>4, a>>4, b>>4, b>>4]
  const uint32_t nib = (lowv & 0x00FF00FFu) | (highv & 0xFF00FF00u);  // [a&F, a>>4, b&F, b>>4]
  const uint32_t hi_val = nib | ((pack_lo >> 2) & 0x30303030u);
  const uint32_t v = (j >= 2) ? hi_val : lo_val;
  sc0 = (uint8_t)(v & 0xFFu);
  mm0 = (uint8_t)((v >> 8) & 0xFFu);
  sc1 = (uint8_t)((v >> 16) & 0xFFu);
  mm1 = (uint8_t)((v >> 24) & 0xFFu);
}

__device__ __forceinline__ uint4 ld_u4_aligned(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ float tile_finalize(const float (&a)[8]) {
  return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// 每 warp Rw 行的 fp32 激活累加：每个 token 的 xa/xb 只读一次，供 Rw 行共用（不改变各
// 行自身的 fmaf 序列与 8 累加器树）。
template <int T, int Rw, bool Full>
__device__ __forceinline__ void batch_accum_rows(const float (&wv)[Rw][8],
                                                 const float4* __restrict__ xs4, int o0, int o1,
                                                 int nt, float (&a)[T][Rw][8]) {
  constexpr int xstride = kQuantChunk / 4;
  const float4* p0 = xs4 + o0;
  const float4* p1 = xs4 + o1;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (Full || t < nt) {
      const float4 xa = p0[t * xstride];
      const float4 xb = p1[t * xstride];
#pragma unroll
      for (int r = 0; r < Rw; ++r) {
        a[t][r][0] = fmaf(wv[r][0], xa.x, a[t][r][0]);
        a[t][r][1] = fmaf(wv[r][1], xa.y, a[t][r][1]);
        a[t][r][2] = fmaf(wv[r][2], xa.z, a[t][r][2]);
        a[t][r][3] = fmaf(wv[r][3], xa.w, a[t][r][3]);
        a[t][r][4] = fmaf(wv[r][4], xb.x, a[t][r][4]);
        a[t][r][5] = fmaf(wv[r][5], xb.y, a[t][r][5]);
        a[t][r][6] = fmaf(wv[r][6], xb.z, a[t][r][6]);
        a[t][r][7] = fmaf(wv[r][7], xb.w, a[t][r][7]);
      }
    }
  }
}

// L2 分组大小：组内 X 子集（G 个 token tile 的 fp32 激活）限制在 2.5 MiB 预算内
// （实测 T10 卡 L2 = 4 MiB，需给流式权重与并行 block 的权重工作集留空间）。
int choose_group_tiles(int T, long long cols, long long tiles) {
  if (tiles <= 1) return 1;
  const unsigned long long tile_bytes = (unsigned long long)T * (unsigned long long)cols * 4ull;
  const unsigned long long budget = 2560ull << 10;
  long long g = (long long)(budget / (tile_bytes ? tile_bytes : 1ull));
  if (g < 1) g = 1;
  if (g > tiles) g = tiles;
  return (int)g;
}

// ---------------------------------------------------------------------------
// fp32 批量 GEMV
// ---------------------------------------------------------------------------
template <int T, bool Full>
__global__ __launch_bounds__(kF32Threads) void gemv_f32_multi_kernel(
    const float* __restrict__ w, const float* __restrict__ x, long long rows, long long cols,
    long long m, float* __restrict__ y, long long tile_base, long long tok_tiles,
    int group_tiles) {
  constexpr int Rw = kF32RowsPerWarp;
  constexpr int xstride = kF32Chunk / 4;  // 128 float4
  __shared__ __align__(16) float xs[T * kF32Chunk];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long row_blocks = (rows + kF32RowsPerBlock - 1) / kF32RowsPerBlock;
  // L2 分组序：外层按 token-tile 分组（组内 X 子集 ≤ 2.5 MiB、跨组内全部 row-block 复用
  // 留在 L2），组内 rb 外层、tile 内层（同一 row-block 的权重连续被组内各 tile 复用）。
  const long long gt = (long long)group_tiles;
  const long long group_blocks = row_blocks * gt;
  const long long gidx = (long long)blockIdx.x / group_blocks;
  const long long grem = (long long)blockIdx.x - gidx * group_blocks;
  const long long start_tile = gidx * gt;
  const int size_g = (int)((tok_tiles - start_tile) < gt ? (tok_tiles - start_tile) : gt);
  const long long rb = grem / size_g;
  const long long tb = tile_base + start_tile + (grem - rb * size_g);
  const long long row0 = rb * kF32RowsPerBlock + warp * Rw;
  const long long t0l = tb * T;
  if (!Full && t0l >= m) return;
  const int t0 = (int)t0l;
  const int nt = Full ? T : (int)((m - t0l) < T ? (m - t0l) : T);
  const int qlane = swz_q_i(lane * 4);
  // 每 warp Rw 行；越界行复用 row 0 的指针（结果不写回），避免热循环分支。
  const float* wrr[Rw];
#pragma unroll
  for (int r = 0; r < Rw; ++r) {
    const long long rr = (row0 + r < rows) ? (row0 + r) : 0;
    wrr[r] = w + rr * cols;
  }
  float acc[T][Rw];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int r = 0; r < Rw; ++r) acc[t][r] = 0.0f;
  const bool warp_active = row0 < rows;
  for (long long c0 = 0; c0 < cols; c0 += kF32Chunk) {
    const int chunk = (int)((cols - c0) < kF32Chunk ? (cols - c0) : kF32Chunk);
    if ((chunk & 3) == 0) {
      const int nq = chunk >> 2;
      if (Full && chunk == kF32Chunk) {
        constexpr int kLoads = (T * (kF32Chunk / 4)) / kF32Threads;  // 2
#pragma unroll
        for (int k = 0; k < kLoads; ++k) {
          const int i = tid + k * kF32Threads;
          const int t = i >> 7;
          const int q = i & (xstride - 1);
          const float4 v =
              *reinterpret_cast<const float4*>(x + (long long)(t0 + t) * cols + c0 + (q << 2));
          *reinterpret_cast<float4*>(xs + t * kF32Chunk + (swz_q_i(q << 2) << 2)) = v;
        }
      } else {
        for (int i = tid; i < nt * nq; i += kF32Threads) {
          const int t = i / nq;
          const int q = i - t * nq;
          const float4 v =
              *reinterpret_cast<const float4*>(x + (long long)(t0 + t) * cols + c0 + (q << 2));
          *reinterpret_cast<float4*>(xs + t * kF32Chunk + (swz_q_i(q << 2) << 2)) = v;
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        const float* src = x + (long long)(t0 + t) * cols + c0;
        float* dst = xs + t * kF32Chunk;
        for (int c = tid; c < chunk; c += kF32Threads) dst[swz_phys_i(c)] = src[c];
      }
    }
    __syncthreads();
    if (warp_active) {
      const float4* xs4 = reinterpret_cast<const float4*>(xs);
      if ((cols & 3) == 0) {
        const int nq = chunk >> 2;
        const float4* w4[Rw];
#pragma unroll
        for (int r = 0; r < Rw; ++r) w4[r] = reinterpret_cast<const float4*>(wrr[r] + c0);
        if (chunk == kF32Chunk) {
          float4 wv[Rw];
#pragma unroll
          for (int r = 0; r < Rw; ++r) wv[r] = w4[r][lane];
          int o = qlane;
#pragma unroll
          for (int k = 0; k < xstride / 32; ++k) {
            float4 nxt[Rw];
#pragma unroll
            for (int r = 0; r < Rw; ++r) nxt[r] = (k + 1 < xstride / 32) ? w4[r][lane + 32 * (k + 1)] : wv[r];
            const float4* p0 = xs4 + o;
#pragma unroll
            for (int t = 0; t < T; ++t) {
              if (Full || t < nt) {
                const float4 xv = p0[t * xstride];
#pragma unroll
                for (int r = 0; r < Rw; ++r) {
                  acc[t][r] = fmaf(wv[r].x, xv.x, acc[t][r]);
                  acc[t][r] = fmaf(wv[r].y, xv.y, acc[t][r]);
                  acc[t][r] = fmaf(wv[r].z, xv.z, acc[t][r]);
                  acc[t][r] = fmaf(wv[r].w, xv.w, acc[t][r]);
                }
              }
            }
#pragma unroll
            for (int r = 0; r < Rw; ++r) wv[r] = nxt[r];
            o += 32;
          }
        } else {
          for (int k4 = lane, o = qlane; k4 < nq; k4 += 32, o += 32) {
            const float4* p0 = xs4 + o;
#pragma unroll
            for (int t = 0; t < T; ++t) {
              if (Full || t < nt) {
                const float4 xv = p0[t * xstride];
#pragma unroll
                for (int r = 0; r < Rw; ++r) {
                  const float4 wv = w4[r][k4];
                  acc[t][r] = fmaf(wv.x, xv.x, acc[t][r]);
                  acc[t][r] = fmaf(wv.y, xv.y, acc[t][r]);
                  acc[t][r] = fmaf(wv.z, xv.z, acc[t][r]);
                  acc[t][r] = fmaf(wv.w, xv.w, acc[t][r]);
                }
              }
            }
          }
        }
      } else {
        for (int i = lane; i < chunk; i += 32) {
          const int sz = swz_phys_i(i);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            if (Full || t < nt) {
              const float xv = xs[t * kF32Chunk + sz];
#pragma unroll
              for (int r = 0; r < Rw; ++r) acc[t][r] = fmaf(wrr[r][c0 + i], xv, acc[t][r]);
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (warp_active) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (Full || t < nt) {
#pragma unroll
        for (int r = 0; r < Rw; ++r) {
          if (row0 + r < rows) {
            const float v = warp_reduce_sum(acc[t][r]);
            if (lane == 0) y[(long long)(t0 + t) * rows + (row0 + r)] = v;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 量化批量 GEMV：按 dtype 特化。每 dtype 提供 Raw（权重预取集合：load）与 decode
// （权重解码成 8 个 fp32，表达式与 dot_gemv.cu quant_row_dot 同式，逐位一致）。
// ---------------------------------------------------------------------------
template <DType DT, int T>
struct QuantTile;

template <int T>
struct QuantTile<DType::Q8_0, T> {
  static constexpr bool kGuard = true;
  static constexpr int kStep = 8;
  struct Raw {
    uint32_t d, w0, w1;
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 8);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 8 + 4);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 5); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    return ib + it * 8 + (lane >> 2);
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int b, int lane) {
    const int sub = lane & 3;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ8_0);
    Raw r;
    r.d = ld_u16(blk);
    r.w0 = ld_u32_even(blk + 2 + sub * 8);
    r.w1 = ld_u32_even(blk + 2 + sub * 8 + 4);
    return r;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    (void)lane;
    const float d = pt10_half_to_float((uint16_t)r.d);
    wv[0] = d * (float)(int8_t)(r.w0 & 0xFFu);
    wv[1] = d * (float)(int8_t)((r.w0 >> 8) & 0xFFu);
    wv[2] = d * (float)(int8_t)((r.w0 >> 16) & 0xFFu);
    wv[3] = d * (float)(int8_t)((r.w0 >> 24) & 0xFFu);
    wv[4] = d * (float)(int8_t)(r.w1 & 0xFFu);
    wv[5] = d * (float)(int8_t)((r.w1 >> 8) & 0xFFu);
    wv[6] = d * (float)(int8_t)((r.w1 >> 16) & 0xFFu);
    wv[7] = d * (float)(int8_t)((r.w1 >> 24) & 0xFFu);
  }
};

template <int T>
struct QuantTile<DType::Q4_0, T> {
  static constexpr bool kGuard = true;
  static constexpr int kStep = 8;
  struct Raw {
    uint32_t d, w;
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 4);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 4 + 16);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 5); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    return ib + it * 8 + (lane >> 2);
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int b, int lane) {
    const int sub = lane & 3;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockQ4_0);
    Raw r;
    r.d = ld_u16(blk);
    r.w = ld_u32_even(blk + 2 + sub * 4);
    return r;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    (void)lane;
    const float d = pt10_half_to_float((uint16_t)r.d);
    wv[0] = d * (float)((int)(r.w & 0x0Fu) - 8);
    wv[1] = d * (float)((int)((r.w >> 8) & 0x0Fu) - 8);
    wv[2] = d * (float)((int)((r.w >> 16) & 0x0Fu) - 8);
    wv[3] = d * (float)((int)((r.w >> 24) & 0x0Fu) - 8);
    wv[4] = d * (float)((int)((r.w >> 4) & 0x0Fu) - 8);
    wv[5] = d * (float)((int)((r.w >> 12) & 0x0Fu) - 8);
    wv[6] = d * (float)((int)((r.w >> 20) & 0x0Fu) - 8);
    wv[7] = d * (float)((int)((r.w >> 28) & 0x0Fu) - 8);
  }
};

template <int T>
struct QuantTile<DType::IQ4_NL, T> {
  static constexpr bool kGuard = true;
  static constexpr int kStep = 8;
  struct Raw {
    uint32_t d, w;
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 4);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int grp = lane >> 2, sub = lane & 3;
    return swz_q_i(grp * 32 + sub * 4 + 16);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 5); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    return ib + it * 8 + (lane >> 2);
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int b, int lane) {
    const int sub = lane & 3;
    const uint8_t* blk = base + (std::size_t)b * sizeof(BlockIQ4_NL);
    Raw r;
    r.d = ld_u16(blk);
    r.w = ld_u32_even(blk + 2 + sub * 4);
    return r;
  }
  // iq4nl_value(int) 的等价寄存器码表（block_decode.hpp kvalues_iq4nl）：4 个立即数字节表，
  // 由 __byte_perm 按 nibble 选字节（值逐项相同），避免每权重 ISETP/SEL 链。
  static __device__ __forceinline__ int iq_value(uint32_t nib) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t idx = nib & 7u;
    const uint32_t lo = __byte_perm(t0, t1, idx);
    const uint32_t hi = __byte_perm(t2, t3, idx);
    const uint32_t b = ((nib & 8u) ? hi : lo) & 0xFFu;
    return (int)(int8_t)(uint8_t)b;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    (void)lane;
    const float d = pt10_half_to_float((uint16_t)r.d);
    wv[0] = d * (float)iq_value(r.w & 0x0Fu);
    wv[1] = d * (float)iq_value((r.w >> 8) & 0x0Fu);
    wv[2] = d * (float)iq_value((r.w >> 16) & 0x0Fu);
    wv[3] = d * (float)iq_value((r.w >> 24) & 0x0Fu);
    wv[4] = d * (float)iq_value((r.w >> 4) & 0x0Fu);
    wv[5] = d * (float)iq_value((r.w >> 12) & 0x0Fu);
    wv[6] = d * (float)iq_value((r.w >> 20) & 0x0Fu);
    wv[7] = d * (float)iq_value((r.w >> 28) & 0x0Fu);
  }
};

template <int T>
struct QuantTile<DType::Q4_K, T> {
  static constexpr bool kGuard = false;
  static constexpr int kStep = 1;
  struct Raw {
    uint4 ds;  // [d|dmin, s0, s1, s2]（块头 16B 一次载入）
    uint32_t qw;
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int j = lane >> 3, sub = lane & 7;
    return swz_q_i(j * 64 + sub * 4);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int j = lane >> 3, sub = lane & 7;
    return swz_q_i(j * 64 + sub * 4 + 32);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 8); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    (void)lane;
    return ib + it;
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int k, int lane) {
    const BlockQ4_K* bk = reinterpret_cast<const BlockQ4_K*>(base) + k;
    Raw r;
    r.ds = ld_u4_aligned(bk);
    r.qw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qs) + lane);
    return r;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    const int j = lane >> 3;
    uint8_t sc0, mm0, sc1, mm1;
    scale_min_pairs(r.ds.y, r.ds.z, r.ds.w, j, sc0, mm0, sc1, mm1);
    const float d = pt10_half_to_float((uint16_t)(r.ds.x & 0xFFFFu));
    const float mn = pt10_half_to_float((uint16_t)(r.ds.x >> 16));
    const float d1 = d * (float)sc0;
    const float m1 = mn * (float)mm0;
    const float d2 = d * (float)sc1;
    const float m2 = mn * (float)mm1;
    const uint32_t lo = r.qw & 0x0F0F0F0Fu;          // 4 个低 nibble（每字节 1 个）
    const uint32_t hi = (r.qw >> 4) & 0x0F0F0F0Fu;   // 4 个高 nibble
    wv[0] = d1 * (float)(int)(lo & 0x0Fu) - m1;
    wv[1] = d1 * (float)(int)((lo >> 8) & 0x0Fu) - m1;
    wv[2] = d1 * (float)(int)((lo >> 16) & 0x0Fu) - m1;
    wv[3] = d1 * (float)(int)((lo >> 24) & 0x0Fu) - m1;
    wv[4] = d2 * (float)(int)(hi & 0x0Fu) - m2;
    wv[5] = d2 * (float)(int)((hi >> 8) & 0x0Fu) - m2;
    wv[6] = d2 * (float)(int)((hi >> 16) & 0x0Fu) - m2;
    wv[7] = d2 * (float)(int)((hi >> 24) & 0x0Fu) - m2;
  }
};

template <int T>
struct QuantTile<DType::Q5_K, T> {
  static constexpr bool kGuard = false;
  static constexpr int kStep = 1;
  struct Raw {
    uint4 ds;  // [d|dmin, s0, s1, s2]
    uint32_t qw, qhw;
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int j = lane >> 3, sub = lane & 7;
    return swz_q_i(j * 64 + sub * 4);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int j = lane >> 3, sub = lane & 7;
    return swz_q_i(j * 64 + sub * 4 + 32);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 8); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    (void)lane;
    return ib + it;
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int k, int lane) {
    const BlockQ5_K* bk = reinterpret_cast<const BlockQ5_K*>(base) + k;
    const int sub = lane & 7;
    Raw r;
    r.ds = ld_u4_aligned(bk);
    r.qw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qs) + lane);
    r.qhw = ld_u32_aligned(reinterpret_cast<const uint32_t*>(bk->qh) + sub);
    return r;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    const int j = lane >> 3;
    const uint32_t lo_bits = (r.qhw >> (2 * j)) & 0x01010101u;
    const uint32_t hi_bits = (r.qhw >> (2 * j + 1)) & 0x01010101u;
    uint8_t sc0, mm0, sc1, mm1;
    scale_min_pairs(r.ds.y, r.ds.z, r.ds.w, j, sc0, mm0, sc1, mm1);
    const float d = pt10_half_to_float((uint16_t)(r.ds.x & 0xFFFFu));
    const float mn = pt10_half_to_float((uint16_t)(r.ds.x >> 16));
    const float d1 = d * (float)sc0;
    const float m1 = mn * (float)mm0;
    const float d2 = d * (float)sc1;
    const float m2 = mn * (float)mm1;
    // 每字节打包 [4-bit qs nibble | 1-bit qh<<4]，再按字节取出 0..31（与原 nibble|bit<<4 恒等）
    const uint32_t lo_u = (r.qw & 0x0F0F0F0Fu) | (lo_bits << 4);
    const uint32_t hi_u = ((r.qw >> 4) & 0x0F0F0F0Fu) | (hi_bits << 4);
    wv[0] = d1 * (float)(int)(lo_u & 0x1Fu) - m1;
    wv[1] = d1 * (float)(int)((lo_u >> 8) & 0x1Fu) - m1;
    wv[2] = d1 * (float)(int)((lo_u >> 16) & 0x1Fu) - m1;
    wv[3] = d1 * (float)(int)((lo_u >> 24) & 0x1Fu) - m1;
    wv[4] = d2 * (float)(int)(hi_u & 0x1Fu) - m2;
    wv[5] = d2 * (float)(int)((hi_u >> 8) & 0x1Fu) - m2;
    wv[6] = d2 * (float)(int)((hi_u >> 16) & 0x1Fu) - m2;
    wv[7] = d2 * (float)(int)((hi_u >> 24) & 0x1Fu) - m2;
  }
};

template <int T>
struct QuantTile<DType::Q6_K, T> {
  static constexpr bool kGuard = false;
  static constexpr int kStep = 1;
  struct Raw {
    uint32_t qw, qhw, d;
    int slo, shi;  // 已符号扩展的 int8 scale 字节
  };
  static __device__ __forceinline__ int o0_init(int lane) {
    const int h = lane >> 4, p = (lane & 15) * 4;
    return swz_q_i(h * 128 + p);
  }
  static __device__ __forceinline__ int o1_init(int lane) {
    const int h = lane >> 4, p = (lane & 15) * 4;
    return swz_q_i(h * 128 + p + 64);
  }
  static __device__ __forceinline__ int base_index(long long c) { return (int)(c >> 8); }
  static __device__ __forceinline__ int lane_index(int ib, int it, int lane) {
    (void)lane;
    return ib + it;
  }
  static __device__ __forceinline__ Raw load(const uint8_t* base, int k, int lane) {
    const uint8_t* bk = base + (std::size_t)k * sizeof(BlockQ6_K);
    const int h = lane >> 4;
    const int p = (lane & 15) * 4;
    const int isel = (p & 16) ? 1 : 0;
    const int sbase = h * 8 + isel;
    const int slo = (p < 32) ? sbase : sbase + 2;
    const int shi = (p < 32) ? sbase + 4 : sbase + 6;
    const int qh_off = 128 + h * 32 + (p & 31);
    const int8_t* sc = reinterpret_cast<const int8_t*>(bk + 192);
    Raw r;
    r.qw = ld_u32_even(bk + h * 64 + p);
    r.qhw = ld_u32_even(bk + qh_off);
    r.slo = (int)sc[slo];
    r.shi = (int)sc[shi];
    r.d = ld_u16(bk + 208);
    return r;
  }
  static __device__ __forceinline__ void decode(const Raw& r, int lane, float (&wv)[8]) {
    const int p = (lane & 15) * 4;
    // ((qh>>sh)&3)<<4 的字节并行重排：lo(sh=0/2) → (qh << (4-sh)) & 0x30/字节；
    // hi(sh=4/6) → (qh >> (sh-4)) & 0x30/字节（每字节内位段不跨字节污染）。
    const int shl_lo = (p < 32) ? 4 : 2;
    const int shr_hi = (p < 32) ? 0 : 2;
    const float d = pt10_half_to_float((uint16_t)r.d);
    const float dl = d * (float)r.slo;
    const float dh = d * (float)r.shi;
    const uint32_t lo_qh = (r.qhw << shl_lo) & 0x30303030u;
    const uint32_t hi_qh = (r.qhw >> shr_hi) & 0x30303030u;
    const uint32_t lo_v = (r.qw & 0x0F0F0F0Fu) | lo_qh;
    const uint32_t hi_v = ((r.qw >> 4) & 0x0F0F0F0Fu) | hi_qh;
    wv[0] = dl * (float)((int)(lo_v & 0x3Fu) - 32);
    wv[1] = dl * (float)((int)((lo_v >> 8) & 0x3Fu) - 32);
    wv[2] = dl * (float)((int)((lo_v >> 16) & 0x3Fu) - 32);
    wv[3] = dl * (float)((int)((lo_v >> 24) & 0x3Fu) - 32);
    wv[4] = dh * (float)((int)(hi_v & 0x3Fu) - 32);
    wv[5] = dh * (float)((int)((hi_v >> 8) & 0x3Fu) - 32);
    wv[6] = dh * (float)((int)((hi_v >> 16) & 0x3Fu) - 32);
    wv[7] = dh * (float)((int)((hi_v >> 24) & 0x3Fu) - 32);
  }
};

template <DType DT, int T, bool Full>
__global__ __launch_bounds__(kQuantThreads) void gemv_quant_multi_kernel(
    const void* __restrict__ w, const float* __restrict__ x, long long rows, long long cols,
    long long m, float* __restrict__ y, long long tile_base, long long tok_tiles,
    int group_tiles) {
  using QT = QuantTile<DT, T>;
  constexpr int Rw = kQuantRowsPerWarp;
  using Raw = typename QT::Raw;
  __shared__ __align__(16) float xs[T * kQuantChunk];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long row_blocks = (rows + kQuantRowsPerBlock - 1) / kQuantRowsPerBlock;
  // L2 分组序：外层按 token-tile 分组（组内 X 子集 ≤ 2.5 MiB、跨组内全部 row-block 复用
  // 留在 L2），组内 rb 外层、tile 内层（同一 row-block 的 kQuantRowsPerBlock 行权重连续被组内各 tile 复用）。
  const long long gt = (long long)group_tiles;
  const long long group_blocks = row_blocks * gt;
  const long long gidx = (long long)blockIdx.x / group_blocks;
  const long long grem = (long long)blockIdx.x - gidx * group_blocks;
  const long long start_tile = gidx * gt;
  const int size_g = (int)((tok_tiles - start_tile) < gt ? (tok_tiles - start_tile) : gt);
  const long long rb = grem / size_g;
  const long long tb = tile_base + start_tile + (grem - rb * size_g);
  const long long row0 = rb * kQuantRowsPerBlock + warp * Rw;
  const long long t0l = tb * T;
  if (!Full && t0l >= m) return;
  const int t0 = (int)t0l;
  const int nt = Full ? T : (int)((m - t0l) < T ? (m - t0l) : T);
  const std::size_t block_bytes = gguf_block_bytes(DT);
  const long long block_elems = gguf_block_elements(DT);
  const std::size_t row_bytes = (std::size_t)(cols / block_elems) * block_bytes;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(w);
  // 每 warp Rw 行；越界行复用 row 0 的权重指针（结果不写回），避免热循环分支。
  const uint8_t* roww[Rw];
#pragma unroll
  for (int r = 0; r < Rw; ++r) {
    const long long rr = (row0 + r < rows) ? (row0 + r) : 0;
    roww[r] = wbase + (std::size_t)rr * row_bytes;
  }
  float a[T][Rw][8];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int r = 0; r < Rw; ++r)
#pragma unroll
      for (int k = 0; k < 8; ++k) a[t][r][k] = 0.f;
  const float4* xs4 = reinterpret_cast<const float4*>(xs);
  const float4* xq = reinterpret_cast<const float4*>(x);
  const int colsq = (int)(cols >> 2);
  const bool warp_active = row0 < rows;
  for (long long c0 = 0; c0 < cols; c0 += kQuantChunk) {
    const int chunk = (int)((cols - c0) < kQuantChunk ? (cols - c0) : kQuantChunk);
    const int c0q = (int)(c0 >> 2);
    if (Full && chunk == kQuantChunk) {
      constexpr int kLoads = (T * (kQuantChunk / 4)) / kQuantThreads;
#pragma unroll
      for (int k = 0; k < kLoads; ++k) {
        const int i = tid + k * kQuantThreads;
        const int t = i >> 8;  // kQuantChunk/4 = 256 float4 per token
        const int q = i & (kQuantChunk / 4 - 1);
        const float4 v = xq[(long long)(t0 + t) * colsq + c0q + q];
        *reinterpret_cast<float4*>(xs + t * kQuantChunk + (swz_q_i(q << 2) << 2)) = v;
      }
    } else {
      const int nq = chunk >> 2;
      for (int i = tid; i < nt * nq; i += kQuantThreads) {
        const int t = i / nq;
        const int q = i - t * nq;
        const float4 v = xq[(long long)(t0 + t) * colsq + c0q + q];
        *reinterpret_cast<float4*>(xs + t * kQuantChunk + (swz_q_i(q << 2) << 2)) = v;
      }
    }
    __syncthreads();
    if (warp_active) {
      int o0 = QT::o0_init(lane);
      int o1 = QT::o1_init(lane);
      if (chunk == kQuantChunk) {
        const int ib = QT::base_index(c0);
        Raw cur[Rw];
#pragma unroll
        for (int r = 0; r < Rw; ++r)
          cur[r] = QT::load(roww[r], QT::lane_index(ib, 0, lane), lane);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          float wv[Rw][8];
#pragma unroll
          for (int r = 0; r < Rw; ++r) QT::decode(cur[r], lane, wv[r]);
          if (it < 3) {
#pragma unroll
            for (int r = 0; r < Rw; ++r)
              cur[r] = QT::load(roww[r], QT::lane_index(ib, it + 1, lane), lane);
          }
          batch_accum_rows<T, Rw, Full>(wv, xs4, o0, o1, nt, a);
          o0 += 64;
          o1 += 64;
        }
      } else {
        const int ib0 = QT::base_index(c0);
        const int ib1 = QT::base_index(c0 + chunk);
        for (int ib = ib0; ib < ib1; ib += QT::kStep) {
          const int idx = QT::lane_index(ib, 0, lane);
          if (QT::kGuard) {
            if (idx >= ib1) continue;
          }
          float wv[Rw][8];
#pragma unroll
          for (int r = 0; r < Rw; ++r) {
            const Raw raw = QT::load(roww[r], idx, lane);
            QT::decode(raw, lane, wv[r]);
          }
          batch_accum_rows<T, Rw, Full>(wv, xs4, o0, o1, nt, a);
          o0 += 64;
          o1 += 64;
        }
      }
    }
    __syncthreads();
  }
  if (warp_active) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (Full || t < nt) {
#pragma unroll
        for (int r = 0; r < Rw; ++r) {
          if (row0 + r < rows) {
            const float v = warp_reduce_sum(tile_finalize(a[t][r]));
            if (lane == 0) y[(long long)(t0 + t) * rows + (row0 + r)] = v;
          }
        }
      }
    }
  }
}

// full-tile 内核（无 per-token 分支）+ 可选尾部 1 个 token tile（Full=false）。
template <DType DT>
void launch_quant_multi_dt(const void* w, long long rows, long long cols, const float* x,
                           long long m, float* y, cudaStream_t s) {
  constexpr int T = kQuantTile;
  const long long row_blocks = (rows + kQuantRowsPerBlock - 1) / kQuantRowsPerBlock;
  const long long full_tiles = m / T;
  const long long rem = m - full_tiles * T;
  if (full_tiles > 0) {
    const unsigned long long grid = (unsigned long long)row_blocks * (unsigned long long)full_tiles;
    const int gt = choose_group_tiles(T, cols, full_tiles);
    gemv_quant_multi_kernel<DT, T, true><<<(unsigned)grid, kQuantThreads, 0, s>>>(
        w, x, rows, cols, m, y, 0, full_tiles, gt);
  }
  if (rem > 0) {
    gemv_quant_multi_kernel<DT, T, false><<<(unsigned)row_blocks, kQuantThreads, 0, s>>>(
        w, x, rows, cols, m, y, full_tiles, 1, 1);
  }
}

bool supported_dtype(DType dt) {
  return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K ||
         dt == DType::Q6_K || dt == DType::IQ4_NL;
}

// M11-2（T-2）：MoE 路由 top-k 的两条实现，与 gpu_ops.cu 的 moe_route_kernel 逐字同构
// （每文件私有副本，避免跨 TU 暴露内部符号）。
//   - 旧路径（legacy）：tid==0 做 O(n_experts²) 选择排序，再顺序取前 top_k 个 eligible 专家；
//     NaN 参与比较时旧比较器不是严格弱序，排序结果与元素位置相关。
//   - 并行路径（parallel）：仅 n_experts<=1024 且 top_k<=32 且 s[] 无 NaN 时启用；每轮对
//     eligible 专家做 block 并行精确 argmax（分数降序、同分小 expert 号优先），共 top_k 轮；
//     仅 tid==0 按原顺序写 sel_expert/sel_weight，renorm 累加/除法顺序与旧路径相同。
//     大几何与含 NaN 输入回退旧路径（逐字保留）。
// ---------------------------------------------------------------------------
constexpr long long kRouteParMaxExperts = 1024;
constexpr long long kRouteParMaxTopK = 32;

__device__ __forceinline__ void moe_route_legacy_topk(const float* s, const char* eligible,
                                                      int* order, long long n_experts,
                                                      long long top_k, int renorm,
                                                      int* sel_expert, float* sel_weight) {
  const long long tid = threadIdx.x;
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

__device__ __forceinline__ void moe_route_parallel_topk(const float* s, char* eligible,
                                                        long long n_experts, long long top_k,
                                                        int renorm, int* sel_expert,
                                                        float* sel_weight, float* sh_val,
                                                        int* sh_idx, int* sh_win) {
  const long long tid = threadIdx.x;
  const int lane = (int)(tid & 31);
  const int warp = (int)(tid >> 5);
  const int nwarps = (int)(blockDim.x >> 5);
  long long count = 0;
  for (long long r = 0; r < top_k; ++r) {
    float bv = 0.0f;
    int bi = -1;
    for (long long e = tid; e < n_experts; e += blockDim.x) {
      if (!eligible[e]) continue;
      const float v = s[e];
      if (bi < 0 || v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = (int)e;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      sh_val[warp] = bv;
      sh_idx[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float wv = 0.0f;
      int wi = -1;
      for (int w = 0; w < nwarps; ++w) {
        const int ci = sh_idx[w];
        if (ci < 0) continue;
        const float cv = sh_val[w];
        if (wi < 0 || cv > wv || (cv == wv && ci < wi)) {
          wv = cv;
          wi = ci;
        }
      }
      *sh_win = wi;
      if (wi >= 0) {
        eligible[wi] = 0;
        sel_expert[r] = wi;
        sel_weight[r] = s[wi];
      }
    }
    __syncthreads();
    if (*sh_win < 0) break;  // 已无 eligible 专家：其余槽位不写
    count = r + 1;
  }
  if (tid == 0 && renorm && count > 0) {
    float sum = 0.0f;
    for (long long i = 0; i < count; ++i) sum += sel_weight[i];
    if (sum > 0.0f) {
      for (long long i = 0; i < count; ++i) sel_weight[i] /= sum;
    }
  }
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
  __shared__ float sh_pval[32];
  __shared__ int sh_pidx[32];
  __shared__ int sh_pwin;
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

  // 3)+4) 稳定排序与 top-k（eligible 过滤）+ renormalize：见上方 moe_route_*_topk 说明。
  // use_parallel 对整 block 一致（__syncthreads_or 汇总 NaN 标志）。
  int local_nan = 0;
  for (long long e = tid; e < n_experts; e += blockDim.x) {
    if (isnan(s[e])) local_nan = 1;
  }
  const bool any_nan = __syncthreads_or(local_nan) != 0;
  const bool use_parallel = !any_nan && n_experts <= kRouteParMaxExperts &&
                            top_k <= kRouteParMaxTopK && (blockDim.x % 32 == 0);
  if (use_parallel) {
    moe_route_parallel_topk(s, eligible, n_experts, top_k, renorm, sel_expert, sel_weight,
                            sh_pval, sh_pidx, &sh_pwin);
  } else {
    moe_route_legacy_topk(s, eligible, order, n_experts, top_k, renorm, sel_expert, sel_weight);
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
  const long long row_blocks = ((long long)rows + kF32RowsPerBlock - 1) / kF32RowsPerBlock;
  const long long full_tiles = (long long)m / T;
  const long long rem = (long long)m - full_tiles * T;
  if (full_tiles > 0) {
    const unsigned long long grid = (unsigned long long)row_blocks * (unsigned long long)full_tiles;
    const int gt = choose_group_tiles(T, (long long)cols, full_tiles);
    gemv_f32_multi_kernel<T, true><<<(unsigned)grid, kF32Threads, 0, s>>>(
        W, X, (long long)rows, (long long)cols, (long long)m, Y, 0, full_tiles, gt);
  }
  if (rem > 0) {
    gemv_f32_multi_kernel<T, false><<<(unsigned)row_blocks, kF32Threads, 0, s>>>(
        W, X, (long long)rows, (long long)cols, (long long)m, Y, full_tiles, 1, 1);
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


// ---------------------------------------------------------------------------
// M13-P0（T-24）：设备端 MoE decode（device-route）融合内核。
// 逐位契约见 gpu_ops.hpp；本段全部新增，默认路径不调用。
// ---------------------------------------------------------------------------
namespace devroute_detail {

__device__ __forceinline__ float half_at(const void* p) { return pt10_half_to_float(ld_u16(p)); }

template <DType DT>
__device__ __forceinline__ float quant_row_dot(const void* __restrict__ wrow,
                                               const float* __restrict__ x, long long cols,
                                               int lane);

template <>
__device__ __forceinline__ float quant_row_dot<DType::Q8_0>(const void* __restrict__ wrow,
                                                            const float* __restrict__ x,
                                                            long long cols, int lane) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;
  const int sub = lane & 3;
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
                                                            const float* __restrict__ x,
                                                            long long cols, int lane) {
  const long long nb = cols / 32;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(wrow);
  const int grp = lane >> 2;
  const int sub = lane & 3;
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
                                                              const float* __restrict__ x,
                                                              long long cols, int lane) {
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
                                                            const float* __restrict__ x,
                                                            long long cols, int lane) {
  const long long nb = cols / 256;
  const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(wrow);
  const int j = lane >> 3;
  const int sub = lane & 7;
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
                                                            const float* __restrict__ x,
                                                            long long cols, int lane) {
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
                                                            const float* __restrict__ x,
                                                            long long cols, int lane) {
  const long long nb = cols / 256;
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

__device__ __forceinline__ float f32_row_partial(const float* __restrict__ wr,
                                                 const float* __restrict__ x, long long cols,
                                                 int lane) {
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
  return acc;
}

__device__ __forceinline__ float row_dot_raw(std::uint32_t dtype, const std::uint8_t* slice,
                                             const GpuDevRouteMeta& m, long long row,
                                             const float* __restrict__ x, int lane) {
  const void* wrow = slice + (std::size_t)row * m.row_bytes;
  const long long cols = (long long)m.cols;
  switch (dtype) {
    case (std::uint32_t)DType::Q8_0:
      return quant_row_dot<DType::Q8_0>(wrow, x, cols, lane);
    case (std::uint32_t)DType::Q4_0:
      return quant_row_dot<DType::Q4_0>(wrow, x, cols, lane);
    case (std::uint32_t)DType::Q4_K:
      return quant_row_dot<DType::Q4_K>(wrow, x, cols, lane);
    case (std::uint32_t)DType::Q5_K:
      return quant_row_dot<DType::Q5_K>(wrow, x, cols, lane);
    case (std::uint32_t)DType::Q6_K:
      return quant_row_dot<DType::Q6_K>(wrow, x, cols, lane);
    case (std::uint32_t)DType::IQ4_NL:
      return quant_row_dot<DType::IQ4_NL>(wrow, x, cols, lane);
    case (std::uint32_t)DType::F32:
      return f32_row_partial(reinterpret_cast<const float*>(wrow), x, cols, lane);
    default:
      return 0.0f;
  }
}

}  // namespace devroute_detail

__global__ void devroute_assign_kernel(
    const std::int32_t* __restrict__ sel_expert, long long layer, long long n_experts,
    long long top_k, const std::uint64_t* __restrict__ host_ptr,
    std::uint64_t* __restrict__ ptr_table, unsigned char* __restrict__ state,
    const GpuDevRouteMeta* __restrict__ meta, const GpuDevRouteClass* __restrict__ classes,
    unsigned long long* __restrict__ class_counter, std::uint32_t* __restrict__ slot_owner,
    std::uint64_t* __restrict__ route_src, std::uint64_t* __restrict__ route_dst,
    std::int32_t* __restrict__ error_flag) {
  if (threadIdx.x != 0) return;
  for (long long i = 0; i < top_k; ++i) {
    const int e = sel_expert[i];
    for (int role = 0; role < 3; ++role) {
      const long long sub = i * 3 + role;
      route_src[sub] = 0;
      route_dst[sub] = 0;
      if (e < 0) continue;
      if ((long long)e >= n_experts) {
        *error_flag = 1;
        continue;
      }
      const long long idx = (layer * n_experts + (long long)e) * 3 + role;
      if (state[idx] != 0) continue;
      const GpuDevRouteMeta m = meta[layer * 3 + role];
      const GpuDevRouteClass c = classes[m.class_id];
      const unsigned long long ctr = atomicAdd(&class_counter[m.class_id], 1ull);
      const unsigned int slot = (unsigned int)(ctr % (unsigned long long)c.nslots);
      const unsigned int gslot = c.owner_offset + slot;
      const unsigned int victim = slot_owner[gslot];
      if (victim != 0xFFFFFFFFu) {
        state[victim] = 0;
        ptr_table[victim] = host_ptr[victim];
      }
      slot_owner[gslot] = (unsigned int)idx;
      const unsigned long long dst = c.base + (unsigned long long)slot * c.slot_bytes;
      state[idx] = 1;
      ptr_table[idx] = dst;
      route_src[sub] = host_ptr[idx];
      route_dst[sub] = dst;
    }
  }
}

__global__ void devroute_copy_kernel(const std::uint64_t* __restrict__ route_src,
                                     const std::uint64_t* __restrict__ route_dst,
                                     const GpuDevRouteMeta* __restrict__ meta, long long layer,
                                     long long n_entries, int blocks_per_slice) {
  const int entry = blockIdx.x / blocks_per_slice;
  const int part = blockIdx.x - entry * blocks_per_slice;
  if (entry >= n_entries) return;
  const std::uint64_t src = route_src[entry];
  const std::uint64_t dst = route_dst[entry];
  if (dst == 0 || src == 0) return;
  const long long role = entry % 3;
  const unsigned long long bytes = meta[layer * 3 + role].slice_bytes;
  const unsigned char* s = reinterpret_cast<const unsigned char*>(src);
  unsigned char* d = reinterpret_cast<unsigned char*>(dst);
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;
  if ((((src | dst) & 15ull) == 0) && (bytes & 15ull) == 0) {
    const unsigned long long units = bytes >> 4;
    const unsigned long long per = (units + (unsigned long long)blocks_per_slice - 1) /
                                   (unsigned long long)blocks_per_slice;
    const unsigned long long u0 = (unsigned long long)part * per;
    const unsigned long long u1 = (u0 + per < units) ? (u0 + per) : units;
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    for (unsigned long long u = u0 + (unsigned long long)tid; u < u1; u += (unsigned long long)nthr)
      d4[u] = s4[u];
  } else {
    const unsigned long long per = (bytes + (unsigned long long)blocks_per_slice - 1) /
                                   (unsigned long long)blocks_per_slice;
    const unsigned long long b0 = (unsigned long long)part * per;
    const unsigned long long b1 = (b0 + per < bytes) ? (b0 + per) : bytes;
    for (unsigned long long i = b0 + (unsigned long long)tid; i < b1; i += (unsigned long long)nthr)
      d[i] = s[i];
  }
}

__global__ __launch_bounds__(kThreads) void devroute_gate_up_silu_kernel(
    const std::int32_t* __restrict__ sel_expert, const std::uint64_t* __restrict__ ptr_table,
    const GpuDevRouteMeta* __restrict__ meta, long long layer, long long n_experts,
    long long top_k, long long exp_w, const float* __restrict__ x, float* __restrict__ prod,
    std::int32_t* __restrict__ error_flag) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  const long long slot = blockIdx.y;
  if (row >= exp_w || slot >= top_k) return;
  const int e = sel_expert[slot];
  if ((long long)e >= n_experts) {
    if (lane == 0 && row == 0 && error_flag != nullptr) *error_flag = 1;
    return;
  }
  if (e < 0) return;
  const long long base = (layer * n_experts + (long long)e) * 3;
  const std::uint64_t pg = ptr_table[base + 0];
  const std::uint64_t pu = ptr_table[base + 1];
  if (pg == 0 || pu == 0) return;
  const GpuDevRouteMeta mg = meta[layer * 3 + 0];
  const GpuDevRouteMeta mu = meta[layer * 3 + 1];
  const float graw = devroute_detail::row_dot_raw(
      mg.dtype, reinterpret_cast<const std::uint8_t*>(pg), mg, row, x, lane);
  const float gsum = warp_reduce_sum(graw);
  const float uraw = devroute_detail::row_dot_raw(
      mu.dtype, reinterpret_cast<const std::uint8_t*>(pu), mu, row, x, lane);
  const float usum = warp_reduce_sum(uraw);
  if (lane == 0) {
    const float g = gsum;
    const float silu = g / (1.0f + expf(-g));
    prod[slot * exp_w + row] = silu * usum;
  }
}

__global__ __launch_bounds__(kThreads) void devroute_down_accum_kernel(
    const std::int32_t* __restrict__ sel_expert, const float* __restrict__ sel_weight,
    const std::uint64_t* __restrict__ ptr_table, const GpuDevRouteMeta* __restrict__ meta,
    long long layer, long long n_experts, long long top_k, long long exp_w, long long hidden,
    const float* __restrict__ prod, float* __restrict__ out, int add_shared_now,
    const float* __restrict__ sh, const float* __restrict__ sgate) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  if (row >= hidden) return;
  const GpuDevRouteMeta md = meta[layer * 3 + 2];
  float acc = 0.0f;
  for (long long slot = 0; slot < top_k; ++slot) {
    const int e = sel_expert[slot];
    if (e < 0 || (long long)e >= n_experts) continue;
    const long long base = (layer * n_experts + (long long)e) * 3;
    const std::uint64_t pd = ptr_table[base + 2];
    if (pd == 0) continue;
    const float raw = devroute_detail::row_dot_raw(
        md.dtype, reinterpret_cast<const std::uint8_t*>(pd), md, row, prod + slot * exp_w, lane);
    const float y = warp_reduce_sum(raw);
    if (lane == 0) acc = __fmaf_rn(sel_weight[slot], y, acc);
  }
  if (lane == 0) {
    if (add_shared_now != 0 && sh != nullptr && sgate != nullptr) {
      acc = __fmaf_rn(sgate[0], sh[row], acc);
    }
    out[row] = acc;
  }
}

void gpu_devroute_assign(const std::int32_t* sel_expert, std::int64_t top_k, std::int64_t layer,
                         std::int64_t n_experts, const std::uint64_t* host_ptr,
                         std::uint64_t* ptr_table, unsigned char* state,
                         const GpuDevRouteMeta* meta, const GpuDevRouteClass* classes,
                         std::uint64_t* class_counter, std::uint32_t* slot_owner,
                         std::uint64_t* route_src, std::uint64_t* route_dst,
                         std::int32_t* error_flag, void* stream) {
  if (top_k <= 0 || layer < 0 || n_experts <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_assign: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  devroute_assign_kernel<<<1, 32, 0, s>>>(sel_expert, (long long)layer, (long long)n_experts,
                                          (long long)top_k, host_ptr, ptr_table, state, meta,
                                          classes, reinterpret_cast<unsigned long long*>(class_counter),
                                          slot_owner, route_src, route_dst, error_flag);
  ck(cudaGetLastError(), "gpu_devroute_assign launch");
}

void gpu_devroute_copy(const std::uint64_t* route_src, const std::uint64_t* route_dst,
                       const GpuDevRouteMeta* meta, std::int64_t layer, std::int64_t n_entries,
                       std::int64_t blocks_per_slice, void* stream) {
  if (n_entries <= 0 || blocks_per_slice <= 0 || layer < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_copy: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const unsigned grid = (unsigned)(n_entries * blocks_per_slice);
  devroute_copy_kernel<<<grid, 256, 0, s>>>(route_src, route_dst, meta, (long long)layer,
                                            (long long)n_entries, (int)blocks_per_slice);
  ck(cudaGetLastError(), "gpu_devroute_copy launch");
}

void gpu_devroute_gate_up_silu(const std::int32_t* sel_expert,
                               const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                               std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                               std::int64_t exp_w, const float* x, float* prod,
                               std::int32_t* error_flag, void* stream) {
  if (top_k <= 0 || exp_w <= 0 || n_experts <= 0 || layer < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_gate_up_silu: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long row_blocks = (exp_w + kWarpsPerBlock - 1) / kWarpsPerBlock;
  dim3 grid((unsigned)row_blocks, (unsigned)top_k);
  devroute_gate_up_silu_kernel<<<grid, kThreads, 0, s>>>(
      sel_expert, ptr_table, meta, (long long)layer, (long long)n_experts, (long long)top_k,
      (long long)exp_w, x, prod, error_flag);
  ck(cudaGetLastError(), "gpu_devroute_gate_up_silu launch");
}

void gpu_devroute_down_accum(const std::int32_t* sel_expert, const float* sel_weight,
                             const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                             std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                             std::int64_t exp_w, std::int64_t hidden, const float* prod,
                             float* out, int add_shared_now, const float* sh,
                             const float* sgate, void* stream) {
  if (top_k <= 0 || exp_w <= 0 || hidden <= 0 || n_experts <= 0 || layer < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_down_accum: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long row_blocks = (hidden + kWarpsPerBlock - 1) / kWarpsPerBlock;
  devroute_down_accum_kernel<<<(unsigned)row_blocks, kThreads, 0, s>>>(
      sel_expert, sel_weight, ptr_table, meta, (long long)layer, (long long)n_experts,
      (long long)top_k, (long long)exp_w, (long long)hidden, prod, out, add_shared_now, sh, sgate);
  ck(cudaGetLastError(), "gpu_devroute_down_accum launch");
}

__global__ __launch_bounds__(kThreads) void devroute_gate_up_silu_batch_kernel(
    const std::int32_t* __restrict__ sel_expert_b, const std::uint64_t* __restrict__ ptr_table,
    const GpuDevRouteMeta* __restrict__ meta, long long layer, long long n_experts,
    long long top_k, long long exp_w, long long hidden, long long ntok,
    const float* __restrict__ x_b, float* __restrict__ prod_b,
    std::int32_t* __restrict__ error_flag) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  const long long slot = blockIdx.y;
  const long long t = blockIdx.z;
  if (row >= exp_w || slot >= top_k || t >= ntok) return;
  const int e = sel_expert_b[t * top_k + slot];
  if ((long long)e >= n_experts) {
    if (lane == 0 && row == 0 && error_flag != nullptr) *error_flag = 1;
    return;
  }
  if (e < 0) return;
  const long long base = (layer * n_experts + (long long)e) * 3;
  const std::uint64_t pg = ptr_table[base + 0];
  const std::uint64_t pu = ptr_table[base + 1];
  if (pg == 0 || pu == 0) return;
  const GpuDevRouteMeta mg = meta[layer * 3 + 0];
  const GpuDevRouteMeta mu = meta[layer * 3 + 1];
  const float* x = x_b + t * hidden;
  const float graw = devroute_detail::row_dot_raw(
      mg.dtype, reinterpret_cast<const std::uint8_t*>(pg), mg, row, x, lane);
  const float gsum = warp_reduce_sum(graw);
  const float uraw = devroute_detail::row_dot_raw(
      mu.dtype, reinterpret_cast<const std::uint8_t*>(pu), mu, row, x, lane);
  const float usum = warp_reduce_sum(uraw);
  if (lane == 0) {
    const float g = gsum;
    const float silu = g / (1.0f + expf(-g));
    prod_b[(t * top_k + slot) * exp_w + row] = silu * usum;
  }
}

__global__ __launch_bounds__(kThreads) void devroute_down_accum_batch_kernel(
    const std::int32_t* __restrict__ sel_expert_b, const float* __restrict__ sel_weight_b,
    const std::uint64_t* __restrict__ ptr_table, const GpuDevRouteMeta* __restrict__ meta,
    long long layer, long long n_experts, long long top_k, long long exp_w, long long hidden,
    long long ntok, const float* __restrict__ prod_b, float* __restrict__ out_b,
    int add_shared_now, const float* __restrict__ sh_b, const float* __restrict__ sgate_b) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * kWarpsPerBlock + warp;
  const long long t = blockIdx.y;
  if (row >= hidden || t >= ntok) return;
  const std::int32_t* sel_expert = sel_expert_b + t * top_k;
  const float* sel_weight = sel_weight_b + t * top_k;
  const float* prod = prod_b + t * top_k * exp_w;
  const GpuDevRouteMeta md = meta[layer * 3 + 2];
  float acc = 0.0f;
  for (long long slot = 0; slot < top_k; ++slot) {
    const int e = sel_expert[slot];
    if (e < 0 || (long long)e >= n_experts) continue;
    const long long base = (layer * n_experts + (long long)e) * 3;
    const std::uint64_t pd = ptr_table[base + 2];
    if (pd == 0) continue;
    const float raw = devroute_detail::row_dot_raw(
        md.dtype, reinterpret_cast<const std::uint8_t*>(pd), md, row, prod + slot * exp_w, lane);
    const float y = warp_reduce_sum(raw);
    if (lane == 0) acc = __fmaf_rn(sel_weight[slot], y, acc);
  }
  if (lane == 0) {
    if (add_shared_now != 0 && sh_b != nullptr && sgate_b != nullptr) {
      acc = __fmaf_rn(sgate_b[t], sh_b[t * hidden + row], acc);
    }
    out_b[t * hidden + row] = acc;
  }
}

void gpu_devroute_gate_up_silu_batch(const std::int32_t* sel_expert,
                                     const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                                     std::int64_t layer, std::int64_t n_experts,
                                     std::int64_t top_k, std::int64_t exp_w, std::int64_t hidden,
                                     std::int64_t ntok, const float* x_b, float* prod_b,
                                     std::int32_t* error_flag, void* stream) {
  if (ntok <= 0 || top_k <= 0 || exp_w <= 0 || hidden <= 0 || n_experts <= 0 || layer < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_gate_up_silu_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long row_blocks = (exp_w + kWarpsPerBlock - 1) / kWarpsPerBlock;
  dim3 grid((unsigned)row_blocks, (unsigned)top_k, (unsigned)ntok);
  devroute_gate_up_silu_batch_kernel<<<grid, kThreads, 0, s>>>(
      sel_expert, ptr_table, meta, (long long)layer, (long long)n_experts, (long long)top_k,
      (long long)exp_w, (long long)hidden, (long long)ntok, x_b, prod_b, error_flag);
  ck(cudaGetLastError(), "gpu_devroute_gate_up_silu_batch launch");
}

void gpu_devroute_down_accum_batch(const std::int32_t* sel_expert, const float* sel_weight,
                                   const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                                   std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                                   std::int64_t exp_w, std::int64_t hidden, std::int64_t ntok,
                                   const float* prod_b, float* out_b, int add_shared_now,
                                   const float* sh_b, const float* sgate_b, void* stream) {
  if (ntok <= 0 || top_k <= 0 || exp_w <= 0 || hidden <= 0 || n_experts <= 0 || layer < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_devroute_down_accum_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long row_blocks = (hidden + kWarpsPerBlock - 1) / kWarpsPerBlock;
  dim3 grid((unsigned)row_blocks, (unsigned)ntok);
  devroute_down_accum_batch_kernel<<<grid, kThreads, 0, s>>>(
      sel_expert, sel_weight, ptr_table, meta, (long long)layer, (long long)n_experts,
      (long long)top_k, (long long)exp_w, (long long)hidden, (long long)ntok, prod_b, out_b,
      add_shared_now, sh_b, sgate_b);
  ck(cudaGetLastError(), "gpu_devroute_down_accum_batch launch");
}

}  // namespace pt10::kernels
