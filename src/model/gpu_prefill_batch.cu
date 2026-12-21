// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_prefill_batch.cu — M9-1（T-48）单卡预填批处理内核（HC / GDN / FullAttn）。
//
// 逐位一致性设计：
//   * 既有单 token kernel 均以 blockDim.x = 256 做“线程局部部分和 + 固定 256 路归约树”：
//     red[tid] 初值为每个 tid 的顺序部分和，随后 s=128,64,...,1 的 red[tid]+=red[tid+s]。
//   * 批 kernel 把每个 (token, 行) 交给一个 32-lane warp：lane l 持有 8 个线程槽位
//     tid = l + 32*k (k=0..7) 的部分和 p[k]；lane 内先按同一顺序合并
//     （s=128: p[k]+p[k+4]；s=64: +k+2；s=32: +k+1），再 warp shuffle 依次加
//     l+16, l+8, l+4, l+2, l+1（即 s=16,8,4,2,1）。这与原树逐级加法顺序完全相同。
//   * 每个部分和内部的顺序累加表达式与原 kernel 完全一致（`acc += w*x`），由同一 nvcc
//     -fmad 默认收缩策略生成相同舍入；权重跨 token 复用（寄存器/共享内存）只改变读取位置，
//     不改变每个 token 的算术。
//   * GDN 的 conv+历史移位与 state 递推按 token 升序在单个线程内顺序推进（与原逐 token
//     多次 kernel 调用的顺序语义相同），最终 conv_hist / ssm 与旧路径逐位相同。
#include "gpu_prefill_batch.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "pt10/types.hpp"

namespace pt10::model::prefill {
namespace {

constexpr int kThreads = 256;

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw Error(Error::Code::Device, what, cudaGetErrorString(err));
}

/// 256 路固定归约树的 warp 化（p[k] = 槽位 tid=l+32k 的部分和；返回值仅 lane 0 有效）。
__device__ __forceinline__ float warp256_tree_sum(const float p[8]) {
  const float a0 = p[0] + p[4];
  const float a1 = p[1] + p[5];
  const float a2 = p[2] + p[6];
  const float a3 = p[3] + p[7];
  const float b0 = a0 + a2;
  const float b1 = a1 + a3;
  float v = b0 + b1;
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

/// 32-lane warp 内广播（__shfl_sync 宽度 32；lane 0 的值）。
__device__ __forceinline__ float warp_bcast0(float v) {
  return __shfl_sync(0xffffffffu, v, 0);
}

// ---------------------------------------------------------------------------
// HC 批处理
// ---------------------------------------------------------------------------

// 每 warp 一个 (token, stream)：xn = xs / rms * (offset + norm)。
__global__ void hc_xn_batch_kernel(const float* const* __restrict__ stacks,
                                   const float* __restrict__ norm, long long streams,
                                   long long hidden, float offset, float eps, long long ntok,
                                   float* __restrict__ xn) {
  const long long tasks = ntok * streams;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / streams;
  const long long c = task % streams;
  const float* xs = stacks[t];
  const float* x = xs + c * hidden;
  const float* g = norm + c * hidden;
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    float sum = 0.0f;
    for (long long d = tid; d < hidden; d += 256) sum += x[d] * x[d];
    p[k] = sum;
  }
  float sum = warp_bcast0(warp256_tree_sum(p));
  const float inv = 1.0f / sqrtf(sum / (float)hidden + eps);
  const long long width = streams * hidden;
  float* dst = xn + t * width + c * hidden;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    for (long long d = tid; d < hidden; d += 256) dst[d] = x[d] * inv * (offset + g[d]);
  }
}

// M29：向量化 hc_xn_batch_f16（128 线程/task，float4 合并读写，单遍加载 x 到寄存器）。
// 仅当 (hidden & 3) == 0 且 hidden >= 512 && hidden <= 4096 时使用；保持 1.0f/sqrtf 口径。
// M38：纯 FP16 输出版 hc_xn_batch（不写 FP32 xn，DRAM 写流量从 96 MiB 骤降至 32 MiB，-66.7%）。
template <int MAX_K>
__global__ __launch_bounds__(128) void hc_xn_batch_f16_only_vec4_kernel(
    const float* const* __restrict__ stacks, const float* __restrict__ norm, long long streams,
    long long hidden, float offset, float eps, long long ntok, __half* __restrict__ xn_f16) {
  const long long task = (long long)blockIdx.x;
  const long long t = task / streams;
  const long long c = task - t * streams;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long hidden4 = hidden >> 2;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(stacks[t] + c * hidden);
  const float4* __restrict__ g4 = reinterpret_cast<const float4*>(norm + c * hidden);
  const long long base = t * (streams * hidden) + c * hidden;
  uint2* __restrict__ dst16_4 = reinterpret_cast<uint2*>(xn_f16 + base);

  float4 xv[MAX_K];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const long long i = (long long)tid + k * 128;
    if (i < hidden4) {
      const float4 v = x4[i];
      xv[k] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, m);
  __shared__ float sh_sum[4];
  if (lane == 0) sh_sum[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float s4 = (lane < 4) ? sh_sum[lane] : 0.0f;
    s4 += __shfl_down_sync(0xFFFFFFFFu, s4, 2);
    s4 += __shfl_down_sync(0xFFFFFFFFu, s4, 1);
    if (lane == 0) sh_sum[0] = rsqrtf(s4 * (1.0f / (float)hidden) + eps);
  }
  __syncthreads();
  const float inv = sh_sum[0];

#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const long long i = (long long)tid + k * 128;
    if (i < hidden4) {
      const float4 v = xv[k];
      const float4 gv = __ldg(&g4[i]);
      const __half2 h01 =
          __floats2half2_rn(v.x * inv * (offset + gv.x), v.y * inv * (offset + gv.y));
      const __half2 h23 =
          __floats2half2_rn(v.z * inv * (offset + gv.z), v.w * inv * (offset + gv.w));
      uint2 u;
      u.x = *reinterpret_cast<const unsigned int*>(&h01);
      u.y = *reinterpret_cast<const unsigned int*>(&h23);
      dst16_4[i] = u;
    }
  }
}

// M37：模板化 MAX_K（hidden<=2048 用 MAX_K=4，寄存器减半）+ __ldg(norm) + rsqrtf。
template <int MAX_K>
__global__ __launch_bounds__(128) void hc_xn_batch_f16_vec4_kernel(
    const float* const* __restrict__ stacks, const float* __restrict__ norm, long long streams,
    long long hidden, float offset, float eps, long long ntok, float* __restrict__ xn,
    __half* __restrict__ xn_f16) {
  const long long task = (long long)blockIdx.x;
  const long long t = task / streams;
  const long long c = task - t * streams;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long hidden4 = hidden >> 2;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(stacks[t] + c * hidden);
  const float4* __restrict__ g4 = reinterpret_cast<const float4*>(norm + c * hidden);
  const long long base = t * (streams * hidden) + c * hidden;
  float4* __restrict__ dst4 = reinterpret_cast<float4*>(xn + base);
  uint2* __restrict__ dst16_4 = reinterpret_cast<uint2*>(xn_f16 + base);

  float4 xv[MAX_K];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const long long i = (long long)tid + k * 128;
    if (i < hidden4) {
      const float4 v = x4[i];
      xv[k] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  // 32-lane warp reduce
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, m);
  __shared__ float sh_sum[4];
  if (lane == 0) sh_sum[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float s4 = (lane < 4) ? sh_sum[lane] : 0.0f;
    s4 += __shfl_down_sync(0xFFFFFFFFu, s4, 2);
    s4 += __shfl_down_sync(0xFFFFFFFFu, s4, 1);
    if (lane == 0) sh_sum[0] = rsqrtf(s4 * (1.0f / (float)hidden) + eps);
  }
  __syncthreads();
  const float inv = sh_sum[0];

#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const long long i = (long long)tid + k * 128;
    if (i < hidden4) {
      const float4 v = xv[k];
      const float4 gv = __ldg(&g4[i]);
      const float4 out = make_float4(v.x * inv * (offset + gv.x), v.y * inv * (offset + gv.y),
                                     v.z * inv * (offset + gv.z), v.w * inv * (offset + gv.w));
      dst4[i] = out;
      const __half2 h01 = __floats2half2_rn(out.x, out.y);
      const __half2 h23 = __floats2half2_rn(out.z, out.w);
      uint2 u;
      u.x = *reinterpret_cast<const unsigned int*>(&h01);
      u.y = *reinterpret_cast<const unsigned int*>(&h23);
      dst16_4[i] = u;
    }
  }
}

// M28：融合写出 FP32 xn 与 FP16 xn_f16（消除 hc_read_batch_cublas 中两次 16M-elem f32_to_f16）。
__global__ void hc_xn_batch_f16_kernel(const float* const* __restrict__ stacks,
                                       const float* __restrict__ norm, long long streams,
                                       long long hidden, float offset, float eps, long long ntok,
                                       float* __restrict__ xn, __half* __restrict__ xn_f16) {
  const long long tasks = ntok * streams;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / streams;
  const long long c = task % streams;
  const float* xs = stacks[t];
  const float* x = xs + c * hidden;
  const float* g = norm + c * hidden;
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    float sum = 0.0f;
    for (long long d = tid; d < hidden; d += 256) sum += x[d] * x[d];
    p[k] = sum;
  }
  float sum = warp_bcast0(warp256_tree_sum(p));
  const float inv = 1.0f / sqrtf(sum / (float)hidden + eps);
  const long long width = streams * hidden;
  const long long base = t * width + c * hidden;
  float* dst = xn + base;
  __half* dst16 = xn_f16 + base;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    for (long long d = tid; d < hidden; d += 256) {
      const float v = x[d] * inv * (offset + g[d]);
      dst[d] = v;
      dst16[d] = __float2half_rn(v);
    }
  }
}

// M11-3：融合 HC lo + inject。
// down_inject 权重连续 [lowrank + streams, width]：行 r < lowrank 走 down 产生 lo，
// 行 r >= lowrank 走 inject_rows 产生 inject_out（与旧 hc_inject 的 2*sigmoid 表达式一致）。
// 网格 (row tile, token tile)：每 block 覆盖 RT 行 × BT token（1 warp = 1 token，blockDim=BT*32），
// 逐 K 块（KC=256）把 [BT, KC] xn 与 [RT, KC] 权重复用进 shared。
// 逐位一致：每槽 k 对应原 256 线程 kernel 的 tid = lane + 32*k，块序递增 → 每槽 acc += w*x
// 的累加顺序与旧 kernel 完全相同；收尾沿用 warp256_tree_sum（128→1 同一加法树）。
template <int RT, int BT>
__global__ void __launch_bounds__(BT * 32) hc_lo_inject_fused_kernel(
    const float* __restrict__ down, const float* __restrict__ inject_rows, long long streams,
    long long hidden, long long lowrank, long long ntok, const float* __restrict__ xn,
    float* __restrict__ lo, float* __restrict__ inject_out, long long total_rows) {
  constexpr int KC = 256;
  constexpr int kNThreads = BT * 32;
  const long long width = streams * hidden;
  const long long r0 = (long long)blockIdx.x * RT;
  const long long t0 = (long long)blockIdx.y * BT;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __shared__ __align__(16) float sh_x[BT][KC];
  __shared__ __align__(16) float sh_w[RT][KC];

  const float* wrow[RT];
#pragma unroll
  for (int ri = 0; ri < RT; ++ri) {
    const long long r = r0 + ri;
    if (r >= total_rows) {
      wrow[ri] = nullptr;
    } else if (r < lowrank) {
      wrow[ri] = down + r * width;
    } else {
      wrow[ri] = inject_rows + (r - lowrank) * width;
    }
  }

  const long long t = t0 + warp;
  const bool t_valid = (t < ntok);
  float p[RT][8];
#pragma unroll
  for (int ri = 0; ri < RT; ++ri) {
#pragma unroll
    for (int k = 0; k < 8; ++k) p[ri][k] = 0.0f;
  }

  for (long long base = 0; base < width; base += KC) {
    const bool full = (width - base) >= KC;
    const bool vec = full && ((width & 3) == 0);
    if (vec) {
      constexpr int kVecPerRow = KC / 4;
      for (int idx4 = threadIdx.x; idx4 < BT * kVecPerRow; idx4 += kNThreads) {
        const int ti = idx4 / kVecPerRow;
        const int col = (idx4 % kVecPerRow) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const long long tt = t0 + ti;
        if (tt < ntok) {
          v = *reinterpret_cast<const float4*>(xn + tt * width + base + col);
        }
        *reinterpret_cast<float4*>(&sh_x[ti][col]) = v;
      }
      for (int idx4 = threadIdx.x; idx4 < RT * kVecPerRow; idx4 += kNThreads) {
        const int ri = idx4 / kVecPerRow;
        const int col = (idx4 % kVecPerRow) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (wrow[ri] != nullptr) {
          v = *reinterpret_cast<const float4*>(wrow[ri] + base + col);
        }
        *reinterpret_cast<float4*>(&sh_w[ri][col]) = v;
      }
    } else {
      for (int idx = threadIdx.x; idx < BT * KC; idx += kNThreads) {
        const int ti = idx >> 8;
        const int col = idx & (KC - 1);
        const long long tt = t0 + ti;
        sh_x[ti][col] =
            (tt < ntok && base + col < width) ? xn[tt * width + base + col] : 0.0f;
      }
      for (int idx = threadIdx.x; idx < RT * KC; idx += kNThreads) {
        const int ri = idx >> 8;
        const int col = idx & (KC - 1);
        sh_w[ri][col] = (wrow[ri] != nullptr && base + col < width)
                            ? wrow[ri][base + col]
                            : 0.0f;
      }
    }
    __syncthreads();
    if (t_valid) {
      const float* sx = sh_x[warp];
      if (full) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int col = lane + 32 * k;
          const float xv = sx[col];
#pragma unroll
          for (int ri = 0; ri < RT; ++ri) p[ri][k] += sh_w[ri][col] * xv;
        }
      } else {
        const long long rem = width - base;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int col = lane + 32 * k;
          if ((long long)col < rem) {
            const float xv = sx[col];
#pragma unroll
            for (int ri = 0; ri < RT; ++ri) p[ri][k] += sh_w[ri][col] * xv;
          }
        }
      }
    }
    __syncthreads();
  }

  if (!t_valid) return;
#pragma unroll
  for (int ri = 0; ri < RT; ++ri) {
    const long long r = r0 + ri;
    if (r >= total_rows) continue;
    const float v0 = warp256_tree_sum(p[ri]);
    if (lane == 0) {
      const float v = v0 / (float)streams;
      if (r < lowrank) {
        lo[t * lowrank + r] = v / (1.0f + expf(-v));
      } else if (inject_out != nullptr) {
        inject_out[t * streams + (r - lowrank)] = 2.0f / (1.0f + expf(-v));
      }
    }
  }
}

// M11-3：融合 HC gate + mixed（低秩 <= 256 快路径，去 gate 中间张量）。
// 网格 hidden/8 个 block，每 warp 负责一个输出列 d 的全部 STREAMS 个通道行
// up[c*hidden+d, 0..lowrank)；权重槽位（每 lane 8 个 r = lane+32k）常驻寄存器跨 token 复用。
// 每 block 按 BTG=16 token 分块把 [BTG, 256] lo 一次装入 shared 复用；token 两两配对处理
// 以提高独立累加链的 ILP（两次 warp256_tree_sum 交错隐藏 shuffle 延迟）。
// 逐位一致：gate 点积沿用旧 SMALL 路径的单槽表达式 + warp256_tree_sum；mixed 的 c 累加与
// /streams 顺序与原 hc_mixed_kernel 相同（只有 lane 0 写回）。
template <int STREAMS, bool FULL256>
__global__ void __launch_bounds__(256) hc_gate_mixed_fused_kernel(
    const float* __restrict__ up, long long hidden, long long lowrank, long long ntok,
    const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed,
    int n_chunks) {
  constexpr int BTG = 16;
  constexpr int RL = 256;
  constexpr int kThreadsG = 256;
  const long long width = (long long)STREAMS * hidden;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const long long d = (long long)blockIdx.x * 8 + warp;
  __shared__ __align__(16) float sh_lo[BTG][RL];

  float wreg[STREAMS][8];
  if (d < hidden) {
#pragma unroll
    for (int c = 0; c < STREAMS; ++c) {
      const float* row = up + (c * hidden + d) * lowrank;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int r = lane + 32 * k;
        wreg[c][k] = (FULL256 || r < lowrank) ? row[r] : 0.0f;
      }
    }
  }

  const int chunk = static_cast<int>(blockIdx.y);
  for (long long t0 = (long long)chunk * BTG; t0 < ntok; t0 += (long long)n_chunks * BTG) {
    const long long nt = (ntok - t0 < BTG) ? (ntok - t0) : BTG;
    if (FULL256 && t0 + BTG <= ntok) {
      constexpr int kVecPerRow = RL / 4;
      for (int idx4 = tid; idx4 < BTG * kVecPerRow; idx4 += kThreadsG) {
        const int ti = idx4 / kVecPerRow;
        const int col = (idx4 % kVecPerRow) * 4;
        const float4 v = *reinterpret_cast<const float4*>(lo + (t0 + ti) * lowrank + col);
        *reinterpret_cast<float4*>(&sh_lo[ti][col]) = v;
      }
    } else {
      for (int idx = tid; idx < BTG * RL; idx += kThreadsG) {
        const int ti = idx >> 8;
        const int col = idx & (RL - 1);
        const long long t = t0 + ti;
        float v = 0.0f;
        if (t < ntok && (long long)col < lowrank) v = lo[t * lowrank + col];
        sh_lo[ti][col] = v;
      }
    }
    __syncthreads();
    if (d < hidden) {
      int ti = 0;
      for (; ti + 1 < nt; ti += 2) {
        const long long ta = t0 + ti;
        const long long tb = ta + 1;
        float acca = 0.0f;
        float accb = 0.0f;
#pragma unroll
        for (int c = 0; c < STREAMS; ++c) {
          float pa[8];
          float pb[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int r = lane + 32 * k;
            float va = 0.0f;
            float vb = 0.0f;
            if (FULL256 || r < lowrank) {
              va += wreg[c][k] * sh_lo[ti][r];
              vb += wreg[c][k] * sh_lo[ti + 1][r];
            }
            pa[k] = va;
            pb[k] = vb;
          }
          const float va0 = warp256_tree_sum(pa);
          const float vb0 = warp256_tree_sum(pb);
          const float ga = 1.0f / (1.0f + expf(-va0));
          const float gb = 1.0f / (1.0f + expf(-vb0));
          acca += ga * xn[ta * width + c * hidden + d];
          accb += gb * xn[tb * width + c * hidden + d];
        }
        if (lane == 0) {
          mixed[ta * hidden + d] = acca / (float)STREAMS;
          mixed[tb * hidden + d] = accb / (float)STREAMS;
        }
      }
      if (ti < nt) {
        const long long ta = t0 + ti;
        float acca = 0.0f;
#pragma unroll
        for (int c = 0; c < STREAMS; ++c) {
          float pa[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int r = lane + 32 * k;
            float va = 0.0f;
            if (FULL256 || r < lowrank) va += wreg[c][k] * sh_lo[ti][r];
            pa[k] = va;
          }
          const float va0 = warp256_tree_sum(pa);
          const float ga = 1.0f / (1.0f + expf(-va0));
          acca += ga * xn[ta * width + c * hidden + d];
        }
        if (lane == 0) mixed[ta * hidden + d] = acca / (float)STREAMS;
      }
    }
    __syncthreads();
  }
}

// M11-3：gate+mixed 融合的通用回退（lowrank > 256 或 streams > 4；非 shared float 路径）。
// 每 warp 一个 (t, d)，直接读全局 lo/权重，点积/归约顺序与旧 hc_gate_kernel 完全一致。
__global__ void hc_gate_mixed_generic_kernel(const float* __restrict__ up, long long streams,
                                             long long hidden, long long lowrank, long long ntok,
                                             const float* __restrict__ lo,
                                             const float* __restrict__ xn,
                                             float* __restrict__ mixed) {
  const long long tasks = ntok * hidden;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / hidden;
  const long long d = task % hidden;
  const long long width = streams * hidden;
  const float* lob = lo + t * lowrank;
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    const float* row = up + (c * hidden + d) * lowrank;
    float p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const long long tid = lane + 32 * k;
      float a = 0.0f;
      for (long long r = tid; r < lowrank; r += 256) a += row[r] * lob[r];
      p[k] = a;
    }
    const float v = warp256_tree_sum(p);
    const float g = 1.0f / (1.0f + expf(-v));
    if (lane == 0) acc += g * xn[t * width + c * hidden + d];
  }
  if (lane == 0) mixed[t * hidden + d] = acc / (float)streams;
}

// M29：hc_write_batch 2D float4 向量化版（grid=(ceil(hidden4/256), ntok)），
// 每线程仅加载一次 stacks[t] 与 y4[t, d4]，循环写回全部 streams 个槽位。
// M37：streams==4 时先并发发起全部 4 路 float4 load 提升 DRAM MLP，并使用 __ldg(inject)。
__global__ void hc_write_batch_vec4_kernel(const float* const* __restrict__ stacks,
                                           const float* __restrict__ y,
                                           const float* __restrict__ inject, long long streams,
                                           long long hidden4, long long ntok) {
  const long long t = (long long)blockIdx.y;
  const long long d4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (d4 >= hidden4 || t >= ntok) return;
  float4* stack_base = reinterpret_cast<float4*>(
      static_cast<std::uintptr_t>(__ldg(reinterpret_cast<const unsigned long long*>(&stacks[t]))));
  const float4 yv = __ldg(&reinterpret_cast<const float4*>(y)[t * hidden4 + d4]);
  const float* inj_row = inject + t * streams;
  if (streams == 4) {
    const float i0 = __ldg(&inj_row[0]);
    const float i1 = __ldg(&inj_row[1]);
    const float i2 = __ldg(&inj_row[2]);
    const float i3 = __ldg(&inj_row[3]);
    float4* dst0 = stack_base + d4;
    float4* dst1 = stack_base + hidden4 + d4;
    float4* dst2 = stack_base + 2 * hidden4 + d4;
    float4* dst3 = stack_base + 3 * hidden4 + d4;
    float4 s0 = *dst0;
    float4 s1 = *dst1;
    float4 s2 = *dst2;
    float4 s3 = *dst3;
    s0 = make_float4(fmaf(yv.x, i0, s0.x), fmaf(yv.y, i0, s0.y), fmaf(yv.z, i0, s0.z), fmaf(yv.w, i0, s0.w));
    s1 = make_float4(fmaf(yv.x, i1, s1.x), fmaf(yv.y, i1, s1.y), fmaf(yv.z, i1, s1.z), fmaf(yv.w, i1, s1.w));
    s2 = make_float4(fmaf(yv.x, i2, s2.x), fmaf(yv.y, i2, s2.y), fmaf(yv.z, i2, s2.z), fmaf(yv.w, i2, s2.w));
    s3 = make_float4(fmaf(yv.x, i3, s3.x), fmaf(yv.y, i3, s3.y), fmaf(yv.z, i3, s3.z), fmaf(yv.w, i3, s3.w));
    *dst0 = s0;
    *dst1 = s1;
    *dst2 = s2;
    *dst3 = s3;
    return;
  }
  for (long long c = 0; c < streams; ++c) {
    const float inj = __ldg(&inj_row[c]);
    float4* dst = stack_base + c * hidden4 + d4;
    float4 sv = *dst;
    sv.x = fmaf(yv.x, inj, sv.x);
    sv.y = fmaf(yv.y, inj, sv.y);
    sv.z = fmaf(yv.z, inj, sv.z);
    sv.w = fmaf(yv.w, inj, sv.w);
    *dst = sv;
  }
}

__global__ void hc_write_batch_kernel(const float* const* __restrict__ stacks,
                                      const float* __restrict__ y, const float* __restrict__ inject,
                                      long long streams, long long hidden, long long ntok) {
  const long long per_tok = streams * hidden;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ntok * per_tok) return;
  const long long t = idx / per_tok;
  const long long in_tok = idx - t * per_tok;
  const long long c = in_tok / hidden;
  const long long d = in_tok - c * hidden;
  float* stack = const_cast<float*>(stacks[t]);
  stack[in_tok] += y[t * hidden + d] * inject[t * streams + c];
}

// ---------------------------------------------------------------------------
// GDN 批处理
// ---------------------------------------------------------------------------

// M29：2D 并行因果 depthwise conv1d + SiLU（grid=(ceil(conv_ch/256), ceil(ntok/TILE_T))），
// 仅读 hist 不写回；权重 w 与 bias 常驻寄存器，滑动窗口寄存器复用。
template <int TILE_T>
__global__ void gdn_conv_silu_batch_2d_kernel(const float* __restrict__ qkvz,
                                              long long qkvz_stride,
                                              const float* __restrict__ hist,
                                              const float* __restrict__ w,
                                              const float* __restrict__ bias, long long conv_ch,
                                              long long K, long long ntok,
                                              float* __restrict__ conv_out,
                                              long long conv_out_stride) {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_ch) return;
  const long long t0 = (long long)blockIdx.y * TILE_T;
  const long long t_end = (t0 + TILE_T < ntok) ? (t0 + TILE_T) : ntok;
  if (t0 >= ntok) return;

  const float b = (bias != nullptr) ? bias[c] : 0.0f;
  const float* wc = w + c * K;
  if (K <= 8) {
    float wr[8];
    float xr[8];
    for (long long j = 0; j < K; ++j) wr[j] = wc[j];
    // 预填充窗口：t0 - (K-1) .. t0 - 1
    for (long long j = 0; j + 1 < K; ++j) {
      const long long src_t = t0 + j - (K - 1);
      if (src_t < 0) {
        xr[j] = hist[(src_t + (K - 1)) * conv_ch + c];
      } else {
        xr[j] = qkvz[src_t * qkvz_stride + c];
      }
    }
    for (long long t = t0; t < t_end; ++t) {
      const float xcur = qkvz[t * qkvz_stride + c];
      xr[K - 1] = xcur;
      float acc = b;
      for (long long j = 0; j < K; ++j) acc += wr[j] * xr[j];
      conv_out[t * conv_out_stride + c] = acc / (1.0f + expf(-acc));
      for (long long j = 0; j + 1 < K; ++j) xr[j] = xr[j + 1];
    }
  } else {
    for (long long t = t0; t < t_end; ++t) {
      float acc = b;
      for (long long j = 0; j < K; ++j) {
        const long long src_t = t + j - (K - 1);
        const float xval = (src_t < 0) ? hist[(src_t + (K - 1)) * conv_ch + c]
                                       : qkvz[src_t * qkvz_stride + c];
        acc += wc[j] * xval;
      }
      conv_out[t * conv_out_stride + c] = acc / (1.0f + expf(-acc));
    }
  }
}

__global__ void gdn_conv_hist_update_kernel(const float* __restrict__ qkvz, long long qkvz_stride,
                                            float* __restrict__ hist, long long conv_ch,
                                            long long K, long long ntok) {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_ch || K <= 1) return;
  const long long keep = K - 1;
  if (ntok >= keep) {
    for (long long j = 0; j < keep; ++j) {
      hist[j * conv_ch + c] = qkvz[(ntok - keep + j) * qkvz_stride + c];
    }
  } else {
    for (long long j = 0; j < keep; ++j) {
      const long long src = j + ntok;
      hist[j * conv_ch + c] = (src < keep) ? hist[src * conv_ch + c]
                                           : qkvz[(src - keep) * qkvz_stride + c];
    }
  }
}

__global__ void gdn_conv_silu_batch_kernel(const float* __restrict__ qkvz, long long qkvz_stride,
                                           float* __restrict__ hist, const float* __restrict__ w,
                                           const float* __restrict__ bias, long long conv_ch,
                                           long long K, long long ntok,
                                           float* __restrict__ conv_out,
                                           long long conv_out_stride) {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_ch) return;
  for (long long t = 0; t < ntok; ++t) {
    const float* cur = qkvz + t * qkvz_stride;
    float acc = (bias != nullptr) ? bias[c] : 0.0f;
    for (long long j = 0; j < K; ++j) {
      const float xval = (j + 1 < K) ? hist[j * conv_ch + c] : cur[c];
      acc += w[c * K + j] * xval;
    }
    conv_out[t * conv_out_stride + c] = acc / (1.0f + expf(-acc));
    // 历史移位（与原 gdn_hist_shift_kernel 逐 token 相同的升序 j 写回顺序）。
    for (long long j = 0; j + 1 < K; ++j) {
      hist[j * conv_ch + c] = (j + 2 < K) ? hist[(j + 1) * conv_ch + c] : cur[c];
    }
  }
}

__global__ void gdn_gate_batch_kernel(const float* __restrict__ ba,
                                      const float* __restrict__ a_log,
                                      const float* __restrict__ dt_bias, long long v_heads,
                                      long long ntok, float* __restrict__ alpha_out,
                                      float* __restrict__ beta_out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ntok * v_heads) return;
  const long long t = idx / v_heads;
  const long long hv = idx % v_heads;
  const float* bar = ba + t * 2 * v_heads;
  beta_out[t * v_heads + hv] = 1.0f / (1.0f + expf(-bar[hv]));
  const float alpha_logit = bar[v_heads + hv] + (dt_bias != nullptr ? dt_bias[hv] : 0.0f);
  const float sp = (alpha_logit > 20.0f) ? alpha_logit : log1pf(expf(alpha_logit));
  const float log_g = -expf(a_log[hv]) * sp;
  alpha_out[t * v_heads + hv] = expf(log_g);
}

__global__ void l2norm_scaled_batch_kernel(float* __restrict__ base, long long token_stride,
                                           long long offset, long long rows, long long cols,
                                           float eps, float scale, long long ntok) {
  const long long tasks = ntok * rows;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / rows;
  const long long r = task % rows;
  float* vr = base + t * token_stride + offset + r * cols;
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    float sum = 0.0f;
    for (long long i = tid; i < cols; i += 256) {
      const float tv = vr[i];
      sum += tv * tv;
    }
    p[k] = sum;
  }
  const float red0 = warp_bcast0(warp256_tree_sum(p));
  const float inv = scale / sqrtf(red0 + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    for (long long i = tid; i < cols; i += 256) vr[i] *= inv;
  }
}

__global__ void expand_heads_batch_kernel(const float* __restrict__ src, long long token_stride,
                                          long long src_offset, long long src_heads,
                                          long long dst_heads, long long head_dim, long long ntok,
                                          float* __restrict__ dst) {
  const long long per_tok = dst_heads * head_dim;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ntok * per_tok) return;
  const long long t = idx / per_tok;
  const long long rem = idx - t * per_tok;
  const long long dst_h = rem / head_dim;
  const long long d = rem % head_dim;
  const long long group = dst_heads / src_heads;
  const long long src_h = dst_h / group;
  dst[t * per_tok + rem] =
      src[t * token_stride + src_offset + src_h * head_dim + d];
}

// hd_k 编译期特化（寄存器驻留 S[HDK]，跨 token 顺序递推；逐 token 算术与旧 kernel 相同）。
// M11-4：直接按 group 索引 q/k（hk = hv / (v_heads / k_heads)），等价于旧 expand_heads 物化；
// q_t/k_{t+1} 先经 shared 广播（float4 LDS）复用，S_t 同时服务 o_t = S_t·q_t 与
// pred_{t+1} = S_t·k_{t+1} 两条独立顺序链（每个累加/更新仍按 dk 升序逐项 fma，逐位一致）。
template <int HDK>
__global__ void gdn_state_reg_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, long long v_offset,
                                     long long q_stride, long long k_stride, long long v_stride,
                                     long long k_heads,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ beta, float* __restrict__ ssm,
                                     long long v_heads, long long hd_v, long long ntok,
                                     int tiled_v, float* __restrict__ out, long long out_stride) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));
  const float* __restrict__ qbase = q + hk * HDK;
  const float* __restrict__ kbase = k + hk * HDK;
  float* S = ssm + hv * hd_v * HDK + dv * HDK;
  __shared__ __align__(16) float qsh[HDK];
  __shared__ __align__(16) float ksh[HDK];
  float sreg[HDK];
#pragma unroll
  for (int dk = 0; dk < HDK; ++dk) sreg[dk] = S[dk];
  const int nthr = (int)blockDim.x;
  // token 0：pred_0 / delta_0 / val_0（S_0 更新入 sreg）。
  for (int i = (int)dv; i < HDK; i += nthr) ksh[i] = kbase[i];
  __syncthreads();
  {
    const float a0 = alpha[hv];
    const float b0 = beta[hv];
    // 显式舍入模式固定为旧 kernel 编译结果：pred=FFMA(s,k,pred)、
    // delta=FMUL(b, FFMA(pred,-a,v))、val=FFMA(a,s, FMUL(delta,k))（逐位一致的关键）。
    float pred = 0.0f;
#pragma unroll
    for (int d4 = 0; d4 < HDK / 4; ++d4) {
      const float4 kv = *reinterpret_cast<const float4*>(ksh + 4 * d4);
      pred = __fmaf_rn(sreg[4 * d4 + 0], kv.x, pred);
      pred = __fmaf_rn(sreg[4 * d4 + 1], kv.y, pred);
      pred = __fmaf_rn(sreg[4 * d4 + 2], kv.z, pred);
      pred = __fmaf_rn(sreg[4 * d4 + 3], kv.w, pred);
    }
    const float v0 = v[v_offset + hv * hd_v + dv];
    const float delta = __fmul_rn(b0, __fmaf_rn(pred, -a0, v0));
#pragma unroll
    for (int d4 = 0; d4 < HDK / 4; ++d4) {
      const float4 kv = *reinterpret_cast<const float4*>(ksh + 4 * d4);
      sreg[4 * d4 + 0] = __fmaf_rn(a0, sreg[4 * d4 + 0], __fmul_rn(delta, kv.x));
      sreg[4 * d4 + 1] = __fmaf_rn(a0, sreg[4 * d4 + 1], __fmul_rn(delta, kv.y));
      sreg[4 * d4 + 2] = __fmaf_rn(a0, sreg[4 * d4 + 2], __fmul_rn(delta, kv.z));
      sreg[4 * d4 + 3] = __fmaf_rn(a0, sreg[4 * d4 + 3], __fmul_rn(delta, kv.w));
    }
  }
  __syncthreads();
  for (long long t = 0; t < ntok; ++t) {
    const long long t1 = t + 1;
    const bool has_next = t1 < ntok;
    const float* __restrict__ qt = qbase + t * q_stride;
    for (int i = (int)dv; i < HDK; i += nthr) qsh[i] = qt[i];
    if (has_next) {
      const float* __restrict__ kt = kbase + t1 * k_stride;
      for (int i = (int)dv; i < HDK; i += nthr) ksh[i] = kt[i];
    }
    __syncthreads();
    float o = 0.0f;
    if (has_next) {
      float predn = 0.0f;
#pragma unroll
      for (int d4 = 0; d4 < HDK / 4; ++d4) {
        const float4 qv = *reinterpret_cast<const float4*>(qsh + 4 * d4);
        const float4 kv = *reinterpret_cast<const float4*>(ksh + 4 * d4);
        o = __fmaf_rn(sreg[4 * d4 + 0], qv.x, o);
        predn = __fmaf_rn(sreg[4 * d4 + 0], kv.x, predn);
        o = __fmaf_rn(sreg[4 * d4 + 1], qv.y, o);
        predn = __fmaf_rn(sreg[4 * d4 + 1], kv.y, predn);
        o = __fmaf_rn(sreg[4 * d4 + 2], qv.z, o);
        predn = __fmaf_rn(sreg[4 * d4 + 2], kv.z, predn);
        o = __fmaf_rn(sreg[4 * d4 + 3], qv.w, o);
        predn = __fmaf_rn(sreg[4 * d4 + 3], kv.w, predn);
      }
      out[t * out_stride + hv * hd_v + dv] = o;
      const float an = alpha[t1 * v_heads + hv];
      const float bn = beta[t1 * v_heads + hv];
      const float vn = v[t1 * v_stride + v_offset + hv * hd_v + dv];
      const float delta = __fmul_rn(bn, __fmaf_rn(predn, -an, vn));
#pragma unroll
      for (int d4 = 0; d4 < HDK / 4; ++d4) {
        const float4 kv = *reinterpret_cast<const float4*>(ksh + 4 * d4);
        sreg[4 * d4 + 0] = __fmaf_rn(an, sreg[4 * d4 + 0], __fmul_rn(delta, kv.x));
        sreg[4 * d4 + 1] = __fmaf_rn(an, sreg[4 * d4 + 1], __fmul_rn(delta, kv.y));
        sreg[4 * d4 + 2] = __fmaf_rn(an, sreg[4 * d4 + 2], __fmul_rn(delta, kv.z));
        sreg[4 * d4 + 3] = __fmaf_rn(an, sreg[4 * d4 + 3], __fmul_rn(delta, kv.w));
      }
    } else {
#pragma unroll
      for (int d4 = 0; d4 < HDK / 4; ++d4) {
        const float4 qv = *reinterpret_cast<const float4*>(qsh + 4 * d4);
        o = __fmaf_rn(sreg[4 * d4 + 0], qv.x, o);
        o = __fmaf_rn(sreg[4 * d4 + 1], qv.y, o);
        o = __fmaf_rn(sreg[4 * d4 + 2], qv.z, o);
        o = __fmaf_rn(sreg[4 * d4 + 3], qv.w, o);
      }
      out[t * out_stride + hv * hd_v + dv] = o;
    }
    __syncthreads();
  }
#pragma unroll
  for (int dk = 0; dk < HDK; ++dk) S[dk] = sreg[dk];
}

__global__ void gdn_state_gen_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, long long v_offset,
                                     long long q_stride, long long k_stride, long long v_stride,
                                     long long k_heads,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ beta, float* __restrict__ ssm,
                                     long long v_heads, long long hd_v, long long hd_k,
                                     long long ntok, int tiled_v, float* __restrict__ out,
                                     long long out_stride) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));
  const float* qbase = q + hk * hd_k;
  const float* kbase = k + hk * hd_k;
  float* S = ssm + hv * hd_v * hd_k;
  for (long long t = 0; t < ntok; ++t) {
    const float* qh = qbase + t * q_stride;
    const float* kh = kbase + t * k_stride;
    const float* vh = v + t * v_stride + v_offset + hv * hd_v;
    const float a = alpha[t * v_heads + hv];
    const float b = beta[t * v_heads + hv];
    float pred = 0.0f;
    for (long long dk = 0; dk < hd_k; ++dk) pred += S[dv * hd_k + dk] * kh[dk];
    const float delta = b * (vh[dv] - a * pred);
    float o = 0.0f;
    for (long long dk = 0; dk < hd_k; ++dk) {
      const float val = a * S[dv * hd_k + dk] + delta * kh[dk];
      S[dv * hd_k + dk] = val;
      o += val * qh[dk];
    }
    out[t * out_stride + hv * hd_v + dv] = o;
  }
}

// ---- M20-2: GDN Chunkwise Parallel WY-Representation (C=32, HDK=128, HDV=128) ----
// 将 1900 步串行递推拆为 60 块（每块 32 token）：
//   Kernel 1 (gdn_chunk_wy_kernel): 跨所有 (chunk, hv) 完全并行（60×8=480 blocks），
//     计算 M = tril(beta*Gamma*(K@K^T))、原地前代求逆 A = (I+M)^{-1}、WY 矩阵 W/U 及块内 QK。
//   Kernel 2 (gdn_chunk_scan_kernel): 跨 (hv, dv_tile) 并行（8×8=64 blocks 满载 56 SM），
//     每线程寄存器常驻 S[dv][16]，仅步进 n_chunks=60 次，全程 FP32 保持长上下文数值精度。
struct GdnChunkCtx {
  std::mutex mu;
  int dev = -1;
  float* d_w = nullptr;
  std::size_t w_cap = 0;
  float* d_u = nullptr;
  std::size_t u_cap = 0;
  float* d_qk = nullptr;
  std::size_t qk_cap = 0;
  float* d_g = nullptr;
  std::size_t g_cap = 0;

  void ensure_dev(int d) {
    if (dev != d) {
      if (d_w) cudaFree(d_w);
      if (d_u) cudaFree(d_u);
      if (d_qk) cudaFree(d_qk);
      if (d_g) cudaFree(d_g);
      d_w = d_u = d_qk = d_g = nullptr;
      w_cap = u_cap = qk_cap = g_cap = 0;
      dev = d;
    }
  }

  static float* ensure_f32(float*& ptr, std::size_t& cap, std::size_t need, const char* tag) {
    if (need > cap) {
      if (ptr) cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
      ck(cudaMalloc(&ptr, need * sizeof(float)), tag);
      cap = need;
    }
    return ptr;
  }

  ~GdnChunkCtx() {
    if (d_w) cudaFree(d_w);
    if (d_u) cudaFree(d_u);
    if (d_qk) cudaFree(d_qk);
    if (d_g) cudaFree(d_g);
  }
};

GdnChunkCtx& gdn_chunk_ctx() {
  thread_local GdnChunkCtx ctx;
  return ctx;
}

bool prefill_gdn_chunk_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("PT10_PREFILL_GDN_CHUNK");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return enabled;
}

__global__ __launch_bounds__(128) void gdn_chunk_wy_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    long long v_offset, long long q_stride, long long k_stride, long long v_stride,
    long long k_heads, const float* __restrict__ alpha, const float* __restrict__ beta,
    long long v_heads, long long ntok, long long n_chunks, int tiled_v,
    float* __restrict__ d_w, float* __restrict__ d_u, float* __restrict__ d_qk,
    float* __restrict__ d_g) {
  constexpr int kC = 32;
  constexpr int kD = 128;
  __shared__ __align__(16) float sh_k[kC][kD];
  __shared__ __align__(16) float sh_qv[kC][kD];
  __shared__ __align__(16) float sh_a[kC][kC];
  __shared__ float sh_g[kC];
  __shared__ float sh_beta[kC];
  __shared__ float sh_beta_expg[kC];  // M39-C: 预计算 beta[m] * exp(G[m])，消除 4,064 次冗余 expf

  const long long c = (long long)blockIdx.x;
  const long long hv = (long long)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const long long t0 = c * kC;
  const int L = (t0 + kC <= ntok) ? kC : (int)(ntok - t0);
  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));

  // 1. M39-C: float4 合并加载 K 和 Q 到 shared memory，同时加载 alpha/beta
  const int r_ld = tid >> 5;
  const int c4_ld = (tid & 31) * 4;
  for (int rb = 0; rb < L; rb += 4) {
    const int i = rb + r_ld;
    if (i < L) {
      *reinterpret_cast<float4*>(&sh_k[i][c4_ld]) =
          *reinterpret_cast<const float4*>(k + (t0 + i) * k_stride + hk * kD + c4_ld);
      *reinterpret_cast<float4*>(&sh_qv[i][c4_ld]) =
          *reinterpret_cast<const float4*>(q + (t0 + i) * q_stride + hk * kD + c4_ld);
    }
  }
  if (tid < L) {
    const float a = alpha[(t0 + tid) * v_heads + hv];
    sh_g[tid] = logf(fmaxf(a, 1e-30f));
    sh_beta[tid] = beta[(t0 + tid) * v_heads + hv];
  }
  __syncthreads();

  // 2. 块内累计对数衰减 G[i] = sum_{m=0..i} log(alpha[m])
  if (tid == 0) {
    float acc = 0.0f;
    for (int i = 0; i < L; ++i) {
      acc += sh_g[i];
      sh_g[i] = acc;
    }
  }
  __syncthreads();
  if (tid < L) {
    const float gm = sh_g[tid];
    d_g[hv * ntok + t0 + tid] = gm;
    sh_beta_expg[tid] = sh_beta[tid] * __expf(gm);
  }

  // 3. 并行计算严格下三角 M[i][j] 与因果 QK[i][j]（1024 对 / 128 线程 = 8 对/线程）
  float* __restrict__ qk_out = d_qk + (hv * n_chunks + c) * (kC * kC);
#pragma unroll
  for (int idx = tid; idx < kC * kC; idx += 128) {
    const int i = idx >> 5;
    const int j = idx & 31;
    if (i < L && j <= i) {
      const float decay = __expf(sh_g[i] - sh_g[j]);
      float qk_dot = 0.0f;
      float kk_dot = 0.0f;
      const float4* __restrict__ qi4 = reinterpret_cast<const float4*>(sh_qv[i]);
      const float4* __restrict__ ki4 = reinterpret_cast<const float4*>(sh_k[i]);
      const float4* __restrict__ kj4 = reinterpret_cast<const float4*>(sh_k[j]);
#pragma unroll
      for (int d4 = 0; d4 < kD / 4; ++d4) {
        const float4 qv4 = qi4[d4];
        const float4 kvj = kj4[d4];
        qk_dot = __fmaf_rn(qv4.x, kvj.x, qk_dot);
        qk_dot = __fmaf_rn(qv4.y, kvj.y, qk_dot);
        qk_dot = __fmaf_rn(qv4.z, kvj.z, qk_dot);
        qk_dot = __fmaf_rn(qv4.w, kvj.w, qk_dot);
        if (i > j) {
          const float4 kvi = ki4[d4];
          kk_dot = __fmaf_rn(kvi.x, kvj.x, kk_dot);
          kk_dot = __fmaf_rn(kvi.y, kvj.y, kk_dot);
          kk_dot = __fmaf_rn(kvi.z, kvj.z, kk_dot);
          kk_dot = __fmaf_rn(kvi.w, kvj.w, kk_dot);
        }
      }
      qk_out[idx] = decay * qk_dot;
      sh_a[i][j] = (i > j) ? (sh_beta[i] * decay * kk_dot) : 0.0f;
    } else {
      qk_out[idx] = 0.0f;
      sh_a[i][j] = 0.0f;
    }
  }
  __syncthreads();

  // 4. 单 warp 原地前代求逆 A = (I + M)^{-1}
  if (tid < 32) {
    if (tid < L) sh_a[tid][tid] = 1.0f;
    __syncwarp();
    for (int i = 1; i < L; ++i) {
      float sum = 0.0f;
      if (tid < i) {
        for (int m = tid; m < i; ++m) {
          sum = __fmaf_rn(sh_a[i][m], sh_a[m][tid], sum);
        }
      }
      __syncwarp();
      if (tid < i) sh_a[i][tid] = -sum;
      __syncwarp();
    }
  }
  __syncthreads();

  // 5. 计算 W = A @ (beta * exp(G) * K) 与 U = A @ (beta * V)（复用预计算 sh_beta_expg）
  for (int m = 0; m < L; ++m) {
    sh_k[m][tid] *= sh_beta_expg[m];
    sh_qv[m][tid] = v[(t0 + m) * v_stride + v_offset + hv * kD + tid] * sh_beta[m];
  }
  for (int i = 0; i < L; ++i) {
    float w_val = 0.0f;
    float u_val = 0.0f;
    for (int m = 0; m <= i; ++m) {
      const float aim = sh_a[i][m];
      w_val = __fmaf_rn(aim, sh_k[m][tid], w_val);
      u_val = __fmaf_rn(aim, sh_qv[m][tid], u_val);
    }
    d_w[(hv * ntok + t0 + i) * kD + tid] = w_val;
    d_u[(hv * ntok + t0 + i) * kD + tid] = u_val;
  }
}

__device__ __forceinline__ std::uint32_t gdn_pack_h2(__half lo, __half hi) {
  __half2 h2 = __halves2half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h2);
}

__device__ __forceinline__ void gdn_mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3, std::uint32_t a0, std::uint32_t a1,
    std::uint32_t b0, float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  (void)a0;
  (void)a1;
  (void)b0;
  d0 = c0;
  d1 = c1;
  d2 = c2;
  d3 = c3;
#endif
}

__global__ __launch_bounds__(128) void gdn_chunk_scan_kernel(
    const float* __restrict__ q, const float* __restrict__ k, long long q_stride,
    long long k_stride, long long k_heads, const float* __restrict__ d_w,
    const float* __restrict__ d_u, const float* __restrict__ d_qk,
    const float* __restrict__ d_g, float* __restrict__ ssm, long long v_heads,
    long long ntok, long long n_chunks, int tiled_v, float* __restrict__ out,
    long long out_stride) {
  constexpr int kC = 32;
  constexpr int kD = 128;
  constexpr int kMatLdm = kD + 8;  // 136 (half)
  constexpr int kQkLdm = kC + 8;   // 40 (half)
  __shared__ __align__(16) __half sh_mat[kC * kMatLdm];
  __shared__ __align__(16) __half sh_qk[kC * kQkLdm];
  __shared__ __align__(16) __half sh_delta[kC][16];
  __shared__ __align__(16) float sh_red[4][16][kC];
  __shared__ float sh_g[kC];
  __shared__ float sh_exp_g[kC];
  __shared__ float sh_exp_k[kC];

  const long long hv = (long long)blockIdx.x;
  const int dv_tile = (int)blockIdx.y;  // 0..7
  const int tid = (int)threadIdx.x;     // 0..127
  const int warp = tid >> 5;            // 0..3 (每 warp 负责 32 维 dk)
  const int lane = tid & 31;
  const int gid = lane >> 2;            // 0..7
  const int tid_g = lane & 3;           // 0..3
  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));

  // 加载 S[dv_tile*16 .. +15][warp*32 .. +31] 到 FP32 寄存器 (m16n8 布局: 4 个 16×8 块)
  const int dv0 = dv_tile * 16 + gid;
  const int dv1 = dv0 + 8;
  float* __restrict__ s_ptr0 = ssm + hv * (kD * kD) + dv0 * kD + warp * 32;
  float* __restrict__ s_ptr1 = ssm + hv * (kD * kD) + dv1 * kD + warp * 32;
  float s_reg[4][4];
#pragma unroll
  for (int nk = 0; nk < 4; ++nk) {
    const int c = nk * 8 + 2 * tid_g;
    const float2 f0 = *reinterpret_cast<const float2*>(s_ptr0 + c);
    const float2 f1 = *reinterpret_cast<const float2*>(s_ptr1 + c);
    s_reg[nk][0] = f0.x;
    s_reg[nk][1] = f0.y;
    s_reg[nk][2] = f1.x;
    s_reg[nk][3] = f1.y;
  }

  for (long long c = 0; c < n_chunks; ++c) {
    const long long t0 = c * kC;
    const int L = (t0 + kC <= ntok) ? kC : (int)(ntok - t0);

    // 1. 加载 G[0..L-1]（一次预计算 exp(G) 与 exp(G[L-1]-G)，消除 128× 冗余 expf）与 W[0..L-1][0..127]
    if (tid < L) sh_g[tid] = d_g[hv * ntok + t0 + tid];
    const int r_w = tid >> 5;       // 0..3
    const int c4_w = (tid & 31) * 4;
    for (int rb = 0; rb < kC; rb += 4) {
      const int i = rb + r_w;
      uint2* dst = reinterpret_cast<uint2*>(sh_mat + i * kMatLdm + c4_w);
      if (i < L) {
        const float4 v = *reinterpret_cast<const float4*>(d_w + (hv * ntok + t0 + i) * kD + c4_w);
        const __half2 h01 = __floats2half2_rn(v.x, v.y);
        const __half2 h23 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const unsigned int*>(&h01);
        u.y = *reinterpret_cast<const unsigned int*>(&h23);
        *dst = u;
      } else {
        *dst = make_uint2(0u, 0u);
      }
    }
    __syncthreads();
    if (tid < L) {
      const float gi = sh_g[tid];
      sh_exp_g[tid] = __expf(gi);
      sh_exp_k[tid] = __expf(sh_g[L - 1] - gi);
    }

    // 2. Tensor Core: WS[16, 32] = S[16, 32] @ W^T[32, 32] (每 warp 累加其 32 维 dk)
    float ws[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      ws[ni][0] = ws[ni][1] = ws[ni][2] = ws[ni][3] = 0.0f;
    }
#pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      const std::uint32_t a0 = gdn_pack_h2(__float2half(s_reg[nk][0]), __float2half(s_reg[nk][1]));
      const std::uint32_t a1 = gdn_pack_h2(__float2half(s_reg[nk][2]), __float2half(s_reg[nk][3]));
      const int k_off = warp * 32 + nk * 8 + 2 * tid_g;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_i = ni * 8 + gid;
        const std::uint32_t b0 =
            *reinterpret_cast<const std::uint32_t*>(sh_mat + r_i * kMatLdm + k_off);
        gdn_mma_m16n8k8(ws[ni][0], ws[ni][1], ws[ni][2], ws[ni][3], a0, a1, b0,
                        ws[ni][0], ws[ni][1], ws[ni][2], ws[ni][3]);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = ni * 8 + 2 * tid_g;
      sh_red[warp][gid][col] = ws[ni][0];
      sh_red[warp][gid][col + 1] = ws[ni][1];
      sh_red[warp][gid + 8][col] = ws[ni][2];
      sh_red[warp][gid + 8][col + 1] = ws[ni][3];
    }
    __syncthreads();

    // 规约 4 warp → sh_delta[i][dv_loc] = half(U[i][dv] - sum_w sh_red[w][dv_loc][i])
    for (int idx = tid; idx < 16 * kC; idx += 128) {
      const int dl = idx >> 5;
      const int i = idx & 31;
      if (i < L) {
        const float sum = sh_red[0][dl][i] + sh_red[1][dl][i] +
                          sh_red[2][dl][i] + sh_red[3][dl][i];
        const float u_val = d_u[(hv * ntok + t0 + i) * kD + dv_tile * 16 + dl];
        sh_delta[i][dl] = __float2half(u_val - sum);
      } else {
        sh_delta[i][dl] = __float2half(0.0f);
      }
    }

    // 3. 向量化加载 Q_scaled[i] = sh_exp_g[i] * Q[i] 到 sh_mat 及 QK[c] 到 sh_qk
    const float4* __restrict__ qk_src4 =
        reinterpret_cast<const float4*>(d_qk + (hv * n_chunks + c) * (kC * kC));
#pragma unroll
    for (int idx4 = tid; idx4 < (kC * kC) / 4; idx4 += 128) {
      const int idx = idx4 * 4;
      const float4 v = qk_src4[idx4];
      const __half2 h01 = __floats2half2_rn(v.x, v.y);
      const __half2 h23 = __floats2half2_rn(v.z, v.w);
      uint2 u;
      u.x = *reinterpret_cast<const unsigned int*>(&h01);
      u.y = *reinterpret_cast<const unsigned int*>(&h23);
      *reinterpret_cast<uint2*>(sh_qk + (idx >> 5) * kQkLdm + (idx & 31)) = u;
    }
    if ((q_stride & 3) == 0) {
      for (int rb = 0; rb < kC; rb += 4) {
        const int i = rb + r_w;
        uint2* dst = reinterpret_cast<uint2*>(sh_mat + i * kMatLdm + c4_w);
        if (i < L) {
          const float gi = sh_exp_g[i];
          const float4 v =
              *reinterpret_cast<const float4*>(q + (t0 + i) * q_stride + hk * kD + c4_w);
          const __half2 h01 = __floats2half2_rn(v.x * gi, v.y * gi);
          const __half2 h23 = __floats2half2_rn(v.z * gi, v.w * gi);
          uint2 u;
          u.x = *reinterpret_cast<const unsigned int*>(&h01);
          u.y = *reinterpret_cast<const unsigned int*>(&h23);
          *dst = u;
        } else {
          *dst = make_uint2(0u, 0u);
        }
      }
    } else {
      for (int i = 0; i < kC; ++i) {
        if (i < L) {
          const float gi = sh_exp_g[i];
          sh_mat[i * kMatLdm + tid] = __float2half(q[(t0 + i) * q_stride + hk * kD + tid] * gi);
        } else {
          sh_mat[i * kMatLdm + tid] = __float2half(0.0f);
        }
      }
    }
    __syncthreads();

    // 4. Tensor Core: O[16, 32] = S @ Q_scaled^T + Delta^T @ QK^T（块内项按 warp 分摊 K=8）
    float o_acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;
    }
#pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      const std::uint32_t a0 = gdn_pack_h2(__float2half(s_reg[nk][0]), __float2half(s_reg[nk][1]));
      const std::uint32_t a1 = gdn_pack_h2(__float2half(s_reg[nk][2]), __float2half(s_reg[nk][3]));
      const int k_off = warp * 32 + nk * 8 + 2 * tid_g;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_i = ni * 8 + gid;
        const std::uint32_t b0 =
            *reinterpret_cast<const std::uint32_t*>(sh_mat + r_i * kMatLdm + k_off);
        gdn_mma_m16n8k8(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3], a0, a1, b0,
                        o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
      }
    }
    // 块内项: Delta^T[16, 8] (j = warp*8 .. +7) @ QK^T[8, 32]
    {
      const int j0 = warp * 8 + 2 * tid_g;
      const int j1 = j0 + 1;
      const std::uint32_t da0 = gdn_pack_h2(sh_delta[j0][gid], sh_delta[j1][gid]);
      const std::uint32_t da1 = gdn_pack_h2(sh_delta[j0][gid + 8], sh_delta[j1][gid + 8]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_i = ni * 8 + gid;
        const std::uint32_t qb0 =
            *reinterpret_cast<const std::uint32_t*>(sh_qk + r_i * kQkLdm + j0);
        gdn_mma_m16n8k8(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3], da0, da1, qb0,
                        o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = ni * 8 + 2 * tid_g;
      sh_red[warp][gid][col] = o_acc[ni][0];
      sh_red[warp][gid][col + 1] = o_acc[ni][1];
      sh_red[warp][gid + 8][col] = o_acc[ni][2];
      sh_red[warp][gid + 8][col + 1] = o_acc[ni][3];
    }
    __syncthreads();

    // 写出 O[i][dv]
    for (int idx = tid; idx < 16 * kC; idx += 128) {
      const int dl = idx >> 5;
      const int i = idx & 31;
      if (i < L) {
        const float sum = sh_red[0][dl][i] + sh_red[1][dl][i] +
                          sh_red[2][dl][i] + sh_red[3][dl][i];
        out[(t0 + i) * out_stride + hv * kD + dv_tile * 16 + dl] = sum;
      }
    }

    // 5. 向量化加载 K_scaled[i] = sh_exp_k[i] * K[i] 到 sh_mat
    const float g_last = sh_g[L - 1];
    if ((k_stride & 3) == 0) {
      for (int rb = 0; rb < kC; rb += 4) {
        const int i = rb + r_w;
        uint2* dst = reinterpret_cast<uint2*>(sh_mat + i * kMatLdm + c4_w);
        if (i < L) {
          const float sc = sh_exp_k[i];
          const float4 v =
              *reinterpret_cast<const float4*>(k + (t0 + i) * k_stride + hk * kD + c4_w);
          const __half2 h01 = __floats2half2_rn(v.x * sc, v.y * sc);
          const __half2 h23 = __floats2half2_rn(v.z * sc, v.w * sc);
          uint2 u;
          u.x = *reinterpret_cast<const unsigned int*>(&h01);
          u.y = *reinterpret_cast<const unsigned int*>(&h23);
          *dst = u;
        } else {
          *dst = make_uint2(0u, 0u);
        }
      }
    } else {
      for (int i = 0; i < kC; ++i) {
        if (i < L) {
          const float sc = sh_exp_k[i];
          sh_mat[i * kMatLdm + tid] = __float2half(k[(t0 + i) * k_stride + hk * kD + tid] * sc);
        } else {
          sh_mat[i * kMatLdm + tid] = __float2half(0.0f);
        }
      }
    }
    __syncthreads();

    // 6. Tensor Core 块尾状态更新: S = exp(G[L-1]) * S + Delta^T[16, 32] @ K_scaled[32, 32]
    const float decay_last = expf(g_last);
#pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
      s_reg[nk][0] *= decay_last;
      s_reg[nk][1] *= decay_last;
      s_reg[nk][2] *= decay_last;
      s_reg[nk][3] *= decay_last;
    }
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int i0 = kc * 8 + 2 * tid_g;
      const int i1 = i0 + 1;
      const std::uint32_t da0 = gdn_pack_h2(sh_delta[i0][gid], sh_delta[i1][gid]);
      const std::uint32_t da1 = gdn_pack_h2(sh_delta[i0][gid + 8], sh_delta[i1][gid + 8]);
#pragma unroll
      for (int nk = 0; nk < 4; ++nk) {
        const int col = warp * 32 + nk * 8 + gid;
        const std::uint32_t kb0 =
            gdn_pack_h2(sh_mat[i0 * kMatLdm + col], sh_mat[i1 * kMatLdm + col]);
        gdn_mma_m16n8k8(s_reg[nk][0], s_reg[nk][1], s_reg[nk][2], s_reg[nk][3], da0, da1, kb0,
                        s_reg[nk][0], s_reg[nk][1], s_reg[nk][2], s_reg[nk][3]);
      }
    }
    __syncthreads();
  }

  // 写回最终 S
#pragma unroll
  for (int nk = 0; nk < 4; ++nk) {
    const int c = nk * 8 + 2 * tid_g;
    *reinterpret_cast<float2*>(s_ptr0 + c) = make_float2(s_reg[nk][0], s_reg[nk][1]);
    *reinterpret_cast<float2*>(s_ptr1 + c) = make_float2(s_reg[nk][2], s_reg[nk][3]);
  }
}

__global__ void gdn_out_norm_batch_kernel(const float* __restrict__ v_out, long long v_stride,
                                          const float* __restrict__ z, long long z_offset,
                                          long long z_stride, const float* __restrict__ ssm_norm,
                                          long long v_heads, long long hd_v, float eps,
                                          long long ntok, float* __restrict__ y,
                                          long long y_stride) {
  const long long tasks = ntok * v_heads;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / v_heads;
  const long long hv = task % v_heads;
  const float* vr = v_out + t * v_stride + hv * hd_v;
  const float* zr = z + t * z_stride + z_offset + hv * hd_v;
  float* yr = y + t * y_stride + hv * hd_v;
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    float sum = 0.0f;
    for (long long i = tid; i < hd_v; i += 256) {
      const float tv = vr[i];
      sum += tv * tv;
    }
    p[k] = sum;
  }
  const float red0 = warp_bcast0(warp256_tree_sum(p));
  const float inv = 1.0f / sqrtf(red0 / (float)hd_v + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    for (long long i = tid; i < hd_v; i += 256) {
      const float normed = vr[i] * inv * ssm_norm[i];
      yr[i] = normed / (1.0f + expf(-zr[i]));
    }
  }
}

// ---------------------------------------------------------------------------
// FullAttn 批处理辅助（norm / rope / deinterleave）
// ---------------------------------------------------------------------------

__global__ void rmsnorm_batch_kernel(const float* __restrict__ x, long long x_stride,
                                     const float* __restrict__ weight, long long rows,
                                     long long cols, float eps, long long ntok,
                                     float* __restrict__ y, long long y_stride) {
  const long long tasks = ntok * rows;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const long long task = (long long)blockIdx.x * 8 + warp;
  if (task >= tasks) return;
  const long long t = task / rows;
  const long long r = task % rows;
  const float* xr = x + t * x_stride + r * cols;
  float* yr = y + t * y_stride + r * cols;
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    float sum = 0.0f;
    for (long long i = tid; i < cols; i += 256) {
      const float v = xr[i];
      sum += v * v;
    }
    p[k] = sum;
  }
  const float red0 = warp_bcast0(warp256_tree_sum(p));
  const float inv = 1.0f / sqrtf(red0 / (float)cols + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const long long tid = lane + 32 * k;
    for (long long i = tid; i < cols; i += 256) {
      const float w = weight != nullptr ? weight[i] : 1.0f;
      yr[i] = xr[i] * inv * w;
    }
  }
}

__global__ void rope_batch_kernel(float* __restrict__ base, long long token_stride,
                                  long long rows_per_token, long long head_dim, long long rotary_dim,
                                  float theta, long long pos_base, long long ntok) {
  const long long tasks = ntok * rows_per_token;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tasks) return;
  const long long t = idx / rows_per_token;
  const long long r = idx % rows_per_token;
  float* head = base + t * token_stride + r * head_dim;
  const long long position = pos_base + t;
  const long long half = rotary_dim / 2;
  if (rotary_dim < 2 || rotary_dim > head_dim) return;
  for (long long j = 0; j < half; ++j) {
    const float exponent = 2.0f * (float)j / (float)(half * 2);
    const float inv_freq = 1.0f / powf(theta, exponent);
    const float angle = (float)position * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float a = head[j];
    const float b = head[j + half];
    head[j] = a * c - b * s;
    head[j + half] = b * c + a * s;
  }
}

__global__ void mrope_batch_kernel(float* __restrict__ base, long long token_stride,
                                   long long rows_per_token, long long head_dim, long long rotary_dim,
                                   float theta, const std::int32_t* __restrict__ pos_thw,
                                   int sec_h, int sec_w, long long ntok) {
  const long long tasks = ntok * rows_per_token;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tasks) return;
  const long long t = idx / rows_per_token;
  const long long r = idx % rows_per_token;
  float* head = base + t * token_stride + r * head_dim;
  const long long half = rotary_dim / 2;
  if (rotary_dim < 2 || rotary_dim > head_dim) return;
  for (long long j = 0; j < half; ++j) {
    int p_axis = 0;
    if (sec_h > 0 && sec_w > 0) {
      if ((j % 3 == 1) && j < 3 * sec_h) p_axis = 1;
      else if ((j % 3 == 2) && j < 3 * sec_w) p_axis = 2;
    }
    const long long position = pos_thw[t * 3 + p_axis];
    const float exponent = 2.0f * (float)j / (float)(half * 2);
    const float inv_freq = 1.0f / powf(theta, exponent);
    const float angle = (float)position * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float a = head[j];
    const float b = head[j + half];
    head[j] = a * c - b * s;
    head[j + half] = b * c + a * s;
  }
}

__global__ void deinterleave_qgate_batch_kernel(const float* __restrict__ src, long long src_stride,
                                                float* __restrict__ q, float* __restrict__ gate,
                                                long long q_stride, long long heads,
                                                long long head_dim, long long ntok) {
  const long long per_tok = heads * head_dim;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ntok * per_tok) return;
  const long long t = idx / per_tok;
  const long long i = idx - t * per_tok;
  const long long h = i / head_dim;
  const long long d = i % head_dim;
  const long long base = t * src_stride + h * 2 * head_dim;
  q[t * q_stride + i] = src[base + d];
  gate[t * q_stride + i] = src[base + head_dim + d];
}

int grid_ceil(long long n, int block) {
  return static_cast<int>((n + block - 1) / block);
}

// M10-1（T-55）：无校验行 gather（逐行拷贝，与 kernels 的 gather_rows_f32_kernel 同表达式）。
__global__ void gather_rows_unchecked_kernel(const float* __restrict__ x, long long cols,
                                             const int* __restrict__ idx, float* __restrict__ y) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long src = (long long)idx[j];
  y[j * cols + c] = x[src * cols + c];
}

/// 向量化（float4）同字节拷贝：仅在 cols % 4 == 0 且 x/y 16B 对齐时调用（hidden=2048 等）。
__global__ void gather_rows_unchecked_vec4_kernel(const float4* __restrict__ x, long long cols4,
                                                  const int* __restrict__ idx,
                                                  float4* __restrict__ y) {
  const long long j = (long long)blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols4) return;
  const long long src = (long long)idx[j];
  y[j * cols4 + c] = x[src * cols4 + c];
}

}  // namespace

// ---------------------------------------------------------------------------
// Host 入口
// ---------------------------------------------------------------------------

void hc_read_batch(const float* const* stacks_dev, const float* norm, const float* up,
                   const float* down, const float* inject_rows, long long streams, long long hidden,
                   long long lowrank, float offset, float eps, long long ntok, float* mixed,
                   float* xn, float* lo, float* inject_out, void* stream) {
  if (ntok <= 0) return;
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::hc_read_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

  // xn
  hc_xn_batch_kernel<<<grid_ceil(ntok * streams, 8), kThreads, 0, s>>>(
      stacks_dev, norm, streams, hidden, offset, eps, ntok, xn);
  ck(cudaGetLastError(), "hc_xn_batch launch");
  // lo + inject 融合（inject 条件与旧 hc_read_launch 一致：两者均非空才计算）
  const bool has_inject = (inject_rows != nullptr && inject_out != nullptr);
  const long long total_rows = lowrank + (has_inject ? streams : 0);
  {
    constexpr int RT = 4;
    constexpr int BT = 16;
    const dim3 grid(static_cast<unsigned>(grid_ceil(total_rows, RT)),
                    static_cast<unsigned>(grid_ceil(ntok, BT)));
    hc_lo_inject_fused_kernel<RT, BT><<<grid, BT * 32, 0, s>>>(
        down, has_inject ? inject_rows : nullptr, streams, hidden, lowrank, ntok, xn, lo,
        has_inject ? inject_out : nullptr, total_rows);
    ck(cudaGetLastError(), "hc_lo_inject_fused launch");
  }
  // gate + mixed 融合（去 gate 中间张量；lowrank<=256 且 streams<=4 走 shared 快路径）
  if (lowrank <= 256 && streams >= 1 && streams <= 4) {
    const int n_chunks = (ntok >= 64) ? 4 : 1;
    const dim3 blocks(static_cast<unsigned>(grid_ceil(hidden, 8)),
                      static_cast<unsigned>(n_chunks));
    const bool full256 = (lowrank == 256);
    switch (streams) {
      case 1:
        if (full256) {
          hc_gate_mixed_fused_kernel<1, true><<<blocks, kThreads, 0, s>>>(up, hidden, lowrank, ntok,
                                                                          lo, xn, mixed, n_chunks);
        } else {
          hc_gate_mixed_fused_kernel<1, false><<<blocks, kThreads, 0, s>>>(
              up, hidden, lowrank, ntok, lo, xn, mixed, n_chunks);
        }
        break;
      case 2:
        if (full256) {
          hc_gate_mixed_fused_kernel<2, true><<<blocks, kThreads, 0, s>>>(up, hidden, lowrank, ntok,
                                                                          lo, xn, mixed, n_chunks);
        } else {
          hc_gate_mixed_fused_kernel<2, false><<<blocks, kThreads, 0, s>>>(
              up, hidden, lowrank, ntok, lo, xn, mixed, n_chunks);
        }
        break;
      case 3:
        if (full256) {
          hc_gate_mixed_fused_kernel<3, true><<<blocks, kThreads, 0, s>>>(up, hidden, lowrank, ntok,
                                                                          lo, xn, mixed, n_chunks);
        } else {
          hc_gate_mixed_fused_kernel<3, false><<<blocks, kThreads, 0, s>>>(
              up, hidden, lowrank, ntok, lo, xn, mixed, n_chunks);
        }
        break;
      default:
        if (full256) {
          hc_gate_mixed_fused_kernel<4, true><<<blocks, kThreads, 0, s>>>(up, hidden, lowrank, ntok,
                                                                          lo, xn, mixed, n_chunks);
        } else {
          hc_gate_mixed_fused_kernel<4, false><<<blocks, kThreads, 0, s>>>(
              up, hidden, lowrank, ntok, lo, xn, mixed, n_chunks);
        }
        break;
    }
    ck(cudaGetLastError(), "hc_gate_mixed_fused launch");
  } else {
    hc_gate_mixed_generic_kernel<<<grid_ceil(ntok * hidden, 8), kThreads, 0, s>>>(
        up, streams, hidden, lowrank, ntok, lo, xn, mixed);
    ck(cudaGetLastError(), "hc_gate_mixed_generic launch");
  }
}

void hc_write_batch(const float* const* stacks_dev, const float* y, const float* inject,
                    long long streams, long long hidden, long long ntok, void* stream) {
  if (ntok <= 0) return;
  if (streams <= 0 || hidden <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::hc_write_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (((hidden & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
      ntok <= 65535) {
    const long long hidden4 = hidden >> 2;
    const int block_x = (hidden4 >= 512) ? 512 : kThreads;
    const dim3 grid((unsigned)grid_ceil(hidden4, block_x), (unsigned)ntok);
    hc_write_batch_vec4_kernel<<<grid, block_x, 0, s>>>(stacks_dev, y, inject, streams, hidden4,
                                                        ntok);
  } else {
    hc_write_batch_kernel<<<grid_ceil(ntok * streams * hidden, kThreads), kThreads, 0, s>>>(
        stacks_dev, y, inject, streams, hidden, ntok);
  }
  ck(cudaGetLastError(), "hc_write_batch launch");
}

void gdn_conv_silu_batch(const float* qkvz, long long qkvz_stride, float* hist, const float* w,
                         const float* bias, long long conv_ch, long long K, long long ntok,
                         float* conv_out, long long conv_out_stride, void* stream) {
  if (ntok <= 0) return;
  if (conv_ch <= 0 || K <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::gdn_conv_silu_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (ntok >= 16) {
    constexpr int kTileT = 16;
    const dim3 grid((unsigned)grid_ceil(conv_ch, kThreads), (unsigned)grid_ceil(ntok, kTileT));
    gdn_conv_silu_batch_2d_kernel<kTileT><<<grid, kThreads, 0, s>>>(
        qkvz, qkvz_stride, hist, w, bias, conv_ch, K, ntok, conv_out, conv_out_stride);
    ck(cudaGetLastError(), "gdn_conv_silu_batch_2d launch");
    if (K > 1) {
      gdn_conv_hist_update_kernel<<<grid_ceil(conv_ch, kThreads), kThreads, 0, s>>>(
          qkvz, qkvz_stride, hist, conv_ch, K, ntok);
      ck(cudaGetLastError(), "gdn_conv_hist_update launch");
    }
    return;
  }
  gdn_conv_silu_batch_kernel<<<grid_ceil(conv_ch, kThreads), kThreads, 0, s>>>(
      qkvz, qkvz_stride, hist, w, bias, conv_ch, K, ntok, conv_out, conv_out_stride);
  ck(cudaGetLastError(), "gdn_conv_silu_batch launch");
}

void gdn_gate_batch(const float* ba, const float* a_log, const float* dt_bias, long long v_heads,
                    long long ntok, float* alpha_out, float* beta_out, void* stream) {
  if (ntok <= 0) return;
  if (v_heads <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::gdn_gate_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  gdn_gate_batch_kernel<<<grid_ceil(ntok * v_heads, kThreads), kThreads, 0, s>>>(
      ba, a_log, dt_bias, v_heads, ntok, alpha_out, beta_out);
  ck(cudaGetLastError(), "gdn_gate_batch launch");
}

void l2norm_scaled_batch(float* base, long long token_stride, long long offset, long long rows,
                         long long cols, float eps, float scale, long long ntok, void* stream) {
  if (ntok <= 0) return;
  if (rows <= 0 || cols <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::l2norm_scaled_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  l2norm_scaled_batch_kernel<<<grid_ceil(ntok * rows, 8), kThreads, 0, s>>>(
      base, token_stride, offset, rows, cols, eps, scale, ntok);
  ck(cudaGetLastError(), "l2norm_scaled_batch launch");
}

void expand_heads_batch(const float* src, long long token_stride, long long src_offset,
                        long long src_heads, long long dst_heads, long long head_dim,
                        long long ntok, float* dst, void* stream) {
  if (ntok <= 0) return;
  if (src_heads <= 0 || dst_heads <= 0 || dst_heads % src_heads != 0 || head_dim <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::expand_heads_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  expand_heads_batch_kernel<<<grid_ceil(ntok * dst_heads * head_dim, kThreads), kThreads, 0, s>>>(
      src, token_stride, src_offset, src_heads, dst_heads, head_dim, ntok, dst);
  ck(cudaGetLastError(), "expand_heads_batch launch");
}

void gdn_state_step_batch(const float* q, const float* k, const float* v, long long v_offset,
                          long long q_stride, long long k_stride, long long v_stride,
                          long long k_heads, const float* alpha, const float* beta, float* ssm,
                          long long v_heads, long long hd_v, long long hd_k, long long ntok,
                          float* out, long long out_stride, void* stream) {
  if (ntok <= 0) return;
  if (v_heads <= 0 || k_heads <= 0 || v_heads % k_heads != 0 || hd_v <= 0 || hd_k <= 0 ||
      hd_v > 256) {
    throw Error(Error::Code::InvalidArgument, "prefill::gdn_state_step_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const char* ae = std::getenv("PT10_QWEN4_GGUF_ALIGN");
  const int tiled_v = (ae != nullptr && ae[0] != '\0' && ae[0] != '0') ? 1 : 0;
  if (prefill_gdn_chunk_enabled() && hd_k == 128 && hd_v == 128 && ntok >= 64) {
    const long long n_chunks = (ntok + 31) / 32;
    int cur_dev = 0;
    ck(cudaGetDevice(&cur_dev), "gdn_state_step_batch getDevice");
    auto& ctx = gdn_chunk_ctx();
    float* d_w = nullptr;
    float* d_u = nullptr;
    float* d_qk = nullptr;
    float* d_g = nullptr;
    {
      std::lock_guard<std::mutex> lk(ctx.mu);
      ctx.ensure_dev(cur_dev);
      const std::size_t n_wu =
          static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(ntok) * 128u;
      const std::size_t n_qk =
          static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(n_chunks) * 1024u;
      const std::size_t n_g =
          static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(ntok);
      d_w = GdnChunkCtx::ensure_f32(ctx.d_w, ctx.w_cap, n_wu, "gdn_chunk d_w malloc");
      d_u = GdnChunkCtx::ensure_f32(ctx.d_u, ctx.u_cap, n_wu, "gdn_chunk d_u malloc");
      d_qk = GdnChunkCtx::ensure_f32(ctx.d_qk, ctx.qk_cap, n_qk, "gdn_chunk d_qk malloc");
      d_g = GdnChunkCtx::ensure_f32(ctx.d_g, ctx.g_cap, n_g, "gdn_chunk d_g malloc");
    }
    const dim3 wy_grid((unsigned)n_chunks, (unsigned)v_heads);
    gdn_chunk_wy_kernel<<<wy_grid, 128, 0, s>>>(q, k, v, v_offset, q_stride, k_stride, v_stride,
                                                k_heads, alpha, beta, v_heads, ntok, n_chunks,
                                                tiled_v, d_w, d_u, d_qk, d_g);
    ck(cudaGetLastError(), "gdn_chunk_wy_kernel launch");
    const dim3 scan_grid((unsigned)v_heads, 8u);
    gdn_chunk_scan_kernel<<<scan_grid, 128, 0, s>>>(q, k, q_stride, k_stride, k_heads, d_w, d_u,
                                                    d_qk, d_g, ssm, v_heads, ntok, n_chunks,
                                                    tiled_v, out, out_stride);
    ck(cudaGetLastError(), "gdn_chunk_scan_kernel launch");
    return;
  }
  const dim3 grid((unsigned)v_heads);
  const dim3 block((unsigned)hd_v);
  switch (hd_k) {
    case 4:
      gdn_state_reg_kernel<4><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                      v_stride, k_heads, alpha, beta, ssm,
                                                      v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    case 8:
      gdn_state_reg_kernel<8><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                      v_stride, k_heads, alpha, beta, ssm,
                                                      v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    case 16:
      gdn_state_reg_kernel<16><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, k_heads, alpha, beta, ssm,
                                                       v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    case 32:
      gdn_state_reg_kernel<32><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, k_heads, alpha, beta, ssm,
                                                       v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    case 64:
      gdn_state_reg_kernel<64><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, k_heads, alpha, beta, ssm,
                                                       v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    case 128:
      gdn_state_reg_kernel<128><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                        v_stride, k_heads, alpha, beta, ssm,
                                                        v_heads, hd_v, ntok, tiled_v, out, out_stride);
      break;
    default:
      gdn_state_gen_kernel<<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride, v_stride,
                                                   k_heads, alpha, beta, ssm, v_heads, hd_v, hd_k,
                                                   ntok, tiled_v, out, out_stride);
      break;
  }
  ck(cudaGetLastError(), "gdn_state_step_batch launch");
}

void gdn_out_norm_batch(const float* v_out, long long v_stride, const float* z, long long z_offset,
                        long long z_stride, const float* ssm_norm, long long v_heads,
                        long long hd_v, float eps, long long ntok, float* y, long long y_stride,
                        void* stream) {
  if (ntok <= 0) return;
  if (v_heads <= 0 || hd_v <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::gdn_out_norm_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  gdn_out_norm_batch_kernel<<<grid_ceil(ntok * v_heads, 8), kThreads, 0, s>>>(
      v_out, v_stride, z, z_offset, z_stride, ssm_norm, v_heads, hd_v, eps, ntok, y, y_stride);
  ck(cudaGetLastError(), "gdn_out_norm_batch launch");
}

void rmsnorm_batch(const float* x, long long x_stride, const float* weight, long long rows,
                   long long cols, float eps, long long ntok, float* y, long long y_stride,
                   void* stream) {
  if (ntok <= 0) return;
  if (rows <= 0 || cols <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::rmsnorm_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  rmsnorm_batch_kernel<<<grid_ceil(ntok * rows, 8), kThreads, 0, s>>>(
      x, x_stride, weight, rows, cols, eps, ntok, y, y_stride);
  ck(cudaGetLastError(), "rmsnorm_batch launch");
}

void rope_batch(float* base, long long token_stride, long long rows_per_token, long long head_dim,
                long long rotary_dim, float theta, long long pos_base, long long ntok,
                void* stream) {
  if (ntok <= 0) return;
  if (rows_per_token <= 0 || head_dim <= 0 || rotary_dim < 2 || rotary_dim > head_dim) {
    throw Error(Error::Code::InvalidArgument, "prefill::rope_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  rope_batch_kernel<<<grid_ceil(ntok * rows_per_token, kThreads), kThreads, 0, s>>>(
      base, token_stride, rows_per_token, head_dim, rotary_dim, theta, pos_base, ntok);
  ck(cudaGetLastError(), "rope_batch launch");
}

void mrope_batch(float* base, long long token_stride, long long rows_per_token, long long head_dim,
                 long long rotary_dim, float theta, const std::int32_t* pos_thw_dev,
                 int sec_h, int sec_w, long long ntok, void* stream) {
  if (ntok <= 0) return;
  if (rows_per_token <= 0 || head_dim <= 0 || rotary_dim < 2 || rotary_dim > head_dim ||
      pos_thw_dev == nullptr) {
    throw Error(Error::Code::InvalidArgument, "prefill::mrope_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  mrope_batch_kernel<<<grid_ceil(ntok * rows_per_token, kThreads), kThreads, 0, s>>>(
      base, token_stride, rows_per_token, head_dim, rotary_dim, theta, pos_thw_dev, sec_h, sec_w,
      ntok);
  ck(cudaGetLastError(), "mrope_batch launch");
}

void deinterleave_qgate_batch(const float* src, long long src_stride, float* q, float* gate,
                              long long q_stride, long long heads, long long head_dim,
                              long long ntok, void* stream) {
  if (ntok <= 0) return;
  if (heads <= 0 || head_dim <= 0) {
    throw Error(Error::Code::InvalidArgument,
                "prefill::deinterleave_qgate_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  deinterleave_qgate_batch_kernel<<<grid_ceil(ntok * heads * head_dim, kThreads), kThreads, 0, s>>>(
      src, src_stride, q, gate, q_stride, heads, head_dim, ntok);
  ck(cudaGetLastError(), "deinterleave_qgate_batch launch");
}


void gather_rows_f32_unchecked(const float* x, long long n_rows, long long cols,
                               const std::int32_t* idx, long long m, float* y, void* stream) {
  if (n_rows <= 0 || cols <= 0 || m < 0) {
    throw Error(Error::Code::InvalidArgument,
                "prefill::gather_rows_f32_unchecked: n_rows/cols must be > 0 and m >= 0");
  }
  if (m == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool vec4 = (cols % 4 == 0) && (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(y) % 16 == 0);
  const unsigned gy = static_cast<unsigned>(
      ((unsigned long long)(vec4 ? (cols / 4) : cols) + kThreads - 1) / kThreads);
  if (gy == 0 || static_cast<unsigned long long>(m) > 0x7fffffffull) {
    throw Error(Error::Code::InvalidArgument,
                "prefill::gather_rows_f32_unchecked: grid dimension overflow");
  }
  dim3 grid(static_cast<unsigned>(m), gy);
  if (vec4) {
    gather_rows_unchecked_vec4_kernel<<<grid, kThreads, 0, s>>>(
        reinterpret_cast<const float4*>(x), cols / 4, reinterpret_cast<const int*>(idx),
        reinterpret_cast<float4*>(y));
  } else {
    gather_rows_unchecked_kernel<<<grid, kThreads, 0, s>>>(
        x, cols, reinterpret_cast<const int*>(idx), y);
  }
  ck(cudaGetLastError(), "prefill::gather_rows_f32_unchecked launch");
}

namespace {

__global__ void gather_rows_f32_to_f16_vec4_kernel(const float4* __restrict__ x, long long cols4,
                                                   const int* __restrict__ idx,
                                                   uint2* __restrict__ y) {
  const long long row = blockIdx.x;
  const long long c4 = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c4 >= cols4) return;
  const long long src_row = idx[row];
  const float4 v = x[src_row * cols4 + c4];
  const __half2 h01 = __floats2half2_rn(v.x, v.y);
  const __half2 h23 = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  y[row * cols4 + c4] = out;
}

__global__ void gather_rows_f32_to_f16_kernel(const float* __restrict__ x, long long cols,
                                              const int* __restrict__ idx,
                                              __half* __restrict__ y) {
  const long long row = blockIdx.x;
  const long long c = (long long)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const long long src_row = idx[row];
  y[row * cols + c] = __float2half_rn(x[src_row * cols + c]);
}

__device__ __forceinline__ float silu_mul_clamp_f16(float g, float u) {
  const float v = (g / (1.0f + expf(-g))) * u;
  return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__global__ void silu_mul_to_f16_clamped_vec4_kernel(const float4* __restrict__ g,
                                                    const float4* __restrict__ u,
                                                    uint2* __restrict__ y, std::size_t n4) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n4) return;
  const float4 gv = g[idx];
  const float4 uv = u[idx];
  const __half2 h01 =
      __floats2half2_rn(silu_mul_clamp_f16(gv.x, uv.x), silu_mul_clamp_f16(gv.y, uv.y));
  const __half2 h23 =
      __floats2half2_rn(silu_mul_clamp_f16(gv.z, uv.z), silu_mul_clamp_f16(gv.w, uv.w));
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  y[idx] = out;
}

__global__ void silu_mul_to_f16_clamped_kernel(const float* __restrict__ g,
                                               const float* __restrict__ u,
                                               __half* __restrict__ y, std::size_t n) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] = __float2half_rn(silu_mul_clamp_f16(g[idx], u[idx]));
}

}  // namespace

void gather_rows_f32_to_f16_unchecked(const float* x, long long n_rows, long long cols,
                                      const std::int32_t* idx, long long m, void* y_f16,
                                      void* stream) {
  if (m <= 0 || cols <= 0) return;
  if (n_rows <= 0 || x == nullptr || idx == nullptr || y_f16 == nullptr) {
    throw Error(Error::Code::InvalidArgument,
                "prefill::gather_rows_f32_to_f16_unchecked: invalid arguments");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool vec4 = (cols % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(y_f16) & 7u) == 0u);
  const unsigned gy = static_cast<unsigned>(
      ((unsigned long long)(vec4 ? (cols / 4) : cols) + kThreads - 1) / kThreads);
  dim3 grid(static_cast<unsigned>(m), gy);
  if (vec4) {
    gather_rows_f32_to_f16_vec4_kernel<<<grid, kThreads, 0, s>>>(
        reinterpret_cast<const float4*>(x), cols / 4, reinterpret_cast<const int*>(idx),
        reinterpret_cast<uint2*>(y_f16));
  } else {
    gather_rows_f32_to_f16_kernel<<<grid, kThreads, 0, s>>>(
        x, cols, reinterpret_cast<const int*>(idx), reinterpret_cast<__half*>(y_f16));
  }
  ck(cudaGetLastError(), "prefill::gather_rows_f32_to_f16_unchecked launch");
}

void silu_mul_to_f16_clamped(const float* g, const float* u, std::size_t n, void* y_f16,
                             void* stream) {
  if (n == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool vec4 = ((n & 3u) == 0u) && ((reinterpret_cast<std::uintptr_t>(g) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(u) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(y_f16) & 7u) == 0u);
  if (vec4) {
    const std::size_t n4 = n >> 2;
    silu_mul_to_f16_clamped_vec4_kernel<<<static_cast<unsigned>((n4 + kThreads - 1) / kThreads),
                                          kThreads, 0, s>>>(
        reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
        reinterpret_cast<uint2*>(y_f16), n4);
  } else {
    silu_mul_to_f16_clamped_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads),
                                     kThreads, 0, s>>>(
        g, u, reinterpret_cast<__half*>(y_f16), n);
  }
  ck(cudaGetLastError(), "prefill::silu_mul_to_f16_clamped launch");
}

// ---------------------------------------------------------------------------
// M18-1：cuBLAS 预填 GEMM 与 HC 批处理加速
// ---------------------------------------------------------------------------
namespace {

inline void ck_blas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw Error(Error::Code::Device, what, "cublas error=" + std::to_string(static_cast<int>(st)));
  }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                                  std::size_t n) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half_rn(src[idx]);
}

__global__ void f32_to_f16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst,
                                       std::size_t n4) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n4) return;
  const float4 v = src[idx];
  const __half2 h01 = __floats2half2_rn(v.x, v.y);
  const __half2 h23 = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  dst[idx] = out;
}

// M39-A：vec8 FP32->FP16（每线程 2×float4 -> 2×uint2），将 24,513 次调用的 CTA 调度开销减半。
__global__ void f32_to_f16_vec8_kernel(const float4* __restrict__ src, uint2* __restrict__ dst,
                                       std::size_t n4) {
  const std::size_t idx = ((std::size_t)blockIdx.x * blockDim.x + threadIdx.x) << 1;
  if (idx + 1 < n4) {
    const float4 v0 = __ldg(&src[idx]);
    const float4 v1 = __ldg(&src[idx + 1]);
    const __half2 h01 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h23 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h45 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h67 = __floats2half2_rn(v1.z, v1.w);
    uint2 out0, out1;
    out0.x = *reinterpret_cast<const unsigned int*>(&h01);
    out0.y = *reinterpret_cast<const unsigned int*>(&h23);
    out1.x = *reinterpret_cast<const unsigned int*>(&h45);
    out1.y = *reinterpret_cast<const unsigned int*>(&h67);
    dst[idx] = out0;
    dst[idx + 1] = out1;
  } else if (idx < n4) {
    const float4 v = __ldg(&src[idx]);
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int*>(&h01);
    out.y = *reinterpret_cast<const unsigned int*>(&h23);
    dst[idx] = out;
  }
}

inline void launch_f32_to_f16(const float* src, __half* dst, std::size_t n, cudaStream_t s) {
  if (n == 0) return;
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u);
  if (aligned && (n & 3u) == 0u) {
    const std::size_t n4 = n >> 2;
    const std::size_t n8 = (n4 + 1u) >> 1;
    if (n8 >= 64u) {
      f32_to_f16_vec8_kernel<<<static_cast<unsigned>((n8 + kThreads - 1) / kThreads), kThreads, 0,
                               s>>>(reinterpret_cast<const float4*>(src),
                                    reinterpret_cast<uint2*>(dst), n4);
    } else {
      f32_to_f16_vec4_kernel<<<static_cast<unsigned>((n4 + kThreads - 1) / kThreads), kThreads, 0,
                               s>>>(reinterpret_cast<const float4*>(src),
                                    reinterpret_cast<uint2*>(dst), n4);
    }
  } else {
    f32_to_f16_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, s>>>(
        src, dst, n);
  }
  ck(cudaGetLastError(), "launch_f32_to_f16");
}

__global__ void hc_lo_epilogue_kernel(float* __restrict__ lo, std::size_t n, float inv_streams) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float v = lo[idx] * inv_streams;
    lo[idx] = v / (1.0f + expf(-v));
  }
}

__global__ void hc_lo_epilogue_f16_kernel(float* __restrict__ lo, __half* __restrict__ lo_f16,
                                          std::size_t n, float inv_streams) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float v = lo[idx] * inv_streams;
    const float y = v / (1.0f + expf(-v));
    lo[idx] = y;
    lo_f16[idx] = __float2half_rn(y);
  }
}

__global__ void hc_inject_epilogue_kernel(float* __restrict__ inj, std::size_t n,
                                          float inv_streams) {
  const std::size_t idx = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float v = inj[idx] * inv_streams;
    inj[idx] = 2.0f / (1.0f + expf(-v));
  }
}

// M29：float4 向量化 hc_gate_mixed_epilogue（hidden 4 对齐时 1 线程处理 4 个连续 d）。
// M38：gate_raw 与 xn 均为 FP16（uint2），再削减 hc_gate_mixed 33.3% 读带宽（96 → 64 MiB/chunk）。
__device__ __forceinline__ float hc_fast_sig(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}
__device__ __forceinline__ float4 hc_unpack_h4(uint2 u) {
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}
__global__ void hc_gate_mixed_epilogue_f16_xn16_vec4_kernel(
    const uint2* __restrict__ gate_raw_h4, const uint2* __restrict__ xn_h4,
    float4* __restrict__ mixed4, long long streams, long long hidden4, long long bt) {
  const long long d4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long t = (long long)blockIdx.y;
  if (d4 >= hidden4 || t >= bt) return;
  const long long width4 = streams * hidden4;
  const long long base = t * width4 + d4;
  const float inv_s = 1.0f / (float)streams;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (streams == 4) {
    const uint2 ug0 = gate_raw_h4[base + 0 * hidden4];
    const uint2 ux0 = xn_h4[base + 0 * hidden4];
    const uint2 ug1 = gate_raw_h4[base + 1 * hidden4];
    const uint2 ux1 = xn_h4[base + 1 * hidden4];
    const uint2 ug2 = gate_raw_h4[base + 2 * hidden4];
    const uint2 ux2 = xn_h4[base + 2 * hidden4];
    const uint2 ug3 = gate_raw_h4[base + 3 * hidden4];
    const uint2 ux3 = xn_h4[base + 3 * hidden4];
    const float4 g0 = hc_unpack_h4(ug0), x0 = hc_unpack_h4(ux0);
    const float4 g1 = hc_unpack_h4(ug1), x1 = hc_unpack_h4(ux1);
    const float4 g2 = hc_unpack_h4(ug2), x2 = hc_unpack_h4(ux2);
    const float4 g3 = hc_unpack_h4(ug3), x3 = hc_unpack_h4(ux3);
    acc.x = hc_fast_sig(g0.x) * x0.x + hc_fast_sig(g1.x) * x1.x +
            hc_fast_sig(g2.x) * x2.x + hc_fast_sig(g3.x) * x3.x;
    acc.y = hc_fast_sig(g0.y) * x0.y + hc_fast_sig(g1.y) * x1.y +
            hc_fast_sig(g2.y) * x2.y + hc_fast_sig(g3.y) * x3.y;
    acc.z = hc_fast_sig(g0.z) * x0.z + hc_fast_sig(g1.z) * x1.z +
            hc_fast_sig(g2.z) * x2.z + hc_fast_sig(g3.z) * x3.z;
    acc.w = hc_fast_sig(g0.w) * x0.w + hc_fast_sig(g1.w) * x1.w +
            hc_fast_sig(g2.w) * x2.w + hc_fast_sig(g3.w) * x3.w;
  } else {
    for (long long c = 0; c < streams; ++c) {
      const long long off = base + c * hidden4;
      const float4 gv = hc_unpack_h4(gate_raw_h4[off]);
      const float4 xv = hc_unpack_h4(xn_h4[off]);
      acc.x += hc_fast_sig(gv.x) * xv.x;
      acc.y += hc_fast_sig(gv.y) * xv.y;
      acc.z += hc_fast_sig(gv.z) * xv.z;
      acc.w += hc_fast_sig(gv.w) * xv.w;
    }
  }
  mixed4[t * hidden4 + d4] = make_float4(acc.x * inv_s, acc.y * inv_s, acc.z * inv_s, acc.w * inv_s);
}

// M37：FP16 gate_raw 向量化 epilogue（hc_up 直接输出 CUDA_R_16F，DRAM 流量减半）。
__global__ void hc_gate_mixed_epilogue_f16_vec4_kernel(const uint2* __restrict__ gate_raw_h4,
                                                       const float4* __restrict__ xn4,
                                                       float4* __restrict__ mixed4,
                                                       long long streams, long long hidden4,
                                                       long long bt) {
  const long long d4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long t = (long long)blockIdx.y;
  if (d4 >= hidden4 || t >= bt) return;
  const long long width4 = streams * hidden4;
  const long long base = t * width4 + d4;
  const float inv_s = 1.0f / (float)streams;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (streams == 4) {
    const uint2 u0 = gate_raw_h4[base + 0 * hidden4];
    const float4 x0 = xn4[base + 0 * hidden4];
    const uint2 u1 = gate_raw_h4[base + 1 * hidden4];
    const float4 x1 = xn4[base + 1 * hidden4];
    const uint2 u2 = gate_raw_h4[base + 2 * hidden4];
    const float4 x2 = xn4[base + 2 * hidden4];
    const uint2 u3 = gate_raw_h4[base + 3 * hidden4];
    const float4 x3 = xn4[base + 3 * hidden4];
    const float4 g0 = hc_unpack_h4(u0);
    const float4 g1 = hc_unpack_h4(u1);
    const float4 g2 = hc_unpack_h4(u2);
    const float4 g3 = hc_unpack_h4(u3);
    acc.x = hc_fast_sig(g0.x) * x0.x + hc_fast_sig(g1.x) * x1.x +
            hc_fast_sig(g2.x) * x2.x + hc_fast_sig(g3.x) * x3.x;
    acc.y = hc_fast_sig(g0.y) * x0.y + hc_fast_sig(g1.y) * x1.y +
            hc_fast_sig(g2.y) * x2.y + hc_fast_sig(g3.y) * x3.y;
    acc.z = hc_fast_sig(g0.z) * x0.z + hc_fast_sig(g1.z) * x1.z +
            hc_fast_sig(g2.z) * x2.z + hc_fast_sig(g3.z) * x3.z;
    acc.w = hc_fast_sig(g0.w) * x0.w + hc_fast_sig(g1.w) * x1.w +
            hc_fast_sig(g2.w) * x2.w + hc_fast_sig(g3.w) * x3.w;
  } else {
    for (long long c = 0; c < streams; ++c) {
      const long long off = base + c * hidden4;
      const float4 gv = hc_unpack_h4(gate_raw_h4[off]);
      const float4 xv = xn4[off];
      acc.x += hc_fast_sig(gv.x) * xv.x;
      acc.y += hc_fast_sig(gv.y) * xv.y;
      acc.z += hc_fast_sig(gv.z) * xv.z;
      acc.w += hc_fast_sig(gv.w) * xv.w;
    }
  }
  mixed4[t * hidden4 + d4] = make_float4(acc.x * inv_s, acc.y * inv_s, acc.z * inv_s, acc.w * inv_s);
}

// M37：2D grid (ceil(hidden4/256), bt) 消除 64 位整数除法，fast __expf + __frcp_rn 并展开 streams==4 并发读。
__global__ void hc_gate_mixed_epilogue_vec4_kernel(const float4* __restrict__ gate_raw4,
                                                   const float4* __restrict__ xn4,
                                                   float4* __restrict__ mixed4, long long streams,
                                                   long long hidden4, long long bt) {
  const long long d4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long t = (long long)blockIdx.y;
  if (d4 >= hidden4 || t >= bt) return;
  const long long width4 = streams * hidden4;
  const long long base = t * width4 + d4;
  const float inv_s = 1.0f / (float)streams;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (streams == 4) {
    const float4 g0 = gate_raw4[base + 0 * hidden4];
    const float4 x0 = xn4[base + 0 * hidden4];
    const float4 g1 = gate_raw4[base + 1 * hidden4];
    const float4 x1 = xn4[base + 1 * hidden4];
    const float4 g2 = gate_raw4[base + 2 * hidden4];
    const float4 x2 = xn4[base + 2 * hidden4];
    const float4 g3 = gate_raw4[base + 3 * hidden4];
    const float4 x3 = xn4[base + 3 * hidden4];
    acc.x = __frcp_rn(1.0f + __expf(-g0.x)) * x0.x + __frcp_rn(1.0f + __expf(-g1.x)) * x1.x +
            __frcp_rn(1.0f + __expf(-g2.x)) * x2.x + __frcp_rn(1.0f + __expf(-g3.x)) * x3.x;
    acc.y = __frcp_rn(1.0f + __expf(-g0.y)) * x0.y + __frcp_rn(1.0f + __expf(-g1.y)) * x1.y +
            __frcp_rn(1.0f + __expf(-g2.y)) * x2.y + __frcp_rn(1.0f + __expf(-g3.y)) * x3.y;
    acc.z = __frcp_rn(1.0f + __expf(-g0.z)) * x0.z + __frcp_rn(1.0f + __expf(-g1.z)) * x1.z +
            __frcp_rn(1.0f + __expf(-g2.z)) * x2.z + __frcp_rn(1.0f + __expf(-g3.z)) * x3.z;
    acc.w = __frcp_rn(1.0f + __expf(-g0.w)) * x0.w + __frcp_rn(1.0f + __expf(-g1.w)) * x1.w +
            __frcp_rn(1.0f + __expf(-g2.w)) * x2.w + __frcp_rn(1.0f + __expf(-g3.w)) * x3.w;
  } else {
    for (long long c = 0; c < streams; ++c) {
      const long long off = base + c * hidden4;
      const float4 gv = gate_raw4[off];
      const float4 xv = xn4[off];
      acc.x += __frcp_rn(1.0f + __expf(-gv.x)) * xv.x;
      acc.y += __frcp_rn(1.0f + __expf(-gv.y)) * xv.y;
      acc.z += __frcp_rn(1.0f + __expf(-gv.z)) * xv.z;
      acc.w += __frcp_rn(1.0f + __expf(-gv.w)) * xv.w;
    }
  }
  mixed4[t * hidden4 + d4] = make_float4(acc.x * inv_s, acc.y * inv_s, acc.z * inv_s, acc.w * inv_s);
}

__global__ void hc_gate_mixed_epilogue_kernel(const float* __restrict__ gate_raw,
                                              const float* __restrict__ xn,
                                              float* __restrict__ mixed, long long streams,
                                              long long hidden, long long bt) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = bt * hidden;
  if (idx >= total) return;
  const long long t = idx / hidden;
  const long long d = idx - t * hidden;
  const long long width = streams * hidden;
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    const long long off = t * width + c * hidden + d;
    const float g = 1.0f / (1.0f + expf(-gate_raw[off]));
    acc += g * xn[off];
  }
  mixed[idx] = acc / (float)streams;
}

struct CublasDevCtx {
  std::mutex mu;
  int dev = -1;
  cublasHandle_t handle = nullptr;
  float* w_f32 = nullptr;
  std::size_t w_f32_cap = 0;
  __half* w_f16 = nullptr;
  std::size_t w_f16_cap = 0;
  __half* x_f16 = nullptr;
  std::size_t x_f16_cap = 0;
  float* hc_gate = nullptr;
  std::size_t hc_gate_cap = 0;

  void ensure_dev(int cur_dev) {
    if (dev == cur_dev && handle != nullptr) return;
    if (handle != nullptr) {
      cublasDestroy(handle);
      handle = nullptr;
    }
    if (w_f32) { cudaFree(w_f32); w_f32 = nullptr; w_f32_cap = 0; }
    if (w_f16) { cudaFree(w_f16); w_f16 = nullptr; w_f16_cap = 0; }
    if (x_f16) { cudaFree(x_f16); x_f16 = nullptr; x_f16_cap = 0; }
    if (hc_gate) { cudaFree(hc_gate); hc_gate = nullptr; hc_gate_cap = 0; }
    dev = cur_dev;
    ck_blas(cublasCreate(&handle), "cublasCreate");
  }

  template <typename T>
  T* ensure_buf(T*& ptr, std::size_t& cap, std::size_t need, const char* what) {
    if (need <= cap && ptr != nullptr) return ptr;
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
    const std::size_t alloc_n = std::max<std::size_t>(need, 4096);
    ck(cudaMalloc(reinterpret_cast<void**>(&ptr), alloc_n * sizeof(T)), what);
    cap = alloc_n;
    return ptr;
  }
};

CublasDevCtx& cublas_ctx(int cur_dev) {
  constexpr int kMaxDevs = 16;
  static auto* ctxs = []() {
    auto* arr = new CublasDevCtx*[kMaxDevs];
    for (int i = 0; i < kMaxDevs; ++i) arr[i] = new CublasDevCtx();
    return arr;
  }();
  const int slot = (cur_dev >= 0 && cur_dev < kMaxDevs) ? cur_dev : 0;
  return *ctxs[slot];
}

}  // namespace

float* cublas_f32_scratch(std::size_t n_floats) {
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_f32_scratch getDevice");
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  return ctx.ensure_buf(ctx.w_f32, ctx.w_f32_cap, n_floats, "cublas_f32_scratch malloc");
}

void* cublas_f16_scratch(std::size_t n_halfs) {
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_f16_scratch getDevice");
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  return ctx.ensure_buf(ctx.w_f16, ctx.w_f16_cap, n_halfs, "cublas_f16_scratch malloc");
}

const void* cublas_prepare_x_f16(const float* x_f32, std::size_t n_floats, void* stream) {
  if (n_floats == 0) return nullptr;
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_prepare_x_f16 getDevice");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  __half* xf = ctx.ensure_buf(ctx.x_f16, ctx.x_f16_cap, n_floats, "cublas x_f16 malloc");
  launch_f32_to_f16(x_f32, xf, n_floats, s);
  return xf;
}

void cublas_gemm_nt_wf16_xf16(const void* w_f16, std::int64_t rows, std::int64_t cols,
                              const void* x_f16, std::int64_t m, float* y_f32, void* stream) {
  if (rows <= 0 || cols <= 0 || m <= 0) return;
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_gemm_nt_wf16_xf16 getDevice");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  ck_blas(cublasSetStream(ctx.handle, s), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                       static_cast<int>(m), static_cast<int>(cols), &alpha, w_f16, CUDA_R_16F,
                       static_cast<int>(cols), x_f16, CUDA_R_16F, static_cast<int>(cols), &beta,
                       y_f32, CUDA_R_32F, static_cast<int>(rows), CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx wf16_xf16");
}

void cublas_gemm_nt_wf32_xf16(const float* w_f32, std::int64_t rows, std::int64_t cols,
                              const void* x_f16, std::int64_t m, float* y_f32, void* stream) {
  if (rows <= 0 || cols <= 0 || m <= 0) return;
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_gemm_nt_wf32_xf16 getDevice");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  ck_blas(cublasSetStream(ctx.handle, s), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const std::size_t nw = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  __half* wf = ctx.ensure_buf(ctx.w_f16, ctx.w_f16_cap, nw, "cublas w_f16 malloc");
  launch_f32_to_f16(w_f32, wf, nw, s);
  ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                       static_cast<int>(m), static_cast<int>(cols), &alpha, wf, CUDA_R_16F,
                       static_cast<int>(cols), x_f16, CUDA_R_16F, static_cast<int>(cols), &beta,
                       y_f32, CUDA_R_32F, static_cast<int>(rows), CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx wf32_xf16");
}

void cublas_gemm_nt_wf16(const void* w_f16, std::int64_t rows, std::int64_t cols,
                         const float* x_f32, std::int64_t m, float* y_f32, void* stream) {
  if (rows <= 0 || cols <= 0 || m <= 0) return;
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_gemm_nt_wf16 getDevice");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  ck_blas(cublasSetStream(ctx.handle, s), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const std::size_t nx = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
  __half* xf = ctx.ensure_buf(ctx.x_f16, ctx.x_f16_cap, nx, "cublas x_f16 malloc");
  launch_f32_to_f16(x_f32, xf, nx, s);
  ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                       static_cast<int>(m), static_cast<int>(cols), &alpha, w_f16, CUDA_R_16F,
                       static_cast<int>(cols), xf, CUDA_R_16F, static_cast<int>(cols), &beta,
                       y_f32, CUDA_R_32F, static_cast<int>(rows), CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmEx wf16");
}

void cublas_gemm_nt(const float* w_f32, std::int64_t rows, std::int64_t cols, const float* x_f32,
                    std::int64_t m, float* y_f32, bool use_fp16, void* stream) {
  if (rows <= 0 || cols <= 0 || m <= 0) return;
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cublas_gemm_nt getDevice");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto& ctx = cublas_ctx(cur_dev);
  std::lock_guard<std::mutex> lk(ctx.mu);
  ctx.ensure_dev(cur_dev);
  ck_blas(cublasSetStream(ctx.handle, s), "cublasSetStream");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (!use_fp16) {
    ck_blas(cublasSgemm(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                        static_cast<int>(m), static_cast<int>(cols), &alpha, w_f32,
                        static_cast<int>(cols), x_f32, static_cast<int>(cols), &beta, y_f32,
                        static_cast<int>(rows)),
            "cublasSgemm");
  } else {
    const std::size_t nw = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t nx = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
    __half* wf = ctx.ensure_buf(ctx.w_f16, ctx.w_f16_cap, nw, "cublas w_f16 malloc");
    __half* xf = ctx.ensure_buf(ctx.x_f16, ctx.x_f16_cap, nx, "cublas x_f16 malloc");
    launch_f32_to_f16(w_f32, wf, nw, s);
    launch_f32_to_f16(x_f32, xf, nx, s);
    ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows),
                         static_cast<int>(m), static_cast<int>(cols), &alpha, wf, CUDA_R_16F,
                         static_cast<int>(cols), xf, CUDA_R_16F, static_cast<int>(cols), &beta,
                         y_f32, CUDA_R_32F, static_cast<int>(rows), CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "cublasGemmEx");
  }
}

void hc_read_batch_cublas(const float* const* stacks_dev, const float* norm, const float* up,
                          const float* down, const float* inject_rows, long long streams,
                          long long hidden, long long lowrank, float offset, float eps,
                          long long ntok, float* mixed, float* xn, float* lo, float* inject_out,
                          bool use_fp16, void* stream) {
  if (ntok <= 0) return;
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::hc_read_batch_cublas: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long width = streams * hidden;
  const float inv_streams = 1.0f / static_cast<float>(streams);
  const std::size_t n_lo = static_cast<std::size_t>(ntok) * static_cast<std::size_t>(lowrank);
  constexpr long long kChunk = 512;
  const long long chunk_max = std::min(ntok, kChunk);

  if (use_fp16) {
    // M28：融合 xn->FP16、lo->FP16 并把 up 权重转换外提到 chunk 循环外，彻底消除 hc_read 冗余 f32_to_f16。
    int cur_dev = 0;
    ck(cudaGetDevice(&cur_dev), "hc_read_batch_cublas getDevice");
    auto& ctx = cublas_ctx(cur_dev);
    std::lock_guard<std::mutex> lk(ctx.mu);
    ctx.ensure_dev(cur_dev);
    ck_blas(cublasSetStream(ctx.handle, s), "cublasSetStream");
    const std::size_t n_xn = static_cast<std::size_t>(ntok) * static_cast<std::size_t>(width);
    const std::size_t n_w = static_cast<std::size_t>(width) * static_cast<std::size_t>(lowrank);
    const std::size_t n_inj_w =
        static_cast<std::size_t>(streams) * static_cast<std::size_t>(width);
    __half* xf = ctx.ensure_buf(ctx.x_f16, ctx.x_f16_cap, std::max(n_xn, n_lo),
                                "cublas hc x_f16 malloc");
    __half* wf = ctx.ensure_buf(ctx.w_f16, ctx.w_f16_cap, std::max(n_w, n_inj_w),
                                "cublas hc w_f16 malloc");
    float* gate_raw = ctx.ensure_buf(
        ctx.hc_gate, ctx.hc_gate_cap,
        static_cast<std::size_t>(chunk_max) * static_cast<std::size_t>(width),
        "cublas hc_gate malloc");

    // M38：纯 FP16 xn 快路径——直接复用 scratch `xn` 存储 FP16 `xn_f16`（零额外显存），
    // 不再写入 FP32 `xn`（hc_xn 写流量 96 -> 32 MiB，hc_gate_mixed 读流量 96 -> 64 MiB）。
    const bool use_xn_f16_only =
        ((hidden & 3) == 0) && hidden <= 4096 &&
        ((reinterpret_cast<std::uintptr_t>(xn) & 15u) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(gate_raw) & 7u) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(mixed) & 15u) == 0);
    __half* xn_h = use_xn_f16_only ? reinterpret_cast<__half*>(xn) : xf;

    // 1) 产出 xf/xn_h[ntok, width] (FP16)（纯 FP16 路径不写 FP32 xn）
    if (use_xn_f16_only) {
      if (hidden <= 2048) {
        hc_xn_batch_f16_only_vec4_kernel<4><<<static_cast<unsigned>(ntok * streams), 128, 0, s>>>(
            stacks_dev, norm, streams, hidden, offset, eps, ntok, xn_h);
      } else {
        hc_xn_batch_f16_only_vec4_kernel<8><<<static_cast<unsigned>(ntok * streams), 128, 0, s>>>(
            stacks_dev, norm, streams, hidden, offset, eps, ntok, xn_h);
      }
      ck(cudaGetLastError(), "hc_xn_batch_f16_only_vec4 launch");
    } else if (((hidden & 3) == 0) && hidden <= 4096 &&
               ((reinterpret_cast<std::uintptr_t>(xn) & 15u) == 0) &&
               ((reinterpret_cast<std::uintptr_t>(xf) & 15u) == 0)) {
      if (hidden <= 2048) {
        hc_xn_batch_f16_vec4_kernel<4><<<static_cast<unsigned>(ntok * streams), 128, 0, s>>>(
            stacks_dev, norm, streams, hidden, offset, eps, ntok, xn, xf);
      } else {
        hc_xn_batch_f16_vec4_kernel<8><<<static_cast<unsigned>(ntok * streams), 128, 0, s>>>(
            stacks_dev, norm, streams, hidden, offset, eps, ntok, xn, xf);
      }
      ck(cudaGetLastError(), "hc_xn_batch_f16_vec4 launch");
    } else {
      hc_xn_batch_f16_kernel<<<grid_ceil(ntok * streams, 8), kThreads, 0, s>>>(
          stacks_dev, norm, streams, hidden, offset, eps, ntok, xn, xf);
      ck(cudaGetLastError(), "hc_xn_batch_f16 launch");
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 2) lo[ntok, lowrank] = xn_h @ down^T
    launch_f32_to_f16(down, wf, n_w, s);
    ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(lowrank),
                         static_cast<int>(ntok), static_cast<int>(width), &alpha, wf, CUDA_R_16F,
                         static_cast<int>(width), xn_h, CUDA_R_16F, static_cast<int>(width), &beta,
                         lo, CUDA_R_32F, static_cast<int>(lowrank), CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "cublasGemmEx hc_down");

    // 3) inject_out[ntok, streams] = 2 * sigmoid((xn_h @ inject_rows^T) / streams)
    if (inject_rows != nullptr && inject_out != nullptr) {
      launch_f32_to_f16(inject_rows, wf, n_inj_w, s);
      ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(streams),
                           static_cast<int>(ntok), static_cast<int>(width), &alpha, wf, CUDA_R_16F,
                           static_cast<int>(width), xn_h, CUDA_R_16F, static_cast<int>(width), &beta,
                           inject_out, CUDA_R_32F, static_cast<int>(streams), CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              "cublasGemmEx hc_inject");
      const std::size_t n_inj =
          static_cast<std::size_t>(ntok) * static_cast<std::size_t>(streams);
      hc_inject_epilogue_kernel<<<static_cast<unsigned>((n_inj + kThreads - 1) / kThreads),
                                  kThreads, 0, s>>>(inject_out, n_inj, inv_streams);
      ck(cudaGetLastError(), "hc_inject_epilogue launch");
    }

    // 4) lo epilogue 融合写回 lo_f16（写入 xf 空间，纯 FP16 路径不覆盖 xn_h）
    hc_lo_epilogue_f16_kernel<<<static_cast<unsigned>((n_lo + kThreads - 1) / kThreads), kThreads,
                                0, s>>>(lo, xf, n_lo, inv_streams);
    ck(cudaGetLastError(), "hc_lo_epilogue_f16 launch");

    // 5) up[width, lowrank] 仅转换一次 FP16，随后分块执行 gate_raw GEMM (FP16 输出) + fused epilogue
    launch_f32_to_f16(up, wf, n_w, s);
    __half* gate_raw_h = reinterpret_cast<__half*>(gate_raw);
    for (long long t0 = 0; t0 < ntok; t0 += kChunk) {
      const long long bt = std::min(kChunk, ntok - t0);
      if (use_xn_f16_only) {
        ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(width),
                             static_cast<int>(bt), static_cast<int>(lowrank), &alpha, wf, CUDA_R_16F,
                             static_cast<int>(lowrank), xf + t0 * lowrank, CUDA_R_16F,
                             static_cast<int>(lowrank), &beta, gate_raw_h, CUDA_R_16F,
                             static_cast<int>(width), CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "cublasGemmEx hc_up_f16");
        const long long hidden4 = hidden >> 2;
        const dim3 grid(static_cast<unsigned>((hidden4 + kThreads - 1) / kThreads),
                        static_cast<unsigned>(bt));
        hc_gate_mixed_epilogue_f16_xn16_vec4_kernel<<<grid, kThreads, 0, s>>>(
            reinterpret_cast<const uint2*>(gate_raw_h),
            reinterpret_cast<const uint2*>(xn_h + t0 * width),
            reinterpret_cast<float4*>(mixed + t0 * hidden), streams, hidden4, bt);
        ck(cudaGetLastError(), "hc_gate_mixed_epilogue_f16_xn16_vec4 launch");
      } else if (((hidden & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(gate_raw_h) & 7u) == 0) &&
          ((reinterpret_cast<std::uintptr_t>(xn) & 15u) == 0) &&
          ((reinterpret_cast<std::uintptr_t>(mixed) & 15u) == 0)) {
        ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(width),
                             static_cast<int>(bt), static_cast<int>(lowrank), &alpha, wf, CUDA_R_16F,
                             static_cast<int>(lowrank), xf + t0 * lowrank, CUDA_R_16F,
                             static_cast<int>(lowrank), &beta, gate_raw_h, CUDA_R_16F,
                             static_cast<int>(width), CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "cublasGemmEx hc_up_f16");
        const long long hidden4 = hidden >> 2;
        const dim3 grid(static_cast<unsigned>((hidden4 + kThreads - 1) / kThreads),
                        static_cast<unsigned>(bt));
        hc_gate_mixed_epilogue_f16_vec4_kernel<<<grid, kThreads, 0, s>>>(
            reinterpret_cast<const uint2*>(gate_raw_h),
            reinterpret_cast<const float4*>(xn + t0 * width),
            reinterpret_cast<float4*>(mixed + t0 * hidden), streams, hidden4, bt);
        ck(cudaGetLastError(), "hc_gate_mixed_epilogue_f16_vec4 launch");
      } else {
        ck_blas(cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(width),
                             static_cast<int>(bt), static_cast<int>(lowrank), &alpha, wf, CUDA_R_16F,
                             static_cast<int>(lowrank), xf + t0 * lowrank, CUDA_R_16F,
                             static_cast<int>(lowrank), &beta, gate_raw, CUDA_R_32F,
                             static_cast<int>(width), CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "cublasGemmEx hc_up");
        const long long total = bt * hidden;
        hc_gate_mixed_epilogue_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads),
                                        kThreads, 0, s>>>(
            gate_raw, xn + t0 * width, mixed + t0 * hidden, streams, hidden, bt);
        ck(cudaGetLastError(), "hc_gate_mixed_epilogue launch");
      }
    }
    return;
  }

  // 1) xn[ntok, width]
  hc_xn_batch_kernel<<<grid_ceil(ntok * streams, 8), kThreads, 0, s>>>(
      stacks_dev, norm, streams, hidden, offset, eps, ntok, xn);
  ck(cudaGetLastError(), "hc_xn_batch launch");

  // 2) lo[ntok, lowrank] = silu((xn @ down^T) / streams)
  cublas_gemm_nt(down, lowrank, width, xn, ntok, lo, false, stream);
  hc_lo_epilogue_kernel<<<static_cast<unsigned>((n_lo + kThreads - 1) / kThreads), kThreads, 0,
                          s>>>(lo, n_lo, inv_streams);
  ck(cudaGetLastError(), "hc_lo_epilogue launch");

  // 3) inject_out[ntok, streams] = 2 * sigmoid((xn @ inject_rows^T) / streams)
  if (inject_rows != nullptr && inject_out != nullptr) {
    cublas_gemm_nt(inject_rows, streams, width, xn, ntok, inject_out, false, stream);
    const std::size_t n_inj = static_cast<std::size_t>(ntok) * static_cast<std::size_t>(streams);
    hc_inject_epilogue_kernel<<<static_cast<unsigned>((n_inj + kThreads - 1) / kThreads), kThreads,
                                0, s>>>(inject_out, n_inj, inv_streams);
    ck(cudaGetLastError(), "hc_inject_epilogue launch");
  }

  // 4) 分块 gate_raw[bt, width] = lo[bt, lowrank] @ up[width, lowrank]^T → fused sigmoid_mix
  float* gate_raw = nullptr;
  {
    int cur_dev = 0;
    ck(cudaGetDevice(&cur_dev), "hc_read_batch_cublas getDevice");
    auto& ctx = cublas_ctx(cur_dev);
    std::lock_guard<std::mutex> lk(ctx.mu);
    ctx.ensure_dev(cur_dev);
    gate_raw = ctx.ensure_buf(ctx.hc_gate, ctx.hc_gate_cap,
                              static_cast<std::size_t>(chunk_max) * static_cast<std::size_t>(width),
                              "cublas hc_gate malloc");
  }
  for (long long t0 = 0; t0 < ntok; t0 += kChunk) {
    const long long bt = std::min(kChunk, ntok - t0);
    cublas_gemm_nt(up, width, lowrank, lo + t0 * lowrank, bt, gate_raw, false, stream);
    const long long total = bt * hidden;
    hc_gate_mixed_epilogue_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads),
                                    kThreads, 0, s>>>(
        gate_raw, xn + t0 * width, mixed + t0 * hidden, streams, hidden, bt);
    ck(cudaGetLastError(), "hc_gate_mixed_epilogue launch");
  }
}
}  // namespace pt10::model::prefill
