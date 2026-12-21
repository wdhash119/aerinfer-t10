// SPDX-License-Identifier: Apache-2.0
// 批量稠密 FullAttention 内核（M10-2，看板 T-56，owner: worker-m10-attn）。
//
// 背景：现有 kernels::gpu_full_attn（src/kernels/gpu_ops.cu，M7-1/T-28 重写）每次调用
// 只处理单 token 的 n_heads 个 block（grid=n_heads），真实几何 16/2/256 下仅占 16/56 个
// SM；N=2056 预填 ×10 层约 20,560 次 launch。本文件新建 additive 批量内核，把
// grid.x 展开为 ntok * n_heads（blockIdx.x = t * n_heads + h），每个 block 处理一个
// (token, head) 对，一次 launch 覆盖全部 token。
//
// 逐位一致方案：
//   - 快路径（head_dim % 4 == 0 && n_pos > 8 && 16B 对齐）完整保留
//     full_attn_fast_kernel<VEC,FULL> 的源码结构/运算顺序：同样的 q 寄存器装载
//     （float4）、逐 lane 点积累加顺序、`__shfl_xor_sync` 归约、`s = dot * scale`、
//     在线 softmax 状态更新（fmaxf/expf/l*alpha+p）、acc 更新表达式
//     `acc = acc * alpha + p * vv`、shared 布局（sh_m/sh_l/sh_acc，每 warp 槽位 256）
//     与 16 warp 按 w=0..15 的合并顺序、`res = numer / denom` 与 gate 乘法
//     `res / (1.0f + expf(-gate[off]))`。仅把 q/gate/y 基址换成按 token stride 推导的行、
//     n_pos 改为 pos_base + t + 1、keys/values 行距参数化为 kv_stride。
//     本文件与 gpu_ops.cu 使用相同编译选项（-fmad=true、未开 fast math、
//     -Xcompiler=-ffp-contract=off），相同表达式产生相同舍入顺序 → y 逐位相同。
//   - 不满足快路径条件的 token（n_pos <= 8、非 4 倍数 head_dim 或未对齐）走
//     full_attn_batch_generic_token：与 full_attn_generic_kernel（dm=nullptr）逐条同序的
//     通用算法（每线程一个输出维，三遍顺序点积 + expf 归一化，含 any_masked 稠密回退
//     分支以保持极端输入行为一致）；__noinline__ 以免抬高快路径寄存器数。
//   - 只写 y；旧 API 的 out scratch 为调用方瞬态缓冲，本接口不暴露。
//
// 参考/来源：算法与表达式均复用本仓库 src/kernels/gpu_ops.cu
//   full_attn_fast_kernel / full_attn_generic_kernel（M7-1/T-28 自写，
//   SPDX-License-Identifier: Apache-2.0），未引入新的第三方代码；provenance 见
//   src/kernels/PORTING.md §11。

#include "full_attn_batch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "pt10/types.hpp"

namespace pt10::kernels {
namespace {

using pt10::Error;

constexpr int kAttnWarps = 16;      // 512 线程 / block（与 gpu_ops.cu 快路径一致）
constexpr int kAttnThreads = kAttnWarps * 32;
constexpr int kAttnShStride = 256;  // shared acc 每 warp 槽位（head_dim <= 256）

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }
}

// 通用回退：与 gpu_ops.cu 的 full_attn_generic_kernel（pos_mask=nullptr）逐条同序。
// 每线程负责一个输出维 d = threadIdx.x（block 512 线程，d >= head_dim 的线程直接返回）。
__device__ __noinline__ void full_attn_batch_generic_token(
    const float* __restrict__ q, const float* __restrict__ keys,
    const float* __restrict__ values, long long n_pos, long long n_heads, long long n_kv_heads,
    long long head_dim, long long kv_stride, float* __restrict__ y,
    const float* __restrict__ gate, long long h) {
  const long long d = (long long)threadIdx.x;
  if (d >= head_dim) return;
  const long long kh = h / (n_heads / n_kv_heads);
  const float* qh = q + h * head_dim;
  const float* kbase = keys + kh * head_dim;
  const float* vbase = values + kh * head_dim;

  bool any_masked = false;
  float max_score = -INFINITY;
  for (long long pos = 0; pos < n_pos; ++pos) {
    const float* kk = kbase + pos * kv_stride;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    if (s > max_score) max_score = s;
  }
  any_masked = (max_score > -INFINITY);
  float denom = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    const float* kk = kbase + pos * kv_stride;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    denom += expf(s - max_score);
  }
  float acc = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    const float* kk = kbase + pos * kv_stride;
    const float* vv = vbase + pos * kv_stride;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    const float prob = expf(s - max_score) / denom;
    acc += prob * vv[d];
  }
  if (!any_masked) {
    // 全遮罩/非有限回退：按稠密口径重算（与旧通用核同序，避免 -inf/-inf = NaN 分歧）。
    float m2 = -INFINITY;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = kbase + pos * kv_stride;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      if (s > m2) m2 = s;
    }
    float d2 = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = kbase + pos * kv_stride;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      d2 += expf(s - m2);
    }
    acc = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = kbase + pos * kv_stride;
      const float* vv = vbase + pos * kv_stride;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      acc += (expf(s - m2) / d2) * vv[d];
    }
  }
  const long long off = h * head_dim + d;
  y[off] = acc / (1.0f + expf(-gate[off]));
}

// 批量快路径 kernel：每 block 一个 (token, head) 对。
// 快路径主体逐字对齐 gpu_ops.cu full_attn_fast_kernel<VEC,FULL>（见文件头说明），
// 去掉 pos_mask/pass 循环与 out scratch 写出，只保留稠密路径。
template <int VEC, bool FULL>
__global__ __launch_bounds__(kAttnThreads) void full_attn_batch_fast_kernel(
    const float* __restrict__ q_batch, long long q_stride, const float* __restrict__ keys,
    const float* __restrict__ values, long long kv_stride, long long n_heads,
    long long n_kv_heads, long long head_dim, const float* __restrict__ gates,
    long long gate_stride, float* __restrict__ ys, long long y_stride, long long pos_base,
    const std::int32_t* __restrict__ d_pos_base) {
  constexpr int kVecDim = 4 * VEC;  // 每 lane 负责的维数
  __shared__ float sh_m[kAttnWarps];
  __shared__ float sh_l[kAttnWarps];
  __shared__ float sh_acc[kAttnWarps * kAttnShStride];

  const long long blk = (long long)blockIdx.x;
  const long long t = blk / n_heads;
  const long long h = blk - t * n_heads;
  const long long pb = (d_pos_base != nullptr) ? static_cast<long long>(*d_pos_base) : pos_base;
  const long long n_pos = pb + t + 1;
  const float* q = q_batch + t * q_stride;
  const float* gate = gates + t * gate_stride;
  float* y = ys + t * y_stride;

  // 与旧 gpu_full_attn 的逐 token 路径选择一致（kv_stride 额外要求 4 的倍数，保证
  // 每个 pos 行的 float4 读都 16B 对齐；紧邻布局 kv_stride=n_kv_heads*hd，当 hd%4==0
  // 时自动满足）。
  const bool aligned_q = ((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0);
  const bool aligned_keys = ((reinterpret_cast<std::uintptr_t>(keys) & 15u) == 0);
  const bool aligned_values = ((reinterpret_cast<std::uintptr_t>(values) & 15u) == 0);
  const bool fast_ok = (head_dim % 4 == 0) && (n_pos > 8) && (kv_stride % 4 == 0) &&
                       aligned_q && aligned_keys && aligned_values;
  if (!fast_ok) {
    full_attn_batch_generic_token(q, keys, values, n_pos, n_heads, n_kv_heads, head_dim,
                                  kv_stride, y, gate, h);
    return;
  }

  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long kh = h / (n_heads / n_kv_heads);
  const long long row_stride = kv_stride;  // pos 之间（同一 kh）的步长
  const float* qh = q + h * head_dim;
  const float* kbase = keys + kh * head_dim;
  const float* vbase = values + kh * head_dim;
  const int dim_base = lane * kVecDim;
  const bool lane_full = FULL || (dim_base + kVecDim <= (int)head_dim);

  // q 分量常驻寄存器（越界维为 0，不参与点积）。
  float qreg[kVecDim];
  if (lane_full) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float4 tv = *reinterpret_cast<const float4*>(qh + dim_base + 4 * j);
      qreg[4 * j + 0] = tv.x;
      qreg[4 * j + 1] = tv.y;
      qreg[4 * j + 2] = tv.z;
      qreg[4 * j + 3] = tv.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVecDim; ++i) {
      const int d = dim_base + i;
      qreg[i] = (d < (int)head_dim) ? qh[d] : 0.0f;
    }
  }

  const float scale = rsqrtf((float)head_dim);
  float m = -INFINITY;
  float l = 0.0f;
  float acc[kVecDim];
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
  // ---- 单遍扫描：每个 warp 处理 pos ≡ warp (mod kAttnWarps) ----
  for (long long pos = warp; pos < n_pos; pos += kAttnWarps) {
    const float* kk = kbase + pos * row_stride;
    float dot = 0.0f;
    if (lane_full) {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float4 kv = *reinterpret_cast<const float4*>(kk + dim_base + 4 * j);
        dot += qreg[4 * j + 0] * kv.x;
        dot += qreg[4 * j + 1] * kv.y;
        dot += qreg[4 * j + 2] * kv.z;
        dot += qreg[4 * j + 3] * kv.w;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) {
        const int d = dim_base + i;
        if (d < (int)head_dim) dot += qreg[i] * kk[d];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float s = dot * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = expf(s - m_new);
    l = l * alpha + p;
    const float* vv = vbase + pos * row_stride;
    if (lane_full) {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float4 vv4 = *reinterpret_cast<const float4*>(vv + dim_base + 4 * j);
        acc[4 * j + 0] = acc[4 * j + 0] * alpha + p * vv4.x;
        acc[4 * j + 1] = acc[4 * j + 1] * alpha + p * vv4.y;
        acc[4 * j + 2] = acc[4 * j + 2] * alpha + p * vv4.z;
        acc[4 * j + 3] = acc[4 * j + 3] * alpha + p * vv4.w;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) {
        const int d = dim_base + i;
        if (d < (int)head_dim) acc[i] = acc[i] * alpha + p * vv[d];
      }
    }
    m = m_new;
  }
  // ---- 汇总到 shared ----
  if (lane == 0) {
    sh_m[warp] = m;
    sh_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) {
    const int d = dim_base + i;
    if (d < (int)head_dim) sh_acc[warp * kAttnShStride + d] = acc[i];
  }
  __syncthreads();
  float gmax = -INFINITY;
#pragma unroll
  for (int w = 0; w < kAttnWarps; ++w) gmax = fmaxf(gmax, sh_m[w]);
  // ---- 合并 + 写 y（tid < head_dim）----
  if (tid < (int)head_dim) {
    const int d = tid;
    float denom = 0.0f;
    float numer = 0.0f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      const float mw = sh_m[w];
      if (mw == -INFINITY) continue;
      const float f = expf(mw - gmax);
      denom += sh_l[w] * f;
      numer += sh_acc[w * kAttnShStride + d] * f;
    }
    const float res = numer / denom;
    const long long off = h * head_dim + d;
    y[off] = res / (1.0f + expf(-gate[off]));
  }
}

// ---- M20-1: FlashAttention-2 风格 sm_75 Tensor Core (mma.sync m16n8k8) 分块核 ----
// 每 CTA = 4 warps (128 线程)，处理 Br = 64 个 query token × 1 个 head；
// KV 以 Bc = 32 分块加载进 shared memory (half)，Q 常驻寄存器，S/P/在线 softmax 全程
// 寄存器内 4 线程 butterfly 归约（零 S/P shared 写出、零 softmax 同步），O 累加器在
// FP32 寄存器中按 row0/row1 直接缩放，消除旧核的 O(N^2) HBM 重复读取与标量 FMA 瓶颈。
__device__ __forceinline__ std::uint32_t pack_h2_u32(__half lo, __half hi) {
  __half2 h2 = __halves2half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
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

__device__ __forceinline__ void load_kv4_to_h2(const float* src, __half2* dst) {
  const float4 fv = *reinterpret_cast<const float4*>(src);
  dst[0] = __floats2half2_rn(fv.x, fv.y);
  dst[1] = __floats2half2_rn(fv.z, fv.w);
}

__device__ __forceinline__ void load_kv4_to_h2(const __half* src, __half2* dst) {
  const uint2 v = *reinterpret_cast<const uint2*>(src);
  *reinterpret_cast<uint2*>(dst) = v;
}

__device__ __forceinline__ void load_kv8_to_h2(const float* src, __half2* dst) {
  const float4 f0 = *reinterpret_cast<const float4*>(src);
  const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
  dst[0] = __floats2half2_rn(f0.x, f0.y);
  dst[1] = __floats2half2_rn(f0.z, f0.w);
  dst[2] = __floats2half2_rn(f1.x, f1.y);
  dst[3] = __floats2half2_rn(f1.z, f1.w);
}

__device__ __forceinline__ void load_kv8_to_h2(const __half* src, __half2* dst) {
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ float pt10_fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

template <int HD, typename KvT = float, bool kQsaSparse = false>
__global__ __launch_bounds__(128) void full_attn_flash_tc_kernel(
    const float* __restrict__ q_batch, long long q_stride, const KvT* __restrict__ keys,
    const KvT* __restrict__ values, long long kv_stride, long long n_heads,
    long long n_kv_heads, const float* __restrict__ gates, long long gate_stride,
    float* __restrict__ ys, long long y_stride, long long ntok, long long pos_base,
    long long gqa, long long q_head_base, long long kv_head_base,
    const std::int32_t* __restrict__ block_table = nullptr, long long block_size = 0,
    const unsigned char* __restrict__ qsa_picked_batch = nullptr, long long qsa_stride = 0,
    long long qsa_compress = 1) {
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kPad = 8;
  constexpr int kLdm = HD + kPad;
  constexpr int kNBlocks = kBc / 8;  // 4
  constexpr int kDBlocks = HD / 8;   // 16 (HD=128) or 32 (HD=256)

  __shared__ __align__(16) __half sh_kv[kBc * kLdm];

  const long long q_tile = (long long)blockIdx.x;
  const long long h = (long long)blockIdx.y;
  const long long q_start = q_tile * kBr;
  if (q_start >= ntok) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;    // 0..7
  const int tid_g = lane & 3;   // 0..3

  const long long kh = (q_head_base + h) / gqa - kv_head_base;
  const KvT* __restrict__ kbase = keys + kh * HD;
  const KvT* __restrict__ vbase = values + kh * HD;

  const long long row0 = q_start + warp * 16 + gid;
  const long long row1 = row0 + 8;
  const bool valid0 = (row0 < ntok);
  const bool valid1 = (row1 < ntok);
  const long long q_pos0 = pos_base + row0;
  const long long q_pos1 = pos_base + row1;

  // 1. 将本 warp 负责的 16 行 Q 直接加载为 FP16 寄存器操作数 (a0, a1)
  std::uint32_t q_a0[kDBlocks];
  std::uint32_t q_a1[kDBlocks];
  const float* __restrict__ qptr0 = valid0 ? (q_batch + row0 * q_stride + h * HD) : nullptr;
  const float* __restrict__ qptr1 = valid1 ? (q_batch + row1 * q_stride + h * HD) : nullptr;
#pragma unroll
  for (int kd = 0; kd < kDBlocks; ++kd) {
    const int c = kd * 8 + 2 * tid_g;
    if (valid0) {
      const float2 f2 = *reinterpret_cast<const float2*>(qptr0 + c);
      q_a0[kd] = pack_h2_u32(__float2half(f2.x), __float2half(f2.y));
    } else {
      q_a0[kd] = 0u;
    }
    if (valid1) {
      const float2 f2 = *reinterpret_cast<const float2*>(qptr1 + c);
      q_a1[kd] = pack_h2_u32(__float2half(f2.x), __float2half(f2.y));
    } else {
      q_a1[kd] = 0u;
    }
  }

  float o[kDBlocks][4];
#pragma unroll
  for (int nd = 0; nd < kDBlocks; ++nd) {
    o[nd][0] = 0.0f;
    o[nd][1] = 0.0f;
    o[nd][2] = 0.0f;
    o[nd][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  const float scale_log2e = rsqrtf((float)HD) * 1.4426950408889634f;
  const long long last_q = (q_start + kBr - 1 < ntok) ? (q_start + kBr - 1) : (ntok - 1);
  const long long max_kv = pos_base + last_q + 1;
  constexpr int kVecPerRow = HD / 4;
  constexpr int kTotalVec = kBc * kVecPerRow;

  for (long long kv_start = 0; kv_start < max_kv; kv_start += kBc) {
    if (kQsaSparse) {
      int any = 0;
      if (tid < kBr) {
        const long long row = q_start + tid;
        if (row < ntok) {
          const long long kv_hi = (kv_start + kBc - 1 < max_kv) ? (kv_start + kBc - 1) : (max_kv - 1);
          const long long qb_lo = (qsa_compress == 4) ? (kv_start >> 2) : (kv_start / qsa_compress);
          const long long qb_hi = (qsa_compress == 4) ? (kv_hi >> 2) : (kv_hi / qsa_compress);
          const unsigned char* pm = qsa_picked_batch + row * qsa_stride;
          if (qb_hi - qb_lo == 7 &&
              ((reinterpret_cast<std::uintptr_t>(pm + qb_lo) & 7u) == 0u)) {
            any = (*reinterpret_cast<const std::uint64_t*>(pm + qb_lo) != 0ULL) ? 1 : 0;
          } else {
            for (long long qb = qb_lo; qb <= qb_hi; ++qb) {
              if (pm[qb] != 0) {
                any = 1;
                break;
              }
            }
          }
        }
      }
      if (!__syncthreads_or(any)) continue;
    }
    const long long phys_base =
        (block_table != nullptr)
            ? (static_cast<long long>(block_table[kv_start / block_size]) * block_size +
               (kv_start % block_size))
            : kv_start;
    // 2. 协作加载 K tile [kBc, HD] 到 sh_kv (half, 8 half / uint4 向量化)
    constexpr int kVec8PerRow = HD / 8;
    constexpr int kTotalVec8 = kBc * kVec8PerRow;
#pragma unroll
    for (int idx = tid; idx < kTotalVec8; idx += 128) {
      const int r = idx / kVec8PerRow;
      const int c8 = idx - r * kVec8PerRow;
      const long long kv_pos = kv_start + r;
      __half2* dst = reinterpret_cast<__half2*>(sh_kv + r * kLdm + c8 * 8);
      if (kv_pos < max_kv) {
        load_kv8_to_h2(kbase + (phys_base + r) * kv_stride + c8 * 8, dst);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 3. Tensor Core 计算 S = Q * K^T [16, 32]
    float s[kNBlocks][4];
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      s[nb][0] = 0.0f;
      s[nb][1] = 0.0f;
      s[nb][2] = 0.0f;
      s[nb][3] = 0.0f;
    }
#pragma unroll
    for (int kd = 0; kd < kDBlocks; ++kd) {
      const std::uint32_t a0 = q_a0[kd];
      const std::uint32_t a1 = q_a1[kd];
      const int k_off = kd * 8 + 2 * tid_g;
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        const int r_kv = nb * 8 + gid;
        const std::uint32_t b0 =
            *reinterpret_cast<const std::uint32_t*>(sh_kv + r_kv * kLdm + k_off);
        mma_m16n8k8_f32_f16(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0, a1, b0,
                            s[nb][0], s[nb][1], s[nb][2], s[nb][3]);
      }
    }

    // 4. 在线 Softmax（纯寄存器 4 线程 butterfly 归约）+ 打包 P 操作数
    const bool need_mask = kQsaSparse || (kv_start + kBc - 1 > pos_base + q_start);
    const unsigned char* __restrict__ pm0 =
        (kQsaSparse && valid0) ? (qsa_picked_batch + row0 * qsa_stride) : nullptr;
    const unsigned char* __restrict__ pm1 =
        (kQsaSparse && valid1) ? (qsa_picked_batch + row1 * qsa_stride) : nullptr;
    float m0_loc = -INFINITY;
    float m1_loc = -INFINITY;
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      if (need_mask) {
        const long long col0 = kv_start + nb * 8 + 2 * tid_g;
        const long long col1 = col0 + 1;
        if (kQsaSparse) {
          // M39-B: qsa_compress==4 时用位移替代 64 位整数除法
          const long long qb0 = (qsa_compress == 4) ? (col0 >> 2) : (col0 / qsa_compress);
          const long long qb1 = (qsa_compress == 4) ? (col1 >> 2) : (col1 / qsa_compress);
          const bool ok00 = (col0 <= q_pos0) && (pm0 != nullptr && pm0[qb0] != 0);
          const bool ok01 = (col1 <= q_pos0) && (pm0 != nullptr && pm0[qb1] != 0);
          const bool ok10 = (col0 <= q_pos1) && (pm1 != nullptr && pm1[qb0] != 0);
          const bool ok11 = (col1 <= q_pos1) && (pm1 != nullptr && pm1[qb1] != 0);
          s[nb][0] = ok00 ? (s[nb][0] * scale_log2e) : -INFINITY;
          s[nb][1] = ok01 ? (s[nb][1] * scale_log2e) : -INFINITY;
          s[nb][2] = ok10 ? (s[nb][2] * scale_log2e) : -INFINITY;
          s[nb][3] = ok11 ? (s[nb][3] * scale_log2e) : -INFINITY;
        } else {
          s[nb][0] = (col0 <= q_pos0) ? (s[nb][0] * scale_log2e) : -INFINITY;
          s[nb][1] = (col1 <= q_pos0) ? (s[nb][1] * scale_log2e) : -INFINITY;
          s[nb][2] = (col0 <= q_pos1) ? (s[nb][2] * scale_log2e) : -INFINITY;
          s[nb][3] = (col1 <= q_pos1) ? (s[nb][3] * scale_log2e) : -INFINITY;
        }
      } else {
        s[nb][0] *= scale_log2e;
        s[nb][1] *= scale_log2e;
        s[nb][2] *= scale_log2e;
        s[nb][3] *= scale_log2e;
      }
      m0_loc = fmaxf(m0_loc, fmaxf(s[nb][0], s[nb][1]));
      m1_loc = fmaxf(m1_loc, fmaxf(s[nb][2], s[nb][3]));
    }
    m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffffu, m0_loc, 1));
    m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffffu, m0_loc, 2));
    m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffffu, m1_loc, 1));
    m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffffu, m1_loc, 2));

    const float m0_new = fmaxf(m0, m0_loc);
    const float m1_new = fmaxf(m1, m1_loc);
    const float alpha0 = (m0 == -INFINITY) ? 0.0f : pt10_fast_exp2f(m0 - m0_new);
    const float alpha1 = (m1 == -INFINITY) ? 0.0f : pt10_fast_exp2f(m1 - m1_new);

    float l0_loc = 0.0f;
    float l1_loc = 0.0f;
    std::uint32_t p_a0[kNBlocks];
    std::uint32_t p_a1[kNBlocks];
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      const float p0 = (s[nb][0] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][0] - m0_new);
      const float p1 = (s[nb][1] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][1] - m0_new);
      const float p2 = (s[nb][2] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][2] - m1_new);
      const float p3 = (s[nb][3] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][3] - m1_new);
      l0_loc += p0 + p1;
      l1_loc += p2 + p3;
      p_a0[nb] = pack_h2_u32(__float2half(p0), __float2half(p1));
      p_a1[nb] = pack_h2_u32(__float2half(p2), __float2half(p3));
    }
    l0_loc += __shfl_xor_sync(0xffffffffu, l0_loc, 1);
    l0_loc += __shfl_xor_sync(0xffffffffu, l0_loc, 2);
    l1_loc += __shfl_xor_sync(0xffffffffu, l1_loc, 1);
    l1_loc += __shfl_xor_sync(0xffffffffu, l1_loc, 2);

    l0 = l0 * alpha0 + l0_loc;
    l1 = l1 * alpha1 + l1_loc;
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int nd = 0; nd < kDBlocks; ++nd) {
      o[nd][0] *= alpha0;
      o[nd][1] *= alpha0;
      o[nd][2] *= alpha1;
      o[nd][3] *= alpha1;
    }

    __syncthreads();

    // 5. 协作加载 V tile [kBc, HD] 到 sh_kv (half, 8 half / uint4 向量化)
#pragma unroll
    for (int idx = tid; idx < kTotalVec8; idx += 128) {
      const int r = idx / kVec8PerRow;
      const int c8 = idx - r * kVec8PerRow;
      const long long kv_pos = kv_start + r;
      __half2* dst = reinterpret_cast<__half2*>(sh_kv + r * kLdm + c8 * 8);
      if (kv_pos < max_kv) {
        load_kv8_to_h2(vbase + (phys_base + r) * kv_stride + c8 * 8, dst);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 6. Tensor Core 累加 O += P * V
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      const std::uint32_t pa0 = p_a0[nb];
      const std::uint32_t pa1 = p_a1[nb];
      const int r0 = nb * 8 + 2 * tid_g;
      const int r1 = r0 + 1;
#pragma unroll
      for (int nd = 0; nd < kDBlocks; ++nd) {
        const int col = nd * 8 + gid;
        const std::uint32_t b0 = pack_h2_u32(sh_kv[r0 * kLdm + col], sh_kv[r1 * kLdm + col]);
        mma_m16n8k8_f32_f16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0, pa1, b0,
                            o[nd][0], o[nd][1], o[nd][2], o[nd][3]);
      }
    }
    __syncthreads();
  }

  // 7. 归一化 + Sigmoid Gate 写出
  if (valid0) {
    const float inv_l0 = 1.0f / l0;
    const float* __restrict__ g0 = gates + row0 * gate_stride + h * HD;
    float* __restrict__ y0 = ys + row0 * y_stride + h * HD;
#pragma unroll
    for (int nd = 0; nd < kDBlocks; ++nd) {
      const int c = nd * 8 + 2 * tid_g;
      y0[c] = (o[nd][0] * inv_l0) * __frcp_rn(1.0f + __expf(-g0[c]));
      y0[c + 1] = (o[nd][1] * inv_l0) * __frcp_rn(1.0f + __expf(-g0[c + 1]));
    }
  }
  if (valid1) {
    const float inv_l1 = 1.0f / l1;
    const float* __restrict__ g1 = gates + row1 * gate_stride + h * HD;
    float* __restrict__ y1 = ys + row1 * y_stride + h * HD;
#pragma unroll
    for (int nd = 0; nd < kDBlocks; ++nd) {
      const int c = nd * 8 + 2 * tid_g;
      y1[c] = (o[nd][2] * inv_l1) * __frcp_rn(1.0f + __expf(-g1[c]));
      y1[c + 1] = (o[nd][3] * inv_l1) * __frcp_rn(1.0f + __expf(-g1[c + 1]));
    }
  }
}

// M42: HD=256 + QSA Sparse 专用 2-warp D-split FlashAttn TC kernel (kBr=32, 4 warps/block)。
// 每对 warp (warp_m = 0..1) 协同处理 16 行 Q：warp_d=0 负责 D=[0..127]，warp_d=1 负责 D=[128..255]。
// 将每线程 Q+O 寄存器从 192 (q_a0/q_a1[32] + o[32][4]) 减半至 96 (16+16 + o[16][4])，
// 彻底打破 255 regs / 12.5% occupancy 触顶溢出，同时 kBr=32 提供 2× 更细粒度的 QSA 块跳过。
__global__ __launch_bounds__(128) void full_attn_flash_tc_d2_qsa_f16_kernel(
    const float* __restrict__ q_batch, long long q_stride, const __half* __restrict__ keys,
    const __half* __restrict__ values, long long kv_stride, long long n_heads,
    long long n_kv_heads, const float* __restrict__ gates, long long gate_stride,
    float* __restrict__ ys, long long y_stride, long long ntok, long long pos_base,
    long long gqa, long long q_head_base, long long kv_head_base,
    const std::int32_t* __restrict__ block_table, long long block_size,
    const unsigned char* __restrict__ qsa_picked_batch, long long qsa_stride,
    long long qsa_compress) {
  constexpr int HD = 256;
  constexpr int kHalfD = 128;
  constexpr int kBr = 32;
  constexpr int kBc = 32;
  constexpr int kPad = 8;
  constexpr int kLdm = HD + kPad;
  constexpr int kNBlocks = kBc / 8;     // 4
  constexpr int kHalfDBlocks = kHalfD / 8; // 16

  __shared__ __align__(16) __half sh_kv[kBc * kLdm];       // 16,896 B
  __shared__ __align__(16) float sh_s[2][kNBlocks][4][32]; //  4,096 B

  const long long q_tile = (long long)blockIdx.x;
  const long long h = (long long)blockIdx.y;
  const long long q_start = q_tile * kBr;
  if (q_start >= ntok) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int warp_m = warp >> 1; // 0..1
  const int warp_d = warp & 1;  // 0..1
  const int d_base = warp_d * kHalfD;
  const int gid = lane >> 2;   // 0..7
  const int tid_g = lane & 3;  // 0..3

  const long long kh = (q_head_base + h) / gqa - kv_head_base;
  const __half* __restrict__ kbase = keys + kh * HD;
  const __half* __restrict__ vbase = values + kh * HD;

  const long long row0 = q_start + warp_m * 16 + gid;
  const long long row1 = row0 + 8;
  const bool valid0 = (row0 < ntok);
  const bool valid1 = (row1 < ntok);
  const long long q_pos0 = pos_base + row0;
  const long long q_pos1 = pos_base + row1;

  // 1. 每个 warp 仅加载自己负责的一半 Q [16, 128] -> 32 regs
  std::uint32_t q_a0[kHalfDBlocks];
  std::uint32_t q_a1[kHalfDBlocks];
  const float* __restrict__ qptr0 = valid0 ? (q_batch + row0 * q_stride + h * HD + d_base) : nullptr;
  const float* __restrict__ qptr1 = valid1 ? (q_batch + row1 * q_stride + h * HD + d_base) : nullptr;
#pragma unroll
  for (int kd = 0; kd < kHalfDBlocks; ++kd) {
    const int c = kd * 8 + 2 * tid_g;
    if (valid0) {
      const float2 f2 = *reinterpret_cast<const float2*>(qptr0 + c);
      q_a0[kd] = pack_h2_u32(__float2half(f2.x), __float2half(f2.y));
    } else {
      q_a0[kd] = 0u;
    }
    if (valid1) {
      const float2 f2 = *reinterpret_cast<const float2*>(qptr1 + c);
      q_a1[kd] = pack_h2_u32(__float2half(f2.x), __float2half(f2.y));
    } else {
      q_a1[kd] = 0u;
    }
  }

  // 2. 每个 warp 仅累积自己负责的一半 O [16, 128] -> 64 regs
  float o[kHalfDBlocks][4];
#pragma unroll
  for (int nd = 0; nd < kHalfDBlocks; ++nd) {
    o[nd][0] = 0.0f;
    o[nd][1] = 0.0f;
    o[nd][2] = 0.0f;
    o[nd][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  const float scale_log2e = rsqrtf((float)HD) * 1.4426950408889634f;
  const long long last_q = (q_start + kBr - 1 < ntok) ? (q_start + kBr - 1) : (ntok - 1);
  const long long max_kv = pos_base + last_q + 1;
  constexpr int kVec8PerRow = HD / 8;     // 32
  constexpr int kTotalVec8 = kBc * kVec8PerRow;

  for (long long kv_start = 0; kv_start < max_kv; kv_start += kBc) {
    int any = 0;
    if (tid < kBr) {
      const long long row = q_start + tid;
      if (row < ntok) {
        const long long kv_hi = (kv_start + kBc - 1 < max_kv) ? (kv_start + kBc - 1) : (max_kv - 1);
        const long long qb_lo = (qsa_compress == 4) ? (kv_start >> 2) : (kv_start / qsa_compress);
        const long long qb_hi = (qsa_compress == 4) ? (kv_hi >> 2) : (kv_hi / qsa_compress);
        const unsigned char* pm = qsa_picked_batch + row * qsa_stride;
        if (qb_hi - qb_lo == 7 && ((reinterpret_cast<std::uintptr_t>(pm + qb_lo) & 7u) == 0u)) {
          any = (*reinterpret_cast<const std::uint64_t*>(pm + qb_lo) != 0ULL) ? 1 : 0;
        } else {
          for (long long qb = qb_lo; qb <= qb_hi; ++qb) {
            if (pm[qb] != 0) {
              any = 1;
              break;
            }
          }
        }
      }
    }
    if (!__syncthreads_or(any)) continue;

    const long long phys_base =
        (block_table != nullptr)
            ? (static_cast<long long>(block_table[kv_start / block_size]) * block_size +
               (kv_start % block_size))
            : kv_start;
    // 协作加载完整 K tile [32, 256] 到 sh_kv
#pragma unroll
    for (int idx = tid; idx < kTotalVec8; idx += 128) {
      const int r = idx / kVec8PerRow;
      const int c8 = idx - r * kVec8PerRow;
      const long long kv_pos = kv_start + r;
      __half2* dst = reinterpret_cast<__half2*>(sh_kv + r * kLdm + c8 * 8);
      if (kv_pos < max_kv) {
        load_kv8_to_h2(kbase + (phys_base + r) * kv_stride + c8 * 8, dst);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Tensor Core 计算半段 S = Q_half * K_half^T [16, 32]
    float s[kNBlocks][4];
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      s[nb][0] = 0.0f;
      s[nb][1] = 0.0f;
      s[nb][2] = 0.0f;
      s[nb][3] = 0.0f;
    }
#pragma unroll
    for (int kd = 0; kd < kHalfDBlocks; ++kd) {
      const std::uint32_t a0 = q_a0[kd];
      const std::uint32_t a1 = q_a1[kd];
      const int k_off = d_base + kd * 8 + 2 * tid_g;
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        const int r_kv = nb * 8 + gid;
        const std::uint32_t b0 =
            *reinterpret_cast<const std::uint32_t*>(sh_kv + r_kv * kLdm + k_off);
        mma_m16n8k8_f32_f16(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0, a1, b0,
                            s[nb][0], s[nb][1], s[nb][2], s[nb][3]);
      }
    }

    // 通过 sh_s (4 KB, 零 bank conflict) 合并 warp_d=0 与 warp_d=1 的部分点积
    if (warp_d == 0) {
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        sh_s[warp_m][nb][0][lane] = s[nb][0];
        sh_s[warp_m][nb][1][lane] = s[nb][1];
        sh_s[warp_m][nb][2][lane] = s[nb][2];
        sh_s[warp_m][nb][3][lane] = s[nb][3];
      }
    }
    __syncthreads();
    if (warp_d == 1) {
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        s[nb][0] += sh_s[warp_m][nb][0][lane];
        s[nb][1] += sh_s[warp_m][nb][1][lane];
        s[nb][2] += sh_s[warp_m][nb][2][lane];
        s[nb][3] += sh_s[warp_m][nb][3][lane];
        sh_s[warp_m][nb][0][lane] = s[nb][0];
        sh_s[warp_m][nb][1][lane] = s[nb][1];
        sh_s[warp_m][nb][2][lane] = s[nb][2];
        sh_s[warp_m][nb][3][lane] = s[nb][3];
      }
    }
    __syncthreads();
    if (warp_d == 0) {
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        s[nb][0] = sh_s[warp_m][nb][0][lane];
        s[nb][1] = sh_s[warp_m][nb][1][lane];
        s[nb][2] = sh_s[warp_m][nb][2][lane];
        s[nb][3] = sh_s[warp_m][nb][3][lane];
      }
    }

    // 在线 Softmax (ex2.approx.ftz.f32)
    const unsigned char* __restrict__ pm0 = valid0 ? (qsa_picked_batch + row0 * qsa_stride) : nullptr;
    const unsigned char* __restrict__ pm1 = valid1 ? (qsa_picked_batch + row1 * qsa_stride) : nullptr;
    float m0_loc = -INFINITY;
    float m1_loc = -INFINITY;
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      const long long col0 = kv_start + nb * 8 + 2 * tid_g;
      const long long col1 = col0 + 1;
      const long long qb0 = (qsa_compress == 4) ? (col0 >> 2) : (col0 / qsa_compress);
      const long long qb1 = (qsa_compress == 4) ? (col1 >> 2) : (col1 / qsa_compress);
      const bool ok00 = (col0 <= q_pos0) && (pm0 != nullptr && pm0[qb0] != 0);
      const bool ok01 = (col1 <= q_pos0) && (pm0 != nullptr && pm0[qb1] != 0);
      const bool ok10 = (col0 <= q_pos1) && (pm1 != nullptr && pm1[qb0] != 0);
      const bool ok11 = (col1 <= q_pos1) && (pm1 != nullptr && pm1[qb1] != 0);
      s[nb][0] = ok00 ? (s[nb][0] * scale_log2e) : -INFINITY;
      s[nb][1] = ok01 ? (s[nb][1] * scale_log2e) : -INFINITY;
      s[nb][2] = ok10 ? (s[nb][2] * scale_log2e) : -INFINITY;
      s[nb][3] = ok11 ? (s[nb][3] * scale_log2e) : -INFINITY;
      m0_loc = fmaxf(m0_loc, fmaxf(s[nb][0], s[nb][1]));
      m1_loc = fmaxf(m1_loc, fmaxf(s[nb][2], s[nb][3]));
    }
    m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffffu, m0_loc, 1));
    m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffffu, m0_loc, 2));
    m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffffu, m1_loc, 1));
    m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffffu, m1_loc, 2));

    const float m0_new = fmaxf(m0, m0_loc);
    const float m1_new = fmaxf(m1, m1_loc);
    const float alpha0 = (m0 == -INFINITY) ? 0.0f : pt10_fast_exp2f(m0 - m0_new);
    const float alpha1 = (m1 == -INFINITY) ? 0.0f : pt10_fast_exp2f(m1 - m1_new);

    float l0_loc = 0.0f;
    float l1_loc = 0.0f;
    std::uint32_t p_a0[kNBlocks];
    std::uint32_t p_a1[kNBlocks];
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      const float p0 = (s[nb][0] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][0] - m0_new);
      const float p1 = (s[nb][1] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][1] - m0_new);
      const float p2 = (s[nb][2] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][2] - m1_new);
      const float p3 = (s[nb][3] == -INFINITY) ? 0.0f : pt10_fast_exp2f(s[nb][3] - m1_new);
      l0_loc += p0 + p1;
      l1_loc += p2 + p3;
      p_a0[nb] = pack_h2_u32(__float2half(p0), __float2half(p1));
      p_a1[nb] = pack_h2_u32(__float2half(p2), __float2half(p3));
    }
    l0_loc += __shfl_xor_sync(0xffffffffu, l0_loc, 1);
    l0_loc += __shfl_xor_sync(0xffffffffu, l0_loc, 2);
    l1_loc += __shfl_xor_sync(0xffffffffu, l1_loc, 1);
    l1_loc += __shfl_xor_sync(0xffffffffu, l1_loc, 2);

    l0 = l0 * alpha0 + l0_loc;
    l1 = l1 * alpha1 + l1_loc;
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int nd = 0; nd < kHalfDBlocks; ++nd) {
      o[nd][0] *= alpha0;
      o[nd][1] *= alpha0;
      o[nd][2] *= alpha1;
      o[nd][3] *= alpha1;
    }

    __syncthreads();

    // 协作加载完整 V tile [32, 256] 到 sh_kv
#pragma unroll
    for (int idx = tid; idx < kTotalVec8; idx += 128) {
      const int r = idx / kVec8PerRow;
      const int c8 = idx - r * kVec8PerRow;
      const long long kv_pos = kv_start + r;
      __half2* dst = reinterpret_cast<__half2*>(sh_kv + r * kLdm + c8 * 8);
      if (kv_pos < max_kv) {
        load_kv8_to_h2(vbase + (phys_base + r) * kv_stride + c8 * 8, dst);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Tensor Core 累加半段 O += P * V_half
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      const std::uint32_t pa0 = p_a0[nb];
      const std::uint32_t pa1 = p_a1[nb];
      const int r0 = nb * 8 + 2 * tid_g;
      const int r1 = r0 + 1;
#pragma unroll
      for (int nd = 0; nd < kHalfDBlocks; ++nd) {
        const int col = d_base + nd * 8 + gid;
        const std::uint32_t b0 = pack_h2_u32(sh_kv[r0 * kLdm + col], sh_kv[r1 * kLdm + col]);
        mma_m16n8k8_f32_f16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0, pa1, b0,
                            o[nd][0], o[nd][1], o[nd][2], o[nd][3]);
      }
    }
    __syncthreads();
  }

  // 归一化 + Sigmoid Gate 各自写回负责的一半 D=[0..127] / [128..255]
  if (valid0) {
    const float inv_l0 = 1.0f / l0;
    const float* __restrict__ g0 = gates + row0 * gate_stride + h * HD + d_base;
    float* __restrict__ y0 = ys + row0 * y_stride + h * HD + d_base;
#pragma unroll
    for (int nd = 0; nd < kHalfDBlocks; ++nd) {
      const int c = nd * 8 + 2 * tid_g;
      y0[c] = (o[nd][0] * inv_l0) * __frcp_rn(1.0f + __expf(-g0[c]));
      y0[c + 1] = (o[nd][1] * inv_l0) * __frcp_rn(1.0f + __expf(-g0[c + 1]));
    }
  }
  if (valid1) {
    const float inv_l1 = 1.0f / l1;
    const float* __restrict__ g1 = gates + row1 * gate_stride + h * HD + d_base;
    float* __restrict__ y1 = ys + row1 * y_stride + h * HD + d_base;
#pragma unroll
    for (int nd = 0; nd < kHalfDBlocks; ++nd) {
      const int c = nd * 8 + 2 * tid_g;
      y1[c] = (o[nd][2] * inv_l1) * __frcp_rn(1.0f + __expf(-g1[c]));
      y1[c + 1] = (o[nd][3] * inv_l1) * __frcp_rn(1.0f + __expf(-g1[c + 1]));
    }
  }
}

bool prefill_flash_attn_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("PT10_PREFILL_FLASH_ATTN");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return enabled;
}

}  // namespace

void gpu_full_attn_batch_dense(const float* q_batch, std::int64_t q_stride, const float* keys,
                               const float* values, std::int64_t kv_stride, std::int64_t n_heads,
                               std::int64_t n_kv_heads, std::int64_t head_dim,
                               const float* gates, std::int64_t gate_stride, float* ys,
                               std::int64_t y_stride, std::int64_t ntok, std::uint32_t pos_base,
                               void* stream) {
  if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || n_heads % n_kv_heads != 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense: invalid geometry");
  }
  if (head_dim > 256) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_full_attn_batch_dense: head_dim must be <= 256");
  }
  if (ntok < 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense: ntok must be >= 0");
  }
  const std::int64_t q_dim = n_heads * head_dim;
  const std::int64_t kv_dim = n_kv_heads * head_dim;
  if (q_stride < q_dim || gate_stride < q_dim || y_stride < q_dim || kv_stride < kv_dim) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_full_attn_batch_dense: stride smaller than row length");
  }
  if (ntok == 0) return;
  if (q_batch == nullptr || keys == nullptr || values == nullptr || gates == nullptr ||
      ys == nullptr) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense: null pointer");
  }
  if (ntok > 0x7fffffffLL / n_heads) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense: grid overflow");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long pos_base_ll = (long long)pos_base;
  if (prefill_flash_attn_enabled() && ntok >= 64 && (head_dim == 128 || head_dim == 256) &&
      (q_stride % 4 == 0) && (kv_stride % 4 == 0) &&
      ((reinterpret_cast<std::uintptr_t>(q_batch) & 15u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(keys) & 15u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(values) & 15u) == 0)) {
    const dim3 fgrid((unsigned)((ntok + 63) / 64), (unsigned)n_heads);
    const dim3 fblock(128);
    if (head_dim == 128) {
      full_attn_flash_tc_kernel<128><<<fgrid, fblock, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, (long long)(n_heads / n_kv_heads), 0LL, 0LL);
    } else {
      full_attn_flash_tc_kernel<256><<<fgrid, fblock, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, (long long)(n_heads / n_kv_heads), 0LL, 0LL);
    }
    ck(cudaGetLastError(), "gpu_full_attn_batch_dense flash_tc launch");
    return;
  }
  const dim3 grid((unsigned)(ntok * n_heads));
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_batch_fast_kernel<1, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr);
    } else {
      full_attn_batch_fast_kernel<1, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr);
    }
  } else {
    if (head_dim == 256) {
      full_attn_batch_fast_kernel<2, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr);
    } else {
      full_attn_batch_fast_kernel<2, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_batch_dense launch");
}

void gpu_full_attn_batch_dense_dpos(const float* q_batch, std::int64_t q_stride, const float* keys,
                                    const float* values, std::int64_t kv_stride,
                                    std::int64_t n_heads, std::int64_t n_kv_heads,
                                    std::int64_t head_dim, const float* gates,
                                    std::int64_t gate_stride, float* ys, std::int64_t y_stride,
                                    std::int64_t ntok, const std::int32_t* d_pos_base,
                                    void* stream) {
  if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || n_heads % n_kv_heads != 0 ||
      head_dim > 256 || ntok < 0 || d_pos_base == nullptr) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense_dpos: invalid args");
  }
  if (ntok == 0) return;
  const dim3 grid((unsigned)(ntok * n_heads));
  const dim3 block(kAttnThreads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_batch_fast_kernel<1, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base);
    } else {
      full_attn_batch_fast_kernel<1, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base);
    }
  } else {
    if (head_dim == 256) {
      full_attn_batch_fast_kernel<2, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base);
    } else {
      full_attn_batch_fast_kernel<2, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, keys, values, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_batch_dense_dpos launch");
}

// M23-1: FP16 KV Cache 批量稠密在线 Softmax（用于 ntok < 64 或 MTP Verify d_pos）
template <int VEC, bool FULL>
__global__ __launch_bounds__(kAttnThreads) void full_attn_batch_fast_kv_f16_kernel(
    const float* __restrict__ q_batch, long long q_stride, const __half* __restrict__ keys,
    const __half* __restrict__ values, long long kv_stride, long long n_heads,
    long long n_kv_heads, long long head_dim, const float* __restrict__ gates,
    long long gate_stride, float* __restrict__ ys, long long y_stride, long long pos_base,
    const std::int32_t* __restrict__ d_pos_base, long long gqa, long long q_head_base,
    long long kv_head_base, const std::int32_t* __restrict__ block_table, long long block_size) {
  constexpr int kVecDim = 4 * VEC;
  __shared__ float sh_m[kAttnWarps];
  __shared__ float sh_l[kAttnWarps];
  __shared__ float sh_acc[kAttnWarps * kAttnShStride];

  const long long blk = (long long)blockIdx.x;
  const long long t = blk / n_heads;
  const long long h = blk - t * n_heads;
  const long long pb = (d_pos_base != nullptr) ? static_cast<long long>(*d_pos_base) : pos_base;
  const long long n_pos = pb + t + 1;
  const float* q = q_batch + t * q_stride;
  const float* gate = gates + t * gate_stride;
  float* y = ys + t * y_stride;

  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long kh = (q_head_base + h) / gqa - kv_head_base;
  const float* qh = q + h * head_dim;
  const __half* kbase = keys + kh * head_dim;
  const __half* vbase = values + kh * head_dim;
  const int dim_base = lane * kVecDim;
  const bool lane_full = FULL || (dim_base + kVecDim <= (int)head_dim);

  float qreg[kVecDim];
  if (lane_full) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float4 qv = *reinterpret_cast<const float4*>(qh + dim_base + 4 * j);
      qreg[4 * j + 0] = qv.x;
      qreg[4 * j + 1] = qv.y;
      qreg[4 * j + 2] = qv.z;
      qreg[4 * j + 3] = qv.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVecDim; ++i) {
      const int d = dim_base + i;
      qreg[i] = (d < (int)head_dim) ? qh[d] : 0.0f;
    }
  }

  const float scale = rsqrtf((float)head_dim);
  float m = -INFINITY;
  float l = 0.0f;
  float acc[kVecDim];
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;

  for (long long pos = warp; pos < n_pos; pos += kAttnWarps) {
    const long long phys_pos =
        (block_table != nullptr)
            ? (static_cast<long long>(block_table[pos / block_size]) * block_size +
               (pos % block_size))
            : pos;
    const __half* kk = kbase + phys_pos * kv_stride;
    float dot = 0.0f;
    if (lane_full) {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const __half2* kh2 = reinterpret_cast<const __half2*>(kk + dim_base + 4 * j);
        const float2 f0 = __half22float2(kh2[0]);
        const float2 f1 = __half22float2(kh2[1]);
        dot += qreg[4 * j + 0] * f0.x + qreg[4 * j + 1] * f0.y +
               qreg[4 * j + 2] * f1.x + qreg[4 * j + 3] * f1.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) {
        const int d = dim_base + i;
        if (d < (int)head_dim) dot += qreg[i] * __half2float(kk[d]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float s = dot * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    const float p = expf(s - m_new);
    l = l * alpha + p;
    const __half* vv = vbase + phys_pos * kv_stride;
    if (lane_full) {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const __half2* vh2 = reinterpret_cast<const __half2*>(vv + dim_base + 4 * j);
        const float2 f0 = __half22float2(vh2[0]);
        const float2 f1 = __half22float2(vh2[1]);
        acc[4 * j + 0] = acc[4 * j + 0] * alpha + p * f0.x;
        acc[4 * j + 1] = acc[4 * j + 1] * alpha + p * f0.y;
        acc[4 * j + 2] = acc[4 * j + 2] * alpha + p * f1.x;
        acc[4 * j + 3] = acc[4 * j + 3] * alpha + p * f1.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) {
        const int d = dim_base + i;
        if (d < (int)head_dim) acc[i] = acc[i] * alpha + p * __half2float(vv[d]);
      }
    }
    m = m_new;
  }

  if (lane == 0) {
    sh_m[warp] = m;
    sh_l[warp] = l;
  }
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) {
    const int d = dim_base + i;
    if (d < (int)head_dim) sh_acc[warp * kAttnShStride + d] = acc[i];
  }
  __syncthreads();
  float gmax = -INFINITY;
#pragma unroll
  for (int w = 0; w < kAttnWarps; ++w) gmax = fmaxf(gmax, sh_m[w]);
  if (tid < (int)head_dim) {
    const int d = tid;
    float denom = 0.0f;
    float numer = 0.0f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      const float mw = sh_m[w];
      if (mw == -INFINITY) continue;
      const float f = expf(mw - gmax);
      denom += sh_l[w] * f;
      numer += sh_acc[w * kAttnShStride + d] * f;
    }
    const float res = numer / denom;
    const long long off = h * head_dim + d;
    y[off] = res / (1.0f + expf(-gate[off]));
  }
}

void gpu_full_attn_batch_dense_kv_f16(const float* q_batch, std::int64_t q_stride,
                                      const void* keys_f16, const void* values_f16,
                                      std::int64_t kv_stride, std::int64_t n_heads,
                                      std::int64_t n_kv_heads, std::int64_t head_dim,
                                      const float* gates, std::int64_t gate_stride, float* ys,
                                      std::int64_t y_stride, std::int64_t ntok,
                                      std::uint32_t pos_base, void* stream, std::int64_t gqa,
                                      std::int64_t q_head_base, std::int64_t kv_head_base,
                                      const std::int32_t* block_table, std::int64_t block_size,
                                      const unsigned char* qsa_picked_batch,
                                      std::int64_t qsa_stride, std::int64_t qsa_compress) {
  if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (gqa <= 0 && n_heads % n_kv_heads != 0) || head_dim > 256 || ntok < 0 ||
      (block_table != nullptr && block_size <= 0) ||
      (qsa_picked_batch != nullptr && (qsa_stride <= 0 || qsa_compress <= 0))) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_batch_dense_kv_f16: invalid args");
  }
  if (ntok == 0) return;
  const long long eff_gqa = (gqa > 0) ? (long long)gqa : (long long)(n_heads / n_kv_heads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const __half* kf = static_cast<const __half*>(keys_f16);
  const __half* vf = static_cast<const __half*>(values_f16);
  const long long pos_base_ll = (long long)pos_base;
  if (qsa_picked_batch != nullptr) {
    if (!(head_dim == 128 || head_dim == 256) || (q_stride % 4 != 0) || (kv_stride % 4 != 0) ||
        (block_table != nullptr && (block_size <= 0 || (block_size % 32) != 0))) {
      throw Error(Error::Code::InvalidArgument,
                  "gpu_full_attn_batch_dense_kv_f16: unsupported QSA flash_tc geometry");
    }
    const dim3 fgrid((unsigned)((ntok + 63) / 64), (unsigned)n_heads);
    const dim3 fblock(128);
    if (head_dim == 128) {
      full_attn_flash_tc_kernel<128, __half, true><<<fgrid, fblock, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size, qsa_picked_batch, (long long)qsa_stride,
          (long long)qsa_compress);
    } else {
      const dim3 fgrid32((unsigned)((ntok + 31) / 32), (unsigned)n_heads);
      full_attn_flash_tc_d2_qsa_f16_kernel<<<fgrid32, fblock, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size, qsa_picked_batch, (long long)qsa_stride,
          (long long)qsa_compress);
    }
    ck(cudaGetLastError(), "gpu_full_attn_batch_dense_kv_f16 qsa flash_tc launch");
    return;
  }
  if (prefill_flash_attn_enabled() && ntok >= 64 && (head_dim == 128 || head_dim == 256) &&
      (q_stride % 4 == 0) && (kv_stride % 4 == 0) &&
      (block_table == nullptr || (block_size > 0 && (block_size % 32) == 0)) &&
      ((reinterpret_cast<std::uintptr_t>(q_batch) & 15u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(kf) & 7u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(vf) & 7u) == 0)) {
    const dim3 fgrid((unsigned)((ntok + 63) / 64), (unsigned)n_heads);
    const dim3 fblock(128);
    if (head_dim == 128) {
      full_attn_flash_tc_kernel<128, __half><<<fgrid, fblock, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    } else {
      full_attn_flash_tc_kernel<256, __half><<<fgrid, fblock, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, gates, (long long)gate_stride, ys, (long long)y_stride,
          (long long)ntok, pos_base_ll, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    }
    ck(cudaGetLastError(), "gpu_full_attn_batch_dense_kv_f16 flash_tc launch");
    return;
  }
  const dim3 grid((unsigned)(ntok * n_heads));
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_batch_fast_kv_f16_kernel<1, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_batch_fast_kv_f16_kernel<1, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  } else {
    if (head_dim == 256) {
      full_attn_batch_fast_kv_f16_kernel<2, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_batch_fast_kv_f16_kernel<2, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, pos_base_ll, nullptr, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_batch_dense_kv_f16 launch");
}

void gpu_full_attn_batch_dense_kv_f16_dpos(const float* q_batch, std::int64_t q_stride,
                                           const void* keys_f16, const void* values_f16,
                                           std::int64_t kv_stride, std::int64_t n_heads,
                                           std::int64_t n_kv_heads, std::int64_t head_dim,
                                           const float* gates, std::int64_t gate_stride, float* ys,
                                           std::int64_t y_stride, std::int64_t ntok,
                                           const std::int32_t* d_pos_base, void* stream,
                                           std::int64_t gqa, std::int64_t q_head_base,
                                           std::int64_t kv_head_base,
                                           const std::int32_t* block_table,
                                           std::int64_t block_size) {
  if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (gqa <= 0 && n_heads % n_kv_heads != 0) || head_dim > 256 || ntok < 0 ||
      d_pos_base == nullptr || (block_table != nullptr && block_size <= 0)) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_full_attn_batch_dense_kv_f16_dpos: invalid args");
  }
  if (ntok == 0) return;
  const long long eff_gqa = (gqa > 0) ? (long long)gqa : (long long)(n_heads / n_kv_heads);
  const dim3 grid((unsigned)(ntok * n_heads));
  const dim3 block(kAttnThreads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const __half* kf = static_cast<const __half*>(keys_f16);
  const __half* vf = static_cast<const __half*>(values_f16);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_batch_fast_kv_f16_kernel<1, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_batch_fast_kv_f16_kernel<1, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  } else {
    if (head_dim == 256) {
      full_attn_batch_fast_kv_f16_kernel<2, true><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_batch_fast_kv_f16_kernel<2, false><<<grid, block, 0, s>>>(
          q_batch, (long long)q_stride, kf, vf, (long long)kv_stride, (long long)n_heads,
          (long long)n_kv_heads, (long long)head_dim, gates, (long long)gate_stride, ys,
          (long long)y_stride, 0, d_pos_base, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_batch_dense_kv_f16_dpos launch");
}

}  // namespace pt10::kernels
