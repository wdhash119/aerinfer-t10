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

#include <cuda_runtime.h>

#include <cstdint>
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
  const dim3 grid((unsigned)(ntok * n_heads));
  const dim3 block(kAttnThreads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long pos_base_ll = (long long)pos_base;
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

}  // namespace pt10::kernels
