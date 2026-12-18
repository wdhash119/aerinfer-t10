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

#include <cuda_runtime.h>

#include <cstdint>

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

// 每 block 一行 down[r, :]，8 个 warp 处理 8 个 token（t=warp,warp+8,...）。
// USE_SHARED=true 时把该行缓存到 shared（宽度 <= 48KB 时由 host 选择）。
template <bool USE_SHARED>
__global__ void hc_lo_batch_kernel(const float* __restrict__ down, long long streams,
                                   long long hidden, long long lowrank, long long ntok,
                                   const float* __restrict__ xn, float* __restrict__ lo) {
  const long long r = (long long)blockIdx.x;
  if (r >= lowrank) return;
  const long long width = streams * hidden;
  const float* row = down + r * width;
  extern __shared__ float sh_row[];
  if (USE_SHARED) {
    for (long long i = threadIdx.x; i < width; i += blockDim.x) sh_row[i] = row[i];
    __syncthreads();
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (long long t = warp; t < ntok; t += 8) {
    const float* xnb = xn + t * width;
    float p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const long long tid = lane + 32 * k;
      float acc = 0.0f;
      for (long long i = tid; i < width; i += 256) {
        const float w = USE_SHARED ? sh_row[i] : row[i];
        acc += w * xnb[i];
      }
      p[k] = acc;
    }
    const float v0 = warp256_tree_sum(p);
    if (lane == 0) {
      const float v = v0 / (float)streams;
      lo[t * lowrank + r] = v / (1.0f + expf(-v));
    }
  }
}

// 每 block 一行 up[i, :]，8 个 warp 处理 8 个 token。SMALL=true（lowrank<=256）时把
// 8 个权重槽位（每位 1 个低秩元素）预加载到寄存器跨 token 复用。
template <bool SMALL>
__global__ void hc_gate_batch_kernel(const float* __restrict__ up, long long streams,
                                     long long hidden, long long lowrank, long long ntok,
                                     const float* __restrict__ lo, float* __restrict__ gate) {
  const long long i = (long long)blockIdx.x;
  const long long width = streams * hidden;
  if (i >= width) return;
  const float* row = up + i * lowrank;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float wreg[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) wreg[k] = 0.0f;
  if (SMALL) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const long long tid = lane + 32 * k;
      if (tid < lowrank) wreg[k] = row[tid];
    }
  }
  for (long long t = warp; t < ntok; t += 8) {
    const float* lob = lo + t * lowrank;
    float p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const long long tid = lane + 32 * k;
      float acc = 0.0f;
      if (SMALL) {
        if (tid < lowrank) acc += wreg[k] * lob[tid];
      } else {
        for (long long r = tid; r < lowrank; r += 256) acc += row[r] * lob[r];
      }
      p[k] = acc;
    }
    const float v = warp256_tree_sum(p);
    if (lane == 0) gate[t * width + i] = 1.0f / (1.0f + expf(-v));
  }
}

__global__ void hc_mixed_batch_kernel(long long streams, long long hidden, long long ntok,
                                      const float* __restrict__ gate, const float* __restrict__ xn,
                                      float* __restrict__ mixed) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ntok * hidden) return;
  const long long t = idx / hidden;
  const long long d = idx % hidden;
  const long long width = streams * hidden;
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    acc += gate[t * width + c * hidden + d] * xn[t * width + c * hidden + d];
  }
  mixed[t * hidden + d] = acc / (float)streams;
}

template <bool USE_SHARED>
__global__ void hc_inject_batch_kernel(const float* __restrict__ inject_rows, long long streams,
                                       long long hidden, long long ntok,
                                       const float* __restrict__ xn,
                                       float* __restrict__ inject_out) {
  const long long c = (long long)blockIdx.x;
  if (c >= streams) return;
  const long long width = streams * hidden;
  const float* row = inject_rows + c * width;
  extern __shared__ float sh_row[];
  if (USE_SHARED) {
    for (long long i = threadIdx.x; i < width; i += blockDim.x) sh_row[i] = row[i];
    __syncthreads();
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (long long t = warp; t < ntok; t += 8) {
    const float* xnb = xn + t * width;
    float p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const long long tid = lane + 32 * k;
      float acc = 0.0f;
      for (long long i = tid; i < width; i += 256) {
        const float w = USE_SHARED ? sh_row[i] : row[i];
        acc += w * xnb[i];
      }
      p[k] = acc;
    }
    const float v0 = warp256_tree_sum(p);
    if (lane == 0) {
      const float v = v0 / (float)streams;
      inject_out[t * streams + c] = 2.0f / (1.0f + expf(-v));
    }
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
template <int HDK>
__global__ void gdn_state_reg_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, long long v_offset,
                                     long long q_stride, long long k_stride, long long v_stride,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ beta, float* __restrict__ ssm,
                                     long long v_heads, long long hd_v, long long ntok,
                                     float* __restrict__ out, long long out_stride) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  float* S = ssm + hv * hd_v * HDK + dv * HDK;
  float sreg[HDK];
#pragma unroll
  for (int dk = 0; dk < HDK; ++dk) sreg[dk] = S[dk];
  for (long long t = 0; t < ntok; ++t) {
    const float* qh = q + t * q_stride + hv * HDK;
    const float* kh = k + t * k_stride + hv * HDK;
    const float* vh = v + t * v_stride + v_offset + hv * hd_v;
    const float a = alpha[t * v_heads + hv];
    const float b = beta[t * v_heads + hv];
    float pred = 0.0f;
#pragma unroll
    for (int dk = 0; dk < HDK; ++dk) pred += sreg[dk] * kh[dk];
    const float delta = b * (vh[dv] - a * pred);
    float o = 0.0f;
#pragma unroll
    for (int dk = 0; dk < HDK; ++dk) {
      const float val = a * sreg[dk] + delta * kh[dk];
      sreg[dk] = val;
      o += val * qh[dk];
    }
    out[t * out_stride + hv * hd_v + dv] = o;
  }
#pragma unroll
  for (int dk = 0; dk < HDK; ++dk) S[dk] = sreg[dk];
}

__global__ void gdn_state_gen_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, long long v_offset,
                                     long long q_stride, long long k_stride, long long v_stride,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ beta, float* __restrict__ ssm,
                                     long long v_heads, long long hd_v, long long hd_k,
                                     long long ntok, float* __restrict__ out,
                                     long long out_stride) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  float* S = ssm + hv * hd_v * hd_k;
  for (long long t = 0; t < ntok; ++t) {
    const float* qh = q + t * q_stride + hv * hd_k;
    const float* kh = k + t * k_stride + hv * hd_k;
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
                   float* xn, float* lo, float* gate, float* inject_out, void* stream) {
  if (ntok <= 0) return;
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::hc_read_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long width = streams * hidden;
  const bool use_shared = static_cast<std::size_t>(width) * sizeof(float) <= 48u * 1024u;

  // xn
  hc_xn_batch_kernel<<<grid_ceil(ntok * streams, 8), kThreads, 0, s>>>(
      stacks_dev, norm, streams, hidden, offset, eps, ntok, xn);
  ck(cudaGetLastError(), "hc_xn_batch launch");
  // lo
  const int lo_blocks = static_cast<int>(lowrank);
  if (use_shared) {
    hc_lo_batch_kernel<true><<<lo_blocks, kThreads, static_cast<std::size_t>(width) * sizeof(float), s>>>(
        down, streams, hidden, lowrank, ntok, xn, lo);
  } else {
    hc_lo_batch_kernel<false><<<lo_blocks, kThreads, 0, s>>>(
        down, streams, hidden, lowrank, ntok, xn, lo);
  }
  ck(cudaGetLastError(), "hc_lo_batch launch");
  // gate
  if (lowrank <= 256) {
    hc_gate_batch_kernel<true><<<grid_ceil(width, 1), kThreads, 0, s>>>(
        up, streams, hidden, lowrank, ntok, lo, gate);
  } else {
    hc_gate_batch_kernel<false><<<grid_ceil(width, 1), kThreads, 0, s>>>(
        up, streams, hidden, lowrank, ntok, lo, gate);
  }
  ck(cudaGetLastError(), "hc_gate_batch launch");
  // mixed
  hc_mixed_batch_kernel<<<grid_ceil(ntok * hidden, kThreads), kThreads, 0, s>>>(
      streams, hidden, ntok, gate, xn, mixed);
  ck(cudaGetLastError(), "hc_mixed_batch launch");
  // inject（可空：与旧 hc_read_launch 条件一致）
  if (inject_rows != nullptr && inject_out != nullptr) {
    const int inj_blocks = static_cast<int>(streams);
    if (use_shared) {
      hc_inject_batch_kernel<true><<<inj_blocks, kThreads,
                                     static_cast<std::size_t>(width) * sizeof(float), s>>>(
          inject_rows, streams, hidden, ntok, xn, inject_out);
    } else {
      hc_inject_batch_kernel<false><<<inj_blocks, kThreads, 0, s>>>(
          inject_rows, streams, hidden, ntok, xn, inject_out);
    }
    ck(cudaGetLastError(), "hc_inject_batch launch");
  }
}

void hc_write_batch(const float* const* stacks_dev, const float* y, const float* inject,
                    long long streams, long long hidden, long long ntok, void* stream) {
  if (ntok <= 0) return;
  if (streams <= 0 || hidden <= 0) {
    throw Error(Error::Code::InvalidArgument, "prefill::hc_write_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  hc_write_batch_kernel<<<grid_ceil(ntok * streams * hidden, kThreads), kThreads, 0, s>>>(
      stacks_dev, y, inject, streams, hidden, ntok);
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
                          const float* alpha, const float* beta, float* ssm, long long v_heads,
                          long long hd_v, long long hd_k, long long ntok, float* out,
                          long long out_stride, void* stream) {
  if (ntok <= 0) return;
  if (v_heads <= 0 || hd_v <= 0 || hd_k <= 0 || hd_v > 256) {
    throw Error(Error::Code::InvalidArgument, "prefill::gdn_state_step_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const dim3 grid((unsigned)v_heads);
  const dim3 block((unsigned)hd_v);
  switch (hd_k) {
    case 4:
      gdn_state_reg_kernel<4><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                      v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                      ntok, out, out_stride);
      break;
    case 8:
      gdn_state_reg_kernel<8><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                      v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                      ntok, out, out_stride);
      break;
    case 16:
      gdn_state_reg_kernel<16><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                       ntok, out, out_stride);
      break;
    case 32:
      gdn_state_reg_kernel<32><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                       ntok, out, out_stride);
      break;
    case 64:
      gdn_state_reg_kernel<64><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                       v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                       ntok, out, out_stride);
      break;
    case 128:
      gdn_state_reg_kernel<128><<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride,
                                                        v_stride, alpha, beta, ssm, v_heads, hd_v,
                                                        ntok, out, out_stride);
      break;
    default:
      gdn_state_gen_kernel<<<grid, block, 0, s>>>(q, k, v, v_offset, q_stride, k_stride, v_stride,
                                                   alpha, beta, ssm, v_heads, hd_v, hd_k, ntok,
                                                   out, out_stride);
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
}  // namespace pt10::model::prefill
