// SPDX-License-Identifier: Apache-2.0
// 自写（照配方重写）：head-dim 256 的 Q8_0 FlashAttention（decode/prefill 通用稠密路径）。
// 背景：shale 的 fattn_q8_sm75 只保证 head-dim 128 的移植路径；目标模型 Qwen4 head_dim=256，
// 因此 d256 不复用 shale 代码行，按「Q8_0 KV + int8/dp4a 点积 + 在线 softmax（log2 域）」
// 配方从零重写。T10（sm_75）：无 bf16 Tensor Core / cp.async / mma.m16n8k16；这里用 int8 dp4a。
// 算法：每 CTA = (query token, query head)，256 线程 = 8 warp；每个 warp 独立处理一部分 key，
// 在寄存器里累积 8 个输出维度（lane*8..+7）并做在线 softmax；最后在共享内存里按 m/l 合并 8 个 warp。
// QK 点积：q 先按 32 值块量化成 int8（scale=amax/127）；k 是 Q8_0 块（codes + fp16 scale）；
// 每 lane 用 2 条 dp4a 处理自己的 8 维，warp 归约得到分数。PV 用 fp32 权重乘 V（int8*scale）累加。
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "block_decode.hpp"

namespace pt10::kernels {
namespace {

constexpr int kD = 256;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;

struct FattnD256Params {
  const float* q;
  const int8_t* kc;
  const uint16_t* ks;
  const int8_t* vc;
  const uint16_t* vs;
  float* out;
  float* ml_out;
  std::size_t kv_stride;
  std::size_t sc_stride;
  int pos;
  int n_head;
  int kv_heads;
  float scale_log2e;
  int ring_mask;
  bool whole;
};

__device__ __forceinline__ int ld_i32_u(const int8_t* p) {
  const uint32_t u = (uint32_t)(uint8_t)p[0] | ((uint32_t)(uint8_t)p[1] << 8) |
                     ((uint32_t)(uint8_t)p[2] << 16) | ((uint32_t)(uint8_t)p[3] << 24);
  return (int)u;
}

__global__ void __launch_bounds__(kThreads)
fattn_d256_rewrite_kernel(FattnD256Params p) {
  const int qi = blockIdx.x;
  const int qh = blockIdx.y;
  const int G = p.n_head / p.kv_heads;
  const int kvh = qh / G;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) int8_t s_q8[kD];
  __shared__ float s_qd[8];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][kD];

  const float* qrow = p.q + ((std::size_t)qi * p.n_head + qh) * kD;

  // 1) q 按 32 值块量化为 int8（8 个块，前 8 个线程各处理一块）。
  if (tid < 8) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float v = fabsf(qrow[tid * 32 + i]);
      amax = v > amax ? v : amax;
    }
    const float d = amax / 127.0f;
    const float id = amax == 0.0f ? 0.0f : 1.0f / d;
    s_qd[tid] = d;
    for (int i = 0; i < 32; ++i) {
      int qv = (int)roundf(qrow[tid * 32 + i] * id);
      qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
      s_q8[tid * 32 + i] = (int8_t)qv;
    }
  }
  __syncthreads();

  const int* q8i = reinterpret_cast<const int*>(s_q8 + lane * 8);
  const int q0 = q8i[0];
  const int q1 = q8i[1];
  const int qblk = lane >> 2;  // lane*8 / 32
  const float qd = s_qd[qblk];

  const int end = p.whole ? (p.pos) : (p.pos + qi + 1);
  // 注：p.pos 在入口已描述为 cache 行数上限 N_kv（由入口把 n_kv=pos+n 传入）；这里用 p.whole 时覆盖全部。
  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.0f;

  for (int t = warp; t < end; t += kWarps) {
    const int row = p.ring_mask ? (t & p.ring_mask) : t;
    const int8_t* kptr = p.kc + (std::size_t)row * p.kv_stride + (std::size_t)kvh * kD + lane * 8;
    const int k0 = ld_i32_u(kptr);
    const int k1 = ld_i32_u(kptr + 4);
    int dot = __dp4a(k0, q0, 0);
    dot = __dp4a(k1, q1, dot);
    const float kscale = pt10_half_to_float(p.ks[(std::size_t)row * p.sc_stride + (std::size_t)kvh * 8 + qblk]);
    float partial = (float)dot * kscale * qd;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
    const float score = __shfl_sync(0xFFFFFFFFu, partial, 0) * p.scale_log2e;

    const float m_new = fmaxf(m_w, score);
    const float alpha = (m_w > -1e30f && m_new > -1e30f) ? exp2f(m_w - m_new) : 0.0f;
    const float pw = (m_new > -1e30f) ? exp2f(score - m_new) : 0.0f;
    l_w = l_w * alpha + pw;
    m_w = m_new;

    const float vscale = pt10_half_to_float(p.vs[(std::size_t)row * p.sc_stride + (std::size_t)kvh * 8 + qblk]);
    const int8_t* vptr = p.vc + (std::size_t)row * p.kv_stride + (std::size_t)kvh * kD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[i] = o[i] * alpha + pw * ((float)vptr[i] * vscale);
    }
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = o[i];
  __syncthreads();

  float* dst = p.out + ((std::size_t)qi * p.n_head + qh) * kD;
  {
    float mmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float a = (s_m[w] > -1e30f && mmax > -1e30f) ? exp2f(s_m[w] - mmax) : 0.0f;
      lsum += s_l[w] * a;
      acc += s_acc[w][tid] * a;
    }
    dst[tid] = lsum > 0.0f ? (acc / lsum) : 0.0f;
    if (p.ml_out && tid == 0) {
      const std::size_t hidx = (std::size_t)qi * p.n_head + qh;
      p.ml_out[hidx * 2 + 0] = (mmax > -1e30f) ? (mmax * 0.6931471805599453f) : -INFINITY;
      p.ml_out[hidx * 2 + 1] = lsum;
    }
  }
}

}  // namespace

bool fattn_q8_dense_d256_rewritten(const float* q, KvQ8 kq8, KvQ8 vq8, std::int64_t pos, int n, float* out, int dim,
                                   int n_head, int kv_heads, float scale, void* stream, bool whole, float* ml_out,
                                   int ring) {
  if (dim != kD) return false;
  if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !out) return false;
  if (n <= 0 || pos + n <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
  if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
  if (ring > 0 && (ring & (ring - 1)) != 0) return false;
  const int G = n_head / kv_heads;
  if (G != 1 && G != 2 && G != 4 && G != 8) return false;

  const std::size_t kv_stride = kq8.rs ? kq8.rs : (std::size_t)kv_heads * kD;
  const std::size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
  const long long n_kv = (long long)(pos + n);
  if (ring > 0 && n_kv > ring) {
    // ring 模式下只允许访问 ring 行以内的位置（调用方负责保证）。
  }
  FattnD256Params p{};
  p.q = q;
  p.kc = kq8.codes;
  p.ks = kq8.scales;
  p.vc = vq8.codes;
  p.vs = vq8.scales;
  p.out = out;
  p.ml_out = ml_out;
  p.kv_stride = kv_stride;
  p.sc_stride = sc_stride;
  p.pos = (whole ? (int)n_kv : (int)pos);
  p.n_head = n_head;
  p.kv_heads = kv_heads;
  p.scale_log2e = scale * 1.4426950408889634f;
  p.ring_mask = (ring > 0) ? (ring - 1) : 0;
  p.whole = whole;
  // 非 whole 时，end 按 per-token 因果计算：pos + qi + 1；whole 时覆盖 [0, pos+n)。
  if (whole) {
    p.pos = (int)n_kv;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const dim3 grid((unsigned)n, (unsigned)n_head);
  fattn_d256_rewrite_kernel<<<grid, kThreads, 0, s>>>(p);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace pt10::kernels
