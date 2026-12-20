// SPDX-License-Identifier: Apache-2.0
// GPU 非 GEMV 算子实现（M2-2，owner: w-kernel2）。
//
// 参考依据（逐条对齐，全部小片段 grep 定位后读取核实）：
//   - sigmoid/silu/softplus/rmsnorm/l2norm/rope/moe_route：src/model/ops.cpp（M2-1 CPU 参考）
//     - rmsnorm：ops.cpp:27-33（y = x * rsqrt(mean+eps) * w，顺序求和）
//     - l2norm_scaled：ops.cpp:65-70（sum + eps，eps=1e-6）
//     - rope split-half：ops.cpp:44-58（p 与 p+half 配对，inv_freq = theta^(-2j/rotary_dim)）
//     - moe_route：ops.cpp:86-165（softmax/sigmoid 打分、group 约束、top-k、renormalize、
//       tie-break：分数降序、同分按 expert 升序）
//   - conv1d + fused SiLU：model.cpp:158-185（taps 最旧→最新，hist 为 [K-1, ch] 行主）+
//     ninfer-t10 src/ops/kernel/causal_conv1d.cuh（SiLU = x/(1+exp(-x)) fp32，无多项式近似）
//   - GDN 门控/递推/gated norm：model.cpp:196-275（beta=sigmoid(ba[hv])，
//     alpha=exp(-exp(a_log)*softplus(ba[vh+hv]+dt_bias))；S[dv,dk] 行主；
//     pred=Σ_k S·k；delta=beta*(v-alpha*pred)；S=alpha*S+delta⊗k；out=S·q）
//     + ninfer-t10 src/ops/linear_attention/gated_delta_net/{common,recurrent}.cuh
//   - FullAttention：model.cpp:355-425（q/k norm + partial RoPE 后，GQA 分组 softmax 因果
//     注意力，inv_sqrt_hd，输出 × sigmoid(gate)，gate 按 head 交错存于 attn_q 的 gate 半区）
//   - HC read/write：hyper_connection.cpp:42-116（xn=xs/rms*(offset+norm)，offset=1；
//     lo=silu(down·xn/n)；gate=sigmoid(up·lo)；mixed=(1/n)Σ gate*xn；
//     inject=2*sigmoid(inject·xn/n)；write: stack[c,d]+=y[d]*inject[c]）
//     + ninfer-t10 include/ninfer/ops/hyper_connection.h:13-42（Apache-2.0）
//   - QSA indexer block 选择：ops.cpp:167-220（block 分数=块内各位置 q·k 的最大值；
//     候选块 [0, center_block]；稳定排序（分数降序、同分块号升序）；center_block 恒选；
//     budget=max(1, block_budget)；输出升序块号）
//     + ninfer-t10 src/ops/qsa_indexer/qsa_indexer.cu（block 选择语义，qsa_index_topk/budget 口径）
//   - embedding/lm_head/final norm：model.cpp:718+（行主序、分块遍历）
//
// 数值口径（docs/CONTRACTS.md 三·1）：默认不开 fast math；归约顺序与 CPU 参考一致
// （块内顺序求和 + 固定树归约），逐元素函数用与参考相同的 float 运算。

#include "gpu_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#include "pt10/types.hpp"

#include "block_decode.hpp"

namespace pt10::kernels {
namespace {

using pt10::Error;

constexpr int kThreads = 256;

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }
}

// ---------------------------------------------------------------------------
// 基础逐元素算子
// ---------------------------------------------------------------------------

__global__ void sigmoid_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void silu_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  y[i] = v / (1.0f + expf(-v));
}

__global__ void softplus_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  y[i] = (v > 20.0f) ? v : log1pf(expf(v));
}

// ---------------------------------------------------------------------------
// 逐行 RMSNorm / L2 norm（每 block 一行；block 内固定树归约，与 dot_f32_kernel 同法）
// ---------------------------------------------------------------------------

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                               long long rows, long long cols, float eps, float* __restrict__ y) {
  const long long r = (long long)blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + r * cols;
  float sum = 0.0f;
  for (long long i = threadIdx.x; i < cols; i += blockDim.x) {
    const float v = xr[i];
    sum += v * v;
  }
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(red[0] / (float)cols + eps);
  float* yr = y + r * cols;
  for (long long i = threadIdx.x; i < cols; i += blockDim.x) {
    const float w = weight != nullptr ? weight[i] : 1.0f;
    yr[i] = xr[i] * inv * w;
  }
}

__global__ void l2norm_kernel(float* __restrict__ v, long long rows, long long cols, float eps,
                              float scale) {
  const long long r = (long long)blockIdx.x;
  if (r >= rows) return;
  float* vr = v + r * cols;
  float sum = 0.0f;
  for (long long i = threadIdx.x; i < cols; i += blockDim.x) {
    const float t = vr[i];
    sum += t * t;
  }
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = scale / sqrtf(red[0] + eps);
  for (long long i = threadIdx.x; i < cols; i += blockDim.x) vr[i] *= inv;
}

// ---------------------------------------------------------------------------
// partial RoPE（split-half NeoX；q/k 同 kernel，按行号分流）
// 每 block 处理 head_dim 个线程中的前 half 个；j 循环跨 blockDim。
// ---------------------------------------------------------------------------

__global__ void rope_kernel(float* __restrict__ q, float* __restrict__ k, long long q_rows,
                            long long k_rows, long long head_dim, long long rotary_dim, float theta,
                            long long position) {
  const long long total = q_rows + k_rows;
  const long long idx = (long long)blockIdx.x;
  if (idx >= total) return;
  float* head;
  if (idx < q_rows) {
    head = q + idx * head_dim;
  } else {
    head = k + (idx - q_rows) * head_dim;
  }
  const long long half = rotary_dim / 2;
  if (rotary_dim < 2 || rotary_dim > head_dim) return;
  // M15-3：每 block 处理一个 head，线程并行处理旋转对 j（各 j 独立，100% 逐位一致）。
  for (long long j = (long long)threadIdx.x; j < half; j += (long long)blockDim.x) {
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

__global__ void rope_dpos_kernel(float* __restrict__ q, float* __restrict__ k, long long q_rows,
                                 long long k_rows, long long head_dim, long long rotary_dim,
                                 float theta, const std::int32_t* __restrict__ d_pos) {
  const long long total = q_rows + k_rows;
  const long long idx = (long long)blockIdx.x;
  if (idx >= total) return;
  float* head;
  if (idx < q_rows) {
    head = q + idx * head_dim;
  } else {
    head = k + (idx - q_rows) * head_dim;
  }
  const long long half = rotary_dim / 2;
  if (rotary_dim < 2 || rotary_dim > head_dim) return;
  const long long position = static_cast<long long>(*d_pos);
  for (long long j = (long long)threadIdx.x; j < half; j += (long long)blockDim.x) {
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

// ---------------------------------------------------------------------------
// causal conv1d + fused SiLU
// x: [ch, hist, conv_ch]（行主：先 ch，再历史步，再通道）；w: [ch, 4]（最旧→最新）；
// y: [ch, conv_ch]。每线程一个 (c, cc)；K 固定 4（GDN conv_kernel=4，model.cpp:150）。
// ---------------------------------------------------------------------------

__global__ void conv1d_silu_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ bias, long long ch, long long conv_ch,
                                   long long hist, float* __restrict__ y) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= ch * conv_ch) return;
  const long long c = idx / conv_ch;
  const long long cc = idx % conv_ch;
  const float* wr = w + c * 4;
  float acc = (bias != nullptr) ? bias[c] : 0.0f;
  // taps 顺序：最旧 -> 最新（model.cpp:172-177）。
  // x 布局 [ch, hist+1, conv_ch]（行主：先通道，再历史步 0=最旧..hist=当前 token，再通道）。
  // 历史步 s 的元素在 x[(c*(hist+1) + s)*conv_ch + cc]；当前 token = 最后一步 hist。
  // K=4 固定（GDN conv_kernel=4）；j=0..2 取历史，j=3 取当前 token。
  const float* base = x + c * (hist + 1) * conv_ch + cc;
  for (long long j = 0; j < 4; ++j) {
    const float xval = (j < 3) ? base[(hist - 3 + j) * conv_ch] : base[hist * conv_ch];
    acc += wr[j] * xval;
  }
  const float v = acc;
  y[idx] = v / (1.0f + expf(-v));
}

// ---------------------------------------------------------------------------
// GDN 门控（model.cpp:205-213）
// ---------------------------------------------------------------------------

__global__ void gdn_gate_kernel(const float* __restrict__ ba, const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias, long long v_heads,
                                float* __restrict__ alpha_out, float* __restrict__ beta_out) {
  const long long hv = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (hv >= v_heads) return;
  beta_out[hv] = 1.0f / (1.0f + expf(-ba[hv]));
  const float alpha_logit = ba[v_heads + hv] + (dt_bias != nullptr ? dt_bias[hv] : 0.0f);
  const float sp = (alpha_logit > 20.0f) ? alpha_logit : log1pf(expf(alpha_logit));
  const float log_g = -expf(a_log[hv]) * sp;
  alpha_out[hv] = expf(log_g);
}

// ---------------------------------------------------------------------------
// GDN 状态递推（单 token，B=1；model.cpp:247-268）
// S: [v_heads, hd_v, hd_k]；q/k: [v_heads, hd_k]；v: [v_heads, hd_v]；out: [v_heads, hd_v]
// 每 block 一个 value head；每线程一个 (dv) 行；pred/o 顺序累加（与 CPU 一致）。
// ---------------------------------------------------------------------------

__global__ void gdn_state_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v, const float* __restrict__ alpha,
                                 const float* __restrict__ beta, float* __restrict__ ssm,
                                 long long v_heads, long long hd_v, long long hd_k,
                                 float* __restrict__ out) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  const float* qh = q + hv * hd_k;
  const float* kh = k + hv * hd_k;
  const float* vh = v + hv * hd_v;
  float* S = ssm + hv * hd_v * hd_k;
  const float a = alpha[hv];
  const float b = beta[hv];

  float pred = 0.0f;
  for (long long dk = 0; dk < hd_k; ++dk) pred += S[dv * hd_k + dk] * kh[dk];
  const float delta = b * (vh[dv] - a * pred);
  float o = 0.0f;
  for (long long dk = 0; dk < hd_k; ++dk) {
    const float val = a * S[dv * hd_k + dk] + delta * kh[dk];
    S[dv * hd_k + dk] = val;
    o += val * qh[dk];
  }
  out[hv * hd_v + dv] = o;
}

// M11-4：group 折叠版（q/k 为 [k_heads, hd_k]，hk = hv / (v_heads / k_heads)）；循环/表达式与
// 上方 gdn_state_kernel 逐字相同（逐位一致）。
__global__ void gdn_state_grouped_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         const float* __restrict__ alpha,
                                         const float* __restrict__ beta, float* __restrict__ ssm,
                                         long long v_heads, long long k_heads, long long hd_v,
                                         long long hd_k, int tiled_v, float* __restrict__ out) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const long long dv = (long long)threadIdx.x;
  if (dv >= hd_v) return;
  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));
  const float* qh = q + hk * hd_k;
  const float* kh = k + hk * hd_k;
  const float* vh = v + hv * hd_v;
  float* S = ssm + hv * hd_v * hd_k;
  const float a = alpha[hv];
  const float b = beta[hv];

  float pred = 0.0f;
  for (long long dk = 0; dk < hd_k; ++dk) pred += S[dv * hd_k + dk] * kh[dk];
  const float delta = b * (vh[dv] - a * pred);
  float o = 0.0f;
  for (long long dk = 0; dk < hd_k; ++dk) {
    const float val = a * S[dv * hd_k + dk] + delta * kh[dk];
    S[dv * hd_k + dk] = val;
    o += val * qh[dk];
  }
  out[hv * hd_v + dv] = o;
}

// M15-3：GDN grouped warp-per-row 高带宽版本（hd_k % 32 == 0 && hd_k <= 256）。
// 每 block 4 个 warp（128 线程），每个 warp 负责一个 (hv, dv) 行；lane 0..31 合并读取
// S[dv*hd_k + dk] 并常驻寄存器（单次读、单次写回），grid=(v_heads, ceil(hd_v/4)) 满载 SM。
__global__ void gdn_state_grouped_warp_kernel(const float* __restrict__ q,
                                              const float* __restrict__ k,
                                              const float* __restrict__ v,
                                              const float* __restrict__ alpha,
                                              const float* __restrict__ beta,
                                              float* __restrict__ ssm, long long v_heads,
                                              long long k_heads, long long hd_v, long long hd_k,
                                              int tiled_v, float* __restrict__ out) {
  const long long hv = (long long)blockIdx.x;
  const long long warp_id = (long long)(threadIdx.x >> 5);
  const long long lane = (long long)(threadIdx.x & 31);
  const long long dv = (long long)blockIdx.y * 4 + warp_id;
  if (hv >= v_heads || dv >= hd_v) return;

  const long long hk = tiled_v ? (hv % k_heads) : (hv / (v_heads / k_heads));
  const float* qh = q + hk * hd_k;
  const float* kh = k + hk * hd_k;
  const float* vh = v + hv * hd_v;
  float* S_row = ssm + (hv * hd_v + dv) * hd_k;
  const float a = alpha[hv];
  const float b = beta[hv];
  const int n_chunks = (int)(hd_k >> 5);

  float s_reg[8];
  float k_reg[8];
  float pred = 0.0f;
  for (int c = 0; c < n_chunks; ++c) {
    const long long dk = (long long)c * 32 + lane;
    const float sv = S_row[dk];
    const float kv = kh[dk];
    s_reg[c] = sv;
    k_reg[c] = kv;
    pred += sv * kv;
  }
  pred += __shfl_down_sync(0xffffffffu, pred, 16);
  pred += __shfl_down_sync(0xffffffffu, pred, 8);
  pred += __shfl_down_sync(0xffffffffu, pred, 4);
  pred += __shfl_down_sync(0xffffffffu, pred, 2);
  pred += __shfl_down_sync(0xffffffffu, pred, 1);
  pred = __shfl_sync(0xffffffffu, pred, 0);

  const float delta = b * (vh[dv] - a * pred);
  float o = 0.0f;
  for (int c = 0; c < n_chunks; ++c) {
    const long long dk = (long long)c * 32 + lane;
    const float val = a * s_reg[c] + delta * k_reg[c];
    S_row[dk] = val;
    o += val * qh[dk];
  }
  o += __shfl_down_sync(0xffffffffu, o, 16);
  o += __shfl_down_sync(0xffffffffu, o, 8);
  o += __shfl_down_sync(0xffffffffu, o, 4);
  o += __shfl_down_sync(0xffffffffu, o, 2);
  o += __shfl_down_sync(0xffffffffu, o, 1);
  if (lane == 0) out[hv * hd_v + dv] = o;
}

// ---------------------------------------------------------------------------
// GDN 输出 gated RMSNorm（model.cpp:271-275）
// ---------------------------------------------------------------------------

__global__ void gdn_out_norm_kernel(const float* __restrict__ v_out, const float* __restrict__ z,
                                    const float* __restrict__ ssm_norm, long long v_heads,
                                    long long hd_v, float eps, float* __restrict__ y) {
  const long long hv = (long long)blockIdx.x;
  if (hv >= v_heads) return;
  const float* vr = v_out + hv * hd_v;
  const float* zr = z + hv * hd_v;
  float* yr = y + hv * hd_v;
  float sum = 0.0f;
  for (long long i = threadIdx.x; i < hd_v; i += blockDim.x) {
    const float t = vr[i];
    sum += t * t;
  }
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(red[0] / (float)hd_v + eps);
  for (long long i = threadIdx.x; i < hd_v; i += blockDim.x) {
    const float normed = vr[i] * inv * ssm_norm[i];
    yr[i] = normed / (1.0f + expf(-zr[i]));
  }
}

// ---------------------------------------------------------------------------
// FullAttention 本体（B=1 decode 单 token，GQA；model.cpp:375-425）
// q: [n_heads, head_dim]；keys/values: [n_pos, n_kv_heads, head_dim]；
// out: [n_heads, head_dim]（未乘 gate）；gate: [n_heads, head_dim]；y: [n_heads, head_dim]
//
// M7-1（T-28）重写：旧实现（full_attn_generic_kernel，保留为通用回退）每 head 一个 block、
// blockDim=head_dim，每线程对每个 pos 重复算整段 q·k 点积并做三遍遍历（max / denom /
// 加权和），计算量 3·n_pos·hd²/head，无共享内存与 warp 归约；T-18 长上下文 2056 token 下
// FullAttn mixer 占整模 64.4%。
//
// 新实现（full_attn_fast_kernel；head_dim % 4 == 0 且 q/keys/values 16B 对齐）：
//   - warp 并行点积：每 lane 负责 hd/32 个分量（float4 合并读，32 lane × 16B = 512B =
//     一行 hd=128 的 K），5 次 __shfl_xor_sync 归约得到 s = (q·k) * rsqrtf(hd)；
//   - 单遍在线 softmax：每个 warp 沿 pos 步进（pos = warp; pos += n_warps）维护自己的
//     (m, l, acc[])；一次读 K 与 V，不再重复点积；末尾在 shared 内存按 m = max_w m_w
//     合并（l 与 acc 各乘 exp(m_w - m)），与两遍 max→sum→加权数学等价，仅 fp32 归约
//     顺序不同（见报告数值差）；
//   - GQA：kh = h / (n_heads / n_kv_heads)，K/V 行按 (pos * n_kv_heads + kh) * hd 寻址；
//   - pos_mask：每个 warp 只处理 mask 为真的 pos（null = 稠密）；若没有任何 warp 命中
//     （全遮罩），整块以稠密口径重跑一遍（与旧核全遮罩回退语义一致，避免 -inf/-inf）。
// ---------------------------------------------------------------------------

__global__ void full_attn_generic_kernel(const float* __restrict__ q, const float* __restrict__ keys,
                                 const float* __restrict__ values, long long n_pos, long long n_heads,
                                 long long n_kv_heads, long long head_dim,
                                 const unsigned char* __restrict__ pos_mask, float* __restrict__ out,
                                 const float* __restrict__ gate, float* __restrict__ y) {
  const long long h = (long long)blockIdx.x;
  if (h >= n_heads) return;
  const long long d = (long long)threadIdx.x;
  if (d >= head_dim) return;
  const long long kh = h / (n_heads / n_kv_heads);
  const float* qh = q + h * head_dim;
  const float qd = qh[d];
  (void)qd;

  // pos_mask != null 时只统计 mask 为真的位置（QSA 稀疏路径）；null 时全序列（稠密）。
  // 遮罩为真的位置必须都 < n_pos（调用方保证；center 块恒选，不会全遮）。
  bool any_masked = false;
  float max_score = -INFINITY;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    if (s > max_score) max_score = s;
  }
  any_masked = (max_score > -INFINITY);
  float denom = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    denom += expf(s - max_score);
  }
  float acc = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    const float* vv = values + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    const float prob = expf(s - max_score) / denom;
    acc += prob * vv[d];
  }
  if (!any_masked) {
    // 全遮罩回退：按稠密口径重算（与稠密路径逐位同构，避免 -inf/-inf = NaN）。
    float m2 = -INFINITY;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      if (s > m2) m2 = s;
    }
    float d2 = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      d2 += expf(s - m2);
    }
    acc = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      const float* vv = values + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      acc += (expf(s - m2) / d2) * vv[d];
    }
  }
  out[h * head_dim + d] = acc;
  y[h * head_dim + d] = acc / (1.0f + expf(-gate[h * head_dim + d]));
}

__global__ void full_attn_generic_dpos_kernel(const float* __restrict__ q,
                                              const float* __restrict__ keys,
                                              const float* __restrict__ values,
                                              const std::int32_t* __restrict__ d_pos,
                                              long long n_heads, long long n_kv_heads,
                                              long long head_dim,
                                              const unsigned char* __restrict__ pos_mask,
                                              float* __restrict__ out, const float* __restrict__ gate,
                                              float* __restrict__ y) {
  const long long n_pos = static_cast<long long>(*d_pos) + 1LL;
  const long long h = (long long)blockIdx.x;
  if (h >= n_heads) return;
  const long long d = (long long)threadIdx.x;
  if (d >= head_dim) return;
  const long long kh = h / (n_heads / n_kv_heads);
  const float* qh = q + h * head_dim;

  bool any_masked = false;
  float max_score = -INFINITY;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    if (s > max_score) max_score = s;
  }
  any_masked = (max_score > -INFINITY);
  float denom = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    denom += expf(s - max_score);
  }
  float acc = 0.0f;
  for (long long pos = 0; pos < n_pos; ++pos) {
    if (pos_mask != nullptr && !pos_mask[pos]) continue;
    const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
    const float* vv = values + (pos * n_kv_heads + kh) * head_dim;
    float s = 0.0f;
    for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
    s *= rsqrtf((float)head_dim);
    const float prob = expf(s - max_score) / denom;
    acc += prob * vv[d];
  }
  if (!any_masked) {
    float m2 = -INFINITY;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      if (s > m2) m2 = s;
    }
    float d2 = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      d2 += expf(s - m2);
    }
    acc = 0.0f;
    for (long long pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys + (pos * n_kv_heads + kh) * head_dim;
      const float* vv = values + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (long long dd = 0; dd < head_dim; ++dd) s += qh[dd] * kk[dd];
      s *= rsqrtf((float)head_dim);
      acc += (expf(s - m2) / d2) * vv[d];
    }
  }
  out[h * head_dim + d] = acc;
  y[h * head_dim + d] = acc / (1.0f + expf(-gate[h * head_dim + d]));
}

// fast 路径：warp 并行点积 + 单遍在线 softmax + shared 合并（见上方说明）。
// VEC = 每 lane 负责的 float4 个数（1: hd<=128；2: 128<hd<=256）；
// FULL = head_dim 恰为 32*4*VEC（128 / 256）时省掉越界维判断。
constexpr int kAttnWarps = 16;               // 512 线程 / block
constexpr int kAttnThreads = kAttnWarps * 32;
constexpr int kAttnShStride = 256;           // shared acc 每 warp 槽位（head_dim <= 256）

template <int VEC, bool FULL>
__global__ __launch_bounds__(kAttnThreads) void full_attn_fast_kernel(
    const float* __restrict__ q, const float* __restrict__ keys,
    const float* __restrict__ values, long long n_pos, long long n_heads, long long n_kv_heads,
    long long head_dim, const unsigned char* __restrict__ pos_mask, float* __restrict__ out,
    const float* __restrict__ gate, float* __restrict__ y) {
  constexpr int kVecDim = 4 * VEC;  // 每 lane 负责的维数
  const long long h = (long long)blockIdx.x;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long kh = h / (n_heads / n_kv_heads);
  const long long row_stride = n_kv_heads * head_dim;  // pos 之间（同一 kh）的步长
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
      const float4 t = *reinterpret_cast<const float4*>(qh + dim_base + 4 * j);
      qreg[4 * j + 0] = t.x;
      qreg[4 * j + 1] = t.y;
      qreg[4 * j + 2] = t.z;
      qreg[4 * j + 3] = t.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVecDim; ++i) {
      const int d = dim_base + i;
      qreg[i] = (d < (int)head_dim) ? qh[d] : 0.0f;
    }
  }

  __shared__ float sh_m[kAttnWarps];
  __shared__ float sh_l[kAttnWarps];
  __shared__ float sh_acc[kAttnWarps * kAttnShStride];

  const float scale = rsqrtf((float)head_dim);
  float m = -INFINITY;
  float l = 0.0f;
  float acc[kVecDim];
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
  // dense_only：pos_mask == nullptr 时为真；若带 mask 但全遮罩，pass 1 重跑稠密口径。
  bool dense_only = (pos_mask == nullptr);
  for (int pass = 0; pass < 2; ++pass) {
    const bool use_mask = !dense_only;
    // ---- 单遍扫描：每个 warp 处理 pos ≡ warp (mod kAttnWarps) ----
    for (long long pos = warp; pos < n_pos; pos += kAttnWarps) {
      if (use_mask && !pos_mask[pos]) continue;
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
    if (gmax == -INFINITY && !dense_only) {
      // 全遮罩回退：所有线程看到同一个 gmax，整块以稠密口径重跑（pass 1）。
      dense_only = true;
      m = -INFINITY;
      l = 0.0f;
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
      __syncthreads();  // 所有线程读完 shared 后再进入下一 pass 覆写
      continue;
    }
    // ---- 合并 + 写 out / y（tid < head_dim）----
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
      out[off] = res;
      y[off] = res / (1.0f + expf(-gate[off]));
    }
    break;
  }
}

template <int VEC, bool FULL>
__global__ __launch_bounds__(kAttnThreads) void full_attn_fast_dpos_kernel(
    const float* __restrict__ q, const float* __restrict__ keys,
    const float* __restrict__ values, const std::int32_t* __restrict__ d_pos, long long n_heads,
    long long n_kv_heads, long long head_dim, const unsigned char* __restrict__ pos_mask,
    float* __restrict__ out, const float* __restrict__ gate, float* __restrict__ y) {
  constexpr int kVecDim = 4 * VEC;
  const long long n_pos = static_cast<long long>(*d_pos) + 1LL;
  const long long h = (long long)blockIdx.x;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long kh = h / (n_heads / n_kv_heads);
  const long long row_stride = n_kv_heads * head_dim;
  const float* qh = q + h * head_dim;
  const float* kbase = keys + kh * head_dim;
  const float* vbase = values + kh * head_dim;
  const int dim_base = lane * kVecDim;
  const bool lane_full = FULL || (dim_base + kVecDim <= (int)head_dim);

  float qreg[kVecDim];
  if (lane_full) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float4 t = *reinterpret_cast<const float4*>(qh + dim_base + 4 * j);
      qreg[4 * j + 0] = t.x;
      qreg[4 * j + 1] = t.y;
      qreg[4 * j + 2] = t.z;
      qreg[4 * j + 3] = t.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVecDim; ++i) {
      const int d = dim_base + i;
      qreg[i] = (d < (int)head_dim) ? qh[d] : 0.0f;
    }
  }

  __shared__ float sh_m[kAttnWarps];
  __shared__ float sh_l[kAttnWarps];
  __shared__ float sh_acc[kAttnWarps * kAttnShStride];

  const float scale = rsqrtf((float)head_dim);
  float m = -INFINITY;
  float l = 0.0f;
  float acc[kVecDim];
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
  bool dense_only = (pos_mask == nullptr);
  for (int pass = 0; pass < 2; ++pass) {
    const bool use_mask = !dense_only;
    for (long long pos = warp; pos < n_pos; pos += kAttnWarps) {
      if (use_mask && !pos_mask[pos]) continue;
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
    if (gmax == -INFINITY && !dense_only) {
      dense_only = true;
      m = -INFINITY;
      l = 0.0f;
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
      __syncthreads();
      continue;
    }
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
      out[off] = res;
      y[off] = res / (1.0f + expf(-gate[off]));
    }
    break;
  }
}

// ---------------------------------------------------------------------------
// MoE 路由（两阶段：打分 kernel + 单 block 路由 kernel）
// 打分 kernel：n_experts 个线程（grid 覆盖）；路由 kernel：单 block 256 线程。
// ---------------------------------------------------------------------------

// M11-2（T-2）：MoE 路由 top-k 的两条实现（gpu_ops.cu 的 moe_route_kernel 与
// moe_batch.cu 的 moe_route_multi_kernel 各持一份逐字相同的私有副本）。
//   - 旧路径（legacy）：tid==0 做 O(n_experts²) 选择排序（分数降序、同分 expert 升序），
//     再顺序取前 top_k 个 eligible 专家。NaN 参与比较时旧比较器不是严格弱序（NaN 一旦
//     成为当前最优就再不被替换，且会挡住其后的更大元素），排序结果与元素位置相关。
//   - 并行路径（parallel）：仅在 n_experts<=1024 且 top_k<=32 且 s[] 无 NaN 时启用。
//     无 NaN 时「分数降序、同分 expert 升序」构成严格全序，与旧选择排序的最终序列一一
//     对应；每轮对 eligible 专家做 block 并行 argmax（逐元素精确比较，无近似/截断），
//     选中者 eligible=0，共 top_k 轮；仅 tid==0 按原顺序写 sel_expert/sel_weight，renorm
//     的累加与除法顺序与旧路径相同（逐位一致）。大几何与含 NaN 输入回退旧路径（逐字保留）。
// ---------------------------------------------------------------------------

constexpr long long kRouteParMaxExperts = 1024;
constexpr long long kRouteParMaxTopK = 32;

// 旧路径：tid==0 选择排序 + 顺序 top-k + renorm（原样保留，作为回退）。
__device__ __forceinline__ void moe_route_legacy_topk(const float* s, const char* eligible,
                                                      int* order, long long n_experts,
                                                      long long top_k, int renorm,
                                                      int* sel_expert, float* sel_weight) {
  const long long tid = threadIdx.x;
  // 3) 稳定排序：分数降序、同分 expert 升序（ops.cpp:140-144 stable_sort 语义）
  for (long long e = tid; e < n_experts; e += blockDim.x) order[e] = (int)e;
  __syncthreads();
  if (tid == 0) {
    // O(n^2) 选择排序（n_experts<=4096 时最坏 16M 次比较，可接受；正确性优先）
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
  // 4) top-k（eligible 过滤）+ renormalize（ops.cpp:147-165）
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

// 并行路径：top_k 轮 block 级精确 argmax（分数降序、同分小 expert 号优先）。
// sh_val/sh_idx/sh_win 为调用方 kernel 内的静态 shared 暂存（>= blockDim/32 个条目与 1）。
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
    // 每线程扫自己的 expert 子集（e = tid, tid+blockDim, ...），取局部最优。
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
    // warp 内归约（严格全序 + 精确比较，归约次序不影响结果）。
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
    if (*sh_win < 0) break;  // 已无 eligible 专家：其余槽位不写（与旧路径一致）
    count = r + 1;
  }
  // renormalize：与旧路径同一累加/除法顺序（同一 sel_weight 元素序列）。
  if (tid == 0 && renorm && count > 0) {
    float sum = 0.0f;
    for (long long i = 0; i < count; ++i) sum += sel_weight[i];
    if (sum > 0.0f) {
      for (long long i = 0; i < count; ++i) sel_weight[i] /= sum;
    }
  }
}

__global__ void moe_route_kernel(const float* __restrict__ score_in, long long n_experts,
                                 long long top_k, long long n_group, long long topk_group,
                                 int sigmoid_score, int renorm, int* __restrict__ sel_expert,
                                 float* __restrict__ sel_weight) {
  // 并行 top-k 的块内暂存（静态 shared，与下方 extern 动态 shared 区段独立）。
  __shared__ float sh_pval[32];
  __shared__ int sh_pidx[32];
  __shared__ int sh_pwin;
  // shared 布局：score 副本（可修改，n_experts float）+ order（n_experts int）+
  // eligible（n_experts char）+ group_score（n_group float）。extern shared 只保证
  // 基础对齐，这里从字节基址手动对齐每个区段，避免 int/char 指针 misaligned。
  extern __shared__ unsigned char sh_raw[];
  float* s = (float*)sh_raw;                                   // n_experts
  unsigned char* p_order = sh_raw + ((n_experts * (long long)sizeof(float) + 3) & ~3LL);
  int* order = (int*)p_order;                                  // n_experts
  unsigned char* p_elig = p_order + ((n_experts * (long long)sizeof(int) + 3) & ~3LL);
  char* eligible = (char*)p_elig;                              // n_experts
  unsigned char* p_grp = p_elig + ((n_experts * (long long)sizeof(char) + 3) & ~3LL);
  float* group_score = (float*)p_grp;                          // n_group

  const long long tid = threadIdx.x;

  // 1) 打分（CPU 参考 ops.cpp:88-104：sigmoid 直接打分；softmax 先求 max 再
  //    exp(l - max) 归一，与 CPU 的 exp(l-max)/sum 一致）。
  for (long long e = tid; e < n_experts; e += blockDim.x) {
    s[e] = sigmoid_score ? (1.0f / (1.0f + expf(-score_in[e]))) : score_in[e];
  }
  __syncthreads();
  if (sigmoid_score == 0) {
    // softmax：先求 max（稳定），再 exp(l - max)，再除以 sum。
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

  // 2) group 约束（ops.cpp:112-137）
  for (long long e = tid; e < n_experts; e += blockDim.x) eligible[e] = 1;
  __syncthreads();
  if (n_group > 0 && topk_group > 0 && n_group <= n_experts && n_experts % n_group == 0 &&
      topk_group <= n_group) {
    const long long group_size = n_experts / n_group;
    // 组内 top-2 之和（组大小 < 2 取全部）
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
    // 组序稳定排序：分数降序、同分小组号升序（O(n_group^2) 插入排序；n_group<=256 可接受）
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
      // 保留前 topk_group 个组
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
// QSA indexer block 选择（ops.cpp:167-220）
// q_heads: [index_heads, index_dim]；k_cache: [n_pos, index_dim]；
// 输出 selected_blocks（升序）与 count。center_block 恒选；budget=max(1, block_budget)。
// 每 block 一个候选块；块内位置顺序循环；分数=块内最大 q·k。
//
// M10-3（T-61）：旧实现 grid=n_blocks × block=256，但 kernel 不使用 threadIdx，256 线程
// 全部重复执行同一串行循环并竞争写 scores[b]（约 256× 冗余）。现在每 block 只保留
// lane 0 执行与旧实现完全相同的串行累加（循环次序/`s += q[d]*k[d]` 融合与舍入/`s > best`
// 比较逐字未改，故 scores 逐位不变），其余线程立即返回；launcher 改用 1 warp/block。
// ---------------------------------------------------------------------------

__global__ void qsa_block_scores_kernel(const float* __restrict__ q_heads,
                                        const float* __restrict__ k_cache, long long n_pos,
                                        long long center_pos, long long index_heads,
                                        long long index_dim, long long block, float* __restrict__ scores) {
  if (threadIdx.x != 0) return;
  const long long b = (long long)blockIdx.x;
  const long long begin = b * block;
  const long long end = min(min((b + 1) * block, n_pos), center_pos + 1);
  float best = -INFINITY;
  for (long long pos = begin; pos < end; ++pos) {
    const float* k = k_cache + pos * index_dim;
    float s = 0.0f;
    for (long long h = 0; h < index_heads; ++h) {
      const float* q = q_heads + h * index_dim;
      for (long long d = 0; d < index_dim; ++d) s += q[d] * k[d];
    }
    if (s > best) best = s;
  }
  scores[b] = best;
}

// 单 block 路由：稳定排序（分数降序、同分块号升序）→ 选 budget 个（center 恒选）→ 升序输出。
//
// M10-3（T-61）：旧实现 tid==0 做 O(n_blocks²) 选择排序（514 块时 8.9ms/call 量级），
// 现在用并行 rank 直接判定每个块是否被选中：
//   旧排序的等价序关系是「score 降序、同分按块号升序」，块 b 的名次
//   rank(b) = #{bb : score[bb] > score[b] || (score[bb] == score[b] && bb < b)}（非 NaN 输入下
//   与旧选择排序结果一一对应）；旧选择逻辑 = 先选 center，再按序取 budget-1 个非 center 块，
//   因此非 center 块 b 被选中 ⇔ 排在 b 之前的非 center 块数 < budget-1；budget >= n_blocks 时
//   全选。每个线程独立计算若干块的 rank，O(n_blocks² / blockDim.x) 并行，无共享 order 数组，
//   无需动态 shared（n_blocks 上限不再受 48KB shared 限制）。scores 放入静态 shared 缓存
//   （n_blocks <= kQsaPickSharedScores 时），其余情形直接读 global。输出 picked[]/out_count
//   与旧实现逐元素一致。
// ---------------------------------------------------------------------------

constexpr int kQsaPickThreads = 256;
constexpr int kQsaPickSharedScores = 2048;  // 8 KB 静态 shared；覆盖真实 514 块与常见测试规模

__global__ void qsa_pick_kernel(const float* __restrict__ scores, long long n_blocks,
                                long long center_block, long long budget, int* __restrict__ picked,
                                long long* __restrict__ out_count) {
  __shared__ float sh_scores[kQsaPickSharedScores];
  const long long tid = threadIdx.x;
  const bool use_shared = n_blocks <= (long long)kQsaPickSharedScores;
  if (use_shared) {
    for (long long b = tid; b < n_blocks; b += blockDim.x) sh_scores[b] = scores[b];
    __syncthreads();
  }
  const float* sc = use_shared ? sh_scores : scores;
  const bool all_selected = budget >= n_blocks;
  for (long long b = tid; b < n_blocks; b += blockDim.x) {
    int sel = 0;
    if (all_selected || b == center_block) {
      sel = 1;
    } else {
      const float sb = sc[b];
      long long rank = 0;
      for (long long bb = 0; bb < n_blocks; ++bb) {
        const float sbb = sc[bb];
        if (sbb > sb || (sbb == sb && bb < b)) ++rank;
      }
      // center 块恒选且占用 budget 的 1 个名额；扣除排序上位于 b 之前的 center。
      const float sc_center = sc[center_block];
      const long long center_before =
          (sc_center > sb || (sc_center == sb && center_block < b)) ? 1 : 0;
      const long long non_center_before = rank - center_before;
      sel = (non_center_before < budget - 1) ? 1 : 0;
    }
    picked[b] = sel;
  }
  __syncthreads();
  if (tid == 0) {
    long long c = 0;
    for (long long b = 0; b < n_blocks; ++b) {
      if (picked[b]) ++c;
    }
    *out_count = c;
  }
}

// M11-1（T-2）：QSA 选中块 -> 逐位置遮罩的设备端展开（新增；替代调用方 host 循环）。
// 旧 host 实现：先把 mask_out[0..n_pos) 置 0，再对每个 b < n_blocks 且 picked[b]!=0 把
// [b*compress, min((b+1)*compress, n_pos)) 填 1。因此
//   mask_out[pos] = (pos/compress < n_blocks && picked[pos/compress] != 0) ? 1 : 0
// 逐字节等价（含 n_pos 非 compress 倍数尾部、n_blocks*compress < n_pos 的尾部保持 0、
// picked 任意非 0 值、全 0/全 1）。
__global__ void qsa_expand_mask_kernel(const int* __restrict__ picked, long long n_blocks,
                                       long long compress, long long n_pos,
                                       unsigned char* __restrict__ mask_out) {
  const long long pos = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_pos) return;
  const long long b = pos / compress;
  mask_out[pos] = (b < n_blocks && picked[b] != 0) ? (unsigned char)1 : (unsigned char)0;
}

__device__ __forceinline__ std::uint32_t qsa_pack_h2_u32(__half lo, __half hi) {
  __half2 h2 = __halves2half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h2);
}

__device__ __forceinline__ void qsa_mma_m16n8k8_f32_f16(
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

// M27-1: sm_75 Tensor Core 分块 QSA 块打分核（compress=4, D in {64, 128, 256}）。
// 利用 sum_h (q_{t,h} . k_pos) == (sum_h q_{t,h}) . k_pos 精确代数等价性，
// 将每个 CTA 映射为 64 个 query token × 32 个 K 位置（8 个 QSA 块）：
//   1. 每线程在寄存器内完成 index_heads 归约并打包为 m16n8k8 A 片段（零 Q shared）；
//   2. 128 线程合并 float4 向量加载 K[32, D] 到 shared（消除旧核 32x 非合并访问与 64x 重复读）；
//   3. Tensor Core mma.sync 计算 16x32 点积，单次 __shfl_xor_sync(1) 完成 compress=4 块内取 max。
template <int D>
__global__ __launch_bounds__(128) void qsa_block_scores_tc_c4_kernel(
    const float* __restrict__ q_heads_batch, long long q_stride, const float* __restrict__ k_cache,
    long long ntok, long long pos_base, long long max_blocks, long long index_heads,
    float* __restrict__ scores_batch) {
  constexpr int kBr = 64;
  constexpr int kBc = 32;  // 8 QSA blocks * 4 tokens/block
  constexpr int kPad = 8;
  constexpr int kLdm = D + kPad;
  constexpr int kDBlocks = D / 8;

  const long long b_start = (long long)blockIdx.x * 8LL;
  const long long kv_start = b_start * 4LL;
  const long long q_start = (long long)blockIdx.y * kBr;
  if (q_start >= ntok) return;
  const long long q_last = min(q_start + (long long)kBr - 1LL, ntok - 1LL);
  const long long max_valid_pos = pos_base + q_last;
  if (kv_start > max_valid_pos) return;

  __shared__ __align__(16) __half sh_k[kBc * kLdm];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  // 1. 协作向量加载 K[32, D] -> sh_k (FP16)
  constexpr int kVecPerRow = D / 4;
  constexpr int kTotalVec = kBc * kVecPerRow;
  for (int idx = tid; idx < kTotalVec; idx += 128) {
    const int r = idx / kVecPerRow;
    const int c = (idx % kVecPerRow) * 4;
    const long long pos = kv_start + r;
    __half2* dst = reinterpret_cast<__half2*>(&sh_k[r * kLdm + c]);
    if (pos <= max_valid_pos) {
      const float4 fv = *reinterpret_cast<const float4*>(k_cache + pos * D + c);
      dst[0] = __floats2half2_rn(fv.x, fv.y);
      dst[1] = __floats2half2_rn(fv.z, fv.w);
    } else {
      const __half2 z = __floats2half2_rn(0.0f, 0.0f);
      dst[0] = z;
      dst[1] = z;
    }
  }

  // 2. 寄存器内归约 sum_h q_{t, h, d} -> q_frag
  const long long r0 = q_start + warp * 16 + gid;
  const long long r1 = r0 + 8;
  const float* q0_ptr = (r0 < ntok) ? (q_heads_batch + r0 * q_stride) : nullptr;
  const float* q1_ptr = (r1 < ntok) ? (q_heads_batch + r1 * q_stride) : nullptr;
  std::uint32_t q_frag[kDBlocks][2];
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    const int d0 = db * 8 + tid4 * 2;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    if (q0_ptr != nullptr) {
      for (long long h = 0; h < index_heads; ++h) {
        const float2 qv = *reinterpret_cast<const float2*>(q0_ptr + h * D + d0);
        s00 += qv.x;
        s01 += qv.y;
      }
    }
    if (q1_ptr != nullptr) {
      for (long long h = 0; h < index_heads; ++h) {
        const float2 qv = *reinterpret_cast<const float2*>(q1_ptr + h * D + d0);
        s10 += qv.x;
        s11 += qv.y;
      }
    }
    q_frag[db][0] = qsa_pack_h2_u32(__float2half_rn(s00), __float2half_rn(s01));
    q_frag[db][1] = qsa_pack_h2_u32(__float2half_rn(s10), __float2half_rn(s11));
  }
  __syncthreads();

  // 3. Tensor Core MMA: S[16, 32] = Q_sum[16, D] * K[32, D]^T
  float s[4][4] = {};
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    const std::uint32_t a0 = q_frag[db][0];
    const std::uint32_t a1 = q_frag[db][1];
    const int b_col = db * 8 + tid4 * 2;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int b_row = nb * 8 + gid;
      const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sh_k[b_row * kLdm + b_col]);
      qsa_mma_m16n8k8_f32_f16(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0, a1, b0, s[nb][0],
                              s[nb][1], s[nb][2], s[nb][3]);
    }
  }

  // 4. 因果掩码 + compress=4 块内 max（单次 shuffle）+ 写出
  const long long c0 = pos_base + r0;
  const long long c1 = pos_base + r1;
  const long long nb0 = c0 / 4LL + 1LL;
  const long long nb1 = c1 / 4LL + 1LL;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const long long p0 = kv_start + nb * 8 + tid4 * 2;
    const long long p1 = p0 + 1LL;
    const long long b = b_start + nb * 2 + (tid4 >> 1);
    float m0 = fmaxf((p0 <= c0) ? s[nb][0] : -INFINITY, (p1 <= c0) ? s[nb][1] : -INFINITY);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    if ((tid4 & 1) == 0 && r0 < ntok && b < nb0) {
      scores_batch[r0 * max_blocks + b] = m0;
    }
    float m1 = fmaxf((p0 <= c1) ? s[nb][2] : -INFINITY, (p1 <= c1) ? s[nb][3] : -INFINITY);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    if ((tid4 & 1) == 0 && r1 < ntok && b < nb1) {
      scores_batch[r1 * max_blocks + b] = m1;
    }
  }
}

__device__ __forceinline__ std::uint32_t qsa_float_to_ordered_u32(float x) {
  if (x == 0.0f) x = 0.0f;
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void qsa_block_scores_batch_kernel(const float* __restrict__ q_heads_batch,
                                              long long q_stride, const float* __restrict__ k_cache,
                                              long long ntok, long long pos_base,
                                              long long max_blocks, long long index_heads,
                                              long long index_dim, long long block,
                                              float* __restrict__ scores_batch) {
  const long long t = (long long)blockIdx.y;
  const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ntok) return;
  const long long center_pos = pos_base + t;
  const long long n_blocks = center_pos / block + 1LL;
  if (b >= n_blocks) return;
  const long long begin = b * block;
  const long long end = min((b + 1LL) * block, center_pos + 1LL);
  const float* q_t = q_heads_batch + t * q_stride;
  float best = -INFINITY;
  for (long long pos = begin; pos < end; ++pos) {
    const float* k = k_cache + pos * index_dim;
    float s = 0.0f;
    for (long long h = 0; h < index_heads; ++h) {
      const float* q = q_t + h * index_dim;
      for (long long d = 0; d < index_dim; ++d) s += q[d] * k[d];
    }
    if (s > best) best = s;
  }
  scores_batch[t * max_blocks + b] = best;
}

__global__ void qsa_pick_batch_kernel(const float* __restrict__ scores_batch, long long ntok,
                                      long long pos_base, long long max_blocks, long long compress,
                                      long long budget,
                                      unsigned char* __restrict__ picked_batch) {
  const long long t = (long long)blockIdx.x;
  if (t >= ntok) return;
  const long long center_block = (pos_base + t) / compress;
  const long long n_blocks = center_block + 1LL;
  const float* scores = scores_batch + t * max_blocks;
  unsigned char* picked = picked_batch + t * max_blocks;
  const long long tid = threadIdx.x;
  const bool all_selected = budget >= n_blocks;
  if (all_selected) {
    for (long long b = tid; b < max_blocks; b += blockDim.x) {
      picked[b] = (b < n_blocks) ? (unsigned char)1 : (unsigned char)0;
    }
    return;
  }
  if (budget <= 1) {
    for (long long b = tid; b < max_blocks; b += blockDim.x) {
      picked[b] = (b == center_block) ? (unsigned char)1 : (unsigned char)0;
    }
    return;
  }

  // M27-2: O(n_blocks) 4-pass 8-bit Radix Histogram Top-K（带精确升序 tie-breaking）。
  // 彻底消除 n_blocks > 2048（16K=4096, 32K=8192）时旧核的 O(n_blocks^2) 全局内存爆炸。
  __shared__ unsigned int sh_hist[256];
  __shared__ unsigned int sh_prefix;
  __shared__ unsigned int sh_rem_k;
  __shared__ unsigned int sh_eq_base;
  __shared__ unsigned int sh_warp_eq[8];

  if (tid == 0) {
    sh_prefix = 0u;
    sh_rem_k = static_cast<unsigned int>(budget - 1);
  }
  __syncthreads();

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
    const std::uint32_t pref = sh_prefix;
    sh_hist[tid] = 0u;
    __syncthreads();
    for (long long b = tid; b < n_blocks; b += blockDim.x) {
      if (b == center_block) continue;
      const std::uint32_t key = qsa_float_to_ordered_u32(scores[b]);
      if ((key & mask) == pref) {
        atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      unsigned int rem = sh_rem_k;
      unsigned int chosen_bin = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        const unsigned int c = sh_hist[bin];
        if (c >= rem) {
          chosen_bin = static_cast<unsigned int>(bin);
          break;
        }
        rem -= c;
      }
      sh_prefix = pref | (chosen_bin << shift);
      sh_rem_k = rem;
    }
    __syncthreads();
  }

  const std::uint32_t thresh = sh_prefix;
  const unsigned int eq_quota = sh_rem_k;
  if (tid == 0) sh_eq_base = 0u;
  __syncthreads();

  const unsigned int lane = static_cast<unsigned int>(tid & 31);
  const unsigned int warp = static_cast<unsigned int>(tid >> 5);
  for (long long base = 0; base < max_blocks; base += blockDim.x) {
    const long long b = base + tid;
    unsigned char sel = 0;
    unsigned int is_eq = 0u;
    if (b < n_blocks) {
      if (b == center_block) {
        sel = 1;
      } else {
        const std::uint32_t key = qsa_float_to_ordered_u32(scores[b]);
        if (key > thresh) {
          sel = 1;
        } else if (key == thresh) {
          is_eq = 1u;
        }
      }
    }
    const unsigned int wmask = __ballot_sync(0xffffffffu, is_eq != 0u);
    const unsigned int lane_excl = __popc(wmask & ((1u << lane) - 1u));
    if (lane == 31) sh_warp_eq[warp] = lane_excl + is_eq;
    __syncthreads();
    unsigned int warp_off = 0u;
    for (unsigned int w = 0; w < warp; ++w) warp_off += sh_warp_eq[w];
    const unsigned int eq_rank = sh_eq_base + warp_off + lane_excl;
    if (is_eq && eq_rank < eq_quota) sel = 1;
    if (b < max_blocks) picked[b] = sel;
    __syncthreads();
    if (tid == 0) {
      unsigned int tot = 0u;
      for (int w = 0; w < 8; ++w) tot += sh_warp_eq[w];
      sh_eq_base += tot;
    }
    __syncthreads();
  }
}

__global__ void qsa_block_scores_dpos_kernel(const float* __restrict__ q_heads,
                                             const float* __restrict__ k_cache,
                                             const std::int32_t* __restrict__ d_pos,
                                             long long index_heads, long long index_dim,
                                             long long block, float* __restrict__ scores) {
  if (threadIdx.x != 0) return;
  const long long center_pos = static_cast<long long>(*d_pos);
  const long long n_pos = center_pos + 1LL;
  const long long n_blocks = center_pos / block + 1LL;
  const long long b = (long long)blockIdx.x;
  if (b >= n_blocks) return;
  const long long begin = b * block;
  const long long end = min(min((b + 1) * block, n_pos), center_pos + 1);
  float best = -INFINITY;
  for (long long pos = begin; pos < end; ++pos) {
    const float* k = k_cache + pos * index_dim;
    float s = 0.0f;
    for (long long h = 0; h < index_heads; ++h) {
      const float* q = q_heads + h * index_dim;
      for (long long d = 0; d < index_dim; ++d) s += q[d] * k[d];
    }
    if (s > best) best = s;
  }
  scores[b] = best;
}

__global__ void qsa_pick_dpos_kernel(const float* __restrict__ scores,
                                     const std::int32_t* __restrict__ d_pos, long long compress,
                                     long long budget, int* __restrict__ picked,
                                     long long* __restrict__ out_count) {
  __shared__ float sh_scores[kQsaPickSharedScores];
  const long long center_block = static_cast<long long>(*d_pos) / compress;
  const long long n_blocks = center_block + 1LL;
  const long long tid = threadIdx.x;
  const bool use_shared = n_blocks <= (long long)kQsaPickSharedScores;
  if (use_shared) {
    for (long long b = tid; b < n_blocks; b += blockDim.x) sh_scores[b] = scores[b];
    __syncthreads();
  }
  const float* sc = use_shared ? sh_scores : scores;
  const bool all_selected = budget >= n_blocks;
  for (long long b = tid; b < n_blocks; b += blockDim.x) {
    int sel = 0;
    if (all_selected || b == center_block) {
      sel = 1;
    } else {
      const float sb = sc[b];
      long long rank = 0;
      for (long long bb = 0; bb < n_blocks; ++bb) {
        const float sbb = sc[bb];
        if (sbb > sb || (sbb == sb && bb < b)) ++rank;
      }
      const float sc_center = sc[center_block];
      const long long center_before =
          (sc_center > sb || (sc_center == sb && center_block < b)) ? 1 : 0;
      const long long non_center_before = rank - center_before;
      sel = (non_center_before < budget - 1) ? 1 : 0;
    }
    picked[b] = sel;
  }
  __syncthreads();
  if (tid == 0) {
    long long c = 0;
    for (long long b = 0; b < n_blocks; ++b) {
      if (picked[b]) ++c;
    }
    *out_count = c;
  }
}

__global__ void qsa_expand_mask_dpos_kernel(const int* __restrict__ picked, long long compress,
                                            const std::int32_t* __restrict__ d_pos,
                                            unsigned char* __restrict__ mask_out) {
  const long long n_pos = static_cast<long long>(*d_pos) + 1LL;
  const long long n_blocks = static_cast<long long>(*d_pos) / compress + 1LL;
  const long long pos = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_pos) return;
  const long long b = pos / compress;
  mask_out[pos] = (b < n_blocks && picked[b] != 0) ? (unsigned char)1 : (unsigned char)0;
}

// ---------------------------------------------------------------------------
// HC read（hyper_connection.cpp:42-100；offset=1，unit_offset=true）
// xn = xs / rms * (offset + norm)；lo = silu(down·xn / n)；gate = sigmoid(up·lo)；
// mixed = (1/n) Σ_c gate * xn。
// 每 block 一行（c 或 lo 行或 gate 行或 mixed 元素）；block 内顺序/树归约与 CPU 一致。
// ---------------------------------------------------------------------------

// HC read 拆为 4 个顺序 kernel（xn -> lo -> gate -> mixed），每个 kernel 结束
// 隐式全设备同步，避免单 kernel 内跨 block 读写未初始化缓冲的 data race。
// 正确性优先；性能调优推后到 M3。
__global__ void hc_xn_kernel(const float* __restrict__ xs, const float* __restrict__ norm,
                             long long streams, long long hidden, float offset, float eps,
                             float* __restrict__ xn_buf) {
  const long long c = (long long)blockIdx.x;
  if (c >= streams) return;
  const float* x = xs + c * hidden;
  const float* g = norm + c * hidden;
  float sum = 0.0f;
  for (long long d = threadIdx.x; d < hidden; d += blockDim.x) sum += x[d] * x[d];
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(red[0] / (float)hidden + eps);
  float* dst = xn_buf + c * hidden;
  for (long long d = threadIdx.x; d < hidden; d += blockDim.x) dst[d] = x[d] * inv * (offset + g[d]);
}

__global__ void hc_lo_kernel(const float* __restrict__ down, long long streams, long long hidden,
                             long long lowrank, float* __restrict__ xn_buf,
                             float* __restrict__ lo_buf) {
  const long long r = (long long)blockIdx.x;
  if (r >= lowrank) return;
  const long long width = streams * hidden;
  const float* row = down + r * width;
  float acc = 0.0f;
  for (long long i = threadIdx.x; i < width; i += blockDim.x) acc += row[i] * xn_buf[i];
  __shared__ float red[kThreads];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float v = red[0] / (float)streams;
  if (threadIdx.x == 0) lo_buf[r] = v / (1.0f + expf(-v));
}

__global__ void hc_gate_kernel(const float* __restrict__ up, long long streams, long long hidden,
                               long long lowrank, float* __restrict__ lo_buf,
                               float* __restrict__ gate_buf) {
  const long long i = (long long)blockIdx.x;
  const long long width = streams * hidden;
  if (i >= width) return;
  const float* row = up + i * lowrank;
  float acc = 0.0f;
  for (long long r = threadIdx.x; r < lowrank; r += blockDim.x) acc += row[r] * lo_buf[r];
  __shared__ float red[kThreads];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) gate_buf[i] = 1.0f / (1.0f + expf(-red[0]));
}

__global__ void hc_mixed_kernel(long long streams, long long hidden, float* __restrict__ gate_buf,
                                float* __restrict__ xn_buf, float* __restrict__ mixed) {
  const long long d = (long long)blockIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    acc += gate_buf[c * hidden + d] * xn_buf[c * hidden + d];
  }
  mixed[d] = acc / (float)streams;
}

// ---------------------------------------------------------------------------
// HC inject（hyper_connection.cpp:96-101）：inject[c] = 2 * sigmoid((inject_row_c · xn) / n)。
// inject_rows 形状 [streams, width]（width = streams*hidden），xn 为 hc_xn_kernel 的产物。
// 每 block 一个流 c；block 内顺序/树归约与 CPU 一致。必须在 hc_xn_kernel 之后启动
// （读 xn_buf），由 hc_read_launch 统一排序。
// ---------------------------------------------------------------------------

__global__ void hc_inject_kernel(const float* __restrict__ inject_rows, long long streams,
                                 long long hidden, float* __restrict__ xn_buf,
                                 float* __restrict__ inject_out) {
  const long long c = (long long)blockIdx.x;
  if (c >= streams) return;
  const long long width = streams * hidden;
  const float* row = inject_rows + c * width;
  float acc = 0.0f;
  for (long long i = threadIdx.x; i < width; i += blockDim.x) acc += row[i] * xn_buf[i];
  __shared__ float red[kThreads];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float v = red[0] / (float)streams;
  if (threadIdx.x == 0) inject_out[c] = 2.0f / (1.0f + expf(-v));
}

__global__ void hc_lo_inject_f32_kernel(const float* __restrict__ down,
                                        const float* __restrict__ inject_rows, long long streams,
                                        long long hidden, long long lowrank,
                                        const float* __restrict__ xn_buf,
                                        float* __restrict__ lo_buf,
                                        float* __restrict__ inject_out) {
  const long long row = (long long)blockIdx.x;
  const bool is_lo = (row < lowrank);
  const long long total_rows = lowrank + (inject_out != nullptr ? streams : 0);
  if (row >= total_rows) return;
  const long long width = streams * hidden;
  const float* src = is_lo ? (down + row * width) : (inject_rows + (row - lowrank) * width);
  const long long tid = (long long)threadIdx.x;
  float acc = 0.0f;
  for (long long i = tid; i < width; i += kThreads) {
    acc += __ldg(&src[i]) * __ldg(&xn_buf[i]);
  }
  __shared__ float red[kThreads];
  red[tid] = acc;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    const float val = red[0] / (float)streams;
    if (is_lo) {
      lo_buf[row] = val / (1.0f + expf(-val));
    } else {
      inject_out[row - lowrank] = 2.0f / (1.0f + expf(-val));
    }
  }
}

__global__ void hc_gate_mixed_f32_warp256_kernel(const float* __restrict__ up, long long streams,
                                                 long long hidden, const float* __restrict__ lo_buf,
                                                 const float* __restrict__ xn_buf,
                                                 float* __restrict__ mixed) {
  const long long warp_id = (long long)(threadIdx.x >> 5);
  const long long lane = (long long)(threadIdx.x & 31);
  const long long d = (long long)blockIdx.x * 8 + warp_id;
  if (d >= hidden) return;
  float lo_reg[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    lo_reg[b] = __ldg(&lo_buf[b * 32 + lane]);
  }
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    const float* row = up + (c * hidden + d) * 256;
    float a[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      a[b] = __fmul_rn(__ldg(&row[b * 32 + lane]), lo_reg[b]);
    }
    float v = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    if (lane == 0) {
      const float g = 1.0f / (1.0f + expf(-v));
      acc += g * __ldg(&xn_buf[c * hidden + d]);
    }
  }
  if (lane == 0) mixed[d] = acc / (float)streams;
}

// inject_rows 为 null 时跳过 inject 阶段（与 CPU 参考的 inject_rows != nullptr 条件一致）。
static void hc_read_launch(const float* xs, const float* norm, const float* down,
                           const float* up, const float* inject_rows, long long streams,
                           long long hidden, long long lowrank, float offset, float eps,
                           float* mixed, float* xn_buf, float* lo_buf, float* gate_buf,
                           float* inject_out, cudaStream_t s) {
  hc_xn_kernel<<<(int)streams, kThreads, 0, s>>>(xs, norm, streams, hidden, offset, eps, xn_buf);
  ck(cudaGetLastError(), "hc_xn launch");
  const bool has_inject = (inject_rows != nullptr && inject_out != nullptr);
  if (lowrank == 256) {
    const int lo_grid = (int)(lowrank + (has_inject ? streams : 0));
    hc_lo_inject_f32_kernel<<<lo_grid, kThreads, 0, s>>>(
        down, has_inject ? inject_rows : nullptr, streams, hidden, lowrank, xn_buf, lo_buf,
        has_inject ? inject_out : nullptr);
    ck(cudaGetLastError(), "hc_lo_inject_f32 launch");
    const int g_grid = (int)((hidden + 7) / 8);
    hc_gate_mixed_f32_warp256_kernel<<<g_grid, kThreads, 0, s>>>(up, streams, hidden, lo_buf,
                                                                 xn_buf, mixed);
    ck(cudaGetLastError(), "hc_gate_mixed_f32_warp256 launch");
    return;
  }
  hc_lo_kernel<<<(int)lowrank, kThreads, 0, s>>>(down, streams, hidden, lowrank, xn_buf, lo_buf);
  ck(cudaGetLastError(), "hc_lo launch");
  hc_gate_kernel<<<(int)(streams * hidden), kThreads, 0, s>>>(up, streams, hidden, lowrank, lo_buf,
                                                              gate_buf);
  ck(cudaGetLastError(), "hc_gate launch");
  hc_mixed_kernel<<<(int)hidden, kThreads, 0, s>>>(streams, hidden, gate_buf, xn_buf, mixed);
  ck(cudaGetLastError(), "hc_mixed launch");
  if (has_inject) {
    hc_inject_kernel<<<(int)streams, kThreads, 0, s>>>(inject_rows, streams, hidden, xn_buf,
                                                       inject_out);
    ck(cudaGetLastError(), "hc_inject launch");
  }
}

// ---------------------------------------------------------------------------
// HC write（hyper_connection.cpp:103-116）：stack[c,d] += y[d]*inject[c]
// ---------------------------------------------------------------------------

__global__ void hc_write_kernel(float* __restrict__ stack, const float* __restrict__ y,
                                const float* __restrict__ inject, long long streams,
                                long long hidden) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= streams * hidden) return;
  const long long c = idx / hidden;
  const long long d = idx % hidden;
  stack[idx] += y[d] * inject[c];
}

// ---------------------------------------------------------------------------
// M12-3：HC Q8_0 直读（decode 单 token 路径）。
//
// 语义：与「dequant_row(Q8_0) 成 F32 后走旧 HC 核」逐位一致。Q8_0 单值解码
//   w = __fmul_rn(half_to_float(blk.d), (float)blk.qs[i])
// 与 dequant_q8_0/PT10_FMUL 同一表达式（同一个舍入 f32）；随后一律用显式
//   acc = __fmaf_rn(w, x, acc)
// 复现旧核对 `acc += row[i] * x[i]` 被 nvcc 默认 fmad 收缩出的 FFMA（SASS 已核对），
// 累加顺序（线程槽位 tid=lane+32k 递增、块序递增）与旧核逐项相同；归约沿用同一
// 256 路树。Q8_0 行布局：每行 cols/32 个 BlockQ8_0（34B/块，fp16 d + 32×int8）。
// 注：prefill 批处理路径（hc_lo_inject_fused_kernel / hc_gate_mixed_fused_kernel）实测受
// shared 带宽限制（64B/cycle/SM，权重读共享），Q8 解码写 shared 不减时反而 +~0.7%；
// 因此批处理仍在 gpu_forward_fast 侧每层 dequant_row 到临时 F32 scratch（ppool_，整次
// forward 生命周期）后走旧 M11-3 核，同样不再持久驻留 1.35GB F32 展开权重。
// ---------------------------------------------------------------------------

/// 单 token：lo + inject 融合（blockIdx.x < lowrank 产 lo 行；否则产 inject 行）。
/// 每 block 256 线程，线程 tid 的顺序累加槽位 i = tid + 256k 与旧 hc_lo_kernel /
/// hc_inject_kernel 完全相同（等价于块号 q=tid>>5 起步、步长 8 块、块内 lane=tid&31）。
__global__ void hc_lo_inject_q8_kernel(const void* __restrict__ down_q8,
                                      const void* __restrict__ inject_q8, long long streams,
                                      long long hidden, long long lowrank,
                                      const float* __restrict__ xn_buf, float* __restrict__ lo_buf,
                                      float* __restrict__ inject_out) {
  const long long row = (long long)blockIdx.x;
  const long long width = streams * hidden;
  const bool is_lo = row < lowrank;
  if (!is_lo && inject_out == nullptr) return;
  const long long nblk = width >> 5;
  const std::size_t row_bytes = (std::size_t)nblk * sizeof(BlockQ8_0);
  const uint8_t* base = is_lo ? static_cast<const uint8_t*>(down_q8) + (std::size_t)row * row_bytes
                              : static_cast<const uint8_t*>(inject_q8) +
                                    (std::size_t)(row - lowrank) * row_bytes;
  const long long tid = (long long)threadIdx.x;
  const long long lane = tid & 31;
  float acc = 0.0f;
  for (long long b = (tid >> 5); b < nblk; b += (kThreads >> 5)) {
    const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(base) + b;
    const float d = pt10_half_to_float(blk->d);
    const float w = __fmul_rn(d, (float)blk->qs[lane]);
    acc = __fmaf_rn(w, xn_buf[b * 32 + lane], acc);
  }
  __shared__ float red[kThreads];
  red[tid] = acc;
  __syncthreads();
  // M15-3：1 次 barrier + warp shuffle 复现完全相同的 256 路二叉树归约（100% 逐位一致）。
  if (tid < 32) {
    const float s0 = red[tid] + red[tid + 128];
    const float s1 = red[tid + 32] + red[tid + 160];
    const float s2 = red[tid + 64] + red[tid + 192];
    const float s3 = red[tid + 96] + red[tid + 224];
    float v = (s0 + s2) + (s1 + s3);
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    if (tid == 0) {
      const float val = v / (float)streams;
      if (is_lo) {
        lo_buf[row] = val / (1.0f + expf(-val));
      } else {
        inject_out[row - lowrank] = 2.0f / (1.0f + expf(-val));
      }
    }
  }
}

/// M15-3：lowrank == 256 专用 warp-per-col 融合核（8 warps/block，零循环内 barrier，100% 逐位一致）。
/// 每 warp（32 线程）负责一个输出列 d，每线程串行读取该行 8 个 Q8_0 块（32×8=256），
/// 按 ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)) + __shfl_down_sync 复现旧核 256 路二叉树。
__global__ void hc_gate_mixed_q8_warp256_kernel(const void* __restrict__ up_q8, long long streams,
                                                long long hidden,
                                                const float* __restrict__ lo_buf,
                                                const float* __restrict__ xn_buf,
                                                float* __restrict__ mixed) {
  __shared__ float s_lo[256];
  s_lo[threadIdx.x] = lo_buf[threadIdx.x];
  __syncthreads();

  const long long warp_id = (long long)(threadIdx.x >> 5);
  const long long lane = (long long)(threadIdx.x & 31);
  const long long d = (long long)blockIdx.x * 8 + warp_id;
  if (d >= hidden) return;

  constexpr std::size_t row_bytes = 8u * sizeof(BlockQ8_0);
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    const BlockQ8_0* blks = reinterpret_cast<const BlockQ8_0*>(
        static_cast<const uint8_t*>(up_q8) + (std::size_t)(c * hidden + d) * row_bytes);
    float a[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float dd = pt10_half_to_float(blks[b].d);
      const float w = __fmul_rn(dd, (float)blks[b].qs[lane]);
      a[b] = __fmaf_rn(w, s_lo[b * 32 + lane], 0.0f);
    }
    float v = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    if (lane == 0) {
      const float g = 1.0f / (1.0f + expf(-v));
      acc += g * xn_buf[c * hidden + d];
    }
  }
  if (lane == 0) mixed[d] = acc / (float)streams;
}

// M16-3a：小批次（1 <= NTOK <= 8）HC Q8_0 直读批核。
// 每块 Q8_0 权重仅从显存读取 1 次并复用到全部 NTOK 个 token，归约树与单 token 版逐位一致。
__global__ void hc_xn_batch_kernel(const float* const* __restrict__ stacks,
                                   const float* __restrict__ norm, long long streams,
                                   long long hidden, float offset, float eps,
                                   float* __restrict__ xn_b) {
  const long long c = (long long)blockIdx.x;
  const long long t = (long long)blockIdx.y;
  if (c >= streams) return;
  const float* x = stacks[t] + c * hidden;
  const float* g = norm + c * hidden;
  float sum = 0.0f;
  for (long long d = threadIdx.x; d < hidden; d += blockDim.x) sum += x[d] * x[d];
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(red[0] / (float)hidden + eps);
  float* dst = xn_b + (t * streams + c) * hidden;
  for (long long d = threadIdx.x; d < hidden; d += blockDim.x) dst[d] = x[d] * inv * (offset + g[d]);
}

template <int NTOK>
__global__ void hc_lo_inject_q8_batch_kernel(const void* __restrict__ down_q8,
                                             const void* __restrict__ inject_q8, long long streams,
                                             long long hidden, long long lowrank,
                                             const float* __restrict__ xn_b,
                                             float* __restrict__ lo_b,
                                             float* __restrict__ inject_b) {
  const long long row = (long long)blockIdx.x;
  const bool is_lo = (row < lowrank);
  const long long total_rows = lowrank + (inject_b != nullptr ? streams : 0);
  if (row >= total_rows) return;
  const long long width = streams * hidden;
  const long long nblk = width >> 5;
  const std::size_t row_bytes = (std::size_t)nblk * sizeof(BlockQ8_0);
  const uint8_t* base = is_lo ? static_cast<const uint8_t*>(down_q8) + (std::size_t)row * row_bytes
                              : static_cast<const uint8_t*>(inject_q8) +
                                    (std::size_t)(row - lowrank) * row_bytes;
  const long long tid = (long long)threadIdx.x;
  const long long lane = tid & 31;
  float acc[NTOK];
#pragma unroll
  for (int t = 0; t < NTOK; ++t) acc[t] = 0.0f;
  for (long long b = (tid >> 5); b < nblk; b += (kThreads >> 5)) {
    const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(base) + b;
    const float d = pt10_half_to_float(blk->d);
    const float w = __fmul_rn(d, (float)blk->qs[lane]);
    const long long col = b * 32 + lane;
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      acc[t] = __fmaf_rn(w, xn_b[t * width + col], acc[t]);
    }
  }
  __shared__ float red[kThreads];
#pragma unroll
  for (int t = 0; t < NTOK; ++t) {
    if (t > 0) __syncthreads();
    red[tid] = acc[t];
    __syncthreads();
    if (tid < 32) {
      const float s0 = red[tid] + red[tid + 128];
      const float s1 = red[tid + 32] + red[tid + 160];
      const float s2 = red[tid + 64] + red[tid + 192];
      const float s3 = red[tid + 96] + red[tid + 224];
      float v = (s0 + s2) + (s1 + s3);
      v += __shfl_down_sync(0xffffffffu, v, 16);
      v += __shfl_down_sync(0xffffffffu, v, 8);
      v += __shfl_down_sync(0xffffffffu, v, 4);
      v += __shfl_down_sync(0xffffffffu, v, 2);
      v += __shfl_down_sync(0xffffffffu, v, 1);
      if (tid == 0) {
        const float val = v / (float)streams;
        if (is_lo) {
          lo_b[t * lowrank + row] = val / (1.0f + expf(-val));
        } else {
          inject_b[t * streams + (row - lowrank)] = 2.0f / (1.0f + expf(-val));
        }
      }
    }
  }
}

template <int NTOK>
__global__ void hc_gate_mixed_q8_warp256_batch_kernel(const void* __restrict__ up_q8,
                                                      long long streams, long long hidden,
                                                      const float* __restrict__ lo_b,
                                                      const float* __restrict__ xn_b,
                                                      float* __restrict__ mixed_b) {
  const long long warp_id = (long long)(threadIdx.x >> 5);
  const long long lane = (long long)(threadIdx.x & 31);
  const long long d = (long long)blockIdx.x * 8 + warp_id;

  __shared__ float s_lo[(NTOK > 4) ? NTOK : 1][256];
  float lo_reg[(NTOK <= 4) ? NTOK : 1][8];
  if constexpr (NTOK > 4) {
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      s_lo[t][threadIdx.x] = __ldg(&lo_b[t * 256 + threadIdx.x]);
    }
    __syncthreads();
  } else {
    if (d >= hidden) return;
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        lo_reg[t][b] = __ldg(&lo_b[t * 256 + b * 32 + lane]);
      }
    }
  }
  if (d >= hidden) return;

  const long long width = streams * hidden;
  constexpr std::size_t row_bytes = 8u * sizeof(BlockQ8_0);
  float acc[NTOK];
#pragma unroll
  for (int t = 0; t < NTOK; ++t) acc[t] = 0.0f;

  for (long long c = 0; c < streams; ++c) {
    const BlockQ8_0* blks = reinterpret_cast<const BlockQ8_0*>(
        static_cast<const uint8_t*>(up_q8) + (std::size_t)(c * hidden + d) * row_bytes);
    const float d_lane = (lane < 8) ? pt10_half_to_float(__ldg(&blks[lane].d)) : 0.0f;
    float w[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float dd = __shfl_sync(0xffffffffu, d_lane, b);
      w[b] = __fmul_rn(dd, (float)__ldg(&blks[b].qs[lane]));
    }
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      float a[8];
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const float lv = (NTOK <= 4) ? lo_reg[t][b] : s_lo[t][b * 32 + lane];
        a[b] = __fmaf_rn(w[b], lv, 0.0f);
      }
      float v = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
      v += __shfl_down_sync(0xffffffffu, v, 16);
      v += __shfl_down_sync(0xffffffffu, v, 8);
      v += __shfl_down_sync(0xffffffffu, v, 4);
      v += __shfl_down_sync(0xffffffffu, v, 2);
      v += __shfl_down_sync(0xffffffffu, v, 1);
      if (lane == 0) {
        const float g = 1.0f / (1.0f + expf(-v));
        acc[t] += g * __ldg(&xn_b[t * width + c * hidden + d]);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      mixed_b[t * hidden + d] = acc[t] / (float)streams;
    }
  }
}

/// 单 token：gate + mixed 融合（每 block 一个输出列 d，256 线程，逐 stream 顺序）。
/// gate 点积的 256 路树与旧 hc_gate_kernel 相同；mixed 按 c 升序累加后 /streams
/// （与旧 hc_mixed_kernel 同一表达式，仅 tid 0 写回）。
__global__ void hc_gate_mixed_q8_kernel(const void* __restrict__ up_q8, long long streams,
                                        long long hidden, long long lowrank,
                                        const float* __restrict__ lo_buf,
                                        const float* __restrict__ xn_buf,
                                        float* __restrict__ mixed) {
  const long long d = (long long)blockIdx.x;
  if (d >= hidden) return;
  const long long tid = (long long)threadIdx.x;
  const long long lane = tid & 31;
  const long long nblk = lowrank >> 5;
  const std::size_t row_bytes = (std::size_t)nblk * sizeof(BlockQ8_0);
  const long long width = streams * hidden;
  __shared__ float red[kThreads];
  float acc = 0.0f;
  for (long long c = 0; c < streams; ++c) {
    const uint8_t* wrow =
        static_cast<const uint8_t*>(up_q8) + (std::size_t)(c * hidden + d) * row_bytes;
    float a = 0.0f;
    for (long long b = (tid >> 5); b < nblk; b += (kThreads >> 5)) {
      const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(wrow) + b;
      const float dd = pt10_half_to_float(blk->d);
      const float w = __fmul_rn(dd, (float)blk->qs[lane]);
      a = __fmaf_rn(w, lo_buf[b * 32 + lane], a);
    }
    red[tid] = a;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
      if (tid < s) red[tid] += red[tid + s];
      __syncthreads();
    }
    const float g = 1.0f / (1.0f + expf(-red[0]));
    acc += g * xn_buf[c * hidden + d];
    __syncthreads();
  }
  if (tid == 0) mixed[d] = acc / (float)streams;
}

// ---------------------------------------------------------------------------
// embedding / final norm / lm_head
// ---------------------------------------------------------------------------

__global__ void embedding_lookup_kernel(const float* __restrict__ tok_emb,
                                        const int* __restrict__ tokens, long long n,
                                        long long vocab, long long hidden, float* __restrict__ out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * hidden) return;
  const long long t = idx / hidden;
  const long long d = idx % hidden;
  const int tok = tokens[t];
  if (tok < 0 || tok >= vocab) {
    out[idx] = 0.0f;
    return;
  }
  out[idx] = tok_emb[(long long)tok * hidden + d];
}

__global__ void final_norm_kernel(const float* __restrict__ x, const float* __restrict__ norm,
                                  long long hidden, float eps, float* __restrict__ y) {
  float sum = 0.0f;
  for (long long i = threadIdx.x; i < hidden; i += blockDim.x) sum += x[i] * x[i];
  __shared__ float red[kThreads];
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(red[0] / (float)hidden + eps);
  for (long long i = threadIdx.x; i < hidden; i += blockDim.x) y[i] = x[i] * inv * norm[i];
}

__global__ void lm_head_kernel(const float* __restrict__ hidden, const float* __restrict__ lm,
                               long long vocab, long long hidden_dim, float* __restrict__ logits) {
  const long long r = (long long)blockIdx.x;
  if (r >= vocab) return;
  const float* row = lm + r * hidden_dim;
  float acc = 0.0f;
  for (long long c = threadIdx.x; c < hidden_dim; c += blockDim.x) acc += row[c] * hidden[c];
  __shared__ float red[kThreads];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) logits[r] = red[0];
}

// ---------------------------------------------------------------------------
// M3-2 additive 小算子 / 融合算子（M3-2，owner: worker-kernel）
// 逐元素运算用显式 __fmul_rn / __fadd_rn，不收缩 FMA，与 CPU 参考同序。
// ---------------------------------------------------------------------------

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
                           long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = __fadd_rn(a[i], b[i]);
}

__global__ void mul_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
                           long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = __fmul_rn(a[i], b[i]);
}

__global__ void axpy_kernel(float* __restrict__ y, const float* __restrict__ x, float scale, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = __fadd_rn(y[i], __fmul_rn(scale, x[i]));
}

__global__ void add_scaled_dev_kernel(float* __restrict__ y, const float* __restrict__ x,
                                      const float* __restrict__ scale_dev, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float scale = scale_dev[0];
  y[i] = __fadd_rn(y[i], __fmul_rn(scale, x[i]));
}

__global__ void scale_dev_kernel(const float* __restrict__ x, const float* __restrict__ scale_dev,
                                 float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = __fmul_rn(scale_dev[0], x[i]);
}

__global__ void weighted_sum_kernel(const float* __restrict__ x, const float* __restrict__ w_dev,
                                    long long k, long long n, float* __restrict__ y) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = __fmul_rn(w_dev[0], x[i]);
  for (long long j = 1; j < k; ++j) acc = __fadd_rn(acc, __fmul_rn(w_dev[j], x[j * n + i]));
  y[i] = acc;
}

__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = gate[i];
  const float s = g / (1.0f + expf(-g));
  y[i] = __fmul_rn(s, up[i]);
}

__global__ void bias_add_kernel(const float* __restrict__ x, const float* __restrict__ bias, long long rows,
                                long long cols, float* __restrict__ y) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = rows * cols;
  if (idx >= total) return;
  const long long c = idx % cols;
  const float b = bias != nullptr ? bias[c] : 0.0f;
  y[idx] = __fadd_rn(x[idx], b);
}

__global__ void deinterleave_qgate_kernel(const float* __restrict__ src, long long heads,
                                          long long head_dim, float* __restrict__ q,
                                          float* __restrict__ gate) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = heads * head_dim;
  if (idx >= total) return;
  const long long h = idx / head_dim;
  const long long d = idx % head_dim;
  const long long base = h * 2 * head_dim;
  q[idx] = src[base + d];
  gate[idx] = src[base + head_dim + d];
}

__global__ void expand_heads_kernel(const float* __restrict__ src, long long src_heads, long long dst_heads,
                                    long long head_dim, float* __restrict__ dst) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = dst_heads * head_dim;
  if (idx >= total) return;
  const long long h = idx / head_dim;
  const long long d = idx % head_dim;
  const long long group = dst_heads / src_heads;
  dst[idx] = src[(h / group) * head_dim + d];
}

__global__ void bf16_to_f32_kernel(const unsigned short* __restrict__ src, float* __restrict__ dst, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __uint_as_float((uint32_t)src[i] << 16);
}

__global__ void f16_to_f32_kernel(const unsigned short* __restrict__ src, float* __restrict__ dst, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __half2float(__ushort_as_half(src[i]));
}

__global__ void gather_rows_kernel(const float* __restrict__ table, const int* __restrict__ idx, long long n,
                                   long long row_len, float* __restrict__ out) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = n * row_len;
  if (i >= total) return;
  const long long r = i / row_len;
  const long long c = i % row_len;
  const long long src_row = (long long)idx[r];
  out[i] = table[src_row * row_len + c];
}

}  // namespace

// ---------------------------------------------------------------------------
// QSA block 选择（公共 API；依赖上方匿名 namespace 的 qsa_block_scores_kernel /
// qsa_pick_kernel）。
// ---------------------------------------------------------------------------

void gpu_qsa_select_blocks(const float* q_heads, const float* k_cache, std::int64_t n_pos,
                           std::int64_t position, std::int64_t index_heads, std::int64_t index_dim,
                           std::int64_t compress_ratio, std::int64_t block_budget,
                           float* scores, int* picked, std::int64_t* out_count, void* stream) {
  if (n_pos <= 0 || index_heads <= 0 || index_dim <= 0 || compress_ratio <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_qsa_select_blocks: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // center_pos 与 CPU 参考一致：position >= n_pos 时钳到 n_pos-1（ops.cpp:175）。
  long long center_pos = position;
  if (center_pos >= n_pos) center_pos = n_pos - 1;
  const long long center_block = center_pos / compress_ratio;
  const long long n_blocks = center_block + 1;
  const long long budget = block_budget > 0 ? block_budget : 1;
  // 分数 kernel：grid = n_blocks（每 block 一个候选块；1 warp/block，仅 lane 0 串行计算
  // 以保持与旧实现逐位相同的累加顺序）。
  qsa_block_scores_kernel<<<(int)n_blocks, 32, 0, s>>>(
      q_heads, k_cache, (long long)n_pos, center_pos, (long long)index_heads,
      (long long)index_dim, compress_ratio, scores);
  ck(cudaGetLastError(), "gpu_qsa_select_blocks scores launch");
  // 路由 kernel：单 block 并行 rank 选择；无需动态 shared。
  qsa_pick_kernel<<<1, kQsaPickThreads, 0, s>>>(
      scores, n_blocks, center_block, budget, picked, (long long*)out_count);
  ck(cudaGetLastError(), "gpu_qsa_select_blocks pick launch");
}

void gpu_qsa_expand_mask(const int* picked, std::int64_t n_blocks, std::int64_t compress,
                         std::int64_t n_pos, unsigned char* mask_out, void* stream) {
  if (n_pos < 0 || n_blocks < 0 || compress <= 0 ||
      (n_pos > 0 && mask_out == nullptr) || (n_blocks > 0 && picked == nullptr)) {
    throw Error(Error::Code::InvalidArgument, "gpu_qsa_expand_mask: invalid geometry");
  }
  if (n_pos == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long grid = (n_pos + kThreads - 1) / kThreads;
  qsa_expand_mask_kernel<<<(unsigned)grid, kThreads, 0, s>>>(
      picked, (long long)n_blocks, (long long)compress, (long long)n_pos, mask_out);
  ck(cudaGetLastError(), "gpu_qsa_expand_mask launch");
}

void gpu_qsa_select_blocks_dpos(const float* q_heads, const float* k_cache,
                                const std::int32_t* d_pos, std::int64_t max_blocks,
                                std::int64_t index_heads, std::int64_t index_dim,
                                std::int64_t compress_ratio, std::int64_t block_budget,
                                float* scores, int* picked, std::int64_t* out_count, void* stream) {
  if (d_pos == nullptr || max_blocks <= 0 || index_heads <= 0 || index_dim <= 0 ||
      compress_ratio <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_qsa_select_blocks_dpos: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long budget = block_budget > 0 ? block_budget : 1;
  qsa_block_scores_dpos_kernel<<<(int)max_blocks, 32, 0, s>>>(
      q_heads, k_cache, d_pos, (long long)index_heads, (long long)index_dim, compress_ratio,
      scores);
  ck(cudaGetLastError(), "gpu_qsa_select_blocks_dpos scores launch");
  qsa_pick_dpos_kernel<<<1, kQsaPickThreads, 0, s>>>(scores, d_pos, compress_ratio, budget, picked,
                                                     (long long*)out_count);
  ck(cudaGetLastError(), "gpu_qsa_select_blocks_dpos pick launch");
}

void gpu_qsa_select_blocks_batch(const float* q_heads_batch, std::int64_t q_stride,
                                 const float* k_cache, std::int64_t ntok, std::int64_t pos_base,
                                 std::int64_t max_blocks, std::int64_t index_heads,
                                 std::int64_t index_dim, std::int64_t compress_ratio,
                                 std::int64_t block_budget, float* scores_batch,
                                 unsigned char* picked_batch, void* stream) {
  if (ntok <= 0) return;
  if (q_heads_batch == nullptr || k_cache == nullptr || scores_batch == nullptr ||
      picked_batch == nullptr || pos_base < 0 || max_blocks <= 0 || index_heads <= 0 ||
      index_dim <= 0 || compress_ratio <= 0 || q_stride < index_heads * index_dim) {
    throw Error(Error::Code::InvalidArgument, "gpu_qsa_select_blocks_batch: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long budget = block_budget > 0 ? block_budget : 1;
  if (compress_ratio == 4 && (index_dim == 64 || index_dim == 128 || index_dim == 256)) {
    const dim3 tcgrid((unsigned)((max_blocks + 7) / 8), (unsigned)((ntok + 63) / 64));
    if (index_dim == 64) {
      qsa_block_scores_tc_c4_kernel<64><<<tcgrid, 128, 0, s>>>(
          q_heads_batch, (long long)q_stride, k_cache, (long long)ntok, (long long)pos_base,
          (long long)max_blocks, (long long)index_heads, scores_batch);
    } else if (index_dim == 128) {
      qsa_block_scores_tc_c4_kernel<128><<<tcgrid, 128, 0, s>>>(
          q_heads_batch, (long long)q_stride, k_cache, (long long)ntok, (long long)pos_base,
          (long long)max_blocks, (long long)index_heads, scores_batch);
    } else {
      qsa_block_scores_tc_c4_kernel<256><<<tcgrid, 128, 0, s>>>(
          q_heads_batch, (long long)q_stride, k_cache, (long long)ntok, (long long)pos_base,
          (long long)max_blocks, (long long)index_heads, scores_batch);
    }
  } else {
    const dim3 sgrid((unsigned)((max_blocks + 63) / 64), (unsigned)ntok);
    qsa_block_scores_batch_kernel<<<sgrid, 64, 0, s>>>(
        q_heads_batch, (long long)q_stride, k_cache, (long long)ntok, (long long)pos_base,
        (long long)max_blocks, (long long)index_heads, (long long)index_dim,
        (long long)compress_ratio, scores_batch);
  }
  ck(cudaGetLastError(), "gpu_qsa_select_blocks_batch scores launch");
  qsa_pick_batch_kernel<<<(unsigned)ntok, kQsaPickThreads, 0, s>>>(
      scores_batch, (long long)ntok, (long long)pos_base, (long long)max_blocks,
      (long long)compress_ratio, budget, picked_batch);
  ck(cudaGetLastError(), "gpu_qsa_select_blocks_batch pick launch");
}

void gpu_qsa_expand_mask_dpos(const int* picked, std::int64_t compress, const std::int32_t* d_pos,
                              std::int64_t max_pos, unsigned char* mask_out, void* stream) {
  if (d_pos == nullptr || max_pos <= 0 || compress <= 0 || picked == nullptr ||
      mask_out == nullptr) {
    throw Error(Error::Code::InvalidArgument, "gpu_qsa_expand_mask_dpos: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long grid = (max_pos + kThreads - 1) / kThreads;
  qsa_expand_mask_dpos_kernel<<<(unsigned)grid, kThreads, 0, s>>>(picked, (long long)compress,
                                                                  d_pos, mask_out);
  ck(cudaGetLastError(), "gpu_qsa_expand_mask_dpos launch");
}

// ---------------------------------------------------------------------------
// 公共 API
// ---------------------------------------------------------------------------

void gpu_sigmoid(const float* x, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_sigmoid: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  sigmoid_kernel<<<grid, kThreads, 0, s>>>(x, y, (long long)n);
  ck(cudaGetLastError(), "gpu_sigmoid launch");
}

void gpu_silu(const float* x, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_silu: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  silu_kernel<<<grid, kThreads, 0, s>>>(x, y, (long long)n);
  ck(cudaGetLastError(), "gpu_silu launch");
}

void gpu_softplus(const float* x, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_softplus: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  softplus_kernel<<<grid, kThreads, 0, s>>>(x, y, (long long)n);
  ck(cudaGetLastError(), "gpu_softplus launch");
}

void gpu_rmsnorm(const float* x, const float* weight, std::int64_t rows, std::int64_t cols,
                 float eps, float* y, void* stream) {
  if (rows <= 0 || cols <= 0) throw Error(Error::Code::InvalidArgument, "gpu_rmsnorm: rows/cols must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  rmsnorm_kernel<<<(int)rows, kThreads, 0, s>>>(x, weight, (long long)rows, (long long)cols, eps, y);
  ck(cudaGetLastError(), "gpu_rmsnorm launch");
}

void gpu_l2norm_scaled(float* v, std::int64_t rows, std::int64_t cols, float eps, float scale,
                       void* stream) {
  if (rows <= 0 || cols <= 0) throw Error(Error::Code::InvalidArgument, "gpu_l2norm_scaled: rows/cols must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  l2norm_kernel<<<(int)rows, kThreads, 0, s>>>(v, (long long)rows, (long long)cols, eps, scale);
  ck(cudaGetLastError(), "gpu_l2norm_scaled launch");
}

void gpu_rope_partial_neox(float* q, float* k, std::int64_t q_rows, std::int64_t k_rows,
                           std::int64_t head_dim, std::int64_t rotary_dim, float theta,
                           std::int64_t position, void* stream) {
  if (q_rows < 0 || k_rows < 0 || head_dim <= 0 || rotary_dim < 2 || rotary_dim > head_dim) {
    throw Error(Error::Code::InvalidArgument, "gpu_rope_partial_neox: invalid geometry");
  }
  const long long total = q_rows + k_rows;
  if (total == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long half = rotary_dim / 2;
  const int threads = (int)(half < kThreads ? half : kThreads);
  rope_kernel<<<(int)total, threads, 0, s>>>(q, k, (long long)q_rows, (long long)k_rows,
                                             (long long)head_dim, (long long)rotary_dim, theta,
                                             (long long)position);
  ck(cudaGetLastError(), "gpu_rope_partial_neox launch");
}

void gpu_rope_partial_neox_dpos(float* q, float* k, std::int64_t q_rows, std::int64_t k_rows,
                                std::int64_t head_dim, std::int64_t rotary_dim, float theta,
                                const std::int32_t* d_pos, void* stream) {
  if (d_pos == nullptr || q_rows < 0 || k_rows < 0 || head_dim <= 0 || rotary_dim < 2 ||
      rotary_dim > head_dim) {
    throw Error(Error::Code::InvalidArgument, "gpu_rope_partial_neox_dpos: invalid geometry");
  }
  const long long total = q_rows + k_rows;
  if (total == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long half = rotary_dim / 2;
  const int threads = (int)(half < kThreads ? half : kThreads);
  rope_dpos_kernel<<<(int)total, threads, 0, s>>>(q, k, (long long)q_rows, (long long)k_rows,
                                                  (long long)head_dim, (long long)rotary_dim, theta,
                                                  d_pos);
  ck(cudaGetLastError(), "gpu_rope_partial_neox_dpos launch");
}

void gpu_causal_conv1d_silu(const float* x, const float* w, const float* bias, std::int64_t ch,
                            std::int64_t conv_ch, std::int64_t hist, float* y, void* stream) {
  // kernel 内 K 固定为 4：j=0..2 取历史、j=3 取当前 token，因此历史长度必须恰好为 3。
  // hist<3 会让 j<3 分支读到负偏移（越界），hist>3 会静默丢掉较新的历史步。
  if (ch <= 0 || conv_ch <= 0 || hist != 3) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_causal_conv1d_silu: invalid geometry (kernel K=4 requires hist==3)");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = ch * conv_ch;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  conv1d_silu_kernel<<<grid, kThreads, 0, s>>>(x, w, bias, (long long)ch, (long long)conv_ch,
                                               (long long)hist, y);
  ck(cudaGetLastError(), "gpu_causal_conv1d_silu launch");
}

void gpu_gdn_gate(const float* ba, const float* a_log, const float* dt_bias, std::int64_t v_heads,
                  float* alpha_out, float* beta_out, void* stream) {
  if (v_heads <= 0) throw Error(Error::Code::InvalidArgument, "gpu_gdn_gate: v_heads must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((v_heads + kThreads - 1) / kThreads);
  gdn_gate_kernel<<<grid, kThreads, 0, s>>>(ba, a_log, dt_bias, (long long)v_heads, alpha_out,
                                            beta_out);
  ck(cudaGetLastError(), "gpu_gdn_gate launch");
}

void gpu_gdn_state_step(const float* q, const float* k, const float* v, const float* alpha,
                        const float* beta, float* ssm, std::int64_t v_heads, std::int64_t hd_v,
                        std::int64_t hd_k, float* out, void* stream) {
  if (v_heads <= 0 || hd_v <= 0 || hd_k <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_gdn_state_step: invalid geometry");
  }
  if (hd_v > kThreads) {
    throw Error(Error::Code::InvalidArgument, "gpu_gdn_state_step: hd_v must be <= 256");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  gdn_state_kernel<<<(int)v_heads, (int)hd_v, 0, s>>>(q, k, v, alpha, beta, ssm, (long long)v_heads,
                                                      (long long)hd_v, (long long)hd_k, out);
  ck(cudaGetLastError(), "gpu_gdn_state_step launch");
}

void gpu_gdn_state_step_grouped(const float* q, const float* k, const float* v,
                                const float* alpha, const float* beta, float* ssm,
                                std::int64_t v_heads, std::int64_t k_heads, std::int64_t hd_v,
                                std::int64_t hd_k, float* out, void* stream) {
  if (v_heads <= 0 || k_heads <= 0 || v_heads % k_heads != 0 || hd_v <= 0 || hd_k <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_gdn_state_step_grouped: invalid geometry");
  }
  if (hd_v > kThreads) {
    throw Error(Error::Code::InvalidArgument, "gpu_gdn_state_step_grouped: hd_v must be <= 256");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const char* ae = std::getenv("PT10_QWEN4_GGUF_ALIGN");
  const int tiled_v = (ae != nullptr && ae[0] != '\0' && ae[0] != '0') ? 1 : 0;
  if ((hd_k % 32) == 0 && hd_k <= 256) {
    const dim3 grid((unsigned)v_heads, (unsigned)((hd_v + 3) / 4));
    gdn_state_grouped_warp_kernel<<<grid, 128, 0, s>>>(
        q, k, v, alpha, beta, ssm, (long long)v_heads, (long long)k_heads, (long long)hd_v,
        (long long)hd_k, tiled_v, out);
  } else {
    gdn_state_grouped_kernel<<<(int)v_heads, (int)hd_v, 0, s>>>(
        q, k, v, alpha, beta, ssm, (long long)v_heads, (long long)k_heads, (long long)hd_v,
        (long long)hd_k, tiled_v, out);
  }
  ck(cudaGetLastError(), "gpu_gdn_state_step_grouped launch");
}

void gpu_gdn_out_norm(const float* v_out, const float* z, const float* ssm_norm,
                      std::int64_t v_heads, std::int64_t hd_v, float eps, float* y, void* stream) {
  if (v_heads <= 0 || hd_v <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_gdn_out_norm: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  gdn_out_norm_kernel<<<(int)v_heads, kThreads, 0, s>>>(v_out, z, ssm_norm, (long long)v_heads,
                                                        (long long)hd_v, eps, y);
  ck(cudaGetLastError(), "gpu_gdn_out_norm launch");
}

void gpu_full_attn(const float* q, const float* keys, const float* values, std::int64_t n_pos,
                   std::int64_t n_heads, std::int64_t n_kv_heads, std::int64_t head_dim, float* out,
                   const float* gate, float* y, const unsigned char* pos_mask, void* stream) {
  if (n_pos <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      n_heads % n_kv_heads != 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn: invalid geometry");
  }
  if (head_dim > kThreads) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn: head_dim must be <= 256");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // fast 路径：head_dim 为 4 的倍数、q/keys/values 16B 对齐、且 n_pos > 8（float4 读）；
  // 否则走通用回退核。n_pos <= 8 回退的理由：单遍在线 softmax 的 warp 归约/合并改变了
  // fp32 舍入顺序，在 tiny 几何（n_pos=3、输出存在相消近零元素）上纯相对误差会到
  // ~1.4e-6（绝对误差 ~1e-7）；这种长度的注意力耗时微不足道，保留旧核（与 CPU 参考同序）
  // 逐位语义，不改动既有 tiny 纯相对 1e-6 门。n_pos > 8 的 fast 路径由双判据（rel+abs）
  // 对拍覆盖（test_full_attn_variants 与 16/2/256 真实几何）。
  const auto aligned16 = [](const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
  };
  const bool fast_ok = (head_dim % 4 == 0) && n_pos > 8 && aligned16(q) && aligned16(keys) &&
                       aligned16(values);
  if (!fast_ok) {
    full_attn_generic_kernel<<<(int)n_heads, (int)head_dim, 0, s>>>(
        q, keys, values, (long long)n_pos, (long long)n_heads, (long long)n_kv_heads,
        (long long)head_dim, pos_mask, out, gate, y);
    ck(cudaGetLastError(), "gpu_full_attn launch");
    return;
  }
  const dim3 grid((unsigned)n_heads);
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_fast_kernel<1, true><<<grid, block, 0, s>>>(
          q, keys, values, (long long)n_pos, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y);
    } else {
      full_attn_fast_kernel<1, false><<<grid, block, 0, s>>>(
          q, keys, values, (long long)n_pos, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y);
    }
  } else {
    if (head_dim == 256) {
      full_attn_fast_kernel<2, true><<<grid, block, 0, s>>>(
          q, keys, values, (long long)n_pos, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y);
    } else {
      full_attn_fast_kernel<2, false><<<grid, block, 0, s>>>(
          q, keys, values, (long long)n_pos, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn launch");
}

void gpu_full_attn_dpos(const float* q, const float* keys, const float* values,
                        const std::int32_t* d_pos, std::int64_t n_heads, std::int64_t n_kv_heads,
                        std::int64_t head_dim, float* out, const float* gate, float* y,
                        const unsigned char* pos_mask, bool use_fast, void* stream) {
  if (d_pos == nullptr || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      n_heads % n_kv_heads != 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_dpos: invalid geometry");
  }
  if (head_dim > kThreads) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_dpos: head_dim must be <= 256");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const auto aligned16 = [](const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
  };
  const bool fast_ok =
      use_fast && (head_dim % 4 == 0) && aligned16(q) && aligned16(keys) && aligned16(values);
  if (!fast_ok) {
    full_attn_generic_dpos_kernel<<<(int)n_heads, (int)head_dim, 0, s>>>(
        q, keys, values, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
        pos_mask, out, gate, y);
    ck(cudaGetLastError(), "gpu_full_attn_dpos launch");
    return;
  }
  const dim3 grid((unsigned)n_heads);
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_fast_dpos_kernel<1, true><<<grid, block, 0, s>>>(
          q, keys, values, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y);
    } else {
      full_attn_fast_dpos_kernel<1, false><<<grid, block, 0, s>>>(
          q, keys, values, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y);
    }
  } else {
    if (head_dim == 256) {
      full_attn_fast_dpos_kernel<2, true><<<grid, block, 0, s>>>(
          q, keys, values, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y);
    } else {
      full_attn_fast_dpos_kernel<2, false><<<grid, block, 0, s>>>(
          q, keys, values, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_dpos launch");
}

// M23-1: FP16 KV Cache 向量化在线 Softmax FullAttention（支持直接 GQA 索引与 host/d_pos 双模式）。
template <int VEC, bool FULL>
__global__ __launch_bounds__(kAttnThreads) void full_attn_fast_kv_f16_kernel(
    const float* __restrict__ q, const __half* __restrict__ keys,
    const __half* __restrict__ values, long long n_pos_host, const std::int32_t* __restrict__ d_pos,
    long long n_heads, long long n_kv_heads, long long head_dim,
    const unsigned char* __restrict__ pos_mask, float* __restrict__ out,
    const float* __restrict__ gate, float* __restrict__ y, long long gqa,
    long long q_head_base, long long kv_head_base, const std::int32_t* __restrict__ block_table,
    long long block_size) {
  constexpr int kVecDim = 4 * VEC;
  const long long n_pos = (d_pos != nullptr) ? (static_cast<long long>(*d_pos) + 1LL) : n_pos_host;
  const long long h = (long long)blockIdx.x;
  if (h >= n_heads) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long kh = (q_head_base + h) / gqa - kv_head_base;
  const long long row_stride = n_kv_heads * head_dim;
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

  __shared__ float sh_m[kAttnWarps];
  __shared__ float sh_l[kAttnWarps];
  __shared__ float sh_acc[kAttnWarps * kAttnShStride];

  const float scale = rsqrtf((float)head_dim);
  float m = -INFINITY;
  float l = 0.0f;
  float acc[kVecDim];
#pragma unroll
  for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
  bool dense_only = (pos_mask == nullptr);
  for (int pass = 0; pass < 2; ++pass) {
    const bool use_mask = !dense_only;
    for (long long pos = warp; pos < n_pos; pos += kAttnWarps) {
      if (use_mask && !pos_mask[pos]) continue;
      const long long phys_pos =
          (block_table != nullptr)
              ? (static_cast<long long>(block_table[pos / block_size]) * block_size +
                 (pos % block_size))
              : pos;
      const __half* kk = kbase + phys_pos * row_stride;
      float dot = 0.0f;
      if (lane_full) {
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          const __half2* kh2 = reinterpret_cast<const __half2*>(kk + dim_base + 4 * j);
          const float2 f0 = __half22float2(kh2[0]);
          const float2 f1 = __half22float2(kh2[1]);
          dot += qreg[4 * j + 0] * f0.x;
          dot += qreg[4 * j + 1] * f0.y;
          dot += qreg[4 * j + 2] * f1.x;
          dot += qreg[4 * j + 3] * f1.y;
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
      const __half* vv = vbase + phys_pos * row_stride;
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
    if (gmax == -INFINITY && !dense_only) {
      dense_only = true;
      m = -INFINITY;
      l = 0.0f;
#pragma unroll
      for (int i = 0; i < kVecDim; ++i) acc[i] = 0.0f;
      __syncthreads();
      continue;
    }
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
      out[off] = res;
      y[off] = res / (1.0f + expf(-gate[off]));
    }
    break;
  }
}

void gpu_full_attn_kv_f16(const float* q, const void* keys_f16, const void* values_f16,
                          std::int64_t n_pos, std::int64_t n_heads, std::int64_t n_kv_heads,
                          std::int64_t head_dim, float* out, const float* gate, float* y,
                          const unsigned char* pos_mask, void* stream, std::int64_t gqa,
                          std::int64_t q_head_base, std::int64_t kv_head_base,
                          const std::int32_t* block_table, std::int64_t block_size) {
  if (n_pos <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (gqa <= 0 && n_heads % n_kv_heads != 0) || head_dim > kThreads ||
      (block_table != nullptr && block_size <= 0)) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_kv_f16: invalid geometry");
  }
  const long long eff_gqa = (gqa > 0) ? (long long)gqa : (long long)(n_heads / n_kv_heads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const __half* kf = static_cast<const __half*>(keys_f16);
  const __half* vf = static_cast<const __half*>(values_f16);
  const dim3 grid((unsigned)n_heads);
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_fast_kv_f16_kernel<1, true><<<grid, block, 0, s>>>(
          q, kf, vf, (long long)n_pos, nullptr, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_fast_kv_f16_kernel<1, false><<<grid, block, 0, s>>>(
          q, kf, vf, (long long)n_pos, nullptr, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  } else {
    if (head_dim == 256) {
      full_attn_fast_kv_f16_kernel<2, true><<<grid, block, 0, s>>>(
          q, kf, vf, (long long)n_pos, nullptr, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    } else {
      full_attn_fast_kv_f16_kernel<2, false><<<grid, block, 0, s>>>(
          q, kf, vf, (long long)n_pos, nullptr, (long long)n_heads, (long long)n_kv_heads,
          (long long)head_dim, pos_mask, out, gate, y, eff_gqa, (long long)q_head_base,
          (long long)kv_head_base, block_table, (long long)block_size);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_kv_f16 launch");
}

void gpu_full_attn_kv_f16_dpos(const float* q, const void* keys_f16, const void* values_f16,
                               const std::int32_t* d_pos, std::int64_t n_heads,
                               std::int64_t n_kv_heads, std::int64_t head_dim, float* out,
                               const float* gate, float* y, const unsigned char* pos_mask,
                               void* stream, std::int64_t gqa, std::int64_t q_head_base,
                               std::int64_t kv_head_base, const std::int32_t* block_table,
                               std::int64_t block_size) {
  if (d_pos == nullptr || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (gqa <= 0 && n_heads % n_kv_heads != 0) || head_dim > kThreads ||
      (block_table != nullptr && block_size <= 0)) {
    throw Error(Error::Code::InvalidArgument, "gpu_full_attn_kv_f16_dpos: invalid geometry");
  }
  const long long eff_gqa = (gqa > 0) ? (long long)gqa : (long long)(n_heads / n_kv_heads);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const __half* kf = static_cast<const __half*>(keys_f16);
  const __half* vf = static_cast<const __half*>(values_f16);
  const dim3 grid((unsigned)n_heads);
  const dim3 block(kAttnThreads);
  if (head_dim <= 128) {
    if (head_dim == 128) {
      full_attn_fast_kv_f16_kernel<1, true><<<grid, block, 0, s>>>(
          q, kf, vf, 0, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    } else {
      full_attn_fast_kv_f16_kernel<1, false><<<grid, block, 0, s>>>(
          q, kf, vf, 0, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    }
  } else {
    if (head_dim == 256) {
      full_attn_fast_kv_f16_kernel<2, true><<<grid, block, 0, s>>>(
          q, kf, vf, 0, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    } else {
      full_attn_fast_kv_f16_kernel<2, false><<<grid, block, 0, s>>>(
          q, kf, vf, 0, d_pos, (long long)n_heads, (long long)n_kv_heads, (long long)head_dim,
          pos_mask, out, gate, y, eff_gqa, (long long)q_head_base, (long long)kv_head_base,
          block_table, (long long)block_size);
    }
  }
  ck(cudaGetLastError(), "gpu_full_attn_kv_f16_dpos launch");
}

void gpu_moe_route(const float* router_logits, std::int64_t n_experts, std::int64_t top_k,
                   bool sigmoid_score, std::int64_t n_group, std::int64_t topk_group, bool renorm,
                   std::int32_t* sel_expert, float* sel_weight, void* stream) {
  // moe_route_kernel 的组约束分支用栈上 `int ord[256]` 做组号插入排序，
  // 因此 n_group 不得超过 256（真实 qwen4exp bundle 无 group 键，走直接 top-k）。
  if (n_experts <= 0 || top_k <= 0 || n_experts > 4096 || n_group > 256) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_moe_route: invalid geometry (n_experts<=4096, n_group<=256)");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // （打分与归一都在路由 kernel 内完成，见 moe_route_kernel 注释；无需单独打分 kernel。）
  // 路由 kernel：单 block；shared = score 副本 + order + eligible + group_score
  // （每区段按 4 字节对齐，与 moe_route_kernel 内布局一致）
  const auto align4 = [](std::size_t x) { return (x + 3) & ~std::size_t(3); };
  const std::size_t sh_bytes =
      align4((std::size_t)n_experts * 4) + align4((std::size_t)n_experts * 4) +
      align4((std::size_t)n_experts) + align4((std::size_t)(n_group > 0 ? n_group : 1) * 4);
  moe_route_kernel<<<1, kThreads, sh_bytes, s>>>(
      router_logits, (long long)n_experts, (long long)top_k, (long long)n_group,
      (long long)topk_group, sigmoid_score ? 1 : 0, renorm ? 1 : 0, sel_expert, sel_weight);
  ck(cudaGetLastError(), "gpu_moe_route route launch");
}

void gpu_hc_read(const float* xs, const float* norm, const float* up, const float* down,
                 const float* inject_rows, std::int64_t streams, std::int64_t hidden,
                 std::int64_t lowrank, float offset, float eps, float* mixed,
                 float* inject_out, void* stream) {
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_read: invalid geometry");
  }
  if (inject_out != nullptr && inject_rows == nullptr) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_hc_read: inject_out requires inject_rows");
  }
  const long long width = streams * hidden;
  // 简单正确性优先：内部一次性 device 缓冲（cudaMalloc + cudaFree 同步语义）。
  // 需要复用缓冲的调用方走 gpu_hc_read_with_scratch，避免每次 cudaMalloc/cudaFree。
  float* xn_buf = nullptr;
  float* lo_buf = nullptr;
  float* gate_buf = nullptr;
  ck(cudaMalloc(&xn_buf, (std::size_t)width * sizeof(float)), "gpu_hc_read alloc xn");
  ck(cudaMalloc(&lo_buf, (std::size_t)lowrank * sizeof(float)), "gpu_hc_read alloc lo");
  ck(cudaMalloc(&gate_buf, (std::size_t)width * sizeof(float)), "gpu_hc_read alloc gate");
  hc_read_launch(xs, norm, down, up, inject_rows, (long long)streams, (long long)hidden,
                 (long long)lowrank, offset, eps, mixed, xn_buf, lo_buf, gate_buf, inject_out,
                 reinterpret_cast<cudaStream_t>(stream));
  // 注意：cudaFree 会同步整个设备（含 stream 上的内核），因此这里释放是安全的；
  // 但会强制同步；循环调用的调用方应改用 gpu_hc_read_with_scratch 复用缓冲。
  ck(cudaFree(xn_buf), "gpu_hc_read free xn");
  ck(cudaFree(lo_buf), "gpu_hc_read free lo");
  ck(cudaFree(gate_buf), "gpu_hc_read free gate");
}

void gpu_hc_read_with_scratch(const float* xs, const float* norm, const float* up,
                              const float* down, const float* inject_rows, std::int64_t streams,
                              std::int64_t hidden, std::int64_t lowrank, float offset, float eps,
                              float* mixed, float* xn_buf, float* lo_buf, float* gate_buf,
                              float* inject_out, void* stream) {
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_read_with_scratch: invalid geometry");
  }
  if (inject_out != nullptr && inject_rows == nullptr) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_hc_read_with_scratch: inject_out requires inject_rows");
  }
  hc_read_launch(xs, norm, down, up, inject_rows, (long long)streams, (long long)hidden,
                 (long long)lowrank, offset, eps, mixed, xn_buf, lo_buf, gate_buf, inject_out,
                 reinterpret_cast<cudaStream_t>(stream));
}

void gpu_hc_write(float* stack, const float* y, const float* inject, std::int64_t streams,
                  std::int64_t hidden, void* stream) {
  if (streams <= 0 || hidden <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_write: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = streams * hidden;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  hc_write_kernel<<<grid, kThreads, 0, s>>>(stack, y, inject, (long long)streams,
                                            (long long)hidden);
  ck(cudaGetLastError(), "gpu_hc_write launch");
}

void gpu_hc_read_q8_with_scratch(const float* xs, const float* norm, const void* up_q8,
                                 const void* down_q8, const void* inject_q8,
                                 std::int64_t streams, std::int64_t hidden,
                                 std::int64_t lowrank, float offset, float eps, float* mixed,
                                 float* xn_buf, float* lo_buf, float* inject_out, void* stream) {
  if (streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_read_q8: invalid geometry");
  }
  if (((streams * hidden) % 32) != 0 || (lowrank % 32) != 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_hc_read_q8: Q8_0 rows require width/lowrank multiples of 32");
  }
  if (xs == nullptr || norm == nullptr || up_q8 == nullptr || down_q8 == nullptr ||
      mixed == nullptr || xn_buf == nullptr || lo_buf == nullptr) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_read_q8: null pointer");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long width = (long long)streams * (long long)hidden;
  const bool has_inject = (inject_q8 != nullptr && inject_out != nullptr);
  hc_xn_kernel<<<(int)streams, kThreads, 0, s>>>(xs, norm, (long long)streams,
                                                 (long long)hidden, offset, eps, xn_buf);
  ck(cudaGetLastError(), "hc_xn(q8) launch");
  const int grid = (int)(lowrank + (has_inject ? streams : 0));
  hc_lo_inject_q8_kernel<<<grid, kThreads, 0, s>>>(down_q8, has_inject ? inject_q8 : nullptr,
                                                   (long long)streams, (long long)hidden,
                                                   (long long)lowrank, xn_buf, lo_buf,
                                                   has_inject ? inject_out : nullptr);
  ck(cudaGetLastError(), "hc_lo_inject(q8) launch");
  (void)width;
  if (lowrank == 256) {
    const int g_grid = (int)((hidden + 7) / 8);
    hc_gate_mixed_q8_warp256_kernel<<<g_grid, kThreads, 0, s>>>(
        up_q8, (long long)streams, (long long)hidden, lo_buf, xn_buf, mixed);
  } else {
    hc_gate_mixed_q8_kernel<<<(int)hidden, kThreads, 0, s>>>(
        up_q8, (long long)streams, (long long)hidden, (long long)lowrank, lo_buf, xn_buf, mixed);
  }
  ck(cudaGetLastError(), "hc_gate_mixed(q8) launch");
}

void gpu_hc_read_q8_batch(const float* const* stacks_dev, const float* norm, const void* up_q8,
                          const void* down_q8, const void* inject_q8, std::int64_t streams,
                          std::int64_t hidden, std::int64_t lowrank, float offset, float eps,
                          std::int64_t ntok, float* mixed_b, float* xn_b, float* lo_b,
                          float* inject_b, void* stream) {
  if (ntok <= 0 || streams <= 0 || hidden <= 0 || lowrank <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_hc_read_q8_batch: invalid geometry");
  }
  if (ntok > 8) {
    const std::int64_t width = streams * hidden;
    for (std::int64_t off = 0; off < ntok; off += 8) {
      const std::int64_t cur = std::min<std::int64_t>(8, ntok - off);
      gpu_hc_read_q8_batch(stacks_dev + off, norm, up_q8, down_q8, inject_q8, streams, hidden,
                           lowrank, offset, eps, cur, mixed_b + off * hidden, xn_b + off * width,
                           lo_b + off * lowrank,
                           inject_b != nullptr ? inject_b + off * streams : nullptr, stream);
    }
    return;
  }
  if (((streams * hidden) % 32) != 0 || (lowrank % 32) != 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_hc_read_q8_batch: Q8_0 rows require width/lowrank multiples of 32");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool has_inject = (inject_q8 != nullptr && inject_b != nullptr);
  const dim3 xn_grid((unsigned)streams, (unsigned)ntok);
  hc_xn_batch_kernel<<<xn_grid, kThreads, 0, s>>>(stacks_dev, norm, (long long)streams,
                                                  (long long)hidden, offset, eps, xn_b);
  ck(cudaGetLastError(), "hc_xn_batch(q8) launch");
  const int lo_grid = (int)(lowrank + (has_inject ? streams : 0));
  const int g_grid = (int)((hidden + 7) / 8);
  const void* inj_ptr = has_inject ? inject_q8 : nullptr;
  float* inj_out = has_inject ? inject_b : nullptr;
#define PT10_LAUNCH_HC_Q8_BATCH(NT)                                                                \
  hc_lo_inject_q8_batch_kernel<NT><<<lo_grid, kThreads, 0, s>>>(                                   \
      down_q8, inj_ptr, (long long)streams, (long long)hidden, (long long)lowrank, xn_b, lo_b,     \
      inj_out);                                                                                    \
  ck(cudaGetLastError(), "hc_lo_inject_batch(q8) launch");                                         \
  if (lowrank == 256) {                                                                            \
    hc_gate_mixed_q8_warp256_batch_kernel<NT><<<g_grid, kThreads, 0, s>>>(                         \
        up_q8, (long long)streams, (long long)hidden, lo_b, xn_b, mixed_b);                        \
    ck(cudaGetLastError(), "hc_gate_mixed_batch(q8) launch");                                      \
  } else {                                                                                         \
    for (int t = 0; t < NT; ++t) {                                                                 \
      hc_gate_mixed_q8_kernel<<<(int)hidden, kThreads, 0, s>>>(                                    \
          up_q8, (long long)streams, (long long)hidden, (long long)lowrank, lo_b + t * lowrank,    \
          xn_b + t * streams * hidden, mixed_b + t * hidden);                                      \
    }                                                                                              \
    ck(cudaGetLastError(), "hc_gate_mixed_batch_gen(q8) launch");                                  \
  }
  switch (ntok) {
    case 1: PT10_LAUNCH_HC_Q8_BATCH(1); break;
    case 2: PT10_LAUNCH_HC_Q8_BATCH(2); break;
    case 3: PT10_LAUNCH_HC_Q8_BATCH(3); break;
    case 4: PT10_LAUNCH_HC_Q8_BATCH(4); break;
    case 5: PT10_LAUNCH_HC_Q8_BATCH(5); break;
    case 6: PT10_LAUNCH_HC_Q8_BATCH(6); break;
    case 7: PT10_LAUNCH_HC_Q8_BATCH(7); break;
    case 8: PT10_LAUNCH_HC_Q8_BATCH(8); break;
    default: break;
  }
#undef PT10_LAUNCH_HC_Q8_BATCH
}

void gpu_embedding_lookup(const float* tok_emb, const int32_t* tokens, std::int64_t n,
                          std::int64_t vocab, std::int64_t hidden, float* out, void* stream) {
  if (n <= 0 || vocab <= 0 || hidden <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_embedding_lookup: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = n * hidden;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  embedding_lookup_kernel<<<grid, kThreads, 0, s>>>(tok_emb, tokens, (long long)n, (long long)vocab,
                                                    (long long)hidden, out);
  ck(cudaGetLastError(), "gpu_embedding_lookup launch");
}

void gpu_final_norm(const float* x, const float* norm, std::int64_t hidden, float eps, float* y,
                    void* stream) {
  if (hidden <= 0) throw Error(Error::Code::InvalidArgument, "gpu_final_norm: hidden must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  final_norm_kernel<<<1, kThreads, 0, s>>>(x, norm, (long long)hidden, eps, y);
  ck(cudaGetLastError(), "gpu_final_norm launch");
}

void gpu_lm_head(const float* hidden, const float* lm, std::int64_t vocab, std::int64_t hidden_dim,
                 float* logits, void* stream) {
  if (vocab <= 0 || hidden_dim <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_lm_head: invalid geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  lm_head_kernel<<<(int)vocab, kThreads, 0, s>>>(hidden, lm, (long long)vocab, (long long)hidden_dim,
                                                 logits);
  ck(cudaGetLastError(), "gpu_lm_head launch");
}

// ---------------------------------------------------------------------------
// M3-2 additive 小算子 / 融合算子（公共 API）
// ---------------------------------------------------------------------------

void gpu_add(const float* a, const float* b, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_add: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  add_kernel<<<grid, kThreads, 0, s>>>(a, b, y, (long long)n);
  ck(cudaGetLastError(), "gpu_add launch");
}

void gpu_mul(const float* a, const float* b, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_mul: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  mul_kernel<<<grid, kThreads, 0, s>>>(a, b, y, (long long)n);
  ck(cudaGetLastError(), "gpu_mul launch");
}

void gpu_axpy(float* y, const float* x, float scale, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_axpy: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  axpy_kernel<<<grid, kThreads, 0, s>>>(y, x, scale, (long long)n);
  ck(cudaGetLastError(), "gpu_axpy launch");
}

void gpu_add_scaled_dev(float* y, const float* x, const float* scale_dev, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_add_scaled_dev: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  add_scaled_dev_kernel<<<grid, kThreads, 0, s>>>(y, x, scale_dev, (long long)n);
  ck(cudaGetLastError(), "gpu_add_scaled_dev launch");
}

void gpu_scale_dev(const float* x, const float* scale_dev, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_scale_dev: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  scale_dev_kernel<<<grid, kThreads, 0, s>>>(x, scale_dev, y, (long long)n);
  ck(cudaGetLastError(), "gpu_scale_dev launch");
}

void gpu_weighted_sum(const float* x, const float* w_dev, std::int64_t k, std::int64_t n, float* y,
                      void* stream) {
  if (k <= 0 || n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_weighted_sum: k/n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  weighted_sum_kernel<<<grid, kThreads, 0, s>>>(x, w_dev, (long long)k, (long long)n, y);
  ck(cudaGetLastError(), "gpu_weighted_sum launch");
}

void gpu_silu_mul(const float* gate, const float* up, float* y, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_silu_mul: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  silu_mul_kernel<<<grid, kThreads, 0, s>>>(gate, up, y, (long long)n);
  ck(cudaGetLastError(), "gpu_silu_mul launch");
}

void gpu_bias_add(const float* x, const float* bias, std::int64_t rows, std::int64_t cols, float* y,
                  void* stream) {
  if (rows <= 0 || cols <= 0) throw Error(Error::Code::InvalidArgument, "gpu_bias_add: rows/cols must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = (long long)rows * cols;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  bias_add_kernel<<<grid, kThreads, 0, s>>>(x, bias, (long long)rows, (long long)cols, y);
  ck(cudaGetLastError(), "gpu_bias_add launch");
}

void gpu_deinterleave_qgate(const float* src, std::int64_t heads, std::int64_t head_dim, float* q,
                            float* gate, void* stream) {
  if (heads <= 0 || head_dim <= 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_deinterleave_qgate: heads/head_dim must be > 0");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = (long long)heads * head_dim;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  deinterleave_qgate_kernel<<<grid, kThreads, 0, s>>>(src, (long long)heads, (long long)head_dim, q, gate);
  ck(cudaGetLastError(), "gpu_deinterleave_qgate launch");
}

void gpu_expand_heads(const float* src, std::int64_t src_heads, std::int64_t dst_heads, std::int64_t head_dim,
                      float* dst, void* stream) {
  if (src_heads <= 0 || dst_heads <= 0 || head_dim <= 0 || dst_heads % src_heads != 0) {
    throw Error(Error::Code::InvalidArgument, "gpu_expand_heads: invalid head geometry");
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = (long long)dst_heads * head_dim;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  expand_heads_kernel<<<grid, kThreads, 0, s>>>(src, (long long)src_heads, (long long)dst_heads,
                                                (long long)head_dim, dst);
  ck(cudaGetLastError(), "gpu_expand_heads launch");
}

void gpu_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_bf16_to_f32: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  bf16_to_f32_kernel<<<grid, kThreads, 0, s>>>(reinterpret_cast<const unsigned short*>(src), dst, (long long)n);
  ck(cudaGetLastError(), "gpu_bf16_to_f32 launch");
}

void gpu_f16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream) {
  if (n <= 0) throw Error(Error::Code::InvalidArgument, "gpu_f16_to_f32: n must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int grid = (int)((n + kThreads - 1) / kThreads);
  f16_to_f32_kernel<<<grid, kThreads, 0, s>>>(reinterpret_cast<const unsigned short*>(src), dst, (long long)n);
  ck(cudaGetLastError(), "gpu_f16_to_f32 launch");
}

void gpu_gather_rows(const float* table, const int32_t* idx, std::int64_t n, std::int64_t row_len, float* out,
                     void* stream) {
  if (n <= 0 || row_len <= 0) throw Error(Error::Code::InvalidArgument, "gpu_gather_rows: n/row_len must be > 0");
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const long long total = (long long)n * row_len;
  const int grid = (int)((total + kThreads - 1) / kThreads);
  gather_rows_kernel<<<grid, kThreads, 0, s>>>(table, reinterpret_cast<const int*>(idx), (long long)n,
                                               (long long)row_len, out);
  ck(cudaGetLastError(), "gpu_gather_rows launch");
}

}  // namespace pt10::kernels