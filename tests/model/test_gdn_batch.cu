// SPDX-License-Identifier: Apache-2.0
// tests/model/test_gdn_batch.cu — M11-4 GDN 批处理/单步 state 核逐位对拍。
//
// 对拍基准：
//   * 旧路径：先按 group 显式 expand_heads 得到 qrep/krep [ntok, v_heads*hd_k]，再用旧
//     gdn_state_reg_kernel 算术（下方 *_ref_kernel 逐字保留旧循环/表达式）计算；
//   * 新路径：prefill::gdn_state_step_batch / kernels::gpu_gdn_state_step_grouped 直接按
//     hk = hv/(v_heads/k_heads) 索引 conv 布局里的 q/k（group 折叠），并（批处理）走
//     shared 广播 + o/pred 流水。
// 断言：out 与 ssm 逐字节相同（memcmp==0），out_stride padding 哨兵不被改写，非法几何抛
// InvalidArgument。覆盖真实几何（32/16/128/128，含 ntok=2056）+ 多组小几何（group 1/2/4、
// 非 32 对齐 hd_v、非特化 hd_k=12 走 gen 回退、padding stride）。
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "gpu_ops.hpp"
#include "gpu_prefill_batch.hpp"
#include "pt10/types.hpp"

using namespace pt10;
namespace prefill = pt10::model::prefill;

namespace {

int g_fail = 0;
int g_cases = 0;

void ck_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

template <typename T>
T* dalloc(const std::vector<T>& h) {
  T* d = nullptr;
  ck_cuda(cudaMalloc(&d, h.size() * sizeof(T)), "cudaMalloc");
  ck_cuda(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
  return d;
}

template <typename T>
std::vector<T> dtoh(const T* d, std::size_t n) {
  std::vector<T> h(n);
  ck_cuda(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
  return h;
}

// ---- 旧实现参考 kernel（逐字复现 M9-1 版本，基于 expand 后 q/k） -------------------------
template <int HDK>
__global__ void gdn_state_old_ref_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                         const float* __restrict__ v, long long v_offset,
                                         long long q_stride, long long k_stride,
                                         long long v_stride, const float* __restrict__ alpha,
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

__global__ void gdn_state_old_gen_ref_kernel(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v, long long v_offset,
                                             long long q_stride, long long k_stride,
                                             long long v_stride, const float* __restrict__ alpha,
                                             const float* __restrict__ beta,
                                             float* __restrict__ ssm, long long v_heads,
                                             long long hd_v, long long hd_k, long long ntok,
                                             float* __restrict__ out, long long out_stride) {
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

void launch_old_ref(const float* qrep, const float* krep, const float* conv, long long ntok,
                    long long v_heads, long long hd_v, long long hd_k, long long kd,
                    long long conv_ch, const float* alpha, const float* beta, float* ssm,
                    float* out, long long out_stride) {
  const long long qk_stride = v_heads * hd_k;
  const dim3 grid((unsigned)v_heads);
  const dim3 block((unsigned)hd_v);
  switch (hd_k) {
    case 4:
      gdn_state_old_ref_kernel<4><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                   conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                   out, out_stride);
      break;
    case 8:
      gdn_state_old_ref_kernel<8><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                   conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                   out, out_stride);
      break;
    case 16:
      gdn_state_old_ref_kernel<16><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                    conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                    out, out_stride);
      break;
    case 32:
      gdn_state_old_ref_kernel<32><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                    conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                    out, out_stride);
      break;
    case 64:
      gdn_state_old_ref_kernel<64><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                    conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                    out, out_stride);
      break;
    case 128:
      gdn_state_old_ref_kernel<128><<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                     conv_ch, alpha, beta, ssm, v_heads, hd_v, ntok,
                                                     out, out_stride);
      break;
    default:
      gdn_state_old_gen_ref_kernel<<<grid, block>>>(qrep, krep, conv, 2 * kd, qk_stride, qk_stride,
                                                    conv_ch, alpha, beta, ssm, v_heads, hd_v, hd_k,
                                                    ntok, out, out_stride);
      break;
  }
  ck_cuda(cudaGetLastError(), "old ref launch");
}

void run_case(const char* name, long long v_heads, long long k_heads, long long hd_v,
              long long hd_k, long long ntok, long long out_pad) {
  ++g_cases;
  std::mt19937 rng(1234 + static_cast<unsigned>(g_cases * 97));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const long long group = v_heads / k_heads;
  const long long kd = k_heads * hd_k;
  const long long vd = v_heads * hd_v;
  const long long conv_ch = 2 * kd + vd;
  const long long out_stride = vd + out_pad;
  const long long state_elems = v_heads * hd_v * hd_k;

  std::vector<float> conv_h(static_cast<std::size_t>(ntok * conv_ch));
  for (auto& x : conv_h) x = dist(rng);
  std::vector<float> ssm0_h(static_cast<std::size_t>(state_elems));
  for (auto& x : ssm0_h) x = dist(rng);
  std::vector<float> alpha_h(static_cast<std::size_t>(ntok * v_heads));
  std::vector<float> beta_h(static_cast<std::size_t>(ntok * v_heads));
  for (auto& x : alpha_h) x = 0.5f + 0.25f * (dist(rng) + 1.0f);
  for (auto& x : beta_h) x = 0.2f + 0.3f * (dist(rng) + 1.0f);

  // expand q/k: qrep[t, hv, :] = q[t, (hv/group), :]；krep 同理（conv 布局 k 前有 kd 偏移）。
  std::vector<float> qrep_h(static_cast<std::size_t>(ntok * v_heads * hd_k));
  std::vector<float> krep_h(static_cast<std::size_t>(ntok * v_heads * hd_k));
  for (long long t = 0; t < ntok; ++t) {
    for (long long hv = 0; hv < v_heads; ++hv) {
      const long long hk = hv / group;
      for (long long d = 0; d < hd_k; ++d) {
        qrep_h[(t * v_heads + hv) * hd_k + d] = conv_h[t * conv_ch + hk * hd_k + d];
        krep_h[(t * v_heads + hv) * hd_k + d] = conv_h[t * conv_ch + kd + hk * hd_k + d];
      }
    }
  }
  const float sentinel = -777.25f;

  float* dconv = dalloc(conv_h);
  float* dalpha = dalloc(alpha_h);
  float* dbeta = dalloc(beta_h);
  float* dqrep = dalloc(qrep_h);
  float* dkrep = dalloc(krep_h);
  float* dssm_ref = dalloc(ssm0_h);
  float* dssm_new = dalloc(ssm0_h);
  float* dssm_new2 = dalloc(ssm0_h);
  std::vector<float> out_init_h(static_cast<std::size_t>(ntok * out_stride), sentinel);
  float* dout_ref = dalloc(out_init_h);
  float* dout_new = dalloc(out_init_h);
  float* dout_new2 = dalloc(out_init_h);

  launch_old_ref(dqrep, dkrep, dconv, ntok, v_heads, hd_v, hd_k, kd, conv_ch, dalpha, dbeta,
                 dssm_ref, dout_ref, out_stride);
  // 新路径 1：group 折叠直接读 conv 布局。
  bool threw = false;
  try {
    prefill::gdn_state_step_batch(dconv, dconv + kd, dconv, 2 * kd, conv_ch, conv_ch, conv_ch,
                                  k_heads, dalpha, dbeta, dssm_new, v_heads, hd_v, hd_k, ntok,
                                  dout_new, out_stride, nullptr);
  } catch (const std::exception& e) {
    threw = true;
    std::fprintf(stderr, "[FAIL] %s: new batch threw: %s\n", name, e.what());
  }
  // 新路径 2：显式 expand 后的 q/k（等价于旧调用方式，k_heads==v_heads）。
  if (!threw) {
    try {
      prefill::gdn_state_step_batch(dqrep, dkrep, dconv, 2 * kd, v_heads * hd_k, v_heads * hd_k,
                                    conv_ch, v_heads, dalpha, dbeta, dssm_new2, v_heads, hd_v,
                                    hd_k, ntok, dout_new2, out_stride, nullptr);
    } catch (const std::exception& e) {
      threw = true;
      std::fprintf(stderr, "[FAIL] %s: expanded new batch threw: %s\n", name, e.what());
    }
  }
  ck_cuda(cudaDeviceSynchronize(), "sync");

  auto check_same = [&](const char* tag, float* A, float* B, std::size_t n_elems,
                        float* outA, float* outB, std::size_t out_elems, bool check_pad) {
    std::vector<float> a = dtoh(A, n_elems);
    std::vector<float> b = dtoh(B, n_elems);
    int first_bad = -1;
    for (std::size_t i = 0; i < n_elems; ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
        first_bad = static_cast<int>(i);
        break;
      }
    }
    if (first_bad >= 0) {
      ++g_fail;
      std::fprintf(stderr, "[FAIL] %s %s mismatch at %d: %.9g vs %.9g\n", name, tag, first_bad,
                   a[first_bad], b[first_bad]);
    }
    std::vector<float> oa = dtoh(outA, out_elems);
    std::vector<float> ob = dtoh(outB, out_elems);
    int first_bad_o = -1;
    for (std::size_t i = 0; i < oa.size(); ++i) {
      if (std::memcmp(&oa[i], &ob[i], sizeof(float)) != 0) {
        first_bad_o = static_cast<int>(i);
        break;
      }
    }
    if (first_bad_o >= 0) {
      ++g_fail;
      std::fprintf(stderr, "[FAIL] %s %s out mismatch at %d: %.9g vs %.9g\n", name, tag,
                   first_bad_o, oa[first_bad_o], ob[first_bad_o]);
    }
    if (check_pad && out_pad > 0) {
      for (long long t = 0; t < ntok; ++t) {
        for (long long j = vd; j < out_stride; ++j) {
          const float v = oa[static_cast<std::size_t>(t * out_stride + j)];
          if (std::memcmp(&v, &sentinel, sizeof(float)) != 0) {
            ++g_fail;
            std::fprintf(stderr, "[FAIL] %s %s out padding overwritten t=%lld j=%lld\n", name,
                         tag, t, j);
            break;
          }
        }
      }
    }
  };

  if (!threw) {
    check_same("folded-vs-old", dssm_ref, dssm_new, static_cast<std::size_t>(state_elems),
               dout_ref, dout_new, static_cast<std::size_t>(ntok * out_stride), true);
    check_same("expanded-vs-old", dssm_ref, dssm_new2, static_cast<std::size_t>(state_elems),
               dout_ref, dout_new2, static_cast<std::size_t>(ntok * out_stride), true);
  }

  // ---- decode 单步（grouped vs 旧 expand+gpu_gdn_state_step）逐位 ----
  if (ntok >= 1 && !threw) {
    std::vector<float> q_dec(static_cast<std::size_t>(ntok * conv_ch), 0.0f);
    // 复用 token 0 的 q/k/v（conv 布局）做单步：v 来自 conv 的 v 段。
    std::vector<float> v_dec(static_cast<std::size_t>(vd));
    for (long long i = 0; i < vd; ++i) v_dec[i] = conv_h[2 * kd + i];
    std::vector<float> alpha1(alpha_h.begin(), alpha_h.begin() + v_heads);
    std::vector<float> beta1(beta_h.begin(), beta_h.begin() + v_heads);
    std::vector<float> q_exp(static_cast<std::size_t>(v_heads * hd_k));
    std::vector<float> k_exp(static_cast<std::size_t>(v_heads * hd_k));
    for (long long hv = 0; hv < v_heads; ++hv) {
      const long long hk = hv / group;
      for (long long d = 0; d < hd_k; ++d) {
        q_exp[hv * hd_k + d] = conv_h[hk * hd_k + d];
        k_exp[hv * hd_k + d] = conv_h[kd + hk * hd_k + d];
      }
    }
    float *dq_exp = dalloc(q_exp), *dk_exp = dalloc(k_exp), *dv_dec = dalloc(v_dec);
    float *da1 = dalloc(alpha1), *db1 = dalloc(beta1);
    float* ds_old = dalloc(ssm0_h);
    float* ds_grp = dalloc(ssm0_h);
    float* dout_old = nullptr;
    float* dout_grp = nullptr;
    ck_cuda(cudaMalloc(&dout_old, static_cast<std::size_t>(vd) * sizeof(float)), "malloc out");
    ck_cuda(cudaMalloc(&dout_grp, static_cast<std::size_t>(vd) * sizeof(float)), "malloc out");
    bool threw_dec = false;
    try {
      kernels::gpu_gdn_state_step(dq_exp, dk_exp, dv_dec, da1, db1, ds_old, v_heads, hd_v, hd_k,
                                  dout_old, nullptr);
      kernels::gpu_gdn_state_step_grouped(dconv, dconv + kd, dconv + 2 * kd, da1, db1, ds_grp,
                                          v_heads, k_heads, hd_v, hd_k, dout_grp, nullptr);
    } catch (const std::exception& e) {
      threw_dec = true;
      ++g_fail;
      std::fprintf(stderr, "[FAIL] %s decode threw: %s\n", name, e.what());
    }
    ck_cuda(cudaDeviceSynchronize(), "sync dec");
    if (!threw_dec) {
      check_same("decode-grouped-vs-old", ds_old, ds_grp, static_cast<std::size_t>(state_elems),
                 dout_old, dout_grp, static_cast<std::size_t>(vd), false);
    }
    cudaFree(dq_exp); cudaFree(dk_exp); cudaFree(dv_dec);
    cudaFree(da1); cudaFree(db1);
    cudaFree(ds_old); cudaFree(ds_grp); cudaFree(dout_old); cudaFree(dout_grp);
  }

  cudaFree(dconv); cudaFree(dalpha); cudaFree(dbeta);
  cudaFree(dqrep); cudaFree(dkrep);
  cudaFree(dssm_ref); cudaFree(dssm_new); cudaFree(dssm_new2);
  cudaFree(dout_ref); cudaFree(dout_new); cudaFree(dout_new2);
}

void run_error_cases() {
  float* dummy = nullptr;
  ck_cuda(cudaMalloc(&dummy, 64 * sizeof(float)), "malloc dummy");
  auto expect_throw = [&](const char* what, const std::function<void()>& fn) {
    try {
      fn();
      ++g_fail;
      std::fprintf(stderr, "[FAIL] expected InvalidArgument for %s\n", what);
    } catch (const Error& e) {
      if (e.code() != Error::Code::InvalidArgument) {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s wrong error: %s\n", what, e.what());
      }
    } catch (const std::exception& e) {
      ++g_fail;
      std::fprintf(stderr, "[FAIL] %s non-pt10 exception: %s\n", what, e.what());
    }
  };
  expect_throw("batch k_heads=0", [&]() {
    prefill::gdn_state_step_batch(dummy, dummy, dummy, 0, 4, 4, 4, 0, dummy, dummy, dummy, 2, 2, 4,
                                  1, dummy, 2, nullptr);
  });
  expect_throw("batch v_heads%k_heads!=0", [&]() {
    prefill::gdn_state_step_batch(dummy, dummy, dummy, 0, 4, 4, 4, 2, dummy, dummy, dummy, 3, 2, 4,
                                  1, dummy, 2, nullptr);
  });
  expect_throw("batch hd_v>256", [&]() {
    prefill::gdn_state_step_batch(dummy, dummy, dummy, 0, 4, 4, 4, 1, dummy, dummy, dummy, 1, 257,
                                  4, 1, dummy, 257, nullptr);
  });
  expect_throw("decode k_heads=0", [&]() {
    kernels::gpu_gdn_state_step_grouped(dummy, dummy, dummy, dummy, dummy, dummy, 1, 0, 2, 4, dummy,
                                        nullptr);
  });
  expect_throw("decode v_heads%k_heads!=0", [&]() {
    kernels::gpu_gdn_state_step_grouped(dummy, dummy, dummy, dummy, dummy, dummy, 3, 2, 2, 4, dummy,
                                        nullptr);
  });
  cudaFree(dummy);
}

void run_bench() {
  if (std::getenv("PT10_GDN_BENCH") == nullptr) return;
  const long long v_heads = 32, k_heads = 16, hd_v = 128, hd_k = 128, ntok = 2056;
  const long long group = v_heads / k_heads;
  const long long kd = k_heads * hd_k;
  const long long vd = v_heads * hd_v;
  const long long conv_ch = 2 * kd + vd;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> conv_h(static_cast<std::size_t>(ntok * conv_ch));
  for (auto& x : conv_h) x = dist(rng);
  std::vector<float> ssm_h(static_cast<std::size_t>(v_heads * hd_v * hd_k));
  for (auto& x : ssm_h) x = dist(rng);
  std::vector<float> a_h(static_cast<std::size_t>(ntok * v_heads), 0.9f);
  std::vector<float> b_h(static_cast<std::size_t>(ntok * v_heads), 0.3f);
  std::vector<float> junk(static_cast<std::size_t>(ntok * v_heads * hd_k));
  float *dconv = dalloc(conv_h), *dqrep = dalloc(junk), *dkrep = dalloc(junk);
  float *dssm = dalloc(ssm_h), *dalpha = dalloc(a_h), *dbeta = dalloc(b_h);
  float *dout = nullptr;
  ck_cuda(cudaMalloc(&dout, static_cast<std::size_t>(ntok * vd) * sizeof(float)), "bench out");
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  const int iters = 8;
  auto time_old = [&]() {
    prefill::expand_heads_batch(dconv, conv_ch, 0, k_heads, v_heads, hd_k, ntok, dqrep, nullptr);
    prefill::expand_heads_batch(dconv, conv_ch, kd, k_heads, v_heads, hd_k, ntok, dkrep, nullptr);
    launch_old_ref(dqrep, dkrep, dconv, ntok, v_heads, hd_v, hd_k, kd, conv_ch, dalpha, dbeta,
                   dssm, dout, vd);
  };
  auto time_new = [&]() {
    prefill::gdn_state_step_batch(dconv, dconv + kd, dconv, 2 * kd, conv_ch, conv_ch, conv_ch,
                                  k_heads, dalpha, dbeta, dssm, v_heads, hd_v, hd_k, ntok, dout,
                                  vd, nullptr);
  };
  for (int i = 0; i < 2; ++i) { time_old(); time_new(); }
  ck_cuda(cudaDeviceSynchronize(), "bench warm");
  cudaEventRecord(e0);
  for (int i = 0; i < iters; ++i) time_old();
  cudaEventRecord(e1);
  ck_cuda(cudaEventSynchronize(e1), "bench sync old");
  float ms_old = 0;
  cudaEventElapsedTime(&ms_old, e0, e1);
  cudaEventRecord(e0);
  for (int i = 0; i < iters; ++i) time_new();
  cudaEventRecord(e1);
  ck_cuda(cudaEventSynchronize(e1), "bench sync new");
  float ms_new = 0;
  cudaEventElapsedTime(&ms_new, e0, e1);
  // expand-only 时间。
  cudaEventRecord(e0);
  for (int i = 0; i < iters; ++i) {
    prefill::expand_heads_batch(dconv, conv_ch, 0, k_heads, v_heads, hd_k, ntok, dqrep, nullptr);
    prefill::expand_heads_batch(dconv, conv_ch, kd, k_heads, v_heads, hd_k, ntok, dkrep, nullptr);
  }
  cudaEventRecord(e1);
  ck_cuda(cudaEventSynchronize(e1), "bench sync exp");
  float ms_exp = 0;
  cudaEventElapsedTime(&ms_exp, e0, e1);
  std::printf("[gdn-bench] old(expand+state)=%.2f ms  expand_only=%.2f ms  new=%.2f ms  "
              "(30 layers: old=%.0f new=%.0f ms)\n",
              ms_old / iters, ms_exp / iters, ms_new / iters, ms_old / iters * 30,
              ms_new / iters * 30);
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(dconv); cudaFree(dqrep); cudaFree(dkrep); cudaFree(dssm);
  cudaFree(dalpha); cudaFree(dbeta); cudaFree(dout);
}

}  // namespace

int main() {
  // 真实几何（v_heads=32, k_heads=16, hd_v=128, hd_k=128），含 2056 token 长序列。
  run_case("real_ntok1", 32, 16, 128, 128, 1, 0);
  run_case("real_ntok3_pad", 32, 16, 128, 128, 3, 7);
  run_case("real_ntok17", 32, 16, 128, 128, 17, 0);
  run_case("real_ntok2056", 32, 16, 128, 128, 2056, 0);
  // 小 / 非对齐 / group 组合 / 非特化 hd_k 回退。
  run_case("g2_hd4_ntok5", 4, 2, 8, 4, 5, 0);
  run_case("g4_hd8_v8k2_hd7", 8, 2, 7, 8, 4, 3);
  run_case("g1_hd16", 8, 8, 9, 16, 6, 0);
  run_case("g3_hd32_hd5", 6, 2, 5, 32, 5, 5);
  run_case("g4_hd64_hd9", 4, 1, 9, 64, 3, 0);
  run_case("group_hd128_v4k1_hd33", 4, 1, 33, 128, 4, 2);
  run_case("gen_hd12", 6, 3, 7, 12, 5, 1);
  run_case("tiny_ntok1", 2, 1, 2, 4, 1, 0);
  run_error_cases();
  run_bench();

  if (g_fail == 0) {
    std::printf("pt10_test_gdn_batch: PASS (%d cases, 0 failures)\n", g_cases);
    return 0;
  }
  std::printf("pt10_test_gdn_batch: FAIL (%d failures / %d cases)\n", g_fail, g_cases);
  return 1;
}
