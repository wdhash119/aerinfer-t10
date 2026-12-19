// SPDX-License-Identifier: Apache-2.0
// tests/kernels/test_gpu_ops.cu — GPU 非 GEMV 算子 vs CPU 参考对拍（M2-2，owner: w-kernel2）。
//
// 数值门口径（看板 T-2）：
//   - 每个 op 都与 CPU 参考对拍并报误差分布（mean/p50/p95/max）；默认不开
//     fast math（-ffp-contract=off 由 CMake 传入）。CPU 参考有两类，不是全部同源：
//     ① 直接调 src/model 导出的 CPU 函数（声明在 model.hpp，实现在 ops.cpp /
//        hyper_connection.cpp）：sigmoid / silu / softplus / rmsnorm / l2norm_scaled /
//        rope_partial_neox / compute_moe_route / select_indexer_blocks /
//        hyper_connection_read_cpu / hyper_connection_write_cpu。
//     ② 本文件内的同源转录（照抄 model.cpp / ops.cpp 的语义，用于 src/model 没有导出
//        对应单算子的部分）：conv1d_silu / gdn_gate / gdn_state_step / gdn_out_norm /
//        full_attn 本体 / embedding_lookup / lm_head，以及单层 mixer
//        （GDN / FullAttn / MoE FFN，见 fused 命名空间）。这些转录里仍会调用 ① 的
//        逐元素基元，只有归约与状态更新的结构是转录来的。
//   - 逐元素/归约类 op 用 tiny 几何（hidden 32 / heads 2 / head_dim 8 / GDN v4/k2/hd4）；
//     test_real_geometry_ops() 额外用真实几何（hidden 2048、head_dim 256、n_heads 16、
//     n_kv_heads 2、HC 4/2048/256、GDN conv_kernel=4）跑随机张量对拍，验证 kernel 在
//     大几何下的索引与归约正确性（不需要真实权重）。
//   - 单层前向对拍的 CPU 参考是**本文件内照抄 model.cpp 语义的同源转录**
//     （fused::cpu_gdn_mixer / fused::cpu_full_attn_mixer），不是 CpuReferenceModel：
//     CpuReferenceModel 只暴露整模型 forward，gdn_step/full_attn_step 在匿名 namespace
//     内不可见。语义正确性由 M2-1 的 test_real_weights 独立验证。
//   - 真实 bundle 单层 gate（PT10_REAL_WEIGHTS=1）走 GgufWeightTable 流式解码，
//     对真实 layer 0（GDN）与 layer 3（FullAttn+QSA）跑 GPU 算子路径 vs 同源转录参考；
//     bundle 缺失或环境变量未设置时退出码 77（SKIP，与 CMake SKIP_RETURN_CODE 77 对齐）。
//   - 逐位一致断言只用于「纯索引/选择」类输出（MoE 路由 expert id、QSA 选中块号），
//     浮点输出一律用相对/绝对误差 + 误差分布。
//
// 运行：
//   pt10_test_gpu_ops                # 合成权重（必跑）
//   PT10_REAL_WEIGHTS=1 pt10_test_gpu_ops   # 追加真实 bundle 单层前向 gate
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "block_decode.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "geom.hpp"
#include "real_weights.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"

using namespace pt10;
using namespace pt10::model;
using namespace pt10::kernels;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                             \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                               \
      std::printf(__VA_ARGS__);                                                      \
      std::printf("\n");                                                             \
      ++g_fail;                                                                      \
    }                                                                                \
  } while (0)

#define cuda_check(call, what)                                                       \
  do {                                                                               \
    cudaError_t e__ = (call);                                                        \
    if (e__ != cudaSuccess) {                                                        \
      std::printf("CUDA error %s: %s\n", (what), cudaGetErrorString(e__));           \
      std::exit(2);                                                                  \
    }                                                                                \
  } while (0)

template <typename T>
T* dalloc_and_copy(const std::vector<T>& host) {
  T* d = nullptr;
  cuda_check(cudaMalloc(&d, host.size() * sizeof(T)), "cudaMalloc");
  cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
             "cudaMemcpy H2D");
  return d;
}

// ---------------------------------------------------------------------------
// 误差分布工具（与 test_kernels.cu 的 ErrorStats 同构，独立实现避免跨文件依赖）
// ---------------------------------------------------------------------------

struct ErrorStats {
  double mean = 0, p50 = 0, p95 = 0, max = 0;
  std::size_t n = 0;
};

ErrorStats stats_of(std::vector<double> v) {
  ErrorStats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.n = v.size();
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / (double)v.size();
  s.p50 = v[v.size() / 2];
  s.p95 = v[(std::size_t)((double)(v.size() - 1) * 0.95)];
  s.max = v.back();
  return s;
}

void print_stats(const char* label, const ErrorStats& s) {
  std::printf("  %-28s n=%zu mean=%.3e p50=%.3e p95=%.3e max=%.3e\n", label, s.n, s.mean, s.p50,
              s.p95, s.max);
}

// 相对误差分布：rel[i] = |gpu[i]-cpu[i]| / max(|cpu[i]|, 1e-12)
ErrorStats rel_stats(const std::vector<float>& gpu, const std::vector<float>& cpu) {
  std::vector<double> rel;
  rel.reserve(gpu.size());
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    const double g = gpu[i], c = cpu[i];
    rel.push_back(std::fabs(g - c) / std::max(std::fabs(c), 1e-12));
  }
  return stats_of(rel);
}

// 绝对误差分布：abs[i] = |gpu[i]-cpu[i]|。用于近零元素的判据（相对误差在 c≈0 时
// 会被 1e-12 分母放大成假象，必须配合绝对误差使用）。
ErrorStats abs_stats(const std::vector<float>& gpu, const std::vector<float>& cpu) {
  std::vector<double> a;
  a.reserve(gpu.size());
  for (std::size_t i = 0; i < gpu.size(); ++i) a.push_back(std::fabs((double)gpu[i] - cpu[i]));
  return stats_of(a);
}

// 相对 + 绝对双判据：要求相对误差 ≤ rel_tol **且** 绝对误差 ≤ abs_tol。
// 纯相对判据在参考值近零时不可用（分母 1e-12 会把 1e-7 的绝对误差放大成 1e5 的相对值）。
void check_close_dual(const char* name, const std::vector<float>& gpu, const std::vector<float>& cpu,
                      double rel_tol, double abs_tol) {
  const ErrorStats st = rel_stats(gpu, cpu);
  const ErrorStats sa = abs_stats(gpu, cpu);
  std::printf("  %-28s rel n=%zu mean=%.3e p95=%.3e max=%.3e | abs max=%.3e\n", name, st.n,
              st.mean, st.p95, st.max, sa.max);
  CHECK(st.max <= rel_tol, "%s: max rel err %.3e > %.3e", name, st.max, rel_tol);
  CHECK(sa.max <= abs_tol, "%s: max abs err %.3e > %.3e", name, sa.max, abs_tol);
}

// 纯相对误差上限断言。只适用于参考值量级 O(1) 的逐元素路径；参考值可能近零的
// 场景（注意力输出、HC 加权和、GDN 输出等）必须用 check_close_dual。
void check_close(const char* name, const std::vector<float>& gpu, const std::vector<float>& cpu,
                 double tol) {
  const ErrorStats st = rel_stats(gpu, cpu);
  print_stats(name, st);
  CHECK(st.max <= tol, "%s: max rel err %.3e > %.3e", name, st.max, tol);
}

// ---------------------------------------------------------------------------
// 确定性合成输入（不依赖权重，逐 op 对拍用）
// ---------------------------------------------------------------------------

std::vector<float> uniform_f32(std::int64_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v((std::size_t)n);
  for (float& x : v) x = dist(rng);
  return v;
}

std::vector<float> positive_f32(std::int64_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.05f, 2.0f);
  std::vector<float> v((std::size_t)n);
  for (float& x : v) x = dist(rng);
  return v;
}

// ---------------------------------------------------------------------------
// 1) 基础逐元素 / 归约算子
// ---------------------------------------------------------------------------

void test_elementwise() {
  std::printf("[test] gpu_sigmoid / gpu_silu / gpu_softplus\n");
  const std::vector<float> x = uniform_f32(1024, 11);
  float* dx = dalloc_and_copy(x);
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, x.size() * sizeof(float)), "alloc y");

  gpu_sigmoid(dx, dy, (std::int64_t)x.size());
  cuda_check(cudaDeviceSynchronize(), "sync sigmoid");
  std::vector<float> gy(x.size()), cy(x.size());
  cuda_check(cudaMemcpy(gy.data(), dy, x.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
  for (std::size_t i = 0; i < x.size(); ++i) cy[i] = sigmoid_cpu(x[i]);
  check_close("sigmoid", gy, cy, 1e-6);

  gpu_silu(dx, dy, (std::int64_t)x.size());
  cuda_check(cudaDeviceSynchronize(), "sync silu");
  std::vector<float> gsy(x.size());
  cuda_check(cudaMemcpy(gsy.data(), dy, x.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
  std::vector<float> csy(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) csy[i] = silu_cpu(x[i]);
  check_close("silu", gsy, csy, 1e-6);

  gpu_softplus(dx, dy, (std::int64_t)x.size());
  cuda_check(cudaDeviceSynchronize(), "sync softplus");
  std::vector<float> gsp(x.size());
  cuda_check(cudaMemcpy(gsp.data(), dy, x.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
  std::vector<float> csp(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) csp[i] = softplus_cpu(x[i]);
  check_close("softplus", gsp, csp, 1e-6);

  cudaFree(dx);
  cudaFree(dy);
}

void test_rmsnorm_l2norm() {
  std::printf("[test] gpu_rmsnorm / gpu_l2norm_scaled\n");
  const std::int64_t rows = 8, cols = 64;
  const std::vector<float> x = uniform_f32(rows * cols, 21);
  const std::vector<float> w = positive_f32(cols, 22);
  float* dx = dalloc_and_copy(x);
  float* dw = dalloc_and_copy(w);
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, (std::size_t)rows * cols * sizeof(float)), "alloc y");

  gpu_rmsnorm(dx, dw, rows, cols, 1e-6f, dy);
  cuda_check(cudaDeviceSynchronize(), "sync rmsnorm");
  std::vector<float> gy((std::size_t)rows * cols);
  cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)rows * cols * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H");
  std::vector<float> cy((std::size_t)rows * cols);
  for (std::int64_t r = 0; r < rows; ++r) {
    rmsnorm_cpu(x.data() + r * cols, w.data(), (std::uint32_t)cols, 1e-6f,
                cy.data() + r * cols);
  }
  check_close("rmsnorm", gy, cy, 1e-6);

  // L2 norm（就地）：q 用 scale=1/sqrt(hd)，k 用 scale=1.0
  {
    std::vector<float> v = uniform_f32(rows * cols, 23);
    float* dv = dalloc_and_copy(v);
    const float scale = 1.0f / std::sqrt(64.0f);
    gpu_l2norm_scaled(dv, rows, cols, 1e-6f, scale);
    cuda_check(cudaDeviceSynchronize(), "sync l2norm");
    std::vector<float> gv((std::size_t)rows * cols);
    cuda_check(cudaMemcpy(gv.data(), dv, (std::size_t)rows * cols * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H");
    std::vector<float> cv = v;
    for (std::int64_t r = 0; r < rows; ++r) {
      l2norm_scaled_cpu(cv.data() + r * cols, (std::uint32_t)cols, 1e-6f, scale);
    }
    check_close("l2norm q-scale", gv, cv, 1e-6);
    cudaFree(dv);
  }
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dy);
}

void test_rope() {
  std::printf("[test] gpu_rope_partial_neox\n");
  // tiny：head_dim=8, rotary_dim=4（与 synthetic Profile 一致）
  const std::int64_t q_rows = 2, k_rows = 1, head_dim = 8, rotary_dim = 4;
  std::vector<float> q = uniform_f32(q_rows * head_dim, 31);
  std::vector<float> k = uniform_f32(k_rows * head_dim, 32);
  float* dq = dalloc_and_copy(q);
  float* dk = dalloc_and_copy(k);
  gpu_rope_partial_neox(dq, dk, q_rows, k_rows, head_dim, rotary_dim, 1.0e4f, 5, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync rope");
  std::vector<float> gq((std::size_t)q_rows * head_dim), gk((std::size_t)k_rows * head_dim);
  cuda_check(cudaMemcpy(gq.data(), dq, (std::size_t)q_rows * head_dim * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H q");
  cuda_check(cudaMemcpy(gk.data(), dk, (std::size_t)k_rows * head_dim * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H k");
  std::vector<float> cq = q, ck2 = k;
  for (std::int64_t r = 0; r < q_rows; ++r) {
    rope_partial_neox_cpu(cq.data() + r * head_dim, (std::uint32_t)head_dim,
                          (std::uint32_t)rotary_dim, 1.0e4f, 5);
  }
  for (std::int64_t r = 0; r < k_rows; ++r) {
    rope_partial_neox_cpu(ck2.data() + r * head_dim, (std::uint32_t)head_dim,
                          (std::uint32_t)rotary_dim, 1.0e4f, 5);
  }
  check_close("rope q", gq, cq, 1e-6);
  check_close("rope k", gk, ck2, 1e-6);
  cudaFree(dq);
  cudaFree(dk);
}

// ---------------------------------------------------------------------------
// 2) conv1d + GDN
// ---------------------------------------------------------------------------

void test_conv1d_silu() {
  std::printf("[test] gpu_causal_conv1d_silu\n");
  const std::int64_t ch = 4, conv_ch = 12, hist = 3;  // hist+1 = 4 步（K=4）
  std::vector<float> x = uniform_f32(ch * (hist + 1) * conv_ch, 41);
  std::vector<float> w = uniform_f32(ch * 4, 42);
  float* dx = dalloc_and_copy(x);
  float* dw = dalloc_and_copy(w);
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, (std::size_t)ch * conv_ch * sizeof(float)), "alloc y");
  gpu_causal_conv1d_silu(dx, dw, nullptr, ch, conv_ch, hist, dy);
  cuda_check(cudaDeviceSynchronize(), "sync conv");
  std::vector<float> gy((std::size_t)ch * conv_ch);
  cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)ch * conv_ch * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H");
  // CPU 参考：逐通道逐 tap（与 model.cpp:171-183 同构）
  std::vector<float> cy((std::size_t)ch * conv_ch);
  for (std::int64_t c = 0; c < ch; ++c) {
    for (std::int64_t cc = 0; cc < conv_ch; ++cc) {
      float acc = 0.0f;
      for (std::int64_t j = 0; j < 4; ++j) {
        const float xval = (j < 3) ? x[(c * (hist + 1) + (hist - 3 + j)) * conv_ch + cc]
                                   : x[(c * (hist + 1) + hist) * conv_ch + cc];
        acc += w[c * 4 + j] * xval;
      }
      cy[(std::size_t)(c * conv_ch + cc)] = silu_cpu(acc);
    }
  }
  check_close("conv1d_silu", gy, cy, 1e-5);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dy);
}

void test_gdn_gate() {
  std::printf("[test] gpu_gdn_gate\n");
  const std::int64_t v_heads = 4;
  std::vector<float> ba = uniform_f32(2 * v_heads, 51);
  std::vector<float> a_log = uniform_f32(v_heads, 52);
  std::vector<float> dt_bias = uniform_f32(v_heads, 53);
  float* dba = dalloc_and_copy(ba);
  float* da_log = dalloc_and_copy(a_log);
  float* ddt = dalloc_and_copy(dt_bias);
  float* dalpha = nullptr;
  float* dbeta = nullptr;
  cuda_check(cudaMalloc(&dalpha, v_heads * sizeof(float)), "alloc alpha");
  cuda_check(cudaMalloc(&dbeta, v_heads * sizeof(float)), "alloc beta");
  gpu_gdn_gate(dba, da_log, ddt, v_heads, dalpha, dbeta);
  cuda_check(cudaDeviceSynchronize(), "sync gdn_gate");
  std::vector<float> galpha((std::size_t)v_heads), gbeta((std::size_t)v_heads);
  cuda_check(cudaMemcpy(galpha.data(), dalpha, v_heads * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H alpha");
  cuda_check(cudaMemcpy(gbeta.data(), dbeta, v_heads * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H beta");
  // CPU 参考（model.cpp:207-213）
  std::vector<float> calpha((std::size_t)v_heads), cbeta((std::size_t)v_heads);
  for (std::int64_t hv = 0; hv < v_heads; ++hv) {
    cbeta[hv] = sigmoid_cpu(ba[hv]);
    const float alpha_logit = ba[v_heads + hv] + dt_bias[hv];
    const float log_g = -std::exp(a_log[hv]) * softplus_cpu(alpha_logit);
    calpha[hv] = std::exp(log_g);
  }
  check_close("gdn_gate alpha", galpha, calpha, 1e-6);
  check_close("gdn_gate beta", gbeta, cbeta, 1e-6);
  cudaFree(dba);
  cudaFree(da_log);
  cudaFree(ddt);
  cudaFree(dalpha);
  cudaFree(dbeta);
}

void test_gdn_state_and_out_norm() {
  std::printf("[test] gpu_gdn_state_step / gpu_gdn_out_norm\n");
  // tiny 几何：v_heads=4, hd_v=4, hd_k=4（synthetic Profile）
  const std::int64_t v_heads = 4, hd_v = 4, hd_k = 4;
  std::vector<float> q = uniform_f32(v_heads * hd_k, 61);
  std::vector<float> k = uniform_f32(v_heads * hd_k, 62);
  std::vector<float> v = uniform_f32(v_heads * hd_v, 63);
  std::vector<float> alpha = positive_f32(v_heads, 64);
  std::vector<float> beta = positive_f32(v_heads, 65);
  std::vector<float> ssm0 = uniform_f32(v_heads * hd_v * hd_k, 66);
  std::vector<float> z = uniform_f32(v_heads * hd_v, 67);
  std::vector<float> ssm_norm = positive_f32(hd_v, 68);

  float* dq = dalloc_and_copy(q);
  float* dk = dalloc_and_copy(k);
  float* dv = dalloc_and_copy(v);
  float* dalpha = dalloc_and_copy(alpha);
  float* dbeta = dalloc_and_copy(beta);
  float* dssm = dalloc_and_copy(ssm0);
  float* dout = nullptr;
  cuda_check(cudaMalloc(&dout, (std::size_t)v_heads * hd_v * sizeof(float)), "alloc out");
  gpu_gdn_state_step(dq, dk, dv, dalpha, dbeta, dssm, v_heads, hd_v, hd_k, dout);
  cuda_check(cudaDeviceSynchronize(), "sync gdn_state");
  std::vector<float> gout((std::size_t)v_heads * hd_v);
  cuda_check(cudaMemcpy(gout.data(), dout, (std::size_t)v_heads * hd_v * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H out");
  // CPU 参考（model.cpp:247-268）：逐 head 逐 dv 顺序
  std::vector<float> ssm1 = ssm0;
  std::vector<float> cout((std::size_t)v_heads * hd_v);
  for (std::int64_t hv = 0; hv < v_heads; ++hv) {
    float* S = ssm1.data() + hv * hd_v * hd_k;
    for (std::int64_t dv = 0; dv < hd_v; ++dv) {
      float* row = S + dv * hd_k;
      float pred = 0.0f;
      for (std::int64_t dk = 0; dk < hd_k; ++dk) pred += row[dk] * k[hv * hd_k + dk];
      const float delta = beta[hv] * (v[hv * hd_v + dv] - alpha[hv] * pred);
      float o = 0.0f;
      for (std::int64_t dk = 0; dk < hd_k; ++dk) {
        row[dk] = alpha[hv] * row[dk] + delta * k[hv * hd_k + dk];
        o += row[dk] * q[hv * hd_k + dk];
      }
      cout[(std::size_t)(hv * hd_v + dv)] = o;
    }
  }
  check_close("gdn_state out", gout, cout, 1e-6);
  // 状态本身也应逐位一致（同一更新公式，顺序一致）
  {
    std::vector<float> gssm((std::size_t)v_heads * hd_v * hd_k);
    cuda_check(cudaMemcpy(gssm.data(), dssm, (std::size_t)v_heads * hd_v * hd_k * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H ssm");
    const ErrorStats st = rel_stats(gssm, ssm1);
    print_stats("gdn_state ssm", st);
    CHECK(st.max <= 1e-5, "gdn_state ssm max rel err %.3e > 1e-5", st.max);
  }

  // gated RMSNorm
  float* dz = dalloc_and_copy(z);
  float* dnorm = dalloc_and_copy(ssm_norm);
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, (std::size_t)v_heads * hd_v * sizeof(float)), "alloc y");
  gpu_gdn_out_norm(dout, dz, dnorm, v_heads, hd_v, 1e-5f, dy);
  cuda_check(cudaDeviceSynchronize(), "sync gdn_out_norm");
  std::vector<float> gy((std::size_t)v_heads * hd_v);
  cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)v_heads * hd_v * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H y");
  std::vector<float> cy((std::size_t)v_heads * hd_v);
  for (std::int64_t hv = 0; hv < v_heads; ++hv) {
    std::vector<float> head_norm((std::size_t)hd_v);
    rmsnorm_cpu(gout.data() + hv * hd_v, ssm_norm.data(), (std::uint32_t)hd_v, 1e-5f,
                head_norm.data());
    for (std::int64_t dv = 0; dv < hd_v; ++dv) {
      cy[(std::size_t)(hv * hd_v + dv)] = head_norm[dv] * sigmoid_cpu(z[hv * hd_v + dv]);
    }
  }
  check_close("gdn_out_norm", gy, cy, 1e-6);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dalpha);
  cudaFree(dbeta);
  cudaFree(dssm);
  cudaFree(dout);
  cudaFree(dz);
  cudaFree(dnorm);
  cudaFree(dy);
}

// ---------------------------------------------------------------------------
// 3) FullAttention 本体
// ---------------------------------------------------------------------------

void test_full_attn() {
  std::printf("[test] gpu_full_attn\n");
  // tiny：n_heads=2, n_kv_heads=1, head_dim=8, n_pos=3
  const std::int64_t n_heads = 2, n_kv_heads = 1, head_dim = 8, n_pos = 3;
  std::vector<float> q = uniform_f32(n_heads * head_dim, 71);
  std::vector<float> keys = uniform_f32(n_pos * n_kv_heads * head_dim, 72);
  std::vector<float> values = uniform_f32(n_pos * n_kv_heads * head_dim, 73);
  std::vector<float> gate = uniform_f32(n_heads * head_dim, 74);
  float* dq = dalloc_and_copy(q);
  float* dkeys = dalloc_and_copy(keys);
  float* dvalues = dalloc_and_copy(values);
  float* dgate = dalloc_and_copy(gate);
  float* dout = nullptr;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dout, (std::size_t)n_heads * head_dim * sizeof(float)), "alloc out");
  cuda_check(cudaMalloc(&dy, (std::size_t)n_heads * head_dim * sizeof(float)), "alloc y");
  gpu_full_attn(dq, dkeys, dvalues, n_pos, n_heads, n_kv_heads, head_dim, dout, dgate, dy);
  cuda_check(cudaDeviceSynchronize(), "sync full_attn");
  std::vector<float> gout((std::size_t)n_heads * head_dim), gy((std::size_t)n_heads * head_dim);
  cuda_check(cudaMemcpy(gout.data(), dout, (std::size_t)n_heads * head_dim * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H out");
  cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)n_heads * head_dim * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H y");
  // CPU 参考（model.cpp:388-422 的注意力本体，无 gate）
  const float inv_sqrt_hd = 1.0f / std::sqrt((float)head_dim);
  std::vector<float> cout((std::size_t)n_heads * head_dim);
  for (std::int64_t h = 0; h < n_heads; ++h) {
    const std::int64_t kh = h / (n_heads / n_kv_heads);
    std::vector<float> scores((std::size_t)n_pos);
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::int64_t pos = 0; pos < n_pos; ++pos) {
      const float* kk = keys.data() + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (std::int64_t d = 0; d < head_dim; ++d) s += q[h * head_dim + d] * kk[d];
      s *= inv_sqrt_hd;
      scores[pos] = s;
      max_score = std::max(max_score, s);
    }
    float denom = 0.0f;
    for (std::int64_t pos = 0; pos < n_pos; ++pos) {
      scores[pos] = std::exp(scores[pos] - max_score);
      denom += scores[pos];
    }
    for (std::int64_t d = 0; d < head_dim; ++d) {
      float acc = 0.0f;
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        const float prob = scores[pos] / denom;
        acc += prob * values[(pos * n_kv_heads + kh) * head_dim + d];
      }
      cout[(std::size_t)(h * head_dim + d)] = acc;
    }
  }
  check_close("full_attn out", gout, cout, 1e-6);
  // y = out * sigmoid(gate)
  std::vector<float> cyy((std::size_t)n_heads * head_dim);
  for (std::size_t i = 0; i < cyy.size(); ++i) cyy[i] = cout[i] * sigmoid_cpu(gate[i]);
  check_close("full_attn gated", gy, cyy, 1e-6);

  // 稀疏遮罩路径：pos_mask 只让部分位置参与 softmax，与 CPU 参考的 token_allowed 同构。
  // 遮罩 {1,0,1}（跳过 pos=1）；center 块恒选保证不全遮。
  {
    const std::vector<std::uint8_t> mask = {1, 0, 1};
    std::uint8_t* dmask = dalloc_and_copy(mask);
    std::vector<float> mout((std::size_t)n_heads * head_dim);
    gpu_full_attn(dq, dkeys, dvalues, n_pos, n_heads, n_kv_heads, head_dim, dout, dgate, dy,
                  dmask);
    cuda_check(cudaDeviceSynchronize(), "sync full_attn masked");
    cuda_check(cudaMemcpy(mout.data(), dout, (std::size_t)n_heads * head_dim * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H masked out");
    std::vector<float> mcout((std::size_t)n_heads * head_dim, 0.0f);
    for (std::int64_t h = 0; h < n_heads; ++h) {
      const std::int64_t kh = h / (n_heads / n_kv_heads);
      std::vector<float> scores((std::size_t)n_pos, 0.0f);
      float max_score = -std::numeric_limits<float>::infinity();
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        if (!mask[(std::size_t)pos]) continue;
        const float* kk = keys.data() + (pos * n_kv_heads + kh) * head_dim;
        float s = 0.0f;
        for (std::int64_t d = 0; d < head_dim; ++d) s += q[h * head_dim + d] * kk[d];
        s *= inv_sqrt_hd;
        scores[pos] = s;
        max_score = std::max(max_score, s);
      }
      float denom = 0.0f;
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        if (!mask[(std::size_t)pos]) continue;
        scores[pos] = std::exp(scores[pos] - max_score);
        denom += scores[pos];
      }
      for (std::int64_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (std::int64_t pos = 0; pos < n_pos; ++pos) {
          if (!mask[(std::size_t)pos]) continue;
          acc += (scores[pos] / denom) * values[(pos * n_kv_heads + kh) * head_dim + d];
        }
        mcout[(std::size_t)(h * head_dim + d)] = acc;
      }
    }
    check_close("full_attn masked out", mout, mcout, 1e-6);
    cudaFree(dmask);
  }

  cudaFree(dq);
  cudaFree(dkeys);
  cudaFree(dvalues);
  cudaFree(dgate);
  cudaFree(dout);
  cudaFree(dy);
}

// ---------------------------------------------------------------------------
// 3b) FullAttention 变体（M7-1 / T-28：单遍在线 softmax fast 路径的几何 + 遮罩覆盖）
//   覆盖：fast 路径 VEC=1/2 × FULL true/false（hd=64/100/128/132/256）、GQA group>1、
//   n_pos 非 warp 倍数（9/17/19/33/40/64）、QSA 式稀疏 pos_mask、全遮罩回退（与稠密
//   逐位相同）、通用回退路径（hd=6 非 4 倍数、q 指针未 16B 对齐、n_pos<=8 tiny）。
//   容差：注意力输出存在相消近零元素，按本文件头注释不能用纯相对判据；这里用尺度感知
//   双判据 check_close_scaled：|gpu-cpu| <= 1e-6 + 1e-4*|cpu|（近零用绝对误差兜底、
//   O(1) 用相对误差约束）。
// ---------------------------------------------------------------------------

// 尺度感知双判据（M7-1 新增，用于 3b 变体测试）：要求
//   |gpu - cpu| <= abs_tol + rel_tol * |cpu|
// 对所有元素成立：近零元素由绝对误差兜底（纯相对误差在相消近零处不可用，见文件头
// 注释），O(1) 元素由相对误差约束。输出 max|d| 与最坏 ratio（≤1 通过）。
void check_close_scaled(const char* name, const std::vector<float>& gpu,
                        const std::vector<float>& cpu, double rel_tol, double abs_tol) {
  double max_abs = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    const double d = std::fabs((double)gpu[i] - (double)cpu[i]);
    max_abs = std::max(max_abs, d);
    worst = std::max(worst, d / (abs_tol + rel_tol * std::fabs((double)cpu[i])));
  }
  std::printf("  %-46s n=%zu max_abs=%.3e worst_ratio=%.3f\n", name, gpu.size(), max_abs,
              worst);
  CHECK(worst <= 1.0, "%s: |gpu-cpu| > abs(%.0e)+rel(%.0e)*|cpu| (worst ratio %.3f, max_abs %.3e)",
        name, abs_tol, rel_tol, worst, max_abs);
}

// CPU 参考（与 test_full_attn / test_real_geometry_ops 同构：float 顺序累加）。
void full_attn_cpu_ref(const std::vector<float>& q, const std::vector<float>& keys,
                       const std::vector<float>& values, std::int64_t n_pos,
                       std::int64_t n_heads, std::int64_t n_kv_heads, std::int64_t head_dim,
                       const std::vector<std::uint8_t>* mask, const std::vector<float>& gate,
                       std::vector<float>* out, std::vector<float>* y) {
  const float inv_sqrt_hd = 1.0f / std::sqrt((float)head_dim);
  const std::int64_t group = n_heads / n_kv_heads;
  out->assign((std::size_t)(n_heads * head_dim), 0.0f);
  y->assign((std::size_t)(n_heads * head_dim), 0.0f);
  std::vector<float> scores((std::size_t)n_pos, 0.0f);
  const bool use_mask = (mask != nullptr);
  for (std::int64_t h = 0; h < n_heads; ++h) {
    const std::int64_t kh = h / group;
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::int64_t pos = 0; pos < n_pos; ++pos) {
      if (use_mask && !(*mask)[(std::size_t)pos]) continue;
      const float* kk = keys.data() + (pos * n_kv_heads + kh) * head_dim;
      float s = 0.0f;
      for (std::int64_t d = 0; d < head_dim; ++d) s += q[(std::size_t)(h * head_dim + d)] * kk[d];
      s *= inv_sqrt_hd;
      scores[(std::size_t)pos] = s;
      if (s > max_score) max_score = s;
    }
    float denom = 0.0f;
    for (std::int64_t pos = 0; pos < n_pos; ++pos) {
      if (use_mask && !(*mask)[(std::size_t)pos]) continue;
      scores[(std::size_t)pos] = std::exp(scores[(std::size_t)pos] - max_score);
      denom += scores[(std::size_t)pos];
    }
    for (std::int64_t d = 0; d < head_dim; ++d) {
      float acc = 0.0f;
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        if (use_mask && !(*mask)[(std::size_t)pos]) continue;
        acc += (scores[(std::size_t)pos] / denom) *
               values[(std::size_t)((pos * n_kv_heads + kh) * head_dim + d)];
      }
      const std::size_t idx = (std::size_t)(h * head_dim + d);
      (*out)[idx] = acc;
      (*y)[idx] = acc * sigmoid_cpu(gate[idx]);
    }
  }
}

struct FullAttnGpuResult {
  std::vector<float> out;
  std::vector<float> y;
};

FullAttnGpuResult run_full_attn_gpu(const std::vector<float>& q, const std::vector<float>& keys,
                                    const std::vector<float>& values, std::int64_t n_pos,
                                    std::int64_t n_heads, std::int64_t n_kv_heads,
                                    std::int64_t head_dim, const std::vector<std::uint8_t>* mask,
                                    const std::vector<float>& gate, bool misalign_q) {
  const std::int64_t qn = n_heads * head_dim;
  float* dq_alloc = nullptr;
  float* dq = nullptr;
  if (misalign_q) {
    cuda_check(cudaMalloc(&dq_alloc, (std::size_t)(qn + 1) * sizeof(float)), "alloc q+1");
    cuda_check(cudaMemcpy(dq_alloc + 1, q.data(), (std::size_t)qn * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D q(offset)");
    dq = dq_alloc + 1;  // 4B 偏移：不满足 16B 对齐 → 走通用回退核
  } else {
    dq = dalloc_and_copy(q);
  }
  float* dkeys = dalloc_and_copy(keys);
  float* dvalues = dalloc_and_copy(values);
  float* dgate = dalloc_and_copy(gate);
  float* dout = nullptr;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dout, (std::size_t)qn * sizeof(float)), "alloc attn out");
  cuda_check(cudaMalloc(&dy, (std::size_t)qn * sizeof(float)), "alloc attn y");
  std::uint8_t* dmask = nullptr;
  if (mask != nullptr) dmask = dalloc_and_copy(*mask);
  gpu_full_attn(dq, dkeys, dvalues, n_pos, n_heads, n_kv_heads, head_dim, dout, dgate, dy, dmask);
  cuda_check(cudaDeviceSynchronize(), "sync full_attn variant");
  FullAttnGpuResult r;
  r.out.resize((std::size_t)qn);
  r.y.resize((std::size_t)qn);
  cuda_check(cudaMemcpy(r.out.data(), dout, r.out.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H out");
  cuda_check(cudaMemcpy(r.y.data(), dy, r.y.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H y");
  cudaFree(dq_alloc != nullptr ? (void*)dq_alloc : (void*)dq);
  cudaFree(dkeys);
  cudaFree(dvalues);
  cudaFree(dgate);
  cudaFree(dout);
  cudaFree(dy);
  if (dmask != nullptr) cudaFree(dmask);
  return r;
}

void test_full_attn_variants() {
  std::printf("[test] gpu_full_attn variants (online-softmax fast path / fallbacks)\n");
  struct Case {
    const char* name;
    std::int64_t n_pos, n_heads, n_kv_heads, head_dim;
    int mask_kind;  // 0 dense(null), 1 partial (i%3!=1), 2 all-zero
    bool misalign_q;
  };
  const Case cases[] = {
      {"full_attn_v 32/4/128 n_pos=9 dense", 9, 32, 4, 128, 0, false},
      {"full_attn_v 4/2/128 n_pos=17 dense", 17, 4, 2, 128, 0, false},
      {"full_attn_v 32/4/128 n_pos=64 partial-mask", 64, 32, 4, 128, 1, false},
      {"full_attn_v 2/1/64 n_pos=33 dense (VEC1 nonfull)", 33, 2, 1, 64, 0, false},
      {"full_attn_v 12/3/100 n_pos=9 dense (VEC1 nonfull)", 9, 12, 3, 100, 0, false},
      {"full_attn_v 8/2/128 n_pos=40 partial-mask", 40, 8, 2, 128, 1, false},
      {"full_attn_v 4/4/128 n_pos=20 all-masked fallback", 20, 4, 4, 128, 2, false},
      {"full_attn_v 4/2/256 n_pos=17 dense (VEC2 full)", 17, 4, 2, 256, 0, false},
      {"full_attn_v 4/2/256 n_pos=19 partial-mask", 19, 4, 2, 256, 1, false},
      {"full_attn_v 2/1/132 n_pos=17 dense (VEC2 nonfull)", 17, 2, 1, 132, 0, false},
      {"full_attn_v 4/2/6 n_pos=11 dense (generic hd%4)", 11, 4, 2, 6, 0, false},
      {"full_attn_v 4/2/6 n_pos=11 partial-mask (generic)", 11, 4, 2, 6, 1, false},
      {"full_attn_v 2/1/128 n_pos=17 misaligned-q (generic)", 17, 2, 1, 128, 0, true},
      {"full_attn_v 32/4/128 n_pos=3 tiny (generic n_pos<=8)", 3, 32, 4, 128, 0, false},
  };
  int ci = 0;
  for (const Case& c : cases) {
    const std::int64_t qn = c.n_heads * c.head_dim;
    const std::int64_t kvn = c.n_pos * c.n_kv_heads * c.head_dim;
    const std::uint32_t sd = 900u + (std::uint32_t)(ci++ * 17);
    const std::vector<float> q = uniform_f32(qn, sd + 0);
    const std::vector<float> keys = uniform_f32(kvn, sd + 1);
    const std::vector<float> values = uniform_f32(kvn, sd + 2);
    const std::vector<float> gate = uniform_f32(qn, sd + 3);
    std::vector<std::uint8_t> mask;
    const std::vector<std::uint8_t>* cpu_mask = nullptr;
    if (c.mask_kind == 1) {
      mask.assign((std::size_t)c.n_pos, 0);
      for (std::int64_t i = 0; i < c.n_pos; ++i) mask[(std::size_t)i] = ((i % 3) != 1) ? 1 : 0;
      cpu_mask = &mask;
    } else if (c.mask_kind == 2) {
      mask.assign((std::size_t)c.n_pos, 0);  // 全遮罩：期望回退稠密语义
      cpu_mask = nullptr;                    // 参考用稠密
    }
    const std::vector<std::uint8_t>* gpu_mask = mask.empty() ? nullptr : &mask;
    const FullAttnGpuResult g = run_full_attn_gpu(q, keys, values, c.n_pos, c.n_heads, c.n_kv_heads,
                                                  c.head_dim, gpu_mask, gate, c.misalign_q);
    // 有限性：NaN/Inf 必须为 0。
    std::int64_t nonfinite = 0;
    for (float v : g.out) nonfinite += std::isfinite(v) ? 0 : 1;
    for (float v : g.y) nonfinite += std::isfinite(v) ? 0 : 1;
    CHECK(nonfinite == 0, "%s: nonfinite outputs=%lld", c.name, (long long)nonfinite);
    std::vector<float> cout, cy;
    full_attn_cpu_ref(q, keys, values, c.n_pos, c.n_heads, c.n_kv_heads, c.head_dim, cpu_mask, gate,
                      &cout, &cy);
    check_close_scaled(c.name, g.out, cout, 1e-4, 1e-6);
    const std::string yn = std::string(c.name) + " y";
    check_close_scaled(yn.c_str(), g.y, cy, 1e-4, 1e-6);
  }

  // 全遮罩回退与稠密路径逐位相同（fast 路径 n_pos=20）。
  {
    const std::int64_t n_pos = 20, n_heads = 4, n_kv_heads = 4, head_dim = 128;
    const std::int64_t qn = n_heads * head_dim, kvn = n_pos * n_kv_heads * head_dim;
    const std::vector<float> q = uniform_f32(qn, 4242);
    const std::vector<float> keys = uniform_f32(kvn, 4243);
    const std::vector<float> values = uniform_f32(kvn, 4244);
    const std::vector<float> gate = uniform_f32(qn, 4245);
    const std::vector<std::uint8_t> all_zero((std::size_t)n_pos, 0);
    const FullAttnGpuResult dense =
        run_full_attn_gpu(q, keys, values, n_pos, n_heads, n_kv_heads, head_dim, nullptr, gate, false);
    const FullAttnGpuResult masked = run_full_attn_gpu(q, keys, values, n_pos, n_heads, n_kv_heads,
                                                       head_dim, &all_zero, gate, false);
    double dout = 0.0, dy = 0.0;
    for (std::size_t i = 0; i < dense.out.size(); ++i) {
      dout = std::max(dout, (double)std::fabs(dense.out[i] - masked.out[i]));
      dy = std::max(dy, (double)std::fabs(dense.y[i] - masked.y[i]));
    }
    std::printf("  all-masked vs dense (bitwise): out max|d|=%.3e y max|d|=%.3e\n", dout, dy);
    CHECK(dout == 0.0, "all-masked fallback out != dense (%.3e)", dout);
    CHECK(dy == 0.0, "all-masked fallback y != dense (%.3e)", dy);
  }
}

// ---------------------------------------------------------------------------
// 4) MoE 路由（索引逐位一致 + 权重误差分布）
// ---------------------------------------------------------------------------

void test_moe_route() {
  std::printf("[test] gpu_moe_route\n");
  // tiny：n_experts=10, top_k=8, n_group=2, topk_group=1（synthetic Profile）
  const std::int64_t n_experts = 10, top_k = 8;
  std::vector<float> logits = uniform_f32(n_experts, 81);

  auto run_case = [&](bool sigmoid_score, std::int64_t n_group, std::int64_t topk_group,
                      bool renorm, const char* tag) {
    // GPU
    std::vector<std::int32_t> g_expert((std::size_t)top_k, -1);
    std::vector<float> g_weight((std::size_t)top_k, 0.0f);
    float* dlogits = dalloc_and_copy(logits);
    std::int32_t* d_expert = nullptr;
    float* d_weight = nullptr;
    cuda_check(cudaMalloc(&d_expert, (std::size_t)top_k * sizeof(std::int32_t)), "alloc expert");
    cuda_check(cudaMalloc(&d_weight, (std::size_t)top_k * sizeof(float)), "alloc weight");
    // d_expert 预置 -1 哨兵（0xFF 的 int32 位模式就是 -1）。kernel 只写它选中的槽位，
    // 未写槽保持 -1；不预置的话 D2H 会用 cudaMalloc 的残留值覆盖 host 端初值，
    // 「写出了几条」就变成数残留垃圾。
    cuda_check(cudaMemset(d_expert, 0xFF, (std::size_t)top_k * sizeof(std::int32_t)),
               "memset expert sentinel");
    gpu_moe_route(dlogits, n_experts, top_k, sigmoid_score, n_group, topk_group, renorm, d_expert,
                  d_weight);
    cuda_check(cudaDeviceSynchronize(), "sync moe_route");
    cuda_check(cudaMemcpy(g_expert.data(), d_expert, (std::size_t)top_k * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost),
               "D2H expert");
    cuda_check(cudaMemcpy(g_weight.data(), d_weight, (std::size_t)top_k * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H weight");
    // CPU 参考（ops.cpp compute_moe_route 的语义，用 model.hpp 的声明）
    arch::MoeDesc moe;
    moe.n_experts = (std::uint32_t)n_experts;
    moe.experts_per_token = (std::uint32_t)top_k;
    moe.n_group = (std::uint32_t)n_group;
    moe.topk_group = (std::uint32_t)topk_group;
    moe.renormalize = renorm;
    moe.score_function = sigmoid_score ? "sigmoid" : "softmax";
    const std::vector<MoeRouteEntry> route =
        compute_moe_route(moe, std::vector<float>(logits.begin(), logits.end()));
    CHECK(route.size() <= (std::size_t)top_k, "%s: route size %zu > top_k %lld", tag,
          route.size(), (long long)top_k);
    // GPU kernel 的选槽数由 eligible 过滤后的计数决定，上限 top_k，不保证等于 top_k：
    // group 约束下 eligible 可能不足（实测「moe softmax+group」case 的 route.size()=5 <
    // top_k=8），此时 route.size() 之后的槽位保持上面预置的 -1 哨兵。
    // 因此断言「GPU 实际写出的条数恰好等于 route.size()」：expert id 0 是合法专家，
    // 哨兵必须是 -1，不能用「是否等于 0」判定未写入。
    CHECK(route.size() <= (std::size_t)top_k, "%s: compare window exceeds top_k", tag);
    const std::size_t gpu_written =
        (std::size_t)std::count_if(g_expert.begin(), g_expert.end(),
                                   [](std::int32_t v) { return v != -1; });
    CHECK(gpu_written == route.size(),
          "%s: GPU wrote %zu slots but CPU route has %zu", tag, gpu_written, route.size());
    bool expert_ok = true;
    for (std::size_t i = 0; i < route.size(); ++i) {
      if (route[i].expert != (std::uint32_t)g_expert[i]) expert_ok = false;
    }
    CHECK(expert_ok, "%s: expert id mismatch", tag);
    std::vector<double> rel;
    for (std::size_t i = 0; i < route.size(); ++i) {
      rel.push_back(std::fabs(g_weight[i] - route[i].weight) /
                    std::max(static_cast<double>(std::fabs(route[i].weight)), 1e-12));
    }
    const ErrorStats st = stats_of(rel);
    print_stats(tag, st);
    CHECK(st.max <= 1e-6, "%s: weight max rel err %.3e > 1e-6", tag, st.max);
    cudaFree(dlogits);
    cudaFree(d_expert);
    cudaFree(d_weight);
  };

  run_case(false, 2, 1, true, "moe softmax+group");
  run_case(true, 0, 0, true, "moe sigmoid nogroup");
  run_case(false, 0, 0, false, "moe softmax norenorm");
}

// ---------------------------------------------------------------------------
// 4b) M11-2（T-2）：MoE 路由并行 top-k（gpu_moe_route / gpu_moe_route_multi）与旧路径
//     （HEAD 0b18a35 tid==0 O(n²) 选择排序）逐位等价 + 全同分/±inf/NaN/group/边界/回退。
//
// moe_route_ref_kernel = HEAD 0b18a35 moe_route_kernel 的逐字副本（独立于库实现）：旧路径
// 的参照。新版并行路径（n_experts<=1024 && top_k<=32 && s[] 无 NaN）与回退路径（大几何或
// 含 NaN）都必须与它一致：expert id（含未写槽位的 -1 哨兵）逐元素相等；weight 按 IEEE 位
// 模式相等（NaN 输入下两份 NaN 只要求同为 NaN，不比较 payload）。
// ---------------------------------------------------------------------------

constexpr int kRouteRefThreads = 256;

__global__ void moe_route_ref_kernel(const float* __restrict__ score_in, long long n_experts,
                                     long long top_k, long long n_group, long long topk_group,
                                     int sigmoid_score, int renorm, int* __restrict__ sel_expert,
                                     float* __restrict__ sel_weight) {
  extern __shared__ unsigned char sh_raw[];
  float* s = (float*)sh_raw;                                   // n_experts
  unsigned char* p_order = sh_raw + ((n_experts * (long long)sizeof(float) + 3) & ~3LL);
  int* order = (int*)p_order;                                  // n_experts
  unsigned char* p_elig = p_order + ((n_experts * (long long)sizeof(int) + 3) & ~3LL);
  char* eligible = (char*)p_elig;                              // n_experts
  unsigned char* p_grp = p_elig + ((n_experts * (long long)sizeof(char) + 3) & ~3LL);
  float* group_score = (float*)p_grp;                          // n_group
  const long long tid = threadIdx.x;
  for (long long e = tid; e < n_experts; e += blockDim.x) {
    s[e] = sigmoid_score ? (1.0f / (1.0f + expf(-score_in[e]))) : score_in[e];
  }
  __syncthreads();
  if (sigmoid_score == 0) {
    __shared__ float red_max[kRouteRefThreads];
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
    __shared__ float red[kRouteRefThreads];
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

void route_ref_launch(const float* d_logits, long long n_experts, long long top_k,
                      bool sigmoid_score, long long n_group, long long topk_group, bool renorm,
                      int* d_sel, float* d_w) {
  const auto align4 = [](std::size_t x) { return (x + 3) & ~std::size_t(3); };
  const std::size_t sh_bytes =
      align4((std::size_t)n_experts * 4) + align4((std::size_t)n_experts * 4) +
      align4((std::size_t)n_experts) + align4((std::size_t)(n_group > 0 ? n_group : 1) * 4);
  moe_route_ref_kernel<<<1, kRouteRefThreads, sh_bytes, nullptr>>>(
      d_logits, n_experts, top_k, n_group, topk_group, sigmoid_score ? 1 : 0, renorm ? 1 : 0,
      d_sel, d_w);
  cuda_check(cudaGetLastError(), "moe_route_ref launch");
}

// weight 位模式比较：两份 NaN 视为相等（payload 平台无关），其余必须逐 bit 相同。
std::size_t route_weight_bitwise_mismatch(const std::vector<float>& a,
                                          const std::vector<float>& b) {
  std::size_t bad = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a[i], sizeof(ba));
    std::memcpy(&bb, &b[i], sizeof(bb));
    if (ba == bb) continue;
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    ++bad;
  }
  return bad;
}

// 一个 case：new multi vs ref multi（全槽位）；m==1 时另比 new single vs ref single。
void route_parity_check(const char* tag, const std::vector<float>& logits, std::int64_t m,
                        std::int64_t n_experts, std::int64_t top_k, bool sigmoid_score,
                        std::int64_t n_group, std::int64_t topk_group, bool renorm) {
  const std::size_t sl = (std::size_t)(m * top_k);
  float* dL = dalloc_and_copy(logits);
  std::int32_t* dE = nullptr;
  float* dW = nullptr;
  std::int32_t* dEr = nullptr;
  float* dWr = nullptr;
  cuda_check(cudaMalloc(&dE, sl * sizeof(std::int32_t)), "route parity alloc E");
  cuda_check(cudaMalloc(&dW, sl * sizeof(float)), "route parity alloc W");
  cuda_check(cudaMalloc(&dEr, sl * sizeof(std::int32_t)), "route parity alloc Er");
  cuda_check(cudaMalloc(&dWr, sl * sizeof(float)), "route parity alloc Wr");
  const std::vector<float> Wsent(sl, 123.25f);
  auto reset_sentinels = [&]() {
    cuda_check(cudaMemset(dE, 0xFF, sl * sizeof(std::int32_t)), "route parity memset E");
    cuda_check(cudaMemset(dEr, 0xFF, sl * sizeof(std::int32_t)), "route parity memset Er");
    cuda_check(cudaMemcpy(dW, Wsent.data(), sl * sizeof(float), cudaMemcpyHostToDevice),
               "route parity W sentinel");
    cuda_check(cudaMemcpy(dWr, Wsent.data(), sl * sizeof(float), cudaMemcpyHostToDevice),
               "route parity Wr sentinel");
  };
  std::vector<std::int32_t> gE(sl), rE(sl);
  std::vector<float> gW(sl), rW(sl);
  auto compare = [&](const char* what) {
    cuda_check(cudaMemcpy(gE.data(), dE, sl * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
               "route parity D2H gE");
    cuda_check(cudaMemcpy(gW.data(), dW, sl * sizeof(float), cudaMemcpyDeviceToHost),
               "route parity D2H gW");
    cuda_check(cudaMemcpy(rE.data(), dEr, sl * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
               "route parity D2H rE");
    cuda_check(cudaMemcpy(rW.data(), dWr, sl * sizeof(float), cudaMemcpyDeviceToHost),
               "route parity D2H rW");
    std::size_t e_bad = 0, first = sl;
    for (std::size_t i = 0; i < sl; ++i) {
      if (gE[i] != rE[i]) {
        ++e_bad;
        if (first == sl) first = i;
      }
    }
    const std::size_t w_bad = route_weight_bitwise_mismatch(gW, rW);
    CHECK(e_bad == 0, "%s/%s (m=%lld ne=%lld tk=%lld): expert mismatch slots=%zu first[%zu] gpu=%d ref=%d",
          tag, what, (long long)m, (long long)n_experts, (long long)top_k, e_bad, first,
          first < sl ? (int)gE[first] : -999, first < sl ? (int)rE[first] : -999);
    CHECK(w_bad == 0, "%s/%s (m=%lld ne=%lld tk=%lld): weight bitwise mismatch=%zu", tag, what,
          (long long)m, (long long)n_experts, (long long)top_k, w_bad);
  };

  // multi 路径 vs 逐 token 旧 kernel（包括未写槽位哨兵）。
  reset_sentinels();
  gpu_moe_route_multi(dL, m, n_experts, top_k, sigmoid_score, n_group, topk_group, renorm, dE, dW,
                      nullptr);
  for (std::int64_t t = 0; t < m; ++t) {
    route_ref_launch(dL + (std::size_t)(t * n_experts), n_experts, top_k, sigmoid_score, n_group,
                     topk_group, renorm, dEr + (std::size_t)(t * top_k),
                     dWr + (std::size_t)(t * top_k));
  }
  cuda_check(cudaDeviceSynchronize(), "route parity sync multi");
  compare("multi");

  // 单 token 路径（m == 1）。
  if (m == 1) {
    reset_sentinels();
    gpu_moe_route(dL, n_experts, top_k, sigmoid_score, n_group, topk_group, renorm, dE, dW,
                  nullptr);
    route_ref_launch(dL, n_experts, top_k, sigmoid_score, n_group, topk_group, renorm, dEr, dWr);
    cuda_check(cudaDeviceSynchronize(), "route parity sync single");
    compare("single");
  }
  cudaFree(dL);
  cudaFree(dE);
  cudaFree(dW);
  cudaFree(dEr);
  cudaFree(dWr);
}

void test_moe_route_parallel_parity() {
  std::printf("[test] gpu_moe_route/gpu_moe_route_multi parallel top-k vs legacy (bitwise)\n");
  const float pinf = INFINITY;
  const float nan_v = std::nanf("");
  const auto make = [](std::int64_t n, std::uint32_t seed) { return uniform_f32(n, seed); };

  // ---- m=1：逐位等价主矩阵（并行路径 + 回退路径 + 特殊值）----
  {
    // 真实几何：256 experts top8 sigmoid renorm（随机 + 跨 warp 同分）。
    std::vector<float> L = make(256, 9001);
    route_parity_check("real256-top8-sig renorm", L, 1, 256, 8, true, 0, 0, true);
    L[3] = 2.0f;
    L[130] = 2.0f;  // 跨 warp 同分
    L[255] = 2.0f;
    L[7] = 1.9999f;
    L[129] = 1.9999f;
    L[1] = 1.9999f;
    route_parity_check("real256-top8-sig ties-crosswarp", L, 1, 256, 8, true, 0, 0, true);
    route_parity_check("real256-top8-sig ties-norenorm", L, 1, 256, 8, true, 0, 0, false);
    route_parity_check("real256-top8-softmax ties", L, 1, 256, 8, false, 0, 0, true);
  }
  {
    // 全同分：sigmoid(0)=0.5 全等 -> 必须按 expert 号升序取 0..top_k-1（tie-break 方向）。
    std::vector<float> L(256, 0.0f);
    route_parity_check("all-equal256-top8", L, 1, 256, 8, true, 0, 0, true);
    route_parity_check("all-equal256-top32", L, 1, 256, 32, true, 0, 0, true);
    route_parity_check("all-equal256-top8-softmax", L, 1, 256, 8, false, 0, 0, true);
    std::vector<float> L2(64, 1.0f);
    route_parity_check("all-equal64-top8", L2, 1, 64, 8, true, 0, 0, false);
    std::vector<float> L3(1024, 0.0f);
    route_parity_check("all-equal1024-top32", L3, 1, 1024, 32, true, 0, 0, true);
  }
  {
    // ±inf：sigmoid(+inf)=1 / sigmoid(-inf)=0（正 inf 同分 -> 小号优先）；softmax 下 +inf 产生 NaN。
    std::vector<float> L = make(256, 9002);
    L[3] = pinf;
    L[4] = pinf;
    L[200] = -pinf;
    L[255] = pinf;
    L[0] = -pinf;
    route_parity_check("pm-infs sigmoid", L, 1, 256, 8, true, 0, 0, true);
    route_parity_check("pm-infs softmax (+inf->NaN)", L, 1, 256, 8, false, 0, 0, true);
    std::vector<float> Ln = make(256, 9003);
    Ln[17] = -pinf;
    Ln[99] = -pinf;
    Ln[255] = -pinf;
    route_parity_check("neg-infs softmax (exp->0)", Ln, 1, 256, 8, false, 0, 0, true);
    route_parity_check("neg-infs sigmoid", Ln, 1, 256, 8, true, 0, 0, true);
  }
  {
    // NaN：旧比较器非严格弱序（与位置相关），新版必须回退旧路径保持逐位一致。
    std::vector<float> L = make(256, 9004);
    L[7] = nan_v;
    route_parity_check("nan sigmoid one", L, 1, 256, 8, true, 0, 0, true);
    route_parity_check("nan softmax one", L, 1, 256, 8, false, 0, 0, true);
    L[3] = nan_v;
    L[200] = nan_v;
    route_parity_check("nan sigmoid three", L, 1, 256, 8, true, 0, 0, true);
    route_parity_check("nan softmax three", L, 1, 256, 8, false, 0, 0, true);
    std::vector<float> La(16, nan_v);
    route_parity_check("nan all sigmoid", La, 1, 16, 4, true, 0, 0, true);
    route_parity_check("nan all softmax", La, 1, 16, 4, false, 0, 0, true);
    // NaN 位于被 group 过滤掉的组内（旧路径下该组分数可能非 NaN，但 NaN 专家仍在 s[] 里）。
    std::vector<float> Lg = make(16, 9005);
    for (int i = 12; i < 16; ++i) Lg[(std::size_t)i] = -5.0f;
    Lg[13] = nan_v;
    route_parity_check("nan in filtered group", Lg, 1, 16, 8, true, 4, 2, true);
    route_parity_check("nan in filtered group softmax", Lg, 1, 16, 8, false, 4, 2, true);
  }
  {
    // group 约束：组分数同分小组号升序、eligible < top_k、组过滤跳过条件。
    std::vector<float> L = make(256, 9006);
    route_parity_check("group256 g8/4 sig", L, 1, 256, 8, true, 8, 4, true);
    route_parity_check("group256 g8/4 soft", L, 1, 256, 8, false, 8, 4, true);
    route_parity_check("group256 g8/2 sig norenorm", L, 1, 256, 8, true, 8, 2, false);
    // 组分数同分：每个组的前 2 个专家设同样的值 -> 所有组分数相等，取小组 0..topk_group-1。
    std::vector<float> Lt(256, -10.0f);
    for (int g = 0; g < 8; ++g) {
      Lt[(std::size_t)(g * 32 + 1)] = 1.0f;
      Lt[(std::size_t)(g * 32 + 20)] = 0.5f;
    }
    route_parity_check("group-tie-sums g8/4", Lt, 1, 256, 8, true, 8, 4, true);
    route_parity_check("group-tie-sums g8/3 soft", Lt, 1, 256, 8, false, 8, 3, true);
    std::vector<float> Le(256, 0.0f);  // 全同分 + group：选小组 0..3，再选专家 0..7
    route_parity_check("all-equal group g8/4", Le, 1, 256, 8, true, 8, 4, true);
    // eligible < top_k（8 experts / 2 groups / topk_group=1 -> 4 eligible < top_k=8）。
    std::vector<float> Ls = make(8, 9007);
    route_parity_check("eligible<topk sentinel", Ls, 1, 8, 8, true, 2, 1, true);
    route_parity_check("eligible<topk soft sentinel", Ls, 1, 8, 8, false, 2, 1, true);
    // 组过滤不生效的几何（整除失败 / topk_group=0 / topk_group>n_group）。
    std::vector<float> Lnd = make(10, 9008);
    route_parity_check("group-not-divisible", Lnd, 1, 10, 8, true, 3, 1, true);
    route_parity_check("group-topkgrp0", Lnd, 1, 10, 8, true, 2, 0, true);
    route_parity_check("group-topkgrp-gt-ngroup", Lnd, 1, 10, 8, true, 2, 3, true);
    route_parity_check("group n1/1", Lnd, 1, 10, 4, true, 1, 1, true);
  }
  {
    // 几何边界：并行上限、top_k==n_experts、top_k==1、n_experts==1，以及回退路径。
    std::vector<float> L1024 = make(1024, 9009);
    L1024[500] = 3.0f;
    L1024[4] = 3.0f;
    route_parity_check("boundary-1024-32", L1024, 1, 1024, 32, true, 0, 0, true);
    route_parity_check("boundary-1024-8 soft", L1024, 1, 1024, 8, false, 0, 0, true);
    std::vector<float> L8 = make(8, 9010);
    route_parity_check("topk==nexperts", L8, 1, 8, 8, true, 0, 0, true);
    route_parity_check("topk==1", L8, 1, 8, 1, true, 0, 0, true);
    std::vector<float> L1 = {0.25f};
    route_parity_check("nexperts==1", L1, 1, 1, 1, true, 0, 0, true);
    // 回退：n_experts>1024 或 top_k>32 -> 旧路径（逐字保留），仍须与 ref 一致。
    std::vector<float> L1025 = make(1025, 9011);
    L1025[1024] = 9.0f;
    route_parity_check("fallback-1025-8", L1025, 1, 1025, 8, true, 0, 0, true);
    route_parity_check("fallback-1025-8 soft", L1025, 1, 1025, 8, false, 0, 0, true);
    std::vector<float> L64 = make(64, 9012);
    route_parity_check("fallback-64-33", L64, 1, 64, 33, true, 0, 0, true);
    std::vector<float> L4096 = make(4096, 9013);
    route_parity_check("fallback-4096-4", L4096, 1, 4096, 4, true, 0, 0, true);
  }

  // ---- m>1：multi 路径（逐 token vs 旧 kernel）----
  {
    // 真实几何 m=2056：随机 + 每 token 注入一对同分（覆盖 tie-break）。
    std::vector<float> L = make(2056 * 256, 9014);
    for (std::int64_t t = 0; t < 2056; ++t) {
      const std::size_t a = (std::size_t)(t * 256 + (t % 256));
      const std::size_t b = (std::size_t)(t * 256 + ((t * 7 + 13) % 256));
      const float v = 1.5f;
      L[a] = v;
      L[b] = v;
    }
    route_parity_check("multi-real256-top8-sig m=2056", L, 2056, 256, 8, true, 0, 0, true);
    route_parity_check("multi-real256-top8-sig m=257", L, 257, 256, 8, true, 0, 0, true);
  }
  {
    std::vector<float> L(16 * 256, 0.0f);  // 全同分 tie-break m=16
    route_parity_check("multi-all-equal m=16", L, 16, 256, 8, true, 0, 0, true);
    // 混合特殊值：每 token 不同（NaN 回退只影响自己的 block）。
    std::vector<float> Lm = make(5 * 256, 9015);
    Lm[(std::size_t)(1 * 256 + 7)] = nan_v;
    Lm[(std::size_t)(2 * 256 + 3)] = pinf;
    Lm[(std::size_t)(2 * 256 + 200)] = -pinf;
    for (int e = 0; e < 256; ++e) Lm[(std::size_t)(3 * 256 + e)] = pinf;
    route_parity_check("multi-special m=5", Lm, 5, 256, 8, false, 0, 0, true);
    route_parity_check("multi-special-sig m=5", Lm, 5, 256, 8, true, 0, 0, true);
  }
  {
    // multi 的 group 与回退几何。
    std::vector<float> Lg = make(9 * 256, 9016);
    route_parity_check("multi-group g8/4 m=9", Lg, 9, 256, 8, true, 8, 4, true);
    std::vector<float> Lf = make(3 * 1025, 9017);
    route_parity_check("multi-fallback-1025 m=3", Lf, 3, 1025, 8, true, 0, 0, true);
    std::vector<float> Lt = make(2 * 64, 9018);
    route_parity_check("multi-fallback-64-33 m=2", Lt, 2, 64, 33, true, 0, 0, true);
  }
  std::printf("  gpu_moe_route/multi parallel top-k parity: bitwise OK (parallel+fallback+NaN/inf/group)\n");
}

// ---------------------------------------------------------------------------
// 5) QSA indexer block 选择（索引逐位一致）
// ---------------------------------------------------------------------------

void test_qsa_select() {
  std::printf("[test] gpu_qsa_select_blocks\n");
  // tiny：index_heads=2, index_dim=8, compress=4, budget=512（真实口径）
  const std::int64_t index_heads = 2, index_dim = 8, compress = 4, budget = 512;
  const std::int64_t n_pos = 40;  // 10 个候选块
  std::vector<float> q_heads = uniform_f32(index_heads * index_dim, 91);
  std::vector<float> k_cache = uniform_f32(n_pos * index_dim, 92);

  for (std::int64_t position : {10, 20, 39}) {
    float* dq = dalloc_and_copy(q_heads);
    float* dk = dalloc_and_copy(k_cache);
    const std::int64_t center_block = position / compress;
    const std::int64_t n_blocks = center_block + 1;
    float* dscores = nullptr;
    int* dpicked = nullptr;
    std::int64_t* dcount = nullptr;
    cuda_check(cudaMalloc(&dscores, (std::size_t)n_blocks * sizeof(float)), "alloc scores");
    cuda_check(cudaMalloc(&dpicked, (std::size_t)n_blocks * sizeof(int)), "alloc picked");
    cuda_check(cudaMalloc(&dcount, sizeof(std::int64_t)), "alloc count");
    gpu_qsa_select_blocks(dq, dk, n_pos, position, index_heads, index_dim, compress, budget,
                          dscores, dpicked, dcount);
    cuda_check(cudaDeviceSynchronize(), "sync qsa");
    std::vector<int> gpicked((std::size_t)n_blocks, 0);
    std::int64_t gcount = 0;
    cuda_check(cudaMemcpy(gpicked.data(), dpicked, (std::size_t)n_blocks * sizeof(int),
                          cudaMemcpyDeviceToHost),
               "D2H picked");
    cuda_check(cudaMemcpy(&gcount, dcount, sizeof(std::int64_t), cudaMemcpyDeviceToHost),
               "D2H count");
    // CPU 参考（ops.cpp select_indexer_blocks）
    const std::vector<std::uint32_t> sel = select_indexer_blocks(
        std::vector<float>(q_heads.begin(), q_heads.end()), k_cache.data(), (std::uint32_t)n_pos,
        (std::uint32_t)position, (std::uint32_t)index_heads, (std::uint32_t)index_dim,
        (std::uint32_t)compress, (std::uint32_t)budget);
    CHECK(gcount == (std::int64_t)sel.size(), "qsa count %lld != %zu", (long long)gcount,
          sel.size());
    bool ok = true;
    for (std::size_t i = 0; i < sel.size(); ++i) {
      if (gpicked[sel[i]] != 1) ok = false;
    }
    CHECK(ok, "qsa picked mismatch (position=%lld)", (long long)position);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dscores);
    cudaFree(dpicked);
    cudaFree(dcount);
  }
}

// ---------------------------------------------------------------------------
// 5b) QSA indexer block 选择 M10-3（T-61）：新实现 vs 旧实现逐位对拍
// ---------------------------------------------------------------------------
// 旧实现副本：与 HEAD 4f35953 的 gpu_ops.cu 中 qsa_block_scores_kernel / qsa_pick_kernel
// 逐字相同（仅改函数名），作为 scores 逐位、picked 逐元素与 count 的基准。
__global__ void qsa_ref_block_scores_kernel(const float* __restrict__ q_heads,
                                            const float* __restrict__ k_cache, long long n_pos,
                                            long long center_pos, long long index_heads,
                                            long long index_dim, long long block,
                                            float* __restrict__ scores) {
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

__global__ void qsa_ref_pick_kernel(const float* __restrict__ scores, long long n_blocks,
                                    long long center_block, long long budget,
                                    int* __restrict__ picked, long long* __restrict__ out_count) {
  extern __shared__ int ref_pick_sh[];
  int* order = ref_pick_sh;
  const long long tid = threadIdx.x;
  for (long long b = tid; b < n_blocks; b += blockDim.x) order[b] = (int)b;
  __syncthreads();
  if (tid == 0) {
    for (long long a = 0; a < n_blocks; ++a) {
      long long best_i = a;
      for (long long b2 = a + 1; b2 < n_blocks; ++b2) {
        const int ba = order[best_i], bb = order[b2];
        if (scores[bb] > scores[ba] || (scores[bb] == scores[ba] && bb < ba)) best_i = b2;
      }
      const int tmp = order[a];
      order[a] = order[best_i];
      order[best_i] = tmp;
    }
  }
  __syncthreads();
  for (long long b = tid; b < n_blocks; b += blockDim.x) picked[b] = 0;
  __syncthreads();
  if (tid == 0) {
    picked[center_block] = 1;
    long long count = 1;
    for (long long i = 0; i < n_blocks && count < budget; ++i) {
      const int b = order[i];
      if (picked[b]) continue;
      picked[b] = 1;
      ++count;
    }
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

struct QsaGpuResult {
  std::vector<float> scores;
  std::vector<int> picked;
  std::int64_t count = 0;
};

QsaGpuResult qsa_run_old(const std::vector<float>& q_heads, const std::vector<float>& k_cache,
                         std::int64_t n_pos, std::int64_t position, std::int64_t index_heads,
                         std::int64_t index_dim, std::int64_t compress, std::int64_t block_budget,
                         cudaStream_t stream) {
  long long center_pos = position;
  if (center_pos >= n_pos) center_pos = n_pos - 1;
  const long long center_block = center_pos / compress;
  const long long n_blocks = center_block + 1;
  const long long budget = block_budget > 0 ? block_budget : 1;
  float* dq = dalloc_and_copy(q_heads);
  float* dk = dalloc_and_copy(k_cache);
  float* dscores = nullptr;
  int* dpicked = nullptr;
  std::int64_t* dcount = nullptr;
  cuda_check(cudaMalloc(&dscores, (std::size_t)n_blocks * sizeof(float)), "old alloc scores");
  cuda_check(cudaMalloc(&dpicked, (std::size_t)n_blocks * sizeof(int)), "old alloc picked");
  cuda_check(cudaMalloc(&dcount, sizeof(std::int64_t)), "old alloc count");
  qsa_ref_block_scores_kernel<<<(int)n_blocks, 256, 0, stream>>>(
      dq, dk, (long long)n_pos, center_pos, (long long)index_heads, (long long)index_dim,
      (long long)compress, dscores);
  cuda_check(cudaGetLastError(), "old scores launch");
  qsa_ref_pick_kernel<<<1, 256, (std::size_t)n_blocks * sizeof(int), stream>>>(
      dscores, n_blocks, center_block, budget, dpicked, (long long*)dcount);
  cuda_check(cudaGetLastError(), "old pick launch");
  if (stream == nullptr) {
    cuda_check(cudaDeviceSynchronize(), "old qsa sync");
  } else {
    cuda_check(cudaStreamSynchronize(stream), "old qsa stream sync");
  }
  QsaGpuResult r;
  r.scores.resize((std::size_t)n_blocks);
  r.picked.resize((std::size_t)n_blocks);
  cuda_check(cudaMemcpy(r.scores.data(), dscores, (std::size_t)n_blocks * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "old D2H scores");
  cuda_check(cudaMemcpy(r.picked.data(), dpicked, (std::size_t)n_blocks * sizeof(int),
                        cudaMemcpyDeviceToHost),
             "old D2H picked");
  cuda_check(cudaMemcpy(&r.count, dcount, sizeof(std::int64_t), cudaMemcpyDeviceToHost),
             "old D2H count");
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dscores);
  cudaFree(dpicked);
  cudaFree(dcount);
  return r;
}

QsaGpuResult qsa_run_new(const std::vector<float>& q_heads, const std::vector<float>& k_cache,
                         std::int64_t n_pos, std::int64_t position, std::int64_t index_heads,
                         std::int64_t index_dim, std::int64_t compress, std::int64_t block_budget,
                         cudaStream_t stream) {
  long long center_pos = position;
  if (center_pos >= n_pos) center_pos = n_pos - 1;
  const long long center_block = center_pos / compress;
  const long long n_blocks = center_block + 1;
  float* dq = dalloc_and_copy(q_heads);
  float* dk = dalloc_and_copy(k_cache);
  float* dscores = nullptr;
  int* dpicked = nullptr;
  std::int64_t* dcount = nullptr;
  cuda_check(cudaMalloc(&dscores, (std::size_t)n_blocks * sizeof(float)), "new alloc scores");
  cuda_check(cudaMalloc(&dpicked, (std::size_t)n_blocks * sizeof(int)), "new alloc picked");
  cuda_check(cudaMalloc(&dcount, sizeof(std::int64_t)), "new alloc count");
  gpu_qsa_select_blocks(dq, dk, n_pos, position, index_heads, index_dim, compress, block_budget,
                        dscores, dpicked, dcount, (void*)stream);
  if (stream == nullptr) {
    cuda_check(cudaDeviceSynchronize(), "new qsa sync");
  } else {
    cuda_check(cudaStreamSynchronize(stream), "new qsa stream sync");
  }
  QsaGpuResult r;
  r.scores.resize((std::size_t)n_blocks);
  r.picked.resize((std::size_t)n_blocks);
  cuda_check(cudaMemcpy(r.scores.data(), dscores, (std::size_t)n_blocks * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "new D2H scores");
  cuda_check(cudaMemcpy(r.picked.data(), dpicked, (std::size_t)n_blocks * sizeof(int),
                        cudaMemcpyDeviceToHost),
             "new D2H picked");
  cuda_check(cudaMemcpy(&r.count, dcount, sizeof(std::int64_t), cudaMemcpyDeviceToHost),
             "new D2H count");
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dscores);
  cudaFree(dpicked);
  cudaFree(dcount);
  return r;
}

// CPU 稳定排序语义参考（基于 GPU 产生的 scores，独立校验 pick 逻辑本身）：
// 分数降序、同分块号升序；center 恒选；再按序取 budget-1 个非 center 块。
std::vector<int> qsa_cpu_pick(const std::vector<float>& scores, long long center_block,
                              long long budget) {
  const long long n_blocks = (long long)scores.size();
  std::vector<std::pair<float, int>> ranked;
  ranked.reserve((std::size_t)n_blocks);
  for (long long b = 0; b < n_blocks; ++b) ranked.emplace_back(scores[(std::size_t)b], (int)b);
  std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  std::vector<int> picked((std::size_t)n_blocks, 0);
  picked[(std::size_t)center_block] = 1;
  long long count = 1;
  for (const auto& cand : ranked) {
    if (count >= budget) break;
    const int b = cand.second;
    if (picked[(std::size_t)b]) continue;
    picked[(std::size_t)b] = 1;
    ++count;
  }
  return picked;
}

void qsa_check_case(const char* tag, const std::vector<float>& q_heads,
                    const std::vector<float>& k_cache, std::int64_t n_pos,
                    std::int64_t position, std::int64_t index_heads, std::int64_t index_dim,
                    std::int64_t compress, std::int64_t block_budget,
                    cudaStream_t stream = nullptr) {
  const QsaGpuResult old_r =
      qsa_run_old(q_heads, k_cache, n_pos, position, index_heads, index_dim, compress,
                  block_budget, stream);
  const QsaGpuResult new_r =
      qsa_run_new(q_heads, k_cache, n_pos, position, index_heads, index_dim, compress,
                  block_budget, stream);
  const std::size_t nb = old_r.scores.size();
  CHECK(new_r.scores.size() == nb && new_r.picked.size() == nb, "%s: size mismatch", tag);
  int score_diff = 0;
  for (std::size_t i = 0; i < nb; ++i) {
    if (std::memcmp(&old_r.scores[i], &new_r.scores[i], sizeof(float)) != 0) ++score_diff;
  }
  CHECK(score_diff == 0, "%s: scores bitwise mismatch in %d/%zu blocks", tag, score_diff, nb);
  int picked_diff = 0;
  long long new_sum = 0;
  for (std::size_t i = 0; i < nb; ++i) {
    if (old_r.picked[i] != new_r.picked[i]) ++picked_diff;
    new_sum += (long long)new_r.picked[i];
  }
  CHECK(picked_diff == 0, "%s: picked mismatch in %d/%zu blocks", tag, picked_diff, nb);
  CHECK(old_r.count == new_r.count, "%s: count old=%lld new=%lld", tag,
        (long long)old_r.count, (long long)new_r.count);
  CHECK(new_sum == new_r.count, "%s: picked sum %lld != out_count %lld", tag, new_sum,
        (long long)new_r.count);
  long long center_pos = position;
  if (center_pos >= n_pos) center_pos = n_pos - 1;
  const long long center_block = center_pos / compress;
  const long long budget = block_budget > 0 ? block_budget : 1;
  CHECK(new_r.picked[(std::size_t)center_block] == 1, "%s: center block %lld not picked", tag,
        center_block);
  const long long expect_count = budget < (long long)nb ? budget : (long long)nb;
  CHECK(new_r.count == expect_count, "%s: count %lld != expected %lld", tag,
        (long long)new_r.count, expect_count);
  const std::vector<int> cpu_picked = qsa_cpu_pick(old_r.scores, center_block, budget);
  int cpu_diff = 0;
  for (std::size_t i = 0; i < nb; ++i) {
    if (cpu_picked[i] != new_r.picked[i]) ++cpu_diff;
  }
  CHECK(cpu_diff == 0, "%s: picked vs CPU stable-sort reference mismatch in %d blocks", tag,
        cpu_diff);
}

void test_qsa_select_parity() {
  std::printf("[test] gpu_qsa_select_blocks parity (old vs new, bitwise)\n");
  // --- 真实几何：index_heads=4, index_dim=128, compress=4, n_pos=2056, budget=512 ---
  const std::int64_t rh = 4, rd = 128, rn = 2056, rc = 4;
  const std::vector<float> rq = uniform_f32(rh * rd, 501);
  const std::vector<float> rk = uniform_f32(rn * rd, 502);
  // 全相等分数：k 每行复制 row0
  std::vector<float> rk_equal(rk.size());
  for (std::int64_t p = 0; p < rn; ++p) {
    std::memcpy(&rk_equal[(std::size_t)(p * rd)], &rk[0], (std::size_t)rd * sizeof(float));
  }
  // 部分并列：k 行从 8 种模式循环
  std::vector<float> rk_tie(rk.size());
  for (std::int64_t p = 0; p < rn; ++p) {
    std::memcpy(&rk_tie[(std::size_t)(p * rd)], &rk[(std::size_t)((p % 8) * rd)],
                (std::size_t)rd * sizeof(float));
  }
  // 全负值分数
  std::vector<float> rk_neg(rk.size());
  for (std::size_t i = 0; i < rk.size(); ++i) rk_neg[i] = -(std::fabs(rk[i]) + 0.25f);
  // 大值（×1e10）与极大值（×1e30）
  std::vector<float> rk_big(rk.size()), rk_huge(rk.size());
  for (std::size_t i = 0; i < rk.size(); ++i) {
    rk_big[i] = rk[i] * 1e10f;
    rk_huge[i] = rk[i] * 1e30f;
  }
  std::vector<float> rq_zero(rq.size(), 0.0f);

  qsa_check_case("real uniform pos2055 b512", rq, rk, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real uniform pos2055 b1", rq, rk, rn, 2055, rh, rd, rc, 1);
  qsa_check_case("real uniform pos2055 b3", rq, rk, rn, 2055, rh, rd, rc, 3);
  qsa_check_case("real uniform pos2055 b7", rq, rk, rn, 2055, rh, rd, rc, 7);
  qsa_check_case("real uniform pos2055 b514", rq, rk, rn, 2055, rh, rd, rc, 514);
  qsa_check_case("real uniform pos2055 b1000", rq, rk, rn, 2055, rh, rd, rc, 1000);
  qsa_check_case("real uniform pos2049 b512", rq, rk, rn, 2049, rh, rd, rc, 512);
  qsa_check_case("real uniform pos1024 b512", rq, rk, rn, 1024, rh, rd, rc, 512);
  qsa_check_case("real uniform pos0 b512", rq, rk, rn, 0, rh, rd, rc, 512);
  qsa_check_case("real uniform pos3 b7", rq, rk, rn, 3, rh, rd, rc, 7);
  qsa_check_case("real equal pos2055 b512", rq, rk_equal, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real equal pos2055 b7", rq, rk_equal, rn, 2055, rh, rd, rc, 7);
  qsa_check_case("real tie pos2055 b512", rq, rk_tie, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real tie pos2055 b100", rq, rk_tie, rn, 2055, rh, rd, rc, 100);
  qsa_check_case("real neg pos2055 b512", rq, rk_neg, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real neg pos2055 b3", rq, rk_neg, rn, 2055, rh, rd, rc, 3);
  qsa_check_case("real big pos2055 b512", rq, rk_big, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real huge pos2055 b512", rq, rk_huge, rn, 2055, rh, rd, rc, 512);
  qsa_check_case("real zeroq pos2055 b512", rq_zero, rk, rn, 2055, rh, rd, rc, 512);

  // --- 小几何：不同 heads/dim/compress/position/budget/n_blocks ---
  const std::int64_t sh = 2, sd = 8;
  const std::vector<float> sq = uniform_f32(sh * sd, 511);
  const std::vector<float> sk = uniform_f32(64 * sd, 512);
  qsa_check_case("c4 p0 b1 nb1", sq, sk, 40, 0, sh, sd, 4, 1);
  qsa_check_case("c4 p4 b1 nb2", sq, sk, 40, 4, sh, sd, 4, 1);
  qsa_check_case("c4 p10 b3", sq, sk, 40, 10, sh, sd, 4, 3);
  qsa_check_case("c4 p20 b7", sq, sk, 40, 20, sh, sd, 4, 7);
  qsa_check_case("c4 p39 b512", sq, sk, 40, 39, sh, sd, 4, 512);
  qsa_check_case("c4 p39 b3", sq, sk, 40, 39, sh, sd, 4, 3);
  qsa_check_case("c4 p39 b100", sq, sk, 40, 39, sh, sd, 4, 100);
  // compress=2（center_block 0/1/19）
  qsa_check_case("c2 p1 b1", sq, sk, 40, 1, sh, sd, 2, 1);
  qsa_check_case("c2 p3 b7", sq, sk, 40, 3, sh, sd, 2, 7);
  qsa_check_case("c2 p39 b512", sq, sk, 40, 39, sh, sd, 2, 512);
  qsa_check_case("c2 p39 b5", sq, sk, 40, 39, sh, sd, 2, 5);
  qsa_check_case("c2 p39 b16", sq, sk, 40, 39, sh, sd, 2, 16);
  // compress=1 + 不同 n_blocks（1/2/8/64）
  const std::int64_t sd16 = 16;
  const std::vector<float> sq16 = uniform_f32(sh * sd16, 513);
  const std::vector<float> sk16 = uniform_f32(64 * sd16, 514);
  qsa_check_case("c1 n1 b1", sq16, sk16, 1, 0, sh, sd16, 1, 1);
  qsa_check_case("c1 n1 b512", sq16, sk16, 1, 0, sh, sd16, 1, 512);
  qsa_check_case("c1 n2 p1 b1", sq16, sk16, 2, 1, sh, sd16, 1, 1);
  qsa_check_case("c1 n2 p1 b2", sq16, sk16, 2, 1, sh, sd16, 1, 2);
  qsa_check_case("c1 n2 p1 b3", sq16, sk16, 2, 1, sh, sd16, 1, 3);
  qsa_check_case("c1 n8 p7 b3", sq16, sk16, 8, 7, sh, sd16, 1, 3);
  qsa_check_case("c1 n8 p7 b8", sq16, sk16, 8, 7, sh, sd16, 1, 8);
  qsa_check_case("c1 n8 p7 b100", sq16, sk16, 8, 7, sh, sd16, 1, 100);
  qsa_check_case("c1 n64 p63 b7", sq16, sk16, 64, 63, sh, sd16, 1, 7);
  qsa_check_case("c1 n64 p63 b512", sq16, sk16, 64, 63, sh, sd16, 1, 512);
  qsa_check_case("c1 n64 p63 b64", sq16, sk16, 64, 63, sh, sd16, 1, 64);
  // center_block=255（n_blocks=256，compress=2, position=511）
  const std::vector<float> sk2 = uniform_f32(512 * sd, 515);
  qsa_check_case("c2 p511 b512", sq, sk2, 512, 511, sh, sd, 2, 512);
  qsa_check_case("c2 p511 b7", sq, sk2, 512, 511, sh, sd, 2, 7);
  // 小几何并列 / 全相等 / 负值 / 大值
  {
    std::vector<float> sk_eq(sk.size());
    for (std::int64_t p = 0; p < 64; ++p) {
      std::memcpy(&sk_eq[(std::size_t)(p * sd)], &sk[0], (std::size_t)sd * sizeof(float));
    }
    std::vector<float> sk_neg(sk.size());
    for (std::size_t i = 0; i < sk.size(); ++i) sk_neg[i] = -(std::fabs(sk[i]) + 0.5f);
    qsa_check_case("small equal p39 b512", sq, sk_eq, 40, 39, sh, sd, 2, 512);
    qsa_check_case("small equal p39 b5", sq, sk_eq, 40, 39, sh, sd, 2, 5);
    qsa_check_case("small neg p39 b7", sq, sk_neg, 40, 39, sh, sd, 4, 7);
  }
  // n_blocks > kQsaPickSharedScores（2048）：走 global 读取路径
  {
    const std::int64_t h2 = 2, d4 = 4, np = 2100;
    const std::vector<float> q2 = uniform_f32(h2 * d4, 521);
    const std::vector<float> k2 = uniform_f32(np * d4, 522);
    qsa_check_case("global-path nb2100 b512", q2, k2, np, 2099, h2, d4, 1, 512);
    qsa_check_case("global-path nb2100 b7", q2, k2, np, 2099, h2, d4, 1, 7);
  }
  // 非默认 stream 与 picked 尾部哨兵
  {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create qsa parity stream");
    qsa_check_case("custom stream p39 b7", sq, sk, 40, 39, sh, sd, 4, 7, stream);
    cuda_check(cudaStreamDestroy(stream), "destroy qsa parity stream");

    const std::int64_t n_blocks = 16, pad = 8;
    std::vector<float> kk = uniform_f32(64 * sd, 531);
    float* dq = dalloc_and_copy(sq);
    float* dk = dalloc_and_copy(kk);
    float* dscores = nullptr;
    int* dpicked = nullptr;
    std::int64_t* dcount = nullptr;
    cuda_check(cudaMalloc(&dscores, (std::size_t)n_blocks * sizeof(float)), "sentinel alloc s");
    cuda_check(cudaMalloc(&dpicked, (std::size_t)(n_blocks + pad) * sizeof(int)),
               "sentinel alloc p");
    cuda_check(cudaMalloc(&dcount, sizeof(std::int64_t)), "sentinel alloc c");
    std::vector<int> sent((std::size_t)(n_blocks + pad), 0x5a5a5a5a);
    cuda_check(cudaMemcpy(dpicked, sent.data(), sent.size() * sizeof(int), cudaMemcpyHostToDevice),
               "sentinel H2D");
    gpu_qsa_select_blocks(dq, dk, 64, 63, sh, sd, 4, 7, dscores, dpicked, dcount, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sentinel sync");
    std::vector<int> got((std::size_t)(n_blocks + pad));
    cuda_check(cudaMemcpy(got.data(), dpicked, got.size() * sizeof(int),
                          cudaMemcpyDeviceToHost),
               "sentinel D2H");
    bool tail_ok = true;
    for (std::int64_t i = n_blocks; i < n_blocks + pad; ++i) {
      if (got[(std::size_t)i] != 0x5a5a5a5a) tail_ok = false;
    }
    CHECK(tail_ok, "qsa picked write beyond n_blocks (sentinel clobbered)");
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dscores);
    cudaFree(dpicked);
    cudaFree(dcount);
  }
  // 非法几何仍抛 InvalidArgument（公共 API 行为不变）
  {
    float* dv = nullptr;
    int* dp = nullptr;
    std::int64_t* dc = nullptr;
    cuda_check(cudaMalloc(&dv, 16 * sizeof(float)), "err alloc v");
    cuda_check(cudaMalloc(&dp, 4 * sizeof(int)), "err alloc p");
    cuda_check(cudaMalloc(&dc, sizeof(std::int64_t)), "err alloc c");
    auto throws_invalid = [](auto&& fn) {
      try {
        fn();
      } catch (const Error& e) {
        return e.code() == Error::Code::InvalidArgument;
      } catch (...) {
        return false;
      }
      return false;
    };
    CHECK(throws_invalid([&] { gpu_qsa_select_blocks(dv, dv, 0, 0, 2, 8, 4, 1, dv, dp, dc, nullptr); }),
          "qsa n_pos=0 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_select_blocks(dv, dv, 4, 0, 0, 8, 4, 1, dv, dp, dc, nullptr); }),
          "qsa heads=0 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_select_blocks(dv, dv, 4, 0, 2, 0, 4, 1, dv, dp, dc, nullptr); }),
          "qsa dim=0 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_select_blocks(dv, dv, 4, 0, 2, 8, 0, 1, dv, dp, dc, nullptr); }),
          "qsa compress=0 should throw InvalidArgument");
    cudaFree(dv);
    cudaFree(dp);
    cudaFree(dc);
  }
  // 既有 CPU 参考 select_indexer_blocks 交叉核对（真实几何 uniform 4096 块预算 512）
  {
    const std::vector<std::uint32_t> sel = select_indexer_blocks(
        std::vector<float>(rq.begin(), rq.end()), rk.data(), (std::uint32_t)rn, 2055u,
        (std::uint32_t)rh, (std::uint32_t)rd, (std::uint32_t)rc, 512u);
    const QsaGpuResult new_r = qsa_run_new(rq, rk, rn, 2055, rh, rd, rc, 512, nullptr);
    CHECK(new_r.count == (std::int64_t)sel.size(), "real qsa count %lld != cpu %zu",
          (long long)new_r.count, sel.size());
    bool ok = true;
    for (std::size_t i = 0; i < sel.size(); ++i) {
      if (new_r.picked[sel[i]] != 1) ok = false;
    }
    long long nonzero = 0;
    for (int v : new_r.picked) nonzero += (v != 0);
    CHECK(ok && nonzero == (long long)sel.size(), "real qsa picked set mismatch vs cpu");
  }
}

// ---------------------------------------------------------------------------
// 5b) M11-1（T-2）：gpu_qsa_expand_mask（picked -> pos_mask 设备端展开）vs 旧 host 循环
// ---------------------------------------------------------------------------
void test_qsa_expand_mask() {
  std::printf("[test] gpu_qsa_expand_mask vs host reference (bitwise)\n");
  // 旧实现（HEAD 0b18a35 gpu_forward_fast.cu 两个调用点）的 host 展开语义。
  auto host_ref = [](const std::vector<int>& picked, std::int64_t n_blocks, std::int64_t compress,
                     std::int64_t n_pos) {
    std::vector<unsigned char> mask((std::size_t)n_pos, 0);
    for (std::int64_t b = 0; b < n_blocks; ++b) {
      if (!picked[(std::size_t)b]) continue;
      const std::int64_t begin = b * compress;
      const std::int64_t end = std::min((b + 1) * compress, n_pos);
      for (std::int64_t q = begin; q < end; ++q) mask[(std::size_t)q] = 1;
    }
    return mask;
  };
  constexpr std::size_t kGuard = 32;
  std::size_t ncases = 0;
  auto run = [&](const char* tag, const std::vector<int>& picked, std::int64_t n_blocks,
                 std::int64_t compress, std::int64_t n_pos) {
    const std::vector<unsigned char> ref = host_ref(picked, n_blocks, compress, n_pos);
    const std::size_t len = (std::size_t)n_pos;
    // 预置非 0 垃圾 0x5A（验证 kernel 覆盖为 0/1），n_pos 之后 kGuard 字节 0xA5 哨兵。
    std::vector<unsigned char> hbuf(len + kGuard, 0xA5);
    for (std::size_t i = 0; i < len; ++i) hbuf[i] = 0x5A;
    unsigned char* dbuf = dalloc_and_copy(hbuf);
    int* dpicked = picked.empty() ? nullptr : dalloc_and_copy(picked);
    gpu_qsa_expand_mask(dpicked, n_blocks, compress, n_pos, dbuf, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync qsa_expand_mask");
    cuda_check(cudaMemcpy(hbuf.data(), dbuf, hbuf.size(), cudaMemcpyDeviceToHost),
               "D2H qsa_expand_mask");
    std::size_t bad = 0, first = len;
    for (std::size_t i = 0; i < len; ++i) {
      if (hbuf[i] != ref[i]) {
        ++bad;
        if (first == len) first = i;
      }
    }
    CHECK(bad == 0, "%s: mask mismatch elems=%zu first[%zu] gpu=%u ref=%u (n_pos=%lld c=%lld nb=%lld)",
          tag, bad, first, first < len ? (unsigned)hbuf[first] : 9u,
          first < len ? (unsigned)ref[first] : 9u, (long long)n_pos, (long long)compress,
          (long long)n_blocks);
    bool guard_ok = true;
    for (std::size_t i = len; i < len + kGuard; ++i) {
      if (hbuf[i] != 0xA5) guard_ok = false;
    }
    CHECK(guard_ok, "%s: wrote beyond n_pos (n_pos=%lld)", tag, (long long)n_pos);
    bool binary = true;
    for (std::size_t i = 0; i < len; ++i) {
      if (hbuf[i] > 1) binary = false;
    }
    CHECK(binary, "%s: mask byte > 1", tag);
    cudaFree(dbuf);
    if (dpicked) cudaFree(dpicked);
    ++ncases;
  };

  std::mt19937 rng(4242);
  const std::int64_t comps[] = {1, 2, 3, 4, 7, 8, 16};
  const std::int64_t nposs[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 65, 257, 2056, 4095};
  for (std::int64_t c : comps) {
    for (std::int64_t np : nposs) {
      const std::int64_t nb = (np - 1) / c + 1;  // ceil(np/c)（调用方 n_blocks=pos/compress+1）
      std::vector<int> p01((std::size_t)nb), pany((std::size_t)nb), pzero((std::size_t)nb, 0),
          pone((std::size_t)nb, 1), plast((std::size_t)nb, 0);
      for (std::int64_t i = 0; i < nb; ++i) {
        p01[(std::size_t)i] = (int)(rng() & 1u);
        pany[(std::size_t)i] = (int)(rng() % 9u) - 3;  // 任意非 0/0/-3..5：验证 !=0 语义
      }
      plast[(std::size_t)(nb - 1)] = 1;
      run("random01", p01, nb, c, np);
      run("any-nonzero", pany, nb, c, np);
      run("allzero", pzero, nb, c, np);
      run("allone", pone, nb, c, np);
      run("last-only", plast, nb, c, np);
      // n_blocks 大于 ceil(np/c)：超出的 picked 不得影响 mask。
      std::vector<int> pextra((std::size_t)(nb + 3), 1);
      run("nblocks-extra", pextra, nb + 3, c, np);
      // n_blocks 小于 ceil(np/c)：尾部位置按旧语义保持 0。
      if (nb > 1) run("nblocks-partial", pone, nb - 1, c, np);
      run("nblocks-zero", std::vector<int>(), 0, c, np);
    }
  }
  // n_pos == 0：no-op（不写任何字节）。
  {
    std::vector<unsigned char> h(32, 0xA5);
    unsigned char* d = dalloc_and_copy(h);
    gpu_qsa_expand_mask(nullptr, 0, 4, 0, d, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync qsa_expand_mask n_pos=0");
    cuda_check(cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost), "D2H n_pos=0");
    bool ok = true;
    for (unsigned char v : h) {
      if (v != 0xA5) ok = false;
    }
    CHECK(ok, "n_pos=0 modified mask buffer");
    cudaFree(d);
  }
  // 真实链路：gpu_qsa_select_blocks -> gpu_qsa_expand_mask（小几何，含非 compress 倍数尾部）。
  {
    const std::int64_t sh = 2, sd = 8, compress = 4;
    for (std::int64_t position : {0, 3, 10, 39, 40, 63, 100}) {
      const std::int64_t n_pos = position + 1;
      const std::int64_t n_blocks = position / compress + 1;
      const std::vector<float> q = uniform_f32(sh * sd, 901u + (std::uint32_t)position);
      const std::vector<float> k = uniform_f32(n_pos * sd, 931u + (std::uint32_t)position);
      float* dq = dalloc_and_copy(q);
      float* dk = dalloc_and_copy(k);
      float* dscores = nullptr;
      int* dpicked = nullptr;
      std::int64_t* dcount = nullptr;
      unsigned char* dmask = nullptr;
      cuda_check(cudaMalloc(&dscores, (std::size_t)n_blocks * sizeof(float)), "alloc chain scores");
      cuda_check(cudaMalloc(&dpicked, (std::size_t)n_blocks * sizeof(int)), "alloc chain picked");
      cuda_check(cudaMalloc(&dcount, sizeof(std::int64_t)), "alloc chain count");
      cuda_check(cudaMalloc(&dmask, (std::size_t)n_pos), "alloc chain mask");
      gpu_qsa_select_blocks(dq, dk, n_pos, position, sh, sd, compress, 5, dscores, dpicked, dcount,
                            nullptr);
      gpu_qsa_expand_mask(dpicked, n_blocks, compress, n_pos, dmask, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync qsa chain");
      std::vector<int> hp((std::size_t)n_blocks);
      std::vector<unsigned char> hm((std::size_t)n_pos);
      cuda_check(cudaMemcpy(hp.data(), dpicked, (std::size_t)n_blocks * sizeof(int),
                            cudaMemcpyDeviceToHost),
                 "D2H chain picked");
      cuda_check(cudaMemcpy(hm.data(), dmask, (std::size_t)n_pos, cudaMemcpyDeviceToHost),
                 "D2H chain mask");
      const std::vector<unsigned char> ref = host_ref(hp, n_blocks, compress, n_pos);
      bool ok = true;
      for (std::size_t i = 0; i < (std::size_t)n_pos; ++i) {
        if (hm[i] != ref[i]) ok = false;
      }
      CHECK(ok, "select->expand chain mismatch position=%lld", (long long)position);
      cudaFree(dq);
      cudaFree(dk);
      cudaFree(dscores);
      cudaFree(dpicked);
      cudaFree(dcount);
      cudaFree(dmask);
    }
  }
  // 非默认 stream：expand 与 select 同流顺序执行。
  {
    cudaStream_t st = nullptr;
    cuda_check(cudaStreamCreate(&st), "create qsa expand stream");
    const std::int64_t nb = 16, c = 4, np = 63;
    std::vector<int> p((std::size_t)nb);
    for (std::int64_t i = 0; i < nb; ++i) p[(std::size_t)i] = (i % 3 == 0) ? 1 : 0;
    int* dp = dalloc_and_copy(p);
    unsigned char* d = nullptr;
    cuda_check(cudaMalloc(&d, (std::size_t)np), "alloc stream mask");
    gpu_qsa_expand_mask(dp, nb, c, np, d, st);
    cuda_check(cudaStreamSynchronize(st), "sync qsa expand stream");
    std::vector<unsigned char> h((std::size_t)np);
    cuda_check(cudaMemcpy(h.data(), d, (std::size_t)np, cudaMemcpyDeviceToHost),
               "D2H stream mask");
    const std::vector<unsigned char> ref = host_ref(p, nb, c, np);
    bool ok = true;
    for (std::size_t i = 0; i < (std::size_t)np; ++i) {
      if (h[i] != ref[i]) ok = false;
    }
    CHECK(ok, "custom stream expand mismatch");
    cudaFree(d);
    cudaFree(dp);
    cuda_check(cudaStreamDestroy(st), "destroy qsa expand stream");
  }
  // 非法几何/空指针 -> InvalidArgument。
  {
    unsigned char* d = nullptr;
    int* dp = nullptr;
    cuda_check(cudaMalloc(&d, 16), "err alloc mask");
    cuda_check(cudaMalloc(&dp, 4 * sizeof(int)), "err alloc picked");
    cuda_check(cudaMemset(dp, 0, 4 * sizeof(int)), "err zero picked");
    auto throws_invalid = [](auto&& fn) {
      try {
        fn();
      } catch (const Error& e) {
        return e.code() == Error::Code::InvalidArgument;
      } catch (...) {
        return false;
      }
      return false;
    };
    CHECK(throws_invalid([&] { gpu_qsa_expand_mask(dp, 4, 0, 8, d, nullptr); }),
          "expand compress=0 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_expand_mask(dp, 4, 2, -1, d, nullptr); }),
          "expand n_pos=-1 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_expand_mask(dp, -1, 2, 8, d, nullptr); }),
          "expand n_blocks=-1 should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_expand_mask(nullptr, 4, 2, 8, d, nullptr); }),
          "expand null picked should throw InvalidArgument");
    CHECK(throws_invalid([&] { gpu_qsa_expand_mask(dp, 4, 2, 8, nullptr, nullptr); }),
          "expand null mask should throw InvalidArgument");
    cudaFree(d);
    cudaFree(dp);
  }
  std::printf("  gpu_qsa_expand_mask: %zu cases bitwise OK (tail/guard/n_blocks edges/chain/stream)\n",
              ncases);
}

// ---------------------------------------------------------------------------
// 6) HC read / write
// ---------------------------------------------------------------------------

void test_hc() {
  std::printf("[test] gpu_hc_read / gpu_hc_write\n");
  // tiny：streams=4, hidden=8, lowrank=2（几何比例与真实 4/2048/256 一致）
  const std::int64_t streams = 4, hidden = 8, lowrank = 2;
  const std::int64_t width = streams * hidden;
  std::vector<float> stack = uniform_f32(width, 101);
  std::vector<float> norm = uniform_f32(width, 102);
  std::vector<float> down = uniform_f32((std::size_t)lowrank * width, 103);
  std::vector<float> up = uniform_f32((std::size_t)width * lowrank, 104);
  // inject_rows 形状 [streams, width]（hyper_connection.cpp:96-101）
  std::vector<float> inject_rows = uniform_f32((std::size_t)width * streams, 107);

  float* dstack = dalloc_and_copy(stack);
  float* dnorm = dalloc_and_copy(norm);
  float* ddown = dalloc_and_copy(down);
  float* dup = dalloc_and_copy(up);
  float* dinject_rows = dalloc_and_copy(inject_rows);
  float* dmixed = nullptr;
  float* dinject_out = nullptr;
  cuda_check(cudaMalloc(&dmixed, (std::size_t)hidden * sizeof(float)), "alloc mixed");
  cuda_check(cudaMalloc(&dinject_out, (std::size_t)streams * sizeof(float)), "alloc inject");
  gpu_hc_read(dstack, dnorm, dup, ddown, dinject_rows, streams, hidden, lowrank, 1.0f, 1e-5f,
              dmixed, dinject_out);
  cuda_check(cudaDeviceSynchronize(), "sync hc_read");
  std::vector<float> gmixed((std::size_t)hidden);
  std::vector<float> ginject((std::size_t)streams);
  cuda_check(cudaMemcpy(gmixed.data(), dmixed, (std::size_t)hidden * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H mixed");
  cuda_check(cudaMemcpy(ginject.data(), dinject_out, (std::size_t)streams * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H inject");
  std::vector<float> cmixed;
  std::vector<float> cinject;
  hyper_connection_read_cpu((std::uint32_t)streams, (std::uint32_t)hidden, (std::uint32_t)lowrank,
                            stack.data(), norm.data(), down.data(), up.data(),
                            inject_rows.data(), 1e-5f, cmixed, &cinject);
  check_close("hc_read mixed", gmixed, cmixed, 1e-6);
  check_close("hc_read inject", ginject, cinject, 1e-6);

  // hc_write：stack[c,d] += y[d]*inject[c]
  std::vector<float> y = uniform_f32(hidden, 105);
  std::vector<float> inject = uniform_f32(streams, 106);
  std::vector<float> stack1 = stack;
  std::vector<float> stack2 = stack;
  float* dstack1 = dalloc_and_copy(stack1);
  float* dy = dalloc_and_copy(y);
  float* dinject = dalloc_and_copy(inject);
  gpu_hc_write(dstack1, dy, dinject, streams, hidden);
  cuda_check(cudaDeviceSynchronize(), "sync hc_write");
  std::vector<float> gstack((std::size_t)width);
  cuda_check(cudaMemcpy(gstack.data(), dstack1, (std::size_t)width * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H stack");
  hyper_connection_write_cpu((std::uint32_t)streams, (std::uint32_t)hidden, stack2, y.data(),
                             inject.data());
  const ErrorStats st = rel_stats(gstack, stack2);
  print_stats("hc_write", st);
  CHECK(st.max <= 1e-6, "hc_write max rel err %.3e > 1e-6", st.max);
  (void)stack1;

  cudaFree(dstack);
  cudaFree(dnorm);
  cudaFree(ddown);
  cudaFree(dup);
  cudaFree(dinject_rows);
  cudaFree(dmixed);
  cudaFree(dinject_out);
  cudaFree(dstack1);
  cudaFree(dy);
  cudaFree(dinject);
}

// ---------------------------------------------------------------------------
// 7) embedding / final norm / lm_head
// ---------------------------------------------------------------------------

void test_embedding_finalnorm_lmhead() {
  std::printf("[test] gpu_embedding_lookup / gpu_final_norm / gpu_lm_head\n");
  const std::int64_t vocab = 64, hidden = 32, n = 3;
  std::vector<float> tok_emb = uniform_f32(vocab * hidden, 111);
  std::vector<int32_t> tokens = {5, 60, 7};
  float* dtok = dalloc_and_copy(tok_emb);
  std::int32_t* dtokens = dalloc_and_copy(tokens);
  float* dout = nullptr;
  cuda_check(cudaMalloc(&dout, (std::size_t)n * hidden * sizeof(float)), "alloc emb");
  gpu_embedding_lookup(dtok, dtokens, n, vocab, hidden, dout);
  cuda_check(cudaDeviceSynchronize(), "sync emb");
  std::vector<float> gemb((std::size_t)n * hidden);
  cuda_check(cudaMemcpy(gemb.data(), dout, (std::size_t)n * hidden * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H emb");
  std::vector<float> cemb((std::size_t)n * hidden);
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t d = 0; d < hidden; ++d) {
      cemb[(std::size_t)(t * hidden + d)] = tok_emb[(std::size_t)tokens[t] * hidden + d];
    }
  }
  const ErrorStats est = rel_stats(gemb, cemb);
  print_stats("embedding", est);
  CHECK(est.max <= 1e-6, "embedding max rel err %.3e > 1e-6", est.max);

  // final norm
  std::vector<float> x = uniform_f32(hidden, 112);
  std::vector<float> w = positive_f32(hidden, 113);
  float* dx = dalloc_and_copy(x);
  float* dw = dalloc_and_copy(w);
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, (std::size_t)hidden * sizeof(float)), "alloc y");
  gpu_final_norm(dx, dw, hidden, 1e-5f, dy);
  cuda_check(cudaDeviceSynchronize(), "sync final_norm");
  std::vector<float> gy((std::size_t)hidden);
  cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)hidden * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H y");
  std::vector<float> cy((std::size_t)hidden);
  rmsnorm_cpu(x.data(), w.data(), (std::uint32_t)hidden, 1e-5f, cy.data());
  check_close("final_norm", gy, cy, 1e-6);

  // lm_head：hidden × lm[vocab, hidden] -> logits[vocab]
  std::vector<float> lm = uniform_f32(vocab * hidden, 114);
  float* dlm = dalloc_and_copy(lm);
  float* dlogits = nullptr;
  cuda_check(cudaMalloc(&dlogits, (std::size_t)vocab * sizeof(float)), "alloc logits");
  gpu_lm_head(dy, dlm, vocab, hidden, dlogits);
  cuda_check(cudaDeviceSynchronize(), "sync lm_head");
  std::vector<float> glogits((std::size_t)vocab);
  cuda_check(cudaMemcpy(glogits.data(), dlogits, (std::size_t)vocab * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H logits");
  std::vector<float> clogits((std::size_t)vocab);
  for (std::int64_t r = 0; r < vocab; ++r) {
    float acc = 0.0f;
    for (std::int64_t c = 0; c < hidden; ++c) acc += lm[(std::size_t)r * hidden + c] * gy[c];
    clogits[(std::size_t)r] = acc;
  }
  check_close("lm_head", glogits, clogits, 1e-5);

  cudaFree(dtok);
  cudaFree(dtokens);
  cudaFree(dout);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dy);
  cudaFree(dlm);
  cudaFree(dlogits);
}

// ---------------------------------------------------------------------------
// 8) 真实几何对拍（不需要真实权重，只用随机张量）
//
// tiny 几何（hidden 32 / heads 2 / head_dim 8）能发现语义错误，但发现不了索引/归约在
// 大几何下的错误（例如 kThreads=256 的树归约在 cols>256 时的跨步累加、conv_ch 很大时
// 的 grid 划分）。这里用真实 M2-1 几何跑随机张量对拍：hidden 2048、head_dim 256、
// n_heads 16、n_kv_heads 2、HC 4/2048/256、GDN conv_kernel=4、QSA index 128。
// 权重全部用 uniform_f32 合成，不依赖 bundle。
// ---------------------------------------------------------------------------

void test_real_geometry_ops() {
  std::printf("[test] real-geometry random-tensor parity\n");

  // --- rmsnorm：真实 hidden=2048（cols > kThreads，跨步累加 + 树归约）---
  {
    const std::int64_t rows = 4, cols = 2048;
    std::vector<float> x = uniform_f32(rows * cols, 301);
    std::vector<float> w = positive_f32(cols, 302);
    float* dx = dalloc_and_copy(x);
    float* dw = dalloc_and_copy(w);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)rows * cols * sizeof(float)), "alloc rms y");
    gpu_rmsnorm(dx, dw, rows, cols, 1e-6f, dy);
    cuda_check(cudaDeviceSynchronize(), "sync rmsnorm real");
    std::vector<float> gy((std::size_t)rows * cols);
    cuda_check(cudaMemcpy(gy.data(), dy, (std::size_t)rows * cols * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H rms");
    std::vector<float> cy((std::size_t)rows * cols);
    for (std::int64_t r = 0; r < rows; ++r) {
      model::rmsnorm_cpu(x.data() + r * cols, w.data(), (std::uint32_t)cols, 1e-6f,
                         cy.data() + r * cols);
    }
    check_close("rmsnorm 2048", gy, cy, 1e-5);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
  }

  // --- rope：真实 head_dim 256 / rotary_dim 64 / n_heads 16 / n_kv_heads 2 ---
  {
    const std::int64_t n_heads = 16, n_kv_heads = 2, head_dim = 256, rotary_dim = 64;
    const std::int64_t position = 1234;
    std::vector<float> q = uniform_f32(n_heads * head_dim, 311);
    std::vector<float> k = uniform_f32(n_kv_heads * head_dim, 312);
    float* dq = dalloc_and_copy(q);
    float* dk = dalloc_and_copy(k);
    gpu_rope_partial_neox(dq, dk, n_heads, n_kv_heads, head_dim, rotary_dim, 1.0e7f, position,
                          nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync rope real");
    std::vector<float> gq((std::size_t)n_heads * head_dim), gk((std::size_t)n_kv_heads * head_dim);
    cuda_check(cudaMemcpy(gq.data(), dq, gq.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H q");
    cuda_check(cudaMemcpy(gk.data(), dk, gk.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H k");
    std::vector<float> cq = q, ck_ = k;
    for (std::int64_t h = 0; h < n_heads; ++h) {
      model::rope_partial_neox_cpu(cq.data() + h * head_dim, (std::uint32_t)head_dim,
                                   (std::uint32_t)rotary_dim, 1.0e7f, (std::uint32_t)position);
    }
    for (std::int64_t h = 0; h < n_kv_heads; ++h) {
      model::rope_partial_neox_cpu(ck_.data() + h * head_dim, (std::uint32_t)head_dim,
                                   (std::uint32_t)rotary_dim, 1.0e7f, (std::uint32_t)position);
    }
    // position=1234 时旋转角 ~1234 rad，cos/sin 的实参归约（device 与 host libm 各自
    // 归约到 [0,2pi)）会带来 ~1e-5 量级的相对差；输出量级 O(1)，故用双判据。
    check_close_dual("rope 16/2/256 q", gq, cq, 1e-4, 1e-5);
    check_close_dual("rope 16/2/256 k", gk, ck_, 1e-4, 1e-5);
    cudaFree(dq);
    cudaFree(dk);
  }

  // --- full_attn：真实 GQA 16/2/256，n_pos 512 ---
  {
    const std::int64_t n_heads = 16, n_kv_heads = 2, head_dim = 256, n_pos = 512;
    std::vector<float> q = uniform_f32(n_heads * head_dim, 321);
    std::vector<float> keys = uniform_f32(n_pos * n_kv_heads * head_dim, 322);
    std::vector<float> values = uniform_f32(n_pos * n_kv_heads * head_dim, 323);
    std::vector<float> gate = uniform_f32(n_heads * head_dim, 324);
    float* dq = dalloc_and_copy(q);
    float* dkeys = dalloc_and_copy(keys);
    float* dvalues = dalloc_and_copy(values);
    float* dgate = dalloc_and_copy(gate);
    float* dout = nullptr;
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dout, (std::size_t)n_heads * head_dim * sizeof(float)), "alloc attn out");
    cuda_check(cudaMalloc(&dy, (std::size_t)n_heads * head_dim * sizeof(float)), "alloc attn y");
    gpu_full_attn(dq, dkeys, dvalues, n_pos, n_heads, n_kv_heads, head_dim, dout, dgate, dy);
    cuda_check(cudaDeviceSynchronize(), "sync attn real");
    std::vector<float> gout((std::size_t)n_heads * head_dim);
    cuda_check(cudaMemcpy(gout.data(), dout, gout.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H attn");
    // CPU 参考：与 test_full_attn 同构，但几何是真实的。
    const float inv_sqrt_hd = 1.0f / std::sqrt((float)head_dim);
    std::vector<float> cout((std::size_t)n_heads * head_dim, 0.0f);
    for (std::int64_t h = 0; h < n_heads; ++h) {
      const std::int64_t kh = h / (n_heads / n_kv_heads);
      std::vector<float> scores((std::size_t)n_pos, 0.0f);
      float max_score = -std::numeric_limits<float>::infinity();
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        const float* kk = keys.data() + (pos * n_kv_heads + kh) * head_dim;
        float sv = 0.0f;
        for (std::int64_t d = 0; d < head_dim; ++d) sv += q[h * head_dim + d] * kk[d];
        sv *= inv_sqrt_hd;
        scores[pos] = sv;
        max_score = std::max(max_score, sv);
      }
      float denom = 0.0f;
      for (std::int64_t pos = 0; pos < n_pos; ++pos) {
        scores[pos] = std::exp(scores[pos] - max_score);
        denom += scores[pos];
      }
      for (std::int64_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (std::int64_t pos = 0; pos < n_pos; ++pos) {
          acc += (scores[pos] / denom) * values[(pos * n_kv_heads + kh) * head_dim + d];
        }
        cout[(std::size_t)(h * head_dim + d)] = acc;
      }
    }
    // 近零元素用双判据：softmax 在 512 个位置上加权求和会相互抵消，近零结果的相对值
    // 被小分母放大（实测 rel max 1.9e-4），而绝对误差只有 5.2e-8（fp32 噪声量级）。
    check_close_dual("full_attn 16/2/256", gout, cout, 1e-3, 1e-5);
    cudaFree(dq);
    cudaFree(dkeys);
    cudaFree(dvalues);
    cudaFree(dgate);
    cudaFree(dout);
    cudaFree(dy);
  }

  // --- GDN conv1d：真实 conv_ch = 2*kd+vd（k_heads 16 * hd_k 128 + v_heads 32 * hd_v 128）---
  {
    const std::int64_t kd = 16 * 128, vd = 32 * 128;
    const std::int64_t conv_ch = 2 * kd + vd;
    const std::int64_t hist = 3;  // conv_kernel 4 -> hist 3
    std::vector<float> x = uniform_f32(conv_ch * (hist + 1) * conv_ch, 331);
    std::vector<float> w = uniform_f32(conv_ch * 4, 332);
    float* dx = dalloc_and_copy(x);
    float* dw = dalloc_and_copy(w);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)conv_ch * conv_ch * sizeof(float)), "alloc conv y");
    gpu_causal_conv1d_silu(dx, dw, nullptr, conv_ch, conv_ch, hist, dy);
    cuda_check(cudaDeviceSynchronize(), "sync conv real");
    std::vector<float> gy((std::size_t)conv_ch * conv_ch);
    cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H conv");
    // 只抽查对角线上的若干通道（全量 CPU 参考是 O(conv_ch^2 * 4) ~ 3e9，太慢）。
    std::vector<float> cdiag(conv_ch, 0.0f);
    std::vector<float> gdiag(conv_ch, 0.0f);
    for (const std::int64_t c : {std::int64_t{0}, std::int64_t{1}, std::int64_t{7},
                                 std::int64_t{100}, kd / 2, kd, kd + 5, conv_ch - 1}) {
      float acc = 0.0f;
      for (std::int64_t j = 0; j < 4; ++j) {
        const float xval = (j < 3) ? x[(c * (hist + 1) + (hist - 3 + j)) * conv_ch + c]
                                   : x[(c * (hist + 1) + hist) * conv_ch + c];
        acc += w[c * 4 + j] * xval;
      }
      cdiag[(std::size_t)c] = model::silu_cpu(acc);
      gdiag[(std::size_t)c] = gy[(std::size_t)c * conv_ch + c];
    }
    check_close_dual("conv1d real diagonal", gdiag, cdiag, 1e-4, 1e-6);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
  }

  // --- HC read：真实 4 / 2048 / 256 ---
  {
    const std::int64_t streams = 4, hidden = 2048, lowrank = 256;
    const std::int64_t width = streams * hidden;
    std::vector<float> stack = uniform_f32(width, 341);
    std::vector<float> norm = uniform_f32(width, 342);
    std::vector<float> down = uniform_f32((std::size_t)lowrank * width, 343);
    std::vector<float> up = uniform_f32((std::size_t)width * lowrank, 344);
    std::vector<float> inject_rows = uniform_f32((std::size_t)width * streams, 345);
    float* dstack = dalloc_and_copy(stack);
    float* dnorm = dalloc_and_copy(norm);
    float* ddown = dalloc_and_copy(down);
    float* dup = dalloc_and_copy(up);
    float* dinj = dalloc_and_copy(inject_rows);
    float* dmixed = nullptr;
    float* dinject = nullptr;
    cuda_check(cudaMalloc(&dmixed, (std::size_t)hidden * sizeof(float)), "alloc hc mixed");
    cuda_check(cudaMalloc(&dinject, (std::size_t)streams * sizeof(float)), "alloc hc inject");
    gpu_hc_read(dstack, dnorm, dup, ddown, dinj, streams, hidden, lowrank, 1.0f, 1e-6f, dmixed,
                dinject);
    cuda_check(cudaDeviceSynchronize(), "sync hc real");
    std::vector<float> gmixed((std::size_t)hidden), ginject((std::size_t)streams);
    cuda_check(cudaMemcpy(gmixed.data(), dmixed, gmixed.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H hc mixed");
    cuda_check(cudaMemcpy(ginject.data(), dinject, ginject.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H hc inject");
    std::vector<float> cmixed, cinject;
    hyper_connection_read_cpu((std::uint32_t)streams, (std::uint32_t)hidden, (std::uint32_t)lowrank,
                              stack.data(), norm.data(), down.data(), up.data(),
                              inject_rows.data(), 1e-6f, cmixed, &cinject);
    // mixed 是 4 条流的门控加权和（每条流 hidden=2048 的归约，总计 width=8192 项）。
    // GPU 固定树归约与 CPU 顺序求和的舍入差在 8192 项上累积到 rel ~2e-3 / abs ~3.7e-5，
    // 这是归约顺序差异而非语义差异（tiny 几何下同一实现 rel 1.8e-7）。
    check_close_dual("hc_read 4/2048/256 mixed", gmixed, cmixed, 1e-2, 1e-4);
    // inject 只有 4 个元素（每流一个标量），误差直接体现在绝对量上。
    check_close_dual("hc_read 4/2048/256 inject", ginject, cinject, 1e-3, 1e-6);
    cudaFree(dstack);
    cudaFree(dnorm);
    cudaFree(ddown);
    cudaFree(dup);
    cudaFree(dinj);
    cudaFree(dmixed);
    cudaFree(dinject);
  }

  // --- lm_head：真实 bundle vocab 248320 × hidden 2048（分块遍历 + 树归约）---
  {
    // vocab 取真实 bundle 的 248320（GgufWeightTable profile 实测值），不是 152064。
    const std::int64_t vocab = 248320, hidden = 2048;
    std::vector<float> h = uniform_f32(hidden, 351);
    std::vector<float> lm = uniform_f32((std::size_t)vocab * hidden, 352);
    float* dh = dalloc_and_copy(h);
    float* dlm = dalloc_and_copy(lm);
    float* dlogits = nullptr;
    cuda_check(cudaMalloc(&dlogits, (std::size_t)vocab * sizeof(float)), "alloc logits");
    gpu_lm_head(dh, dlm, vocab, hidden, dlogits);
    cuda_check(cudaDeviceSynchronize(), "sync lm_head real");
    std::vector<float> glogits((std::size_t)vocab);
    cuda_check(cudaMemcpy(glogits.data(), dlogits, glogits.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H logits");
    // 只抽查若干行（全量 CPU 参考是 248320*2048 ~ 5e8 次乘加，抽查更快；
    // GPU 侧仍然完整跑全 vocab，覆盖 grid = vocab 个 block 的划分）。
    std::vector<float> clogits(vocab, 0.0f);
    for (const std::int64_t r : {std::int64_t{0}, std::int64_t{1}, std::int64_t{1000},
                                 std::int64_t{124160}, vocab - 1}) {
      float acc = 0.0f;
      const float* row = lm.data() + (std::size_t)r * hidden;
      for (std::int64_t c = 0; c < hidden; ++c) acc += row[c] * h[(std::size_t)c];
      clogits[(std::size_t)r] = acc;
    }
    std::vector<float> gs(vocab, 0.0f), cs(vocab, 0.0f);
    for (const std::int64_t r : {std::int64_t{0}, std::int64_t{1}, std::int64_t{1000},
                                 std::int64_t{124160}, vocab - 1}) {
      gs[(std::size_t)r] = glogits[(std::size_t)r];
      cs[(std::size_t)r] = clogits[(std::size_t)r];
    }
    check_close_dual("lm_head 248320x2048 (sampled)", gs, cs, 1e-4, 1e-3);
    cudaFree(dh);
    cudaFree(dlm);
    cudaFree(dlogits);
  }
}

// ---------------------------------------------------------------------------
// 8) GPU 单层前向 vs 同源转录 CPU 参考（合成权重 + 真实 bundle）
//
// fused 命名空间用 gpu_ops 的算子拼装单层前向（mixer 本体；HC 读写由调用方
// 直接调 gpu_hc_read / gpu_hc_write，含 inject 路径），与 fused::cpu_*_mixer
// （本文件内照抄 model.cpp 语义的同源转录，不是 CpuReferenceModel）对拍。
// 合成权重（SyntheticWeights）必做；真实 bundle 单层前向在 PT10_REAL_WEIGHTS=1
// 时做（bundle 缺失或未设置环境变量时退出码 77 SKIP）。
// ---------------------------------------------------------------------------

namespace fused {

// 单层前向的几何（从 Profile 提取，与 model.cpp 的 Geometry 同构的子集）。
struct LayerGeom {
  std::uint32_t hidden = 0;
  std::uint32_t hc_streams = 0;  // 0 = 单流残差（合成 Profile）
  std::uint32_t hc_lowrank = 0;
  std::uint32_t hc_width = 0;
  // FullAttn
  std::uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0;
  std::uint32_t q_dim = 0, kv_dim = 0;
  std::uint32_t rotary_dim = 0;
  float rope_theta = 0.0f;
  std::uint32_t gqa_ratio = 1;
  bool indexer = false;
  std::uint32_t idx_heads = 0, idx_dim = 0, idx_compress = 4, idx_budget_blocks = 1;
  // GDN
  std::uint32_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_hd_k = 0, gdn_hd_v = 0;
  std::uint32_t kd = 0, vd = 0, conv_ch = 0, conv_k = 4, gdn_group = 1;
  float eps = 1.0e-6f;
};

LayerGeom layer_geom(const arch::Profile& p) {
  LayerGeom g;
  g.hidden = p.hidden;
  g.eps = p.input_norm.eps > 0.0f ? p.input_norm.eps : 1.0e-6f;
  g.hc_streams = p.hc_count;
  g.hc_lowrank = p.hc_lowrank;
  g.hc_width = p.hc_count * p.hidden;
  const arch::AttentionDesc& a = p.attn;
  g.n_heads = a.n_heads;
  g.n_kv_heads = a.n_kv_heads;
  g.head_dim = a.head_dim;
  g.q_dim = a.n_heads * a.head_dim;
  g.kv_dim = a.n_kv_heads * a.head_dim;
  g.rotary_dim = a.partial_rotary_dim;
  g.rope_theta = a.rope_theta;
  g.gqa_ratio = a.n_kv_heads > 0 ? a.n_heads / a.n_kv_heads : 1;
  g.indexer = a.qsa_enabled && a.qsa_index_topk > 0;
  g.idx_heads = a.qsa_index_heads;
  g.idx_dim = a.qsa_index_rope_dim;
  g.idx_compress = 4;  // Provisional::qsa_index_compress_ratio()
  g.idx_budget_blocks = a.qsa_index_topk / g.idx_compress;
  g.gdn_k_heads = a.gdn_num_k_heads;
  g.gdn_v_heads = a.gdn_num_v_heads;
  g.gdn_hd_k = a.gdn_head_qk;
  g.gdn_hd_v = a.gdn_head_v;
  g.kd = g.gdn_k_heads * g.gdn_hd_k;
  g.vd = g.gdn_v_heads * g.gdn_hd_v;
  g.conv_ch = 2 * g.kd + g.vd;
  g.conv_k = a.gdn_conv_kernel;
  g.gdn_group = g.gdn_k_heads > 0 ? g.gdn_v_heads / g.gdn_k_heads : 1;
  return g;
}

// 单层 GPU 前向：xn（已 norm 的输入）-> mixer_out。只覆盖本任务需要的层类型：
// GDN（conv1d+gate+state+gated norm+out proj）与 FullAttn（q/k norm+rope+KV 追加+注意力+gate）。
// HC 读/写由调用方直接调 gpu_hc_read / gpu_hc_write（含 inject 路径）完成，
// 这里只算 mixer 本体。
struct GdnState {
  std::vector<float> conv_hist;  // [(conv_k-1)*conv_ch]，最旧在前（与 CPU Session 同构）
  std::vector<float> ssm;        // [v_heads, hd_v, hd_k]
};
struct FullState {
  std::vector<float> keys;          // [seq, kv_dim]
  std::vector<float> values;        // [seq, kv_dim]
  std::vector<float> indexer_keys;  // [seq, idx_dim]
};

// GDN mixer：xn -> out（hidden）。权重布局与 model.cpp gdn_step 一致。
// gemv_f32 的 host 封装：H2D 权重与输入 -> gemv -> D2H 输出（正确性优先，每步往返）。
// gemv_f32 期望 device 指针，直接传 host 指针会 illegal memory access。
void gemv_host(const model::Matrix& m, const std::vector<float>& x, std::vector<float>& y) {
  y.assign((std::size_t)m.rows, 0.0f);
  float* dw = nullptr;
  float* dx = nullptr;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dw, m.data.size() * sizeof(float)), "gemv_host alloc w");
  cuda_check(cudaMalloc(&dx, x.size() * sizeof(float)), "gemv_host alloc x");
  cuda_check(cudaMalloc(&dy, y.size() * sizeof(float)), "gemv_host alloc y");
  cuda_check(cudaMemcpy(dw, m.data.data(), m.data.size() * sizeof(float), cudaMemcpyHostToDevice),
           "gemv_host H2D w");
  cuda_check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice),
           "gemv_host H2D x");
  pt10::kernels::gemv_f32(dw, dx, (std::int64_t)m.rows, (std::int64_t)m.cols, dy);
  cuda_check(cudaDeviceSynchronize(), "gemv_host sync");
  cuda_check(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "gemv_host D2H y");
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(dy);
}

void gdn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
               std::uint32_t layer, const std::vector<float>& xn, GdnState& st,
               std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/false);
  // 必选权重判空：缺失时报 Contract 错误（与 model.cpp need_matrix 语义一致）。
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::gdn_mixer: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  // 1) qkvz 投影：[2*kd+2*vd, hidden] × xn
  const model::Matrix& qkvz = need(arch::TensorRole::GdnQkv, "attn_qkv_gate.weight");
  // gemv_f32 期望 device 指针：H2D 权重与输入，D2H 输出（正确性优先，每步往返）。
  std::vector<float> qkvz_out((std::size_t)qkvz.rows);
  {
    float* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dw, qkvz.data.size() * sizeof(float)), "alloc qkvz w");
    cuda_check(cudaMalloc(&dx, xn.size() * sizeof(float)), "alloc xn");
    cuda_check(cudaMalloc(&dy, qkvz_out.size() * sizeof(float)), "alloc qkvz out");
    cuda_check(cudaMemcpy(dw, qkvz.data.data(), qkvz.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D qkvz w");
    cuda_check(cudaMemcpy(dx, xn.data(), xn.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D xn");
    pt10::kernels::gemv_f32(dw, dx, (std::int64_t)qkvz.rows, (std::int64_t)qkvz.cols, dy);
    cuda_check(cudaDeviceSynchronize(), "sync qkvz gemv");
    cuda_check(cudaMemcpy(qkvz_out.data(), dy, qkvz_out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H qkvz out");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
  }

  // 2) conv1d：历史 [conv_k-1, conv_ch] + 当前 [conv_ch] -> [ch=conv_ch, conv_ch] 输入。
  //    GPU conv 输入布局 [ch, hist+1, conv_ch]：ch 维 = conv_ch 个通道，hist+1 步。
  //    注意：conv 的「通道」就是 conv_ch（q/k/v 拼接），每个通道独立做 1D 卷积。
  const model::Matrix& conv_w = need(arch::TensorRole::GdnConvW, "ssm_conv1d.weight");
  const float* conv_b = nullptr;
  if (const model::Matrix* cb = w.find(adapter->tensor_name(p, layer, arch::TensorRole::GdnConvB))) {
    conv_b = cb->data.data();
  }
  std::vector<float> conv_in((std::size_t)g.conv_ch * (g.conv_k) * g.conv_ch);
  // 历史步（最旧在前）：conv_hist[j*conv_ch + c]
  for (std::uint32_t j = 0; j + 1 < g.conv_k; ++j) {
    for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
      conv_in[((std::size_t)c * g.conv_k + j) * g.conv_ch + c] = st.conv_hist[(std::size_t)j * g.conv_ch + c];
    }
  }
  // 当前步：qkvz_out 前 conv_ch 个
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
    conv_in[((std::size_t)c * g.conv_k + (g.conv_k - 1)) * g.conv_ch + c] = qkvz_out[c];
  }
  // GPU conv 输出布局 [ch, conv_ch]（ch*conv_ch 个元素）；GDN 场景 ch=conv_ch，
  // 取对角线 y[c*conv_ch+c] 作为通道 c 的卷积输出。
  std::vector<float> conv_out_full((std::size_t)g.conv_ch * g.conv_ch, 0.0f);
  std::vector<float> conv_out((std::size_t)g.conv_ch);
  {
    float* dconv_in = nullptr;
    float* dconv_w = nullptr;
    float* dconv_b = nullptr;
    float* dconv_out = nullptr;
    cuda_check(cudaMalloc(&dconv_in, conv_in.size() * sizeof(float)), "alloc conv_in");
    cuda_check(cudaMalloc(&dconv_w, conv_w.data.size() * sizeof(float)), "alloc conv_w");
    cuda_check(cudaMalloc(&dconv_out, conv_out_full.size() * sizeof(float)), "alloc conv_out");
    cuda_check(cudaMemcpy(dconv_in, conv_in.data(), conv_in.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D conv_in");
    cuda_check(cudaMemcpy(dconv_w, conv_w.data.data(), conv_w.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D conv_w");
    if (conv_b != nullptr) {
      cuda_check(cudaMalloc(&dconv_b, (std::size_t)g.conv_ch * sizeof(float)), "alloc conv_b");
      cuda_check(cudaMemcpy(dconv_b, conv_b, (std::size_t)g.conv_ch * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D conv_b");
    }
    gpu_causal_conv1d_silu(dconv_in, dconv_w, dconv_b, (std::int64_t)g.conv_ch,
                           (std::int64_t)g.conv_ch, (std::int64_t)(g.conv_k - 1), dconv_out);
    cuda_check(cudaDeviceSynchronize(), "sync conv1d");
    cuda_check(cudaMemcpy(conv_out_full.data(), dconv_out, conv_out_full.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H conv_out");
    for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
      conv_out[c] = conv_out_full[(std::size_t)c * g.conv_ch + c];  // 对角线
    }
    cudaFree(dconv_in);
    cudaFree(dconv_w);
    cudaFree(dconv_b);
    cudaFree(dconv_out);
  }
  // 更新历史（与 CPU 一致：丢掉最旧，追加当前）
  if (g.conv_k > 1) {
    st.conv_hist.erase(st.conv_hist.begin(),
                       st.conv_hist.begin() + g.conv_ch);
    st.conv_hist.insert(st.conv_hist.end(), qkvz_out.begin(),
                        qkvz_out.begin() + g.conv_ch);
  }

  // 3) beta/alpha 投影 + 门控
  const model::Matrix& ba = need(arch::TensorRole::GdnDown, "ssm_beta_alpha.weight");
  std::vector<float> ba_out;
  gemv_host(ba, xn, ba_out);
  const model::Matrix& a_mat = need(arch::TensorRole::GdnAlog, "ssm_a");
  std::vector<float> dt_bias((std::size_t)g.gdn_v_heads, 0.0f);
  if (const model::Matrix* dtb = w.find(model::layer_dt_bias_name(prefix))) {
    dt_bias.resize(dtb->rows * dtb->cols);
    std::copy(dtb->data.begin(), dtb->data.end(), dt_bias.begin());
  }
  std::vector<float> alpha((std::size_t)g.gdn_v_heads), beta((std::size_t)g.gdn_v_heads);
  {
    float* dba = nullptr;
    float* da_log = nullptr;
    float* ddt = nullptr;
    float* dalpha = nullptr;
    float* dbeta = nullptr;
    cuda_check(cudaMalloc(&dba, ba_out.size() * sizeof(float)), "alloc ba");
    cuda_check(cudaMalloc(&da_log, a_mat.data.size() * sizeof(float)), "alloc a_log");
    cuda_check(cudaMalloc(&ddt, dt_bias.size() * sizeof(float)), "alloc dt_bias");
    cuda_check(cudaMalloc(&dalpha, alpha.size() * sizeof(float)), "alloc alpha");
    cuda_check(cudaMalloc(&dbeta, beta.size() * sizeof(float)), "alloc beta");
    cuda_check(cudaMemcpy(dba, ba_out.data(), ba_out.size() * sizeof(float), cudaMemcpyHostToDevice),
               "H2D ba");
    cuda_check(cudaMemcpy(da_log, a_mat.data.data(), a_mat.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D a_log");
    cuda_check(cudaMemcpy(ddt, dt_bias.data(), dt_bias.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D dt_bias");
    gpu_gdn_gate(dba, da_log, ddt, (std::int64_t)g.gdn_v_heads, dalpha, dbeta);
    cuda_check(cudaDeviceSynchronize(), "sync gdn_gate");
    cuda_check(cudaMemcpy(alpha.data(), dalpha, alpha.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H alpha");
    cuda_check(cudaMemcpy(beta.data(), dbeta, beta.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H beta");
    cudaFree(dba);
    cudaFree(da_log);
    cudaFree(ddt);
    cudaFree(dalpha);
    cudaFree(dbeta);
  }

  // 4) 每 head：q/k L2 norm -> state 递推 -> gated RMSNorm
  const model::Matrix& ssm_norm_m = need(arch::TensorRole::GdnNorm, "ssm_norm.weight");
  std::vector<float> gated((std::size_t)g.vd);
  const float qk_scale = 1.0f / std::sqrt((float)g.gdn_hd_k);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    const std::uint32_t hk = hv / g.gdn_group;
    std::vector<float> q_h((std::size_t)g.gdn_hd_k), k_h((std::size_t)g.gdn_hd_k);
    for (std::uint32_t d = 0; d < g.gdn_hd_k; ++d) {
      q_h[d] = conv_out[(std::size_t)hk * g.gdn_hd_k + d];
      k_h[d] = conv_out[(std::size_t)g.kd + (std::size_t)hk * g.gdn_hd_k + d];
    }
    // L2 norm（q 用 qk_scale，k 用 1.0）
    {
      float* dq = nullptr;
      float* dk = nullptr;
      cuda_check(cudaMalloc(&dq, q_h.size() * sizeof(float)), "alloc q");
      cuda_check(cudaMalloc(&dk, k_h.size() * sizeof(float)), "alloc k");
      cuda_check(cudaMemcpy(dq, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D q");
      cuda_check(cudaMemcpy(dk, k_h.data(), k_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D k");
      gpu_l2norm_scaled(dq, 1, (std::int64_t)g.gdn_hd_k, 1e-6f, qk_scale);
      gpu_l2norm_scaled(dk, 1, (std::int64_t)g.gdn_hd_k, 1e-6f, 1.0f);
      cuda_check(cudaDeviceSynchronize(), "sync l2norm");
      cuda_check(cudaMemcpy(q_h.data(), dq, q_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H q");
      cuda_check(cudaMemcpy(k_h.data(), dk, k_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H k");
      cudaFree(dq);
      cudaFree(dk);
    }
    const float* v_h = conv_out.data() + 2 * g.kd + (std::size_t)hv * g.gdn_hd_v;
    const float* z_h = qkvz_out.data() + 2 * g.kd + g.vd + (std::size_t)hv * g.gdn_hd_v;
    float* S = st.ssm.data() + (std::size_t)hv * g.gdn_hd_v * g.gdn_hd_k;
    std::vector<float> head_out((std::size_t)g.gdn_hd_v);
    {
      float* dq = nullptr;
      float* dk = nullptr;
      float* dv = nullptr;
      float* dalpha = nullptr;
      float* dbeta = nullptr;
      float* dssm = nullptr;
      float* dout = nullptr;
      cuda_check(cudaMalloc(&dq, q_h.size() * sizeof(float)), "alloc q");
      cuda_check(cudaMalloc(&dk, k_h.size() * sizeof(float)), "alloc k");
      cuda_check(cudaMalloc(&dv, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc v");
      cuda_check(cudaMalloc(&dalpha, sizeof(float)), "alloc alpha");
      cuda_check(cudaMalloc(&dbeta, sizeof(float)), "alloc beta");
      cuda_check(cudaMalloc(&dssm, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float)),
                 "alloc ssm");
      cuda_check(cudaMalloc(&dout, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc out");
      cuda_check(cudaMemcpy(dq, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D q");
      cuda_check(cudaMemcpy(dk, k_h.data(), k_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D k");
      cuda_check(cudaMemcpy(dv, v_h, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D v");
      cuda_check(cudaMemcpy(dalpha, &alpha[hv], sizeof(float), cudaMemcpyHostToDevice),
                 "H2D alpha");
      cuda_check(cudaMemcpy(dbeta, &beta[hv], sizeof(float), cudaMemcpyHostToDevice), "H2D beta");
      cuda_check(cudaMemcpy(dssm, S, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D ssm");
      gpu_gdn_state_step(dq, dk, dv, dalpha, dbeta, dssm, 1, (std::int64_t)g.gdn_hd_v,
                         (std::int64_t)g.gdn_hd_k, dout);
      cuda_check(cudaDeviceSynchronize(), "sync gdn_state");
      cuda_check(cudaMemcpy(head_out.data(), dout, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H head_out");
      cuda_check(cudaMemcpy(S, dssm, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H ssm");
      cudaFree(dq);
      cudaFree(dk);
      cudaFree(dv);
      cudaFree(dalpha);
      cudaFree(dbeta);
      cudaFree(dssm);
      cudaFree(dout);
    }
    // gated RMSNorm：rmsnorm(head_out, ssm_norm) * sigmoid(z)
    std::vector<float> head_norm((std::size_t)g.gdn_hd_v);
    {
      float* dhead = nullptr;
      float* dz = nullptr;
      float* dnorm = nullptr;
      float* dy = nullptr;
      cuda_check(cudaMalloc(&dhead, head_out.size() * sizeof(float)), "alloc head");
      cuda_check(cudaMalloc(&dz, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc z");
      cuda_check(cudaMalloc(&dnorm, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc norm");
      cuda_check(cudaMalloc(&dy, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc y");
      cuda_check(cudaMemcpy(dhead, head_out.data(), head_out.size() * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D head");
      cuda_check(cudaMemcpy(dz, z_h, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D z");
      cuda_check(cudaMemcpy(dnorm, ssm_norm_m.data.data(), (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D norm");
      // gated RMSNorm：gpu_gdn_out_norm 直接完成 rmsnorm(head_out, ssm_norm) * sigmoid(z)。
      gpu_gdn_out_norm(dhead, dz, dnorm, 1, (std::int64_t)g.gdn_hd_v, g.eps, dy);
      cuda_check(cudaDeviceSynchronize(), "sync gdn_out_norm");
      cuda_check(cudaMemcpy(head_norm.data(), dy, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H head_norm");
      cudaFree(dhead);
      cudaFree(dz);
      cudaFree(dnorm);
      cudaFree(dy);
    }
    for (std::uint32_t d = 0; d < g.gdn_hd_v; ++d) {
      gated[(std::size_t)hv * g.gdn_hd_v + d] = head_norm[d];
    }
  }

  // 5) out proj：[hidden, vd] × gated -> out
  const model::Matrix& out_proj = need(arch::TensorRole::GdnOut, "ssm_out.weight");
  gemv_host(out_proj, gated, out);
}

// FullAttn mixer：xn -> out（hidden）。权重布局与 model.cpp full_attn_step 一致。
// n_pos <= qsa_index_topk 或 indexer 关闭时走稠密；否则用 select_indexer_blocks 选块并
// 展开成逐位置遮罩传给 gpu_full_attn（与 model.cpp full_attn_step 的 token_allowed 同构）。
void full_attn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                     std::uint32_t layer, const std::vector<float>& xn, FullState& st,
                     std::uint32_t position, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/true);
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::full_attn_mixer: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };

  // 1) q/k/v 投影。attn_q 行 = 2*q_dim（前半 q、后半 gate，按 head 交错）。
  const model::Matrix& attn_q = need(arch::TensorRole::AttnQ, "attn_q.weight");
  const model::Matrix& attn_k = need(arch::TensorRole::AttnK, "attn_k.weight");
  const model::Matrix& attn_v = need(arch::TensorRole::AttnV, "attn_v.weight");
  std::vector<float> qgate, k_row, v_row;
  gemv_host(attn_q, xn, qgate);
  gemv_host(attn_k, xn, k_row);
  gemv_host(attn_v, xn, v_row);

  // 2) K 头归一 + partial RoPE（split-half NeoX，绝对位置）；V 不归一不旋转。
  const model::Matrix& k_norm_m = need(arch::TensorRole::AttnKNorm, "attn_k_norm.weight");
  std::vector<float> k_hat((std::size_t)g.kv_dim);
  {
    float* dk = nullptr;
    cuda_check(cudaMalloc(&dk, k_hat.size() * sizeof(float)), "alloc k_hat");
    cuda_check(cudaMemcpy(dk, k_row.data(), k_hat.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D k_row");
    // rmsnorm：[n_kv_heads, head_dim] × k_norm（gpu_rmsnorm 期望 device 指针，权重先 H2D）
    float* dkn = nullptr;
    float* dknorm = nullptr;
    cuda_check(cudaMalloc(&dkn, (std::size_t)g.n_kv_heads * g.head_dim * sizeof(float)),
             "alloc k_hat out");
    cuda_check(cudaMalloc(&dknorm, k_norm_m.data.size() * sizeof(float)), "alloc k_norm");
    cuda_check(cudaMemcpy(dknorm, k_norm_m.data.data(), k_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D k_norm");
    gpu_rmsnorm(dk, dknorm, (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim,
              g.eps, dkn);
    cudaFree(dknorm);
    cuda_check(cudaDeviceSynchronize(), "sync k rmsnorm");
    // partial RoPE：只旋转 k（q 传 nullptr 等价于 q_rows=0）
    gpu_rope_partial_neox(nullptr, dkn, 0, (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim,
                        (std::int64_t)g.rotary_dim, g.rope_theta, (std::int64_t)position, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync k rope");
    cuda_check(cudaMemcpy(k_hat.data(), dkn, k_hat.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H k_hat");
    cudaFree(dk);
    cudaFree(dkn);
  }
  // 追加到 KV 缓存
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row.begin(), v_row.end());

  // 3) indexer K 缓存（单 KV 头）：投影 + norm + partial RoPE（旋转宽度 = idx_dim）。
  std::vector<float> q_idx;
  if (g.indexer) {
    const model::Matrix& idx_q_m = need(arch::TensorRole::QsaIndexQ, "indexer.q_proj.weight");
    const model::Matrix& idx_k_m = need(arch::TensorRole::QsaIndexK, "indexer.k_proj.weight");
    const std::string q_norm_name = adapter->tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
    const model::Matrix* idx_qn = w.find(q_norm_name);
    const model::Matrix* idx_kn = w.find(model::indexer_k_norm_name(q_norm_name));
    if (idx_qn == nullptr || idx_kn == nullptr) {
      throw Error(Error::Code::Contract, "fused::full_attn_mixer: missing indexer norm weight",
                  "layer=" + std::to_string(layer));
    }
    q_idx.clear();
    std::vector<float> k_idx;
    gemv_host(idx_q_m, xn, q_idx);
    gemv_host(idx_k_m, xn, k_idx);
    // q_idx 每 head 归一 + rope；k_idx 整体归一 + rope。用 GPU 算子。
    float* dq = nullptr;
    float* dkk = nullptr;
    cuda_check(cudaMalloc(&dq, q_idx.size() * sizeof(float)), "alloc q_idx");
    cuda_check(cudaMalloc(&dkk, k_idx.size() * sizeof(float)), "alloc k_idx");
    cuda_check(cudaMemcpy(dq, q_idx.data(), q_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D q_idx");
    cuda_check(cudaMemcpy(dkk, k_idx.data(), k_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D k_idx");
    // q：[idx_heads, idx_dim] × idx_q_norm，然后 rope（rotary_dim = idx_dim，全旋转）
    // gpu_rmsnorm 期望 device 指针，权重先 H2D
    float* dqn_w = nullptr;
    float* dkn_w = nullptr;
    cuda_check(cudaMalloc(&dqn_w, idx_qn->data.size() * sizeof(float)), "alloc idx_q_norm");
    cuda_check(cudaMalloc(&dkn_w, idx_kn->data.size() * sizeof(float)), "alloc idx_k_norm");
    cuda_check(cudaMemcpy(dqn_w, idx_qn->data.data(), idx_qn->data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D idx_q_norm");
    cuda_check(cudaMemcpy(dkn_w, idx_kn->data.data(), idx_kn->data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D idx_k_norm");
    gpu_rmsnorm(dq, dqn_w, (std::int64_t)g.idx_heads, (std::int64_t)g.idx_dim,
              g.eps, dq);
    gpu_rope_partial_neox(dq, nullptr, (std::int64_t)g.idx_heads, 0, (std::int64_t)g.idx_dim,
                        (std::int64_t)g.idx_dim, g.rope_theta, (std::int64_t)position, nullptr);
    // k：[1, idx_dim] × idx_k_norm，然后 rope
    gpu_rmsnorm(dkk, dkn_w, 1, (std::int64_t)g.idx_dim, g.eps, dkk);
    gpu_rope_partial_neox(nullptr, dkk, 0, 1, (std::int64_t)g.idx_dim, (std::int64_t)g.idx_dim,
                        g.rope_theta, (std::int64_t)position, nullptr);
    cudaFree(dqn_w);
    cudaFree(dkn_w);
    cuda_check(cudaDeviceSynchronize(), "sync indexer norm+rope");
    cuda_check(cudaMemcpy(q_idx.data(), dq, q_idx.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H q_idx");
    cuda_check(cudaMemcpy(k_idx.data(), dkk, k_idx.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H k_idx");
    cudaFree(dq);
    cudaFree(dkk);
    st.indexer_keys.insert(st.indexer_keys.end(), k_idx.begin(), k_idx.end());
  }

  // 4) 注意力。gpu_full_attn 支持可选的逐位置遮罩（pos_mask）：
  //    n_pos > qsa_index_topk 且启用 indexer 时走 QSA 稀疏路径（select_indexer_blocks
  //    选块 -> 展开成遮罩）；否则稠密（mask = null）。
  const std::uint32_t n_pos = position + 1;
  const bool sparse = g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk;
  std::vector<std::uint8_t> pos_mask;
  if (sparse) {
    const std::vector<std::uint32_t> selected = select_indexer_blocks(
        q_idx, st.indexer_keys.data(), n_pos, position, g.idx_heads, g.idx_dim, g.idx_compress,
        g.idx_budget_blocks);
    pos_mask.assign(n_pos, 0);
    for (std::uint32_t b : selected) {
      const std::uint32_t begin = b * g.idx_compress;
      const std::uint32_t end = std::min((b + 1) * g.idx_compress, n_pos);
      for (std::uint32_t pos = begin; pos < end; ++pos) pos_mask[pos] = 1;
    }
  }
  // q：[n_heads, head_dim]，每 head 归一 + rope
  const model::Matrix& q_norm_m = need(arch::TensorRole::AttnQNorm, "attn_q_norm.weight");
  std::vector<float> q_hat((std::size_t)g.q_dim);
  std::vector<float> gate_compact((std::size_t)g.q_dim);
  {
    float* dq = nullptr;
    cuda_check(cudaMalloc(&dq, qgate.size() * sizeof(float)), "alloc qgate");
    cuda_check(cudaMemcpy(dq, qgate.data(), qgate.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D qgate");
    // q 半区：[n_heads, head_dim]（前半），归一 + rope
    float* dqn = nullptr;
    cuda_check(cudaMalloc(&dqn, (std::size_t)g.q_dim * sizeof(float)), "alloc q_hat");
    // qgate 布局 [n_heads, 2*head_dim]：前半 head_dim 是 q，后半是 gate。
    // gpu_rmsnorm 需要连续 [n_heads, head_dim]，但 qgate 是交错的，先抽取到紧凑缓冲。
    std::vector<float> q_raw((std::size_t)g.q_dim);
    for (std::uint32_t h = 0; h < g.n_heads; ++h) {
      for (std::uint32_t d = 0; d < g.head_dim; ++d) {
        q_raw[(std::size_t)h * g.head_dim + d] =
            qgate[(std::size_t)h * 2 * g.head_dim + d];
        gate_compact[(std::size_t)h * g.head_dim + d] =
            qgate[(std::size_t)h * 2 * g.head_dim + g.head_dim + d];
      }
    }
    float* dqr = nullptr;
    cuda_check(cudaMalloc(&dqr, q_raw.size() * sizeof(float)), "alloc q_raw");
    cuda_check(cudaMemcpy(dqr, q_raw.data(), q_raw.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D q_raw");
    // gpu_rmsnorm 期望 device 指针，q_norm 权重先 H2D
    float* dqn_w = nullptr;
    cuda_check(cudaMalloc(&dqn_w, q_norm_m.data.size() * sizeof(float)), "alloc q_norm");
    cuda_check(cudaMemcpy(dqn_w, q_norm_m.data.data(), q_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D q_norm");
    gpu_rmsnorm(dqr, dqn_w, (std::int64_t)g.n_heads, (std::int64_t)g.head_dim,
              g.eps, dqn);
    cudaFree(dqn_w);
    gpu_rope_partial_neox(dqn, nullptr, (std::int64_t)g.n_heads, 0, (std::int64_t)g.head_dim,
                        (std::int64_t)g.rotary_dim, g.rope_theta, (std::int64_t)position, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync q norm+rope");
    cuda_check(cudaMemcpy(q_hat.data(), dqn, q_hat.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H q_hat");
    cudaFree(dq);
    cudaFree(dqr);
    cudaFree(dqn);
  }

  // KV 缓存上传（每步追加后全量上传；正确性优先，不做增量）。
  float* dkeys = nullptr;
  float* dvalues = nullptr;
  float* dq_hat = nullptr;
  float* dgate = nullptr;
  float* dcombined = nullptr;
  float* dy = nullptr;
  const std::size_t keys_bytes = st.keys.size() * sizeof(float);
  const std::size_t values_bytes = st.values.size() * sizeof(float);
  cuda_check(cudaMalloc(&dkeys, keys_bytes), "alloc keys");
  cuda_check(cudaMalloc(&dvalues, values_bytes), "alloc values");
  cuda_check(cudaMalloc(&dq_hat, q_hat.size() * sizeof(float)), "alloc q_hat");
  cuda_check(cudaMalloc(&dgate, gate_compact.size() * sizeof(float)), "alloc gate");
  cuda_check(cudaMalloc(&dcombined, (std::size_t)g.q_dim * sizeof(float)), "alloc combined");
  cuda_check(cudaMalloc(&dy, (std::size_t)g.q_dim * sizeof(float)), "alloc y");
  cuda_check(cudaMemcpy(dkeys, st.keys.data(), keys_bytes, cudaMemcpyHostToDevice), "H2D keys");
  cuda_check(cudaMemcpy(dvalues, st.values.data(), values_bytes, cudaMemcpyHostToDevice),
           "H2D values");
  cuda_check(cudaMemcpy(dq_hat, q_hat.data(), q_hat.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D q_hat");
  cuda_check(cudaMemcpy(dgate, gate_compact.data(), gate_compact.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
           "H2D gate");
  // gpu_full_attn：out = 注意力加权，y = out * sigmoid(gate)。稀疏时传 pos_mask。
  float* dmask = nullptr;
  if (!pos_mask.empty()) {
    cuda_check(cudaMalloc(&dmask, pos_mask.size()), "alloc pos_mask");
    cuda_check(cudaMemcpy(dmask, pos_mask.data(), pos_mask.size(), cudaMemcpyHostToDevice),
               "H2D pos_mask");
  }
  gpu_full_attn(dq_hat, dkeys, dvalues, (std::int64_t)n_pos, (std::int64_t)g.n_heads,
              (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim, dcombined, dgate, dy,
              dmask ? reinterpret_cast<const unsigned char*>(dmask) : nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync full_attn");
  std::vector<float> combined_y((std::size_t)g.q_dim);
  cuda_check(cudaMemcpy(combined_y.data(), dy, combined_y.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
           "D2H combined");
  cudaFree(dkeys);
  cudaFree(dvalues);
  cudaFree(dq_hat);
  cudaFree(dgate);
  cudaFree(dcombined);
  cudaFree(dy);
  if (dmask) cudaFree(dmask);

  // 5) out proj：[hidden, q_dim] × combined -> out
  const model::Matrix& attn_o = need(arch::TensorRole::AttnO, "attn_o.weight");
  gemv_host(attn_o, combined_y, out);
}

// ---------------------------------------------------------------------------
// CPU 参考 mixer（照抄 model.cpp gdn_step / full_attn_step 逻辑，用 ops.cpp 的 CPU 算子）。
// 用于与 fused::*_mixer（GPU 路径）逐元素对拍。CpuReferenceModel 只暴露整模型 forward，
// 无单层 step 接口；gdn_step/full_attn_step 在匿名 namespace 内不可见，故在此重建 CPU 参考。
// 这是**同源转录参考**，不是 CpuReferenceModel 本体；其语义正确性由 M2-1 的
// tests/model/test_real_weights.cpp 独立验证。
// ---------------------------------------------------------------------------
void cpu_gdn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                   std::uint32_t layer, const std::vector<float>& xn, GdnState& st,
                   std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/false);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "cpu_gdn_mixer: missing weight");
    return *m;
  };
  const auto matvec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint32_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      for (std::uint32_t c = 0; c < m.cols; ++c) acc += m.at(r, c) * x[c];
      y[r] = acc;
    }
    return y;
  };

  const model::Matrix& qkvz = need(arch::TensorRole::GdnQkv);
  const std::vector<float> qkvz_out = matvec(qkvz, xn.data());

  // conv1d（taps 最旧->最新，fused SiLU）
  const model::Matrix& conv_w = need(arch::TensorRole::GdnConvW);
  std::vector<float> conv_b;
  const bool has_bias =
      [&]() {
        if (const model::Matrix* cb = w.find(adapter->tensor_name(p, layer, arch::TensorRole::GdnConvB))) {
          conv_b.assign(cb->data.begin(), cb->data.end());
          return true;
        }
        return false;
      }();
  const std::uint32_t K = g.conv_k;
  std::vector<float> cur((std::size_t)g.conv_ch);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) cur[c] = qkvz_out[c];
  std::vector<float> conv_out((std::size_t)g.conv_ch, 0.0f);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
    const float* wr = conv_w.row(c);
    float acc = has_bias ? conv_b[c] : 0.0f;
    for (std::uint32_t j = 0; j < K; ++j) {
      const float xval = (j + 1 < K) ? st.conv_hist[(std::size_t)j * g.conv_ch + c] : cur[c];
      acc += wr[j] * xval;
    }
    conv_out[c] = model::silu_cpu(acc);
  }
  if (K > 1) {
    std::move(st.conv_hist.begin() + g.conv_ch, st.conv_hist.end(), st.conv_hist.begin());
    std::copy(cur.begin(), cur.end(), st.conv_hist.end() - g.conv_ch);
  }

  // beta/alpha 门控
  const model::Matrix& ba = need(arch::TensorRole::GdnDown);
  const std::vector<float> ba_out = matvec(ba, xn.data());
  const model::Matrix& a_mat = need(arch::TensorRole::GdnAlog);
  const float* a_log = a_mat.data.data();
  std::vector<float> dt_bias((std::size_t)g.gdn_v_heads, 0.0f);
  if (const model::Matrix* dtb = w.find(model::layer_dt_bias_name(prefix))) {
    for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) dt_bias[hv] = dtb->at(0, hv);
  }
  std::vector<float> alpha_decay((std::size_t)g.gdn_v_heads, 0.0f);
  std::vector<float> beta_val((std::size_t)g.gdn_v_heads, 0.0f);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    beta_val[hv] = model::sigmoid_cpu(ba_out[hv]);
    const float alpha_logit = ba_out[g.gdn_v_heads + hv] + dt_bias[hv];
    const float log_g = -std::exp(a_log[hv]) * model::softplus_cpu(alpha_logit);
    alpha_decay[hv] = std::exp(log_g);
  }

  const model::Matrix& ssm_norm_m = need(arch::TensorRole::GdnNorm);
  const float* ssm_norm = ssm_norm_m.data.data();
  const std::uint64_t conv_base_v = 2ull * g.kd;
  const std::uint64_t gate_base = 2ull * g.kd + g.vd;
  const float qk_scale = 1.0f / std::sqrt((float)g.gdn_hd_k);
  const float l2_eps = 1.0e-6f;
  std::vector<float> gated((std::size_t)g.vd, 0.0f);
  std::vector<float> q_h((std::size_t)g.gdn_hd_k);
  std::vector<float> k_h((std::size_t)g.gdn_hd_k);
  std::vector<float> head_out((std::size_t)g.gdn_hd_v);
  std::vector<float> head_norm((std::size_t)g.gdn_hd_v);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    const std::uint32_t hk = hv / g.gdn_group;
    for (std::uint32_t d = 0; d < g.gdn_hd_k; ++d) {
      q_h[d] = conv_out[(std::size_t)hk * g.gdn_hd_k + d];
      k_h[d] = conv_out[(std::size_t)g.kd + (std::size_t)hk * g.gdn_hd_k + d];
    }
    model::l2norm_scaled_cpu(q_h.data(), g.gdn_hd_k, l2_eps, qk_scale);
    model::l2norm_scaled_cpu(k_h.data(), g.gdn_hd_k, l2_eps, 1.0f);
    const float* v_h = conv_out.data() + conv_base_v + (std::size_t)hv * g.gdn_hd_v;
    const float* z_h = qkvz_out.data() + gate_base + (std::size_t)hv * g.gdn_hd_v;
    float* S = st.ssm.data() + (std::size_t)hv * g.gdn_hd_v * g.gdn_hd_k;
    const float alpha = alpha_decay[hv];
    const float beta = beta_val[hv];
    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      float* row = S + (std::size_t)dv * g.gdn_hd_k;
      float pred = 0.0f;
      for (std::uint32_t dk = 0; dk < g.gdn_hd_k; ++dk) pred += row[dk] * k_h[dk];
      const float delta = beta * (v_h[dv] - alpha * pred);
      float o = 0.0f;
      for (std::uint32_t dk = 0; dk < g.gdn_hd_k; ++dk) {
        row[dk] = alpha * row[dk] + delta * k_h[dk];
        o += row[dk] * q_h[dk];
      }
      head_out[dv] = o;
    }
    model::rmsnorm_cpu(head_out.data(), ssm_norm, g.gdn_hd_v, g.eps, head_norm.data());
    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      gated[(std::size_t)hv * g.gdn_hd_v + dv] = head_norm[dv] * model::sigmoid_cpu(z_h[dv]);
    }
  }

  const model::Matrix& out_proj = need(arch::TensorRole::GdnOut);
  out.assign((std::size_t)out_proj.rows, 0.0f);
  for (std::uint32_t r = 0; r < out_proj.rows; ++r) {
    float acc = 0.0f;
    for (std::uint32_t c = 0; c < out_proj.cols; ++c) acc += out_proj.at(r, c) * gated[c];
    out[r] = acc;
  }
}

// CPU FullAttn mixer（照抄 model.cpp full_attn_step；稠密与 QSA 稀疏两条路径都覆盖，
// 稀疏条件与 token_allowed 同构）。
void cpu_full_attn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                         std::uint32_t layer, const std::vector<float>& xn, FullState& st,
                         std::uint32_t position, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "cpu_full_attn_mixer: missing weight");
    return *m;
  };
  const auto matvec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint32_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      for (std::uint32_t c = 0; c < m.cols; ++c) acc += m.at(r, c) * x[c];
      y[r] = acc;
    }
    return y;
  };

  const model::Matrix& attn_q = need(arch::TensorRole::AttnQ);
  const model::Matrix& attn_k = need(arch::TensorRole::AttnK);
  const model::Matrix& attn_v = need(arch::TensorRole::AttnV);
  const std::vector<float> qgate = matvec(attn_q, xn.data());
  const std::vector<float> k_row = matvec(attn_k, xn.data());
  const std::vector<float> v_row = matvec(attn_v, xn.data());

  const model::Matrix& q_norm_m = need(arch::TensorRole::AttnQNorm);
  const model::Matrix& k_norm_m = need(arch::TensorRole::AttnKNorm);
  const float* q_norm = q_norm_m.data.data();
  const float* k_norm = k_norm_m.data.data();

  std::vector<float> k_hat((std::size_t)g.kv_dim);
  for (std::uint32_t kh = 0; kh < g.n_kv_heads; ++kh) {
    float* dst = k_hat.data() + (std::size_t)kh * g.head_dim;
    const float* src = k_row.data() + (std::size_t)kh * g.head_dim;
    model::rmsnorm_cpu(src, k_norm, g.head_dim, g.eps, dst);
    model::rope_partial_neox_cpu(dst, g.head_dim, g.rotary_dim, g.rope_theta, position);
  }
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row.begin(), v_row.end());

  // indexer q/k 缓存（与 GPU 路径同一份投影/norm/rope 结果）；只在稀疏选择时用到。
  std::vector<float> q_idx;
  if (g.indexer) {
    const model::Matrix& idx_q_m = need(arch::TensorRole::QsaIndexQ);
    const model::Matrix& idx_k_m = need(arch::TensorRole::QsaIndexK);
    const std::string q_norm_name = adapter->tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
    const model::Matrix* idx_qn = w.find(q_norm_name);
    const model::Matrix* idx_kn = w.find(model::indexer_k_norm_name(q_norm_name));
    if (idx_qn == nullptr || idx_kn == nullptr) {
      throw Error(Error::Code::Contract, "cpu_full_attn_mixer: missing indexer norm weight");
    }
    q_idx = matvec(idx_q_m, xn.data());
    std::vector<float> k_idx = matvec(idx_k_m, xn.data());
    for (std::uint32_t h = 0; h < g.idx_heads; ++h) {
      model::rmsnorm_cpu(q_idx.data() + (std::size_t)h * g.idx_dim, idx_qn->data.data(),
                         g.idx_dim, g.eps, q_idx.data() + (std::size_t)h * g.idx_dim);
      model::rope_partial_neox_cpu(q_idx.data() + (std::size_t)h * g.idx_dim, g.idx_dim, g.idx_dim,
                                   g.rope_theta, position);
    }
    model::rmsnorm_cpu(k_idx.data(), idx_kn->data.data(), g.idx_dim, g.eps, k_idx.data());
    model::rope_partial_neox_cpu(k_idx.data(), g.idx_dim, g.idx_dim, g.rope_theta, position);
    st.indexer_keys.insert(st.indexer_keys.end(), k_idx.begin(), k_idx.end());
  }

  const std::uint32_t n_pos = position + 1;
  // QSA 稀疏条件与 model.cpp:357 一致；token_allowed 与 model.cpp:364-370 同构。
  const bool sparse = g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk;
  std::vector<std::uint8_t> allowed(n_pos, 1);
  if (sparse) {
    std::fill(allowed.begin(), allowed.end(), 0);
    const std::vector<std::uint32_t> selected = select_indexer_blocks(
        q_idx, st.indexer_keys.data(), n_pos, position, g.idx_heads, g.idx_dim, g.idx_compress,
        g.idx_budget_blocks);
    for (std::uint32_t b : selected) {
      const std::uint32_t begin = b * g.idx_compress;
      const std::uint32_t end = std::min((b + 1) * g.idx_compress, n_pos);
      for (std::uint32_t pos = begin; pos < end; ++pos) allowed[pos] = 1;
    }
  }
  const float inv_sqrt_hd = 1.0f / std::sqrt((float)g.head_dim);
  std::vector<float> combined((std::size_t)g.q_dim, 0.0f);
  std::vector<float> q_head((std::size_t)g.head_dim);
  // 每个 head 独立的作用域 scores，避免跨 head 残留（未打分位置读到的必须是本 head 的值）。
  for (std::uint32_t h = 0; h < g.n_heads; ++h) {
    std::vector<float> scores((std::size_t)n_pos, 0.0f);
    const float* gate = qgate.data() + (std::size_t)h * 2 * g.head_dim + g.head_dim;
    const float* q_raw = qgate.data() + (std::size_t)h * 2 * g.head_dim;
    model::rmsnorm_cpu(q_raw, q_norm, g.head_dim, g.eps, q_head.data());
    model::rope_partial_neox_cpu(q_head.data(), g.head_dim, g.rotary_dim, g.rope_theta, position);
    const std::uint32_t kh = h / g.gqa_ratio;
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      const float* kk = st.keys.data() + (std::size_t)pos * g.kv_dim + (std::size_t)kh * g.head_dim;
      float s = 0.0f;
      for (std::uint32_t d = 0; d < g.head_dim; ++d) s += q_head[d] * kk[d];
      s *= inv_sqrt_hd;
      scores[pos] = s;
      max_score = std::max(max_score, s);
    }
    float denom = 0.0f;
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      scores[pos] = std::exp(scores[pos] - max_score);
      denom += scores[pos];
    }
    float* dst = combined.data() + (std::size_t)h * g.head_dim;
    // scores[] 在打分循环里对 allowed 的位置才赋值，未打分的位置保持 0（不是 -inf）；
    // 第二个循环用同一 allowed 过滤，因此不会被读到。
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      const float prob = scores[pos] / denom;
      if (!(prob > 0.0f)) continue;
      const float* vv = st.values.data() + (std::size_t)pos * g.kv_dim + (std::size_t)kh * g.head_dim;
      for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] += prob * vv[d];
    }
    for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] *= model::sigmoid_cpu(gate[d]);
  }

  const model::Matrix& attn_o = need(arch::TensorRole::AttnO);
  out.assign((std::size_t)attn_o.rows, 0.0f);
  for (std::uint32_t r = 0; r < attn_o.rows; ++r) {
    float acc = 0.0f;
    for (std::uint32_t c = 0; c < attn_o.cols; ++c) acc += attn_o.at(r, c) * combined[c];
    out[r] = acc;
  }
}


// ---------------------------------------------------------------------------
// MoE FFN：路由（GPU）+ 专家 SwiGLU 加权和 + shared expert（GPU）。
// 语义对齐 model.cpp moe_step:455-545。专家权重是 per-expert 堆叠的大矩阵
// （gate_exps/up_exps 行 = n_experts*intermediate，down_exps 行 = n_experts*hidden），
// 这里用既有 gemv_f32 走 host 往返（正确性优先；量化权重路径见 M3 的 gemv_quant/mmvq）。
// ---------------------------------------------------------------------------

/// 单个 expert 的 SwiGLU：prod[i] = silu(gate_row_i · xn) * up_row_i · xn，
/// 再 y[o] = Σ_i down_row_oi * prod[i]。与 model.cpp:487-505 的累加顺序一致。
void moe_expert_ffn(const model::Matrix& gate_exps, const model::Matrix& up_exps,
                    const model::Matrix& down_exps, std::uint64_t expert, std::uint32_t exp_w,
                    std::uint32_t hidden, const std::vector<float>& xn, std::vector<float>& y) {
  y.assign(hidden, 0.0f);
  std::vector<float> prod(exp_w, 0.0f);
  for (std::uint32_t i = 0; i < exp_w; ++i) {
    const float* gr = gate_exps.row((expert * exp_w + i));
    const float* ur = up_exps.row((expert * exp_w + i));
    float ga = 0.0f;
    for (std::uint64_t c = 0; c < hidden; ++c) ga += gr[c] * xn[c];
    float ua = 0.0f;
    for (std::uint64_t c = 0; c < hidden; ++c) ua += ur[c] * xn[c];
    prod[i] = model::silu_cpu(ga) * ua;
  }
  for (std::uint64_t o = 0; o < hidden; ++o) {
    const float* dr = down_exps.row(expert * hidden + o);
    float acc = 0.0f;
    for (std::uint32_t i = 0; i < exp_w; ++i) acc += dr[i] * prod[i];
    y[(std::size_t)o] = acc;
  }
}

/// MoE 前向：xn -> out。GPU 路径 = gpu_moe_route 选路由 + moe_expert_ffn 聚合 +
/// shared expert（sigmoid gate）。CPU 参考 = fused::cpu_moe_step（同源转录）。
void moe_ffn(const LayerGeom& g, const WeightTable& w, const arch::Profile& p, std::uint32_t layer,
             const std::vector<float>& xn, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const arch::MoeDesc& moe = p.moe;
  const std::string router_name = adapter->tensor_name(p, layer, arch::TensorRole::MoeGate);
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::moe_ffn: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  // 按张量名查（专家 up / shared router gate 没有独立 TensorRole，是兄弟张量，
  // 名字派生见 geom.hpp::moe_up_exps_name / shared_router_gate_name）。
  const auto need_name = [&](const std::string& name, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(name);
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::moe_ffn: missing weight ") + what +
                                             " (" + name + ")",
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  const model::Matrix& router = need(arch::TensorRole::MoeGate, "ffn_gate.weight");
  if (router.rows != moe.n_experts) {
    throw Error(Error::Code::Contract, "fused::moe_ffn: router rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::vector<float> logits = [&]() {
    std::vector<float> y((std::size_t)router.rows);
    gemv_host(router, xn, y);
    return y;
  }();

  // 路由：GPU kernel。sel_expert/sel_weight 容量 top_k；实际写出数量由 kernel 决定。
  const std::uint32_t top_k = moe.experts_per_token;
  std::vector<std::int32_t> g_expert(top_k, -1);
  std::vector<float> g_weight(top_k, 0.0f);
  {
    float* dlogits = nullptr;
    std::int32_t* d_expert = nullptr;
    float* d_weight = nullptr;
    cuda_check(cudaMalloc(&dlogits, logits.size() * sizeof(float)), "moe alloc logits");
    cuda_check(cudaMalloc(&d_expert, (std::size_t)top_k * sizeof(std::int32_t)), "moe alloc expert");
    cuda_check(cudaMalloc(&d_weight, (std::size_t)top_k * sizeof(float)), "moe alloc weight");
    cuda_check(cudaMemcpy(dlogits, logits.data(), logits.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "moe H2D logits");
    gpu_moe_route(dlogits, (std::int64_t)moe.n_experts, (std::int64_t)top_k,
                  moe.score_function == "sigmoid", (std::int64_t)moe.n_group,
                  (std::int64_t)moe.topk_group, moe.renormalize, d_expert, d_weight);
    cuda_check(cudaDeviceSynchronize(), "moe sync route");
    cuda_check(cudaMemcpy(g_expert.data(), d_expert, (std::size_t)top_k * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost),
               "moe D2H expert");
    cuda_check(cudaMemcpy(g_weight.data(), d_weight, (std::size_t)top_k * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "moe D2H weight");
    cudaFree(dlogits);
    cudaFree(d_expert);
    cudaFree(d_weight);
  }

  const std::string gate_exps_name =
      adapter->tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const model::Matrix& gate_exps = need(arch::TensorRole::MoeExpGateUp, "ffn_exps.gate");
  const model::Matrix& up_exps = need_name(model::moe_up_exps_name(gate_exps_name), "ffn_exps.up");
  const model::Matrix& down_exps = need(arch::TensorRole::MoeExpDown, "ffn_exps.down");
  if (gate_exps.rows != up_exps.rows || gate_exps.rows % moe.n_experts != 0) {
    throw Error(Error::Code::Contract, "fused::moe_ffn: expert stack shape mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::uint32_t exp_w = (std::uint32_t)(gate_exps.rows / moe.n_experts);

  out.assign((std::size_t)g.hidden, 0.0f);
  std::vector<float> y_e;
  for (std::size_t i = 0; i < g_expert.size(); ++i) {
    if (g_expert[i] < 0) continue;  // kernel 未写出的槽位
    moe_expert_ffn(gate_exps, up_exps, down_exps, (std::uint64_t)g_expert[i], exp_w, g.hidden, xn,
                   y_e);
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += g_weight[i] * y_e[(std::size_t)o];
    }
  }

  // shared expert：gate = sigmoid(score_row · xn)，输出按该 gate 加权累加。
  if (moe.shared_experts > 0) {
    const model::Matrix& shared_router =
        need_name(model::shared_router_gate_name(router_name), "ffn_shared_gate router");
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c) score += shared_router.at(0, c) * xn[(std::size_t)c];
    const float shared_gate = model::sigmoid_cpu(score);
    const model::Matrix& s_gate = need(arch::TensorRole::MoeSharedGate, "ffn_shared.gate");
    const model::Matrix& s_up = need(arch::TensorRole::MoeSharedUp, "ffn_shared.up");
    const model::Matrix& s_down = need(arch::TensorRole::MoeSharedDown, "ffn_shared.down");
    if (s_gate.rows == 0 || s_up.rows != s_gate.rows) {
      throw Error(Error::Code::Contract, "fused::moe_ffn: shared expert shape mismatch",
                  "layer=" + std::to_string(layer));
    }
    const std::uint32_t sw = (std::uint32_t)s_gate.rows;
    std::vector<float> sg, su;
    gemv_host(s_gate, xn, sg);
    gemv_host(s_up, xn, su);
    std::vector<float> sp(sw, 0.0f);
    for (std::uint32_t i = 0; i < sw; ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
    std::vector<float> sh_out;
    gemv_host(s_down, sp, sh_out);
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += shared_gate * sh_out[(std::size_t)o];
    }
  }
}


// ---------------------------------------------------------------------------
// CPU MoE 参考（同源转录，照抄 model.cpp moe_step:455-545）。
// 与 fused::moe_ffn 对拍：路由用 compute_moe_route（ops.cpp），专家聚合与 shared
// expert 用与 model.cpp 相同的顺序求和。
// ---------------------------------------------------------------------------
void cpu_moe_step(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                  std::uint32_t layer, const std::vector<float>& xn, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const arch::MoeDesc& moe = p.moe;
  const std::string router_name = adapter->tensor_name(p, layer, arch::TensorRole::MoeGate);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "fused::cpu_moe_step: missing weight");
    return *m;
  };
  const auto need_name = [&](const std::string& name) -> const model::Matrix& {
    const model::Matrix* m = w.find(name);
    if (m == nullptr) throw Error(Error::Code::Contract, "fused::cpu_moe_step: missing weight");
    return *m;
  };
  const auto matvec_vec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint64_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      const float* row = m.row(r);
      for (std::uint64_t c = 0; c < m.cols; ++c) acc += row[c] * x[c];
      y[(std::size_t)r] = acc;
    }
    return y;
  };

  const model::Matrix& router = need(arch::TensorRole::MoeGate);
  const std::vector<float> router_logits = matvec_vec(router, xn.data());
  const std::vector<MoeRouteEntry> route = compute_moe_route(moe, router_logits);

  const std::string gate_exps_name =
      adapter->tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const model::Matrix& gate_exps = need(arch::TensorRole::MoeExpGateUp);
  const model::Matrix& up_exps = need_name(model::moe_up_exps_name(gate_exps_name));
  const model::Matrix& down_exps = need(arch::TensorRole::MoeExpDown);
  const std::uint32_t exp_w = (std::uint32_t)(gate_exps.rows / moe.n_experts);

  out.assign((std::size_t)g.hidden, 0.0f);
  std::vector<float> prod(exp_w, 0.0f);
  std::vector<float> y_e((std::size_t)g.hidden, 0.0f);
  for (const MoeRouteEntry& entry : route) {
    const std::uint64_t e = entry.expert;
    const float* g_base = gate_exps.row(e * exp_w);
    const float* u_base = up_exps.row(e * exp_w);
    for (std::uint32_t i = 0; i < exp_w; ++i) {
      const float* gr = g_base + (std::size_t)i * g.hidden;
      const float* ur = u_base + (std::size_t)i * g.hidden;
      float ga = 0.0f;
      float ua = 0.0f;
      for (std::uint64_t c = 0; c < g.hidden; ++c) {
        ga += gr[c] * xn[(std::size_t)c];
        ua += ur[c] * xn[(std::size_t)c];
      }
      prod[i] = model::silu_cpu(ga) * ua;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      const float* dr = down_exps.row(e * g.hidden + o);
      float acc = 0.0f;
      for (std::uint32_t i = 0; i < exp_w; ++i) acc += dr[i] * prod[i];
      y_e[(std::size_t)o] = acc;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += entry.weight * y_e[(std::size_t)o];
    }
  }

  if (moe.shared_experts > 0) {
    const model::Matrix& shared_router = need_name(model::shared_router_gate_name(router_name));
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c) {
      score += shared_router.at(0, c) * xn[(std::size_t)c];
    }
    const float shared_gate = model::sigmoid_cpu(score);
    const model::Matrix& s_gate = need(arch::TensorRole::MoeSharedGate);
    const model::Matrix& s_up = need(arch::TensorRole::MoeSharedUp);
    const model::Matrix& s_down = need(arch::TensorRole::MoeSharedDown);
    const std::uint32_t sw = (std::uint32_t)s_gate.rows;
    const std::vector<float> sg = matvec_vec(s_gate, xn.data());
    const std::vector<float> su = matvec_vec(s_up, xn.data());
    std::vector<float> sp(sw, 0.0f);
    for (std::uint32_t i = 0; i < sw; ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
    std::vector<float> sh_out((std::size_t)g.hidden, 0.0f);
    for (std::uint64_t o = 0; o < s_down.rows; ++o) {
      const float* dr = s_down.row(o);
      float acc = 0.0f;
      for (std::uint32_t i = 0; i < sw; ++i) acc += dr[i] * sp[i];
      sh_out[(std::size_t)o] = acc;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += shared_gate * sh_out[(std::size_t)o];
    }
  }
}

}  // namespace fused

}  // namespace

// ---------------------------------------------------------------------------
// 9) 真实 bundle 单层 GPU gate（任务项 3）
//
// 用 GgufWeightTable（只读，单窗口缓存，峰值 RSS ≤ 8 GB）流式读取真实
// layer 0（GDN）与 layer 3（FullAttn+QSA）的权重，GPU 算子路径 vs 同源转录 CPU
// 参考对拍。**不改 src/model/**；PLE 表查不在本任务范围（由 T-4 w-kvple2 负责）。
// bundle 缺失或 PT10_REAL_WEIGHTS 未设置 → exit 77（SKIP，对齐 CMake SKIP_RETURN_CODE 77）。
// ---------------------------------------------------------------------------

/// 从全量 Profile 派生只含单层的 mini Profile（与 tests/model/test_real_weights.cpp 同构）。
arch::Profile mini_profile_of(const arch::Profile& full, std::uint32_t layer) {
  arch::Profile p = full;
  p.n_layers = 1;
  p.layer_kinds.assign(1, full.layer_kinds.at(layer));
  p.layer_has_ple.assign(1, full.layer_has_ple.at(layer));
  return p;
}

/// 单层窗口 WeightTable：把 mini 的层索引 0 映射到真实层 L 的张量名。
class LayerWindowTable final : public WeightTable {
 public:
  LayerWindowTable(const model::GgufWeightTable& inner, std::uint32_t real_layer)
      : inner_(inner), real_layer_(real_layer) {}

  const model::Matrix* find(std::string_view tensor_name) const override {
    if (tensor_name.size() >= 6 && tensor_name.compare(0, 6, "blk.0.") == 0) {
      const std::string mapped =
          "blk." + std::to_string(real_layer_) + "." + std::string(tensor_name.substr(6));
      return inner_.find(mapped);
    }
    return inner_.find(tensor_name);
  }

 private:
  const model::GgufWeightTable& inner_;
  std::uint32_t real_layer_;
};

std::string real_manifest_path() {
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
}

/// 返回 true = 本轮跳过（bundle 缺失或环境变量未设置），false = 已实际执行。
/// 不自己 std::exit：跳过不能掩盖前面合成路径已经发生的失败，退出码由 main 统一决定。
bool test_real_weights_gate() {
  const std::string path = real_manifest_path();
  if (!std::filesystem::exists(path)) {
    std::printf("[real-gate] SKIP: manifest not found: %s\n", path.c_str());
    return true;
  }
  if (!std::getenv("PT10_REAL_WEIGHTS")) {
    std::printf("[real-gate] SKIP: PT10_REAL_WEIGHTS not set (real-weight gate is expensive; "
                "set to 1 to run)\n");
    return true;
  }

  std::printf("[real-gate] manifest: %s\n", path.c_str());
  model::GgufWeightTable wt(path);
  const arch::Profile& full = wt.profile();
  std::printf("[real-gate] kind=%s n_layers=%u hidden=%u vocab=%u hc=%u/%u\n",
              to_string(full.kind).c_str(), full.n_layers, full.hidden, full.vocab, full.hc_count,
              full.hc_lowrank);
  CHECK(full.layer_kinds.at(0) == arch::LayerKind::LinearAttn,
        "real layer 0 should be LinearAttn (GDN)");
  CHECK(full.layer_kinds.at(3) == arch::LayerKind::FullAttn,
        "real layer 3 should be FullAttn (QSA)");

  // 输入 xn：随机但确定（不依赖权重）。真实 HC 存在时 mixer 的输入是 hidden 宽。
  const std::uint32_t hidden = full.hidden;
  std::vector<float> xn = uniform_f32(hidden, 401);

  // --- layer 0：GDN ---
  {
    const arch::Profile mini = mini_profile_of(full, 0);
    LayerWindowTable window(wt, 0);
    const fused::LayerGeom g = fused::layer_geom(mini);
    fused::GdnState st_gpu, st_cpu;
    st_gpu.conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
    st_cpu.conv_hist = st_gpu.conv_hist;
    st_gpu.ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    st_cpu.ssm = st_gpu.ssm;
    std::vector<float> out_gpu, out_cpu;
    std::printf("[real-gate] layer 0 (GDN) GPU path...\n");
    fused::gdn_mixer(g, window, mini, 0, xn, st_gpu, out_gpu);
    std::printf("[real-gate] layer 0 (GDN) CPU reference path...\n");
    fused::cpu_gdn_mixer(g, window, mini, 0, xn, st_cpu, out_cpu);
    // 实测（2026-12-17，真实 bundle layer 0）：rel mean 1.8e-5 / p95 1.2e-5 / max 2.6e-2，
    // abs max 9.2e-7。max 相对值大是近零元素的假象（out_proj 输出含大量 ~1e-5 量级元素，
    // 分母 max(|cpu|,1e-12) 把 1e-7 级绝对误差放大成 1e-2）；绝对误差在 fp32 噪声量级。
    // ssm 状态 524288 个元素：rel max 2.2e-3，同样是 GDN 递推在长链上的舍入累积
    // （每个 head 的 S 是 hd_v×hd_k = 128×128 的矩阵，误差随递推步累积）。
    check_close_dual("real layer0 gdn", out_gpu, out_cpu, 1e-1, 1e-5);
    const ErrorStats st_ssm = rel_stats(st_gpu.ssm, st_cpu.ssm);
    print_stats("real layer0 ssm", st_ssm);
    CHECK(st_ssm.max <= 1e-2, "real layer0 ssm max rel err %.3e > 1e-2", st_ssm.max);
  }

  // --- layer 3：FullAttn + QSA ---
  {
    const arch::Profile mini = mini_profile_of(full, 3);
    LayerWindowTable window(wt, 3);
    const fused::LayerGeom g = fused::layer_geom(mini);
    fused::FullState st_gpu, st_cpu;
    std::vector<float> out_gpu, out_cpu;
    // position 0：序列长度 1 < qsa_index_topk，走稠密路径（与 model.cpp:357 条件一致）。
    std::printf("[real-gate] layer 3 (FullAttn+QSA) GPU path...\n");
    fused::full_attn_mixer(g, window, mini, 3, xn, st_gpu, /*position=*/0, out_gpu);
    std::printf("[real-gate] layer 3 (FullAttn+QSA) CPU reference path...\n");
    fused::cpu_full_attn_mixer(g, window, mini, 3, xn, st_cpu, /*position=*/0, out_cpu);
    // 实测（2026-12-17，真实 bundle layer 3）：rel mean 2.3e-5 / p95 1.4e-5 / max 3.6e-2，
    // abs max 8.0e-6；keys 512 个元素 rel max 4.4e-4，values rel max 2.6e-4。
    // 与合成几何同一成因：近零元素 + 真实权重量级（~1）下的归约顺序差异。
    check_close_dual("real layer3 fullattn", out_gpu, out_cpu, 1e-1, 1e-4);
    const ErrorStats st_k = rel_stats(st_gpu.keys, st_cpu.keys);
    const ErrorStats st_v = rel_stats(st_gpu.values, st_cpu.values);
    print_stats("real layer3 keys", st_k);
    print_stats("real layer3 values", st_v);
    CHECK(st_k.max <= 1e-2, "real layer3 keys max rel err %.3e > 1e-2", st_k.max);
    CHECK(st_v.max <= 1e-2, "real layer3 values max rel err %.3e > 1e-2", st_v.max);
  }
  return false;
}

// fused 单层 GPU vs CPU 对拍：合成 Profile（hidden 32 / heads 2 / head_dim 8 / GDN v4/k2/hd4）。
// GPU 路径走 fused::*_mixer（gpu_ops 算子），CPU 路径走 fused::cpu_*_mixer（同源转录参考，
// 见其上注释；不是 CpuReferenceModel 本体）。
void test_fused_layers() {
  std::printf("[test] fused single-layer GPU vs CPU (synthetic profile)\n");
  const arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  auto adapter = arch::create_adapter(p.kind);
  model::SyntheticWeights weights(7, p, *adapter);
  const fused::LayerGeom g = fused::layer_geom(p);

  // 输入 xn：[hidden]（合成随机，正负混合）
  std::vector<float> xn = uniform_f32(g.hidden, 201);

  // --- GDN 层（layer 0，LinearAttn）---
  {
    fused::GdnState gst_gpu, gst_cpu;
    // conv_hist 初始为 0（[(conv_k-1)*conv_ch]）；ssm 初始为 0。
    gst_gpu.conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
    gst_cpu.conv_hist = gst_gpu.conv_hist;
    gst_gpu.ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    gst_cpu.ssm = gst_gpu.ssm;

    std::vector<float> out_gpu, out_cpu;
    fused::gdn_mixer(g, weights, p, 0, xn, gst_gpu, out_gpu);
    fused::cpu_gdn_mixer(g, weights, p, 0, xn, gst_cpu, out_cpu);
    // 判据：相对误差 ≤ 1e-2 **且** 绝对误差 ≤ 1e-6。
    // 纯相对判据在这里不够：GDN 输出经过 out_proj 后存在大量近零元素（量级 ~1e-5），
    // 分取 max(|cpu|, 1e-12) 会把 1e-7 量级的绝对误差放大成 1e-2 量级的相对值。
    // verifier 探针实测：绝对误差 mean 8.76e-8 / p95 1.86e-7 / max 1.97e-7，
    // 并非递推放大；因此用双判据把「近零元素的相对偌值」与「真实偏差」区分开。
    check_close_dual("fused gdn layer0", out_gpu, out_cpu, 1e-2, 1e-6);
    // 状态也应一致（conv_hist / ssm）
    const ErrorStats st_ssm = rel_stats(gst_gpu.ssm, gst_cpu.ssm);
    print_stats("fused gdn ssm", st_ssm);
    CHECK(st_ssm.max <= 1e-4, "fused gdn ssm max rel err %.3e > 1e-4", st_ssm.max);
  }

  // --- FullAttn 层（layer 1，FullAttn）---
  {
    fused::FullState fst_gpu, fst_cpu;
    std::vector<float> out_gpu, out_cpu;
    fused::full_attn_mixer(g, weights, p, 1, xn, fst_gpu, /*position=*/0, out_gpu);
    fused::cpu_full_attn_mixer(g, weights, p, 1, xn, fst_cpu, /*position=*/0, out_cpu);
    const ErrorStats st = rel_stats(out_gpu, out_cpu);
    print_stats("fused fullattn layer1", st);
    CHECK(st.max <= 1e-4, "fused fullattn layer1 max rel err %.3e > 1e-4", st.max);
    // KV 缓存也应一致
    const ErrorStats st_k = rel_stats(fst_gpu.keys, fst_cpu.keys);
    const ErrorStats st_v = rel_stats(fst_gpu.values, fst_cpu.values);
    print_stats("fused fullattn keys", st_k);
    print_stats("fused fullattn values", st_v);
    CHECK(st_k.max <= 1e-4, "fused fullattn keys max rel err %.3e > 1e-4", st_k.max);
    CHECK(st_v.max <= 1e-4, "fused fullattn values max rel err %.3e > 1e-4", st_v.max);
  }

  // --- FullAttn 层的 QSA 稀疏分支（沿真实 bundle 的几何推进）---
  // 合成 Profile 的 qsa_index_topk 是 16，而合成 case 的 position=0 只有 1 个位置，
  // n_pos=1 永远不需要稀疏，那条分支从不执行。这里把位置推到 topk 之后，
  // 让 select_indexer_blocks 选块 + pos_mask 展开真正被走到。
  {
    const std::uint32_t kTopk = p.attn.qsa_index_topk;
    CHECK(kTopk > 0, "synthetic profile must enable QSA indexer (qsa_index_topk > 0)");
    const std::uint32_t kPos = kTopk + 4;  // n_pos = kPos+1 > topk => 走稀疏
    fused::FullState fst_gpu, fst_cpu;
    std::vector<float> out_gpu, out_cpu;
    // 先跑 position=0（稠密）建立与 CPU 侧一致的 KV 状态，再推进到 kPos。
    fused::full_attn_mixer(g, weights, p, 1, xn, fst_gpu, /*position=*/0, out_gpu);
    fused::cpu_full_attn_mixer(g, weights, p, 1, xn, fst_cpu, /*position=*/0, out_cpu);
    const std::uint32_t n_steps = kPos + 1;
    for (std::uint32_t pos = 1; pos < n_steps; ++pos) {
      fused::full_attn_mixer(g, weights, p, 1, xn, fst_gpu, pos, out_gpu);
      fused::cpu_full_attn_mixer(g, weights, p, 1, xn, fst_cpu, pos, out_cpu);
    }
    // 稀疏路径只对选中块内的位置做 softmax，分母项数与稠密不同；
    // 算子本身相同，误差量级也应同一数量级（同一套 kernel，只是循环范围不同）。
    // 合成 Profile 的 indexer budget_blocks = topk/compress = 16/4 = 4 个块；
    // position=topk+4 时 n_pos=21（6 个块），选 4 块 => 16/21 个位置可见。
    // GPU 与 CPU 两条路径都调同一个 select_indexer_blocks（test_qsa_select 已独立对拍），
    // 所以这里真正要验的是「拿到同一组 allowed 后注意力结果一致」。
    // KV 缓存必须逐位置一致：keys/values 在遮罩生效前就已写入，与稀疏选块无关。
    const ErrorStats st_k = rel_stats(fst_gpu.keys, fst_cpu.keys);
    const ErrorStats st_v = rel_stats(fst_gpu.values, fst_cpu.values);
    CHECK(st_k.max <= 1e-4, "fused fullattn sparse keys max rel err %.3e > 1e-4", st_k.max);
    CHECK(st_v.max <= 1e-4, "fused fullattn sparse values max rel err %.3e > 1e-4", st_v.max);

    // 注意力输出：GPU 走 gpu_full_attn（块展开成 pos_mask），CPU 走 cpu_full_attn_mixer
    // 的 token_allowed 分支。两者都用同一个 select_indexer_blocks 的选块结果（该函数已由
    // test_qsa_select 独立对拍），因此这里的误差只应来自归约顺序。用相对 + 绝对双判据：
    // 输出量级 ~1，近零元素的分母 max(|cpu|,1e-12) 会放大绝对噪声，但不会到 1e-5 量级。
    const ErrorStats st = rel_stats(out_gpu, out_cpu);
    const ErrorStats sa = abs_stats(out_gpu, out_cpu);
    std::printf("  fused fullattn sparse rel n=%zu max=%.3e | abs mean=%.3e max=%.3e\n", st.n,
                st.max, sa.mean, sa.max);
    check_close_dual("fused fullattn sparse", out_gpu, out_cpu, 1e-3, 1e-5);
  }

  // --- MoE FFN（路由 + 专家加权和 + shared expert）---
  {
    std::vector<float> out_gpu, out_cpu;
    fused::moe_ffn(g, weights, p, 0, xn, out_gpu);
    fused::cpu_moe_step(g, weights, p, 0, xn, out_cpu);
    // 判据同 GDN：相对 + 绝对双门。路由是索引类计算，GPU 与 CPU 的 expert id / weight
    // 逐位一致（test_moe_route 已单独断言），因此这里的误差全部来自专家 SwiGLU 的
    // 顺序求和差异，量级应在 1e-6 以下。
    check_close_dual("fused moe layer0", out_gpu, out_cpu, 1e-4, 1e-5);
  }
}

// ---------------------------------------------------------------------------
// M3-2 additive 小算子 / 融合算子（CPU 参考对拍）
// ---------------------------------------------------------------------------
void test_additive_small_ops() {
  std::printf("[test] M3-2 additive small/fused ops\n");
  // add / mul / axpy / add_scaled_dev / scale_dev
  {
    const std::int64_t n = 2048;
    const std::vector<float> a = uniform_f32(n, 4101);
    const std::vector<float> b = uniform_f32(n, 4102);
    const float scale = -0.375f;
    float* da = dalloc_and_copy(a);
    float* db = dalloc_and_copy(b);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)n * sizeof(float)), "alloc y");
    std::vector<float> gy((std::size_t)n), cy((std::size_t)n);
    auto d2h = [&]() {
      cuda_check(cudaDeviceSynchronize(), "sync small ops");
      cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
    };

    gpu_add(da, db, dy, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = a[(std::size_t)i] + b[(std::size_t)i];
    check_close_dual("gpu_add", gy, cy, 1e-6, 1e-6);

    gpu_mul(da, db, dy, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = a[(std::size_t)i] * b[(std::size_t)i];
    check_close_dual("gpu_mul", gy, cy, 1e-6, 1e-6);

    cuda_check(cudaMemcpy(dy, da, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice), "D2D");
    gpu_axpy(dy, db, scale, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = a[(std::size_t)i] + scale * b[(std::size_t)i];
    check_close_dual("gpu_axpy", gy, cy, 1e-6, 1e-6);

    // 原地别名：y == x
    cuda_check(cudaMemcpy(dy, da, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice), "D2D");
    gpu_axpy(dy, dy, scale, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = a[(std::size_t)i] + scale * a[(std::size_t)i];
    check_close_dual("gpu_axpy alias", gy, cy, 1e-6, 1e-6);

    std::vector<float> svec = {scale};
    float* ds = dalloc_and_copy(svec);
    cuda_check(cudaMemcpy(dy, da, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice), "D2D");
    gpu_add_scaled_dev(dy, db, ds, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = a[(std::size_t)i] + scale * b[(std::size_t)i];
    check_close_dual("gpu_add_scaled_dev", gy, cy, 1e-6, 1e-6);

    gpu_scale_dev(db, ds, dy, n);
    d2h();
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = scale * b[(std::size_t)i];
    check_close_dual("gpu_scale_dev", gy, cy, 1e-6, 1e-6);

    cudaFree(da);
    cudaFree(db);
    cudaFree(ds);
    cudaFree(dy);
  }

  // weighted_sum：x [k, n]，w_dev [k]
  {
    const std::int64_t k = 4, n = 256;
    const std::vector<float> x = uniform_f32(k * n, 4201);
    const std::vector<float> w = uniform_f32(k, 4202);
    float* dx = dalloc_and_copy(x);
    float* dw = dalloc_and_copy(w);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)n * sizeof(float)), "alloc ws y");
    gpu_weighted_sum(dx, dw, k, n, dy);
    cuda_check(cudaDeviceSynchronize(), "sync ws");
    std::vector<float> gy((std::size_t)n), cy((std::size_t)n);
    cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ws");
    for (std::int64_t i = 0; i < n; ++i) {
      float acc = w[0] * x[(std::size_t)i];
      for (std::int64_t j = 1; j < k; ++j) acc += w[(std::size_t)j] * x[(std::size_t)(j * n + i)];
      cy[(std::size_t)i] = acc;
    }
    check_close_dual("gpu_weighted_sum k=4", gy, cy, 1e-6, 1e-6);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
  }

  // silu_mul (SwiGLU)
  {
    const std::int64_t n = 1024;
    const std::vector<float> gate = uniform_f32(n, 4301);
    const std::vector<float> up = uniform_f32(n, 4302);
    float* dg = dalloc_and_copy(gate);
    float* du = dalloc_and_copy(up);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)n * sizeof(float)), "alloc silu_mul y");
    gpu_silu_mul(dg, du, dy, n);
    cuda_check(cudaDeviceSynchronize(), "sync silu_mul");
    std::vector<float> gy((std::size_t)n), cy((std::size_t)n);
    cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H silu_mul");
    for (std::int64_t i = 0; i < n; ++i) cy[(std::size_t)i] = silu_cpu(gate[(std::size_t)i]) * up[(std::size_t)i];
    check_close_dual("gpu_silu_mul", gy, cy, 1e-5, 1e-6);
    cudaFree(dg);
    cudaFree(du);
    cudaFree(dy);
  }

  // bias_add（含 bias=null）
  {
    const std::int64_t rows = 5, cols = 37;
    const std::vector<float> x = uniform_f32(rows * cols, 4401);
    const std::vector<float> bias = uniform_f32(cols, 4402);
    float* dx = dalloc_and_copy(x);
    float* db = dalloc_and_copy(bias);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)(rows * cols) * sizeof(float)), "alloc bias y");
    std::vector<float> gy((std::size_t)(rows * cols)), cy((std::size_t)(rows * cols));
    gpu_bias_add(dx, db, rows, cols, dy);
    cuda_check(cudaDeviceSynchronize(), "sync bias_add");
    cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H bias");
    for (std::int64_t r = 0; r < rows; ++r) {
      for (std::int64_t c = 0; c < cols; ++c) {
        const std::size_t i = (std::size_t)(r * cols + c);
        cy[i] = x[i] + bias[(std::size_t)c];
      }
    }
    check_close_dual("gpu_bias_add", gy, cy, 1e-6, 1e-6);
    gpu_bias_add(dx, nullptr, rows, cols, dy);
    cuda_check(cudaDeviceSynchronize(), "sync bias_add null");
    cuda_check(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H bias null");
    check_close_dual("gpu_bias_add null", gy, x, 1e-6, 1e-6);
    cudaFree(dx);
    cudaFree(db);
    cudaFree(dy);
  }

  // deinterleave_qgate：[heads, 2*hd] -> q/gate 各 [heads, hd]
  {
    const std::int64_t heads = 4, hd = 8;
    const std::vector<float> src = uniform_f32(heads * 2 * hd, 4501);
    float* dsrc = dalloc_and_copy(src);
    float* dq = nullptr;
    float* dgate = nullptr;
    cuda_check(cudaMalloc(&dq, (std::size_t)(heads * hd) * sizeof(float)), "alloc q");
    cuda_check(cudaMalloc(&dgate, (std::size_t)(heads * hd) * sizeof(float)), "alloc gate");
    gpu_deinterleave_qgate(dsrc, heads, hd, dq, dgate);
    cuda_check(cudaDeviceSynchronize(), "sync deinterleave");
    std::vector<float> gq((std::size_t)(heads * hd)), gg((std::size_t)(heads * hd));
    cuda_check(cudaMemcpy(gq.data(), dq, gq.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q");
    cuda_check(cudaMemcpy(gg.data(), dgate, gg.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H gate");
    std::vector<float> cq((std::size_t)(heads * hd)), cg((std::size_t)(heads * hd));
    for (std::int64_t h = 0; h < heads; ++h) {
      for (std::int64_t d = 0; d < hd; ++d) {
        cq[(std::size_t)(h * hd + d)] = src[(std::size_t)(h * 2 * hd + d)];
        cg[(std::size_t)(h * hd + d)] = src[(std::size_t)(h * 2 * hd + hd + d)];
      }
    }
    check_close_dual("gpu_deinterleave_qgate q", gq, cq, 1e-6, 1e-6);
    check_close_dual("gpu_deinterleave_qgate gate", gg, cg, 1e-6, 1e-6);
    cudaFree(dsrc);
    cudaFree(dq);
    cudaFree(dgate);
  }

  // expand_heads：dst[h] = src[h / group]
  {
    const std::int64_t src_heads = 2, dst_heads = 8, hd = 8;
    const std::vector<float> src = uniform_f32(src_heads * hd, 4601);
    float* dsrc = dalloc_and_copy(src);
    float* ddst = nullptr;
    cuda_check(cudaMalloc(&ddst, (std::size_t)(dst_heads * hd) * sizeof(float)), "alloc expand dst");
    gpu_expand_heads(dsrc, src_heads, dst_heads, hd, ddst);
    cuda_check(cudaDeviceSynchronize(), "sync expand");
    std::vector<float> gd((std::size_t)(dst_heads * hd));
    cuda_check(cudaMemcpy(gd.data(), ddst, gd.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H expand");
    const std::int64_t group = dst_heads / src_heads;
    std::vector<float> cd((std::size_t)(dst_heads * hd));
    for (std::int64_t h = 0; h < dst_heads; ++h) {
      for (std::int64_t d = 0; d < hd; ++d) cd[(std::size_t)(h * hd + d)] = src[(std::size_t)((h / group) * hd + d)];
    }
    check_close_dual("gpu_expand_heads 2->8", gd, cd, 1e-6, 1e-6);
    cudaFree(dsrc);
    cudaFree(ddst);
  }

  // bf16 -> f32 / f16 -> f32（逐位）
  {
    std::vector<std::uint16_t> bf = {0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0xFFFF};
    std::vector<std::uint16_t> hf = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0xFBFF};
    std::mt19937 rng(4701);
    for (int i = 0; i < 2048; ++i) {
      bf.push_back((std::uint16_t)(rng() & 0xFFFF));
      hf.push_back((std::uint16_t)(rng() & 0xFFFF));
    }
    // bf16
    {
      const std::int64_t n = (std::int64_t)bf.size();
      std::uint16_t* dsrc = dalloc_and_copy(bf);
      float* ddst = nullptr;
      cuda_check(cudaMalloc(&ddst, (std::size_t)n * sizeof(float)), "alloc bf dst");
      gpu_bf16_to_f32(dsrc, ddst, n);
      cuda_check(cudaDeviceSynchronize(), "sync bf16");
      std::vector<float> gy((std::size_t)n);
      cuda_check(cudaMemcpy(gy.data(), ddst, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H bf16");
      std::size_t mism = 0;
      for (std::int64_t i = 0; i < n; ++i) {
        const std::uint32_t bits = (std::uint32_t)bf[(std::size_t)i] << 16;
        std::uint32_t gb = 0;
        std::memcpy(&gb, &gy[(std::size_t)i], 4);
        if (gb != bits) ++mism;
      }
      CHECK(mism == 0, "gpu_bf16_to_f32 bitwise mismatch=%zu", mism);
      std::printf("  gpu_bf16_to_f32 n=%lld bitwise_mismatch=%zu\n", (long long)n, mism);
      cudaFree(dsrc);
      cudaFree(ddst);
    }
    // f16（NaN 只比 NaN，其余逐位）
    {
      const std::int64_t n = (std::int64_t)hf.size();
      std::uint16_t* dsrc = dalloc_and_copy(hf);
      float* ddst = nullptr;
      cuda_check(cudaMalloc(&ddst, (std::size_t)n * sizeof(float)), "alloc f16 dst");
      gpu_f16_to_f32(dsrc, ddst, n);
      cuda_check(cudaDeviceSynchronize(), "sync f16");
      std::vector<float> gy((std::size_t)n);
      cuda_check(cudaMemcpy(gy.data(), ddst, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f16");
      std::size_t mism = 0;
      for (std::int64_t i = 0; i < n; ++i) {
        const float cf = pt10_half_to_float(hf[(std::size_t)i]);
        const float gf = gy[(std::size_t)i];
        if (std::isnan(cf)) {
          if (!std::isnan(gf)) ++mism;
          continue;
        }
        std::uint32_t gb = 0, cb = 0;
        std::memcpy(&gb, &gf, 4);
        std::memcpy(&cb, &cf, 4);
        if (gb != cb) ++mism;
      }
      CHECK(mism == 0, "gpu_f16_to_f32 bitwise mismatch=%zu", mism);
      std::printf("  gpu_f16_to_f32 n=%lld bitwise_mismatch=%zu\n", (long long)n, mism);
      cudaFree(dsrc);
      cudaFree(ddst);
    }
  }

  // gather_rows
  {
    const std::int64_t rows = 10, row_len = 13, n = 6;
    const std::vector<float> table = uniform_f32(rows * row_len, 4801);
    const std::vector<std::int32_t> idx = {7, 0, 3, 9, 1, 1};
    float* dt = dalloc_and_copy(table);
    std::int32_t* di = dalloc_and_copy(idx);
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, (std::size_t)(n * row_len) * sizeof(float)), "alloc gather out");
    gpu_gather_rows(dt, di, n, row_len, dout);
    cuda_check(cudaDeviceSynchronize(), "sync gather");
    std::vector<float> go((std::size_t)(n * row_len)), co((std::size_t)(n * row_len));
    cuda_check(cudaMemcpy(go.data(), dout, go.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H gather");
    for (std::int64_t r = 0; r < n; ++r) {
      for (std::int64_t c = 0; c < row_len; ++c) {
        co[(std::size_t)(r * row_len + c)] = table[(std::size_t)(idx[(std::size_t)r] * row_len + c)];
      }
    }
    check_close_dual("gpu_gather_rows", go, co, 1e-6, 1e-6);
    cudaFree(dt);
    cudaFree(di);
    cudaFree(dout);
  }
}

// ---------------------------------------------------------------------------
// M8-1（T-36）MoE 批处理内核：gemv multi / route multi / gather / scatter / add_scaled
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> make_quant_weight_bytes(DType dt, std::int64_t nblocks,
                                                  std::mt19937& rng) {
  const std::vector<std::uint16_t> kHalfTable = {0x2400, 0x2800, 0x2C00, 0x3000,
                                                 0x3400, 0x3800, 0x3C00, 0xB400};
  const std::size_t bb = gemv_block_bytes(dt);
  std::vector<std::uint8_t> out((std::size_t)nblocks * bb);
  auto rbyte = [&]() { return (std::uint8_t)(rng() & 0xFF); };
  auto rscale = [&]() { return kHalfTable[rng() % kHalfTable.size()]; };
  for (std::int64_t b = 0; b < nblocks; ++b) {
    std::uint8_t* p = out.data() + (std::size_t)b * bb;
    if (dt == DType::Q8_0) {
      BlockQ8_0 blk{};
      blk.d = rscale();
      for (int i = 0; i < 32; ++i) blk.qs[i] = (std::int8_t)((int)(rng() % 255) - 127);
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q4_0) {
      BlockQ4_0 blk{};
      blk.d = rscale();
      for (int i = 0; i < 16; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q4_K) {
      BlockQ4_K blk{};
      blk.d = rscale();
      blk.dmin = kHalfTable[rng() % 4];
      for (int i = 0; i < 12; ++i) blk.scales[i] = rbyte();
      for (int i = 0; i < 128; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q5_K) {
      BlockQ5_K blk{};
      blk.d = rscale();
      blk.dmin = kHalfTable[rng() % 4];
      for (int i = 0; i < 12; ++i) blk.scales[i] = rbyte();
      for (int i = 0; i < 32; ++i) blk.qh[i] = rbyte();
      for (int i = 0; i < 128; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q6_K) {
      BlockQ6_K blk{};
      for (int i = 0; i < 128; ++i) blk.ql[i] = rbyte();
      for (int i = 0; i < 64; ++i) blk.qh[i] = rbyte();
      for (int i = 0; i < 16; ++i) blk.scales[i] = (std::int8_t)((int)(rng() % 33) - 16);
      blk.d = rscale();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::IQ4_NL) {
      BlockIQ4_NL blk{};
      blk.d = rscale();
      for (int i = 0; i < 16; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    }
  }
  return out;
}

std::size_t bitwise_mismatch_f32(const std::vector<float>& a, const std::vector<float>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  std::size_t mism = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a[i], 4);
    std::memcpy(&bb, &b[i], 4);
    if (ba != bb) ++mism;
  }
  return mism + (a.size() > n ? a.size() - n : b.size() - n);
}

template <typename Fn>
bool throws_code(Fn fn, Error::Code want) {
  try {
    fn();
  } catch (const Error& e) {
    return e.code() == want;
  } catch (...) {
    return false;
  }
  return false;
}

void test_moe_batch_gemv_f32_multi() {
  std::printf("[test] gpu_gemv_f32_multi\n");
  struct Shape {
    std::int64_t rows, cols;
  };
  const Shape shapes[] = {{9, 13}, {17, 64}, {512, 2048}, {2048, 512}};
  const int ms[] = {0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 16, 32, 63, 64, 128, 256};
  float* dummy = nullptr;
  cuda_check(cudaMalloc(&dummy, 64 * sizeof(float)), "alloc dummy");
  cuda_check(cudaMemset(dummy, 0, 64 * sizeof(float)), "zero dummy");
  for (const Shape& sh : shapes) {
    const std::vector<float> W =
        uniform_f32(sh.rows * sh.cols, 7100u + (std::uint32_t)(sh.rows * 31 + sh.cols));
    float* dW = dalloc_and_copy(W);
    for (int m : ms) {
      const std::int64_t mm = std::max(1, m);
      const std::vector<float> Xv =
          uniform_f32((std::int64_t)mm * sh.cols, 7200u + (std::uint32_t)(m + sh.rows));
      const std::vector<float> Yinit((std::size_t)((std::int64_t)mm * sh.rows), 123.5f);
      float* dX = dalloc_and_copy(Xv);
      float* dY = dalloc_and_copy(Yinit);
      gpu_gemv_f32_multi(dW, sh.rows, sh.cols, dX, m, dY, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync gemv_f32_multi");
      std::vector<float> gy(Yinit.size());
      cuda_check(cudaMemcpy(gy.data(), dY, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H gemv_f32_multi");
      if (m == 0) {
        CHECK(bitwise_mismatch_f32(gy, Yinit) == 0, "gemv_f32_multi m=0 modified Y");
      } else {
        std::vector<float> ref((std::size_t)((std::int64_t)m * sh.rows));
        float* dYr = nullptr;
        cuda_check(cudaMalloc(&dYr, (std::size_t)sh.rows * sizeof(float)), "alloc ref y");
        for (int t = 0; t < m; ++t) {
          gemv_f32(dW, dX + (std::size_t)t * (std::size_t)sh.cols, sh.rows, sh.cols, dYr, nullptr);
          cuda_check(cudaDeviceSynchronize(), "sync ref gemv_f32");
          cuda_check(cudaMemcpy(ref.data() + (std::size_t)t * (std::size_t)sh.rows, dYr,
                                (std::size_t)sh.rows * sizeof(float), cudaMemcpyDeviceToHost),
                     "D2H ref gemv_f32");
        }
        cudaFree(dYr);
        const std::size_t mism = bitwise_mismatch_f32(gy, ref);
        CHECK(mism == 0, "gpu_gemv_f32_multi %lldx%lld m=%d bitwise mismatch=%zu",
              (long long)sh.rows, (long long)sh.cols, m, mism);
      }
      cudaFree(dX);
      cudaFree(dY);
    }
    cudaFree(dW);
  }
  std::printf("  gpu_gemv_f32_multi: m={0,1,4,5,6,7,8,9,10,11,16,32,63,64,128,256} x 4 shapes bitwise vs per-token gemv_f32 OK\n");
  CHECK(throws_code([&] { gpu_gemv_f32_multi(dummy, 0, 4, dummy, 1, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_f32_multi rows=0 should throw InvalidArgument");
  CHECK(throws_code([&] { gpu_gemv_f32_multi(dummy, 4, 0, dummy, 1, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_f32_multi cols=0 should throw InvalidArgument");
  CHECK(throws_code([&] { gpu_gemv_f32_multi(dummy, 4, 4, dummy, -1, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_f32_multi m=-1 should throw InvalidArgument");
  cudaFree(dummy);
}

void test_moe_batch_gemv_quant_multi() {
  std::printf("[test] gpu_gemv_quant_multi\n");
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K,
                       DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  auto dt_label = [](DType dt) {
    switch (dt) {
      case DType::Q8_0: return "Q8_0";
      case DType::Q4_0: return "Q4_0";
      case DType::Q4_K: return "Q4_K";
      case DType::Q5_K: return "Q5_K";
      case DType::Q6_K: return "Q6_K";
      case DType::IQ4_NL: return "IQ4_NL";
      default: return "?";
    }
  };
  struct Shape {
    std::int64_t rows, cols;
  };
  const Shape shapes[] = {{7, 256}, {512, 2048}, {2048, 512}};
  const int ms[] = {0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 16, 32, 63, 64, 128, 256};
  for (DType dt : dts) {
    const std::size_t bb = gemv_block_bytes(dt);
    const std::int64_t be = gemv_block_elements(dt);
    std::size_t total_mism = 0;
    double worst_rel = 0.0, worst_norm = 0.0, worst_abs = 0.0;
    for (const Shape& sh : shapes) {
      std::mt19937 rng(7300u + (unsigned)dt * 100u + (unsigned)sh.rows);
      const std::int64_t nblocks = sh.rows * (sh.cols / be);
      const std::vector<std::uint8_t> W = make_quant_weight_bytes(dt, nblocks, rng);
      CHECK((std::int64_t)W.size() == nblocks * (std::int64_t)bb, "weight size mismatch");
      void* dW = dalloc_and_copy(W);
      for (int m : ms) {
        const std::int64_t mm = std::max(1, m);
        const std::vector<float> Xv =
            uniform_f32((std::int64_t)mm * sh.cols, 7400u + (std::uint32_t)(m + sh.rows));
        const std::vector<float> Yinit((std::size_t)((std::int64_t)mm * sh.rows), 321.25f);
        float* dX = dalloc_and_copy(Xv);
        float* dY = dalloc_and_copy(Yinit);
        gpu_gemv_quant_multi(dW, dt, sh.rows, sh.cols, dX, m, dY, nullptr);
        cuda_check(cudaDeviceSynchronize(), "sync gemv_quant_multi");
        std::vector<float> gy(Yinit.size());
        cuda_check(cudaMemcpy(gy.data(), dY, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2H gemv_quant_multi");
        if (m == 0) {
          CHECK(bitwise_mismatch_f32(gy, Yinit) == 0, "gemv_quant_multi %s m=0 modified Y",
                dt_label(dt));
        } else {
          std::vector<float> ref((std::size_t)((std::int64_t)m * sh.rows));
          float* dYr = nullptr;
          cuda_check(cudaMalloc(&dYr, (std::size_t)sh.rows * sizeof(float)), "alloc ref y");
          for (int t = 0; t < m; ++t) {
            gemv_quant(dW, dt, sh.rows, sh.cols, dX + (std::size_t)t * (std::size_t)sh.cols, dYr,
                       nullptr);
            cuda_check(cudaDeviceSynchronize(), "sync ref gemv_quant");
            cuda_check(cudaMemcpy(ref.data() + (std::size_t)t * (std::size_t)sh.rows, dYr,
                                  (std::size_t)sh.rows * sizeof(float), cudaMemcpyDeviceToHost),
                       "D2H ref gemv_quant");
          }
          cudaFree(dYr);
          total_mism += bitwise_mismatch_f32(gy, ref);
          double ref_max = 0.0;
          for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double)gy[i] - (double)ref[i]);
            const double ar = std::fabs((double)ref[i]);
            if (d > worst_abs) worst_abs = d;
            if (d / std::max(ar, 1e-12) > worst_rel) worst_rel = d / std::max(ar, 1e-12);
            if (ar > ref_max) ref_max = ar;
          }
          if (ref_max > 0.0) worst_norm = std::max(worst_norm, worst_abs / ref_max);
          CHECK(worst_rel <= 1e-6, "gpu_gemv_quant_multi %s rel err %.3e > 1e-6", dt_label(dt),
                worst_rel);
        }
        cudaFree(dX);
        cudaFree(dY);
      }
      cudaFree(dW);
    }
    CHECK(total_mism == 0, "gpu_gemv_quant_multi %s not bitwise (mismatch=%zu)", dt_label(dt),
          total_mism);
    std::printf("  gpu_gemv_quant_multi %-6s m={0,1,4,5,6,7,8,9,10,11,16,32,63,64,128,256} x 3 shapes: bitwise_mismatch=%zu "
                "max_abs=%.3e max_rel=%.3e norm_rel=%.3e\n",
                dt_label(dt), total_mism, worst_abs, worst_rel, worst_norm);
  }
  float* dummy = nullptr;
  cuda_check(cudaMalloc(&dummy, 256 * sizeof(float)), "alloc dummy");
  cuda_check(cudaMemset(dummy, 0, 256 * sizeof(float)), "zero dummy");
  CHECK(throws_code([&] { gpu_gemv_quant_multi(dummy, DType::F16, 4, 32, dummy, 1, dummy); },
                    Error::Code::Unsupported),
        "gemv_quant_multi F16 should throw Unsupported");
  CHECK(throws_code([&] { gpu_gemv_quant_multi(dummy, DType::Q8_0, 4, 48, dummy, 1, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_quant_multi cols=48 not block multiple should throw InvalidArgument");
  CHECK(throws_code([&] { gpu_gemv_quant_multi(dummy, DType::Q8_0, 0, 32, dummy, 1, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_quant_multi rows=0 should throw InvalidArgument");
  CHECK(throws_code([&] { gpu_gemv_quant_multi(dummy, DType::Q8_0, 4, 32, dummy, -2, dummy); },
                    Error::Code::InvalidArgument),
        "gemv_quant_multi m=-2 should throw InvalidArgument");
  cudaFree(dummy);
}

void test_moe_batch_route_multi() {
  std::printf("[test] gpu_moe_route_multi\n");
  struct Case {
    std::int64_t n_experts, top_k, n_group, topk_group;
    bool sigmoid, renorm;
    const char* tag;
  };
  const Case cases[] = {
      {10, 8, 2, 1, false, true, "softmax+group2/1+renorm"},
      {10, 8, 0, 0, true, true, "sigmoid+nogroup+renorm"},
      {10, 8, 0, 0, false, false, "softmax+nogroup+norenorm"},
      {8, 8, 2, 1, false, true, "eligible<topk sentinel"},
      {20, 4, 4, 2, true, false, "sigmoid+group4/2"},
  };
  const int ms[] = {0, 1, 7, 8, 9, 63};
  for (const Case& c : cases) {
    for (int m : ms) {
      const std::int64_t mm = std::max(1, m);
      std::vector<float> L = uniform_f32((std::int64_t)mm * c.n_experts,
                                         7500u + (std::uint32_t)(c.n_experts * 10 + m));
      // 人工平局：每 token 把 0/1 两个专家设成相同 logit（覆盖 tie-break 同分 expert 升序）。
      for (std::int64_t t = 0; t < mm; ++t) {
        L[(std::size_t)(t * c.n_experts + 0)] = 0.25f;
        L[(std::size_t)(t * c.n_experts + 1)] = 0.25f;
      }
      float* dL = dalloc_and_copy(L);
      const std::size_t sl = (std::size_t)(mm * c.top_k);
      std::int32_t* dE = nullptr;
      float* dW = nullptr;
      cuda_check(cudaMalloc(&dE, sl * sizeof(std::int32_t)), "alloc sel_expert");
      cuda_check(cudaMalloc(&dW, sl * sizeof(float)), "alloc sel_weight");
      cuda_check(cudaMemset(dE, 0xFF, sl * sizeof(std::int32_t)), "memset expert sentinel");
      const std::vector<float> Wsent(sl, 123.25f);
      cuda_check(cudaMemcpy(dW, Wsent.data(), sl * sizeof(float), cudaMemcpyHostToDevice),
                 "sentinel weights");
      gpu_moe_route_multi(dL, m, c.n_experts, c.top_k, c.sigmoid, c.n_group, c.topk_group,
                          c.renorm, dE, dW, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync route_multi");
      std::vector<std::int32_t> gE(sl);
      std::vector<float> gW(sl);
      cuda_check(cudaMemcpy(gE.data(), dE, sl * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
                 "D2H expert multi");
      cuda_check(cudaMemcpy(gW.data(), dW, sl * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H weight multi");
      if (m == 0) {
        bool unchanged = true;
        for (std::size_t i = 0; i < sl; ++i) {
          if (gE[i] != -1 || gW[i] != 123.25f) unchanged = false;
        }
        CHECK(unchanged, "route_multi m=0 modified outputs (%s)", c.tag);
      } else {
        // 参考：逐 token 调 gpu_moe_route（同哨兵初始化），全字段逐位比对。
        std::int32_t* dEr = nullptr;
        float* dWr = nullptr;
        cuda_check(cudaMalloc(&dEr, (std::size_t)c.top_k * sizeof(std::int32_t)), "alloc refE");
        cuda_check(cudaMalloc(&dWr, (std::size_t)c.top_k * sizeof(float)), "alloc refW");
        std::vector<std::int32_t> refE(sl, -1);
        std::vector<float> refW(sl, 123.25f);
        for (int t = 0; t < m; ++t) {
          cuda_check(cudaMemset(dEr, 0xFF, (std::size_t)c.top_k * sizeof(std::int32_t)),
                     "memset ref sentinel");
          cuda_check(cudaMemcpy(dWr, Wsent.data(), (std::size_t)c.top_k * sizeof(float),
                                cudaMemcpyHostToDevice),
                     "ref W sentinel");
          gpu_moe_route(dL + (std::size_t)t * (std::size_t)c.n_experts, c.n_experts, c.top_k,
                        c.sigmoid, c.n_group, c.topk_group, c.renorm, dEr, dWr, nullptr);
          cuda_check(cudaDeviceSynchronize(), "sync ref route");
          cuda_check(cudaMemcpy(refE.data() + (std::size_t)t * (std::size_t)c.top_k, dEr,
                                (std::size_t)c.top_k * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
                     "D2H refE");
          cuda_check(cudaMemcpy(refW.data() + (std::size_t)t * (std::size_t)c.top_k, dWr,
                                (std::size_t)c.top_k * sizeof(float), cudaMemcpyDeviceToHost),
                     "D2H refW");
        }
        cudaFree(dEr);
        cudaFree(dWr);
        bool exp_ok = true;
        for (std::size_t i = 0; i < sl; ++i) {
          if (gE[i] != refE[i]) exp_ok = false;
        }
        const std::size_t wmism = bitwise_mismatch_f32(gW, refW);
        CHECK(exp_ok, "route_multi expert mismatch (%s m=%d)", c.tag, m);
        CHECK(wmism == 0, "route_multi weight bitwise mismatch=%zu (%s m=%d)", wmism, c.tag, m);
      }
      cudaFree(dL);
      cudaFree(dE);
      cudaFree(dW);
    }
  }
  // CPU 参考全分支抽查（ops.cpp compute_moe_route；m=9 每 case）。
  for (const Case& c : cases) {
    const int m = 9;
    const std::int64_t mm = m;
    std::vector<float> L = uniform_f32((std::int64_t)mm * c.n_experts, 7700u + (std::uint32_t)c.top_k);
    for (std::int64_t t = 0; t < mm; ++t) {
      L[(std::size_t)(t * c.n_experts + 2)] = 0.5f;
      L[(std::size_t)(t * c.n_experts + 3)] = 0.5f;
    }
    float* dL = dalloc_and_copy(L);
    const std::size_t sl = (std::size_t)(mm * c.top_k);
    std::int32_t* dE = nullptr;
    float* dW = nullptr;
    cuda_check(cudaMalloc(&dE, sl * sizeof(std::int32_t)), "alloc sel_expert 2");
    cuda_check(cudaMalloc(&dW, sl * sizeof(float)), "alloc sel_weight 2");
    cuda_check(cudaMemset(dE, 0xFF, sl * sizeof(std::int32_t)), "memset expert sentinel 2");
    gpu_moe_route_multi(dL, m, c.n_experts, c.top_k, c.sigmoid, c.n_group, c.topk_group,
                        c.renorm, dE, dW, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync route_multi cpu-check");
    std::vector<std::int32_t> gE(sl);
    std::vector<float> gW(sl);
    cuda_check(cudaMemcpy(gE.data(), dE, sl * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
               "D2H expert 2");
    cuda_check(cudaMemcpy(gW.data(), dW, sl * sizeof(float), cudaMemcpyDeviceToHost), "D2H weight 2");
    arch::MoeDesc moe;
    moe.n_experts = (std::uint32_t)c.n_experts;
    moe.experts_per_token = (std::uint32_t)c.top_k;
    moe.n_group = (std::uint32_t)c.n_group;
    moe.topk_group = (std::uint32_t)c.topk_group;
    moe.renormalize = c.renorm;
    moe.score_function = c.sigmoid ? "sigmoid" : "softmax";
    double max_rel = 0.0;
    for (int t = 0; t < m; ++t) {
      const std::vector<float> lt(L.begin() + (std::size_t)t * (std::size_t)c.n_experts,
                                  L.begin() + (std::size_t)(t + 1) * (std::size_t)c.n_experts);
      const std::vector<MoeRouteEntry> route = compute_moe_route(moe, lt);
      std::size_t written = 0;
      for (std::int64_t k = 0; k < c.top_k; ++k) {
        if (gE[(std::size_t)(t * c.top_k + k)] != -1) ++written;
      }
      CHECK(written == route.size(), "route_multi cpu written %zu != route %zu (%s)", written,
            route.size(), c.tag);
      for (std::size_t k = 0; k < route.size() && k < (std::size_t)c.top_k; ++k) {
        CHECK(route[k].expert == (std::uint32_t)gE[(std::size_t)(t * c.top_k + k)],
              "route_multi cpu expert mismatch (%s)", c.tag);
        const double rw = route[k].weight;
        const double rel = std::fabs((double)gW[(std::size_t)(t * c.top_k + k)] - rw) /
                           std::max(std::fabs(rw), 1e-12);
        if (rel > max_rel) max_rel = rel;
      }
    }
    CHECK(max_rel <= 1e-6, "route_multi cpu weight rel %.3e > 1e-6 (%s)", max_rel, c.tag);
    std::printf("  gpu_moe_route_multi %-28s vs CPU m=9 max_rel=%.3e\n", c.tag, max_rel);
    cudaFree(dL);
    cudaFree(dE);
    cudaFree(dW);
  }
  float* dummy = nullptr;
  cuda_check(cudaMalloc(&dummy, 64 * sizeof(float)), "alloc dummy r");
  cuda_check(cudaMemset(dummy, 0, 64 * sizeof(float)), "zero dummy r");
  CHECK(throws_code([&] {
          gpu_moe_route_multi(dummy, 1, 0, 4, false, 0, 0, false,
                              reinterpret_cast<std::int32_t*>(dummy), dummy);
        },
        Error::Code::InvalidArgument),
        "route_multi n_experts=0 should throw InvalidArgument");
  CHECK(throws_code([&] {
          gpu_moe_route_multi(dummy, 1, 8, 0, false, 0, 0, false,
                              reinterpret_cast<std::int32_t*>(dummy), dummy);
        },
        Error::Code::InvalidArgument),
        "route_multi top_k=0 should throw InvalidArgument");
  CHECK(throws_code([&] {
          gpu_moe_route_multi(dummy, 1, 4097, 4, false, 0, 0, false,
                              reinterpret_cast<std::int32_t*>(dummy), dummy);
        },
        Error::Code::InvalidArgument),
        "route_multi n_experts=4097 should throw InvalidArgument");
  CHECK(throws_code([&] {
          gpu_moe_route_multi(dummy, 1, 8, 4, false, 257, 1, false,
                              reinterpret_cast<std::int32_t*>(dummy), dummy);
        },
        Error::Code::InvalidArgument),
        "route_multi n_group=257 should throw InvalidArgument");
  CHECK(throws_code([&] {
          gpu_moe_route_multi(dummy, -1, 8, 4, false, 0, 0, false,
                              reinterpret_cast<std::int32_t*>(dummy), dummy);
        },
        Error::Code::InvalidArgument),
        "route_multi m=-1 should throw InvalidArgument");
  cudaFree(dummy);
}

void test_moe_batch_rows_ops() {
  std::printf("[test] gpu_gather_rows_f32 / gpu_scatter_add_rows_f32 / gpu_add_scaled_rows_f32\n");
  // ---- gather：含重复 idx、边界 0 / n_rows-1、m=0、越界异常、非默认 stream 顺序 ----
  {
    const std::int64_t n_rows = 10, cols = 13, m = 6;
    const std::vector<float> X = uniform_f32(n_rows * cols, 7801);
    const std::vector<std::int32_t> idx = {7, 0, 3, 9, 1, 1};
    float* dX = dalloc_and_copy(X);
    std::int32_t* dIdx = dalloc_and_copy(idx);
    float* dY = nullptr;
    cuda_check(cudaMalloc(&dY, (std::size_t)(m * cols) * sizeof(float)), "alloc gather Y");
    cuda_check(cudaMemset(dY, 0x5A, (std::size_t)(m * cols) * sizeof(float)), "memset gather Y");
    gpu_gather_rows_f32(dX, n_rows, cols, dIdx, m, dY, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync gather_rows_f32");
    std::vector<float> gy((std::size_t)(m * cols), -999.0f), cy((std::size_t)(m * cols));
    cuda_check(cudaMemcpy(gy.data(), dY, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H gather");
    for (std::int64_t j = 0; j < m; ++j) {
      for (std::int64_t c = 0; c < cols; ++c) {
        cy[(std::size_t)(j * cols + c)] = X[(std::size_t)(idx[(std::size_t)j] * cols + c)];
      }
    }
    CHECK(bitwise_mismatch_f32(gy, cy) == 0, "gpu_gather_rows_f32 bitwise mismatch");
    // m = 0：不修改 Y
    const std::vector<float> sentinel = {42.5f};
    cuda_check(cudaMemcpy(dY, sentinel.data(), sizeof(float), cudaMemcpyHostToDevice),
               "gather sentinel");
    gpu_gather_rows_f32(dX, n_rows, cols, dIdx, 0, dY, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync gather m=0");
    float back = 0.0f;
    cuda_check(cudaMemcpy(&back, dY, sizeof(float), cudaMemcpyDeviceToHost), "read sentinel");
    CHECK(back == 42.5f, "gather m=0 modified Y");
    // 真实形状 512x2048 m=64（含重复 idx）
    {
      const std::int64_t nr = 512, nc = 2048, mm = 64;
      std::vector<float> X2 = uniform_f32(nr * nc, 7802);
      std::vector<std::int32_t> idx2((std::size_t)mm);
      std::mt19937 rng(7803);
      for (std::int64_t j = 0; j < mm; ++j) idx2[(std::size_t)j] = (std::int32_t)(rng() % nr);
      idx2[0] = 0;
      idx2[1] = (std::int32_t)(nr - 1);
      float* dX2 = dalloc_and_copy(X2);
      std::int32_t* dIdx2 = dalloc_and_copy(idx2);
      float* dY2 = nullptr;
      cuda_check(cudaMalloc(&dY2, (std::size_t)(mm * nc) * sizeof(float)), "alloc gather2");
      gpu_gather_rows_f32(dX2, nr, nc, dIdx2, mm, dY2, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync gather2");
      std::vector<float> gy2((std::size_t)(mm * nc)), cy2((std::size_t)(mm * nc));
      cuda_check(cudaMemcpy(gy2.data(), dY2, gy2.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H gather2");
      for (std::int64_t j = 0; j < mm; ++j) {
        std::memcpy(cy2.data() + (std::size_t)j * (std::size_t)nc,
                    X2.data() + (std::size_t)idx2[(std::size_t)j] * (std::size_t)nc,
                    (std::size_t)nc * sizeof(float));
      }
      CHECK(bitwise_mismatch_f32(gy2, cy2) == 0, "gpu_gather_rows_f32 512x2048 bitwise mismatch");
      cudaFree(dX2);
      cudaFree(dIdx2);
      cudaFree(dY2);
    }
    // 非默认 stream：idx 先在该 stream 上 H2D，校验与 kernel 都必须看到新值。
    {
      cudaStream_t st = nullptr;
      cuda_check(cudaStreamCreate(&st), "stream create");
      std::int32_t* dIdx3 = nullptr;
      float* dY3 = nullptr;
      cuda_check(cudaMalloc(&dIdx3, 2 * sizeof(std::int32_t)), "alloc idx3");
      cuda_check(cudaMalloc(&dY3, (std::size_t)(2 * cols) * sizeof(float)), "alloc Y3");
      const std::vector<std::int32_t> idx3 = {4, 2};
      cuda_check(cudaMemcpyAsync(dIdx3, idx3.data(), 2 * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, st),
                 "async H2D idx3");
      gpu_gather_rows_f32(dX, n_rows, cols, dIdx3, 2, dY3, st);
      cuda_check(cudaStreamSynchronize(st), "stream sync gather3");
      std::vector<float> gy3((std::size_t)(2 * cols));
      cuda_check(cudaMemcpy(gy3.data(), dY3, gy3.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H gather3");
      bool ok = true;
      for (int j = 0; j < 2; ++j) {
        for (std::int64_t c = 0; c < cols; ++c) {
          if (gy3[(std::size_t)(j * cols + c)] !=
              X[(std::size_t)(idx3[(std::size_t)j] * cols + c)])
            ok = false;
        }
      }
      CHECK(ok, "gpu_gather_rows_f32 non-default stream ordering mismatch");
      cudaFree(dIdx3);
      cudaFree(dY3);
      cuda_check(cudaStreamDestroy(st), "stream destroy");
    }
    // 越界 / 几何异常
    const std::vector<std::int32_t> bad_neg = {2, -1, 3, 0, 1, 1};
    const std::vector<std::int32_t> bad_hi = {2, 10, 3, 0, 1, 1};
    std::int32_t* dBadNeg = dalloc_and_copy(bad_neg);
    std::int32_t* dBadHi = dalloc_and_copy(bad_hi);
    CHECK(throws_code([&] { gpu_gather_rows_f32(dX, n_rows, cols, dBadNeg, m, dY, nullptr); },
                      Error::Code::InvalidArgument),
          "gather idx=-1 should throw InvalidArgument");
    CHECK(throws_code([&] { gpu_gather_rows_f32(dX, n_rows, cols, dBadHi, m, dY, nullptr); },
                      Error::Code::InvalidArgument),
          "gather idx=n_rows should throw InvalidArgument");
    CHECK(throws_code([&] { gpu_gather_rows_f32(dX, 0, cols, dIdx, m, dY, nullptr); },
                      Error::Code::InvalidArgument),
          "gather n_rows=0 should throw InvalidArgument");
    CHECK(throws_code([&] { gpu_gather_rows_f32(dX, n_rows, 0, dIdx, m, dY, nullptr); },
                      Error::Code::InvalidArgument),
          "gather cols=0 should throw InvalidArgument");
    CHECK(throws_code([&] { gpu_gather_rows_f32(dX, n_rows, cols, dIdx, -1, dY, nullptr); },
                      Error::Code::InvalidArgument),
          "gather m=-1 should throw InvalidArgument");
    cudaFree(dBadNeg);
    cudaFree(dBadHi);
    cudaFree(dX);
    cudaFree(dIdx);
    cudaFree(dY);
  }
  // ---- scatter_add：逐元素与 CPU (__fmul_rn/__fadd_rn 同序) 逐位比对 ----
  {
    const std::int64_t n_rows = 10, cols = 13, m = 4;
    const std::vector<float> X = uniform_f32(m * cols, 7811);
    const std::vector<float> Y0 = uniform_f32(n_rows * cols, 7812);
    const std::vector<std::int32_t> idx = {7, 0, 3, 9};
    const std::vector<float> scale = {0.5f, -1.25f, 2.0f, 0.0f};
    float* dX = dalloc_and_copy(X);
    float* dY = dalloc_and_copy(Y0);
    std::int32_t* dIdx = dalloc_and_copy(idx);
    float* dScale = dalloc_and_copy(scale);
    gpu_scatter_add_rows_f32(dY, n_rows, cols, dX, dIdx, dScale, m, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync scatter_add");
    std::vector<float> gy((std::size_t)(n_rows * cols));
    cuda_check(cudaMemcpy(gy.data(), dY, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H scatter");
    std::vector<float> cy = Y0;
    for (std::int64_t j = 0; j < m; ++j) {
      const std::int64_t dst = idx[(std::size_t)j];
      for (std::int64_t c = 0; c < cols; ++c) {
        const float prod = scale[(std::size_t)j] * X[(std::size_t)(j * cols + c)];
        cy[(std::size_t)(dst * cols + c)] = cy[(std::size_t)(dst * cols + c)] + prod;
      }
    }
    CHECK(bitwise_mismatch_f32(gy, cy) == 0, "gpu_scatter_add_rows_f32 bitwise mismatch");
    // m = 0：不修改 Y
    {
      std::vector<float> Ys = {9.25f};
      float* dYs = dalloc_and_copy(Ys);
      gpu_scatter_add_rows_f32(dYs, n_rows, cols, dX, dIdx, dScale, 0, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync scatter m=0");
      float v = 0.0f;
      cuda_check(cudaMemcpy(&v, dYs, sizeof(float), cudaMemcpyDeviceToHost), "read scatter m=0");
      CHECK(v == 9.25f, "scatter_add m=0 modified Y");
      cudaFree(dYs);
    }
    // 重复 idx / 越界 抛 InvalidArgument
    const std::vector<std::int32_t> dup_idx = {7, 0, 7, 9};
    const std::vector<std::int32_t> oor_idx = {7, 0, 10, 9};
    std::int32_t* dDup = dalloc_and_copy(dup_idx);
    std::int32_t* dOor = dalloc_and_copy(oor_idx);
    CHECK(throws_code([&] {
            gpu_scatter_add_rows_f32(dY, n_rows, cols, dX, dDup, dScale, m, nullptr);
          },
          Error::Code::InvalidArgument),
          "scatter duplicate idx should throw InvalidArgument");
    CHECK(throws_code([&] {
            gpu_scatter_add_rows_f32(dY, n_rows, cols, dX, dOor, dScale, m, nullptr);
          },
          Error::Code::InvalidArgument),
          "scatter out-of-range idx should throw InvalidArgument");
    CHECK(throws_code([&] {
            gpu_scatter_add_rows_f32(dY, 0, cols, dX, dIdx, dScale, m, nullptr);
          },
          Error::Code::InvalidArgument),
          "scatter n_rows=0 should throw InvalidArgument");
    CHECK(throws_code([&] {
            gpu_scatter_add_rows_f32(dY, n_rows, cols, dX, dIdx, dScale, -1, nullptr);
          },
          Error::Code::InvalidArgument),
          "scatter m=-1 should throw InvalidArgument");
    // 真实形状：512x2048，m=200 唯一随机 idx
    {
      const std::int64_t nr = 512, nc = 2048, mm = 200;
      const std::vector<float> X2 = uniform_f32(mm * nc, 7813);
      const std::vector<float> Y02 = uniform_f32(nr * nc, 7814);
      std::vector<std::int32_t> idx2((std::size_t)mm);
      std::vector<float> sc2((std::size_t)mm);
      std::mt19937 rng(7815);
      std::uniform_real_distribution<float> sdist(-1.0f, 1.0f);
      std::vector<std::int32_t> perm((std::size_t)nr);
      for (std::int64_t i = 0; i < nr; ++i) perm[(std::size_t)i] = (std::int32_t)i;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (std::int64_t j = 0; j < mm; ++j) {
        idx2[(std::size_t)j] = perm[(std::size_t)j];
        sc2[(std::size_t)j] = sdist(rng);
      }
      float* dX2 = dalloc_and_copy(X2);
      float* dY2 = dalloc_and_copy(Y02);
      std::int32_t* dIdx2 = dalloc_and_copy(idx2);
      float* dSc2 = dalloc_and_copy(sc2);
      gpu_scatter_add_rows_f32(dY2, nr, nc, dX2, dIdx2, dSc2, mm, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync scatter2");
      std::vector<float> gy2((std::size_t)(nr * nc));
      cuda_check(cudaMemcpy(gy2.data(), dY2, gy2.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H scatter2");
      std::vector<float> cy2 = Y02;
      for (std::int64_t j = 0; j < mm; ++j) {
        const std::int64_t dst = idx2[(std::size_t)j];
        for (std::int64_t c = 0; c < nc; ++c) {
          const float prod = sc2[(std::size_t)j] * X2[(std::size_t)(j * nc + c)];
          cy2[(std::size_t)(dst * nc + c)] = cy2[(std::size_t)(dst * nc + c)] + prod;
        }
      }
      CHECK(bitwise_mismatch_f32(gy2, cy2) == 0, "scatter_add 512x2048 bitwise mismatch");
      cudaFree(dX2);
      cudaFree(dY2);
      cudaFree(dIdx2);
      cudaFree(dSc2);
    }
    cudaFree(dX);
    cudaFree(dY);
    cudaFree(dIdx);
    cudaFree(dScale);
    cudaFree(dDup);
    cudaFree(dOor);
  }
  // ---- add_scaled_rows：m={0,1,8,9,63}、cols=13/512、Y 与 X 别名 ----
  {
    const int ms[] = {0, 1, 8, 9, 63};
    for (std::int64_t cols : {(std::int64_t)13, (std::int64_t)512}) {
      for (int m : ms) {
        const std::int64_t mm = std::max(1, m);
        const std::vector<float> X = uniform_f32((std::int64_t)mm * cols, 7820u + (std::uint32_t)m);
        const std::vector<float> Y0 = uniform_f32((std::int64_t)mm * cols,
                                                  7821u + (std::uint32_t)(m + cols));
        const std::vector<float> scale =
            uniform_f32((std::int64_t)mm, 7822u + (std::uint32_t)(m + cols));
        float* dX = dalloc_and_copy(X);
        float* dY = dalloc_and_copy(Y0);
        float* dS = dalloc_and_copy(scale);
        gpu_add_scaled_rows_f32(dY, m, cols, dX, dS, nullptr);
        cuda_check(cudaDeviceSynchronize(), "sync add_scaled_rows");
        std::vector<float> gy((std::size_t)((std::int64_t)mm * cols));
        cuda_check(cudaMemcpy(gy.data(), dY, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2H add_scaled");
        if (m == 0) {
          CHECK(bitwise_mismatch_f32(gy, Y0) == 0, "add_scaled_rows m=0 modified Y");
        } else {
          std::vector<float> cy = Y0;
          for (int j = 0; j < m; ++j) {
            for (std::int64_t c = 0; c < cols; ++c) {
              const std::size_t off = (std::size_t)((std::int64_t)j * cols + c);
              const float prod = scale[(std::size_t)j] * X[off];
              cy[off] = cy[off] + prod;
            }
          }
          CHECK(bitwise_mismatch_f32(gy, cy) == 0, "add_scaled_rows bitwise mismatch m=%d cols=%lld",
                m, (long long)cols);
        }
        cudaFree(dX);
        cudaFree(dY);
        cudaFree(dS);
      }
    }
    // 别名：Y == X（原地 Y += scale*Y）
    {
      const std::int64_t m = 8, cols = 13;
      const std::vector<float> Y0 = uniform_f32(m * cols, 7830);
      const std::vector<float> scale = uniform_f32(m, 7831);
      float* dBuf = dalloc_and_copy(Y0);
      float* dS = dalloc_and_copy(scale);
      gpu_add_scaled_rows_f32(dBuf, m, cols, dBuf, dS, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync add_scaled alias");
      std::vector<float> gy((std::size_t)(m * cols));
      cuda_check(cudaMemcpy(gy.data(), dBuf, gy.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H add_scaled alias");
      std::vector<float> cy = Y0;
      for (std::int64_t j = 0; j < m; ++j) {
        for (std::int64_t c = 0; c < cols; ++c) {
          const std::size_t off = (std::size_t)(j * cols + c);
          const float prod = scale[(std::size_t)j] * Y0[off];
          cy[off] = cy[off] + prod;
        }
      }
      CHECK(bitwise_mismatch_f32(gy, cy) == 0, "add_scaled_rows alias Y==X bitwise mismatch");
      cudaFree(dBuf);
      cudaFree(dS);
    }
    float* dummy = nullptr;
    cuda_check(cudaMalloc(&dummy, 64 * sizeof(float)), "alloc dummy a");
    cuda_check(cudaMemset(dummy, 0, 64 * sizeof(float)), "zero dummy a");
    CHECK(throws_code([&] { gpu_add_scaled_rows_f32(dummy, 4, 0, dummy, dummy, nullptr); },
                      Error::Code::InvalidArgument),
          "add_scaled_rows cols=0 should throw InvalidArgument");
    CHECK(throws_code([&] { gpu_add_scaled_rows_f32(dummy, -1, 4, dummy, dummy, nullptr); },
                      Error::Code::InvalidArgument),
          "add_scaled_rows m=-1 should throw InvalidArgument");
    cudaFree(dummy);
  }
  std::printf("  gpu_gather/scatter_add/add_scaled_rows_f32: bitwise vs CPU OK "
              "(incl. boundaries/OOB/dup_idx/alias/stream)\n");
}

int main() {
  std::printf("pt10_test_gpu_ops start\n");
  test_elementwise();
  test_rmsnorm_l2norm();
  test_rope();
  test_conv1d_silu();
  test_gdn_gate();
  test_gdn_state_and_out_norm();
  test_full_attn();
  test_full_attn_variants();
  test_moe_route();
  test_moe_route_parallel_parity();
  test_qsa_select();
  test_qsa_select_parity();
  test_qsa_expand_mask();
  test_hc();
  test_embedding_finalnorm_lmhead();
  test_real_geometry_ops();
  test_additive_small_ops();
  test_moe_batch_gemv_f32_multi();
  test_moe_batch_gemv_quant_multi();
  test_moe_batch_route_multi();
  test_moe_batch_rows_ops();
  test_fused_layers();
  // 退出码语义：合成路径有失败 → 1（优先，不被 SKIP 掩盖）；
  // 合成路径全过且真实 gate 被跳过 → 77（ctest SKIP_RETURN_CODE）；全过 → 0。
  const bool gate_skipped = test_real_weights_gate();
  std::printf("pt10_test_gpu_ops done: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  if (g_fail != 0) return 1;
  return gate_skipped ? 77 : 0;
}
