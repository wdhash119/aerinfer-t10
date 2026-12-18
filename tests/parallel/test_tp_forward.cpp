// SPDX-License-Identifier: Apache-2.0
// T-3 / M2-3 Phase A 层内数值自测：分片后 TP 前向（含 allreduce）== 单 rank 全量前向。
//
// 进程模型与 test_comm.cpp 相同：父进程 fork 出 nranks 个子进程，每进程一个 rank。
//   rank 数：PT10_TEST_NRANKS=2|4（默认 2）；未设 CUDA_VISIBLE_DEVICES 时默认 "1,2"。
//   4-rank 需四卡（显式 CUDA_VISIBLE_DEVICES=0,1,2,3 + PT10_TEST_NRANKS=4）。
//
// 合成小模型（不读真实权重，不依赖 src/model）：hidden=64, 中间维=96, vocab=128,
//   n_heads=4, head_dim=16, n_kv_heads=2, 2 层（layer0 GDN, layer1 FullAttn），两层都是
//   dense MLP（moe.first_layer=2），无 HC；ShardPlan 由 build_shard_plan 现算，
//   分片区间全部来自 TpWeightProvider。
//
// 两个 phase（都由全部 rank 同步跑，否则集合通信会死锁；child 有 alarm(240) 看门狗）：
//   p1-ipc-auto：默认 Auto（<=16 KiB one-shot / >16 KiB push+reduce）下：
//     A) RowSplit 线性（ffn_gate 行切）：本地 GEMM 结果 == 全量 CPU 参考的对应行（整数逐位），
//        allgather 拼回后 == 全量参考（逐位）。
//     B) ColSplit 线性（ffn_down 列切）+ tp_allreduce_sum（256 B → one-shot）：
//        归约后 == 全量参考（整数逐位）。
//     C) MLP 单元：gate/up RowSplit → GPU SiLU*up → down ColSplit（列区间与 gate 行区间对齐）
//        → allreduce(hidden) → 与全量 MLP CPU 参考对比（容差 1e-4）。
//     D) 大消息 allreduce：8192 行输出 = 32 KiB partial（>16 KiB → PushReduce 两趟），
//        整数逐位相等；确认 tp_allreduce_is_oneshot(32768)==false 而 16384==true。
//     E) 模拟多层循环：L=6 层 × T=4 token，每层 2 次 allreduce（attn_output-like ColSplit +
//        MLP down ColSplit）共 48 轮；不卡死、exchange_rounds 增量 == 48、结果 == CPU 参考。
//   p2-host-staging：显式 Collectives::HostStaging（POSIX shm）重跑 C + 短循环（L=2,T=1），
//     验证 P2P 不通时的降级路径数值同样正确。
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "tp_forward.hpp"
#include "tp_forward_kernels.hpp"

using namespace pt10;
using namespace pt10::parallel;

namespace {

int g_checks = 0;
int g_fail = 0;
int g_rank = 0;
bool g_verbose = false;

#define CHECK(cond)                                                                          \
  do {                                                                                       \
    ++g_checks;                                                                              \
    if (!(cond)) {                                                                           \
      ++g_fail;                                                                              \
      std::printf("[rank %d] FAIL %s:%d  %s\n", g_rank, __FILE__, __LINE__, #cond);          \
      std::fflush(stdout);                                                                   \
    }                                                                                        \
  } while (0)

// 确定性伪随机整数（跨 rank / 跨进程一致）。
float ival(std::size_t idx, int lo, int hi) {
  std::uint32_t h = static_cast<std::uint32_t>(idx) * 2654435761u + 1013904223u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  return static_cast<float>(lo + static_cast<int>(h % static_cast<std::uint32_t>(hi - lo + 1)));
}

float* dev_alloc(std::size_t n_floats) {
  float* p = nullptr;
  if (cudaMalloc(&p, n_floats * sizeof(float)) != cudaSuccess) {
    std::printf("[rank %d] cudaMalloc(%zu) failed\n", g_rank, n_floats);
    return nullptr;
  }
  return p;
}

float* dev_upload(const std::vector<float>& h) {
  float* p = dev_alloc(h.size());
  if (p == nullptr) return nullptr;
  if (cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    std::printf("[rank %d] H2D failed (%zu floats)\n", g_rank, h.size());
    return nullptr;
  }
  return p;
}

std::vector<float> dev_download(const float* d, std::size_t n) {
  std::vector<float> h(n);
  if (cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("[rank %d] D2H failed (%zu floats)\n", g_rank, n);
  }
  return h;
}

std::vector<float> cpu_gemv(const std::vector<float>& W, int rows, int cols, const float* x) {
  std::vector<float> y(static_cast<std::size_t>(rows), 0.0f);
  for (int r = 0; r < rows; ++r) {
    const float* wr = W.data() + static_cast<std::size_t>(r) * cols;
    float acc = 0.0f;
    for (int j = 0; j < cols; ++j) acc += wr[j] * x[j];
    y[static_cast<std::size_t>(r)] = acc;
  }
  return y;
}

float silu_cpu(float g) { return g / (1.0f + std::exp(-g)); }

bool vec_exact(const std::vector<float>& got, const std::vector<float>& want, const char* tag) {
  if (got.size() != want.size()) {
    std::printf("[rank %d] %s: size %zu != %zu\n", g_rank, tag, got.size(), want.size());
    return false;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      std::printf("[rank %d] %s: mismatch at %zu got=%f want=%f\n", g_rank, tag, i,
                  static_cast<double>(got[i]), static_cast<double>(want[i]));
      return false;
    }
  }
  return true;
}

bool vec_close(const std::vector<float>& got, const std::vector<float>& want, double abs_tol,
               double rel_tol, const char* tag) {
  if (got.size() != want.size()) {
    std::printf("[rank %d] %s: size %zu != %zu\n", g_rank, tag, got.size(), want.size());
    return false;
  }
  double max_abs = 0.0, max_rel = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    const double s = std::fabs(static_cast<double>(want[i]));
    const double r = d / (s > 1e-30 ? s : 1e-30);
    if (d > max_abs) max_abs = d;
    if (s > 1e-6 && r > max_rel) max_rel = r;
    if (d > abs_tol + rel_tol * s) {
      std::printf("[rank %d] %s: mismatch at %zu got=%.8g want=%.8g (abs=%.3e rel=%.3e)\n", g_rank,
                  tag, i, static_cast<double>(got[i]), static_cast<double>(want[i]), d, r);
      return false;
    }
  }
  if (g_verbose) {
    std::printf("[rank %d] %s: n=%zu max_abs=%.3e max_rel=%.3e PASS\n", g_rank, tag, got.size(),
                max_abs, max_rel);
  }
  return true;
}

// 合成模型几何（与 make_small_profile / 真实 GGUF 命名对齐的张量名）。
constexpr int kH = 64;   // hidden
constexpr int kI = 96;   // mlp intermediate
constexpr int kV = 128;  // vocab

arch::Profile make_small_profile() {
  arch::Profile p;
  p.kind = arch::ModelKind::Qwen4ExpMoE;
  p.gguf_architecture = "qwen4exp";
  p.model_name = "synthetic-small-tp";
  p.n_layers = 2;
  p.hidden = kH;
  p.vocab = kV;
  p.context_train = 4096;
  auto& a = p.attn;
  a.n_heads = 4;
  a.n_kv_heads = 2;
  a.head_dim = 16;
  a.qsa_enabled = false;
  a.gdn_num_k_heads = 2;
  a.gdn_num_v_heads = 4;
  a.gdn_head_qk = 16;
  a.gdn_head_v = 16;
  a.gdn_conv_kernel = 4;
  a.rope_theta = 1.0e7f;
  p.mlp.intermediate = kI;
  p.mlp.activation = "silu";
  p.moe.n_experts = 4;
  p.moe.experts_per_token = 2;
  p.moe.shared_experts = 1;
  p.moe.intermediate = 32;
  p.moe.first_layer = 2;  // 两层都是 dense MLP
  p.moe.score_function = "softmax";
  p.ple.enabled = false;
  p.hc_count = 0;
  p.layer_kinds = {arch::LayerKind::LinearAttn, arch::LayerKind::FullAttn};
  p.layer_has_ple = {false, false};
  return p;
}

// ---- A) RowSplit 线性 + allgather（逐位）----
bool test_row_split(int dev, RankRuntime& rt, const TpWeightProvider& pv) {
  TpWeightView v = pv.view_layer(1, "ffn_gate.weight", kH, kI);
  CHECK(v.mode == TpShardMode::RowSplit && v.listed && v.owned);
  const int r0 = static_cast<int>(v.rows_begin);
  const int nloc = static_cast<int>(v.rows_end - v.rows_begin);
  if (nloc <= 0) return false;

  std::vector<float> W(static_cast<std::size_t>(kI) * kH);
  for (int r = 0; r < kI; ++r) {
    for (int k = 0; k < kH; ++k) {
      W[static_cast<std::size_t>(r) * kH + k] = ival(static_cast<std::size_t>(r) * kH + k, -2, 2);
    }
  }
  std::vector<float> x(kH);
  for (int k = 0; k < kH; ++k) x[k] = ival(1000 + static_cast<std::size_t>(k), -3, 3);

  std::vector<float> Wl(static_cast<std::size_t>(nloc) * kH);
  for (int i = 0; i < nloc; ++i) {
    std::memcpy(&Wl[static_cast<std::size_t>(i) * kH],
                &W[static_cast<std::size_t>(r0 + i) * kH], kH * sizeof(float));
  }
  float* dW = dev_upload(Wl);
  float* dx = dev_upload(x);
  float* dy = dev_alloc(static_cast<std::size_t>(nloc));
  testkernels::gemv_local(dW, dx, dy, nloc, kH);
  std::vector<float> yloc = dev_download(dy, static_cast<std::size_t>(nloc));

  const std::vector<float> yref = cpu_gemv(W, kI, kH, x.data());
  std::vector<float> yref_slice(yloc.size());
  for (int i = 0; i < nloc; ++i) yref_slice[static_cast<std::size_t>(i)] = yref[r0 + i];
  bool ok = vec_exact(yloc, yref_slice, "A row-split local rows");

  // allgather 拼回全量：whole 必须是 tp * local
  float* dwhole = dev_alloc(kI);
  DeviceBuffer local_buf(dy, static_cast<std::size_t>(nloc) * sizeof(float), dev);
  DeviceBuffer whole_buf(dwhole, static_cast<std::size_t>(kI) * sizeof(float), dev);
  tp_allgather_rows(rt, local_buf, whole_buf);
  std::vector<float> ygather = dev_download(dwhole, kI);
  ok = vec_exact(ygather, yref, "A allgather full row-split output") && ok;
  if (g_verbose) {
    std::printf("[rank %d] A row-split: rank rows [%d,%d) nloc=%d exact=%s\n", g_rank, r0,
                r0 + nloc, nloc, ok ? "PASS" : "FAIL");
  }
  cudaFree(dW);
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dwhole);
  return ok;
}

// ---- B) ColSplit 线性 + allreduce（one-shot，逐位）----
bool test_col_split(int dev, RankRuntime& rt, const TpWeightProvider& pv) {
  (void)dev;
  TpWeightView vg = pv.view_layer(1, "ffn_gate.weight", kH, kI);
  TpWeightView vd = pv.view_layer(1, "ffn_down.weight", kI, kH);
  CHECK(vd.mode == TpShardMode::ColSplit && vd.listed && vd.owned);
  CHECK(vd.needs_allreduce);
  CHECK(vd.allreduce_floats == static_cast<std::uint64_t>(kH));
  // down 的列区间必须和 gate 的行区间对齐（同一 split_range）
  CHECK(vd.cols_begin == vg.rows_begin && vd.cols_end == vg.rows_end);
  const int c0 = static_cast<int>(vd.cols_begin);
  const int kl = static_cast<int>(vd.cols_end - vd.cols_begin);
  CHECK(kl > 0);
  CHECK(tp_allreduce_is_oneshot(static_cast<std::size_t>(kH) * sizeof(float)));

  std::vector<float> W(static_cast<std::size_t>(kH) * kI);
  for (int r = 0; r < kH; ++r) {
    for (int k = 0; k < kI; ++k) {
      W[static_cast<std::size_t>(r) * kI + k] = ival(50000 + static_cast<std::size_t>(r) * kI + k, -2, 2);
    }
  }
  std::vector<float> x(kI);
  for (int k = 0; k < kI; ++k) x[k] = ival(2000 + static_cast<std::size_t>(k), -3, 3);

  std::vector<float> Wl(static_cast<std::size_t>(kH) * kl);
  for (int r = 0; r < kH; ++r) {
    std::memcpy(&Wl[static_cast<std::size_t>(r) * kl], &W[static_cast<std::size_t>(r) * kI + c0],
                static_cast<std::size_t>(kl) * sizeof(float));
  }
  std::vector<float> xl(x.begin() + c0, x.begin() + c0 + kl);

  float* dW = dev_upload(Wl);
  float* dx = dev_upload(xl);
  float* dy = dev_alloc(kH);
  testkernels::gemv_local(dW, dx, dy, kH, kl);  // 本地 partial
  tp_allreduce_sum(rt, dy, kH);                 // in-place 归约
  std::vector<float> y = dev_download(dy, kH);

  const std::vector<float> yref = cpu_gemv(W, kH, kI, x.data());
  const bool ok = vec_exact(y, yref, "B col-split + allreduce");
  if (g_verbose) {
    std::printf("[rank %d] B col-split: cols [%d,%d) kl=%d allreduce(%d floats, one-shot) exact=%s\n",
                g_rank, c0, c0 + kl, kl, kH, ok ? "PASS" : "FAIL");
  }
  cudaFree(dW);
  cudaFree(dx);
  cudaFree(dy);
  return ok;
}

// ---- C) MLP 单元：RowSplit gate/up → SiLU → ColSplit down + allreduce(hidden) ----
bool test_mlp_unit(RankRuntime& rt, const TpWeightProvider& pv, const char* tag) {
  TpWeightView vg = pv.view_layer(1, "ffn_gate.weight", kH, kI);
  TpWeightView vu = pv.view_layer(1, "ffn_up.weight", kH, kI);
  TpWeightView vd = pv.view_layer(1, "ffn_down.weight", kI, kH);
  CHECK(vg.mode == TpShardMode::RowSplit);
  CHECK(vu.rows_begin == vg.rows_begin && vu.rows_end == vg.rows_end);
  CHECK(vd.mode == TpShardMode::ColSplit);
  CHECK(vd.cols_begin == vg.rows_begin && vd.cols_end == vg.rows_end);
  const int r0 = static_cast<int>(vg.rows_begin);
  const int nloc = static_cast<int>(vg.rows_end - vg.rows_begin);
  if (nloc <= 0) return false;

  auto make_w = [&](int rows, int cols, std::size_t salt) {
    std::vector<float> W(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        W[static_cast<std::size_t>(r) * cols + c] = ival(salt + static_cast<std::size_t>(r) * cols + c, -100, 100) / 100.0f;
      }
    }
    return W;
  };
  const std::vector<float> Wg = make_w(kI, kH, 100000);
  const std::vector<float> Wu = make_w(kI, kH, 200000);
  const std::vector<float> Wd = make_w(kH, kI, 300000);
  std::vector<float> x(kH);
  for (int k = 0; k < kH; ++k) x[k] = ival(3000 + static_cast<std::size_t>(k), -100, 100) / 100.0f;

  // 本 rank 的紧凑分片
  std::vector<float> Wgl(static_cast<std::size_t>(nloc) * kH), Wul(static_cast<std::size_t>(nloc) * kH);
  for (int i = 0; i < nloc; ++i) {
    std::memcpy(&Wgl[static_cast<std::size_t>(i) * kH],
                &Wg[static_cast<std::size_t>(r0 + i) * kH], kH * sizeof(float));
    std::memcpy(&Wul[static_cast<std::size_t>(i) * kH],
                &Wu[static_cast<std::size_t>(r0 + i) * kH], kH * sizeof(float));
  }
  std::vector<float> Wdl(static_cast<std::size_t>(kH) * nloc);
  for (int r = 0; r < kH; ++r) {
    std::memcpy(&Wdl[static_cast<std::size_t>(r) * nloc],
                &Wd[static_cast<std::size_t>(r) * kI + r0],
                static_cast<std::size_t>(nloc) * sizeof(float));
  }

  float* dWg = dev_upload(Wgl);
  float* dWu = dev_upload(Wul);
  float* dWd = dev_upload(Wdl);
  float* dx = dev_upload(x);
  float* dact = dev_alloc(nloc);
  float* dy = dev_alloc(kH);
  testkernels::gate_up_silu(dWg, dWu, dx, dact, nloc, kH);
  testkernels::gemv_local(dWd, dact, dy, kH, nloc);
  tp_allreduce_sum(rt, dy, kH);
  std::vector<float> y = dev_download(dy, kH);

  // CPU 全量参考 MLP
  const std::vector<float> g = cpu_gemv(Wg, kI, kH, x.data());
  const std::vector<float> u = cpu_gemv(Wu, kI, kH, x.data());
  std::vector<float> act(kI);
  for (int i = 0; i < kI; ++i) act[static_cast<std::size_t>(i)] = silu_cpu(g[static_cast<std::size_t>(i)]) * u[static_cast<std::size_t>(i)];
  const std::vector<float> yref = cpu_gemv(Wd, kH, kI, act.data());
  const bool ok = vec_close(y, yref, 1e-4, 1e-4, tag);
  if (g_verbose) {
    std::printf("[rank %d] %s: MLP unit nloc=%d allreduce(%d floats) %s\n", g_rank, tag, nloc, kH,
                ok ? "PASS" : "FAIL");
  }
  cudaFree(dWg);
  cudaFree(dWu);
  cudaFree(dWd);
  cudaFree(dx);
  cudaFree(dact);
  cudaFree(dy);
  return ok;
}

// ---- D) 大消息 allreduce（>16 KiB → PushReduce 两趟），逐位 ----
bool test_large_pushreduce(RankRuntime& rt, int nranks) {
  const int N = 8192;  // 输出行数；partial = 32 KiB > 16 KiB
  const int K = 32;
  const std::size_t bytes = static_cast<std::size_t>(N) * sizeof(float);
  CHECK(!tp_allreduce_is_oneshot(bytes));
  CHECK(tp_allreduce_is_oneshot(16384));
  CHECK(!tp_allreduce_is_oneshot(16388));
  // 该张量不在 ShardPlan 表里（只测 allreduce 大消息路径），按与其他表项相同的均匀切口径手算。
  const int base = K / nranks;
  const int rem = K % nranks;
  const int tp_rank = static_cast<int>(rt.rank() % static_cast<std::uint32_t>(nranks));
  const int c0 = tp_rank * base + (tp_rank < rem ? tp_rank : rem);
  const int kl = base + (tp_rank < rem ? 1 : 0);

  std::vector<float> W(static_cast<std::size_t>(N) * K);
  for (int r = 0; r < N; ++r) {
    for (int k = 0; k < K; ++k) {
      W[static_cast<std::size_t>(r) * K + k] = ival(700000 + static_cast<std::size_t>(r) * K + k, -2, 2);
    }
  }
  std::vector<float> x(K);
  for (int k = 0; k < K; ++k) x[k] = ival(4000 + static_cast<std::size_t>(k), -3, 3);

  std::vector<float> Wl(static_cast<std::size_t>(N) * kl);
  for (int r = 0; r < N; ++r) {
    std::memcpy(&Wl[static_cast<std::size_t>(r) * kl], &W[static_cast<std::size_t>(r) * K + c0],
                static_cast<std::size_t>(kl) * sizeof(float));
  }
  std::vector<float> xl(x.begin() + c0, x.begin() + c0 + kl);

  float* dW = dev_upload(Wl);
  float* dx = dev_upload(xl);
  float* dy = dev_alloc(N);
  testkernels::gemv_local(dW, dx, dy, N, kl);
  tp_allreduce_sum(rt, dy, static_cast<std::size_t>(N));
  std::vector<float> y = dev_download(dy, N);

  const std::vector<float> yref = cpu_gemv(W, N, K, x.data());
  const bool ok = vec_exact(y, yref, "D push-reduce 32 KiB");
  if (g_verbose) {
    std::printf("[rank %d] D push-reduce: partial=%zu B (>16 KiB) N=%d cols [%d,%d) exact=%s\n",
                g_rank, bytes, N, c0, c0 + kl, ok ? "PASS" : "FAIL");
  }
  cudaFree(dW);
  cudaFree(dx);
  cudaFree(dy);
  return ok;
}

// ---- E) 多层循环：每层 2 次 allreduce（attn_output-like + MLP down），L 层 × T token ----
bool test_layer_loop(RankRuntime& rt, const TpWeightProvider& pv, int L, int T, const char* tag) {
  TpWeightView vao = pv.view_layer(1, "attn_output.weight", kH, kH);  // ne0=q_dim=4*16=64=kH
  TpWeightView vg = pv.view_layer(1, "ffn_gate.weight", kH, kI);
  TpWeightView vu = pv.view_layer(1, "ffn_up.weight", kH, kI);
  TpWeightView vd = pv.view_layer(1, "ffn_down.weight", kI, kH);
  CHECK(vao.mode == TpShardMode::ColSplit && vao.needs_allreduce);
  CHECK(vao.allreduce_floats == static_cast<std::uint64_t>(kH));
  CHECK(vd.mode == TpShardMode::ColSplit && vd.cols_begin == vg.rows_begin &&
        vd.cols_end == vg.rows_end);
  const int c0 = static_cast<int>(vao.cols_begin);
  const int kl_ao = static_cast<int>(vao.cols_end - vao.cols_begin);
  const int r0 = static_cast<int>(vg.rows_begin);
  const int nloc = static_cast<int>(vg.rows_end - vg.rows_begin);
  if (kl_ao <= 0 || nloc <= 0) return false;

  auto make_w = [&](int rows, int cols, std::size_t salt) {
    std::vector<float> W(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        W[static_cast<std::size_t>(r) * cols + c] = ival(salt + static_cast<std::size_t>(r) * cols + c, -100, 100) / 100.0f;
      }
    }
    return W;
  };
  const std::vector<float> Wao = make_w(kH, kH, 400000);
  const std::vector<float> Wg = make_w(kI, kH, 500000);
  const std::vector<float> Wu = make_w(kI, kH, 600000);
  const std::vector<float> Wd = make_w(kH, kI, 700000);
  std::vector<float> x0(kH);
  for (int k = 0; k < kH; ++k) x0[k] = ival(5000 + static_cast<std::size_t>(k), -100, 100) / 100.0f;

  // 本地分片
  std::vector<float> Waol(static_cast<std::size_t>(kH) * kl_ao);
  for (int r = 0; r < kH; ++r) {
    std::memcpy(&Waol[static_cast<std::size_t>(r) * kl_ao],
                &Wao[static_cast<std::size_t>(r) * kH + c0],
                static_cast<std::size_t>(kl_ao) * sizeof(float));
  }
  std::vector<float> Wgl(static_cast<std::size_t>(nloc) * kH), Wul(static_cast<std::size_t>(nloc) * kH);
  for (int i = 0; i < nloc; ++i) {
    std::memcpy(&Wgl[static_cast<std::size_t>(i) * kH],
                &Wg[static_cast<std::size_t>(r0 + i) * kH], kH * sizeof(float));
    std::memcpy(&Wul[static_cast<std::size_t>(i) * kH],
                &Wu[static_cast<std::size_t>(r0 + i) * kH], kH * sizeof(float));
  }
  std::vector<float> Wdl(static_cast<std::size_t>(kH) * nloc);
  for (int r = 0; r < kH; ++r) {
    std::memcpy(&Wdl[static_cast<std::size_t>(r) * nloc],
                &Wd[static_cast<std::size_t>(r) * kI + r0],
                static_cast<std::size_t>(nloc) * sizeof(float));
  }

  float* dWao = dev_upload(Waol);
  float* dWg = dev_upload(Wgl);
  float* dWu = dev_upload(Wul);
  float* dWd = dev_upload(Wdl);
  float* dx = dev_alloc(kH);
  float* dxao = dev_alloc(kl_ao);
  float* dact = dev_alloc(nloc);
  float* dy1 = dev_alloc(kH);
  float* dy2 = dev_alloc(kH);

  std::vector<float> x = x0;
  const std::uint64_t rounds_before = rt.exchange_rounds();
  bool ok = true;
  for (int l = 0; l < L; ++l) {
    for (int t = 0; t < T; ++t) {
      // 1) attn_output-like：列切 x[c0:c0+kl] -> partial(H) -> allreduce
      if (cudaMemcpy(dxao, x.data() + c0, static_cast<std::size_t>(kl_ao) * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
      }
      testkernels::gemv_local(dWao, dxao, dy1, kH, kl_ao);
      tp_allreduce_sum(rt, dy1, kH);
      std::vector<float> y1 = dev_download(dy1, kH);
      // 2) MLP：gate/up RowSplit -> SiLU*up -> down ColSplit -> partial(H) -> allreduce
      if (cudaMemcpy(dx, x.data(), static_cast<std::size_t>(kH) * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
      }
      testkernels::gate_up_silu(dWg, dWu, dx, dact, nloc, kH);
      testkernels::gemv_local(dWd, dact, dy2, kH, nloc);
      tp_allreduce_sum(rt, dy2, kH);
      std::vector<float> y2 = dev_download(dy2, kH);
      for (int i = 0; i < kH; ++i) {
        x[static_cast<std::size_t>(i)] += y1[static_cast<std::size_t>(i)] + y2[static_cast<std::size_t>(i)];
      }
    }
  }
  const std::uint64_t rounds_delta = rt.exchange_rounds() - rounds_before;
  CHECK(rounds_delta == static_cast<std::uint64_t>(L) * static_cast<std::uint64_t>(T) * 2u);

  // CPU 参考：同一循环（全量权重）
  std::vector<float> xr = x0;
  for (int l = 0; l < L; ++l) {
    for (int t = 0; t < T; ++t) {
      const std::vector<float> y1 = cpu_gemv(Wao, kH, kH, xr.data());
      const std::vector<float> g = cpu_gemv(Wg, kI, kH, xr.data());
      const std::vector<float> u = cpu_gemv(Wu, kI, kH, xr.data());
      std::vector<float> act(kI);
      for (int i = 0; i < kI; ++i) act[static_cast<std::size_t>(i)] = silu_cpu(g[static_cast<std::size_t>(i)]) * u[static_cast<std::size_t>(i)];
      const std::vector<float> y2 = cpu_gemv(Wd, kH, kI, act.data());
      for (int i = 0; i < kH; ++i) xr[static_cast<std::size_t>(i)] += y1[static_cast<std::size_t>(i)] + y2[static_cast<std::size_t>(i)];
    }
  }
  ok = vec_close(x, xr, 2e-4, 2e-4, tag) && ok;
  if (g_verbose) {
    std::printf("[rank %d] %s: L=%d T=%d allreduce_rounds_delta=%llu (expect %d) %s\n", g_rank, tag,
                L, T, static_cast<unsigned long long>(rounds_delta), L * T * 2,
                ok ? "PASS" : "FAIL");
  }
  cudaFree(dWao);
  cudaFree(dWg);
  cudaFree(dWu);
  cudaFree(dWd);
  cudaFree(dx);
  cudaFree(dxao);
  cudaFree(dact);
  cudaFree(dy1);
  cudaFree(dy2);
  return ok;
}

struct PhaseSpec {
  std::string name;
  Collectives kind = Collectives::Auto;
};

bool run_phase(int rank, int dev, int nranks, const std::string& key_base, const PhaseSpec& phase,
               const arch::Profile& p,
               const std::function<bool(RankRuntime&, const TpWeightProvider&)>& body) {
  Topology t = parse_topology(nranks == 2 ? "tp2" : "tp4", static_cast<std::uint32_t>(nranks));
  t.rendezvous = "ipc";
  const std::string key = key_base + "-" + phase.name;
  setenv("PT10_RDZV_KEY", key.c_str(), 1);
  setenv("PT10_TP_TIMING", "0", 1);
  ::unsetenv("PT10_FORCE_HOST_STAGING");

  DeviceArena* arena = new DeviceArena(dev, 96u << 20);
  RankRuntime::Options o;
  o.topology = t;
  o.rank = static_cast<std::uint32_t>(rank);
  o.collectives = phase.kind;
  o.exchange_pool_bytes = 32u << 20;
  std::unique_ptr<RankRuntime> rt;
  std::string threw;
  try {
    rt = RankRuntime::bootstrap(o, *arena);
    rt->attach_profile(p);
  } catch (const Error& e) {
    threw = e.what();
  } catch (const std::exception& e) {
    threw = e.what();
  }
  if (!threw.empty()) {
    std::printf("[rank %d] phase %s bootstrap failed: %s\n", rank, phase.name.c_str(), threw.c_str());
    std::fflush(stdout);
    return false;
  }
  TpWeightProvider pv(*rt);
  if (g_verbose) {
    std::printf("[rank %d] phase %s: bootstrap OK tp=%u tp_rank=%u layers=%zu collectives=%d\n",
                rank, phase.name.c_str(), pv.tp(), pv.tp_rank(), pv.plan().layers.size(),
                static_cast<int>(phase.kind));
    std::fflush(stdout);
  }
  const bool ok = body(*rt, pv);
  rt->barrier();
  cudaDeviceSynchronize();
  return ok;
}

int run_worker(int rank, int nranks, const std::string& key_base) {
  g_rank = rank;
  g_verbose = (rank == 0);
  const arch::Profile p = make_small_profile();
  const int dev = rank;  // CUDA_VISIBLE_DEVICES 映射后各 rank 的可见设备就是自己的 dev
  bool all_ok = true;

  // ---- p1: ipc + Auto ----
  all_ok = run_phase(rank, dev, nranks, key_base, PhaseSpec{"p1-ipc-auto", Collectives::Auto}, p,
                     [&](RankRuntime& rt, const TpWeightProvider& pv) {
                       bool ok = true;
                       ok = test_row_split(dev, rt, pv) && ok;
                       ok = test_col_split(dev, rt, pv) && ok;
                       ok = test_mlp_unit(rt, pv, "p1 MLP-unit") && ok;
                       ok = test_large_pushreduce(rt, nranks) && ok;
                       ok = test_layer_loop(rt, pv, /*L=*/6, /*T=*/4, "p1 layer-loop") && ok;
                       return ok;
                     }) &&
             all_ok;

  // ---- p2: 显式 HostStaging（P2P 不通降级路径）----
  all_ok = run_phase(rank, dev, nranks, key_base,
                     PhaseSpec{"p2-host-staging", Collectives::HostStaging}, p,
                     [&](RankRuntime& rt, const TpWeightProvider& pv) {
                       bool ok = true;
                       ok = test_mlp_unit(rt, pv, "p2(HostStaging) MLP-unit") && ok;
                       ok = test_layer_loop(rt, pv, /*L=*/2, /*T=*/1,
                                            "p2(HostStaging) layer-loop") && ok;
                       return ok;
                     }) &&
             all_ok;

  if (g_fail != 0) all_ok = false;
  if (g_verbose) {
    std::printf("[rank %d] checks=%d failures=%d\n", rank, g_checks, g_fail);
    std::fflush(stdout);
  }
  return all_ok ? 0 : 1;
}

int count_visible(const char* cvd) {
  if (!cvd || !*cvd) return 0;
  int n = 0;
  const char* p = cvd;
  while (*p) {
    while (*p == ',' || *p == ' ') ++p;
    if (!*p) break;
    ++n;
    while (*p && *p != ',' && *p != ' ') ++p;
  }
  return n;
}

}  // namespace

int main() {
  const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  if (!cvd || !*cvd) {
    setenv("CUDA_VISIBLE_DEVICES", "1,2", 1);
    cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  }
  int nranks = 2;
  if (const char* nr = std::getenv("PT10_TEST_NRANKS")) nranks = std::atoi(nr);
  if (nranks != 2 && nranks != 4) {
    std::printf("parallel_tp_forward: PT10_TEST_NRANKS must be 2 or 4 (got %d)\n", nranks);
    return 2;
  }
  const int n_visible = count_visible(cvd);
  if (n_visible < nranks) {
    std::printf("parallel_tp_forward: need %d visible devices, CUDA_VISIBLE_DEVICES=%s\n", nranks,
                cvd);
    return 2;
  }
  const std::string key_base = "pt10tp-" + std::to_string(static_cast<long>(::getpid())) + "-" +
                               std::to_string(nranks) + "r";
  std::printf("parallel_tp_forward: nranks=%d CUDA_VISIBLE_DEVICES=%s key=%s\n", nranks, cvd,
              key_base.c_str());
  std::fflush(stdout);

  std::vector<pid_t> kids;
  for (int r = 0; r < nranks; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) {
      std::printf("fork failed\n");
      return 2;
    }
    if (pid == 0) {
      ::alarm(300);
      int rc = 1;
      try {
        rc = run_worker(r, nranks, key_base);
      } catch (const std::exception& e) {
        std::printf("[rank %d] FATAL: %s\n", r, e.what());
        std::fflush(stdout);
        rc = 1;
      }
      std::fflush(stdout);
      ::_exit(rc);
    }
    kids.push_back(pid);
  }
  bool ok = true;
  for (std::size_t i = 0; i < kids.size(); ++i) {
    int status = 0;
    if (::waitpid(kids[i], &status, 0) < 0) {
      std::printf("waitpid failed\n");
      ok = false;
      continue;
    }
    if (WIFSIGNALED(status)) {
      std::printf("[rank %zu] killed by signal %d\n", i, WTERMSIG(status));
      ok = false;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::printf("[rank %zu] exit status %d\n", i, WEXITSTATUS(status));
      ok = false;
    }
  }
  std::printf("parallel_tp_forward: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
