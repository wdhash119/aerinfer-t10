// SPDX-License-Identifier: Apache-2.0
// tests/model/test_gpu_model_tp.cu — M2-3 Phase B（T-9）gpu_model TP 入口数值门。
//
// 进程模型与 tests/parallel/test_tp_forward.cpp 相同：父进程 fork 出 nranks 个子进程，
// 每进程一个 rank（CUDA_VISIBLE_DEVICES 默认 "1,2"；4-rank 用 PT10_TEST_NRANKS=4 +
// CUDA_VISIBLE_DEVICES=0,1,2,3）。
// 合成小几何（default_synthetic_profile + HC），不读真实权重、秒级：
//   * 每 rank 先在本地 GPU 上跑一次单 rank gpu_forward_hc 得参考 logits/hidden；
//   * 再跑 TP 路径 gpu_forward_hc_tp（TpWeightProvider 分片 + tp_allreduce_sum）；
//   * 比较 TP logits/hidden 与单 rank 参考（2-rank / 4-rank 数值门）。
// 2-rank 覆盖：vocab embedding allreduce、attn_q RowSplit 本地 head、attn_output ColSplit
// allreduce、MoE 专家分片 + shared expert 分片 allreduce、lm_head RowSplit allgather。
// 4-rank 额外覆盖 attn_q / attn_k/v 回落 Replicated（n_heads=2/kv_heads=1 不整除 4）路径。

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/types.hpp"
#include "tp_forward.hpp"

#include "gpu_model.hpp"
#include "model.hpp"
#include "real_weights.hpp"

using namespace pt10;
using namespace pt10::model;

namespace {

int g_checks = 0;
int g_fail = 0;
int g_rank = 0;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    ++g_checks;                                                                     \
    if (!(cond)) {                                                                  \
      ++g_fail;                                                                     \
      std::printf("[rank %d] FAIL %s:%d  %s\n", g_rank, __FILE__, __LINE__, #cond); \
      std::fflush(stdout);                                                          \
    }                                                                               \
  } while (0)

GpuModelState make_state(const arch::Profile& p, const GpuModelGeom& g) {
  GpuModelState st;
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }
  return st;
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


std::string real_manifest_path() {
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
}

std::vector<std::size_t> top_k_idx(const std::vector<float>& v, int k) {
  std::vector<std::size_t> idx(v.size());
  for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](std::size_t a, std::size_t b) { return v[a] > v[b]; });
  idx.resize(static_cast<std::size_t>(k));
  return idx;
}

/// 真实 bundle 4-rank TP 前向（T-6 收窄版）：prompt {1,2,3} 跑一次，对照 M2-1 golden，
/// 打印 top-10 / top-1 token / 墙钟 / exchange rounds+bytes。opt-in：PT10_REAL_WEIGHTS=1。
int run_worker_real(int rank, int nranks, const std::string& key) {
  g_rank = rank;
  const int dev = rank;
  const std::string path = real_manifest_path();
  if (!std::filesystem::exists(path)) {
    if (rank == 0) std::printf("[real-tp] SKIP: manifest not found: %s\n", path.c_str());
    return 0;
  }
  const auto t_open0 = std::chrono::steady_clock::now();
  GgufWeightTable wt(path);
  const arch::Profile& p = wt.profile();
  const GpuModelGeom g = gpu_model_geom(p);
  const auto t_open1 = std::chrono::steady_clock::now();
  if (rank == 0) {
    std::printf("[real-tp] manifest=%s n_layers=%u hidden=%u vocab=%u hc=%u/%u open=%.0f ms\n",
                path.c_str(), p.n_layers, p.hidden, p.vocab, p.hc_count, p.hc_lowrank,
                std::chrono::duration<double, std::milli>(t_open1 - t_open0).count());
    std::fflush(stdout);
  }

  parallel::Topology topo = parallel::parse_topology(nranks == 2 ? "tp2" : "tp4",
                                                     static_cast<std::uint32_t>(nranks));
  topo.rendezvous = "ipc";
  setenv("PT10_RDZV_KEY", key.c_str(), 1);
  setenv("PT10_TP_TIMING", "0", 1);
  ::unsetenv("PT10_FORCE_HOST_STAGING");
  DeviceArena* arena = new DeviceArena(dev, 96u << 20);
  parallel::RankRuntime::Options o;
  o.topology = topo;
  o.rank = static_cast<std::uint32_t>(rank);
  o.collectives = parallel::Collectives::Auto;
  o.exchange_pool_bytes = 32u << 20;
  auto rt = parallel::RankRuntime::bootstrap(o, *arena);
  rt->attach_profile(p);
  parallel::TpWeightProvider pv(*rt);

  const std::vector<int> toks = {1, 2, 3};
  GpuModelState st = make_state(p, g);
  std::vector<float> hidden, logits;
  const std::uint64_t rounds0 = rt->exchange_rounds();
  const std::uint64_t bytes0 = rt->exchange_bytes();
  const auto t0 = std::chrono::steady_clock::now();
  gpu_forward_hc_tp(g, p, wt, toks, st, &hidden, &logits, pv, *rt);
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const std::uint64_t rounds_delta = rt->exchange_rounds() - rounds0;
  const std::uint64_t bytes_delta = rt->exchange_bytes() - bytes0;

  CHECK(logits.size() == p.vocab);
  CHECK(hidden.size() == p.hidden);
  int nan_cnt = 0, inf_cnt = 0;
  double lmin = 1e30, lmax = -1e30, lsum = 0;
  for (float v : logits) {
    if (std::isnan(v)) ++nan_cnt;
    if (std::isinf(v)) ++inf_cnt;
    lmin = std::min(lmin, (double)v);
    lmax = std::max(lmax, (double)v);
    lsum += v;
  }
  double hsum = 0, hmax = 0;
  for (float v : hidden) {
    hsum += v;
    hmax = std::max(hmax, (double)std::fabs(v));
  }
  const std::vector<std::size_t> golden_top10 = {4960, 25,   4406, 535,
                                                 77340, 6964, 2879, 39381,
                                                 35760, 14964};
  const auto top10 = top_k_idx(logits, 10);
  int overlap = 0;
  for (std::size_t i : top10)
    for (std::size_t j : golden_top10)
      if (i == j) ++overlap;
  CHECK(nan_cnt == 0);
  CHECK(inf_cnt == 0);
  CHECK(top10[0] == golden_top10[0]);
  CHECK(overlap >= 9);
  // 期望集合通信轮次（TP4，40 层）：embedding 3 + FullAttn 10 层×3 token=30 +
  // MoE 40 层×3 token=120 + lm_head allgather 1 = 154。
  const std::uint64_t exp_rounds = (nranks > 1) ? 154u : 0u;
  CHECK(rounds_delta == exp_rounds);

  std::printf("[real-tp rank %d] nranks=%d wall=%.0f ms rounds=%llu bytes=%llu | "
              "logits nan=%d inf=%d min=%.4f max=%.4f mean=%.5f | hidden mean=%.5f max=%.4f | top-1=%zu\n",
              rank, nranks, wall_ms, (unsigned long long)rounds_delta,
              (unsigned long long)bytes_delta, nan_cnt, inf_cnt, lmin, lmax,
              lsum / (double)logits.size(), hsum / (double)hidden.size(), hmax, top10[0]);
  if (rank == 0) {
    std::printf("[real-tp]  GPU top-10: ");
    for (std::size_t i : top10) std::printf("%zu ", i);
    std::printf("\n[real-tp]  golden top-10: 4960 25 4406 535 77340 6964 2879 39381 35760 14964\n");
    std::printf("[real-tp]  top-10 logits: ");
    for (std::size_t i : top10) std::printf("%zu=%.4f ", i, static_cast<double>(logits[i]));
    std::printf("\n");
    std::printf("[real-tp]  top-10 overlap=%d/10  greedy top-1 token=%zu (golden 4960)\n", overlap,
                top10[0]);
  }
  std::fflush(stdout);
  rt->barrier();
  cudaDeviceSynchronize();
  return g_fail == 0 ? 0 : 1;
}

int run_worker(int rank, int nranks, const std::string& key) {
  g_rank = rank;
  const int dev = rank;
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(7, p, *adapter);
  const GpuModelGeom g = gpu_model_geom(p);
  const std::vector<int> toks = {1, 2, 3};

  // 1) 单 rank 参考（本进程可见 device 0）。
  std::vector<float> ref_h, ref_l;
  {
    GpuModelState st = make_state(p, g);
    gpu_forward_hc(g, p, weights, toks, st, &ref_h, &ref_l);
  }

  // 2) TP rank 运行时 + 前向。
  parallel::Topology topo = parallel::parse_topology(nranks == 2 ? "tp2" : "tp4", static_cast<std::uint32_t>(nranks));
  topo.rendezvous = "ipc";
  setenv("PT10_RDZV_KEY", key.c_str(), 1);
  setenv("PT10_TP_TIMING", "0", 1);
  ::unsetenv("PT10_FORCE_HOST_STAGING");
  DeviceArena* arena = new DeviceArena(dev, 96u << 20);
  parallel::RankRuntime::Options o;
  o.topology = topo;
  o.rank = static_cast<std::uint32_t>(rank);
  o.collectives = parallel::Collectives::Auto;
  o.exchange_pool_bytes = 32u << 20;
  auto rt = parallel::RankRuntime::bootstrap(o, *arena);
  rt->attach_profile(p);
  parallel::TpWeightProvider pv(*rt);

  std::vector<float> tp_h, tp_l;
  const std::uint64_t rounds_before = rt->exchange_rounds();
  {
    GpuModelState st = make_state(p, g);
    gpu_forward_hc_tp(g, p, weights, toks, st, &tp_h, &tp_l, pv, *rt);
  }
  const std::uint64_t rounds_delta = rt->exchange_rounds() - rounds_before;
  // 期望的集合通信轮次（tp>1）：embedding 3（每 token 1 次）+ FullAttn 2 层 ×3 token
  // （attn_output ColSplit）=6 + MoE 4 层 ×3 token（routed+shared 合并 1 次）=12
  // + lm_head allgather 1 = 22。
  CHECK(rounds_delta == (nranks > 1 ? 22u : 0u));

  CHECK(tp_l.size() == ref_l.size());
  CHECK(tp_h.size() == ref_h.size());
  double lmax = 0, lscale = 0, hmax = 0, hscale = 0;
  for (std::size_t i = 0; i < tp_l.size() && i < ref_l.size(); ++i) {
    lmax = std::max(lmax, (double)std::fabs(tp_l[i] - ref_l[i]));
    lscale = std::max(lscale, (double)std::fabs(ref_l[i]));
  }
  for (std::size_t i = 0; i < tp_h.size() && i < ref_h.size(); ++i) {
    hmax = std::max(hmax, (double)std::fabs(tp_h[i] - ref_h[i]));
    hscale = std::max(hscale, (double)std::fabs(ref_h[i]));
  }
  const double lrel = lscale > 0 ? lmax / lscale : lmax;
  const double hrel = hscale > 0 ? hmax / hscale : hmax;
  CHECK(lmax <= 2e-3 || lrel <= 2e-3);
  CHECK(hmax <= 2e-3 || hrel <= 2e-3);

  // 3) 多步状态（pos_base 0 -> 2）：{1,2}（无输出）+ {3} 两次调用，与单次 {1,2,3} 参考对照。
  // 覆盖 TP 路径的 KV/GDN 状态写回与下次调用的 H2D/展开（pos_base > 0）。
  std::vector<float> ms_h, ms_l;
  const std::uint64_t rounds_before_ms = rt->exchange_rounds();
  {
    const std::vector<int> toks12 = {1, 2};
    const std::vector<int> toks3 = {3};
    GpuModelState st = make_state(p, g);
    gpu_forward_hc_tp(g, p, weights, toks12, st, nullptr, nullptr, pv, *rt);
    gpu_forward_hc_tp(g, p, weights, toks3, st, &ms_h, &ms_l, pv, *rt);
  }
  const std::uint64_t rounds_ms = rt->exchange_rounds() - rounds_before_ms;
  CHECK(rounds_ms == (nranks > 1 ? 22u : 0u));
  CHECK(ms_l.size() == ref_l.size());
  CHECK(ms_h.size() == ref_h.size());
  double mslmax = 0, ms_lscale = 0, mshmax = 0, ms_hscale = 0;
  for (std::size_t i = 0; i < ms_l.size() && i < ref_l.size(); ++i) {
    mslmax = std::max(mslmax, (double)std::fabs(ms_l[i] - ref_l[i]));
    ms_lscale = std::max(ms_lscale, (double)std::fabs(ref_l[i]));
  }
  for (std::size_t i = 0; i < ms_h.size() && i < ref_h.size(); ++i) {
    mshmax = std::max(mshmax, (double)std::fabs(ms_h[i] - ref_h[i]));
    ms_hscale = std::max(ms_hscale, (double)std::fabs(ref_h[i]));
  }
  const double mslrel = ms_lscale > 0 ? mslmax / ms_lscale : mslmax;
  const double mshrel = ms_hscale > 0 ? mshmax / ms_hscale : mshmax;
  CHECK(mslmax <= 2e-3 || mslrel <= 2e-3);
  CHECK(mshmax <= 2e-3 || mshrel <= 2e-3);

  rt->barrier();
  cudaDeviceSynchronize();

  std::printf("[rank %d] nranks=%d allreduce_rounds=%llu | logits max|tp-ref|=%.3e rel=%.3e | hidden max|tp-ref|=%.3e rel=%.3e\n",
              rank, nranks, static_cast<unsigned long long>(rounds_delta), lmax, lrel, hmax, hrel);
  std::printf("[rank %d] nranks=%d multistep rounds=%llu | logits max|ms-ref|=%.3e rel=%.3e | hidden max|ms-ref|=%.3e rel=%.3e\n",
              rank, nranks, static_cast<unsigned long long>(rounds_ms), mslmax, mslrel, mshmax,
              mshrel);
  std::fflush(stdout);
  return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  if (!cvd || !*cvd) {
    setenv("CUDA_VISIBLE_DEVICES", "1,2", 1);
    cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  }
  int nranks = 2;
  if (const char* nr = std::getenv("PT10_TEST_NRANKS")) nranks = std::atoi(nr);
  if (nranks != 2 && nranks != 4) {
    std::printf("pt10_test_gpu_model_tp: PT10_TEST_NRANKS must be 2 or 4 (got %d)\n", nranks);
    return 2;
  }
  if (count_visible(cvd) < nranks) {
    std::printf("pt10_test_gpu_model_tp: SKIP (need %d visible devices, CUDA_VISIBLE_DEVICES=%s)\n",
                nranks, cvd);
    return 77;
  }
  const std::string key = "pt10gputp-" + std::to_string(static_cast<long>(::getpid())) + "-" +
                          std::to_string(nranks) + "r";
  std::printf("pt10_test_gpu_model_tp: nranks=%d CUDA_VISIBLE_DEVICES=%s key=%s\n", nranks, cvd,
              key.c_str());
  std::vector<pid_t> kids;
  for (int r = 0; r < nranks; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) {
      std::printf("fork failed\n");
      return 2;
    }
    if (pid == 0) {
      ::alarm(std::getenv("PT10_REAL_WEIGHTS") ? 1800 : 240);
      int rc = 1;
      try {
        if (std::getenv("PT10_REAL_WEIGHTS")) {
          rc = run_worker_real(r, nranks, key);
        } else {
          rc = run_worker(r, nranks, key);
        }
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
  std::printf("pt10_test_gpu_model_tp: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
