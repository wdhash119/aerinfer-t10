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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  rt->barrier();
  cudaDeviceSynchronize();

  std::printf("[rank %d] nranks=%d allreduce_rounds=%llu | logits max|tp-ref|=%.3e rel=%.3e | hidden max|tp-ref|=%.3e rel=%.3e\n",
              rank, nranks, static_cast<unsigned long long>(rounds_delta), lmax, lrel, hmax, hrel);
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
      ::alarm(240);
      int rc = 1;
      try {
        rc = run_worker(r, nranks, key);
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
