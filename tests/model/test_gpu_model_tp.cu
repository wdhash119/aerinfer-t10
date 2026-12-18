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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/ple.hpp"
#include "pt10/types.hpp"
#include "tp_forward.hpp"

#include "geom.hpp"
#include "gpu_model.hpp"
#include "gpu_ple.hpp"
#include "model.hpp"
#include "ple_forward.hpp"
#include "real_weights.hpp"

using namespace pt10;
using namespace pt10::model;

namespace {

int g_checks = 0;
int g_fail = 0;
int g_rank = 0;

#define CHECK(cond, ...)                                                             \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(cond)) {                                                                \
      ++g_fail;                                                                   \
      std::printf("[rank %d] FAIL %s:%d  %s", g_rank, __FILE__, __LINE__, #cond); \
      std::printf(" " __VA_ARGS__);                                               \
      std::printf("\n");                                                         \
      std::fflush(stdout);                                                        \
    }                                                                             \
  } while (0)

// M5-1：TP PLE 合成辅助（与 tests/model/test_gpu_model.cu 同口径）+ 环境变量守卫。
struct EnvVarStateTp {
  std::string name;
  bool had = false;
  std::string value;
};

class EnvGuardTp {
 public:
  EnvGuardTp() = default;
  ~EnvGuardTp() {
    for (auto it = vars_.rbegin(); it != vars_.rend(); ++it) {
      if (it->had) {
        setenv(it->name.c_str(), it->value.c_str(), 1);
      } else {
        unsetenv(it->name.c_str());
      }
    }
  }
  EnvGuardTp(const EnvGuardTp&) = delete;
  EnvGuardTp& operator=(const EnvGuardTp&) = delete;
  void save(const std::string& name) {
    for (const auto& v : vars_) {
      if (v.name == name) return;
    }
    EnvVarStateTp s;
    s.name = name;
    if (const char* e = std::getenv(name.c_str())) {
      s.had = true;
      s.value = e;
    }
    vars_.push_back(std::move(s));
  }
  void set(const char* name, const std::string& value) {
    save(name);
    setenv(name, value.c_str(), 1);
  }
  void unset(const char* name) {
    save(name);
    unsetenv(name);
  }

 private:
  std::vector<EnvVarStateTp> vars_;
};

bool env_flag_on_tp(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

std::vector<float> ple_synth_values_tp(std::size_t n, std::uint64_t seed, float lo, float hi) {
  std::vector<float> out(n);
  std::uint32_t s = static_cast<std::uint32_t>(seed);
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>((s >> 8) & 0xffffu) / 65535.0f;
    out[i] = lo + (hi - lo) * u;
  }
  return out;
}

void ple_append_u32_tp(std::vector<std::uint8_t>& v, std::uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void ple_append_u64_tp(std::vector<std::uint8_t>& v, std::uint64_t x) {
  for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void ple_append_str_tp(std::vector<std::uint8_t>& v, const std::string& s) {
  ple_append_u64_tp(v, s.size());
  v.insert(v.end(), s.begin(), s.end());
}
std::uint16_t ple_f32_to_f16_tp(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                    (mant >> 13));
}

void ple_write_synth_table_tp(const std::string& path, std::uint64_t rows, std::uint32_t cols) {
  std::vector<std::uint8_t> h;
  h.insert(h.end(), {'G', 'G', 'U', 'F'});
  ple_append_u32_tp(h, 3);
  ple_append_u64_tp(h, 1);
  ple_append_u64_tp(h, 3);
  ple_append_str_tp(h, "general.architecture");
  ple_append_u32_tp(h, 8);
  ple_append_str_tp(h, "qwen4exp");
  ple_append_str_tp(h, "general.name");
  ple_append_u32_tp(h, 8);
  ple_append_str_tp(h, "synthetic-ple-t14-tp");
  ple_append_str_tp(h, "ple.ngram_size");
  ple_append_u32_tp(h, 4);
  ple_append_u32_tp(h, 3);
  ple_append_str_tp(h, "per_layer_token_embd.weight");
  ple_append_u32_tp(h, 2);
  ple_append_u64_tp(h, cols);
  ple_append_u64_tp(h, rows);
  ple_append_u32_tp(h, 8);  // Q8_0
  ple_append_u64_tp(h, 0);
  while (h.size() % 32 != 0) h.push_back(0);
  const std::size_t data_off = h.size();
  const std::size_t row_bytes = static_cast<std::size_t>(cols) / 32 * 34;
  h.resize(data_off + static_cast<std::size_t>(rows) * row_bytes);
  std::uint8_t* base = h.data() + data_off;
  for (std::uint64_t r = 0; r < rows; ++r) {
    std::uint8_t* row = base + static_cast<std::size_t>(r) * row_bytes;
    for (std::uint32_t b = 0; b < cols / 32; ++b) {
      std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
      const float d = 0.01f * static_cast<float>((r + b) % 9 + 1);
      const std::uint16_t d16 = ple_f32_to_f16_tp(d);
      blk[0] = static_cast<std::uint8_t>(d16 & 0xff);
      blk[1] = static_cast<std::uint8_t>(d16 >> 8);
      for (std::uint32_t i = 0; i < 32; ++i) {
        const int q = static_cast<int>((r * 31 + b * 17 + i * 7) % 255) - 127;
        blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      }
    }
  }
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size()));
}

class SyntheticPleWeightsTp final : public WeightTable {
 public:
  SyntheticPleWeightsTp(std::uint64_t seed, const arch::Profile& p,
                        const arch::ArchAdapter& adapter, std::uint32_t table_cols)
      : base_(seed, p, adapter) {
    const std::uint64_t width = static_cast<std::uint64_t>(p.hc_count) * p.hidden;
    const std::uint32_t order = p.ple.ngram_size;
    const std::uint32_t heads = (order - 1) * 8;
    const std::uint64_t embed_dim = static_cast<std::uint64_t>(heads) * table_cols;
    const std::uint32_t taps = p.ple.conv_kernel;
    std::uint64_t seed_i = 9000;
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (l >= p.layer_has_ple.size() || !p.layer_has_ple[l]) continue;
      const std::string prefix =
          layer_prefix_of_layer(p, adapter, l, layer_is_full_attn(p, l));
      const std::string key_name = adapter.tensor_name(p, l, arch::TensorRole::PleRouting);
      const std::string value_name = adapter.tensor_name(p, l, arch::TensorRole::PleDense);
      const std::string norm_key_name = adapter.tensor_name(p, l, arch::TensorRole::PleKeyNorm);
      const std::string norm_conv_name = adapter.tensor_name(p, l, arch::TensorRole::PleValueNorm);
      const std::string conv_name = adapter.tensor_name(p, l, arch::TensorRole::PleConvW);
      const std::string norm_query_name = prefix + "ple_norm_query.weight";
      const auto add = [&](const std::string& name, std::uint64_t rows, std::uint64_t cols,
                           float lo, float hi) {
        Matrix m;
        m.rows = rows;
        m.cols = cols;
        m.data = ple_synth_values_tp(static_cast<std::size_t>(rows * cols), seed_i++, lo, hi);
        extra_.emplace(name, std::move(m));
      };
      add(key_name, width, embed_dim, -0.25f, 0.25f);
      add(value_name, p.hidden, embed_dim, -0.25f, 0.25f);
      add(norm_key_name, 1, width, -0.2f, 0.4f);
      add(norm_query_name, 1, width, -0.2f, 0.4f);
      add(norm_conv_name, 1, width, -0.2f, 0.4f);
      add(conv_name, width, taps, -0.5f, 0.5f);
    }
  }
  const Matrix* find(std::string_view tensor_name) const override {
    auto it = extra_.find(std::string(tensor_name));
    if (it != extra_.end()) return &it->second;
    return base_.find(tensor_name);
  }

 private:
  SyntheticWeights base_;
  std::map<std::string, Matrix, std::less<>> extra_;
};

double max_abs_diff_tp(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return m;
}

void dump_real_vectors_tp(const char* path, const std::vector<float>& logits,
                          const std::vector<float>& hidden) {
  if (path == nullptr || path[0] == '\0') return;
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::printf("[real-tp] WARN: cannot open dump path %s\n", path);
    return;
  }
  const std::uint64_t n1 = static_cast<std::uint64_t>(logits.size());
  const std::uint64_t n2 = static_cast<std::uint64_t>(hidden.size());
  f.write(reinterpret_cast<const char*>(&n1), sizeof(n1));
  f.write(reinterpret_cast<const char*>(logits.data()),
          static_cast<std::streamsize>(n1 * sizeof(float)));
  f.write(reinterpret_cast<const char*>(&n2), sizeof(n2));
  f.write(reinterpret_cast<const char*>(hidden.data()),
          static_cast<std::streamsize>(n2 * sizeof(float)));
  std::printf("[real-tp] dumped logits(%llu)+hidden(%llu) to %s\n",
              static_cast<unsigned long long>(n1), static_cast<unsigned long long>(n2), path);
}

GpuModelState make_state(const arch::Profile& p, const GpuModelGeom& g) {  GpuModelState st;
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
  const bool ple_mode = env_flag_on_tp("PT10_GPU_PLE");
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
  const std::vector<std::size_t> golden_default = {4960, 25,   4406, 535,
                                                   77340, 6964, 2879, 39381,
                                                   35760, 14964};
  // M5-1：TP PLE 与单卡 PLE（T-14 实测 top-10）应一致。
  const std::vector<std::size_t> golden_ple = {96021, 111267, 40354, 76356, 200676,
                                              82405, 83678,  98434, 96598, 53009};
  const std::vector<std::size_t>& golden_top10 = ple_mode ? golden_ple : golden_default;
  const auto top10 = top_k_idx(logits, 10);
  int overlap = 0;
  for (std::size_t i : top10)
    for (std::size_t j : golden_top10)
      if (i == j) ++overlap;
  CHECK(nan_cnt == 0);
  CHECK(inf_cnt == 0);
  CHECK(top10[0] == golden_top10[0]);
  CHECK(overlap >= 9);
  if (ple_mode) {
    const std::size_t exp_hist = 9u * 4u * 2048u;  // (taps-1)*dilation * hc_width = 73,728
    std::printf("[real-tp rank %d] PLE state: initialized=%d layers=%zu ngram_prev=[%d,%d] "
                "history=%zu\n",
                rank, (int)st.ple.initialized, st.ple.layers.size(),
                st.ple.layers.empty() || st.ple.layers[0].ngram_previous.size() < 2
                    ? -1
                    : st.ple.layers[0].ngram_previous[0],
                st.ple.layers.empty() || st.ple.layers[0].ngram_previous.size() < 2
                    ? -1
                    : st.ple.layers[0].ngram_previous[1],
                st.ple.layers.empty() ? 0 : st.ple.layers[0].history.size());
    CHECK(st.ple.initialized && st.ple.layers.size() == 1);
    if (st.ple.layers.size() == 1) {
      CHECK(st.ple.layers[0].ngram_previous == std::vector<std::int32_t>({3, 2}));
      CHECK(st.ple.layers[0].history.size() == exp_hist);
    }
  } else {
    CHECK(!st.ple.initialized && st.ple.layers.empty());
  }
  if (rank == 0) {
    if (const char* dp = std::getenv("PT10_REAL_DUMP")) {
      dump_real_vectors_tp(dp, logits, hidden);
    }
  }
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
    std::printf("\n[real-tp]  golden top-10: ");
    for (std::size_t i : golden_top10) std::printf("%zu ", i);
    std::printf("\n");
    std::printf("[real-tp]  top-10 logits: ");
    for (std::size_t i : top10) std::printf("%zu=%.4f ", i, static_cast<double>(logits[i]));
    std::printf("\n");
    std::printf("[real-tp]  top-10 overlap=%d/10  greedy top-1 token=%zu (golden %zu)\n", overlap,
                top10[0], golden_top10[0]);
  }
  std::fflush(stdout);
  rt->barrier();
  cudaDeviceSynchronize();
  return g_fail == 0 ? 0 : 1;
}

int run_worker(int rank, int nranks, const std::string& key) {
  g_rank = rank;
  const int dev = rank;
  const bool ple_requested = env_flag_on_tp("PT10_GPU_PLE");
  EnvGuardTp env_guard;
  if (ple_requested) env_guard.unset("PT10_GPU_PLE");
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

  // ---- M5-1：TP 路径 PLE 合成多步 + 单卡 PLE / CPU PLE 对拍 ----
  if (ple_requested) {
    env_guard.set("PT10_GPU_PLE", "1");
    arch::Profile pp = p;
    pp.ple.enabled = true;
    pp.ple.ngram_size = 3;
    pp.ple.conv_kernel = 4;
    pp.ple.eos_token_id = 63;  // vocab=64
    pp.ple.start_layer = 1;
    pp.ple.end_layer = 1;
    pp.layer_has_ple.assign(pp.n_layers, false);
    pp.layer_has_ple[1] = true;
    constexpr std::uint32_t kTableCols = 32;
    SyntheticPleWeightsTp ple_weights(7, pp, *adapter, kTableCols);
    const char* table_env = std::getenv("PT10_GPU_PLE_GGUF");
    const std::filesystem::path table_path = table_env ? table_env : "";
    CHECK(!table_path.empty() && std::filesystem::exists(table_path), "TP PLE table env missing");
    pt10::ple::PleTable ple_table = pt10::ple::PleTable::open_mmap(table_path.string());
    CHECK(ple_table.valid(), "TP PLE table open");
    const std::size_t embed_dim = static_cast<std::size_t>(16) * kTableCols;
    const std::size_t ple_expected_bytes =
        (static_cast<std::size_t>(g.hc_width) * embed_dim +
         static_cast<std::size_t>(pp.hidden) * embed_dim +
         3 * static_cast<std::size_t>(g.hc_width) +
         static_cast<std::size_t>(g.hc_width) * pp.ple.conv_kernel) *
        sizeof(float);
    gpu_ple_cache_reset_stats();
    pt10::ple::gpu::ple_gpu_staging_stats_reset();

    // 1) TP PLE 一次 {1,2,3}（冷缓存：应先 miss/上传并走一次批量异步查表）
    GpuModelState st_ple = make_state(pp, g);
    std::vector<float> tp_ple_h, tp_ple_l;
    const std::uint64_t rounds_ple0 = rt->exchange_rounds();
    gpu_forward_hc_tp(g, pp, ple_weights, toks, st_ple, &tp_ple_h, &tp_ple_l, pv, *rt);
    const std::uint64_t rounds_ple = rt->exchange_rounds() - rounds_ple0;
    CHECK(rounds_ple == (nranks > 1 ? 22u : 0u));
    {
      const GpuPleCacheStats cs = gpu_ple_cache_stats();
      const pt10::ple::gpu::PleGpuStagingStats ps = pt10::ple::gpu::ple_gpu_staging_stats();
      CHECK(cs.hits == 0 && cs.misses == 1, "TP PLE cache hits=%llu misses=%llu",
            (unsigned long long)cs.hits, (unsigned long long)cs.misses);
      CHECK(ps.async_calls == 1 && ps.sync_calls == 0,
            "TP PLE staging async=%llu sync=%llu", (unsigned long long)ps.async_calls,
            (unsigned long long)ps.sync_calls);
      CHECK(ps.grow_count == 1, "TP PLE staging grows=%llu",
            (unsigned long long)ps.grow_count);
    }
    CHECK(st_ple.ple.initialized && st_ple.ple.layers.size() == 1,
          "TP PLE state layers=%zu", st_ple.ple.layers.size());
    if (st_ple.ple.layers.size() == 1) {
      CHECK(st_ple.ple.layers[0].ngram_previous == std::vector<std::int32_t>({3, 2}),
            "TP PLE ngram context after {1,2,3} mismatch");
      CHECK(st_ple.ple.layers[0].history.size() ==
                static_cast<std::size_t>(pp.ple.conv_kernel - 1) * 3 * g.hc_width,
            "TP PLE history size %zu", st_ple.ple.layers[0].history.size());
    }

    // 2) 单卡 PLE 参考（同权重/同表/同环境；应命中 TP 已上传的 PLE 权重缓存）
    GpuModelState st_ref = make_state(pp, g);
    std::vector<float> ref_ple_h, ref_ple_l;
    gpu_forward_hc(g, pp, ple_weights, toks, st_ref, &ref_ple_h, &ref_ple_l);
    const double ple_lmax = max_abs_diff_tp(tp_ple_l, ref_ple_l);
    const double ple_hmax = max_abs_diff_tp(tp_ple_h, ref_ple_h);
    double ple_lscale = 0.0, ple_hscale = 0.0;
    for (float v : ref_ple_l) ple_lscale = std::max(ple_lscale, (double)std::fabs(v));
    for (float v : ref_ple_h) ple_hscale = std::max(ple_hscale, (double)std::fabs(v));
    const double ple_lrel = ple_lscale > 0 ? ple_lmax / ple_lscale : ple_lmax;
    const double ple_hrel = ple_hscale > 0 ? ple_hmax / ple_hscale : ple_hmax;
    CHECK(ple_lmax <= 2e-3 || ple_lrel <= 2e-3);
    CHECK(ple_hmax <= 2e-3 || ple_hrel <= 2e-3);
    {
      const GpuPleCacheStats cs = gpu_ple_cache_stats();
      CHECK(cs.hits >= 1 && cs.bytes_saved >= ple_expected_bytes,
            "TP/single PLE cache hits=%llu bytes_saved=%llu expected>=%zu",
            (unsigned long long)cs.hits, (unsigned long long)cs.bytes_saved,
            ple_expected_bytes);
    }
    double ple_state_h = 0.0;
    bool ple_state_ngram = false;
    if (st_ple.ple.layers.size() == 1 && st_ref.ple.layers.size() == 1) {
      ple_state_h = max_abs_diff_tp(st_ple.ple.layers[0].history,
                                    st_ref.ple.layers[0].history);
      ple_state_ngram = st_ple.ple.layers[0].ngram_previous ==
                        st_ref.ple.layers[0].ngram_previous;
    }
    CHECK(ple_state_h <= 1e-5, "TP vs single PLE history diff=%.3e", ple_state_h);
    CHECK(ple_state_ngram, "TP vs single PLE ngram context mismatch");
    // 非退化：开/关 PLE 的 TP 输出必须不同
    const double ple_effect = max_abs_diff_tp(tp_ple_l, tp_l);
    CHECK(ple_effect > 1e-4, "TP PLE injection has no effect (diff=%.3e)", ple_effect);

    // 3) CPU PLE 参考（同权重/同表/同常量）
    CpuReferenceModel cpu(pp, *adapter, ple_weights, &ple_table);
    Session cs;
    cpu.reset(cs);
    std::vector<float> cpu_h, cpu_l;
    cpu.forward({1, 2, 3}, 0, cs, &cpu_h, &cpu_l);
    const double tp_cpu_l = max_abs_diff_tp(tp_ple_l, cpu_l);
    const double tp_cpu_h = max_abs_diff_tp(tp_ple_h, cpu_h);
    double cpu_state_h = 0.0;
    bool cpu_ngram_eq = false;
    if (st_ple.ple.layers.size() == 1 && cs.ple.layers.size() == 1) {
      cpu_state_h = max_abs_diff_tp(st_ple.ple.layers[0].history, cs.ple.layers[0].history);
      cpu_ngram_eq = st_ple.ple.layers[0].ngram_previous == cs.ple.layers[0].ngram_previous;
    }
    CHECK(tp_cpu_l <= 5e-3, "TP PLE vs CPU PLE logits diverge: %.3e", tp_cpu_l);
    CHECK(tp_cpu_h <= 5e-3, "TP PLE vs CPU PLE hidden diverge: %.3e", tp_cpu_h);
    CHECK(cpu_state_h <= 1e-3, "TP PLE vs CPU PLE history diverge: %.3e", cpu_state_h);
    CHECK(cpu_ngram_eq, "TP PLE vs CPU PLE ngram context mismatch");

    // 4) TP PLE 多步 {1,2}+{3} vs 单次 {1,2,3} 参考（缓存命中 + 状态续接）
    GpuModelState st_ms = make_state(pp, g);
    std::vector<float> ms_ple_h, ms_ple_l;
    const std::uint64_t rounds_ple_ms0 = rt->exchange_rounds();
    {
      const std::vector<int> t12 = {1, 2};
      const std::vector<int> t3 = {3};
      gpu_forward_hc_tp(g, pp, ple_weights, t12, st_ms, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, pp, ple_weights, t3, st_ms, &ms_ple_h, &ms_ple_l, pv, *rt);
    }
    CHECK(rt->exchange_rounds() - rounds_ple_ms0 == (nranks > 1 ? 22u : 0u));
    const double ms_ple_lmax = max_abs_diff_tp(ms_ple_l, ref_ple_l);
    const double ms_ple_hmax = max_abs_diff_tp(ms_ple_h, ref_ple_h);
    CHECK(ms_ple_lmax <= 2e-3, "TP PLE multistep logits diverge: %.3e", ms_ple_lmax);
    CHECK(ms_ple_hmax <= 2e-3, "TP PLE multistep hidden diverge: %.3e", ms_ple_hmax);
    double ms_ple_state = 0.0;
    bool ms_ple_ngram = false;
    if (st_ms.ple.layers.size() == 1 && st_ref.ple.layers.size() == 1) {
      ms_ple_state =
          max_abs_diff_tp(st_ms.ple.layers[0].history, st_ref.ple.layers[0].history);
      ms_ple_ngram =
          st_ms.ple.layers[0].ngram_previous == st_ref.ple.layers[0].ngram_previous;
    }
    CHECK(ms_ple_state <= 1e-5, "TP PLE multistep history diverge: %.3e", ms_ple_state);
    CHECK(ms_ple_ngram, "TP PLE multistep ngram context mismatch");
    {
      const pt10::ple::gpu::PleGpuStagingStats ps = pt10::ple::gpu::ple_gpu_staging_stats();
      CHECK(ps.sync_calls == 0, "TP PLE staging sync_calls=%llu",
            (unsigned long long)ps.sync_calls);
      CHECK(ps.grow_count == 1, "TP PLE staging grows=%llu",
            (unsigned long long)ps.grow_count);
    }
    std::printf("[rank %d] TP-PLE: rounds=%llu | logits max|tp-single|=%.3e rel=%.3e | "
                "hidden=%.3e rel=%.3e | vs CPU logits=%.3e hidden=%.3e | "
                "multistep logits=%.3e hidden=%.3e | off/on diff=%.3e\n",
                rank, (unsigned long long)rounds_ple, ple_lmax, ple_lrel, ple_hmax, ple_hrel,
                tp_cpu_l, tp_cpu_h, ms_ple_lmax, ms_ple_hmax, ple_effect);
  }

  // ---- M6-2：TP 路径 QSA 稀疏分支（indexer replicated + mask + 跨阈值/多步/reset）----
  {
    env_guard.unset("PT10_GPU_PLE");
    arch::Profile qp = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
    qp.hc_count = 4;
    qp.hc_lowrank = qp.hidden / 8;
    qp.attn.qsa_enabled = true;
    qp.attn.qsa_index_topk = 2;  // n_pos > 2 触发稀疏（budget=2/4→kernel max(1,0)=1 block）
    const GpuModelGeom qg = gpu_model_geom(qp);
    CHECK(qg.indexer, "QSA synthetic geom indexer false");
    CHECK(qg.idx_heads == qp.attn.qsa_index_heads && qg.idx_dim == qp.attn.qsa_index_rope_dim,
          "QSA synthetic geom indexer dims mismatch");
    SyntheticWeights qw(17, qp, *adapter);
    const std::vector<int> qtoks = {1, 2, 3, 4, 5, 6};

    // 1) 单卡 fast 稀疏参考（整段 6 token，pos>=2 进入稀疏；pos>=4 mask 才明显非全选）。
    GpuModelState st_ref = make_state(qp, qg);
    std::vector<float> ref_qh, ref_ql;
    gpu_forward_hc(qg, qp, qw, qtoks, st_ref, &ref_qh, &ref_ql);
    CHECK(st_ref.position == qtoks.size(), "QSA ref position %u", st_ref.position);

    // 2) 单卡 dense 对照（topk=0 → g.indexer=false；验证稀疏分支确有数值效果）。
    arch::Profile qpd = qp;
    qpd.attn.qsa_index_topk = 0;
    const GpuModelGeom qgd = gpu_model_geom(qpd);
    CHECK(!qgd.indexer, "QSA dense geom unexpectedly has indexer");
    GpuModelState st_d = make_state(qpd, qgd);
    std::vector<float> dense_l;
    gpu_forward_hc(qgd, qpd, qw, qtoks, st_d, nullptr, &dense_l);
    const double ref_sparse_vs_dense = max_abs_diff_tp(ref_ql, dense_l);

    // 3) TP 单次稀疏 {1..6}
    GpuModelState st_tp = make_state(qp, qg);
    std::vector<float> tp_qh, tp_ql;
    const std::uint64_t rq0 = rt->exchange_rounds();
    const std::uint64_t bq0 = rt->exchange_bytes();
    gpu_forward_hc_tp(qg, qp, qw, qtoks, st_tp, &tp_qh, &tp_ql, pv, *rt);
    const std::uint64_t rounds_q = rt->exchange_rounds() - rq0;
    const std::uint64_t bytes_q = rt->exchange_bytes() - bq0;
    const double tp_sp_l = max_abs_diff_tp(tp_ql, ref_ql);
    const double tp_sp_h = max_abs_diff_tp(tp_qh, ref_qh);
    double ql_scale = 0.0, qh_scale = 0.0;
    for (float v : ref_ql) ql_scale = std::max(ql_scale, (double)std::fabs(v));
    for (float v : ref_qh) qh_scale = std::max(qh_scale, (double)std::fabs(v));
    const double tp_sp_lrel = ql_scale > 0 ? tp_sp_l / ql_scale : tp_sp_l;
    const double tp_sp_hrel = qh_scale > 0 ? tp_sp_h / qh_scale : tp_sp_h;
    CHECK(tp_sp_l <= 2e-3 || tp_sp_lrel <= 2e-3, "TP QSA sparse logits diverge: %.3e rel=%.3e",
          tp_sp_l, tp_sp_lrel);
    CHECK(tp_sp_h <= 2e-3 || tp_sp_hrel <= 2e-3, "TP QSA sparse hidden diverge: %.3e rel=%.3e",
          tp_sp_h, tp_sp_hrel);

    // 4) TP dense 对照（同 tokens/同权重，topk=0）：轮次/字节必须与稀疏完全一致（无新增集合），
    //    且稀疏输出必须与 dense 明显不同（证明 TP 稀疏 mask 分支生效）。
    GpuModelState st_tpd = make_state(qpd, qgd);
    std::vector<float> tpd_h, tpd_l;
    const std::uint64_t rqd0 = rt->exchange_rounds();
    const std::uint64_t bqd0 = rt->exchange_bytes();
    gpu_forward_hc_tp(qgd, qpd, qw, qtoks, st_tpd, &tpd_h, &tpd_l, pv, *rt);
    const std::uint64_t rounds_qd = rt->exchange_rounds() - rqd0;
    const std::uint64_t bytes_qd = rt->exchange_bytes() - bqd0;
    const double tp_sp_vs_dense = max_abs_diff_tp(tp_ql, tpd_l);
    CHECK(rounds_q == (nranks > 1 ? 43u : 0u), "TP QSA rounds=%llu expected 43",
          (unsigned long long)rounds_q);
    CHECK(rounds_q == rounds_qd, "TP QSA rounds=%llu != TP dense rounds=%llu",
          (unsigned long long)rounds_q, (unsigned long long)rounds_qd);
    CHECK(bytes_q == bytes_qd, "TP QSA bytes=%llu != TP dense bytes=%llu",
          (unsigned long long)bytes_q, (unsigned long long)bytes_qd);
    CHECK(tp_sp_vs_dense > 1e-5, "TP QSA sparse branch had no effect vs dense: %.3e",
          tp_sp_vs_dense);
    CHECK(ref_sparse_vs_dense > 1e-5, "single QSA sparse branch had no effect vs dense: %.3e",
          ref_sparse_vs_dense);

    // 5) indexer K 状态：TP 与单卡逐 full 层同 size、数值接近（replicated indexer 权重）。
    std::size_t idx_layers = 0;
    bool idx_sizes_ok = true;
    double idx_max_diff = 0.0;
    for (std::uint32_t l = 0; l < qp.n_layers; ++l) {
      if (!qg.layer_full[l]) continue;
      ++idx_layers;
      const std::vector<float>& a = st_tp.full[l].indexer_keys;
      const std::vector<float>& b = st_ref.full[l].indexer_keys;
      if (a.size() != qtoks.size() * qg.idx_dim || b.size() != a.size()) {
        idx_sizes_ok = false;
        continue;
      }
      for (std::size_t i = 0; i < a.size(); ++i) {
        idx_max_diff =
            std::max(idx_max_diff, static_cast<double>(std::fabs(a[i] - b[i])));
      }
    }
    CHECK(idx_layers > 0 && idx_sizes_ok, "TP QSA indexer state size mismatch layers=%zu",
          idx_layers);
    CHECK(idx_max_diff <= 2e-3, "TP QSA indexer_keys max diff=%.3e", idx_max_diff);

    // 6) 阈值前（n_pos<=topk）：TP topk=2 profile 未触发稀疏 mask，输出必须与
    //    TP dense profile（topk=0）一致（indexer 额外计算不得影响 dense 数值/集合）。
    const std::vector<int> qshort = {1, 2};
    GpuModelState st_short = make_state(qp, qg);
    std::vector<float> tp_sl, tp_sh;
    const std::uint64_t rs0 = rt->exchange_rounds();
    gpu_forward_hc_tp(qg, qp, qw, qshort, st_short, &tp_sh, &tp_sl, pv, *rt);
    const std::uint64_t rounds_short = rt->exchange_rounds() - rs0;
    GpuModelState st_short_d = make_state(qpd, qgd);
    std::vector<float> tp_sdl, tp_sdh;
    gpu_forward_hc_tp(qgd, qpd, qw, qshort, st_short_d, &tp_sdh, &tp_sdl, pv, *rt);
    const double short_diff = max_abs_diff_tp(tp_sl, tp_sdl);
    CHECK(rounds_short == (nranks > 1 ? 15u : 0u), "TP QSA short rounds=%llu expected 15",
          (unsigned long long)rounds_short);
    CHECK(short_diff <= 1e-6,
          "TP QSA threshold-before (n_pos<=topk) sparse-profile vs dense-profile diverge: %.3e",
          short_diff);
    {
      bool short_idx_ok = true;
      for (std::uint32_t l = 0; l < qp.n_layers; ++l) {
        if (!qg.layer_full[l]) continue;
        if (st_short.full[l].indexer_keys.size() != qshort.size() * qg.idx_dim) {
          short_idx_ok = false;
        }
      }
      CHECK(short_idx_ok, "TP QSA short indexer state size");
    }

    // 7) 多步跨阈值：{1,2}（dense）→ {3,4,5,6}（跨阈值稀疏）vs 单卡 one-shot 稀疏 &
    //    单卡多步参考（覆盖 indexer/KV 状态 H2D/D2H 续接与 pos_base>0）。
    GpuModelState st_ms = make_state(qp, qg);
    std::vector<float> ms_h, ms_l;
    const std::uint64_t rms0 = rt->exchange_rounds();
    {
      const std::vector<int> t12 = {1, 2};
      const std::vector<int> t3456 = {3, 4, 5, 6};
      gpu_forward_hc_tp(qg, qp, qw, t12, st_ms, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(qg, qp, qw, t3456, st_ms, &ms_h, &ms_l, pv, *rt);
    }
    const std::uint64_t rounds_ms_q = rt->exchange_rounds() - rms0;
    GpuModelState st_ref_ms = make_state(qp, qg);
    std::vector<float> ref_ms_h, ref_ms_l;
    {
      const std::vector<int> t12 = {1, 2};
      const std::vector<int> t3456 = {3, 4, 5, 6};
      gpu_forward_hc(qg, qp, qw, t12, st_ref_ms, nullptr, nullptr);
      gpu_forward_hc(qg, qp, qw, t3456, st_ref_ms, &ref_ms_h, &ref_ms_l);
    }
    const double ms_vs_ref_l = max_abs_diff_tp(ms_l, ref_ql);
    const double ms_vs_ref_h = max_abs_diff_tp(ms_h, ref_qh);
    const double ms_vs_singlms_l = max_abs_diff_tp(ms_l, ref_ms_l);
    const double ms_vs_singlms_h = max_abs_diff_tp(ms_h, ref_ms_h);
    const double single_ms_vs_oneshot = max_abs_diff_tp(ref_ms_l, ref_ql);
    CHECK(rounds_ms_q == rounds_q, "TP QSA multistep rounds=%llu != one-shot %llu",
          (unsigned long long)rounds_ms_q, (unsigned long long)rounds_q);
    CHECK(ms_vs_ref_l <= 2e-3 && ms_vs_ref_h <= 2e-3,
          "TP QSA multistep vs single one-shot diverge: logits=%.3e hidden=%.3e", ms_vs_ref_l,
          ms_vs_ref_h);
    CHECK(ms_vs_singlms_l <= 2e-3 && ms_vs_singlms_h <= 2e-3,
          "TP QSA multistep vs single multistep diverge: logits=%.3e hidden=%.3e",
          ms_vs_singlms_l, ms_vs_singlms_h);
    CHECK(single_ms_vs_oneshot <= 2e-3, "single QSA multistep vs one-shot diverge: %.3e",
          single_ms_vs_oneshot);
    {
      bool ms_idx_ok = true;
      for (std::uint32_t l = 0; l < qp.n_layers; ++l) {
        if (!qg.layer_full[l]) continue;
        if (st_ms.full[l].indexer_keys.size() != qtoks.size() * qg.idx_dim) ms_idx_ok = false;
      }
      CHECK(ms_idx_ok && st_ms.position == qtoks.size(),
            "TP QSA multistep indexer/position state bad: pos=%u", st_ms.position);
    }

    // 8) reset：复用已推进到 pos=6 的 TP 状态，reset 后重跑 {1..6} 必须回到全新 one-shot。
    st_ms.reset(qp.n_layers);
    CHECK(st_ms.position == 0 && st_ms.full.size() == qp.n_layers,
          "TP QSA reset state bad pos=%u", st_ms.position);
    std::vector<float> rst_h, rst_l;
    gpu_forward_hc_tp(qg, qp, qw, qtoks, st_ms, &rst_h, &rst_l, pv, *rt);
    const double reset_vs_ref_l = max_abs_diff_tp(rst_l, ref_ql);
    const double reset_vs_ref_h = max_abs_diff_tp(rst_h, ref_qh);
    CHECK(st_ms.position == qtoks.size(), "TP QSA reset position=%u", st_ms.position);
    CHECK(reset_vs_ref_l <= 2e-3 && reset_vs_ref_h <= 2e-3,
          "TP QSA reset vs fresh one-shot diverge: logits=%.3e hidden=%.3e", reset_vs_ref_l,
          reset_vs_ref_h);
    {
      bool rst_idx_ok = true;
      for (std::uint32_t l = 0; l < qp.n_layers; ++l) {
        if (!qg.layer_full[l]) continue;
        if (st_ms.full[l].indexer_keys.size() != qtoks.size() * qg.idx_dim) rst_idx_ok = false;
      }
      CHECK(rst_idx_ok, "TP QSA reset indexer state size bad");
    }

    std::printf("[rank %d] TP-QSA: rounds=%llu bytes=%llu (dense rounds=%llu bytes=%llu) | "
                "logits max|tp-single|=%.3e rel=%.3e hidden=%.3e rel=%.3e | "
                "tp sparse_vs_dense=%.3e (single=%.3e) | short(th<=topk) diff=%.3e | "
                "multistep logits=%.3e hidden=%.3e vs single-multistep=%.3e/%.3e | "
                "indexer layers=%zu maxdiff=%.3e | reset logits=%.3e hidden=%.3e\n",
                rank, (unsigned long long)rounds_q, (unsigned long long)bytes_q,
                (unsigned long long)rounds_qd, (unsigned long long)bytes_qd, tp_sp_l, tp_sp_lrel,
                tp_sp_h, tp_sp_hrel, tp_sp_vs_dense, ref_sparse_vs_dense, short_diff,
                ms_vs_ref_l, ms_vs_ref_h, ms_vs_singlms_l, ms_vs_singlms_h, idx_layers,
                idx_max_diff, reset_vs_ref_l, reset_vs_ref_h);
    std::fflush(stdout);
  }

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
  // M5-1：PT10_GPU_PLE=1 时父进程先写合成 Q8_0 小表（共享给各 rank），并提供合成 ngram 常量覆盖。
  // 真实权重模式（PT10_REAL_WEIGHTS）必须走 bundle 的真实 PLE 表（raw_view），不能设合成表覆盖。
  const bool parent_ple =
      env_flag_on_tp("PT10_GPU_PLE") && std::getenv("PT10_REAL_WEIGHTS") == nullptr;
  std::string ple_table_path;
  if (parent_ple) {
    setenv("PT10_GPU_PLE_NGRAM_VOCAB_BASE", "64", 1);
    setenv("PT10_GPU_PLE_NGRAM_DIVISIBLE_BY", "8", 1);
    setenv("PT10_GPU_PLE_NGRAM_SEED", "1234", 1);
    const auto constants = pt10::ple::ple_qwen4exp_ngram_constants(64, 3, 8, 0);
    ple_table_path =
        (std::filesystem::temp_directory_path() /
         ("pt10_test_gpu_model_tp_ple_table_" + std::to_string((long)::getpid()) + ".gguf"))
            .string();
    ple_write_synth_table_tp(ple_table_path, constants.rows, 32);
    setenv("PT10_GPU_PLE_GGUF", ple_table_path.c_str(), 1);
    std::printf("pt10_test_gpu_model_tp: PLE synthetic table rows=%llu cols=32 path=%s\n",
                (unsigned long long)constants.rows, ple_table_path.c_str());
  }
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
  if (parent_ple && !ple_table_path.empty()) {
    std::error_code ec;
    std::filesystem::remove(ple_table_path, ec);
  }
  std::printf("pt10_test_gpu_model_tp: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
