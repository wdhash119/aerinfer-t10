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
#include "gpu_tp_dev.hpp"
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

/// M7-3：可外部修改的合成权重表（TP 权重缓存失效测试用，与单卡 test_gpu_model.cu 同口径）。
class EditableSyntheticWeightsTp final : public WeightTable {
 public:
  EditableSyntheticWeightsTp(std::uint64_t seed, const arch::Profile& p,
                             const arch::ArchAdapter& adapter)
      : base_(seed, p, adapter) {}
  const Matrix* find(std::string_view tensor_name) const override {
    return base_.find(tensor_name);
  }
  Matrix* mutable_find(std::string_view tensor_name) {
    return const_cast<Matrix*>(base_.find(tensor_name));
  }

 private:
  SyntheticWeights base_;
};

double max_abs_diff_tp(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return m;
}

/// M9-3：模型状态逐位对拍（position/GDN 状态/FullAttn KV+indexer/PLE 状态）。
/// 结构形状不同或 ngram 上下文不同返回 1.0（保持与数值 diff 同口径，==0.0 才逐位一致）。
double max_abs_diff_state_tp(const GpuModelState& a, const GpuModelState& b) {
  double m = (a.position == b.position) ? 0.0 : 1.0;
  if (a.gdn.size() != b.gdn.size() || a.full.size() != b.full.size()) return 1.0;
  for (std::size_t l = 0; l < a.gdn.size(); ++l) {
    if (a.gdn[l].conv_hist.size() != b.gdn[l].conv_hist.size() ||
        a.gdn[l].ssm.size() != b.gdn[l].ssm.size()) {
      return 1.0;
    }
    m = std::max(m, max_abs_diff_tp(a.gdn[l].conv_hist, b.gdn[l].conv_hist));
    m = std::max(m, max_abs_diff_tp(a.gdn[l].ssm, b.gdn[l].ssm));
  }
  for (std::size_t l = 0; l < a.full.size(); ++l) {
    if (a.full[l].keys.size() != b.full[l].keys.size() ||
        a.full[l].values.size() != b.full[l].values.size() ||
        a.full[l].indexer_keys.size() != b.full[l].indexer_keys.size()) {
      return 1.0;
    }
    m = std::max(m, max_abs_diff_tp(a.full[l].keys, b.full[l].keys));
    m = std::max(m, max_abs_diff_tp(a.full[l].values, b.full[l].values));
    m = std::max(m, max_abs_diff_tp(a.full[l].indexer_keys, b.full[l].indexer_keys));
  }
  if (a.ple.initialized != b.ple.initialized || a.ple.layers.size() != b.ple.layers.size()) {
    return 1.0;
  }
  for (std::size_t l = 0; l < a.ple.layers.size(); ++l) {
    if (a.ple.layers[l].ngram_previous != b.ple.layers[l].ngram_previous) return 1.0;
    if (a.ple.layers[l].history.size() != b.ple.layers[l].history.size()) return 1.0;
    m = std::max(m, max_abs_diff_tp(a.ple.layers[l].history, b.ple.layers[l].history));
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
  const GpuTpWeightCacheInfo cache_before0 = gpu_tp_weight_cache_info();
  const auto t0 = std::chrono::steady_clock::now();
  gpu_forward_hc_tp(g, p, wt, toks, st, &hidden, &logits, pv, *rt);
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const std::uint64_t rounds_delta = rt->exchange_rounds() - rounds0;
  const std::uint64_t bytes_delta = rt->exchange_bytes() - bytes0;
  {
    const GpuTpWeightCacheInfo ca1 = gpu_tp_weight_cache_info();
    std::printf("[real-tp-cache rank %d] step1(prompt3): hits_add=%zu misses_add=%zu "
                "bytes_saved_add=%.1f MB cache=%.1f MB cache_device=%.1f MB budget=%.1f MB "
                "entries=%zu evicted_add=%zu fallback_add=%zu fallback_bytes_add=%.1f MB\n",
                rank, ca1.hits - cache_before0.hits, ca1.misses - cache_before0.misses,
                static_cast<double>(ca1.bytes_saved - cache_before0.bytes_saved) / 1048576.0,
                static_cast<double>(ca1.entry_bytes) / 1048576.0,
                static_cast<double>(ca1.slab_bytes) / 1048576.0,
                static_cast<double>(ca1.budget_bytes) / 1048576.0, ca1.entry_count,
                ca1.evictions - cache_before0.evictions,
                ca1.fallbacks - cache_before0.fallbacks,
                static_cast<double>(ca1.fallback_bytes - cache_before0.fallback_bytes) /
                    1048576.0);
    std::fflush(stdout);
  }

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
  if (const char* dp = std::getenv("PT10_REAL_DUMP")) {
    if (rank == 0) {
      dump_real_vectors_tp(dp, logits, hidden);
    } else if (std::getenv("PT10_REAL_DUMP_ALL")) {
      // M9-3 可选：其余 rank 写 <path>.rank<N>，用于核对 4 rank 逐位一致（默认关闭）。
      const std::string p2 = std::string(dp) + ".rank" + std::to_string(rank);
      dump_real_vectors_tp(p2.c_str(), logits, hidden);
    }
  }
  // 期望集合通信轮次（TP4，40 层）：embedding 3 + FullAttn 10 层×3 token=30 +
  // MoE 40 层×3 token=120 + lm_head allgather 1 = 154。
  // M8-3：PT10_GPU_MOE_BATCH=1 强制批量时 MoE 每层 1 次 allreduce(3*hidden)（40×1），
  // 合计 3 + 30 + 40 + 1 = 74；默认（未设/auto，3 token < 阈值 8）仍走旧路径 154。
  const char* mbe = std::getenv("PT10_GPU_MOE_BATCH");
  const bool forced_batch = mbe != nullptr && std::strcmp(mbe, "1") == 0;
  const std::uint64_t exp_rounds = (nranks > 1) ? (forced_batch ? 52u : 154u) : 0u;
  CHECK(rounds_delta == exp_rounds);
  if (nranks > 1) {
    // M9-3：exchange 字节断言（TP4 默认每 token 8192 B one-shot 共 120 次=2,949,120；
    // 强制批量单次 24,576 B pushreduce chunk=1536 共 40 次=1,474,560；余为 emb/attn/lm）。
    // M12-1：强制批量时 emb/attn 的 allreduce 也合并为整块（逐元素 rank 升序求和，
    // 逐位不变）；TP4 3 token 实测 52 轮 / 2,625,024 B（TP2 见分档）。
    const std::uint64_t exp_bytes =
        (nranks == 4) ? (forced_batch ? 2625024ull : 4505088ull) : 1750016ull;
    CHECK(bytes_delta == exp_bytes, "real-tp exchange bytes=%llu expected %llu",
          (unsigned long long)bytes_delta, (unsigned long long)exp_bytes);
  }

    std::printf("[real-tp rank %d] nranks=%d wall=%.0f ms rounds=%llu bytes=%llu | "
              "logits nan=%d inf=%d min=%.4f max=%.4f mean=%.5f | hidden mean=%.5f max=%.4f | top-1=%zu | moe_batch=%d\n",
              rank, nranks, wall_ms, (unsigned long long)rounds_delta,
              (unsigned long long)bytes_delta, nan_cnt, inf_cnt, lmin, lmax,
              lsum / (double)logits.size(), hsum / (double)hidden.size(), hmax, top10[0],
              (int)forced_batch);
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
  // M7-3：可选第二步 decode（PT10_REAL_DECODE_STEP=1）：同一预填状态 {1,2,3} 后跑 1 token，
  // 用于对比 cache 默认 vs PT10_GPU_TP_CACHE_MB=0 的 bytes_uploaded/wall/命中统计。
  if (std::getenv("PT10_REAL_DECODE_STEP")) {
    const GpuTpWeightCacheInfo cb2 = gpu_tp_weight_cache_info();
    const std::uint64_t r2_0 = rt->exchange_rounds();
    const std::uint64_t b2_0 = rt->exchange_bytes();
    std::vector<float> h2, l2;
    const auto t2 = std::chrono::steady_clock::now();
    gpu_forward_hc_tp(g, p, wt, {4960}, st, &h2, &l2, pv, *rt);
    const auto t3 = std::chrono::steady_clock::now();
    const double wall2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const std::uint64_t rounds2 = rt->exchange_rounds() - r2_0;
    const std::uint64_t bytes2 = rt->exchange_bytes() - b2_0;
    const GpuTpWeightCacheInfo ca2 = gpu_tp_weight_cache_info();
    int nan2 = 0, inf2 = 0;
    double lmin2 = 1e30, lmax2 = -1e30, lsum2 = 0;
    for (float v : l2) {
      if (std::isnan(v)) ++nan2;
      if (std::isinf(v)) ++inf2;
      lmin2 = std::min(lmin2, (double)v);
      lmax2 = std::max(lmax2, (double)v);
      lsum2 += v;
    }
    const auto top2 = top_k_idx(l2, 10);
    std::printf("[real-tp-cache rank %d] step2(decode 4960): hits_add=%zu misses_add=%zu "
                "bytes_saved_add=%.1f MB cache=%.1f MB cache_device=%.1f MB budget=%.1f MB "
                "entries=%zu evicted_add=%zu fallback_add=%zu fallback_bytes_add=%.1f MB\n",
                rank, ca2.hits - cb2.hits, ca2.misses - cb2.misses,
                static_cast<double>(ca2.bytes_saved - cb2.bytes_saved) / 1048576.0,
                static_cast<double>(ca2.entry_bytes) / 1048576.0,
                static_cast<double>(ca2.slab_bytes) / 1048576.0,
                static_cast<double>(ca2.budget_bytes) / 1048576.0, ca2.entry_count,
                ca2.evictions - cb2.evictions, ca2.fallbacks - cb2.fallbacks,
                static_cast<double>(ca2.fallback_bytes - cb2.fallback_bytes) / 1048576.0);
    std::printf("[real-tp rank %d] decode step token=4960: wall=%.0f ms rounds=%llu "
                "bytes=%llu | pos=%u logits[%zu] nan=%d inf=%d min=%.4f max=%.4f mean=%.5f "
                "| top-1=%zu logits[4960]=%.4f\n",
                rank, wall2, (unsigned long long)rounds2, (unsigned long long)bytes2, st.position,
                l2.size(), nan2, inf2, lmin2, lmax2, l2.empty() ? 0.0 : lsum2 / (double)l2.size(),
                top2.empty() ? 0u : top2[0], l2.size() > 4960 ? static_cast<double>(l2[4960]) : 0.0);
    CHECK(st.position == 4, "decode step position %u != 4", st.position);
    CHECK(l2.size() == p.vocab, "decode step logits size %zu != vocab %u", l2.size(), p.vocab);
    CHECK(nan2 == 0 && inf2 == 0, "decode step logits nan=%d inf=%d", nan2, inf2);
    CHECK(rounds2 == (nranks > 1 ? 52u : 0u), "decode step rounds=%llu expected 52",
          (unsigned long long)rounds2);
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

    // 5) M9-3：PLE + 强制 MoE 批处理组合（10 token；旧 71 轮 vs 批处理 8 轮：\n    //    M12-1 起 emb/attn 的整块 allreduce 与 MoE 批量各占 1 轮 + lm 1 轮）。
    {
      EnvGuardTp pbatch;
      pbatch.save("PT10_GPU_MOE_BATCH");
      const std::vector<int> ptoks = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
      pbatch.set("PT10_GPU_MOE_BATCH", "0");
      GpuModelState st_pb_off = make_state(pp, g);
      std::vector<float> pb_off_h, pb_off_l;
      const std::uint64_t pb0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, pp, ple_weights, ptoks, st_pb_off, &pb_off_h, &pb_off_l, pv, *rt);
      const std::uint64_t pb_rounds_off = rt->exchange_rounds() - pb0;
      pbatch.set("PT10_GPU_MOE_BATCH", "1");
      GpuModelState st_pb_on = make_state(pp, g);
      std::vector<float> pb_on_h, pb_on_l;
      const std::uint64_t pb1 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, pp, ple_weights, ptoks, st_pb_on, &pb_on_h, &pb_on_l, pv, *rt);
      const std::uint64_t pb_rounds_on = rt->exchange_rounds() - pb1;
      const double pb_l = max_abs_diff_tp(pb_on_l, pb_off_l);
      const double pb_h = max_abs_diff_tp(pb_on_h, pb_off_h);
      const double pb_s = max_abs_diff_state_tp(st_pb_on, st_pb_off);
      CHECK(pb_rounds_off == (nranks > 1 ? 71u : 0u),
            "TP PLE-batch off rounds=%llu expected 71", (unsigned long long)pb_rounds_off);
      CHECK(pb_rounds_on == (nranks > 1 ? 8u : 0u),
            "TP PLE-batch on rounds=%llu expected 8", (unsigned long long)pb_rounds_on);
      CHECK(pb_l == 0.0 && pb_h == 0.0 && pb_s == 0.0,
            "TP PLE-batch on/off not bitwise: logits=%.3e hidden=%.3e state=%.3e", pb_l, pb_h,
            pb_s);
      CHECK(st_pb_on.position == ptoks.size(), "TP PLE-batch position=%u", st_pb_on.position);
      // 非退化：PLE 对输出有作用（与无 PLE 混合测试无关，仅确保注入未因批处理失效）。
      std::printf("[rank %d] TP-PLE-batch: rounds off/on=%llu/%llu | diff logits=%.3e "
                  "hidden=%.3e state=%.3e\n",
                  rank, (unsigned long long)pb_rounds_off, (unsigned long long)pb_rounds_on, pb_l,
                  pb_h, pb_s);
      std::fflush(stdout);
    }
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

    // 9) M8-3：QSA 稀疏 + 强制 MoE 批处理（6 token）：集合轮次 emb 1 + attn 2×1 + MoE 4×1 +
    //    lm 1 = 8（M12-1 批量路径 emb/attn 合并整块 allreduce）；exchange 字节与逐 token 路径一致
    //    （hidden allreduce oneshot 逐 token 相加等于整块 oneshot）；数值与旧路径严格逐位。
    {
      EnvGuardTp qbenv;
      qbenv.save("PT10_GPU_MOE_BATCH");
      qbenv.set("PT10_GPU_MOE_BATCH", "1");
      GpuModelState st_qb = make_state(qp, qg);
      std::vector<float> qb_h, qb_l;
      const std::uint64_t rb0 = rt->exchange_rounds();
      const std::uint64_t bb0 = rt->exchange_bytes();
      gpu_forward_hc_tp(qg, qp, qw, qtoks, st_qb, &qb_h, &qb_l, pv, *rt);
      const std::uint64_t rounds_qb = rt->exchange_rounds() - rb0;
      const std::uint64_t bytes_qb = rt->exchange_bytes() - bb0;
      const double qb_diff_l = max_abs_diff_tp(qb_l, tp_ql);
      const double qb_diff_h = max_abs_diff_tp(qb_h, tp_qh);
      const double qb_diff_s = max_abs_diff_state_tp(st_qb, st_tp);
      CHECK(rounds_qb == (nranks > 1 ? 8u : 0u), "TP-QSA-batch rounds=%llu expected 8",
            (unsigned long long)rounds_qb);
      CHECK(bytes_qb == bytes_q, "TP-QSA-batch bytes=%llu != off-path bytes=%llu",
            (unsigned long long)bytes_qb, (unsigned long long)bytes_q);
      // M9-3：严格逐位（0.0）。
      CHECK(qb_diff_l == 0.0 && qb_diff_h == 0.0 && qb_diff_s == 0.0,
            "TP-QSA-batch vs off-path not bitwise: logits=%.3e hidden=%.3e state=%.3e", qb_diff_l,
            qb_diff_h, qb_diff_s);
      std::printf("[rank %d] TP-QSA-batch: rounds=%llu bytes=%llu | vs off-path logits=%.3e "
                  "hidden=%.3e state=%.3e\n",
                  rank, (unsigned long long)rounds_qb, (unsigned long long)bytes_qb, qb_diff_l,
                  qb_diff_h, qb_diff_s);
      std::fflush(stdout);
    }
  }

  // ---- M7-3：TP 路径层权重跨调用缓存（默认 4 GiB / 禁用参考 / 失效 / 切换 / 小预算） ----
  {
    env_guard.unset("PT10_GPU_PLE");
    EnvGuardTp cenv;
    cenv.save("PT10_GPU_TP_CACHE_MB");
    EditableSyntheticWeightsTp cw(41, p, *adapter);
    const std::vector<int> ts = {1, 2, 3};
    const std::vector<int> t12 = {1, 2};
    const std::vector<int> t3 = {3};
    const std::uint64_t exp_rounds3 = (nranks > 1 ? 22u : 0u);
    // 两步 {1,2}+{3} 且两调用均要 logits：embedding+attn+moe(21) + lm_head allgather×2 = 23。
    const std::uint64_t exp_rounds_two = (nranks > 1 ? 23u : 0u);

    // (a) 禁用参考（预算 0）：全部走回退上传。
    cenv.set("PT10_GPU_TP_CACHE_MB", "0");
    gpu_tp_weight_cache_reset_stats();
    std::vector<float> h_ref, l_ref;
    {
      GpuModelState st = make_state(p, g);
      const std::uint64_t r0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, cw, ts, st, &h_ref, &l_ref, pv, *rt);
      CHECK(rt->exchange_rounds() - r0 == exp_rounds3, "TP cache disabled rounds=%llu",
            (unsigned long long)(rt->exchange_rounds() - r0));
    }
    const GpuTpWeightCacheInfo off = gpu_tp_weight_cache_info();
    std::printf("[rank %d] TP-cache disabled: hits=%zu misses=%zu bytes_saved=%zu fallbacks=%zu\n",
                rank, off.hits, off.misses, off.bytes_saved, off.fallbacks);
    CHECK(off.hits == 0 && off.bytes_saved == 0 && off.fallbacks > 0,
          "TP cache disabled: hits=%zu saved=%zu fallbacks=%zu", off.hits, off.bytes_saved,
          off.fallbacks);

    // (b) 默认 4096 MiB：{1,2} 首调 miss，{3} 次调命中；输出与禁用参考一致。
    cenv.set("PT10_GPU_TP_CACHE_MB", "4096");
    gpu_tp_weight_cache_reset_stats();
    std::vector<float> h_first, l_first;
    std::vector<float> h_step, l_step;
    GpuTpWeightCacheInfo c1 = {};
    GpuTpWeightCacheInfo c2 = {};
    std::uint64_t r_on = 0;
    {
      GpuModelState st = make_state(p, g);
      const std::uint64_t r0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, cw, t12, st, &h_first, &l_first, pv, *rt);
      c1 = gpu_tp_weight_cache_info();
      gpu_forward_hc_tp(g, p, cw, t3, st, &h_step, &l_step, pv, *rt);
      c2 = gpu_tp_weight_cache_info();
      r_on = rt->exchange_rounds() - r0;
    }
    const double d_l = max_abs_diff_tp(l_step, l_ref);
    const double d_h = max_abs_diff_tp(h_step, h_ref);
    std::printf("[rank %d] TP-cache default: first(hits=%zu misses=%zu) second(hits_add=%zu "
                "misses_add=%zu saved=%.3f MB cache=%.3f MB device=%.1f MB budget=%.1f MB "
                "entries=%zu) diff logits=%.3e hidden=%.3e rounds=%llu\n",
                rank, c1.hits, c1.misses, c2.hits - c1.hits, c2.misses - c1.misses,
                static_cast<double>(c2.bytes_saved - c1.bytes_saved) / 1048576.0,
                static_cast<double>(c2.entry_bytes) / 1048576.0,
                static_cast<double>(c2.slab_bytes) / 1048576.0,
                static_cast<double>(c2.budget_bytes) / 1048576.0, c2.entry_count, d_l, d_h,
                (unsigned long long)r_on);
    CHECK(r_on == exp_rounds_two, "TP cache enabled two-step rounds=%llu expected %llu",
          (unsigned long long)r_on, (unsigned long long)exp_rounds_two);
    CHECK(c1.hits == 0 && c1.misses > 0, "TP cache first call: hits=%zu misses=%zu", c1.hits,
          c1.misses);
    CHECK(c2.hits > c1.hits, "TP cache second call no hits: %zu vs %zu", c2.hits, c1.hits);
    CHECK(c2.bytes_saved > c1.bytes_saved, "TP cache second call no bytes_saved");
    CHECK(c2.misses == c1.misses, "TP cache second call missed again: %zu -> %zu", c1.misses,
          c2.misses);
    CHECK(c2.entry_bytes > 0 && c2.slab_bytes >= c2.entry_bytes &&
              c2.slab_bytes <= c2.budget_bytes,
          "TP cache slab=%zu entry=%zu budget=%zu", c2.slab_bytes, c2.entry_bytes,
          c2.budget_bytes);
    CHECK(c2.budget_bytes == (4096ull << 20), "TP cache default budget=%zu", c2.budget_bytes);
    CHECK(d_l <= 1e-6 && d_h <= 1e-6, "TP cache cached vs disabled diverge: logits=%.3e hidden=%.3e",
          d_l, d_h);

    // (c) 外部修改层权重首元素：摘要变化 → 该张量 miss 并重传；与禁用参考一致。
    const std::string mod_name = adapter->tensor_name(
        p, 0, g.layer_full[0] ? arch::TensorRole::AttnQ : arch::TensorRole::GdnQkv);
    Matrix* mod_m = cw.mutable_find(mod_name);
    CHECK(mod_m != nullptr && !mod_m->data.empty(), "TP cache edit target missing: %s",
          mod_name.c_str());
    if (mod_m != nullptr && !mod_m->data.empty()) mod_m->data[0] += 0.5f;
    cenv.set("PT10_GPU_TP_CACHE_MB", "4096");
    gpu_tp_weight_cache_reset_stats();
    std::vector<float> h_mod, l_mod;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, cw, ts, st, &h_mod, &l_mod, pv, *rt);
    }
    const GpuTpWeightCacheInfo cm = gpu_tp_weight_cache_info();
    cenv.set("PT10_GPU_TP_CACHE_MB", "0");
    std::vector<float> h_mod_ref, l_mod_ref;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, cw, ts, st, &h_mod_ref, &l_mod_ref, pv, *rt);
    }
    const double mod_l = max_abs_diff_tp(l_mod, l_mod_ref);
    const double mod_h = max_abs_diff_tp(h_mod, h_mod_ref);
    const double mod_edit = max_abs_diff_tp(l_mod_ref, l_ref);
    std::printf("[rank %d] TP-cache external-edit: hits=%zu misses=%zu edit_effect=%.3e "
                "cached_vs_disabled logits=%.3e hidden=%.3e\n",
                rank, cm.hits, cm.misses, mod_edit, mod_l, mod_h);
    CHECK(cm.misses >= 1 && cm.hits > 0, "TP cache external edit: hits=%zu misses=%zu", cm.hits,
          cm.misses);
    CHECK(mod_l <= 1e-6 && mod_h <= 1e-6,
          "TP cache external edit cached vs disabled: logits=%.3e hidden=%.3e", mod_l, mod_h);
    CHECK(mod_edit > 1e-5, "TP cache external edit had no effect: %.3e", mod_edit);

    // (d) 几何/表切换：不同 hc_count + 新 seed → 全部 miss 且与禁用一致。
    arch::Profile p2 = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
    p2.hc_count = 2;
    p2.hc_lowrank = p2.hidden / 8;
    if (p2.has_hc()) {
      const GpuModelGeom g2 = gpu_model_geom(p2);
      SyntheticWeights w2(43, p2, *adapter);
      cenv.set("PT10_GPU_TP_CACHE_MB", "4096");
      gpu_tp_weight_cache_reset_stats();
      std::vector<float> h2, l2;
      {
        GpuModelState st = make_state(p2, g2);
        gpu_forward_hc_tp(g2, p2, w2, ts, st, &h2, &l2, pv, *rt);
      }
      const GpuTpWeightCacheInfo cg = gpu_tp_weight_cache_info();
      cenv.set("PT10_GPU_TP_CACHE_MB", "0");
      std::vector<float> h2r, l2r;
      {
        GpuModelState st = make_state(p2, g2);
        gpu_forward_hc_tp(g2, p2, w2, ts, st, &h2r, &l2r, pv, *rt);
      }
      const double gl = max_abs_diff_tp(l2, l2r);
      const double gh = max_abs_diff_tp(h2, h2r);
      std::printf("[rank %d] TP-cache geom/table-switch: hits=%zu misses=%zu diff logits=%.3e "
                  "hidden=%.3e\n",
                  rank, cg.hits, cg.misses, gl, gh);
      CHECK(cg.hits == 0 && cg.misses > 0, "TP cache geom switch: hits=%zu misses=%zu", cg.hits,
            cg.misses);
      CHECK(gl <= 1e-6 && gh <= 1e-6,
            "TP cache geom switch diverge: logits=%.3e hidden=%.3e", gl, gh);
    }

    // (e) 小预算回退：0.02 MiB → 大量回退，数值与禁用一致（含多步）。
    SyntheticWeights w3(47, p, *adapter);
    cenv.set("PT10_GPU_TP_CACHE_MB", "0.02");
    gpu_tp_weight_cache_reset_stats();
    std::vector<float> h3, l3;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, w3, t12, st, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, p, w3, t3, st, &h3, &l3, pv, *rt);
    }
    const GpuTpWeightCacheInfo cs = gpu_tp_weight_cache_info();
    cenv.set("PT10_GPU_TP_CACHE_MB", "0");
    std::vector<float> h3r, l3r;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, w3, t12, st, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, p, w3, t3, st, &h3r, &l3r, pv, *rt);
    }
    const double sl = max_abs_diff_tp(l3, l3r);
    const double sh = max_abs_diff_tp(h3, h3r);
    std::printf("[rank %d] TP-cache small-budget(0.02MiB): fallbacks=%zu fallback_bytes=%zu "
                "slab=%zu budget=%zu cache=%zu hits=%zu diff logits=%.3e hidden=%.3e\n",
                rank, cs.fallbacks, cs.fallback_bytes, cs.slab_bytes, cs.budget_bytes,
                cs.entry_bytes, cs.hits, sl, sh);
    CHECK(cs.budget_bytes == static_cast<std::size_t>(0.02 * 1048576.0),
          "TP cache small budget=%zu", cs.budget_bytes);
    CHECK(cs.fallbacks > 0 && cs.fallback_bytes > 0,
          "TP cache small budget did not fallback: fallbacks=%zu", cs.fallbacks);
    CHECK(cs.slab_bytes <= cs.budget_bytes, "TP cache small budget exceeded: slab=%zu budget=%zu",
          cs.slab_bytes, cs.budget_bytes);
    CHECK(sl <= 1e-6 && sh <= 1e-6, "TP cache small budget diverge: logits=%.3e hidden=%.3e", sl,
          sh);

    // (f) 小预算驱逐：0.1 MiB 下先缓存表 A，再跑同几何新表 B → 驱逐 A 的旧条目。
    cenv.set("PT10_GPU_TP_CACHE_MB", "0.1");
    gpu_tp_weight_cache_reset_stats();
    SyntheticWeights wa(53, p, *adapter);
    std::vector<float> ha, la;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, wa, ts, st, &ha, &la, pv, *rt);
    }
    const GpuTpWeightCacheInfo ca = gpu_tp_weight_cache_info();
    gpu_tp_weight_cache_reset_stats();
    SyntheticWeights wb(59, p, *adapter);
    std::vector<float> hb, lb;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, wb, ts, st, &hb, &lb, pv, *rt);
    }
    const GpuTpWeightCacheInfo cb = gpu_tp_weight_cache_info();
    cenv.set("PT10_GPU_TP_CACHE_MB", "0");
    std::vector<float> hbr, lbr;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, wb, ts, st, &hbr, &lbr, pv, *rt);
    }
    const double bl = max_abs_diff_tp(lb, lbr);
    const double bh = max_abs_diff_tp(hb, hbr);
    std::printf("[rank %d] TP-cache eviction(0.1MiB): A cache=%zu B evicted_entries=%zu "
                "evicted_bytes=%zu fallbacks=%zu hits=%zu slab=%zu budget=%zu diff "
                "logits=%.3e hidden=%.3e\n",
                rank, ca.entry_bytes, cb.evictions, cb.evicted_bytes, cb.fallbacks, cb.hits,
                cb.slab_bytes, cb.budget_bytes, bl, bh);
    CHECK(ca.entry_bytes > 0, "TP cache eviction setup cached nothing");
    CHECK(cb.evictions > 0 && cb.evicted_bytes > 0,
          "TP cache small budget replacement did not evict: evictions=%zu", cb.evictions);
    CHECK(cb.hits == 0, "TP cache new table should not hit: hits=%zu", cb.hits);
    CHECK(cb.slab_bytes <= cb.budget_bytes, "TP cache eviction slab=%zu budget=%zu",
          cb.slab_bytes, cb.budget_bytes);
    CHECK(bl <= 1e-6 && bh <= 1e-6, "TP cache eviction diverge: logits=%.3e hidden=%.3e", bl,
          bh);
    std::fflush(stdout);
  }

  // ---- M12-2：TP 路由专家切片 VRAM 缓存（PT10_GPU_TP_EXPERT_CACHE_MB） ----
  {
    env_guard.unset("PT10_GPU_PLE");
    EnvGuardTp eenv;
    eenv.save("PT10_GPU_TP_EXPERT_CACHE_MB");
    eenv.save("PT10_GPU_TP_CACHE_MB");
    eenv.set("PT10_GPU_TP_CACHE_MB", "4096");  // 层权重缓存大预算，隔离专家缓存统计
    SyntheticWeights ew(71, p, *adapter);
    const std::vector<int> ets = {1, 2, 3};

    // (a) 禁用（未设）参考：无条目/无命中，预算 0。
    eenv.unset("PT10_GPU_TP_EXPERT_CACHE_MB");
    gpu_tp_expert_cache_reset_stats();
    std::vector<float> h_off, l_off;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew, ets, st, &h_off, &l_off, pv, *rt);
    }
    const GpuTpExpertCacheInfo eoff = gpu_tp_expert_cache_info();
    std::printf("[rank %d] TP-expert-cache disabled: budget=%zu hits=%zu misses=%zu entries=%zu\n",
                rank, eoff.budget_bytes, eoff.hits, eoff.misses, eoff.entry_count);
    CHECK(eoff.budget_bytes == 0 && eoff.hits == 0 && eoff.entry_bytes == 0 &&
              eoff.slab_bytes == 0 && eoff.entry_count == 0 && eoff.misses == 0,
          "TP expert cache disabled stats: budget=%zu hits=%zu entries=%zu", eoff.budget_bytes,
          eoff.hits, eoff.entry_count);

    // (b) 开启 4096 MiB：首调 miss 无 hit；次调同权重/同 token/新 state → 全命中且与禁用逐位同值。
    eenv.set("PT10_GPU_TP_EXPERT_CACHE_MB", "4096");
    gpu_tp_expert_cache_reset_stats();
    std::vector<float> h1, l1, h2, l2;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew, ets, st, &h1, &l1, pv, *rt);
    }
    const GpuTpExpertCacheInfo e1 = gpu_tp_expert_cache_info();
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew, ets, st, &h2, &l2, pv, *rt);
    }
    const GpuTpExpertCacheInfo e2 = gpu_tp_expert_cache_info();
    const double e_l1 = max_abs_diff_tp(l1, l_off);
    const double e_h1 = max_abs_diff_tp(h1, h_off);
    const double e_l2 = max_abs_diff_tp(l2, l_off);
    const double e_h2 = max_abs_diff_tp(h2, h_off);
    std::printf("[rank %d] TP-expert-cache warm: 1st(misses=%zu hits=%zu entries=%zu bytes=%zu "
                "slab=%zu budget=%zu) 2nd(hits_add=%zu misses_add=%zu saved_add=%.3f MB "
                "evict_add=%zu fb_add=%zu) diff1 logits=%.3e hidden=%.3e diff2 logits=%.3e "
                "hidden=%.3e\n",
                rank, e1.misses, e1.hits, e1.entry_count, e1.entry_bytes, e1.slab_bytes,
                e1.budget_bytes, e2.hits - e1.hits, e2.misses - e1.misses,
                static_cast<double>(e2.bytes_saved - e1.bytes_saved) / 1048576.0,
                e2.evictions - e1.evictions, e2.fallbacks - e1.fallbacks, e_l1, e_h1, e_l2, e_h2);
    CHECK(e1.budget_bytes == (4096ull << 20), "TP expert cache budget=%zu", e1.budget_bytes);
    CHECK(e1.hits == 0 && e1.misses > 0 && e1.entry_count > 0 && e1.entry_bytes > 0,
          "TP expert cache first call: hits=%zu misses=%zu entries=%zu", e1.hits, e1.misses,
          e1.entry_count);
    CHECK(e1.evictions == 0 && e1.fallbacks == 0,
          "TP expert cache first call evict=%zu fb=%zu", e1.evictions, e1.fallbacks);
    CHECK(e2.hits > e1.hits && e2.misses == e1.misses,
          "TP expert cache second call: hits %zu->%zu misses %zu->%zu", e1.hits, e2.hits,
          e1.misses, e2.misses);
    CHECK(e2.bytes_saved > e1.bytes_saved && e2.evictions == 0 && e2.fallbacks == 0,
          "TP expert cache second call: saved=%zu evict=%zu fb=%zu",
          static_cast<size_t>(e2.bytes_saved - e1.bytes_saved), e2.evictions, e2.fallbacks);
    CHECK(e2.slab_bytes >= e2.entry_bytes && e2.slab_bytes <= e2.budget_bytes,
          "TP expert cache slab=%zu entry=%zu budget=%zu", e2.slab_bytes, e2.entry_bytes,
          e2.budget_bytes);
    CHECK(e_l1 <= 1e-6 && e_h1 <= 1e-6 && e_l2 <= 1e-6 && e_h2 <= 1e-6,
          "TP expert cache diverge: 1st l=%.3e h=%.3e 2nd l=%.3e h=%.3e", e_l1, e_h1, e_l2,
          e_h2);

    // (c) 小预算驱逐：0.005 MiB 下换表 ew2 → 驱逐旧条目，slab<=budget，数值与禁用一致。
    eenv.set("PT10_GPU_TP_EXPERT_CACHE_MB", "0.005");
    gpu_tp_expert_cache_reset_stats();
    SyntheticWeights ew2(73, p, *adapter);
    std::vector<float> hs, ls;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew2, ets, st, &hs, &ls, pv, *rt);
    }
    const GpuTpExpertCacheInfo es = gpu_tp_expert_cache_info();
    eenv.unset("PT10_GPU_TP_EXPERT_CACHE_MB");
    std::vector<float> hsr, lsr;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew2, ets, st, &hsr, &lsr, pv, *rt);
    }
    const double es_l = max_abs_diff_tp(ls, lsr);
    const double es_h = max_abs_diff_tp(hs, hsr);
    std::printf("[rank %d] TP-expert-cache evict(0.005MiB): evicted=%zu evicted_bytes=%zu "
                "fallbacks=%zu hits=%zu entries=%zu slab=%zu budget=%zu diff logits=%.3e "
                "hidden=%.3e\n",
                rank, es.evictions, es.evicted_bytes, es.fallbacks, es.hits, es.entry_count,
                es.slab_bytes, es.budget_bytes, es_l, es_h);
    CHECK(es.evictions > 0 && es.evicted_bytes > 0,
          "TP expert cache small budget did not evict: evictions=%zu", es.evictions);
    CHECK(es.slab_bytes <= es.budget_bytes && es.slab_bytes > 0,
          "TP expert cache small budget slab=%zu budget=%zu", es.slab_bytes, es.budget_bytes);
    CHECK(es_l <= 1e-6 && es_h <= 1e-6,
          "TP expert cache eviction diverge: logits=%.3e hidden=%.3e", es_l, es_h);

    // (d) 外部修改专家权重内容：摘要变化 → 相应切片 miss 重传，输出与禁用一致。
    eenv.set("PT10_GPU_TP_EXPERT_CACHE_MB", "4096");
    EditableSyntheticWeightsTp ew3(79, p, *adapter);
    gpu_tp_expert_cache_reset_stats();
    std::vector<float> h3a, l3a;
    {
      GpuModelState st = make_state(p, g);
      gpu_forward_hc_tp(g, p, ew3, ets, st, &h3a, &l3a, pv, *rt);
    }
    const GpuTpExpertCacheInfo e3a = gpu_tp_expert_cache_info();
    std::uint32_t mod_layer = g.n_layers;
    for (std::uint32_t l = 0; l < g.n_layers; ++l) {
      if (g.layer_moe[l]) { mod_layer = l; break; }
    }
    CHECK(mod_layer < g.n_layers, "TP expert cache: no MoE layer in synthetic geom");
    if (mod_layer < g.n_layers) {
      const std::string ename =
          adapter->tensor_name(p, mod_layer, arch::TensorRole::MoeExpGateUp);
      Matrix* em = ew3.mutable_find(ename);
      CHECK(em != nullptr && !em->data.empty(), "TP expert cache edit target missing: %s",
            ename.c_str());
      if (em != nullptr && !em->data.empty()) {
        const std::uint64_t rpe = p.moe.intermediate;
        for (std::uint64_t e = 0; e < p.moe.n_experts; ++e) {
          const std::size_t idx = static_cast<std::size_t>(e * rpe) *
                                  static_cast<std::size_t>(em->cols);
          if (idx < em->data.size()) em->data[idx] += 0.5f;
        }
      }
      std::vector<float> h3b, l3b;
      {
        GpuModelState st = make_state(p, g);
        gpu_forward_hc_tp(g, p, ew3, ets, st, &h3b, &l3b, pv, *rt);
      }
      const GpuTpExpertCacheInfo e3b = gpu_tp_expert_cache_info();
      eenv.unset("PT10_GPU_TP_EXPERT_CACHE_MB");
      std::vector<float> h3r, l3r;
      {
        GpuModelState st = make_state(p, g);
        gpu_forward_hc_tp(g, p, ew3, ets, st, &h3r, &l3r, pv, *rt);
      }
      const double e3_l = max_abs_diff_tp(l3b, l3r);
      const double e3_h = max_abs_diff_tp(h3b, h3r);
      std::printf("[rank %d] TP-expert-cache content-edit: 1st misses=%zu 2nd misses_add=%zu "
                  "hits_add=%zu saved_add=%.3f MB diff logits=%.3e hidden=%.3e\n",
                  rank, e3a.misses, e3b.misses - e3a.misses, e3b.hits - e3a.hits,
                  static_cast<double>(e3b.bytes_saved - e3a.bytes_saved) / 1048576.0, e3_l,
                  e3_h);
      CHECK(e3b.misses > e3a.misses && e3b.hits > e3a.hits,
            "TP expert cache edit did not miss: misses %zu->%zu hits %zu->%zu", e3a.misses,
            e3b.misses, e3a.hits, e3b.hits);
      CHECK(e3_l <= 1e-6 && e3_h <= 1e-6,
            "TP expert cache edited weights diverge: logits=%.3e hidden=%.3e", e3_l, e3_h);
    }

    // (e) 守卫：预算 > 设备总显存 → 明确异常（不进入任何集合通信）。
    eenv.set("PT10_GPU_TP_EXPERT_CACHE_MB", "1000000");
    bool guard_threw = false;
    try {
      GpuModelState st = make_state(p, g);
      std::vector<float> hg, lg;
      gpu_forward_hc_tp(g, p, ew, ets, st, &hg, &lg, pv, *rt);
    } catch (const std::exception& ex) {
      guard_threw = std::string(ex.what()).find("expert cache budget") != std::string::npos;
    }
    std::printf("[rank %d] TP-expert-cache guard(1000000MiB): threw=%d\n", rank,
                guard_threw ? 1 : 0);
    CHECK(guard_threw, "TP expert cache budget guard did not throw");
    std::fflush(stdout);
  }

  // ---- M8-3：TP 路径 MoE 预填批处理（PT10_GPU_MOE_BATCH） ----
  // 合成几何 hidden=32、4 层（2 FullAttn + 2 GDN，均 MoE），10 token 强制/自动跨阈值：
  //   旧路径 rounds：emb 10 + attn 2×10=20 + MoE 4×10=40 + lm 1 = 71
  //   批处理 rounds：emb 1 + attn 2×1 + MoE 4×1 + lm 1 = 8（M12-1 批量路径）
  //   （hidden allreduce 128 B oneshot：整块 1,280 B 仍 oneshot，exchange bytes 与逐 token 相等）
  {
    env_guard.unset("PT10_GPU_PLE");
    EnvGuardTp benv;
    benv.save("PT10_GPU_MOE_BATCH");
    SyntheticWeights bw(61, p, *adapter);
    const std::vector<int> btoks = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    // (a) 强制旧路径（10 token）参考
    benv.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState st_off = make_state(p, g);
    std::vector<float> off_h, off_l;
    std::uint64_t r0 = rt->exchange_rounds();
    std::uint64_t b0 = rt->exchange_bytes();
    gpu_forward_hc_tp(g, p, bw, btoks, st_off, &off_h, &off_l, pv, *rt);
    const std::uint64_t r_off10 = rt->exchange_rounds() - r0;
    const std::uint64_t b_off10 = rt->exchange_bytes() - b0;
    CHECK(r_off10 == (nranks > 1 ? 71u : 0u), "TP moe-batch off rounds=%llu expected 71",
          (unsigned long long)r_off10);

    // (b) 强制批处理（10 token）vs 旧路径
    benv.set("PT10_GPU_MOE_BATCH", "1");
    GpuModelState st_on = make_state(p, g);
    std::vector<float> on_h, on_l;
    r0 = rt->exchange_rounds();
    b0 = rt->exchange_bytes();
    gpu_forward_hc_tp(g, p, bw, btoks, st_on, &on_h, &on_l, pv, *rt);
    const std::uint64_t r_on10 = rt->exchange_rounds() - r0;
    const std::uint64_t b_on10 = rt->exchange_bytes() - b0;
    const double b10_l = max_abs_diff_tp(on_l, off_l);
    const double b10_h = max_abs_diff_tp(on_h, off_h);
    const double b10_s = max_abs_diff_state_tp(st_on, st_off);
    CHECK(r_on10 == (nranks > 1 ? 8u : 0u), "TP moe-batch on rounds=%llu expected 8",
          (unsigned long long)r_on10);
    CHECK(b_on10 == b_off10, "TP moe-batch exchange bytes=%llu != off-path=%llu",
          (unsigned long long)b_on10, (unsigned long long)b_off10);
    // M9-3：严格逐位门（0.0，非容差）——slot 顺序 + FFMA + 固定 rank 升序归约。
    CHECK(b10_l == 0.0 && b10_h == 0.0 && b10_s == 0.0,
          "TP moe-batch on/off not bitwise: logits=%.3e hidden=%.3e state=%.3e", b10_l, b10_h,
          b10_s);
    CHECK(st_on.position == btoks.size(), "TP moe-batch position=%u", st_on.position);

    // (c) auto（未设 env）：10 token ≥ 阈值 8 → 批处理 35；3 token < 8 → 旧路径 22（默认不变）
    benv.unset("PT10_GPU_MOE_BATCH");
    std::uint64_t r_auto10 = 0, r_auto3 = 0;
    {
      GpuModelState st = make_state(p, g);
      std::vector<float> ah, al;
      const std::uint64_t q0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, bw, btoks, st, &ah, &al, pv, *rt);
      r_auto10 = rt->exchange_rounds() - q0;
    }
    {
      const std::vector<int> t3 = {1, 2, 3};
      GpuModelState st = make_state(p, g);
      std::vector<float> ah, al;
      const std::uint64_t q0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, bw, t3, st, &ah, &al, pv, *rt);
      r_auto3 = rt->exchange_rounds() - q0;
    }
    CHECK(r_auto3 == (nranks > 1 ? 22u : 0u),
          "TP moe-batch auto 3-token rounds=%llu expected 22", (unsigned long long)r_auto3);
    CHECK(r_auto10 == (nranks > 1 ? 8u : 0u),
          "TP moe-batch auto 10-token rounds=%llu expected 8", (unsigned long long)r_auto10);

    // (d) 强制批处理 3 token（低于阈值）vs 旧路径 3 token：rounds 14 vs 22，严格逐位
    std::vector<float> off3_h, off3_l, on3_h, on3_l;
    std::uint64_t r_off3 = 0, r_on3 = 0;
    GpuModelState st_off3 = make_state(p, g);
    GpuModelState st_on3 = make_state(p, g);
    {
      const std::vector<int> t3 = {1, 2, 3};
      benv.set("PT10_GPU_MOE_BATCH", "0");
      const std::uint64_t q0 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, bw, t3, st_off3, &off3_h, &off3_l, pv, *rt);
      r_off3 = rt->exchange_rounds() - q0;
      benv.set("PT10_GPU_MOE_BATCH", "1");
      const std::uint64_t q1 = rt->exchange_rounds();
      gpu_forward_hc_tp(g, p, bw, t3, st_on3, &on3_h, &on3_l, pv, *rt);
      r_on3 = rt->exchange_rounds() - q1;
    }
    const double b3_l = max_abs_diff_tp(on3_l, off3_l);
    const double b3_h = max_abs_diff_tp(on3_h, off3_h);
    const double b3_s = max_abs_diff_state_tp(st_on3, st_off3);
    CHECK(r_off3 == (nranks > 1 ? 22u : 0u), "TP moe-batch off 3-token rounds=%llu",
          (unsigned long long)r_off3);
    CHECK(r_on3 == (nranks > 1 ? 8u : 0u), "TP moe-batch on 3-token rounds=%llu expected 8",
          (unsigned long long)r_on3);
    CHECK(b3_l == 0.0 && b3_h == 0.0 && b3_s == 0.0,
          "TP moe-batch 3-token on/off not bitwise: %.3e/%.3e/%.3e", b3_l, b3_h, b3_s);

    // (e) 跨调用/跨阈值多步：{1..5} 旧路径 → {6..10} 批处理，对比两步均旧路径，输出/状态一致
    std::vector<float> ms_off_h, ms_off_l, ms_mix_h, ms_mix_l;
    GpuModelState st_ms_off = make_state(p, g);
    GpuModelState st_ms_on = make_state(p, g);
    {
      const std::vector<int> tA = {1, 2, 3, 4, 5};
      const std::vector<int> tB = {6, 7, 8, 9, 10};
      benv.set("PT10_GPU_MOE_BATCH", "0");
      gpu_forward_hc_tp(g, p, bw, tA, st_ms_off, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, p, bw, tB, st_ms_off, &ms_off_h, &ms_off_l, pv, *rt);
      benv.set("PT10_GPU_MOE_BATCH", "1");
      gpu_forward_hc_tp(g, p, bw, tA, st_ms_on, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, p, bw, tB, st_ms_on, &ms_mix_h, &ms_mix_l, pv, *rt);
    }
    const double msb_l = max_abs_diff_tp(ms_mix_l, ms_off_l);
    const double msb_h = max_abs_diff_tp(ms_mix_h, ms_off_h);
    const double msb_s = max_abs_diff_state_tp(st_ms_on, st_ms_off);
    CHECK(msb_l == 0.0 && msb_h == 0.0 && msb_s == 0.0,
          "TP moe-batch multistep on/off not bitwise: logits=%.3e hidden=%.3e state=%.3e", msb_l,
          msb_h, msb_s);

    // (f) 边界：ntok=1 强制批处理（m=1 分组/scatter）vs 旧路径
    std::vector<float> one_off_l, one_off_h, one_on_l, one_on_h;
    GpuModelState st_one_off = make_state(p, g);
    GpuModelState st_one_on = make_state(p, g);
    {
      const std::vector<int> t1 = {7};
      benv.set("PT10_GPU_MOE_BATCH", "0");
      gpu_forward_hc_tp(g, p, bw, t1, st_one_off, &one_off_h, &one_off_l, pv, *rt);
      benv.set("PT10_GPU_MOE_BATCH", "1");
      gpu_forward_hc_tp(g, p, bw, t1, st_one_on, &one_on_h, &one_on_l, pv, *rt);
    }
    const double one_l = max_abs_diff_tp(one_on_l, one_off_l);
    const double one_h = max_abs_diff_tp(one_on_h, one_off_h);
    const double one_s = max_abs_diff_state_tp(st_one_on, st_one_off);
    CHECK(one_l == 0.0 && one_h == 0.0 && one_s == 0.0,
          "TP moe-batch 1-token on/off not bitwise: %.3e/%.3e/%.3e", one_l, one_h, one_s);

    std::printf("[rank %d] TP-moe-batch: 10tok rounds off/on=%llu/%llu bytes off/on=%llu/%llu "
                "| diff logits=%.3e hidden=%.3e state=%.3e | auto3 rounds=%llu auto10_total=%llu "
                "| 3tok rounds=%llu/%llu diff=%.3e/%.3e/%.3e | multistep diff=%.3e/%.3e/%.3e | "
                "1tok diff=%.3e/%.3e/%.3e\n",
                rank, (unsigned long long)r_off10, (unsigned long long)r_on10,
                (unsigned long long)b_off10, (unsigned long long)b_on10, b10_l, b10_h, b10_s,
                (unsigned long long)r_auto3, (unsigned long long)r_auto10,
                (unsigned long long)r_off3, (unsigned long long)r_on3, b3_l, b3_h, b3_s, msb_l,
                msb_h, msb_s, one_l, one_h, one_s);
    std::fflush(stdout);
  }

  // ---- M12-1：TP 跨调用 GPU 状态缓存（resident 惰性物化/隔离/跳变 + 批处理组合） ----
  {
    env_guard.unset("PT10_GPU_PLE");
    EnvGuardTp renv;
    renv.save("PT10_GPU_STATE_RESIDENT");
    renv.save("PT10_GPU_MOE_BATCH");
    SyntheticWeights rw(67, p, *adapter);
    const std::vector<int> t12 = {1, 2};
    const std::vector<int> t34 = {3, 4};
    const std::vector<int> t5 = {5};
    renv.unset("PT10_GPU_STATE_RESIDENT");
    renv.unset("PT10_GPU_MOE_BATCH");
    std::vector<float> ref_h, ref_l;
    GpuModelState st_ref = make_state(p, g);
    gpu_forward_hc_tp(g, p, rw, t12, st_ref, nullptr, nullptr, pv, *rt);
    gpu_forward_hc_tp(g, p, rw, t34, st_ref, nullptr, nullptr, pv, *rt);
    gpu_forward_hc_tp(g, p, rw, t5, st_ref, &ref_h, &ref_l, pv, *rt);

    // (a) resident {1,2}+{3,4} -> 切回 sync {5}（隐式物化）与 sync 参考逐位一致。
    renv.set("PT10_GPU_STATE_RESIDENT", "1");
    GpuModelState st_res = make_state(p, g);
    gpu_forward_hc_tp(g, p, rw, t12, st_res, nullptr, nullptr, pv, *rt);
    bool full_any = false, host_stale = true;
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (!g.layer_full[l]) continue;
      full_any = true;
      if (!st_res.full[l].keys.empty() || !st_res.full[l].values.empty()) host_stale = false;
    }
    CHECK(st_res.position == 2, "TP state resident pos=%u", st_res.position);
    CHECK(full_any && host_stale, "TP state resident did not skip host KV writeback (any=%d stale=%d)",
          (int)full_any, (int)host_stale);
    gpu_forward_hc_tp(g, p, rw, t34, st_res, nullptr, nullptr, pv, *rt);
    CHECK(st_res.position == 4, "TP state resident pos2=%u", st_res.position);
    renv.set("PT10_GPU_STATE_RESIDENT", "0");
    std::vector<float> rs_h, rs_l;
    gpu_forward_hc_tp(g, p, rw, t5, st_res, &rs_h, &rs_l, pv, *rt);
    CHECK(rs_l.size() == ref_l.size() && rs_h.size() == ref_h.size(), "TP state resident size");
    const double rdl = max_abs_diff_tp(rs_l, ref_l);
    const double rdh = max_abs_diff_tp(rs_h, ref_h);
    const double rds = max_abs_diff_state_tp(st_res, st_ref);
    CHECK(rdl == 0.0 && rdh == 0.0 && rds == 0.0,
          "TP state resident->sync not bitwise: logits=%.3e hidden=%.3e state=%.3e", rdl, rdh,
          rds);

    // (b) 换 state 对象隔离：resident A{1,2} -> 新对象 B{1..5} -> 回 A{3,4,5}。
    renv.set("PT10_GPU_STATE_RESIDENT", "1");
    GpuModelState st_a = make_state(p, g);
    GpuModelState st_b = make_state(p, g);
    std::vector<float> b_h, b_l, a_h, a_l;
    const std::vector<int> t345 = {3, 4, 5};
    const std::vector<int> ta = {1, 2};
    const std::vector<int> tb_all = {1, 2, 3, 4, 5};
    gpu_forward_hc_tp(g, p, rw, ta, st_a, nullptr, nullptr, pv, *rt);
    gpu_forward_hc_tp(g, p, rw, tb_all, st_b, &b_h, &b_l, pv, *rt);
    gpu_forward_hc_tp(g, p, rw, t345, st_a, &a_h, &a_l, pv, *rt);
    const double bdl = max_abs_diff_tp(b_l, ref_l);
    const double bdh = max_abs_diff_tp(b_h, ref_h);
    const double adl = max_abs_diff_tp(a_l, ref_l);
    const double adh = max_abs_diff_tp(a_h, ref_h);
    CHECK(bdl == 0.0 && bdh == 0.0, "TP state other-object B diverge: %.3e/%.3e", bdl, bdh);
    CHECK(adl == 0.0 && adh == 0.0, "TP state other-object resumes A diverge: %.3e/%.3e", adl,
          adh);
    CHECK(st_a.position == 5 && st_b.position == 5, "TP state other-object positions %u/%u",
          st_a.position, st_b.position);

    // (c) position 跳变/reset：resident 推进后 reset 再跑 {1..5} 与 sync 参考一致。
    st_a.reset(p.n_layers);
    CHECK(st_a.position == 0, "TP state reset pos=%u", st_a.position);
    std::vector<float> z_h, z_l;
    gpu_forward_hc_tp(g, p, rw, tb_all, st_a, &z_h, &z_l, pv, *rt);
    const double zdl = max_abs_diff_tp(z_l, ref_l);
    const double zdh = max_abs_diff_tp(z_h, ref_h);
    CHECK(zdl == 0.0 && zdh == 0.0, "TP state resident after reset diverge: %.3e/%.3e", zdl,
          zdh);
    CHECK(st_a.position == 5, "TP state reset-after position=%u", st_a.position);

    // (d) resident + 强制批处理 10 token：与 sync 强制批处理逐位一致；切回 sync 续 1 token 一致。
    renv.set("PT10_GPU_MOE_BATCH", "1");
    renv.set("PT10_GPU_STATE_RESIDENT", "0");
    SyntheticWeights bw2(71, p, *adapter);
    const std::vector<int> ten = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::vector<float> sf_h, sf_l;
    GpuModelState st_sf = make_state(p, g);
    gpu_forward_hc_tp(g, p, bw2, ten, st_sf, &sf_h, &sf_l, pv, *rt);
    renv.set("PT10_GPU_STATE_RESIDENT", "1");
    std::vector<float> rf_h, rf_l;
    GpuModelState st_rf = make_state(p, g);
    gpu_forward_hc_tp(g, p, bw2, ten, st_rf, &rf_h, &rf_l, pv, *rt);
    const double fdl = max_abs_diff_tp(rf_l, sf_l);
    const double fdh = max_abs_diff_tp(rf_h, sf_h);
    CHECK(fdl == 0.0 && fdh == 0.0, "TP resident+batch not bitwise: %.3e/%.3e", fdl, fdh);
    renv.set("PT10_GPU_STATE_RESIDENT", "0");
    std::vector<float> sn_h, sn_l, rn_h, rn_l;
    const std::vector<int> t11 = {11};
    gpu_forward_hc_tp(g, p, bw2, t11, st_sf, &sn_h, &sn_l, pv, *rt);
    gpu_forward_hc_tp(g, p, bw2, t11, st_rf, &rn_h, &rn_l, pv, *rt);
    const double ndl = max_abs_diff_tp(rn_l, sn_l);
    const double ndh = max_abs_diff_tp(rn_h, sn_h);
    const double nds = max_abs_diff_state_tp(st_rf, st_sf);
    CHECK(ndl == 0.0 && ndh == 0.0 && nds == 0.0,
          "TP resident+batch continuation not bitwise: %.3e/%.3e/%.3e", ndl, ndh, nds);
    std::printf("[rank %d] TP-state-cache: resident->sync=%.3e/%.3e/%.3e | other-obj "
                "B=%.3e/%.3e A=%.3e/%.3e | reset=%.3e/%.3e | resident+batch=%.3e/%.3e, "
                "cont=%.3e/%.3e/%.3e\n",
                rank, rdl, rdh, rds, bdl, bdh, adl, adh, zdl, zdh, fdl, fdh, ndl, ndh, nds);
    std::fflush(stdout);
  }

  // ---- M14-2：GDN 线性注意力按头 TP 切分（PT10_GPU_TP_GDN_SHARD=1）数值门 ----
  {
    EnvGuardTp genv;
    genv.set("PT10_GPU_TP_GDN_SHARD", "1");
    genv.unset("PT10_GPU_MOE_BATCH");
    genv.unset("PT10_GPU_STATE_RESIDENT");
    const bool gdn_div = (nranks > 1) && (g.gdn_k_heads > 0) && (g.gdn_v_heads > 0) &&
                         (g.gdn_k_heads % nranks == 0) && (g.gdn_v_heads % nranks == 0);
    // (a) 单步 {1,2,3} 对照单卡参考
    std::vector<float> gs_h, gs_l;
    const std::uint64_t r0 = rt->exchange_rounds();
    {
      GpuModelState st_gs = make_state(p, g);
      gpu_forward_hc_tp(g, p, weights, toks, st_gs, &gs_h, &gs_l, pv, *rt);
    }
    const std::uint64_t r_gs = rt->exchange_rounds() - r0;
    const std::uint64_t exp_r_gs = (nranks > 1) ? (gdn_div ? 28u : 22u) : 0u;
    CHECK(r_gs == exp_r_gs, "M14-2 GDN shard rounds=%llu expected %llu",
          (unsigned long long)r_gs, (unsigned long long)exp_r_gs);
    const double gsl = max_abs_diff_tp(gs_l, ref_l);
    const double gsh = max_abs_diff_tp(gs_h, ref_h);
    CHECK(gsl <= 2e-3 || (lscale > 0 && gsl / lscale <= 2e-3),
          "M14-2 GDN shard logits max=%.3e", gsl);
    CHECK(gsh <= 2e-3 || (hscale > 0 && gsh / hscale <= 2e-3),
          "M14-2 GDN shard hidden max=%.3e", gsh);

    // (b) 多步 {1,2} + {3}（含 GDN 切分状态跨步复用）与 batch+resident 组合
    genv.set("PT10_GPU_MOE_BATCH", "1");
    genv.set("PT10_GPU_STATE_RESIDENT", "1");
    std::vector<float> gmb_h, gmb_l;
    {
      const std::vector<int> t12 = {1, 2};
      const std::vector<int> t3 = {3};
      GpuModelState st_gmb = make_state(p, g);
      gpu_forward_hc_tp(g, p, weights, t12, st_gmb, nullptr, nullptr, pv, *rt);
      gpu_forward_hc_tp(g, p, weights, t3, st_gmb, &gmb_h, &gmb_l, pv, *rt);
    }
    const double gmbl = max_abs_diff_tp(gmb_l, gs_l);
    const double gmbh = max_abs_diff_tp(gmb_h, gs_h);
    CHECK(gmbl <= 1e-4 && gmbh <= 1e-4,
          "M14-2 GDN shard batch+resident multistep diff=%.3e/%.3e", gmbl, gmbh);
    std::printf("[rank %d] M14-2 GDN-shard(div=%d): rounds=%llu | vs ref=%.3e/%.3e | "
                "batch+res multistep=%.3e/%.3e\n",
                rank, (int)gdn_div, (unsigned long long)r_gs, gsl, gsh, gmbl, gmbh);
    std::fflush(stdout);
  }

  // M14-3：lm_head 本地 Argmax (K=1) 与 Top-K (K=4) 归并数值/通信校验
  if (nranks > 1) {
    EnvGuardTp lenv;
    lenv.save("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX");
    lenv.save("PT10_GPU_TP_LMHEAD_TOPK");
    auto ref_argmax = [](const std::vector<float>& v) -> std::size_t {
      std::size_t best = 0;
      for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
      }
      return best;
    };
    const std::size_t expect_top1 = ref_argmax(tp_l);
    // (a) K=1 本地 Argmax
    lenv.set("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX", "1");
    GpuModelState st_la = make_state(p, g);
    std::vector<float> la_h, la_l;
    const std::uint64_t b0 = rt->exchange_bytes();
    gpu_forward_hc_tp(g, p, weights, toks, st_la, &la_h, &la_l, pv, *rt);
    const std::uint64_t la_bytes = rt->exchange_bytes() - b0;
    CHECK(la_l.size() == tp_l.size(), "M14-3 argmax logits size mismatch");
    const std::size_t got_top1 = ref_argmax(la_l);
    CHECK(got_top1 == expect_top1, "M14-3 argmax id=%zu expected=%zu", got_top1, expect_top1);
    CHECK(std::fabs(la_l[got_top1] - tp_l[expect_top1]) <= 1e-6,
          "M14-3 argmax val diff=%.3e", std::fabs(la_l[got_top1] - tp_l[expect_top1]));
    // (b) K=4 本地 Top-K
    lenv.set("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX", "0");
    lenv.set("PT10_GPU_TP_LMHEAD_TOPK", "4");
    GpuModelState st_tk = make_state(p, g);
    std::vector<float> tk_h, tk_l;
    gpu_forward_hc_tp(g, p, weights, toks, st_tk, &tk_h, &tk_l, pv, *rt);
    std::vector<std::size_t> ref_ord(tp_l.size());
    for (std::size_t i = 0; i < ref_ord.size(); ++i) ref_ord[i] = i;
    std::partial_sort(ref_ord.begin(), ref_ord.begin() + 4, ref_ord.end(),
                      [&](std::size_t a, std::size_t b) {
                        if (tp_l[a] != tp_l[b]) return tp_l[a] > tp_l[b];
                        return a < b;
                      });
    for (int k = 0; k < 4; ++k) {
      const std::size_t idx = ref_ord[static_cast<std::size_t>(k)];
      CHECK(std::fabs(tk_l[idx] - tp_l[idx]) <= 1e-6,
            "M14-3 top4[%d] id=%zu diff=%.3e", k, idx, std::fabs(tk_l[idx] - tp_l[idx]));
    }
    std::printf("[rank %d] M14-3 lm_head local argmax=%zu (exp=%zu) bytes=%llu | top4 exact PASS\n",
                rank, got_top1, expect_top1, (unsigned long long)la_bytes);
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
