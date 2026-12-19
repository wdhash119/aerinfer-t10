// SPDX-License-Identifier: Apache-2.0
// tests/model/test_gpu_model.cu — M2-2b GPU 全模型前向编排测试（owner: w-model）。
//
// 调用 src/model/gpu_model.hpp 的公开 API（gpu_model_geom / GpuModelState / gpu_forward_hc），
// 验证 GPU 整模型前向编排。本测试只负责调用/对拍，不含编排实现（实现在 gpu_model.cu）。
//
// 对拍策略（看板 T-8 / M-33 裁决）：
//   * 合成 Profile + HC：验证编排结构不崩、输出有限（必跑，不需 bundle）。
//   * 真实 bundle：GPU 整模跑 prompt {1,2,3}，直接对照 M2-1 已记录的 golden（不重跑
//     40 层 CPU 参考——那次 ~9-19 分钟只是 M2-1 的一次性基线门）。报 logits min/max/mean、
//     top-10，与 golden top-10 元素的 abs diff。
//   * 重门默认 SKIP（rc=77），不进常规 ctest（需要 PT10_REAL_WEIGHTS=1 + bundle 存在）。

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/types.hpp"

#include "gpu_dev.hpp"
#include "gpu_model.hpp"
#include "gpu_ple.hpp"
#include "model.hpp"
#include "ple_forward.hpp"
#include "pt10/ple.hpp"
#include "real_weights.hpp"
#include "gpu_ops.hpp"
#include "geom.hpp"

#include <cuda_runtime.h>

using namespace pt10;
using namespace pt10::model;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                          \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                             \
      std::printf(__VA_ARGS__);                                                    \
      std::printf("\n");                                                           \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

// ---------------------------------------------------------------------------
// 对拍工具
// ---------------------------------------------------------------------------

/// top-k token id（按值降序）。
std::vector<std::size_t> top_k(const std::vector<float>& v, int k) {
  std::vector<std::size_t> idx(v.size());
  for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](std::size_t a, std::size_t b) { return v[a] > v[b]; });
  idx.resize(static_cast<std::size_t>(k));
  return idx;
}

// ---------------------------------------------------------------------------
// M4-5（T-14）PLE 辅助：环境变量守卫、合成表/权重、GgufWeightTable PLE 矩阵包装
// ---------------------------------------------------------------------------

struct EnvVarState {
  std::string name;
  bool had = false;
  std::string value;
};

/// 保存/恢复环境变量（测试结束后不泄漏 PT10_GPU_PLE 等开关，避免影响后续默认全模门）。
class EnvGuard {
 public:
  EnvGuard() = default;
  ~EnvGuard() {
    for (auto it = vars_.rbegin(); it != vars_.rend(); ++it) {
      if (it->had) {
        setenv(it->name.c_str(), it->value.c_str(), 1);
      } else {
        unsetenv(it->name.c_str());
      }
    }
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;
  void save(const std::string& name) {
    for (const auto& v : vars_) {
      if (v.name == name) return;
    }
    EnvVarState s;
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
  std::vector<EnvVarState> vars_;
};

bool env_flag_on(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

/// 独立 F16 → F32（测试侧解码 PLE 权重原始字节用）。
float test_f16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      const float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

std::vector<float> ple_synth_values(std::size_t n, std::uint64_t seed, float lo, float hi) {
  std::vector<float> out(n);
  std::uint32_t s = static_cast<std::uint32_t>(seed);
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>((s >> 8) & 0xffffu) / 65535.0f;
    out[i] = lo + (hi - lo) * u;
  }
  return out;
}

void ple_append_u32(std::vector<std::uint8_t>& v, std::uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void ple_append_u64(std::vector<std::uint8_t>& v, std::uint64_t x) {
  for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void ple_append_str(std::vector<std::uint8_t>& v, const std::string& s) {
  ple_append_u64(v, s.size());
  v.insert(v.end(), s.begin(), s.end());
}
std::uint16_t ple_f32_to_f16(float v) {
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

/// 写一个最小 GGUF v3 合成 Q8_0 PLE 表（形状 [cols, rows]）。
void ple_write_synth_table(const std::string& path, std::uint64_t rows, std::uint32_t cols) {
  std::vector<std::uint8_t> h;
  h.insert(h.end(), {'G', 'G', 'U', 'F'});
  ple_append_u32(h, 3);
  ple_append_u64(h, 1);
  ple_append_u64(h, 3);
  ple_append_str(h, "general.architecture");
  ple_append_u32(h, 8);
  ple_append_str(h, "qwen4exp");
  ple_append_str(h, "general.name");
  ple_append_u32(h, 8);
  ple_append_str(h, "synthetic-ple-t14");
  ple_append_str(h, "ple.ngram_size");
  ple_append_u32(h, 4);
  ple_append_u32(h, 3);
  ple_append_str(h, "per_layer_token_embd.weight");
  ple_append_u32(h, 2);
  ple_append_u64(h, cols);
  ple_append_u64(h, rows);
  ple_append_u32(h, 8);  // Q8_0
  ple_append_u64(h, 0);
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
      const std::uint16_t d16 = ple_f32_to_f16(d);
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

/// 合成 PLE 权重表：SyntheticWeights 基础上给 PLE 层追加 ple_{key,value,norm_*,conv1d} F32 张量。
class SyntheticPleWeights final : public WeightTable {
 public:
  SyntheticPleWeights(std::uint64_t seed, const arch::Profile& p, const arch::ArchAdapter& adapter,
                      std::uint32_t table_cols)
      : base_(seed, p, adapter) {
    const std::uint64_t width = static_cast<std::uint64_t>(p.hc_count) * p.hidden;
    const std::uint32_t order = p.ple.ngram_size;
    const std::uint32_t heads = (order - 1) * 8;  // 测试常量 heads_per_ngram=8
    const std::uint64_t embed_dim = static_cast<std::uint64_t>(heads) * table_cols;
    const std::uint32_t taps = p.ple.conv_kernel;
    std::uint64_t seed_i = 9000;
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (l >= p.layer_has_ple.size() || !p.layer_has_ple[l]) continue;
      const std::string prefix = layer_prefix_of_layer(p, adapter, l,
                                                       layer_is_full_attn(p, l));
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
        m.data = ple_synth_values(static_cast<std::size_t>(rows * cols), seed_i++, lo, hi);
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

/// 真实 GgufWeightTable 的 PLE 权重包装：PLE 张量不在 required_cpu_tensors 枚举里，
/// CpuReferenceModel 的 PLE 钩子经 find() 取不到，因此从 raw_view 原始字节解码成 F32 Matrix。
class GgufPleWeightsWrapper final : public WeightTable {
 public:
  GgufPleWeightsWrapper(const GgufWeightTable& base, const arch::Profile& p,
                        const arch::ArchAdapter& adapter)
      : base_(base) {
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (l >= p.layer_has_ple.size() || !p.layer_has_ple[l]) continue;
      const std::string prefix = layer_prefix_of_layer(p, adapter, l,
                                                       layer_is_full_attn(p, l));
      add(adapter.tensor_name(p, l, arch::TensorRole::PleRouting));
      add(adapter.tensor_name(p, l, arch::TensorRole::PleDense));
      add(adapter.tensor_name(p, l, arch::TensorRole::PleKeyNorm));
      add(prefix + "ple_norm_query.weight");
      add(adapter.tensor_name(p, l, arch::TensorRole::PleValueNorm));
      add(adapter.tensor_name(p, l, arch::TensorRole::PleConvW));
    }
  }
  const Matrix* find(std::string_view tensor_name) const override {
    auto it = extra_.find(std::string(tensor_name));
    if (it != extra_.end()) return &it->second;
    return base_.find(tensor_name);
  }

 private:
  void add(const std::string& name) {
    GgufWeightTable::RawWeightView rv;
    if (!base_.raw_view(name, rv)) {
      throw Error(Error::Code::Contract, "test: PLE raw_view missing", name);
    }
    const std::uint64_t total = rv.rows * rv.cols;
    Matrix m;
    m.rows = rv.rows;
    m.cols = rv.cols;
    m.data.resize(static_cast<std::size_t>(total));
    if (rv.dtype == DType::F32) {
      if (rv.n_bytes != total * 4) throw Error(Error::Code::Contract, "test: PLE F32 size", name);
      std::memcpy(m.data.data(), rv.data, static_cast<std::size_t>(total) * 4);
    } else if (rv.dtype == DType::BF16) {
      if (rv.n_bytes != total * 2) throw Error(Error::Code::Contract, "test: PLE BF16 size", name);
      const auto* src = static_cast<const std::uint16_t*>(rv.data);
      for (std::uint64_t i = 0; i < total; ++i) {
        std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(&m.data[static_cast<std::size_t>(i)], &bits, 4);
      }
    } else if (rv.dtype == DType::F16) {
      if (rv.n_bytes != total * 2) throw Error(Error::Code::Contract, "test: PLE F16 size", name);
      const auto* src = static_cast<const std::uint16_t*>(rv.data);
      for (std::uint64_t i = 0; i < total; ++i) {
        m.data[static_cast<std::size_t>(i)] = test_f16_to_f32(src[i]);
      }
    } else {
      throw Error(Error::Code::Unsupported, "test: unsupported PLE weight dtype", name);
    }
    extra_.emplace(name, std::move(m));
  }

  const GgufWeightTable& base_;
  std::map<std::string, Matrix, std::less<>> extra_;
};

// ---------------------------------------------------------------------------
// 合成 Profile + HC：验证编排结构不崩、输出有限（必跑，不需 bundle）
// ---------------------------------------------------------------------------
void test_synthetic_structure() {
  std::printf("[synthetic] GPU 整模型编排结构验证（合成 Profile + HC）\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  // 合成 Profile 默认不带 HC（hc_count=0）；本编排只覆盖 HC 路径，故手动启用 HC
  // 几何（hc_count=4、hc_lowrank=hidden/8，与真实 bundle 同比例），让 SyntheticWeights
  // 生成 HC 张量，验证整模型 HC 编排结构不崩。
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) {
    std::printf("[synthetic] SKIP: 合成 Profile 无 HC\n");
    return;
  }
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(7, p, *adapter);

  GpuModelState st;
  st.reset(p.n_layers);
  // 合成 Profile 的 GDN 状态需初始化（与 CpuReferenceModel::reset 同构）。
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }

  std::vector<float> logits;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, st, nullptr, &logits);
  CHECK(logits.size() == p.vocab, "synthetic logits size %zu != vocab %u", logits.size(),
        p.vocab);
  bool finite = true;
  for (float v : logits) {
    if (!std::isfinite(v)) {
      finite = false;
      break;
    }
  }
  CHECK(finite, "synthetic logits 含非有限值");
  double lmax = 0;
  for (float v : logits) lmax = std::max(lmax, static_cast<double>(std::fabs(v)));
  std::printf("[synthetic] OK: logits[%zu] max|.|=%.4g\n", logits.size(), lmax);
}

// ---------------------------------------------------------------------------
// 合成 Profile + HC 多步状态保持：{1,2,3} 一次 vs {1,2} 后 {3} 两次调用。
// 验证 GDN conv_hist/ssm 与 FullAttn KV/indexer KV 的 device 驻留 + host 回写语义
// （第二次调用开始时从 host 状态恢复，结果应与单次调用一致）。
// ---------------------------------------------------------------------------
void init_synth_state(const arch::Profile& p, const GpuModelGeom& g, GpuModelState& st) {
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }
}

void test_synthetic_multistep() {
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(7, p, *adapter);

  GpuModelState s1;
  init_synth_state(p, g, s1);
  std::vector<float> h1, l1;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, s1, &h1, &l1);

  GpuModelState s2;
  init_synth_state(p, g, s2);
  std::vector<float> h2, l2;
  gpu_forward_hc(g, p, weights, {1, 2}, s2, &h2, &l2);
  gpu_forward_hc(g, p, weights, {3}, s2, &h2, &l2);

  CHECK(s1.position == 3 && s2.position == 3, "multistep position: %u vs %u", s1.position,
        s2.position);
  double lmax = 0, hmax = 0;
  CHECK(l1.size() == l2.size() && h1.size() == h2.size(), "multistep output size mismatch");
  for (std::size_t i = 0; i < l1.size() && i < l2.size(); ++i) {
    lmax = std::max(lmax, static_cast<double>(std::fabs(l1[i] - l2[i])));
  }
  for (std::size_t i = 0; i < h1.size() && i < h2.size(); ++i) {
    hmax = std::max(hmax, static_cast<double>(std::fabs(h1[i] - h2[i])));
  }
  double smax = 0, cmax = 0;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_full[l]) continue;
    const auto& a = s1.gdn[l].ssm;
    const auto& b = s2.gdn[l].ssm;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
      smax = std::max(smax, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    const auto& ca = s1.gdn[l].conv_hist;
    const auto& cb = s2.gdn[l].conv_hist;
    for (std::size_t i = 0; i < ca.size() && i < cb.size(); ++i) {
      cmax = std::max(cmax, static_cast<double>(std::fabs(ca[i] - cb[i])));
    }
  }
  std::printf("[synthetic] multistep: logits max|full-split|=%.3e hidden=%.3e ssm=%.3e conv=%.3e\n",
              lmax, hmax, smax, cmax);
  CHECK(lmax <= 1e-3, "multistep logits diverge: %.3e", lmax);
  CHECK(hmax <= 1e-3, "multistep hidden diverge: %.3e", hmax);
  CHECK(smax <= 1e-4, "multistep ssm state diverge: %.3e", smax);
  CHECK(cmax <= 1e-5, "multistep conv_hist diverge: %.3e", cmax);
}

// ---------------------------------------------------------------------------
// M4-5 synthetic PLE：opt-in（PT10_GPU_PLE=1）合成小几何 PLE 注入 + 多步状态持久性 +
// 与 CPU 参考（带 additive PLE 钩子）对拍。默认路径（没设 env）不得改变。
// ---------------------------------------------------------------------------
double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b);

void test_synthetic_ple() {
  const int fail_before = g_fail;
  std::printf("[synthetic-ple] GPU PLE opt-in 多步状态 + CPU(PLE) 对拍\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  p.ple.enabled = true;
  p.ple.ngram_size = 3;
  p.ple.conv_kernel = 4;
  p.ple.eos_token_id = 63;  // vocab=64
  p.ple.start_layer = 1;
  p.ple.end_layer = 1;
  p.layer_has_ple.assign(p.n_layers, false);
  p.layer_has_ple[1] = true;
  if (!p.has_hc()) {
    std::printf("[synthetic-ple] SKIP: 合成 Profile 无 HC\n");
    return;
  }
  constexpr std::uint32_t kTableCols = 32;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticPleWeights weights(7, p, *adapter, kTableCols);

  EnvGuard env;
  // 合成小表：ngram 常量覆盖（默认 vocab_base=10M 会产生 160M 行的真实尺度表）。
  env.set("PT10_GPU_PLE_NGRAM_VOCAB_BASE", "64");
  env.set("PT10_GPU_PLE_NGRAM_DIVISIBLE_BY", "8");
  env.set("PT10_GPU_PLE_NGRAM_SEED", "1234");
  const auto constants = pt10::ple::ple_qwen4exp_ngram_constants(p.vocab, 3, 8, 0);
  CHECK(constants.rows > 0 && constants.heads() == 16, "synthetic PLE constants heads=16 rows>0");
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
  // M6-3：临时表名带 PID，避免并行/重复进程互相覆盖。
  const std::filesystem::path table_path =
      tmp_dir / ("pt10_test_gpu_model_ple_table_" + std::to_string(static_cast<long>(::getpid())) +
                 ".gguf");
  ple_write_synth_table(table_path.string(), constants.rows, kTableCols);
  env.set("PT10_GPU_PLE_GGUF", table_path.string());
  pt10::ple::PleTable ple_table = pt10::ple::PleTable::open_mmap(table_path.string());
  CHECK(ple_table.valid() && ple_table.rows() == constants.rows &&
            ple_table.columns() == kTableCols,
        "synthetic PLE table open rows=%llu cols=%llu",
        static_cast<unsigned long long>(ple_table.rows()),
        static_cast<unsigned long long>(ple_table.columns()));

  // 1) 默认关（PT10_GPU_PLE 未设）：不做 PLE。
  env.unset("PT10_GPU_PLE");
  GpuModelState s_off;
  init_synth_state(p, g, s_off);
  std::vector<float> h_off, l_off;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, s_off, &h_off, &l_off);
  CHECK(!s_off.ple.initialized && s_off.ple.layers.empty(),
        "PLE-off state should stay empty (init=%d layers=%zu)", (int)s_off.ple.initialized,
        s_off.ple.layers.size());

  // 2) 开 PT10_GPU_PLE=1：一次 {1,2,3} prefill
  // M5-1：清零 PLE 权重缓存 / staging 计数，验证首次 miss + 批量异步查表（无 per-token sync）。
  gpu_ple_cache_reset_stats();
  pt10::ple::gpu::ple_gpu_staging_stats_reset();
  const std::size_t embed_dim = static_cast<std::size_t>(16) * kTableCols;
  const std::size_t ple_expected_bytes =
      (static_cast<std::size_t>(g.hc_width) * embed_dim +
       static_cast<std::size_t>(p.hidden) * embed_dim + 3 * static_cast<std::size_t>(g.hc_width) +
       static_cast<std::size_t>(g.hc_width) * p.ple.conv_kernel) *
      sizeof(float);
  env.set("PT10_GPU_PLE", "1");
  GpuModelState s1;
  init_synth_state(p, g, s1);
  std::vector<float> h1, l1;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, s1, &h1, &l1);
  {
    const GpuPleCacheStats cs = gpu_ple_cache_stats();
    const pt10::ple::gpu::PleGpuStagingStats ps = pt10::ple::gpu::ple_gpu_staging_stats();
    std::printf("[synthetic-ple] cache after 1st call: hits=%llu misses=%llu bytes_saved=%llu "
                "device_bytes=%zu | staging async=%llu sync=%llu grows=%llu bytes=%zu\n",
                (unsigned long long)cs.hits, (unsigned long long)cs.misses,
                (unsigned long long)cs.bytes_saved, cs.device_bytes,
                (unsigned long long)ps.async_calls, (unsigned long long)ps.sync_calls,
                (unsigned long long)ps.grow_count, ps.stage_bytes);
    CHECK(cs.hits == 0 && cs.misses == 1, "PLE cache 1st call hits=%llu misses=%llu",
          (unsigned long long)cs.hits, (unsigned long long)cs.misses);
    CHECK(cs.bytes_saved == 0, "PLE cache 1st call bytes_saved=%llu",
          (unsigned long long)cs.bytes_saved);
    CHECK(cs.device_bytes >= ple_expected_bytes,
          "PLE cache device_bytes=%zu < expected %zu", cs.device_bytes, ple_expected_bytes);
    CHECK(ps.async_calls == 1 && ps.sync_calls == 0,
          "PLE staging 1st call async=%llu sync=%llu", (unsigned long long)ps.async_calls,
          (unsigned long long)ps.sync_calls);
    CHECK(ps.grow_count == 1 && ps.stage_bytes >= static_cast<std::size_t>(3) * 16 * 34,
          "PLE staging grow=%llu bytes=%zu", (unsigned long long)ps.grow_count, ps.stage_bytes);
  }
  const std::size_t hist_len = static_cast<std::size_t>(p.ple.conv_kernel - 1) * 3;
  const std::size_t hist_floats = hist_len * g.hc_width;
  CHECK(s1.ple.initialized && s1.ple.layers.size() == 1, "PLE-on state initialized layers=%zu",
        s1.ple.layers.size());
  if (s1.ple.layers.size() == 1) {
    const auto& ps = s1.ple.layers[0];
    CHECK(ps.ngram_previous == std::vector<std::int32_t>({3, 2}),
          "PLE ngram context after {1,2,3}: got [%d,%d]",
          ps.ngram_previous.empty() ? -1 : ps.ngram_previous[0],
          ps.ngram_previous.size() < 2 ? -1 : ps.ngram_previous[1]);
    CHECK(ps.history.size() == hist_floats, "PLE history size %zu != %zu", ps.history.size(),
          hist_floats);
  }

  // 3) 1+1+1 多步 decode（带 PLE 状态跨调用持续）
  GpuModelState s2;
  init_synth_state(p, g, s2);
  std::vector<float> h2, l2;
  gpu_forward_hc(g, p, weights, {1}, s2, nullptr, nullptr);
  gpu_forward_hc(g, p, weights, {2}, s2, nullptr, nullptr);
  gpu_forward_hc(g, p, weights, {3}, s2, &h2, &l2);
  const double l_split = max_abs_diff(l1, l2);
  const double h_split = max_abs_diff(h1, h2);
  double hstate_split = 0.0;
  bool ngram_split_eq = false;
  if (s1.ple.layers.size() == 1 && s2.ple.layers.size() == 1) {
    ngram_split_eq = s1.ple.layers[0].ngram_previous == s2.ple.layers[0].ngram_previous;
    hstate_split = max_abs_diff(s1.ple.layers[0].history, s2.ple.layers[0].history);
  }
  std::printf("[synthetic-ple] multistep {{1,2,3}} vs 1+1+1: logits=%.3e hidden=%.3e "
              "history=%.3e ngram_eq=%d\n", l_split, h_split, hstate_split,
              ngram_split_eq ? 1 : 0);
  CHECK(l_split <= 1e-5, "PLE multistep logits diverge: %.3e", l_split);
  CHECK(h_split <= 1e-5, "PLE multistep hidden diverge: %.3e", h_split);
  CHECK(hstate_split <= 1e-5, "PLE multistep history state diverge: %.3e", hstate_split);
  CHECK(ngram_split_eq, "PLE multistep ngram context differs");
  {
    // M5-1：第二次及之后调用命中 PLE 权重缓存（免 H2D bytes_saved），staging 常驻复用。
    const GpuPleCacheStats cs = gpu_ple_cache_stats();
    const pt10::ple::gpu::PleGpuStagingStats ps = pt10::ple::gpu::ple_gpu_staging_stats();
    std::printf("[synthetic-ple] cache after 3 decode calls: hits=%llu misses=%llu "
                "bytes_saved=%llu | staging async=%llu sync=%llu grows=%llu\n",
                (unsigned long long)cs.hits, (unsigned long long)cs.misses,
                (unsigned long long)cs.bytes_saved, (unsigned long long)ps.async_calls,
                (unsigned long long)ps.sync_calls, (unsigned long long)ps.grow_count);
    CHECK(cs.hits == 3 && cs.misses == 1, "PLE cache hits=%llu misses=%llu",
          (unsigned long long)cs.hits, (unsigned long long)cs.misses);
    CHECK(cs.bytes_saved == 3 * ple_expected_bytes,
          "PLE cache bytes_saved=%llu expected=%zu", (unsigned long long)cs.bytes_saved,
          3 * ple_expected_bytes);
    CHECK(ps.async_calls == 4 && ps.sync_calls == 0,
          "PLE staging decode async=%llu sync=%llu", (unsigned long long)ps.async_calls,
          (unsigned long long)ps.sync_calls);
    CHECK(ps.grow_count == 1, "PLE staging reallocated %llu times",
          (unsigned long long)ps.grow_count);
  }

  // 4) reset 后新序列 == 全新状态
  GpuModelState s3 = s1;
  s3.reset(p.n_layers);
  CHECK(!s3.ple.initialized && s3.ple.layers.empty(), "reset must clear PLE state");
  init_synth_state(p, g, s3);
  std::vector<float> h3, l3;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, s3, &h3, &l3);
  const double l_reset = max_abs_diff(l1, l3);
  const double h_reset = max_abs_diff(h1, h3);
  double hstate_reset = 0.0;
  if (s1.ple.layers.size() == 1 && s3.ple.layers.size() == 1) {
    hstate_reset = max_abs_diff(s1.ple.layers[0].history, s3.ple.layers[0].history);
  }
  std::printf("[synthetic-ple] reset+new seq vs fresh: logits=%.3e hidden=%.3e history=%.3e\n",
              l_reset, h_reset, hstate_reset);
  CHECK(s3.ple.initialized, "post-reset PLE state not initialized");
  CHECK(l_reset <= 1e-6 && h_reset <= 1e-6 && hstate_reset <= 1e-6,
        "PLE reset mismatch logits=%.3e hidden=%.3e history=%.3e", l_reset, h_reset,
        hstate_reset);

  // 5) 非退化：开/关 PLE 输出必须不同
  const double ple_delta = max_abs_diff(l_off, l1);
  std::printf("[synthetic-ple] PLE off vs on logits max diff=%.3e\n", ple_delta);
  CHECK(ple_delta > 1e-4, "PLE injection has no effect (diff=%.3e)", ple_delta);

  // 6) 对照 CPU 参考（带 additive PLE 钩子，同权重/同表/同常量）
  CpuReferenceModel cpu(p, *adapter, weights, &ple_table);
  Session cs;
  cpu.reset(cs);
  std::vector<float> h_cpu, l_cpu;
  cpu.forward({1, 2, 3}, 0, cs, &h_cpu, &l_cpu);
  const double l_cpu_diff = max_abs_diff(l1, l_cpu);
  const double h_cpu_diff = max_abs_diff(h1, h_cpu);
  double hstate_cpu = 0.0;
  bool ngram_cpu_eq = false;
  if (s1.ple.layers.size() == 1 && cs.ple.layers.size() == 1) {
    ngram_cpu_eq = s1.ple.layers[0].ngram_previous == cs.ple.layers[0].ngram_previous;
    hstate_cpu = max_abs_diff(s1.ple.layers[0].history, cs.ple.layers[0].history);
  }
  std::printf("[synthetic-ple] GPU(PLE) vs CPU(PLE): logits=%.3e hidden=%.3e history=%.3e "
              "ngram_eq=%d\n", l_cpu_diff, h_cpu_diff, hstate_cpu, ngram_cpu_eq ? 1 : 0);
  CHECK(l_cpu_diff <= 5e-3, "GPU(PLE) vs CPU(PLE) logits diverge: %.3e", l_cpu_diff);
  CHECK(h_cpu_diff <= 5e-3, "GPU(PLE) vs CPU(PLE) hidden diverge: %.3e", h_cpu_diff);
  CHECK(hstate_cpu <= 1e-3, "GPU(PLE) vs CPU(PLE) history diverge: %.3e", hstate_cpu);
  CHECK(cs.ple.initialized && cs.ple.layers.size() == 1 && ngram_cpu_eq,
        "CPU(PLE) state/PLe context mismatch");

  // M8-2（T-37）：PLE 模式下强制批处理 vs 旧逐 token 路径对拍（{1,2,3} 强制 batch=1）。
  {
    env.set("PT10_GPU_PLE", "1");
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState sb0;
    init_synth_state(p, g, sb0);
    std::vector<float> hb0, lb0;
    gpu_forward_hc(g, p, weights, {1, 2, 3}, sb0, &hb0, &lb0);
    env.set("PT10_GPU_MOE_BATCH", "1");
    gpu_moe_batch_reset_stats();
    GpuModelState sb1;
    init_synth_state(p, g, sb1);
    std::vector<float> hb1, lb1;
    gpu_forward_hc(g, p, weights, {1, 2, 3}, sb1, &hb1, &lb1);
    const GpuMoeBatchInfo bi = gpu_moe_batch_info();
    const double bl = max_abs_diff(lb0, lb1);
    const double bh = max_abs_diff(hb0, hb1);
    double bhist = 0.0;
    bool bngram_eq = false;
    if (sb0.ple.layers.size() == 1 && sb1.ple.layers.size() == 1) {
      bhist = max_abs_diff(sb0.ple.layers[0].history, sb1.ple.layers[0].history);
      bngram_eq = sb0.ple.layers[0].ngram_previous == sb1.ple.layers[0].ngram_previous;
    }
    std::printf("[synthetic-ple] batch on vs off: logits=%.3e hidden=%.3e history=%.3e "
                "ngram_eq=%d batch_layers=%llu\n",
                bl, bh, bhist, bngram_eq ? 1 : 0, (unsigned long long)bi.batch_layers);
    CHECK(bi.batch_layers == p.n_layers,
          "PLE batch layers=%llu expected=%u", (unsigned long long)bi.batch_layers, p.n_layers);
    CHECK(bl == 0.0 && bh == 0.0 && bhist == 0.0,
          "PLE batch vs old diverge: logits=%.3e hidden=%.3e history=%.3e", bl, bh, bhist);
    CHECK(bngram_eq, "PLE batch ngram context differs");
    env.unset("PT10_GPU_MOE_BATCH");
  }

  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  if (g_fail == fail_before) {
    std::printf("[synthetic-ple] PASS\n");
  } else {
    std::printf("[synthetic-ple] FAILED (%d new failures)\n", g_fail - fail_before);
  }
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return m;
}

// ---------------------------------------------------------------------------
// M6-3（T-24）：非专家层权重跨调用缓存；外部修改摘要失效、几何/表切换、
// 小预算回退与逐出；全部与关闭缓存（PT10_GPU_LAYER_CACHE_MB=0）的结果对拍。
// ---------------------------------------------------------------------------
class EditableSyntheticWeights final : public WeightTable {
 public:
  EditableSyntheticWeights(std::uint64_t seed, const arch::Profile& p,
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

void run_synth_once(const arch::Profile& p, const GpuModelGeom& g, const WeightTable& w,
                    const std::vector<int>& toks1, const std::vector<int>* toks2,
                    std::vector<float>& out_h, std::vector<float>& out_l) {
  GpuModelState st;
  init_synth_state(p, g, st);
  out_h.clear();
  out_l.clear();
  gpu_forward_hc(g, p, w, toks1, st, &out_h, &out_l);
  if (toks2 != nullptr) gpu_forward_hc(g, p, w, *toks2, st, &out_h, &out_l);
}

void test_synthetic_weight_cache() {
  std::printf("[synthetic-wcache] 层权重跨调用缓存：命中/失效/小预算回退/逐出\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) {
    std::printf("[synthetic-wcache] SKIP: 合成 Profile 无 HC\n");
    return;
  }
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  EnvGuard env;
  env.save("PT10_GPU_LAYER_CACHE_MB");

  EditableSyntheticWeights weights(41, p, *adapter);

  // (a) 关闭缓存（预算 0）的参考：{1,2,3} 一次。
  env.set("PT10_GPU_LAYER_CACHE_MB", "0");
  gpu_weight_cache_reset_stats();
  std::vector<float> h_ref, l_ref;
  run_synth_once(p, g, weights, {1, 2, 3}, nullptr, h_ref, l_ref);
  const GpuWeightCacheInfo off = gpu_weight_cache_info();
  std::printf("[synthetic-wcache] disabled: hits=%zu misses=%zu fallbacks=%zu\n", off.hits,
              off.misses, off.fallbacks);
  CHECK(off.hits == 0 && off.fallbacks > 0,
        "wcache disabled run: hits=%zu fallbacks=%zu", off.hits, off.fallbacks);

  // (b) 默认预算：{1,2} 后 {3}；首调层权重全部 miss，次调命中。
  env.unset("PT10_GPU_LAYER_CACHE_MB");
  gpu_weight_cache_reset_stats();
  GpuModelState s_on;
  init_synth_state(p, g, s_on);
  std::vector<float> h_step, l_step;
  gpu_forward_hc(g, p, weights, {1, 2}, s_on, &h_step, &l_step);
  const GpuWeightCacheInfo c1 = gpu_weight_cache_info();
  gpu_forward_hc(g, p, weights, {3}, s_on, &h_step, &l_step);
  const GpuWeightCacheInfo c2 = gpu_weight_cache_info();
  const double d_l = max_abs_diff(l_step, l_ref);
  const double d_h = max_abs_diff(h_step, h_ref);
  std::printf("[synthetic-wcache] default: first(layer_hits=%zu layer_misses=%zu) "
              "second(layer_hits=%zu layer_misses_add=%zu layer_saved=%.1f MB "
              "layer_cache=%.1f MB cache_device=%.1f MB entries=%zu) diff logits=%.3e hidden=%.3e\n",
              c1.layer_hits, c1.layer_misses, c2.layer_hits - c1.layer_hits,
              c2.layer_misses - c1.layer_misses,
              static_cast<double>(c2.layer_bytes_saved - c1.layer_bytes_saved) / 1048576.0,
              static_cast<double>(c2.layer_entry_bytes) / 1048576.0,
              static_cast<double>(c2.slab_bytes) / 1048576.0, c2.entry_count, d_l, d_h);
  CHECK(c1.layer_misses > 0 && c1.layer_hits == 0, "wcache first call: layer_hits=%zu misses=%zu",
        c1.layer_hits, c1.layer_misses);
  CHECK(c2.layer_hits > c1.layer_hits, "wcache second call no layer hits: %zu vs %zu",
        c2.layer_hits, c1.layer_hits);
  CHECK(c2.layer_bytes_saved > c1.layer_bytes_saved, "wcache second call no bytes_saved");
  CHECK(c2.layer_entry_bytes > 0 && c2.layer_entry_bytes <= c2.entry_bytes,
        "wcache layer bytes=%zu entry_bytes=%zu", c2.layer_entry_bytes, c2.entry_bytes);
  CHECK(c2.slab_bytes >= c2.entry_bytes && c2.slab_bytes <= c2.budget_bytes,
        "wcache slab=%zu entry=%zu budget=%zu", c2.slab_bytes, c2.entry_bytes,
        c2.budget_bytes);
  CHECK(c2.budget_bytes == (4096ull << 20), "wcache default budget=%zu", c2.budget_bytes);
  CHECK(d_l <= 1e-5 && d_h <= 1e-5, "wcache cached vs disabled diverge: logits=%.3e hidden=%.3e",
        d_l, d_h);

  // (c) 外部修改层权重首元素：摘要变化→该张量 miss 并重传，输出与关闭缓存一致。
  const std::string mod_name =
      adapter->tensor_name(p, 0, g.layer_full[0] ? arch::TensorRole::AttnQ
                                                 : arch::TensorRole::GdnQkv);
  Matrix* mod_m = weights.mutable_find(mod_name);
  CHECK(mod_m != nullptr && !mod_m->data.empty(), "wcache edit target missing: %s",
        mod_name.c_str());
  if (mod_m != nullptr && !mod_m->data.empty()) mod_m->data[0] += 0.5f;
  env.unset("PT10_GPU_LAYER_CACHE_MB");
  gpu_weight_cache_reset_stats();
  std::vector<float> h_mod, l_mod;
  run_synth_once(p, g, weights, {1, 2, 3}, nullptr, h_mod, l_mod);
  const GpuWeightCacheInfo cm = gpu_weight_cache_info();
  env.set("PT10_GPU_LAYER_CACHE_MB", "0");
  std::vector<float> h_mod_ref, l_mod_ref;
  run_synth_once(p, g, weights, {1, 2, 3}, nullptr, h_mod_ref, l_mod_ref);
  const double mod_l = max_abs_diff(l_mod, l_mod_ref);
  const double mod_h = max_abs_diff(h_mod, h_mod_ref);
  const double mod_edit = max_abs_diff(l_mod_ref, l_ref);
  std::printf("[synthetic-wcache] external-edit: layer_hits=%zu layer_misses=%zu "
              "edit_effect=%.3e cached_vs_disabled logits=%.3e hidden=%.3e\n",
              cm.layer_hits, cm.layer_misses, mod_edit, mod_l, mod_h);
  CHECK(cm.layer_misses > 0 && cm.layer_hits > 0,
        "wcache external edit: layer_hits=%zu misses=%zu", cm.layer_hits, cm.layer_misses);
  CHECK(mod_l <= 1e-5 && mod_h <= 1e-5,
        "wcache external edit cached vs disabled: logits=%.3e hidden=%.3e", mod_l, mod_h);
  CHECK(mod_edit > 1e-5, "wcache external edit had no effect: %.3e", mod_edit);

  // (d) 几何/表切换：不同 hc_count + 不同 seed 的表 → 全部 miss 且与关闭缓存一致。
  arch::Profile p2 = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p2.hc_count = 2;
  p2.hc_lowrank = p2.hidden / 8;
  if (p2.has_hc()) {
    const GpuModelGeom g2 = gpu_model_geom(p2);
    SyntheticWeights w2(43, p2, *adapter);
    env.unset("PT10_GPU_LAYER_CACHE_MB");
    gpu_weight_cache_reset_stats();
    std::vector<float> h2, l2;
    run_synth_once(p2, g2, w2, {1, 2, 3}, nullptr, h2, l2);
    const GpuWeightCacheInfo cg = gpu_weight_cache_info();
    env.set("PT10_GPU_LAYER_CACHE_MB", "0");
    std::vector<float> h2r, l2r;
    run_synth_once(p2, g2, w2, {1, 2, 3}, nullptr, h2r, l2r);
    const double gl = max_abs_diff(l2, l2r);
    const double gh = max_abs_diff(h2, h2r);
    std::printf("[synthetic-wcache] geom/table-switch: layer_hits=%zu layer_misses=%zu "
                "diff logits=%.3e hidden=%.3e\n",
                cg.layer_hits, cg.layer_misses, gl, gh);
    CHECK(cg.layer_hits == 0 && cg.layer_misses > 0,
          "wcache geom switch: layer_hits=%zu misses=%zu", cg.layer_hits, cg.layer_misses);
    CHECK(gl <= 1e-5 && gh <= 1e-5, "wcache geom switch diverge: logits=%.3e hidden=%.3e", gl,
          gh);
  }

  // (e) 小预算回退：0.02 MiB → 部分缓存 + 大量回退，数值与关闭缓存一致（含多步）。
  SyntheticWeights w3(47, p, *adapter);
  const std::vector<int> toks1 = {1, 2};
  const std::vector<int> toks2 = {3};
  env.set("PT10_GPU_LAYER_CACHE_MB", "0.02");
  gpu_weight_cache_reset_stats();
  std::vector<float> h3, l3;
  run_synth_once(p, g, w3, toks1, &toks2, h3, l3);
  const GpuWeightCacheInfo cs = gpu_weight_cache_info();
  env.set("PT10_GPU_LAYER_CACHE_MB", "0");
  std::vector<float> h3r, l3r;
  run_synth_once(p, g, w3, toks1, &toks2, h3r, l3r);
  const double sl = max_abs_diff(l3, l3r);
  const double sh = max_abs_diff(h3, h3r);
  std::printf("[synthetic-wcache] small-budget(0.02MiB): fallbacks=%zu fallback_bytes=%zu "
              "slab=%zu budget=%zu layer_cache=%zu diff logits=%.3e hidden=%.3e\n",
              cs.fallbacks, cs.fallback_bytes, cs.slab_bytes, cs.budget_bytes,
              cs.layer_entry_bytes, sl, sh);
  CHECK(cs.budget_bytes == static_cast<std::size_t>(0.02 * 1048576.0),
        "wcache small budget=%zu", cs.budget_bytes);
  CHECK(cs.fallbacks > 0 && cs.fallback_bytes > 0,
        "wcache small budget did not fallback: fallbacks=%zu", cs.fallbacks);
  CHECK(cs.slab_bytes <= cs.budget_bytes, "wcache small budget exceeded: slab=%zu budget=%zu",
        cs.slab_bytes, cs.budget_bytes);
  CHECK(sl <= 1e-5 && sh <= 1e-5,
        "wcache small budget diverge: logits=%.3e hidden=%.3e", sl, sh);

  // (f) 小预算驱逐：0.1 MiB 下先缓存表 A，再跑同几何新表 B → 驱逐 A 的旧条目。
  env.set("PT10_GPU_LAYER_CACHE_MB", "0.1");
  SyntheticWeights wa(53, p, *adapter);
  std::vector<float> ha, la;
  run_synth_once(p, g, wa, {1, 2, 3}, nullptr, ha, la);
  const GpuWeightCacheInfo ca = gpu_weight_cache_info();
  gpu_weight_cache_reset_stats();
  SyntheticWeights wb(59, p, *adapter);
  std::vector<float> hb, lb;
  run_synth_once(p, g, wb, {1, 2, 3}, nullptr, hb, lb);
  const GpuWeightCacheInfo cb = gpu_weight_cache_info();
  env.set("PT10_GPU_LAYER_CACHE_MB", "0");
  std::vector<float> hbr, lbr;
  run_synth_once(p, g, wb, {1, 2, 3}, nullptr, hbr, lbr);
  const double bl = max_abs_diff(lb, lbr);
  const double bh = max_abs_diff(hb, hbr);
  std::printf("[synthetic-wcache] eviction(0.1MiB): A cache=%zu B evicted_entries=%zu "
              "evicted_bytes=%zu fallbacks=%zu layer_hits=%zu diff logits=%.3e hidden=%.3e\n",
              ca.layer_entry_bytes, cb.evictions, cb.evicted_bytes, cb.fallbacks, cb.layer_hits,
              bl, bh);
  CHECK(ca.layer_entry_bytes > 0, "wcache eviction setup cached nothing");
  CHECK(cb.evictions > 0 && cb.evicted_bytes > 0,
        "wcache small budget replacement did not evict: evictions=%zu", cb.evictions);
  CHECK(cb.layer_hits == 0, "wcache new table should not hit: layer_hits=%zu", cb.layer_hits);
  CHECK(cb.slab_bytes <= cb.budget_bytes, "wcache eviction slab=%zu budget=%zu", cb.slab_bytes,
        cb.budget_bytes);
  CHECK(bl <= 1e-5 && bh <= 1e-5, "wcache eviction diverge: logits=%.3e hidden=%.3e", bl, bh);
}

// ---------------------------------------------------------------------------
// M7-2（T-29）：routed expert 切片跨调用 VRAM 缓存。每阶段都用「同一张表 + 禁用
// （PT10_GPU_EXPERT_CACHE_MB=0）」的结果作数值参考（关闭缓存时全部回退 lpool_）：
//   (a) 禁用参考：hits=0、misses==fallbacks、bytes_saved=0、budget=0；
//   (b) 默认 6 GiB：同表同序列连续两次 forward → 首调全 miss（与禁用同次数）、第二次全命中，
//       数值与禁用逐项一致；缓存占用/slab/预算口径核对；
//   (b2) 新表同状态多步 {1,2}→{3}：step1 全 miss、step2 跨 token 命中（hits_add>0）；
//   (c) 外部改写 gate_exps（layer 0 全部专家首元素）→ 仅被改角色切片 miss、其余命中，
//       输出与禁用（同改写表）一致且相对改写前有可测影响；
//   (d) 几何/表切换（moe.intermediate 16→32 + 新 seed）：全部 miss、数值与禁用一致；
//   (e) 小预算 0.04 MiB：回退路径触发、slab 不超预算、多步数值与禁用一致；
//   (f) 小预算 0.08 MiB：换新表 → 旧条目被 LRU 驱逐、hits=0、数值与禁用一致。
// ---------------------------------------------------------------------------
void test_synthetic_expert_cache() {
  std::printf("[synthetic-ecache] routed expert 跨调用缓存：命中/失效/小预算回退/逐出\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) {
    std::printf("[synthetic-ecache] SKIP: 合成 Profile 无 HC\n");
    return;
  }
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  EnvGuard env;
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  const std::vector<int> toks1 = {1, 2};
  const std::vector<int> toks2 = {3};
  const std::vector<int> toks_all = {1, 2, 3};

  // (a) 同表禁用参考（预算 0 → 全部回退 lpool_，缓存条目/命中不参与）。
  EditableSyntheticWeights w1(101, p, *adapter);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  gpu_expert_cache_reset_stats();
  std::vector<float> h_ref, l_ref;
  run_synth_once(p, g, w1, toks_all, nullptr, h_ref, l_ref);
  const GpuExpertCacheInfo off = gpu_expert_cache_info();
  std::printf("[synthetic-ecache] disabled: hits=%zu misses=%zu fallbacks=%zu fallback_bytes=%zu "
              "bytes_saved=%zu budget=%zu\n",
              off.hits, off.misses, off.fallbacks, off.fallback_bytes, off.bytes_saved,
              off.budget_bytes);
  CHECK(off.hits == 0 && off.fallbacks > 0 && off.fallbacks == off.misses,
        "ecache disabled: hits=%zu misses=%zu fallbacks=%zu", off.hits, off.misses, off.fallbacks);
  CHECK(off.bytes_saved == 0 && off.budget_bytes == 0,
        "ecache disabled: bytes_saved=%zu budget=%zu", off.bytes_saved, off.budget_bytes);

  // (b) 默认预算（6 GiB）：同表同序列连续两次 forward（都从初始状态开始 → 路由一致）。
  env.unset("PT10_GPU_EXPERT_CACHE_MB");
  gpu_expert_cache_reset_stats();
  std::vector<float> h_b1, l_b1, h_b2, l_b2;
  run_synth_once(p, g, w1, toks_all, nullptr, h_b1, l_b1);
  const GpuExpertCacheInfo c1 = gpu_expert_cache_info();
  run_synth_once(p, g, w1, toks_all, nullptr, h_b2, l_b2);
  const GpuExpertCacheInfo c2 = gpu_expert_cache_info();
  const double b1_l = max_abs_diff(l_b1, l_ref), b1_h = max_abs_diff(h_b1, h_ref);
  const double b2_l = max_abs_diff(l_b2, l_ref), b2_h = max_abs_diff(h_b2, h_ref);
  std::printf("[synthetic-ecache] default: first(hits=%zu misses=%zu fallbacks=%zu) "
              "second(hits_add=%zu misses_add=%zu saved_add=%zu B) cache=%.1f MB device=%.1f MB "
              "budget=%.1f MB entries=%zu diff1 logits=%.3e hidden=%.3e diff2 logits=%.3e "
              "hidden=%.3e\n",
              c1.hits, c1.misses, c1.fallbacks, c2.hits - c1.hits, c2.misses - c1.misses,
              c2.bytes_saved - c1.bytes_saved,
              static_cast<double>(c2.entry_bytes) / 1048576.0,
              static_cast<double>(c2.slab_bytes) / 1048576.0,
              static_cast<double>(c2.budget_bytes) / 1048576.0, c2.entry_count, b1_l, b1_h, b2_l,
              b2_h);
  CHECK(c1.hits == 0 && c1.fallbacks == 0 && c1.misses == off.misses,
        "ecache first call: hits=%zu misses=%zu (disabled misses=%zu) fallbacks=%zu", c1.hits,
        c1.misses, off.misses, c1.fallbacks);
  CHECK(c2.hits - c1.hits == c1.misses && c2.misses == c1.misses,
        "ecache second call should hit every first-call slice: hits_add=%zu misses_first=%zu "
        "misses_total=%zu",
        c2.hits - c1.hits, c1.misses, c2.misses);
  CHECK(c2.bytes_saved - c1.bytes_saved == c1.misses * 2048 && c2.entry_bytes > 0,
        "ecache second call saved_add=%zu (expect %zu) entry=%zu", c2.bytes_saved - c1.bytes_saved,
        c1.misses * 2048, c2.entry_bytes);
  CHECK(c2.slab_bytes >= c2.entry_bytes && c2.slab_bytes <= c2.budget_bytes,
        "ecache slab=%zu entry=%zu budget=%zu", c2.slab_bytes, c2.entry_bytes, c2.budget_bytes);
  CHECK(c2.budget_bytes == (6144ull << 20), "ecache default budget=%zu", c2.budget_bytes);
  CHECK(b1_l <= 1e-5 && b1_h <= 1e-5 && b2_l <= 1e-5 && b2_h <= 1e-5,
        "ecache cached vs disabled diverge: b1 %.3e/%.3e b2 %.3e/%.3e", b1_l, b1_h, b2_l, b2_h);

  // (b2) 新表同状态多步 {1,2}→{3}：step1 全 miss，step2（token 3）跨 token 命中。
  EditableSyntheticWeights w2(107, p, *adapter);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  std::vector<float> h_mr, l_mr;
  run_synth_once(p, g, w2, toks1, &toks2, h_mr, l_mr);
  env.unset("PT10_GPU_EXPERT_CACHE_MB");
  gpu_expert_cache_reset_stats();
  GpuModelState s_multi;
  init_synth_state(p, g, s_multi);
  std::vector<float> h_m, l_m;
  gpu_forward_hc(g, p, w2, toks1, s_multi, &h_m, &l_m);
  const GpuExpertCacheInfo m1 = gpu_expert_cache_info();
  gpu_forward_hc(g, p, w2, toks2, s_multi, &h_m, &l_m);
  const GpuExpertCacheInfo m2 = gpu_expert_cache_info();
  const double m_l = max_abs_diff(l_m, l_mr), m_h = max_abs_diff(h_m, h_mr);
  std::printf("[synthetic-ecache] multistep: step1(hits=%zu misses=%zu) "
              "step2(hits_add=%zu misses_add=%zu saved_add=%zu B) diff logits=%.3e hidden=%.3e\n",
              m1.hits, m1.misses, m2.hits - m1.hits, m2.misses - m1.misses,
              m2.bytes_saved - m1.bytes_saved, m_l, m_h);
  CHECK(m1.hits == 0 && m1.misses > 0 && m1.fallbacks == 0,
        "ecache multistep step1: hits=%zu misses=%zu fallbacks=%zu", m1.hits, m1.misses,
        m1.fallbacks);
  CHECK(m2.hits > m1.hits && m2.bytes_saved > m1.bytes_saved,
        "ecache multistep step2 no hit: hits=%zu->%zu saved=%zu->%zu", m1.hits, m2.hits,
        m1.bytes_saved, m2.bytes_saved);
  CHECK(m_l <= 1e-5 && m_h <= 1e-5, "ecache multistep diverge: logits=%.3e hidden=%.3e", m_l,
        m_h);

  // (c) 外部改写：w2 的 gate_exps（layer 0，全部专家首元素）+0.5 → 该角色摘要变化。
  const std::string gate_exps_name = adapter->tensor_name(p, 0, arch::TensorRole::MoeExpGateUp);
  Matrix* gx = w2.mutable_find(gate_exps_name);
  CHECK(gx != nullptr && !gx->data.empty() && gx->rows % 10 == 0,
        "ecache edit target missing: %s", gate_exps_name.c_str());
  std::size_t edited = 0;
  if (gx != nullptr && !gx->data.empty() && gx->rows % 10 == 0) {
    const std::size_t per_expert = static_cast<std::size_t>(gx->rows / 10) * gx->cols;
    for (std::size_t e = 0; e < 10 && (e + 1) * per_expert <= gx->data.size(); ++e) {
      gx->data[e * per_expert] += 0.5f;
      ++edited;
    }
  }
  gpu_expert_cache_reset_stats();
  std::vector<float> h_ed, l_ed;
  run_synth_once(p, g, w2, toks_all, nullptr, h_ed, l_ed);
  const GpuExpertCacheInfo ce = gpu_expert_cache_info();
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  std::vector<float> h_edr, l_edr;
  run_synth_once(p, g, w2, toks_all, nullptr, h_edr, l_edr);
  env.unset("PT10_GPU_EXPERT_CACHE_MB");
  const double ed_l = max_abs_diff(l_ed, l_edr), ed_h = max_abs_diff(h_ed, h_edr);
  const double ed_effect = max_abs_diff(l_edr, l_mr);
  std::printf("[synthetic-ecache] external-edit: edited=%zu hits=%zu misses=%zu "
              "edit_effect=%.3e cached_vs_disabled logits=%.3e hidden=%.3e\n",
              edited, ce.hits, ce.misses, ed_effect, ed_l, ed_h);
  CHECK(edited == 10, "ecache edit touched %zu experts", edited);
  CHECK(ce.misses > 0 && ce.hits > 0,
        "ecache external edit: hits=%zu misses=%zu (expect only edited gate slices to miss)",
        ce.hits, ce.misses);
  CHECK(ed_l <= 1e-5 && ed_h <= 1e-5,
        "ecache external edit cached vs disabled: logits=%.3e hidden=%.3e", ed_l, ed_h);
  CHECK(ed_effect > 1e-5, "ecache external edit had no effect: %.3e", ed_effect);

  // (d) 几何/表切换：moe.intermediate 16→32（切片几何/键全变）+ 新 seed。
  arch::Profile p2 = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p2.hc_count = 4;
  p2.hc_lowrank = p2.hidden / 8;
  p2.moe.intermediate = 32;
  if (p2.has_hc()) {
    const GpuModelGeom g2 = gpu_model_geom(p2);
    SyntheticWeights w3(109, p2, *adapter);
    env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
    std::vector<float> h3r, l3r;
    run_synth_once(p2, g2, w3, toks_all, nullptr, h3r, l3r);
    env.unset("PT10_GPU_EXPERT_CACHE_MB");
    gpu_expert_cache_reset_stats();
    std::vector<float> h3, l3;
    run_synth_once(p2, g2, w3, toks_all, nullptr, h3, l3);
    const GpuExpertCacheInfo cg = gpu_expert_cache_info();
    const double gl = max_abs_diff(l3, l3r), gh = max_abs_diff(h3, h3r);
    std::printf("[synthetic-ecache] geom/table-switch: hits=%zu misses=%zu diff logits=%.3e "
                "hidden=%.3e\n",
                cg.hits, cg.misses, gl, gh);
    CHECK(cg.hits == 0 && cg.misses > 0 && cg.fallbacks == 0,
          "ecache geom switch: hits=%zu misses=%zu fallbacks=%zu", cg.hits, cg.misses,
          cg.fallbacks);
    CHECK(gl <= 1e-5 && gh <= 1e-5, "ecache geom switch diverge: logits=%.3e hidden=%.3e", gl, gh);
  }

  // (e) 小预算回退：0.04 MiB → 部分缓存 + 回退，多步数值与禁用一致。
  SyntheticWeights w5(113, p, *adapter);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  std::vector<float> h5r, l5r;
  run_synth_once(p, g, w5, toks1, &toks2, h5r, l5r);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0.04");
  gpu_expert_cache_reset_stats();
  std::vector<float> h5, l5;
  run_synth_once(p, g, w5, toks1, &toks2, h5, l5);
  const GpuExpertCacheInfo cs = gpu_expert_cache_info();
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  const double sl = max_abs_diff(l5, l5r), sh = max_abs_diff(h5, h5r);
  std::printf("[synthetic-ecache] small-budget(0.04MiB): hits=%zu misses=%zu fallbacks=%zu "
              "fallback_bytes=%zu slab=%zu budget=%zu cache=%zu diff logits=%.3e hidden=%.3e\n",
              cs.hits, cs.misses, cs.fallbacks, cs.fallback_bytes, cs.slab_bytes, cs.budget_bytes,
              cs.entry_bytes, sl, sh);
  CHECK(cs.budget_bytes == static_cast<std::size_t>(0.04 * 1048576.0),
        "ecache small budget=%zu", cs.budget_bytes);
  CHECK(cs.fallbacks > 0 && cs.fallback_bytes > 0,
        "ecache small budget did not fallback: fallbacks=%zu", cs.fallbacks);
  CHECK(cs.slab_bytes <= cs.budget_bytes, "ecache small budget exceeded: slab=%zu budget=%zu",
        cs.slab_bytes, cs.budget_bytes);
  CHECK(sl <= 1e-5 && sh <= 1e-5, "ecache small budget diverge: logits=%.3e hidden=%.3e", sl, sh);

  // (f) 小预算驱逐：0.08 MiB 下先缓存表 A，再跑同几何新表 B → 驱逐 A 的旧条目。
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0.08");
  SyntheticWeights wa(127, p, *adapter);
  gpu_expert_cache_reset_stats();
  std::vector<float> ha, la;
  run_synth_once(p, g, wa, toks_all, nullptr, ha, la);
  const GpuExpertCacheInfo ca = gpu_expert_cache_info();
  gpu_expert_cache_reset_stats();
  SyntheticWeights wb(131, p, *adapter);
  std::vector<float> hb, lb;
  run_synth_once(p, g, wb, toks_all, nullptr, hb, lb);
  const GpuExpertCacheInfo cb = gpu_expert_cache_info();
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  std::vector<float> hbr, lbr;
  run_synth_once(p, g, wb, toks_all, nullptr, hbr, lbr);
  const double bl = max_abs_diff(lb, lbr), bh = max_abs_diff(hb, hbr);
  std::printf("[synthetic-ecache] eviction(0.08MiB): A cache=%zu A hits=%zu A fallbacks=%zu B "
              "evicted_entries=%zu evicted_bytes=%zu B fallbacks=%zu B hits=%zu "
              "diff logits=%.3e hidden=%.3e\n",
              ca.entry_bytes, ca.hits, ca.fallbacks, cb.evictions, cb.evicted_bytes, cb.fallbacks,
              cb.hits, bl, bh);
  CHECK(ca.entry_bytes > 0 && ca.fallbacks > 0,
        "ecache eviction setup: cache=%zu fallbacks=%zu", ca.entry_bytes, ca.fallbacks);
  CHECK(cb.evictions > 0 && cb.evicted_bytes > 0,
        "ecache small budget replacement did not evict: evictions=%zu", cb.evictions);
  CHECK(cb.hits == 0, "ecache new table should not hit: hits=%zu", cb.hits);
  CHECK(cb.slab_bytes <= cb.budget_bytes, "ecache eviction slab=%zu budget=%zu", cb.slab_bytes,
        cb.budget_bytes);
  CHECK(bl <= 1e-5 && bh <= 1e-5, "ecache eviction diverge: logits=%.3e hidden=%.3e", bl, bh);
}

// ---------------------------------------------------------------------------
// M8-2（T-37）：MoE/FFN 预填批处理（PT10_GPU_MOE_BATCH）合成对拍。
//   * 强制 batch=1 vs 强制 0（旧逐 token）：{1,2,3}、长序列（>=阈值 8，含 QSA 稀疏 20 token）、
//     单 token 强制批处理、多步跨调用、单专家全 token 聚集、expert cache 禁用回退、dense FFN；
//   * auto（未设）：ntok<8 走旧路径、ntok>=8 走批处理；
//   * 统计：batch 层 route_syncs 降为每层 1 次（old_route_syncs 与 batch_layers 可查）。
// ---------------------------------------------------------------------------
double synth_state_diff(const arch::Profile& p, const GpuModelGeom& g, const GpuModelState& a,
                        const GpuModelState& b) {
  double m = 0.0;
  auto upd = [&](const std::vector<float>& x, const std::vector<float>& y) {
    if (x.size() != y.size()) {
      m = 1e30;
      return;
    }
    m = std::max(m, max_abs_diff(x, y));
  };
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_full[l]) {
      upd(a.full[l].keys, b.full[l].keys);
      upd(a.full[l].values, b.full[l].values);
      upd(a.full[l].indexer_keys, b.full[l].indexer_keys);
    } else {
      upd(a.gdn[l].conv_hist, b.gdn[l].conv_hist);
      upd(a.gdn[l].ssm, b.gdn[l].ssm);
    }
  }
  return m;
}

/// 把每层 router 权重整矩阵置零：所有 expert logit = 0 → softmax 均匀、稳定排序按 expert 升序
/// 打破平局 → top-1 路由时每个 token 都选 expert 0（与其输入符号无关的确定性单专家聚集）。
class ZeroRouterWeights final : public WeightTable {
 public:
  ZeroRouterWeights(std::uint64_t seed, const arch::Profile& p, const arch::ArchAdapter& ad)
      : base_(seed, p, ad) {
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      zero_names_.insert(ad.tensor_name(p, l, arch::TensorRole::MoeGate));
    }
  }
  const Matrix* find(std::string_view tensor_name) const override {
    if (zero_names_.find(std::string(tensor_name)) == zero_names_.end()) {
      return base_.find(tensor_name);
    }
    auto it = mod_.find(std::string(tensor_name));
    if (it != mod_.end()) return &it->second;
    const Matrix* b = base_.find(tensor_name);
    if (b == nullptr) return nullptr;
    Matrix m = *b;
    for (float& v : m.data) v = 0.0f;
    auto res = mod_.emplace(std::string(tensor_name), std::move(m));
    return &res.first->second;
  }

 private:
  SyntheticWeights base_;
  std::set<std::string, std::less<>> zero_names_;
  mutable std::map<std::string, Matrix, std::less<>> mod_;
};

void test_synthetic_moe_batch() {
  std::printf("[synthetic-moe-batch] MoE/FFN 预填批处理：强制 on/off 对拍 + 阈值 + 多步/边界\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(31, p, *adapter);
  std::uint32_t moe_layers = 0;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_moe[l]) ++moe_layers;
  }
  CHECK(moe_layers == p.n_layers, "synthetic batch setup: moe_layers=%u n_layers=%u", moe_layers,
        p.n_layers);

  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  env.save("PT10_GPU_LAYER_CACHE_MB");

  const std::vector<int> toks3 = {1, 2, 3};
  const std::vector<int> toks12 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const std::vector<int> toks20 = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                   11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  // M8-5（T-44）：batch 改为 slot-major 暂存 + 按 slot 顺序累积，与旧逐 token 路径同顺序同
  // 表达式（-ffp-contract=off）→ 逐位一致。验收门收紧为 0.0（max_abs_diff == 0.0）。
  const double kOutTol = 0.0;    // 批处理 vs 旧逐 token：logits/hidden 必须逐位一致
  const double kStateTol = 0.0;  // GDN/KV 状态必须逐位一致

  auto run_one = [&](const arch::Profile& pp, const GpuModelGeom& gg, const WeightTable& ww,
                     const std::vector<int>& ts, std::vector<float>& h, std::vector<float>& l) {
    GpuModelState st;
    init_synth_state(pp, gg, st);
    h.clear();
    l.clear();
    gpu_forward_hc(gg, pp, ww, ts, st, &h, &l);
    return st;
  };

  // ---- (a) 强制 0（旧路径）vs 强制 1（批处理）：{1,2,3}（ntok=3 < 阈值，强制走批处理）
  env.set("PT10_GPU_MOE_BATCH", "0");
  gpu_moe_batch_reset_stats();
  std::vector<float> h0, l0, h1, l1;
  const GpuModelState s0 = run_one(p, g, weights, toks3, h0, l0);
  const GpuMoeBatchInfo i0 = gpu_moe_batch_info();
  std::printf("[synthetic-moe-batch] force 0 {{1,2,3}}: batch_layers=%llu old_route_syncs=%llu "
              "route_syncs=%llu expert_slices=%llu\n",
              (unsigned long long)i0.batch_layers, (unsigned long long)i0.old_route_syncs,
              (unsigned long long)i0.route_syncs, (unsigned long long)i0.expert_slices);
  CHECK(i0.batch_layers == 0 && i0.dense_batch_layers == 0 && i0.batch_route_syncs == 0,
        "batch=0 should not use batch path: layers=%llu", (unsigned long long)i0.batch_layers);
  CHECK(i0.old_route_syncs == static_cast<std::uint64_t>(moe_layers) * toks3.size() &&
            i0.route_syncs == i0.old_route_syncs,
        "batch=0 route_syncs: old=%llu total=%llu expected=%zu",
        (unsigned long long)i0.old_route_syncs, (unsigned long long)i0.route_syncs,
        static_cast<std::size_t>(moe_layers) * toks3.size());

  env.set("PT10_GPU_MOE_BATCH", "1");
  gpu_moe_batch_reset_stats();
  const GpuModelState s1 = run_one(p, g, weights, toks3, h1, l1);
  const GpuMoeBatchInfo i1 = gpu_moe_batch_info();
  {
    const double dl = max_abs_diff(l0, l1), dh = max_abs_diff(h0, h1);
    const double ds = synth_state_diff(p, g, s0, s1);
    std::printf("[synthetic-moe-batch] force 1 {{1,2,3}}: batch_layers=%llu batch_tokens=%llu "
                "batch_experts=%llu route_syncs=%llu old_route_syncs=%llu expert_slices=%llu "
                "diff logits=%.3e hidden=%.3e state=%.3e\n",
                (unsigned long long)i1.batch_layers, (unsigned long long)i1.batch_tokens,
                (unsigned long long)i1.batch_experts, (unsigned long long)i1.route_syncs,
                (unsigned long long)i1.old_route_syncs, (unsigned long long)i1.expert_slices,
                dl, dh, ds);
    CHECK(i1.batch_layers == moe_layers && i1.batch_route_syncs == moe_layers,
          "batch=1 layers=%llu expected=%u", (unsigned long long)i1.batch_layers, moe_layers);
    CHECK(i1.batch_tokens == static_cast<std::uint64_t>(moe_layers) * toks3.size(),
          "batch=1 tokens=%llu", (unsigned long long)i1.batch_tokens);
    CHECK(i1.old_route_syncs == 0 && i1.route_syncs == moe_layers,
          "batch=1 route_syncs old=%llu total=%llu expected=%u",
          (unsigned long long)i1.old_route_syncs, (unsigned long long)i1.route_syncs, moe_layers);
    CHECK(i1.batch_experts > 0 &&
              i1.batch_experts <= i1.batch_tokens * p.moe.experts_per_token,
          "batch=1 experts=%llu tokens=%llu top_k=%u", (unsigned long long)i1.batch_experts,
          (unsigned long long)i1.batch_tokens, p.moe.experts_per_token);
    CHECK(dl <= kOutTol && dh <= kOutTol,
          "batch vs old {{1,2,3}} diverge: logits=%.3e hidden=%.3e tol=%.1e", dl, dh, kOutTol);
    CHECK(ds <= kStateTol, "batch vs old {{1,2,3}} state diverge: %.3e", ds);
    CHECK(s1.position == 3 && l1.size() == l0.size() && h1.size() == h0.size(),
          "batch=1 position/size mismatch");
  }

  // ---- (b) auto（未设 env）：ntok=3 (<8) 旧路径；ntok=12 (>=8) 批处理
  env.unset("PT10_GPU_MOE_BATCH");
  gpu_moe_batch_reset_stats();
  {
    std::vector<float> ha, la;
    const GpuModelState sa = run_one(p, g, weights, toks3, ha, la);
    (void)sa;
    const GpuMoeBatchInfo ia = gpu_moe_batch_info();
    std::printf("[synthetic-moe-batch] auto {1,2,3}: batch_layers=%llu old_route_syncs=%llu "
                "diff-logits-vs-force0=%.3e\n",
                (unsigned long long)ia.batch_layers, (unsigned long long)ia.old_route_syncs,
                max_abs_diff(la, l0));
    CHECK(ia.batch_layers == 0 && ia.dense_batch_layers == 0,
          "auto ntok=3 should take old path: batch_layers=%llu",
          (unsigned long long)ia.batch_layers);
    CHECK(ia.old_route_syncs == static_cast<std::uint64_t>(moe_layers) * 3,
          "auto ntok=3 old_route_syncs=%llu", (unsigned long long)ia.old_route_syncs);
    CHECK(max_abs_diff(la, l0) == 0.0 && max_abs_diff(ha, h0) == 0.0,
          "auto ntok<8 must be bitwise old path: logits=%.3e hidden=%.3e",
          max_abs_diff(la, l0), max_abs_diff(ha, h0));
  }

  env.set("PT10_GPU_MOE_BATCH", "0");
  std::vector<float> h12_0, l12_0;
  const GpuModelState s12_0 = run_one(p, g, weights, toks12, h12_0, l12_0);
  env.unset("PT10_GPU_MOE_BATCH");
  gpu_moe_batch_reset_stats();
  std::vector<float> h12_a, l12_a;
  const GpuModelState s12_a = run_one(p, g, weights, toks12, h12_a, l12_a);
  {
    const GpuMoeBatchInfo ia = gpu_moe_batch_info();
    const double dl = max_abs_diff(l12_0, l12_a), dh = max_abs_diff(h12_0, h12_a);
    std::printf("[synthetic-moe-batch] auto {{1..12}}: batch_layers=%llu batch_tokens=%llu "
                "batch_experts=%llu route_syncs=%llu (old=0) diff logits=%.3e hidden=%.3e\n",
                (unsigned long long)ia.batch_layers, (unsigned long long)ia.batch_tokens,
                (unsigned long long)ia.batch_experts, (unsigned long long)ia.route_syncs, dl, dh);
    CHECK(ia.batch_layers == moe_layers && ia.batch_tokens == moe_layers * 12ull,
          "auto ntok=12 should batch: layers=%llu tokens=%llu",
          (unsigned long long)ia.batch_layers, (unsigned long long)ia.batch_tokens);
    CHECK(ia.old_route_syncs == 0 && ia.route_syncs == moe_layers,
          "auto ntok=12 route_syncs old=%llu total=%llu",
          (unsigned long long)ia.old_route_syncs, (unsigned long long)ia.route_syncs);
    CHECK(dl <= kOutTol && dh <= kOutTol,
          "auto batch vs old {{1..12}} diverge: logits=%.3e hidden=%.3e", dl, dh);
    (void)s12_0;
    (void)s12_a;
  }

  // ---- (b2) auto 阈值边界：ntok=7 旧路径、ntok=8 批处理，且 8 token 批处理 vs 强制 0 对拍
  {
    const std::vector<int> toks7 = {1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> toks8 = {1, 2, 3, 4, 5, 6, 7, 8};
    env.unset("PT10_GPU_MOE_BATCH");
    gpu_moe_batch_reset_stats();
    std::vector<float> h7, l7;
    const GpuModelState s7 = run_one(p, g, weights, toks7, h7, l7);
    (void)s7;
    const GpuMoeBatchInfo i7 = gpu_moe_batch_info();
    gpu_moe_batch_reset_stats();
    std::vector<float> h8, l8;
    const GpuModelState s8 = run_one(p, g, weights, toks8, h8, l8);
    (void)s8;
    const GpuMoeBatchInfo i8 = gpu_moe_batch_info();
    env.set("PT10_GPU_MOE_BATCH", "0");
    std::vector<float> h8_0, l8_0;
    const GpuModelState s8_0 = run_one(p, g, weights, toks8, h8_0, l8_0);
    const double dl = max_abs_diff(l8_0, l8), dh = max_abs_diff(h8_0, h8);
    const double ds = synth_state_diff(p, g, s8_0, s8);
    std::printf("[synthetic-moe-batch] auto boundary ntok=7: batch_layers=%llu old_route_syncs=%llu"
                " | ntok=8: batch_layers=%llu batch_tokens=%llu | 8-token auto vs force0 diff "
                "logits=%.3e hidden=%.3e state=%.3e\n",
                (unsigned long long)i7.batch_layers, (unsigned long long)i7.old_route_syncs,
                (unsigned long long)i8.batch_layers, (unsigned long long)i8.batch_tokens, dl, dh,
                ds);
    CHECK(i7.batch_layers == 0 && i7.old_route_syncs == static_cast<std::uint64_t>(moe_layers) * 7,
          "auto ntok=7 should be old path: batch_layers=%llu old_syncs=%llu",
          (unsigned long long)i7.batch_layers, (unsigned long long)i7.old_route_syncs);
    CHECK(i8.batch_layers == moe_layers && i8.batch_tokens == moe_layers * 8ull &&
              i8.old_route_syncs == 0,
          "auto ntok=8 should batch: layers=%llu tokens=%llu old_syncs=%llu",
          (unsigned long long)i8.batch_layers, (unsigned long long)i8.batch_tokens,
          (unsigned long long)i8.old_route_syncs);
    CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
          "auto 8-token batch vs force0 diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  }

  // ---- (c) 长序列含 QSA 稀疏（n_pos 20 > qsa_topk 16）：强制 1 vs 强制 0
  env.set("PT10_GPU_MOE_BATCH", "0");
  std::vector<float> h20_0, l20_0;
  const GpuModelState s20_0 = run_one(p, g, weights, toks20, h20_0, l20_0);
  gpu_moe_batch_reset_stats();
  env.set("PT10_GPU_MOE_BATCH", "1");
  std::vector<float> h20_1, l20_1;
  const GpuModelState s20_1 = run_one(p, g, weights, toks20, h20_1, l20_1);
  {
    const GpuMoeBatchInfo ib = gpu_moe_batch_info();
    const double dl = max_abs_diff(l20_0, l20_1), dh = max_abs_diff(h20_0, h20_1);
    const double ds = synth_state_diff(p, g, s20_0, s20_1);
    std::printf("[synthetic-moe-batch] force 1 vs 0 {{1..20}} QSA: batch_layers=%llu "
                "batch_tokens=%llu batch_experts=%llu diff logits=%.3e hidden=%.3e state=%.3e\n",
                (unsigned long long)ib.batch_layers, (unsigned long long)ib.batch_tokens,
                (unsigned long long)ib.batch_experts, dl, dh, ds);
    CHECK(ib.batch_layers == moe_layers && ib.batch_tokens == moe_layers * 20ull,
          "batch 20 tokens counters layers=%llu tokens=%llu",
          (unsigned long long)ib.batch_layers, (unsigned long long)ib.batch_tokens);
    CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
          "batch 20 tokens diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
    CHECK(s20_1.position == 20 && l20_1.size() == p.vocab, "batch 20 position/size");
  }

  // ---- (d) 单 token 强制批处理（ntok=1，边界）：vs 旧路径
  env.set("PT10_GPU_MOE_BATCH", "0");
  std::vector<float> hd0, ld0;
  const GpuModelState sd0 = run_one(p, g, weights, {4}, hd0, ld0);
  gpu_moe_batch_reset_stats();
  env.set("PT10_GPU_MOE_BATCH", "1");
  std::vector<float> hd1, ld1;
  const GpuModelState sd1 = run_one(p, g, weights, {4}, hd1, ld1);
  {
    const GpuMoeBatchInfo ib = gpu_moe_batch_info();
    const double dl = max_abs_diff(ld0, ld1), dh = max_abs_diff(hd0, hd1);
    std::printf("[synthetic-moe-batch] force 1 vs 0 ntok=1 {{4}}: batch_layers=%llu "
                "batch_tokens=%llu route_syncs=%llu diff logits=%.3e hidden=%.3e\n",
                (unsigned long long)ib.batch_layers, (unsigned long long)ib.batch_tokens,
                (unsigned long long)ib.route_syncs, dl, dh);
    CHECK(ib.batch_layers == moe_layers && ib.batch_tokens == moe_layers,
          "batch ntok=1 counters layers=%llu tokens=%llu",
          (unsigned long long)ib.batch_layers, (unsigned long long)ib.batch_tokens);
    CHECK(dl <= kOutTol && dh <= kOutTol, "batch ntok=1 diverge: logits=%.3e hidden=%.3e", dl,
          dh);
  }

  // ---- (e) 多步跨调用：{1..7} + {8..12}（强制 batch=1）vs 一次 {1..12}（强制 batch=1）
  env.set("PT10_GPU_MOE_BATCH", "1");
  {
    GpuModelState sm;
    init_synth_state(p, g, sm);
    std::vector<float> hm, lm;  // 第一条后中间值
    gpu_forward_hc(g, p, weights, {1, 2, 3, 4, 5, 6, 7}, sm, &hm, &lm);
    CHECK(sm.position == 7, "batch multistep position after 7 tokens=%u", sm.position);
    std::vector<float> hm2, lm2;
    gpu_forward_hc(g, p, weights, {8, 9, 10, 11, 12}, sm, &hm2, &lm2);
    // 参考：一次 12-token 批处理（上面 auto 已得 l12_a/h12_a，但那是 auto；重新强制 1 跑一次保证同条件）
    std::vector<float> hr, lr;
    GpuModelState sr = run_one(p, g, weights, toks12, hr, lr);
    const double dl = max_abs_diff(lm2, lr), dh = max_abs_diff(hm2, hr);
    const double ds = synth_state_diff(p, g, sm, sr);
    std::printf("[synthetic-moe-batch] multistep 7+5 vs 12 (batch=1): diff logits=%.3e hidden=%.3e "
                "state=%.3e pos=%u\n", dl, dh, ds, sm.position);
    CHECK(sm.position == 12, "batch multistep final position=%u", sm.position);
    CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
          "batch multistep 7+5 diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
    // 跨阈值续 decode：12 token 批处理后 {13}（forced=1 ntok=1）应与强制 0 一致
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState sref = sr;
    std::vector<float> href, lref;
    gpu_forward_hc(g, p, weights, {13}, sref, &href, &lref);
    env.set("PT10_GPU_MOE_BATCH", "1");
    std::vector<float> hb, lb;
    gpu_forward_hc(g, p, weights, {13}, sr, &hb, &lb);
    const double d13l = max_abs_diff(lref, lb), d13h = max_abs_diff(href, hb);
    std::printf("[synthetic-moe-batch] decode after batch {{13}} batch=1 vs 0: logits=%.3e "
                "hidden=%.3e\n", d13l, d13h);
    CHECK(d13l <= kOutTol && d13h <= kOutTol,
          "batch decode after batch diverge: logits=%.3e hidden=%.3e", d13l, d13h);
  }

  // ---- (f0) 覆盖变体（top_k / 分组 / renorm 组合，含 top_k=8 无分组与 top_k=5+分组全槽位有效）
  {
    struct Var { const char* name; std::uint32_t topk; std::uint32_t ng; std::uint32_t tg; bool ren; };
    const Var vars[] = {{"topk8-nogroup", 8, 0, 0, true},
                        {"topk5-g2", 5, 2, 1, true},
                        {"topk8-g2-noren", 8, 2, 1, false},
                        {"topk2-g2", 2, 2, 1, true}};
    for (const Var& v : vars) {
      arch::Profile pv = p;
      pv.moe.experts_per_token = v.topk;
      pv.moe.n_group = v.ng;
      pv.moe.topk_group = v.tg;
      pv.moe.renormalize = v.ren;
      const GpuModelGeom gv = gpu_model_geom(pv);
      env.set("PT10_GPU_MOE_BATCH", "0");
      std::vector<float> hv0, lv0;
      const GpuModelState sv0 = run_one(pv, gv, weights, toks12, hv0, lv0);
      env.set("PT10_GPU_MOE_BATCH", "1");
      std::vector<float> hv1, lv1;
      const GpuModelState sv1 = run_one(pv, gv, weights, toks12, hv1, lv1);
      const double dl = max_abs_diff(lv0, lv1), dh = max_abs_diff(hv0, hv1);
      const double ds = synth_state_diff(pv, gv, sv0, sv1);
      std::printf("[synthetic-moe-batch] variant %s: diff logits=%.3e hidden=%.3e state=%.3e\n",
                  v.name, dl, dh, ds);
      CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
            "variant %s batch diverge: logits=%.3e hidden=%.3e state=%.3e", v.name, dl, dh, ds);
    }
  }

  // ---- (f) 单专家全 token 聚集（router 置零 → 平局按 expert 升序 → top-1 全选 expert 0）：强制 1 vs 0
  {
    arch::Profile pb = p;
    pb.moe.experts_per_token = 1;
    pb.moe.n_group = 0;
    pb.moe.topk_group = 0;
    pb.moe.renormalize = false;
    const GpuModelGeom gb = gpu_model_geom(pb);
    ZeroRouterWeights wb(37, pb, *adapter);
    // 关层权重缓存确保本用例读的是 ZeroRouterWeights（与 wcache 用例 (a) 同法；router 本身
    // 每层走 load_weight 不经层缓存，此设置主要隔离其它层权重）。
    env.set("PT10_GPU_LAYER_CACHE_MB", "0");
    env.set("PT10_GPU_MOE_BATCH", "0");
    std::vector<float> hb0, lb0;
    const GpuModelState sb0 = run_one(pb, gb, wb, toks12, hb0, lb0);
    gpu_moe_batch_reset_stats();
    env.set("PT10_GPU_MOE_BATCH", "1");
    std::vector<float> hb1, lb1;
    const GpuModelState sb1 = run_one(pb, gb, wb, toks12, hb1, lb1);
    const GpuMoeBatchInfo ib = gpu_moe_batch_info();
    const double dl = max_abs_diff(lb0, lb1), dh = max_abs_diff(hb0, hb1);
    const double ds = synth_state_diff(pb, gb, sb0, sb1);
    std::printf("[synthetic-moe-batch] single-expert top-1 {{1..12}}: batch_layers=%llu "
                "batch_experts=%llu (expect %u) diff logits=%.3e hidden=%.3e state=%.3e\n",
                (unsigned long long)ib.batch_layers, (unsigned long long)ib.batch_experts,
                moe_layers, dl, dh, ds);
    CHECK(ib.batch_layers == moe_layers, "single-expert batch layers=%llu",
          (unsigned long long)ib.batch_layers);
    CHECK(ib.batch_experts == moe_layers,
          "single-expert should have 1 nonempty expert/layer: got %llu expected %u",
          (unsigned long long)ib.batch_experts, moe_layers);
    CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
          "single-expert batch diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
    env.unset("PT10_GPU_LAYER_CACHE_MB");
  }

  // ---- (g) expert cache 禁用回退（PT10_GPU_EXPERT_CACHE_MB=0）与默认缓存结果一致
  {
    env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
    env.set("PT10_GPU_MOE_BATCH", "1");
    std::vector<float> hc, lc;
    const GpuModelState sc = run_one(p, g, weights, toks12, hc, lc);
    env.unset("PT10_GPU_EXPERT_CACHE_MB");
    const double dl = max_abs_diff(lc, l12_a), dh = max_abs_diff(hc, h12_a);
    const double ds = synth_state_diff(p, g, sc, s12_a);
    std::printf("[synthetic-moe-batch] expert-cache-off batch {{1..12}} vs default: "
                "diff logits=%.3e hidden=%.3e state=%.3e\n", dl, dh, ds);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "expert cache off changes batch numerics: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  }

  // ---- (h) dense FFN 层批处理（Qwen4Dense，auto ntok=12>=8）：on vs 强制 0
  {
    arch::Profile pd = default_synthetic_profile(arch::ModelKind::Qwen4Dense);
    pd.hc_count = 4;
    pd.hc_lowrank = pd.hidden / 8;
    const GpuModelGeom gd = gpu_model_geom(pd);
    auto ad2 = arch::create_adapter(pd.kind);
    SyntheticWeights wd(41, pd, *ad2);
    env.set("PT10_GPU_MOE_BATCH", "0");
    std::vector<float> hd_0, ld_0;
    const GpuModelState sd_0 = run_one(pd, gd, wd, toks12, hd_0, ld_0);
    env.unset("PT10_GPU_MOE_BATCH");
    gpu_moe_batch_reset_stats();
    std::vector<float> hd_a, ld_a;
    const GpuModelState sd_a = run_one(pd, gd, wd, toks12, hd_a, ld_a);
    const GpuMoeBatchInfo id = gpu_moe_batch_info();
    const double dl = max_abs_diff(ld_0, ld_a), dh = max_abs_diff(hd_0, hd_a);
    const double ds = synth_state_diff(pd, gd, sd_0, sd_a);
    std::printf("[synthetic-moe-batch] dense auto {{1..12}}: batch_layers=%llu dense_batch_layers=%llu "
                "route_syncs=%llu diff logits=%.3e hidden=%.3e state=%.3e\n",
                (unsigned long long)id.batch_layers, (unsigned long long)id.dense_batch_layers,
                (unsigned long long)id.route_syncs, dl, dh, ds);
    CHECK(id.batch_layers == 0 && id.dense_batch_layers == pd.n_layers && id.route_syncs == 0,
          "dense batch counters: layers=%llu dense=%llu syncs=%llu",
          (unsigned long long)id.batch_layers, (unsigned long long)id.dense_batch_layers,
          (unsigned long long)id.route_syncs);
    CHECK(dl <= kOutTol && dh <= kOutTol && ds <= kStateTol,
          "dense batch diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  }

  // ---- (i) 空 token：不改状态、不计批处理统计
  {
    env.set("PT10_GPU_MOE_BATCH", "1");
    GpuModelState se;
    init_synth_state(p, g, se);
    const std::uint32_t pos0 = se.position;
    gpu_moe_batch_reset_stats();
    std::vector<float> he, le;
    gpu_forward_hc(g, p, weights, {}, se, &he, &le);
    const GpuMoeBatchInfo ie = gpu_moe_batch_info();
    std::printf("[synthetic-moe-batch] empty tokens: pos=%u batch_layers=%llu\n", se.position,
                (unsigned long long)ie.batch_layers);
    CHECK(se.position == pos0 && ie.batch_layers == 0 && ie.route_syncs == 0,
          "empty tokens changed state/stats: pos=%u batch_layers=%llu", se.position,
          (unsigned long long)ie.batch_layers);
  }

  env.unset("PT10_GPU_MOE_BATCH");
}

// ---------------------------------------------------------------------------
// M10-1（T-55）：批量 MoE 专家切片异步 H2D（pinned staging + 非阻塞 copy stream）与
// 无 host 校验 gather 的等价性/计数不变量测试。
//   1) 批处理 vs 旧路径在奇偶 token 数（9/12/17）逐位对拍（无校验 gather + 异步上传）。
//   2) 小 expert 预算（0.08 MiB）连续两次 batch 调用（混合命中/未命中/回退/驱逐）：
//      logits/hidden/state 与禁用缓存参考逐位一致；缓存/统计账满足：
//      hits+misses==expert_slices、inserted_bytes == (Δentry + evicted_bytes) == inserted*slice_bytes、
//      fallback_bytes == fallbacks*slice_bytes、hits*slice_bytes == bytes_saved。
// ---------------------------------------------------------------------------
void test_synthetic_moe_batch_async() {
  const int fail_before = g_fail;
  std::printf("[synthetic-moe-batch-async] 异步专家上传 + 无校验 gather 等价与缓存账测试\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(53, p, *adapter);
  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_GPU_EXPERT_CACHE_MB");

  auto make_toks = [](int n, int start) {
    std::vector<int> ts;
    for (int i = 0; i < n; ++i) ts.push_back(1 + ((start + i) % 50));
    return ts;
  };
  auto run_cmp = [&](const std::vector<int>& ts) {
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState s0;
    init_synth_state(p, g, s0);
    std::vector<float> h0, l0;
    gpu_forward_hc(g, p, weights, ts, s0, &h0, &l0);
    env.set("PT10_GPU_MOE_BATCH", "1");
    gpu_moe_batch_reset_stats();
    GpuModelState s1;
    init_synth_state(p, g, s1);
    std::vector<float> h1, l1;
    gpu_forward_hc(g, p, weights, ts, s1, &h1, &l1);
    const GpuMoeBatchInfo bi = gpu_moe_batch_info();
    const double dl = max_abs_diff(l0, l1), dh = max_abs_diff(h0, h1);
    const double ds = synth_state_diff(p, g, s0, s1);
    std::printf("[synthetic-moe-batch-async] ntok=%zu force1 vs 0: diff logits=%.3e hidden=%.3e "
                "state=%.3e experts=%llu slices=%llu\n",
                ts.size(), dl, dh, ds, (unsigned long long)bi.batch_experts,
                (unsigned long long)bi.expert_slices);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "batch-async ntok=%zu diverge: logits=%.3e hidden=%.3e state=%.3e", ts.size(), dl, dh,
          ds);
    CHECK(bi.batch_layers == p.n_layers && bi.batch_experts > 0 &&
              bi.expert_slices == 3 * bi.batch_experts,
          "batch-async ntok=%zu counters: layers=%llu experts=%llu slices=%llu", ts.size(),
          (unsigned long long)bi.batch_layers, (unsigned long long)bi.batch_experts,
          (unsigned long long)bi.expert_slices);
  };
  for (int nt : {9, 12, 17}) run_cmp(make_toks(nt, 0));

  // M10-1（T-55）第二批 + M11-5（T-12）只读热池命中：ntok>=512 的批处理预填 expert-cache
  // bypass：
  //   - bypass 不做插入/驱逐/不碰 slab/entries/LRU：entry_count/entry_bytes/slab_bytes 不变、
  //     evictions 增量 0；先按 key+digest 只读查 expert cache，命中直接复用（hits 增量 = 命中
  //     切片数、bytes_saved 增量 = hits*slice_bytes）；未命中保持 lpool fallback 上传
  //     （misses/fallbacks 增量 = 未命中切片数、fallback_bytes 增量 = misses*slice_bytes）；
  //     hits+misses 增量 = 3*batch_experts；
  //   - 数值与旧逐 token 路径逐位一致。
  {
    env.set("PT10_GPU_MOE_BATCH", "1");
    env.unset("PT10_GPU_EXPERT_CACHE_MB");
    const GpuExpertCacheInfo eb = gpu_expert_cache_info();
    gpu_moe_batch_reset_stats();
    GpuModelState sb;
    init_synth_state(p, g, sb);
    std::vector<float> hb, lb;
    const std::vector<int> toks512 = make_toks(512, 0);
    gpu_forward_hc(g, p, weights, toks512, sb, &hb, &lb);
    const GpuMoeBatchInfo bi = gpu_moe_batch_info();
    const GpuExpertCacheInfo ea = gpu_expert_cache_info();
    const std::size_t slice_bytes_b =
        static_cast<std::size_t>(p.moe.intermediate) * p.hidden * sizeof(float);
    const std::size_t d_miss = ea.misses - eb.misses;
    const std::size_t d_fb = ea.fallbacks - eb.fallbacks;
    const std::size_t d_fbb = ea.fallback_bytes - eb.fallback_bytes;
    const std::size_t d_hit = ea.hits - eb.hits;
    const std::size_t d_ev = ea.evictions - eb.evictions;
    std::printf("[synthetic-moe-batch-async] bypass ntok=512: batch_layers=%llu experts=%llu "
                "slices=%llu cache_delta(entries=%zu->%zu bytes=%zu->%zu slab=%zu->%zu) "
                "hits_d=%zu misses_d=%zu fb_d=%zu fbytes_d=%zu evict_d=%zu\n",
                (unsigned long long)bi.batch_layers, (unsigned long long)bi.batch_experts,
                (unsigned long long)bi.expert_slices, eb.entry_count, ea.entry_count,
                eb.entry_bytes, ea.entry_bytes, eb.slab_bytes, ea.slab_bytes, d_hit, d_miss, d_fb,
                d_fbb, d_ev);
    CHECK(bi.batch_layers == p.n_layers && bi.batch_experts > 0 &&
              bi.expert_slices == 3 * bi.batch_experts,
          "bypass ntok=512 counters: layers=%llu experts=%llu slices=%llu",
          (unsigned long long)bi.batch_layers, (unsigned long long)bi.batch_experts,
          (unsigned long long)bi.expert_slices);
    // M11-5：bypass 只读热池命中——不得插入/驱逐/改变 cache 成员与 slab（命中/未命中都只读）。
    CHECK(ea.entry_count == eb.entry_count && ea.entry_bytes == eb.entry_bytes &&
              ea.slab_bytes == eb.slab_bytes && d_ev == 0,
          "bypass ntok=512 touched existing cache: entries %zu->%zu bytes %zu->%zu slab "
          "%zu->%zu evict_d=%zu hit_d=%zu",
          eb.entry_count, ea.entry_count, eb.entry_bytes, ea.entry_bytes, eb.slab_bytes,
          ea.slab_bytes, d_ev, d_hit);
    const std::size_t d_saved = ea.bytes_saved - eb.bytes_saved;
    CHECK(d_hit + d_miss == bi.expert_slices && d_fb == d_miss &&
              d_fbb == d_miss * slice_bytes_b && d_saved == d_hit * slice_bytes_b,
          "bypass ntok=512 cache accounting: hit_d=%zu miss_d=%zu saved_d=%zu fb_d=%zu "
          "fbytes_d=%zu slices=%zu",
          d_hit, d_miss, d_saved, d_fb, d_fbb, bi.expert_slices);
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState sr512;
    init_synth_state(p, g, sr512);
    std::vector<float> hr512, lr512;
    gpu_forward_hc(g, p, weights, toks512, sr512, &hr512, &lr512);
    const double dl = max_abs_diff(lb, lr512), dh = max_abs_diff(hb, hr512);
    const double ds = synth_state_diff(p, g, sb, sr512);
    std::printf("[synthetic-moe-batch-async] bypass ntok=512 force1 vs 0: diff logits=%.3e "
                "hidden=%.3e state=%.3e\n", dl, dh, ds);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "bypass ntok=512 diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  }

  // 小预算两次调用：用独立新表（避免上面 run_cmp 已把旧表全部切片填入缓存 → 全命中）。
  // 参考（禁用缓存 + force0）。
  const std::vector<int> toks = make_toks(12, 0);
  SyntheticWeights w_small(59, p, *adapter);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  env.set("PT10_GPU_MOE_BATCH", "0");
  GpuModelState sref;
  init_synth_state(p, g, sref);
  std::vector<float> href, lref;
  gpu_forward_hc(g, p, w_small, toks, sref, &href, &lref);

  const std::size_t slice_bytes =
      static_cast<std::size_t>(p.moe.intermediate) * p.hidden * sizeof(float);
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0.08");
  env.set("PT10_GPU_MOE_BATCH", "1");
  gpu_expert_cache_reset_stats();
  const GpuExpertCacheInfo a0 = gpu_expert_cache_info();
  GpuExpertCacheInfo prev = a0;
  for (int step = 0; step < 2; ++step) {
    gpu_moe_batch_reset_stats();
    GpuModelState st;
    init_synth_state(p, g, st);
    std::vector<float> h, l;
    gpu_forward_hc(g, p, w_small, toks, st, &h, &l);
    const GpuMoeBatchInfo bi = gpu_moe_batch_info();
    const GpuExpertCacheInfo ai = gpu_expert_cache_info();
    const double dl = max_abs_diff(lref, l), dh = max_abs_diff(href, h);
    const std::size_t d_hits = ai.hits - prev.hits;
    const std::size_t d_misses = ai.misses - prev.misses;
    const std::size_t d_fb = ai.fallbacks - prev.fallbacks;
    const std::size_t d_fbb = ai.fallback_bytes - prev.fallback_bytes;
    const std::size_t d_saved = ai.bytes_saved - prev.bytes_saved;
    const std::size_t d_ev = ai.evictions - prev.evictions;
    const std::size_t d_evb = ai.evicted_bytes - prev.evicted_bytes;
    const std::int64_t d_entry =
        static_cast<std::int64_t>(ai.entry_bytes) - static_cast<std::int64_t>(prev.entry_bytes);
    const std::size_t inserted_bytes =
        static_cast<std::size_t>(d_entry + static_cast<std::int64_t>(d_evb));
    const std::size_t inserted_cnt = d_misses - d_fb;
    std::printf("[synthetic-moe-batch-async] small-budget step=%d: hits=%zu misses=%zu fb=%zu "
                "evict=%zu(%zu B) entry=%.1f KB slab=%.1f KB saved=%zu B slices=%llu "
                "diff logits=%.3e hidden=%.3e\n",
                step, d_hits, d_misses, d_fb, d_ev, d_evb,
                static_cast<double>(ai.entry_bytes) / 1024.0,
                static_cast<double>(ai.slab_bytes) / 1024.0, d_saved,
                (unsigned long long)bi.expert_slices, dl, dh);
    CHECK(dl == 0.0 && dh == 0.0,
          "batch-async small budget step=%d diverge: logits=%.3e hidden=%.3e", step, dl, dh);
    CHECK(d_hits + d_misses == bi.expert_slices && bi.expert_slices == 3 * bi.batch_experts,
          "batch-async step=%d hits+misses=%zu/%zu slices=%llu", step, d_hits, d_misses,
          (unsigned long long)bi.expert_slices);
    CHECK(inserted_bytes == inserted_cnt * slice_bytes,
          "batch-async step=%d inserted_bytes=%zu expected=%zu (cnt=%zu)", step, inserted_bytes,
          inserted_cnt * slice_bytes, inserted_cnt);
    CHECK(d_fbb == d_fb * slice_bytes,
          "batch-async step=%d fallback_bytes=%zu expected=%zu", step, d_fbb, d_fb * slice_bytes);
    CHECK(d_saved == d_hits * slice_bytes,
          "batch-async step=%d bytes_saved=%zu expected=%zu", step, d_saved, d_hits * slice_bytes);
    CHECK(ai.slab_bytes <= ai.budget_bytes,
          "batch-async step=%d slab=%zu > budget=%zu", step, ai.slab_bytes, ai.budget_bytes);
    if (step == 0) {
      CHECK(d_hits == 0 && d_misses == bi.expert_slices && d_fb > 0,
            "batch-async step0 expect all misses with fallback: hits=%zu misses=%zu fb=%zu",
            d_hits, d_misses, d_fb);
    } else {
      CHECK(d_hits > 0 && d_misses > 0 && d_fb > 0,
            "batch-async step1 expect mixed hit/miss/fallback: hits=%zu misses=%zu fb=%zu",
            d_hits, d_misses, d_fb);
    }
    prev = ai;
  }
  if (g_fail == fail_before) {
    std::printf("[synthetic-moe-batch-async] PASS\n");
  } else {
    std::printf("[synthetic-moe-batch-async] FAILED (%d new failures)\n", g_fail - fail_before);
  }
  env.unset("PT10_GPU_MOE_BATCH");
  env.unset("PT10_GPU_EXPERT_CACHE_MB");
}

// ---------------------------------------------------------------------------
// M9-1（T-48）：单卡长上下文预填批处理（HC/GDN/FullAttn 跨 token 批处理 + 权重复用）。
// 覆盖 ntok=16/32 强制 on/off 逐位对拍、chunked 续算（16+16 vs 32）、QSA 稀疏小合成。
// PLE batch 与 dense 层的批处理等价性由既有 test_synthetic_ple / test_synthetic_moe_batch (h) 覆盖。
// ---------------------------------------------------------------------------
void test_synthetic_prefill_batch() {
  const int fail_before = g_fail;
  std::printf("[synthetic-prefill-batch] M9-1 HC/GDN/FullAttn 批处理逐位对拍\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(43, p, *adapter);
  std::uint32_t moe_layers = 0;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_moe[l]) ++moe_layers;
  }
  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  env.save("PT10_GPU_LAYER_CACHE_MB");

  auto make_toks = [](int n, int start) {
    std::vector<int> ts;
    ts.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ts.push_back(1 + ((start + i) % 50));
    return ts;
  };
  auto run_batch_cmp = [&](const arch::Profile& pp, const GpuModelGeom& gg,
                           const WeightTable& ww, const std::vector<int>& ts) {
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState s0;
    init_synth_state(pp, gg, s0);
    std::vector<float> h0, l0;
    gpu_forward_hc(gg, pp, ww, ts, s0, &h0, &l0);
    env.set("PT10_GPU_MOE_BATCH", "1");
    gpu_moe_batch_reset_stats();
    GpuModelState s1;
    init_synth_state(pp, gg, s1);
    std::vector<float> h1, l1;
    gpu_forward_hc(gg, pp, ww, ts, s1, &h1, &l1);
    const GpuMoeBatchInfo bi = gpu_moe_batch_info();
    const double dl = max_abs_diff(l0, l1), dh = max_abs_diff(h0, h1);
    const double ds = synth_state_diff(pp, gg, s0, s1);
    std::printf("[synthetic-prefill-batch] ntok=%zu force1 vs 0: batch_layers=%llu "
                "diff logits=%.3e hidden=%.3e state=%.3e\n",
                ts.size(), (unsigned long long)bi.batch_layers, dl, dh, ds);
    CHECK(bi.batch_layers == moe_layers, "prefill batch layers=%llu expected=%u",
          (unsigned long long)bi.batch_layers, moe_layers);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "prefill batch ntok=%zu diverge: logits=%.3e hidden=%.3e state=%.3e", ts.size(),
          dl, dh, ds);
    return s1;
  };

  // (1) ntok=16 / 32：强制批处理 vs 旧逐 token 路径逐位一致。
  for (int nt : {16, 32}) {
    const std::vector<int> ts = make_toks(nt, 0);
    (void)run_batch_cmp(p, g, weights, ts);
  }

  // (2) chunked 续算：forced batch 16+16 与一次 32 forced0 逐位一致（状态续算语义）。
  {
    const std::vector<int> t32 = make_toks(32, 0);
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState sref;
    init_synth_state(p, g, sref);
    std::vector<float> href, lref;
    gpu_forward_hc(g, p, weights, t32, sref, &href, &lref);
    env.set("PT10_GPU_MOE_BATCH", "1");
    GpuModelState sm;
    init_synth_state(p, g, sm);
    std::vector<float> h1, l1, h2, l2;
    gpu_forward_hc(g, p, weights, make_toks(16, 0), sm, &h1, &l1);
    gpu_forward_hc(g, p, weights, make_toks(16, 16), sm, &h2, &l2);
    const double dl = max_abs_diff(lref, l2), dh = max_abs_diff(href, h2);
    const double ds = synth_state_diff(p, g, sref, sm);
    std::printf("[synthetic-prefill-batch] chunked 16+16 vs one-shot 32 (force1/0): "
                "diff logits=%.3e hidden=%.3e state=%.3e pos=%u\n", dl, dh, ds, sm.position);
    CHECK(sm.position == 32, "prefill chunked position=%u", sm.position);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "prefill chunked diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  }

  // (3) QSA 稀疏小合成（qsa_topk=2：ntok=12 全部触发稀疏选择/掩码路径）。
  {
    arch::Profile pq = p;
    pq.attn.qsa_enabled = true;
    pq.attn.qsa_index_topk = 2;
    const GpuModelGeom gq = gpu_model_geom(pq);
    const std::vector<int> tq = make_toks(12, 0);
    (void)run_batch_cmp(pq, gq, weights, tq);
  }

  env.unset("PT10_GPU_MOE_BATCH");
  if (g_fail == fail_before) {
    std::printf("[synthetic-prefill-batch] PASS\n");
  } else {
    std::printf("[synthetic-prefill-batch] FAILED (%d new failures)\n", g_fail - fail_before);
  }
}

// 隐藏 lm_head 的权重视图：用于强制 finish() 失败，验证 position/host 状态回滚。
class HideTensorWeights final : public WeightTable {
 public:
  HideTensorWeights(const WeightTable& base, std::string hide_name)
      : base_(base), hide_name_(std::move(hide_name)) {}
  const Matrix* find(std::string_view tensor_name) const override {
    if (std::string_view(hide_name_) == tensor_name) return nullptr;
    return base_.find(tensor_name);
  }

 private:
  const WeightTable& base_;
  std::string hide_name_;
};

// ---------------------------------------------------------------------------
// M10-4（T-63）：批量 FullAttn 内核模型集成等价测试。
// full_attn_batch_step 将连续稠密前缀 token（n_pos>8、无 QSA 稀疏触发且 fast 几何 16B 对齐）
// 一次调 kernels::gpu_full_attn_batch_dense；开头 n_pos<=8 通用回退与尾部 QSA 稀疏 dmask
// token 仍逐 token 走 kernels::gpu_full_attn。对拍 PT10_GPU_MOE_BATCH=1（新批量 attention，
// 同批处理 HC/GDN/MoE）vs =0（旧逐 token 全路径）：logits/hidden/state 逐位相同（diff==0）。
// 覆盖：默认 qsa_topk=16 下 ntok=9/12/16（全稠密，batch 段 n_pos 9..）、ntok=32（1..16 稠密
// 前缀 + 17..32 QSA 稀疏后缀）；qsa_topk=12/ntok=20、qsa_topk=9/ntok=12、qsa_topk=8/ntok=12
// （dense 边界 0 个批量 token）；两段续算 pos_base=12（第二段 n_pos 13..16 稠密前缀批量 +
// 17..24 稀疏后缀）与 pos_base=12 + qsa_topk=8（全稀疏、批量段为空）。
// ---------------------------------------------------------------------------
void test_synthetic_full_attn_batch_integration() {
  const int fail_before = g_fail;
  std::printf("[synthetic-fullattn-batch] M10-4 批量 FullAttn 集成（dense 前缀+QSA sparse 后缀）\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(67, p, *adapter);
  std::uint32_t moe_layers = 0;
  {
    const GpuModelGeom g0 = gpu_model_geom(p);
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (g0.layer_moe[l]) ++moe_layers;
    }
  }
  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  env.save("PT10_GPU_LAYER_CACHE_MB");
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  env.set("PT10_GPU_LAYER_CACHE_MB", "0");

  auto make_toks = [](int n, int start) {
    std::vector<int> ts;
    ts.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ts.push_back(1 + ((start + i) % 50));
    return ts;
  };

  // 单段/两段调用：force1（新批量 attention）vs force0（旧逐 token）；比较最终 logits/hidden
  // 与状态逐位一致。
  auto run_seg_compare = [&](const char* tag, const arch::Profile& pp,
                             const std::vector<std::vector<int>>& chunks, int qsa_topk) {
    const GpuModelGeom gg = gpu_model_geom(pp);
    std::size_t total_tok = 0;
    for (const auto& c : chunks) total_tok += c.size();
    gpu_moe_batch_reset_stats();
    env.set("PT10_GPU_MOE_BATCH", "0");
    GpuModelState s0;
    init_synth_state(pp, gg, s0);
    std::vector<float> h0, l0;
    for (const auto& c : chunks) {
      h0.clear();
      l0.clear();
      gpu_forward_hc(gg, pp, weights, c, s0, &h0, &l0);
    }
    const GpuMoeBatchInfo i0 = gpu_moe_batch_info();
    env.set("PT10_GPU_MOE_BATCH", "1");
    gpu_moe_batch_reset_stats();
    GpuModelState s1;
    init_synth_state(pp, gg, s1);
    std::vector<float> h1, l1;
    for (const auto& c : chunks) {
      h1.clear();
      l1.clear();
      gpu_forward_hc(gg, pp, weights, c, s1, &h1, &l1);
    }
    const GpuMoeBatchInfo i1 = gpu_moe_batch_info();
    const double dl = max_abs_diff(l0, l1);
    const double dh = max_abs_diff(h0, h1);
    const double ds = synth_state_diff(pp, gg, s0, s1);
    const std::uint64_t exp_layers = static_cast<std::uint64_t>(moe_layers) * chunks.size();
    std::printf("[synthetic-fullattn-batch] %s topk=%d ntok=%zu chunks=%zu: batch_layers=%llu "
                "old_route_syncs=%llu diff logits=%.3e hidden=%.3e state=%.3e pos=%u\n",
                tag, qsa_topk, total_tok, chunks.size(), (unsigned long long)i1.batch_layers,
                (unsigned long long)i1.old_route_syncs, dl, dh, ds, s1.position);
    CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
          "fullattn-batch integration %s diverge: logits=%.3e hidden=%.3e state=%.3e", tag, dl,
          dh, ds);
    CHECK(i0.batch_layers == 0 && i0.old_route_syncs > 0,
          "fullattn-batch %s force0 counters: batch_layers=%llu old=%llu", tag,
          (unsigned long long)i0.batch_layers, (unsigned long long)i0.old_route_syncs);
    CHECK(i1.batch_layers == exp_layers && i1.old_route_syncs == 0,
          "fullattn-batch %s force1 counters: batch_layers=%llu expected=%llu old=%llu", tag,
          (unsigned long long)i1.batch_layers, (unsigned long long)exp_layers,
          (unsigned long long)i1.old_route_syncs);
    CHECK(s1.position == s0.position, "fullattn-batch %s position %u != %u", tag, s1.position,
          s0.position);
  };

  // (a) 默认 qsa_topk=16：ntok 9/12/16 全稠密（batch 覆盖 n_pos 9..ntok）与 ntok=32
  //     （n_pos 1..16 稠密前缀：1..8 通用回退 + 9..16 批量；n_pos 17..32 QSA 稀疏后缀）。
  run_seg_compare("dense_n9", p, {make_toks(9, 0)}, 16);
  run_seg_compare("dense_n12", p, {make_toks(12, 0)}, 16);
  run_seg_compare("dense_n16", p, {make_toks(16, 0)}, 16);
  run_seg_compare("dense16_sparse16_n32", p, {make_toks(32, 0)}, 16);

  // (b) qsa_topk 边界：12/ntok20（dense 1..12 + sparse 13..20）、9/ntok12（dense 1..9 仅 1 个
  //     批量 token + sparse 10..12）、8/ntok12（dense 1..8 全部 n_pos<=8 通用回退，批量段为空，
  //     9..12 稀疏）。
  {
    arch::Profile pq = p;
    pq.attn.qsa_enabled = true;
    pq.attn.qsa_index_topk = 12;
    run_seg_compare("topk12_n20", pq, {make_toks(20, 0)}, 12);
  }
  {
    arch::Profile pq = p;
    pq.attn.qsa_enabled = true;
    pq.attn.qsa_index_topk = 9;
    run_seg_compare("topk9_n12", pq, {make_toks(12, 0)}, 9);
  }
  {
    arch::Profile pq = p;
    pq.attn.qsa_enabled = true;
    pq.attn.qsa_index_topk = 8;
    run_seg_compare("topk8_n12_empty_batch", pq, {make_toks(12, 0)}, 8);
  }

  // (c) 两段续算 pos_base>0：默认 topk=16，12+12 token。第二段 pos_base=12：n_pos 13..16 稠密
  //     前缀（4 个批量 token，batch_lo=0 且 pos_base 传入 12）→ n_pos 17..24 QSA 稀疏后缀；
  //     topk=8 时第二段 n_pos 全 > qsa_topk → 全稀疏（批量段为空）。
  run_seg_compare("chunked12_12_topk16", p, {make_toks(12, 0), make_toks(12, 12)}, 16);
  {
    arch::Profile pq = p;
    pq.attn.qsa_enabled = true;
    pq.attn.qsa_index_topk = 8;
    run_seg_compare("chunked12_12_topk8_all_sparse", pq,
                    {make_toks(12, 0), make_toks(12, 12)}, 8);
  }

  std::printf("[synthetic-fullattn-batch] %s (%d failures)\n",
              g_fail == fail_before ? "PASS" : "FAILED", g_fail - fail_before);
  env.unset("PT10_GPU_MOE_BATCH");
}

// ---------------------------------------------------------------------------
// M4-2：QSA 稀疏分支（n_pos > qsa_index_topk）合成触发测试，对照 CPU 参考 +
// 稠密对照确认分支确实生效。
// ---------------------------------------------------------------------------
void test_synthetic_qsa_sparse() {
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  p.attn.qsa_enabled = true;
  p.attn.qsa_index_topk = 2;  // n_pos > 2 即进稀疏分支（idx_budget_blocks=2/4=0 → 有效 1 block）
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(17, p, *adapter);
  const std::vector<int> toks = {1, 2, 3, 4, 5, 6};

  CpuReferenceModel cpu(p, *adapter, weights);
  Session cs;
  cpu.reset(cs);
  std::vector<float> cpu_h, cpu_l;
  cpu.forward(toks, 0, cs, &cpu_h, &cpu_l);

  GpuModelState st;
  init_synth_state(p, g, st);
  std::vector<float> gpu_h, gpu_l;
  gpu_forward_hc(g, p, weights, toks, st, &gpu_h, &gpu_l);
  CHECK(st.position == toks.size(), "qsa position %u != %zu", st.position, toks.size());
  CHECK(gpu_l.size() == cpu_l.size(), "qsa logits size mismatch");
  const double diff = max_abs_diff(cpu_l, gpu_l);

  arch::Profile pd = p;
  pd.attn.qsa_index_topk = 0;  // 关闭稀疏（g.indexer=false → dense fallback）
  const GpuModelGeom gd = gpu_model_geom(pd);
  GpuModelState st_d;
  init_synth_state(pd, gd, st_d);
  std::vector<float> dense_l;
  gpu_forward_hc(gd, pd, weights, toks, st_d, nullptr, &dense_l);
  const double sparse_vs_dense = max_abs_diff(gpu_l, dense_l);
  std::printf("[synthetic] qsa sparse: max|cpu-gpu|=%.3e sparse_vs_dense=%.3e (toks=%zu topk=2)\n",
              diff, sparse_vs_dense, toks.size());
  CHECK(diff <= 5e-3, "qsa sparse GPU vs CPU diverge: %.3e", diff);
  CHECK(sparse_vs_dense > 1e-5, "qsa sparse branch had no effect (diff=%.3e)", sparse_vs_dense);
}

// ---------------------------------------------------------------------------
// M4-2：dense FFN（layer_moe=false）GPU 路径合成测试，对照 CPU 参考。
// ---------------------------------------------------------------------------
void test_synthetic_dense_ffn() {
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4Dense);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  bool all_dense = true;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_moe[l]) all_dense = false;
  }
  CHECK(all_dense, "Qwen4Dense profile has non-dense layer");
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(19, p, *adapter);
  const std::vector<int> toks = {1, 2, 3};

  CpuReferenceModel cpu(p, *adapter, weights);
  Session cs;
  cpu.reset(cs);
  std::vector<float> cpu_h, cpu_l;
  cpu.forward(toks, 0, cs, &cpu_h, &cpu_l);

  GpuModelState st;
  init_synth_state(p, g, st);
  std::vector<float> gpu_h, gpu_l;
  gpu_forward_hc(g, p, weights, toks, st, &gpu_h, &gpu_l);
  CHECK(st.position == toks.size(), "dense position %u != %zu", st.position, toks.size());
  CHECK(gpu_l.size() == cpu_l.size(), "dense logits size mismatch");
  const double diff = max_abs_diff(cpu_l, gpu_l);
  bool finite = true;
  for (float v : gpu_l) {
    if (!std::isfinite(v)) finite = false;
  }
  std::printf("[synthetic] dense ffn: max|cpu-gpu|=%.3e logits[%zu] finite=%d\n", diff,
              gpu_l.size(), finite ? 1 : 0);
  CHECK(finite, "dense logits 含非有限值");
  CHECK(diff <= 5e-3, "dense FFN GPU vs CPU diverge: %.3e", diff);
}

// ---------------------------------------------------------------------------
// M4-2：跨调用状态缓存边界：finish 失败回滚 position/host 状态、外部改写 host 状态
// 被识别、reset 后语义与全新状态一致。
// ---------------------------------------------------------------------------
void test_synthetic_state_cache_edges() {
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(23, p, *adapter);

  // 参考：一次 {1,2,3}
  GpuModelState ref;
  init_synth_state(p, g, ref);
  std::vector<float> ref_l, ref_h;
  gpu_forward_hc(g, p, weights, {1, 2, 3}, ref, &ref_h, &ref_l);

  // 1) finish 失败回滚：{1,2} 成功后，隐藏 lm_head 跑 {3} 必须抛错且不改 position/状态尺寸；
  //    之后用真权重重跑 {3} 应与参考一致。
  GpuModelState r;
  init_synth_state(p, g, r);
  std::vector<float> rh, rl;
  gpu_forward_hc(g, p, weights, {1, 2}, r, &rh, &rl);
  CHECK(r.position == 2, "rollback setup position %u != 2", r.position);
  const std::string lm_name = adapter->tensor_name(p, 0, arch::TensorRole::LmHead);
  HideTensorWeights hide_lm(weights, lm_name);
  bool threw = false;
  try {
    std::vector<float> bad_h, bad_l;
    gpu_forward_hc(g, p, hide_lm, {3}, r, &bad_h, &bad_l);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "finish failure did not throw");
  CHECK(r.position == 2, "rollback position advanced to %u after finish failure", r.position);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(2) * g.kv_dim;
      CHECK(r.full[l].keys.size() == n && r.full[l].values.size() == n,
            "rollback changed full state size layer %u", l);
    } else {
      const std::size_t nh = static_cast<std::size_t>(g.conv_k - 1) * g.conv_ch;
      CHECK(r.gdn[l].conv_hist.size() == nh, "rollback changed conv_hist size layer %u", l);
    }
  }
  std::vector<float> r3h, r3l;
  gpu_forward_hc(g, p, weights, {3}, r, &r3h, &r3l);
  CHECK(r.position == 3, "post-rollback position %u != 3", r.position);
  const double rb = max_abs_diff(ref_l, r3l);
  std::printf("[synthetic] cache edge: rollback max|logits-ref|=%.3e\n", rb);
  CHECK(rb <= 1e-4, "post-rollback logits diverge: %.3e", rb);

  // 2) 外部改写 host 状态：必须被缓存识别并生效（不得静默沿用旧设备状态）。
  GpuModelState m;
  init_synth_state(p, g, m);
  std::vector<float> mh, ml;
  gpu_forward_hc(g, p, weights, {1, 2}, m, &mh, &ml);
  if (!m.gdn[0].conv_hist.empty()) m.gdn[0].conv_hist[0] += 0.25f;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_full[l] && !m.full[l].keys.empty()) {
      m.full[l].keys[0] += 0.25f;
      break;
    }
  }
  std::vector<float> mmh, mml;
  gpu_forward_hc(g, p, weights, {3}, m, &mmh, &mml);
  const double md = max_abs_diff(ref_l, mml);
  std::printf("[synthetic] cache edge: external host edit diff=%.3e\n", md);
  CHECK(md > 1e-4, "external host state modification ignored (diff=%.3e)", md);

  // 3) reset 后语义：reset + 零初始化后重跑 {1} 应与全新状态 {1} 一致。
  GpuModelState fresh;
  init_synth_state(p, g, fresh);
  std::vector<float> fl;
  gpu_forward_hc(g, p, weights, {1}, fresh, nullptr, &fl);
  m.reset(p.n_layers);
  init_synth_state(p, g, m);
  std::vector<float> rl2;
  gpu_forward_hc(g, p, weights, {1}, m, nullptr, &rl2);
  const double rd = max_abs_diff(fl, rl2);
  std::printf("[synthetic] cache edge: reset diff=%.3e pos=%u\n", rd, m.position);
  CHECK(m.position == 1, "reset position %u != 1", m.position);
  CHECK(rd <= 1e-5, "post-reset logits diverge: %.3e", rd);
}

// M11-1（T-3）：resident 模式（PT10_GPU_STATE_RESIDENT=1）与默认 kSyncHost 逐位等价；
// 覆盖 prefill+多步 decode+chunk 续跑、惰性物化、resident↔sync 切换、不同 state 对象、position 跳变。
void test_synthetic_state_cache_resident() {
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  SyntheticWeights weights(31, p, *adapter);

  auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
  };
  auto same_state_bits = [&](const GpuModelState& a, const GpuModelState& b) {
    if (a.position != b.position || a.full.size() != b.full.size() ||
        a.gdn.size() != b.gdn.size())
      return false;
    for (std::size_t l = 0; l < a.full.size(); ++l) {
      if (!same_bits(a.full[l].keys, b.full[l].keys) ||
          !same_bits(a.full[l].values, b.full[l].values) ||
          !same_bits(a.full[l].indexer_keys, b.full[l].indexer_keys))
        return false;
    }
    for (std::size_t l = 0; l < a.gdn.size(); ++l) {
      if (!same_bits(a.gdn[l].conv_hist, b.gdn[l].conv_hist) ||
          !same_bits(a.gdn[l].ssm, b.gdn[l].ssm))
        return false;
    }
    return true;
  };

  EnvGuard env;
  env.set("PT10_GPU_STATE_RESIDENT", "0");
  // 参考（默认 kSyncHost）：prefill {1,2,3,4} + decode {5} + chunk {6,7}
  GpuModelState s_sync;
  init_synth_state(p, g, s_sync);
  std::vector<float> hs[3], ls[3];
  gpu_forward_hc(g, p, weights, {1, 2, 3, 4}, s_sync, &hs[0], &ls[0]);
  gpu_forward_hc(g, p, weights, {5}, s_sync, &hs[1], &ls[1]);
  gpu_forward_hc(g, p, weights, {6, 7}, s_sync, &hs[2], &ls[2]);

  // resident 同序列：逐调用逐位对比 + materialize helper 后 host 状态逐位一致。
  env.set("PT10_GPU_STATE_RESIDENT", "1");
  GpuModelState s_res;
  init_synth_state(p, g, s_res);
  std::vector<float> hr[3], lr[3];
  gpu_forward_hc(g, p, weights, {1, 2, 3, 4}, s_res, &hr[0], &lr[0]);
  gpu_forward_hc(g, p, weights, {5}, s_res, &hr[1], &lr[1]);
  gpu_forward_hc(g, p, weights, {6, 7}, s_res, &hr[2], &lr[2]);
  bool ok = true;
  for (int i = 0; i < 3; ++i) {
    ok = ok && same_bits(hs[i], hr[i]) && same_bits(ls[i], lr[i]);
  }
  CHECK(ok, "resident outputs diverge from kSyncHost (bitwise)");
  CHECK(s_res.position == s_sync.position, "resident position %u != %u", s_res.position,
        s_sync.position);
  gpu_state_cache_materialize(s_res);
  CHECK(same_state_bits(s_sync, s_res), "resident materialize state mismatch");
  std::printf("[synthetic] state-cache resident: prefill+decode+chunk bitwise equal, materialize state equal\n");

  // P1（must-fix T1）：同一 st 先 resident 推进，再在同对象上直接切回 sync 续跑
  // （真正命中 resident->sync 隐式物化分支；不得 miss 重算陈旧 host 或抱错）。
  env.set("PT10_GPU_STATE_RESIDENT", "0");
  GpuModelState ref;
  init_synth_state(p, g, ref);
  std::vector<float> rh1, rl1, rh2, rl2, ph2, pl2;
  gpu_forward_hc(g, p, weights, {1, 2}, ref, &rh1, &rl1);
  gpu_forward_hc(g, p, weights, {3}, ref, &rh2, &rl2);
  env.set("PT10_GPU_STATE_RESIDENT", "1");
  GpuModelState pr;
  init_synth_state(p, g, pr);
  std::vector<float> ph1, pl1;
  gpu_forward_hc(g, p, weights, {1, 2}, pr, &ph1, &pl1);
  CHECK(same_bits(ph1, rh1) && same_bits(pl1, rl1), "P1 resident prefill mismatch");
  env.set("PT10_GPU_STATE_RESIDENT", "0");
  gpu_forward_hc(g, p, weights, {3}, pr, &ph2, &pl2);  // 同对象隐式物化后 sync 续跑
  CHECK(same_bits(ph2, rh2) && same_bits(pl2, rl2),
        "P1 resident->sync same-st mismatch");
  CHECK(same_state_bits(ref, pr), "P1 materialized state mismatch");
  std::printf("[synthetic] state-cache resident: P1 same-st resident->sync ok\n");

  // P2：resident A {1,2} -> resident B {9} -> resident A {3}：换对象不得串状态，且 A 状态不得丢失。
  env.set("PT10_GPU_STATE_RESIDENT", "0");
  GpuModelState a_ref, b_ref;
  init_synth_state(p, g, a_ref);
  init_synth_state(p, g, b_ref);
  std::vector<float> arh1, arl1, arh2, arl2, brh, brl;
  gpu_forward_hc(g, p, weights, {1, 2}, a_ref, &arh1, &arl1);
  gpu_forward_hc(g, p, weights, {3}, a_ref, &arh2, &arl2);
  gpu_forward_hc(g, p, weights, {9}, b_ref, &brh, &brl);
  env.set("PT10_GPU_STATE_RESIDENT", "1");
  GpuModelState sa, sb;
  init_synth_state(p, g, sa);
  init_synth_state(p, g, sb);
  std::vector<float> ah1, al1, bh, bl, ah2, al2;
  gpu_forward_hc(g, p, weights, {1, 2}, sa, &ah1, &al1);
  gpu_forward_hc(g, p, weights, {9}, sb, &bh, &bl);
  CHECK(same_bits(bh, brh) && same_bits(bl, brl),
        "resident different-state object reused stale device state");
  gpu_forward_hc(g, p, weights, {3}, sa, &ah2, &al2);
  CHECK(same_bits(ah2, arh2) && same_bits(al2, arl2),
        "resident old-owner state lost after other state object");
  gpu_state_cache_materialize(sa);
  CHECK(same_state_bits(a_ref, sa), "resident A state mismatch after B");
  std::printf("[synthetic] state-cache resident: P2 other-object isolation/continuation ok\n");

  // position 跳变：不得静默复用旧设备状态（应安全抛 Contract）。
  env.set("PT10_GPU_STATE_RESIDENT", "1");
  GpuModelState sj;
  init_synth_state(p, g, sj);
  std::vector<float> jh, jl;
  gpu_forward_hc(g, p, weights, {1, 2}, sj, &jh, &jl);
  sj.position = 5;  // 跳过 3 个 token，状态尺寸不匹配
  bool threw = false;
  try {
    std::vector<float> jh2, jl2;
    gpu_forward_hc(g, p, weights, {6}, sj, &jh2, &jl2);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "resident position jump did not fail safely");
  CHECK(sj.position == 5, "resident position jump changed position to %u", sj.position);
  std::printf("[synthetic] state-cache resident: switch/other-object/jump safety ok\n");
}

// ---------------------------------------------------------------------------
// 真实 bundle：GPU 整模跑 prompt {1,2,3}，对照 M2-1 golden（昂贵，opt-in）
// ---------------------------------------------------------------------------
std::string real_manifest_path() {
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
}

std::string real_ple_table_path() {
  if (const char* e = std::getenv("PT10_QWEN4_PLE_GGUF")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
         "Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf";
}

// ---------------------------------------------------------------------------
// 诊断：对比 CPU 与 GPU 整模的 final_hidden（1 token），定位发散。
// PT10_GPU_DIAG=1 时调用。
// ---------------------------------------------------------------------------
void diag_final_hidden(const arch::Profile& p, const GpuModelGeom& g, const WeightTable& w,
                       const std::vector<int>& tokens) {
  auto adapter = arch::create_adapter(p.kind);
  // 逐 token 对比：CPU 与 GPU 各自逐 token 喂入，每 token 后打 final_hidden，定位发散 token。
  CpuReferenceModel cpu_model(p, *adapter, w);
  Session cpu_st;
  cpu_model.reset(cpu_st);
  GpuModelState st;
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    std::vector<float> cpu_hidden(p.hidden, 0.0f), gpu_hidden(p.hidden, 0.0f);
    cpu_model.forward({tokens[t]}, cpu_st.position, cpu_st, &cpu_hidden, nullptr);
    ++cpu_st.position;
    gpu_forward_hc(g, p, w, {tokens[t]}, st, &gpu_hidden, nullptr);
    double max_abs = 0;
    for (std::size_t i = 0; i < p.hidden; ++i) {
      max_abs = std::max(max_abs, std::fabs((double)cpu_hidden[i] - gpu_hidden[i]));
    }
    std::printf("[diag] tok#%zu id=%d final_hidden max|cpu-gpu|=%.3e  cpu[0..2]= %.5f %.5f %.5f | gpu[0..2]= %.5f %.5f %.5f\n",
                t, tokens[t], max_abs, cpu_hidden[0], cpu_hidden[1], cpu_hidden[2],
                gpu_hidden[0], gpu_hidden[1], gpu_hidden[2]);
  }
}

// ---------------------------------------------------------------------------
// 诊断：HC read 对拍——同一输入 stack，CPU hyper_connection_read_cpu vs GPU gpu_hc_read。
// 定位 HC read 是否有 bug（mixed/inject 逐元素对比）。
// ---------------------------------------------------------------------------
void diag_hc_read(const arch::Profile& p, const GpuModelGeom& g, const WeightTable& w) {
  auto adapter = arch::create_adapter(p.kind);
  const std::string prefix = layer_prefix_of_layer(p, *adapter, 0, g.layer_full[0]);
  std::printf("[diag-hc] layer0 prefix=%s full_attn=%d\n", prefix.c_str(), (int)g.layer_full[0]);

  const Matrix* nm_p = w.find(layer_hc_name(prefix, "attn", "norm"));
  const Matrix* up_p = w.find(layer_hc_name(prefix, "attn", "up"));
  const Matrix* di_p = w.find(layer_hc_name(prefix, "attn", "down_inject"));
  if (!nm_p || !up_p || !di_p) {
    std::printf("[diag-hc] SKIP: HC attn 张量缺失\n");
    return;
  }
  const Matrix& nm = *nm_p;
  const Matrix& up = *up_p;
  const Matrix& di = *di_p;
  std::printf("[diag-hc] norm rows=%llu cols=%llu | up rows=%llu cols=%llu | di rows=%llu cols=%llu\n",
              (unsigned long long)nm.rows, (unsigned long long)nm.cols,
              (unsigned long long)up.rows, (unsigned long long)up.cols,
              (unsigned long long)di.rows, (unsigned long long)di.cols);

  // 输入 stack：确定性伪随机。
  std::vector<float> stack(g.hc_width);
  std::uint32_t seed = 401;
  for (std::size_t i = 0; i < g.hc_width; ++i) {
    seed = seed * 1664525u + 1013904223u;
    stack[i] = (static_cast<float>(seed >> 8) / 8388608.0f) - 1.0f;
  }

  // CPU 参考：hyper_connection_read_cpu。
  const float* norm_ptr = nm.row(0);
  const float* down_ptr = di.data.data();
  const float* inject_rows = di.data.data() + static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;
  std::vector<float> cpu_mixed(g.hidden), cpu_inject(g.hc_streams);
  hyper_connection_read_cpu(g.hc_streams, g.hidden, g.hc_lowrank, stack.data(), norm_ptr,
                            down_ptr, up.data.data(), inject_rows, g.eps, cpu_mixed, &cpu_inject);

  // GPU：H2D -> gpu_hc_read -> D2H。
  auto h2d = [](const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(float));
    cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
  };
  float* d_stack = h2d(stack);
  float* d_norm = h2d(nm.data);
  float* d_up = h2d(up.data);
  float* d_down = h2d(di.data);
  float* d_inject_rows = h2d(std::vector<float>(inject_rows, inject_rows + (std::size_t)g.hc_streams * g.hc_streams * g.hidden));
  float* d_mixed = h2d(std::vector<float>(g.hidden, 0.0f));
  float* d_inject = h2d(std::vector<float>(g.hc_streams, 0.0f));
  kernels::gpu_hc_read(d_stack, d_norm, d_up, d_down, d_inject_rows, g.hc_streams, g.hidden,
                       g.hc_lowrank, 1.0f, g.eps, d_mixed, d_inject);
  cudaDeviceSynchronize();
  std::vector<float> gpu_mixed(g.hidden), gpu_inject(g.hc_streams);
  cudaMemcpy(gpu_mixed.data(), d_mixed, g.hidden * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(gpu_inject.data(), d_inject, g.hc_streams * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_stack); cudaFree(d_norm); cudaFree(d_up); cudaFree(d_down);
  cudaFree(d_inject_rows); cudaFree(d_mixed); cudaFree(d_inject);

  double mixed_max = 0, inj_max = 0;
  for (std::size_t i = 0; i < g.hidden; ++i)
    mixed_max = std::max(mixed_max, std::fabs((double)cpu_mixed[i] - gpu_mixed[i]));
  for (std::size_t i = 0; i < g.hc_streams; ++i)
    inj_max = std::max(inj_max, std::fabs((double)cpu_inject[i] - gpu_inject[i]));
  std::printf("[diag-hc] mixed max|cpu-gpu|=%.3e  inject max|cpu-gpu|=%.3e\n", mixed_max, inj_max);
  std::printf("[diag-hc] cpu_mixed[0..3]= %.6f %.6f %.6f %.6f\n", cpu_mixed[0], cpu_mixed[1],
              cpu_mixed[2], cpu_mixed[3]);
  std::printf("[diag-hc] gpu_mixed[0..3]= %.6f %.6f %.6f %.6f\n", gpu_mixed[0], gpu_mixed[1],
              gpu_mixed[2], gpu_mixed[3]);
  std::printf("[diag-hc] eps=%.3e\n", g.eps);
}

/// M5-1：可选二进制 dump（PT10_REAL_DUMP=路径）：[u64 n_logits][float logits][u64 n_hidden][float hidden]。
void dump_real_vectors(const char* path, const std::vector<float>& logits,
                       const std::vector<float>& hidden) {
  if (path == nullptr || path[0] == '\0') return;
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::printf("[real] WARN: cannot open dump path %s\n", path);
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
  std::printf("[real] dumped logits(%llu)+hidden(%llu) to %s\n",
              static_cast<unsigned long long>(n1), static_cast<unsigned long long>(n2), path);
}

bool test_real_golden() {
  const std::string path = real_manifest_path();
  if (!std::filesystem::exists(path)) {
    std::printf("[real] SKIP: manifest not found: %s\n", path.c_str());
    return true;
  }
  if (!std::getenv("PT10_REAL_WEIGHTS")) {
    std::printf("[real] SKIP: PT10_REAL_WEIGHTS not set (real-bundle 整模对拍昂贵；set to 1)\n");
    return true;
  }

  std::printf("[real] manifest: %s\n", path.c_str());
  GgufWeightTable wt(path);
  const arch::Profile& p = wt.profile();
  const GpuModelGeom g = gpu_model_geom(p);
  std::printf("[real] kind=%s n_layers=%u hidden=%u vocab=%u hc=%u/%u\n", to_string(p.kind).c_str(),
              p.n_layers, p.hidden, p.vocab, p.hc_count, p.hc_lowrank);

  // 诊断模式：PT10_GPU_DIAG=1 时先跑 HC read 对拍 + 3-token final_hidden 对比，定位发散。
  if (std::getenv("PT10_GPU_DIAG")) {
    diag_hc_read(p, g, wt);
    diag_final_hidden(p, g, wt, {1, 2, 3});
  }

  // 前缀层数诊断（PT10_GPU_PREFIX=1,2,3,4）：逐 L 比较 GPU vs CpuReferenceModel 的 1-token
  // final_hidden，定位首个发散层（只用于排障，默认不跑）。
  if (const char* pfx = std::getenv("PT10_GPU_PREFIX")) {
    auto adapter = arch::create_adapter(p.kind);
    const char* tok_s = std::getenv("PT10_GPU_TOK");
    const int tok = tok_s ? std::atoi(tok_s) : 1;
    const char* ntok_s = std::getenv("PT10_GPU_NTOK");
    const int ntok = ntok_s ? std::atoi(ntok_s) : 1;
    std::vector<int> toks;
    for (int i = 0; i < ntok; ++i) toks.push_back(tok + i);
    std::size_t pos = 0;
    const std::string s_pfx(pfx);
    while (pos < s_pfx.size()) {
      std::size_t comma = s_pfx.find(',', pos);
      if (comma == std::string::npos) comma = s_pfx.size();
      const std::uint32_t L = (std::uint32_t)std::atoi(s_pfx.substr(pos, comma - pos).c_str());
      pos = comma + 1;
      if (L == 0 || L > p.n_layers) continue;
      arch::Profile p2 = p;
      p2.n_layers = L;
      p2.layer_kinds.resize(L);
      p2.layer_has_ple.resize(L);
      // M4-5：PT10_GPU_PLE=1 时 CPU 参考也启用 PLE 钩子（同权重/同表），与 GPU(PLE) 对拍。
      const bool ple_mode = env_flag_on("PT10_GPU_PLE");
      std::unique_ptr<pt10::ple::PleTable> prefix_ple_table;
      std::unique_ptr<GgufPleWeightsWrapper> prefix_ple_weights;
      const WeightTable* cpu_weights = &wt;
      const pt10::ple::PleTable* cpu_ple = nullptr;
      if (ple_mode) {
        const std::string ple_path = real_ple_table_path();
        std::error_code pec;
        if (!std::filesystem::exists(ple_path, pec)) {
          std::printf("[prefix-ple] SKIP: PLE table not found: %s\n", ple_path.c_str());
          continue;
        }
        prefix_ple_table =
            std::make_unique<pt10::ple::PleTable>(pt10::ple::PleTable::open_mmap(ple_path));
        CHECK(prefix_ple_table->valid(), "prefix PLE table open");
        prefix_ple_weights = std::make_unique<GgufPleWeightsWrapper>(wt, p, *adapter);
        cpu_weights = prefix_ple_weights.get();
        cpu_ple = prefix_ple_table.get();
      }
      CpuReferenceModel cpu(p2, *adapter, *cpu_weights, cpu_ple);
      Session cs;
      cpu.reset(cs);
      std::vector<float> cpu_h, cpu_l;
      cpu.forward(toks, 0, cs, &cpu_h, &cpu_l);
      const GpuModelGeom g2 = gpu_model_geom(p2);
      GpuModelState gs;
      gs.reset(L);
      for (std::uint32_t l = 0; l < L; ++l) {
        if (!g2.layer_full[l]) {
          gs.gdn[l].conv_hist.assign((std::size_t)(g2.conv_k - 1) * g2.conv_ch, 0.0f);
          gs.gdn[l].ssm.assign((std::size_t)g2.gdn_v_heads * g2.gdn_hd_v * g2.gdn_hd_k, 0.0f);
        }
      }
      std::vector<float> gpu_h, gpu_l;
      if (std::getenv("PT10_GPU_SEPARATE") && toks.size() > 1) {
        for (std::size_t ti = 0; ti + 1 < toks.size(); ++ti) {
          gpu_forward_hc(g2, p2, wt, {toks[ti]}, gs, nullptr, nullptr);
        }
        gpu_forward_hc(g2, p2, wt, {toks.back()}, gs, &gpu_h, &gpu_l);
      } else {
        gpu_forward_hc(g2, p2, wt, toks, gs, &gpu_h, &gpu_l);
      }
      double mx = 0, cpu_max = 0, gpu_max = 0;
      double csum = 0, gsum = 0;
      for (std::uint32_t i = 0; i < p.hidden; ++i) {
        mx = std::max(mx, std::fabs((double)cpu_h[i] - gpu_h[i]));
        cpu_max = std::max(cpu_max, (double)std::fabs(cpu_h[i]));
        gpu_max = std::max(gpu_max, (double)std::fabs(gpu_h[i]));
        csum += cpu_h[i];
        gsum += gpu_h[i];
      }
      std::printf("[prefix] L=%u tok=%d ntok=%d hidden max|cpu-gpu|=%.4e | cpu mean=%.5f max=%.4f | gpu mean=%.5f max=%.4f\n",
                  L, tok, (int)toks.size(), mx, csum / p.hidden, cpu_max, gsum / p.hidden, gpu_max);
      if (ple_mode) {
        bool ple_ngram_eq = false;
        if (!gs.ple.layers.empty() && !cs.ple.layers.empty()) {
          ple_ngram_eq = gs.ple.layers[0].ngram_previous == cs.ple.layers[0].ngram_previous;
        }
        const double ple_tol = 2e-3;
        std::printf("[prefix-ple] L=%u tok=%d ntok=%d hidden max|cpu-gpu|=%.4e tol=%.1e "
                    "cpu_ple_history=%zu gpu_ple_history=%zu ngram_eq=%d\n",
                    L, tok, (int)toks.size(), mx, ple_tol,
                    cs.ple.layers.empty() ? 0 : cs.ple.layers[0].history.size(),
                    gs.ple.layers.empty() ? 0 : gs.ple.layers[0].history.size(),
                    ple_ngram_eq ? 1 : 0);
        CHECK(mx <= ple_tol, "prefix PLE L=%u hidden max|cpu-gpu|=%.4e > %.1e", L, mx,
              ple_tol);
        CHECK(ple_ngram_eq, "prefix PLE L=%u ngram context mismatch", L);
      }
      std::fflush(stdout);
    }
    return false;
  }

  // M2-1 golden（prompt {1,2,3}，最后 token 的 logits；2026-12-17 记录）。
  const std::vector<std::size_t> golden_top10 = {4960, 25,   4406, 535,
                                                 77340, 6964, 2879, 39381,
                                                 35760, 14964};
  const double golden_min = -14.3417, golden_max = 22.7628, golden_mean = -1.51982;

  // GPU 整模前向（逐层流式）。
  // M4-5：PT10_GPU_PLE=1 时走 PLE 模式基线（不套用无 PLE 的 golden 断言；记录新基线）。
  if (env_flag_on("PT10_GPU_PLE")) {
    std::printf("[real-ple] PT10_GPU_PLE=1: GPU 40 层 3-token PLE 模式基线\n");
    GpuModelState st;
    st.reset(p.n_layers);
    for (std::uint32_t l = 0; l < p.n_layers; ++l) {
      if (!g.layer_full[l]) {
        st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
        st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
      }
    }
    std::vector<float> hidden(p.hidden, 0.0f);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    gpu_forward_hc(g, p, wt, {1, 2, 3}, st, &hidden, &logits);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[real-ple] GPU 40 层 3-token (PLE): %.1f ms\n", ms);
    CHECK(logits.size() == p.vocab, "[ple] logits size %zu != vocab %u", logits.size(), p.vocab);
    int nan_cnt = 0, inf_cnt = 0;
    double lmin = 1e30, lmax = -1e30, lsum = 0;
    for (float v : logits) {
      if (std::isnan(v)) ++nan_cnt;
      if (std::isinf(v)) ++inf_cnt;
      lmin = std::min(lmin, static_cast<double>(v));
      lmax = std::max(lmax, static_cast<double>(v));
      lsum += v;
    }
    const double lmean = lsum / logits.size();
    std::printf("[real-ple] logits: nan=%d inf=%d min=%.4f max=%.4f mean=%.5f\n", nan_cnt,
                inf_cnt, lmin, lmax, lmean);
    CHECK(nan_cnt == 0 && inf_cnt == 0, "[ple] logits nan=%d inf=%d", nan_cnt, inf_cnt);
    CHECK(std::isfinite(lmin) && std::isfinite(lmax) && std::isfinite(lmean),
          "[ple] logits min/max/mean non-finite");
    CHECK(std::fabs(lmean) < 10.0 && lmax < 1000.0 && lmin > -1000.0,
          "[ple] logits stats implausible min=%.4f max=%.4f mean=%.5f", lmin, lmax, lmean);
    double hsum = 0, hmax = 0;
    for (float v : hidden) {
      hsum += v;
      hmax = std::max(hmax, static_cast<double>(std::fabs(v)));
    }
    std::printf("[real-ple] hidden: mean=%.5f max|.|=%.4f\n", hsum / hidden.size(), hmax);
    const auto ple_top = top_k(logits, 10);
    std::printf("[real-ple] top-10: ");
    for (std::size_t i : ple_top) std::printf("%zu ", i);
    std::printf("\n[real-ple] top-1=%zu\n", ple_top[0]);
    CHECK(st.ple.initialized && st.ple.layers.size() == 1, "[ple] state not initialized");
    if (st.ple.layers.size() == 1) {
      const auto& ps = st.ple.layers[0];
      std::printf("[real-ple] PLE state: ngram_prev=[%d,%d] history=%zu (%zu B)\n",
                  ps.ngram_previous.size() > 0 ? ps.ngram_previous[0] : -1,
                  ps.ngram_previous.size() > 1 ? ps.ngram_previous[1] : -1,
                  ps.history.size(), ps.history.size() * sizeof(float));
      CHECK(ps.ngram_previous == std::vector<std::int32_t>({3, 2}),
            "[ple] ngram context after {1,2,3} mismatch");
      CHECK(ps.history.size() == (std::size_t)(p.ple.conv_kernel - 1) * 3 * g.hc_width,
            "[ple] history size %zu mismatch", ps.history.size());
    }
    if (const char* dump_path = std::getenv("PT10_REAL_DUMP")) {
      dump_real_vectors(dump_path, logits, hidden);
    }
    if (std::getenv("PT10_REAL_DECODE_STEP")) {
      std::vector<float> h2, l2;
      auto t2 = std::chrono::steady_clock::now();
      gpu_forward_hc(g, p, wt, {4960}, st, &h2, &l2);
      auto t3 = std::chrono::steady_clock::now();
      const double ms2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
      int nan2 = 0, inf2 = 0;
      for (float v : l2) {
        if (std::isnan(v)) ++nan2;
        if (std::isinf(v)) ++inf2;
      }
      std::printf("[real-ple] decode step token=4960: %.1f ms pos=%u logits[%zu] nan=%d inf=%d "
                  "logits[4960]=%.4f\n",
                  ms2, st.position, l2.size(), nan2, inf2,
                  l2.size() > 4960 ? l2[4960] : 0.0f);
      CHECK(st.position == 4, "[ple] decode step position %u != 4", st.position);
      CHECK(l2.size() == p.vocab, "[ple] decode step logits size %zu != vocab %u", l2.size(),
            p.vocab);
      CHECK(nan2 == 0 && inf2 == 0, "[ple] decode step logits nan=%d inf=%d", nan2, inf2);
      if (st.ple.layers.size() == 1) {
        CHECK(st.ple.layers[0].ngram_previous == std::vector<std::int32_t>({4960, 3}),
              "[ple] ngram context after decode step mismatch");
      }
    }
    return false;
  }

  // GPU 整模前向（逐层流式）。
  GpuModelState st;
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }
  std::vector<float> hidden(p.hidden, 0.0f);
  std::vector<float> logits;
  auto t0 = std::chrono::steady_clock::now();
  gpu_forward_hc(g, p, wt, {1, 2, 3}, st, &hidden, &logits);
  auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("[real] GPU 整模型 40 层 3-token: %.1f ms\n", ms);

  // logits 统计 + 有限性。
  CHECK(logits.size() == p.vocab, "logits size %zu != vocab %u", logits.size(), p.vocab);
  int nan_cnt = 0, inf_cnt = 0;
  double lmin = 1e30, lmax = -1e30, lsum = 0;
  for (float v : logits) {
    if (std::isnan(v)) ++nan_cnt;
    if (std::isinf(v)) ++inf_cnt;
    lmin = std::min(lmin, static_cast<double>(v));
    lmax = std::max(lmax, static_cast<double>(v));
    lsum += v;
  }
  const double lmean = lsum / logits.size();
  std::printf("[real] logits: nan=%d inf=%d min=%.4f max=%.4f mean=%.5f\n", nan_cnt, inf_cnt,
              lmin, lmax, lmean);
  CHECK(nan_cnt == 0, "logits 含 %d 个 nan", nan_cnt);
  CHECK(inf_cnt == 0, "logits 含 %d 个 inf", inf_cnt);
  // M4-2：golden 统计量入容差门（M2-1 golden: min=-14.3417 max=22.7628 mean=-1.51982）。
  // 实测 M3 GPU: min=-14.3413 max=22.7589 mean=-1.51971（差 <=3.9e-3 / 1.1e-4）。
  CHECK(std::fabs(lmin - golden_min) <= 0.05, "logits min %.4f vs golden %.4f", lmin,
        golden_min);
  CHECK(std::fabs(lmax - golden_max) <= 0.05, "logits max %.4f vs golden %.4f", lmax,
        golden_max);
  CHECK(std::fabs(lmean - golden_mean) <= 5e-3, "logits mean %.5f vs golden %.5f", lmean,
        golden_mean);

  // hidden 统计（对照 golden hidden mean=-0.0757 max=21.24）。
  double hsum = 0, hmax = 0;
  for (float v : hidden) {
    hsum += v;
    hmax = std::max(hmax, static_cast<double>(std::fabs(v)));
  }
  std::printf("[real] hidden: mean=%.5f max|.|=%.4f\n", hsum / hidden.size(), hmax);

  // top-10 + 与 golden 对比。
  const auto gpu_top = top_k(logits, 10);
  std::printf("[real] GPU top-10: ");
  for (std::size_t i : gpu_top) std::printf("%zu ", i);
  std::printf("\n[real] golden top-10: ");
  for (std::size_t i : golden_top10) std::printf("%zu ", i);
  std::printf("\n");

  // top-1 一致性。
  CHECK(gpu_top[0] == golden_top10[0], "top-1 mismatch: gpu=%zu golden=%zu", gpu_top[0],
        golden_top10[0]);

  // top-10 集合 overlap（golden 是 M2-1 CPU 参考的 top-10；GPU 正确实现应高度一致）。
  int overlap = 0;
  for (std::size_t i : gpu_top) {
    for (std::size_t j : golden_top10) {
      if (i == j) ++overlap;
    }
  }
  std::printf("[real] top-10 overlap with golden: %d/10\n", overlap);
  // 实测（2026-12-18，单卡 T4）：logits min=-14.3415 max=22.7579 mean=-1.51974，
  // top-10 与 M2-1 golden 逐项一致（overlap 10/10）。留宽松门槛防回归（数值抖动允许 1 位错位）。
  CHECK(overlap >= 9, "top-10 overlap with golden 过低: %d/10", overlap);

  // golden top-10 元素在 GPU logits 上的值 vs golden 量级（abs diff 参考）。
  // golden 只记录了 token id 与 min/max/mean，未记录每 token 的 logit 值，故这里只报
  // GPU 侧 golden top-10 token 的 logit 值，供人工核对量级。
  std::printf("[real] GPU logits @ golden top-10 tokens:\n");
  for (std::size_t t : golden_top10) {
    std::printf("  token %zu: logit=%.4f\n", t, logits[t]);
  }

  // 注：多步 greedy 生成循环已移除（看板 M-40 测试纪律：重型/多步门停掉；
  // 本测试只保留一次整模前向 vs golden，以及默认的合成结构验证）。
  // M4-2：可选的第二步 decode（PT10_REAL_DECODE_STEP=1）合并在唯一一次真实运行里，
  // 验证跨调用状态缓存 + lm_head 缓存命中；默认关闭以免影响单次 3-token 墙钟口径。
  // M7-2：跨运行逐位对比用（cache 开/关/小预算轮）—— 对 prompt 输出做 FNV-1a 64 位哈希。
  auto vec_hash64 = [](const std::vector<float>& v) {
    std::uint64_t h = 1469598103934665603ull;
    for (float f : v) {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, sizeof(u));
      h ^= static_cast<std::uint64_t>(u);
      h *= 1099511628211ull;
    }
    return h;
  };
  std::printf("[real] prompt hashes: logits=%016llx hidden=%016llx\n",
              static_cast<unsigned long long>(vec_hash64(logits)),
              static_cast<unsigned long long>(vec_hash64(hidden)));
  if (const char* dump_path = std::getenv("PT10_REAL_DUMP")) {
    dump_real_vectors(dump_path, logits, hidden);
  }
  // M4-2 的第二步 decode（PT10_REAL_DECODE_STEP=1 单步）；M7-2 支持多步：
  // PT10_REAL_DECODE_STEPS=N 连续 N 个 greedy decode token（第一步 token 仍为 4960），
  // 每步打印墙钟/位置/argmax/logits 哈希，用于 cache 开/关/小预算的同流程对比。
  int decode_steps = 0;
  if (const char* e = std::getenv("PT10_REAL_DECODE_STEPS")) {
    decode_steps = std::atoi(e);
  } else if (std::getenv("PT10_REAL_DECODE_STEP")) {
    decode_steps = 1;
  }
  if (decode_steps > 0) {
    int next_token = 4960;
    double decode_total_ms = 0.0;
    for (int s = 0; s < decode_steps; ++s) {
      std::vector<float> h2, l2;
      auto t2 = std::chrono::steady_clock::now();
      gpu_forward_hc(g, p, wt, {next_token}, st, &h2, &l2);
      auto t3 = std::chrono::steady_clock::now();
      const double ms2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
      decode_total_ms += ms2;
      int nan2 = 0, inf2 = 0;
      for (float v : l2) {
        if (std::isnan(v)) ++nan2;
        if (std::isinf(v)) ++inf2;
      }
      const std::size_t argmax = l2.empty() ? 0 : top_k(l2, 1)[0];
      double lsum2 = 0.0;
      for (float v : l2) lsum2 += v;
      std::printf("[real] decode step %d/%d token=%d: %.1f ms pos=%u argmax=%zu "
                  "logit[argmax]=%.4f logits[%zu] nan=%d inf=%d logits[4960]=%.4f sum=%.4f "
                  "logits_hash=%016llx hidden_hash=%016llx\n",
                  s + 1, decode_steps, next_token, ms2, st.position, argmax,
                  l2.size() > argmax ? l2[argmax] : 0.0f, l2.size(), nan2, inf2,
                  l2.size() > 4960 ? l2[4960] : 0.0f, lsum2,
                  static_cast<unsigned long long>(vec_hash64(l2)),
                  static_cast<unsigned long long>(vec_hash64(h2)));
      CHECK(st.position == 3u + static_cast<std::uint32_t>(s) + 1u,
            "decode step %d position %u != %u", s + 1, st.position, 4u + static_cast<unsigned>(s));
      CHECK(l2.size() == p.vocab, "decode step %d logits size %zu != vocab %u", s + 1, l2.size(),
            p.vocab);
      CHECK(nan2 == 0 && inf2 == 0, "decode step %d logits nan=%d inf=%d", s + 1, nan2, inf2);
      next_token = static_cast<int>(argmax);
    }
    std::printf("[real] decode total: %d steps %.1f ms\n", decode_steps, decode_total_ms);
  }
  // M8-5（T-44）：可选真实小序列 batch on/off 逐位对拍（PT10_REAL_BATCH_CMP_NT=N；N>=8 时
  // 强制 batch=1 真正进入批处理）。默认不执行，不影响 golden 单次 3-token 墙钟口径。
  if (const char* cmp_e = std::getenv("PT10_REAL_BATCH_CMP_NT")) {
    const int nt = std::atoi(cmp_e);
    if (nt > 0) {
      std::vector<int> tc;
      tc.reserve(static_cast<std::size_t>(nt));
      for (int i = 0; i < nt; ++i) tc.push_back(1 + i);
      auto fresh = [&]() {
        GpuModelState s;
        s.reset(p.n_layers);
        for (std::uint32_t l = 0; l < p.n_layers; ++l) {
          if (!g.layer_full[l]) {
            s.gdn[l].conv_hist.assign((std::size_t)(g.conv_k - 1) * g.conv_ch, 0.0f);
            s.gdn[l].ssm.assign((std::size_t)g.gdn_v_heads * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
          }
        }
        return s;
      };
      GpuModelState s0 = fresh();
      std::vector<float> h0b, l0b;
      setenv("PT10_GPU_MOE_BATCH", "0", 1);
      auto ta = std::chrono::steady_clock::now();
      gpu_forward_hc(g, p, wt, tc, s0, &h0b, &l0b);
      auto tb = std::chrono::steady_clock::now();
      setenv("PT10_GPU_MOE_BATCH", "1", 1);
      gpu_moe_batch_reset_stats();
      GpuModelState s1 = fresh();
      std::vector<float> h1b, l1b;
      auto tcc = std::chrono::steady_clock::now();
      gpu_forward_hc(g, p, wt, tc, s1, &h1b, &l1b);
      auto td = std::chrono::steady_clock::now();
      unsetenv("PT10_GPU_MOE_BATCH");
      const double dl = max_abs_diff(l0b, l1b), dh = max_abs_diff(h0b, h1b);
      const GpuMoeBatchInfo bi = gpu_moe_batch_info();
      std::printf("[real-batch-cmp] ntok=%d force0=%.1f ms force1=%.1f ms diff logits=%.3e "
                  "hidden=%.3e batch_layers=%llu batch_tokens=%llu route_syncs=%llu old=%llu "
                  "hashes0=%016llx/%016llx hashes1=%016llx/%016llx\n",
                  nt, std::chrono::duration<double, std::milli>(tb - ta).count(),
                  std::chrono::duration<double, std::milli>(td - tcc).count(), dl, dh,
                  (unsigned long long)bi.batch_layers, (unsigned long long)bi.batch_tokens,
                  (unsigned long long)bi.route_syncs, (unsigned long long)bi.old_route_syncs,
                  (unsigned long long)vec_hash64(l0b), (unsigned long long)vec_hash64(h0b),
                  (unsigned long long)vec_hash64(l1b), (unsigned long long)vec_hash64(h1b));
      CHECK(dl == 0.0 && dh == 0.0,
            "[real-batch-cmp] ntok=%d batch vs old diverge: logits=%.3e hidden=%.3e", nt, dl, dh);
      const std::uint64_t exp_layers =
          static_cast<std::uint64_t>(nt >= 8 ? p.n_layers : 0u);
      CHECK(bi.batch_layers == exp_layers,
            "[real-batch-cmp] batch_layers=%llu expected=%llu for ntok=%d",
            (unsigned long long)bi.batch_layers, (unsigned long long)exp_layers, nt);
      CHECK(s1.position == static_cast<std::uint32_t>(nt),
            "[real-batch-cmp] position=%u", s1.position);
    }
  }
  return false;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  test_synthetic_structure();
  test_synthetic_multistep();
  test_synthetic_ple();
  test_synthetic_weight_cache();
  test_synthetic_expert_cache();
  test_synthetic_moe_batch();
  test_synthetic_moe_batch_async();
  test_synthetic_prefill_batch();
  test_synthetic_full_attn_batch_integration();
  test_synthetic_qsa_sparse();
  test_synthetic_dense_ffn();
  test_synthetic_state_cache_edges();
  test_synthetic_state_cache_resident();
  const bool skipped = test_real_golden();
  std::printf("test_gpu_model: %d failed\n", g_fail);
  if (skipped && g_fail == 0) return 77;  // bundle 缺失/env 未设 → SKIP
  return g_fail == 0 ? 0 : 1;
}