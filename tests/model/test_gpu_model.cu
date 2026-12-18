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

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/types.hpp"

#include "gpu_model.hpp"
#include "model.hpp"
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

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return m;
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

// ---------------------------------------------------------------------------
// 真实 bundle：GPU 整模跑 prompt {1,2,3}，对照 M2-1 golden（昂贵，opt-in）
// ---------------------------------------------------------------------------
std::string real_manifest_path() {
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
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
      CpuReferenceModel cpu(p2, *adapter, wt);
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
    std::printf("[real] decode step token=4960: %.1f ms pos=%u logits[%zu] nan=%d inf=%d\n", ms2,
                st.position, l2.size(), nan2, inf2);
    CHECK(st.position == 4, "decode step position %u != 4", st.position);
    CHECK(l2.size() == p.vocab, "decode step logits size %zu != vocab %u", l2.size(), p.vocab);
    CHECK(nan2 == 0 && inf2 == 0, "decode step logits nan=%d inf=%d", nan2, inf2);
  }
  return false;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  test_synthetic_structure();
  test_synthetic_multistep();
  test_synthetic_qsa_sparse();
  test_synthetic_dense_ffn();
  test_synthetic_state_cache_edges();
  const bool skipped = test_real_golden();
  std::printf("test_gpu_model: %d failed\n", g_fail);
  if (skipped && g_fail == 0) return 77;  // bundle 缺失/env 未设 → SKIP
  return g_fail == 0 ? 0 : 1;
}