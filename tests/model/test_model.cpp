// SPDX-License-Identifier: Apache-2.0
// tests/model：CPU 参考前向单测。
// 覆盖：算子手算对拍（RMSNorm / partial RoPE / L2 norm / softplus）、MoE 路由（top-k/分组/重归一）、
// QSA indexer block 选择、合成权重确定性、HC 拒绝、完整 decoder block 前向确定性/增量等价、
// MoE 与 Dense 同一代码路径断言、数值门 compare_cpu_vs_gpu 行为。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "model.hpp"
#include "numerical_gate.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                              \
    } else {                                                                     \
      ++g_checks;                                                                \
    }                                                                            \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                              \
  do {                                                                                     \
    const double va = static_cast<double>(a);                                              \
    const double vb = static_cast<double>(b);                                              \
    if (!(std::fabs(va - vb) <= (tol))) {                                                  \
      std::fprintf(stderr, "FAIL %s:%d: |%.9g - %.9g| = %.3g > %.3g\n", __FILE__,          \
                   __LINE__, va, vb, std::fabs(va - vb), static_cast<double>(tol));        \
      ++g_failures;                                                                        \
    } else {                                                                               \
      ++g_checks;                                                                          \
    }                                                                                      \
  } while (0)

using namespace pt10;
using namespace pt10::model;

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

// -------------------- 低层算子 --------------------
void test_low_level_ops() {
  CHECK_NEAR(sigmoid_cpu(0.0f), 0.5, 1e-7);
  CHECK_NEAR(sigmoid_cpu(2.0f), 1.0 / (1.0 + std::exp(-2.0)), 1e-7);
  CHECK_NEAR(silu_cpu(0.0f), 0.0, 1e-9);
  CHECK_NEAR(silu_cpu(1.0f), 1.0 * sigmoid_cpu(1.0f), 1e-7);
  CHECK_NEAR(softplus_cpu(0.0f), std::log(2.0), 1e-6);
  CHECK_NEAR(softplus_cpu(30.0f), 30.0, 1e-6);  // 稳定阈值分支

  // RMSNorm 手算：x=[1,2,3,4], mean(x^2)=7.5, eps=0 -> inv=1/sqrt(7.5)
  {
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float y[4] = {};
    rmsnorm_cpu(x, w, 4, 0.0f, y);
    const double inv = 1.0 / std::sqrt(7.5);
    CHECK_NEAR(y[0], 1.0 * inv, 1e-6);
    CHECK_NEAR(y[1], 2.0 * inv, 1e-6);
    CHECK_NEAR(y[2], 3.0 * inv, 1e-6);
    CHECK_NEAR(y[3], 4.0 * inv, 1e-6);
    // weight 生效（单位增益写法：直接乘）
    const float w2[4] = {2.0f, 0.5f, 1.0f, 3.0f};
    float y2[4] = {};
    rmsnorm_cpu(x, w2, 4, 0.0f, y2);
    CHECK_NEAR(y2[0], 1.0 * inv * 2.0, 1e-6);
    CHECK_NEAR(y2[1], 2.0 * inv * 0.5, 1e-6);
    // eps 生效
    float y3[4] = {};
    rmsnorm_cpu(x, nullptr, 4, 1.0f, y3);
    const double inv_eps = 1.0 / std::sqrt(7.5 + 1.0);
    CHECK_NEAR(y3[3], 4.0 * inv_eps, 1e-6);
  }

  // partial RoPE（split-half NeoX，只转前 4 维，theta=1e8，位置=1）
  {
    float head[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const float before[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    rope_partial_neox_cpu(head, 8, 4, 1.0e8f, 1);
    // j=0: theta^0 = 1 -> angle=1
    const double c0 = std::cos(1.0), s0 = std::sin(1.0);
    CHECK_NEAR(head[0], 1.0 * c0 - 3.0 * s0, 1e-5);
    CHECK_NEAR(head[2], 3.0 * c0 + 1.0 * s0, 1e-5);
    // j=1: exponent=2*1/4=0.5 -> theta^-0.5 = 1e-4, angle=1e-4
    const double inv1 = 1.0 / std::pow(1.0e8, 0.5);
    const double c1 = std::cos(inv1), s1 = std::sin(inv1);
    CHECK_NEAR(head[1], 2.0 * c1 - 4.0 * s1, 1e-5);
    CHECK_NEAR(head[3], 4.0 * c1 + 2.0 * s1, 1e-5);
    // 旋转宽度之外的通道不变
    for (int i = 4; i < 8; ++i) CHECK(head[i] == before[i]);
    // 每对通道范数保持
    CHECK_NEAR(head[0] * head[0] + head[2] * head[2], 1.0 + 9.0, 1e-5);
    CHECK_NEAR(head[1] * head[1] + head[3] * head[3], 4.0 + 16.0, 1e-5);
    // 位置 0 时旋转是恒等
    float h0[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    rope_partial_neox_cpu(h0, 8, 4, 1.0e8f, 0);
    CHECK_NEAR(h0[0], 1.0, 1e-6);
    CHECK_NEAR(h0[2], 3.0, 1e-6);
  }

  // L2 norm * scale
  {
    float v[2] = {3.0f, 4.0f};
    l2norm_scaled_cpu(v, 2, 0.0f, 1.0f);
    CHECK_NEAR(v[0], 0.6, 1e-6);
    CHECK_NEAR(v[1], 0.8, 1e-6);
    float v2[2] = {3.0f, 4.0f};
    l2norm_scaled_cpu(v2, 2, 0.0f, 0.5f);
    CHECK_NEAR(v2[0], 0.3, 1e-6);
    CHECK_NEAR(v2[1], 0.4, 1e-6);
  }

  // provisional compress ratio 固定为 4（真实 attention.compress_ratios=4，M-40 裁决）
  {
    arch::AttentionDesc a;
    a.qsa_index_heads = 4;
    a.qsa_index_rope_dim = 128;
    CHECK(Provisional::qsa_index_compress_ratio(a) == 4);
    a.qsa_index_rope_dim = 160;
    CHECK(Provisional::qsa_index_compress_ratio(a) == 4);
    CHECK(Provisional::qsa_index_compress_ratio(a) == 4);  // 不随 head 数变化
    arch::AttentionDesc empty;
    CHECK(Provisional::qsa_index_compress_ratio(empty) == 4);
  }
}

// -------------------- MoE 路由 --------------------
void test_moe_route() {
  arch::MoeDesc moe;
  moe.n_experts = 8;
  moe.experts_per_token = 2;
  moe.renormalize = true;
  moe.score_function = "softmax";

  // 均匀 logits：平局取低索引 0,1，权重归一 0.5/0.5
  {
    std::vector<float> logits(8, 0.0f);
    const auto route = compute_moe_route(moe, logits);
    CHECK(route.size() == 2);
    CHECK(route[0].expert == 0);
    CHECK(route[1].expert == 1);
    CHECK_NEAR(route[0].weight, 0.5, 1e-6);
    CHECK_NEAR(route[1].weight, 0.5, 1e-6);
  }
  // 一个主导 logit：选中该专家且权重大
  {
    std::vector<float> logits(8, 0.0f);
    logits[3] = 5.0f;
    const auto route = compute_moe_route(moe, logits);
    CHECK(route.size() == 2);
    CHECK(route[0].expert == 3);
    CHECK(route[0].weight > 0.9f);
    CHECK_NEAR(route[0].weight + route[1].weight, 1.0, 1e-5);
  }
  // renormalize=false：权重是原始 softmax 概率，和 < 1
  {
    arch::MoeDesc m2 = moe;
    m2.renormalize = false;
    std::vector<float> logits = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto route = compute_moe_route(m2, logits);
    CHECK(route.size() == 2);
    CHECK_NEAR(route[0].weight, 0.125, 1e-6);
    CHECK_NEAR(route[1].weight, 0.125, 1e-6);
  }
  // 分组约束：n_group=2 (每组 4)，topk_group=1 -> 只能选到组 1 的专家
  {
    arch::MoeDesc m3 = moe;
    m3.n_group = 2;
    m3.topk_group = 1;
    m3.experts_per_token = 2;
    std::vector<float> logits = {0.1f, 0.2f, 0.3f, 0.4f, -1.0f, 5.0f, 4.0f, -1.0f};
    const auto route = compute_moe_route(m3, logits);
    CHECK(route.size() == 2);
    for (const auto& entry : route) CHECK(entry.expert >= 4);
    CHECK(route[0].expert == 5);
    CHECK(route[1].expert == 6);
    CHECK_NEAR(route[0].weight + route[1].weight, 1.0, 1e-5);
  }
  // 无 group 键（n_group=0/topk_group=0，真实 bundle 口径）：不做分组，直接按 logits 取 top-k
  {
    arch::MoeDesc m0 = moe;
    m0.n_group = 0;
    m0.topk_group = 0;
    m0.experts_per_token = 2;
    // 组 0 分数很低、组 1 很高：无分组时 top2 应该可以跨组任意选
    std::vector<float> logits = {5.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto route = compute_moe_route(m0, logits);
    CHECK(route.size() == 2);
    CHECK(route[0].expert == 0);
    CHECK(route[1].expert == 1);
  }
  // sigmoid score function
  {
    arch::MoeDesc m4 = moe;
    m4.score_function = "sigmoid";
    m4.n_experts = 4;
    m4.experts_per_token = 2;
    std::vector<float> logits = {0.0f, 1.0f, -5.0f, 2.0f};
    const auto route = compute_moe_route(m4, logits);
    CHECK(route.size() == 2);
    CHECK(route[0].expert == 3);
    CHECK(route[1].expert == 1);
    const double s3 = 1.0 / (1.0 + std::exp(-2.0));
    const double s1 = 1.0 / (1.0 + std::exp(-1.0));
    CHECK_NEAR(route[0].weight, s3 / (s3 + s1), 1e-5);
    CHECK_NEAR(route[0].weight + route[1].weight, 1.0, 1e-5);
  }
}

// -------------------- QSA indexer block 选择 --------------------
void test_indexer_blocks() {
  const std::uint32_t heads = 2, dim = 4, compress = 4;
  const std::uint32_t n_pos = 40, center = 39;  // 10 个 block
  std::vector<float> k(static_cast<std::size_t>(n_pos) * dim, 0.0f);
  // 让 block 2（位置 8..11）与 q 的点积最大
  std::vector<float> q(static_cast<std::size_t>(heads) * dim, 0.0f);
  for (std::uint32_t h = 0; h < heads; ++h) q[h * dim + 0] = 1.0f;
  for (std::uint32_t pos = 8; pos < 12; ++pos) k[pos * dim + 0] = 10.0f;
  for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
    if (pos >= 8 && pos < 12) continue;
    k[pos * dim + 0] = 0.5f;
  }
  const auto selected = select_indexer_blocks(q, k.data(), n_pos, center, heads, dim, compress, 3);
  CHECK(selected.size() == 3);
  CHECK(std::find(selected.begin(), selected.end(), 2) != selected.end());
  CHECK(std::find(selected.begin(), selected.end(), center / compress) != selected.end());
  CHECK(std::is_sorted(selected.begin(), selected.end()));
  for (std::uint32_t b : selected) CHECK(b * compress <= center);

  // budget=1：只保留 center 所在 block
  const auto one = select_indexer_blocks(q, k.data(), n_pos, center, heads, dim, compress, 1);
  CHECK(one.size() == 1);
  CHECK(one[0] == center / compress);

  // budget 大于候选数：全部候选（center 之前）被选中，不会超过 center block
  const auto many = select_indexer_blocks(q, k.data(), n_pos, center, heads, dim, compress, 100);
  CHECK(many.size() == center / compress + 1);
}

// 固定 seed 的确定性黄金值（第一次远程运行输出后填回；0 表示尚未填）
const double kGoldenMoeWeightedSum = 0.615378519;
const double kGoldenDenseWeightedSum = 2.852385617;
const double kGoldenHcWeightedSum = 46.527299240;

double weighted_sum(const std::vector<float>& logits) {
  double s = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    s += static_cast<double>(logits[i]) * static_cast<double>(i + 1);
  }
  return s;
}

// 隐藏包含某子串的张量的权重表（用于断言缺失 HC 张量时不会静默回落单流）。
class HidingWeightTable final : public WeightTable {
 public:
  HidingWeightTable(const WeightTable& inner, std::string hidden_sub)
      : inner_(inner), hidden_(std::move(hidden_sub)) {}
  const Matrix* find(std::string_view name) const override {
    if (name.find(hidden_) != std::string_view::npos) return nullptr;
    return inner_.find(name);
  }

 private:
  const WeightTable& inner_;
  std::string hidden_;
};

// -------------------- HC 数学（独立 double oracle，按 hyper_connection.h 公式） --------------------
void test_hyper_connection_math() {
  using namespace pt10::model;
  const std::uint32_t streams = 2, hidden = 2, lowrank = 1;
  const std::size_t width = streams * hidden;
  std::vector<float> stack = {1.0f, 2.0f, 3.0f, 4.0f};  // stream0=[1,2], stream1=[3,4]
  std::vector<float> norm = {0.1f, -0.2f, 0.0f, 0.3f};
  std::vector<float> down = {0.5f, -1.0f, 0.25f, 0.75f};      // [lowrank, width]
  std::vector<float> up = {1.0f, -0.5f, 0.25f, 0.75f};        // [width, lowrank]
  std::vector<float> inject = {0.2f, 0.4f, -0.1f, 0.3f, 0.5f, -0.2f, 0.6f, 0.1f};  // [streams, width]
  const float eps = 1e-5f;

  std::vector<float> mixed;
  std::vector<float> inj;
  hyper_connection_read_cpu(streams, hidden, lowrank, stack.data(), norm.data(), down.data(),
                            up.data(), inject.data(), eps, mixed, &inj);
  CHECK(mixed.size() == hidden);
  CHECK(inj.size() == streams);

  // 独立 oracle（double，按 hyper_connection.h 的公式逐项算）
  const double n = static_cast<double>(streams);
  std::vector<double> xn(width);
  for (std::uint32_t c = 0; c < streams; ++c) {
    double sum = 0.0;
    for (std::uint32_t d = 0; d < hidden; ++d) {
      const double v = stack[c * hidden + d];
      sum += v * v;
    }
    const double inv = 1.0 / std::sqrt(sum / static_cast<double>(hidden) + eps);
    for (std::uint32_t d = 0; d < hidden; ++d) {
      xn[c * hidden + d] = stack[c * hidden + d] * inv * (1.0 + norm[c * hidden + d]);
    }
  }
  double lo_acc = 0.0;
  for (std::size_t i = 0; i < width; ++i) lo_acc += down[i] * xn[i];
  const double lo_x = lo_acc / n;
  const double lo = lo_x / (1.0 + std::exp(-lo_x));
  std::vector<double> gate(width);
  for (std::size_t i = 0; i < width; ++i) {
    const double gx = up[i] * lo;
    gate[i] = 1.0 / (1.0 + std::exp(-gx));
  }
  std::vector<double> expected_mixed(hidden, 0.0);
  for (std::uint32_t c = 0; c < streams; ++c) {
    for (std::uint32_t d = 0; d < hidden; ++d) {
      expected_mixed[d] += gate[c * hidden + d] * xn[c * hidden + d];
    }
  }
  for (std::uint32_t d = 0; d < hidden; ++d) {
    expected_mixed[d] /= n;
    CHECK_NEAR(mixed[d], expected_mixed[d], 1e-5);
  }
  for (std::uint32_t c = 0; c < streams; ++c) {
    double acc = 0.0;
    for (std::size_t i = 0; i < width; ++i) acc += inject[c * width + i] * xn[i];
    const double ix = acc / n;
    const double expected_inj = 2.0 / (1.0 + std::exp(-ix));
    CHECK_NEAR(inj[c], expected_inj, 1e-5);
  }

  // write: stack[c,d] += y[d] * inject[c]
  std::vector<float> st2 = stack;
  const float y[2] = {0.5f, -1.5f};
  hyper_connection_write_cpu(streams, hidden, st2, y, inj.data());
  for (std::uint32_t c = 0; c < streams; ++c) {
    for (std::uint32_t d = 0; d < hidden; ++d) {
      CHECK_NEAR(st2[c * hidden + d], stack[c * hidden + d] + y[d] * inj[c], 1e-6);
    }
  }

  // final mixer（inject_rows == nullptr）：不写 inject_out
  std::vector<float> mixed2;
  std::vector<float> inj2(7, 42.0f);
  hyper_connection_read_cpu(streams, hidden, lowrank, stack.data(), norm.data(), down.data(),
                            up.data(), nullptr, eps, mixed2, &inj2);
  CHECK(mixed2.size() == hidden);
  CHECK(inj2.size() == 7);
  CHECK(inj2[0] == 42.0f);
  CHECK(max_abs_diff(mixed, mixed2) <= 1e-6);  // mixed 不依赖 inject
}

// -------------------- 合成 Profile / 权重 / HC --------------------
void test_profile_and_weights() {
  const arch::Profile moe_p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  const arch::Profile dense_p = default_synthetic_profile(arch::ModelKind::Qwen4Dense);
  CHECK(moe_p.kind == arch::ModelKind::Qwen4ExpMoE);
  CHECK(dense_p.kind == arch::ModelKind::Qwen4Dense);
  CHECK(moe_p.has_moe());
  CHECK(!dense_p.has_moe());
  CHECK(!moe_p.has_hc());
  CHECK(!moe_p.has_ple());
  CHECK(moe_p.layer_kinds.size() == moe_p.n_layers);
  CHECK(moe_p.layer_kinds[0] == arch::LayerKind::LinearAttn);
  CHECK(moe_p.layer_kinds[1] == arch::LayerKind::FullAttn);

  auto moe_adapter = arch::create_adapter(arch::ModelKind::Qwen4ExpMoE);
  auto dense_adapter = arch::create_adapter(arch::ModelKind::Qwen4Dense);
  CHECK(moe_adapter != nullptr && dense_adapter != nullptr);
  CHECK(moe_adapter->kind() == arch::ModelKind::Qwen4ExpMoE);
  CHECK(dense_adapter->kind() == arch::ModelKind::Qwen4Dense);

  // 张量清单：名字唯一、非空，且 MoE profile 一定包含专家堆叠张量
  const auto moe_specs = required_cpu_tensors(moe_p, *moe_adapter);
  const auto dense_specs = required_cpu_tensors(dense_p, *dense_adapter);
  CHECK(!moe_specs.empty() && !dense_specs.empty());
  std::set<std::string> moe_names, dense_names;
  for (const auto& s : moe_specs) {
    CHECK(s.rows > 0 && s.cols > 0);
    CHECK(moe_names.insert(s.name).second);  // 无重复
  }
  for (const auto& s : dense_specs) {
    CHECK(s.rows > 0 && s.cols > 0);
    CHECK(dense_names.insert(s.name).second);
  }
  CHECK(moe_names.count("blk.0.ffn_gate_exps.weight") == 1);
  CHECK(dense_names.count("blk.0.ffn_gate_exps.weight") == 0);
  CHECK(dense_names.count("blk.0.ffn_gate.weight") == 1);
  CHECK(moe_names.count("blk.0.ffn_gate.weight") == 0);
  // 两种 kind 的注意力 / GDN / norm 张量名完全一致
  CHECK(moe_names.count("blk.0.attn_qkv_gate.weight") == 1);
  CHECK(dense_names.count("blk.0.attn_qkv_gate.weight") == 1);
  CHECK(moe_names.count("blk.1.attn_q.weight") == 1);
  CHECK(dense_names.count("blk.1.attn_q.weight") == 1);
  CHECK(moe_names.count("blk.0.attn_norm.weight") == 1);
  CHECK(dense_names.count("blk.0.attn_norm.weight") == 1);

  // 专家堆叠张量形状：rows = n_experts * expert_width
  for (const auto& s : moe_specs) {
    if (s.name == "blk.0.ffn_gate_exps.weight") {
      CHECK(s.rows == static_cast<std::uint64_t>(moe_p.moe.n_experts) * moe_p.moe.intermediate);
      CHECK(s.cols == moe_p.hidden);
    }
  }

  // 合成权重确定性
  SyntheticWeights w1(7, moe_p, *moe_adapter);
  SyntheticWeights w2(7, moe_p, *moe_adapter);
  SyntheticWeights w3(8, moe_p, *moe_adapter);
  CHECK(w1.tensor_count() == moe_specs.size());
  const Matrix* a1 = w1.find("blk.1.attn_q.weight");
  const Matrix* a2 = w2.find("blk.1.attn_q.weight");
  const Matrix* a3 = w3.find("blk.1.attn_q.weight");
  CHECK(a1 != nullptr && a2 != nullptr && a3 != nullptr);
  if (a1 && a2 && a3) {
    CHECK(a1->rows == 2ull * moe_p.attn.n_heads * moe_p.attn.head_dim);
    CHECK(a1->data == a2->data);   // 同 seed 逐位一致
    CHECK(a1->data != a3->data);   // 不同 seed 不同
  }
  CHECK(w1.find("blk.9.no_such_tensor") == nullptr);
  // norm 权重在 1 附近；ssm_a 在 0 附近
  const Matrix* n1 = w1.find("blk.0.attn_norm.weight");
  CHECK(n1 != nullptr && n1->rows == 1 && n1->cols == moe_p.hidden);
  if (n1) {
    for (float v : n1->data) CHECK(v > 0.85f && v < 1.15f);
  }
  const Matrix* alog = w1.find("blk.0.ssm_a");
  CHECK(alog != nullptr);
  if (alog) {
    for (float v : alog->data) CHECK(std::fabs(v) <= 0.26f);
  }

  // HC：has_hc() 的 Profile 走多流残差栈（宽度 hc_count*hidden）；缺 HC 张量必须抛 Contract，
  // 绝不静默按单流残差算。
  {
    arch::Profile hc_p = moe_p;
    hc_p.hc_count = 4;
    hc_p.hc_lowrank = hc_p.hidden / 8;  // =4，与 ninfer-t10 校验 hc_lowrank == hidden/8 一致
    CHECK(hc_p.has_hc());
    const std::uint64_t streams = hc_p.hc_count;
    const std::uint64_t lowrank = hc_p.hc_lowrank;
    const std::uint64_t width = streams * hc_p.hidden;
    SyntheticWeights w_hc(7, hc_p, *moe_adapter);
    const auto specs = required_cpu_tensors(hc_p, *moe_adapter);
    std::map<std::string, TensorSpec> by_name;
    for (const auto& s : specs) by_name[s.name] = s;
    auto has_shape = [&](const std::string& n, std::uint64_t r, std::uint64_t c) {
      const auto it = by_name.find(n);
      return it == by_name.end() ? false : (it->second.rows == r && it->second.cols == c);
    };
    CHECK(has_shape("blk.0.hc_attn_norm.weight", 1, width));
    CHECK(has_shape("blk.0.hc_attn_up.weight", width, lowrank));
    CHECK(has_shape("blk.0.hc_attn_down_inject.weight", lowrank + streams, width));
    CHECK(has_shape("blk.0.hc_ffn_norm.weight", 1, width));
    CHECK(has_shape("blk.1.hc_attn_up.weight", width, lowrank));
    CHECK(has_shape("output_hc_norm.weight", 1, width));
    CHECK(has_shape("output_hc_up.weight", width, lowrank));
    CHECK(has_shape("output_hc_down.weight", lowrank, width));
    CHECK(by_name.count("blk.0.attn_norm.weight") == 0);  // HC 下没有普通逐层 norm
    CHECK(by_name.count("blk.1.attn_q.weight") == 1);
    // forward：可跑、有限、同 seed 确定性
    CpuReferenceModel m(hc_p, *moe_adapter, w_hc);
    model::Session s1;
    m.reset(s1);
    std::vector<float> hid1, logits1;
    m.forward({1, 2, 3}, 0, s1, &hid1, &logits1);
    CHECK(hid1.size() == hc_p.hidden);
    CHECK(logits1.size() == hc_p.vocab);
    CHECK(all_finite(hid1));
    CHECK(all_finite(logits1));
    CpuReferenceModel m2(hc_p, *moe_adapter, w_hc);
    model::Session s2;
    m2.reset(s2);
    std::vector<float> hid2, logits2;
    m2.forward({1, 2, 3}, 0, s2, &hid2, &logits2);
    CHECK(logits1 == logits2);
    CHECK(hid1 == hid2);
    const double hc_ws = weighted_sum(logits1);
    std::printf("[golden] hc(streams=4 lowrank=4) seed=7 tokens=1,2,3 logits_weighted_sum=%.9f first4=%.6f %.6f %.6f %.6f\n",
                hc_ws, logits1[0], logits1[1], logits1[2], logits1[3]);
    if (kGoldenHcWeightedSum != 0.0) CHECK_NEAR(hc_ws, kGoldenHcWeightedSum, 1e-6);
    // HC 多步稳定性：贪心 18 步（跨过 qsa_index_topk=16 触发稀疏 indexer 路径）logits 全有限
    {
      CpuReferenceModel mh(hc_p, *moe_adapter, w_hc);
      model::Session sh;
      mh.reset(sh);
      std::vector<float> lg;
      mh.forward({1, 2, 3}, 0, sh, nullptr, &lg);
      bool finite_ok = all_finite(lg);
      for (int step = 0; step < 18; ++step) {
        std::uint32_t best = 0;
        for (std::size_t j = 1; j < lg.size(); ++j) {
          if (lg[j] > lg[best]) best = static_cast<std::uint32_t>(j);
        }
        mh.forward({static_cast<int>(best)}, sh.position, sh, nullptr, &lg);
        finite_ok = finite_ok && all_finite(lg);
      }
      CHECK(finite_ok);
    }
    // 缺 HC 张量的权重表 -> Contract（验证不回落单流）
    HidingWeightTable no_hc(w_hc, "hc_");
    bool threw = false;
    std::string message;
    try {
      CpuReferenceModel m3(hc_p, *moe_adapter, no_hc);
      model::Session s3;
      m3.reset(s3);
      std::vector<float> lg;
      m3.forward({1}, 0, s3, nullptr, &lg);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::Contract;
      message = e.what();
    }
    CHECK(threw);
    CHECK(message.find("missing weight tensor") != std::string::npos);
  }
}

// -------------------- 前向 --------------------
struct ForwardResult {
  std::vector<float> hidden;
  std::vector<float> logits;
  model::Session session;
};

ForwardResult run_forward(const arch::Profile& p, const arch::ArchAdapter& adapter,
                          const SyntheticWeights& w, const std::vector<int>& tokens) {
  CpuReferenceModel m(p, adapter, w);
  model::Session s;
  m.reset(s);
  ForwardResult r;
  m.forward(tokens, 0, s, &r.hidden, &r.logits);
  r.session = std::move(s);
  return r;
}

void test_forward() {
  const arch::Profile moe_p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  const arch::Profile dense_p = default_synthetic_profile(arch::ModelKind::Qwen4Dense);
  auto moe_adapter = arch::create_adapter(arch::ModelKind::Qwen4ExpMoE);
  auto dense_adapter = arch::create_adapter(arch::ModelKind::Qwen4Dense);
  SyntheticWeights moe_w(7, moe_p, *moe_adapter);
  SyntheticWeights dense_w(7, dense_p, *dense_adapter);

  // 1) MoE 前向：形状/有限/确定性
  const auto moe_run1 = run_forward(moe_p, *moe_adapter, moe_w, {1, 2, 3});
  const auto moe_run2 = run_forward(moe_p, *moe_adapter, moe_w, {1, 2, 3});
  CHECK(moe_run1.hidden.size() == moe_p.hidden);
  CHECK(moe_run1.logits.size() == moe_p.vocab);
  CHECK(all_finite(moe_run1.hidden));
  CHECK(all_finite(moe_run1.logits));
  CHECK(moe_run1.logits == moe_run2.logits);    // 同输入同 seed 逐位一致
  CHECK(moe_run1.hidden == moe_run2.hidden);
  CHECK(moe_run1.session.position == 3);

  // 2) Dense 前向：形状/有限/确定性
  const auto dense_run1 = run_forward(dense_p, *dense_adapter, dense_w, {1, 2, 3});
  const auto dense_run2 = run_forward(dense_p, *dense_adapter, dense_w, {1, 2, 3});
  CHECK(dense_run1.hidden.size() == dense_p.hidden);
  CHECK(dense_run1.logits.size() == dense_p.vocab);
  CHECK(all_finite(dense_run1.hidden));
  CHECK(all_finite(dense_run1.logits));
  CHECK(dense_run1.logits == dense_run2.logits);

  // 3) 会话状态确实更新：GDN 层 ssm 非零；FullAttn 层 KV 长度 = 3 * kv_dim
  for (std::uint32_t l = 0; l < moe_p.n_layers; ++l) {
    if (moe_p.layer_kinds[l] == arch::LayerKind::FullAttn) {
      const std::size_t kv =
          static_cast<std::size_t>(moe_p.attn.n_kv_heads) * moe_p.attn.head_dim;
      CHECK(moe_run1.session.full[l].keys.size() == 3 * kv);
      CHECK(moe_run1.session.full[l].values.size() == 3 * kv);
      CHECK(moe_run1.session.full[l].indexer_keys.size() ==
            3 * static_cast<std::size_t>(moe_p.attn.qsa_index_rope_dim));
    } else {
      CHECK(moe_run1.session.gdn[l].ssm.size() ==
            static_cast<std::size_t>(moe_p.attn.gdn_num_v_heads) * moe_p.attn.gdn_head_v *
                moe_p.attn.gdn_head_qk);
      bool any_nonzero = false;
      for (float v : moe_run1.session.gdn[l].ssm) {
        if (v != 0.0f) any_nonzero = true;
      }
      CHECK(any_nonzero);
    }
  }

  // 4) 增量等价：prefill [1,2,3] == step([1]) + step([2]) + step([3])
  {
    CpuReferenceModel m(moe_p, *moe_adapter, moe_w);
    model::Session s;
    m.reset(s);
    std::vector<float> hid, logits;
    m.forward({1}, 0, s, nullptr, &logits);
    m.forward({2}, 1, s, nullptr, &logits);
    m.forward({3}, 2, s, &hid, &logits);
    const double diff = max_abs_diff(logits, moe_run1.logits);
    CHECK(diff <= 1e-7);
    CHECK(max_abs_diff(hid, moe_run1.hidden) <= 1e-7);
  }

  // 4b) 多步稳定性：贪心 24 步 logits 全有限（n_pos 越过 qsa_index_topk=16，触发 indexer 稀疏路径）
  {
    CpuReferenceModel m(moe_p, *moe_adapter, moe_w);
    model::Session s;
    m.reset(s);
    std::vector<float> logits;
    m.forward({1, 2, 3}, 0, s, nullptr, &logits);
    bool finite_ok = all_finite(logits);
    for (int step = 0; step < 24; ++step) {
      std::uint32_t best = 0;
      for (std::size_t j = 1; j < logits.size(); ++j) {
        if (logits[j] > logits[best]) best = static_cast<std::uint32_t>(j);
      }
      m.forward({static_cast<int>(best)}, s.position, s, nullptr, &logits);
      if (!all_finite(logits)) {
        double mx = 0.0;
        int nans = 0, infs = 0;
        for (float v : logits) {
          if (std::isnan(v)) ++nans;
          else if (std::isinf(v)) ++infs;
          else mx = std::max(mx, std::fabs(static_cast<double>(v)));
        }
        std::fprintf(stderr, "[stability] step=%d pos=%u finite=false nans=%d infs=%d max_finite=%.6g\n",
                     step, s.position, nans, infs, mx);
        break;
      }
      finite_ok = true;
    }
    CHECK(finite_ok);
    CHECK(s.position == 27);
  }

  // 5) MoE 与 Dense 走同一段前向代码：
  //    Qwen4ExpMoE profile 但 moe.first_layer = n_layers（所有层都走 dense MLP 分支）时，
  //    与 Qwen4Dense profile 在相同 seed 的合成权重下输出必须逐位一致。
  {
    arch::Profile moe_all_dense = moe_p;
    moe_all_dense.moe.first_layer = moe_all_dense.n_layers;
    CHECK(!moe_all_dense.has_moe() || moe_all_dense.n_layers <= moe_all_dense.moe.first_layer);
    SyntheticWeights w(7, moe_all_dense, *moe_adapter);
    const auto run = run_forward(moe_all_dense, *moe_adapter, w, {1, 2, 3});
    CHECK(run.logits == dense_run1.logits);
    CHECK(run.hidden == dense_run1.hidden);
    // MoE profile 与 Dense profile 张量清单在此配置下完全一致
    const auto specs_a = required_cpu_tensors(moe_all_dense, *moe_adapter);
    const auto specs_b = required_cpu_tensors(dense_p, *dense_adapter);
    CHECK(specs_a.size() == specs_b.size());
    if (specs_a.size() == specs_b.size()) {
      for (std::size_t i = 0; i < specs_a.size(); ++i) {
        CHECK(specs_a[i].name == specs_b[i].name);
        CHECK(specs_a[i].rows == specs_b[i].rows);
        CHECK(specs_a[i].cols == specs_b[i].cols);
      }
    }
    // 反证：MoE 真正启用时输出与 dense 路径不同（证明上面的相同不是空跑）
    CHECK(max_abs_diff(moe_run1.logits, dense_run1.logits) > 1e-3);
  }

  // 6) 错误路径：token 越界、空 token 列表、start_pos 不匹配
  {
    CpuReferenceModel m(moe_p, *moe_adapter, moe_w);
    model::Session s;
    m.reset(s);
    bool threw = false;
    try {
      std::vector<float> logits;
      m.forward({999}, 0, s, nullptr, &logits);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::InvalidArgument;
    }
    CHECK(threw);
    threw = false;
    try {
      std::vector<float> logits;
      m.forward({}, 0, s, nullptr, &logits);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::InvalidArgument;
    }
    CHECK(threw);
    threw = false;
    try {
      std::vector<float> logits;
      m.forward({1}, 5, s, nullptr, &logits);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::Contract;
    }
    CHECK(threw);
  }

  // 7) 不同 seed 的权重产生不同 logits
  {
    SyntheticWeights other_w(99, moe_p, *moe_adapter);
    const auto other = run_forward(moe_p, *moe_adapter, other_w, {1, 2, 3});
    CHECK(max_abs_diff(other.logits, moe_run1.logits) > 1e-3);
  }

  // 8) 固定 seed 的确定性黄金值（weighted sum of logits）
  const double moe_ws = weighted_sum(moe_run1.logits);
  const double dense_ws = weighted_sum(dense_run1.logits);
  std::printf("[golden] moe seed=7 tokens=1,2,3 logits_weighted_sum=%.9f first4=%.6f %.6f %.6f %.6f\n",
              moe_ws, moe_run1.logits[0], moe_run1.logits[1], moe_run1.logits[2],
              moe_run1.logits[3]);
  std::printf("[golden] dense seed=7 tokens=1,2,3 logits_weighted_sum=%.9f first4=%.6f %.6f %.6f %.6f\n",
              dense_ws, dense_run1.logits[0], dense_run1.logits[1], dense_run1.logits[2],
              dense_run1.logits[3]);
  if (kGoldenMoeWeightedSum != 0.0) CHECK_NEAR(moe_ws, kGoldenMoeWeightedSum, 1e-6);
  if (kGoldenDenseWeightedSum != 0.0) CHECK_NEAR(dense_ws, kGoldenDenseWeightedSum, 1e-6);
}

// -------------------- 数值门（GPU vs CPU 对拍留位） --------------------
void test_numerical_gate() {
  std::vector<float> cpu = {1.0f, -2.0f, 0.5f, 3.25f, 0.0f};
  std::vector<float> same = cpu;
  const auto r_same = compare_cpu_vs_gpu(cpu, same);
  CHECK(r_same.compared == cpu.size());
  CHECK(r_same.passed);
  CHECK(!r_same.bitwise_mismatch);
  CHECK(r_same.max_abs_err == 0.0);
  CHECK(r_same.max_rel_err == 0.0);
  CHECK(r_same.norm_rel_err == 0.0);
  CHECK(r_same.tolerance_policy.find("F16 compute") != std::string::npos);

  // 1e-3 相对误差：在 1e-2 容差内通过
  std::vector<float> small = cpu;
  small[1] = -2.002f;  // 1e-3 相对
  const auto r_small = compare_cpu_vs_gpu(cpu, small);
  CHECK(r_small.passed);
  CHECK(r_small.max_rel_err > 9e-4 && r_small.max_rel_err < 1.1e-3);
  CHECK(r_small.p95_rel_err > 0.0);

  // 2% 相对误差：超过 1e-2 容差失败（且误差分布如实报出）
  std::vector<float> bad = cpu;
  bad[3] = 3.25f * 1.02f;
  const auto r_bad = compare_cpu_vs_gpu(cpu, bad);
  CHECK(!r_bad.passed);
  CHECK(r_bad.max_rel_err >= 0.019);
  CHECK(r_bad.p99_rel_err >= 0.019);
  CHECK(r_bad.mean_rel_err > 0.0);

  // bitwise 模式：1 ulp 差异也失败
  NumericalTolerance bit;
  bit.bitwise = true;
  std::vector<float> ulp = cpu;
  ulp[0] = std::nextafter(cpu[0], 2.0f);
  const auto r_bit = compare_cpu_vs_gpu(cpu, ulp, bit);
  CHECK(!r_bit.passed);
  CHECK(r_bit.bitwise_mismatch);
  CHECK(r_bit.bitwise_mismatch_count == 1);
  CHECK(r_bit.tolerance_policy.find("bitwise") != std::string::npos);

  // 长度不等抛 Contract
  bool threw = false;
  try {
    compare_cpu_vs_gpu(cpu, {1.0f}, {});
  } catch (const Error& e) {
    threw = e.code() == Error::Code::Contract;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  test_low_level_ops();
  test_moe_route();
  test_indexer_blocks();
  test_hyper_connection_math();
  test_profile_and_weights();
  test_forward();
  test_numerical_gate();
  std::printf("test_model: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
