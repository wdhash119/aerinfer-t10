// SPDX-License-Identifier: Apache-2.0
// CPU 参考算子：RMSNorm / partial RoPE / L2 norm / MoE 路由 / QSA indexer block 选择。
// 依据见 model.hpp 文件头的裁决说明；每条实现旁标了对应参考依据。
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace pt10::model {

float sigmoid_cpu(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// SwiGLU 激活（qwen4_exp mlp.activation 缺省 "silu"，见 docs/ARCHITECTURE.md 键映射表）。
float silu_cpu(float x) { return x * sigmoid_cpu(x); }

float softplus_cpu(float x) {
  // 数值稳定写法；x > 20 时 exp(x) 已溢出 float，直接用 x。
  if (x > 20.0f) return x;
  return std::log1p(std::exp(x));
}

// y = x * rsqrt(mean(x^2) + eps) * weight
// 参考 qwen4exp 的 RMSNorm（权重已含 unit gain，见 ninfer-t10 qwen4_exp/config.h
// "Direct scalar operands ... already include the norm's unit gain" 与 norm_unit_offset=true）。
void rmsnorm_cpu(const float* x, const float* weight, std::uint32_t n, float eps, float* out) {
  if (n == 0) return;
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < n; ++i) sum += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
  for (std::uint32_t i = 0; i < n; ++i) {
    const float w = weight != nullptr ? weight[i] : 1.0f;
    out[i] = x[i] * inv * w;
  }
}

// split-half（NeoX）partial RoPE。
// 参考 ninfer-t10 src/ops/rmsnorm_rope/d256.cuh:51：
// "Split-half rotation over the first 64 channels ... channel p pairs with p + 32."
static inline float rope_inv_freq(std::uint32_t j, std::uint32_t half, float theta) {
  // 标准 RoPE：theta_j = theta^(-2j / rotary_dim)，j in [0, half)
  const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(half * 2);
  return 1.0f / std::pow(theta, exponent);
}

void rope_partial_neox_cpu(float* head, std::uint32_t head_dim, std::uint32_t rotary_dim,
                           float theta, std::uint32_t position) {
  if (rotary_dim < 2 || rotary_dim > head_dim) return;
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t j = 0; j < half; ++j) {
    const float angle = static_cast<float>(position) * rope_inv_freq(j, half, theta);
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float a = head[j];
    const float b = head[j + half];
    head[j] = a * c - b * s;
    head[j + half] = b * c + a * s;
  }
}

// 参考 ninfer-t10 src/ops/linear_attention/gated_delta_net/common.cuh:152：
// "Per-token q/k L2 normalization factors rsqrt(sum(x^2) + 1e-6)"
void l2norm_scaled_cpu(float* v, std::uint32_t n, float eps, float scale) {
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < n; ++i) sum += v[i] * v[i];
  const float inv = scale / std::sqrt(sum + eps);
  for (std::uint32_t i = 0; i < n; ++i) v[i] *= inv;
}

std::uint32_t Provisional::qsa_index_compress_ratio(const arch::AttentionDesc& a) noexcept {
  // provisional 常量 4（协调器 2026-12-17 裁决，verifier-numerics 复核）：
  // 真实 compress ratio 来自 GGUF 的 qwen4exp.attention.compress_ratios（全注意力层 = 4），
  // 上游读法见 ninfer-t10 src/models/qwen4_exp/config.cpp:141（indexer_compress_ratio）与 :271
  // （require_value(..., 4, ...)）；block budget = indexer_budget / indexer_compress_ratio
  // = 2048 / 4 = 512（config.h:196）。冻结 Profile 没有 compress_ratios 字段，故用私有常量。
  // 注意：不能拿 qsa_index_rope_dim / qsa_index_heads 推算（bundle 的 indexer.key_length=128 是
  // head dim，不是 rope dim，算出 32 或 40 都是错的）。
  (void)a;
  return 4;
}

std::vector<MoeRouteEntry> compute_moe_route(const arch::MoeDesc& moe,
                                             const std::vector<float>& router_logits) {
  const std::uint32_t n_experts = static_cast<std::uint32_t>(router_logits.size());
  if (n_experts == 0 || moe.experts_per_token == 0) return {};

  std::vector<float> score(n_experts, 0.0f);
  const bool sigmoid_score = (moe.score_function == "sigmoid");
  if (sigmoid_score) {
    // 稀疏专家打分非 softmax 时按 sigmoid；选定后按 renormalize 归一。
    for (std::uint32_t e = 0; e < n_experts; ++e) score[e] = sigmoid_cpu(router_logits[e]);
  } else {
    // score_function "softmax"（Profile 缺省，见 docs/ARCHITECTURE.md moe.score_function 行）
    float max_logit = router_logits[0];
    for (float v : router_logits) max_logit = std::max(max_logit, v);
    float sum = 0.0f;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      score[e] = std::exp(router_logits[e] - max_logit);
      sum += score[e];
    }
    if (sum > 0.0f) {
      for (float& s : score) s /= sum;
    }
  }

  // 分组约束（n_group / topk_group，来自 Profile 的 expert_group_count / expert_group_used_count）。
  // 仅当 Profile 提供分组键（n_group>0 && topk_group>0）时才启用；真实 qwen4exp bundle
  // 没有 group 键（verifier-numerics 复核 M-40：只能看到 expert_count=256 / expert_used_count=8），
  // 因此真实模型永远走「直接按 logits 取 top-k」路径（moe_route.cu:154/:252-258）。
  // 组分为组内 top-2 分数之和（组大小 < 2 时取组内全部）。
  std::vector<bool> eligible(n_experts, true);
  if (moe.n_group > 0 && moe.topk_group > 0 && moe.n_group <= n_experts &&
      n_experts % moe.n_group == 0 && moe.topk_group <= moe.n_group) {
    const std::uint32_t group_size = n_experts / moe.n_group;
    std::vector<float> group_score(moe.n_group, 0.0f);
    for (std::uint32_t g = 0; g < moe.n_group; ++g) {
      std::vector<float> within(group_size);
      for (std::uint32_t i = 0; i < group_size; ++i) within[i] = score[g * group_size + i];
      std::sort(within.begin(), within.end(), std::greater<float>());
      const std::uint32_t take = std::min<std::uint32_t>(2u, group_size);
      float gs = 0.0f;
      for (std::uint32_t i = 0; i < take; ++i) gs += within[i];
      group_score[g] = gs;
    }
    std::vector<std::uint32_t> order(moe.n_group);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      if (group_score[a] != group_score[b]) return group_score[a] > group_score[b];
      return a < b;
    });
    std::vector<bool> group_kept(moe.n_group, false);
    for (std::uint32_t i = 0; i < moe.topk_group; ++i) group_kept[order[i]] = true;
    for (std::uint32_t g = 0; g < moe.n_group; ++g) {
      if (group_kept[g]) continue;
      for (std::uint32_t i = 0; i < group_size; ++i) eligible[g * group_size + i] = false;
    }
  }

  std::vector<std::uint32_t> order(n_experts);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    if (score[a] != score[b]) return score[a] > score[b];
    return a < b;
  });

  const std::uint32_t k_max = std::min(moe.experts_per_token, n_experts);
  std::vector<MoeRouteEntry> selected;
  selected.reserve(k_max);
  for (std::uint32_t e : order) {
    if (!eligible[e]) continue;
    selected.push_back(MoeRouteEntry{e, score[e]});
    if (selected.size() >= k_max) break;
  }

  if (moe.renormalize) {
    float sum = 0.0f;
    for (const auto& entry : selected) sum += entry.weight;
    if (sum > 0.0f) {
      for (auto& entry : selected) entry.weight /= sum;
    }
  }
  // 已按 score 降序；renormalize 不改变顺序。
  return selected;
}

std::vector<std::uint32_t> select_indexer_blocks(const std::vector<float>& q_heads, const float* k_cache,
                                                 std::uint32_t n_pos, std::uint32_t center_pos,
                                                 std::uint32_t index_heads, std::uint32_t index_dim,
                                                 std::uint32_t compress_ratio,
                                                 std::uint32_t block_budget) {
  const std::uint32_t block = compress_ratio == 0 ? 1 : compress_ratio;
  std::vector<std::uint32_t> selected;
  if (n_pos == 0 || index_heads == 0 || index_dim == 0 || k_cache == nullptr) return selected;
  if (center_pos >= n_pos) center_pos = n_pos - 1;

  const std::uint32_t center_block = center_pos / block;
  const std::uint32_t n_candidate_blocks = center_block + 1;

  auto block_score = [&](std::uint32_t b) {
    const std::uint32_t begin = b * block;
    const std::uint32_t end = std::min(std::min((b + 1) * block, n_pos), center_pos + 1);
    float best = -std::numeric_limits<float>::infinity();
    for (std::uint32_t pos = begin; pos < end; ++pos) {
      const float* k = k_cache + static_cast<std::size_t>(pos) * index_dim;
      float s = 0.0f;
      for (std::uint32_t h = 0; h < index_heads; ++h) {
        const float* q = q_heads.data() + static_cast<std::size_t>(h) * index_dim;
        for (std::uint32_t d = 0; d < index_dim; ++d) s += q[d] * k[d];
      }
      if (s > best) best = s;
    }
    return best;
  };

  std::vector<std::pair<float, std::uint32_t>> ranked;
  ranked.reserve(n_candidate_blocks);
  for (std::uint32_t b = 0; b < n_candidate_blocks; ++b) ranked.emplace_back(block_score(b), b);
  std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });

  const std::uint32_t budget = std::max<std::uint32_t>(1u, block_budget);
  std::vector<bool> picked(n_candidate_blocks, false);
  picked[center_block] = true;
  std::uint32_t count = 1;
  for (const auto& cand : ranked) {
    if (count >= budget) break;
    const std::uint32_t b = cand.second;
    if (picked[b]) continue;
    picked[b] = true;
    ++count;
  }
  selected.clear();
  for (std::uint32_t i = 0; i < n_candidate_blocks; ++i) {
    if (picked[i]) selected.push_back(i);
  }
  return selected;
}

}  // namespace pt10::model
