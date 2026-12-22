// SPDX-License-Identifier: Apache-2.0
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace pt10::engine {

void apply_penalties(std::vector<float>& logits, const SamplingParams& params,
                     const SamplerBuffer& buf) {
  const std::size_t n = std::min(logits.size(), buf.counts.size());
  for (std::size_t t = 0; t < n; ++t) {
    const std::uint32_t count = buf.counts[t];
    if (count == 0) continue;
    float v = logits[t];
    // OpenAI 风格：正 logit 除以 rp，负 logit 乘以 rp（rp>0）
    if (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) {
      v = v > 0.0f ? v / params.repetition_penalty : v * params.repetition_penalty;
    }
    if (params.frequency_penalty != 0.0f) {
      v -= params.frequency_penalty * static_cast<float>(count);
    }
    if (params.presence_penalty != 0.0f) {
      v -= params.presence_penalty;
    }
    logits[t] = v;
  }
}

std::uint32_t sample_token(const std::vector<float>& logits, const SamplingParams& params,
                           const SamplerBuffer& buf, std::mt19937_64& rng) {
  if (logits.empty()) {
    throw Error(Error::Code::InvalidArgument, "sampler: empty logits");
  }
  auto argmax_of = [](const std::vector<float>& v) -> std::uint32_t {
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
      if (v[i] > v[best]) best = i;  // 平局取较小索引
    }
    return static_cast<std::uint32_t>(best);
  };

  // M15.5 零拷贝快路径：贪心且无惩罚项时直接扫描 logits，免除每 token 1MB 拷贝+惩罚遍历。
  const bool no_penalties =
      (params.repetition_penalty <= 0.0f || params.repetition_penalty == 1.0f) &&
      params.frequency_penalty == 0.0f && params.presence_penalty == 0.0f;
  if (params.greedy() && no_penalties) return argmax_of(logits);

  std::vector<float> work_buf;
  const std::vector<float>* wp = &logits;
  if (!no_penalties) {
    work_buf = logits;
    apply_penalties(work_buf, params, buf);
    wp = &work_buf;
  }
  const std::vector<float>& work = *wp;

  // temp<=0 贪心（SamplingParams::greedy()）
  if (params.greedy()) return argmax_of(work);

  const float temperature = params.temperature > 0.0f ? params.temperature : 1.0f;
  const float inv_t = 1.0f / temperature;

  float max_v = -std::numeric_limits<float>::infinity();
  for (float v : work) {
    if (v > max_v) max_v = v;
  }
  const float max_scaled = max_v * inv_t;
  if (!std::isfinite(max_scaled)) {
    throw Error(Error::Code::InvalidArgument, "sampler: all logits are -inf");
  }

  // 在做 exp() 与排序前先按对数域阈值裁剪（对 FP32 softmax 数学等价，避免 248K 次 exp + 全排序）
  const float base_cutoff_scaled =
      params.min_p > 0.0f ? (max_scaled + std::log(params.min_p) - 1.0e-4f) : (max_scaled - 20.0f);
  const float raw_cutoff = base_cutoff_scaled * temperature;

  std::vector<std::pair<float, std::uint32_t>> cand;
  cand.reserve(256);
  for (std::size_t i = 0; i < work.size(); ++i) {
    const float v = work[i];
    if (v >= raw_cutoff) {
      cand.emplace_back(v, static_cast<std::uint32_t>(i));
    }
  }
  // 极端情况下（如大量 -inf/接近值）回退保留全部非 -inf
  if (cand.empty()) {
    cand.reserve(work.size());
    for (std::size_t i = 0; i < work.size(); ++i) {
      if (work[i] != -std::numeric_limits<float>::infinity()) {
        cand.emplace_back(work[i], static_cast<std::uint32_t>(i));
      }
    }
  }

  auto by_prob = [](const std::pair<float, std::uint32_t>& a,
                    const std::pair<float, std::uint32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };

  // top_k 在单调的 logit 域先截断，只对前 k 个计算 exp()
  if (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < cand.size()) {
    std::partial_sort(cand.begin(), cand.begin() + params.top_k, cand.end(), by_prob);
    cand.resize(static_cast<std::size_t>(params.top_k));
  }

  // softmax（max-subtracted）-> (prob, index) 候选
  double sum = 0.0;
  for (auto& c : cand) {
    const double p = std::exp(static_cast<double>(c.first * inv_t - max_scaled));
    c.first = static_cast<float>(p);
    sum += p;
  }
  if (cand.empty() || sum <= 0.0) {
    return argmax_of(work);
  }
  for (auto& c : cand) c.first = static_cast<float>(static_cast<double>(c.first) / sum);

  // min_p：prob < min_p * max_prob 的候选截断
  if (params.min_p > 0.0f) {
    float max_prob = 0.0f;
    for (const auto& c : cand) max_prob = std::max(max_prob, c.first);
    const float threshold = params.min_p * max_prob;
    cand.erase(std::remove_if(cand.begin(), cand.end(),
                              [&](const auto& c) { return c.first < threshold; }),
               cand.end());
  }

  // top_p：按概率降序累计，直到累计 >= top_p（至少保留第一个）
  std::sort(cand.begin(), cand.end(), by_prob);
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double total = 0.0;
    for (const auto& c : cand) total += static_cast<double>(c.first);
    double cumulative = 0.0;
    std::size_t keep = 0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
      cumulative += static_cast<double>(cand[i].first);
      keep = i + 1;
      if (total > 0.0 && cumulative / total >= static_cast<double>(params.top_p)) break;
    }
    cand.resize(keep);
  }

  double kept_total = 0.0;
  for (const auto& c : cand) kept_total += static_cast<double>(c.first);
  if (kept_total <= 0.0) return argmax_of(work);

  // 自定义 53-bit 均匀数，避免 std::uniform_real_distribution 的实现差异
  const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  double cumulative = 0.0;
  for (const auto& c : cand) {
    cumulative += static_cast<double>(c.first) / kept_total;
    if (u < cumulative) return c.second;
  }
  return cand.back().second;
}

}  // namespace pt10::engine
