// SPDX-License-Identifier: Apache-2.0
// 采样器：惩罚 -> (temperature) -> min_p -> top_k -> top_p -> 采样；temp<=0 为贪心。
// 纯主机侧、确定性：同一 (logits, params, buffer, rng 状态) 输出同一 token。
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "pt10/engine.hpp"

namespace pt10::engine {

/// 已见 token 的计数（用于 repetition / frequency / presence 惩罚）。
struct SamplerBuffer {
  std::vector<std::uint32_t> counts;
  std::uint32_t total = 0;

  void ensure(std::size_t vocab) {
    if (counts.size() < vocab) counts.resize(vocab, 0u);
  }
  void observe(std::uint32_t token) {
    if (token >= counts.size()) counts.resize(token + 1, 0u);
    ++counts[token];
    ++total;
  }
};

/// 原地施加惩罚：repetition_penalty（>0 且 !=1）、frequency_penalty、presence_penalty。
void apply_penalties(std::vector<float>& logits, const SamplingParams& params,
                     const SamplerBuffer& buf);

/// 采一个 token。logits 为空抛 Error{InvalidArgument}。
std::uint32_t sample_token(const std::vector<float>& logits, const SamplingParams& params,
                           const SamplerBuffer& buf, std::mt19937_64& rng);

}  // namespace pt10::engine
