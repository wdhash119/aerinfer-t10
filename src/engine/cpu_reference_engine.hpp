// SPDX-License-Identifier: Apache-2.0
// CPU 参考引擎（内部工厂）：用合成权重驱动 model::CpuReferenceModel，提供 Engine 接口的
// decode 循环（prefill / 单步、采样、stop、取消、Usage/RequestTelemetry）。
// 真实 bundle（GgufWeightTable + 真实前向）走 real_engine.hpp 的 create_real_engine；
// 两者共用 engine.cpp 里的同一个 ReferenceEngine decode 循环。
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "model.hpp"
#include "pt10/engine.hpp"

namespace pt10::engine {

struct SyntheticEngineOptions {
  arch::Profile profile;           ///< 合成 Profile（hc_count>0 走多流 HC 路径；=0 走单流残差）
  std::uint64_t weight_seed = 1234;  ///< 合成权重 seed（确定性）
  std::uint32_t sampling_seed = 0;   ///< SamplingParams::seed == 0 时使用的默认采样 seed（0 -> 1234）
  const Tokenizer* tokenizer = nullptr;  ///< 可空；空时用 "<tok:id>" 作为解码片段
  std::string model_name;          ///< 空则用 profile.model_name
  std::uint32_t max_context = 0;   ///< 0 => profile.context_train
  std::uint32_t max_concurrency = 1;  ///< 透传到 Engine::Info（generate 内部仍串行化）
};

std::unique_ptr<Engine> create_cpu_reference_engine(SyntheticEngineOptions opts);

}  // namespace pt10::engine
