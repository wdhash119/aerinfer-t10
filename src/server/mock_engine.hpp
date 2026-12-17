// SPDX-License-Identifier: Apache-2.0
// MockEngine：实现 include/pt10/engine.hpp 的 Engine，用于在真实引擎（T-6/T-8）
// 之前把 HTTP/SSE 全链路跑通。固定输出 = pieces 循环；可控逐 token 延迟；
// 响应取消（cancel_flag）；stop 序列截断；eos_text 提前结束。
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "pt10/engine.hpp"

namespace pt10 {

struct MockEngineConfig {
  std::vector<std::string> pieces = {
      "The ", "quick ", "brown ", "fox ", "jumps ", "over ", "the ", "lazy ", "dog", ".",
  };
  std::string eos_text;  ///< 空 = 不提前结束
  int delay_us_per_token = 0;
  std::string model = "mock-model";
  std::uint32_t context = 4096;
  std::uint32_t max_concurrency = 1;
};

class MockEngine final : public Engine {
 public:
  static std::unique_ptr<MockEngine> create(const MockEngineConfig& cfg);

  explicit MockEngine(MockEngineConfig cfg);

  Info info() const override;
  std::string generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                       const TokenSink& sink, std::atomic<bool>* cancel_flag) override;
  Usage last_usage() const override { return usage_; }
  RequestTelemetry last_telemetry() const override { return telemetry_; }
  std::uint32_t count_tokens(std::string_view text) const override;

 private:
  MockEngineConfig cfg_;
  Usage usage_;
  RequestTelemetry telemetry_;
  std::atomic<uint64_t> seq_{0};
};

}  // namespace pt10