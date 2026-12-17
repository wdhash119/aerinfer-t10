// SPDX-License-Identifier: Apache-2.0
#include "server/mock_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace pt10 {
namespace {
std::chrono::steady_clock::time_point now() { return std::chrono::steady_clock::now(); }
double ms_since(const std::chrono::steady_clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(now() - t0).count();
}
}  // namespace

std::unique_ptr<MockEngine> MockEngine::create(const MockEngineConfig& cfg) {
  return std::unique_ptr<MockEngine>(new MockEngine(cfg));
}

MockEngine::MockEngine(MockEngineConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.pieces.empty()) cfg_.pieces = {"."};
}

Engine::Info MockEngine::info() const {
  Info info;
  info.model = cfg_.model;
  info.architecture = "mock";
  info.kind = arch::ModelKind::Unknown;
  info.context = cfg_.context;
  info.vocab = 1000 + static_cast<std::uint32_t>(cfg_.pieces.size());
  info.kv_format = kv::KvFormat::F16;
  info.kv_capacity_tokens = cfg_.context;
  info.max_concurrency = cfg_.max_concurrency;
  info.topology = "mock";
  return info;
}

std::string MockEngine::generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                                 const TokenSink& sink, std::atomic<bool>* cancel_flag) {
  const auto t0 = now();
  usage_ = Usage{};
  usage_.prompt_tokens = static_cast<std::uint32_t>(prompt_tokens.size());

  std::uint32_t max_tokens = params.max_tokens;
  if (max_tokens == 0) max_tokens = 64;  // mock 默认

  std::string out;
  std::uint32_t produced = 0;
  std::string finish = "length";
  bool cancelled = false;
  bool stopped = false;
  double ttft = 0.0;

  const std::size_t cycle = cfg_.pieces.size();
  for (std::uint32_t k = 0; k < max_tokens; ++k) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      cancelled = true;
      break;
    }
    const std::string& piece = cfg_.pieces[k % cycle];
    if (sink) {
      if (!sink(piece)) {
        cancelled = true;
        break;
      }
      if (produced == 0) ttft = ms_since(t0);
    }
    out += piece;
    ++produced;

    if (!cfg_.eos_text.empty() && piece == cfg_.eos_text) {
      finish = "eos";
      break;
    }
    for (const auto& stop : params.stop) {
      if (!stop.empty() && out.size() >= stop.size() &&
          out.compare(out.size() - stop.size(), stop.size(), stop) == 0) {
        out.resize(out.size() - stop.size());
        if (sink) {
          // stop 段不外发：引擎层无法收回已发片段，SSE 侧按 stop 截断处理（记录于 docs/API.md）
        }
        stopped = true;
        finish = "stop";
        break;
      }
    }
    if (stopped) break;

    if (cfg_.delay_us_per_token > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(cfg_.delay_us_per_token));
    }
  }
  if (cancelled) finish = "cancelled";
  if (!stopped && !cancelled && produced >= max_tokens) finish = "length";

  const double total = ms_since(t0);
  usage_.completion_tokens = produced;
  usage_.ttft_ms = produced > 0 ? ttft : total;
  usage_.decode_ms = total;
  usage_.decode_tok_per_s = total > 0 ? produced / (total / 1000.0) : 0.0;
  usage_.prefill_tok_per_s = 0.0;
  usage_.kv_tokens_committed = produced;
  usage_.finish_reason = finish;

  telemetry_ = RequestTelemetry{};
  telemetry_.prompt_tokens = usage_.prompt_tokens;
  telemetry_.completion_tokens = produced;
  telemetry_.ttft_ms = usage_.ttft_ms;
  telemetry_.total_ms = total;
  telemetry_.finish_reason = finish;
  return out;
}

std::uint32_t MockEngine::count_tokens(std::string_view text) const {
  // 与 BPE 无关的粗估：按非空字节段计数（MockEngine 只做占位）。
  std::uint32_t n = 0;
  bool in_word = false;
  for (const char c : text) {
    const bool sp = (c == ' ' || c == '\n' || c == '\t' || c == '\r');
    if (!sp && !in_word) ++n;
    in_word = !sp;
  }
  return n;
}

}  // namespace pt10