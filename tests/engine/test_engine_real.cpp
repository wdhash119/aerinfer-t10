// SPDX-License-Identifier: Apache-2.0
// tests/engine/pt10_test_engine_real：M2-5 真实 Engine 端到端（opt-in）。
//
// 覆盖：
//   1) 真实 bundle 打开 + 真实分词器（Tokenizer::from_gguf(bundle.primary())）。
//   2) Engine::create(model_path=bundle, dry_run=true)：只开 bundle 报结构，不建前向；
//      generate() 抛 Unsupported；count_tokens 走真实分词器。
//   3) Engine::create(model_path=bundle)：真实前向后端（GPU 整模 / CPU 参考，由
//      PT10_ENGINE_BACKEND 决定；未设=auto）。
//   4) 端到端：真实分词器编码 prompt → 真实前向 → 至少 1 个 token 输出（max_tokens=1 贪心）。
//      40 层 CPU 参考一次约 9 分钟（M2-1 口径），因此本步需要 PT10_REAL_ENGINE=1；
//      未设环境变量或 bundle 缺失时 SKIP（退出码 77，CTest SKIP_RETURN_CODE=77）。
//
// bundle 路径：env PT10_BUNDLE，未设时用 WS-DEVGUET 上的真实 bundle（见 docs/BUNDLE-QWEN4.md）。
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/engine.hpp"
#include "pt10/gguf.hpp"
#include "pt10/tokenizer.hpp"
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

constexpr const char* kDefaultBundle =
    "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";

std::string env_string(const char* name) {
  const char* v = std::getenv(name);
  return (v == nullptr) ? std::string() : std::string(v);
}

/// 把字节串转成可打印 ASCII（不可打印字节写 \xNN），避免终端乱码。
std::string printable(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (c >= 0x20 && c < 0x7f && c != '\\') {
      out.push_back(static_cast<char>(c));
    } else {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(c));
      out += buf;
    }
  }
  return out;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string env_bundle = env_string("PT10_BUNDLE");
  const std::string bundle = env_bundle.empty() ? std::string(kDefaultBundle) : env_bundle;

  std::error_code ec;
  if (!std::filesystem::exists(bundle, ec)) {
    std::printf("[real-engine] SKIP: bundle 不存在: %s\n", bundle.c_str());
    std::printf("test_engine_real: %d passed, %d failed (SKIP)\n", g_checks, g_failures);
    return 77;
  }

  // 1) 真实分词器：bundle 的 primary（text）分片。
  pt10::GgufBundle opened = pt10::GgufBundle::open(bundle);
  const std::string text_gguf = opened.primary().path();
  auto file = pt10::GgufFile::open(text_gguf);
  auto tok = pt10::Tokenizer::from_gguf(file);
  CHECK(tok != nullptr);
  if (tok == nullptr) {
    std::printf("test_engine_real: %d passed, %d failed\n", g_checks, g_failures);
    return 1;
  }
  CHECK(tok->vocab_size() == 248320);
  std::printf("[real-engine] tokenizer: %s vocab=%zu eos=%d\n", text_gguf.c_str(),
              tok->vocab_size(), static_cast<int>(tok->eos_token()));

  // 2) dry_run：只开 bundle（mmap 头 + 张量目录 + Profile），不建前向、不解码权重。
  {
    pt10::EngineConfig cfg;
    cfg.model_path = bundle;
    cfg.dry_run = true;
    auto dry = pt10::Engine::create(cfg, pt10::TopologyHandle{}, *tok);
    CHECK(dry != nullptr);
    const pt10::Engine::Info info = dry->info();
    std::printf(
        "[real-engine] dry_run: model=%s architecture=%s kind=%d vocab=%u context=%u "
        "kv_capacity=%u topology=%s devices=%zu\n",
        info.model.c_str(), info.architecture.c_str(), static_cast<int>(info.kind), info.vocab,
        info.context, info.kv_capacity_tokens, info.topology.c_str(), info.devices.size());
    CHECK(info.architecture == "qwen4exp");
    CHECK(info.kind == pt10::arch::ModelKind::Qwen4ExpMoE);
    CHECK(info.vocab == 248320);
    CHECK(info.context > 0);
    CHECK(info.kv_capacity_tokens == info.context);
    CHECK(!info.model.empty());
    CHECK(info.topology == "cpu-reference" || info.topology == "gpu-model");
    CHECK(dry->count_tokens("hello") > 0);

    pt10::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 1;
    bool threw = false;
    try {
      (void)dry->generate({1}, sp, nullptr, nullptr);
    } catch (const pt10::Error& e) {
      threw = e.code() == pt10::Error::Code::Unsupported;
    }
    CHECK(threw);
  }

  // 3) 真实 Engine（非 dry_run）。
  pt10::EngineConfig rcfg;
  rcfg.model_path = bundle;
  rcfg.max_concurrency = 1;
  auto eng = pt10::Engine::create(rcfg, pt10::TopologyHandle{}, *tok);
  const pt10::Engine::Info info = eng->info();
  std::printf("[real-engine] engine: backend=%s context=%u vocab=%u model=%s\n",
              info.topology.c_str(), info.context, info.vocab, info.model.c_str());
  CHECK(info.architecture == "qwen4exp");
  CHECK(info.kind == pt10::arch::ModelKind::Qwen4ExpMoE);
  CHECK(info.vocab == 248320);
  CHECK(info.context > 0);
  CHECK(info.max_concurrency == 1);

  // 4) 端到端前向（昂贵）：需要 PT10_REAL_ENGINE=1。
  if (env_string("PT10_REAL_ENGINE").empty()) {
    std::printf(
        "[real-engine] SKIP 整模前向：PT10_REAL_ENGINE 未设（set to 1；CPU 参考 40 层一次 ~9 min，"
        "GPU 后端需 CUDA 可见设备）\n");
    std::printf("test_engine_real: %d passed, %d failed (SKIP e2e)\n", g_checks, g_failures);
    return g_failures == 0 ? 77 : 1;
  }

  const std::vector<int> prompt = tok->encode("Hello", false, false);
  CHECK(!prompt.empty());
  std::printf("[real-engine] prompt tokens (%zu):", prompt.size());
  for (int t : prompt) std::printf(" %d", t);
  std::printf("\n");

  pt10::SamplingParams sp;
  sp.temperature = 0.0f;  // 贪心
  sp.max_tokens = 1;
  const auto t0 = std::chrono::steady_clock::now();
  const std::string out = eng->generate(prompt, sp, nullptr, nullptr);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const pt10::Usage u = eng->last_usage();
  std::printf(
      "[real-engine] e2e: completion=%u finish=%s prefill_ms=%.1f ttft_ms=%.1f decode_ms=%.1f "
      "wall_ms=%.1f kv_tokens=%llu peak_device_bytes=%llu text=\"%s\"\n",
      u.completion_tokens, u.finish_reason.c_str(), u.prefill_ms, u.ttft_ms, u.decode_ms, wall_ms,
      static_cast<unsigned long long>(u.kv_tokens_committed),
      static_cast<unsigned long long>(u.peak_device_bytes), printable(out).c_str());
  CHECK(u.prompt_tokens == static_cast<std::uint32_t>(prompt.size()));
  CHECK(u.completion_tokens >= 1);
  CHECK(u.prefill_ms > 0.0);
  CHECK(u.finish_reason == "length" || u.finish_reason == "stop" || u.finish_reason == "eos");

  const pt10::RequestTelemetry tel = eng->last_telemetry();
  std::printf("[real-engine] telemetry: prompt=%u completion=%u ttft_ms=%.1f total_ms=%.1f kv_bytes=%llu\n",
              tel.prompt_tokens, tel.completion_tokens, tel.ttft_ms, tel.total_ms,
              static_cast<unsigned long long>(tel.kv_bytes));
  CHECK(tel.completion_tokens == u.completion_tokens);
  CHECK(tel.kv_bytes > 0);
  CHECK(tel.peak_device_bytes == u.peak_device_bytes);
  if (info.topology == "gpu-model") {
    CHECK(u.peak_device_bytes > 0);
    CHECK(u.peak_device_bytes <= (2ull << 30));  // 单卡保守上界 2 GiB
  }

  std::printf("test_engine_real: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
