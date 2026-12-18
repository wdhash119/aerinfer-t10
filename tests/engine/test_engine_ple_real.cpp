// SPDX-License-Identifier: Apache-2.0
// tests/engine/pt10_test_engine_ple_real：M6-1 Engine PLE 真实端到端（单卡 / 多 rank TP，opt-in）。
//
// 覆盖（先读 tests/engine/test_engine_tp_real.cpp 的同口径）：
//   * 真实 bundle + 真实分词器（Tokenizer::from_gguf）。
//   * `PT10_GPU_PLE=1` 下的真实 Engine：默认单卡（空 topology），或按 `PT10_ENGINE_TP_SPEC`
//     （tp2 / tp4，`CUDA_VISIBLE_DEVICES` 决定可见设备映射）走多 rank TP。
//   * prompt `{1,2,3}` 贪心 `max_tokens=1`（`PT10_ENGINE_TP_MAX_TOKENS` 可调 1..32）：
//     模型层真实 PLE 基线 top-1=96021（M4-5/T-14、M5-1/T-16，logits min/max/mean=
//     -9.4318/8.3547/-0.51023），断言生成文本与 `decode_incremental({96021})` 完全一致；
//     单卡与 TP 应与该 PLE 一致（TP 各 rank replicated 计算、无新增集合通信）。
//   * Usage / RequestTelemetry：prompt/completion/tp_exchange_bytes（TP 精确公式）/
//     peak_device_bytes（`>0` 且 `<= n_ranks × 2 GiB`）/kv_tokens/kv_bytes 一致性。
//
// 默认 SKIP（退出码 77，CTest SKIP_RETURN_CODE=77）：未设 `PT10_REAL_ENGINE_PLE=1` 或
// bundle 不存在时只做零成本退出（不打开 bundle、不初始化 CUDA、不 fork）。测试本身不碰
// `/public/src/pt10-gpu.lock`；真实运行需独占所需 GPU 窗口（运行前后确认空闲），由调用方持锁。
//
// 环境变量：
//   PT10_REAL_ENGINE_PLE=1       opt-in 开关（必须；未设/为 0 直接 SKIP 77）
//   PT10_ENGINE_TP_SPEC         空/未设 = 单卡；tp2 / tp4 = 多 rank TP
//   PT10_ENGINE_TP_MAX_TOKENS   贪心 token 数，默认 1（1..32）
//   PT10_BUNDLE                 bundle 路径覆盖（默认 WS-DEVGUET 真实 bundle）
//   CUDA_VISIBLE_DEVICES        TP 拓扑可见设备列表（与 docs/ENGINE_TP.md §2 一致）
// 测试进入 main 后若 `PT10_GPU_PLE` 未启用会先 `setenv("PT10_GPU_PLE","1",1)`（再 create），
// 从而 worker 子进程 fork 时继承同一开关；不会设置任何合成表/ngram 覆盖变量。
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
#include "pt10/parallel.hpp"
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
// 模型层真实 PLE 基线（M4-5/T-14、M5-1/T-16；prompt {1,2,3} 3-token prefill）。
constexpr int kPleGoldenTop1 = 96021;
// 无 PLE 基线（M2-1/M3 golden、M5-1 默认回归），仅打印对比不作断言。
constexpr int kNoPleGoldenTop1 = 4960;

std::string env_string(const char* name) {
  const char* v = std::getenv(name);
  return (v == nullptr) ? std::string() : std::string(v);
}

bool gpu_ple_enabled() {
  const char* v = std::getenv("PT10_GPU_PLE");
  if (v == nullptr || v[0] == '\0') return false;
  return std::string(v) != "0";
}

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
    std::printf("[engine-ple-real] SKIP: bundle 不存在: %s\n", bundle.c_str());
    return 77;
  }
  const std::string gate = env_string("PT10_REAL_ENGINE_PLE");
  if (gate.empty() || gate == "0") {
    std::printf(
        "[engine-ple-real] SKIP: PT10_REAL_ENGINE_PLE 未设/为 0（set to 1；默认单卡，"
        "PT10_ENGINE_TP_SPEC=tp2|tp4 走多 rank TP；需要独占对应 GPU）\n");
    return 77;
  }

  // 1) 真实分词器（bundle 的 primary 分片），并解码 PLE / 无 PLE 两个 golden token。
  pt10::GgufBundle opened = pt10::GgufBundle::open(bundle);
  const std::string text_gguf = opened.primary().path();
  auto file = pt10::GgufFile::open(text_gguf);
  auto tok = pt10::Tokenizer::from_gguf(file);
  CHECK(tok != nullptr);
  if (tok == nullptr) {
    std::printf("test_engine_ple_real: %d passed, %d failed\n", g_checks, g_failures);
    return 1;
  }
  CHECK(tok->vocab_size() == 248320);

  std::vector<int> carry_ple;
  const std::string expected_ple = tok->decode_incremental({kPleGoldenTop1}, &carry_ple);
  std::vector<int> carry_nople;
  const std::string expected_nople = tok->decode_incremental({kNoPleGoldenTop1}, &carry_nople);
  std::printf(
      "[engine-ple-real] golden ple top1=%d decode=\"%s\" (len %zu); no-ple top1=%d "
      "decode=\"%s\" (len %zu)\n",
      kPleGoldenTop1, printable(expected_ple).c_str(), expected_ple.size(), kNoPleGoldenTop1,
      printable(expected_nople).c_str(), expected_nople.size());
  CHECK(!expected_ple.empty());

  // 2) 拓扑解析：spec 为空 = 单卡；非空 = 多 rank TP（tp2/tp4，pp==1）。
  const std::string spec = env_string("PT10_ENGINE_TP_SPEC");
  const bool is_tp = !spec.empty();
  std::uint64_t nranks = 1;
  pt10::parallel::Topology parsed;
  if (is_tp) {
    parsed = pt10::parallel::parse_topology(spec, 0);
    nranks = parsed.n_ranks();
    CHECK(nranks == 2 || nranks == 4);
  }
  int max_tokens = 1;
  if (const char* mt = std::getenv("PT10_ENGINE_TP_MAX_TOKENS")) {
    max_tokens = std::atoi(mt);
  }
  if (max_tokens < 1) max_tokens = 1;
  if (max_tokens > 32) max_tokens = 32;

  // 3) 确保 PLE 开启（必须在 Engine::create / fork 之前设置，worker 继承同一进程环境）。
  const bool ple_was_enabled = gpu_ple_enabled();
  if (!ple_was_enabled) {
    ::setenv("PT10_GPU_PLE", "1", 1);
  }
  CHECK(gpu_ple_enabled());
  std::printf(
      "[engine-ple-real] spec=%s is_tp=%d n_ranks=%llu max_tokens=%d PT10_GPU_PLE=%s "
      "(set_by_test=%d) CUDA_VISIBLE_DEVICES=%s\n",
      is_tp ? spec.c_str() : "(single)", is_tp ? 1 : 0, static_cast<unsigned long long>(nranks),
      max_tokens, env_string("PT10_GPU_PLE").c_str(), ple_was_enabled ? 0 : 1,
      env_string("CUDA_VISIBLE_DEVICES").c_str());

  pt10::EngineConfig cfg;
  cfg.model_path = bundle;
  cfg.max_concurrency = 1;
  pt10::TopologyHandle th;
  if (is_tp) th.spec = spec;

  // Engine::create 负责 fork worker（TP 时）并建立 RankRuntime；调用前本进程不得初始化 CUDA。
  const auto t_create0 = std::chrono::steady_clock::now();
  auto eng = pt10::Engine::create(cfg, th, *tok);
  const double create_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_create0)
          .count();
  CHECK(eng != nullptr);
  if (eng == nullptr) {
    std::printf("test_engine_ple_real: %d passed, %d failed\n", g_checks, g_failures);
    return 1;
  }
  const pt10::Engine::Info info = eng->info();
  std::printf(
      "[engine-ple-real] engine: topology=%s devices=%zu model=%s vocab=%u context=%u "
      "create_ms=%.1f\n",
      info.topology.c_str(), info.devices.size(), info.model.c_str(), info.vocab, info.context,
      create_ms);
  if (is_tp) {
    CHECK(info.topology == pt10::parallel::to_string(parsed));
    CHECK(info.devices.size() == parsed.n_ranks());
    for (std::uint32_t r = 0; r < parsed.n_ranks() && r < info.devices.size(); ++r) {
      CHECK(info.devices[r].id == parsed.device_ids[r]);
      CHECK(!info.devices[r].name.empty());
    }
  } else {
    CHECK(info.topology == "gpu-model");
    CHECK(info.devices.empty());
  }
  CHECK(info.vocab == 248320);

  // 4) prompt {1,2,3} 贪心 max_tokens（默认 1）真实 PLE 前向。
  const std::vector<int> prompt = {1, 2, 3};
  pt10::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = static_cast<std::uint32_t>(max_tokens);
  const auto t0 = std::chrono::steady_clock::now();
  const std::string out = eng->generate(prompt, sp, nullptr, nullptr);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const pt10::Usage u = eng->last_usage();
  const pt10::RequestTelemetry tel = eng->last_telemetry();

  std::printf(
      "[engine-ple-real] e2e: wall_ms=%.1f prefill_ms=%.1f decode_ms=%.1f ttft_ms=%.1f "
      "completion=%u finish=%s kv_tokens=%llu kv_bytes=%llu tp_exchange_bytes=%llu "
      "peak_device_bytes=%llu text=\"%s\"\n",
      wall_ms, u.prefill_ms, u.decode_ms, u.ttft_ms, u.completion_tokens,
      u.finish_reason.c_str(), static_cast<unsigned long long>(u.kv_tokens_committed),
      static_cast<unsigned long long>(tel.kv_bytes),
      static_cast<unsigned long long>(u.tp_exchange_bytes),
      static_cast<unsigned long long>(u.peak_device_bytes), printable(out).c_str());

  CHECK(u.prompt_tokens == 3);
  CHECK(u.completion_tokens >= 1);
  CHECK(u.completion_tokens <= static_cast<std::uint32_t>(max_tokens));
  CHECK(u.prefill_ms > 0.0);
  CHECK(u.finish_reason == "length" || u.finish_reason == "stop" || u.finish_reason == "eos");
  CHECK(tel.prompt_tokens == u.prompt_tokens);
  CHECK(tel.completion_tokens == u.completion_tokens);
  CHECK(tel.peak_device_bytes == u.peak_device_bytes);
  CHECK(tel.tp_exchange_bytes == u.tp_exchange_bytes);
  CHECK(tel.kv_bytes > 0);
  CHECK(u.kv_tokens_committed >= prompt.size());
  CHECK(u.peak_device_bytes > 0);
  CHECK(u.peak_device_bytes <= nranks * (2ull << 30));  // 每卡 ≤ 2 GiB 保守上界

  // 5) TP 集合通信精确公式（与 test_engine_tp_real 同口径）：
  //    153 次 allreduce × (N-1) × 8192 B + lm_head allgather (N-1) × (vocab/N) × 4 B。
  if (is_tp) {
    const std::uint64_t expected_exchange =
        153ull * (nranks - 1) * 8192ull +
        (nranks - 1) * static_cast<std::uint64_t>(info.vocab / nranks) * 4ull;
    std::printf("[engine-ple-real] expected tp_exchange_bytes=%llu (nranks=%llu)\n",
                static_cast<unsigned long long>(expected_exchange),
                static_cast<unsigned long long>(nranks));
    CHECK(u.tp_exchange_bytes == expected_exchange);
  } else {
    CHECK(u.tp_exchange_bytes == 0);
  }

  // 6) 输出必须与模型层 PLE 基线 top-1=96021 的 decode 一致（与无 PLE 4960 不同）。
  if (max_tokens == 1 && u.completion_tokens == 1) {
    std::printf("[engine-ple-real] expect out=\"%s\" (top1=%d), got=\"%s\" (len %zu)\n",
                printable(expected_ple).c_str(), kPleGoldenTop1, printable(out).c_str(),
                out.size());
    CHECK(out == expected_ple);
  }

  // 主动销毁 Engine：验证 worker 进程组 shutdown 握手 + waitpid 回收（无残留/僵尸）。
  eng.reset();
  std::printf("test_engine_ple_real: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
