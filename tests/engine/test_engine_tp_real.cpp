// SPDX-License-Identifier: Apache-2.0
// tests/engine/pt10_test_engine_tp_real：M4-4 Engine 多 rank TP 真实 bundle 端到端（opt-in）。
//
// 默认（未设 PT10_REAL_ENGINE_TP 或 bundle 不存在）返回 77（CTest SKIP）：只跑无 GPU 的
// 拓扑 dry_run 检查。设 PT10_REAL_ENGINE_TP=1 时，独占 GPU 窗口内跑真实 bundle 多 rank
// 前向（默认 tp2，spec 可用 PT10_ENGINE_TP_SPEC 覆盖，如 tp4；CUDA_VISIBLE_DEVICES 决定
// 可见设备映射）：
//   * Engine::create(model_path=bundle, topology=spec)（fork N-1 worker + GPU 前向）
//   * prompt {1,2,3} 贪心生成 max_tokens（PT10_ENGINE_TP_MAX_TOKENS，默认 1）
//   * 对照单卡 golden top-1（prompt {1,2,3}）：默认无 PLE = 4960（M2-1/M3 golden）；
//     设 PT10_GPU_PLE=1（M5-1/T-16 起 TP 路径支持 PLE）时 = 96021（M4-5/T-14 模型层
//     PLE 基线，logits min/max/mean=-9.4318/8.3547/-0.51023）。检查
//     Usage.tp_exchange_bytes 精确公式 / info().topology / devices / peak_device_bytes /
//     kv_bytes 等。
// 运行前请确认所需 GPU 空闲并持有 /public/src/pt10-gpu.lock；测试本身不碰锁文件。
#include <algorithm>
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
    std::printf("[tp-real] SKIP: bundle 不存在: %s\n", bundle.c_str());
    return 77;
  }

  // 1) 真实分词器（bundle 的 primary 分片）。
  pt10::GgufBundle opened = pt10::GgufBundle::open(bundle);
  const std::string text_gguf = opened.primary().path();
  auto file = pt10::GgufFile::open(text_gguf);
  auto tok = pt10::Tokenizer::from_gguf(file);
  CHECK(tok != nullptr);
  if (tok == nullptr) {
    std::printf("test_engine_tp_real: %d passed, %d failed\n", g_checks, g_failures);
    return 1;
  }
  CHECK(tok->vocab_size() == 248320);

  // 2) 无 GPU 的拓扑校验（dry_run 不 fork、不初始化 CUDA）。
  {
    pt10::EngineConfig cfg;
    cfg.model_path = bundle;
    cfg.dry_run = true;
    pt10::TopologyHandle th;
    th.spec = "tp2";
    auto dry = pt10::Engine::create(cfg, th, *tok);
    CHECK(dry != nullptr);
    CHECK(dry->info().topology.rfind("tp2", 0) == 0);
    bool threw_pp = false;
    try {
      pt10::TopologyHandle bad;
      bad.spec = "2tp2pp";
      (void)pt10::Engine::create(cfg, bad, *tok);
    } catch (const pt10::Error& e) {
      threw_pp = e.code() == pt10::Error::Code::Unsupported;
    }
    CHECK(threw_pp);
    std::printf("[tp-real] dry_run topology=%s devices=%zu\n", dry->info().topology.c_str(),
                dry->info().devices.size());
  }

  // 3) 真实多 rank e2e 需要 opt-in。
  const std::string tp_env = env_string("PT10_REAL_ENGINE_TP");
  if (tp_env.empty() || tp_env == "0") {
    std::printf(
        "[tp-real] SKIP 多 rank e2e：PT10_REAL_ENGINE_TP 未设/为 0（set PT10_REAL_ENGINE_TP=1；"
        "PT10_ENGINE_TP_SPEC 默认 tp2，可用 tp4；需要独占对应 GPU）\n");
    std::printf("test_engine_tp_real: %d passed, %d failed (SKIP e2e)\n", g_checks, g_failures);
    return g_failures == 0 ? 77 : 1;
  }

  const std::string spec_env = env_string("PT10_ENGINE_TP_SPEC");
  const std::string spec = spec_env.empty() ? std::string("tp2") : spec_env;
  int max_tokens = 1;
  if (const char* mt = std::getenv("PT10_ENGINE_TP_MAX_TOKENS")) {
    max_tokens = std::atoi(mt);
  }
  if (max_tokens < 1) max_tokens = 1;
  if (max_tokens > 128) max_tokens = 128;
  pt10::parallel::Topology parsed = pt10::parallel::parse_topology(spec, 0);
  const bool ple_on = gpu_ple_enabled();
  std::printf(
      "[tp-real] spec=%s n_ranks=%u max_tokens=%d PT10_GPU_PLE=%s CUDA_VISIBLE_DEVICES=%s\n",
      spec.c_str(), parsed.n_ranks(), max_tokens, ple_on ? "1" : "0",
      env_string("CUDA_VISIBLE_DEVICES").c_str());

  pt10::EngineConfig cfg;
  cfg.model_path = bundle;
  cfg.max_concurrency = 1;
  pt10::TopologyHandle th;
  th.spec = spec;

  // Engine::create 负责 fork worker 并建立 RankRuntime；调用前本进程不得初始化 CUDA。
  const auto t_create0 = std::chrono::steady_clock::now();
  auto eng = pt10::Engine::create(cfg, th, *tok);
  const double create_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_create0)
          .count();
  CHECK(eng != nullptr);
  if (eng == nullptr) {
    std::printf("test_engine_tp_real: %d passed, %d failed\n", g_checks, g_failures);
    return 1;
  }
  const pt10::Engine::Info info = eng->info();
  std::printf(
      "[tp-real] engine: topology=%s devices=%zu model=%s vocab=%u context=%u create_ms=%.1f\n",
      info.topology.c_str(), info.devices.size(), info.model.c_str(), info.vocab, info.context,
      create_ms);
  CHECK(info.topology.rfind("tp", 0) == 0);
  CHECK(info.topology == pt10::parallel::to_string(parsed));
  CHECK(info.devices.size() == parsed.n_ranks());
  CHECK(info.vocab == 248320);
  for (std::uint32_t r = 0; r < parsed.n_ranks() && r < info.devices.size(); ++r) {
    CHECK(info.devices[r].id == parsed.device_ids[r]);
    CHECK(!info.devices[r].name.empty());
  }

  // prompt：默认 {1,2,3}（与 M2-1/M3 golden 一致）；PT10_ENGINE_TP_PROMPT_TEXT 非空时直接分词；
  // 否则 PT10_ENGINE_TP_PROMPT_LEN > 3 时构造确定性长 prompt（如 2056）。
  const std::string prompt_text = env_string("PT10_ENGINE_TP_PROMPT_TEXT");
  int prompt_len = 3;
  std::vector<int> prompt;
  if (!prompt_text.empty()) {
    prompt = tok->encode(prompt_text, /*add_bos=*/false, /*parse_special=*/true);
    prompt_len = static_cast<int>(prompt.size());
  } else {
    if (const char* pl = std::getenv("PT10_ENGINE_TP_PROMPT_LEN")) {
      const int v = std::atoi(pl);
      if (v >= 3) prompt_len = v;
    }
    if (prompt_len == 3) {
      prompt = {1, 2, 3};
    } else {
      prompt.resize(static_cast<std::size_t>(prompt_len));
      for (int i = 0; i < prompt_len; ++i) {
        prompt[static_cast<std::size_t>(i)] = (i % 997) + 1;
      }
    }
  }
  pt10::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = static_cast<std::uint32_t>(max_tokens);
  std::vector<double> tok_ts_ms;
  tok_ts_ms.reserve(static_cast<std::size_t>(max_tokens));
  const auto t0 = std::chrono::steady_clock::now();
  auto sink = [&](std::string_view) -> bool {
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    tok_ts_ms.push_back(ms);
    return true;
  };
  const std::string out = eng->generate(prompt, sp, sink, nullptr);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const pt10::Usage u = eng->last_usage();
  const pt10::RequestTelemetry tel = eng->last_telemetry();

  std::printf(
      "[tp-real] e2e: prompt=%d wall_ms=%.1f prefill_ms=%.1f decode_ms=%.1f ttft_ms=%.1f "
      "completion=%u finish=%s kv_tokens=%llu kv_bytes=%llu tp_exchange_bytes=%llu "
      "peak_device_bytes=%llu text=\"%s\"\n",
      prompt_len, wall_ms, u.prefill_ms, u.decode_ms, u.ttft_ms, u.completion_tokens,
      u.finish_reason.c_str(), static_cast<unsigned long long>(u.kv_tokens_committed),
      static_cast<unsigned long long>(tel.kv_bytes),
      static_cast<unsigned long long>(u.tp_exchange_bytes),
      static_cast<unsigned long long>(u.peak_device_bytes), printable(out).c_str());
  if (tok_ts_ms.size() >= 3) {
    const double iter0_ms = tok_ts_ms[1] - tok_ts_ms[0];
    std::vector<double> steady;
    for (std::size_t i = 2; i < tok_ts_ms.size(); ++i) {
      steady.push_back(tok_ts_ms[i] - tok_ts_ms[i - 1]);
    }
    std::sort(steady.begin(), steady.end());
    auto pct = [&](double p) -> double {
      const std::size_t idx =
          static_cast<std::size_t>(p * static_cast<double>(steady.size() - 1));
      return steady[idx];
    };
    double sum = 0.0;
    for (double v : steady) sum += v;
    const double mean = sum / static_cast<double>(steady.size());
    std::printf(
        "[tp-real] decode-lat: iter0=%.2f ms | steady(n=%zu) mean=%.2f p10=%.2f p50=%.2f "
        "p90=%.2f ms/tok (%.2f tok/s)\n",
        iter0_ms, steady.size(), mean, pct(0.10), pct(0.50), pct(0.90),
        pct(0.50) > 0.0 ? 1000.0 / pct(0.50) : 0.0);
  }

  CHECK(u.prompt_tokens == static_cast<std::uint32_t>(prompt_len));
  CHECK(u.completion_tokens >= 1);
  CHECK(u.completion_tokens <= static_cast<std::uint32_t>(max_tokens));
  CHECK(u.prefill_ms > 0.0);
  CHECK(u.tp_exchange_bytes > 0);
  CHECK(tel.tp_exchange_bytes == u.tp_exchange_bytes);
  // 真实几何（hidden=2048 → 8192 B/次 allreduce；153 次 allreduce = 120 MoE token-layer
  // + 30 GDN attn + 3 embedding；1 次 lm_head allgather = (tp-1) * (vocab/tp) * 4 B）。
  const std::uint64_t nranks = parsed.n_ranks();
  const std::uint64_t expected_exchange =
      153ull * (nranks - 1) * 8192ull +
      (nranks - 1) * static_cast<std::uint64_t>(info.vocab / nranks) * 4ull;
  std::printf("[tp-real] expected tp_exchange_bytes=%llu (nranks=%llu)\n",
              static_cast<unsigned long long>(expected_exchange),
              static_cast<unsigned long long>(nranks));
  CHECK(u.tp_exchange_bytes == expected_exchange);
  // peak_device_bytes：各参与 rank 本地设备采样峰值之和（见 docs/ENGINE_TP.md §4）。
  CHECK(u.peak_device_bytes > 0);
  CHECK(tel.peak_device_bytes == u.peak_device_bytes);
  const std::uint64_t peak_upper = nranks * (2ull << 30);  // 保守上界：每卡 ≤ 2 GiB
  CHECK(u.peak_device_bytes <= peak_upper);
  CHECK(tel.kv_bytes > 0);
  CHECK(u.kv_tokens_committed >= prompt.size());
  CHECK(u.finish_reason == "length" || u.finish_reason == "stop" || u.finish_reason == "eos");

  // 单 token 贪心 top-1 应与 golden 一致（仅 prompt={1,2,3} 默认用例）：
  if (prompt_text.empty() && prompt_len == 3 && max_tokens == 1 && u.completion_tokens == 1) {
    const int expected_top1 = ple_on ? 96021 : 4960;
    std::vector<int> carry;
    const std::string expected = tok->decode_incremental({expected_top1}, &carry);
    std::printf(
        "[tp-real] golden ple=%d top-1=%d decode=\"%s\" (len %zu), got=\"%s\" (len %zu)\n",
        ple_on ? 1 : 0, expected_top1, printable(expected).c_str(), expected.size(),
        printable(out).c_str(), out.size());
    CHECK(!expected.empty());
    CHECK(out == expected);
  }

  // 主动销毁 Engine：验证 worker 进程组 shutdown 握手 + waitpid 回收（无残留/僵尸）。
  eng.reset();
  std::printf("test_engine_tp_real: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
