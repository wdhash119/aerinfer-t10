// SPDX-License-Identifier: Apache-2.0
// tests/engine：Engine::generate decode 循环与采样器单测（纯主机侧，合成 Profile/权重/分词器）。
// 覆盖：Engine::create(synthetic:*)、prefill+单步、贪心与参考循环一致、采样边界（temp=0、min_p、
// top_k、top_p、repetition/frequency/presence 惩罚）、stop 序列（非流式与流式 holdback）、
// 取消（sink 返回 false / 预置 flag / 解码中 flag）、eos、Usage 与 RequestTelemetry 字段。
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cpu_reference_engine.hpp"
#include "model.hpp"
#include "pt10/arch.hpp"
#include "pt10/engine.hpp"
#include "sampler.hpp"
#include "synthetic_tokenizer.hpp"

// 测试专用：w-api 的 pt10_tokenizer 持有 Tokenizer 基类 ctor/dtor 的正式定义；
// 本测试目标纯主机侧（不链接 pt10_tokenizer / pt10_gguf），在可执行文件内提供同名定义。
namespace pt10 {
Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;
}  // namespace pt10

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

using namespace pt10;
using namespace pt10::engine;
using pt10::test::SyntheticTokenizer;

std::unique_ptr<Engine> make_engine(const SyntheticTokenizer& tok, arch::ModelKind kind,
                                    std::uint64_t weight_seed, std::uint32_t sampling_seed = 0) {
  SyntheticEngineOptions opts;
  opts.profile = model::default_synthetic_profile(kind);
  opts.weight_seed = weight_seed;
  opts.sampling_seed = sampling_seed;
  opts.tokenizer = &tok;
  return create_cpu_reference_engine(std::move(opts));
}

/// 用 CpuReferenceModel 独立跑贪心参考序列（与 Engine 的采样循环解耦，只共享模型前向）。
std::vector<std::uint32_t> reference_greedy(const arch::Profile& p, std::uint64_t weight_seed,
                                            const std::vector<int>& prompt, std::uint32_t n,
                                            std::int32_t eos) {
  auto adapter = arch::create_adapter(p.kind);
  model::SyntheticWeights w(weight_seed, p, *adapter);
  model::CpuReferenceModel m(p, *adapter, w);
  model::Session s;
  m.reset(s);
  std::vector<float> logits;
  m.forward(prompt, 0, s, nullptr, &logits);
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0; i < n; ++i) {
    std::uint32_t best = 0;
    for (std::size_t j = 1; j < logits.size(); ++j) {
      if (logits[j] > logits[best]) best = static_cast<std::uint32_t>(j);
    }
    if (eos >= 0 && static_cast<std::int32_t>(best) == eos) break;
    out.push_back(best);
    m.forward({static_cast<int>(best)}, s.position, s, nullptr, &logits);
  }
  return out;
}

std::string pieces_of(const SyntheticTokenizer& tok, const std::vector<std::uint32_t>& tokens) {
  std::string out;
  for (std::uint32_t t : tokens) out += tok.piece(static_cast<std::int32_t>(t));
  return out;
}

SamplingParams greedy_params(std::uint32_t max_tokens) {
  SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

// -------------------- Engine::create / info --------------------
void test_engine_create_and_info() {
  SyntheticTokenizer tok;
  {
    EngineConfig cfg;
    cfg.model_path = "synthetic:moe";
    cfg.seed = 7;
    auto eng = Engine::create(cfg, TopologyHandle{}, tok);
    CHECK(eng != nullptr);
    const auto info = eng->info();
    CHECK(info.kind == arch::ModelKind::Qwen4ExpMoE);
    CHECK(info.architecture == "qwen4exp");
    CHECK(info.model == "synthetic-moe");
    CHECK(info.vocab == 64);
    CHECK(info.context == 128);
    CHECK(info.kv_capacity_tokens == 128);
    CHECK(info.kv_format == kv::KvFormat::F16);
    CHECK(info.devices.empty());
    CHECK(info.max_concurrency == 1);
    CHECK(info.topology == "cpu-reference");
  }
  {
    EngineConfig cfg;
    cfg.model_path = "synthetic:dense";
    auto eng = Engine::create(cfg, TopologyHandle{}, tok);
    CHECK(eng->info().kind == arch::ModelKind::Qwen4Dense);
    CHECK(eng->info().model == "synthetic-dense");
  }
  {
    EngineConfig cfg;
    cfg.model_path = "synthetic:foo";
    bool threw = false;
    try {
      (void)Engine::create(cfg, TopologyHandle{}, tok);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::InvalidArgument;
    }
    CHECK(threw);
  }
  {
    // 真实路径选路（M2-5）：不存在的 .gguf -> 走真实 bundle 路径，由 pt10_gguf 抛 Error{Io}
    // （旧行为是 Engine 自己抛 Error{Unsupported}）。
    EngineConfig cfg;
    cfg.model_path = "models/qwen4.gguf";
    bool threw = false;
    std::string message;
    try {
      (void)Engine::create(cfg, TopologyHandle{}, tok);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::Io;
      message = e.what();
    }
    CHECK(threw);
    CHECK(message.find("bundle path does not exist") != std::string::npos);
  }
  {
    // 既非 synthetic:* 也不是 .gguf / .gguf-bundle / 目录 -> InvalidArgument（不进入 bundle 打开）
    EngineConfig cfg;
    cfg.model_path = "models/not-a-model.bin";
    bool threw = false;
    try {
      (void)Engine::create(cfg, TopologyHandle{}, tok);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::InvalidArgument;
    }
    CHECK(threw);
  }
  {
    // 空 model_path -> InvalidArgument
    EngineConfig cfg;
    bool threw = false;
    try {
      (void)Engine::create(cfg, TopologyHandle{}, tok);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::InvalidArgument;
    }
    CHECK(threw);
  }
  {
    // 目录形态：目录里没有 .gguf -> 仍走真实路径，pt10_gguf 抛 Error{Io}
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "pt10_test_engine_empty_dir";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    EngineConfig cfg;
    cfg.model_path = dir.string();
    bool threw = false;
    std::string message;
    try {
      (void)Engine::create(cfg, TopologyHandle{}, tok);
    } catch (const Error& e) {
      threw = e.code() == Error::Code::Io;
      message = e.what();
    }
    CHECK(threw);
    CHECK(message.find("no .gguf") != std::string::npos);
    fs::remove_all(dir, ec);
  }
}

// -------------------- 贪心 decode 循环 + Usage/Telemetry --------------------
void test_greedy_decode_and_usage() {
  SyntheticTokenizer tok(-1);
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  const std::uint64_t weight_seed = 7;
  auto eng = make_engine(tok, kind, weight_seed);

  const std::vector<int> prompt = {3, 5, 8};
  const std::uint32_t max_tokens = 6;
  const auto expected_tokens =
      reference_greedy(model::default_synthetic_profile(kind), weight_seed, prompt, max_tokens, -1);
  CHECK(expected_tokens.size() == max_tokens);
  const std::string expected_text = pieces_of(tok, expected_tokens);

  SamplingParams params = greedy_params(max_tokens);
  const std::string text = eng->generate(prompt, params, nullptr, nullptr);
  CHECK(text == expected_text);
  CHECK(!text.empty());

  const Usage usage = eng->last_usage();
  CHECK(usage.prompt_tokens == 3);
  CHECK(usage.completion_tokens == max_tokens);
  CHECK(usage.finish_reason == "length");
  CHECK(usage.prefill_ms > 0.0);
  CHECK(usage.ttft_ms > 0.0);
  CHECK(usage.prefill_tok_per_s > 0.0);
  CHECK(usage.peak_device_bytes == 0);
  CHECK(usage.tp_exchange_bytes == 0);
  CHECK(usage.kv_tokens_committed >= prompt.size());
  CHECK(usage.kv_tokens_committed <= prompt.size() + max_tokens);

  const RequestTelemetry tel = eng->last_telemetry();
  CHECK(tel.prompt_tokens == 3);
  CHECK(tel.completion_tokens == max_tokens);
  CHECK(tel.finish_reason == "length");
  CHECK(tel.total_ms > 0.0);
  CHECK(tel.ttft_ms > 0.0);
  CHECK(tel.kv_bytes > 0);
  CHECK(tel.peak_device_bytes == 0);
  CHECK(tel.tp_exchange_bytes == 0);
  CHECK(tel.request_id.empty());   // generate() 签名无 request_id，由 HTTP 层盖章
  CHECK(tel.endpoint.empty());

  // 确定性：同参数再跑一次文本与计数完全一致
  const std::string text2 = eng->generate(prompt, params, nullptr, nullptr);
  CHECK(text2 == text);
  CHECK(eng->last_usage().completion_tokens == max_tokens);

  // count_tokens：合成 tokenizer 按字节编码
  CHECK(eng->count_tokens("hello") == 5);
  CHECK(eng->count_tokens("") == 0);

  // 空 prompt / 超长 prompt 错误
  bool threw = false;
  try {
    eng->generate({}, params, nullptr, nullptr);
  } catch (const Error& e) {
    threw = e.code() == Error::Code::InvalidArgument;
  }
  CHECK(threw);
  threw = false;
  try {
    std::vector<int> huge(129, 1);
    eng->generate(huge, params, nullptr, nullptr);
  } catch (const Error& e) {
    threw = e.code() == Error::Code::Capacity;
  }
  CHECK(threw);
}

// -------------------- dense kind 也走同一 decode 循环 --------------------
void test_dense_decode() {
  SyntheticTokenizer tok(-1);
  const arch::ModelKind kind = arch::ModelKind::Qwen4Dense;
  const std::uint64_t weight_seed = 7;
  auto eng = make_engine(tok, kind, weight_seed);
  const std::vector<int> prompt = {3, 5, 8};
  const auto expected_tokens =
      reference_greedy(model::default_synthetic_profile(kind), weight_seed, prompt, 5, -1);
  const std::string expected_text = pieces_of(tok, expected_tokens);
  const std::string text = eng->generate(prompt, greedy_params(5), nullptr, nullptr);
  CHECK(text == expected_text);
  CHECK(eng->last_usage().completion_tokens == 5);
  CHECK(eng->last_usage().finish_reason == "length");
}

// -------------------- 流式输出一致性 --------------------
void test_streaming_pieces() {
  SyntheticTokenizer tok(-1);
  const std::uint64_t weight_seed = 7;
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  auto eng = make_engine(tok, kind, weight_seed);
  const std::vector<int> prompt = {3, 5, 8};
  const std::uint32_t max_tokens = 6;

  std::string streamed;
  int chunks = 0;
  bool all_nonempty = true;
  TokenSink sink = [&](std::string_view piece) {
    ++chunks;
    if (piece.empty()) all_nonempty = false;
    streamed.append(piece.data(), piece.size());
    return true;
  };
  const std::string text = eng->generate(prompt, greedy_params(max_tokens), sink, nullptr);
  CHECK(text == streamed);
  CHECK(chunks >= 1);
  CHECK(all_nonempty);
  CHECK(eng->last_usage().finish_reason == "length");
  CHECK(eng->last_telemetry().ttft_ms > 0.0);
}

// -------------------- stop 序列 --------------------
void test_stop_sequence() {
  SyntheticTokenizer tok(-1);
  const std::uint64_t weight_seed = 7;
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  auto eng = make_engine(tok, kind, weight_seed);
  const std::vector<int> prompt = {3, 5, 8};

  // 先拿到 10 token 的贪心输出作为基串
  const auto base_tokens = reference_greedy(model::default_synthetic_profile(kind), weight_seed,
                                            prompt, 10, -1);
  const std::string base_text = pieces_of(tok, base_tokens);
  CHECK(base_text.size() >= 4);
  const std::string stop = base_text.substr(1, 2);
  const std::size_t expected_pos = base_text.find(stop);
  CHECK(expected_pos != std::string::npos);
  const std::string expected_cut = base_text.substr(0, expected_pos);

  // 非流式
  SamplingParams params = greedy_params(10);
  params.stop = {stop};
  const std::string out = eng->generate(prompt, params, nullptr, nullptr);
  CHECK(out == expected_cut);
  const Usage usage = eng->last_usage();
  CHECK(usage.finish_reason == "stop");
  CHECK(usage.completion_tokens <= 10);
  CHECK(eng->last_telemetry().finish_reason == "stop");

  // 流式：不得泄漏 stop 序列文本，拼接后仍等于截断结果
  std::string streamed;
  TokenSink sink = [&](std::string_view piece) {
    streamed.append(piece.data(), piece.size());
    return true;
  };
  const std::string out_stream = eng->generate(prompt, params, sink, nullptr);
  CHECK(out_stream == expected_cut);
  CHECK(streamed == expected_cut);
  CHECK(streamed.find(stop) == std::string::npos);
  CHECK(eng->last_usage().finish_reason == "stop");
}

// -------------------- 取消 --------------------
void test_cancel() {
  SyntheticTokenizer tok(-1);
  const std::uint64_t weight_seed = 7;
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  const std::vector<int> prompt = {3, 5, 8};
  const auto full_tokens = reference_greedy(model::default_synthetic_profile(kind), weight_seed,
                                            prompt, 20, -1);
  const std::string full_text = pieces_of(tok, full_tokens);
  CHECK(full_tokens.size() == 20);

  // 1) sink 返回 false：停止并标 cancelled
  {
    auto eng = make_engine(tok, kind, weight_seed);
    std::string streamed;
    int calls = 0;
    TokenSink sink = [&](std::string_view piece) {
      ++calls;
      streamed.append(piece.data(), piece.size());
      return false;  // 客户端断开
    };
    const std::string out = eng->generate(prompt, greedy_params(20), sink, nullptr);
    const Usage usage = eng->last_usage();
    CHECK(usage.finish_reason == "cancelled");
    CHECK(usage.completion_tokens >= 1);
    CHECK(usage.completion_tokens < 20);
    CHECK(eng->last_telemetry().finish_reason == "cancelled");
    CHECK(calls == 1);
    CHECK(out == streamed);
    CHECK(out.size() < full_text.size());
    CHECK(full_text.rfind(out, 0) == 0);  // 被取消的输出是完整输出的前缀
  }

  // 2) 预置 cancel flag：不做 prefill、不产 token
  {
    auto eng = make_engine(tok, kind, weight_seed);
    std::atomic<bool> flag{true};
    const std::string out = eng->generate(prompt, greedy_params(20), nullptr, &flag);
    CHECK(out.empty());
    const Usage usage = eng->last_usage();
    CHECK(usage.finish_reason == "cancelled");
    CHECK(usage.completion_tokens == 0);
    CHECK(usage.prompt_tokens == 3);
    CHECK(usage.kv_tokens_committed == 0);
  }

  // 3) 解码中途由 sink 置 flag：下一轮迭代顶检到后停止
  {
    auto eng = make_engine(tok, kind, weight_seed);
    std::atomic<bool> flag{false};
    std::string streamed;
    int calls = 0;
    TokenSink sink = [&](std::string_view piece) {
      ++calls;
      streamed.append(piece.data(), piece.size());
      flag.store(true);
      return true;
    };
    const std::string out = eng->generate(prompt, greedy_params(20), sink, &flag);
    const Usage usage = eng->last_usage();
    CHECK(usage.finish_reason == "cancelled");
    CHECK(usage.completion_tokens >= 1);
    CHECK(usage.completion_tokens < 20);
    CHECK(out == streamed);
    CHECK(full_text.rfind(out, 0) == 0);
  }
}

// -------------------- eos --------------------
void test_eos() {
  const std::uint64_t weight_seed = 7;
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  const std::vector<int> prompt = {3, 5, 8};
  // 先算第一步的贪心 token，把合成 tokenizer 的 eos 设成它
  const auto first = reference_greedy(model::default_synthetic_profile(kind), weight_seed, prompt, 1, -1);
  CHECK(first.size() == 1);
  SyntheticTokenizer tok(static_cast<std::int32_t>(first[0]));
  auto eng = make_engine(tok, kind, weight_seed);
  const std::string out = eng->generate(prompt, greedy_params(5), nullptr, nullptr);
  CHECK(out.empty());
  const Usage usage = eng->last_usage();
  CHECK(usage.finish_reason == "eos");
  CHECK(usage.completion_tokens == 0);
  CHECK(usage.prompt_tokens == 3);
  CHECK(eng->last_telemetry().finish_reason == "eos");
}

// -------------------- 多步 decode 与多轮 generate（reset / position / prefill 语义） --------------------
// 覆盖：
//   1) prefill 后逐 token 多步 decode 的状态推进：第 k 个贪心 token 与「把前 k-1 个 token
//      追加回 prompt 后重新 prefill」的第一个 token 一致（decode 步进的 KV/GDN 状态与一次性
//      prefill 等价，state.position 每步只前进 1）；
//   2) 每次 generate 入口 reset：同一实例先跑一段生成，再换一个不同长度的 prompt，结果必须与
//      全新实例逐字一致，usage.kv_tokens_committed 只反映本次调用（不跨调用累计）；
//   3) 提前结束（stop 截断）的 generate 之后，下一次 generate 仍从 position=0 干净状态开始。
void test_multi_step_and_multi_turn() {
  SyntheticTokenizer tok(-1);
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  const std::uint64_t weight_seed = 7;
  const arch::Profile prof = model::default_synthetic_profile(kind);
  const std::vector<int> prompt = {3, 5, 8};
  const std::uint32_t kSteps = 8;
  const auto full_tokens = reference_greedy(prof, weight_seed, prompt, kSteps, -1);
  CHECK(full_tokens.size() == kSteps);
  const std::string full_text = pieces_of(tok, full_tokens);

  auto eng = make_engine(tok, kind, weight_seed);
  const std::string text = eng->generate(prompt, greedy_params(kSteps), nullptr, nullptr);
  CHECK(text == full_text);
  {
    // 3 个 prompt token prefill + 前 7 个生成 token 回流 decode；最后一个 token 达成
    // max_tokens 后不再回流（完成循环前 break）。
    const Usage u = eng->last_usage();
    CHECK(u.prompt_tokens == prompt.size());
    CHECK(u.completion_tokens == kSteps);
    CHECK(u.kv_tokens_committed == prompt.size() + kSteps - 1);
  }

  // 1) 多步 decode 与逐步重新 prefill 等价
  for (std::uint32_t k = 2; k <= kSteps; ++k) {
    std::vector<int> prefix = prompt;
    for (std::uint32_t j = 0; j + 1 < k; ++j) prefix.push_back(static_cast<int>(full_tokens[j]));
    const std::string one = eng->generate(prefix, greedy_params(1), nullptr, nullptr);
    const std::vector<std::uint32_t> want = {full_tokens[k - 1]};
    CHECK(one == pieces_of(tok, want));
    const Usage u = eng->last_usage();
    CHECK(u.prompt_tokens == prefix.size());
    CHECK(u.completion_tokens == 1);
    // max_tokens=1：prefill 后 sample 出该 token 就结束，不回流，位置=prefix 长度
    CHECK(u.kv_tokens_committed == prefix.size());
  }

  // 2) 多轮 generate：同一实例换不同长度 prompt，结果与全新实例一致（reset 把 position 归零）
  const std::vector<int> prompt_b = {9, 4, 7, 2, 6};
  const auto exp_b = reference_greedy(prof, weight_seed, prompt_b, 5, -1);
  CHECK(exp_b.size() == 5);
  const std::string exp_b_text = pieces_of(tok, exp_b);
  {
    auto fresh = make_engine(tok, kind, weight_seed);
    const std::string from_fresh =
        fresh->generate(prompt_b, greedy_params(5), nullptr, nullptr);
    CHECK(from_fresh == exp_b_text);
    // eng 此刻的 session 留着上一次调用的 KV/GDN 状态（prefix 长度 10），generate 入口必须 reset
    const std::string reused = eng->generate(prompt_b, greedy_params(5), nullptr, nullptr);
    CHECK(reused == from_fresh);
    const Usage u = eng->last_usage();
    CHECK(u.prompt_tokens == prompt_b.size());
    CHECK(u.completion_tokens == 5);
    CHECK(u.kv_tokens_committed == prompt_b.size() + 4);
  }

  // 2b) 同一实例两轮不同问题各自可复现：轮 1 再跑一次仍与参考一致
  {
    const std::string again =
        eng->generate(prompt_b, greedy_params(5), nullptr, nullptr);
    CHECK(again == exp_b_text);
    const std::string back = eng->generate(prompt, greedy_params(kSteps), nullptr, nullptr);
    CHECK(back == full_text);
  }

  // 3) 被 stop 提前截断后，下一次 generate 仍从干净状态开始
  {
    SamplingParams sp = greedy_params(kSteps);
    sp.stop = {pieces_of(tok, {full_tokens[0]})};
    const std::string cut = eng->generate(prompt, sp, nullptr, nullptr);
    CHECK(cut.empty());
    CHECK(eng->last_usage().finish_reason == "stop");
    CHECK(eng->last_usage().completion_tokens == 1);
    CHECK(eng->last_usage().kv_tokens_committed == prompt.size());
    const std::string after = eng->generate(prompt, greedy_params(kSteps), nullptr, nullptr);
    CHECK(after == full_text);
  }
}

// -------------------- 采样器边界 --------------------
void test_sampler_boundaries() {
  std::mt19937_64 rng(42);
  SamplerBuffer empty;

  // temp=0 贪心
  {
    std::vector<float> logits = {0.1f, 3.0f, 2.0f};
    SamplingParams p;
    p.temperature = 0.0f;
    CHECK(sample_token(logits, p, empty, rng) == 1);
    CHECK(p.greedy());
  }
  // repetition_penalty 改变贪心结果
  {
    std::vector<float> logits = {2.0f, 1.0f, 0.0f};
    SamplingParams p;
    p.temperature = 0.0f;
    CHECK(sample_token(logits, p, empty, rng) == 0);
    SamplerBuffer buf;
    buf.ensure(3);
    buf.observe(0);
    buf.observe(0);
    p.repetition_penalty = 4.0f;  // 2.0 / 4 = 0.5 < 1.0
    CHECK(sample_token(logits, p, buf, rng) == 1);
  }
  // frequency_penalty 改变贪心结果
  {
    std::vector<float> logits = {2.0f, 1.5f, 0.0f};
    SamplerBuffer buf;
    buf.ensure(3);
    buf.observe(0);
    buf.observe(0);
    buf.observe(0);
    SamplingParams p;
    p.temperature = 0.0f;
    p.frequency_penalty = 0.5f;  // 2.0 - 1.5 = 0.5 < 1.5
    CHECK(sample_token(logits, p, buf, rng) == 1);
  }
  // presence_penalty 改变贪心结果
  {
    std::vector<float> logits = {2.0f, 1.0f};
    SamplerBuffer buf;
    buf.ensure(2);
    buf.observe(0);
    SamplingParams p;
    p.temperature = 0.0f;
    p.presence_penalty = 1.5f;  // 2.0 - 1.5 = 0.5 < 1.0
    CHECK(sample_token(logits, p, buf, rng) == 1);
  }
  // min_p 截断：只保留 >= min_p * max_prob 的候选
  {
    std::vector<float> logits = {static_cast<float>(std::log(0.7)),
                                 static_cast<float>(std::log(0.2)),
                                 static_cast<float>(std::log(0.1))};
    SamplingParams p;
    p.temperature = 1.0f;
    p.min_p = 0.5f;  // 0.7*0.5=0.35 -> 只剩 index 0
    std::mt19937_64 r2(7);
    for (int i = 0; i < 200; ++i) CHECK(sample_token(logits, p, empty, r2) == 0);
  }
  // top_k=1 等价贪心
  {
    std::vector<float> logits = {0.2f, 1.7f, 0.9f, -1.0f};
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 1;
    std::mt19937_64 r2(11);
    for (int i = 0; i < 50; ++i) CHECK(sample_token(logits, p, empty, r2) == 1);
  }
  // top_p 截断：probs [0.5,0.3,0.15,0.05]，top_p=0.75 保留前 2 个
  {
    std::vector<float> logits = {static_cast<float>(std::log(0.5)),
                                 static_cast<float>(std::log(0.3)),
                                 static_cast<float>(std::log(0.15)),
                                 static_cast<float>(std::log(0.05))};
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.75f;
    std::mt19937_64 r2(13);
    bool seen[2] = {false, false};
    for (int i = 0; i < 300; ++i) {
      const std::uint32_t t = sample_token(logits, p, empty, r2);
      CHECK(t == 0 || t == 1);
      if (t < 2) seen[t] = true;
    }
    CHECK(seen[0] && seen[1]);
  }
  // top_p=0.45：第一个累积 0.5 >= 0.45 -> 只保留 index 0
  {
    std::vector<float> logits = {static_cast<float>(std::log(0.5)),
                                 static_cast<float>(std::log(0.3)),
                                 static_cast<float>(std::log(0.2))};
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.45f;
    std::mt19937_64 r2(17);
    for (int i = 0; i < 50; ++i) CHECK(sample_token(logits, p, empty, r2) == 0);
  }
  // 无截断（min_p=0, top_p=1, top_k=-1）时 4 个等概率 token 都可能被采到
  {
    std::vector<float> logits = {0.0f, 0.0f, 0.0f, 0.0f};
    SamplingParams p;
    p.temperature = 1.0f;
    std::mt19937_64 r2(19);
    bool seen[4] = {false, false, false, false};
    for (int i = 0; i < 400; ++i) {
      const std::uint32_t t = sample_token(logits, p, empty, r2);
      CHECK(t < 4);
      seen[t] = true;
    }
    CHECK(seen[0] && seen[1] && seen[2] && seen[3]);
  }
  // 固定 seed 的采样确定性：同 rng 初态 -> 同序列
  {
    std::vector<float> logits = {1.0f, 0.5f, 0.25f, -0.5f};
    SamplingParams p;
    p.temperature = 0.8f;
    p.top_p = 0.9f;
    std::mt19937_64 a(123), b(123);
    std::vector<std::uint32_t> sa, sb;
    for (int i = 0; i < 12; ++i) {
      sa.push_back(sample_token(logits, p, empty, a));
      sb.push_back(sample_token(logits, p, empty, b));
    }
    CHECK(sa == sb);
  }
  // 自定义均匀数：rng 固定时 min_p=0 的采样结果可复现
  {
    std::vector<float> logits = {0.0f, 0.0f};
    SamplingParams p;
    p.temperature = 1.0f;
    std::mt19937_64 a(5), b(5);
    const std::uint32_t t1 = sample_token(logits, p, empty, a);
    const std::uint32_t t2 = sample_token(logits, p, empty, b);
    CHECK(t1 == t2);
  }
  // 采样引擎侧不同 seed 会产生不同序列（20 token，温度 0.8）
  {
    SyntheticTokenizer tok(-1);
    const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
    auto eng_a = make_engine(tok, kind, 7, 100);
    auto eng_b = make_engine(tok, kind, 7, 200);
    SamplingParams p;
    p.temperature = 0.8f;
    p.top_p = 0.95f;
    p.max_tokens = 20;
    const std::string ta = eng_a->generate({3, 5, 8}, p, nullptr, nullptr);
    const std::string tb = eng_b->generate({3, 5, 8}, p, nullptr, nullptr);
    CHECK(!ta.empty() && !tb.empty());
    CHECK(ta != tb);
    // 同 seed 复现
    const std::string ta2 = eng_a->generate({3, 5, 8}, p, nullptr, nullptr);
    CHECK(ta2 == ta);
  }
}

// -------------------- 并发 generate 串行保护（M5-2） --------------------
// 同一 Engine 被多个请求线程同时调用（max_concurrency > 1 时 ModelRegistry::lease 放行）
// 必须串行化：ReferenceEngine::generate 内锁把 forward/状态访问序列化，结果与单独运行一致。
void test_concurrent_generate_serialized() {
  SyntheticTokenizer tok(-1);
  const arch::ModelKind kind = arch::ModelKind::Qwen4ExpMoE;
  const std::uint64_t weight_seed = 7;
  EngineConfig cfg;
  cfg.model_path = "synthetic:moe";
  cfg.seed = weight_seed;
  cfg.max_concurrency = 2;
  auto eng = Engine::create(cfg, TopologyHandle{}, tok);
  CHECK(eng != nullptr);
  CHECK(eng->info().max_concurrency == 2);

  const std::vector<int> prompt_a = {3, 5, 8};
  const std::vector<int> prompt_b = {11, 2, 7};
  const std::uint32_t max_tokens = 4;
  const std::string expected_a =
      pieces_of(tok, reference_greedy(model::default_synthetic_profile(kind), weight_seed,
                                      prompt_a, max_tokens, -1));
  const std::string expected_b =
      pieces_of(tok, reference_greedy(model::default_synthetic_profile(kind), weight_seed,
                                      prompt_b, max_tokens, -1));
  CHECK(!expected_a.empty());
  CHECK(!expected_b.empty());
  CHECK(expected_a != expected_b);

  std::string got_a, got_b;
  std::atomic<bool> threw{false};
  std::thread ta([&] {
    try {
      got_a = eng->generate(prompt_a, greedy_params(max_tokens), nullptr, nullptr);
      (void)eng->last_usage();
      (void)eng->last_telemetry();
    } catch (...) {
      threw = true;
    }
  });
  std::thread tb([&] {
    try {
      got_b = eng->generate(prompt_b, greedy_params(max_tokens), nullptr, nullptr);
      (void)eng->last_usage();
      (void)eng->last_telemetry();
    } catch (...) {
      threw = true;
    }
  });
  ta.join();
  tb.join();
  CHECK(!threw.load());
  CHECK(got_a == expected_a);
  CHECK(got_b == expected_b);
  // 并发后引擎仍可用，结果依旧确定
  const std::string again = eng->generate(prompt_a, greedy_params(max_tokens), nullptr, nullptr);
  CHECK(again == expected_a);
}

}  // namespace

int main() {
  std::fprintf(stderr, "[engine] create_and_info\n");
  test_engine_create_and_info();
  std::fprintf(stderr, "[engine] greedy_decode_and_usage\n");
  test_greedy_decode_and_usage();
  std::fprintf(stderr, "[engine] dense_decode\n");
  test_dense_decode();
  std::fprintf(stderr, "[engine] streaming_pieces\n");
  test_streaming_pieces();
  std::fprintf(stderr, "[engine] stop_sequence\n");
  test_stop_sequence();
  std::fprintf(stderr, "[engine] multi_step_and_multi_turn\n");
  test_multi_step_and_multi_turn();
  std::fprintf(stderr, "[engine] cancel\n");
  test_cancel();
  std::fprintf(stderr, "[engine] eos\n");
  test_eos();
  std::fprintf(stderr, "[engine] sampler_boundaries\n");
  test_sampler_boundaries();
  std::fprintf(stderr, "[engine] concurrent_generate_serialized\n");
  test_concurrent_generate_serialized();
  std::printf("test_engine: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
