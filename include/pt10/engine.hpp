// SPDX-License-Identifier: Apache-2.0
// 引擎门面：HTTP 层只依赖本文件 + tokenizer.hpp，不碰模型细节。
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/kv.hpp"
#include "pt10/tokenizer.hpp"

namespace pt10 {

struct EngineConfig {
  std::string model_path;                 ///< .gguf 文件或 bundle 目录
  std::string ple_path;                   ///< 空 = 从 bundle 内定位
  std::uint32_t max_context = 0;          ///< 0 = 取模型训练上下文
  std::uint32_t max_concurrency = 1;      ///< v0 以 1 为主，>1 允许但无连续批处理
  kv::KvFormat kv_format = kv::KvFormat::F16;
  std::uint32_t kv_page_tokens = 64;
  std::size_t non_kv_arena_bytes = 0;     ///< 0 = 自动按显存余量推
  std::size_t kv_arena_bytes = 0;
  bool dry_run = false;                   ///< 只报结构/容量/可行性，不加载权重
  std::uint32_t seed = 0;
  std::string log_level = "info";
};

struct SamplingParams {
  float temperature = 1.0f;
  float top_p = 1.0f;
  float min_p = 0.0f;
  int top_k = -1;
  std::uint32_t max_tokens = 0;           ///< 0 = 到上下文上限
  std::vector<std::string> stop;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  std::uint32_t seed = 0;                 ///< 0 = 引擎配置的 seed
  bool greedy() const noexcept { return temperature <= 0.0f; }
};

/// 流式回调，收到的是**已增量解码的文本片段**（引擎负责跨 token 的 UTF-8 续接）。
/// 返回 false 表示客户端断开/取消，引擎应立即停止并在 Usage 里标 stopped=cancelled。
using TokenSink = std::function<bool(std::string_view piece)>;

struct Usage {
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
  double prefill_ms = 0.0;
  double ttft_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_per_s = 0.0;
  double prefill_tok_per_s = 0.0;
  std::uint64_t peak_device_bytes = 0;
  std::uint64_t kv_tokens_committed = 0;
  std::uint64_t tp_exchange_bytes = 0;
  std::string finish_reason;  ///< "stop" | "length" | "eos" | "cancelled"
};

/// 每个请求的结构化性能行（对齐 seppia 的每请求一行遥测思路，这里自研）。
struct RequestTelemetry {
  std::string request_id;
  std::string endpoint;     ///< "openai_chat" | "anthropic_messages"
  std::uint32_t prompt_tokens = 0, completion_tokens = 0;
  double ttft_ms = 0.0, total_ms = 0.0;
  std::uint64_t peak_device_bytes = 0;
  std::uint64_t kv_bytes = 0, tp_exchange_bytes = 0;
  std::string finish_reason;
};

/// 拓扑句柄：HTTP 层可以按模型传拓扑字符串，引擎解析后持有。
struct TopologyHandle {
  std::string spec;  ///< parallel::parse_topology 的输入串；空 = 单卡
};

class Engine {
 public:
  struct Info {
    std::string model;
    std::string architecture;      ///< GGUF 的 general.architecture
    arch::ModelKind kind = arch::ModelKind::Unknown;
    std::uint32_t context = 0;
    std::uint32_t vocab = 0;
    kv::KvFormat kv_format = kv::KvFormat::F16;
    std::uint32_t kv_capacity_tokens = 0;
    std::vector<DeviceInfo> devices;
    std::uint32_t max_concurrency = 1;
    std::string topology;          ///< parallel::to_string
  };

  Engine();
  virtual ~Engine();

  /// 加载权重并建立 rank。dry_run 时只做 profile/容量/可行性检查。
  static std::unique_ptr<Engine> create(const EngineConfig& cfg, const TopologyHandle& topo,
                                        const Tokenizer& tok);

  virtual Info info() const = 0;
  /// 非流式与流式同一入口：sink 为空即非流式。返回完整文本。
  virtual std::string generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                               const TokenSink& sink, std::atomic<bool>* cancel_flag) = 0;
  virtual Usage last_usage() const = 0;
  virtual RequestTelemetry last_telemetry() const = 0;

  /// 只算 token 数（Anthropic 的 count_tokens 用）。
  virtual std::uint32_t count_tokens(std::string_view text) const = 0;
};

}  // namespace pt10
