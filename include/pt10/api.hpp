// SPDX-License-Identifier: Apache-2.0
// HTTP 层契约：OpenAI 与 Anthropic 两套语义 + SSE。DTO 与错误形状分开定义，
// 因为两者的错误结构不兼容（OpenAI 是 {"error":{message,type,code}}，
// Anthropic 是 {"type":"error","error":{"type","message"}}）。
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/engine.hpp"
#include "pt10/tokenizer.hpp"

namespace pt10::api {

namespace routes {
inline constexpr const char* kOpenAiChat = "/v1/chat/completions";
inline constexpr const char* kOpenAiCompletions = "/v1/completions";
inline constexpr const char* kOpenAiModels = "/v1/models";
inline constexpr const char* kAnthropicMessages = "/v1/messages";
inline constexpr const char* kAnthropicCountTokens = "/v1/messages/count_tokens";
inline constexpr const char* kHealth = "/health";
}  // namespace routes

struct ServerConfig {
  std::string bind_address = "127.0.0.1";
  std::uint16_t port = 8080;
  std::vector<std::string> api_keys;      ///< 空 = 不校验
  std::size_t max_body_bytes = 32u << 20;
  std::uint32_t default_max_tokens = 1024;
  std::uint32_t max_max_tokens = 0;       ///< 0 = 不额外限制
  bool require_anthropic_version = true;  ///< 缺 anthropic-version 头即 400
  std::string sse_heartbeat_comment = ": keepalive\n\n";
  std::size_t sse_flush_bytes = 0;        ///< 0 = 每事件立即 flush
};

enum class ApiFamily : std::uint8_t { OpenAi, Anthropic };

/// 归一化的生成请求：两个族的 DTO 先转成它，生成路径只有一份。
struct GenerationRequest {
  ApiFamily family = ApiFamily::OpenAi;
  std::string request_id;
  std::string model;
  std::vector<Message> messages;
  std::string raw_prompt;                 ///< /v1/completions 用
  SamplingParams sampling;
  bool stream = false;
  bool include_usage = false;             ///< OpenAI stream_options.include_usage
  std::atomic<bool> cancel_flag;
};

/// SSE 出口。Anthropic 必须发 message_start / content_block_start / content_block_delta /
/// content_block_stop / message_delta / message_stop（含 ping）；OpenAI 只发 data: 行 + [DONE]。
class SseWriter {
 public:
  virtual ~SseWriter() = default;
  /// name 为空表示 OpenAI 风格（只有 data 行）。
  virtual bool event(std::string_view name, std::string_view data_json) = 0;
  virtual bool comment(std::string_view text) = 0;
  virtual bool client_disconnected() const = 0;
};

/// 统一响应体：HTTP 层负责按 family 序列化成各家 JSON 形状。
struct GenerationResponse {
  std::string text;
  std::string finish_reason;  ///< stop | length | eos | cancelled
  Usage usage;
  std::string model_canonical;
};

struct ApiError {
  int http_status = 500;
  ApiFamily family = ApiFamily::OpenAi;
  std::string type;     ///< OpenAI: invalid_request_error / not_found_error ...
  std::string code;     ///< Anthropic: invalid_request_error / authentication_error / ...
  std::string message;
  std::string request_id;
};

/// 把 pt10::Error 与解析异常映射成两家的错误形状（含 HTTP 状态）。
ApiError map_error(const Error& e, ApiFamily family, std::string_view request_id);

/// 模型注册表：名称 -> 已加载引擎。v0 允许一个模型多拓扑实例。
class ModelRegistry {
 public:
  ModelRegistry();
  ~ModelRegistry();

  struct Entry {
    std::string alias;      ///< 对外暴露的模型名
    Engine::Info info;
  };
  void add(const std::string& alias, std::unique_ptr<Engine> engine);
  bool has(const std::string& alias) const;
  std::vector<Entry> list() const;
  /// 取一个可用实例（并发受 max_concurrency 限制；满载时排队或 429）。
  Engine& lease(const std::string& alias);
  void release(const std::string& alias) noexcept;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

/// 生成入口注入点：HTTP 层不直接依赖 Engine，便于 MockEngine 先验证全链路。
using GenerateFn =
    std::function<void(const GenerationRequest&, SseWriter*, GenerationResponse&)>;

class Server {
 public:
  Server();
  ~Server();

  static std::unique_ptr<Server> create(const ServerConfig& cfg, ModelRegistry& models);
  /// 覆盖生成入口（测试用 MockEngine）。默认走 ModelRegistry。
  virtual void set_generate_hook(GenerateFn hook) = 0;

  virtual void start(bool block) = 0;
  virtual void stop() = 0;
  virtual std::uint16_t bound_port() const = 0;

  /// 请求计数与错误率，供 /health 与遥测行使用。
  struct Stats {
    std::uint64_t requests = 0, sse_streams = 0, errors = 0, cancelled = 0;
  };
  virtual Stats stats() const = 0;
};

/// 两家的 chat template 差异：Anthropic 的 system 是顶层字段、OpenAI 是 messages[0]；
/// 归一化到 GenerationRequest 时用它。
std::vector<Message> normalize_anthropic_system(const std::string& system_text,
                                                std::vector<Message> messages);

}  // namespace pt10::api
