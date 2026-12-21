// SPDX-License-Identifier: Apache-2.0
// HttpServer：api::Server 的具体实现（socket + 线程池 per-connection）。
// 冻结头没给 tokenizer 注入口，故用具体类的 set_tokenizer（serve 与测试使用）；
// 纯 api::Server 使用者仍可走 ModelRegistry + set_generate_hook 完全自定义。
#pragma once

#include <memory>

#include "pt10/api.hpp"

namespace pt10::api {

class HttpServer final : public Server {
 public:
  static std::unique_ptr<HttpServer> create(const ServerConfig& cfg, ModelRegistry& models);

  /// 默认生成钩子用它做 prompt 编码（chat template + BPE）。不设则默认钩子报 500。
  void set_tokenizer(std::shared_ptr<const Tokenizer> tok);
  std::shared_ptr<const Tokenizer> tokenizer() const;

  /// SSE 心跳空闲间隔（秒）。不调本函数的生产路径保持默认 15 秒（docs/API.md）。
  /// <=0 = 关闭心跳。冻结头 include/pt10/api.hpp 的 ServerConfig 不带这个字段（已冻结），
  /// 所以按 set_tokenizer 的先例走具体类注入口，只给 serve 与测试用。
  void set_sse_heartbeat_interval_seconds(int seconds);
  int sse_heartbeat_interval_seconds() const;

  void set_vision_enabled(bool enabled);
  bool vision_enabled() const;
  void set_vision_model_path(std::string path);

  void set_generate_hook(GenerateFn hook) override;
  void start(bool block) override;
  void stop() override;
  std::uint16_t bound_port() const override;
  Stats stats() const override;

  // 注意：冻结头里 ~Server() 非虚，这里不能标 override。
  ~HttpServer();
  HttpServer(HttpServer&&) noexcept;
  HttpServer& operator=(HttpServer&&) noexcept;
  class Impl;
 private:
  HttpServer();
  std::shared_ptr<Impl> impl_;
};

}  // namespace pt10::api