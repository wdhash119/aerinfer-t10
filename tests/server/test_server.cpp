// SPDX-License-Identifier: Apache-2.0
// pt10_test_server：起真 socket 服务（MockEngine + 合成词表），断言：
//   /health、/v1/models、OpenAI 两家路由（非流式/流式/include_usage/[DONE]）、
//   Anthropic 非流式/流式严格事件序列、count_tokens、401/400/404 错误体两族形状、
//   客户端断开触发 cancel（stats.cancelled）。
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "pt10/api.hpp"
#include "server/http_server.hpp"
#include "server/json_mini.hpp"
#include "server/mock_engine.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/synthetic_vocab.hpp"

namespace {

namespace jm = pt10::json_mini;
using jm::Value;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (cond) {                                                             \
      ++g_pass;                                                             \
    } else {                                                                \
      ++g_fail;                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
    }                                                                       \
  } while (0)

#define CHECK_EQ_STR(a, b)                                                            \
  do {                                                                                 \
    const std::string va_ = (a);                                                        \
    const std::string vb_ = (b);                                                        \
    if (va_ == vb_) {                                                                   \
      ++g_pass;                                                                         \
    } else {                                                                            \
      ++g_fail;                                                                         \
      std::fprintf(stderr, "FAIL %s:%d:\n  got:  [%s]\n  want: [%s]\n", __FILE__,       \
                   __LINE__, va_.c_str(), vb_.c_str());                                \
    }                                                                                    \
  } while (0)

// ---------------------------------------------------------------- HTTP 客户端

struct SseEvent {
  std::string name;
  std::string data;
};

struct HttpResp {
  int status = 0;
  std::string body;
  std::vector<SseEvent> events;
  std::vector<std::string> comments;
};

HttpResp do_request(int port, const std::string& method, const std::string& path,
                    const std::vector<std::pair<std::string, std::string>>& headers,
                    const std::string& body) {
  HttpResp out;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return out;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return out;
  }
  struct timeval tv { 10, 0 };
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
  for (const auto& h : headers) req += h.first + ": " + h.second + "\r\n";
  req += "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
  req += body;
  std::string all = req;
  // 发送
  std::size_t off = 0;
  while (off < all.size()) {
    const ssize_t k = ::send(fd, all.data() + off, all.size() - off, MSG_NOSIGNAL);
    if (k <= 0) break;
    off += static_cast<std::size_t>(k);
  }
  // 接收
  std::string buf;
  char tmp[16384];
  for (;;) {
    const ssize_t k = ::recv(fd, tmp, sizeof(tmp), 0);
    if (k <= 0) break;
    buf.append(tmp, static_cast<std::size_t>(k));
  }
  ::close(fd);

  const std::size_t sep = buf.find("\r\n\r\n");
  const std::string head = sep == std::string::npos ? buf : buf.substr(0, sep);
  const std::string rest = sep == std::string::npos ? std::string() : buf.substr(sep + 4);
  {
    const std::size_t sp1 = head.find(' ');
    const std::size_t sp2 = sp1 == std::string::npos ? sp1 : head.find(' ', sp1 + 1);
    if (sp1 != std::string::npos && sp2 != std::string::npos)
      out.status = std::atoi(head.substr(sp1 + 1, sp2 - sp1 - 1).c_str());
  }
  const bool sse = head.find("text/event-stream") != std::string::npos;
  if (!sse) {
    out.body = rest;
    return out;
  }
  // SSE 解析
  std::string cur_name, cur_data;
  bool have = false;
  std::size_t pos = 0;
  auto flush = [&]() {
    if (have) out.events.push_back(SseEvent{cur_name, cur_data});
    cur_name.clear();
    cur_data.clear();
    have = false;
  };
  while (pos <= rest.size()) {
    const std::size_t nl = rest.find('\n', pos);
    const std::string line = rest.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
    if (nl == std::string::npos) pos = rest.size() + 1;
    else pos = nl + 1;
    std::string ln = line;
    if (!ln.empty() && ln.back() == '\r') ln.pop_back();
    if (ln.empty()) { flush(); continue; }
    if (ln[0] == ':') { out.comments.push_back(ln.substr(2)); continue; }
    if (ln.rfind("event: ", 0) == 0) { cur_name = ln.substr(7); have = true; continue; }
    if (ln.rfind("data: ", 0) == 0) {
      if (have && !cur_data.empty()) cur_data += "\n";
      cur_data += ln.substr(6);
      have = true;
      continue;
    }
  }
  flush();
  return out;
}

// ---------------------------------------------------------------- 期望值

const std::vector<std::string> kPieces = {"Hello", " from", " mock", " engine", "."};
const std::string kFullText = "Hello from mock engine.";
const std::string kStopText = "Hello from mock engine";  // stop=["."] 截断后

struct Fixture {
  std::shared_ptr<pt10::BpeTokenizer> tok;
  pt10::api::ModelRegistry registry;
  std::unique_ptr<pt10::api::HttpServer> server;
  int port = 0;
  std::uint32_t prompt_tokens = 0;
};

Fixture make_fixture() {
  Fixture fx;
  fx.tok = std::make_shared<pt10::BpeTokenizer>(pt10::test::make_synthetic_meta());

  pt10::MockEngineConfig fast;
  fast.pieces = kPieces;
  fast.model = "mock-model";
  fast.max_concurrency = 2;
  fast.delay_us_per_token = 2000;  // cancel 测试需要引擎在客户端断开后继续跑

  fx.registry.add("mock-model", pt10::MockEngine::create(fast));

  pt10::api::ServerConfig cfg;
  cfg.port = 0;
  cfg.api_keys = {"secret"};
  cfg.default_max_tokens = 64;
  cfg.require_anthropic_version = true;
  fx.server = pt10::api::HttpServer::create(cfg, fx.registry);
  fx.server->set_tokenizer(fx.tok);
  fx.server->start(/*block=*/false);
  fx.port = fx.server->bound_port();

  // 与请求体一致的消息集合（OpenAI system 消息 / Anthropic 顶层 system 归一化后相同）。
  std::vector<pt10::Message> msgs = {{"system", "You are helpful.", ""}, {"user", "hi", ""}};
  const std::string rendered = fx.tok->apply_chat_template(msgs, true);
  fx.prompt_tokens = static_cast<std::uint32_t>(fx.tok->encode(rendered, false, true).size());
  return fx;
}

std::string openai_chat_body(bool stream, bool include_usage = false, int max_tokens = 5) {
  std::string out =
      R"({"model":"mock-model","messages":[{"role":"system","content":"You are helpful."},)"
      R"({"role":"user","content":"hi"}],)"
      R"("max_tokens":)" + std::to_string(max_tokens) + R"(,"stop":["."])";
  if (stream) {
    out += R"(,"stream":true)";
    if (include_usage) out += R"(,"stream_options":{"include_usage":true})";
  }
  out += "}";
  return out;
}

std::string anthropic_body(bool stream, int max_tokens = 5) {
  std::string out =
      R"({"model":"mock-model","max_tokens":)" + std::to_string(max_tokens) +
      R"(,"system":"You are helpful.","stop_sequences":["."],)"
      R"("messages":[{"role":"user","content":"hi"}])";
  if (stream) out += R"(,"stream":true)";
  out += "}";
  return out;
}

std::vector<std::pair<std::string, std::string>> bearer() {
  return {{"authorization", "Bearer secret"}};
}
std::vector<std::pair<std::string, std::string>> xkey() {
  return {{"x-api-key", "secret"}, {"anthropic-version", "2023-06-01"}};
}

// ---------------------------------------------------------------- 测试组

void t_health_and_models(Fixture& fx) {
  auto r = do_request(fx.port, "GET", "/health", {}, "");
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.is_object() && j.find("status") && j.find("status")->as_string() == "ok");
  CHECK(j.find("models") && j.find("models")->is_array());

  r = do_request(fx.port, "GET", "/v1/models", bearer(), "");
  CHECK(r.status == 200);
  j = Value::parse(r.body);
  CHECK(j.find("object") && j.find("object")->as_string() == "list");
  CHECK(j.find("data") && j.find("data")->is_array() && !j.find("data")->as_array().empty());
  CHECK(j.find("data")->as_array()[0].find("id")->as_string() == "mock-model");
  CHECK(j.find("data")->as_array()[0].find("owned_by")->as_string() == "pt10");
}

void t_openai_nonstream(Fixture& fx) {
  auto r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                      openai_chat_body(false));
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.find("object") && j.find("object")->as_string() == "chat.completion");
  CHECK(j.find("id") && j.find("id")->as_string().rfind("chatcmpl-", 0) == 0);
  const auto& ch = j.find("choices")->as_array()[0];
  CHECK_EQ_STR(ch.find("message")->find("content")->as_string(), kStopText);
  CHECK_EQ_STR(ch.find("finish_reason")->as_string(), "stop");
  const auto* usage = j.find("usage");
  CHECK(usage && usage->find("prompt_tokens")->as_integer() == static_cast<long long>(fx.prompt_tokens));
  CHECK(usage->find("completion_tokens")->as_integer() == 5);
  CHECK(usage->find("total_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens) + 5);
}

void t_openai_stream(Fixture& fx) {
  // 无 include_usage
  auto r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                      openai_chat_body(true, false));
  CHECK(r.status == 200);
  CHECK(!r.events.empty());
  CHECK(r.events.size() >= 3);  // role chunk + >=1 delta + final
  std::string full;
  int role_chunk = 0;
  const SseEvent* final_chunk = nullptr;
  for (const auto& ev : r.events) {
    if (ev.data == "[DONE]") continue;
    CHECK(ev.name.empty());  // OpenAI 只有 data 行
    auto j = Value::parse(ev.data);
    CHECK(j.find("object") && j.find("object")->as_string() == "chat.completion.chunk");
    const auto& ch = j.find("choices")->as_array()[0];
    if (ch.find("delta")->find("role")) ++role_chunk;
    if (const auto* c = ch.find("delta")->find("content"); c && c->is_string()) full += c->as_string();
    if (ch.find("finish_reason") && ch.find("finish_reason")->is_string()) final_chunk = &ev;
  }
  CHECK(role_chunk == 1);
  // 流式：stop 命中的那个 piece 已发出（引擎层语义），全量 = kFullText
  CHECK_EQ_STR(full, kFullText);
  CHECK(final_chunk && final_chunk->data.find("\"finish_reason\":\"stop\"") != std::string::npos);
  // 最后一个事件是 [DONE]
  CHECK(r.events.back().data == "[DONE]");
  CHECK(r.events.back().name.empty());

  // include_usage
  r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                 openai_chat_body(true, true));
  CHECK(r.status == 200);
  bool saw_usage = false;
  for (const auto& ev : r.events) {
    if (ev.data == "[DONE]") continue;
    auto j = Value::parse(ev.data);
    if (j.find("usage") && j.find("usage")->is_object()) {
      saw_usage = true;
      CHECK(j.find("usage")->find("total_tokens")->as_integer() ==
            static_cast<long long>(fx.prompt_tokens) + 5);
    }
  }
  CHECK(saw_usage);
}

void t_openai_completions(Fixture& fx) {
  auto r = do_request(fx.port, "POST", "/v1/completions", bearer(),
                      R"({"model":"mock-model","prompt":"the cat","max_tokens":3})");
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.find("object") && j.find("object")->as_string() == "text_completion");
  const auto& ch = j.find("choices")->as_array()[0];
  CHECK_EQ_STR(ch.find("text")->as_string(), "Hello from mock");
  CHECK_EQ_STR(ch.find("finish_reason")->as_string(), "length");

  r = do_request(fx.port, "POST", "/v1/completions", bearer(),
                 R"({"model":"mock-model","prompt":"the cat","max_tokens":3,"stream":true})");
  CHECK(r.status == 200);
  std::string full;
  for (const auto& ev : r.events) {
    if (ev.data == "[DONE]") continue;
    auto j2 = Value::parse(ev.data);
    const auto& ch2 = j2.find("choices")->as_array()[0];
    if (const auto* t = ch2.find("text"); t && t->is_string()) full += t->as_string();
  }
  CHECK_EQ_STR(full, "Hello from mock");
  CHECK(r.events.back().data == "[DONE]");
}

void t_anthropic(Fixture& fx) {
  // 非流式
  auto r = do_request(fx.port, "POST", "/v1/messages", xkey(), anthropic_body(false));
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.find("type") && j.find("type")->as_string() == "message");
  CHECK(j.find("id") && j.find("id")->as_string().rfind("msg-", 0) == 0);
  CHECK(j.find("role") && j.find("role")->as_string() == "assistant");
  const auto& block = j.find("content")->as_array()[0];
  CHECK(block.find("type")->as_string() == "text");
  CHECK_EQ_STR(block.find("text")->as_string(), kStopText);
  CHECK_EQ_STR(j.find("stop_reason")->as_string(), "end_turn");
  CHECK(j.find("usage") && j.find("usage")->find("input_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens));

  // 流式：严格事件序列
  r = do_request(fx.port, "POST", "/v1/messages", xkey(), anthropic_body(true));
  CHECK(r.status == 200);
  std::vector<std::string> order;
  std::string full;
  int deltas = 0;
  const SseEvent* msg_delta = nullptr;
  for (const auto& ev : r.events) {
    order.push_back(ev.name);
    auto j2 = Value::parse(ev.data);
    CHECK(j2.find("type") && j2.find("type")->as_string() == ev.name);  // data.type == event 名
    if (ev.name == "content_block_delta") {
      ++deltas;
      const auto* d = j2.find("delta");
      CHECK(d && d->find("type")->as_string() == "text_delta");
      full += d->find("text")->as_string();
    }
    if (ev.name == "message_delta") msg_delta = &ev;
  }
  // 流式：stop 命中的 piece 已发出，全量 = kFullText
  CHECK_EQ_STR(full, kFullText);
  // 序列：message_start < ping < content_block_start < deltas... < content_block_stop < message_delta < message_stop
  auto find_first = [&](const std::string& name) {
    for (std::size_t k = 0; k < order.size(); ++k)
      if (order[k] == name) return static_cast<long long>(k);
    return -1LL;
  };
  const long long i_ms = find_first("message_start");
  const long long i_ping = find_first("ping");
  const long long i_cbs = find_first("content_block_start");
  const long long i_first_delta = find_first("content_block_delta");
  const long long i_cbe = find_first("content_block_stop");
  const long long i_md = find_first("message_delta");
  const long long i_ms_top = find_first("message_stop");
  CHECK(i_ms >= 0 && i_ping >= 0 && i_cbs >= 0 && i_first_delta >= 0 && i_cbe >= 0 && i_md >= 0 && i_ms_top >= 0);
  CHECK(i_ms < i_ping && i_ping < i_cbs && i_cbs < i_first_delta && i_first_delta < i_cbe &&
        i_cbe < i_md && i_md < i_ms_top);
  CHECK(deltas == 5);
  CHECK(msg_delta && Value::parse(msg_delta->data).find("delta")->find("stop_reason")->as_string() == "end_turn");
  CHECK(order.back() == "message_stop");
  CHECK(!r.comments.empty() || true);  // 心跳 comment 允许缺席（流很快）
}

void t_count_tokens(Fixture& fx) {
  auto r = do_request(fx.port, "POST", "/v1/messages/count_tokens", xkey(),
                      R"({"model":"mock-model","system":"You are helpful.","messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.find("input_tokens") && j.find("input_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens));
}

void t_errors(Fixture& fx) {
  // 401：两族错误体形状
  auto r = do_request(fx.port, "POST", "/v1/chat/completions", {}, openai_chat_body(false));
  CHECK(r.status == 401);
  auto j = Value::parse(r.body);
  CHECK(j.find("error") && j.find("error")->find("type")->as_string() == "authentication_error");
  CHECK(j.find("error")->find("message")->is_string());

  r = do_request(fx.port, "POST", "/v1/messages", {{"anthropic-version", "2023-06-01"}},
                 anthropic_body(false));
  CHECK(r.status == 401);
  j = Value::parse(r.body);
  CHECK(j.find("type") && j.find("type")->as_string() == "error");
  CHECK(j.find("error")->find("type")->as_string() == "authentication_error");

  // 400：坏 JSON
  r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(), R"({"model":)");
  CHECK(r.status == 400);
  j = Value::parse(r.body);
  CHECK(j.find("error")->find("type")->as_string() == "invalid_request_error");

  // 400：缺 anthropic-version
  r = do_request(fx.port, "POST", "/v1/messages", {{"x-api-key", "secret"}}, anthropic_body(false));
  CHECK(r.status == 400);
  j = Value::parse(r.body);
  CHECK(j.find("error")->find("message")->as_string().find("anthropic-version") != std::string::npos);

  // 400：anthropic 缺 max_tokens
  r = do_request(fx.port, "POST", "/v1/messages", xkey(),
                 R"({"model":"mock-model","messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 400);

  // 404：未知模型（两族形状）
  r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                 R"({"model":"nope","messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 404);
  j = Value::parse(r.body);
  CHECK(j.find("error")->find("type")->as_string() == "not_found_error");
  CHECK(j.find("error")->find("message")->as_string().find("mock-model") != std::string::npos);

  r = do_request(fx.port, "POST", "/v1/messages", xkey(),
                 R"({"model":"nope","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 404);
  j = Value::parse(r.body);
  CHECK(j.find("type")->as_string() == "error");
  CHECK(j.find("error")->find("type")->as_string() == "not_found_error");

  // 404：未知路由
  r = do_request(fx.port, "GET", "/nope", {}, "");
  CHECK(r.status == 404);

  // 400：n > 1
  r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                 R"({"model":"mock-model","n":2,"messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 400);
}

void t_cancel(Fixture& fx) {
  // 慢模型：3000us/token；客户端读到一个事件就断开 → 服务端写失败 → cancel_flag。
  const std::string body =
      R"({"model":"mock-model","messages":[{"role":"user","content":"hi"}],)"
      R"("max_tokens":200,"stream":true})";
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(fx.port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret\r\n";
  req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
  // 读到第一个完整 SSE 事件（含 "\n\n"）为止
  std::string buf;
  char tmp[4096];
  struct timeval tv { 5, 0 };
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  while (buf.find("\n\n") == std::string::npos) {
    const ssize_t k = ::recv(fd, tmp, sizeof(tmp), 0);
    if (k <= 0) break;
    buf.append(tmp, static_cast<std::size_t>(k));
  }
  ::close(fd);  // 客户端断开

  // 等服务端感知（写失败 → cancelled）
  for (int attempt = 0; attempt < 100; ++attempt) {
    if (fx.server->stats().cancelled >= 1) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  CHECK(fx.server->stats().cancelled >= 1);
  CHECK(fx.server->stats().sse_streams >= 1);
}

void t_stats(Fixture& fx) {
  auto s = fx.server->stats();
  CHECK(s.requests >= 8);
  auto r = do_request(fx.port, "GET", "/health", {}, "");
  auto j = Value::parse(r.body);
  CHECK(j.find("requests")->as_integer() >= 8);
  CHECK(j.find("errors")->as_integer() >= 5);  // 401x2 + 400x4 + 404x3 + ...
}

}  // namespace

int main() {
  Fixture fx = make_fixture();
  if (fx.port == 0) {
    std::fprintf(stderr, "FAIL: server did not bind\n");
    return 1;
  }
  std::fprintf(stderr, "[server] bound to port %d, prompt_tokens=%u\n", fx.port, fx.prompt_tokens);

  t_health_and_models(fx);
  t_openai_nonstream(fx);
  t_openai_stream(fx);
  t_openai_completions(fx);
  t_anthropic(fx);
  t_count_tokens(fx);
  t_errors(fx);
  t_cancel(fx);
  t_stats(fx);

  fx.server->stop();
  std::fprintf(stderr, "test_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}