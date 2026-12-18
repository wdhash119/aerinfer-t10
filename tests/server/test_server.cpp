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
  /// 原始 SSE 报文体（去掉 header 后），用于帧字节级完整性断言（event/comment/data 块划分）。
  std::string raw;
  /// 客户端视角的请求墙钟时长（毫秒）：从 connect 前到连接关闭。
  /// 慢流用例用它把时长夹到一个整数个心跳间隔内，使 comment 条数成为可推导结论；
  /// 也用于把「机器过载、测试跑慢了」与「真丢/多写 comment」区分开。
  long long elapsed_ms = 0;
};

HttpResp do_request(int port, const std::string& method, const std::string& path,
                    const std::vector<std::pair<std::string, std::string>>& headers,
                    const std::string& body, int recv_timeout_s = 10) {
  HttpResp out;
  const auto t_begin = std::chrono::steady_clock::now();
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
  struct timeval tv { static_cast<suseconds_t>(recv_timeout_s), 0 };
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
  out.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t_begin)
                       .count();

  const std::size_t sep = buf.find("\r\n\r\n");
  const std::string head = sep == std::string::npos ? buf : buf.substr(0, sep);
  const std::string rest = sep == std::string::npos ? std::string() : buf.substr(sep + 4);
  out.raw = rest;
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

/// delay_us_per_token：MockEngine 逐 token 延迟（默认 2000us，cancel 测试需要引擎在客户端
/// 断开后继续跑一段）。heartbeat_interval_seconds：>0 则注入该 SSE 心跳间隔；
/// ==0 表示不调 setter、保持生产默认 15 秒（t_anthropic 的 14 秒墙钟守卫依赖这个默认）。
Fixture make_fixture(int delay_us_per_token = 2000, int heartbeat_interval_seconds = 0) {
  Fixture fx;
  fx.tok = std::make_shared<pt10::BpeTokenizer>(pt10::test::make_synthetic_meta());

  pt10::MockEngineConfig fast;
  fast.pieces = kPieces;
  fast.model = "mock-model";
  fast.max_concurrency = 2;
  fast.delay_us_per_token = delay_us_per_token;

  fx.registry.add("mock-model", pt10::MockEngine::create(fast));

  pt10::api::ServerConfig cfg;
  cfg.port = 0;
  cfg.api_keys = {"secret"};
  cfg.default_max_tokens = 64;
  cfg.require_anthropic_version = true;
  fx.server = pt10::api::HttpServer::create(cfg, fx.registry);
  fx.server->set_tokenizer(fx.tok);
  if (heartbeat_interval_seconds > 0) {
    fx.server->set_sse_heartbeat_interval_seconds(heartbeat_interval_seconds);
  }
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
  long long role_chunk_index = -1;  // role 必须只出现在第一个 data chunk（OpenAI 流式约定）
  std::string role_value;
  const SseEvent* final_chunk = nullptr;
  long long data_index = -1;
  for (const auto& ev : r.events) {
    if (ev.data == "[DONE]") continue;
    ++data_index;
    CHECK(ev.name.empty());  // OpenAI 只有 data 行
    auto j = Value::parse(ev.data);
    CHECK(j.find("object") && j.find("object")->as_string() == "chat.completion.chunk");
    const auto& ch = j.find("choices")->as_array()[0];
    if (const auto* role = ch.find("delta")->find("role")) {
      ++role_chunk;
      role_chunk_index = data_index;
      if (role->is_string()) role_value = role->as_string();
    }
    if (const auto* c = ch.find("delta")->find("content"); c && c->is_string()) full += c->as_string();
    if (ch.find("finish_reason") && ch.find("finish_reason")->is_string()) final_chunk = &ev;
  }
  CHECK(role_chunk == 1);
  CHECK(role_chunk_index == 0);
  CHECK_EQ_STR(role_value, std::string("assistant"));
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
  // 心跳 comment 允许缺席（间隔 15s，而本流只跑毫秒级），但一旦出现就必须是配置里那条
  // keepalive，不能是垃圾行。原写法 `CHECK(!r.comments.empty() || true)` 恒真，等于没断言。
  //
  // 墙钟守卫：本断言隐含前提是「流时长 << 15 秒心跳间隔」（本 fixture 不注入间隔，
  // 走生产默认 15 秒，默认值本身在 main() 里有断言）。这里把前提显式写出来：
  // 14 秒 = 15 秒减 1 秒裕度。若机器过载导致流跑过了 14 秒，合法心跳会出现，
  // 此时两条 FAIL 同时出现，而本条先指出原因是「跑慢了」而不是「comment 丢了/写错」。
  CHECK(r.elapsed_ms < 14000);
  CHECK(r.comments.empty());
  for (const auto& c : r.comments) {
    const std::string body = (!c.empty() && c[0] == ' ') ? c.substr(1) : c;
    CHECK_EQ_STR(body, std::string("keepalive"));
  }
}

void t_count_tokens(Fixture& fx) {
  auto r = do_request(fx.port, "POST", "/v1/messages/count_tokens", xkey(),
                      R"({"model":"mock-model","system":"You are helpful.","messages":[{"role":"user","content":"hi"}]})");
  CHECK(r.status == 200);
  auto j = Value::parse(r.body);
  CHECK(j.find("input_tokens") && j.find("input_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens));
}

// 连续多请求 / 多轮会话：同一服务实例上接续会话历史（轮 1 → 带 assistant 回复的轮 2），
// 两族协议交叉、非流式→流式交替、错误请求插在中间；断言 prompt_tokens 随历史增长、
// 两族对同一历史渲染出相同 input_tokens、错误不计入 requests 且不破坏后续请求。
void t_multi_turn(Fixture& fx) {
  const pt10::api::HttpServer::Stats before = fx.server->stats();

  // 轮 1：单轮会话（system + user）
  auto r1 = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                       openai_chat_body(false, false, 5));
  CHECK(r1.status == 200);
  auto j1 = Value::parse(r1.body);
  CHECK_EQ_STR(j1.find("choices")->as_array()[0].find("message")->find("content")->as_string(),
               kStopText);
  CHECK(j1.find("usage")->find("prompt_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens));
  CHECK(j1.find("usage")->find("completion_tokens")->as_integer() == 5);

  // 轮 2：把轮 1 的 assistant 回复带回历史（user → assistant → user）
  std::vector<pt10::Message> history = {{"system", "You are helpful.", ""},
                                         {"user", "hi", ""},
                                         {"assistant", kStopText, ""},
                                         {"user", "again", ""}};
  const std::string rendered2 = fx.tok->apply_chat_template(history, true);
  const long long expect_prompt2 =
      static_cast<long long>(fx.tok->encode(rendered2, false, true).size());
  CHECK(expect_prompt2 > static_cast<long long>(fx.prompt_tokens));

  const std::string turn2 =
      R"({"model":"mock-model","messages":[{"role":"system","content":"You are helpful."},)"
      R"({"role":"user","content":"hi"},{"role":"assistant","content":")" + kStopText +
      R"("},{"role":"user","content":"again"}],"max_tokens":5,"stop":["."]})";
  auto r2 = do_request(fx.port, "POST", "/v1/chat/completions", bearer(), turn2);
  CHECK(r2.status == 200);
  auto j2 = Value::parse(r2.body);
  CHECK_EQ_STR(j2.find("choices")->as_array()[0].find("message")->find("content")->as_string(),
               kStopText);
  CHECK_EQ_STR(j2.find("choices")->as_array()[0].find("finish_reason")->as_string(), "stop");
  CHECK(j2.find("usage")->find("prompt_tokens")->as_integer() == expect_prompt2);
  CHECK(j2.find("usage")->find("completion_tokens")->as_integer() == 5);

  // 轮 3：Anthropic 族同一份会话历史（顶层 system + 3 条 messages），input_tokens 应一致
  const std::string anth_turn =
      R"({"model":"mock-model","max_tokens":5,"system":"You are helpful.",)"
      R"("stop_sequences":["."],"messages":[{"role":"user","content":"hi"},)"
      R"({"role":"assistant","content":")" + kStopText +
      R"("},{"role":"user","content":"again"}]})";
  auto r3 = do_request(fx.port, "POST", "/v1/messages", xkey(), anth_turn);
  CHECK(r3.status == 200);
  auto j3 = Value::parse(r3.body);
  CHECK_EQ_STR(j3.find("content")->as_array()[0].find("text")->as_string(), kStopText);
  CHECK_EQ_STR(j3.find("stop_reason")->as_string(), "end_turn");
  CHECK(j3.find("usage")->find("input_tokens")->as_integer() == expect_prompt2);
  CHECK(j3.find("usage")->find("output_tokens")->as_integer() == 5);

  // 错误请求插在中间：400 计入 errors、不计入 requests，且不影响后续会话
  auto bad = do_request(fx.port, "POST", "/v1/chat/completions", bearer(), R"({"model":)");
  CHECK(bad.status == 400);
  auto r4 = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                       openai_chat_body(false, false, 5));
  CHECK(r4.status == 200);
  auto j4 = Value::parse(r4.body);
  CHECK_EQ_STR(j4.find("choices")->as_array()[0].find("message")->find("content")->as_string(),
               kStopText);
  CHECK(j4.find("usage")->find("prompt_tokens")->as_integer() ==
        static_cast<long long>(fx.prompt_tokens));

  // 轮 5：多轮会话后接流式请求：仍完整输出到 [DONE]
  auto r5 = do_request(fx.port, "POST", "/v1/chat/completions", bearer(),
                       openai_chat_body(true, true, 5));
  CHECK(r5.status == 200);
  CHECK(!r5.events.empty() && r5.events.back().data == "[DONE]");
  std::string full;
  bool saw_usage = false;
  for (const auto& ev : r5.events) {
    if (ev.data == "[DONE]") continue;
    auto j5 = Value::parse(ev.data);
    if (j5.find("usage") && j5.find("usage")->is_object()) {
      saw_usage = true;
      CHECK(j5.find("usage")->find("prompt_tokens")->as_integer() ==
            static_cast<long long>(fx.prompt_tokens));
    }
    const auto& ch = j5.find("choices")->as_array()[0];
    if (const auto* c = ch.find("delta")->find("content"); c && c->is_string()) {
      full += c->as_string();
    }
  }
  CHECK_EQ_STR(full, kFullText);
  CHECK(saw_usage);

  // 计数：5 次成功生成（r1..r5，含 r3 的 count 口径不同但同为 200 生成）才计 requests；
  // 400 只计 errors。sse_streams 比 before 多 1（r5）。
  const pt10::api::HttpServer::Stats after = fx.server->stats();
  CHECK(after.requests == before.requests + 5);
  CHECK(after.errors == before.errors + 1);
  CHECK(after.sse_streams == before.sse_streams + 1);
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

// ---------------------------------------------------------------- SSE 心跳慢流

struct SlowSseCase {
  const char* name;
  /// 注入的心跳间隔（秒）；0 = 不调 setter，走生产默认 15 秒。
  int inject_interval_seconds;
  /// MockEngine 逐 token 延迟（微秒）。max_tokens=1 时引擎在发出唯一 token 之后 sleep
  /// 这么久（mock 是「先 emit 再 sleep」），期间服务端不写任何字节 → 流空闲。
  int delay_us;
  /// elapsed 守卫区间（毫秒）：必须等于 (N*interval, (N+1)*interval)，见下面注释。
  long long elapsed_min_ms;
  long long elapsed_max_ms;
  /// 期望 comment 块数，由上面区间与间隔推出，不是拍脑袋估的。
  std::size_t expected_comments;
  /// 客户端 SO_RCVTIMEO（秒）：必须大于相邻两次服务端写字节的最大间隔，
  /// 否则 recv 会在空闲期 EAGAIN 超时、客户端提前断开，永远看不到 keepalive
  /// （默认 10 秒对 15 秒间隔的用例就不够用）。
  int recv_timeout_s;
};

/// 慢流：服务端在空闲期必须按间隔补 `: keepalive` 独立块，且不破坏 data 帧。
/// 这是 verifier-api2 在 T-1 里做过 16 秒手工实测的口径（--delay-us 16000000 +
/// max_tokens 1 → 恰好 1 条 keepalive）的自动化版本。
///
/// comment 条数不是估的。心跳线程用 cv_.wait_for(interval) 轮询，谓词只看 stop_，
/// 不会提前返回（见 http_server.cpp 的 HeartbeatWriter::loop），所以轮询时刻是
/// 构造时刻 + n*interval（n=1,2,…）；每个事件写入都会 touch() 复位空闲起点，而本用例
/// 只在 t≈0 写过事件、之后一直空闲，因此「第 n 次轮询时空闲 >= interval」等价于
/// 「流在 n*interval + n*漂移时仍未结束」。漂移来自每轮 wait_for 唤醒后的少量开销（实测 ~1ms/轮），
/// 所以轮询点略靠后。于是 comments == #{ n>=1 : n*interval + n*漂移 < 流时长 }。
/// 取 idle delay = N*interval + 0.5*interval（居中）并对流时长加上下守卫，就恰好得到 N 条
/// —— 这就是 elapsed 守卫的用途；守卫越界时先报守卫，就能把「机器过载、跑慢了」
/// 和「真丢/多写 comment」区分开。把 delay 放在整倍数上（贴着轮询点）会飘，见 kSlowSseInjected1s 注。
void t_sse_heartbeat_slow_stream(const SlowSseCase& c) {
  std::fprintf(stderr, "[server] slow SSE case: %s\n", c.name);
  Fixture fx = make_fixture(c.delay_us, c.inject_interval_seconds);
  CHECK(fx.port != 0);
  if (c.inject_interval_seconds > 0) {
    CHECK(fx.server->sse_heartbeat_interval_seconds() == c.inject_interval_seconds);
  } else {
    // 默认口径：不调 setter 就必须是 15 秒（docs/API.md 对外承诺的生产默认）。
    CHECK(fx.server->sse_heartbeat_interval_seconds() == 15);
  }

  const std::string body =
      R"({"model":"mock-model","messages":[{"role":"user","content":"hi"}],)"
      R"("max_tokens":1,"stream":true})";
  HttpResp r = do_request(fx.port, "POST", "/v1/chat/completions", bearer(), body, c.recv_timeout_s);
  fx.server->stop();  // 必须显式 stop：~HttpServer 是 default，accept/conns 线程未 join 会 terminate

  CHECK(r.status == 200);

  // elapsed 守卫：上面推导 comment 条数所用的时长区间。
  CHECK(r.elapsed_ms > c.elapsed_min_ms);
  CHECK(r.elapsed_ms < c.elapsed_max_ms);

  // 1) comment 条数
  CHECK(r.comments.size() == c.expected_comments);
  // 墙钟用例的失败诊断：把实测时长与条数直接打出来，下次偏了不用重新推。
  // 注：inject_interval_seconds==0 是「不注入」的哨兵值，此处按生效值 15 秒显示。
  std::fprintf(stderr, "[server]   elapsed=%lld ms, comments=%zu (expected %zu at interval=%ds)\n",
               r.elapsed_ms, r.comments.size(), c.expected_comments,
               c.inject_interval_seconds > 0 ? c.inject_interval_seconds : 15);

  // 2) 每条 comment 的内容必须就是配置里那条 keepalive，不能是垃圾行
  for (const auto& cmt : r.comments) {
    const std::string text = (!cmt.empty() && cmt[0] == ' ') ? cmt.substr(1) : cmt;
    CHECK_EQ_STR(text, std::string("keepalive"));
  }

  // 3) 帧完整性（字节级，不依赖上面的 SSE 解析器）：
  //    a. 无三连 LF：comment 块自带终止空行，多写/漏一个换行会在这里露出来；
  //    b. 报文必须以完整块结束（\n\n）；
  //    c. 每个块以 ": " / "event: " / "data: " 开头；comment 块必须等于 ": keepalive"，
  //       事件块必须含 data 行，且除 [DONE] 外 data 载荷必须能 parse 成 object；
  //    d. comment 只能落在块边界：写侧每帧一次 send_all 且都被 wmu_ 串行化，
  //       一旦心跳插进半截 data 帧，按 "\n\n" 切块就会切出格式不成器的块，(b)(c) 会FAIL。
  CHECK(r.raw.find("\n\n\n") == std::string::npos);
  CHECK(!r.raw.empty() && r.raw.size() >= 2 &&
        r.raw.compare(r.raw.size() - 2, 2, "\n\n") == 0);
  std::size_t comment_blocks = 0;
  std::size_t data_blocks = 0;
  bool malformed_block = false;
  bool bad_payload = false;
  bool last_data_is_done = false;
  {
    std::size_t pos = 0;
    while (pos < r.raw.size()) {
      const std::size_t e = r.raw.find("\n\n", pos);
      const std::string blk =
          (e == std::string::npos) ? r.raw.substr(pos) : r.raw.substr(pos, e - pos);
      pos = (e == std::string::npos) ? r.raw.size() : e + 2;
      if (blk.rfind(": ", 0) == 0) {
        ++comment_blocks;
        if (blk != std::string(": keepalive")) malformed_block = true;
        continue;
      }
      const bool has_event_line = blk.rfind("event: ", 0) == 0;
      if (!has_event_line && blk.rfind("data: ", 0) != 0) malformed_block = true;
      const std::size_t d = blk.find("data: ");
      if (d == std::string::npos) {
        malformed_block = true;
        continue;
      }
      ++data_blocks;
      last_data_is_done = false;
      const std::string payload = blk.substr(d + 6);
      if (payload == "[DONE]") {
        last_data_is_done = true;
      } else {
        std::string err;
        const auto j = jm::Value::parse(payload, &err);
        if (!err.empty() || !j.is_object()) bad_payload = true;
      }
    }
  }
  CHECK(!malformed_block);
  CHECK(!bad_payload);
  CHECK(last_data_is_done);
  CHECK(comment_blocks == c.expected_comments);        // 字节级切块与 SSE 解析互印证
  CHECK(comment_blocks == r.comments.size());
  CHECK(data_blocks == r.events.size());  // comment 不吞事件、也不多造 data 块

  // 4) 慢流后 OpenAI 约定不变：只有 data 行（无 event 行）、[DONE] 收尾、内容完整。
  CHECK(!r.events.empty());
  CHECK(r.events.back().data == "[DONE]");
  bool any_event_name = false;
  bool saw_role = false;
  std::string full;
  const SseEvent* final_chunk = nullptr;
  for (const auto& ev : r.events) {
    if (!ev.name.empty()) any_event_name = true;
    if (ev.data == "[DONE]") continue;
    auto j = jm::Value::parse(ev.data);
    const auto* choices = j.find("choices");
    if (!choices || !choices->is_array() || choices->as_array().empty()) continue;
    const auto& choice = choices->as_array()[0];
    const auto* delta = choice.find("delta");
    if (delta && delta->find("role")) saw_role = true;
    if (delta) {
      if (const auto* cc = delta->find("content"); cc && cc->is_string()) full += cc->as_string();
    }
    if (choice.find("finish_reason") && choice.find("finish_reason")->is_string())
      final_chunk = &ev;
  }
  CHECK(!any_event_name);
  CHECK(saw_role);
  CHECK_EQ_STR(full, kPieces[0]);  // max_tokens=1 → 只发第一个 piece
  CHECK(final_chunk && final_chunk->data.find("\"finish_reason\":\"length\"") != std::string::npos);
}

/// 常规 ctest 必跑的等价覆盖：注入 1 秒间隔 + 2.5 秒 idle，代价 ~2.5 秒。
/// 轮询时刻不是整秒而是 N*interval + N*漂移（每轮 wait_for 多 ~1ms），而 sleep_for
/// 不会提前返回，所以流结束时刻在 delay + 少量收尾开销。把 delay 放在两个轮询点
/// 中间（N*interval + 0.5*interval）就有 0.5 秒双侧裕度：轮询点 1.001s / 2.002s 都在
/// 流存活期内（~2.500s），3.003s 落在之外 → 恰好 2 条。上一轮把 delay 放在 3.0s
/// （正好贴着一个轮询点）实测只得 2 条而不是 3 条，就是这个裕度问题。
/// 2 条足以覆盖「写 comment 后刷新空闲起点、继续下一轮」的路径。
constexpr SlowSseCase kSlowSseInjected1s{
    /*name=*/"interval=1s (injected), idle=2.5s", /*inject_interval_seconds=*/1,
    /*delay_us=*/2500000, /*elapsed_min_ms=*/2400, /*elapsed_max_ms=*/2950,
    /*expected_comments=*/2, /*recv_timeout_s=*/8};

/// T-1 实测口径的完整复刻：15 秒生产默认间隔（不注入）+ 16 秒 idle → 恰好 1 条 keepalive。
/// 16 秒同样遵循「轮询点居中」原则：轮询点 15.00x s（流仍活，margin 1 秒），
/// 下一个轮询点 30.00x s 远在流结束（~16.001 s）之后 → 恰好 1 条（T-1 实测已验证）。
/// 不注入本身就是在证明生产默认没被本轮改动挪走。代价 ~16 秒，所以只在
/// PT10_SERVER_SLOW_SSE=1 时跑，避免把常规 ctest 从毫秒级拖到 20 秒量级。
constexpr SlowSseCase kSlowSseDefault15s{
    /*name=*/"interval=15s (production default), idle=16s", /*inject_interval_seconds=*/0,
    /*delay_us=*/16000000, /*elapsed_min_ms=*/15000, /*elapsed_max_ms=*/30000,
    /*expected_comments=*/1, /*recv_timeout_s=*/25};

}  // namespace

int main() {
  Fixture fx = make_fixture();
  if (fx.port == 0) {
    std::fprintf(stderr, "FAIL: server did not bind\n");
    return 1;
  }
  std::fprintf(stderr, "[server] bound to port %d, prompt_tokens=%u\n", fx.port, fx.prompt_tokens);

  // 主 fixture 不注入心跳间隔，因此这里必须仍是生产默认 15 秒（docs/API.md 的对外口径）；
  // t_anthropic 里 CHECK(r.comments.empty()) 的 14 秒墙钟守卫依赖这个前提。
  CHECK(fx.server->sse_heartbeat_interval_seconds() == 15);

  t_health_and_models(fx);
  t_openai_nonstream(fx);
  t_openai_stream(fx);
  t_openai_completions(fx);
  t_anthropic(fx);
  t_count_tokens(fx);
  t_multi_turn(fx);
  t_errors(fx);
  t_cancel(fx);
  t_stats(fx);

  // SSE 心跳慢流：常规只跑注入 1 秒间隔的等价覆盖（~3 秒）；T-1 的
  // 「15 秒默认间隔 + 16 秒 idle」实测用例用 PT10_SERVER_SLOW_SSE=1 opt-in，
  // 否则会把常规 ctest 从毫秒级拖到 20 秒量级（取舍详见 kSlowSseDefault15s 注释）。
  t_sse_heartbeat_slow_stream(kSlowSseInjected1s);
  if (const char* v = std::getenv("PT10_SERVER_SLOW_SSE"); v && v[0] && v[0] != '0') {
    t_sse_heartbeat_slow_stream(kSlowSseDefault15s);
  } else {
    std::fprintf(stderr, "[server] 15s-default slow SSE case skipped (PT10_SERVER_SLOW_SSE=1 to run)\n");
  }

  fx.server->stop();
  std::fprintf(stderr, "test_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}