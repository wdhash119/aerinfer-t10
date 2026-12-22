// SPDX-License-Identifier: Apache-2.0
// HTTP 层实现：socket 服务、两族路由归一、SSE 事件序列、错误体、ModelRegistry、
// 默认生成钩子（tokenizer 编码 + Engine lease + TokenSink 推流）。
#include "server/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

#include "pt10/tokenizer.hpp"
#include "server/json_mini.hpp"
#include "server/output_parser.hpp"
#include "engine/runtime_stats.hpp"
#include "model/vision_image_decode.hpp"
#include "model/vision_inject.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

namespace pt10::api {
namespace jm = json_mini;
using Value = jm::Value;

namespace {

constexpr std::chrono::seconds kConnTimeout{30};
constexpr std::chrono::seconds kLeaseTimeout{30};

std::string hex_id(std::uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

std::int64_t unix_now() { return static_cast<std::int64_t>(::time(nullptr)); }

std::string lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return s;
}

bool send_all(int fd, const char* data, std::size_t n) {
  std::size_t off = 0;
  while (off < n) {
    const ssize_t k = ::send(fd, data + off, n - off, MSG_NOSIGNAL);
    if (k <= 0) {
      if (k < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<std::size_t>(k);
  }
  return true;
}

// ---------------------------------------------------------------- 请求 / 响应

struct HeaderMap {
  std::vector<std::pair<std::string, std::string>> items;  // 小写键
  const std::string* get(std::string_view k) const {
    for (const auto& kv : items)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
  std::string get_or(std::string_view k, const std::string& dflt) const {
    const std::string* v = get(k);
    return v ? *v : dflt;
  }
};

struct HttpRequest {
  std::string method;
  std::string target;   // path（无 query）
  std::string query;
  HeaderMap headers;
  std::string body;
  bool ok = false;
  std::string err;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
  bool sse = false;
  /// sse=true 时由 stream_fn 在响应头之后推事件。
  std::function<void(SseWriter*)> stream_fn;
};

// ---------------------------------------------------------------- SSE writer

class SseWriterImpl final : public SseWriter {
 public:
  explicit SseWriterImpl(int fd) : fd_(fd) {}

  bool event(std::string_view name, std::string_view data_json) override {
    std::string out;
    // 空事件名（OpenAI 只约定 data 行）必须整行不写：
    // 以前会写成“先一个空行 + data:”即每个事件前多一个 <LF>，SSE 语义上无害但不规范。
    if (!name.empty()) {
      out += "event: ";
      out += name;
      out += "\n";
    }
    out += "data: ";
    out += data_json;
    out += "\n\n";
    return write_raw(out);
  }
  bool comment(std::string_view text) override {
    std::string out;
    if (text.empty() || text[0] != ':') out += ": ";
    out += text;
    // 去掉尾部多余空行后补一个空行，保证 comment 块以 \n\n 结束
    while (out.size() >= 2 && out[out.size() - 1] == '\n' && out[out.size() - 2] == '\n') out.pop_back();
    if (out.empty() || out.back() != '\n') out += "\n";
    out += "\n";
    return write_raw(out);
  }
  /// 客户端断开是单向闩锁（false→true，从不复位）。它有两个**不在 wmu_ 之下**的读点：
  ///   - HeartbeatWriter::loop() 里心跳线程的提前退出检查；
  ///   - default_generate() 的 TokenSink 里 writer->client_disconnected()（请求线程，
  ///     经 HeartbeatWriter::client_disconnected() 转发到这里，同样不带锁）。
  /// 而写点在 wmu_ 之下（write_raw 里 send_all 失败时置位）。裸 bool 的这种
  /// 「一线程锁内写、另一线程锁外读」是数据竞争（UB），故改为 atomic。
  /// 内存序两侧都取 relaxed：这个标志不经自身发布任何其他内存——SSE 字节流的写入
  /// 全部由 wmu_ 串行化，读到稍旧的 false 只会让本次多试一次 send（随即再次失败并被
  /// 同一闩锁拦下），没有依赖该标志的后续内存访问需要被同步，因此 acquire/release 买不到
  /// 任何东西；seq_cst 则会在弱序目标（aarch64）上白白多一条 store 屏障。
  bool client_disconnected() const override {
    return disconnected_.load(std::memory_order_relaxed);
  }

  void touch() { last_activity_ = std::chrono::steady_clock::now(); }

 private:
  bool write_raw(const std::string& out) {
    touch();
    if (disconnected_.load(std::memory_order_relaxed)) return false;
    if (!send_all(fd_, out.data(), out.size())) {
      disconnected_.store(true, std::memory_order_relaxed);
      return false;
    }
    return true;
  }
  int fd_;
  /// relaxed 的理由见 client_disconnected()。写入只发生在 wmu_ 之下（write_raw 的两条来路
  /// ——请求线程 event()/comment() 与心跳线程 loop()——都持有 wmu_，无心跳时则是单线程），
  /// 所以**锁内**这次 load 必然见到另一线程在锁内置的 true（mutex 提供 happens-before）；
  /// 只有上面两个锁外读点允许读到旧值，而它们的后果有界（多发一帧）。
  /// last_activity_ 不需要原子化：它的读写只在 wmu_ 下发生（touch 只被 write_raw/包装层调用）。
  std::atomic<bool> disconnected_{false};
  std::chrono::steady_clock::time_point last_activity_ = std::chrono::steady_clock::now();
};

/// 心跳包装：流空闲超过 interval 时发 comment，并刷新活动时间。
class HeartbeatWriter final : public SseWriter {
 public:
  HeartbeatWriter(SseWriter* inner, std::string comment_text, std::chrono::seconds interval)
      : inner_(inner), comment_(std::move(comment_text)), interval_(interval) {
    th_ = std::thread([this] { loop(); });
  }
  ~HeartbeatWriter() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
  }
  bool event(std::string_view name, std::string_view data_json) override {
    touch();
    std::lock_guard<std::mutex> wlk(wmu_);
    return inner_->event(name, data_json);
  }
  bool comment(std::string_view text) override {
    touch();
    std::lock_guard<std::mutex> wlk(wmu_);
    return inner_->comment(text);
  }
  bool client_disconnected() const override { return inner_->client_disconnected(); }

 private:
  void touch() {
    std::lock_guard<std::mutex> lk(mu_);
    last_ = std::chrono::steady_clock::now();
  }
  void loop() {
    while (true) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait_for(lk, interval_, [this] { return stop_.load(); });
      if (stop_.load()) return;
      const auto idle = std::chrono::steady_clock::now() - last_;
      if (idle >= interval_ && !inner_->client_disconnected() && !comment_.empty()) {
        // 心跳线程与请求线程共用同一个 socket fd：写入必须在 wmu_ 下串行，
        // 否则两个线程交错 write_raw 会把一个事件的字节流插到另一个事件中间。
        // 用独立的 wmu_ 而不是 mu_：mu_ 是时间戳锁，event() 里先 touch() 再写，套同一把会自锁。
        std::lock_guard<std::mutex> wlk(wmu_);
        inner_->comment(comment_);
        last_ = std::chrono::steady_clock::now();
      }
    }
  }
  SseWriter* inner_;
  std::string comment_;
  std::chrono::seconds interval_;
  std::thread th_;
  std::mutex mu_;
  std::mutex wmu_;  ///< 串行化对 inner_ 的写入（心跳线程 vs 请求线程）
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

// ---------------------------------------------------------------- 错误映射

}  // namespace

ApiError map_error(const Error& e, ApiFamily family, std::string_view request_id) {
  ApiError err;
  err.family = family;
  err.request_id = std::string(request_id);
  err.message = e.what();
  using C = Error::Code;
  switch (e.code()) {
    case C::InvalidArgument:
      err.http_status = 400;
      err.type = "invalid_request_error";
      err.code = "";
      break;
    case C::Unsupported:
      err.http_status = 400;
      err.type = "invalid_request_error";
      err.code = "unsupported";
      break;
    case C::Capacity:
      err.http_status = 503;
      err.type = family == ApiFamily::OpenAi ? "server_error" : "overloaded_error";
      break;
    case C::Parallel:
      err.http_status = 503;
      err.type = family == ApiFamily::OpenAi ? "server_error" : "overloaded_error";
      break;
    case C::Io:
      err.http_status = 500;
      err.type = family == ApiFamily::OpenAi ? "server_error" : "api_error";
      break;
    case C::Device:
    case C::Numerics:
    case C::Contract:
    case C::Internal:
    default:
      err.http_status = 500;
      err.type = family == ApiFamily::OpenAi ? "server_error" : "api_error";
      break;
  }
  return err;
}

std::vector<Message> normalize_anthropic_system(const std::string& system_text,
                                                std::vector<Message> messages) {
  if (system_text.empty()) return messages;
  Message sys;
  sys.role = "system";
  sys.content = system_text;
  messages.insert(messages.begin(), sys);
  return messages;
}

// ---------------------------------------------------------------- ModelRegistry

struct ModelRegistry::Impl {
  mutable std::mutex mu;
  std::condition_variable cv;
  struct Held {
    std::string alias;
    std::unique_ptr<Engine> engine;
  };
  std::vector<Held> held;
  std::unordered_map<std::string, std::size_t> index;
  std::unordered_map<std::string, std::uint32_t> active;
};

ModelRegistry::ModelRegistry() : impl_(std::make_shared<Impl>()) {}
ModelRegistry::~ModelRegistry() = default;

void ModelRegistry::add(const std::string& alias, std::unique_ptr<Engine> engine) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->index.count(alias)) impl_->held[impl_->index[alias]].engine = std::move(engine);
  else {
    impl_->index[alias] = impl_->held.size();
    impl_->held.push_back(Impl::Held{alias, std::move(engine)});
  }
  impl_->active[alias] = 0;
}

bool ModelRegistry::has(const std::string& alias) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->index.count(alias) > 0;
}

std::vector<ModelRegistry::Entry> ModelRegistry::list() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  std::vector<Entry> out;
  out.reserve(impl_->held.size());
  for (const auto& h : impl_->held) out.push_back(Entry{h.alias, h.engine->info()});
  return out;
}

Engine& ModelRegistry::lease(const std::string& alias) {
  std::unique_lock<std::mutex> lk(impl_->mu);
  for (;;) {
    auto it = impl_->index.find(alias);
    if (it == impl_->index.end()) {
      throw Error(Error::Code::InvalidArgument, "unknown model", alias);
    }
    const std::size_t slot = it->second;
    Engine& eng = *impl_->held[slot].engine;
    const std::uint32_t maxc = std::max<std::uint32_t>(1, eng.info().max_concurrency);
    if (impl_->active[alias] < maxc) {
      ++impl_->active[alias];
      return eng;
    }
    if (!impl_->cv.wait_for(lk, kLeaseTimeout, [this, &alias] {
          const auto i2 = impl_->index.find(alias);
          return i2 != impl_->index.end() &&
                 impl_->active[alias] < std::max<std::uint32_t>(1, impl_->held[i2->second].engine->info().max_concurrency);
        })) {
      throw Error(Error::Code::Capacity, "lease timeout", alias);
    }
  }
}

void ModelRegistry::release(const std::string& alias) noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->active.find(alias);
  if (it != impl_->active.end() && it->second > 0) --it->second;
  impl_->cv.notify_all();
}

// ---------------------------------------------------------------- Server 基类

Server::Server() = default;
Server::~Server() = default;

// ---------------------------------------------------------------- HttpServer::Impl

namespace {

struct RouteCtx {
  HttpServer::Impl* impl;
  HttpRequest req;
  std::string request_id;
};

}  // namespace

struct HttpServer::Impl {
  ServerConfig cfg;
  /// SSE 心跳空闲间隔（秒）。生产默认 15 秒（docs/API.md 对外的口径）；冻结头里的
  /// ServerConfig 没有这个字段，所以和 set_tokenizer 一样走具体类的注入口。
  /// <=0 表示关闭心跳（不建 HeartbeatWriter）；不能让 <=0 进到 wait_for，
  /// 否则条件变量立即超时会变成忙等刷 comment。
  /// 测试注入短间隔只影响测试进程自身，不改变默认值。
  int sse_heartbeat_interval_seconds = 15;
  bool vision_enabled = false;
  std::string vision_model_path;
  ModelRegistry* models = nullptr;
  GenerateFn hook;
  std::shared_ptr<const Tokenizer> tok;

  std::atomic<std::uint64_t> requests{0};
  std::atomic<std::uint64_t> sse_streams{0};
  std::atomic<std::uint64_t> errors{0};
  std::atomic<std::uint64_t> cancelled{0};
  mutable std::atomic<std::uint64_t> seq{0};

  int listen_fd = -1;
  std::uint16_t port = 0;
  std::atomic<bool> running{false};
  std::thread accept_thread;
  std::thread stats_thread;
  std::mutex stats_mu;
  std::condition_variable stats_cv;
  std::vector<std::thread> conns;
  std::mutex conns_mu;

  // 扩展请求元数据（不改动冻结头 GenerationRequest）
  struct ReqMeta {
    bool parse_thinking = true;
    bool disable_thinking = false;
    bool starts_in_think = false;
    bool parse_tools = false;
    bool is_responses = false;
    std::string response_id;
    std::string previous_response_id;
    std::vector<Message> base_messages;
    std::vector<float> vision_embeddings;
    std::uint32_t vision_tokens = 0;
    std::uint32_t vision_dim = 0;
  };
  std::mutex meta_mu;
  std::unordered_map<std::string, ReqMeta> meta_map;

  void set_meta(const std::string& rid, ReqMeta m) {
    std::lock_guard<std::mutex> lk(meta_mu);
    meta_map[rid] = std::move(m);
  }
  ReqMeta get_meta(const std::string& rid) {
    std::lock_guard<std::mutex> lk(meta_mu);
    auto it = meta_map.find(rid);
    return it == meta_map.end() ? ReqMeta{} : it->second;
  }
  void erase_meta(const std::string& rid) {
    std::lock_guard<std::mutex> lk(meta_mu);
    meta_map.erase(rid);
  }

  // OpenAI Responses API 会话状态缓存（bounded FIFO, 最多 256 条）
  static constexpr std::size_t kMaxStoredResponses = 256;
  std::mutex resp_mu;
  std::unordered_map<std::string, std::vector<Message>> resp_store;
  std::deque<std::string> resp_order;

  void store_response_history(const std::string& resp_id, const std::vector<Message>& msgs) {
    if (resp_id.empty()) return;
    std::lock_guard<std::mutex> lk(resp_mu);
    if (!resp_store.count(resp_id)) {
      resp_order.push_back(resp_id);
      while (resp_order.size() > kMaxStoredResponses) {
        resp_store.erase(resp_order.front());
        resp_order.pop_front();
      }
    }
    resp_store[resp_id] = msgs;
  }
  std::vector<Message> load_response_history(const std::string& resp_id) {
    if (resp_id.empty()) return {};
    std::lock_guard<std::mutex> lk(resp_mu);
    auto it = resp_store.find(resp_id);
    return it == resp_store.end() ? std::vector<Message>{} : it->second;
  }

  static void prepend_system_prompt(std::vector<Message>& msgs, const std::string& extra) {
    if (extra.empty()) return;
    if (!msgs.empty() && msgs[0].role == "system") {
      if (!msgs[0].content.empty()) msgs[0].content += "\n\n";
      msgs[0].content += extra;
    } else {
      Message sys;
      sys.role = "system";
      sys.content = extra;
      msgs.insert(msgs.begin(), std::move(sys));
    }
  }

  static void parse_thinking_control(const Value& body, bool* parse_thinking, bool* disable_thinking) {
    *parse_thinking = true;
    *disable_thinking = false;
    if (const Value* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
      if (const Value* et = ctk->find("enable_thinking"); et && et->is_bool() && !et->as_bool()) {
        *disable_thinking = true;
      }
    }
    if (const Value* et = body.find("enable_thinking"); et && et->is_bool() && !et->as_bool()) {
      *disable_thinking = true;
    }
    if (const Value* th = body.find("thinking"); th && th->is_object()) {
      if (const Value* t = th->find("type"); t && t->is_string() && t->as_string() == "disabled") {
        *disable_thinking = true;
      }
    }
    if (const Value* rs = body.find("reasoning"); rs && rs->is_object()) {
      if (const Value* ef = rs->find("effort"); ef && ef->is_string() && ef->as_string() == "none") {
        *disable_thinking = true;
      }
    }
    if (const Value* re = body.find("reasoning_effort"); re && re->is_string() && re->as_string() == "none") {
      *disable_thinking = true;
    }
    if (*disable_thinking) *parse_thinking = false;
  }

  static bool apply_common_sampling(const Value& body, const char* stop_key,
                                    GenerationRequest& gr, std::string* err) {
    if (!parse_stop_list(body.find(stop_key), gr.sampling.stop, err)) return false;
    if (const Value* so = body.find("stream_options"); so && so->is_object()) {
      if (const Value* iu = so->find("include_usage"); iu && iu->as_bool()) gr.include_usage = true;
    }
    if (const Value* t = body.find("temperature"); t && t->is_number()) gr.sampling.temperature = float(t->as_number());
    if (const Value* p = body.find("top_p"); p && p->is_number()) gr.sampling.top_p = float(p->as_number());
    if (const Value* mp = body.find("min_p"); mp && mp->is_number()) gr.sampling.min_p = float(mp->as_number());
    if (const Value* k = body.find("top_k"); k && k->is_number()) gr.sampling.top_k = int(k->as_integer());
    if (const Value* f = body.find("frequency_penalty"); f && f->is_number()) gr.sampling.frequency_penalty = float(f->as_number());
    if (const Value* pp = body.find("presence_penalty"); pp && pp->is_number()) gr.sampling.presence_penalty = float(pp->as_number());
    if (const Value* r = body.find("repetition_penalty"); r && r->is_number()) gr.sampling.repetition_penalty = float(r->as_number());
    if (const Value* s = body.find("seed"); s && s->is_number()) gr.sampling.seed = uint32_t(s->as_integer());
    return true;
  }

  void join_conns() {
    std::vector<std::thread> ths;
    {
      std::lock_guard<std::mutex> lk(conns_mu);
      ths.swap(conns);
    }
    for (auto& t : ths)
      if (t.joinable()) t.join();
  }

  ApiFamily family_of(const std::string& path) const {
    return path.rfind("/v1/messages", 0) == 0 ? ApiFamily::Anthropic : ApiFamily::OpenAi;
  }

  std::string error_body(const ApiError& err) const {
    if (err.family == ApiFamily::Anthropic) {
      Value e = Value::object({
          {"type", Value::string(err.type)},
          {"message", Value::string(err.message)},
      });
      return Value::object({{"type", Value::string("error")}, {"error", e}}).dump(-1);
    }
    Value e = Value::object({
        {"message", Value::string(err.message)},
        {"type", Value::string(err.type)},
        {"code", err.code.empty() ? Value() : Value::string(err.code)},
        {"param", Value()},
    });
    return Value::object({{"error", e}}).dump(-1);
  }

  /// 401/404/400 等统一出口：统计 + 错误体。
  HttpResponse fail(const ApiError& err) {
    HttpResponse r;
    r.status = err.http_status;
    r.body = error_body(err);
    ++errors;
    return r;
  }

  bool check_auth(const HttpRequest& req, std::string* err) const {
    if (cfg.api_keys.empty()) return true;
    std::string given;
    if (const std::string* h = req.headers.get("authorization")) {
      const std::string& v = *h;
      const std::string prefix = "Bearer ";
      if (v.size() > prefix.size() && v.compare(0, prefix.size(), prefix) == 0) given = v.substr(prefix.size());
      else given = v;
    } else if (const std::string* key_hdr = req.headers.get("x-api-key")) {
      given = *key_hdr;
    }
    for (const auto& k : cfg.api_keys) {
      if (k == given) return true;
    }
    *err = "invalid api key";
    return false;
  }

  /// 请求解析失败 → 400。
  HttpResponse bad_request(const std::string& msg, ApiFamily family, const std::string& rid) {
    ApiError err;
    err.http_status = 400;
    err.family = family;
    err.type = "invalid_request_error";
    err.message = msg;
    err.request_id = rid;
    return fail(err);
  }

  HttpResponse not_found(const std::string& msg, ApiFamily family, const std::string& rid) {
    ApiError err;
    err.http_status = 404;
    err.family = family;
    err.type = "not_found_error";
    err.message = msg;
    err.request_id = rid;
    return fail(err);
  }

  // ---------------------------------------------------------------- DTO 解析

  struct VisionAccum {
    std::vector<float> embeddings;
    std::uint32_t tokens = 0;
    std::uint32_t dim = 0;
  };

  static bool try_encode_base64_image(std::string_view b64_payload, const std::string& mime,
                                      std::string* out, VisionAccum* acc) {
    auto enc_fn = pt10::vision::global_encode_fn();
    if (!enc_fn) return false;
    std::vector<std::uint8_t> raw_bytes;
    if (!pt10::vision::base64_decode(b64_payload, raw_bytes)) return false;
    std::vector<std::uint8_t> rgb;
    int w = 0, h = 0;
    if (!pt10::vision::decode_image_rgb_u8(raw_bytes, rgb, w, h)) {
      std::fprintf(stderr, "[aerinfer] vision decode skipped for mime=%s (%zu bytes; supported: JPEG/PNG/BMP/PPM)\n",
                   mime.c_str(), raw_bytes.size());
      return false;
    }
    std::vector<float> emb;
    std::uint32_t n_tok = 0, dim = 0;
    double ms = 0.0;
    if (!enc_fn(rgb.data(), w, h, &emb, &n_tok, &dim, &ms) || n_tok == 0 || dim == 0) {
      return false;
    }
    std::fprintf(stderr, "[aerinfer] vision encoded %dx%d %s -> %ux%u tokens in %.2f ms\n",
                 w, h, mime.c_str(), n_tok, dim, ms);
    std::fflush(stderr);
    if (acc) {
      if (acc->dim == 0) acc->dim = dim;
      if (acc->dim == dim) {
        acc->embeddings.insert(acc->embeddings.end(), emb.begin(), emb.end());
        acc->tokens += n_tok;
      }
    }
    if (out) {
      *out += "<|vision_start|>";
      for (std::uint32_t i = 0; i < n_tok; ++i) *out += "<|image_pad|>";
      *out += "<|vision_end|>";
    }
    return true;
  }

  static bool format_image_part(const Value& part, bool allow_vision, std::string* out,
                                std::string* err, VisionAccum* acc = nullptr) {
    std::string url;
    std::string mime = "image/*";
    if (const Value* src = part.find("source"); src && src->is_object()) {
      const Value* st = src->find("type");
      const std::string stype = (st && st->is_string()) ? st->as_string() : "";
      if (stype == "base64") {
        if (const Value* mt = src->find("media_type"); mt && mt->is_string()) mime = mt->as_string();
        const Value* d = src->find("data");
        if (!d || !d->is_string() || d->as_string().empty()) {
          if (err) *err = "image base64 source requires non-empty 'data'";
          return false;
        }
        if (!allow_vision) {
          if (err) *err = "vision input is disabled; restart aerinfer-serve with --vision";
          return false;
        }
        if (try_encode_base64_image(d->as_string(), mime, out, acc)) return true;
        const std::size_t approx_bytes = (d->as_string().size() * 3u) / 4u;
        if (out) {
          *out += "[image: " + mime + ", ~" + std::to_string(approx_bytes) + " bytes]";
        }
        return true;
      } else if (stype == "url") {
        if (const Value* u = src->find("url"); u && u->is_string()) url = u->as_string();
      } else {
        if (err) *err = "unsupported image source type: " + stype;
        return false;
      }
    } else if (const Value* iu = part.find("image_url")) {
      if (iu->is_string()) url = iu->as_string();
      else if (iu->is_object()) {
        if (const Value* u = iu->find("url"); u && u->is_string()) url = u->as_string();
      }
    }
    if (url.empty()) {
      if (err) *err = "image content part missing valid 'image_url' or 'source'";
      return false;
    }
    if (!allow_vision) {
      if (err) *err = "vision input is disabled; restart aerinfer-serve with --vision";
      return false;
    }
    if (url.rfind("data:", 0) == 0) {
      const std::size_t comma = url.find(',');
      if (comma == std::string::npos || comma + 1 >= url.size()) {
        if (err) *err = "invalid data URI in image_url";
        return false;
      }
      const std::size_t semi = url.find(';');
      if (semi != std::string::npos && semi > 5 && semi < comma) {
        mime = url.substr(5, semi - 5);
      }
      const std::string_view payload(url.data() + comma + 1, url.size() - comma - 1);
      if (try_encode_base64_image(payload, mime, out, acc)) return true;
      const std::size_t approx_bytes = (payload.size() * 3u) / 4u;
      if (out) {
        *out += "[image: " + mime + ", ~" + std::to_string(approx_bytes) + " bytes]";
      }
    } else {
      if (out) *out += "[image: " + url + "]";
    }
    return true;
  }

  static std::vector<Message> parse_openai_messages(const Value& msgs, std::string* err,
                                                    bool allow_vision = false,
                                                    VisionAccum* acc = nullptr) {
    std::vector<Message> out;
    if (!msgs.is_array()) {
      *err = "'messages' must be an array";
      return out;
    }
    for (const auto& m : msgs.as_array()) {
      if (!m.is_object() || !m.find("role") || !m.find("role")->is_string()) {
        *err = "each message needs a string 'role'";
        return {};
      }
      Message msg;
      msg.role = m.find("role")->as_string();
      const Value* content = m.find("content");
      if (content && content->is_string()) {
        msg.content = content->as_string();
      } else if (content && content->is_array()) {
        for (const auto& part : content->as_array()) {
          if (part.is_string()) {
            msg.content += part.as_string();
          } else if (part.is_object()) {
            if (const Value* t = part.find("type"); t && t->is_string()) {
              const std::string& ts = t->as_string();
              if (ts == "text" || ts == "input_text" || ts == "output_text") {
                if (const Value* tx = part.find("text"); tx && tx->is_string()) msg.content += tx->as_string();
              } else if (ts == "image_url" || ts == "input_image" || ts == "image") {
                if (!msg.content.empty() && msg.content.back() != '\n') msg.content.push_back('\n');
                if (!format_image_part(part, allow_vision, &msg.content, err, acc)) return {};
              }
            }
          }
        }
      } else if (content && content->is_null()) {
        // assistant tool_calls 或预填充可为 null
      } else if (!content && m.find("tool_calls")) {
        // 允许只含 tool_calls 省略 content 的 assistant 消息
      } else {
        *err = "message 'content' must be a string or an array of parts";
        return {};
      }
      if (const Value* rc = m.find("reasoning_content"); rc && rc->is_string() && !rc->as_string().empty()) {
        msg.content = "<think>\n" + rc->as_string() + "\n</think>\n" + msg.content;
      }
      if (const Value* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
        for (const auto& tc : tcs->as_array()) {
          if (!tc.is_object()) continue;
          const Value* fn = tc.find("function");
          if (!fn || !fn->is_object()) continue;
          const Value* fn_name = fn->find("name");
          if (!fn_name || !fn_name->is_string()) continue;
          Value args_val = Value::object();
          if (const Value* av = fn->find("arguments")) {
            if (av->is_object()) args_val = *av;
            else if (av->is_string()) {
              std::string aerr;
              Value parsed = Value::parse(av->as_string(), &aerr);
              if (aerr.empty()) args_val = std::move(parsed);
            }
          }
          if (!msg.content.empty() && msg.content.back() != '\n') msg.content.push_back('\n');
          msg.content += "<tool_call>\n";
          msg.content += Value::object({{"name", *fn_name}, {"arguments", std::move(args_val)}}).dump(-1);
          msg.content += "\n</tool_call>";
        }
      }
      if (msg.role == "tool") {
        msg.role = "user";
        msg.content = "<tool_response>\n" + msg.content + "\n</tool_response>";
      }
      if (const Value* n = m.find("name"); n && n->is_string()) msg.name = n->as_string();
      out.push_back(std::move(msg));
    }
    return out;
  }

  static std::vector<Message> parse_anthropic_messages(const Value& msgs, std::string* err,
                                                       bool allow_vision = false,
                                                       VisionAccum* acc = nullptr) {
    std::vector<Message> out;
    if (!msgs.is_array()) {
      *err = "'messages' must be an array";
      return out;
    }
    for (const auto& m : msgs.as_array()) {
      if (!m.is_object() || !m.find("role") || !m.find("role")->is_string()) {
        *err = "each message needs a string 'role'";
        return {};
      }
      Message msg;
      msg.role = m.find("role")->as_string();
      const Value* content = m.find("content");
      if (content && content->is_string()) {
        msg.content = content->as_string();
      } else if (content && content->is_array()) {
        for (const auto& part : content->as_array()) {
          if (part.is_string()) {
            msg.content += part.as_string();
          } else if (part.is_object()) {
            const Value* t = part.find("type");
            if (!t || !t->is_string()) continue;
            const std::string& ts = t->as_string();
            if (ts == "text") {
              if (const Value* tx = part.find("text"); tx && tx->is_string()) msg.content += tx->as_string();
            } else if (ts == "image" || ts == "image_url" || ts == "input_image") {
              if (!msg.content.empty() && msg.content.back() != '\n') msg.content.push_back('\n');
              if (!format_image_part(part, allow_vision, &msg.content, err, acc)) return {};
            } else if (ts == "thinking") {
              if (const Value* th = part.find("thinking"); th && th->is_string()) {
                msg.content += "<think>\n" + th->as_string() + "\n</think>\n";
              }
            } else if (ts == "tool_use") {
              const Value* nm = part.find("name");
              if (nm && nm->is_string()) {
                const Value* inp = part.find("input");
                Value args_val = (inp && inp->is_object()) ? *inp : Value::object();
                if (!msg.content.empty() && msg.content.back() != '\n') msg.content.push_back('\n');
                msg.content += "<tool_call>\n";
                msg.content += Value::object({{"name", *nm}, {"arguments", std::move(args_val)}}).dump(-1);
                msg.content += "\n</tool_call>";
              }
            } else if (ts == "tool_result") {
              std::string rtext;
              if (const Value* rc = part.find("content")) rtext = content_to_text(*rc);
              if (!msg.content.empty() && msg.content.back() != '\n') msg.content.push_back('\n');
              msg.content += "<tool_response>\n" + rtext + "\n</tool_response>";
            }
          }
        }
      } else if (content && !content->is_null()) {
        *err = "message 'content' must be a string or an array of blocks";
        return {};
      }
      out.push_back(std::move(msg));
    }
    return out;
  }

  static std::string content_to_text(const Value& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
      std::string out;
      for (const auto& part : content.as_array()) {
        if (part.is_string()) out += part.as_string();
        else if (part.is_object()) {
          if (const Value* t = part.find("text"); t && t->is_string()) out += t->as_string();
        }
      }
      return out;
    }
    return {};
  }

  static bool parse_stop_list(const Value* v, std::vector<std::string>& out, std::string* err) {
    if (!v || v->is_null()) return true;
    if (v->is_string()) {
      out.push_back(v->as_string());
      return true;
    }
    if (v->is_array()) {
      for (const auto& s : v->as_array()) {
        if (!s.is_string()) {
          *err = "'stop' entries must be strings";
          return false;
        }
        out.push_back(s.as_string());
      }
      return true;
    }
    *err = "'stop' must be a string or an array";
    return false;
  }

  // ---------------------------------------------------------------- 默认生成钩子

  void default_generate(const GenerationRequest& req, SseWriter* writer, GenerationResponse& resp) {
    if (!tok) throw Error(Error::Code::Contract, "server tokenizer not set");
    Engine& eng = models->lease(req.model);
    struct Release {
      ModelRegistry* m;
      std::string alias;
      ~Release() { m->release(alias); }
    } rel{models, req.model};

    const ReqMeta meta = get_meta(req.request_id);

    // prompt 组装
    std::string prompt_text;
    if (!req.raw_prompt.empty()) {
      prompt_text = req.raw_prompt;
    } else {
      prompt_text = tok->apply_chat_template(req.messages, /*add_generation_prompt=*/true);
      if (meta.disable_thinking && prompt_text.find("<think>") == std::string::npos) {
        prompt_text += "<think>\n\n</think>\n\n";
      }
    }
    bool add_bos = false;
    if (const auto* bpe = dynamic_cast<const BpeTokenizer*>(tok.get())) add_bos = bpe->add_bos_default();
    const std::vector<int> prompt_tokens = tok->encode(prompt_text, add_bos, /*parse_special=*/true);

    const bool completions_style_pre = !req.raw_prompt.empty();
    const std::size_t last_think_open = prompt_text.rfind("<think>");
    const std::size_t last_think_close = prompt_text.rfind("</think>");
    const bool prompt_starts_in_think =
        !completions_style_pre && meta.parse_thinking &&
        last_think_open != std::string::npos &&
        (last_think_close == std::string::npos || last_think_open > last_think_close);
    if (prompt_starts_in_think) {
      std::lock_guard<std::mutex> lk(meta_mu);
      meta_map[req.request_id].starts_in_think = true;
    }

    const std::int64_t created = unix_now();
    const std::string model_out = req.model.empty() ? eng.info().model : req.model;

    SamplingParams params = req.sampling;
    if (params.max_tokens == 0) params.max_tokens = cfg.default_max_tokens;

    std::atomic<bool> cancel{false};

    const ReqMeta vis_meta = get_meta(req.request_id);
    if (!req.stream) {
      pt10::vision::VisionEmbedScope vis_scope(
          vis_meta.vision_embeddings, vis_meta.vision_tokens, vis_meta.vision_dim);
      const std::string text = eng.generate(prompt_tokens, params, TokenSink{}, &cancel);
      const Usage u = eng.last_usage();
      resp.text = text;
      resp.usage = u;
      resp.usage.prompt_tokens = static_cast<std::uint32_t>(prompt_tokens.size());
      resp.finish_reason = u.finish_reason.empty() ? std::string("stop") : u.finish_reason;
      resp.model_canonical = eng.info().model;
      if (cancel.load()) ++cancelled;
      return;
    }

    // ---- 流式
    ++sse_streams;
    std::shared_ptr<HeartbeatWriter> hb;
    if (!cfg.sse_heartbeat_comment.empty() && sse_heartbeat_interval_seconds > 0) {
      hb = std::make_shared<HeartbeatWriter>(writer, cfg.sse_heartbeat_comment,
                                             std::chrono::seconds(sse_heartbeat_interval_seconds));
      writer = hb.get();
    }

    const std::uint32_t prompt_tokens_n = static_cast<std::uint32_t>(prompt_tokens.size());
    std::string finish = "stop";
    std::uint32_t completion_tokens = 0;
    const bool completions_style = !req.raw_prompt.empty();
    const bool use_splitter = !completions_style && (meta.parse_thinking || meta.parse_tools);
    detail::StreamTagSplitter splitter(meta.parse_thinking && !completions_style,
                                       meta.parse_tools && !completions_style,
                                       prompt_starts_in_think);
    const std::string stream_id = meta.is_responses
                                      ? (meta.response_id.empty() ? ("resp-" + hex_id(seq.fetch_add(1) + 1)) : meta.response_id)
                                      : (std::string(completions_style ? "cmpl-" : "chatcmpl-") +
                                         hex_id(seq.fetch_add(1) + 1));

    // Anthropic 动态块索引状态
    int ant_idx = -1;
    std::string ant_block_type;  // "" | "thinking" | "text"
    auto ant_open_block = [&](const std::string& type) -> bool {
      if (ant_block_type == type) return true;
      if (!ant_block_type.empty()) {
        if (!writer->event("content_block_stop",
                           Value::object({{"type", Value::string("content_block_stop")},
                                          {"index", Value::integer(ant_idx)}}).dump(-1))) return false;
      }
      ++ant_idx;
      ant_block_type = type;
      Value cb = (type == "thinking")
                     ? Value::object({{"type", Value::string("thinking")}, {"thinking", Value::string()}})
                     : Value::object({{"type", Value::string("text")}, {"text", Value::string()}});
      return writer->event("content_block_start",
                           Value::object({{"type", Value::string("content_block_start")},
                                          {"index", Value::integer(ant_idx)},
                                          {"content_block", std::move(cb)}}).dump(-1));
    };

    // Responses API 流式状态
    const std::string resp_msg_id = "msg-" + hex_id(seq.fetch_add(1) + 1);
    bool resp_msg_opened = false;
    std::string resp_acc_text;
    std::string resp_acc_reasoning;

    auto emit_reasoning = [&](std::string_view chunk) -> bool {
      if (chunk.empty()) return true;
      if (req.family == ApiFamily::Anthropic) {
        if (!ant_open_block("thinking")) return false;
        return writer->event("content_block_delta",
                             Value::object({
                                 {"type", Value::string("content_block_delta")},
                                 {"index", Value::integer(ant_idx)},
                                 {"delta", Value::object({
                                     {"type", Value::string("thinking_delta")},
                                     {"thinking", Value::string(std::string(chunk))},
                                 })},
                             }).dump(-1));
      } else if (meta.is_responses) {
        resp_acc_reasoning.append(chunk);
        return true;
      } else {
        Value delta = Value::object({{"reasoning_content", Value::string(std::string(chunk))}});
        Value choice = Value::object({
            {"index", Value::integer(0)},
            {"delta", delta},
            {"finish_reason", Value()},
        });
        Value c = Value::object({
            {"id", Value::string(stream_id)},
            {"object", Value::string("chat.completion.chunk")},
            {"created", Value::integer(created)},
            {"model", Value::string(model_out)},
            {"choices", Value::array({choice})},
        });
        return writer->event("", c.dump(-1));
      }
    };

    auto emit_content = [&](std::string_view chunk) -> bool {
      if (chunk.empty()) return true;
      if (req.family == ApiFamily::Anthropic) {
        if (!ant_open_block("text")) return false;
        return writer->event("content_block_delta",
                             Value::object({
                                 {"type", Value::string("content_block_delta")},
                                 {"index", Value::integer(ant_idx)},
                                 {"delta", Value::object({
                                     {"type", Value::string("text_delta")},
                                     {"text", Value::string(std::string(chunk))},
                                 })},
                             }).dump(-1));
      } else if (meta.is_responses) {
        if (!resp_msg_opened) {
          resp_msg_opened = true;
          Value item = Value::object({
              {"id", Value::string(resp_msg_id)},
              {"type", Value::string("message")},
              {"status", Value::string("in_progress")},
              {"role", Value::string("assistant")},
              {"content", Value::array()},
          });
          if (!writer->event("response.output_item.added",
                             Value::object({
                                 {"type", Value::string("response.output_item.added")},
                                 {"output_index", Value::integer(0)},
                                 {"item", std::move(item)},
                             }).dump(-1))) return false;
          if (!writer->event("response.content_part.added",
                             Value::object({
                                 {"type", Value::string("response.content_part.added")},
                                 {"item_id", Value::string(resp_msg_id)},
                                 {"output_index", Value::integer(0)},
                                 {"content_index", Value::integer(0)},
                                 {"part", Value::object({
                                     {"type", Value::string("output_text")},
                                     {"text", Value::string()},
                                     {"annotations", Value::array()},
                                 })},
                             }).dump(-1))) return false;
        }
        resp_acc_text.append(chunk);
        return writer->event("response.output_text.delta",
                             Value::object({
                                 {"type", Value::string("response.output_text.delta")},
                                 {"item_id", Value::string(resp_msg_id)},
                                 {"output_index", Value::integer(0)},
                                 {"content_index", Value::integer(0)},
                                 {"delta", Value::string(std::string(chunk))},
                             }).dump(-1));
      } else if (completions_style) {
        Value choice = Value::object({
            {"index", Value::integer(0)},
            {"text", Value::string(std::string(chunk))},
            {"logprobs", Value()},
            {"finish_reason", Value()},
        });
        Value c = Value::object({
            {"id", Value::string(stream_id)},
            {"object", Value::string("text_completion")},
            {"created", Value::integer(created)},
            {"model", Value::string(model_out)},
            {"choices", Value::array({choice})},
        });
        return writer->event("", c.dump(-1));
      } else {
        Value delta = Value::object({{"content", Value::string(std::string(chunk))}});
        Value choice = Value::object({
            {"index", Value::integer(0)},
            {"delta", delta},
            {"finish_reason", Value()},
        });
        Value c = Value::object({
            {"id", Value::string(stream_id)},
            {"object", Value::string("chat.completion.chunk")},
            {"created", Value::integer(created)},
            {"model", Value::string(model_out)},
            {"choices", Value::array({choice})},
        });
        return writer->event("", c.dump(-1));
      }
    };

    TokenSink sink = [&](std::string_view piece) -> bool {
      if (writer->client_disconnected()) {
        cancel.store(true);
        return false;
      }
      if (use_splitter) {
        auto d = splitter.feed(piece);
        if (!emit_reasoning(d.reasoning) || !emit_content(d.content)) {
          cancel.store(true);
          return false;
        }
        return true;
      }
      if (!emit_content(piece)) {
        cancel.store(true);
        return false;
      }
      return true;
    };

    if (req.family == ApiFamily::Anthropic) {
      Value usage0 = Value::object({
          {"input_tokens", Value::integer(prompt_tokens_n)},
          {"output_tokens", Value::integer(0)},
      });
      Value msg = Value::object({
          {"id", Value::string("msg-" + hex_id(seq.fetch_add(1) + 1))},
          {"type", Value::string("message")},
          {"role", Value::string("assistant")},
          {"content", Value::array()},
          {"model", Value::string(model_out)},
          {"stop_reason", Value()},
          {"stop_sequence", Value()},
          {"usage", usage0},
      });
      writer->event("message_start",
                    Value::object({{"type", Value::string("message_start")}, {"message", msg}}).dump(-1));
      writer->event("ping", Value::object({{"type", Value::string("ping")}}).dump(-1));
      if (!meta.parse_thinking) {
        ant_open_block("text");
      }
    } else if (meta.is_responses) {
      Value r0 = Value::object({
          {"id", Value::string(stream_id)},
          {"object", Value::string("response")},
          {"created_at", Value::integer(created)},
          {"status", Value::string("in_progress")},
          {"model", Value::string(model_out)},
          {"output", Value::array()},
      });
      writer->event("response.created",
                    Value::object({{"type", Value::string("response.created")}, {"response", r0}}).dump(-1));
      writer->event("response.in_progress",
                    Value::object({{"type", Value::string("response.in_progress")}, {"response", r0}}).dump(-1));
    } else if (completions_style) {
      Value choice = Value::object({
          {"index", Value::integer(0)},
          {"text", Value::string()},
          {"logprobs", Value()},
          {"finish_reason", Value()},
      });
      writer->event("",
                    Value::object({
                        {"id", Value::string(stream_id)},
                        {"object", Value::string("text_completion")},
                        {"created", Value::integer(created)},
                        {"model", Value::string(model_out)},
                        {"choices", Value::array({choice})},
                    }).dump(-1));
    } else {
      Value delta = Value::object({
          {"role", Value::string("assistant")},
          {"content", Value::string()},
      });
      Value choice = Value::object({
          {"index", Value::integer(0)},
          {"delta", delta},
          {"finish_reason", Value()},
      });
      writer->event("",
                    Value::object({
                        {"id", Value::string(stream_id)},
                        {"object", Value::string("chat.completion.chunk")},
                        {"created", Value::integer(created)},
                        {"model", Value::string(model_out)},
                        {"choices", Value::array({choice})},
                    }).dump(-1));
    }

    pt10::vision::VisionEmbedScope vis_scope(
        vis_meta.vision_embeddings, vis_meta.vision_tokens, vis_meta.vision_dim);
    const std::string text = eng.generate(prompt_tokens, params, sink, &cancel);
    if (use_splitter && !cancel.load()) {
      auto tail = splitter.finish();
      emit_reasoning(tail.reasoning);
      emit_content(tail.content);
    }
    const Usage u = eng.last_usage();
    completion_tokens = u.completion_tokens;
    finish = u.finish_reason.empty() ? std::string("stop") : u.finish_reason;
    if (cancel.load() || finish == "cancelled") ++cancelled;

    // 解析 tool_calls（仅当启用了 parse_tools 且流式捕获到 <tool_call>）
    std::vector<detail::ParsedToolCall> stream_tcs;
    if (meta.parse_tools && !completions_style && splitter.saw_tool_call()) {
      auto parsed = detail::parse_model_output(splitter.raw_tool_buf(), false, true,
                                               req.family == ApiFamily::Anthropic,
                                               seq.fetch_add(16) + 1);
      stream_tcs = std::move(parsed.tool_calls);
      if (!parsed.content.empty()) emit_content(parsed.content);
    }

    if (req.family == ApiFamily::Anthropic) {
      if (!ant_block_type.empty()) {
        writer->event("content_block_stop",
                      Value::object({{"type", Value::string("content_block_stop")},
                                     {"index", Value::integer(ant_idx)}}).dump(-1));
      } else if (stream_tcs.empty()) {
        ant_open_block("text");
        writer->event("content_block_stop",
                      Value::object({{"type", Value::string("content_block_stop")},
                                     {"index", Value::integer(ant_idx)}}).dump(-1));
      }
      for (const auto& tc : stream_tcs) {
        ++ant_idx;
        writer->event("content_block_start",
                      Value::object({
                          {"type", Value::string("content_block_start")},
                          {"index", Value::integer(ant_idx)},
                          {"content_block", Value::object({
                              {"type", Value::string("tool_use")},
                              {"id", Value::string(tc.id)},
                              {"name", Value::string(tc.name)},
                              {"input", Value::object()},
                          })},
                      }).dump(-1));
        writer->event("content_block_delta",
                      Value::object({
                          {"type", Value::string("content_block_delta")},
                          {"index", Value::integer(ant_idx)},
                          {"delta", Value::object({
                              {"type", Value::string("input_json_delta")},
                              {"partial_json", Value::string(tc.arguments_json)},
                          })},
                      }).dump(-1));
        writer->event("content_block_stop",
                      Value::object({{"type", Value::string("content_block_stop")},
                                     {"index", Value::integer(ant_idx)}}).dump(-1));
      }
      std::string stop_reason = "end_turn";
      if (!stream_tcs.empty()) stop_reason = "tool_use";
      else if (finish == "length") stop_reason = "max_tokens";
      writer->event("message_delta",
                    Value::object({
                        {"type", Value::string("message_delta")},
                        {"delta", Value::object({
                            {"stop_reason", Value::string(stop_reason)},
                            {"stop_sequence", Value()},
                        })},
                        {"usage", Value::object({
                            {"output_tokens", Value::integer(completion_tokens)},
                        })},
                    }).dump(-1));
      writer->event("message_stop", Value::object({{"type", Value::string("message_stop")}}).dump(-1));
    } else if (meta.is_responses) {
      json_mini::Array out_items;
      if (!resp_acc_reasoning.empty()) {
        out_items.push_back(Value::object({
            {"id", Value::string("rs-" + hex_id(seq.fetch_add(1) + 1))},
            {"type", Value::string("reasoning")},
            {"summary", Value::array({Value::object({
                {"type", Value::string("summary_text")},
                {"text", Value::string(resp_acc_reasoning)},
            })})},
        }));
      }
      if (resp_msg_opened) {
        writer->event("response.output_text.done",
                      Value::object({
                          {"type", Value::string("response.output_text.done")},
                          {"item_id", Value::string(resp_msg_id)},
                          {"output_index", Value::integer(0)},
                          {"content_index", Value::integer(0)},
                          {"text", Value::string(resp_acc_text)},
                      }).dump(-1));
        Value part = Value::object({
            {"type", Value::string("output_text")},
            {"text", Value::string(resp_acc_text)},
            {"annotations", Value::array()},
        });
        writer->event("response.content_part.done",
                      Value::object({
                          {"type", Value::string("response.content_part.done")},
                          {"item_id", Value::string(resp_msg_id)},
                          {"output_index", Value::integer(0)},
                          {"content_index", Value::integer(0)},
                          {"part", part},
                      }).dump(-1));
        Value msg_item = Value::object({
            {"id", Value::string(resp_msg_id)},
            {"type", Value::string("message")},
            {"status", Value::string("completed")},
            {"role", Value::string("assistant")},
            {"content", Value::array({part})},
        });
        writer->event("response.output_item.done",
                      Value::object({
                          {"type", Value::string("response.output_item.done")},
                          {"output_index", Value::integer(0)},
                          {"item", msg_item},
                      }).dump(-1));
        out_items.push_back(std::move(msg_item));
      }
      for (std::size_t i = 0; i < stream_tcs.size(); ++i) {
        const auto& tc = stream_tcs[i];
        Value fc = Value::object({
            {"id", Value::string(tc.id)},
            {"type", Value::string("function_call")},
            {"call_id", Value::string(tc.id)},
            {"name", Value::string(tc.name)},
            {"arguments", Value::string(tc.arguments_json)},
            {"status", Value::string("completed")},
        });
        writer->event("response.output_item.done",
                      Value::object({
                          {"type", Value::string("response.output_item.done")},
                          {"output_index", Value::integer(static_cast<long long>(i + (resp_msg_opened ? 1 : 0)))},
                          {"item", fc},
                      }).dump(-1));
        out_items.push_back(std::move(fc));
      }
      Value completed = Value::object({
          {"id", Value::string(stream_id)},
          {"object", Value::string("response")},
          {"created_at", Value::integer(created)},
          {"status", Value::string("completed")},
          {"model", Value::string(model_out)},
          {"output", Value::array(std::move(out_items))},
          {"output_text", Value::string(resp_acc_text)},
          {"usage", Value::object({
              {"input_tokens", Value::integer(prompt_tokens_n)},
              {"output_tokens", Value::integer(completion_tokens)},
              {"total_tokens", Value::integer(static_cast<long long>(prompt_tokens_n) + completion_tokens)},
          })},
      });
      writer->event("response.completed",
                    Value::object({{"type", Value::string("response.completed")}, {"response", completed}}).dump(-1));
      // 缓存会话历史供后续 previous_response_id 续聊
      std::vector<Message> hist = meta.base_messages;
      Message amsg;
      amsg.role = "assistant";
      amsg.content = resp_acc_text;
      hist.push_back(std::move(amsg));
      store_response_history(stream_id, hist);
    } else {
      if (!stream_tcs.empty()) {
        json_mini::Array tc_arr;
        for (std::size_t i = 0; i < stream_tcs.size(); ++i) {
          const auto& tc = stream_tcs[i];
          tc_arr.push_back(Value::object({
              {"index", Value::integer(static_cast<long long>(i))},
              {"id", Value::string(tc.id)},
              {"type", Value::string("function")},
              {"function", Value::object({
                  {"name", Value::string(tc.name)},
                  {"arguments", Value::string(tc.arguments_json)},
              })},
          }));
        }
        Value tc_chunk = Value::object({
            {"id", Value::string(stream_id)},
            {"object", Value::string("chat.completion.chunk")},
            {"created", Value::integer(created)},
            {"model", Value::string(model_out)},
            {"choices", Value::array({Value::object({
                {"index", Value::integer(0)},
                {"delta", Value::object({{"tool_calls", Value::array(std::move(tc_arr))}})},
                {"finish_reason", Value()},
            })})},
        });
        writer->event("", tc_chunk.dump(-1));
      }
      std::string fr = finish;
      if (!stream_tcs.empty()) fr = "tool_calls";
      else if (fr == "eos" || fr == "cancelled") fr = "stop";
      Value choice = completions_style
                        ? Value::object({
                              {"index", Value::integer(0)},
                              {"text", Value::string()},
                              {"logprobs", Value()},
                              {"finish_reason", Value::string(fr)},
                          })
                        : Value::object({
                              {"index", Value::integer(0)},
                              {"delta", Value::object()},
                              {"finish_reason", Value::string(fr)},
                          });
      Value chunk = Value::object({
          {"id", Value::string(stream_id)},
          {"object", Value::string(completions_style ? "text_completion" : "chat.completion.chunk")},
          {"created", Value::integer(created)},
          {"model", Value::string(model_out)},
          {"choices", Value::array({choice})},
      });
      if (req.include_usage) {
        chunk.as_object_mut().push_back({"usage", Value::object({
            {"prompt_tokens", Value::integer(prompt_tokens_n)},
            {"completion_tokens", Value::integer(completion_tokens)},
            {"total_tokens", Value::integer(static_cast<long long>(prompt_tokens_n) + completion_tokens)},
        })});
      }
      writer->event("", chunk.dump(-1));
      writer->event("", "[DONE]");
    }

    resp.text = text;
    resp.usage = u;
    resp.usage.prompt_tokens = prompt_tokens_n;
    resp.finish_reason = finish;
    resp.model_canonical = eng.info().model;
    erase_meta(req.request_id);
  }

  // ---------------------------------------------------------------- 路由

  HttpResponse route(const RouteCtx& ctx) {
    const ApiFamily family = family_of(ctx.req.target);
    const std::string& path = ctx.req.target;

    if (ctx.req.method == "OPTIONS") {
      return HttpResponse{204, "text/plain", "", false, {}};
    }
    if (ctx.req.method == "GET" && path == routes::kHealth) {
      auto list = models->list();
      json_mini::Array arr;
      for (const auto& e : list) arr.push_back(Value::string(e.alias));
      return HttpResponse{200, "application/json",
                          Value::object({
                              {"status", Value::string("ok")},
                              {"requests", Value::integer(requests.load())},
                              {"sse_streams", Value::integer(sse_streams.load())},
                              {"errors", Value::integer(errors.load())},
                              {"cancelled", Value::integer(cancelled.load())},
                              {"models", Value::array(std::move(arr))},
                          }).dump(-1),
                          false, {}};
    }
    if (ctx.req.method == "GET" && path == routes::kOpenAiModels) {
      json_mini::Array arr;
      for (const auto& e : models->list()) {
        arr.push_back(Value::object({
            {"id", Value::string(e.alias)},
            {"object", Value::string("model")},
            {"created", Value::integer(0)},
            {"owned_by", Value::string("pt10")},
            {"parent", Value()},
        }));
      }
      return HttpResponse{200, "application/json",
                          Value::object({{"object", Value::string("list")}, {"data", Value::array(std::move(arr))}}).dump(-1),
                          false, {}};
    }
    if (ctx.req.method == "GET" && path.rfind("/v1/models/", 0) == 0 && path.size() > 11) {
      const std::string target_id = path.substr(11);
      for (const auto& e : models->list()) {
        if (e.alias == target_id) {
          return HttpResponse{200, "application/json",
                              Value::object({
                                  {"id", Value::string(e.alias)},
                                  {"object", Value::string("model")},
                                  {"created", Value::integer(0)},
                                  {"owned_by", Value::string("pt10")},
                                  {"parent", Value()},
                              }).dump(-1),
                              false, {}};
        }
      }
      return not_found("unknown model '" + target_id + "'", family, ctx.request_id);
    }
    if (path == routes::kHealth || path == routes::kOpenAiModels) {
      return not_found("method not allowed for " + path, family, ctx.request_id);
    }
    if (ctx.req.method != "POST") {
      return not_found("no such route: " + path, family, ctx.request_id);
    }

    // POST 族：鉴权 + 版本头
    std::string auth_err;
    if (!check_auth(ctx.req, &auth_err)) {
      ApiError err;
      err.http_status = 401;
      err.family = family;
      err.type = family == ApiFamily::OpenAi ? "authentication_error" : "authentication_error";
      err.message = auth_err;
      err.request_id = ctx.request_id;
      return fail(err);
    }
    if (cfg.require_anthropic_version && family == ApiFamily::Anthropic &&
        !ctx.req.headers.get("anthropic-version")) {
      return bad_request("missing 'anthropic-version' header", family, ctx.request_id);
    }

    Value body;
    std::string perr;
    if (ctx.req.body.empty()) {
      // 允许空 body 的 POST（全部路由实际都要求 body）
      return bad_request("empty request body", family, ctx.request_id);
    }
    if (ctx.req.body.size() > cfg.max_body_bytes) {
      ApiError err;
      err.http_status = 413;
      err.family = family;
      err.type = "invalid_request_error";
      err.message = "request body exceeds " + std::to_string(cfg.max_body_bytes) + " bytes";
      return fail(err);
    }
    body = Value::parse(ctx.req.body, &perr);
    if (!perr.empty()) return bad_request("invalid json: " + perr, family, ctx.request_id);
    if (!body.is_object()) return bad_request("request body must be a JSON object", family, ctx.request_id);

    const std::string model = body.find("model") && body.find("model")->is_string()
                                ? body.find("model")->as_string() : std::string();
    if (model.empty()) return bad_request("'model' is required", family, ctx.request_id);
    if (!models->has(model)) {
      json_mini::Array known;
      for (const auto& e : models->list()) known.push_back(Value::string(e.alias));
      return not_found("unknown model '" + model + "'; known: " +
                           Value::array(std::move(known)).dump(-1),
                       family, ctx.request_id);
    }

    GenerationRequest gr;
    gr.family = family;
    gr.request_id = ctx.request_id;
    gr.model = model;
    gr.cancel_flag = false;

    if (path == routes::kOpenAiChat) return route_openai_chat(ctx, body, gr);
    if (path == routes::kOpenAiCompletions) return route_openai_completions(ctx, body, gr);
    if (path == "/v1/responses") return route_openai_responses(ctx, body, gr);
    if (path == routes::kAnthropicMessages) return route_anthropic_messages(ctx, body, gr);
    if (path == routes::kAnthropicCountTokens) return route_count_tokens(ctx, body, gr);
    return not_found("no such route: " + path, family, ctx.request_id);
  }

  HttpResponse run_generation(const RouteCtx& ctx, GenerationRequest& gr) {
    HttpResponse r;
    try {
      if (gr.stream) {
        r.sse = true;
        r.content_type = "text/event-stream";
        // SSE 的 stream_fn 在 route() 返回后才执行（handle_conn 写头之后），
        // 故 gr/resp 必须堆上并 shared_ptr 捕获，避免悬垂引用。
        // GenerationRequest 含 std::atomic 成员，不可拷贝/移动：堆上就地构造后逐字段复制。
        struct GenState {
          GenerationRequest req;
          GenerationResponse resp;
        };
        auto st = std::make_shared<GenState>();
        st->req.family = gr.family;
        st->req.request_id = gr.request_id;
        st->req.model = gr.model;
        st->req.messages = gr.messages;
        st->req.raw_prompt = gr.raw_prompt;
        st->req.sampling = gr.sampling;
        st->req.stream = gr.stream;
        st->req.include_usage = gr.include_usage;
        r.stream_fn = [this, st](SseWriter* w) { hook(st->req, w, st->resp); };
        ++requests;
      } else {
        GenerationResponse resp;
        hook(gr, nullptr, resp);
        r.body = serialize_non_stream(gr, resp);
        erase_meta(gr.request_id);
        ++requests;
      }
    } catch (const Error& e) {
      ApiError err = map_error(e, gr.family, ctx.request_id);
      return fail(err);
    }
    return r;
  }

  std::string serialize_non_stream(const GenerationRequest& gr, const GenerationResponse& resp) {
    const std::int64_t created = unix_now();
    const std::string model_out = resp.model_canonical.empty() ? gr.model : resp.model_canonical;
    const ReqMeta meta = get_meta(gr.request_id);
    std::string fr = resp.finish_reason;
    if (fr == "eos") fr = "stop";
    if (fr == "cancelled") fr = "stop";

    const bool completions_style = !gr.raw_prompt.empty();
    const detail::ParsedOutput parsed =
        completions_style
            ? detail::ParsedOutput{{}, resp.text, {}}
            : detail::parse_model_output(resp.text, meta.parse_thinking, meta.parse_tools,
                                         gr.family == ApiFamily::Anthropic,
                                         seq.fetch_add(16) + 1,
                                         meta.starts_in_think);

    if (gr.family == ApiFamily::Anthropic) {
      json_mini::Array blocks;
      if (!parsed.reasoning.empty()) {
        blocks.push_back(Value::object({
            {"type", Value::string("thinking")},
            {"thinking", Value::string(parsed.reasoning)},
        }));
      }
      if (!parsed.content.empty() || (parsed.reasoning.empty() && parsed.tool_calls.empty())) {
        blocks.push_back(Value::object({
            {"type", Value::string("text")},
            {"text", Value::string(parsed.content)},
        }));
      }
      for (const auto& tc : parsed.tool_calls) {
        blocks.push_back(Value::object({
            {"type", Value::string("tool_use")},
            {"id", Value::string(tc.id)},
            {"name", Value::string(tc.name)},
            {"input", tc.arguments_obj},
        }));
      }
      std::string stop_reason = "end_turn";
      if (!parsed.tool_calls.empty()) stop_reason = "tool_use";
      else if (fr == "length") stop_reason = "max_tokens";
      return Value::object({
          {"id", Value::string("msg-" + hex_id(seq.fetch_add(1) + 1))},
          {"type", Value::string("message")},
          {"role", Value::string("assistant")},
          {"content", Value::array(std::move(blocks))},
          {"model", Value::string(model_out)},
          {"stop_reason", Value::string(stop_reason)},
          {"stop_sequence", Value()},
          {"usage", Value::object({
              {"input_tokens", Value::integer(resp.usage.prompt_tokens)},
              {"output_tokens", Value::integer(resp.usage.completion_tokens)},
          })},
      }).dump(-1);
    }

    if (meta.is_responses) {
      const std::string rid = meta.response_id.empty() ? ("resp-" + hex_id(seq.fetch_add(1) + 1)) : meta.response_id;
      json_mini::Array out_items;
      if (!parsed.reasoning.empty()) {
        out_items.push_back(Value::object({
            {"id", Value::string("rs-" + hex_id(seq.fetch_add(1) + 1))},
            {"type", Value::string("reasoning")},
            {"summary", Value::array({Value::object({
                {"type", Value::string("summary_text")},
                {"text", Value::string(parsed.reasoning)},
            })})},
        }));
      }
      if (!parsed.content.empty() || parsed.tool_calls.empty()) {
        out_items.push_back(Value::object({
            {"id", Value::string("msg-" + hex_id(seq.fetch_add(1) + 1))},
            {"type", Value::string("message")},
            {"status", Value::string("completed")},
            {"role", Value::string("assistant")},
            {"content", Value::array({Value::object({
                {"type", Value::string("output_text")},
                {"text", Value::string(parsed.content)},
                {"annotations", Value::array()},
            })})},
        }));
      }
      for (const auto& tc : parsed.tool_calls) {
        out_items.push_back(Value::object({
            {"id", Value::string(tc.id)},
            {"type", Value::string("function_call")},
            {"call_id", Value::string(tc.id)},
            {"name", Value::string(tc.name)},
            {"arguments", Value::string(tc.arguments_json)},
            {"status", Value::string("completed")},
        }));
      }
      std::vector<Message> hist = meta.base_messages;
      Message amsg;
      amsg.role = "assistant";
      amsg.content = parsed.content;
      hist.push_back(std::move(amsg));
      store_response_history(rid, hist);

      return Value::object({
          {"id", Value::string(rid)},
          {"object", Value::string("response")},
          {"created_at", Value::integer(created)},
          {"status", Value::string("completed")},
          {"model", Value::string(model_out)},
          {"previous_response_id", meta.previous_response_id.empty() ? Value() : Value::string(meta.previous_response_id)},
          {"output", Value::array(std::move(out_items))},
          {"output_text", Value::string(parsed.content)},
          {"usage", Value::object({
              {"input_tokens", Value::integer(resp.usage.prompt_tokens)},
              {"output_tokens", Value::integer(resp.usage.completion_tokens)},
              {"total_tokens", Value::integer(static_cast<long long>(resp.usage.prompt_tokens) + resp.usage.completion_tokens)},
          })},
      }).dump(-1);
    }

    Value message_or_text;
    if (completions_style) {
      message_or_text = Value::string(resp.text);
    } else {
      json_mini::Object mobj;
      mobj.push_back({"role", Value::string("assistant")});
      mobj.push_back({"content", (!parsed.content.empty() || parsed.tool_calls.empty())
                                     ? Value::string(parsed.content)
                                     : Value()});
      if (!parsed.reasoning.empty()) {
        mobj.push_back({"reasoning_content", Value::string(parsed.reasoning)});
      }
      if (!parsed.tool_calls.empty()) {
        json_mini::Array tcs;
        for (const auto& tc : parsed.tool_calls) {
          tcs.push_back(Value::object({
              {"id", Value::string(tc.id)},
              {"type", Value::string("function")},
              {"function", Value::object({
                  {"name", Value::string(tc.name)},
                  {"arguments", Value::string(tc.arguments_json)},
              })},
          }));
        }
        mobj.push_back({"tool_calls", Value::array(std::move(tcs))});
        fr = "tool_calls";
      }
      message_or_text = Value::object(std::move(mobj));
    }
    Value choice = Value::object({
        {"index", Value::integer(0)},
        (completions_style ? std::pair<std::string, Value>{"text", message_or_text}
                           : std::pair<std::string, Value>{"message", message_or_text}),
        {"finish_reason", Value::string(fr)},
        {"logprobs", Value()},
    });
    Value out = Value::object({
        {"id", Value::string(completions_style ? "cmpl-" + hex_id(seq.fetch_add(1) + 1)
                                               : "chatcmpl-" + hex_id(seq.fetch_add(1) + 1))},
        {"object", Value::string(completions_style ? "text_completion" : "chat.completion")},
        {"created", Value::integer(created)},
        {"model", Value::string(model_out)},
        {"choices", Value::array({choice})},
        {"usage", Value::object({
            {"prompt_tokens", Value::integer(resp.usage.prompt_tokens)},
            {"completion_tokens", Value::integer(resp.usage.completion_tokens)},
            {"total_tokens", Value::integer(static_cast<long long>(resp.usage.prompt_tokens) +
                                            resp.usage.completion_tokens)},
        })},
    });
    return out.dump(-1);
  }

  // ---------------------------------------------------------------- 各路由

  HttpResponse route_openai_chat(const RouteCtx& ctx, const Value& body, GenerationRequest& gr) {
    std::string err;
    VisionAccum vacc;
    gr.messages = parse_openai_messages(body.find("messages") ? *body.find("messages") : Value(),
                                        &err, vision_enabled, &vacc);
    if (!err.empty()) return bad_request(err, gr.family, ctx.request_id);
    if (gr.messages.empty()) return bad_request("'messages' must not be empty", gr.family, ctx.request_id);

    if (const Value* n = body.find("n"); n && n->is_number() && n->as_integer() != 1)
      return bad_request("only n=1 is supported in v0", gr.family, ctx.request_id);
    gr.stream = body.find("stream") && body.find("stream")->as_bool();
    std::string serr;
    if (!apply_common_sampling(body, "stop", gr, &serr))
      return bad_request(serr, gr.family, ctx.request_id);

    const Value* mt = body.find("max_tokens");
    if (!mt) mt = body.find("max_completion_tokens");
    if (mt && mt->is_number()) {
      gr.sampling.max_tokens = uint32_t(mt->as_integer());
      if (gr.sampling.max_tokens == 0) return bad_request("'max_tokens' must be > 0", gr.family, ctx.request_id);
      if (cfg.max_max_tokens && gr.sampling.max_tokens > cfg.max_max_tokens)
        return bad_request("'max_tokens' exceeds " + std::to_string(cfg.max_max_tokens), gr.family, ctx.request_id);
    } else {
      gr.sampling.max_tokens = cfg.default_max_tokens;
    }

    ReqMeta meta;
    parse_thinking_control(body, &meta.parse_thinking, &meta.disable_thinking);
    const std::string tool_sys = detail::format_tools_instruction(body.find("tools"), body.find("tool_choice"));
    if (!tool_sys.empty()) {
      prepend_system_prompt(gr.messages, tool_sys);
      meta.parse_tools = true;
    }
    meta.vision_embeddings = std::move(vacc.embeddings);
    meta.vision_tokens = vacc.tokens;
    meta.vision_dim = vacc.dim;
    set_meta(gr.request_id, std::move(meta));
    return run_generation(ctx, gr);
  }

  HttpResponse route_openai_completions(const RouteCtx& ctx, const Value& body, GenerationRequest& gr) {
    const Value* p = body.find("prompt");
    if (p && p->is_string()) gr.raw_prompt = p->as_string();
    else if (p && p->is_array()) {
      for (const auto& x : p->as_array()) gr.raw_prompt += x.is_string() ? x.as_string() : std::string();
    } else return bad_request("'prompt' must be a string or an array of strings", gr.family, ctx.request_id);
    if (gr.raw_prompt.empty()) return bad_request("'prompt' must not be empty", gr.family, ctx.request_id);

    gr.stream = body.find("stream") && body.find("stream")->as_bool();
    std::string serr;
    if (!apply_common_sampling(body, "stop", gr, &serr))
      return bad_request(serr, gr.family, ctx.request_id);
    const Value* mt = body.find("max_tokens");
    if (mt && mt->is_number()) {
      gr.sampling.max_tokens = uint32_t(mt->as_integer());
      if (gr.sampling.max_tokens == 0) return bad_request("'max_tokens' must be > 0", gr.family, ctx.request_id);
      if (cfg.max_max_tokens && gr.sampling.max_tokens > cfg.max_max_tokens)
        return bad_request("'max_tokens' exceeds " + std::to_string(cfg.max_max_tokens), gr.family, ctx.request_id);
    } else {
      gr.sampling.max_tokens = cfg.default_max_tokens;
    }
    return run_generation(ctx, gr);
  }

  HttpResponse route_openai_responses(const RouteCtx& ctx, const Value& body, GenerationRequest& gr) {
    ReqMeta meta;
    VisionAccum vacc;
    meta.is_responses = true;
    meta.response_id = "resp-" + hex_id(seq.fetch_add(1) + 1);
    if (const Value* prev = body.find("previous_response_id"); prev && prev->is_string()) {
      meta.previous_response_id = prev->as_string();
      gr.messages = load_response_history(meta.previous_response_id);
    }
    if (const Value* instr = body.find("instructions"); instr && instr->is_string() && !instr->as_string().empty()) {
      prepend_system_prompt(gr.messages, instr->as_string());
    }

    const Value* input = body.find("input");
    if (input && input->is_string()) {
      Message u;
      u.role = "user";
      u.content = input->as_string();
      gr.messages.push_back(std::move(u));
    } else if (input && input->is_array()) {
      for (const auto& item : input->as_array()) {
        if (item.is_string()) {
          Message u;
          u.role = "user";
          u.content = item.as_string();
          gr.messages.push_back(std::move(u));
        } else if (item.is_object()) {
          const Value* type_v = item.find("type");
          const std::string t = (type_v && type_v->is_string()) ? type_v->as_string() : "";
          if (t == "function_call_output") {
            const Value* ov = item.find("output");
            std::string otext = ov ? (ov->is_string() ? ov->as_string() : ov->dump(-1)) : "";
            Message u;
            u.role = "user";
            u.content = "<tool_response>\n" + otext + "\n</tool_response>";
            gr.messages.push_back(std::move(u));
          } else if (t == "function_call") {
            const Value* nm = item.find("name");
            const Value* av = item.find("arguments");
            Value args_val = Value::object();
            if (av && av->is_object()) args_val = *av;
            else if (av && av->is_string()) {
              std::string aerr;
              Value p = Value::parse(av->as_string(), &aerr);
              if (aerr.empty()) args_val = std::move(p);
            }
            if (nm && nm->is_string()) {
              Message a;
              a.role = "assistant";
              a.content = "<tool_call>\n" + Value::object({{"name", *nm}, {"arguments", std::move(args_val)}}).dump(-1) + "\n</tool_call>";
              gr.messages.push_back(std::move(a));
            }
          } else {
            const Value* role_v = item.find("role");
            Message m;
            m.role = (role_v && role_v->is_string()) ? role_v->as_string() : "user";
            if (const Value* c = item.find("content")) {
              if (c->is_array()) {
                for (const auto& part : c->as_array()) {
                  if (part.is_string()) {
                    m.content += part.as_string();
                  } else if (part.is_object()) {
                    if (const Value* pt = part.find("type"); pt && pt->is_string()) {
                      const std::string& pts = pt->as_string();
                      if (pts == "text" || pts == "input_text" || pts == "output_text") {
                        if (const Value* tx = part.find("text"); tx && tx->is_string()) {
                          m.content += tx->as_string();
                        }
                      } else if (pts == "input_image" || pts == "image_url" || pts == "image") {
                        if (!m.content.empty() && m.content.back() != '\n') m.content.push_back('\n');
                        std::string ierr;
                        if (!format_image_part(part, vision_enabled, &m.content, &ierr, &vacc)) {
                          return bad_request(ierr, gr.family, ctx.request_id);
                        }
                      }
                    }
                  }
                }
              } else {
                m.content = content_to_text(*c);
              }
            }
            gr.messages.push_back(std::move(m));
          }
        }
      }
    } else {
      return bad_request("'input' must be a string or an array", gr.family, ctx.request_id);
    }
    if (gr.messages.empty()) return bad_request("'input' must not be empty", gr.family, ctx.request_id);

    gr.stream = body.find("stream") && body.find("stream")->as_bool();
    std::string serr;
    if (!apply_common_sampling(body, "stop", gr, &serr))
      return bad_request(serr, gr.family, ctx.request_id);

    const Value* mt = body.find("max_output_tokens");
    if (!mt) mt = body.find("max_tokens");
    if (mt && mt->is_number()) {
      gr.sampling.max_tokens = uint32_t(mt->as_integer());
      if (gr.sampling.max_tokens == 0) return bad_request("'max_output_tokens' must be > 0", gr.family, ctx.request_id);
      if (cfg.max_max_tokens && gr.sampling.max_tokens > cfg.max_max_tokens)
        return bad_request("'max_output_tokens' exceeds " + std::to_string(cfg.max_max_tokens), gr.family, ctx.request_id);
    } else {
      gr.sampling.max_tokens = cfg.default_max_tokens;
    }

    parse_thinking_control(body, &meta.parse_thinking, &meta.disable_thinking);
    const std::string tool_sys = detail::format_tools_instruction(body.find("tools"), body.find("tool_choice"));
    if (!tool_sys.empty()) {
      prepend_system_prompt(gr.messages, tool_sys);
      meta.parse_tools = true;
    }
    meta.base_messages = gr.messages;
    meta.vision_embeddings = std::move(vacc.embeddings);
    meta.vision_tokens = vacc.tokens;
    meta.vision_dim = vacc.dim;
    set_meta(gr.request_id, std::move(meta));
    return run_generation(ctx, gr);
  }

  HttpResponse route_anthropic_messages(const RouteCtx& ctx, const Value& body, GenerationRequest& gr) {
    std::string err;
    VisionAccum vacc;
    gr.messages = parse_anthropic_messages(body.find("messages") ? *body.find("messages") : Value(),
                                           &err, vision_enabled, &vacc);
    if (!err.empty()) return bad_request(err, gr.family, ctx.request_id);
    if (gr.messages.empty()) return bad_request("'messages' must not be empty", gr.family, ctx.request_id);

    // 顶层 system
    if (const Value* sys = body.find("system"); sys && !sys->is_null()) {
      std::string system_text;
      if (sys->is_string()) system_text = sys->as_string();
      else if (sys->is_array()) {
        for (const auto& b : sys->as_array()) {
          if (b.is_string()) system_text += b.as_string();
          else if (b.is_object()) {
            if (const Value* t = b.find("text"); t && t->is_string()) system_text += t->as_string();
          }
        }
      }
      gr.messages = normalize_anthropic_system(system_text, gr.messages);
    }

    const Value* mt = body.find("max_tokens");
    if (!mt || !mt->is_number()) return bad_request("'max_tokens' is required", gr.family, ctx.request_id);
    gr.sampling.max_tokens = uint32_t(mt->as_integer());
    if (gr.sampling.max_tokens == 0) return bad_request("'max_tokens' must be > 0", gr.family, ctx.request_id);
    if (cfg.max_max_tokens && gr.sampling.max_tokens > cfg.max_max_tokens)
      return bad_request("'max_tokens' exceeds " + std::to_string(cfg.max_max_tokens), gr.family, ctx.request_id);

    gr.stream = body.find("stream") && body.find("stream")->as_bool();
    std::string serr;
    if (!apply_common_sampling(body, "stop_sequences", gr, &serr))
      return bad_request(serr, gr.family, ctx.request_id);

    ReqMeta meta;
    parse_thinking_control(body, &meta.parse_thinking, &meta.disable_thinking);
    const std::string tool_sys = detail::format_tools_instruction(body.find("tools"), body.find("tool_choice"));
    if (!tool_sys.empty()) {
      prepend_system_prompt(gr.messages, tool_sys);
      meta.parse_tools = true;
    }
    meta.vision_embeddings = std::move(vacc.embeddings);
    meta.vision_tokens = vacc.tokens;
    meta.vision_dim = vacc.dim;
    set_meta(gr.request_id, std::move(meta));
    return run_generation(ctx, gr);
  }

  HttpResponse route_count_tokens(const RouteCtx& ctx, const Value& body, GenerationRequest& gr) {
    if (!tok) return bad_request("server tokenizer not set", gr.family, ctx.request_id);
    std::string err;
    gr.messages = parse_anthropic_messages(body.find("messages") ? *body.find("messages") : Value(),
                                           &err, vision_enabled);
    if (!err.empty()) return bad_request(err, gr.family, ctx.request_id);
    if (gr.messages.empty()) return bad_request("'messages' must not be empty", gr.family, ctx.request_id);
    if (const Value* sys = body.find("system"); sys && !sys->is_null()) {
      std::string system_text;
      if (sys->is_string()) system_text = sys->as_string();
      else if (sys->is_array()) {
        for (const auto& b : sys->as_array()) {
          if (b.is_string()) system_text += b.as_string();
          else if (b.is_object()) {
            if (const Value* t = b.find("text"); t && t->is_string()) system_text += t->as_string();
          }
        }
      }
      gr.messages = normalize_anthropic_system(system_text, gr.messages);
    }
    const std::string prompt_text = tok->apply_chat_template(gr.messages, /*add_generation_prompt=*/true);
    bool add_bos = false;
    if (const auto* bpe = dynamic_cast<const BpeTokenizer*>(tok.get())) add_bos = bpe->add_bos_default();
    const std::uint32_t n = uint32_t(tok->encode(prompt_text, add_bos, true).size());
    ++requests;
    return HttpResponse{200, "application/json",
                        Value::object({{"input_tokens", Value::integer(n)}}).dump(-1), false, {}};
  }

  // ---------------------------------------------------------------- 连接处理

  void handle_conn(int fd) {
    HttpRequest req;
    // 读请求头
    std::string buf;
    char stack[8192];
    bool head_done = false;
    while (!head_done) {
      ssize_t k = ::recv(fd, stack, sizeof(stack), 0);
      if (k <= 0) break;
      buf.append(stack, static_cast<std::size_t>(k));
      const std::size_t pos = buf.find("\r\n\r\n");
      if (pos != std::string::npos) {
        head_done = true;
        // 头部分隔符之后可能已带 body 开头
        const std::string head = buf.substr(0, pos);
        req.body = buf.substr(pos + 4);
        parse_head(head, &req);
        // 100-continue：必须在读 body 之前回应，否则 curl 会等死锁
        if (const std::string* expect = req.headers.get("expect");
            expect && lower(*expect) == "100-continue") {
          send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 19);
        }
        // 读 body
        const std::string* cl = req.headers.get("content-length");
        std::size_t need = cl ? std::strtoul(cl->c_str(), nullptr, 10) : 0;
        const bool chunked = lower(req.headers.get_or("transfer-encoding", "")).find("chunked") != std::string::npos;
        if (req.body.size() > cfg.max_body_bytes) {
          respond_error(fd, 413, "request body too large", family_of(req.target));
          ::close(fd);
          return;
        }
        while (req.body.size() < need) {
          k = ::recv(fd, stack, sizeof(stack), 0);
          if (k <= 0) break;
          req.body.append(stack, static_cast<std::size_t>(k));
          if (req.body.size() > cfg.max_body_bytes) break;
        }
        (void)chunked;  // curl -d 走 content-length；chunked 上传 v0 按已收处理
        req.ok = true;
        break;
      }
    }
    if (!req.ok && req.method.empty()) {
      ::close(fd);
      return;
    }

    const std::string rid = "req-" + hex_id(seq.fetch_add(1) + 1);
    RouteCtx rctx{this, req, rid};
    HttpResponse resp;
    try {
      resp = route(rctx);
    } catch (const Error& e) {
      resp = fail(map_error(e, family_of(req.target), rid));
    }

    // 写响应
    std::ostringstream head;
    const char* status_text =
        resp.status == 200 ? "OK" : resp.status == 204 ? "No Content" :
        resp.status == 400 ? "Bad Request" :
        resp.status == 401 ? "Unauthorized" : resp.status == 404 ? "Not Found" :
        resp.status == 413 ? "Payload Too Large" : resp.status == 429 ? "Too Many Requests" :
        resp.status == 503 ? "Service Unavailable" : "Internal Server Error";
    head << "HTTP/1.1 " << resp.status << " " << status_text << "\r\n"
         << "Content-Type: " << resp.content_type << "\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Access-Control-Allow-Headers: *\r\n"
         << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    if (resp.sse) {
      head << "Cache-Control: no-cache\r\n"
           << "Connection: close\r\n\r\n";
    } else {
      head << "Content-Length: " << resp.body.size() << "\r\n"
           << "Connection: close\r\n\r\n";
    }
    const std::string head_str = head.str();
    if (!send_all(fd, head_str.data(), head_str.size())) {
      ::close(fd);
      return;
    }
    if (resp.sse && resp.stream_fn) {
      SseWriterImpl writer(fd);
      resp.stream_fn(&writer);
    } else {
      send_all(fd, resp.body.data(), resp.body.size());
    }
    ::close(fd);
  }

  void respond_error(int fd, int status, const std::string& msg, ApiFamily family) {
    Value body;
    if (family == ApiFamily::Anthropic) {
      body = Value::object({
          {"type", Value::string("error")},
          {"error", Value::object({
              {"type", Value::string("invalid_request_error")},
              {"message", Value::string(msg)},
          })},
      });
    } else {
      body = Value::object({
          {"error", Value::object({
              {"message", Value::string(msg)},
              {"type", Value::string("invalid_request_error")},
              {"code", Value()},
              {"param", Value()},
          })},
      });
    }
    std::ostringstream head;
    head << "HTTP/1.1 " << status << " " << (status == 413 ? "Payload Too Large" : "Bad Request") << "\r\n"
         << "Content-Type: application/json\r\n"
         << "Content-Length: " << body.dump(-1).size() << "\r\n"
         << "Connection: close\r\n\r\n";
    const std::string h = head.str();
    const std::string b = body.dump(-1);
    send_all(fd, h.data(), h.size());
    send_all(fd, b.data(), b.size());
  }

  static void parse_head(const std::string& head, HttpRequest* req) {
    std::istringstream ss(head);
    std::string line;
    if (!std::getline(ss, line)) return;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
      std::istringstream rl(line);
      std::string url;
      rl >> req->method >> url;
      const std::size_t q = url.find('?');
      if (q != std::string::npos) {
        req->target = url.substr(0, q);
        req->query = url.substr(q + 1);
      } else {
        req->target = url;
      }
    }
    while (std::getline(ss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      const std::size_t c = line.find(':');
      if (c == std::string::npos) continue;
      std::string k = lower(line.substr(0, c));
      std::string v = line.substr(c + 1);
      std::size_t a = v.find_first_not_of(" \t");
      v = a == std::string::npos ? std::string() : v.substr(a);
      req->headers.items.emplace_back(k, v);
    }
  }
};

// ---------------------------------------------------------------- HttpServer 公共 API

HttpServer::HttpServer() : impl_(std::make_shared<Impl>()) {}
HttpServer::~HttpServer() = default;
HttpServer::HttpServer(HttpServer&&) noexcept = default;
HttpServer& HttpServer::operator=(HttpServer&&) noexcept = default;

std::unique_ptr<HttpServer> HttpServer::create(const ServerConfig& cfg, ModelRegistry& models) {
  auto s = std::unique_ptr<HttpServer>(new HttpServer());
  s->impl_->cfg = cfg;
  s->impl_->models = &models;
  std::weak_ptr<HttpServer::Impl> weak = s->impl_;
  s->impl_->hook = [weak](const GenerationRequest& req, SseWriter* w, GenerationResponse& resp) {
    auto impl = weak.lock();
    if (!impl) throw Error(Error::Code::Internal, "server gone");
    impl->default_generate(req, w, resp);
  };
  std::signal(SIGPIPE, SIG_IGN);
  return s;
}

void HttpServer::set_generate_hook(GenerateFn hook) { impl_->hook = std::move(hook); }

void HttpServer::set_tokenizer(std::shared_ptr<const Tokenizer> tok) { impl_->tok = std::move(tok); }
std::shared_ptr<const Tokenizer> HttpServer::tokenizer() const { return impl_->tok; }

void HttpServer::set_sse_heartbeat_interval_seconds(int seconds) {
  impl_->sse_heartbeat_interval_seconds = seconds;
}
int HttpServer::sse_heartbeat_interval_seconds() const { return impl_->sse_heartbeat_interval_seconds; }

void HttpServer::set_vision_enabled(bool enabled) { impl_->vision_enabled = enabled; }
bool HttpServer::vision_enabled() const { return impl_->vision_enabled; }
void HttpServer::set_vision_model_path(std::string path) {
  impl_->vision_model_path = std::move(path);
}

void HttpServer::start(bool block) {
  Impl& im = *impl_;
  if (im.running.exchange(true)) return;
  im.listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (im.listen_fd < 0) throw Error(Error::Code::Device, "socket() failed");
  int one = 1;
  ::setsockopt(im.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(im.cfg.port);
  ::inet_pton(AF_INET, im.cfg.bind_address.c_str(), &addr.sin_addr);
  if (::bind(im.listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(im.listen_fd);
    im.listen_fd = -1;
    throw Error(Error::Code::Device, "bind() failed", im.cfg.bind_address + ":" + std::to_string(im.cfg.port));
  }
  if (::listen(im.listen_fd, 64) < 0) {
    ::close(im.listen_fd);
    im.listen_fd = -1;
    throw Error(Error::Code::Device, "listen() failed");
  }
  // 实际端口（cfg.port==0 时）
  sockaddr_in bound{};
  socklen_t bl = sizeof(bound);
  if (::getsockname(im.listen_fd, reinterpret_cast<sockaddr*>(&bound), &bl) == 0) {
    im.port = ntohs(bound.sin_port);
  } else {
    im.port = im.cfg.port;
  }

  im.accept_thread = std::thread([this] {
    Impl& im2 = *impl_;
    while (im2.running.load()) {
      const int fd = ::accept(im2.listen_fd, nullptr, nullptr);
      if (fd < 0) {
        if (im2.running.load() && errno == EINTR) continue;
        break;
      }
      struct timeval tv{kConnTimeout.count(), 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      std::lock_guard<std::mutex> lk(im2.conns_mu);
      im2.conns.emplace_back([this, fd] {
        Impl& im3 = *impl_;
        try {
          im3.handle_conn(fd);
        } catch (...) {
          ::close(fd);
        }
        // 线程句柄的回收由 stop() 的 join_conns() 统一做
      });
    }
  });

  // 周期性状态日志（默认每 5 秒输出一次；PT10_STATS_INTERVAL_S=0 可关闭）
  const int stats_interval_s = []() {
    const char* e = std::getenv("PT10_STATS_INTERVAL_S");
    if (!e || !*e) return 5;
    const int v = std::atoi(e);
    return v < 0 ? 0 : v;
  }();
  if (stats_interval_s > 0) {
    im.stats_thread = std::thread([this, stats_interval_s] {
      Impl& im2 = *impl_;
      auto& ts = pt10::telemetry::runtime_stats();
      std::uint64_t last_prefill_tok = ts.prefill_tokens_total.load(std::memory_order_relaxed);
      std::uint64_t last_decode_tok = ts.decode_tokens_total.load(std::memory_order_relaxed);
      auto last_t = std::chrono::steady_clock::now();
      while (im2.running.load()) {
        std::unique_lock<std::mutex> lk(im2.stats_mu);
        im2.stats_cv.wait_for(lk, std::chrono::seconds(stats_interval_s),
                              [&] { return !im2.running.load(); });
        if (!im2.running.load()) break;
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::max(
            std::chrono::duration<double>(now - last_t).count(), 1.0e-6);
        last_t = now;

        const std::uint64_t cur_pf = ts.prefill_tokens_total.load(std::memory_order_relaxed);
        const std::uint64_t cur_dc = ts.decode_tokens_total.load(std::memory_order_relaxed);
        const double pf_tps = static_cast<double>(cur_pf - last_prefill_tok) / dt;
        const double dc_tps = static_cast<double>(cur_dc - last_decode_tok) / dt;
        last_prefill_tok = cur_pf;
        last_decode_tok = cur_dc;

        const std::uint64_t ap = ts.active_prefill.load(std::memory_order_relaxed);
        const std::uint64_t ad = ts.active_decode.load(std::memory_order_relaxed);
        const std::uint64_t am = ts.active_mtp.load(std::memory_order_relaxed);
        const std::uint64_t aq = ts.queue_depth.load(std::memory_order_relaxed);
        const std::uint64_t p_tot = ts.prompt_tokens_total.load(std::memory_order_relaxed);
        const std::uint64_t p_hit = ts.prefix_hit_tokens_total.load(std::memory_order_relaxed);
        const std::uint64_t pf_lk = ts.prefix_lookups.load(std::memory_order_relaxed);
        const std::uint64_t pf_ht = ts.prefix_hits.load(std::memory_order_relaxed);
        const std::uint64_t m_rnd = ts.mtp_rounds.load(std::memory_order_relaxed);
        const std::uint64_t m_drf = ts.mtp_drafted.load(std::memory_order_relaxed);
        const std::uint64_t m_acc = ts.mtp_accepted.load(std::memory_order_relaxed);

        const double hit_pct = p_tot > 0 ? (100.0 * static_cast<double>(p_hit) / static_cast<double>(p_tot)) : 0.0;
        const double acc_pct = m_drf > 0 ? (100.0 * static_cast<double>(m_acc) / static_cast<double>(m_drf)) : 0.0;
        const double tok_step = m_rnd > 0 ? (static_cast<double>(m_rnd + m_acc) / static_cast<double>(m_rnd)) : 0.0;

        std::fprintf(stderr,
                     "[stats] req=%llu active(p=%llu d=%llu mtp=%llu q=%llu) | "
                     "prefill=%.1f tok/s | decode=%.1f tok/s | "
                     "pfx_hit=%.1f%% (%llu/%llu tok, %llu/%llu req) | "
                     "draft_acc=%.1f%% (%llu/%llu, %.2f tok/step) | "
                     "err=%llu cancel=%llu\n",
                     (unsigned long long)im2.requests.load(std::memory_order_relaxed),
                     (unsigned long long)ap, (unsigned long long)ad,
                     (unsigned long long)am, (unsigned long long)aq,
                     pf_tps, dc_tps, hit_pct,
                     (unsigned long long)p_hit, (unsigned long long)p_tot,
                     (unsigned long long)pf_ht, (unsigned long long)pf_lk,
                     acc_pct, (unsigned long long)m_acc, (unsigned long long)m_drf, tok_step,
                     (unsigned long long)im2.errors.load(std::memory_order_relaxed),
                     (unsigned long long)im2.cancelled.load(std::memory_order_relaxed));
        std::fflush(stderr);
      }
    });
  }

  if (block) {
    // 阻塞模式：由 accept 线程持续服务，直到进程被终止或 stop() 被其它线程调用。
    if (im.accept_thread.joinable()) im.accept_thread.join();
  }
}

void HttpServer::stop() {
  Impl& im = *impl_;
  if (!im.running.exchange(false)) return;
  im.stats_cv.notify_all();
  if (im.stats_thread.joinable()) im.stats_thread.join();
  if (im.listen_fd >= 0) {
    ::shutdown(im.listen_fd, SHUT_RDWR);
    ::close(im.listen_fd);
    im.listen_fd = -1;
  }
  if (im.accept_thread.joinable()) im.accept_thread.join();
  im.join_conns();
}

std::uint16_t HttpServer::bound_port() const { return impl_->port; }

HttpServer::Stats HttpServer::stats() const {
  Stats s;
  s.requests = impl_->requests.load();
  s.sse_streams = impl_->sse_streams.load();
  s.errors = impl_->errors.load();
  s.cancelled = impl_->cancelled.load();
  return s;
}

}  // namespace pt10::api