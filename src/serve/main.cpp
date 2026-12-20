// SPDX-License-Identifier: Apache-2.0
// aerinfer-serve：OpenAI / Anthropic 兼容 HTTP/SSE 推理服务 CLI。
//   --mock-model           MockEngine（降级/回归路径；无 --gguf 时的默认）。
//   --gguf PATH            真实分词器与模型来源：单个 .gguf 或 bundle（.gguf-bundle
//                          manifest / 目录，取 primary/text 分片）。
//                          不给 --mock-model 时启动真实 Engine（pt10_engine 的
//                          Engine::create；前向默认 GPU，可用 PT10_ENGINE_BACKEND=cpu 回退）。
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "pt10/api.hpp"
#include "server/http_server.hpp"
#include "server/mock_engine.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#ifdef PT10_HAS_GGUF
#include "pt10/gguf.hpp"
#endif

namespace {

void usage() {
  std::fprintf(stderr,
               "aerinfer-serve [options]\n"
               "  --mock-model            用 MockEngine 起服务（降级/回归；无 --gguf 时默认）\n"
               "  --mock-pieces A,B,C     MockEngine 输出片段（逗号分隔）\n"
               "  --model-id NAME         注册名（默认 mock-model；真实引擎默认 aerinfer）\n"
               "  --gguf PATH             真实模型/分词器来源：.gguf 文件或 bundle（manifest/目录）。\n"
               "                          不给 --mock-model 时启动真实 Engine（pt10_engine）；\n"
               "                          给了 --mock-model 时只换分词器\n"
               "  --bind ADDR             默认 127.0.0.1\n"
               "  --port N                默认 8080；0 = 随机\n"
               "  --api-key K             可重复；空 = 不校验\n"
               "  --max-concurrency N     默认 1\n"
               "  --default-max-tokens N  默认 1024\n"
               "  --no-anthropic-version  不强制 anthropic-version 头\n"
               "  --delay-us N            MockEngine 每 token 延迟（微秒）\n"
               "  --topology SPEC         真实 Engine 多 rank TP 拓扑：tp2 / tp4（空=单卡；\n"
               "                          pp!=1 不支持；仅真实 bundle + GPU 前向；\n"
               "                          需在 CUDA 初始化前调用，子进程 CUDA_VISIBLE_DEVICES 范围内映射）\n"
               "常用环境变量（完整列表见 docs/OPTIMIZATION.md）：\n"
               "  PT10_ENGINE_BACKEND=auto|gpu|cpu   前向后端选择（默认 auto）\n"
               "  PT10_PREFILL_CUBLAS=fp16           FP16 Tensor Core Prefill/MoE GEMM\n"
               "  PT10_CONTINUOUS_BATCH=1            多请求连续批处理 + 分块 Prefill\n"
               "  PT10_PAGED_KV=1 PT10_PREFIX_CACHE=1 Paged KV 显存池与前缀缓存\n"
               "  PT10_GPU_TP_MTP=1 PT10_GPU_TP_GRAPH=1 MTP 投机解码与 CUDA Graph\n");
}

// 无 --gguf 时给 MockEngine 用的最小分词器：每个字节一个 token，ChatML 风格模板。
// 只服务于 --mock-model 自测/联调；真实模型走 --gguf（GGUF metadata 里的 BPE 与模板）。
class ByteTokenizer final : public pt10::Tokenizer {
 public:
  std::vector<int> encode(std::string_view text, bool add_bos, bool parse_special) const override {
    (void)parse_special;
    std::vector<int> ids;
    if (add_bos) ids.push_back(0);
    ids.reserve(ids.size() + text.size());
    for (const char c : text) ids.push_back(static_cast<unsigned char>(c));
    return ids;
  }
  std::string decode(const std::vector<int>& tokens, bool keep_special) const override {
    (void)keep_special;
    std::string out;
    out.reserve(tokens.size());
    for (const int t : tokens)
      if (t >= 0 && t < 256) out += static_cast<char>(t);
    return out;
  }
  std::string decode_incremental(const std::vector<int>& new_tokens,
                                 std::vector<int>* carry) const override {
    std::string bytes;
    if (carry) {
      for (const int b : *carry) bytes += static_cast<char>(b);
      carry->clear();
    }
    for (const int t : new_tokens)
      if (t >= 0 && t < 256) bytes += static_cast<char>(t);
    // 保留末尾不完整 UTF-8 序列（最多 3 字节）。
    std::size_t cut = bytes.size();
    for (std::size_t back = 1; back <= 3 && back <= bytes.size(); ++back) {
      const unsigned char c = static_cast<unsigned char>(bytes[bytes.size() - back]);
      if ((c & 0xC0) == 0x80) continue;  // continuation，继续往前找
      std::size_t need = 1;
      if ((c & 0xE0) == 0xC0) need = 2;
      else if ((c & 0xF0) == 0xE0) need = 3;
      else if ((c & 0xF8) == 0xF0) need = 4;
      if (need > back) cut = bytes.size() - back;
      break;
    }
    if (carry && cut < bytes.size()) {
      for (std::size_t k = cut; k < bytes.size(); ++k)
        carry->push_back(static_cast<unsigned char>(bytes[k]));
    }
    return bytes.substr(0, cut);
  }
  std::string apply_chat_template(const std::vector<pt10::Message>& messages,
                                  bool add_generation_prompt) const override {
    std::string out;
    for (const auto& m : messages) {
      out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) out += "<|im_start|>assistant\n";
    return out;
  }
  std::int32_t bos_token() const noexcept override { return -1; }
  std::int32_t eos_token() const noexcept override { return -1; }
  std::vector<std::int32_t> eos_tokens() const override { return {}; }
  std::size_t vocab_size() const override { return 256; }
  bool supports(std::string_view feature) const override {
    return feature == "chat_template" || feature == "byte_fallback" || feature == "byte_level";
  }
  Status status() const override {
    Status st;
    st.tokenizer_type = "mock-byte";
    st.vocab_size = 256;
    st.byte_fallback = true;
    st.chat_template_present = true;
    return st;
  }
};

bool ends_with(const std::string& s, const char* suffix) {
  const std::size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

#ifdef PT10_HAS_GGUF
// --gguf 指向单个 .gguf 时直接用它；指向 bundle（.gguf-bundle manifest 或含分片的目录）时
// 取 bundle 的 primary 分片（text GGUF）做分词器来源——GgufBundle::open 三种形态都接受。
std::string resolve_tokenizer_gguf(const std::string& path) {
  std::error_code ec;
  if (ends_with(path, ".gguf") && !std::filesystem::is_directory(path, ec)) return path;
  pt10::GgufBundle bundle = pt10::GgufBundle::open(path);
  return bundle.primary().path();
}
#endif

}  // namespace

int main(int argc, char** argv) {
  pt10::api::ServerConfig cfg;
  std::string model_id_flag;
  std::string gguf_path;
  std::vector<std::string> pieces;
  int delay_us = 0;
  int max_concurrency = 1;
  bool mock_flag = false;
  std::string topology_spec;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--mock-model") mock_flag = true;
    else if (a == "--mock-pieces") {
      const std::string v = next("--mock-pieces");
      std::size_t start = 0;
      while (start <= v.size()) {
        const std::size_t c = v.find(',', start);
        pieces.push_back(v.substr(start, c == std::string::npos ? std::string::npos : c - start));
        if (c == std::string::npos) break;
        start = c + 1;
      }
    } else if (a == "--model-id") model_id_flag = next("--model-id");
    else if (a == "--gguf") gguf_path = next("--gguf");
    else if (a == "--bind") cfg.bind_address = next("--bind");
    else if (a == "--port") cfg.port = uint16_t(std::strtoul(next("--port").c_str(), nullptr, 10));
    else if (a == "--api-key") cfg.api_keys.push_back(next("--api-key"));
    else if (a == "--max-concurrency") max_concurrency = std::atoi(next("--max-concurrency").c_str());
    else if (a == "--default-max-tokens") cfg.default_max_tokens = uint32_t(std::strtoul(next("--default-max-tokens").c_str(), nullptr, 10));
    else if (a == "--no-anthropic-version") cfg.require_anthropic_version = false;
    else if (a == "--delay-us") delay_us = std::atoi(next("--delay-us").c_str());
    else if (a == "--topology") topology_spec = next("--topology");
    else if (a == "--help" || a == "-h") { usage(); return 0; }
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  // --gguf 且未 --mock-model => 真实 Engine；否则 MockEngine（--gguf 只换分词器）。
  const bool real_mode = !gguf_path.empty() && !mock_flag;
  if (!topology_spec.empty() && !real_mode) {
    std::fprintf(stderr,
                 "error: --topology requires real engine (--gguf <bundle> without --mock-model)\n");
    return 2;
  }
  const std::string model_id =
      !model_id_flag.empty() ? model_id_flag : (real_mode ? "aerinfer" : "mock-model");

  // 分词器：容器在 registry 之前构造、晚于 Engine 销毁（Engine 只借它的指针/引用外部持有）。
  std::shared_ptr<pt10::Tokenizer> tokenizer;
  bool tok_set = false;
#ifdef PT10_HAS_GGUF
  if (!gguf_path.empty()) {
    // GgufFile::open 按值返回 GgufFile（include/pt10/gguf.hpp:55），不是指针；
    // from_gguf 取 const GgufFile&，只读 vocab 并复制进 BpeTokenizer，GgufFile 生命周期到此为止。
    const std::string tokenizer_file = resolve_tokenizer_gguf(gguf_path);
    auto file = pt10::GgufFile::open(tokenizer_file);
    tokenizer.reset(pt10::Tokenizer::from_gguf(file).release());
    std::fprintf(stderr, "tokenizer loaded from %s (vocab %zu)\n", tokenizer_file.c_str(),
                 tokenizer->vocab_size());
    tok_set = true;
  }
#else
  if (!gguf_path.empty()) {
    std::fprintf(stderr, "warning: --gguf ignored (built without pt10_gguf)\n");
  }
#endif
  if (!tok_set) {
    tokenizer = std::make_shared<ByteTokenizer>();
    std::fprintf(stderr, "tokenizer: built-in byte tokenizer (only with --mock-model)\n");
  }

  pt10::api::ModelRegistry registry;
  bool real_engine = false;
#ifdef PT10_HAS_ENGINE
  if (real_mode) {
    if (!tok_set) {
      std::fprintf(stderr, "error: --gguf real engine requires a real tokenizer (needs pt10_gguf)\n");
      return 2;
    }
    pt10::EngineConfig ecfg;
    ecfg.model_path = gguf_path;
    ecfg.max_concurrency = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(max_concurrency));
    pt10::TopologyHandle th;
    th.spec = topology_spec;
    std::unique_ptr<pt10::Engine> eng;
    try {
      eng = pt10::Engine::create(ecfg, th, *tokenizer);
    } catch (const pt10::Error& e) {
      std::fprintf(stderr, "error: Engine::create failed: %s\n", e.what());
      return 2;
    }
    const pt10::Engine::Info info = eng->info();
    std::fprintf(stderr,
                 "engine: real bundle %s (kind=%d, vocab=%u, context=%u, topology=%s, devices=%zu, "
                 "model=%s)\n",
                 gguf_path.c_str(), static_cast<int>(info.kind), info.vocab, info.context,
                 info.topology.c_str(), info.devices.size(), info.model.c_str());
    registry.add(model_id, std::move(eng));
    real_engine = true;
  }
#else
  if (real_mode) {
    std::fprintf(stderr,
                 "error: --gguf without --mock-model requires pt10_engine (not built); "
                 "pass --mock-model for the mock engine path\n");
    return 2;
  }
#endif
  if (!real_engine) {
    pt10::MockEngineConfig mec;
    mec.pieces = pieces.empty() ? mec.pieces : pieces;
    mec.delay_us_per_token = delay_us;
    mec.model = model_id;
    mec.max_concurrency = std::max(1, max_concurrency);
    registry.add(model_id, pt10::MockEngine::create(mec));
  }

  auto server = pt10::api::HttpServer::create(cfg, registry);
  server->set_tokenizer(tokenizer);

  std::fprintf(stderr,
               "aerinfer-serve listening on %s:%u (model '%s', %s%s%s, %zu api key(s))\n",
               cfg.bind_address.c_str(), cfg.port, model_id.c_str(),
               real_engine ? "real-engine" : "mock-engine",
               (real_engine && !topology_spec.empty()) ? ", topology=" : "",
               (real_engine && !topology_spec.empty()) ? topology_spec.c_str() : "",
               cfg.api_keys.size());
  server->start(/*block=*/true);
  server->stop();
  return 0;
}
