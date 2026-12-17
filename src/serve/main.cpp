// SPDX-License-Identifier: Apache-2.0
// pt10-serve：v0 CLI 只接 MockEngine（--mock-model）；--gguf 提供真实分词器
//（引擎本体仍是 mock，真实引擎接入留给 T-8）。
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
               "pt10-serve [options]\n"
               "  --mock-model            用 MockEngine 起服务（v0 唯一引擎）\n"
               "  --mock-pieces A,B,C     MockEngine 输出片段（逗号分隔）\n"
               "  --model-id NAME         注册名（默认 mock-model）\n"
               "  --gguf PATH             真实分词器来源（GGUF 单文件；需要 pt10_gguf）\n"
               "  --bind ADDR             默认 127.0.0.1\n"
               "  --port N                默认 8080；0 = 随机\n"
               "  --api-key K             可重复；空 = 不校验\n"
               "  --max-concurrency N     默认 1\n"
               "  --default-max-tokens N  默认 1024\n"
               "  --no-anthropic-version  不强制 anthropic-version 头\n"
               "  --delay-us N            MockEngine 每 token 延迟（微秒）\n");
}

}  // namespace

int main(int argc, char** argv) {
  pt10::api::ServerConfig cfg;
  std::string model_id = "mock-model";
  std::string gguf_path;
  std::vector<std::string> pieces;
  int delay_us = 0;
  int max_concurrency = 1;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--mock-model") { /* v0 只有 mock：标志位仅表明意图 */ }
    else if (a == "--mock-pieces") {
      const std::string v = next("--mock-pieces");
      std::size_t start = 0;
      while (start <= v.size()) {
        const std::size_t c = v.find(',', start);
        pieces.push_back(v.substr(start, c == std::string::npos ? std::string::npos : c - start));
        if (c == std::string::npos) break;
        start = c + 1;
      }
    } else if (a == "--model-id") model_id = next("--model-id");
    else if (a == "--gguf") gguf_path = next("--gguf");
    else if (a == "--bind") cfg.bind_address = next("--bind");
    else if (a == "--port") cfg.port = uint16_t(std::strtoul(next("--port").c_str(), nullptr, 10));
    else if (a == "--api-key") cfg.api_keys.push_back(next("--api-key"));
    else if (a == "--max-concurrency") max_concurrency = std::atoi(next("--max-concurrency").c_str());
    else if (a == "--default-max-tokens") cfg.default_max_tokens = uint32_t(std::strtoul(next("--default-max-tokens").c_str(), nullptr, 10));
    else if (a == "--no-anthropic-version") cfg.require_anthropic_version = false;
    else if (a == "--delay-us") delay_us = std::atoi(next("--delay-us").c_str());
    else if (a == "--help" || a == "-h") { usage(); return 0; }
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  pt10::MockEngineConfig mec;
  mec.pieces = pieces.empty() ? mec.pieces : pieces;
  mec.delay_us_per_token = delay_us;
  mec.model = model_id;
  mec.max_concurrency = std::max(1, max_concurrency);

  pt10::api::ModelRegistry registry;
  registry.add(model_id, pt10::MockEngine::create(mec));

  auto server = pt10::api::HttpServer::create(cfg, registry);

#ifdef PT10_HAS_GGUF
  if (!gguf_path.empty()) {
    auto file = pt10::GgufFile::open(gguf_path);
    // from_gguf 只读 vocab 并复制进 BpeTokenizer，GgufFile 生命周期到此为止。
    std::shared_ptr<pt10::Tokenizer> shared_tok(pt10::Tokenizer::from_gguf(*file).release());
    server->set_tokenizer(shared_tok);
    std::fprintf(stderr, "tokenizer loaded from %s (vocab %zu)\n", gguf_path.c_str(),
                 shared_tok->vocab_size());
  }
#else
  if (!gguf_path.empty()) {
    std::fprintf(stderr, "warning: --gguf ignored (built without pt10_gguf)\n");
  }
#endif

  std::fprintf(stderr, "pt10-serve listening on %s:%u (model '%s', %zu api key(s))\n",
               cfg.bind_address.c_str(), cfg.port, model_id.c_str(), cfg.api_keys.size());
  server->start(/*block=*/true);
  server->stop();
  return 0;
}