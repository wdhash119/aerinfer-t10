// SPDX-License-Identifier: Apache-2.0
// aerinfer-serve：OpenAI / Anthropic 兼容 HTTP/SSE 推理服务 CLI。
//   --mock-model           MockEngine（降级/回归路径；无 --gguf 时的默认）。
//   --gguf PATH            真实分词器与模型来源：单个 .gguf 或 bundle（.gguf-bundle
//                          manifest / 目录，取 primary/text 分片）。
//                          不给 --mock-model 时启动真实 Engine（pt10_engine 的
//                          Engine::create；前向默认 GPU，可用 --backend cpu 或 PT10_ENGINE_BACKEND=cpu 回退）。
#include <algorithm>
#include <cctype>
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
#ifdef PT10_HAS_ENGINE
#include "model/vision_encoder.hpp"
#include "model/vision_inject.hpp"
#endif

namespace {

void set_env_kv(const char* key, const std::string& val) {
  ::setenv(key, val.c_str(), 1);
}

std::string lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

void usage() {
  std::fprintf(stderr,
               "aerinfer-serve [options]\n"
               "服务与模型:\n"
               "  --mock-model              用 MockEngine 起服务（降级/回归；无 --gguf 时默认）\n"
               "  --mock-pieces A,B,C       MockEngine 输出片段（逗号分隔）\n"
               "  --model-id NAME           注册名（默认 mock-model；真实引擎默认 aerinfer）\n"
               "  --gguf PATH               真实模型/分词器来源：.gguf 文件或 bundle（manifest/目录）\n"
               "  --bind ADDR               监听地址，默认 127.0.0.1\n"
               "  --port N                  监听端口，默认 8080；0 = 随机\n"
               "  --api-key K               鉴权 Key（可重复；空 = 不校验）\n"
               "  --max-concurrency N       最大并发请求数，默认 1\n"
               "  --default-max-tokens N    默认 max_tokens，默认 1024\n"
               "  --no-anthropic-version    不强制 anthropic-version 请求头\n"
               "  --delay-us N              MockEngine 每 token 延迟（微秒）\n"
               "  --topology SPEC           多 rank TP 拓扑：tp2 / tp4（空=单卡）\n"
               "引擎与 KV 缓存参数（等价于对应 PT10_* 环境变量，CLI 优先）:\n"
               "  --backend auto|gpu|cpu    前向后端（PT10_ENGINE_BACKEND）\n"
               "  --kv-dtype TYPE           KV 缓存格式：f16|f32|int8|q8_0|rk8v4|rk4v4|sealkv\n"
               "                            （别名 --kv-format；codec 全支持，GPU 注意力自动启用\n"
               "                              PT10_PAGED_KV=1 与 PT10_GPU_KV_FP16=1 池化存储）\n"
               "  --kv-mb N                 Paged KV 显存池大小 MB（PT10_PAGED_KV_MB）\n"
               "  --kv-block N              Paged KV 块大小 token 数（PT10_PAGED_KV_BLOCK）\n"
               "  --prefix-cache            启用前缀缓存（PT10_PREFIX_CACHE=1）\n"
               "  --no-prefix-cache         禁用前缀缓存（PT10_PREFIX_CACHE=0）\n"
               "  --max-context N           最大上下文长度提示（PT10_MAX_CONTEXT）\n"
               "  --continuous-batch        启用连续批处理与分块 Prefill（PT10_CONTINUOUS_BATCH=1）\n"
               "  --no-continuous-batch     禁用连续批处理（PT10_CONTINUOUS_BATCH=0）\n"
               "  --expert-cache-mb N       MoE 专家显存缓存 MB（PT10_GPU_TP_EXPERT_CACHE_MB）\n"
               "  --mtp / --no-mtp          启用/禁用 MTP 投机解码（PT10_GPU_TP_MTP）\n"
               "  --mtp-k N                 MTP 投机步数 K（PT10_GPU_TP_MTP_K）\n"
               "  --cuda-graph / --no-cuda-graph  启用/禁用 CUDA Graph（PT10_GPU_TP_GRAPH）\n"
               "  --q8-allreduce / --no-q8-allreduce  启用/禁用 Q8 压缩 AllReduce（PT10_PREFILL_AR_Q8）\n"
               "  --ple / --no-ple          启用/禁用 PLE n-gram 表（PT10_GPU_PLE）\n"
               "  --ple-mode MODE           PLE 驻留模式：auto|ssd|mmap|ram|pinned|vram|gpu\n"
               "                            （PT10_PLE_MODE；控制 SSD mmap / 锁定内存 / 显存镜像）\n"
               "  --ple-path PATH           外部 PLE 表 .gguf 路径（别名 --ple-ssd-path；\n"
               "                            等价于 PT10_GPU_PLE_GGUF）\n"
               "  --ple-vram-mb N           PLE 显存权重/镜像缓存上限 MB（PT10_PLE_VRAM_MB；0=禁用）\n"
               "  --ple-ram-mb N            PLE 主机内存预取/pinned 预算 MB（PT10_PLE_RAM_MB）\n"
               "  --vision / --no-vision    启用/禁用视觉输入解析（PT10_VISION）\n"
               "  --vision-model PATH       视觉塔/mmproj GGUF 路径（别名 --mmproj；PT10_VISION_MODEL）\n"
               "  --vision-max-pixels N     视觉输入最大像素数提示（PT10_VISION_MAX_PIXELS）\n"
               "  --qwen4                   一键开启 Qwen4-35B-A3B TP4 推荐性能与对齐参数\n");
}

// 无 --gguf 时给 MockEngine 用的最小分词器：每个字节一个 token，ChatML 风格模板。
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
    std::size_t cut = bytes.size();
    for (std::size_t back = 1; back <= 3 && back <= bytes.size(); ++back) {
      const unsigned char c = static_cast<unsigned char>(bytes[bytes.size() - back]);
      if ((c & 0xC0) == 0x80) continue;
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
std::string resolve_tokenizer_gguf(const std::string& path) {
  std::error_code ec;
  if (ends_with(path, ".gguf") && !std::filesystem::is_directory(path, ec)) return path;
  pt10::GgufBundle bundle = pt10::GgufBundle::open(path);
  return bundle.primary().path();
}
#endif

bool valid_kv_dtype(const std::string& dt) {
  return dt == "f16" || dt == "fp16" || dt == "f32" || dt == "fp32" ||
         dt == "int8" || dt == "q8" || dt == "q8_0" ||
         dt == "rk8v4" || dt == "rk4v4" || dt == "sealkv";
}

void apply_qwen4_defaults() {
  set_env_kv("PT10_ENGINE_BACKEND", "gpu");
  set_env_kv("PT10_GPU_MOE_BATCH", "1");
  set_env_kv("PT10_GPU_STATE_RESIDENT", "1");
  set_env_kv("PT10_GPU_DEVICE_ROUTE", "1");
  set_env_kv("PT10_HC_Q8_DIRECT", "1");
  set_env_kv("PT10_GPU_TP_GDN_SHARD", "1");
  set_env_kv("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX", "1");
  set_env_kv("PT10_GPU_TP_GRAPH", "1");
  set_env_kv("PT10_GPU_PLE", "1");
  set_env_kv("PT10_QWEN4_GGUF_ALIGN", "1");
  set_env_kv("PT10_PREFILL_CUBLAS", "fp16");
  set_env_kv("PT10_PREFILL_AR_FP16", "1");
  set_env_kv("PT10_PREFILL_AR_Q8", "1");
  set_env_kv("PT10_PREFILL_FLASH_ATTN", "1");
  set_env_kv("PT10_PREFILL_GDN_CHUNK", "1");
  set_env_kv("PT10_PREFILL_COMM_OVERLAP", "1");
  set_env_kv("PT10_CONTINUOUS_BATCH", "1");
  set_env_kv("PT10_CB_BATCH_DECODE", "1");
  set_env_kv("PT10_CB_BATCH_GRAPH", "1");
  set_env_kv("PT10_PAGED_KV", "1");
  set_env_kv("PT10_PREFIX_CACHE", "1");
  set_env_kv("PT10_GPU_TP_MTP", "1");
  set_env_kv("PT10_GPU_TP_MTP_K", "1");
  if (!std::getenv("PT10_GPU_TP_EXPERT_CACHE_MB")) set_env_kv("PT10_GPU_TP_EXPERT_CACHE_MB", "8192");
  if (!std::getenv("PT10_PAGED_KV_BLOCK")) set_env_kv("PT10_PAGED_KV_BLOCK", "64");
  if (!std::getenv("PT10_PAGED_KV_MB")) set_env_kv("PT10_PAGED_KV_MB", "1024");
}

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
  std::string kv_dtype_flag;
  bool vision_enabled = false;
  std::string vision_model_path;
  bool default_max_tokens_explicit = false;
  bool qwen4_mode = false;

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
    else if (a == "--default-max-tokens") {
      cfg.default_max_tokens = uint32_t(std::strtoul(next("--default-max-tokens").c_str(), nullptr, 10));
      default_max_tokens_explicit = true;
    }
    else if (a == "--no-anthropic-version") cfg.require_anthropic_version = false;
    else if (a == "--delay-us") delay_us = std::atoi(next("--delay-us").c_str());
    else if (a == "--topology") topology_spec = next("--topology");
    else if (a == "--backend") set_env_kv("PT10_ENGINE_BACKEND", lower_str(next("--backend")));
    else if (a == "--kv-dtype" || a == "--kv-format") {
      kv_dtype_flag = lower_str(next(a.c_str()));
      if (!valid_kv_dtype(kv_dtype_flag)) {
        std::fprintf(stderr, "invalid %s: %s (expected f16|f32|int8|q8_0|rk8v4|rk4v4|sealkv)\n",
                     a.c_str(), kv_dtype_flag.c_str());
        return 2;
      }
      set_env_kv("PT10_KV_DTYPE", kv_dtype_flag);
      set_env_kv("PT10_PAGED_KV", "1");
      if (kv_dtype_flag != "f32" && kv_dtype_flag != "fp32") {
        set_env_kv("PT10_GPU_KV_FP16", "1");
      }
    } else if (a == "--kv-mb") {
      set_env_kv("PT10_PAGED_KV", "1");
      set_env_kv("PT10_PAGED_KV_MB", next("--kv-mb"));
    } else if (a == "--kv-block") {
      set_env_kv("PT10_PAGED_KV", "1");
      set_env_kv("PT10_PAGED_KV_BLOCK", next("--kv-block"));
    } else if (a == "--prefix-cache") set_env_kv("PT10_PREFIX_CACHE", "1");
    else if (a == "--no-prefix-cache") set_env_kv("PT10_PREFIX_CACHE", "0");
    else if (a == "--max-context") set_env_kv("PT10_MAX_CONTEXT", next("--max-context"));
    else if (a == "--continuous-batch") set_env_kv("PT10_CONTINUOUS_BATCH", "1");
    else if (a == "--no-continuous-batch") set_env_kv("PT10_CONTINUOUS_BATCH", "0");
    else if (a == "--expert-cache-mb") set_env_kv("PT10_GPU_TP_EXPERT_CACHE_MB", next("--expert-cache-mb"));
    else if (a == "--mtp") set_env_kv("PT10_GPU_TP_MTP", "1");
    else if (a == "--no-mtp") set_env_kv("PT10_GPU_TP_MTP", "0");
    else if (a == "--mtp-k") {
      set_env_kv("PT10_GPU_TP_MTP", "1");
      set_env_kv("PT10_GPU_TP_MTP_K", next("--mtp-k"));
    } else if (a == "--cuda-graph") set_env_kv("PT10_GPU_TP_GRAPH", "1");
    else if (a == "--no-cuda-graph") set_env_kv("PT10_GPU_TP_GRAPH", "0");
    else if (a == "--q8-allreduce") set_env_kv("PT10_PREFILL_AR_Q8", "1");
    else if (a == "--no-q8-allreduce") set_env_kv("PT10_PREFILL_AR_Q8", "0");
    else if (a == "--ple") set_env_kv("PT10_GPU_PLE", "1");
    else if (a == "--no-ple") set_env_kv("PT10_GPU_PLE", "0");
    else if (a == "--ple-mode") {
      const std::string pm = lower_str(next("--ple-mode"));
      if (pm != "auto" && pm != "ssd" && pm != "mmap" && pm != "disk" &&
          pm != "ram" && pm != "pinned" && pm != "host" &&
          pm != "vram" && pm != "gpu" && pm != "mirror") {
        std::fprintf(stderr, "invalid --ple-mode: %s (expected auto|ssd|mmap|ram|pinned|vram|gpu)\n",
                     pm.c_str());
        return 2;
      }
      set_env_kv("PT10_PLE_MODE", pm);
    } else if (a == "--ple-path" || a == "--ple-ssd-path") {
      set_env_kv("PT10_GPU_PLE", "1");
      set_env_kv("PT10_GPU_PLE_GGUF", next(a.c_str()));
    } else if (a == "--ple-vram-mb") {
      set_env_kv("PT10_PLE_VRAM_MB", next("--ple-vram-mb"));
    } else if (a == "--ple-ram-mb") {
      set_env_kv("PT10_PLE_RAM_MB", next("--ple-ram-mb"));
    } else if (a == "--vision") {
      vision_enabled = true;
      set_env_kv("PT10_VISION", "1");
    } else if (a == "--no-vision") {
      vision_enabled = false;
      set_env_kv("PT10_VISION", "0");
    } else if (a == "--vision-model" || a == "--mmproj") {
      vision_enabled = true;
      vision_model_path = next(a.c_str());
      set_env_kv("PT10_VISION", "1");
      set_env_kv("PT10_VISION_MODEL", vision_model_path);
    } else if (a == "--vision-max-pixels") {
      set_env_kv("PT10_VISION_MAX_PIXELS", next("--vision-max-pixels"));
    } else if (a == "--qwen4" || a == "--qwen4-defaults") {
      qwen4_mode = true;
      apply_qwen4_defaults();
    }
    else if (a == "--help" || a == "-h") { usage(); return 0; }
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  if (qwen4_mode && !default_max_tokens_explicit && cfg.default_max_tokens == 1024u) {
    cfg.default_max_tokens = 32768u;
  }
  if (!kv_dtype_flag.empty() &&
      kv_dtype_flag != "f16" && kv_dtype_flag != "fp16" &&
      kv_dtype_flag != "f32" && kv_dtype_flag != "fp32") {
    std::fprintf(stderr,
                 "kv-dtype: %s codec enabled (PT10_KV_DTYPE=%s; GPU paged KV pool uses FP16 transport on current kernels)\n",
                 kv_dtype_flag.c_str(), kv_dtype_flag.c_str());
  }

  const bool real_mode = !gguf_path.empty() && !mock_flag;
  if (!topology_spec.empty() && !real_mode) {
    std::fprintf(stderr,
                 "error: --topology requires real engine (--gguf <bundle> without --mock-model)\n");
    return 2;
  }
  const std::string model_id =
      !model_id_flag.empty() ? model_id_flag : (real_mode ? "aerinfer" : "mock-model");

  std::shared_ptr<pt10::Tokenizer> tokenizer;
  bool tok_set = false;
#ifdef PT10_HAS_GGUF
  if (!gguf_path.empty()) {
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

#ifdef PT10_HAS_GGUF
  if (vision_enabled && vision_model_path.empty() && !gguf_path.empty()) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::path(gguf_path).parent_path();
    std::vector<std::filesystem::path> search_dirs;
    if (!base.empty()) {
      search_dirs.push_back(base);
      if (std::filesystem::is_directory(base / "openuncensored", ec)) {
        search_dirs.push_back(base / "openuncensored");
      }
      if (std::filesystem::is_directory(base / "vision", ec)) {
        search_dirs.push_back(base / "vision");
      }
    }
    for (const auto& dir : search_dirs) {
      if (!std::filesystem::is_directory(dir, ec)) continue;
      for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fn = lower_str(entry.path().filename().string());
        if (ends_with(fn, ".gguf") &&
            (fn.find("vision") != std::string::npos || fn.find("mmproj") != std::string::npos)) {
          vision_model_path = entry.path().string();
          break;
        }
      }
      if (!vision_model_path.empty()) break;
    }
  }
  if (vision_enabled && !vision_model_path.empty()) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(vision_model_path, ec)) {
      std::fprintf(stderr, "error: --vision-model not found: %s\n", vision_model_path.c_str());
      return 2;
    }
    const auto sz_bytes = std::filesystem::file_size(vision_model_path, ec);
    try {
      auto vfile = pt10::GgufFile::open(vision_model_path);
      (void)vfile;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: failed to open --vision-model %s: %s\n",
                   vision_model_path.c_str(), e.what());
      return 2;
    }
#ifdef PT10_HAS_ENGINE
    if (real_mode) {
      try {
        static std::unique_ptr<pt10::vision::VisionEncoder> g_vision_enc =
            pt10::vision::VisionEncoder::load_from_gguf(vision_model_path, /*device=*/0);
        pt10::vision::set_global_encoder(
            g_vision_enc.get(),
            [](const std::uint8_t* rgb, int w, int h,
               std::vector<float>* out_emb, std::uint32_t* out_tok,
               std::uint32_t* out_dim, double* out_ms) -> bool {
              if (!g_vision_enc) return false;
              try {
                auto vo = g_vision_enc->encode_rgb_u8(rgb, w, h);
                if (out_emb) *out_emb = std::move(vo.embeddings);
                if (out_tok) *out_tok = vo.merged_tokens;
                if (out_dim) *out_dim = vo.dim;
                if (out_ms) *out_ms = vo.encode_ms;
                return true;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "[aerinfer] vision encode failed: %s\n", e.what());
                return false;
              }
            });
        const auto& vc = g_vision_enc->config();
        std::fprintf(stderr,
                     "vision: ViT CUDA encoder ready (model=%s, projector=%s, %u blocks, "
                     "hidden=%u->%u, patch=%u, merge=%u, VRAM=%.1f MiB)\n",
                     vision_model_path.c_str(), vc.projector_type.c_str(), vc.num_layers,
                     vc.hidden_size, vc.projection_dim, vc.patch_size, vc.spatial_merge_size,
                     static_cast<double>(g_vision_enc->weight_device_bytes()) / 1048576.0);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "error: failed to load ViT CUDA encoder: %s\n", e.what());
        return 2;
      }
    } else {
      std::fprintf(stderr,
                   "vision: enabled (model=%s, %.1f MiB; multimodal API parsing active)\n",
                   vision_model_path.c_str(), static_cast<double>(sz_bytes) / 1048576.0);
    }
#else
    std::fprintf(stderr,
                 "vision: enabled (model=%s, %.1f MiB; multimodal API parsing active)\n",
                 vision_model_path.c_str(), static_cast<double>(sz_bytes) / 1048576.0);
#endif
  } else if (vision_enabled) {
    std::fprintf(stderr,
                 "vision: enabled (no --vision-model found; multimodal API parsing active; "
                 "ViT CUDA encoder not yet attached to text forward)\n");
  }
#else
  if (vision_enabled) {
    std::fprintf(stderr,
                 "vision: enabled (multimodal API parsing active; built without pt10_gguf)\n");
  }
#endif

  auto server = pt10::api::HttpServer::create(cfg, registry);
  server->set_tokenizer(tokenizer);
  server->set_vision_enabled(vision_enabled);
  if (!vision_model_path.empty()) server->set_vision_model_path(vision_model_path);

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
