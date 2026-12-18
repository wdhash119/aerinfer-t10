// SPDX-License-Identifier: Apache-2.0
// Engine 门面实现：基类 ctor/dtor、Engine::create（合成 / 真实 bundle 选路）、
// 统一 decode 循环（prefill + 单步、采样、stop、取消、Usage/RequestTelemetry）。
//
// 选路（M2-5，T-5）：
//   - "synthetic:<moe|dense>"：合成 Profile + SyntheticWeights + CpuReferenceModel（v0 既有路径，
//     用于 decode 循环自测）。
//   - 其余路径视为真实模型：.gguf 文件 / .gguf-bundle manifest / 含 GGUF 分片的目录
//     （GgufBundle::open 三种形态都接受），走 engine::create_real_engine：
//     GgufWeightTable（M2-1）+ 真实前向。前向默认后端：编进了 src/model/gpu_model.cu（M2-2b）
//     就用 GPU 整模前向，否则 CPU 参考；可用环境变量 PT10_ENGINE_BACKEND=cpu|gpu|auto 覆盖。
//
// 不做什么（如实登记，见报告）：
//   - 不接多 rank 拓扑（TopologyHandle 非空被忽略，单卡/单进程）；
//   - 不接 PLE 注入（GgufWeightTable/CpuReferenceModel 前向本身不含 PLE；归 M2-4）；
//   - 不接并行 KV arena / DeviceArena（真实引擎的 KV 状态在主机 Session/GpuModelState 里）。
#include "cpu_reference_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pt10/arch.hpp"
#include "real_engine.hpp"
#include "real_weights.hpp"
#include "sampler.hpp"
#ifdef PT10_ENGINE_HAS_GPU_MODEL
#include "gpu_model.hpp"
#endif

namespace pt10 {

Engine::Engine() = default;
Engine::~Engine() = default;

namespace engine {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// 前向后端抽象：CPU 参考（合成/真实权重共用）与 GPU 整模前向各自实现。
// 生命周期由 ReferenceEngine 持有；权重表由后端自己持有，保证比前向模型活得久。
// ---------------------------------------------------------------------------
class ForwardRunner {
 public:
  virtual ~ForwardRunner() = default;
  /// 清零前向状态（GDN conv_hist/ssm、FullAttn KV/indexer keys；position = 0）。
  virtual void reset() = 0;
  /// 当前已处理的位置数（下一个 token 的位置）。
  virtual std::uint32_t position() const = 0;
  /// 处理 tokens（位置 [start_pos, start_pos + tokens.size())），更新状态。
  virtual void step(const std::vector<int>& tokens, std::uint32_t start_pos,
                    std::vector<float>* last_hidden, std::vector<float>* logits) = 0;
  /// 前向状态字节数（Usage/Telemetry 的 kv_bytes；CPU 参考口径 = 主机 float 字节）。
  virtual std::uint64_t kv_state_bytes() const = 0;
};

/// CPU 参考前向后端（CpuReferenceModel）。weights 可以是 SyntheticWeights（合成路径）
/// 或 GgufWeightTable（真实 bundle，M2-1）。成员声明顺序保证 profile_/adapter_/weights_
/// 先于 model_ 构造、后于 model_ 析构（CpuReferenceModel 持有它们的引用）。
class CpuRunner final : public ForwardRunner {
 public:
  CpuRunner(arch::Profile profile, std::unique_ptr<model::WeightTable> weights)
      : profile_(std::move(profile)), weights_(std::move(weights)) {
    adapter_ = arch::create_adapter(profile_.kind);
    model_ = std::make_unique<model::CpuReferenceModel>(profile_, *adapter_, *weights_);
    model_->reset(session_);
  }

  void reset() override { model_->reset(session_); }
  std::uint32_t position() const override { return session_.position; }
  void step(const std::vector<int>& tokens, std::uint32_t start_pos,
            std::vector<float>* last_hidden, std::vector<float>* logits) override {
    model_->forward(tokens, start_pos, session_, last_hidden, logits);
  }
  std::uint64_t kv_state_bytes() const override {
    std::uint64_t bytes = 0;
    for (const auto& layer : session_.full) {
      bytes += (layer.keys.size() + layer.values.size() + layer.indexer_keys.size()) *
               sizeof(float);
    }
    for (const auto& layer : session_.gdn) {
      bytes += (layer.conv_hist.size() + layer.ssm.size()) * sizeof(float);
    }
    return bytes;
  }

 private:
  arch::Profile profile_;
  std::unique_ptr<arch::ArchAdapter> adapter_;
  std::unique_ptr<model::WeightTable> weights_;
  std::unique_ptr<model::CpuReferenceModel> model_;
  model::Session session_;
};

#ifdef PT10_ENGINE_HAS_GPU_MODEL
/// GPU 整模前向后端（M2-2b：src/model/gpu_model.cu 的 gpu_forward_hc）。逐层 host→device
/// 流式（权重表仍是 GgufWeightTable 的按需解码）；状态是主机侧 GpuModelState。
/// 仅支持 HC 路径 + MoE FFN（真实 35B-A3B bundle 满足）；其它情形 gpu_forward_hc 抛 Contract。
class GpuRunner final : public ForwardRunner {
 public:
  GpuRunner(arch::Profile profile, std::unique_ptr<model::WeightTable> weights)
      : profile_(std::move(profile)), weights_(std::move(weights)) {
    geom_ = model::gpu_model_geom(profile_);
    reset();
  }

  void reset() override {
    state_.reset(profile_.n_layers);
    for (std::uint32_t l = 0; l < profile_.n_layers; ++l) {
      if (l < geom_.layer_full.size() && !geom_.layer_full[l]) {
        const std::size_t hist_len =
            static_cast<std::size_t>(geom_.conv_k > 0 ? geom_.conv_k - 1 : 0) * geom_.conv_ch;
        state_.gdn[l].conv_hist.assign(hist_len, 0.0f);
        state_.gdn[l].ssm.assign(static_cast<std::size_t>(geom_.gdn_v_heads) * geom_.gdn_hd_v *
                                     geom_.gdn_hd_k,
                                 0.0f);
      }
    }
  }
  std::uint32_t position() const override { return state_.position; }
  void step(const std::vector<int>& tokens, std::uint32_t start_pos,
            std::vector<float>* last_hidden, std::vector<float>* logits) override {
    if (start_pos != state_.position) {
      throw Error(Error::Code::Contract, "engine: gpu forward position mismatch",
                  std::to_string(start_pos) + " vs " + std::to_string(state_.position));
    }
    // gpu_forward_hc 自己递增 state.position（每 token +1）；start_pos 仅做一致性校验。
    model::gpu_forward_hc(geom_, profile_, *weights_, tokens, state_, last_hidden, logits);
  }
  std::uint64_t kv_state_bytes() const override {
    std::uint64_t bytes = 0;
    for (const auto& layer : state_.full) {
      bytes += (layer.keys.size() + layer.values.size() + layer.indexer_keys.size()) *
               sizeof(float);
    }
    for (const auto& layer : state_.gdn) {
      bytes += (layer.conv_hist.size() + layer.ssm.size()) * sizeof(float);
    }
    return bytes;
  }

 private:
  arch::Profile profile_;
  std::unique_ptr<model::WeightTable> weights_;
  model::GpuModelGeom geom_;
  model::GpuModelState state_;
};
#endif

bool compiled_with_gpu_model() noexcept {
#ifdef PT10_ENGINE_HAS_GPU_MODEL
  return true;
#else
  return false;
#endif
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// 真实模型路径判定：.gguf 文件、.gguf-bundle manifest，或存在的目录（bundle 形态）。
bool looks_like_real_model_path(const std::string& path) {
  if (ends_with(path, ".gguf") || ends_with(path, ".gguf-bundle")) return true;
  std::error_code ec;
  return std::filesystem::is_directory(path, ec);
}

/// 统一 decode 循环（prefill + 单步）。合成与真实引擎共用同一段代码，差别只在 profile、
/// 前向后端与 Info 展示字段。backend 为空 = dry_run 实例（只报结构，不能 generate）。
class ReferenceEngine final : public Engine {
 public:
  ReferenceEngine(arch::Profile profile, std::string model_name, std::string topology,
                  std::uint32_t max_concurrency, std::unique_ptr<ForwardRunner> backend,
                  const Tokenizer* tokenizer, std::uint32_t sampling_seed)
      : profile_(std::move(profile)),
        model_name_(std::move(model_name)),
        topology_(std::move(topology)),
        max_concurrency_(max_concurrency == 0 ? 1u : max_concurrency),
        backend_(std::move(backend)),
        tokenizer_(tokenizer),
        sampling_seed_(sampling_seed) {
    if (profile_.context_train == 0) {
      throw Error(Error::Code::Contract, "engine: profile context_train == 0");
    }
    if (model_name_.empty()) model_name_ = profile_.model_name;
  }

  Info info() const override {
    Info out;
    out.model = model_name_;
    out.architecture = profile_.gguf_architecture;
    out.kind = profile_.kind;
    out.context = profile_.context_train;
    out.vocab = profile_.vocab;
    out.kv_format = kv::KvFormat::F16;
    out.kv_capacity_tokens = profile_.context_train;
    out.devices.clear();  // CPU 参考无设备；GPU 后端暂无 per-device 遥测
    out.max_concurrency = max_concurrency_;
    out.topology = topology_;
    return out;
  }

  std::string generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                       const TokenSink& sink, std::atomic<bool>* cancel_flag) override {
    if (backend_ == nullptr) {
      throw Error(Error::Code::Unsupported,
                  "engine: dry_run instance cannot generate (no forward backend)",
                  profile_.model_name);
    }
    const auto t_start = Clock::now();
    Usage usage;
    RequestTelemetry tel;
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
    usage.prompt_tokens = prompt_len;
    tel.prompt_tokens = prompt_len;
    if (prompt_tokens.empty()) {
      throw Error(Error::Code::InvalidArgument, "engine: generate called with empty prompt");
    }
    const std::uint32_t context = profile_.context_train;
    if (prompt_len > context) {
      throw Error(Error::Code::Capacity, "engine: prompt exceeds context",
                  std::to_string(prompt_len) + " > " + std::to_string(context));
    }
    std::uint32_t max_new = params.max_tokens == 0 ? (context - prompt_len) : params.max_tokens;
    max_new = std::min(max_new, context - prompt_len);
    usage.finish_reason = "length";

    // 取消：进入前已置位则不做 prefill。
    if (cancel_flag != nullptr && cancel_flag->load()) {
      usage.finish_reason = "cancelled";
      finalize(usage, tel, t_start, t_start, 0.0, false);
      return "";
    }

    backend_->reset();
    std::vector<float> logits;
    backend_->step(prompt_tokens, 0, nullptr, &logits);
    const auto t_prefill = Clock::now();
    usage.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    if (usage.prefill_ms <= 0.0) usage.prefill_ms = 1.0e-6;

    SamplerBuffer buf;
    buf.ensure(profile_.vocab);
    for (int id : prompt_tokens) {
      if (id >= 0 && static_cast<std::uint64_t>(id) < profile_.vocab) {
        buf.observe(static_cast<std::uint32_t>(id));
      }
    }
    const std::uint32_t seed =
        params.seed != 0 ? params.seed : (sampling_seed_ != 0 ? sampling_seed_ : 1234u);
    std::mt19937_64 rng(seed);

    std::string decoded_all;
    std::vector<int> carry;
    std::size_t emitted = 0;
    std::uint32_t completion = 0;
    double ttft_ms = 0.0;
    bool ttft_recorded = false;
    bool cancelled = false;
    bool stopped_on_stop_string = false;
    std::string stop_result;

    while (true) {
      if (cancel_flag != nullptr && cancel_flag->load()) {
        usage.finish_reason = "cancelled";
        cancelled = true;
        break;
      }
      if (completion >= max_new) {
        usage.finish_reason = "length";
        break;
      }
      const std::uint32_t token = sample_token(logits, params, buf, rng);
      if (is_eos(token)) {
        usage.finish_reason = "eos";
        break;
      }
      buf.observe(token);
      ++completion;
      if (!ttft_recorded) {
        ttft_ms = ms_since(t_start);
        ttft_recorded = true;
      }
      const std::string piece = decode_piece(static_cast<int>(token), carry);
      decoded_all += piece;

      // stop 序列：找最早命中并截断到命中位置之前
      std::size_t hit = std::string::npos;
      for (const std::string& s : params.stop) {
        if (s.empty()) continue;
        const std::size_t pos = decoded_all.find(s);
        if (pos != std::string::npos && (hit == std::string::npos || pos < hit)) hit = pos;
      }
      if (hit != std::string::npos) {
        stop_result = decoded_all.substr(0, hit);
        usage.finish_reason = "stop";
        stopped_on_stop_string = true;
        if (sink) {
          if (hit > emitted) {
            if (!sink(std::string_view(stop_result.data() + emitted, hit - emitted))) {
              usage.finish_reason = "cancelled";
              cancelled = true;
            }
          }
          emitted = hit;
        } else {
          emitted = hit;
        }
        break;
      }

      // 流式输出：保留可能是 stop 序列前缀的后缀（holdback），只提交安全前缀
      if (sink) {
        std::size_t safe = decoded_all.size();
        for (const std::string& s : params.stop) {
          if (s.empty()) continue;
          const std::size_t max_l = std::min<std::size_t>(s.size() - 1, decoded_all.size());
          for (std::size_t l = 1; l <= max_l; ++l) {
            if (decoded_all.compare(decoded_all.size() - l, l, s, 0, l) == 0) {
              safe = std::min(safe, decoded_all.size() - l);
            }
          }
        }
        if (safe > emitted) {
          if (!sink(std::string_view(decoded_all.data() + emitted, safe - emitted))) {
            usage.finish_reason = "cancelled";
            cancelled = true;
            break;
          }
          emitted = safe;
        }
      }

      if (completion >= max_new) {
        usage.finish_reason = "length";
        break;
      }
      const std::uint32_t pos = backend_->position();
      if (pos >= context) {
        usage.finish_reason = "length";
        break;
      }
      backend_->step({static_cast<int>(token)}, pos, nullptr, &logits);
    }

    std::string result = stopped_on_stop_string ? stop_result : decoded_all;
    if (sink && !cancelled && emitted < result.size()) {
      // 收尾 flush（cancelled 时不再推送）
      if (!sink(std::string_view(result.data() + emitted, result.size() - emitted))) {
        usage.finish_reason = "cancelled";
      }
    }
    usage.completion_tokens = completion;
    finalize(usage, tel, t_start, t_prefill, ttft_ms, ttft_recorded);
    return result;
  }

  Usage last_usage() const override { return last_usage_; }
  RequestTelemetry last_telemetry() const override { return last_telemetry_; }

  std::uint32_t count_tokens(std::string_view text) const override {
    if (tokenizer_ != nullptr) {
      return static_cast<std::uint32_t>(tokenizer_->encode(text, false, false).size());
    }
    return static_cast<std::uint32_t>(text.size());
  }

 private:
  bool is_eos(std::uint32_t token) const {
    if (tokenizer_ == nullptr) return false;
    const std::int32_t eos = tokenizer_->eos_token();
    if (eos >= 0 && token == static_cast<std::uint32_t>(eos)) return true;
    for (std::int32_t id : tokenizer_->eos_tokens()) {
      if (id >= 0 && token == static_cast<std::uint32_t>(id)) return true;
    }
    return false;
  }

  std::string decode_piece(int token, std::vector<int>& carry) const {
    if (tokenizer_ != nullptr) {
      return tokenizer_->decode_incremental({token}, &carry);
    }
    return "<tok:" + std::to_string(token) + ">";
  }

  void finalize(Usage& usage, RequestTelemetry& tel, const Clock::time_point& t_start,
                const Clock::time_point& t_prefill, double ttft_ms, bool ttft_recorded) {
    const double total_ms = ms_since(t_start);
    const double prefill_ms = usage.prefill_ms;
    const double decode_ms =
        std::max(std::chrono::duration<double, std::milli>(Clock::now() - t_prefill).count(), 0.0);
    usage.ttft_ms = ttft_recorded ? ttft_ms : total_ms;
    usage.decode_ms = decode_ms;
    usage.prefill_tok_per_s = prefill_ms > 0.0
                                  ? static_cast<double>(usage.prompt_tokens) / (prefill_ms / 1000.0)
                                  : 0.0;
    usage.decode_tok_per_s =
        decode_ms > 0.0 ? static_cast<double>(usage.completion_tokens) / (decode_ms / 1000.0) : 0.0;
    usage.peak_device_bytes = 0;
    usage.kv_tokens_committed = backend_ != nullptr ? backend_->position() : 0;
    usage.tp_exchange_bytes = 0;

    // 冻结的 Engine::generate 签名没有 request_id / endpoint 参数：由 HTTP 层（w-api）盖章，
    // 这里如实留空。
    tel.request_id.clear();
    tel.endpoint.clear();
    tel.prompt_tokens = usage.prompt_tokens;
    tel.completion_tokens = usage.completion_tokens;
    tel.ttft_ms = usage.ttft_ms;
    tel.total_ms = total_ms;
    tel.peak_device_bytes = 0;
    tel.kv_bytes = backend_ != nullptr ? backend_->kv_state_bytes() : 0;
    tel.tp_exchange_bytes = 0;
    tel.finish_reason = usage.finish_reason;

    last_usage_ = usage;
    last_telemetry_ = tel;
  }

  arch::Profile profile_;
  std::string model_name_;
  std::string topology_;
  std::uint32_t max_concurrency_ = 1;
  std::unique_ptr<ForwardRunner> backend_;
  const Tokenizer* tokenizer_ = nullptr;
  std::uint32_t sampling_seed_ = 0;
  Usage last_usage_;
  RequestTelemetry last_telemetry_;
};

}  // namespace

std::unique_ptr<Engine> create_cpu_reference_engine(SyntheticEngineOptions opts) {
  arch::Profile profile = std::move(opts.profile);
  if (opts.max_context > 0) profile.context_train = opts.max_context;
  if (profile.context_train == 0) {
    throw Error(Error::Code::Contract, "engine: profile context_train == 0");
  }
  std::string model_name = opts.model_name.empty() ? profile.model_name : opts.model_name;
  auto adapter = arch::create_adapter(profile.kind);
  std::unique_ptr<model::WeightTable> weights =
      std::make_unique<model::SyntheticWeights>(opts.weight_seed, profile, *adapter);
  auto backend = std::make_unique<CpuRunner>(profile, std::move(weights));
  return std::make_unique<ReferenceEngine>(std::move(profile), std::move(model_name),
                                           "cpu-reference", 1u, std::move(backend), opts.tokenizer,
                                           opts.sampling_seed);
}

RealBackend parse_real_backend(const std::string& s) {
  std::string v;
  v.reserve(s.size());
  for (char c : s) {
    if (c == ' ') continue;
    v.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (v == "cpu") return RealBackend::kCpu;
  if (v == "gpu") return RealBackend::kGpu;
  return RealBackend::kAuto;
}

RealBackend real_backend_from_env() {
  const char* env = std::getenv("PT10_ENGINE_BACKEND");
  if (env == nullptr || env[0] == '\0') return RealBackend::kAuto;
  return parse_real_backend(env);
}

std::unique_ptr<Engine> create_real_engine(RealEngineOptions opts) {
  // 打开 bundle：mmap 头 + 张量目录 + Profile（不解码权重）。缺失/格式错按 pt10_gguf 的
  // Error{Io}/Error{Unsupported} 原样上抛。
  auto table = std::make_unique<model::GgufWeightTable>(opts.model_path);
  arch::Profile profile = table->profile();
  if (opts.max_context > 0) profile.context_train = opts.max_context;
  if (profile.context_train == 0) {
    throw Error(Error::Code::Contract, "engine: real profile context_train == 0", opts.model_path);
  }
  if (profile.vocab == 0) {
    throw Error(Error::Code::Contract, "engine: real profile vocab == 0", opts.model_path);
  }
  const std::string model_name = opts.model_name.empty() ? profile.model_name : opts.model_name;

  RealBackend backend = opts.backend;
  if (backend == RealBackend::kAuto) {
    backend = compiled_with_gpu_model() ? RealBackend::kGpu : RealBackend::kCpu;
  }
  const std::string topology = backend == RealBackend::kGpu ? "gpu-model" : "cpu-reference";

  std::unique_ptr<ForwardRunner> runner;
  if (!opts.dry_run) {
    if (backend == RealBackend::kGpu) {
#ifdef PT10_ENGINE_HAS_GPU_MODEL
      runner = std::make_unique<GpuRunner>(profile, std::move(table));
#else
      throw Error(Error::Code::Unsupported,
                  "engine: GPU whole-model forward not built in (src/model/gpu_model.cu missing); "
                  "use PT10_ENGINE_BACKEND=cpu",
                  opts.model_path);
#endif
    } else {
      runner = std::make_unique<CpuRunner>(profile, std::move(table));
    }
  }
  return std::make_unique<ReferenceEngine>(std::move(profile), model_name, topology,
                                           opts.max_concurrency, std::move(runner), opts.tokenizer,
                                           opts.sampling_seed);
}

}  // namespace engine

std::unique_ptr<Engine> Engine::create(const EngineConfig& cfg, const TopologyHandle& topo,
                                       const Tokenizer& tok) {
  // 单卡/单 rank：TopologyHandle 在真实路径里暂不消费（TP 前向集成归 M2-3）。
  (void)topo;
  static constexpr const char* kSyntheticPrefix = "synthetic:";
  const std::string& path = cfg.model_path;
  if (path.rfind(kSyntheticPrefix, 0) == 0) {
    const std::string kind_name = path.substr(std::char_traits<char>::length(kSyntheticPrefix));
    arch::ModelKind kind = arch::ModelKind::Unknown;
    if (kind_name == "moe") {
      kind = arch::ModelKind::Qwen4ExpMoE;
    } else if (kind_name == "dense") {
      kind = arch::ModelKind::Qwen4Dense;
    } else {
      throw Error(Error::Code::InvalidArgument, "engine: unknown synthetic profile", kind_name);
    }
    engine::SyntheticEngineOptions opts;
    opts.profile = model::default_synthetic_profile(kind);
    opts.weight_seed = cfg.seed != 0 ? cfg.seed : 1234u;
    opts.sampling_seed = cfg.seed;
    opts.tokenizer = &tok;
    opts.max_context = cfg.max_context;
    return engine::create_cpu_reference_engine(std::move(opts));
  }
  if (path.empty()) {
    throw Error(Error::Code::InvalidArgument,
                "engine: empty model_path (expect synthetic:<moe|dense> or a .gguf / bundle path)");
  }
  if (!engine::looks_like_real_model_path(path)) {
    throw Error(Error::Code::InvalidArgument,
                "engine: model_path is neither synthetic:<moe|dense> nor a .gguf / .gguf-bundle / "
                "bundle directory",
                path);
  }
  engine::RealEngineOptions opts;
  opts.model_path = path;
  opts.sampling_seed = cfg.seed;
  opts.tokenizer = &tok;
  opts.max_context = cfg.max_context;
  opts.max_concurrency = cfg.max_concurrency;
  opts.dry_run = cfg.dry_run;
  opts.backend = engine::real_backend_from_env();
  return engine::create_real_engine(std::move(opts));
}

}  // namespace pt10
