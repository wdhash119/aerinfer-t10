// SPDX-License-Identifier: Apache-2.0
// Engine 门面实现：基类 ctor/dtor、Engine::create 与 CPU 参考引擎（decode 循环）。
//
// 本轮范围（T-6）：纯主机侧。Engine::create 只识别 "synthetic:moe" / "synthetic:dense"
// （合成 Profile + 合成权重，用于 decode 循环自测）；真实 GGUF 加载依赖 T-2（pt10_gguf）
// 与 T-3（pt10_kernels），v0 此轮抛 Error{Unsupported} 说明缺口。
#include "cpu_reference_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pt10/arch.hpp"
#include "sampler.hpp"

namespace pt10 {

Engine::Engine() = default;
Engine::~Engine() = default;

namespace engine {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

class CpuReferenceEngine final : public Engine {
 public:
  explicit CpuReferenceEngine(SyntheticEngineOptions opts) : opts_(std::move(opts)), profile_(opts_.profile) {
    if (opts_.max_context > 0) profile_.context_train = opts_.max_context;
    if (profile_.context_train == 0) {
      throw Error(Error::Code::Contract, "engine: profile context_train == 0");
    }
    if (opts_.model_name.empty()) opts_.model_name = profile_.model_name;
    adapter_ = arch::create_adapter(profile_.kind);
    weights_ = std::make_unique<model::SyntheticWeights>(opts_.weight_seed, profile_, *adapter_);
    model_ = std::make_unique<model::CpuReferenceModel>(profile_, *adapter_, *weights_);
    model_->reset(session_);
  }

  Info info() const override {
    Info out;
    out.model = opts_.model_name;
    out.architecture = profile_.gguf_architecture;
    out.kind = profile_.kind;
    out.context = profile_.context_train;
    out.vocab = profile_.vocab;
    out.kv_format = kv::KvFormat::F16;
    out.kv_capacity_tokens = profile_.context_train;
    out.devices.clear();  // CPU 参考：无设备
    out.max_concurrency = 1;
    out.topology = "cpu-reference";
    return out;
  }

  std::string generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                       const TokenSink& sink, std::atomic<bool>* cancel_flag) override {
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

    model_->reset(session_);
    std::vector<float> logits;
    model_->forward(prompt_tokens, 0, session_, nullptr, &logits);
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
        params.seed != 0 ? params.seed : (opts_.sampling_seed != 0 ? opts_.sampling_seed : 1234u);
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
      if (session_.position >= context) {
        usage.finish_reason = "length";
        break;
      }
      model_->forward({static_cast<int>(token)}, session_.position, session_, nullptr, &logits);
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
    if (opts_.tokenizer != nullptr) {
      return static_cast<std::uint32_t>(opts_.tokenizer->encode(text, false, false).size());
    }
    return static_cast<std::uint32_t>(text.size());
  }

 private:
  bool is_eos(std::uint32_t token) const {
    if (opts_.tokenizer == nullptr) return false;
    const std::int32_t eos = opts_.tokenizer->eos_token();
    if (eos >= 0 && token == static_cast<std::uint32_t>(eos)) return true;
    for (std::int32_t id : opts_.tokenizer->eos_tokens()) {
      if (id >= 0 && token == static_cast<std::uint32_t>(id)) return true;
    }
    return false;
  }

  std::string decode_piece(int token, std::vector<int>& carry) const {
    if (opts_.tokenizer != nullptr) {
      return opts_.tokenizer->decode_incremental({token}, &carry);
    }
    return "<tok:" + std::to_string(token) + ">";
  }

  std::uint64_t kv_state_bytes() const {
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
    usage.kv_tokens_committed = session_.position;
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
    tel.kv_bytes = kv_state_bytes();
    tel.tp_exchange_bytes = 0;
    tel.finish_reason = usage.finish_reason;

    last_usage_ = usage;
    last_telemetry_ = tel;
  }

  SyntheticEngineOptions opts_;
  arch::Profile profile_;
  std::unique_ptr<arch::ArchAdapter> adapter_;
  std::unique_ptr<model::SyntheticWeights> weights_;
  std::unique_ptr<model::CpuReferenceModel> model_;
  model::Session session_;
  Usage last_usage_;
  RequestTelemetry last_telemetry_;
};

}  // namespace

std::unique_ptr<Engine> create_cpu_reference_engine(SyntheticEngineOptions opts) {
  return std::make_unique<CpuReferenceEngine>(std::move(opts));
}

}  // namespace engine

std::unique_ptr<Engine> Engine::create(const EngineConfig& cfg, const TopologyHandle& topo,
                                       const Tokenizer& tok) {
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
  throw Error(Error::Code::Unsupported,
              "engine: real GGUF weight loading requires pt10_gguf + pt10_kernels (T-2/T-3); "
              "this round only wires the CPU reference engine via synthetic:<moe|dense>",
              path);
}

}  // namespace pt10
