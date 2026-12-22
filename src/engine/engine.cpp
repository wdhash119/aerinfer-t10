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
// 拓扑（M4-4）：
//   - TopologyHandle::spec 为空：保持单进程/单卡路径不变；
//   - 非空：解析为 tp2/tp4（pp 必须为 1），fork N-1 个 worker rank 子进程（在任何 CUDA
//     初始化之前），rank0 本进程持有 GgufWeightTable + RankRuntime + TpWeightProvider，
//     用 TpGpuRunner 经 gpu_forward_hc_tp 参与集合通信，并经 socketpair 控制帧驱动 worker；
//     各 rank 各自打开 GgufWeightTable（mmap 共享文件页）。
//
// 不做什么（如实登记，见报告）：
//   - 不接 PLE 注入（GgufWeightTable/CpuReferenceModel 前向本身不含 PLE；归 M2-4）；
//   - 不接并行 KV arena / DeviceArena（真实引擎的 KV 状态在主机 Session/GpuModelState 里）；
//   - 2TP+2PP（pp != 1）抛 Unsupported；TP 仅支持真实 bundle + GPU 前向（合成/CPU 路径拒绝）。
#include "cpu_reference_engine.hpp"
#include "runtime_stats.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/parallel.hpp"
#include "real_engine.hpp"
#include "real_weights.hpp"
#include "sampler.hpp"
#include "tp_control.hpp"
#ifdef PT10_ENGINE_HAS_GPU_MODEL
#include "gpu_model.hpp"
#endif
#ifdef PT10_ENGINE_HAS_GPU_MODEL
#include <cuda_runtime.h>
#endif
#ifdef PT10_ENGINE_HAS_TP
#include <unistd.h>

#include "gpu_tp_dev.hpp"
#include "tp_forward.hpp"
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

#ifdef PT10_ENGINE_HAS_GPU_MODEL
/// 设备显存采样器（M5-2）：后台线程每 interval_ms 对本地设备调用 cudaMemGetInfo，记录
/// used = total - free 的采样最大值；reset_peak() 重置为当前时刻基线值。只读驱动状态、
/// 不抛异常（查询失败保持旧值）。采样峰值受采样间隔限制，是真实峰值的下界；used 包含
/// CUDA context、常驻权重缓存与同卡其他进程占用（口径见 docs/ENGINE_TP.md §4）。
class DeviceMemoryMonitor {
 public:
  explicit DeviceMemoryMonitor(int device = -1, int interval_ms = 10)
      : interval_ms_(interval_ms < 1 ? 1 : interval_ms) {
    if (device < 0) {
      int cur = 0;
      if (cudaGetDevice(&cur) == cudaSuccess) dev_ = cur;
    } else {
      dev_ = device;
    }
    reset_peak();
    thread_ = std::thread([this] { loop(); });
  }

  ~DeviceMemoryMonitor() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

  DeviceMemoryMonitor(const DeviceMemoryMonitor&) = delete;
  DeviceMemoryMonitor& operator=(const DeviceMemoryMonitor&) = delete;

  void reset_peak() {
    (void)cudaSetDevice(dev_);
    std::uint64_t used = 0;
    if (query_used(&used)) {
      std::lock_guard<std::mutex> lk(mu_);
      baseline_ = used;
      peak_ = used;
    }
  }

  std::uint64_t peak_bytes() {
    (void)cudaSetDevice(dev_);
    std::uint64_t used = 0;
    if (query_used(&used)) {
      std::lock_guard<std::mutex> lk(mu_);
      if (used > peak_) peak_ = used;
    }
    std::lock_guard<std::mutex> lk(mu_);
    return peak_;
  }

  std::uint64_t baseline_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return baseline_;
  }

  int device() const noexcept { return dev_; }

 private:
  static bool query_used(std::uint64_t* used) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    if (total_b < free_b) return false;
    *used = static_cast<std::uint64_t>(total_b - free_b);
    return true;
  }

  void sample_into_peak() {
    std::uint64_t used = 0;
    if (!query_used(&used)) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (used > peak_) peak_ = used;
  }

  void loop() {
    (void)cudaSetDevice(dev_);
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(interval_ms_), [this] { return stop_; });
        if (stop_) return;
      }
      sample_into_peak();
    }
  }

  int dev_ = 0;
  int interval_ms_ = 10;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::uint64_t peak_ = 0;
  std::uint64_t baseline_ = 0;
  std::thread thread_;
};
#endif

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
  /// 累计 TP 集合通信字节（单卡/CPU 为 0；TP runner 返回 RankRuntime::exchange_bytes()）。
  virtual std::uint64_t tp_exchange_bytes() const { return 0; }
  /// 本次 reset() 以来设备显存采样峰值（字节；CPU 参考为 0）。TP 为各 rank 峰值之和。
  virtual std::uint64_t peak_device_bytes() const { return 0; }
  /// M16 (Track B): 是否支持 MTP blk.40 投机解码。
  virtual bool supports_mtp() const { return false; }
  /// M20-3: 是否支持多请求常驻状态槽（Continuous Batching）。
  virtual bool supports_slots() const { return false; }
  virtual std::uint32_t max_slots() const { return 1; }
  virtual void select_slot(std::uint32_t slot_id) { (void)slot_id; }
  /// M21-2: 多槽位共享权重批解码（B>=1）。
  virtual bool supports_decode_batch() const { return false; }
  /// M23-2: Exact Block-Aligned Prefix KV + GDN + PLE 混合状态缓存。
  virtual bool supports_prefix_cache() const { return false; }
  virtual std::uint32_t max_prefix_entries() const { return 0; }
  virtual void prefix_save(std::uint32_t cache_id) {
    (void)cache_id;
    throw Error(Error::Code::Unsupported, "engine: prefix_save unsupported");
  }
  virtual std::uint32_t prefix_restore(std::uint32_t cache_id) {
    (void)cache_id;
    throw Error(Error::Code::Unsupported, "engine: prefix_restore unsupported");
  }
  virtual void decode_batch(const std::vector<int>& slot_ids, const std::vector<int>& tokens,
                            const std::vector<std::uint32_t>& positions,
                            std::vector<int>* out_tokens,
                            std::vector<std::vector<float>>* out_logits) {
    (void)slot_ids;
    (void)tokens;
    (void)positions;
    (void)out_tokens;
    (void)out_logits;
    throw Error(Error::Code::Unsupported, "engine: decode_batch unsupported");
  }
  virtual void mtp_prefill(const std::vector<int>& prompt_tokens, std::uint32_t k_draft,
                           int* first_token, std::vector<int>* draft_tokens) {
    (void)prompt_tokens;
    (void)k_draft;
    (void)first_token;
    (void)draft_tokens;
    throw Error(Error::Code::Unsupported, "engine: mtp_prefill unsupported");
  }
  virtual void mtp_step(const std::vector<int>& verify_tokens, std::uint32_t start_pos,
                        std::uint32_t k_draft, std::vector<int>* out_tokens,
                        std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                        double* verify_ms_out, double* rollback_ms_out, double* draft_ms_out) {
    (void)verify_tokens;
    (void)start_pos;
    (void)k_draft;
    (void)out_tokens;
    (void)next_drafts;
    (void)accepted_out;
    (void)verify_ms_out;
    (void)rollback_ms_out;
    (void)draft_ms_out;
    throw Error(Error::Code::Unsupported, "engine: mtp_step unsupported");
  }
  virtual void mtp_batch_step(const std::vector<int>& slot_ids,
                              const std::vector<int>& flat_verify_tokens,
                              const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                              const std::vector<std::uint32_t>& next_k_draft,
                              std::vector<std::vector<int>>* out_tokens,
                              std::vector<std::vector<int>>* out_next_drafts,
                              std::vector<std::uint32_t>* out_accepted) {
    (void)slot_ids;
    (void)flat_verify_tokens;
    (void)positions;
    (void)n_verify;
    (void)next_k_draft;
    (void)out_tokens;
    (void)out_next_drafts;
    (void)out_accepted;
    throw Error(Error::Code::Unsupported, "engine: mtp_batch_step unsupported");
  }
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
/// 清零 GPU 前向状态（GDN conv_hist/ssm、FullAttn KV/indexer；position = 0）。
void reset_gpu_state(const arch::Profile& profile, const model::GpuModelGeom& geom,
                     model::GpuModelState& state) {
  state.reset(profile.n_layers);
  for (std::uint32_t l = 0; l < profile.n_layers; ++l) {
    if (l < geom.layer_full.size() && !geom.layer_full[l]) {
      const std::size_t hist_len =
          static_cast<std::size_t>(geom.conv_k > 0 ? geom.conv_k - 1 : 0) * geom.conv_ch;
      state.gdn[l].conv_hist.assign(hist_len, 0.0f);
      state.gdn[l].ssm.assign(
          static_cast<std::size_t>(geom.gdn_v_heads) * geom.gdn_hd_v * geom.gdn_hd_k, 0.0f);
    }
  }
}

/// GPU 整模前向后端（M2-2b：src/model/gpu_model.cu 的 gpu_forward_hc）。逐层 host→device
/// 流式（权重表仍是 GgufWeightTable 的按需解码）；状态是主机侧 GpuModelState。
/// 仅支持 HC 路径 + MoE FFN（真实 35B-A3B bundle 满足）；其它情形 gpu_forward_hc 抛 Contract。
class GpuRunner final : public ForwardRunner {
 public:
  GpuRunner(arch::Profile profile, std::unique_ptr<model::WeightTable> weights)
      : profile_(std::move(profile)), weights_(std::move(weights)) {
    geom_ = model::gpu_model_geom(profile_);
    reset_gpu_state(profile_, geom_, state_);
  }

  void reset() override {
    reset_gpu_state(profile_, geom_, state_);
    if (!monitor_) monitor_ = std::make_unique<DeviceMemoryMonitor>(-1);
    monitor_->reset_peak();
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
  std::uint64_t peak_device_bytes() const override {
    return monitor_ ? monitor_->peak_bytes() : 0;
  }

 private:
  arch::Profile profile_;
  std::unique_ptr<model::WeightTable> weights_;
  model::GpuModelGeom geom_;
  model::GpuModelState state_;
  std::unique_ptr<DeviceMemoryMonitor> monitor_;
};

#ifdef PT10_ENGINE_HAS_TP
// TP 路径的 DeviceArena / 交换池大小与 tests/model/test_gpu_model_tp.cu 的实测口径一致。
constexpr std::size_t kTpArenaPoolBytes = 96u << 20;
constexpr std::size_t kTpExchangePoolBytes = 32u << 20;

/// GPU 多 rank TP 前向后端：rank0 本地进入 gpu_forward_hc_tp 参与集合通信，同时经
/// 控制帧（sockpair）驱动 worker ranks；所有 rank 同序进入/退出每步前向。
class TpGpuRunner final : public ForwardRunner {
 public:
  TpGpuRunner(arch::Profile profile, std::unique_ptr<model::WeightTable> weights,
              const parallel::Topology& topo, std::unique_ptr<tp::TpWorkerGroup> group)
      : profile_(std::move(profile)),
        weights_(std::move(weights)),
        topo_(topo),
        group_(std::move(group)) {
    geom_ = model::gpu_model_geom(profile_);
    states_.resize(static_cast<std::size_t>(model::kMaxTpSlots));
    cur_slot_ = 0;
    model::gpu_tp_select_slot(0);
    reset_gpu_state(profile_, geom_, state_ref());
    arena_ = std::make_unique<DeviceArena>(topo_.device_ids[0], kTpArenaPoolBytes);
    parallel::RankRuntime::Options o;
    o.topology = topo_;
    o.rank = 0;
    o.collectives = parallel::Collectives::Auto;
    o.exchange_pool_bytes = kTpExchangePoolBytes;
    rt_ = parallel::RankRuntime::bootstrap(o, *arena_);
    rt_->attach_profile(profile_);
    pv_ = std::make_unique<parallel::TpWeightProvider>(*rt_);
    monitor_ = std::make_unique<DeviceMemoryMonitor>(topo_.device_ids[0]);
    if (group_) group_->wait_ready();
  }

  ~TpGpuRunner() override {
    if (group_) (void)group_->shutdown(nullptr);
  }

  void reset() override {
    reset_gpu_state(profile_, geom_, state_ref());
    model::gpu_tp_reset_active_slot();
    if (monitor_) monitor_->reset_peak();
    if (!group_) return;
    const std::vector<std::uint32_t> positions = group_->reset_all();
    for (std::uint32_t p : positions) {
      if (p != 0) {
        (void)group_->terminate(nullptr);
        throw Error(Error::Code::Contract, "engine: tp worker reset position mismatch",
                    std::to_string(p));
      }
    }
  }

  std::uint32_t position() const override { return state_ref().position; }

  void step(const std::vector<int>& tokens, std::uint32_t start_pos,
            std::vector<float>* last_hidden, std::vector<float>* logits) override {
    auto& st = state_ref();
    if (start_pos != st.position) {
      throw Error(Error::Code::Contract, "engine: gpu forward position mismatch",
                  std::to_string(start_pos) + " vs " + std::to_string(st.position));
    }
    if (!group_) {
      throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    }
    group_->send_step(tokens, start_pos);
    try {
      model::gpu_forward_hc_tp(geom_, profile_, *weights_, tokens, st, last_hidden, logits,
                               *pv_, *rt_);
    } catch (...) {
      // worker 可能仍阻塞在集合通信里；强制回收，避免残留进程/显存。
      (void)group_->terminate(nullptr);
      throw;
    }
    const std::vector<std::uint32_t> positions = group_->wait_step_replies();
    for (std::uint32_t p : positions) {
      if (p != st.position) {
        (void)group_->terminate(nullptr);
        throw Error(Error::Code::Contract, "engine: tp worker position mismatch",
                    std::to_string(p) + " vs " + std::to_string(st.position));
      }
    }
  }

  std::uint64_t kv_state_bytes() const override {
    const auto& st = state_ref();
    std::uint64_t bytes = 0;
    for (const auto& layer : st.full) {
      bytes += (layer.keys.size() + layer.values.size() + layer.indexer_keys.size()) *
               sizeof(float);
    }
    for (const auto& layer : st.gdn) {
      bytes += (layer.conv_hist.size() + layer.ssm.size()) * sizeof(float);
    }
    return bytes;
  }

  std::uint64_t tp_exchange_bytes() const override {
    return rt_ ? rt_->exchange_bytes() : 0;
  }

  std::uint64_t peak_device_bytes() const override {
    const std::uint64_t rank0 = monitor_ ? monitor_->peak_bytes() : 0;
    const std::uint64_t workers = group_ ? group_->worker_peak_bytes_sum() : 0;
    return rank0 + workers;
  }

  bool supports_mtp() const override { return group_ != nullptr; }
  bool supports_slots() const override { return group_ != nullptr; }
  bool supports_decode_batch() const override { return group_ != nullptr; }
  bool supports_prefix_cache() const override { return group_ != nullptr; }
  std::uint32_t max_prefix_entries() const override {
    return static_cast<std::uint32_t>(model::kMaxTpPrefixEntries);
  }
  void prefix_save(std::uint32_t cache_id) override {
    if (!group_) throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    model::gpu_tp_prefix_save(static_cast<int>(cache_id), state_ref());
    (void)group_->prefix_save_all(cache_id);
  }
  std::uint32_t prefix_restore(std::uint32_t cache_id) override {
    if (!group_) throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    const std::uint32_t pos = model::gpu_tp_prefix_restore(static_cast<int>(cache_id), state_ref());
    const std::vector<std::uint32_t> wpos = group_->prefix_restore_all(cache_id);
    for (std::uint32_t p : wpos) {
      if (p != pos) {
        (void)group_->terminate(nullptr);
        throw Error(Error::Code::Contract, "engine: tp worker prefix_restore position mismatch",
                    std::to_string(p) + " vs " + std::to_string(pos));
      }
    }
    return pos;
  }
  std::uint32_t max_slots() const override {
    return static_cast<std::uint32_t>(model::kMaxTpSlots);
  }
  void select_slot(std::uint32_t slot_id) override {
    if (slot_id >= states_.size()) {
      throw Error(Error::Code::InvalidArgument, "engine: tp slot_id out of range",
                  std::to_string(slot_id));
    }
    if (slot_id == cur_slot_) return;
    cur_slot_ = slot_id;
    model::gpu_tp_select_slot(static_cast<int>(slot_id));
    if (group_) {
      (void)group_->select_slot_all(slot_id);
    }
  }

  void decode_batch(const std::vector<int>& slot_ids, const std::vector<int>& tokens,
                    const std::vector<std::uint32_t>& positions, std::vector<int>* out_tokens,
                    std::vector<std::vector<float>>* out_logits) override {
    if (!group_) {
      throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    }
    const std::size_t B = slot_ids.size();
    std::vector<int> packed;
    packed.reserve(B * 3);
    for (std::size_t i = 0; i < B; ++i) {
      packed.push_back(slot_ids[i]);
      packed.push_back(tokens[i]);
      packed.push_back(static_cast<int>(positions[i]));
    }
    const std::uint32_t flags = (out_tokens != nullptr && out_logits == nullptr) ? 1u : 0u;
    group_->send_decode_batch(packed, flags);
    try {
      model::gpu_decode_batch_tp(geom_, profile_, *weights_, slot_ids, tokens, positions, states_,
                                 out_tokens, out_logits, *pv_, *rt_);
    } catch (...) {
      (void)group_->terminate(nullptr);
      throw;
    }
    (void)group_->wait_step_replies();
  }

  void mtp_batch_step(const std::vector<int>& slot_ids, const std::vector<int>& flat_verify_tokens,
                      const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                      const std::vector<std::uint32_t>& next_k_draft,
                      std::vector<std::vector<int>>* out_tokens,
                      std::vector<std::vector<int>>* out_next_drafts,
                      std::vector<std::uint32_t>* out_accepted) override {
    if (!group_) {
      throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    }
    const std::size_t B = slot_ids.size();
    std::vector<int> packed;
    packed.reserve(B * (3u + n_verify));
    for (std::size_t i = 0; i < B; ++i) {
      packed.push_back(slot_ids[i]);
      packed.push_back(static_cast<int>(positions[i]));
      packed.push_back(static_cast<int>(next_k_draft[i]));
      for (std::uint32_t j = 0; j < n_verify; ++j) {
        packed.push_back(flat_verify_tokens[i * n_verify + j]);
      }
    }
    group_->send_mtp_batch_step(packed, n_verify);
    try {
      model::gpu_mtp_batch_step_tp(geom_, profile_, *weights_, slot_ids, flat_verify_tokens,
                                   positions, n_verify, next_k_draft, states_, out_tokens,
                                   out_next_drafts, out_accepted, *pv_, *rt_);
    } catch (...) {
      (void)group_->terminate(nullptr);
      throw;
    }
    (void)group_->wait_step_replies();
  }

  void mtp_prefill(const std::vector<int>& prompt_tokens, std::uint32_t k_draft, int* first_token,
                   std::vector<int>* draft_tokens) override {
    if (!group_) {
      throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    }
    auto& st = state_ref();
    group_->send_mtp_prefill(prompt_tokens, k_draft);
    try {
      model::gpu_mtp_prefill_tp(geom_, profile_, *weights_, prompt_tokens, k_draft, st,
                                first_token, draft_tokens, *pv_, *rt_);
    } catch (...) {
      (void)group_->terminate(nullptr);
      throw;
    }
    const std::vector<std::uint32_t> positions = group_->wait_step_replies();
    for (std::uint32_t p : positions) {
      if (p != st.position) {
        (void)group_->terminate(nullptr);
        throw Error(Error::Code::Contract, "engine: tp worker mtp_prefill position mismatch",
                    std::to_string(p) + " vs " + std::to_string(st.position));
      }
    }
  }

  void mtp_step(const std::vector<int>& verify_tokens, std::uint32_t start_pos,
                std::uint32_t k_draft, std::vector<int>* out_tokens,
                std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                double* verify_ms_out, double* rollback_ms_out, double* draft_ms_out) override {
    auto& st = state_ref();
    if (start_pos != st.position) {
      throw Error(Error::Code::Contract, "engine: gpu mtp_step position mismatch",
                  std::to_string(start_pos) + " vs " + std::to_string(st.position));
    }
    if (!group_) {
      throw Error(Error::Code::Contract, "engine: tp worker group is not available");
    }
    const std::uint32_t packed = ((k_draft & 0xFFu) << 24) | (start_pos & 0x00FFFFFFu);
    group_->send_mtp_step(verify_tokens, packed);
    model::GpuTpMtpStats st_local;
    try {
      model::gpu_mtp_step_tp(geom_, profile_, *weights_, verify_tokens, k_draft, st,
                             out_tokens, next_drafts, accepted_out, *pv_, *rt_, &st_local);
    } catch (...) {
      (void)group_->terminate(nullptr);
      throw;
    }
    const std::vector<std::uint32_t> positions = group_->wait_step_replies();
    for (std::uint32_t p : positions) {
      if (p != st.position) {
        (void)group_->terminate(nullptr);
        throw Error(Error::Code::Contract, "engine: tp worker mtp_step position mismatch",
                    std::to_string(p) + " vs " + std::to_string(st.position));
      }
    }
    if (verify_ms_out != nullptr) *verify_ms_out = st_local.verify_ms;
    if (rollback_ms_out != nullptr) *rollback_ms_out = st_local.rollback_ms;
    if (draft_ms_out != nullptr) *draft_ms_out = st_local.draft_ms;
  }

 private:
  model::GpuModelState& state_ref() { return states_[cur_slot_]; }
  const model::GpuModelState& state_ref() const { return states_[cur_slot_]; }

  arch::Profile profile_;
  std::unique_ptr<model::WeightTable> weights_;
  parallel::Topology topo_;
  model::GpuModelGeom geom_;
  std::vector<model::GpuModelState> states_;
  std::uint32_t cur_slot_ = 0;
  std::unique_ptr<DeviceArena> arena_;
  std::unique_ptr<parallel::RankRuntime> rt_;
  std::unique_ptr<parallel::TpWeightProvider> pv_;
  std::unique_ptr<tp::TpWorkerGroup> group_;
  std::unique_ptr<DeviceMemoryMonitor> monitor_;
};

/// worker rank 子进程入口：打开自己的 GgufWeightTable（mmap 共享文件页），bootstrap
/// RankRuntime、attach_profile、构造 TpWeightProvider，上报 READY，然后进入纯命令循环。
int gpu_worker_main(std::uint32_t rank, int ctrl_fd, const RealEngineOptions& opts,
                    const parallel::Topology& topo, const std::string& rdzv_key) {
  try {
    ::setenv("PT10_RDZV_KEY", rdzv_key.c_str(), 1);
    ::setenv("PT10_TP_TIMING", "0", 1);
    ::unsetenv("PT10_FORCE_HOST_STAGING");
    auto table = std::make_unique<model::GgufWeightTable>(opts.model_path);
    arch::Profile profile = table->profile();
    if (opts.max_context > 0) profile.context_train = opts.max_context;
    if (profile.context_train == 0) {
      throw Error(Error::Code::Contract, "engine: real profile context_train == 0",
                  opts.model_path);
    }
    if (profile.vocab == 0) {
      throw Error(Error::Code::Contract, "engine: real profile vocab == 0", opts.model_path);
    }
    const model::GpuModelGeom geom = model::gpu_model_geom(profile);
    DeviceArena arena(topo.device_ids[rank], kTpArenaPoolBytes);
    parallel::RankRuntime::Options ro;
    ro.topology = topo;
    ro.rank = rank;
    ro.collectives = parallel::Collectives::Auto;
    ro.exchange_pool_bytes = kTpExchangePoolBytes;
    auto rt = parallel::RankRuntime::bootstrap(ro, arena);
    rt->attach_profile(profile);
    parallel::TpWeightProvider pv(*rt);
    std::vector<model::GpuModelState> states(static_cast<std::size_t>(model::kMaxTpSlots));
    std::uint32_t cur_slot = 0;
    model::gpu_tp_select_slot(0);
    reset_gpu_state(profile, geom, states[0]);
    DeviceMemoryMonitor monitor(topo.device_ids[rank]);
    std::string rerr;
    if (!tp::send_ready_frame(ctrl_fd, rank, states[0].position, &rerr)) {
      std::fprintf(stderr, "[pt10 tp worker %u] failed to send READY: %s\n", rank,
                   rerr.c_str());
      return 1;
    }
    tp::WorkerOps ops;
    ops.select_slot = [&](std::uint32_t slot_id) -> std::uint32_t {
      if (slot_id >= states.size()) {
        throw Error(Error::Code::InvalidArgument, "engine: tp worker slot_id out of range",
                    std::to_string(slot_id));
      }
      cur_slot = slot_id;
      model::gpu_tp_select_slot(static_cast<int>(slot_id));
      return states[cur_slot].position;
    };
    ops.prefix_save = [&](std::uint32_t cache_id) -> std::uint32_t {
      model::gpu_tp_prefix_save(static_cast<int>(cache_id), states[cur_slot]);
      return states[cur_slot].position;
    };
    ops.prefix_restore = [&](std::uint32_t cache_id) -> std::uint32_t {
      return model::gpu_tp_prefix_restore(static_cast<int>(cache_id), states[cur_slot]);
    };
    ops.decode_batch = [&](std::uint32_t flags, const std::vector<int>& packed) -> std::uint32_t {
      if ((packed.size() % 3u) != 0u || packed.empty()) {
        throw Error(Error::Code::InvalidArgument, "engine: tp worker bad decode_batch payload");
      }
      const std::size_t B = packed.size() / 3u;
      std::vector<int> sids(B), toks(B);
      std::vector<std::uint32_t> poss(B);
      for (std::size_t i = 0; i < B; ++i) {
        sids[i] = packed[i * 3 + 0];
        toks[i] = packed[i * 3 + 1];
        poss[i] = static_cast<std::uint32_t>(packed[i * 3 + 2]);
      }
      std::vector<int> dummy_toks;
      std::vector<std::vector<float>> dummy_logits;
      const bool greedy_only = (flags & 1u) != 0u;
      model::gpu_decode_batch_tp(geom, profile, *table, sids, toks, poss, states,
                                 greedy_only ? &dummy_toks : nullptr,
                                 greedy_only ? nullptr : &dummy_logits, pv, *rt);
      return static_cast<std::uint32_t>(B);
    };
    ops.mtp_batch_step = [&](std::uint32_t n_verify, const std::vector<int>& packed) -> std::uint32_t {
      const std::size_t stride = 3u + static_cast<std::size_t>(n_verify);
      if (n_verify == 0 || packed.empty() || (packed.size() % stride) != 0u) {
        throw Error(Error::Code::InvalidArgument, "engine: tp worker bad mtp_batch_step payload");
      }
      const std::size_t B = packed.size() / stride;
      std::vector<int> sids(B);
      std::vector<std::uint32_t> poss(B), next_k(B);
      std::vector<int> flat_vtoks;
      flat_vtoks.reserve(B * static_cast<std::size_t>(n_verify));
      for (std::size_t i = 0; i < B; ++i) {
        const std::size_t off = i * stride;
        sids[i] = packed[off + 0];
        poss[i] = static_cast<std::uint32_t>(packed[off + 1]);
        next_k[i] = static_cast<std::uint32_t>(packed[off + 2]);
        for (std::uint32_t j = 0; j < n_verify; ++j) {
          flat_vtoks.push_back(packed[off + 3u + j]);
        }
      }
      std::vector<std::vector<int>> dummy_ot, dummy_nd;
      std::vector<std::uint32_t> dummy_acc;
      model::gpu_mtp_batch_step_tp(geom, profile, *table, sids, flat_vtoks, poss, n_verify, next_k,
                                   states, &dummy_ot, &dummy_nd, &dummy_acc, pv, *rt);
      return static_cast<std::uint32_t>(B);
    };
    ops.reset = [&]() -> std::uint32_t {
      auto& st = states[cur_slot];
      reset_gpu_state(profile, geom, st);
      model::gpu_tp_reset_active_slot();
      monitor.reset_peak();
      return st.position;
    };
    std::vector<float> worker_hidden;
    std::vector<float> worker_logits;
    ops.step = [&](std::uint32_t start_pos, const std::vector<int>& tokens) -> std::uint32_t {
      auto& st = states[cur_slot];
      if (start_pos != st.position) {
        throw Error(Error::Code::Contract, "engine: tp worker forward position mismatch",
                    "rank " + std::to_string(rank) + ": " + std::to_string(start_pos) + " vs " +
                        std::to_string(st.position));
      }
      // 所有 rank 都以非空输出指针进入，保证集合通信代码路径一致（避免条件分支死锁）。
      // 复用 worker_hidden/worker_logits 避免每 decode 步重复分配/释放 1 MiB。
      // M15.5：后台 monitor 线程每 10ms 采样 + finalize 查 peak_device_bytes，不再在每步同步调 cudaMemGetInfo。
      model::gpu_forward_hc_tp(geom, profile, *table, tokens, st, &worker_hidden,
                               &worker_logits, pv, *rt);
      return st.position;
    };
    ops.mtp_prefill = [&](std::uint32_t k_draft, const std::vector<int>& tokens) -> std::uint32_t {
      auto& st = states[cur_slot];
      int first_tok = 0;
      std::vector<int> drafts;
      model::gpu_mtp_prefill_tp(geom, profile, *table, tokens, k_draft, st, &first_tok, &drafts,
                                pv, *rt);
      return st.position;
    };
    ops.mtp_step = [&](std::uint32_t packed, const std::vector<int>& tokens) -> std::uint32_t {
      auto& st = states[cur_slot];
      const std::uint32_t start_pos = packed & 0x00FFFFFFu;
      const std::uint32_t k_draft = (packed >> 24) & 0xFFu;
      if (start_pos != st.position) {
        throw Error(Error::Code::Contract, "engine: tp worker mtp_step position mismatch",
                    "rank " + std::to_string(rank) + ": " + std::to_string(start_pos) + " vs " +
                        std::to_string(st.position));
      }
      std::vector<int> out_toks;
      std::vector<int> next_drafts;
      std::uint32_t acc = 0;
      model::gpu_mtp_step_tp(geom, profile, *table, tokens, k_draft, st, &out_toks,
                             &next_drafts, &acc, pv, *rt, nullptr);
      return st.position;
    };
    ops.peak_device_bytes = [&monitor]() -> std::uint64_t { return monitor.peak_bytes(); };
    return tp::run_worker_loop(ctrl_fd, ops);
  } catch (const Error& e) {
    (void)tp::write_frame_fd(ctrl_fd, tp::make_err_frame(e.code(), e.what()));
    std::fprintf(stderr, "[pt10 tp worker %u] startup failed: %s\n", rank, e.what());
    return 1;
  } catch (const std::exception& e) {
    (void)tp::write_frame_fd(ctrl_fd, tp::make_err_frame(Error::Code::Internal, e.what()));
    std::fprintf(stderr, "[pt10 tp worker %u] startup failed: %s\n", rank, e.what());
    return 1;
  } catch (...) {
    (void)tp::write_frame_fd(ctrl_fd,
                             tp::make_err_frame(Error::Code::Internal, "unknown worker error"));
    return 1;
  }
}
#endif  // PT10_ENGINE_HAS_TP
#endif  // PT10_ENGINE_HAS_GPU_MODEL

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
                  const Tokenizer* tokenizer, std::uint32_t sampling_seed,
                  std::vector<DeviceInfo> devices = {})
      : profile_(std::move(profile)),
        model_name_(std::move(model_name)),
        topology_(std::move(topology)),
        max_concurrency_(max_concurrency == 0 ? 1u : max_concurrency),
        backend_(std::move(backend)),
        tokenizer_(tokenizer),
        sampling_seed_(sampling_seed),
        devices_(std::move(devices)) {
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
    out.devices = devices_;  // 单卡/CPU 为空；TP 路径填各 rank 的 DeviceInfo
    out.max_concurrency = max_concurrency_;
    out.topology = topology_;
    return out;
  }

  ~ReferenceEngine() override {
    {
      std::lock_guard<std::mutex> lk(cb_mu_);
      cb_stop_ = true;
    }
    cb_cv_.notify_all();
    if (cb_thread_.joinable()) cb_thread_.join();
  }

  std::string generate(const std::vector<int>& prompt_tokens, const SamplingParams& params,
                       const TokenSink& sink, std::atomic<bool>* cancel_flag) override {
    // M20-3: Iteration-Level Continuous Batching（opt-in PT10_CONTINUOUS_BATCH=1 且
    // max_concurrency > 1 且后端支持多常驻状态槽）。多请求并发提交至调度队列，按 iteration
    // 准入/预填/交替解码/即刻释放槽位，消除长解码造成的队头阻塞（head-of-line blocking）。
    if (continuous_batch_enabled() && max_concurrency_ > 1 && backend_ != nullptr &&
        backend_->supports_slots()) {
      return generate_continuous_batch(prompt_tokens, params, sink, cancel_flag);
    }
    // M5-2：Engine 后端状态（GpuModelState/GPU 缓存/TP worker 组）只能被一个 forward 在飞；
    // 即使 max_concurrency > 1（ModelRegistry::lease 允许多个请求线程进入）也在这里串行化。
    std::lock_guard<std::mutex> gen_lk(generate_mu_);
    if (backend_ == nullptr) {
      throw Error(Error::Code::Unsupported,
                  "engine: dry_run instance cannot generate (no forward backend)",
                  profile_.model_name);
    }
    // M12-3（F2 防线）：lmhead_prune_sm75 的 opt-in 稀疏输出（PT10_GPU_LMHEAD_PRUNE=1 且非
    // VERIFY）只产出贪心 argmax（logits_ 仅 picked=1.0f），不是真实 logits。model API 不
    // 接收采样参数，这里在 engine 入口用调用方 params 明确拒绝非贪心请求（temperature>0），
    // 避免 env 误设时 softmax 在稀疏 logits 上退化成近均匀采样；VERIFY=1 保留全量 logits，
    // 不受此限。
    {
      const char* prune_env = std::getenv("PT10_GPU_LMHEAD_PRUNE");
      const char* verify_env = std::getenv("PT10_GPU_LMHEAD_PRUNE_VERIFY");
      const bool prune_on = prune_env != nullptr && prune_env[0] == '1';
      const bool verify_on = verify_env != nullptr && verify_env[0] == '1';
      if (prune_on && !verify_on && !params.greedy()) {
        throw Error(Error::Code::Unsupported,
                    "engine: PT10_GPU_LMHEAD_PRUNE=1 emits greedy-only sparse logits; "
                    "non-greedy SamplingParams (temperature>0) rejected",
                    profile_.model_name);
      }
      // M14-3 防线：TP lm_head 本地 Argmax / Top-K 归并仅填充全局前 K 个 logits（其余 -1e30f），
      // 非贪心采样需满足 top_k <= K 且 repetition_penalty == 1.0。
      int tp_lm_k = 0;
      if (const char* e_tk = std::getenv("PT10_GPU_TP_LMHEAD_TOPK")) {
        if (e_tk[0] != '\0') {
          const long v = std::strtol(e_tk, nullptr, 10);
          if (v >= 1) tp_lm_k = static_cast<int>(v > 64 ? 64 : v);
        }
      } else if (const char* e_la = std::getenv("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX")) {
        if (e_la[0] == '1' && e_la[1] == '\0') tp_lm_k = 1;
      }
      if (tp_lm_k == 1 && !params.greedy()) {
        throw Error(Error::Code::Unsupported,
                    "engine: PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX=1 emits greedy-only sparse logits; "
                    "non-greedy SamplingParams (temperature>0) rejected",
                    profile_.model_name);
      }
      if (tp_lm_k > 1 && !params.greedy() &&
          (params.top_k <= 0 || params.top_k > tp_lm_k ||
           params.repetition_penalty != 1.0f)) {
        throw Error(Error::Code::Unsupported,
                    "engine: PT10_GPU_TP_LMHEAD_TOPK requires greedy or "
                    "(0 < top_k <= PT10_GPU_TP_LMHEAD_TOPK and repetition_penalty == 1.0)",
                    profile_.model_name);
      }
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
      finalize(usage, tel, t_start, t_start, 0.0, false, 0);
      return "";
    }

    backend_->reset();
    const std::uint64_t tp_bytes_start = backend_->tp_exchange_bytes();

    // M16 (Track B): opt-in MTP blk.40 数学无损投机解码（仅贪心、无重复惩罚；支持 PLE）。
    bool use_mtp = false;
    std::uint32_t mtp_k = 3;
    if (const char* me = std::getenv("PT10_GPU_TP_MTP")) {
      if (me[0] == '1' && me[1] == '\0' && backend_->supports_mtp() && params.greedy() &&
          params.repetition_penalty == 1.0f) {
        use_mtp = true;
        if (const char* ke = std::getenv("PT10_GPU_TP_MTP_K")) {
          if (ke[0] != '\0') {
            const long kv = std::strtol(ke, nullptr, 10);
            if (kv >= 1) mtp_k = static_cast<std::uint32_t>(kv > 6 ? 6 : kv);
          }
        }
      }
    }

    if (use_mtp) {
      int first_token = 0;
      std::vector<int> drafts;
      const std::uint32_t init_k =
          max_new > 1 ? std::min<std::uint32_t>(mtp_k, max_new - 1) : 0u;
      backend_->mtp_prefill(prompt_tokens, init_k, &first_token, &drafts);
      const auto t_prefill = Clock::now();
      usage.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
      if (usage.prefill_ms <= 0.0) usage.prefill_ms = 1.0e-6;

      std::string decoded_all;
      std::vector<int> carry;
      std::size_t emitted = 0;
      std::uint32_t completion = 0;
      double ttft_ms = 0.0;
      bool ttft_recorded = false;
      bool cancelled = false;
      bool stopped_on_stop_string = false;
      std::string stop_result;

      auto emit_one = [&](std::uint32_t token) -> bool {
        if (cancel_flag != nullptr && cancel_flag->load()) {
          usage.finish_reason = "cancelled";
          cancelled = true;
          return false;
        }
        if (completion >= max_new) {
          usage.finish_reason = "length";
          return false;
        }
        if (is_eos(token)) {
          usage.finish_reason = "eos";
          return false;
        }
        ++completion;
        if (!ttft_recorded) {
          ttft_ms = ms_since(t_start);
          ttft_recorded = true;
        }
        const std::string piece = decode_piece(static_cast<int>(token), carry);
        decoded_all += piece;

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
          return false;
        }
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
              return false;
            }
            emitted = safe;
          }
        }
        if (completion >= max_new) {
          usage.finish_reason = "length";
          return false;
        }
        return true;
      };

      std::uint64_t mtp_rounds = 0;
      std::uint64_t mtp_drafted = 0;
      std::uint64_t mtp_accepted = 0;
      double mtp_verify_ms = 0.0;
      double mtp_rollback_ms = 0.0;
      double mtp_draft_ms = 0.0;

      bool keep_going = emit_one(static_cast<std::uint32_t>(first_token));
      int cur_tok = first_token;
      while (keep_going) {
        const std::uint32_t pos = backend_->position();
        if (pos >= context) {
          usage.finish_reason = "length";
          break;
        }
        const std::uint32_t rem_ctx = context - pos;
        const std::uint32_t rem_new = max_new - completion;
        const std::uint32_t max_verify = std::min<std::uint32_t>(
            rem_ctx, std::min<std::uint32_t>(rem_new, static_cast<std::uint32_t>(drafts.size()) + 1u));
        std::vector<int> verify_tokens;
        verify_tokens.reserve(max_verify);
        verify_tokens.push_back(cur_tok);
        for (std::uint32_t i = 0; i + 1u < max_verify; ++i) {
          verify_tokens.push_back(drafts[i]);
        }
        const std::uint32_t next_k = (rem_new > max_verify) ? mtp_k : mtp_k;
        std::vector<int> out_tokens;
        std::vector<int> next_drafts;
        std::uint32_t accepted = 0;
        double v_ms = 0.0, r_ms = 0.0, d_ms = 0.0;
        backend_->mtp_step(verify_tokens, pos, next_k, &out_tokens, &next_drafts, &accepted,
                           &v_ms, &r_ms, &d_ms);
        mtp_rounds += 1;
        mtp_drafted += static_cast<std::uint64_t>(verify_tokens.size() - 1);
        mtp_accepted += accepted;
        pt10::telemetry::runtime_stats().mtp_rounds.fetch_add(1, std::memory_order_relaxed);
        pt10::telemetry::runtime_stats().mtp_drafted.fetch_add(
            static_cast<std::uint64_t>(verify_tokens.size() - 1), std::memory_order_relaxed);
        pt10::telemetry::runtime_stats().mtp_accepted.fetch_add(accepted, std::memory_order_relaxed);
        mtp_verify_ms += v_ms;
        mtp_rollback_ms += r_ms;
        mtp_draft_ms += d_ms;

        for (int tok : out_tokens) {
          if (!emit_one(static_cast<std::uint32_t>(tok))) {
            keep_going = false;
            break;
          }
          cur_tok = tok;
        }
        drafts = std::move(next_drafts);
      }

      if (std::getenv("PT10_GPU_STATS") != nullptr && mtp_rounds > 0) {
        const double acc_rate = mtp_drafted > 0
                                    ? static_cast<double>(mtp_accepted) /
                                          static_cast<double>(mtp_drafted)
                                    : 0.0;
        const double avg_tok = static_cast<double>(mtp_rounds + mtp_accepted) /
                               static_cast<double>(mtp_rounds);
        std::fprintf(stderr,
                     "[gpu-tp-mtp] k=%u rounds=%llu drafted=%llu accepted=%llu "
                     "accept_rate=%.3f avg_tok=%.2f verify_ms=%.1f rollback_ms=%.1f "
                     "draft_ms=%.1f\n",
                     mtp_k, (unsigned long long)mtp_rounds, (unsigned long long)mtp_drafted,
                     (unsigned long long)mtp_accepted, acc_rate, avg_tok, mtp_verify_ms,
                     mtp_rollback_ms, mtp_draft_ms);
        std::fflush(stderr);
      }

      std::string result = stopped_on_stop_string ? stop_result : decoded_all;
      if (sink && !cancelled && emitted < result.size()) {
        if (!sink(std::string_view(result.data() + emitted, result.size() - emitted))) {
          usage.finish_reason = "cancelled";
        }
      }
      usage.completion_tokens = completion;
      const std::uint64_t tp_bytes_end = backend_->tp_exchange_bytes();
      const std::uint64_t tp_bytes_delta =
          tp_bytes_end >= tp_bytes_start ? (tp_bytes_end - tp_bytes_start) : 0;
      finalize(usage, tel, t_start, t_prefill, ttft_ms, ttft_recorded, tp_bytes_delta);
      return result;
    }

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
    const std::uint64_t tp_bytes_end = backend_->tp_exchange_bytes();
    const std::uint64_t tp_bytes_delta =
        tp_bytes_end >= tp_bytes_start ? (tp_bytes_end - tp_bytes_start) : 0;
    finalize(usage, tel, t_start, t_prefill, ttft_ms, ttft_recorded, tp_bytes_delta);
    return result;
  }

  Usage last_usage() const override {
    std::lock_guard<std::mutex> lk(generate_mu_);
    return last_usage_;
  }
  RequestTelemetry last_telemetry() const override {
    std::lock_guard<std::mutex> lk(generate_mu_);
    return last_telemetry_;
  }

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
                const Clock::time_point& t_prefill, double ttft_ms, bool ttft_recorded,
                std::uint64_t tp_exchange_bytes) {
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
    usage.peak_device_bytes = backend_ != nullptr ? backend_->peak_device_bytes() : 0;
    usage.kv_tokens_committed = backend_ != nullptr ? backend_->position() : 0;
    usage.tp_exchange_bytes = tp_exchange_bytes;

    // 冻结的 Engine::generate 签名没有 request_id / endpoint 参数：由 HTTP 层（w-api）盖章，
    // 这里如实留空。
    tel.request_id.clear();
    tel.endpoint.clear();
    tel.prompt_tokens = usage.prompt_tokens;
    tel.completion_tokens = usage.completion_tokens;
    tel.ttft_ms = usage.ttft_ms;
    tel.total_ms = total_ms;
    tel.peak_device_bytes = usage.peak_device_bytes;
    tel.kv_bytes = backend_ != nullptr ? backend_->kv_state_bytes() : 0;
    tel.tp_exchange_bytes = tp_exchange_bytes;
    tel.finish_reason = usage.finish_reason;

    last_usage_ = usage;
    last_telemetry_ = tel;
  }

  static bool continuous_batch_enabled() {
    static const bool enabled = []() {
      const char* v = std::getenv("PT10_CONTINUOUS_BATCH");
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
  }

  struct CbJob {
    const std::vector<int>* prompt = nullptr;
    SamplingParams params;
    TokenSink sink;
    std::atomic<bool>* cancel_flag = nullptr;
    Clock::time_point t_start;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::string result;
    std::exception_ptr ex;
  };

  struct CbActive {
    std::shared_ptr<CbJob> job;
    std::uint32_t slot_id = 0;
    std::uint32_t max_new = 0;
    std::uint32_t completion = 0;
    std::uint32_t pos = 0;
    bool use_mtp = false;
    std::uint32_t mtp_k = 2;
    int cur_token = 0;
    std::vector<int> drafts;
    SamplerBuffer sampler_buf;
    std::vector<float> logits;
    std::mt19937_64 rng;
    std::string decoded_all;
    std::vector<int> carry;
    std::size_t emitted = 0;
    std::size_t max_stop_len = 0;
    Clock::time_point t_prefill;
    double ttft_ms = 0.0;
    bool ttft_recorded = false;
    bool cancelled = false;
    bool stopped = false;
    std::string stop_result;
    Usage usage;
    RequestTelemetry tel;
    std::uint64_t tp_bytes_start = 0;
    std::uint32_t prefill_done = 0;
    bool prefilling = false;
    bool finished = false;
  };

  bool cb_emit_token(CbActive& a, std::uint32_t token) {
    if (a.job->cancel_flag != nullptr && a.job->cancel_flag->load()) {
      a.usage.finish_reason = "cancelled";
      a.cancelled = true;
      a.finished = true;
      return false;
    }
    if (a.completion >= a.max_new) {
      a.usage.finish_reason = "length";
      a.finished = true;
      return false;
    }
    if (is_eos(token)) {
      a.usage.finish_reason = "stop";
      a.finished = true;
      return false;
    }
    ++a.completion;
    pt10::telemetry::runtime_stats().decode_tokens_total.fetch_add(1, std::memory_order_relaxed);
    if (!a.use_mtp && static_cast<std::uint64_t>(token) < profile_.vocab) {
      a.sampler_buf.observe(token);
    }
    const std::string piece = decode_piece(static_cast<int>(token), a.carry);
    a.decoded_all.append(piece);
    if (!a.ttft_recorded) {
      a.ttft_ms = ms_since(a.job->t_start);
      a.ttft_recorded = true;
    }
    if (!a.job->params.stop.empty()) {
      for (const std::string& sw : a.job->params.stop) {
        if (sw.empty()) continue;
        const std::size_t pos_s = a.decoded_all.find(sw);
        if (pos_s != std::string::npos) {
          a.stop_result = a.decoded_all.substr(0, pos_s);
          a.stopped = true;
          a.usage.finish_reason = "stop";
          a.finished = true;
          return false;
        }
      }
    }
    if (a.job->sink) {
      const std::size_t hold = a.max_stop_len > 1 ? (a.max_stop_len - 1) : 0;
      const std::size_t safe = a.decoded_all.size() > hold ? (a.decoded_all.size() - hold) : 0;
      if (safe > a.emitted) {
        if (!a.job->sink(std::string_view(a.decoded_all.data() + a.emitted, safe - a.emitted))) {
          a.usage.finish_reason = "cancelled";
          a.cancelled = true;
          a.finished = true;
          return false;
        }
        a.emitted = safe;
      }
    }
    if (a.completion >= a.max_new) {
      a.usage.finish_reason = "length";
      a.finished = true;
      return false;
    }
    return true;
  }

  void cb_finish_active(CbActive& a) {
    std::string res = a.stopped ? a.stop_result : a.decoded_all;
    if (a.job->sink && !a.cancelled && a.emitted < res.size()) {
      if (!a.job->sink(std::string_view(res.data() + a.emitted, res.size() - a.emitted))) {
        a.usage.finish_reason = "cancelled";
      }
    }
    a.usage.completion_tokens = a.completion;
    const std::uint64_t tp_end = backend_->tp_exchange_bytes();
    const std::uint64_t tp_delta = tp_end >= a.tp_bytes_start ? (tp_end - a.tp_bytes_start) : 0;
    {
      std::lock_guard<std::mutex> lk(generate_mu_);
      finalize(a.usage, a.tel, a.job->t_start, a.t_prefill, a.ttft_ms, a.ttft_recorded, tp_delta);
    }
    {
      std::lock_guard<std::mutex> jlk(a.job->mu);
      a.job->result = std::move(res);
      a.job->done = true;
    }
    a.job->cv.notify_one();
  }

  void cb_loop() {
    const std::uint32_t max_slots =
        std::max<std::uint32_t>(1u, std::min<std::uint32_t>(max_concurrency_, backend_->max_slots()));
    const std::uint32_t prefill_chunk = []() -> std::uint32_t {
      const char* e = std::getenv("PT10_CB_PREFILL_CHUNK");
      // M25-2: 默认 2048 线性分块预填（<=2048 无切分零开销，>2048 激活 O(2048) 有界且可与解码交错）；
      // 显式设 PT10_CB_PREFILL_CHUNK=0 可关闭。
      if (e == nullptr || e[0] == '\0') return 2048u;
      const long v = std::strtol(e, nullptr, 10);
      return v >= 32 ? static_cast<std::uint32_t>(v) : 0u;
    }();
    const std::uint32_t decode_rounds_per_prefill = []() -> std::uint32_t {
      const char* e = std::getenv("PT10_CB_DECODE_ROUNDS_PER_PREFILL");
      // 对齐 ninfer-t10 balanced 档位默认 8：存在活跃解码槽时每 8 轮解码推进 1 个 prefill chunk。
      if (e == nullptr || e[0] == '\0') return 8u;
      const long v = std::strtol(e, nullptr, 10);
      return v >= 1 ? static_cast<std::uint32_t>(v) : 1u;
    }();
    std::uint32_t decode_rounds_since_prefill = 0;
    const bool prefix_cache_on = []() {
      const char* e = std::getenv("PT10_PREFIX_CACHE");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }() && backend_->supports_prefix_cache();
    const std::uint32_t prefix_block = []() -> std::uint32_t {
      const char* e = std::getenv("PT10_PREFIX_BLOCK");
      if (e == nullptr || e[0] == '\0') return 16u;
      const long v = std::strtol(e, nullptr, 10);
      return v >= 16 ? static_cast<std::uint32_t>(v) : 16u;
    }();
    struct PrefixMeta {
      bool valid = false;
      std::vector<int> tokens;
      std::uint64_t lru = 0;
    };
    std::vector<PrefixMeta> prefix_index(
        prefix_cache_on ? backend_->max_prefix_entries() : 0u);
    std::uint64_t prefix_lru_tick = 0;
    std::vector<bool> slot_busy(max_slots, false);
    auto release_slot = [&](std::uint32_t freed) {
      if (freed < slot_busy.size()) slot_busy[freed] = false;
      try {
        backend_->select_slot(freed);
        backend_->reset();
      } catch (...) {
      }
    };
    std::vector<CbActive> active;
    active.reserve(max_slots);

    for (;;) {
      std::uint64_t n_pref = 0, n_dec = 0, n_mtp = 0;
      for (const auto& item : active) {
        if (item.prefilling) ++n_pref;
        else ++n_dec;
        if (item.use_mtp) ++n_mtp;
      }
      {
        auto& ts = pt10::telemetry::runtime_stats();
        ts.active_prefill.store(n_pref, std::memory_order_relaxed);
        ts.active_decode.store(n_dec, std::memory_order_relaxed);
        ts.active_mtp.store(n_mtp, std::memory_order_relaxed);
        std::lock_guard<std::mutex> qlk(cb_mu_);
        ts.queue_depth.store(cb_queue_.size(), std::memory_order_relaxed);
      }
      // 1. 准入阶段：只要有空闲槽位与待调度请求，立即预填并吐出首 token（消除队头阻塞）
      for (;;) {
        std::shared_ptr<CbJob> next_job;
        {
          std::unique_lock<std::mutex> lk(cb_mu_);
          if (active.empty()) {
            cb_cv_.wait(lk, [&]() { return cb_stop_ || !cb_queue_.empty(); });
            if (cb_stop_ && cb_queue_.empty()) return;
          }
          if (active.size() >= max_slots || cb_queue_.empty()) break;
          next_job = std::move(cb_queue_.front());
          cb_queue_.pop_front();
        }

        // 查找空闲槽位
        std::uint32_t sid = 0;
        while (sid < max_slots && slot_busy[sid]) ++sid;
        slot_busy[sid] = true;

        try {
          CbActive a;
          a.job = next_job;
          a.slot_id = sid;
          const auto& prompt = *next_job->prompt;
          const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt.size());
          const std::uint32_t context = profile_.context_train;
          a.usage.prompt_tokens = prompt_len;
          a.tel.prompt_tokens = prompt_len;
          a.max_new = next_job->params.max_tokens == 0 ? (context - prompt_len)
                                                       : next_job->params.max_tokens;
          a.max_new = std::min(a.max_new, context - prompt_len);
          a.usage.finish_reason = "length";
          for (const auto& sw : next_job->params.stop) {
            if (sw.size() > a.max_stop_len) a.max_stop_len = sw.size();
          }
          const std::uint32_t seed =
              next_job->params.seed != 0 ? next_job->params.seed
                                         : (sampling_seed_ != 0 ? sampling_seed_ : 1234u);
          a.rng.seed(seed);

          if (next_job->cancel_flag != nullptr && next_job->cancel_flag->load()) {
            a.usage.finish_reason = "cancelled";
            a.cancelled = true;
            a.t_prefill = Clock::now();
            cb_finish_active(a);
            slot_busy[sid] = false;
            continue;
          }

          backend_->select_slot(sid);
          backend_->reset();
          a.tp_bytes_start = backend_->tp_exchange_bytes();

          if (const char* me = std::getenv("PT10_GPU_TP_MTP")) {
            if (me[0] == '1' && me[1] == '\0' && backend_->supports_mtp() &&
                next_job->params.greedy() && next_job->params.repetition_penalty == 1.0f) {
              a.use_mtp = true;
              a.mtp_k = 2;
              if (const char* ke = std::getenv("PT10_GPU_TP_MTP_K")) {
                if (ke[0] != '\0') {
                  const long kv = std::strtol(ke, nullptr, 10);
                  if (kv >= 1) a.mtp_k = static_cast<std::uint32_t>(kv > 6 ? 6 : kv);
                }
              }
            }
          }

          if (!a.use_mtp) {
            a.sampler_buf.ensure(profile_.vocab);
            for (int id : prompt) {
              if (id >= 0 && static_cast<std::uint64_t>(id) < profile_.vocab) {
                a.sampler_buf.observe(static_cast<std::uint32_t>(id));
              }
            }
          }
          // 视觉 prompt 的 token ID 对同尺寸不同图片完全相同，禁止命中或写入仅按 token 索引的 prefix cache。
          const bool prompt_has_vision =
              std::find(prompt.begin(), prompt.end(), 248056 /* <|image_pad|> */) != prompt.end();
          const bool allow_prefix_cache = prefix_cache_on && !prompt_has_vision;
          std::uint32_t prefix_hit_len = 0;
          if (allow_prefix_cache && !prefix_index.empty() && prompt_len > prefix_block) {
            int best_id = -1;
            std::size_t best_len = 0;
            for (std::size_t ci = 0; ci < prefix_index.size(); ++ci) {
              const auto& pm = prefix_index[ci];
              if (!pm.valid || pm.tokens.size() >= prompt_len || pm.tokens.size() <= best_len) {
                continue;
              }
              if (std::equal(pm.tokens.begin(), pm.tokens.end(), prompt.begin())) {
                best_id = static_cast<int>(ci);
                best_len = pm.tokens.size();
              }
            }
            if (best_id >= 0) {
              prefix_hit_len = backend_->prefix_restore(static_cast<std::uint32_t>(best_id));
              prefix_index[static_cast<std::size_t>(best_id)].lru = ++prefix_lru_tick;
              a.pos = prefix_hit_len;
              a.prefill_done = prefix_hit_len;
            }
          }
          {
            auto& ts = pt10::telemetry::runtime_stats();
            ts.prompt_tokens_total.fetch_add(prompt_len, std::memory_order_relaxed);
            if (allow_prefix_cache) {
              ts.prefix_lookups.fetch_add(1, std::memory_order_relaxed);
              if (prefix_hit_len > 0) {
                ts.prefix_hits.fetch_add(1, std::memory_order_relaxed);
                ts.prefix_hit_tokens_total.fetch_add(prefix_hit_len, std::memory_order_relaxed);
              }
            }
          }
          const std::uint32_t rem_prompt = prompt_len - prefix_hit_len;
          if (prefill_chunk > 0 && rem_prompt > prefill_chunk) {
            // M22-2 / M25-2 / M26-1 统一 Chunked Prefill（非 MTP 与 MTP 均走同一分块与 Chunk-0 Prefix Cache 路径）：
            // 先预填首块 [prefix_hit_len, prefix_hit_len + prefill_chunk)；
            // 传 &a.logits 保持 TP rank0 与 worker 集合通信协议严格对齐（仅末 token 算 lm_head，开销 <0.5ms）。
            std::vector<int> chunk(prompt.begin() + prefix_hit_len,
                                   prompt.begin() + prefix_hit_len + prefill_chunk);
            backend_->step(chunk, prefix_hit_len, nullptr, &a.logits);
            pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                chunk.size(), std::memory_order_relaxed);
            a.pos = backend_->position();
            a.prefill_done = prefix_hit_len + prefill_chunk;
            a.prefilling = true;
            if (allow_prefix_cache && !prefix_index.empty() && a.prefill_done >= prefix_block &&
                (a.prefill_done % prefix_block) == 0u && a.prefill_done > prefix_hit_len) {
              std::size_t victim = 0;
              for (std::size_t ci = 0; ci < prefix_index.size(); ++ci) {
                if (!prefix_index[ci].valid) {
                  victim = ci;
                  break;
                }
                if (prefix_index[ci].lru < prefix_index[victim].lru) victim = ci;
              }
              backend_->prefix_save(static_cast<std::uint32_t>(victim));
              prefix_index[victim].valid = true;
              prefix_index[victim].tokens.assign(prompt.begin(),
                                                 prompt.begin() + a.prefill_done);
              prefix_index[victim].lru = ++prefix_lru_tick;
            }
          } else {
            const std::uint32_t aligned_cache_len =
                (allow_prefix_cache && !prefix_index.empty() && prompt_len > prefix_block)
                    ? (((prompt_len - 1u) / prefix_block) * prefix_block)
                    : 0u;
            if (aligned_cache_len > prefix_hit_len) {
              std::vector<int> pfx_chunk(prompt.begin() + prefix_hit_len,
                                         prompt.begin() + aligned_cache_len);
              backend_->step(pfx_chunk, prefix_hit_len, nullptr, &a.logits);
              pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                  pfx_chunk.size(), std::memory_order_relaxed);
              a.pos = backend_->position();
              // 选 LRU 槽保存 Exact Block-Aligned Prefix（KV + indexer + GDN + PLE）
              std::size_t victim = 0;
              for (std::size_t ci = 0; ci < prefix_index.size(); ++ci) {
                if (!prefix_index[ci].valid) {
                  victim = ci;
                  break;
                }
                if (prefix_index[ci].lru < prefix_index[victim].lru) victim = ci;
              }
              backend_->prefix_save(static_cast<std::uint32_t>(victim));
              prefix_index[victim].valid = true;
              prefix_index[victim].tokens.assign(prompt.begin(),
                                                 prompt.begin() + aligned_cache_len);
              prefix_index[victim].lru = ++prefix_lru_tick;
              prefix_hit_len = aligned_cache_len;
            }
            std::vector<int> suffix(prompt.begin() + prefix_hit_len, prompt.end());
            if (a.use_mtp) {
              int first_tok = 0;
              const std::uint32_t init_k =
                  a.max_new > 1 ? std::min<std::uint32_t>(a.mtp_k, a.max_new - 1) : 0u;
              backend_->mtp_prefill(suffix, init_k, &first_tok, &a.drafts);
              pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                  suffix.size(), std::memory_order_relaxed);
              a.t_prefill = Clock::now();
              a.usage.prefill_ms =
                  std::max(std::chrono::duration<double, std::milli>(a.t_prefill - next_job->t_start)
                               .count(),
                           1.0e-6);
              a.pos = backend_->position();
              a.cur_token = first_tok;
              cb_emit_token(a, static_cast<std::uint32_t>(first_tok));
            } else {
              backend_->step(suffix, prefix_hit_len, nullptr, &a.logits);
              pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                  suffix.size(), std::memory_order_relaxed);
              a.t_prefill = Clock::now();
              a.usage.prefill_ms =
                  std::max(std::chrono::duration<double, std::milli>(a.t_prefill - next_job->t_start)
                               .count(),
                           1.0e-6);
              a.pos = backend_->position();
              const std::uint32_t tok =
                  sample_token(a.logits, next_job->params, a.sampler_buf, a.rng);
              a.cur_token = static_cast<int>(tok);
              cb_emit_token(a, tok);
            }
          }

          if (a.finished) {
            cb_finish_active(a);
            release_slot(sid);
          } else {
            const bool chunked_admit = a.prefilling;
            active.push_back(std::move(a));
            if (chunked_admit && active.size() > 1) break;
          }
        } catch (...) {
          slot_busy[sid] = false;
          {
            std::lock_guard<std::mutex> jlk(next_job->mu);
            next_job->ex = std::current_exception();
            next_job->done = true;
          }
          next_job->cv.notify_one();
        }
      }

      if (active.empty()) continue;

      // 2. Iteration-level 解码轮询：M21-2 当启用 PT10_CB_BATCH_DECODE=1 且有 >=2 个非 MTP
      // 活跃槽时，合并为一次 B>1 共享权重批解码（读权重 1 次、合并 AllReduce/AllGather）；
      // 其余槽位按单步/MTP 轮询推进并即时流式输出/回收槽位。
      const bool want_batch_decode = []() {
        const char* e = std::getenv("PT10_CB_BATCH_DECODE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
      }();
      bool ran_batch_decode = false;
      if (want_batch_decode && backend_->supports_decode_batch()) {
        std::vector<std::size_t> batch_idx;
        bool all_greedy = true;
        for (std::size_t i = 0; i < active.size(); ++i) {
          if (!active[i].use_mtp && !active[i].prefilling) {
            batch_idx.push_back(i);
            if (!active[i].job->params.greedy() ||
                active[i].job->params.repetition_penalty != 1.0f) {
              all_greedy = false;
            }
          }
        }
        if (batch_idx.size() >= 2) {
          ran_batch_decode = true;
          std::vector<int> sids, toks;
          std::vector<std::uint32_t> poss;
          sids.reserve(batch_idx.size());
          toks.reserve(batch_idx.size());
          poss.reserve(batch_idx.size());
          for (std::size_t idx : batch_idx) {
            sids.push_back(static_cast<int>(active[idx].slot_id));
            toks.push_back(active[idx].cur_token);
            poss.push_back(active[idx].pos);
          }
          std::vector<int> out_toks;
          std::vector<std::vector<float>> out_logits;
          try {
            backend_->decode_batch(sids, toks, poss, all_greedy ? &out_toks : nullptr,
                                   all_greedy ? nullptr : &out_logits);
            for (std::size_t b = 0; b < batch_idx.size(); ++b) {
              auto& a = active[batch_idx[b]];
              a.pos += 1;
              const std::uint32_t tok =
                  all_greedy
                      ? static_cast<std::uint32_t>(out_toks[b])
                      : sample_token(out_logits[b], a.job->params, a.sampler_buf, a.rng);
              a.cur_token = static_cast<int>(tok);
              cb_emit_token(a, tok);
            }
          } catch (...) {
            auto ex = std::current_exception();
            for (std::size_t idx : batch_idx) {
              auto& a = active[idx];
              slot_busy[a.slot_id] = false;
              {
                std::lock_guard<std::mutex> jlk(a.job->mu);
                a.job->ex = ex;
                a.job->done = true;
              }
              a.job->cv.notify_one();
              a.finished = true;
            }
          }
          for (std::size_t i = 0; i < active.size();) {
            if (active[i].finished) {
              const std::uint32_t freed = active[i].slot_id;
              if (slot_busy[freed]) {
                cb_finish_active(active[i]);
                release_slot(freed);
              }
              active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
              ++i;
            }
          }
        }
      }
      // 2b. M23-3：当启用 PT10_CB_BATCH_MTP=1 且有 >=2 个同阶活跃 MTP 槽位时，
      // 合并为单次 M = B * (1 + K) 共享权重验证前向 + 逐槽独立回滚与 blk.40 Graph 草稿。
      const bool want_batch_mtp = []() {
        const char* e = std::getenv("PT10_CB_BATCH_MTP");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
      }();
      std::vector<bool> mtp_batched(active.size(), false);
      if (want_batch_mtp && backend_->supports_mtp() && backend_->supports_decode_batch()) {
        std::vector<std::size_t> mtp_idx;
        std::uint32_t target_nv = 0;
        for (std::size_t i = 0; i < active.size(); ++i) {
          if (active[i].use_mtp && !active[i].prefilling && !active[i].drafts.empty()) {
            const std::uint32_t nv = 1u + static_cast<std::uint32_t>(active[i].drafts.size());
            if (target_nv == 0) target_nv = nv;
            if (nv == target_nv) mtp_idx.push_back(i);
          }
        }
        if (mtp_idx.size() >= 2 && target_nv >= 2) {
          std::vector<int> sids, flat_vtoks;
          std::vector<std::uint32_t> poss, next_ks;
          sids.reserve(mtp_idx.size());
          poss.reserve(mtp_idx.size());
          next_ks.reserve(mtp_idx.size());
          flat_vtoks.reserve(mtp_idx.size() * target_nv);
          for (std::size_t idx : mtp_idx) {
            const auto& a = active[idx];
            sids.push_back(static_cast<int>(a.slot_id));
            poss.push_back(a.pos);
            const std::uint32_t rem = a.max_new > a.completion ? (a.max_new - a.completion) : 0u;
            const std::uint32_t nk = rem > 1 ? std::min<std::uint32_t>(a.mtp_k, rem - 1) : 0u;
            next_ks.push_back(nk);
            flat_vtoks.push_back(a.cur_token);
            for (int d : a.drafts) flat_vtoks.push_back(d);
            mtp_batched[idx] = true;
          }
          std::vector<std::vector<int>> out_toks, out_drafts;
          std::vector<std::uint32_t> out_acc;
          try {
            backend_->mtp_batch_step(sids, flat_vtoks, poss, target_nv, next_ks, &out_toks,
                                     &out_drafts, &out_acc);
            for (std::size_t b = 0; b < mtp_idx.size(); ++b) {
              auto& a = active[mtp_idx[b]];
              {
                auto& ts = pt10::telemetry::runtime_stats();
                ts.mtp_rounds.fetch_add(1, std::memory_order_relaxed);
                ts.mtp_drafted.fetch_add(target_nv > 1 ? (target_nv - 1) : 0u, std::memory_order_relaxed);
                ts.mtp_accepted.fetch_add(out_acc[b], std::memory_order_relaxed);
              }
              a.pos += out_acc[b] + 1u;
              for (int ot : out_toks[b]) {
                a.cur_token = ot;
                if (!cb_emit_token(a, static_cast<std::uint32_t>(ot))) break;
              }
              a.drafts = std::move(out_drafts[b]);
            }
          } catch (...) {
            auto ex = std::current_exception();
            for (std::size_t idx : mtp_idx) {
              auto& a = active[idx];
              slot_busy[a.slot_id] = false;
              {
                std::lock_guard<std::mutex> jlk(a.job->mu);
                a.job->ex = ex;
                a.job->done = true;
              }
              a.job->cv.notify_one();
              a.finished = true;
            }
          }
          for (std::size_t i = 0; i < active.size();) {
            if (active[i].finished) {
              const std::uint32_t freed = active[i].slot_id;
              if (slot_busy[freed]) {
                cb_finish_active(active[i]);
                release_slot(freed);
              }
              active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
              mtp_batched.erase(mtp_batched.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
              ++i;
            }
          }
        }
      }
      for (std::size_t i = 0; i < active.size();) {
        auto& a = active[i];
        if (a.prefilling || (ran_batch_decode && !a.use_mtp) || mtp_batched[i]) {
          ++i;
          continue;
        }
        try {
          backend_->select_slot(a.slot_id);
          if (a.use_mtp) {
            std::vector<int> vtoks;
            vtoks.reserve(1 + a.drafts.size());
            vtoks.push_back(a.cur_token);
            for (int d : a.drafts) vtoks.push_back(d);
            const std::uint32_t rem = a.max_new > a.completion ? (a.max_new - a.completion) : 0u;
            const std::uint32_t next_k =
                rem > 1 ? std::min<std::uint32_t>(a.mtp_k, rem - 1) : 0u;
            std::vector<int> out_toks;
            std::vector<int> next_drafts;
            std::uint32_t accepted = 0;
            backend_->mtp_step(vtoks, a.pos, next_k, &out_toks, &next_drafts, &accepted,
                               nullptr, nullptr, nullptr);
            {
              auto& ts = pt10::telemetry::runtime_stats();
              ts.mtp_rounds.fetch_add(1, std::memory_order_relaxed);
              ts.mtp_drafted.fetch_add(vtoks.size() > 1 ? (vtoks.size() - 1) : 0u, std::memory_order_relaxed);
              ts.mtp_accepted.fetch_add(accepted, std::memory_order_relaxed);
            }
            a.pos = backend_->position();
            for (int ot : out_toks) {
              a.cur_token = ot;
              if (!cb_emit_token(a, static_cast<std::uint32_t>(ot))) break;
            }
            a.drafts = std::move(next_drafts);
          } else {
            backend_->step({a.cur_token}, a.pos, nullptr, &a.logits);
            a.pos = backend_->position();
            const std::uint32_t tok =
                sample_token(a.logits, a.job->params, a.sampler_buf, a.rng);
            a.cur_token = static_cast<int>(tok);
            cb_emit_token(a, tok);
          }

          if (a.finished) {
            const std::uint32_t freed = a.slot_id;
            cb_finish_active(a);
            release_slot(freed);
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
          } else {
            ++i;
          }
        } catch (...) {
          const std::uint32_t freed = a.slot_id;
          auto j = a.job;
          slot_busy[freed] = false;
          active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
          {
            std::lock_guard<std::mutex> jlk(j->mu);
            j->ex = std::current_exception();
            j->done = true;
          }
          j->cv.notify_one();
        }
      }

      // 3. M22-2 Chunked Prefill 推进：存在活跃解码槽时每 decode_rounds_per_prefill 轮推进 1 块，
      // 避免长提示预填把活跃解码流饿死（对齐 ninfer-t10 --decode-rounds-per-prefill）。
      bool has_active_decode = false;
      bool has_active_prefill = false;
      for (const auto& item : active) {
        if (item.prefilling) has_active_prefill = true;
        else has_active_decode = true;
      }
      if (has_active_decode) ++decode_rounds_since_prefill;
      const bool allow_prefill_step =
          prefill_chunk > 0 && has_active_prefill &&
          (!has_active_decode || decode_rounds_since_prefill >= decode_rounds_per_prefill);
      if (allow_prefill_step) {
        decode_rounds_since_prefill = 0;
        for (std::size_t i = 0; i < active.size(); ++i) {
          auto& a = active[i];
          if (!a.prefilling) continue;
          try {
            if (a.job->cancel_flag != nullptr && a.job->cancel_flag->load()) {
              a.usage.finish_reason = "cancelled";
              a.cancelled = true;
              a.prefilling = false;
              a.t_prefill = Clock::now();
              const std::uint32_t freed = a.slot_id;
              cb_finish_active(a);
              release_slot(freed);
              active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
              break;
            }
            const auto& prompt = *a.job->prompt;
            const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt.size());
            const std::uint32_t end =
                std::min<std::uint32_t>(prompt_len, a.prefill_done + prefill_chunk);
            const bool is_last = (end >= prompt_len);
            std::vector<int> chunk(prompt.begin() + a.prefill_done, prompt.begin() + end);
            backend_->select_slot(a.slot_id);
            if (is_last && a.use_mtp) {
              int first_tok = 0;
              const std::uint32_t init_k =
                  a.max_new > 1 ? std::min<std::uint32_t>(a.mtp_k, a.max_new - 1) : 0u;
              backend_->mtp_prefill(chunk, init_k, &first_tok, &a.drafts);
              pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                  chunk.size(), std::memory_order_relaxed);
              a.pos = backend_->position();
              a.prefill_done = end;
              a.prefilling = false;
              a.t_prefill = Clock::now();
              a.usage.prefill_ms =
                  std::max(std::chrono::duration<double, std::milli>(a.t_prefill - a.job->t_start)
                               .count(),
                           1.0e-6);
              a.cur_token = first_tok;
              cb_emit_token(a, static_cast<std::uint32_t>(first_tok));
              if (a.finished) {
                const std::uint32_t freed = a.slot_id;
                cb_finish_active(a);
                release_slot(freed);
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
              }
            } else {
              backend_->step(chunk, a.pos, nullptr, &a.logits);
              pt10::telemetry::runtime_stats().prefill_tokens_total.fetch_add(
                  chunk.size(), std::memory_order_relaxed);
              a.pos = backend_->position();
              a.prefill_done = end;
              if (is_last) {
                a.prefilling = false;
                a.t_prefill = Clock::now();
                a.usage.prefill_ms =
                    std::max(std::chrono::duration<double, std::milli>(a.t_prefill - a.job->t_start)
                                 .count(),
                             1.0e-6);
                const std::uint32_t tok =
                    sample_token(a.logits, a.job->params, a.sampler_buf, a.rng);
                a.cur_token = static_cast<int>(tok);
                cb_emit_token(a, tok);
                if (a.finished) {
                  const std::uint32_t freed = a.slot_id;
                  cb_finish_active(a);
                  release_slot(freed);
                  active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                }
              }
            }
          } catch (...) {
            const std::uint32_t freed = a.slot_id;
            auto j = a.job;
            slot_busy[freed] = false;
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
            {
              std::lock_guard<std::mutex> jlk(j->mu);
              j->ex = std::current_exception();
              j->done = true;
            }
            j->cv.notify_one();
          }
          break;
        }
      }
    }
  }

  std::string generate_continuous_batch(const std::vector<int>& prompt_tokens,
                                        const SamplingParams& params, const TokenSink& sink,
                                        std::atomic<bool>* cancel_flag) {
    if (prompt_tokens.empty()) {
      throw Error(Error::Code::InvalidArgument, "engine: generate called with empty prompt");
    }
    if (prompt_tokens.size() > profile_.context_train) {
      throw Error(Error::Code::Capacity, "engine: prompt exceeds context",
                  std::to_string(prompt_tokens.size()) + " > " +
                      std::to_string(profile_.context_train));
    }
    auto job = std::make_shared<CbJob>();
    job->prompt = &prompt_tokens;
    job->params = params;
    job->sink = sink;
    job->cancel_flag = cancel_flag;
    job->t_start = Clock::now();
    {
      std::lock_guard<std::mutex> lk(cb_mu_);
      if (!cb_started_) {
        cb_started_ = true;
        cb_thread_ = std::thread([this]() { cb_loop(); });
      }
      cb_queue_.push_back(job);
    }
    cb_cv_.notify_one();
    std::unique_lock<std::mutex> jlk(job->mu);
    job->cv.wait(jlk, [&]() { return job->done; });
    if (job->ex) std::rethrow_exception(job->ex);
    return std::move(job->result);
  }

  arch::Profile profile_;
  std::string model_name_;
  std::string topology_;
  std::uint32_t max_concurrency_ = 1;
  std::unique_ptr<ForwardRunner> backend_;
  const Tokenizer* tokenizer_ = nullptr;
  std::uint32_t sampling_seed_ = 0;
  std::vector<DeviceInfo> devices_;
  mutable std::mutex generate_mu_;  ///< 串行化 generate() 与 last_usage()/last_telemetry() 读
  Usage last_usage_;
  RequestTelemetry last_telemetry_;
  std::mutex cb_mu_;
  std::condition_variable cb_cv_;
  std::deque<std::shared_ptr<CbJob>> cb_queue_;
  bool cb_started_ = false;
  bool cb_stop_ = false;
  std::thread cb_thread_;
};

#ifdef PT10_ENGINE_HAS_TP
/// 多 rank TP 真实引擎构造：fork(N-1) worker 子进程（先于任何 CUDA 初始化），
/// rank0 本进程打开自己的 GgufWeightTable + 建 RankRuntime/TpGpuRunner 并起服务。
std::unique_ptr<Engine> create_tp_engine(RealEngineOptions opts, const parallel::Topology& topo) {
  std::error_code ec;
  if (!std::filesystem::exists(opts.model_path, ec)) {
    throw Error(Error::Code::Io, "engine: model path not found", opts.model_path);
  }
  static std::atomic<std::uint64_t> key_counter{0};
  const std::string rdzv_key =
      "pt10eng-" + std::to_string(static_cast<long>(::getpid())) + "-" +
      std::to_string(key_counter.fetch_add(1, std::memory_order_relaxed));
  ::setenv("PT10_RDZV_KEY", rdzv_key.c_str(), 1);
  ::setenv("PT10_TP_TIMING", "0", 1);
  ::unsetenv("PT10_FORCE_HOST_STAGING");

  auto group = tp::TpWorkerGroup::spawn(
      topo.n_ranks(), [opts, topo, rdzv_key](std::uint32_t rank, int ctrl_fd) -> int {
        return gpu_worker_main(rank, ctrl_fd, opts, topo, rdzv_key);
      });

  // rank0 自己的权重表：mmap 与 worker 进程共享文件页，各自独立解码/直算。
  auto table = std::make_unique<model::GgufWeightTable>(opts.model_path);
  arch::Profile profile = table->profile();
  if (opts.max_context > 0) profile.context_train = opts.max_context;
  if (profile.context_train == 0) {
    throw Error(Error::Code::Contract, "engine: real profile context_train == 0", opts.model_path);
  }
  if (profile.vocab == 0) {
    throw Error(Error::Code::Contract, "engine: real profile vocab == 0", opts.model_path);
  }

  // 设备探测必须在 fork 之后（会初始化 CUDA）；按拓扑 device_ids 顺序填 Info.devices。
  const std::vector<DeviceInfo> all_devices = probe_devices();
  std::vector<DeviceInfo> selected;
  selected.reserve(topo.n_ranks());
  for (std::uint32_t r = 0; r < topo.n_ranks(); ++r) {
    const int want = topo.device_ids[r];
    const DeviceInfo* found = nullptr;
    for (const auto& d : all_devices) {
      if (d.id == want) {
        found = &d;
        break;
      }
    }
    if (found == nullptr) {
      throw Error(Error::Code::InvalidArgument, "engine: topology requests a non-visible device",
                  "device " + std::to_string(want) + ", visible count " +
                      std::to_string(all_devices.size()));
    }
    selected.push_back(*found);
  }

  const std::string model_name = opts.model_name.empty() ? profile.model_name : opts.model_name;
  auto runner = std::make_unique<TpGpuRunner>(profile, std::move(table), topo, std::move(group));
  return std::make_unique<ReferenceEngine>(
      profile, model_name, parallel::to_string(topo), opts.max_concurrency, std::move(runner),
      opts.tokenizer, opts.sampling_seed, std::move(selected));
}
#endif  // PT10_ENGINE_HAS_TP

/// 未设置 CUDA_VISIBLE_DEVICES 时用 /dev/nvidiaN 节点数做 fork 前设备上限预检（读不到
/// 返回 0 = 不做限制，仍由 fork 后 probe_devices()/RankRuntime 兜底）。
/// PT10_ENGINE_DEV_DIR 可覆盖扫描目录（测试/诊断）。
std::uint32_t count_nvidia_device_nodes() {
  const char* env_dir = std::getenv("PT10_ENGINE_DEV_DIR");
  const std::string dir = (env_dir != nullptr && env_dir[0] != '\0') ? std::string(env_dir) : "/dev";
  std::error_code ec;
  std::uint32_t count = 0;
  for (auto it = std::filesystem::directory_iterator(dir, ec);
       !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
    const std::string name = it->path().filename().string();
    if (name.size() <= 6 || name.compare(0, 6, "nvidia") != 0) continue;
    bool digits = true;
    for (std::size_t i = 6; i < name.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
        digits = false;
        break;
      }
    }
    if (digits) ++count;
  }
  return count;
}

}  // namespace

std::uint32_t visible_device_count_from_env() {
  const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  if (cvd == nullptr || cvd[0] == '\0') return 0;
  std::uint32_t n = 0;
  bool in_item = false;
  for (const char* p = cvd; *p != '\0'; ++p) {
    if (*p == ',') {
      if (in_item) {
        ++n;
        in_item = false;
      }
    } else if (*p != ' ') {
      in_item = true;
    }
  }
  if (in_item) ++n;
  return n;
}

/// 解析 TopologyHandle::spec（空 = 单卡单进程）。只接受 pp==1 且 tp∈{2,4}。
std::optional<parallel::Topology> parse_engine_topology(const TopologyHandle& handle) {
  if (handle.spec.empty()) return std::nullopt;
  // 先不带设备数校验解析，保证不支持的 pp/tp 度优先报 Unsupported；再按可见设备数校验。
  parallel::Topology t = parallel::parse_topology(handle.spec, 0);
  if (t.pp != 1) {
    throw Error(Error::Code::Unsupported,
                "engine: pipeline parallelism (pp != 1) is not supported by Engine TP",
                handle.spec);
  }
  if (t.tp != 2 && t.tp != 4) {
    throw Error(Error::Code::Unsupported,
                "engine: unsupported tp degree (only tp2 / tp4 are supported)", handle.spec);
  }
  const std::uint32_t n_visible_env = visible_device_count_from_env();
  std::uint32_t n_visible = n_visible_env;
  if (n_visible == 0) {
    // 未设置/空 CUDA_VISIBLE_DEVICES：读 /dev/nvidiaN 做 fork 前上限预检；读不到则保持 0 跳过。
    n_visible = count_nvidia_device_nodes();
  }
  if (n_visible > 0) {
    t = parallel::parse_topology(handle.spec, n_visible);
  }
  t.rendezvous = "ipc";
  return t;
}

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
                                           "cpu-reference", opts.max_concurrency, std::move(backend),
                                           opts.tokenizer, opts.sampling_seed);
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
  if (opts.tp_topology.has_value()) {
    if (opts.dry_run) {
      // dry_run 不 fork、不做 CUDA 初始化：只打开 bundle 报结构/拓扑。
      auto table = std::make_unique<model::GgufWeightTable>(opts.model_path);
      arch::Profile profile = table->profile();
      if (opts.max_context > 0) profile.context_train = opts.max_context;
      if (profile.context_train == 0) {
        throw Error(Error::Code::Contract, "engine: real profile context_train == 0",
                    opts.model_path);
      }
      if (profile.vocab == 0) {
        throw Error(Error::Code::Contract, "engine: real profile vocab == 0", opts.model_path);
      }
      const std::string model_name =
          opts.model_name.empty() ? profile.model_name : opts.model_name;
      return std::make_unique<ReferenceEngine>(
          std::move(profile), model_name, parallel::to_string(*opts.tp_topology),
          opts.max_concurrency, nullptr, opts.tokenizer, opts.sampling_seed);
    }
    if (opts.backend == RealBackend::kCpu) {
      throw Error(Error::Code::Unsupported,
                  "engine: multi-rank TP topology requires GPU forward "
                  "(PT10_ENGINE_BACKEND=cpu is unsupported with a non-empty topology)",
                  opts.model_path);
    }
#ifdef PT10_ENGINE_HAS_TP
    const parallel::Topology topo = *opts.tp_topology;
    return create_tp_engine(std::move(opts), topo);
#else
    throw Error(Error::Code::Unsupported,
                "engine: multi-rank TP forward not built in (requires GPU model + parallel)",
                opts.model_path);
#endif
  }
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
  // 空 spec = 现有单进程/单卡路径；非空则解析为 tp2/tp4（pp!=1 抛 Unsupported）。
  const std::optional<parallel::Topology> parsed_tp = engine::parse_engine_topology(topo);
  static constexpr const char* kSyntheticPrefix = "synthetic:";
  const std::string& path = cfg.model_path;
  if (path.rfind(kSyntheticPrefix, 0) == 0) {
    if (parsed_tp.has_value()) {
      throw Error(Error::Code::Unsupported,
                  "engine: multi-rank TP topology requires a real bundle with GPU forward",
                  topo.spec);
    }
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
    opts.max_concurrency = cfg.max_concurrency;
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
  opts.tp_topology = parsed_tp;
  return engine::create_real_engine(std::move(opts));
}

}  // namespace pt10
