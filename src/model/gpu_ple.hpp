// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_ple.hpp — M4-5 PLE 接入 GPU fast 前向的内部运行时（owner: worker-ple）。
//
// 设计（看板 T-14；M5-1 / T-16 扩展）：
//   * 单卡 fast（gpu_forward_fast.cu）与多 rank TP（gpu_forward_tp_fast.cu，各 rank replicated、
//     无新增集合通信）共用本运行时。
//   * 开关：环境变量 PT10_GPU_PLE=1 启用（默认关；PLE 会改变 logits，故 opt-in 以保既有
//     golden 与 Engine TP e2e）。启用条件：profile.has_ple() 且存在 layer_has_ple 层
//     （真实 [1] → blk.1 在 attention HC read 之前向 4 流残差栈注入）。
//   * M5-1 权重冷/热缓存与原 dtype 上传不变；40.2 MB/层进进程级 256 MiB 预算权重缓存（键=
//     device+权重表+张量地址/字节/几何/dtype/内容抽样摘要），第二次调用命中并计入
//     weight_hits/bytes_saved；预算不足回退当次 PleGpuWeightBuffer。
//   * M5-1 查表：layer 内一次批量 gather n_tokens×heads 行（真实 prefill 6,528 B）到常驻
//     pinned/device staging（PleGpuRowStaging）+ 一次 async H2D + decode kernel，token 循环消费
//     （去每 token cudaMalloc/cudaMemcpy/sync/cudaFree）。
//   * 权重：GgufWeightTable::raw_view 取 mmap 原始字节（ple_key/ple_value BF16、norm F32、
//     ple_conv1d F16），经 src/ple/ple_gpu 的 PleGpuWeightBuffer 原 dtype 上传（kernel 内解码，
//     不转 F32 层缓存）；通用 WeightTable（合成测试）走 find() 的 F32 矩阵上传。
//   * PLE 表：真实 bundle 的 per_layer_token_embd.weight（Q8_0 [128,160003584]，20.27 GiB）
//     经 GgufWeightTable::raw_view 得到 mmap 字节视图，只读取选中行的 136 B 字节到 device
//     解码（不整表 decode/上传）；非 GgufWeightTable 的合成路径可用环境变量
//     PT10_GPU_PLE_GGUF 指向小合成表文件（PleTable::open_mmap）。
//   * 状态：GpuModelState::ple additive 字段（每 PLE 层 ngram_previous + history），跨调用持久；
//     pos_base==0 或 st.ple.initialized==false 时按 sequence_start(constants, eos) + 全零
//     history 重新开始。begin() 只读 st，commit_to_state() 才把新状态写回 st（异常/失败时
//     host 状态保持不变，position 也不推进）。
//   * 语义常量：taps = profile.ple.conv_kernel（真实 4）；dilation = 3、eps = 1e-6、
//     unit_offset = true（qwen4exp PLE，历史长度 (taps-1)*dilation = 9，与阶段 A/真实常量
//     一致）；n-gram 常量由 ple_qwen4exp_ngram_constants(vocab, ngram_size, heads_per_ngram,
//     ple_layer_index) 派生（heads_per_ngram 从 key 权重列数 / 表列数 /(ngram_size-1) 推导，
//     并校验 constants.rows == 表行数）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu_model.hpp"
#include "ple_gpu.hpp"

namespace pt10::arch {
struct Profile;
}

namespace pt10::ple {
class PleTable;
}

namespace pt10::model {

/// PT10_GPU_PLE 是否启用（未设/空/"0" 为关；其余非空值视为开，文档口径 =1）。
bool gpu_ple_env_enabled();

/// M5-1：进程级 PLE 权重缓存诊断（40.2 MB/层，跨 gpu_forward_hc / TP 调用命中）。
struct GpuPleCacheStats {
  std::uint64_t hits = 0;        ///< 缓存命中次数（按层统计，含单卡/TP）
  std::uint64_t misses = 0;      ///< 未命中/上传次数
  std::uint64_t bytes_saved = 0; ///< 命中时免于 H2D 的 host 源字节累计
  std::size_t device_bytes = 0;  ///< 当前缓存占用显存（字节）
  std::size_t budget_bytes = 0;  ///< 缓存显存预算（字节）
};
GpuPleCacheStats gpu_ple_cache_stats();
/// 测试用：只清零 hits/misses/bytes_saved 计数，不清缓存条目。
void gpu_ple_cache_reset_stats();

/// 单卡 fast 前向的 PLE 运行时（每次 gpu_forward_hc 调用 begin → 每 token inject → commit）。
/// 非线程安全；生命周期 = 单次 forward 调用（设备缓冲随对象析构释放）。
class GpuPleRuntime {
 public:
  GpuPleRuntime();
  ~GpuPleRuntime();
  GpuPleRuntime(const GpuPleRuntime&) = delete;
  GpuPleRuntime& operator=(const GpuPleRuntime&) = delete;

  /// 初始化：解析 PLE 层、表视图、权重上传、PleGpuInjector configure、从 st.ple/pos_base
  /// 恢复或重置上下文与 history。失败抛 Error（Contract/Device/Unsupported）。
  void begin(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& table,
             const GpuModelState& st, std::uint32_t pos_base);

  bool active() const noexcept { return !layers_.empty(); }
  bool has_layer(std::uint32_t layer) const noexcept;

  /// 在指定层对一个 token 做 PLE 注入：dev_stack [hc_width] device 指针原地更新；
  /// 推进内部 ngram context 副本（commit_to_state 才提交到 host 状态）。
  void inject_token(std::uint32_t layer, std::int32_t token, float* dev_stack);

  /// M5-1：层内批量查表（一次 host gather n_tokens×heads 行 → 一次异步 H2D → decode）；
  /// 推进内部 ngram context 副本（commit_to_state 才提交）。必须在 token 注入前对该层调用。
  void prepare_layer_tokens(std::uint32_t layer, const int* tokens, std::size_t n_tokens);
  /// M5-1：用 prepare_layer_tokens 已解码的第 token_index 个 emb 注入 dev_stack。
  void inject_token_prepared(std::uint32_t layer, std::size_t token_index, float* dev_stack);
  /// M18-3：批量注入已准备的 n_tokens 个 token（无快照且 n_tokens>=2 时走批处理路径，
  /// 否则自动回退逐 token inject_token_prepared）。
  void inject_batch_prepared(std::uint32_t layer, float* const* dev_stacks_ptrs,
                             float* const* host_stacks_ptrs, std::size_t n_tokens);

  /// finish 成功后调用：把 device history D2H 并写入 st.ple（含 ngram_previous）。
  void commit_to_state(GpuModelState& st);

  /// M16 (Track B): 为前 count 个 token 捕获每步 PLE 状态快照（供 MTP 拒绝回滚使用）。
  void enable_snapshots(std::size_t count) noexcept { snap_count_ = count; }
  void commit_snapshot_to_state(std::size_t snap_idx, GpuModelState& st);

  /// 诊断统计。
  std::size_t weights_device_bytes() const noexcept;
  std::size_t table_bytes_read() const noexcept { return table_bytes_read_; }
  std::size_t history_bytes() const noexcept;
  std::size_t layer_count() const noexcept { return layers_.size(); }
  std::size_t weight_hits() const noexcept { return weight_hits_; }
  std::size_t weight_bytes_saved() const noexcept { return weight_bytes_saved_; }
 private:
  struct Layer {
    std::uint32_t layer = 0;
    std::uint32_t ordinal = 0;  ///< 在 PLE 层列表中的 0-based 位置（ngram hash 用）
    std::uint32_t embed_dim = 0;
    std::uint32_t heads = 0;
    std::size_t hist_len = 0;
    std::size_t history_floats = 0;
    std::int32_t eos = -1;
    std::uint32_t vocab_size = 0;
    pt10::ple::gpu::PleGpuParams params{};
    pt10::ple::PleNgramConstants constants;
    pt10::ple::PleNgramContext context;  ///< 工作副本（逐 token 推进；commit 时提交）
    pt10::ple::gpu::PleGpuInjector injector;
    pt10::ple::gpu::PleGpuWeights weights_view{};  ///< device 权重视图（进程缓存或 fallback）
    std::size_t weights_bytes = 0;                  ///< 本层权重 device 字节
    std::unique_ptr<pt10::ple::gpu::PleGpuWeightBuffer> fallback_weights;  ///< 预算不足时回退
    pt10::ple::gpu::PleGpuBuffer emb_batch;         ///< [n_tokens, embed_dim] device
    std::size_t prepared_tokens = 0;                ///< emb_batch 已准备 token 数
    std::vector<std::vector<std::int32_t>> snap_ngram;
    std::vector<std::vector<float>> snap_history;
  };

  Layer* find_layer(std::uint32_t layer) noexcept;

  std::vector<std::unique_ptr<Layer>> layers_;
  std::size_t snap_count_ = 0;
  std::unique_ptr<pt10::ple::PleTable> owned_table_;
  const void* table_base_ = nullptr;
  std::uint64_t table_rows_ = 0;
  std::uint64_t table_cols_ = 0;
  std::size_t table_entry_bytes_ = 0;
  std::size_t table_bytes_read_ = 0;
  std::uint64_t weight_epoch_ = 0;
  std::size_t weight_hits_ = 0;
  std::size_t weight_bytes_saved_ = 0;
};

}  // namespace pt10::model
