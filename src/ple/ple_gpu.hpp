// SPDX-License-Identifier: Apache-2.0
// PLE GPU 基础模块（阶段 A；owner: worker-ple，M4-3 T-9）。
//
// 目的：把 PLE 前向的三个构建块做成设备驻留、自包含、可被下一阶段 gpu_forward_fast.cu
// 直接调用的独立模块（本阶段不改 src/model/**）：
//   1) n-gram 查表：row id 在 host 计算（推进 PleNgramContext）→ 从 PleTable mmap 只读取
//      选中行的原始 Q8_0 字节直传 device → kernel 解码为 F32 emb 留在 device（head-slowest
//      布局，与 ple_ngram_embed_cpu 逐项一致；20 GiB 表不整表 decode、不整表上传）；
//   2) key/value projection：ple_key [streams*hidden, embed_dim]、ple_value
//      [hidden, embed_dim]，行主；device 权重可为 F32 / BF16 / F16（kernel 内直接解码，
//      不要求预先转 F32）；
//   3) PLE block 注入设备版：groupnorm key/query（unit_offset=true → gamma = 1 + w）、
//      signed-sqrt gate、G = gate * value、norm_conv groupnorm、depthwise dilated causal
//      conv + SiLU、stack += G + conv、history 推进；history 常驻 device，支持多 token 递归与
//      reset；语义与 ple_inject_cpu / ple_block_cpu 逐项对齐（见 ple_forward.hpp 头注）。
//
// 数值语义来源（全部沿用 ple_forward.hpp 头部 provenance，不自行发明）：
//   ninfer-t10 include/ninfer/ops/ple_inject.h:19-37、src/ops/ple_inject/ple_inject.cu:59-158、
//   src/models/qwen4_exp/ngram_hash.cpp:135-181、ngram_rows.cu:150-176。
//
// 布局/所有权/生命周期（接入约定）：
//   * 权重指针全部是 **device 指针**，由调用方持有并保证生命周期覆盖 injector 使用期；
//     PleGpuWeightBuffer 是可选的一次性上传帮手（host 原始字节 → device，保留 dtype）。
//   * 真实 bundle 张量形状/ dtype（docs/BUNDLE-QWEN4.md:129-134）：
//       blk.1.ple_key.weight        BF16 [out=8192, in=2048]  = [streams*hidden, embed_dim]
//       blk.1.ple_value.weight      BF16 [out=2048, in=2048]  = [hidden, embed_dim]
//       blk.1.ple_norm_{key,query,conv}.weight F32 [8192]     = [streams*hidden]
//       blk.1.ple_conv1d.weight     F16  [channels=8192, taps=4]（内存即 [ch][tap]，oldest first）
//     GGUF 的 dims[0] 为行内元素数，与行主 [rows, cols] 视图一致；conv 的 taps 是行内维。
//   * 激活：dev_stack [streams*hidden]（stream-major，与 HC 残差栈一致）、dev_emb
//     [embed_dim]（head-slowest），都是 device 指针，原地更新 stack。
//   * history：[history_len=(taps-1)*dilation, streams*hidden] F32，oldest first，序列起点全 0。
//     由 PleGpuInjector 持有 device 缓冲；host 侧可经 set_history_from_host /
//     copy_history_to_host 同步（兼容 GpuModelState 的 host 可见语义）。
//   * 流语义：所有 kernel / cudaMemcpy 都在 legacy default stream（stream 0）上按序执行
//     （与 gpu_forward_fast.cu 的 stream 0 约定一致）。inject_token/inject_tokens 是异步的
//     （只检查 launch 错误，不同步）；lookup_rows_device / upload / download / history
//     同步接口是同步的（返回时数据已就绪）。调用方与其它 stream 0 kernel 混用时无需额外同步。
//   * 错误：所有接口返回 bool；失败时写 err（并保留 last_error()），不抛异常（内部
//     ple_ngram_row_ids 的 Error 转成字符串错误）。
//   * 内存：真实几何（streams=4, hidden=2048, embed_dim=2048, taps=4, dilation=3）下
//     injector 的 device 暂存约 0.4 MiB（4×32 KiB 激活 + 9×8192×4 B history 等），
//     查表每次只暂存选中行（每 token 16 行 × 136 B = 2,176 B；3 token 6,528 B），
//     不整表 decode/上传。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "ple_forward.hpp"

namespace pt10::ple::gpu {

/// 权重 dtype（device kernel 内直接解码；与 GGUF 原始 dtype 同名）。
enum class PleGpuDType : std::uint8_t {
  F32 = 0,
  BF16 = 1,
  F16 = 2,
};

/// 一个权重张量的视图（指针 + dtype）。在 PleGpuWeights 中必须是 device 指针；
/// 在 PleGpuWeightsSource / PleGpuWeightBuffer::upload 中必须是 host 指针。
struct PleGpuTensor {
  const void* data = nullptr;
  PleGpuDType dtype = PleGpuDType::F32;
};

/// PLE block 的几何与标量参数（真实值：streams=4, hidden=2048, embed_dim=2048,
/// taps=4, dilation=3, eps=1e-6, unit_offset=true；unit_offset 来自 qwen4exp 默认 true）。
struct PleGpuParams {
  std::uint32_t streams = 4;
  std::uint32_t hidden = 2048;
  std::uint32_t embed_dim = 2048;
  std::uint32_t taps = 4;
  std::uint32_t dilation = 3;
  float eps = 1e-6f;
  bool unit_offset = true;
};

/// 全部行主、连续；device 指针（生命周期由调用方保证）。
struct PleGpuWeights {
  PleGpuTensor key;         ///< [streams*hidden, embed_dim]（ple_key.weight）
  PleGpuTensor value;       ///< [hidden, embed_dim]（ple_value.weight）
  PleGpuTensor norm_key;    ///< [streams*hidden]（ple_norm_key.weight）
  PleGpuTensor norm_query;  ///< [streams*hidden]（ple_norm_query.weight）
  PleGpuTensor norm_conv;   ///< [streams*hidden]（ple_norm_conv.weight）
  PleGpuTensor conv;        ///< [streams*hidden, taps]，每通道 taps 连续、oldest first
};

/// host 侧权重描述（用于 PleGpuWeightBuffer::upload 一次性上传）。
using PleGpuWeightsSource = PleGpuWeights;

/// 设备缓冲 RAII（cudaMalloc / cudaFree，256 B 对齐；默认 stream 同步拷贝）。
class PleGpuBuffer {
 public:
  PleGpuBuffer() = default;
  ~PleGpuBuffer();
  PleGpuBuffer(const PleGpuBuffer&) = delete;
  PleGpuBuffer& operator=(const PleGpuBuffer&) = delete;

  /// 确保容量 ≥ bytes；返回时 data() 是可用的 device 指针（bytes==0 时不分配）。
  bool allocate(std::size_t bytes, std::string& err);
  /// host → device 同步拷贝（bytes ≤ 当前容量）。
  bool upload(const void* host, std::size_t bytes, std::string& err);
  /// device → host 同步拷贝（bytes ≤ 当前容量）。
  bool download(void* host, std::size_t bytes, std::string& err) const;
  void release();
  void* data() const noexcept { return ptr_; }
  std::size_t bytes() const noexcept { return size_; }

 private:
  void* ptr_ = nullptr;
  std::size_t size_ = 0;
};

/// M5-1 additive：独立分配并上传 PLE block 全部权重到 device（保留 dtype 原始字节；不转换），
/// 成功时写 out/device_bytes（调用方负责后续 free_weights_device）。失败时释放已分配并返回 false。
/// 供进程级权重缓存复用（不依赖 PleGpuWeightBuffer 的生命周期）。
bool upload_weights_device(const PleGpuParams& params, const PleGpuWeightsSource& host,
                           PleGpuWeights* out, std::size_t* device_bytes, std::string& err);
/// 释放 upload_weights_device 分配的 6 个 device 张量并把 *w 置空。
void free_weights_device(PleGpuWeights* w);

/// 一次性上传 PLE block 全部权重到 device（保留 dtype 的原始字节；不转换）。
class PleGpuWeightBuffer {
 public:
  PleGpuWeightBuffer() = default;
  ~PleGpuWeightBuffer();
  PleGpuWeightBuffer(const PleGpuWeightBuffer&) = delete;
  PleGpuWeightBuffer& operator=(const PleGpuWeightBuffer&) = delete;

  /// host 权重 → device（每个张量独立 cudaMalloc+memcpy；失败时已分配的全部释放）。
  bool upload(const PleGpuParams& params, const PleGpuWeightsSource& host, std::string& err);
  void release();
  /// 上传后的 device 视图（未上传时全 null）。
  PleGpuWeights view() const noexcept;
  /// 已占用的 device 字节数。
  std::size_t device_bytes() const noexcept { return device_bytes_; }

 private:
  PleGpuParams params_{};
  PleGpuWeights weights_{};
  std::size_t device_bytes_ = 0;
};

/// ---------------------------------------------------------------------------
/// 1) 查表：选中行原始 Q8_0 字节 H2D → device 解码成 F32（不整表 decode）
/// ---------------------------------------------------------------------------

/// 把 n 个行的 Q8_0 原始字节（只读 table.host_base() + row_id*entry_bytes）暂存上传到
/// device 并解码到 dev_out [n, columns]（F32，device 指针）。dev_out 的行顺序与 row_ids 相同。
/// 同步：返回前已完成（dev_out 可直接被同 stream 的下一个 kernel 消费）。
/// 校验 table.valid()、Q8_0 几何（columns%32==0 且 entry_bytes==(columns/32)*34）、
/// 所有 row id 在 [0, rows()) 内、指针非空；失败返回 false 并写 err。
bool lookup_rows_device(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                        float* dev_out, std::string& err);

/// 同上，但直接接受表字节视图（M4-5 additive：真实 bundle 的 PLE 表经
/// `GgufWeightTable::raw_view("per_layer_token_embd.weight")` 的 mmap 字节访问，无需构造
/// PleTable 文件解析）。host_base 必须是 host/mmap 可读指针；只读取选中行的 entry_bytes，
/// 不整表 decode。校验几何（cols%32==0、entry_bytes==(cols/32)*34）、行号范围与指针。
bool lookup_rows_raw_device(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                            std::size_t entry_bytes, const std::uint64_t* row_ids,
                            std::size_t n, float* dev_out, std::string& err);

/// M5-1 additive：常驻 staging 的批量异步查表（替代每 token 临时 cudaMalloc/cudaMemcpy/
/// cudaStreamSynchronize/cudaFree）。进程级常驻 pinned host gather 缓冲 + device staging 缓冲
/// （按需增长、不按调用释放）：把 n 行 Q8_0 原始字节 gather 到 pinned 缓冲后一次
/// cudaMemcpyAsync H2D，再 launch decode kernel；**不 cudaStreamSynchronize**。返回时只保证
/// launch 无错，dev_out 在 default stream (0) 上与后续 kernel 按序可见（调用方负责最终同步）。
/// 同一进程内顺序复用安全：若上一次异步 H2D 尚未完成，复用 pinned/device staging 前会等待
/// 对应 event；设备切换时自动释放重建。校验几何/行号/指针与同步版本一致。
bool lookup_rows_raw_device_async(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                                  std::size_t entry_bytes, const std::uint64_t* row_ids,
                                  std::size_t n, float* dev_out, std::string& err);

/// staging 诊断计数（M5-1；测试/PT10_GPU_STATS 证据：常驻复用、无每 token 重分配）。
struct PleGpuStagingStats {
  std::uint64_t async_calls = 0;  ///< 异步查表调用次数
  std::uint64_t sync_calls = 0;   ///< 同步查表调用次数（旧同步 API）
  std::uint64_t grow_count = 0;   ///< staging 缓冲分配/扩容次数
  std::uint64_t wait_count = 0;   ///< 复用前等待上一次 H2D event 的次数
  std::size_t stage_bytes = 0;    ///< 当前 device staging 容量（字节）
};
PleGpuStagingStats ple_gpu_staging_stats();
void ple_gpu_staging_stats_reset();

/// 设备端 n-gram 查表：row id 在 host 用 ple_ngram_row_ids 计算并推进 context（EOS 截断
/// 语义与 CPU 完全一致），再从表里只取选中行解码到 dev_out（device）。
/// 输出布局与 ple_ngram_embed_cpu 相同：dev_out [n_tokens, embed_dim]，head-slowest
/// （emb[t] 的 head h 占 [h*columns, (h+1)*columns)）。同步返回。
/// context 只在成功时推进（失败保持原值）。table/constants/指针非法或 token 越界 → false + err。
bool ngram_embed_device(const PleTable& table, const PleNgramConstants& constants,
                        const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                        std::uint32_t vocab_size, PleNgramContext& context, float* dev_out,
                        std::string& err);

/// 同上，直接接受表字节视图（M4-5 additive，对应 lookup_rows_raw_device）。
bool ngram_embed_raw_device(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                            std::size_t entry_bytes, const PleNgramConstants& constants,
                            const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                            std::uint32_t vocab_size, PleNgramContext& context, float* dev_out,
                            std::string& err);

/// ---------------------------------------------------------------------------
/// 2)+3) 投影 + PLE block 注入（device 常驻；支持 token 递归与 reset）
/// ---------------------------------------------------------------------------

/// PLE block 设备执行器：持有 device 暂存（投影输出/groupnorm/归一化 G/gates/history/emb）
/// 与历史状态。非线程安全；同一 injector 内的调用按顺序在 default stream 上执行。
/// 生命周期：configure() 后可用；release()/析构释放全部 device 缓冲。权重指针由调用方持有。
class PleGpuInjector {
 public:
  PleGpuInjector();
  ~PleGpuInjector();
  PleGpuInjector(const PleGpuInjector&) = delete;
  PleGpuInjector& operator=(const PleGpuInjector&) = delete;

  /// 校验参数与权重指针、分配暂存并清零 history。可重复调用（重新配置）。
  bool configure(const PleGpuParams& params, const PleGpuWeights& weights, std::string& err);
  void release();
  bool configured() const noexcept { return configured_; }
  const PleGpuParams& params() const noexcept { return params_; }

  /// history 元素数 = (taps-1)*dilation * streams*hidden（taps==1 时为 0）。
  std::size_t history_floats() const noexcept;
  /// device history 指针（taps==1 或未配置时可能为 nullptr）。
  const float* device_history() const noexcept { return history_; }
  /// 零点清零 device history（每序列 reset / sequence_start 时调用）。
  bool reset_history(std::string& err);
  /// host history → device（元素数必须 == history_floats()；同步）。
  bool set_history_from_host(const float* host_history, std::string& err);
  /// device history → host（同步）。
  bool copy_history_to_host(float* host_history, std::string& err) const;

  /// 单 token：dev_stack [streams*hidden] 原地更新；dev_emb [embed_dim] 只读；
  /// history 推进一个位置。异步（仅检查 launch 错误）。
  bool inject_token(float* dev_stack, const float* dev_emb, std::string& err);

  /// 多 token 顺序递归：第 t 个 token 用 dev_stacks + t*stack_stride_floats 作 stack、
  /// dev_embs + t*emb_stride_floats 作 emb（stride 以 float 为单位，≥ width / ≥ embed_dim），
  /// history 在 token 间连续推进。异步（仅检查 launch 错误）。
  bool inject_tokens(float* dev_stacks, std::size_t stack_stride_floats, const float* dev_embs,
                     std::size_t emb_stride_floats, std::size_t n_tokens, std::string& err);

  /// M18-3：多 token 批处理注入（指针数组版，适用于预填）：
  /// dev_stacks_ptrs 为 device 端 float* 数组（长度 n_tokens，每项指向 [width] 残差栈），
  /// dev_embs 为连续 [n_tokens, embed_dim] device 指针。
  /// 用 cuBLAS SGEMM 批量完成 key/value 投影，并并行化 groupnorm/gate/conv 与 history 更新，
  /// 语义与逐 token 调用 inject_token 等价。
  bool inject_batch_ptrs(float* const* dev_stacks_ptrs, const float* dev_embs,
                         std::size_t n_tokens, std::string& err);

  /// 组合便利：单 token 走 n-gram 查表（table/constants/context，embed_dim 必须等于
  /// constants.heads()*table.columns()）→ device emb（内部暂存）→ 注入 dev_stack。
  /// context 只在查表/注入成功路径推进（失败保持原值）。查表是同步的，注入是异步的。
  bool inject_token_ngram(const PleTable& table, const PleNgramConstants& constants,
                          std::int32_t token, std::int32_t eos, std::uint32_t vocab_size,
                          PleNgramContext& context, float* dev_stack, std::string& err);

  /// 最近一次失败的错误文本（成功路径不清空上一次失败文本；每次调用先清）。
  const std::string& last_error() const noexcept { return last_error_; }

  /// 内部 device emb 暂存（embed_dim 个 float），供调用方直接复用查表输出。
  float* device_emb_scratch() noexcept { return emb_scratch_; }

 private:
  bool inject_token_impl(float* dev_stack, const float* dev_emb, std::string& err);
  bool fail(std::string& err, const std::string& msg);
  void free_scratch();

  PleGpuParams params_{};
  PleGpuWeights weights_{};
  bool configured_ = false;
  std::string last_error_;
  float* key_raw_ = nullptr;
  float* value_raw_ = nullptr;
  float* k_ = nullptr;
  float* q_ = nullptr;
  float* normalized_ = nullptr;
  float* gates_ = nullptr;
  float* vms_ = nullptr;
  float* history_ = nullptr;
  float* emb_scratch_ = nullptr;
  std::size_t history_len_ = 0;  ///< (taps-1)*dilation（history 行数）
};

}  // namespace pt10::ple::gpu
