// SPDX-License-Identifier: Apache-2.0
// TP 前向接入层（owner: w-tp；T-3 / M2-3 Phase A）：
//   1) TpWeightProvider / TpWeightView —— 「按 rank 取层内张量分片」的接口；
//   2) tp_allreduce_sum / tp_allgather_rows —— 前向里调用的集合通信入口。
//
// 口径（与 src/parallel/shard_plan.cpp 一致，冻结头 include/pt10/parallel.hpp 不改）：
//   * 维度约定：ne0 = GGUF dims[0] = 每行元素数（列/收缩维），ne1 = GGUF dims[1] = 行数
//     （输出维）；1-D 张量按 rows=1。分片区间一律由 ShardPlan 的 slice 给出，并按真实
//     GGUF 维度硬校验（越界抛 Error{Contract}，不静默截断、不按 hidden=2048 猜）。
//   * 切分语义（见 shard_plan.cpp 文件头）：
//       RowSplit    沿 ne1 行切，本 rank 算局部输出，**不需要** allreduce；
//       ColSplit    沿 ne0 列（收缩维）切，本 rank 算 partial 输出（长度 = ne1 行数），
//                   **需要** tp_allreduce_sum；
//       VocabSplit  token_embd 沿 vocab（ne1）切，lookup 出 partial hidden，**需要**
//                   tp_allreduce_sum（hidden 宽）；
//       Expert      MoE 专家整份持有（expert_ids 分片）；ffn_down_exps 的输出是 partial，
//                   同 token 选中专家跨 rank 时需对 routed 输出做一次 allreduce（hidden 宽）；
//       Replicated  整份复制（norm / router / HC / GDN 融合张量 / 按头切不整除时的 AttnK/V）。
//   * HC（hc_*、output_hc_*）一律 Replicated；残差流跨 rank 复制，不在 allreduce 边界上。
//   * 本接口只描述「某 rank 持有哪些字节 / 哪些张量输出要 allreduce」；data layout 的
//     F32 反量化与 H2D 仍由权重表/模型层负责。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "pt10/parallel.hpp"

namespace pt10::parallel {

/// 张量在本 rank 的持有方式。
enum class TpShardMode : std::uint8_t {
  Replicated = 0,  ///< 整份复制：[0,total_rows) × [0,total_cols)
  RowSplit,        ///< 沿 ne1（行/输出维）切：[rows_begin,rows_end) × 全部列
  ColSplit,        ///< 沿 ne0（列/收缩维）切：全部行 × [cols_begin,cols_end)，输出 partial
  VocabSplit,      ///< token_embd 沿 vocab（ne1）切，lookup 后 partial hidden
  Expert,          ///< MoE 专家整份持有（名字后缀 #e<id>）
};

const char* to_string(TpShardMode m) noexcept;

/// 一个张量在本 rank 的视图。行/列区间以外的字段都是「调用方该做什么」的说明。
struct TpWeightView {
  std::string tensor_name;
  TpShardMode mode = TpShardMode::Replicated;
  bool owned = true;    ///< false = 本 rank 不装载该张量（另一 PP stage 的层 / 别的 rank 的专家）
  bool listed = false;  ///< false = 不在 ShardPlan 表里（PLE / MTP 等未覆盖张量，按整份复制）
  std::uint64_t rows_begin = 0, rows_end = 0;    ///< 本 rank 持有的 ne1 行区间
  std::uint64_t cols_begin = 0, cols_end = 0;    ///< 本 rank 持有的 ne0 列区间
  std::uint64_t total_rows = 0, total_cols = 0;  ///< 传入的真实 GGUF 维度
  /// true = 该张量的输出是 partial，前向里必须紧跟一次 tp_allreduce_sum（长度 = 归约宽度）。
  bool needs_allreduce = false;
  /// 归约元素个数（float32 个数）：ColSplit/VocabSplit/ExpertDown 时为输出行数 = total_rows，
  /// 其余为 0。调用方据此决定 allreduce 缓冲长度。
  std::uint64_t allreduce_floats = 0;
  std::string reason;  ///< 复制/回落原因或未入表说明（诊断用，可为空）
};

/// TP 分片权重提供器。离线可用（只需 ShardPlan + Topology）；TP4 与 2TP+2PP 都支持
/// （2TP+2PP 只做离线 plan/视图，PP 间 send/recv 尚未实现，runtime 走 tp 组内通信）。
class TpWeightProvider {
 public:
  TpWeightProvider(const ShardPlan& plan, const Topology& topo);
  /// 从已 bootstrap 且 attach_profile 过的 RankRuntime 构造。
  explicit TpWeightProvider(const RankRuntime& rt);

  /// 查询一个张量在本 rank 的视图。
  /// tensor_name：GGUF 名（带 "blk.<L>." 前缀；专家张量带 "#e<id>" 后缀）。
  /// ne0_cols / ne1_rows：真实 GGUF dims[0] / dims[1]（1-D 张量 ne1_rows=1）。
  /// 越界或与 ShardPlan 语义冲突抛 Error{Contract}；dims 为 0 抛 Error{InvalidArgument}。
  TpWeightView view(const std::string& tensor_name, std::uint64_t ne0_cols,
                    std::uint64_t ne1_rows) const;

  /// 便捷重载：name = "blk.<layer>." + base_name。
  TpWeightView view_layer(std::uint32_t layer, const std::string& base_name,
                          std::uint64_t ne0_cols, std::uint64_t ne1_rows) const;

  /// 该张量按规则是否属于 TP 切分（不查 plan，仅命名规则；诊断/自测用）。
  static TpShardMode intended_mode(const std::string& base_name) noexcept;

  bool owns_layer(std::uint32_t layer) const noexcept;
  bool owns_expert(std::uint32_t expert_id) const noexcept;
  std::uint32_t tp() const noexcept { return topo_.tp; }
  std::uint32_t tp_rank() const noexcept { return tp_rank_; }
  std::uint32_t pp_stage() const noexcept { return pp_stage_; }
  std::uint32_t n_ranks() const noexcept { return topo_.n_ranks(); }
  const ShardPlan& plan() const noexcept { return plan_; }

 private:
  ShardPlan plan_;
  Topology topo_;
  std::uint32_t tp_rank_ = 0;
  std::uint32_t pp_stage_ = 0;
};

// ---------------------------------------------------------------------------
// 前向 allreduce 助手
// ---------------------------------------------------------------------------

/// 与 RankRuntime Auto 阈值一致的 one-shot 上限（rank_runtime.cpp kOneShotMaxBytes）。
constexpr std::size_t kTpOneShotMaxBytes = 16u << 10;

/// 对设备上的 float32 partial 就地做 TP 组内 allreduce（求和）。
///
/// 数据布局：连续 float32，n_floats 个元素，起始地址 4 字节对齐；调用后每个 TP rank
/// 的同一缓冲区都是所有 partial 之和（HostStaging 也是同样布局）。
/// 路径选择（Box 内由 RankRuntime::allreduce_sum 完成）：
///   * Collectives::Auto（默认）：bytes <= 16 KiB 走 PeerWriteOneShot（单趟），
///     更大走 PushReduce（两趟、按 4-float 对齐分块）；
///   * bootstrap 时 P2P 不通 → 已自动降级 HostStaging（POSIX shm，上限 pool/2）；
///   * tp == 1 时 no-op（只 +1 exchange_rounds）。
///
/// 调用时机：本 rank 的 partial 已经由算子在**默认 stream** 上写完（或仍在同一 stream 的
/// 排队序列里）之后、读取该结果的下一步之前。rank_runtime 的 kernel 都 launch 在默认
/// stream，所以同一 stream 上天然有序，不需要手动 cudaDeviceSynchronize；但部分实现
/// （正确性优先的 gemv_host 等）若把结果 D2H 到主机再 H2D，请先确保 partial 在设备上。
/// 集合通信必须**所有 TP rank 同步调用**：不能放进只有部分 rank 执行的分支。
void tp_allreduce_sum(const RankRuntime& rt, DeviceBuffer& buf);

/// 裸指针版本：把 device_ptr 包成 DeviceBuffer（n_floats 个 float）。
void tp_allreduce_sum(const RankRuntime& rt, float* device_ptr, std::size_t n_floats);

/// allgather 包装：各 rank 的 local（tp 等长）拼成 whole（tp * local）。
/// 用于 RowSplit 的输出拼接（例：lm_head 的 logits 切片 / AttnQ 局部头）。
void tp_allgather_rows(const RankRuntime& rt, const DeviceBuffer& local, DeviceBuffer& whole);

/// 该字节数在 Auto 模式下是否走 one-shot（仅按阈值判断；实际路径还受 host_mode 影响）。
bool tp_allreduce_is_oneshot(std::size_t bytes) noexcept;

/// M13-TP4X：单次 tp_allreduce_sum 在本 runtime 的交换池里能容纳的最大 float 数。
///
/// 用途：批量 allreduce（如整块 partial_out[ntok*hidden]）按「真实容量」分块，避免过度
/// 分块把一次逻辑交换拆成很多轮。按 Options 推算（不再用保守的 pool/(8*tp) 公式）：
///   * push+reduce: need = 4*tp*align4(ceil(n/tp))*4 字节（≈16n，与 tp 无关）
///     → n_max = tp * floor4((exchange_pool_bytes - kFlagRegionBytes) / (16*tp))；
///   * one-shot: need = 4*tp*(4n) 字节 → n_max = min(pool_data/(16*tp), 阈值/4)；
///   * Auto: 在 one-shot 区间（bytes<=阈值，默认 16 KiB，可被 PT10_TP_AR_ONESHOT_MAX
///     覆盖）与 push+reduce 区间取较大可行 n；
///   * HostStaging: 槽位 = pool/2 字节 → n_max = pool/8；
///   * tp == 1: 返回 SIZE_MAX/4（allreduce 为 no-op，无池限制）。
/// 所有 rank 的 pool/tp 相同 → 同一 n_max → 分块序列一致。
std::size_t tp_allreduce_max_floats(const RankRuntime& rt);

}  // namespace pt10::parallel
