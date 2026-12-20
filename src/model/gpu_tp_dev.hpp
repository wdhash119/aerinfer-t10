// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_tp_dev.hpp — M4-1 TP 设备驻留前向入口（src/model 内部头，不被 gpu_model.hpp 引用）。
//
// 由 gpu_model.cu 的 gpu_forward_hc_tp 转发到这里（gpu_forward_tp_fast.cu 实现）：
//   * 权重：GgufWeightTable::raw_view / raw_slice_view 取 mmap 原始字节，按
//     TpWeightProvider 视图分片（RowSplit 行区间、ColSplit 列区间压紧、Expert 仅
//     owns_expert 的专家切片、Replicated 整份）；F16/BF16 在 device 上转 F32；量化
//     权重直接喂 gemv_quant，不回退整层 F32 decode。通用 WeightTable（合成权重）
//     走同一管线但按 F32 切片。
//   * 激活/状态 device 驻留；集合通信只在旧 TP 的 hook 点（embedding allreduce、
//     FullAttn attn_output allreduce、MoE routed+shared 合并 allreduce、lm_head
//     allgather），轮次/字节与旧实现一致；所有 rank 同序进入。
//   * 语义与 gpu_forward_hc_tp / gpu_forward_hc_fast 对齐：FullAttn 含 M6-2 QSA 稀疏
//     分支（indexer 权重各 rank replicated 整份上传、本地计算相同块选择，无新增集合通信；
//     indexer K 状态跨调用持久）、GDN replicated 无通信、MoE owns_expert + shared 一次
//     allreduce、final HC replicated。
//   * 语义与 gpu_forward_hc_tp / gpu_forward_hc_fast 对齐：FullAttn 含 M6-2 QSA 稀疏
//     分支（indexer 权重各 rank replicated 整份上传、本地计算相同块选择，无新增集合通信；
//     indexer K 状态跨调用持久）、GDN replicated 无通信、MoE owns_expert + shared 一次
//     allreduce、final HC replicated。
//   * M8-3（T-38）MoE 预填批处理：PT10_GPU_MOE_BATCH 未设/auto 时 ntok >= 8 启用，
//     0 强制旧逐 token 路径，1 强制批量；批量时每层 router/route 一次 D2H+sync、owned 专家
//     按 token 分组批量 gemv + gather/scatter，共享专家批量，整块 [ntok*hidden] 分块
//     allreduce（受 exchange pool 容量约束，所有 rank 分块一致）。默认 3-token 与合成
//     短序列仍走旧路径（rounds/bytes/数值不变）。
//   * M9-3（T-50）逐位对齐：批处理 routed 输出改 slot-major yslot + 按 slot 升序
//     glue::add_scaled_rows_dev（fmaf，对齐旧 glue::add_scaled_dev 的 FFMA），shared 同口径；
//     parallel 的 one-shot/HostStaging 归约与 pushreduce 统一为固定 rank0..R-1 升序求和，
//     使 batch 与旧路径（以及所有 rank）logits/hidden/state diff = 0.000e+00。
#pragma once

#include <cstddef>
#include <vector>

#include "gpu_model.hpp"
#include "model.hpp"

namespace pt10::arch {
struct Profile;
}
namespace pt10::parallel {
class RankRuntime;
class TpWeightProvider;
}  // namespace pt10::parallel

namespace pt10::model {

/// M20-3: 多请求 Continuous Batching 每卡常驻状态槽上限。
constexpr int kMaxTpSlots = 8;

/// M23-2: Exact Block-Aligned Prefix KV + GDN + PLE 混合状态缓存条目上限。
constexpr int kMaxTpPrefixEntries = 8;

/// M20-3: 切换当前进程的 TP 设备驻留状态槽（state/decode_graph/verify_graph/mtp_runtime/mtp_graph）。
void gpu_tp_select_slot(int slot_id);

/// M26-2: 复位当前活跃槽位的设备状态，立即归还 Paged KV 物理块到共享池并回收超长临时 indexer/MTP 缓冲。
void gpu_tp_reset_active_slot();

/// M23-2: 将当前活跃槽位的设备驻留 KV + indexer + GDN + PLE 状态以 D2D 快照存入 prefix cache[cache_id]。
void gpu_tp_prefix_save(int cache_id, const GpuModelState& st);

/// M23-2: 从 prefix cache[cache_id] 以 D2D 恢复状态到当前活跃槽位，返回恢复后的 position。
std::uint32_t gpu_tp_prefix_restore(int cache_id, GpuModelState& st);

/// M21-2: Continuous Batching Phase 2 — 多槽位共享权重批解码（B=1..kMaxTpSlots）。
void gpu_decode_batch_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                         const std::vector<int>& slot_ids, const std::vector<int>& tokens,
                         const std::vector<std::uint32_t>& positions,
                         std::vector<GpuModelState>& slot_states, std::vector<int>* out_tokens,
                         std::vector<std::vector<float>>* out_logits,
                         const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

/// TP 设备驻留整模型前向（gpu_forward_hc_tp 的实现，M4-1）。
void gpu_forward_hc_tp_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                            const std::vector<int>& tokens, GpuModelState& st,
                            std::vector<float>* last_hidden, std::vector<float>* logits,
                            const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

/// M16（Track B）：MTP blk.40 投机解码统计（仅贪心无损路径，opt-in PT10_GPU_TP_MTP=1）。
struct GpuTpMtpStats {
  std::uint64_t rounds = 0;
  std::uint64_t drafted = 0;
  std::uint64_t accepted = 0;
  double verify_ms = 0.0;
  double rollback_ms = 0.0;
  double draft_ms = 0.0;
};

/// M16：Prefill + MTP KV catch-up + 初始 K 步草稿（所有 TP rank 同序进入）。
void gpu_mtp_prefill_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                        const std::vector<int>& prompt_tokens, std::uint32_t k_draft,
                        GpuModelState& st, int* first_token, std::vector<int>* draft_tokens,
                        const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

/// M16：多 token 校验 [cur_token, d_1, ..., d_K] + 精确状态回滚 + MTP KV catch-up + 下一轮 K 步草稿。
/// 所有 TP rank 同序进入，各自独立得到一致的 accepted 与回滚后 position。
void gpu_mtp_step_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                     const std::vector<int>& verify_tokens, std::uint32_t k_draft,
                     GpuModelState& st, std::vector<int>* out_tokens,
                     std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                     const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt,
                     GpuTpMtpStats* stats = nullptr);

/// M23-3：Continuous Batching 多槽位 Batched Decode + MTP 联合批处理。
/// 将 B 个同阶（相同 n_verify = 1 + k_in）活跃 MTP 槽位合并为 M = B * n_verify 的单次共享权重
/// 校验前向（读权重 1 次、合并 AllReduce/AllGather），再逐槽独立验证、回滚并走 blk.40 Graph 草稿。
void gpu_mtp_batch_step_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                           const std::vector<int>& slot_ids,
                           const std::vector<int>& flat_verify_tokens,
                           const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                           const std::vector<std::uint32_t>& next_k_draft,
                           std::vector<GpuModelState>& slot_states,
                           std::vector<std::vector<int>>* out_tokens,
                           std::vector<std::vector<int>>* out_next_drafts,
                           std::vector<std::uint32_t>* out_accepted,
                           const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

/// M7-3（T-30）进程级 TP 权重缓存只读计数/容量快照（非专家层权重 + replicated indexer +
/// 输出 HC/lm_head 等走 TP 上传路径的权重；预算由 PT10_GPU_TP_CACHE_MB 控制）。
/// 计数为进程累计值，reset 只清计数不清条目。
struct GpuTpWeightCacheInfo {
  std::size_t hits = 0;
  std::size_t misses = 0;
  std::size_t bytes_saved = 0;
  std::size_t evictions = 0;
  std::size_t evicted_bytes = 0;
  std::size_t fallbacks = 0;
  std::size_t fallback_bytes = 0;
  std::size_t entry_bytes = 0;
  std::size_t slab_bytes = 0;
  std::size_t budget_bytes = 0;
  std::size_t entry_count = 0;
};

GpuTpWeightCacheInfo gpu_tp_weight_cache_info();
void gpu_tp_weight_cache_reset_stats();

/// M12-2（T-20）TP 路由专家切片跨调用 VRAM 缓存只读统计/容量快照。预算由
/// PT10_GPU_TP_EXPERT_CACHE_MB（MiB；未设/0=禁用，走旧逐层 lpool 上传）控制。
/// bytes_saved/fallback_bytes 为 host 源字节；计数为进程累计值，reset 只清计数不清条目。
struct GpuTpExpertCacheInfo {
  std::size_t hits = 0;
  std::size_t misses = 0;
  std::size_t bytes_saved = 0;
  std::size_t evictions = 0;
  std::size_t evicted_bytes = 0;
  std::size_t fallbacks = 0;
  std::size_t fallback_bytes = 0;
  std::size_t entry_bytes = 0;
  std::size_t slab_bytes = 0;
  std::size_t budget_bytes = 0;
  std::size_t entry_count = 0;
};

GpuTpExpertCacheInfo gpu_tp_expert_cache_info();
void gpu_tp_expert_cache_reset_stats();

}  // namespace pt10::model
