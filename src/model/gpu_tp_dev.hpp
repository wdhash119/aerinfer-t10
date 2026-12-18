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
#pragma once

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

/// TP 设备驻留整模型前向（gpu_forward_hc_tp 的实现，M4-1）。
void gpu_forward_hc_tp_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                            const std::vector<int>& tokens, GpuModelState& st,
                            std::vector<float>* last_hidden, std::vector<float>* logits,
                            const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

}  // namespace pt10::model
