// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_model.hpp — M2-2b GPU 全模型前向编排（单卡、逐层流式、正确性优先）。
// owner: w-model。
//
// 设计（看板 T-8 / M-33 裁决；M3-1/T-1 改道为 device 驻留管线）：
//   * 单卡 T4（sm_75，16 GB）放不下 23 GB 量化权重 → 逐层 host→device 流式：
//     **M3-1 起**不再用 WeightTable::find 把整层权重解码成 F32，而是从 GgufWeightTable 的 mmap
//     原始字节直传显存（Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL 直接喂 gemv_quant；F16/BF16 在 device 上
//     转 F32；F32 直传），按层驻留、层结束释放（设备池复用）；MoE 只上传本层本 token 路由
//     选中的专家切片。主机侧只常驻当前层窗口 + 残差栈 + 状态，主机 Anonymous 峰值受控（≤8 GB）。
//     通用 WeightTable（SyntheticWeights 等）走同一管线但按 F32 上传。
//   * 编排语义与 CpuReferenceModel::forward 的 HC 分支逐算子对齐（model.cpp:776-846）：
//     embedding 展开 → 逐层 [HC read(attn,inject) → GDN/FullAttn+QSA → HC write →
//     HC read(ffn,inject) → MoE/dense → HC write] → final HC 混合 → lm_head。
//   * 激活全程 device 驻留（HC 残差栈、GDN conv/ssm、FullAttn KV/indexer KV、注意力中间量、
//     MoE 路由/SwiGLU/加权和/shared expert）；host↔device 仅每层状态 IO、embedding 行、
//     MoE 路由结果（32 B/token/layer，用于选专家切片）与最终 hidden/logits。
//   * 算子复用 src/kernels 的 gpu_ops.hpp 公开 API + gemv_quant/gemv_f32/dequant_row；
//     少量逐元素/小重排 glue kernel 在 src/model/gpu_glue.cu（私有，不改 src/kernels/**）。
//   * gpu_forward_hc_tp 的 TP 分片路径保持 M2-3 原实现（正确性优先）。
//
// 边界：不改 src/kernels/**（算子 API 缺口写报告另派 w-kernel2）；不改冻结头 include/pt10/**
// 与 docs/CONTRACTS.md。GPU 代码在 .cu（本库经顶层 project(... CUDA) 启用 CUDA 语言）。

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/types.hpp"

#include "model.hpp"

namespace pt10::parallel {
class RankRuntime;
class TpWeightProvider;
}  // namespace pt10::parallel

namespace pt10::model {

/// 整模型几何（从 Profile 提取，与 CpuReferenceModel 的 Geometry 同构的子集）。
/// 与 model.cpp 的 Geometry 字段对齐，只保留 GPU 编排需要的部分。
struct GpuModelGeom {
  std::uint32_t n_layers = 0, hidden = 0, vocab = 0;
  std::uint32_t hc_streams = 0, hc_lowrank = 0, hc_width = 0;
  bool hc = false;
  float eps = 1.0e-6f;
  // FullAttn
  std::uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, q_dim = 0, kv_dim = 0;
  std::uint32_t rotary_dim = 0;
  float rope_theta = 0.0f;
  std::uint32_t gqa_ratio = 1;
  bool indexer = false;
  std::uint32_t idx_heads = 0, idx_dim = 0, idx_compress = 4, idx_budget_blocks = 1;
  std::uint32_t qsa_topk = 0;
  // GDN
  std::uint32_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_hd_k = 0, gdn_hd_v = 0;
  std::uint32_t kd = 0, vd = 0, conv_ch = 0, conv_k = 4, gdn_group = 1;
  // per-layer
  std::vector<arch::LayerKind> layer_kinds;
  std::vector<bool> layer_full;  ///< 该层是否 FullAttn（false=GDN）
  std::vector<bool> layer_moe;   ///< 该层是否 MoE FFN
  std::vector<bool> layer_has_ple;
};

/// 从 Profile 提取 GpuModelGeom。
GpuModelGeom gpu_model_geom(const arch::Profile& p);

/// 整模型 GPU 前向状态（与 CpuReferenceModel::Session 同构，主机侧持久）。
/// 逐 token 流式：GDN 的 conv_hist/ssm 与 FullAttn 的 KV/indexer_keys 跨 token 保留。
struct GpuModelState {
  std::uint32_t position = 0;
  struct GdnSlot {
    std::vector<float> conv_hist;  ///< [(conv_k-1)*conv_ch]，最旧在前
    std::vector<float> ssm;        ///< [gdn_v_heads, gdn_hd_v, gdn_hd_k]
  };
  struct FullSlot {
    std::vector<float> keys;          ///< [seq, kv_dim]
    std::vector<float> values;        ///< [seq, kv_dim]
    std::vector<float> indexer_keys;  ///< [seq, idx_dim]
  };
  std::vector<GdnSlot> gdn;
  std::vector<FullSlot> full;

  /// M4-5 additive：PLE 每层递归状态（仅 PT10_GPU_PLE=1 且 profile.has_ple() 时使用；
  /// 未启用时 initialized=false、layers 为空，不影响既有字段/语义）。
  struct PleLayerState {
    std::vector<std::int32_t> ngram_previous;  ///< order-1 个前驱 token（新→旧，EOS 截断语义）
    std::vector<float> history;  ///< [(taps-1)*dilation, hc_width] F32，最旧在前
  };
  struct PleState {
    bool initialized = false;
    std::vector<PleLayerState> layers;  ///< 按 PLE 层（layer_has_ple 顺序）排列
  };
  PleState ple;

  /// 按层数重置状态（清零 conv_hist/ssm/KV；position 归零；PLE 状态清空）。
  void reset(std::uint32_t n_layers);
};

/// GPU 整模型前向（HC 路径；与 CpuReferenceModel::forward 的 HC 分支逐算子对齐）。
///
/// @param g        几何（gpu_model_geom(p) 的结果）。
/// @param p        Profile（fused mixer 与张量名解析需要）。
/// @param w        权重表（GgufWeightTable 走 raw 量化权重直算；其他 WeightTable 按 F32）。
/// @param tokens   本步要处理的 token id 序列（batch=1，逐个处理）。
/// @param st       整模型状态（跨 token / 跨调用保留；host 侧向量在返回时已同步）。
/// @param last_hidden 非空时写出最后 token 的 final hidden（lm_head 输入，hidden 宽）。
/// @param logits   非空时写出最后 token 的 logits（vocab 宽）。
///
/// 逐层流式（M3-1）：每层只把该层权重（量化原始字节/ F32）驻留显存，层结束释放；
/// 主机 Anonymous 峰值受控（只常驻残差栈 + 状态 + 极小块临时缓冲）。
///
/// 循环序为「层在外、token 在内」（prefill 等价重排）：同一层权重窗口跨本步所有 token
/// 复用（decode 只做一次），每层状态（KV/GDN）仍按 token 顺序推进，逐 (layer, token)
/// 的算子输入与逐 token 串行完全一致。输出 last_hidden/logits 取最后一个 token。
void gpu_forward_hc(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                    const std::vector<int>& tokens, GpuModelState& st,
                    std::vector<float>* last_hidden, std::vector<float>* logits);


/// GPU 整模型前向的 TP 路径（M2-3 Phase B / T-9）：与 gpu_forward_hc 同语义，但按
/// TpWeightProvider 的分片视图取本地权重/本地 head、在 hook 点调 tp_allreduce_sum。
/// 覆盖的 hook 点（见 src/parallel/TP_FORWARD_INTEGRATION.md §3）：
///   * embedding VocabSplit → allreduce(hidden)；
///   * FullAttn：attn_q RowSplit（本地 head）/ attn_k/v 按 view（TP4 Replicated，TP2 RowSplit）
///     → 本地 attention → attn_output ColSplit → allreduce(hidden)；稀疏 QSA 路径未接（dense only）；
///   * GDN：Phase A 全 Replicated，不插 allreduce（沿用 fused::gdn_mixer）；
///   * MoE：router Replicated + 仅算本 rank 持有的专家（owns_expert）+ shared expert 分片
///     → routed+shared 合并 1 次 allreduce(hidden)；
///   * final HC：Replicated 无通信；lm_head RowSplit → 本地行 gemv + tp_allgather_rows 拼回。
/// 权重仍从 WeightTable::find 取全量 F32（正确性优先；只按 view 的区间参与计算，不实际省内存）。
/// 所有 TP rank 必须同序进入本函数（集合通信顺序一致）。
void gpu_forward_hc_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                       const std::vector<int>& tokens, GpuModelState& st,
                       std::vector<float>* last_hidden, std::vector<float>* logits,
                       const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt);

}  // namespace pt10::model
