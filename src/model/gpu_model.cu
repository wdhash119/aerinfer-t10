// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_model.cu — M2-2b GPU 全模型前向编排实现（owner: w-model）；M3-1 起
// gpu_forward_hc 转发到设备驻留管线 gpu_forward_fast.cu（见 gpu_dev.hpp）。
// M4-1（T-7）起 gpu_forward_hc_tp 也转发到 TP 设备驻留管线 gpu_forward_tp_fast.cu
// （见 gpu_tp_dev.hpp）；本文件只保留几何提取、状态重置与两个公开入口转发。

#include "gpu_model.hpp"

#include <cstdint>
#include <vector>

#include "geom.hpp"
#include "gpu_dev.hpp"
#include "gpu_tp_dev.hpp"
#include "pt10/arch.hpp"

namespace pt10::model {

// ---------------------------------------------------------------------------
// 几何提取
// ---------------------------------------------------------------------------

GpuModelGeom gpu_model_geom(const arch::Profile& p) {
  GpuModelGeom g;
  g.n_layers = p.n_layers;
  g.hidden = p.hidden;
  g.vocab = p.vocab;
  g.hc = p.has_hc();
  g.hc_streams = p.hc_count;
  g.hc_lowrank = p.hc_lowrank;
  g.hc_width = p.hc_count * p.hidden;
  g.eps = p.input_norm.eps > 0.0f ? p.input_norm.eps : 1.0e-6f;
  const arch::AttentionDesc& a = p.attn;
  g.n_heads = a.n_heads;
  g.n_kv_heads = a.n_kv_heads;
  g.head_dim = a.head_dim;
  g.q_dim = a.n_heads * a.head_dim;
  g.kv_dim = a.n_kv_heads * a.head_dim;
  g.rotary_dim = a.partial_rotary_dim;
  g.rope_theta = a.rope_theta;
  g.gqa_ratio = a.n_kv_heads > 0 ? a.n_heads / a.n_kv_heads : 1;
  g.indexer = a.qsa_enabled && a.qsa_index_topk > 0;
  g.idx_heads = a.qsa_index_heads;
  g.idx_dim = a.qsa_index_rope_dim;
  g.idx_compress = 4;  // Provisional::qsa_index_compress_ratio()
  g.idx_budget_blocks = g.indexer ? a.qsa_index_topk / g.idx_compress : 1;
  g.qsa_topk = a.qsa_index_topk;
  g.gdn_k_heads = a.gdn_num_k_heads;
  g.gdn_v_heads = a.gdn_num_v_heads;
  g.gdn_hd_k = a.gdn_head_qk;
  g.gdn_hd_v = a.gdn_head_v;
  g.kd = a.gdn_num_k_heads * a.gdn_head_qk;
  g.vd = a.gdn_num_v_heads * a.gdn_head_v;
  g.conv_k = a.gdn_conv_kernel;
  // conv 通道 = q/k/v 拼接：2*kd + vd（与 fused::layer_geom 一致；ssm_conv1d ne=[4,8192]）。
  g.conv_ch = 2ull * g.kd + g.vd;
  g.gdn_group = g.gdn_k_heads > 0 ? g.gdn_v_heads / g.gdn_k_heads : 1;
  g.layer_kinds = p.layer_kinds;
  g.layer_full.assign(p.n_layers, false);
  g.layer_moe.assign(p.n_layers, false);
  g.layer_has_ple = p.layer_has_ple;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    g.layer_full[l] = layer_is_full_attn(p, l);
    g.layer_moe[l] = layer_uses_moe(p, l);
  }
  return g;
}

// ---------------------------------------------------------------------------
// 状态重置
// ---------------------------------------------------------------------------

void GpuModelState::reset(std::uint32_t n_layers) {
  position = 0;
  gdn.assign(n_layers, GdnSlot{});
  full.assign(n_layers, FullSlot{});
  ple = PleState{};
}

// ---------------------------------------------------------------------------
// GPU 整模型前向（HC 路径）
// ---------------------------------------------------------------------------

void gpu_forward_hc(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                    const std::vector<int>& tokens, GpuModelState& st,
                    std::vector<float>* last_hidden, std::vector<float>* logits) {
  // M3-1：权重量化直传 + 层内显存驻留 + 激活全程 device 的管线（gpu_forward_fast.cu）。
  gpu_forward_hc_fast(g, p, w, tokens, st, last_hidden, logits);
}

// ---------------------------------------------------------------------------
// TP 路径（M4-1：设备驻留 + raw 量化分片，gpu_forward_tp_fast.cu）
// ---------------------------------------------------------------------------

void gpu_forward_hc_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                       const std::vector<int>& tokens, GpuModelState& st,
                       std::vector<float>* last_hidden, std::vector<float>* logits,
                       const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt) {
  gpu_forward_hc_tp_fast(g, p, w, tokens, st, last_hidden, logits, tp, rt);
}

}  // namespace pt10::model
