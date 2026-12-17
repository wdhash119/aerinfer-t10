// SPDX-License-Identifier: Apache-2.0
// 内部几何/命名推导：只读 Profile 与 ArchAdapter::tensor_name，不按模型名分支。
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "model.hpp"
#include "names.hpp"

namespace pt10::model {

inline bool layer_is_full_attn(const arch::Profile& p, std::uint32_t layer) {
  if (layer >= p.layer_kinds.size()) {
    throw Error(Error::Code::Contract, "model: layer_kinds shorter than n_layers",
                "layer=" + std::to_string(layer) + " n_layers=" + std::to_string(p.n_layers));
  }
  return p.layer_kinds[layer] == arch::LayerKind::FullAttn;
}

/// FFN 路径只由 LayerKind 与 Profile 的 MoE 描述决定（Qwen4ExpMoE 与 Qwen4Dense 共用同一段前向）。
inline bool layer_uses_moe(const arch::Profile& p, std::uint32_t layer) {
  if (layer < p.layer_kinds.size()) {
    if (p.layer_kinds[layer] == arch::LayerKind::Mlp) return false;
    if (p.layer_kinds[layer] == arch::LayerKind::Moe) return true;
  }
  return p.has_moe() && layer >= p.moe.first_layer;
}

/// 层内张量前缀（例如 "blk.3."）：取该层一个注意力张量名与一个 FFN 张量名的公共前缀。
/// 两者命名只在 `<层前缀>.` 处重叠，不硬编码 "blk." 也不依赖具体模型名。
inline std::string layer_prefix_of_layer(const arch::Profile& p, const arch::ArchAdapter& adapter,
                                         std::uint32_t layer, bool full_attn) {
  const std::string attn =
      adapter.tensor_name(p, layer, full_attn ? arch::TensorRole::AttnQ : arch::TensorRole::GdnOut);
  const std::string ffn = adapter.tensor_name(
      p, layer, layer_uses_moe(p, layer) ? arch::TensorRole::MoeGate : arch::TensorRole::MlpGate);
  std::size_t n = std::min(attn.size(), ffn.size());
  std::size_t i = 0;
  while (i < n && attn[i] == ffn[i]) ++i;
  std::string prefix = attn.substr(0, i);
  if (prefix.empty() || prefix.back() != '.') {
    throw Error(Error::Code::Contract, "model: cannot derive layer prefix from adapter tensor names",
                "attn='" + attn + "' ffn='" + ffn + "'");
  }
  return prefix;
}

/// HC 已纳入 v0（见 model.hpp 头注）：真实 bundle 没有普通 attn_norm/ffn_norm 张量，逐层
/// input/post-attn norm 就是 hc_attn_norm.weight / hc_ffn_norm.weight（宽 hc_count*hidden，见
/// ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp:364-396 与 :576/:580/:581，本文件下方
/// layer_hc_name 处已列全）。下面的逐层 norm 名只用于 has_hc() 为假的合成 Profile 与算子单测
/// （provisional，不对应真实 bundle 张量；见 weights.cpp::required_cpu_tensors 的 else 分支）。
inline std::string layer_attn_norm_name(const std::string& prefix) {
  return prefix + "attn_norm.weight";
}
inline std::string layer_ffn_norm_name(const std::string& prefix) {
  return prefix + "ffn_norm.weight";
}

/// GDN 的 dt bias 没有独立 TensorRole；按同层前缀约定 ssm_dt.bias（见 qwen4_exp/load/gguf_plan.cpp）。
inline std::string layer_dt_bias_name(const std::string& prefix) { return prefix + "ssm_dt.bias"; }

/// 共享专家打分门的张量名：角色只有 MoeGate（ffn_gate_inp.weight），
/// 共享门是 `_shexp` 兄弟张量（见 docs/ARCHITECTURE.md 与 gguf_plan.cpp::plan_moe）。
inline std::string shared_router_gate_name(const std::string& moe_gate_name) {
  return replace_once(moe_gate_name, ".weight", "_shexp.weight", "MoeGate -> shared gate");
}

/// 专家 up 张量：角色只有 MoeExpGateUp（...gate_exps.weight），up 是 `_gate_` -> `_up_` 兄弟。
inline std::string moe_up_exps_name(const std::string& gate_exps_name) {
  return replace_once(gate_exps_name, "_gate_", "_up_", "MoeExpGateUp -> up_exps");
}

/// indexer 的 k_norm：角色 QsaIndexNorm 映射到 indexer.q_norm.weight，k_norm 是 q_norm 兄弟。
inline std::string indexer_k_norm_name(const std::string& q_norm_name) {
  return replace_once(q_norm_name, "q_norm", "k_norm", "QsaIndexNorm -> k_norm");
}

/// HC 张量名（T-12 普查 + ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp:364-396 plan_hc；
/// stored 前缀 output_hc_ / hc_attn_ / hc_ffn_ 见同文件 :576 / :580 / :581）：
///   <prefix>hc_{attn|ffn}_norm.weight          [width]
///   <prefix>hc_{attn|ffn}_up.weight            [width, lowrank]
///   <prefix>hc_{attn|ffn}_down_inject.weight   [lowrank+streams, width]（前 lowrank 行 down，后 streams 行 inject）
/// 全局 final mixer（无 inject）：output_hc_{norm,up,down}.weight，名字从 FinalNorm 角色名派生
/// （FinalNorm 映射到 output_hc_norm.weight，宽度是 hc_count*hidden，不是 hidden）。
/// which = "attn" 或 "ffn"；part = "norm" / "up" / "down_inject"。
inline std::string layer_hc_name(const std::string& prefix, const char* which, const char* part) {
  return prefix + "hc_" + which + "_" + part + ".weight";
}
inline std::string final_hc_name(const std::string& final_norm_name, const char* part) {
  return replace_once(final_norm_name, "norm", part, "FinalNorm -> final HC tensor");
}

}  // namespace pt10::model
