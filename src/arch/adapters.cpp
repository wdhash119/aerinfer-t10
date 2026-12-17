// SPDX-License-Identifier: Apache-2.0
// qwen4exp 家族的 ArchAdapter：张量命名、专家展开、必选张量表。
// 命名依据：ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp（plan_attention /
// plan_gdn / plan_moe / plan_ple，2026-12-17 核对）与 tools/convert/qwen4_exp_gguf.py。
#include "adapters.hpp"

#include <string>
#include <vector>

#include "profile_source.hpp"

namespace pt10::arch {
namespace {

std::string layer_key(std::uint32_t layer, const char* suffix) {
  return "blk." + std::to_string(layer) + "." + suffix;
}

void push_unique(std::vector<std::string>& out, const std::string& name) {
  for (const auto& existing : out) {
    if (existing == name) return;
  }
  out.push_back(name);
}

void append_layer_tensors(const Profile& p, std::uint32_t layer, std::vector<std::string>& out) {
  const LayerKind kind = layer < p.layer_kinds.size() ? p.layer_kinds[layer]
                                                       : LayerKind::LinearAttn;
  if (kind == LayerKind::FullAttn) {
    // QSA：attn_q.weight 是 query+gate 行交错（见 gguf_plan.cpp:398-438）。
    push_unique(out, layer_key(layer, "attn_q.weight"));
    push_unique(out, layer_key(layer, "attn_k.weight"));
    push_unique(out, layer_key(layer, "attn_v.weight"));
    push_unique(out, layer_key(layer, "attn_output.weight"));
    push_unique(out, layer_key(layer, "attn_q_norm.weight"));
    push_unique(out, layer_key(layer, "attn_k_norm.weight"));
    if (p.attn.qsa_enabled) {
      push_unique(out, layer_key(layer, "indexer.q_proj.weight"));
      push_unique(out, layer_key(layer, "indexer.k_proj.weight"));
      push_unique(out, layer_key(layer, "indexer.q_norm.weight"));
      push_unique(out, layer_key(layer, "indexer.k_norm.weight"));
    }
  } else {
    // GDN：转换后统一存融合命名 attn_qkv_gate / ssm_beta_alpha。
    push_unique(out, layer_key(layer, "attn_qkv_gate.weight"));
    push_unique(out, layer_key(layer, "ssm_beta_alpha.weight"));
    push_unique(out, layer_key(layer, "ssm_out.weight"));
    push_unique(out, layer_key(layer, "ssm_a"));
    push_unique(out, layer_key(layer, "ssm_dt.bias"));
    push_unique(out, layer_key(layer, "ssm_conv1d.weight"));
    push_unique(out, layer_key(layer, "ssm_norm.weight"));
  }

  if (p.has_moe() && layer >= p.moe.first_layer) {
    push_unique(out, layer_key(layer, "ffn_gate_inp.weight"));
    push_unique(out, layer_key(layer, "ffn_gate_inp_shexp.weight"));
    push_unique(out, layer_key(layer, "ffn_gate_shexp.weight"));
    push_unique(out, layer_key(layer, "ffn_up_shexp.weight"));
    push_unique(out, layer_key(layer, "ffn_down_shexp.weight"));
    push_unique(out, layer_key(layer, "ffn_gate_exps.weight"));
    push_unique(out, layer_key(layer, "ffn_up_exps.weight"));
    push_unique(out, layer_key(layer, "ffn_down_exps.weight"));
  } else {
    push_unique(out, layer_key(layer, "ffn_gate.weight"));
    push_unique(out, layer_key(layer, "ffn_up.weight"));
    push_unique(out, layer_key(layer, "ffn_down.weight"));
  }

  if (p.has_ple() && layer < p.layer_has_ple.size() && p.layer_has_ple[layer]) {
    push_unique(out, layer_key(layer, "ple_key.weight"));
    push_unique(out, layer_key(layer, "ple_value.weight"));
    push_unique(out, layer_key(layer, "ple_norm_key.weight"));
    push_unique(out, layer_key(layer, "ple_norm_query.weight"));
    push_unique(out, layer_key(layer, "ple_norm_conv.weight"));
    push_unique(out, layer_key(layer, "ple_conv1d.weight"));
  }
}

std::vector<std::string> build_required(const Profile& p) {
  std::vector<std::string> out;
  push_unique(out, "token_embd.weight");
  push_unique(out, "output.weight");
  push_unique(out, "output_hc_norm.weight");
  for (std::uint32_t layer = 0; layer < p.n_layers; ++layer) {
    append_layer_tensors(p, layer, out);
  }
  return out;
}

}  // namespace

std::string qwen4exp_tensor_name(std::uint32_t layer, TensorRole role) {
  switch (role) {
    // ---- 全局张量 ----
    case TensorRole::TokenEmbedding:
      return "token_embd.weight";
    case TensorRole::FinalNorm:
      // qwen4exp 的 final norm 位于 hyper-connection 头（output_hc_*），无独立 output_norm。
      return "output_hc_norm.weight";
    case TensorRole::LmHead:
      return "output.weight";

    // ---- QSA 全注意力层 ----
    case TensorRole::AttnQ: return layer_key(layer, "attn_q.weight");
    case TensorRole::AttnK: return layer_key(layer, "attn_k.weight");
    case TensorRole::AttnV: return layer_key(layer, "attn_v.weight");
    case TensorRole::AttnO: return layer_key(layer, "attn_output.weight");
    case TensorRole::AttnQNorm: return layer_key(layer, "attn_q_norm.weight");
    case TensorRole::AttnKNorm: return layer_key(layer, "attn_k_norm.weight");
    case TensorRole::QsaIndexQ: return layer_key(layer, "indexer.q_proj.weight");
    case TensorRole::QsaIndexK: return layer_key(layer, "indexer.k_proj.weight");
    // 头只给了单个 QsaIndexNorm 角色；qwen4exp 的 indexer 同时有 q_norm/k_norm，
    // 这里映射到 query norm，k_norm 是固定同缀兄弟张量（见 ARCHITECTURE.md 映射表）。
    case TensorRole::QsaIndexNorm: return layer_key(layer, "indexer.q_norm.weight");

    // ---- GDN 线性注意力层（融合存储命名）----
    case TensorRole::GdnQkv: return layer_key(layer, "attn_qkv_gate.weight");
    case TensorRole::GdnConvW: return layer_key(layer, "ssm_conv1d.weight");
    case TensorRole::GdnConvB: return layer_key(layer, "ssm_conv1d.bias");
    case TensorRole::GdnGate: return layer_key(layer, "attn_qkv_gate.weight");
    case TensorRole::GdnAlog: return layer_key(layer, "ssm_a");
    case TensorRole::GdnDown: return layer_key(layer, "ssm_beta_alpha.weight");
    case TensorRole::GdnNorm: return layer_key(layer, "ssm_norm.weight");
    case TensorRole::GdnOut: return layer_key(layer, "ssm_out.weight");

    // ---- 稠密 FFN ----
    case TensorRole::MlpGate: return layer_key(layer, "ffn_gate.weight");
    case TensorRole::MlpUp: return layer_key(layer, "ffn_up.weight");
    case TensorRole::MlpDown: return layer_key(layer, "ffn_down.weight");

    // ---- MoE ----
    case TensorRole::MoeGate: return layer_key(layer, "ffn_gate_inp.weight");
    case TensorRole::MoeExpDown: return layer_key(layer, "ffn_down_exps.weight");
    // 头里把专家 gate/up 合成了一个角色；qwen4exp 存成两个张量，这里取 gate，
    // up_exps 为同缀兄弟（ffn_gate_exps -> ffn_up_exps）。
    case TensorRole::MoeExpGateUp: return layer_key(layer, "ffn_gate_exps.weight");
    case TensorRole::MoeSharedGate: return layer_key(layer, "ffn_gate_shexp.weight");
    case TensorRole::MoeSharedUp: return layer_key(layer, "ffn_up_shexp.weight");
    case TensorRole::MoeSharedDown: return layer_key(layer, "ffn_down_shexp.weight");

    // ---- PLE ----
    case TensorRole::PleConvW: return layer_key(layer, "ple_conv1d.weight");
    case TensorRole::PleDense: return layer_key(layer, "ple_value.weight");
    case TensorRole::PleKeyNorm: return layer_key(layer, "ple_norm_key.weight");
    case TensorRole::PleValueNorm: return layer_key(layer, "ple_norm_conv.weight");
    case TensorRole::PleRouting: return layer_key(layer, "ple_key.weight");
  }
  throw Error(Error::Code::Unsupported, "arch: unknown TensorRole",
              std::to_string(static_cast<int>(role)));
}

Profile Qwen4ExpMoEAdapter::build_profile(const GgufFile& file) const {
  return profile_from_gguf(file);
}

std::string Qwen4ExpMoEAdapter::tensor_name(const Profile& p, std::uint32_t layer,
                                            TensorRole role) const {
  (void)p;
  return qwen4exp_tensor_name(layer, role);
}

std::vector<std::string> Qwen4ExpMoEAdapter::expert_tensor_names(const Profile& p,
                                                                  std::uint32_t layer,
                                                                  TensorRole role) const {
  std::vector<std::string> names;
  if (!p.has_moe()) return names;
  // 只有堆叠的专家张量角色有展开；全局 / 共享专家返回空。
  const bool stacked = role == TensorRole::MoeExpDown || role == TensorRole::MoeExpGateUp;
  if (!stacked) return names;
  const std::string base = qwen4exp_tensor_name(layer, role);
  names.reserve(p.moe.n_experts);
  for (std::uint32_t e = 0; e < p.moe.n_experts; ++e) {
    // qwen4exp 的 256 个专家存在单个 3D 张量里（expert 维），用 "base#expert=<e>"
    // 表示切片；加载层按 '#' 拆分后取该专家的行带。
    names.push_back(base + "#expert=" + std::to_string(e));
  }
  return names;
}

std::vector<std::string> Qwen4ExpMoEAdapter::required_tensors(const Profile& p) const {
  return build_required(p);
}

Profile Qwen4DenseAdapter::build_profile(const GgufFile& file) const {
  return profile_from_gguf(file);
}

std::string Qwen4DenseAdapter::tensor_name(const Profile& p, std::uint32_t layer,
                                           TensorRole role) const {
  (void)p;
  return qwen4exp_tensor_name(layer, role);
}

std::vector<std::string> Qwen4DenseAdapter::expert_tensor_names(const Profile& p,
                                                                 std::uint32_t layer,
                                                                 TensorRole role) const {
  (void)p;
  (void)layer;
  (void)role;
  return {};
}

std::vector<std::string> Qwen4DenseAdapter::required_tensors(const Profile& p) const {
  return build_required(p);
}

}  // namespace pt10::arch
