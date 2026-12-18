// SPDX-License-Identifier: Apache-2.0
// ShardPlan：由 Profile × Topology × rank 唯一决定的张量切分计划（纯离线，不依赖权重/CUDA）。
//
// 切分维度（Slice 语义，见下；全部按真实 GGUF 行数 ne1 / 列数 ne0，不按 hidden 猜）：
//   1) 行切分 output-dim（column-parallel，begin/end 沿输出维 ne1，无 allreduce）：
//      AttnQ（total = 2*q_dim，q+gate 按 head 交错，head 对齐后均匀切）、AttnK/AttnV（仅当
//      tp 整除 n_kv_heads 时按头切，否则自动整份复制，见下）、QsaIndexQ、
//      MlpGate/Up、MoeSharedGate/Up、LmHead
//   2) 换位切分 input-dim（row-parallel，begin/end 沿输入维/收缩维 ne0，transposed_shard=true，
//      各 rank 得到 partial 输出，需要 allreduce）：AttnO、MlpDown、MoeSharedDown、
//      TokenEmbedding（沿 vocab 维 ne1，lookup 后 partial hidden 需 allreduce）
//   3) 整份复制（replicated=true，begin=0,end=rows）：各类 norm、router (ffn_gate_inp)、
//      QsaIndexK（真实只有单 KV 头 128 行，不可切）、GDN 线性注意力全部混音张量
//      （attn_qkv_gate / ssm_beta_alpha / ssm_out / ssm_conv1d / ssm_norm），以及 AttnK/AttnV
//      在 tp 不整除 n_kv_heads 时的自动回落（真实 n_kv_heads=2，TP4 下回落；原因：按头切只能
//      得出整头，均匀切 128 行/rank 会把一个 head_dim=256 的头劈开，语义错）。
//      GDN 全复制的原因：真实 attn_qkv_gate.weight 是 [Q(kd)|K(kd)|V(vd)|Z(vd)] 分段存储
//      （ne1 = 2*kd + 2*vd = 12288），按 key-head 组切需要重排 GGUF 布局，留 M3 优化；
//      代价约 0.5 GB/卡，框架期可接受。
//   4) 专家分片（expert_ids + 每个专家整份持有，名字后缀 #e<id>）：ffn_{gate,up,down}_exps
//
// 真实几何对照（docs/BUNDLE-QWEN4.md:100-140、tests/integration/golden）：
//   attn_q.weight [2048, 8192] = 2*16*256；attn_k/v [2048, 512] = 2*256；attn_output [4096, 2048]；
//   indexer.q_proj [2048, 512]（4 头×128）；indexer.k_proj [2048, 128]（单 KV 头）；
//   attn_qkv_gate [2048, 12288]；ssm_beta_alpha [2048, 64]；ssm_out [4096, 2048]；
//   ffn_*_shexp [2048, 512] / [512, 2048]；ffn_*_exps 3-D [.., 256 专家]；
//   token_embd/output [2048, 248320]。
//
// 张量命名沿用 ninfer-t10 生产已验证的 qwen4exp GGUF 命名
// （src/models/qwen4_exp/load/gguf_plan.cpp），层内加 "blk.<layer>." 前缀，全局张量无前缀。
// 专家张量在真实 GGUF 里是按 ne2 维融合的单个张量，这里按 ArchAdapter::expert_tensor_names
// 的约定展开成 "<base>#e<expert_id>"，调用方直接遍历 slices 即可，不必依赖命名细节。
//
// Hyper-connection（profile.has_hc()；真实 bundle hc_count=4, hc_lowrank=256, hidden=2048）：
//   含 'hc_' 命名的张量在真实 text 分片里实测共 252 个（40 层×6 + blk.40 的 6 个 +
//   blk.40.nextn.hc_head_* 3 个 + 全局 3 个）；本文件只登记 6×n_layers+3 个（n_layers=40 → 243，
//   nextn 随 MTP 整组不入表），一律按「整份复制」(replicated=true)，残差流跨 rank 复制，
//   不引入新的 allreduce；形状全部由 Profile 字段算出，不猜：
//     W  = hc_count * hidden                  （残差流宽，真实值 8192）
//     INJ = hc_lowrank + hc_count             （down_inject 输出行，真实值 260）
//   每层 6 个：blk.<l>.hc_{attn,ffn}_{down_inject[rows=INJ], up[rows=W], norm[rows=1]}
//   全局 3 个：output_hc_{down[rows=hc_lowrank], up[rows=W], norm[rows=1]}
//   （w-arch T-12 普查：output_hc_norm 宽 W=8192，不是 hidden=2048 的普通 final norm。）
//
//   T-8 用 tests/parallel/oracle/gguf_dims_probe.py 直接解析真实 text 分片（911 张量，
//   max(offset+n_bytes)+data_start == 文件大小已自洽），按 GGUF 原始 ne 顺序实测得到：
//     blk.N.hc_{attn,ffn}_down_inject.weight  Q8_0  ne=[8192, 260]   （收缩维=ne0=宽 8192）
//     blk.N.hc_{attn,ffn}_up.weight           Q8_0  ne=[256, 8192]   （收缩维=ne0=lowrank 256）
//     blk.N.hc_{attn,ffn}_norm.weight         F32   ne=[8192]        （1-D：GGUF 行语义下 rows=1）
//     output_hc_{down,up,norm}.weight         Q8_0  ne=[8192,256] / [256,8192] / [8192]
//   切分维度结论（M2 才动手，本轮不改行为）：
//     · 能切的只有 ne1：down_inject 沿 ne1=260 切（收缩维 ne0=8192 保持整份）→ 输出是 partial，
//       要 allreduce 一个 260 元素（1 KiB f32）向量；up 沿 ne1=8192 切 → 列并行无 allreduce，
//       但必须按**流边界**（2048 的整数倍）切，配套 norm 沿 ne0 同切，且要求残差流也按流分区。
//     · 不得按 hidden=2048 猜：8192 是 hc_count(4) × hidden(2048) 的「流×隐」复合维，
//       与 qkv/out/expert 沿 ne0 切的 hidden 分区不同轴；up 的收缩维也不是 2048 而是 256。
//     · down_inject 的 260 也不能按 256 切：260 = lowrank(256) + streams(4)，按 256 切会漏 4 行。
//     · v0 保持整份复制的理由：残差流跨 rank 复制（CONTRACTS 二），HC 不在 allreduce 边界上；
//       实测代价 = 每卡复制 blk.0..39 的 240 个 HC 张量共 361,922,560 B = 0.337 GiB
//       （+ 全局 output_hc_* 4,489,216 B）；blk.40 的 6 个 HC 与 3 个 nextn.hc_head_* 属 MTP，
//       n_layers=40 时不登记。required_tensors=639 不含 HC，所以必须走本文件的 HC 专分支。
//
// 调用方注意：shard_rows(name) == 0 的语义是「该张量不在本 rank 的 ShardPlan 表里」
// （例如 PLE 表、MTP nextn 张量等未覆盖张量），**不等于「不归本 rank 所有」**；
// 需要整份加载但未入表的张量由调用方自行决定加载策略。
#include "pt10/parallel.hpp"

#include <algorithm>
#include <sstream>

namespace pt10::parallel {
namespace {

using arch::LayerKind;
using arch::ModelKind;
using arch::Profile;
using arch::TensorRole;

[[noreturn]] void fail(Error::Code code, const std::string& msg) {
  throw Error(code, "shard_plan: " + msg);
}

// ---- 张量名表（见文件头：qwen4exp GGUF 命名）----
// 返回 role 对应的基础 GGUF 名（不含 "blk.<l>." 前缀，不含专家后缀）。
std::vector<const char*> role_base_names(TensorRole role) {
  switch (role) {
    case TensorRole::TokenEmbedding: return {"token_embd.weight"};
    case TensorRole::FinalNorm: return {"output_norm.weight"};  // 无 HC 时才签发；HC 走 output_hc_norm
    case TensorRole::LmHead: return {"output.weight"};
    case TensorRole::AttnQ: return {"attn_q.weight"};
    case TensorRole::AttnK: return {"attn_k.weight"};
    case TensorRole::AttnV: return {"attn_v.weight"};
    case TensorRole::AttnO: return {"attn_output.weight"};
    case TensorRole::AttnQNorm: return {"attn_q_norm.weight"};
    case TensorRole::AttnKNorm: return {"attn_k_norm.weight"};
    // 真实 GGUF / ArchAdapter 是融合命名 attn_qkv_gate.weight（qwen4exp_tensor_name）。
    case TensorRole::GdnQkv: return {"attn_qkv_gate.weight"};
    case TensorRole::GdnConvW: return {"ssm_conv1d.weight"};
    case TensorRole::GdnConvB: return {};  // qwen4exp 无 conv bias
    case TensorRole::GdnGate: return {};   // 已融合进 attn_qkv_gate.weight（无独立张量）
    case TensorRole::GdnAlog: return {"ssm_beta_alpha.weight"};
    case TensorRole::GdnDown: return {};  // 无独立张量（不是 qwen4exp 的角色）
    case TensorRole::GdnNorm: return {"ssm_norm.weight"};
    case TensorRole::GdnOut: return {"ssm_out.weight"};
    case TensorRole::QsaIndexQ: return {"indexer.q_proj.weight"};
    case TensorRole::QsaIndexK: return {"indexer.k_proj.weight"};
    case TensorRole::QsaIndexNorm: return {"indexer.q_norm.weight", "indexer.k_norm.weight"};
    case TensorRole::MlpGate: return {"ffn_gate.weight"};
    case TensorRole::MlpUp: return {"ffn_up.weight"};
    case TensorRole::MlpDown: return {"ffn_down.weight"};
    case TensorRole::MoeGate: return {"ffn_gate_inp.weight"};
    case TensorRole::MoeExpDown: return {"ffn_down_exps.weight"};
    case TensorRole::MoeExpGateUp: return {"ffn_gate_exps.weight", "ffn_up_exps.weight"};
    case TensorRole::MoeSharedGate: return {"ffn_gate_shexp.weight"};
    case TensorRole::MoeSharedUp: return {"ffn_up_shexp.weight"};
    case TensorRole::MoeSharedDown: return {"ffn_down_shexp.weight"};
    // PLE 表常驻 host RAM（src/ple，owner: w-kvple），不参与 TP 切分。
    case TensorRole::PleConvW:
    case TensorRole::PleDense:
    case TensorRole::PleKeyNorm:
    case TensorRole::PleValueNorm:
    case TensorRole::PleRouting:
      return {};
  }
  return {};
}

enum class ShardKind : std::uint8_t {
  RowSplit,         // column-parallel：输出维行切分，无 allreduce
  TransposedShard,  // row-parallel：输入/收缩维切分，transposed_shard=true，需 allreduce
  Replicated,       // 整份复制
  ExpertFull,       // 专家整份持有（配合 #e<id> 命名）
};

struct RoleSpec {
  TensorRole role;
  ShardKind kind;
  std::uint64_t total;  // RowSplit/TransposedShard: 被切维度的总量；Replicated: 总行数；ExpertFull: 行数
};

// [begin,end) 均匀切分（余数给前 rem 个 rank）。
void split_range(std::uint64_t total, std::uint32_t parts, std::uint32_t idx, std::uint64_t& begin,
                 std::uint64_t& end) {
  const std::uint64_t base = total / parts;
  const std::uint64_t rem = total % parts;
  begin = static_cast<std::uint64_t>(idx) * base + std::min<std::uint64_t>(idx, rem);
  end = begin + base + (idx < rem ? 1 : 0);
}

std::uint64_t req(std::uint64_t v, const char* what) {
  if (v == 0) fail(Error::Code::Contract, std::string("profile field is zero: ") + what);
  return v;
}

// 每层的 (role, kind, total) 规则表。tp 用于按头对齐判定（见文件头）。
void add_layer_roles(const Profile& p, std::uint32_t tp, std::uint32_t layer,
                     std::vector<RoleSpec>& out) {
  const auto& attn = p.attn;
  const bool has_kinds = layer < p.layer_kinds.size();
  LayerKind lk = has_kinds ? p.layer_kinds[layer] : LayerKind::FullAttn;
  bool gdn = (lk == LayerKind::LinearAttn);
  if (!has_kinds) {
    // 无 layer_kinds 时按 dims 推断 (GDN 与全注意力二选一)。
    gdn = (attn.gdn_num_v_heads > 0 && attn.gdn_num_k_heads > 0 && attn.n_heads == 0);
  }
  if (gdn) {
    // GDN 融合张量全部 Replicated（attn_qkv_gate [Q|K|V|Z] 分段存储，按 key-head 组切需重排
    // GGUF 布局，留 M3；见文件头）。
    const std::uint64_t qk = req(attn.gdn_num_k_heads, "attn.gdn_num_k_heads") *
                             req(attn.gdn_head_qk, "attn.gdn_head_qk");
    const std::uint64_t v = req(attn.gdn_num_v_heads, "attn.gdn_num_v_heads") *
                            req(attn.gdn_head_v, "attn.gdn_head_v");
    out.push_back({TensorRole::GdnQkv, ShardKind::Replicated, 2 * qk + 2 * v});
    out.push_back({TensorRole::GdnAlog, ShardKind::Replicated, 2 * attn.gdn_num_v_heads});
    out.push_back({TensorRole::GdnConvW, ShardKind::Replicated, 1});
    out.push_back({TensorRole::GdnNorm, ShardKind::Replicated, 1});
    out.push_back({TensorRole::GdnOut, ShardKind::Replicated, v});
  } else {
    const std::uint64_t heads = req(attn.n_heads, "attn.n_heads");
    const std::uint64_t hd = req(attn.head_dim, "attn.head_dim");
    const std::uint64_t kvh = req(attn.n_kv_heads, "attn.n_kv_heads");
    // AttnQ 真实行数 = 2*q_dim（q + gate 按 head 交错存储）。只有 tp 整除 n_heads 时
    // 均匀切才落在 head 边界上；否则回落整份复制（同样记录在 replicated 上）。
    if (heads % tp == 0) {
      out.push_back({TensorRole::AttnQ, ShardKind::RowSplit, 2 * heads * hd});
    } else {
      out.push_back({TensorRole::AttnQ, ShardKind::Replicated, 2 * heads * hd});
    }
    // AttnK/V 按头切：tp 整除 n_kv_heads 才切，否则自动 Replicated（真实 n_kv_heads=2，
    // TP4 回落；避免把 head_dim=256 的头劈开）。
    if (kvh % tp == 0) {
      out.push_back({TensorRole::AttnK, ShardKind::RowSplit, kvh * hd});
      out.push_back({TensorRole::AttnV, ShardKind::RowSplit, kvh * hd});
    } else {
      out.push_back({TensorRole::AttnK, ShardKind::Replicated, kvh * hd});
      out.push_back({TensorRole::AttnV, ShardKind::Replicated, kvh * hd});
    }
    out.push_back({TensorRole::AttnO, ShardKind::TransposedShard, heads * hd});
    out.push_back({TensorRole::AttnQNorm, ShardKind::Replicated, 1});
    out.push_back({TensorRole::AttnKNorm, ShardKind::Replicated, 1});
    if (attn.qsa_enabled && attn.qsa_index_heads > 0 && attn.qsa_index_rope_dim > 0) {
      const std::uint64_t idx_rows =
          static_cast<std::uint64_t>(attn.qsa_index_heads) * attn.qsa_index_rope_dim;
      out.push_back({TensorRole::QsaIndexQ, ShardKind::RowSplit, idx_rows});
      // 真实 indexer.k_proj 只有单 KV 头（rows = qsa_index_rope_dim = 128），不可 TP 切。
      out.push_back(
          {TensorRole::QsaIndexK, ShardKind::Replicated, attn.qsa_index_rope_dim});
      out.push_back({TensorRole::QsaIndexNorm, ShardKind::Replicated, 1});
    }
  }

  // FFN：MoE（Qwen4ExpMoE 且 layer >= first_layer）或 dense MLP（含 Qwen4Dense）。
  const bool moe_layer = p.has_moe() && layer >= p.moe.first_layer;
  if (moe_layer) {
    if (p.moe.n_experts == 0) fail(Error::Code::Contract, "moe.n_experts is zero");
    out.push_back({TensorRole::MoeGate, ShardKind::Replicated, p.moe.n_experts});
    const std::uint64_t shared_inter =
        p.moe.intermediate > 0 ? p.moe.intermediate : p.mlp.intermediate;
    if (p.moe.shared_experts > 0 && shared_inter > 0) {
      // 注意：Profile 未保存 shared expert 的独立 intermediate，按 expert intermediate 处理。
      out.push_back({TensorRole::MoeSharedGate, ShardKind::RowSplit, shared_inter});
      out.push_back({TensorRole::MoeSharedUp, ShardKind::RowSplit, shared_inter});
      out.push_back({TensorRole::MoeSharedDown, ShardKind::TransposedShard, shared_inter});
    }
    // 专家张量由 expert_ids 单独展开（见 build_shard_plan），这里不放入普通规则表。
  } else if (p.mlp.intermediate > 0) {
    out.push_back({TensorRole::MlpGate, ShardKind::RowSplit, p.mlp.intermediate});
    out.push_back({TensorRole::MlpUp, ShardKind::RowSplit, p.mlp.intermediate});
    out.push_back({TensorRole::MlpDown, ShardKind::TransposedShard, p.mlp.intermediate});
  }
}

std::string prefix_for(std::uint32_t layer, bool per_layer) {
  if (!per_layer) return {};
  return "blk." + std::to_string(layer) + ".";
}

}  // namespace

std::uint64_t ShardPlan::shard_rows(const std::string& tensor_name) const {
  for (const Slice& s : slices) {
    if (s.tensor_name == tensor_name) return s.end - s.begin;
  }
  return 0;
}

bool ShardPlan::owns_layer(std::uint32_t layer) const noexcept {
  return std::find(layers.begin(), layers.end(), layer) != layers.end();
}

ShardPlan build_shard_plan(const arch::Profile& p, const Topology& t, std::uint32_t rank) {
  const std::uint32_t n_ranks = t.n_ranks();
  if (t.tp == 0 || t.pp == 0) fail(Error::Code::InvalidArgument, "topology has zero tp/pp");
  if (n_ranks > 16) fail(Error::Code::InvalidArgument, "topology needs > 16 ranks (unsupported)");
  if (t.device_ids.size() != n_ranks) {
    std::ostringstream os;
    os << "topology.device_ids has " << t.device_ids.size() << " entries, need tp*pp=" << n_ranks;
    fail(Error::Code::InvalidArgument, os.str());
  }
  if (rank >= n_ranks) {
    fail(Error::Code::InvalidArgument,
         "rank " + std::to_string(rank) + " >= n_ranks " + std::to_string(n_ranks));
  }
  if (p.n_layers == 0) fail(Error::Code::Contract, "profile.n_layers is zero");

  // 每 stage 层数：显式 stage_layers 或按 n_layers 均匀切（余数给前面的 stage）。
  std::vector<std::uint32_t> stage_counts(t.pp, 0);
  if (!t.stage_layers.empty()) {
    if (t.stage_layers.size() != t.pp) {
      fail(Error::Code::InvalidArgument, "stage_layers size != pp");
    }
    std::uint64_t sum = 0;
    for (std::uint32_t c : t.stage_layers) {
      if (c == 0) fail(Error::Code::InvalidArgument, "stage_layers has a zero entry");
      sum += c;
    }
    if (sum != p.n_layers) {
      std::ostringstream os;
      os << "stage_layers sum " << sum << " != profile.n_layers " << p.n_layers;
      fail(Error::Code::Parallel, os.str());
    }
    stage_counts = t.stage_layers;
  } else {
    const std::uint32_t base = p.n_layers / t.pp;
    const std::uint32_t rem = p.n_layers % t.pp;
    for (std::uint32_t s = 0; s < t.pp; ++s) stage_counts[s] = base + (s < rem ? 1 : 0);
    if (stage_counts[0] == 0) {
      fail(Error::Code::Parallel, "pp larger than n_layers with uniform split");
    }
  }

  ShardPlan plan;
  plan.rank = rank;
  plan.device_id = t.device_ids[rank];
  plan.tp_rank = rank % t.tp;
  plan.pp_stage = rank / t.tp;

  // 层区间（连续）。
  std::uint32_t start = 0;
  for (std::uint32_t s = 0; s < plan.pp_stage; ++s) start += stage_counts[s];
  for (std::uint32_t l = start; l < start + stage_counts[plan.pp_stage]; ++l) plan.layers.push_back(l);

  // 专家分片：连续块，余数给前 rem 个 tp_rank；所有 MoE 层共用同一专家集合。
  if (p.has_moe() && p.moe.n_experts > 0) {
    const std::uint32_t ne = p.moe.n_experts;
    const std::uint32_t base = ne / t.tp;
    const std::uint32_t rem = ne % t.tp;
    const std::uint32_t first =
        plan.tp_rank * base + std::min(plan.tp_rank, rem);
    const std::uint32_t count = base + (plan.tp_rank < rem ? 1u : 0u);
    for (std::uint32_t k = 0; k < count; ++k) plan.expert_ids.push_back(first + k);
  }

  auto emit = [&](const std::string& prefix, const RoleSpec& spec) {
    const std::vector<const char*> bases = role_base_names(spec.role);
    for (const char* base : bases) {
      ShardPlan::Slice s;
      s.tensor_name = prefix + base;
      switch (spec.kind) {
        case ShardKind::RowSplit:
        case ShardKind::TransposedShard:
          split_range(spec.total, t.tp, plan.tp_rank, s.begin, s.end);
          s.transposed_shard = (spec.kind == ShardKind::TransposedShard);
          break;
        case ShardKind::Replicated:
          s.begin = 0;
          s.end = spec.total;
          s.replicated = true;
          break;
        case ShardKind::ExpertFull:
          s.begin = 0;
          s.end = spec.total;
          break;
      }
      plan.slices.push_back(std::move(s));
    }
  };

  // ---- 全局张量 ----
  if (p.vocab > 0 && p.hidden > 0) {
    // embedding: 沿 vocab 维切（lookup 后 partial hidden 需 allreduce -> transposed_shard）
    emit("", {TensorRole::TokenEmbedding, ShardKind::TransposedShard, p.vocab});
    // lm_head: 沿 vocab 维切（各 rank 产出 logits 切片，采样/gather 侧合并）
    emit("", {TensorRole::LmHead, ShardKind::RowSplit, p.vocab});
  }
  // 全局 final norm：HC 模型的归一化在 output_hc_norm.weight（由下方 HC 分支签发），
  // 无独立 output_norm.weight；非 HC 模型才签发 output_norm.weight。
  if (!p.has_hc()) emit("", {TensorRole::FinalNorm, ShardKind::Replicated, 1});

  // ---- 逐层 ----
  for (std::uint32_t l : plan.layers) {
    const std::string prefix = prefix_for(l, true);
    std::vector<RoleSpec> specs;
    add_layer_roles(p, t.tp, l, specs);
    for (const RoleSpec& spec : specs) emit(prefix, spec);

    // MoE 专家张量：本 rank 常驻的每个专家整份持有，名字加 #e<id>。
    const bool moe_layer = p.has_moe() && l >= p.moe.first_layer;
    if (moe_layer) {
      const std::uint64_t exp_inter = p.moe.intermediate;
      if (exp_inter == 0) fail(Error::Code::Contract, "moe.intermediate is zero");
      for (std::uint32_t e : plan.expert_ids) {
        const std::string suffix = "#e" + std::to_string(e);
        for (const char* base : role_base_names(TensorRole::MoeExpGateUp)) {
          ShardPlan::Slice s;
          s.tensor_name = prefix + base + suffix;
          s.begin = 0;
          s.end = exp_inter;
          plan.slices.push_back(std::move(s));
        }
        {
          ShardPlan::Slice s;
          s.tensor_name = prefix + "ffn_down_exps.weight" + suffix;
          s.begin = 0;
          s.end = p.hidden;
          plan.slices.push_back(std::move(s));
        }
      }
    }
  }

  // ---- Hyper-connection：v0 整份复制（形状由 Profile.has_hc() 字段算出，不猜）----
  if (p.has_hc()) {
    const std::uint64_t W = static_cast<std::uint64_t>(p.hc_count) * p.hidden;
    const std::uint64_t INJ = static_cast<std::uint64_t>(p.hc_lowrank) + p.hc_count;
    struct HcSpec { const char* name; std::uint64_t rows; };
    const HcSpec per_layer[] = {
        {"hc_attn_down_inject.weight", INJ}, {"hc_attn_up.weight", W}, {"hc_attn_norm.weight", 1},
        {"hc_ffn_down_inject.weight", INJ},  {"hc_ffn_up.weight", W},  {"hc_ffn_norm.weight", 1},
    };
    for (std::uint32_t l : plan.layers) {
      const std::string prefix = prefix_for(l, true);
      for (const HcSpec& h : per_layer) {
        ShardPlan::Slice s;
        s.tensor_name = prefix + h.name;
        s.begin = 0;
        s.end = h.rows;
        s.replicated = true;
        plan.slices.push_back(std::move(s));
      }
    }
    const HcSpec global[] = {
        {"output_hc_down.weight", p.hc_lowrank},
        {"output_hc_up.weight", W},
        {"output_hc_norm.weight", 1},
    };
    for (const HcSpec& h : global) {
      ShardPlan::Slice s;
      s.tensor_name = h.name;
      s.begin = 0;
      s.end = h.rows;
      s.replicated = true;
      plan.slices.push_back(std::move(s));
    }
  }
  return plan;
}

}  // namespace pt10::parallel
