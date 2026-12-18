// SPDX-License-Identifier: Apache-2.0
// T-3 / M2-3 Phase A 离线单测：TpWeightProvider（分片权重视图）与 shard_plan 真实几何修正。
//
// 覆盖：
//   1) 合成 MoE profile：2TP+2PP 与 TP4 的 RowSplit / ColSplit / VocabSplit / ExpertFull /
//      Replicated 视图；覆盖不重不漏；shard_rows 与视图长度一致；PP 另一 stage 层 owned=false。
//   2) 真实 Qwen4-35B 几何 profile（hidden=2048, n_heads=16, n_kv_heads=2, head_dim=256,
//      vocab=248320, GDN 16/32×128, 256 专家, HC 4/256, 中间维 512）对照
//      docs/BUNDLE-QWEN4.md 的真实 ne0/ne1：TP4 与 TP2 下每个张量的区间/模式/allreduce 宽度。
//   3) 硬校验：slice 越界、dims 为 0、规则与 ShardPlan 冲突、owned 层缺表 → 报错；
//      未入表张量（PLE/nextn/全局未知）按整份 Replicated。
//   4) HC 一律 Replicated；GDN 融合张量 Phase A 一律 Replicated + 原因说明。
#include "pt10/parallel.hpp"
#include "tp_forward.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

using namespace pt10;
using namespace pt10::parallel;

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond)                                                               \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(cond)) {                                                                \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                 \
      ++g_fail;                                                                   \
    }                                                                             \
  } while (0)

#define CHECK_EQ(a, b)                                                            \
  do {                                                                            \
    ++g_checks;                                                                   \
    auto va = (a);                                                                \
    auto vb = (b);                                                                \
    if (!(va == vb)) {                                                            \
      ++g_fail;                                                                   \
      std::ostringstream os;                                                      \
      os << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #a " == " #b "  ("     \
         << va << " vs " << vb << ")";                                            \
      std::printf("%s\n", os.str().c_str());                                      \
    }                                                                             \
  } while (0)

template <typename F>
static bool throws_code(F&& fn, Error::Code code) {
  try {
    fn();
  } catch (const Error& e) {
    return e.code() == code;
  } catch (...) {
    return false;
  }
  return false;
}

static arch::Profile make_moe_profile(std::uint32_t n_layers, std::uint32_t n_experts) {
  arch::Profile p;
  p.kind = arch::ModelKind::Qwen4ExpMoE;
  p.gguf_architecture = "qwen4exp";
  p.model_name = "synthetic-moe";
  p.n_layers = n_layers;
  p.hidden = 256;
  p.vocab = 1002;
  p.context_train = 8192;
  auto& a = p.attn;
  a.n_heads = 8;
  a.n_kv_heads = 2;
  a.head_dim = 64;
  a.qsa_enabled = true;
  a.qsa_index_heads = 2;
  a.qsa_index_rope_dim = 32;
  a.gdn_num_k_heads = 4;
  a.gdn_num_v_heads = 4;
  a.gdn_head_qk = 64;
  a.gdn_head_v = 64;
  a.gdn_conv_kernel = 4;
  a.rope_theta = 1.0e7f;
  p.mlp.intermediate = 512;
  p.mlp.activation = "silu";
  p.moe.n_experts = n_experts;
  p.moe.experts_per_token = 2;
  p.moe.shared_experts = 1;
  p.moe.intermediate = 256;
  p.moe.first_layer = 2;
  p.moe.score_function = "softmax";
  p.ple.enabled = false;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    p.layer_kinds.push_back((l % 2 == 0) ? arch::LayerKind::LinearAttn
                                         : arch::LayerKind::FullAttn);
    p.layer_has_ple.push_back(false);
  }
  return p;
}

// 真实 Qwen4-35B-A3B 几何（docs/BUNDLE-QWEN4.md:40-140）。
// 2 层：layer0 = GDN + MoE，layer1 = FullAttn(QSA) + MoE。
static arch::Profile make_real_profile() {
  arch::Profile p;
  p.kind = arch::ModelKind::Qwen4ExpMoE;
  p.gguf_architecture = "qwen4exp";
  p.model_name = "qwen4-35b-a3b";
  p.n_layers = 2;
  p.hidden = 2048;
  p.vocab = 248320;
  p.context_train = 1048576;
  auto& a = p.attn;
  a.n_heads = 16;
  a.n_kv_heads = 2;
  a.head_dim = 256;
  a.qsa_enabled = true;
  a.qsa_index_heads = 4;
  a.qsa_index_rope_dim = 128;
  a.qsa_index_topk = 2048;
  a.gdn_num_k_heads = 16;
  a.gdn_num_v_heads = 32;
  a.gdn_head_qk = 128;
  a.gdn_head_v = 128;
  a.gdn_conv_kernel = 4;
  a.rope_theta = 1.0e7f;
  p.mlp.intermediate = 512;
  p.moe.n_experts = 256;
  p.moe.experts_per_token = 8;
  p.moe.shared_experts = 1;
  p.moe.intermediate = 512;
  p.moe.first_layer = 0;
  p.moe.score_function = "softmax";
  p.hc_count = 4;
  p.hc_lowrank = 256;
  p.ple.enabled = false;
  p.layer_kinds = {arch::LayerKind::LinearAttn, arch::LayerKind::FullAttn};
  p.layer_has_ple = {false, false};
  return p;
}

// 各 rank 的区间并集必须恰好覆盖 [0,total) 且不重叠。
static bool ranges_cover(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& rs,
                         std::uint64_t total) {
  std::vector<char> cover(static_cast<std::size_t>(total), 0);
  for (const auto& r : rs) {
    if (r.first >= r.second || r.second > total) return false;
    for (std::uint64_t i = r.first; i < r.second; ++i) {
      if (cover[static_cast<std::size_t>(i)]) return false;
      cover[static_cast<std::size_t>(i)] = 1;
    }
  }
  for (char c : cover) {
    if (!c) return false;
  }
  return true;
}

// ---------------- 合成 MoE：2TP+2PP 与 TP4 ----------------

static void test_synthetic_moe_2tp2pp() {
  const arch::Profile p = make_moe_profile(/*n_layers=*/6, /*n_experts=*/8);
  const Topology t = parse_topology("2tp2pp:stage=3,3:dev=0,1,2,3", 4);
  const std::uint64_t H = p.hidden;            // 256
  const std::uint64_t Q = 2ull * 8 * 64;       // attn_q 行数 = 2*q_dim = 1024
  const std::uint64_t KV = 2ull * 64;          // attn_k/v 行数 = 128
  const std::uint64_t V = p.vocab;             // 1002
  const std::uint64_t I = p.mlp.intermediate;  // 512
  const std::uint64_t IS = p.moe.intermediate; // 256
  const std::uint64_t QK = 4ull * 64;          // GDN kd = 256
  const std::uint64_t VD = 4ull * 64;          // GDN vd = 256

  std::vector<TpWeightProvider> pv;
  std::vector<ShardPlan> plans;
  for (std::uint32_t r = 0; r < 4; ++r) {
    plans.push_back(build_shard_plan(p, t, r));
    pv.emplace_back(plans.back(), t);
  }
  // 构造参数/访问器
  CHECK_EQ(pv[0].tp(), 2u);
  CHECK_EQ(pv[0].tp_rank(), 0u);
  CHECK_EQ(pv[1].tp_rank(), 1u);
  CHECK_EQ(pv[2].tp_rank(), 0u);
  CHECK_EQ(pv[2].pp_stage(), 1u);
  CHECK_EQ(pv[0].n_ranks(), 4u);
  CHECK(pv[0].owns_layer(0) && pv[0].owns_layer(2) && !pv[0].owns_layer(3));
  CHECK(pv[2].owns_layer(3) && !pv[2].owns_layer(0));
  CHECK_EQ(std::string(to_string(TpShardMode::ColSplit)), std::string("ColSplit"));

  // -- 行切：attn_q（layer 1，全注意力）--
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
    for (int r = 0; r < 2; ++r) {  // stage0 rank0/rank1
      TpWeightView v = pv[r].view_layer(1, "attn_q.weight", H, Q);
      CHECK(v.listed && v.owned);
      CHECK(v.mode == TpShardMode::RowSplit);
      CHECK_EQ(v.total_rows, Q);
      CHECK_EQ(v.total_cols, H);
      CHECK_EQ(v.rows_end - v.rows_begin, plans[r].shard_rows("blk.1.attn_q.weight"));
      CHECK_EQ(v.cols_begin, 0u);
      CHECK_EQ(v.cols_end, H);
      CHECK(!v.needs_allreduce);
      CHECK_EQ(v.allreduce_floats, 0u);
      rs.emplace_back(v.rows_begin, v.rows_end);
    }
    CHECK(ranges_cover(rs, Q));
    // stage1 rank2 的 layer1 不归它 -> owned=false
    TpWeightView o = pv[2].view_layer(1, "attn_q.weight", H, Q);
    CHECK(!o.owned);
    CHECK_EQ(o.rows_begin, 0u);
    CHECK_EQ(o.rows_end, 0u);
    CHECK(o.reason.find("pp stage") != std::string::npos);
  }

  // -- 行切：attn_k（tp2 整除 n_kv_heads=2 -> 按头切）--
  {
    TpWeightView k0 = pv[0].view_layer(1, "attn_k.weight", H, KV);
    TpWeightView k1 = pv[1].view_layer(1, "attn_k.weight", H, KV);
    CHECK(k0.mode == TpShardMode::RowSplit && k1.mode == TpShardMode::RowSplit);
    CHECK_EQ(k0.rows_begin, 0u);
    CHECK_EQ(k0.rows_end, 64u);
    CHECK_EQ(k1.rows_begin, 64u);
    CHECK_EQ(k1.rows_end, 128u);
  }

  // -- 列切：attn_output（ne0 = q_dim = 512, ne1 = hidden）→ partial + allreduce(hidden) --
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cs;
    for (int r = 0; r < 2; ++r) {
      TpWeightView v = pv[r].view_layer(1, "attn_output.weight", 8ull * 64, H);
      CHECK(v.mode == TpShardMode::ColSplit);
      CHECK_EQ(v.rows_begin, 0u);
      CHECK_EQ(v.rows_end, H);
      CHECK(v.needs_allreduce);
      CHECK_EQ(v.allreduce_floats, H);
      CHECK_EQ(v.cols_end - v.cols_begin, plans[r].shard_rows("blk.1.attn_output.weight"));
      cs.emplace_back(v.cols_begin, v.cols_end);
    }
    CHECK(ranges_cover(cs, 8ull * 64));
  }

  // -- 稠密 MLP（layer 1 < first_layer=2）：gate/up RowSplit(I)，down ColSplit(I)+allreduce(H) --
  {
    TpWeightView g0 = pv[0].view_layer(1, "ffn_gate.weight", H, I);
    TpWeightView g1 = pv[1].view_layer(1, "ffn_gate.weight", H, I);
    CHECK(g0.mode == TpShardMode::RowSplit && g1.mode == TpShardMode::RowSplit);
    CHECK_EQ(g0.rows_end - g0.rows_begin, I / 2);
    CHECK_EQ(g1.rows_begin, I / 2);
    TpWeightView u0 = pv[0].view_layer(1, "ffn_up.weight", H, I);
    CHECK_EQ(u0.rows_begin, g0.rows_begin);
    CHECK_EQ(u0.rows_end, g0.rows_end);
    TpWeightView d0 = pv[0].view_layer(1, "ffn_down.weight", I, H);
    TpWeightView d1 = pv[1].view_layer(1, "ffn_down.weight", I, H);
    CHECK(d0.mode == TpShardMode::ColSplit && d1.mode == TpShardMode::ColSplit);
    // down 的列区间必须与 gate/up 的行区间一一对齐（同一 split_range）
    CHECK_EQ(d0.cols_begin, g0.rows_begin);
    CHECK_EQ(d0.cols_end, g0.rows_end);
    CHECK_EQ(d1.cols_begin, g1.rows_begin);
    CHECK_EQ(d1.cols_end, g1.rows_end);
    CHECK(d0.needs_allreduce);
    CHECK_EQ(d0.allreduce_floats, H);
  }

  // -- MoE 层（layer 2）：shared expert RowSplit/ColSplit，router Replicated --
  {
    TpWeightView sg = pv[0].view_layer(2, "ffn_gate_shexp.weight", H, IS);
    TpWeightView sg1 = pv[1].view_layer(2, "ffn_gate_shexp.weight", H, IS);
    CHECK(sg.mode == TpShardMode::RowSplit);
    CHECK_EQ(sg.rows_end - sg.rows_begin, IS / 2);
    CHECK_EQ(sg1.rows_begin, IS / 2);
    TpWeightView sd = pv[0].view_layer(2, "ffn_down_shexp.weight", IS, H);
    TpWeightView sd1 = pv[1].view_layer(2, "ffn_down_shexp.weight", IS, H);
    CHECK(sd.mode == TpShardMode::ColSplit && sd.needs_allreduce);
    CHECK_EQ(sd.cols_begin, sg.rows_begin);
    CHECK_EQ(sd.cols_end, sg.rows_end);
    CHECK_EQ(sd1.cols_begin, sg1.rows_begin);
    TpWeightView rt = pv[0].view_layer(2, "ffn_gate_inp.weight", H, 8);
    CHECK(rt.mode == TpShardMode::Replicated && rt.listed);
    CHECK_EQ(rt.rows_end, 8u);
    CHECK(!rt.needs_allreduce);
    CHECK(rt.reason.find("router") != std::string::npos);
  }

  // -- 专家：#e<id> 整份持有；down_exps 输出 partial 需 allreduce(hidden) --
  {
    // 8 experts / tp=2 -> rank0 {0..3}, rank1 {4..7}
    TpWeightView e0 = pv[0].view_layer(2, "ffn_gate_exps.weight#e0", H, IS);
    CHECK(e0.mode == TpShardMode::Expert && e0.owned && e0.listed);
    CHECK_EQ(e0.rows_begin, 0u);
    CHECK_EQ(e0.rows_end, IS);
    CHECK(!e0.needs_allreduce);
    TpWeightView e4 = pv[0].view_layer(2, "ffn_gate_exps.weight#e4", H, IS);
    CHECK(e4.mode == TpShardMode::Expert && !e4.owned);
    CHECK_EQ(e4.rows_end, 0u);
    CHECK(e4.reason.find("tp rank") != std::string::npos);
    TpWeightView e5 = pv[1].view_layer(2, "ffn_gate_exps.weight#e5", H, IS);
    CHECK(e5.owned);
    TpWeightView d3 = pv[0].view_layer(2, "ffn_down_exps.weight#e3", IS, H);
    CHECK(d3.mode == TpShardMode::Expert && d3.owned);
    CHECK(d3.needs_allreduce);
    CHECK_EQ(d3.allreduce_floats, H);
    // 另一 stage 的 MoE 层：owned=false（不是专家归属问题）
    TpWeightView e_stage = pv[0].view_layer(4, "ffn_gate_exps.weight#e0", H, IS);
    CHECK(!e_stage.owned);
    CHECK(e_stage.reason.find("pp stage") != std::string::npos);
    // 无 #e 后缀的专家张量名 → Contract
    CHECK(throws_code([&] { (void)pv[0].view_layer(2, "ffn_gate_exps.weight", H, IS); },
                      Error::Code::Contract));
    // 专家切片行数越界（dims 给少）→ Contract
    CHECK(throws_code([&] { (void)pv[0].view_layer(2, "ffn_down_exps.weight#e0", IS, H - 1); },
                      Error::Code::Contract));
  }

  // -- GDN 层（layer 0）：融合张量 Phase A 全部 Replicated --
  {
    TpWeightView g = pv[0].view_layer(0, "attn_qkv_gate.weight", H, 2 * QK + 2 * VD);
    CHECK(g.mode == TpShardMode::Replicated && g.listed && g.owned);
    CHECK_EQ(g.rows_begin, 0u);
    CHECK_EQ(g.rows_end, 2 * QK + 2 * VD);
    CHECK_EQ(g.cols_end, H);
    CHECK(!g.needs_allreduce);
    CHECK(g.reason.find("GDN") != std::string::npos);
    TpWeightView ba = pv[0].view_layer(0, "ssm_beta_alpha.weight", H, 8);
    CHECK(ba.mode == TpShardMode::Replicated && ba.listed);
    TpWeightView so = pv[0].view_layer(0, "ssm_out.weight", VD, H);
    CHECK(so.mode == TpShardMode::Replicated && so.listed);
    CHECK_EQ(so.cols_end, VD);
    TpWeightView cn = pv[0].view_layer(0, "ssm_norm.weight", 128, 1);
    CHECK(cn.mode == TpShardMode::Replicated && cn.listed);
    // 老名字 attn_qkv.weight 不在表里、层归本 rank -> Contract（防命名漂移回归）
    CHECK(throws_code([&] { (void)pv[0].view_layer(0, "attn_qkv.weight", H, 2 * QK + VD); },
                      Error::Code::Contract));
    // 幻影 attn_gate.weight 同样不在表里
    CHECK(throws_code([&] { (void)pv[0].view_layer(0, "attn_gate.weight", H, VD); },
                      Error::Code::Contract));
  }

  // -- indexer：q 行切，k 单 KV 头 Replicated；norm 两张 Replicated --
  {
    TpWeightView iq0 = pv[0].view_layer(1, "indexer.q_proj.weight", H, 64);
    TpWeightView iq1 = pv[1].view_layer(1, "indexer.q_proj.weight", H, 64);
    CHECK(iq0.mode == TpShardMode::RowSplit && iq1.mode == TpShardMode::RowSplit);
    CHECK_EQ(iq0.rows_end - iq0.rows_begin, 32u);
    CHECK_EQ(iq1.rows_begin, 32u);
    TpWeightView ik = pv[0].view_layer(1, "indexer.k_proj.weight", H, 32);
    CHECK(ik.mode == TpShardMode::Replicated && ik.listed);
    CHECK_EQ(ik.rows_end, 32u);
    CHECK(ik.reason.find("single KV head") != std::string::npos);
    TpWeightView iqn = pv[0].view_layer(1, "indexer.q_norm.weight", 32, 1);
    TpWeightView ikn = pv[0].view_layer(1, "indexer.k_norm.weight", 32, 1);
    CHECK(iqn.mode == TpShardMode::Replicated && iqn.listed);
    CHECK(ikn.mode == TpShardMode::Replicated && ikn.listed);
  }

  // -- 全局：token_embd VocabSplit + allreduce(hidden)；lm_head RowSplit；final norm Replicated --
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
    for (int r = 0; r < 2; ++r) {
      TpWeightView e = pv[r].view("token_embd.weight", H, V);
      CHECK(e.mode == TpShardMode::VocabSplit && e.listed && e.owned);
      CHECK_EQ(e.cols_begin, 0u);
      CHECK_EQ(e.cols_end, H);
      CHECK(e.needs_allreduce);
      CHECK_EQ(e.allreduce_floats, H);  // lookup 出的 partial hidden
      CHECK_EQ(e.rows_end - e.rows_begin, plans[r].shard_rows("token_embd.weight"));
      rs.emplace_back(e.rows_begin, e.rows_end);
      TpWeightView o = pv[r].view("output.weight", H, V);
      CHECK(o.mode == TpShardMode::RowSplit && !o.needs_allreduce);
      CHECK_EQ(o.rows_begin, e.rows_begin);
      CHECK_EQ(o.rows_end, e.rows_end);
    }
    CHECK(ranges_cover(rs, V));
    TpWeightView fn = pv[0].view("output_norm.weight", H, 1);
    CHECK(fn.mode == TpShardMode::Replicated && fn.listed);
    // 非 HC 模型：output_norm 有表项；output_hc_* 不在表 → 未入表 Replicated
    CHECK(fn.reason.find("final norm") != std::string::npos);
  }

  // -- 未入表张量：PLE / nextn / 全局未知 → Replicated listed=false owned=true --
  {
    TpWeightView ple = pv[0].view_layer(1, "ple_key.weight", 2048, 8192);
    CHECK(ple.mode == TpShardMode::Replicated && !ple.listed && ple.owned);
    CHECK_EQ(ple.rows_end, 8192u);
    TpWeightView nx = pv[0].view_layer(4, "nextn.eh_proj.weight", 2048, 4096);
    CHECK(nx.mode == TpShardMode::Replicated && !nx.listed && nx.owned);
    TpWeightView gl = pv[0].view("per_layer_token_embd.weight", 128, 160003584);
    CHECK(gl.mode == TpShardMode::Replicated && !gl.listed && gl.owned);
    CHECK_EQ(gl.rows_end, 160003584u);
  }

  // -- 硬校验：dims 为 0 / 越界 / 与 ShardPlan 模式冲突 --
  {
    CHECK(throws_code([&] { (void)pv[0].view_layer(1, "attn_q.weight", 0, Q); },
                      Error::Code::InvalidArgument));
    CHECK(throws_code([&] { (void)pv[0].view_layer(1, "attn_q.weight", H, 0); },
                      Error::Code::InvalidArgument));
    // attn_q 真实行数只给一半（旧的 heads*hd=512 错误口径）→ rank1 slice.end=1024>512 -> Contract
    CHECK(throws_code([&] { (void)pv[1].view_layer(1, "attn_q.weight", H, 512); },
                      Error::Code::Contract));
    // attn_output 列数给少 -> Contract
    CHECK(throws_code([&] { (void)pv[1].view_layer(1, "attn_output.weight", 256, H); },
                      Error::Code::Contract));
    // token_embd vocab 给少 -> Contract
    CHECK(throws_code([&] { (void)pv[1].view("token_embd.weight", H, 900); },
                      Error::Code::Contract));
    // 规则与 ShardPlan 冲突（把 RowSplit 规则套到 transposed 表项）：用假 plan 构造
    ShardPlan fake = plans[0];
    for (auto& s : fake.slices) {
      if (s.tensor_name == "blk.1.attn_q.weight") {
        s.transposed_shard = true;  // 人为制造冲突
      }
    }
    TpWeightProvider fp(fake, t);
    CHECK(throws_code([&] { (void)fp.view_layer(1, "attn_q.weight", H, Q); },
                      Error::Code::Contract));
  }
}

// ---------------- 合成 MoE：TP4（含 AttnK/V 自动回落）----------------

static void test_synthetic_moe_tp4() {
  const arch::Profile p = make_moe_profile(4, 256);
  const Topology t = parse_topology("tp4", 4);
  const std::uint64_t H = p.hidden;
  const std::uint64_t Q = 2ull * 8 * 64;   // 1024
  const std::uint64_t KV = 2ull * 64;      // 128
  const std::uint64_t I = p.mlp.intermediate;

  std::vector<ShardPlan> plans;
  for (std::uint32_t r = 0; r < 4; ++r) plans.push_back(build_shard_plan(p, t, r));

  std::vector<TpWeightProvider> pv;
  for (int r = 0; r < 4; ++r) pv.emplace_back(plans[static_cast<std::size_t>(r)], t);

  // attn_q：4 rank 平分 1024 -> 256/rank，覆盖完整
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
    for (int r = 0; r < 4; ++r) {
      TpWeightView v = pv[r].view_layer(1, "attn_q.weight", H, Q);
      CHECK(v.mode == TpShardMode::RowSplit);
      CHECK_EQ(v.rows_end - v.rows_begin, 256u);
      rs.emplace_back(v.rows_begin, v.rows_end);
    }
    CHECK(ranges_cover(rs, Q));
  }
  // attn_k / attn_v：n_kv_heads=2 不被 4 整除 -> 自动 Replicated，reason 说明回落
  {
    for (int r = 0; r < 4; ++r) {
      TpWeightView k = pv[r].view_layer(1, "attn_k.weight", H, KV);
      TpWeightView v = pv[r].view_layer(1, "attn_v.weight", H, KV);
      CHECK(k.mode == TpShardMode::Replicated && k.listed);
      CHECK(v.mode == TpShardMode::Replicated && v.listed);
      CHECK_EQ(k.rows_begin, 0u);
      CHECK_EQ(k.rows_end, KV);
      CHECK(k.reason.find("kv heads not divisible by tp") != std::string::npos);
    }
  }
  // attn_output：4 rank 平分 q_dim=512 -> 128/rank，allreduce(hidden)
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cs;
    for (int r = 0; r < 4; ++r) {
      TpWeightView v = pv[r].view_layer(1, "attn_output.weight", 8ull * 64, H);
      CHECK(v.mode == TpShardMode::ColSplit && v.needs_allreduce);
      CHECK_EQ(v.allreduce_floats, H);
      cs.emplace_back(v.cols_begin, v.cols_end);
    }
    CHECK(ranges_cover(cs, 8ull * 64));
  }
  // 专家：256 / 4 = 64 每 rank；down_exps allreduce(hidden)
  {
    TpWeightView e = pv[3].view_layer(2, "ffn_down_exps.weight#e255", 256, H);
    CHECK(e.mode == TpShardMode::Expert && e.owned && e.needs_allreduce);
    CHECK_EQ(e.allreduce_floats, H);
    TpWeightView e0 = pv[3].view_layer(2, "ffn_down_exps.weight#e0", 256, H);
    CHECK(!e0.owned);
    TpWeightView e1 = pv[1].view_layer(2, "ffn_gate_exps.weight#e64", H, 256);
    CHECK(e1.mode == TpShardMode::Expert && e1.owned && !e1.needs_allreduce);
  }
  // vocab 1002 / 4 -> 251,251,250,250
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
    for (int r = 0; r < 4; ++r) {
      TpWeightView e = pv[r].view("token_embd.weight", H, p.vocab);
      CHECK(e.mode == TpShardMode::VocabSplit);
      CHECK_EQ(e.rows_end - e.rows_begin, plans[static_cast<std::size_t>(r)].shard_rows("token_embd.weight"));
      rs.emplace_back(e.rows_begin, e.rows_end);
    }
    CHECK(ranges_cover(rs, p.vocab));
    CHECK_EQ(plans[0].shard_rows("token_embd.weight"), 251u);
    CHECK_EQ(plans[2].shard_rows("token_embd.weight"), 250u);
  }
  // shared expert：moe.intermediate = 256，/ 4 = 64/rank
  {
    TpWeightView sg = pv[0].view_layer(2, "ffn_gate_shexp.weight", H, p.moe.intermediate);
    CHECK(sg.mode == TpShardMode::RowSplit);
    CHECK_EQ(sg.rows_end - sg.rows_begin, p.moe.intermediate / 4);
  }
  // 稠密 MLP（layer 0 < first_layer=2）：ffn_gate 512 / 4 = 128/rank；down 列切 128/rank
  {
    TpWeightView g = pv[0].view_layer(0, "ffn_gate.weight", H, I);
    CHECK(g.mode == TpShardMode::RowSplit);
    CHECK_EQ(g.rows_end - g.rows_begin, I / 4);
    TpWeightView d = pv[0].view_layer(0, "ffn_down.weight", I, H);
    CHECK(d.mode == TpShardMode::ColSplit && d.needs_allreduce);
    CHECK_EQ(d.cols_begin, g.rows_begin);
    CHECK_EQ(d.cols_end, g.rows_end);
  }
  // intended_mode 静态规则（含带前缀/后缀的输入）
  CHECK(TpWeightProvider::intended_mode("attn_output.weight") == TpShardMode::ColSplit);
  CHECK(TpWeightProvider::intended_mode("blk.3.attn_output.weight") == TpShardMode::ColSplit);
  CHECK(TpWeightProvider::intended_mode("token_embd.weight") == TpShardMode::VocabSplit);
  CHECK(TpWeightProvider::intended_mode("blk.2.ffn_down_exps.weight#e7") == TpShardMode::Expert);
  CHECK(TpWeightProvider::intended_mode("hc_attn_up.weight") == TpShardMode::Replicated);
  CHECK(TpWeightProvider::intended_mode("attn_qkv_gate.weight") == TpShardMode::Replicated);
}

// ---------------- 真实 Qwen4-35B 几何（TP4 与 TP2）----------------

static void test_real_geometry() {
  const arch::Profile p = make_real_profile();
  const std::uint64_t H = 2048;
  const std::uint64_t VOCAB = 248320;

  // ---- TP4 ----
  {
    const Topology t = parse_topology("tp4", 4);
    std::vector<ShardPlan> plans;
    for (std::uint32_t r = 0; r < 4; ++r) plans.push_back(build_shard_plan(p, t, r));
    std::vector<TpWeightProvider> pv;
    for (int r = 0; r < 4; ++r) pv.emplace_back(plans[static_cast<std::size_t>(r)], t);

    // attn_q 真实 [ne0=2048, ne1=8192] -> 2048/rank（4 head × 512 行，head 对齐）
    {
      std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
      for (int r = 0; r < 4; ++r) {
        TpWeightView v = pv[r].view_layer(1, "attn_q.weight", H, 8192);
        CHECK(v.mode == TpShardMode::RowSplit && v.listed && v.owned);
        CHECK_EQ(v.rows_end - v.rows_begin, 2048u);
        CHECK(!v.needs_allreduce);
        rs.emplace_back(v.rows_begin, v.rows_end);
      }
      CHECK(ranges_cover(rs, 8192));
    }
    // attn_k / attn_v 真实 [2048, 512]：TP4 回落 Replicated（整份 512 行）
    {
      for (int r = 0; r < 4; ++r) {
        TpWeightView k = pv[r].view_layer(1, "attn_k.weight", H, 512);
        TpWeightView v = pv[r].view_layer(1, "attn_v.weight", H, 512);
        CHECK(k.mode == TpShardMode::Replicated && k.listed);
        CHECK(v.mode == TpShardMode::Replicated && v.listed);
        CHECK_EQ(k.rows_end, 512u);
        CHECK_EQ(v.rows_end, 512u);
        CHECK(k.reason.find("kv heads not divisible by tp") != std::string::npos);
      }
    }
    // attn_output 真实 [ne0=4096, ne1=2048]：列切 1024/rank，allreduce(hidden=2048)
    {
      std::vector<std::pair<std::uint64_t, std::uint64_t>> cs;
      for (int r = 0; r < 4; ++r) {
        TpWeightView v = pv[r].view_layer(1, "attn_output.weight", 4096, H);
        CHECK(v.mode == TpShardMode::ColSplit && v.needs_allreduce);
        CHECK_EQ(v.cols_end - v.cols_begin, 1024u);
        CHECK_EQ(v.allreduce_floats, 2048u);
        cs.emplace_back(v.cols_begin, v.cols_end);
      }
      CHECK(ranges_cover(cs, 4096));
    }
    // indexer：q_proj [2048,512] 行切 128/rank；k_proj [2048,128] Replicated
    {
      for (int r = 0; r < 4; ++r) {
        TpWeightView iq = pv[r].view_layer(1, "indexer.q_proj.weight", H, 512);
        CHECK(iq.mode == TpShardMode::RowSplit);
        CHECK_EQ(iq.rows_end - iq.rows_begin, 128u);
        TpWeightView ik = pv[r].view_layer(1, "indexer.k_proj.weight", H, 128);
        CHECK(ik.mode == TpShardMode::Replicated && ik.listed);
        CHECK_EQ(ik.rows_end, 128u);
      }
    }
    // GDN：attn_qkv_gate [2048,12288]、ssm_beta_alpha [2048,64]、ssm_out [4096,2048] 全 Replicated
    {
      TpWeightView g = pv[0].view_layer(0, "attn_qkv_gate.weight", H, 12288);
      CHECK(g.mode == TpShardMode::Replicated && g.listed);
      CHECK_EQ(g.rows_end, 12288u);
      TpWeightView ba = pv[2].view_layer(0, "ssm_beta_alpha.weight", H, 64);
      CHECK(ba.mode == TpShardMode::Replicated && ba.listed);
      CHECK_EQ(ba.rows_end, 64u);
      TpWeightView so = pv[3].view_layer(0, "ssm_out.weight", 4096, H);
      CHECK(so.mode == TpShardMode::Replicated && so.listed);
      CHECK_EQ(so.cols_end, 4096u);
    }
    // MoE shared expert 真实 [2048,512] / [512,2048]：行/列切 128/rank
    {
      TpWeightView sg = pv[0].view_layer(0, "ffn_gate_shexp.weight", H, 512);
      CHECK(sg.mode == TpShardMode::RowSplit);
      CHECK_EQ(sg.rows_end - sg.rows_begin, 128u);
      TpWeightView up = pv[0].view_layer(0, "ffn_up_shexp.weight", H, 512);
      CHECK_EQ(up.rows_begin, sg.rows_begin);
      CHECK_EQ(up.rows_end, sg.rows_end);
      TpWeightView sd = pv[0].view_layer(0, "ffn_down_shexp.weight", 512, H);
      CHECK(sd.mode == TpShardMode::ColSplit && sd.needs_allreduce);
      CHECK_EQ(sd.cols_begin, sg.rows_begin);
      CHECK_EQ(sd.cols_end, sg.rows_end);
      CHECK_EQ(sd.allreduce_floats, 2048u);
      // 路由 [2048,256] Replicated
      TpWeightView rt = pv[0].view_layer(0, "ffn_gate_inp.weight", H, 256);
      CHECK(rt.mode == TpShardMode::Replicated && rt.listed);
    }
    // 专家：256/4 = 64 每 rank；per-expert gate [2048,512] down [512,2048]
    {
      const auto& ids = plans[0].expert_ids;
      CHECK_EQ(ids.size(), 64u);
      const std::uint32_t first = ids.front();
      const std::uint32_t last = ids.back();
      TpWeightView ge = pv[0].view_layer(0, "ffn_gate_exps.weight#e" + std::to_string(first), H, 512);
      CHECK(ge.mode == TpShardMode::Expert && ge.owned && !ge.needs_allreduce);
      TpWeightView de = pv[0].view_layer(0, "ffn_down_exps.weight#e" + std::to_string(last), 512, H);
      CHECK(de.mode == TpShardMode::Expert && de.owned && de.needs_allreduce);
      CHECK_EQ(de.allreduce_floats, 2048u);
      TpWeightView peer =
          pv[0].view_layer(0, "ffn_gate_exps.weight#e" + std::to_string(ids.back() + 1), H, 512);
      CHECK(!peer.owned);
    }
    // 全局：token_embd / output 真实 [2048, 248320] -> 62080/rank；HC 全 Replicated
    {
      std::vector<std::pair<std::uint64_t, std::uint64_t>> rs;
      for (int r = 0; r < 4; ++r) {
        TpWeightView e = pv[r].view("token_embd.weight", H, VOCAB);
        CHECK(e.mode == TpShardMode::VocabSplit && e.needs_allreduce);
        CHECK_EQ(e.allreduce_floats, H);
        CHECK_EQ(e.rows_end - e.rows_begin, VOCAB / 4);
        rs.emplace_back(e.rows_begin, e.rows_end);
        TpWeightView o = pv[r].view("output.weight", H, VOCAB);
        CHECK(o.mode == TpShardMode::RowSplit && !o.needs_allreduce);
        CHECK_EQ(o.rows_end - o.rows_begin, VOCAB / 4);
      }
      CHECK(ranges_cover(rs, VOCAB));
      CHECK_EQ(VOCAB % 4, 0u);
      TpWeightView hc_di = pv[0].view_layer(0, "hc_attn_down_inject.weight", 8192, 260);
      CHECK(hc_di.mode == TpShardMode::Replicated && hc_di.listed);
      CHECK_EQ(hc_di.rows_end, 260u);
      TpWeightView hc_up = pv[0].view_layer(0, "hc_attn_up.weight", 256, 8192);
      CHECK(hc_up.mode == TpShardMode::Replicated && hc_up.listed);
      CHECK_EQ(hc_up.rows_end, 8192u);
      TpWeightView hc_norm = pv[0].view_layer(0, "hc_attn_norm.weight", 8192, 1);
      CHECK(hc_norm.mode == TpShardMode::Replicated && hc_norm.listed);
      TpWeightView out_up = pv[0].view("output_hc_up.weight", 256, 8192);
      CHECK(out_up.mode == TpShardMode::Replicated && out_up.listed);
      // HC 模型不再签发幻影 output_norm（output_hc_norm 已在 HC 分支）
      TpWeightView phantom = pv[0].view("output_norm.weight", 8192, 1);
      CHECK(!phantom.listed && phantom.mode == TpShardMode::Replicated);
    }
  }

  // ---- TP2（attn_k/v 按头切成立：2 kv heads / 2 = 1 head/rank）----
  {
    const Topology t = parse_topology("tp2", 2);
    ShardPlan r0 = build_shard_plan(p, t, 0);
    ShardPlan r1 = build_shard_plan(p, t, 1);
    TpWeightProvider p0(r0, t), p1(r1, t);
    TpWeightView q0 = p0.view_layer(1, "attn_q.weight", H, 8192);
    TpWeightView q1 = p1.view_layer(1, "attn_q.weight", H, 8192);
    CHECK(q0.mode == TpShardMode::RowSplit && q1.mode == TpShardMode::RowSplit);
    CHECK_EQ(q0.rows_begin, 0u);
    CHECK_EQ(q0.rows_end, 4096u);
    CHECK_EQ(q1.rows_begin, 4096u);
    CHECK_EQ(q1.rows_end, 8192u);
    TpWeightView k0 = p0.view_layer(1, "attn_k.weight", H, 512);
    TpWeightView k1 = p1.view_layer(1, "attn_k.weight", H, 512);
    CHECK(k0.mode == TpShardMode::RowSplit && k1.mode == TpShardMode::RowSplit);
    CHECK_EQ(k0.rows_end - k0.rows_begin, 256u);  // 1 个 kv head = 256 行
    CHECK_EQ(k1.rows_begin, 256u);
    TpWeightView ao0 = p0.view_layer(1, "attn_output.weight", 4096, H);
    TpWeightView ao1 = p1.view_layer(1, "attn_output.weight", 4096, H);
    CHECK(ao0.mode == TpShardMode::ColSplit && ao1.mode == TpShardMode::ColSplit);
    CHECK_EQ(ao0.cols_end - ao0.cols_begin, 2048u);
    CHECK_EQ(ao1.cols_begin, 2048u);
    // 专家 256 / 2 = 128 每 rank
    CHECK_EQ(r0.expert_ids.size(), 128u);
    CHECK_EQ(r0.expert_ids.back(), 127u);
    CHECK_EQ(r1.expert_ids.front(), 128u);
    // vocab 248320 / 2 = 124160
    TpWeightView e0 = p0.view("token_embd.weight", H, VOCAB);
    CHECK_EQ(e0.rows_end - e0.rows_begin, 124160u);
  }

  // ---- 2TP+2PP 真实几何离线 plan：stage 划分 + 每 rank 只拥有自己 stage 的层 ----
  {
    const Topology t = parse_topology("2tp2pp:stage=1,1", 4);
    ShardPlan r0 = build_shard_plan(p, t, 0);
    ShardPlan r3 = build_shard_plan(p, t, 3);
    CHECK(r0.owns_layer(0) && !r0.owns_layer(1));
    CHECK(r3.owns_layer(1) && !r3.owns_layer(0));
    TpWeightProvider p0(r0, t), p3(r3, t);
    TpWeightView a = p0.view_layer(0, "attn_qkv_gate.weight", H, 12288);
    CHECK(a.owned && a.mode == TpShardMode::Replicated);
    TpWeightView b = p0.view_layer(1, "attn_q.weight", H, 8192);
    CHECK(!b.owned);
    CHECK(b.reason.find("pp stage") != std::string::npos);
    TpWeightView c = p3.view_layer(1, "attn_q.weight", H, 8192);
    CHECK(c.owned && c.mode == TpShardMode::RowSplit);
    CHECK_EQ(c.rows_end - c.rows_begin, 4096u);  // tp=2
    TpWeightView d = p3.view_layer(1, "attn_k.weight", H, 512);
    CHECK(d.owned && d.mode == TpShardMode::RowSplit);
    CHECK_EQ(d.rows_end - d.rows_begin, 256u);
    // 全局 token_embd：两个 stage 的 rank 都持有自己那份 vocab 切片（含 stage1 rank）
    TpWeightView e3 = p3.view("token_embd.weight", H, VOCAB);
    CHECK(e3.mode == TpShardMode::VocabSplit && e3.owned);
    CHECK_EQ(e3.rows_end - e3.rows_begin, 124160u);
  }
}

int main() {
  test_synthetic_moe_2tp2pp();
  test_synthetic_moe_tp4();
  test_real_geometry();
  std::printf("parallel_tp_plan: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail == 0 ? 0 : 1;
}
