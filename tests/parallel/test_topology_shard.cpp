// SPDX-License-Identifier: Apache-2.0
// T-5 离线单测：parse_topology / to_string / stage_of / build_shard_plan
// （MoE 与 Dense 两种 kind；行切分 / 换位切分 / 整份复制 / 专家分片 四个维度）。
#include "pt10/parallel.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

using namespace pt10;
using namespace pt10::parallel;

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
  do {                                                                          \
    ++g_checks;                                                                 \
    if (!(cond)) {                                                              \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);               \
      ++g_fail;                                                                 \
    }                                                                           \
  } while (0)

template <typename A, typename B>
static void check_eq(const char* file, int line, const char* ea, const char* eb, const A& a,
                     const B& b) {
  ++g_checks;
  if (a == b) return;
  ++g_fail;
  std::ostringstream os;
  os << a;
  const std::string sa = os.str();
  os.str("");
  os.clear();
  os << b;
  std::printf("FAIL %s:%d  %s == %s  (%s vs %s)\n", file, line, ea, eb, sa.c_str(),
              os.str().c_str());
}

#define CHECK_EQ(a, b) check_eq(__FILE__, __LINE__, #a, #b, (a), (b))

template <typename F>
static bool throws_error(F&& fn, Error::Code code) {
  try {
    fn();
  } catch (const Error& e) {
    return e.code() == code;
  } catch (...) {
    return false;
  }
  return false;
}

static const ShardPlan::Slice* find_slice(const ShardPlan& p, const std::string& name) {
  for (const auto& s : p.slices) {
    if (s.tensor_name == name) return &s;
  }
  return nullptr;
}

// ---------------- 合成 Profile（不依赖真实权重/GGUF）----------------

static arch::Profile make_moe_profile(std::uint32_t n_layers, std::uint32_t n_experts) {
  arch::Profile p;
  p.kind = arch::ModelKind::Qwen4ExpMoE;
  p.gguf_architecture = "qwen4exp";
  p.model_name = "synthetic-moe";
  p.n_layers = n_layers;
  p.hidden = 256;
  p.vocab = 1002;  // 故意不能被 tp=4 整除：检验余数分配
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
  p.moe.n_group = 2;
  p.moe.topk_group = 1;
  p.moe.intermediate = 256;
  p.moe.first_layer = 2;  // 前两层是 dense FFN
  p.moe.score_function = "softmax";
  p.ple.enabled = false;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    p.layer_kinds.push_back((l % 2 == 0) ? arch::LayerKind::LinearAttn
                                         : arch::LayerKind::FullAttn);
    p.layer_has_ple.push_back(false);
  }
  return p;
}

static arch::Profile make_dense_profile(std::uint32_t n_layers) {
  arch::Profile p;
  p.kind = arch::ModelKind::Qwen4Dense;
  p.gguf_architecture = "qwen4exp";
  p.model_name = "synthetic-dense";
  p.n_layers = n_layers;
  p.hidden = 256;
  p.vocab = 1002;
  p.context_train = 8192;
  auto& a = p.attn;
  a.n_heads = 8;
  a.n_kv_heads = 2;
  a.head_dim = 64;
  a.gdn_num_k_heads = 4;
  a.gdn_num_v_heads = 4;
  a.gdn_head_qk = 64;
  a.gdn_head_v = 64;
  a.gdn_conv_kernel = 4;
  a.qsa_enabled = false;
  p.mlp.intermediate = 512;
  p.mlp.activation = "silu";
  p.ple.enabled = false;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    p.layer_kinds.push_back((l % 2 == 0) ? arch::LayerKind::LinearAttn
                                         : arch::LayerKind::FullAttn);
    p.layer_has_ple.push_back(false);
  }
  return p;
}

static void test_topology_parse() {
  // ---- tp4 ----
  {
    Topology t = parse_topology("tp4", 4);
    CHECK_EQ(t.tp, 4u);
    CHECK_EQ(t.pp, 1u);
    CHECK_EQ(t.n_ranks(), 4u);
    CHECK(t.device_ids == std::vector<int>({0, 1, 2, 3}));
    CHECK(t.rendezvous == "ipc");
    CHECK_EQ(to_string(t), std::string("tp4"));
  }
  // ---- 2tp2pp ----
  {
    Topology t = parse_topology("2tp2pp", 4);
    CHECK_EQ(t.tp, 2u);
    CHECK_EQ(t.pp, 2u);
    CHECK_EQ(t.n_ranks(), 4u);
    CHECK(t.stage_layers.empty());
    CHECK(t.device_ids == std::vector<int>({0, 1, 2, 3}));
    CHECK_EQ(to_string(t), std::string("2tp2pp"));
  }
  // ---- 2tp2pp:stage=21,19 ----
  {
    Topology t = parse_topology("2tp2pp:stage=21,19", 4);
    CHECK_EQ(t.tp, 2u);
    CHECK_EQ(t.pp, 2u);
    CHECK(t.stage_layers == std::vector<std::uint32_t>({21, 19}));
    CHECK_EQ(to_string(t), std::string("2tp2pp:stage=21,19"));
    CHECK_EQ(t.stage_of(0), 0u);
    CHECK_EQ(t.stage_of(20), 0u);
    CHECK_EQ(t.stage_of(21), 1u);
    CHECK_EQ(t.stage_of(39), 1u);
    // to_string 可回环解析
    Topology t2 = parse_topology(to_string(t), 4);
    CHECK(t2.stage_layers == t.stage_layers);
    CHECK(t2.device_ids == t.device_ids);
    CHECK_EQ(t2.tp, t.tp);
    CHECK_EQ(t2.pp, t.pp);
  }
  // ---- 显式 dev + 回环 ----
  {
    Topology t = parse_topology("2tp2pp:stage=21,19:dev=2,3,0,1", 4);
    CHECK(t.device_ids == std::vector<int>({2, 3, 0, 1}));
    CHECK_EQ(to_string(t), std::string("2tp2pp:stage=21,19:dev=2,3,0,1"));
    Topology t2 = parse_topology(to_string(t), 4);
    CHECK(t2.device_ids == t.device_ids);
    CHECK(t2.stage_layers == t.stage_layers);
  }
  // ---- n_devices 校验 ----
  CHECK(throws_error([] { (void)parse_topology("tp4", 2); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("2tp2pp", 3); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp4:dev=0,1", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp4:dev=0,1,1,3", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp4:dev=0,1,2,9", 4); }, Error::Code::InvalidArgument));
  // ---- 语法错误 ----
  CHECK(throws_error([] { (void)parse_topology("", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("bogus", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp0", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("2tp2pp:stage=21", 4); }, Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("2tp2pp:stage=21,19,1", 4); },
                     Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("2tp2pp:stage=0,19", 4); },
                     Error::Code::InvalidArgument));
  CHECK(throws_error([] { (void)parse_topology("tp2:foo=1", 4); }, Error::Code::InvalidArgument));
  // ---- 无 n_devices 时不做设备数校验 ----
  {
    Topology t = parse_topology("2tp2pp", 0);
    CHECK_EQ(t.n_ranks(), 4u);
    CHECK(t.device_ids == std::vector<int>({0, 1, 2, 3}));
  }
  // ---- 1tp1pp / pp 单独写法 ----
  {
    Topology t = parse_topology("pp2", 2);
    CHECK_EQ(t.tp, 1u);
    CHECK_EQ(t.pp, 2u);
    Topology t1 = parse_topology("tp1", 1);
    CHECK_EQ(t1.tp, 1u);
    CHECK_EQ(t1.pp, 1u);
  }
}

// ---------------- MoE shard plan（2tp2pp:stage=3,3，6 层）----------------

static void test_shard_plan_moe() {
  const arch::Profile p = make_moe_profile(/*n_layers=*/6, /*n_experts=*/8);
  const Topology t = parse_topology("2tp2pp:stage=3,3:dev=0,1,2,3", 4);

  ShardPlan r0 = build_shard_plan(p, t, 0);
  ShardPlan r1 = build_shard_plan(p, t, 1);
  ShardPlan r2 = build_shard_plan(p, t, 2);
  ShardPlan r3 = build_shard_plan(p, t, 3);

  // ---- 基本属性 / PP 层切分 ----
  CHECK_EQ(r0.device_id, 0);
  CHECK_EQ(r1.device_id, 1);
  CHECK_EQ(r2.device_id, 2);
  CHECK_EQ(r3.device_id, 3);
  CHECK_EQ(r0.tp_rank, 0u);
  CHECK_EQ(r1.tp_rank, 1u);
  CHECK_EQ(r2.tp_rank, 0u);
  CHECK_EQ(r3.tp_rank, 1u);
  CHECK_EQ(r0.pp_stage, 0u);
  CHECK_EQ(r2.pp_stage, 1u);
  CHECK(r0.layers == std::vector<std::uint32_t>({0, 1, 2}));
  CHECK(r2.layers == std::vector<std::uint32_t>({3, 4, 5}));
  CHECK(r0.owns_layer(0) && r0.owns_layer(2) && !r0.owns_layer(3));
  CHECK(r2.owns_layer(5) && !r2.owns_layer(0));
  // 切分结果不受"别的 rank 的层"影响：r0 的层 3 的 slice 不存在
  CHECK_EQ(r0.shard_rows("blk.3.attn_q.weight"), 0u);
  CHECK_EQ(r2.shard_rows("blk.0.attn_q.weight"), 0u);

  // ---- 维度 1：行切分（column-parallel，输出维 ne1）----
  {
    // GDN 层（layer 0）：融合张量全部 Replicated（Phase A 裁决 M-37）。
    // attn_qkv_gate.weight 真实行数 = 2*qk + 2*v；合成 profile qk=4*64=256, v=256 -> 1024。
    const ShardPlan::Slice* a = find_slice(r0, "blk.0.attn_qkv_gate.weight");
    const ShardPlan::Slice* b = find_slice(r1, "blk.0.attn_qkv_gate.weight");
    CHECK(a && b);
    if (a && b) {
      CHECK(a->replicated && b->replicated);
      CHECK(a->begin == 0 && a->end == 1024);
      CHECK(b->begin == 0 && b->end == 1024);
      CHECK(!a->transposed_shard && !b->transposed_shard);
    }
    CHECK_EQ(r0.shard_rows("blk.0.attn_qkv_gate.weight"), 1024u);
    // 老名字 attn_qkv.weight / 幻影 attn_gate.weight 不再签发。
    CHECK(find_slice(r0, "blk.0.attn_qkv.weight") == nullptr);
    CHECK(find_slice(r0, "blk.0.attn_gate.weight") == nullptr);
    // ssm_beta_alpha（2*v_heads=8）与 ssm_out（v=256）也 Replicated。
    const ShardPlan::Slice* ba0 = find_slice(r0, "blk.0.ssm_beta_alpha.weight");
    CHECK(ba0 && ba0->replicated && ba0->begin == 0 && ba0->end == 8);
    const ShardPlan::Slice* so0 = find_slice(r0, "blk.0.ssm_out.weight");
    CHECK(so0 && so0->replicated && so0->begin == 0 && so0->end == 256);
    // 全注意力层（layer 1）：attn_q 行数 = 2*q_dim = 2*8*64 = 1024 -> 512/rank
    const ShardPlan::Slice* q0 = find_slice(r0, "blk.1.attn_q.weight");
    const ShardPlan::Slice* q1 = find_slice(r1, "blk.1.attn_q.weight");
    CHECK(q0 && q1 && q0->begin == 0 && q0->end == 512 && q1->begin == 512 && q1->end == 1024);
    // attn_k / attn_v = n_kv_heads*head_dim = 2*64 = 128；tp=2 整除 n_kv_heads=2 -> 按头切 64/rank
    const ShardPlan::Slice* k0 = find_slice(r0, "blk.1.attn_k.weight");
    CHECK(k0 && k0->begin == 0 && k0->end == 64 && !k0->transposed_shard && !k0->replicated);
    // indexer q_proj = 2*32 = 64 -> 32/rank；indexer k_proj 单 KV 头 -> Replicated
    const ShardPlan::Slice* iq0 = find_slice(r0, "blk.1.indexer.q_proj.weight");
    CHECK(iq0 && iq0->begin == 0 && iq0->end == 32);
    const ShardPlan::Slice* ik0 = find_slice(r0, "blk.1.indexer.k_proj.weight");
    CHECK(ik0 && ik0->replicated && ik0->begin == 0 && ik0->end == 32);
    // 稠密 MLP 层（layer 1, < first_layer=2）：ffn_gate total 512 -> 256/rank
    const ShardPlan::Slice* mg0 = find_slice(r0, "blk.1.ffn_gate.weight");
    CHECK(mg0 && mg0->begin == 0 && mg0->end == 256);
    // opponent rank 的对应区间互补
    const ShardPlan::Slice* mg1 = find_slice(r1, "blk.1.ffn_gate.weight");
    CHECK(mg1 && mg1->begin == 256 && mg1->end == 512);
    // MoE 层（layer 2）shared expert 仍按 TP 行切
    const ShardPlan::Slice* sg0 = find_slice(r0, "blk.2.ffn_gate_shexp.weight");
    CHECK(sg0 && sg0->begin == 0 && sg0->end == 128 && !sg0->replicated);
    CHECK_EQ(r0.shard_rows("blk.2.ffn_gate_shexp.weight"), 128u);
    // vocab 行切（2 整除）：embedding/lm_head 1002 -> 501/rank
    const ShardPlan::Slice* emb0 = find_slice(r0, "token_embd.weight");
    const ShardPlan::Slice* emb1 = find_slice(r1, "token_embd.weight");
    CHECK(emb0 && emb1 && emb0->begin == 0 && emb0->end == 501 && emb1->begin == 501 &&
          emb1->end == 1002);
    CHECK(!emb0->replicated);
  }

  // ---- 维度 2：换位切分（row-parallel 输入/收缩维，transposed_shard=true）----
  {
    // layer 0 ssm_out：Phase A 起 Replicated（GDN 全复制）
    const ShardPlan::Slice* o0 = find_slice(r0, "blk.0.ssm_out.weight");
    const ShardPlan::Slice* o1 = find_slice(r1, "blk.0.ssm_out.weight");
    CHECK(o0 && o1);
    if (o0 && o1) {
      CHECK(o0->replicated && o1->replicated);
      CHECK(!o0->transposed_shard && !o1->transposed_shard);
      CHECK(o0->begin == 0 && o0->end == 256);
    }
    // layer 1 attn_output：输入维 = heads*head_dim = 512 -> 256/rank
    const ShardPlan::Slice* ao0 = find_slice(r0, "blk.1.attn_output.weight");
    CHECK(ao0 && ao0->transposed_shard && ao0->begin == 0 && ao0->end == 256);
    CHECK_EQ(r0.shard_rows("blk.1.attn_output.weight"), 256u);
    // dense MLP down：输入维 512 -> 256/rank
    const ShardPlan::Slice* md0 = find_slice(r0, "blk.1.ffn_down.weight");
    CHECK(md0 && md0->transposed_shard && md0->begin == 0 && md0->end == 256);
    // MoE shared down
    const ShardPlan::Slice* sd0 = find_slice(r0, "blk.2.ffn_down_shexp.weight");
    CHECK(sd0 && sd0->transposed_shard && sd0->begin == 0 && sd0->end == 128);
    // embedding 是 allreduce 半边（沿 vocab），transposed_shard=true
    const ShardPlan::Slice* emb0 = find_slice(r0, "token_embd.weight");
    CHECK(emb0 && emb0->transposed_shard);
    // lm_head 不是 allreduce 半边（词表切片，采样侧 gather）
    const ShardPlan::Slice* lm0 = find_slice(r0, "output.weight");
    CHECK(lm0 && !lm0->transposed_shard && lm0->begin == 0 && lm0->end == 501);
  }

  // ---- 维度 3：整份复制（replicated=true）----
  {
    const ShardPlan::Slice* n0 = find_slice(r0, "blk.0.ssm_norm.weight");
    const ShardPlan::Slice* n1 = find_slice(r1, "blk.0.ssm_norm.weight");
    CHECK(n0 && n1 && n0->replicated && n1->replicated);
    CHECK(n0->begin == 0 && n0->end == 1 && n1->begin == 0 && n1->end == 1);
    // 全注意力 norm
    const ShardPlan::Slice* qn = find_slice(r0, "blk.1.attn_q_norm.weight");
    const ShardPlan::Slice* qn1 = find_slice(r1, "blk.1.attn_q_norm.weight");
    CHECK(qn && qn1 && qn->replicated && qn1->replicated);
    // indexer norm 两张都复制
    const ShardPlan::Slice* in1 = find_slice(r0, "blk.1.indexer.q_norm.weight");
    const ShardPlan::Slice* in2 = find_slice(r0, "blk.1.indexer.k_norm.weight");
    CHECK(in1 && in1->replicated && in2 && in2->replicated);
    // MoE router（ffn_gate_inp，[hidden, n_experts]）整份复制，行数 = n_experts
    const ShardPlan::Slice* rt0 = find_slice(r0, "blk.2.ffn_gate_inp.weight");
    const ShardPlan::Slice* rt1 = find_slice(r1, "blk.2.ffn_gate_inp.weight");
    CHECK(rt0 && rt1 && rt0->replicated && rt1->replicated);
    CHECK_EQ(r0.shard_rows("blk.2.ffn_gate_inp.weight"), 8u);
    CHECK(rt0->begin == 0 && rt0->end == 8);
    // GDN conv1d 复制
    const ShardPlan::Slice* cw = find_slice(r0, "blk.0.ssm_conv1d.weight");
    CHECK(cw && cw->replicated);
    // global final norm 复制
    const ShardPlan::Slice* fn0 = find_slice(r0, "output_norm.weight");
    const ShardPlan::Slice* fn1 = find_slice(r1, "output_norm.weight");
    CHECK(fn0 && fn1 && fn0->replicated && fn1->replicated);
    // 稠密层没有 MoE 相关张量
    CHECK(find_slice(r0, "blk.1.ffn_gate_inp.weight") == nullptr);
    CHECK(find_slice(r0, "blk.1.ffn_gate_shexp.weight") == nullptr);
  }

  // ---- 维度 4：专家分片（expert_ids + 每专家整份，名字 #e<id>）----
  {
    // 8 experts / tp=2 -> tp_rank0 {0,1,2,3}, tp_rank1 {4,5,6,7}
    CHECK(r0.expert_ids == std::vector<std::uint32_t>({0, 1, 2, 3}));
    CHECK(r1.expert_ids == std::vector<std::uint32_t>({4, 5, 6, 7}));
    CHECK(r2.expert_ids == std::vector<std::uint32_t>({0, 1, 2, 3}));
    CHECK(r3.expert_ids == std::vector<std::uint32_t>({4, 5, 6, 7}));
    // stage0 rank0：layer 2 是第一个 MoE 层 -> 拥有 expert 0..3 的 gate/up/down
    const ShardPlan::Slice* g0 = find_slice(r0, "blk.2.ffn_gate_exps.weight#e0");
    const ShardPlan::Slice* u0 = find_slice(r0, "blk.2.ffn_up_exps.weight#e3");
    const ShardPlan::Slice* d0 = find_slice(r0, "blk.2.ffn_down_exps.weight#e2");
    CHECK(g0 && g0->begin == 0 && g0->end == 256);
    CHECK(u0 && u0->begin == 0 && u0->end == 256);
    CHECK(d0 && d0->begin == 0 && d0->end == 256);
    CHECK(!g0->replicated && !g0->transposed_shard);
    // 不拥有 expert 4
    CHECK(find_slice(r0, "blk.2.ffn_gate_exps.weight#e4") == nullptr);
    CHECK_EQ(r0.shard_rows("blk.2.ffn_gate_exps.weight#e4"), 0u);
    CHECK_EQ(r0.shard_rows("blk.2.ffn_gate_exps.weight#e0"), 256u);
    // stage0 下层 0/1 是 dense FFN，没有专家张量
    CHECK(find_slice(r0, "blk.0.ffn_gate_exps.weight#e0") == nullptr);
    CHECK(find_slice(r0, "blk.1.ffn_gate_exps.weight#e0") == nullptr);
    // stage1 rank2（tp_rank 0）拥有 layer3/4/5 的 expert 0..3；rank3 拥有 4..7
    CHECK(find_slice(r2, "blk.3.ffn_gate_exps.weight#e1") != nullptr);
    CHECK(find_slice(r2, "blk.3.ffn_gate_exps.weight#e5") == nullptr);
    CHECK(find_slice(r3, "blk.3.ffn_gate_exps.weight#e5") != nullptr);
    CHECK(find_slice(r3, "blk.3.ffn_gate_exps.weight#e0") == nullptr);
    CHECK(find_slice(r3, "blk.5.ffn_down_exps.weight#e7") != nullptr);
    // 每个专家的 slice 数量 = 3（gate_exps, up_exps, down_exps）
    int count = 0;
    for (const auto& s : r0.slices) {
      if (s.tensor_name.rfind("blk.2.ffn_", 0) == 0 && s.tensor_name.find("#e") != std::string::npos) {
        ++count;
      }
    }
    CHECK_EQ(count, 4 * 3);
  }

  // ---- TP4 同一 MoE profile（256 专家、4 rank 全 MoE 层）----
  {
    const arch::Profile pm = make_moe_profile(/*n_layers=*/4, /*n_experts=*/256);
    const Topology t4 = parse_topology("tp4", 4);
    ShardPlan a = build_shard_plan(pm, t4, 0);
    ShardPlan b = build_shard_plan(pm, t4, 1);
    ShardPlan c = build_shard_plan(pm, t4, 2);
    ShardPlan d = build_shard_plan(pm, t4, 3);
    // PP=1：所有 rank 都持有全部层
    CHECK(a.layers == std::vector<std::uint32_t>({0, 1, 2, 3}) &&
          d.layers == std::vector<std::uint32_t>({0, 1, 2, 3}));
    // 专家 256/4 = 64 每 rank
    CHECK_EQ(a.expert_ids.size(), 64u);
    CHECK_EQ(a.expert_ids.front(), 0u);
    CHECK_EQ(a.expert_ids.back(), 63u);
    CHECK_EQ(b.expert_ids.front(), 64u);
    CHECK_EQ(c.expert_ids.front(), 128u);
    CHECK_EQ(d.expert_ids.front(), 192u);
    CHECK_EQ(d.expert_ids.back(), 255u);
    CHECK(find_slice(a, "blk.2.ffn_down_exps.weight#e63") != nullptr);
    CHECK(find_slice(a, "blk.2.ffn_down_exps.weight#e64") == nullptr);
    CHECK(find_slice(d, "blk.2.ffn_down_exps.weight#e255") != nullptr);
    // 4 个 rank 专家集合不重不漏
    std::vector<int> all;
    for (const ShardPlan* sp : {&a, &b, &c, &d}) {
      for (std::uint32_t e : sp->expert_ids) all.push_back(static_cast<int>(e));
    }
    std::vector<char> seen(256, 0);
    for (int e : all) seen[static_cast<std::size_t>(e)] = 1;
    int total = 0;
    for (char s : seen) total += s;
    CHECK_EQ(total, 256);
    // attn_q 行数 = 2*q_dim = 2*8*64 = 1024 -> tp4 下 256/rank
    const ShardPlan::Slice* q0 = find_slice(a, "blk.1.attn_q.weight");
    const ShardPlan::Slice* q3 = find_slice(d, "blk.1.attn_q.weight");
    CHECK(q0 && q0->begin == 0 && q0->end == 256);
    CHECK(q3 && q3->begin == 768 && q3->end == 1024);
    // tp4 不整除 n_kv_heads=2 -> attn_k / attn_v 自动回落 Replicated（整份 128 行）
    const ShardPlan::Slice* k4 = find_slice(a, "blk.1.attn_k.weight");
    const ShardPlan::Slice* v4 = find_slice(d, "blk.1.attn_v.weight");
    CHECK(k4 && k4->replicated && k4->begin == 0 && k4->end == 128);
    CHECK(v4 && v4->replicated && v4->begin == 0 && v4->end == 128);
    // indexer.k_proj 任何时候都 Replicated"
    const ShardPlan::Slice* ik4 = find_slice(a, "blk.1.indexer.k_proj.weight");
    CHECK(ik4 && ik4->replicated && ik4->end == 32);
    // vocab 1002 / 4 -> 251, 251, 250, 250（余数给前 rem 个 rank）
    const ShardPlan::Slice* e0 = find_slice(a, "output.weight");
    const ShardPlan::Slice* e1 = find_slice(b, "output.weight");
    const ShardPlan::Slice* e2 = find_slice(c, "output.weight");
    const ShardPlan::Slice* e3 = find_slice(d, "output.weight");
    CHECK(e0 && e1 && e2 && e3);
    if (e0 && e1 && e2 && e3) {
      CHECK(e0->begin == 0 && e0->end == 251);
      CHECK(e1->begin == 251 && e1->end == 502);
      CHECK(e2->begin == 502 && e2->end == 752);
      CHECK(e3->begin == 752 && e3->end == 1002);
    }
    // 全注意力 norm 复制；MlpDown transposed 512 -> 128/rank
    const ShardPlan::Slice* md = find_slice(d, "blk.0.ffn_down.weight");
    CHECK(md && md->transposed_shard && md->begin == 384 && md->end == 512);
  }

  // ---- 均匀切（stage_layers 空）与显式 stage 不等层数 ----
  {
    const arch::Profile p6 = make_moe_profile(6, 8);
    const Topology tu = parse_topology("2tp2pp", 4);
    ShardPlan u0 = build_shard_plan(p6, tu, 0);
    ShardPlan u2 = build_shard_plan(p6, tu, 2);
    CHECK(u0.layers == std::vector<std::uint32_t>({0, 1, 2}));
    CHECK(u2.layers == std::vector<std::uint32_t>({3, 4, 5}));
    const Topology tasym = parse_topology("2tp2pp:stage=4,3", 4);
    const arch::Profile p7 = make_moe_profile(7, 8);
    ShardPlan a0 = build_shard_plan(p7, tasym, 0);
    ShardPlan a2 = build_shard_plan(p7, tasym, 2);
    CHECK(a0.layers == std::vector<std::uint32_t>({0, 1, 2, 3}));
    CHECK(a2.layers == std::vector<std::uint32_t>({4, 5, 6}));
    // 均匀 7 层 -> 4 + 3（余数给前的 stage）
    ShardPlan w0 = build_shard_plan(p7, tu, 0);
    ShardPlan w2 = build_shard_plan(p7, tu, 2);
    CHECK(w0.layers == std::vector<std::uint32_t>({0, 1, 2, 3}));
    CHECK(w2.layers == std::vector<std::uint32_t>({4, 5, 6}));
  }

  // ---- 错误路径 ----
  {
    const arch::Profile p6 = make_moe_profile(6, 8);
    const Topology bad_sum = parse_topology("2tp2pp:stage=3,2", 4);
    CHECK(throws_error([&] { (void)build_shard_plan(p6, bad_sum, 0); }, Error::Code::Parallel));
    const Topology ok = parse_topology("tp4", 4);
    CHECK(throws_error([&] { (void)build_shard_plan(p6, ok, 4); }, Error::Code::InvalidArgument));
    Topology empty_dev;  // device_ids 为空
    empty_dev.tp = 2;
    CHECK(throws_error([&] { (void)build_shard_plan(p6, empty_dev, 0); },
                       Error::Code::InvalidArgument));
  }
}

// ---------------- Dense shard plan ----------------

static void test_shard_plan_dense() {
  const arch::Profile p = make_dense_profile(/*n_layers=*/4);
  const Topology t = parse_topology("2tp2pp:stage=2,2", 4);
  ShardPlan r0 = build_shard_plan(p, t, 0);
  ShardPlan r1 = build_shard_plan(p, t, 1);
  ShardPlan r2 = build_shard_plan(p, t, 2);
  ShardPlan r3 = build_shard_plan(p, t, 3);

  CHECK(r0.layers == std::vector<std::uint32_t>({0, 1}));
  CHECK(r2.layers == std::vector<std::uint32_t>({2, 3}));
  // Dense：没有专家
  CHECK(r0.expert_ids.empty());
  CHECK(r2.expert_ids.empty());
  for (const ShardPlan* sp : {&r0, &r1, &r2, &r3}) {
    for (const auto& s : sp->slices) {
      CHECK(s.tensor_name.find("_exps") == std::string::npos);
      CHECK(s.tensor_name.find("ffn_gate_inp") == std::string::npos);
      CHECK(s.tensor_name.find("_shexp") == std::string::npos);
    }
  }
  // 每层都有 dense MLP（行切分 + 换位切分）
  const ShardPlan::Slice* g0 = find_slice(r0, "blk.0.ffn_gate.weight");
  const ShardPlan::Slice* g1 = find_slice(r1, "blk.0.ffn_gate.weight");
  CHECK(g0 && g1 && g0->begin == 0 && g0->end == 256 && g1->begin == 256 && g1->end == 512);
  CHECK(!g0->replicated && !g0->transposed_shard);
  const ShardPlan::Slice* u0 = find_slice(r0, "blk.1.ffn_up.weight");
  CHECK(u0 && u0->begin == 0 && u0->end == 256);
  const ShardPlan::Slice* d0 = find_slice(r0, "blk.0.ffn_down.weight");
  const ShardPlan::Slice* d1 = find_slice(r1, "blk.0.ffn_down.weight");
  CHECK(d0 && d1 && d0->transposed_shard && d1->transposed_shard);
  CHECK(d0->begin == 0 && d0->end == 256 && d1->begin == 256 && d1->end == 512);
  // 注意力行切分（attn_q 行数 = 2*q_dim = 1024）
  const ShardPlan::Slice* q = find_slice(r0, "blk.1.attn_q.weight");
  CHECK(q && q->begin == 0 && q->end == 512);
  const ShardPlan::Slice* k = find_slice(r0, "blk.1.attn_k.weight");
  CHECK(k && k->begin == 0 && k->end == 64);
  // 复制项
  const ShardPlan::Slice* qn = find_slice(r0, "blk.1.attn_q_norm.weight");
  CHECK(qn && qn->replicated);
  const ShardPlan::Slice* fn = find_slice(r3, "output_norm.weight");
  CHECK(fn && fn->replicated);
  // 全局张量每 rank 都有
  for (const ShardPlan* sp : {&r0, &r1, &r2, &r3}) {
    CHECK(find_slice(*sp, "token_embd.weight") != nullptr);
    CHECK(find_slice(*sp, "output.weight") != nullptr);
    CHECK(find_slice(*sp, "output_norm.weight") != nullptr);
  }
  // stage1 的层 2/3 也有完整 MLP
  const ShardPlan::Slice* g2 = find_slice(r2, "blk.2.ffn_gate.weight");
  CHECK(g2 && g2->begin == 0 && g2->end == 256);
  const ShardPlan::Slice* d2 = find_slice(r3, "blk.2.ffn_down.weight");
  CHECK(d2 && d2->transposed_shard && d2->begin == 256 && d2->end == 512);

  // tp4 下 Dense 的行切分：512/4 = 128
  const Topology t4 = parse_topology("tp4", 4);
  ShardPlan a = build_shard_plan(p, t4, 0);
  ShardPlan d = build_shard_plan(p, t4, 3);
  const ShardPlan::Slice* ga = find_slice(a, "blk.0.ffn_gate.weight");
  const ShardPlan::Slice* gd = find_slice(d, "blk.0.ffn_gate.weight");
  CHECK(ga && gd && ga->begin == 0 && ga->end == 128 && gd->begin == 384 && gd->end == 512);
  const ShardPlan::Slice* qa = find_slice(a, "blk.1.attn_q.weight");
  CHECK(qa && qa->begin == 0 && qa->end == 256);
  // tp4 不整除 n_kv_heads=2 -> attn_k 回落 Replicated
  const ShardPlan::Slice* ka = find_slice(a, "blk.1.attn_k.weight");
  CHECK(ka && ka->replicated && ka->begin == 0 && ka->end == 128);
  const ShardPlan::Slice* kd = find_slice(d, "blk.1.attn_k.weight");
  CHECK(kd && kd->replicated && kd->end == 128);
  // 各 rank 的区间并集恰好覆盖全集（行切分无重叠无遗漏）
  {
    const std::uint64_t total = 512;
    std::vector<char> cover(total, 0);
    for (std::uint32_t r = 0; r < 4; ++r) {
      ShardPlan sp = build_shard_plan(p, t4, r);
      const ShardPlan::Slice* s = find_slice(sp, "blk.0.ffn_gate.weight");
      CHECK(s != nullptr);
      if (!s) continue;
      for (std::uint64_t i = s->begin; i < s->end; ++i) {
        CHECK(cover[static_cast<std::size_t>(i)] == 0);
        cover[static_cast<std::size_t>(i)] = 1;
      }
    }
    bool all = true;
    for (char c : cover) all = all && c == 1;
    CHECK(all);
  }
}

// ---------------- HC（profile.has_hc()）复制的形状核对 ----------------
static void test_shard_plan_hc() {
  // 非 HC 合成 profile（默认）不签发任何 hc_* / output_hc_* slice。
  {
    const arch::Profile p = make_moe_profile(4, 8);
    const Topology t = parse_topology("2tp2pp:stage=2,2", 4);
    ShardPlan r0 = build_shard_plan(p, t, 0);
    for (const auto& s : r0.slices) {
      CHECK(s.tensor_name.find("hc_") == std::string::npos);
    }
    CHECK_EQ(r0.shard_rows("output_hc_norm.weight"), 0u);
  }
  // HC：hidden=256, hc_count=4, hc_lowrank=32 -> W=1024, INJ=36（真实模型为 W=8192, INJ=260）。
  {
    arch::Profile p = make_moe_profile(4, 8);
    p.hc_count = 4;
    p.hc_lowrank = 32;
    CHECK(p.has_hc());
    const Topology t = parse_topology("2tp2pp:stage=2,2", 4);
    ShardPlan r0 = build_shard_plan(p, t, 0);   // stage0: layers 0,1；tp_rank 0
    ShardPlan r1 = build_shard_plan(p, t, 1);   // stage0 另一 TP rank
    ShardPlan r2 = build_shard_plan(p, t, 2);   // stage1: layers 2,3
    ShardPlan r3 = build_shard_plan(p, t, 3);
    // 每层 6 个 HC 张量，整份复制（行数 = 形状推导输出行；两个 TP rank 一致）
    const char* per_layer[][2] = {
        {"hc_attn_down_inject.weight", "36"}, {"hc_attn_up.weight", "1024"},
        {"hc_attn_norm.weight", "1"},         {"hc_ffn_down_inject.weight", "36"},
        {"hc_ffn_up.weight", "1024"},         {"hc_ffn_norm.weight", "1"},
    };
    for (const auto& e : per_layer) {
      const std::string name0 = std::string("blk.0.") + e[0];
      const ShardPlan::Slice* a = find_slice(r0, name0);
      const ShardPlan::Slice* b = find_slice(r1, name0);
      CHECK(a != nullptr);
      CHECK(b != nullptr);
      if (a && b) {
        CHECK(a->replicated && b->replicated);
        CHECK(!a->transposed_shard && !b->transposed_shard);
        CHECK_EQ(a->begin, 0u);
        CHECK_EQ(a->end, b->end);  // 两条 TP rank 拿同样整份
        CHECK_EQ(a->end, static_cast<std::uint64_t>(std::strtoull(e[1], nullptr, 10)));
      }
    }
    // HC：output_hc_norm.weight 由 HC 分支签发，不再签发幻影 output_norm.weight。
    CHECK(find_slice(r0, "output_norm.weight") == nullptr);
    // stage 切分：r0 有层 0/1 的 HC，r2 有层 2/3 的，不互相越界
    CHECK(find_slice(r0, "blk.2.hc_attn_up.weight") == nullptr);
    CHECK(find_slice(r2, "blk.2.hc_attn_up.weight") != nullptr);
    CHECK(find_slice(r2, "blk.0.hc_attn_up.weight") == nullptr);
    // 全局 3 个 HC 张量：output_hc_down 行数 = hc_lowrank(32)，up = W(1024)，norm = 1
    const ShardPlan::Slice* od = find_slice(r0, "output_hc_down.weight");
    const ShardPlan::Slice* ou = find_slice(r0, "output_hc_up.weight");
    const ShardPlan::Slice* on = find_slice(r0, "output_hc_norm.weight");
    CHECK(od && od->replicated && od->begin == 0 && od->end == 32);
    CHECK(ou && ou->replicated && ou->begin == 0 && ou->end == 1024);
    CHECK(on && on->replicated && on->begin == 0 && on->end == 1);
    CHECK_EQ(r0.shard_rows("output_hc_up.weight"), 1024u);
    // 与真实规模一致性（不依赖权重，仅算术核对）：hc_lowrank=256,hc_count=4,hidden=2048
    // -> W=8192, INJ=260（T-12 普查值）。
    CHECK_EQ(static_cast<std::uint64_t>(4) * 2048u, 8192u);
    CHECK_EQ(static_cast<std::uint64_t>(256) + 4u, 260u);
    // HC 张量不得被当作普通 MLP/attention 角色切出非复制 slice
    int hc_count_slices = 0;   // 逐层 HC（blk.*）
    int hc_global_slices = 0;  // 全局 output_hc_*
    for (const auto& s : r0.slices) {
      if (s.tensor_name.find("hc_") == std::string::npos) continue;
      if (s.tensor_name.rfind("blk.", 0) == 0) {
        ++hc_count_slices;
      } else {
        ++hc_global_slices;
      }
      CHECK(s.replicated);
    }
    // stage0 有 2 层 × 6 = 12 个逐层 HC slice + 3 个全局 output_hc_* slice
    CHECK_EQ(hc_count_slices, 12);
    CHECK_EQ(hc_global_slices, 3);
  }

  // 真实规模（T-8 用 tests/parallel/oracle/gguf_dims_probe.py 从 text 分片直接解析得到的 ne 值）：
  // hidden=2048, hc_count=4, hc_low_rank=256 对齐 real bundle 元数据，断言 ShardPlan 签发的行数
  // 与真实 GGUF 张量的 ne1（数学朝向 rows）逐一对上，而不是靠 hidden=2048 推。
  //   blk.N.hc_*_down_inject.weight ne=[8192, 260]  -> rows 260
  //   blk.N.hc_*_up.weight          ne=[256, 8192]  -> rows 8192
  //   blk.N.hc_*_norm.weight        ne=[8192]       -> 1-D，GGUF 行语义 rows=1
  //   output_hc_down/up/norm        ne=[8192,256] / [256,8192] / [8192] -> 256 / 8192 / 1
  {
    arch::Profile p = make_moe_profile(4, 8);
    p.hidden = 2048;
    p.hc_count = 4;
    p.hc_lowrank = 256;
    CHECK(p.has_hc());
    CHECK_EQ(static_cast<std::uint64_t>(p.hc_count) * p.hidden, 8192u);   // = 真实 ne
    CHECK_EQ(static_cast<std::uint64_t>(p.hc_lowrank) + p.hc_count, 260u);  // = 真实 ne
    const Topology t = parse_topology("tp4", 4);  // TP4：全 4 个 rank 都在 stage0
    const ShardPlan a = build_shard_plan(p, t, 0);
    const ShardPlan b = build_shard_plan(p, t, 3);
    struct Expect { const char* name; std::uint64_t rows; };
    const Expect expects[] = {
        {"blk.0.hc_attn_down_inject.weight", 260},
        {"blk.0.hc_ffn_down_inject.weight", 260},
        {"blk.0.hc_attn_up.weight", 8192},
        {"blk.0.hc_ffn_up.weight", 8192},
        {"blk.0.hc_attn_norm.weight", 1},
        {"blk.0.hc_ffn_norm.weight", 1},
        {"output_hc_down.weight", 256},
        {"output_hc_up.weight", 8192},
        {"output_hc_norm.weight", 1},
    };
    for (const Expect& e : expects) {
      const ShardPlan::Slice* s0 = find_slice(a, e.name);
      const ShardPlan::Slice* s3 = find_slice(b, e.name);
      CHECK(s0 != nullptr);
      CHECK(s3 != nullptr);
      if (s0 && s3) {
        CHECK_EQ(s0->end, e.rows);
        CHECK_EQ(s3->end, e.rows);  // TP4 的四个 rank 拿同一整份
        CHECK(s0->replicated && s3->replicated);
        CHECK(!s0->transposed_shard && !s3->transposed_shard);  // HC 不在 allreduce 边界
        CHECK_EQ(s0->begin, 0u);
        CHECK_EQ(a.shard_rows(e.name), e.rows);
      }
    }
    // 若 M2 真要切 HC：up 的行数必须能按流边界（hidden 的整数倍）分给 tp 个 rank；
    // down_inject 的 260 = lowrank + streams，按 256 切会漏 4 行，只能按 260 切。
    CHECK_EQ(8192u % static_cast<std::uint64_t>(t.tp), 0u);
    CHECK_EQ(8192u / static_cast<std::uint64_t>(t.tp), static_cast<std::uint64_t>(p.hidden));
    CHECK_EQ(260u % static_cast<std::uint64_t>(t.tp), 0u);   // 65 行/rank
    CHECK(260u % 256u != 0u);                              // 不能按 lowrank 256 切
  }
}

int main() {
  test_topology_parse();
  test_shard_plan_moe();
  test_shard_plan_dense();
  test_shard_plan_hc();
  std::printf("parallel_offline: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail == 0 ? 0 : 1;
}
