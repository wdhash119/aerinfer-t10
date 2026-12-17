// SPDX-License-Identifier: Apache-2.0
// tests/arch：Profile 构建、kind 工厂、adapter 命名与 capability_report 离线单测。
// 用内存 MetadataSource 驱动，不依赖真实 GGUF、不依赖 CUDA。
#include "pt10/arch.hpp"
#include "profile_source.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++g_failures;
  }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

class MemorySource final : public pt10::arch::MetadataSource {
 public:
  std::string arch = "qwen4exp";
  std::string name = "synthetic-qwen4exp";
  std::map<std::string, std::string> strings;
  std::map<std::string, std::int64_t> i64s;
  std::map<std::string, float> f32s;
  std::map<std::string, bool> bools;
  std::map<std::string, std::vector<std::int64_t>> i64_arrays;
  std::map<std::string, std::vector<std::string>> string_arrays;

  std::string architecture() const override { return arch; }
  std::string model_name() const override { return name; }

  bool has(std::string_view key) const override {
    const std::string k(key);
    return strings.count(k) || i64s.count(k) || f32s.count(k) || bools.count(k) ||
           i64_arrays.count(k) || string_arrays.count(k);
  }
  std::string get_string(std::string_view key, const std::string& fallback) const override {
    const auto it = strings.find(std::string(key));
    return it == strings.end() ? fallback : it->second;
  }
  std::int64_t get_i64(std::string_view key, std::int64_t fallback) const override {
    const auto it = i64s.find(std::string(key));
    return it == i64s.end() ? fallback : it->second;
  }
  float get_f32(std::string_view key, float fallback) const override {
    const auto it = f32s.find(std::string(key));
    return it == f32s.end() ? fallback : it->second;
  }
  bool get_bool(std::string_view key, bool fallback) const override {
    const auto it = bools.find(std::string(key));
    return it == bools.end() ? fallback : it->second;
  }
  std::vector<std::int64_t> get_i64_array(std::string_view key) const override {
    const auto it = i64_arrays.find(std::string(key));
    return it == i64_arrays.end() ? std::vector<std::int64_t>{} : it->second;
  }
  std::vector<std::string> get_string_array(std::string_view key) const override {
    const auto it = string_arrays.find(std::string(key));
    return it == string_arrays.end() ? std::vector<std::string>{} : it->second;
  }
};

MemorySource make_moe_source() {
  MemorySource s;
  s.strings["general.name"] = "synthetic-qwen4exp";
  s.i64s["qwen4exp.block_count"] = 12;
  s.i64s["qwen4exp.nextn_predict_layers"] = 1;
  s.i64s["qwen4exp.embedding_length"] = 2048;
  s.i64s["qwen4exp.context_length"] = 32768;
  s.i64s["qwen4exp.vocab_size"] = 151936;
  s.i64s["qwen4exp.attention.head_count"] = 16;
  s.i64s["qwen4exp.attention.head_count_kv"] = 2;
  s.i64s["qwen4exp.attention.key_length"] = 256;
  s.i64s["qwen4exp.attention.value_length"] = 256;
  s.i64s["qwen4exp.ssm.time_step_rank"] = 32;
  s.i64s["qwen4exp.ssm.group_count"] = 16;
  s.i64s["qwen4exp.ssm.state_size"] = 128;
  s.i64s["qwen4exp.ssm.conv_kernel"] = 4;
  s.i64s["qwen4exp.attention.indexer.head_count"] = 4;
  s.i64s["qwen4exp.attention.indexer.top_k"] = 512;
  s.i64s["qwen4exp.attention.indexer.key_length"] = 128;
  s.i64s["qwen4exp.rope.dimension_count"] = 64;
  s.f32s["qwen4exp.rope.freq_base"] = 1.0e7f;
  s.i64s["qwen4exp.feed_forward_length"] = 512;
  s.strings["qwen4exp.feed_forward_activation"] = "silu";
  s.i64s["qwen4exp.expert_count"] = 32;
  s.i64s["qwen4exp.expert_used_count"] = 8;
  s.i64s["qwen4exp.expert_feed_forward_length"] = 512;
  s.i64s["qwen4exp.expert_shared_feed_forward_length"] = 512;
  s.i64s["qwen4exp.expert_group_count"] = 8;
  s.i64s["qwen4exp.expert_group_used_count"] = 4;
  s.bools["qwen4exp.expert_norm_topk_prob"] = true;
  s.strings["qwen4exp.expert_score_function"] = "softmax";
  s.i64s["qwen4exp.expert_first_k"] = 1;
  s.i64s["qwen4exp.ple.ngram_size"] = 3;
  s.i64s["qwen4exp.ple.conv_kernel"] = 4;
  s.i64s["qwen4exp.ple.eos_token_id"] = 151645;
  s.i64_arrays["qwen4exp.ple.layers"] = {1, 4, 7};
  s.i64s["qwen4exp.ple.table_rows"] = 1000;
  s.i64s["qwen4exp.ple.table_cols"] = 48;
  s.i64s["qwen4exp.ple.kv_len_shrink"] = 2;
  s.strings["qwen4exp.ple.artifact_path"] = "ngram.bin";
  // 1 => linear, 0 => full attention（layer 3, 7 为 full）。
  s.i64_arrays["qwen4exp.attention.recurrent_layers"] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1};
  s.f32s["qwen4exp.attention.layer_norm_rms_epsilon"] = 1.0e-6f;
  return s;
}

bool contains(const std::vector<std::string>& v, const std::string& needle) {
  for (const auto& s : v) {
    if (s == needle) return true;
  }
  return false;
}

std::string join(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& s : v) out += s + "\n";
  return out;
}

}  // namespace

int main() {
  using namespace pt10;
  using namespace pt10::arch;

  // ---- to_string ----
  CHECK(to_string(ModelKind::Qwen4ExpMoE) == "Qwen4ExpMoE");
  CHECK(to_string(ModelKind::Qwen4Dense) == "Qwen4Dense");
  CHECK(to_string(TensorRole::AttnQ) != to_string(TensorRole::AttnK));
  CHECK(to_string(TensorRole::MoeExpDown) == "MoeExpDown");

  // ---- MoE profile ----
  const MemorySource s = make_moe_source();
  const Profile p = build_profile_from(s);
  CHECK(p.kind == ModelKind::Qwen4ExpMoE);
  CHECK(p.gguf_architecture == "qwen4exp");
  CHECK(p.model_name == "synthetic-qwen4exp");
  CHECK(p.n_layers == 11);
  CHECK(p.n_mtp_layers == 1);
  CHECK(p.hidden == 2048);
  CHECK(p.vocab == 151936);
  CHECK(p.context_train == 32768);
  CHECK(p.attn.n_heads == 16);
  CHECK(p.attn.n_kv_heads == 2);
  CHECK(p.attn.head_dim == 256);
  CHECK(p.attn.gdn_num_v_heads == 32);
  CHECK(p.attn.gdn_num_k_heads == 16);
  CHECK(p.attn.gdn_head_qk == 128);
  CHECK(p.attn.gdn_conv_kernel == 4);
  CHECK(p.attn.qsa_enabled);
  CHECK(p.attn.qsa_index_heads == 4);
  CHECK(p.attn.qsa_index_topk == 512);
  CHECK(p.attn.qsa_index_rope_dim == 128);
  CHECK(p.attn.partial_rotary_dim == 64);
  CHECK(p.attn.rope_theta == 1.0e7f);
  CHECK(p.mlp.intermediate == 512);
  CHECK(p.mlp.activation == "silu");
  CHECK(p.moe.n_experts == 32);
  CHECK(p.moe.experts_per_token == 8);
  CHECK(p.moe.intermediate == 512);
  CHECK(p.moe.shared_experts == 1);
  CHECK(p.moe.n_group == 8);
  CHECK(p.moe.topk_group == 4);
  CHECK(p.moe.renormalize);
  CHECK(p.moe.first_layer == 1);
  CHECK(p.moe.score_function == "softmax");
  CHECK(p.has_moe());
  CHECK(p.has_ple());
  CHECK(p.ple.ngram_size == 3);
  CHECK(p.ple.conv_kernel == 4);
  CHECK(p.ple.eos_token_id == 151645);
  CHECK(p.ple.table_rows == 1000);
  CHECK(p.ple.table_cols == 48);
  CHECK(p.ple.kv_len_shrink == 2);
  CHECK(p.ple.artifact_path_hint == "ngram.bin");
  // ple.layers = {1,4,7} 是 0-based block 索引 => 层 1,4,7。
  CHECK(p.ple.start_layer == 1);
  CHECK(p.ple.end_layer == 7);
  CHECK(p.layer_has_ple.size() == p.n_layers);
  CHECK(p.layer_has_ple[1] && p.layer_has_ple[4] && p.layer_has_ple[7]);
  CHECK(!p.layer_has_ple[0] && !p.layer_has_ple[2]);
  CHECK(p.layer_kinds.size() == p.n_layers);
  CHECK(p.layer_kinds[3] == LayerKind::FullAttn);
  CHECK(p.layer_kinds[7] == LayerKind::FullAttn);
  CHECK(p.layer_kinds[0] == LayerKind::LinearAttn);
  CHECK(p.final_norm.type == "rmsnorm");
  CHECK(p.preferred_activation == DType::F16);
  CHECK(p.experts_on_layer(0) == 0);
  CHECK(p.experts_on_layer(1) == 32);
  CHECK(p.experts_on_layer(10) == 32);
  // 合成源未提供 hc_count/hc_lowrank => 缺失即 0，has_hc() 为假。
  CHECK(p.hc_count == 0);
  CHECK(p.hc_lowrank == 0);
  CHECK(!p.has_hc());

  // ---- HC 字段（T-12）----
  // 键名与 NInfer gguf_native.cpp:151-152 一致：
  // qwen4exp.hyper_connection.count=4 / qwen4exp.hyper_connection.low_rank=hidden/8。
  {
    MemorySource hc = make_moe_source();
    hc.i64s["qwen4exp.hyper_connection.count"] = 4;
    hc.i64s["qwen4exp.hyper_connection.low_rank"] = 256;  // hidden=2048 => hidden/8
    const Profile hp = build_profile_from(hc);
    CHECK(hp.hc_count == 4);
    CHECK(hp.hc_lowrank == 256);
    CHECK(hp.has_hc());
    // 只加字段，不加 TensorRole：Profile 几何与其他字段不受影响。
    CHECK(hp.n_layers == p.n_layers);
    CHECK(hp.hidden == 2048);
  }
  // 与 NInfer 校验不一致的值不抛错，如实填入，由下游按 has_hc() 自决。
  {
    MemorySource odd = make_moe_source();
    odd.i64s["qwen4exp.hyper_connection.count"] = 3;
    odd.i64s["qwen4exp.hyper_connection.low_rank"] = 17;  // != hidden/8
    const Profile op = build_profile_from(odd);
    CHECK(op.hc_count == 3);
    CHECK(op.hc_lowrank == 17);
    CHECK(op.has_hc());
  }
  // 旧内部名（无 hyper_connection. 路径）不是 GGUF 键，不应被误读。
  {
    MemorySource legacy = make_moe_source();
    legacy.i64s["qwen4exp.hc_count"] = 4;
    legacy.i64s["qwen4exp.hc_lowrank"] = 256;
    const Profile lp = build_profile_from(legacy);
    CHECK(!lp.has_hc());
    // 看板 M-82：除了 has_hc()，显式断言两个字段本身没被旧键名填上。
    CHECK(lp.hc_count == 0);
    CHECK(lp.hc_lowrank == 0);
  }
  // 只给 hyper_connection.count 不给 low_rank（或反之）也不抛错。
  {
    MemorySource partial = make_moe_source();
    partial.i64s["qwen4exp.hyper_connection.count"] = 4;
    const Profile pp = build_profile_from(partial);
    CHECK(pp.hc_count == 4);
    CHECK(pp.hc_lowrank == 0);
    CHECK(pp.has_hc());
  }

  // ---- 晚绑定的默认 kind / dense ----
  MemorySource dense = make_moe_source();
  dense.i64s.erase("qwen4exp.expert_count");
  const Profile dp = build_profile_from(dense);
  CHECK(dp.kind == ModelKind::Qwen4Dense);
  CHECK(!dp.has_moe());
  CHECK(dp.experts_on_layer(1) == 0);
  CHECK(dp.moe.n_experts == 0);

  // ---- 未知 architecture / 缺失键 ----
  bool threw_unsupported = false;
  try {
    MemorySource bad = make_moe_source();
    bad.arch = "llama";
    (void)build_profile_from(bad);
  } catch (const Error& e) {
    threw_unsupported = e.code() == Error::Code::Unsupported &&
                        std::string(e.what()).find("llama") != std::string::npos;
  }
  CHECK(threw_unsupported);

  bool threw_contract = false;
  try {
    MemorySource missing = make_moe_source();
    missing.i64s.erase("qwen4exp.block_count");
    (void)build_profile_from(missing);
  } catch (const Error& e) {
    threw_contract = e.code() == Error::Code::Contract;
  }
  CHECK(threw_contract);

  bool threw_ple_range = false;
  try {
    MemorySource bad_ple = make_moe_source();
    bad_ple.i64_arrays["qwen4exp.ple.layers"] = {99};
    (void)build_profile_from(bad_ple);
  } catch (const Error& e) {
    threw_ple_range = e.code() == Error::Code::Contract;
  }
  CHECK(threw_ple_range);

  // recurrent_layers 数组比 block_count 短时必须抛错，不能静默把缺失层当 FullAttn
  //（上游 gguf_native.cpp:108 同一情况也是 missing()）。
  bool threw_short_recurrent = false;
  try {
    MemorySource short_recurrent = make_moe_source();
    // 合成源有 11 层；只给前 8 个标记，剩下 3 层无定义。
    short_recurrent.i64_arrays["qwen4exp.attention.recurrent_layers"] = {1, 1, 1, 0, 1, 1, 1, 0};
    (void)build_profile_from(short_recurrent);
  } catch (const Error& e) {
    threw_short_recurrent = e.code() == Error::Code::Contract;
  }
  CHECK(threw_short_recurrent);

  // 数组长度等于 n_layers 仍然正常（边界），多长的尾巴不影响前 n_layers 层。
  bool short_recurrent_ok = true;
  try {
    MemorySource exact = make_moe_source();
    exact.i64_arrays["qwen4exp.attention.recurrent_layers"] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1};
    const Profile ep = build_profile_from(exact);
    CHECK(ep.layer_kinds.size() == ep.n_layers);
    CHECK(ep.layer_kinds[3] == LayerKind::FullAttn);
    MemorySource longer = make_moe_source();
    longer.i64_arrays["qwen4exp.attention.recurrent_layers"] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0};
    const Profile lp2 = build_profile_from(longer);
    CHECK(lp2.layer_kinds.size() == lp2.n_layers);
    CHECK(lp2.layer_kinds[0] == LayerKind::LinearAttn);
  } catch (const Error&) {
    short_recurrent_ok = false;
  }
  CHECK(short_recurrent_ok);

  // ---- 工厂与命名 ----
  auto moe = create_adapter(ModelKind::Qwen4ExpMoE);
  CHECK(moe != nullptr);
  CHECK(moe->kind() == ModelKind::Qwen4ExpMoE);
  CHECK(moe->tensor_name(p, 0, TensorRole::TokenEmbedding) == "token_embd.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::LmHead) == "output.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::FinalNorm) == "output_hc_norm.weight");
  CHECK(moe->tensor_name(p, 3, TensorRole::AttnQ) == "blk.3.attn_q.weight");
  CHECK(moe->tensor_name(p, 3, TensorRole::AttnKNorm) == "blk.3.attn_k_norm.weight");
  CHECK(moe->tensor_name(p, 3, TensorRole::QsaIndexQ) == "blk.3.indexer.q_proj.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::GdnQkv) == "blk.0.attn_qkv_gate.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::GdnDown) == "blk.0.ssm_beta_alpha.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::GdnOut) == "blk.0.ssm_out.weight");
  CHECK(moe->tensor_name(p, 1, TensorRole::MoeGate) == "blk.1.ffn_gate_inp.weight");
  CHECK(moe->tensor_name(p, 1, TensorRole::MoeExpDown) == "blk.1.ffn_down_exps.weight");
  CHECK(moe->tensor_name(p, 1, TensorRole::MoeSharedDown) == "blk.1.ffn_down_shexp.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::MlpGate) == "blk.0.ffn_gate.weight");
  CHECK(moe->tensor_name(p, 0, TensorRole::PleDense) == "blk.0.ple_value.weight");

  const auto experts = moe->expert_tensor_names(p, 1, TensorRole::MoeExpDown);
  CHECK(experts.size() == p.moe.n_experts);
  CHECK(!experts.empty() && experts[0] == "blk.1.ffn_down_exps.weight#expert=0");
  CHECK(experts.size() > 1 && experts[1] == "blk.1.ffn_down_exps.weight#expert=1");
  CHECK(moe->expert_tensor_names(p, 1, TensorRole::MoeSharedDown).empty());

  const auto req = moe->required_tensors(p);
  CHECK(contains(req, "token_embd.weight"));
  CHECK(contains(req, "output.weight"));
  CHECK(contains(req, "blk.0.attn_qkv_gate.weight"));
  CHECK(contains(req, "blk.3.attn_q.weight"));
  CHECK(contains(req, "blk.3.indexer.k_norm.weight"));
  CHECK(contains(req, "blk.1.ffn_down_exps.weight"));
  CHECK(contains(req, "blk.1.ple_conv1d.weight"));
  CHECK(!contains(req, "blk.3.ffn_gate.weight"));  // MoE 层不含 dense ffn

  auto dense_ad = create_adapter(ModelKind::Qwen4Dense);
  CHECK(dense_ad != nullptr);
  CHECK(dense_ad->kind() == ModelKind::Qwen4Dense);
  CHECK(dense_ad->expert_tensor_names(dp, 1, TensorRole::MoeExpDown).empty());
  const auto dreq = dense_ad->required_tensors(dp);
  CHECK(contains(dreq, "blk.1.ffn_gate.weight"));
  CHECK(!contains(dreq, "blk.1.ffn_gate_exps.weight"));

  bool threw_factory = false;
  try {
    (void)create_adapter(ModelKind::Unknown);
  } catch (const Error& e) {
    threw_factory = e.code() == Error::Code::Unsupported;
  }
  CHECK(threw_factory);

  // ---- capability_report ----
  const auto report = capability_report(p, 4);
  const std::string text = join(report);
  CHECK(!report.empty());
  CHECK(text.find("kind: Qwen4ExpMoE") != std::string::npos);
  CHECK(text.find("devices: 4") != std::string::npos);
  CHECK(text.find("head_dim=256") != std::string::npos);
  CHECK(text.find("moe: experts=32") != std::string::npos);
  CHECK(text.find("ple: ngram_size=3") != std::string::npos);
  CHECK(text.find("linear_attention=") != std::string::npos);

  // 非 2 的幂设备数会给出均分提示（32 % 3 != 0）。
  const auto report3 = capability_report(p, 3);
  CHECK(join(report3).find("not an integer") != std::string::npos);

  if (g_failures != 0) {
    std::fprintf(stderr, "arch test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("arch test ok: kind=%s layers=%u experts=%u ple_layers=%zu required=%zu\n",
              to_string(p.kind).c_str(), p.n_layers, p.moe.n_experts,
              static_cast<std::size_t>(p.ple.end_layer - p.ple.start_layer + 1), req.size());
  return 0;
}
