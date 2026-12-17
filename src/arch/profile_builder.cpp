// SPDX-License-Identifier: Apache-2.0
// Profile 纯构建层：MetadataSource -> Profile。不依赖 GgufFile 实现，
// 单测用内存字典驱动（tests/arch）。键位参照 ninfer-t10 的
// src/models/qwen4_exp/load/gguf_native.cpp（生产已验证的 qwen4exp 键集）
// 与真实 bundle 实测（见 docs/ARCHITECTURE.md 的映射表）。
#include "profile_source.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pt10::arch {
namespace {

constexpr std::string_view kPrefix = "qwen4exp.";

[[noreturn]] void fail(const MetadataSource& src, const std::string& what) {
  throw Error(Error::Code::Contract, "profile: missing required GGUF key",
              what + " (architecture=" + src.architecture() + ")");
}

std::int64_t req_i64(const MetadataSource& src, std::string_view key) {
  const std::string full(kPrefix);
  if (!src.has(full + std::string(key))) fail(src, std::string(key));
  const std::int64_t v = src.get_i64(full + std::string(key), 0);
  if (v == 0) fail(src, std::string(key) + " (zero)");
  return v;
}

std::int64_t opt_i64(const MetadataSource& src, std::string_view key, std::int64_t fallback) {
  const std::string full(kPrefix);
  if (!src.has(full + std::string(key))) return fallback;
  return src.get_i64(full + std::string(key), fallback);
}

std::uint32_t u32(std::int64_t v) {
  if (v < 0) throw Error(Error::Code::Contract, "profile: negative GGUF value", std::to_string(v));
  return static_cast<std::uint32_t>(v);
}

}  // namespace

Profile build_profile_from(const MetadataSource& src) {
  const std::string arch = src.architecture();
  Profile p;
  p.gguf_architecture = arch;
  p.model_name = src.model_name();

  if (arch != "qwen4exp") {
    throw Error(Error::Code::Unsupported, "profile: unsupported general.architecture", arch);
  }

  // ---- kind 判定：有专家路由 => MoE，无 => Dense（规则记录在 ARCHITECTURE.md）----
  const bool has_experts = src.has(std::string(kPrefix) + "expert_count") &&
                           src.get_i64(std::string(kPrefix) + "expert_count", 0) > 0;
  p.kind = has_experts ? ModelKind::Qwen4ExpMoE : ModelKind::Qwen4Dense;

  // ---- 全局结构 ----
  const std::int64_t block_count = req_i64(src, "block_count");
  const std::int64_t nextn = opt_i64(src, "nextn_predict_layers", 0);
  if (nextn >= block_count) fail(src, "nextn_predict_layers >= block_count");
  p.n_layers = u32(block_count - nextn);
  p.n_mtp_layers = u32(nextn);
  p.hidden = u32(req_i64(src, "embedding_length"));
  p.context_train = u32(req_i64(src, "context_length"));

  // ---- hyper-connection（HC）几何 ----
  // GGUF 键位依据 ninfer-t10/src/models/qwen4_exp/load/gguf_native.cpp:151-152
  // （"hc_count" <- hyper_connection.count、"hc_lowrank" <- hyper_connection.low_rank，
  // 前缀由 opt_i64 拼成 qwen4exp.*；实测真实 bundle 正是这两个键）。
  // 键缺失时留 0（= 不带 HC），不硬编默认值；读到与 NInfer 校验不符的值
  // （hc_lowrank != hidden/8 或 hc_count != 4）也不抛错，如实填入让下游按 has_hc() 判断。
  p.hc_count = u32(opt_i64(src, "hyper_connection.count", 0));
  p.hc_lowrank = u32(opt_i64(src, "hyper_connection.low_rank", 0));

  // vocab：优先 qwen4exp.vocab_size，缺省回落分词表长度。
  if (src.has(std::string(kPrefix) + "vocab_size")) {
    p.vocab = u32(src.get_i64(std::string(kPrefix) + "vocab_size", 0));
  } else {
    p.vocab = u32(static_cast<std::int64_t>(src.get_string_array("tokenizer.ggml.tokens").size()));
  }
  if (p.vocab == 0) fail(src, "vocab (vocab_size / tokenizer.ggml.tokens)");

  // ---- 注意力（QSA 主注意力 + GDN 线性注意力 + indexer）----
  AttentionDesc& a = p.attn;
  a.n_heads = u32(req_i64(src, "attention.head_count"));
  a.n_kv_heads = u32(req_i64(src, "attention.head_count_kv"));
  a.head_dim = u32(req_i64(src, "attention.key_length"));
  const std::int64_t value_len =
      src.has(std::string(kPrefix) + "attention.value_length")
          ? src.get_i64(std::string(kPrefix) + "attention.value_length", a.head_dim)
          : a.head_dim;
  if (value_len != static_cast<std::int64_t>(a.head_dim)) {
    throw Error(Error::Code::Contract, "profile: attention key/value head widths differ");
  }
  a.gdn_num_v_heads = u32(req_i64(src, "ssm.time_step_rank"));
  a.gdn_num_k_heads = u32(req_i64(src, "ssm.group_count"));
  const std::int64_t state = req_i64(src, "ssm.state_size");
  a.gdn_head_qk = u32(state);
  a.gdn_head_v = u32(state);
  a.gdn_conv_kernel = u32(req_i64(src, "ssm.conv_kernel"));
  if (src.has(std::string(kPrefix) + "attention.indexer.head_count")) {
    a.qsa_index_heads = u32(req_i64(src, "attention.indexer.head_count"));
    a.qsa_index_topk = u32(req_i64(src, "attention.indexer.top_k"));
    a.qsa_index_rope_dim = u32(req_i64(src, "attention.indexer.key_length"));
  }
  a.qsa_enabled = a.n_heads > 0 && a.qsa_index_heads > 0;
  a.partial_rotary_dim = u32(opt_i64(src, "rope.dimension_count", 0));
  a.rope_theta = src.has(std::string(kPrefix) + "rope.freq_base")
                     ? src.get_f32(std::string(kPrefix) + "rope.freq_base", 1.0e7f)
                     : 1.0e7f;

  // ---- 稠密 FFN ----
  p.mlp.intermediate = u32(opt_i64(src, "feed_forward_length", 0));
  p.mlp.activation = src.get_string(std::string(kPrefix) + "feed_forward_activation", "silu");
  if (p.mlp.activation.empty()) p.mlp.activation = "silu";

  // ---- MoE ----
  MoeDesc& m = p.moe;
  if (has_experts) {
    m.n_experts = u32(req_i64(src, "expert_count"));
    m.experts_per_token = u32(req_i64(src, "expert_used_count"));
    m.intermediate = u32(req_i64(src, "expert_feed_forward_length"));
    m.shared_experts =
        src.has(std::string(kPrefix) + "expert_shared_feed_forward_length") &&
                src.get_i64(std::string(kPrefix) + "expert_shared_feed_forward_length", 0) > 0
            ? 1u
            : 0u;
    m.n_group = u32(opt_i64(src, "expert_group_count", 0));
    m.topk_group = u32(opt_i64(src, "expert_group_used_count", 0));
    m.renormalize = src.get_bool(std::string(kPrefix) + "expert_norm_topk_prob", true);
    m.first_layer = u32(opt_i64(src, "expert_first_k", 0));
    m.score_function =
        src.get_string(std::string(kPrefix) + "expert_score_function", "softmax");
    if (m.score_function.empty()) m.score_function = "softmax";
  }

  // ---- PLE ----
  PleDesc& ple = p.ple;
  const bool ple_present = src.has(std::string(kPrefix) + "ple.ngram_size");
  ple.enabled = ple_present && req_i64(src, "ple.ngram_size") > 0;
  if (ple_present) {
    ple.ngram_size = u32(req_i64(src, "ple.ngram_size"));
    ple.conv_kernel = u32(opt_i64(src, "ple.conv_kernel", 0));
    ple.eos_token_id = static_cast<std::int32_t>(opt_i64(src, "ple.eos_token_id", -1));
    const auto ple_layers = src.get_i64_array(std::string(kPrefix) + "ple.layers");
    // 索引基：0-based block 索引。依据 ninfer-t10 tools/convert/qwen4_exp_gguf.py
    //（L314 `ple = g["ple_layers"]`，L388 `if layer in ple:` 且 layer 从 0 起）与
    // gguf_native.cpp L100/L153 原样透传；真实 text bundle 的 [1] 正对应 blk.1.*。
    for (std::int64_t v : ple_layers) {
      if (v < 0 || v >= static_cast<std::int64_t>(p.n_layers)) {
        throw Error(Error::Code::Contract, "profile: ple.layers index out of range",
                    std::to_string(v) + " (n_layers=" + std::to_string(p.n_layers) + ")");
      }
    }
    for (std::uint32_t layer = 0; layer < p.n_layers; ++layer) {
      const std::int64_t probe = static_cast<std::int64_t>(layer);
      const bool hit =
          std::find(ple_layers.begin(), ple_layers.end(), probe) != ple_layers.end();
      p.layer_has_ple.push_back(hit);
    }
    if (!ple_layers.empty()) {
      ple.start_layer = u32(*std::min_element(ple_layers.begin(), ple_layers.end()));
      ple.end_layer = u32(*std::max_element(ple_layers.begin(), ple_layers.end()));
    }
    ple.table_rows = static_cast<std::uint64_t>(opt_i64(src, "ple.table_rows", 0));
    ple.table_cols = static_cast<std::uint64_t>(opt_i64(src, "ple.table_cols", 0));
    ple.kv_len_shrink = u32(opt_i64(src, "ple.kv_len_shrink", 0));
    ple.artifact_path_hint =
        src.get_string(std::string(kPrefix) + "ple.artifact_path", {});
  } else {
    p.layer_has_ple.assign(p.n_layers, false);
  }

  // ---- 每层注意力类型 ----
  // 有 attention.recurrent_layers 布尔数组时逐项读；否则按 full_attention_interval
  // 排布（(layer+1) % interval == 0 => FullAttn），与 transformers 的放置规则一致。
  p.layer_kinds.reserve(p.n_layers);
  if (src.has(std::string(kPrefix) + "attention.recurrent_layers")) {
    // GgufFile 没有 bool 数组读取接口；用 i64 数组近似（GGUF bool 存 0/1）。
    const auto recurrent = src.get_i64_array(std::string(kPrefix) + "attention.recurrent_layers");
    // 数组比 block_count 短时**抛错**，不静默按 FullAttn：上游对同一情况是 missing()
    // （provenance: ninfer-t10/src/models/qwen4_exp/load/gguf_native.cpp:108
    // `if (recurrent.size() < stored_layers) { missing(...); }`）。
    // 真实 bundle 该数组长度 41 >= n_layers 40，本条只在数组被截断的异常 metadata 下触发。
    if (recurrent.size() < p.n_layers) {
      throw Error(Error::Code::Contract, "profile: attention.recurrent_layers shorter than block_count",
                  std::to_string(recurrent.size()) + " < " + std::to_string(p.n_layers));
    }
    for (std::uint32_t layer = 0; layer < p.n_layers; ++layer) {
      const bool linear = recurrent[layer] != 0;
      p.layer_kinds.push_back(linear ? LayerKind::LinearAttn : LayerKind::FullAttn);
    }
  } else {
    const std::int64_t interval = opt_i64(src, "full_attention_interval", 4);
    for (std::uint32_t layer = 0; layer < p.n_layers; ++layer) {
      const bool full = interval > 0 && ((layer + 1) % static_cast<std::uint32_t>(interval)) == 0;
      p.layer_kinds.push_back(full ? LayerKind::FullAttn : LayerKind::LinearAttn);
    }
  }

  // ---- 归一化 ----
  const float eps = src.has(std::string(kPrefix) + "attention.layer_norm_rms_epsilon")
                        ? src.get_f32(std::string(kPrefix) + "attention.layer_norm_rms_epsilon",
                                      1.0e-6f)
                        : 1.0e-6f;
  p.input_norm = NormDesc{"rmsnorm", eps};
  p.post_attn_norm = NormDesc{"rmsnorm", eps};
  p.final_norm = NormDesc{"rmsnorm", eps};

  p.preferred_activation = DType::F16;  // sm_75 无 bf16 Tensor Core
  return p;
}

std::uint32_t Profile::experts_on_layer(std::uint32_t layer) const noexcept {
  if (!has_moe() || layer < moe.first_layer) return 0;
  return layer < layer_kinds.size() && layer_kinds[layer] == LayerKind::Mlp ? moe.n_experts
                                                                            : moe.n_experts;
}

}  // namespace pt10::arch