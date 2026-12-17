// SPDX-License-Identifier: Apache-2.0
// 结构与设备的可行性检查：返回人类可读结论列表，供启动日志与 --dry-run。
#include "pt10/arch.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pt10::arch {

std::vector<std::string> capability_report(const Profile& p, std::uint32_t n_devices) {
  std::vector<std::string> lines;

  lines.push_back("kind: " + to_string(p.kind) + " (architecture=" + p.gguf_architecture +
                  ", model=" + p.model_name + ")");
  lines.push_back("shape: layers=" + std::to_string(p.n_layers) + " (+" +
                  std::to_string(p.n_mtp_layers) + " MTP), hidden=" + std::to_string(p.hidden) +
                  ", vocab=" + std::to_string(p.vocab) +
                  ", context=" + std::to_string(p.context_train));
  lines.push_back("devices: " + std::to_string(n_devices));

  if (p.kind == ModelKind::Unknown) {
    lines.push_back("error: ModelKind is Unknown; cannot select kernels");
  }

  // ---- 注意力 ----
  const AttentionDesc& a = p.attn;
  lines.push_back("attention: heads=" + std::to_string(a.n_heads) +
                  ", kv_heads=" + std::to_string(a.n_kv_heads) +
                  ", head_dim=" + std::to_string(a.head_dim) +
                  ", partial_rotary_dim=" + std::to_string(a.partial_rotary_dim));
  if (a.head_dim != 0 && a.head_dim != 256 && a.head_dim != 128) {
    lines.push_back("warning: head_dim=" + std::to_string(a.head_dim) +
                    " is not covered by the sm_75 attention kernels (expected 256 or 128)");
  }
  if (a.n_kv_heads == 0 || (a.n_heads % a.n_kv_heads) != 0) {
    lines.push_back("error: n_heads is not a multiple of n_kv_heads");
  }
  if (a.qsa_enabled) {
    lines.push_back("qsa: index_heads=" + std::to_string(a.qsa_index_heads) +
                    ", top_k=" + std::to_string(a.qsa_index_topk) +
                    ", rope_dim=" + std::to_string(a.qsa_index_rope_dim));
  } else {
    lines.push_back("qsa: disabled (no indexer)");
  }
  lines.push_back("gdn: v_heads=" + std::to_string(a.gdn_num_v_heads) +
                  ", k_heads=" + std::to_string(a.gdn_num_k_heads) +
                  ", head_qk=" + std::to_string(a.gdn_head_qk) +
                  ", head_v=" + std::to_string(a.gdn_head_v) +
                  ", conv_kernel=" + std::to_string(a.gdn_conv_kernel));

  // ---- FFN / MoE ----
  if (p.has_moe()) {
    lines.push_back("moe: experts=" + std::to_string(p.moe.n_experts) +
                    ", top_k=" + std::to_string(p.moe.experts_per_token) +
                    ", intermediate=" + std::to_string(p.moe.intermediate) +
                    ", shared_experts=" + std::to_string(p.moe.shared_experts) +
                    ", group=" + std::to_string(p.moe.n_group) + "/" +
                    std::to_string(p.moe.topk_group) +
                    ", first_layer=" + std::to_string(p.moe.first_layer) +
                    ", score=" + p.moe.score_function);
    if (n_devices > 0 && (p.moe.n_experts % n_devices) != 0) {
      lines.push_back("note: experts per device is not an integer for " +
                      std::to_string(n_devices) + " device(s); shard plan rounds unevenly");
    }
  } else {
    lines.push_back("mlp: dense intermediate=" + std::to_string(p.mlp.intermediate) +
                    ", activation=" + p.mlp.activation);
  }

  // ---- PLE ----
  if (p.has_ple()) {
    const std::uint64_t bytes_per_row = p.ple.table_cols > 0 ? p.ple.table_cols * 2 : 0;
    const std::uint64_t total_bytes = bytes_per_row * p.ple.table_rows;
    lines.push_back("ple: ngram_size=" + std::to_string(p.ple.ngram_size) +
                    ", layers=" + std::to_string(p.ple.start_layer) + ".." +
                    std::to_string(p.ple.end_layer) +
                    ", table=" + std::to_string(p.ple.table_rows) + "x" +
                    std::to_string(p.ple.table_cols) + " (~" +
                    std::to_string(total_bytes >> 20) + " MiB, host-RAM)");
  } else {
    lines.push_back("ple: disabled");
  }

  // ---- 逐层分布 ----
  std::uint32_t linear = 0, full = 0;
  for (LayerKind k : p.layer_kinds) {
    if (k == LayerKind::FullAttn) {
      ++full;
    } else if (k == LayerKind::LinearAttn) {
      ++linear;
    }
  }
  lines.push_back("layer_kinds: linear_attention=" + std::to_string(linear) +
                  ", full_attention=" + std::to_string(full) +
                  ", total=" + std::to_string(p.layer_kinds.size()));

  return lines;
}

}  // namespace pt10::arch
