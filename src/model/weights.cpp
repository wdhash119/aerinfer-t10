// SPDX-License-Identifier: Apache-2.0
// 合成权重清单与确定性生成 + 小几何合成 Profile（CPU 参考单测 / Engine synthetic 路径）。
// 名字一律来自 ArchAdapter::tensor_name；本文件不出现任何具体模型名字符串分支。
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "geom.hpp"
#include "model.hpp"

namespace pt10::model {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

std::uint64_t fnv1a(std::string_view text) {
  std::uint64_t h = kFnvOffset;
  for (unsigned char c : text) {
    h ^= static_cast<std::uint64_t>(c);
    h *= kFnvPrime;
  }
  return h;
}

std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// [0, 1) 的确定性 float（取 24 位尾数，跨平台一致）。
float unit01(std::uint64_t h) {
  return static_cast<float>((splitmix64(h) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

// [-1, 1)
float unit_signed(std::uint64_t h) { return unit01(h) * 2.0f - 1.0f; }

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

void fill_synthetic_matrix(Matrix& m, const std::string& name, std::uint64_t seed) {
  const std::uint64_t name_hash = fnv1a(name);
  const std::uint64_t base = splitmix64(seed ^ name_hash);
  const std::size_t total = static_cast<std::size_t>(m.rows * m.cols);
  m.data.resize(total);

  const bool is_norm = ends_with(name, "norm.weight");
  const bool is_hc_norm = is_norm && name.find("hc_") != std::string::npos;
  const bool is_ssm_a = ends_with(name, "ssm_a");
  const bool is_dt_bias = ends_with(name, "dt_bias");
  const float fan_in = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(m.cols)));

  for (std::size_t i = 0; i < total; ++i) {
    const float u = unit_signed(base + static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull);
    float value = 0.0f;
    if (is_hc_norm) {
      // HC norm 是已中心化的权重（公式里为 offset + norm，offset=1，见 ninfer-t10
      // include/ninfer/ops/hyper_connection.h:28 与 :35），因此合成值取 0 附近。
      value = 0.1f * u;
    } else if (is_norm) {
      // 可学 gamma 附近（RMSNorm: y = x * rsqrt(mean(x^2)+eps) * gamma，d128.cuh:36-40）
      value = 1.0f + 0.1f * u;
    } else if (is_ssm_a) {
      // ssm_a 存 log 系数（裁决：gdn a is log），取 0 附近的温和值保证 decay 不溢出
      value = 0.25f * u;
    } else if (is_dt_bias) {
      value = 0.25f * u;
    } else {
      value = fan_in * u;
    }
    m.data[i] = value;
  }
}

}  // namespace

std::vector<TensorSpec> required_cpu_tensors(const arch::Profile& p, const arch::ArchAdapter& adapter) {
  std::vector<TensorSpec> out;
  auto push = [&](const std::string& name, std::uint64_t rows, std::uint64_t cols) {
    out.push_back(TensorSpec{name, rows, cols});
  };
  if (p.hidden == 0 || p.vocab == 0) {
    throw Error(Error::Code::Contract, "model: profile has hidden==0 or vocab==0",
                "hidden=" + std::to_string(p.hidden) + " vocab=" + std::to_string(p.vocab));
  }
  const std::uint64_t hid = p.hidden;
  const std::uint64_t voc = p.vocab;

  push(adapter.tensor_name(p, 0, arch::TensorRole::TokenEmbedding), voc, hid);
  push(adapter.tensor_name(p, 0, arch::TensorRole::LmHead), voc, hid);

  // HC（hyper-connection）：真实 qwen4exp bundle 的残差流宽度 = hc_count * hidden，
  // 逐层 input/post-attn norm 就在 hc_{attn,ffn}_norm 里（没有普通 attn_norm/ffn_norm）；
  // FinalNorm 角色映射到的 output_hc_norm.weight 宽度也是 hc_count * hidden（不是 hidden）。
  const bool hc = p.has_hc();
  const std::uint64_t streams = p.hc_count;
  const std::uint64_t lowrank = p.hc_lowrank;
  const std::uint64_t width = streams * hid;
  if (hc && lowrank == 0) {
    throw Error(Error::Code::Contract, "model: profile has_hc() but hc_lowrank == 0");
  }
  const std::string final_norm = adapter.tensor_name(p, 0, arch::TensorRole::FinalNorm);
  if (hc) {
    push(final_norm, 1, width);
    push(final_hc_name(final_norm, "up"), width, lowrank);
    push(final_hc_name(final_norm, "down"), lowrank, width);
  } else {
    push(final_norm, 1, hid);
  }

  const arch::AttentionDesc& a = p.attn;
  for (std::uint32_t layer = 0; layer < p.n_layers; ++layer) {
    const bool full = layer_is_full_attn(p, layer);
    const std::string prefix = layer_prefix_of_layer(p, adapter, layer, full);
    if (hc) {
      for (const char* which : {"attn", "ffn"}) {
        push(layer_hc_name(prefix, which, "norm"), 1, width);
        push(layer_hc_name(prefix, which, "up"), width, lowrank);
        push(layer_hc_name(prefix, which, "down_inject"), lowrank + streams, width);
      }
    } else {
      // 单流残差合成路径的 provisional 逐层 norm（真实 bundle 无此张量名）。
      push(layer_attn_norm_name(prefix), 1, hid);
      push(layer_ffn_norm_name(prefix), 1, hid);
    }

    if (full) {
      if (a.head_dim == 0 || a.n_heads == 0 || a.n_kv_heads == 0) {
        throw Error(Error::Code::Contract, "model: full-attention layer with zero head geometry",
                    "layer=" + std::to_string(layer));
      }
      const std::uint64_t q_dim = static_cast<std::uint64_t>(a.n_heads) * a.head_dim;
      const std::uint64_t kv_dim = static_cast<std::uint64_t>(a.n_kv_heads) * a.head_dim;
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnQ), 2 * q_dim, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnK), kv_dim, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnV), kv_dim, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnO), hid, q_dim);
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnQNorm), 1, a.head_dim);
      push(adapter.tensor_name(p, layer, arch::TensorRole::AttnKNorm), 1, a.head_dim);
      if (a.qsa_enabled) {
        // indexer 的 head width 取 qsa_index_rope_dim（Profile 里它同时是 indexer 的 key_length）。
        if (a.qsa_index_rope_dim == 0 || a.qsa_index_heads == 0) {
          throw Error(Error::Code::Contract, "model: qsa_enabled but indexer geometry is zero",
                      "layer=" + std::to_string(layer));
        }
        const std::uint64_t idx_dim = a.qsa_index_rope_dim;
        const std::string q_norm = adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
        push(adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexQ),
             static_cast<std::uint64_t>(a.qsa_index_heads) * idx_dim, hid);
        push(adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexK), idx_dim, hid);
        push(q_norm, 1, idx_dim);
        push(indexer_k_norm_name(q_norm), 1, idx_dim);
      }
    } else {
      if (a.gdn_num_k_heads == 0 || a.gdn_num_v_heads == 0 || a.gdn_head_qk == 0 ||
          a.gdn_head_v == 0 || a.gdn_conv_kernel == 0) {
        throw Error(Error::Code::Contract, "model: linear-attention layer with zero GDN geometry",
                    "layer=" + std::to_string(layer));
      }
      if (a.gdn_num_v_heads % a.gdn_num_k_heads != 0) {
        throw Error(Error::Code::Contract, "model: gdn value heads not a multiple of key heads",
                    std::to_string(a.gdn_num_v_heads) + " / " + std::to_string(a.gdn_num_k_heads));
      }
      const std::uint64_t kd = static_cast<std::uint64_t>(a.gdn_num_k_heads) * a.gdn_head_qk;
      const std::uint64_t vd = static_cast<std::uint64_t>(a.gdn_num_v_heads) * a.gdn_head_v;
      const std::uint64_t conv_ch = 2 * kd + vd;
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnQkv), 2 * kd + 2 * vd, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnConvW), conv_ch, a.gdn_conv_kernel);
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnAlog), 1, a.gdn_num_v_heads);
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnDown), 2 * a.gdn_num_v_heads, hid);
      push(layer_dt_bias_name(prefix), 1, a.gdn_num_v_heads);
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnNorm), 1, a.gdn_head_v);
      push(adapter.tensor_name(p, layer, arch::TensorRole::GdnOut), hid, vd);
    }

    if (layer_uses_moe(p, layer)) {
      const arch::MoeDesc& m = p.moe;
      if (m.n_experts == 0 || m.intermediate == 0) {
        throw Error(Error::Code::Contract, "model: MoE layer with zero expert geometry",
                    "layer=" + std::to_string(layer));
      }
      const std::uint64_t ew = m.intermediate;
      const std::string gate_exps = adapter.tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
      push(adapter.tensor_name(p, layer, arch::TensorRole::MoeGate), m.n_experts, hid);
      push(shared_router_gate_name(adapter.tensor_name(p, layer, arch::TensorRole::MoeGate)), 1, hid);
      if (m.shared_experts > 0) {
        // 共享专家宽度 provisional 取 moe.intermediate（真实 bundle 共享与路由专家同为 512）。
        push(adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedGate), ew, hid);
        push(adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedUp), ew, hid);
        push(adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedDown), hid, ew);
      }
      push(gate_exps, static_cast<std::uint64_t>(m.n_experts) * ew, hid);
      push(moe_up_exps_name(gate_exps), static_cast<std::uint64_t>(m.n_experts) * ew, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::MoeExpDown),
           static_cast<std::uint64_t>(m.n_experts) * hid, ew);
    } else {
      const std::uint64_t w = p.mlp.intermediate;
      if (w == 0) {
        throw Error(Error::Code::Contract, "model: dense MLP layer but mlp.intermediate == 0",
                    "layer=" + std::to_string(layer));
      }
      push(adapter.tensor_name(p, layer, arch::TensorRole::MlpGate), w, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::MlpUp), w, hid);
      push(adapter.tensor_name(p, layer, arch::TensorRole::MlpDown), hid, w);
    }
  }
  return out;
}

SyntheticWeights::SyntheticWeights(std::uint64_t seed, const arch::Profile& p,
                                   const arch::ArchAdapter& adapter)
    : specs_(required_cpu_tensors(p, adapter)) {
  for (const TensorSpec& spec : specs_) {
    Matrix m;
    m.rows = spec.rows;
    m.cols = spec.cols;
    fill_synthetic_matrix(m, spec.name, seed);
    tensors_.emplace(spec.name, std::move(m));
  }
}

const Matrix* SyntheticWeights::find(std::string_view tensor_name) const {
  const auto it = tensors_.find(tensor_name);
  return it == tensors_.end() ? nullptr : &it->second;
}

arch::Profile default_synthetic_profile(arch::ModelKind kind) {
  arch::Profile p;
  p.kind = kind;
  p.gguf_architecture = "qwen4exp";
  p.model_name = kind == arch::ModelKind::Qwen4ExpMoE ? "synthetic-moe" : "synthetic-dense";
  p.n_layers = 4;
  p.hidden = 32;
  p.vocab = 64;
  p.context_train = 128;
  p.n_mtp_layers = 0;
  p.hc_count = 0;      // 合成 Profile 不带 HC，走单流残差路径；真实 bundle 的 has_hc() 为真（HC 语义见 hyper_connection.cpp）
  p.hc_lowrank = 0;

  arch::AttentionDesc& a = p.attn;
  a.n_heads = 2;
  a.n_kv_heads = 1;
  a.head_dim = 8;
  a.gdn_num_v_heads = 4;
  a.gdn_num_k_heads = 2;
  a.gdn_head_qk = 4;
  a.gdn_head_v = 4;
  a.gdn_conv_kernel = 4;
  a.qsa_index_heads = 2;
  a.qsa_index_topk = 16;
  a.qsa_index_rope_dim = 8;
  a.qsa_enabled = true;
  a.partial_rotary_dim = 4;
  a.rope_theta = 1.0e7f;

  p.mlp.intermediate = 16;
  p.mlp.activation = "silu";

  if (kind == arch::ModelKind::Qwen4ExpMoE) {
    arch::MoeDesc& m = p.moe;
    m.n_experts = 10;
    m.experts_per_token = 8;
    m.shared_experts = 1;
    m.n_group = 2;
    m.topk_group = 1;
    m.intermediate = 16;
    m.renormalize = true;
    m.first_layer = 0;
    m.score_function = "softmax";
  }

  p.ple = arch::PleDesc{};
  p.ple.enabled = false;
  p.input_norm = arch::NormDesc{"rmsnorm", 1.0e-5f};
  p.post_attn_norm = arch::NormDesc{"rmsnorm", 1.0e-5f};
  p.final_norm = arch::NormDesc{"rmsnorm", 1.0e-5f};
  p.layer_kinds = {arch::LayerKind::LinearAttn, arch::LayerKind::FullAttn,
                   arch::LayerKind::LinearAttn, arch::LayerKind::FullAttn};
  p.layer_has_ple.assign(p.n_layers, false);
  p.preferred_activation = DType::F16;
  return p;
}

}  // namespace pt10::model
