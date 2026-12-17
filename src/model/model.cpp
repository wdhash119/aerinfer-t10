// SPDX-License-Identifier: Apache-2.0
// CPU 参考前向：单流残差 decoder block（RMSNorm + GDN/QSA mixer + Dense-MLP/MoE FFN）。
//
// 头注：HC（hyper-connection）已纳入 v0（2026-12-17 改判）。Profile::has_hc() 为真时前向走
// 多流残差栈（hc_count * hidden）并读 hc_{attn,ffn}_* / output_hc_* 张量，符号见
// hyper_connection.cpp；HC 张量缺失时抛 Error{Contract}，**绝不静默按单流残差算**。
// has_hc() 为假（合成 Profile）才走单流残差路径。
// PLE 本轮不接入（保留 layer_has_ple，前向不做 PLE 注入；也不读 ple.table_rows/cols）。
// 前向只读 Profile 与 ArchAdapter::tensor_name；不含按模型名 / architecture 字符串的分支。
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "geom.hpp"

// GCC 14 的 -Wdangling-reference 在「返回引用的 helper 接收临时 string 参数」时误报；
// 这里返回的引用指向 WeightTable 中稳定存储的 Matrix，与临时参数无关。
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wdangling-reference"
#endif

namespace pt10::model {
namespace detail {

struct Geometry {
  std::uint32_t n_layers = 0;
  std::uint64_t hidden = 0;
  std::uint64_t vocab = 0;
  float eps = 1.0e-6f;

  std::string tok_emb_name;
  std::string final_norm_name;
  std::string lm_head_name;

  // Hyper-connection（残差流宽度 = hc_streams * hidden）
  bool hc = false;
  std::uint32_t hc_streams = 0;
  std::uint32_t hc_lowrank = 0;
  std::uint32_t hc_width = 0;
  std::string final_hc_up_name;
  std::string final_hc_down_name;

  // FullAttn（QSA）
  std::uint32_t n_heads = 0;
  std::uint32_t n_kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t q_dim = 0;       ///< n_heads * head_dim
  std::uint32_t kv_dim = 0;      ///< n_kv_heads * head_dim
  std::uint32_t rotary_dim = 0;  ///< partial_rotary_dim
  float rope_theta = 0.0f;
  std::uint32_t gqa_ratio = 1;
  bool indexer = false;
  std::uint32_t idx_heads = 0;
  std::uint32_t idx_dim = 0;  ///< = qsa_index_rope_dim（indexer 的 key_length）
  std::uint32_t idx_compress = 4;
  std::uint32_t idx_budget_blocks = 1;

  // GDN（线性注意力）
  std::uint32_t gdn_k_heads = 0;
  std::uint32_t gdn_v_heads = 0;
  std::uint32_t gdn_hd_k = 0;
  std::uint32_t gdn_hd_v = 0;
  std::uint32_t kd = 0;       ///< gdn_k_heads * gdn_hd_k
  std::uint32_t vd = 0;       ///< gdn_v_heads * gdn_hd_v
  std::uint32_t conv_ch = 0;  ///< 2*kd + vd
  std::uint32_t conv_k = 0;
  std::uint32_t gdn_group = 1;  ///< gdn_v_heads / gdn_k_heads

  // 每层
  std::vector<bool> layer_full;
  std::vector<bool> layer_moe;
  std::vector<std::string> layer_prefix;
  std::vector<std::string> attn_norm_name;
  std::vector<std::string> ffn_norm_name;
  std::vector<std::string> dt_bias_name;
};

}  // namespace detail

namespace {

using detail::Geometry;

const Matrix& need_matrix(const WeightTable& w, const std::string& name, std::uint64_t cols) {
  const Matrix* m = w.find(name);
  if (m == nullptr) {
    throw Error(Error::Code::Contract, "model: missing weight tensor", name);
  }
  if (!m->valid()) {
    throw Error(Error::Code::Contract, "model: weight tensor has empty/invalid shape", name);
  }
  if (m->cols != cols) {
    throw Error(Error::Code::Contract, "model: weight tensor cols mismatch",
                name + " cols=" + std::to_string(m->cols) + " expected=" + std::to_string(cols));
  }
  return *m;
}

const float* norm_row(const Matrix& m, const char* what) {
  if (m.rows != 1) {
    throw Error(Error::Code::Contract, "model: norm weight must have exactly one row",
                std::string(what) + " rows=" + std::to_string(m.rows));
  }
  return m.row(0);
}

bool read_vector_optional(const WeightTable& w, const std::string& name, std::uint32_t n,
                          std::vector<float>& out) {
  const Matrix* m = w.find(name);
  if (m == nullptr) return false;
  if (m->rows * m->cols != n) {
    throw Error(Error::Code::Contract, "model: optional vector tensor size mismatch",
                name + " nelement=" + std::to_string(m->rows * m->cols) +
                    " expected=" + std::to_string(n));
  }
  out.assign(m->data.begin(), m->data.end());
  return true;
}

void matvec(const Matrix& m, const float* x, float* y) {
  for (std::uint64_t r = 0; r < m.rows; ++r) {
    const float* row = m.row(r);
    float acc = 0.0f;
    for (std::uint64_t c = 0; c < m.cols; ++c) acc += row[c] * x[c];
    y[r] = acc;
  }
}

std::vector<float> matvec_vec(const Matrix& m, const float* x) {
  std::vector<float> y(static_cast<std::size_t>(m.rows));
  matvec(m, x, y.data());
  return y;
}

/// GDN 线性注意力单步（见 model.hpp 头注语义裁决）。
/// 依据 ninfer-t10 src/ops/linear_attention/gated_delta_net/recurrent.cuh:151-163：
///   alpha = exp(g); partial = S·k; delta = beta * (v - alpha * partial);
///   S = alpha * S + delta ⊗ k; out = (S · q) * scale（q/k 每头 L2 norm，scale = 1/sqrt(hd)）。
void gdn_step(const Geometry& g, const arch::Profile& p, const arch::ArchAdapter& adapter,
              const WeightTable& w, std::uint32_t layer, const std::vector<float>& xn,
              Session::GdnLayerState& st, std::vector<float>& out) {
  const std::string prefix = g.layer_prefix[layer];
  const Matrix& qkvz = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnQkv),
                                   g.hidden);
  const std::uint64_t qkvz_rows = 2ull * g.kd + 2ull * g.vd;
  if (qkvz.rows != qkvz_rows) {
    throw Error(Error::Code::Contract, "model: GDN fused qkv/gate rows mismatch",
                "layer=" + std::to_string(layer) + " rows=" + std::to_string(qkvz.rows) +
                    " expected=" + std::to_string(qkvz_rows));
  }
  const std::vector<float> qkvz_out = matvec_vec(qkvz, xn.data());

  // 因果 conv1d（对 q,k,v 拼接通道；taps 顺序：最旧 -> 最新）
  const Matrix& conv_w = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnConvW),
                                     g.conv_k);
  if (conv_w.rows != g.conv_ch) {
    throw Error(Error::Code::Contract, "model: GDN conv weight rows mismatch",
                "layer=" + std::to_string(layer) + " rows=" + std::to_string(conv_w.rows) +
                    " expected=" + std::to_string(g.conv_ch));
  }
  std::vector<float> conv_b;
  const bool has_bias = read_vector_optional(
      w, adapter.tensor_name(p, layer, arch::TensorRole::GdnConvB), g.conv_ch, conv_b);

  const std::uint32_t K = g.conv_k;
  std::vector<float> cur(g.conv_ch);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) cur[c] = qkvz_out[c];
  std::vector<float> conv_out(g.conv_ch, 0.0f);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
    const float* wr = conv_w.row(c);
    float acc = has_bias ? conv_b[c] : 0.0f;
    for (std::uint32_t j = 0; j < K; ++j) {
      const float xval = (j + 1 < K) ? st.conv_hist[j * g.conv_ch + c] : cur[c];
      acc += wr[j] * xval;
    }
    // 参考 causal_conv1d.cuh:3：conv1d 输出后接 fused SiLU（不要漏）。
    conv_out[c] = silu_cpu(acc);
  }
  if (K > 1) {
    std::move(st.conv_hist.begin() + g.conv_ch, st.conv_hist.end(), st.conv_hist.begin());
    std::copy(cur.begin(), cur.end(), st.conv_hist.end() - g.conv_ch);
  }

  // beta / alpha 投影（ssm_beta_alpha: 前 n_v 行 beta，后 n_v 行 alpha）
  const Matrix& ba = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnDown),
                                 g.hidden);
  if (ba.rows != 2ull * g.gdn_v_heads) {
    throw Error(Error::Code::Contract, "model: GDN beta/alpha rows mismatch",
                "layer=" + std::to_string(layer) + " rows=" + std::to_string(ba.rows) +
                    " expected=" + std::to_string(2 * g.gdn_v_heads));
  }
  const std::vector<float> ba_out = matvec_vec(ba, xn.data());

  const Matrix& a_matrix = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnAlog),
                                       g.gdn_v_heads);
  const float* a_log = norm_row(a_matrix, "gdn ssm_a");

  std::vector<float> dt_bias(static_cast<std::size_t>(g.gdn_v_heads), 0.0f);
  read_vector_optional(w, g.dt_bias_name[layer], g.gdn_v_heads, dt_bias);

  // ssm_a 存 log 系数（裁决 gdn a is log）：g = -exp(a_log) * softplus(alpha + dt_bias)
  std::vector<float> alpha_decay(static_cast<std::size_t>(g.gdn_v_heads), 0.0f);
  std::vector<float> beta_val(static_cast<std::size_t>(g.gdn_v_heads), 0.0f);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    beta_val[hv] = sigmoid_cpu(ba_out[hv]);
    const float alpha_logit = ba_out[g.gdn_v_heads + hv] + dt_bias[hv];
    const float log_g = -std::exp(a_log[hv]) * softplus_cpu(alpha_logit);
    alpha_decay[hv] = std::exp(log_g);
  }

  // ssm_norm 权重（gdn_head_v 维，按 value head 共享）
  const Matrix& ssm_norm_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnNorm),
                                         g.gdn_hd_v);
  const float* ssm_norm = norm_row(ssm_norm_m, "gdn ssm_norm");

  const std::uint64_t conv_base_v = 2ull * g.kd;                 // v 通道起点
  const std::uint64_t gate_base = 2ull * g.kd + g.vd;             // z(gate) 行起点
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(g.gdn_hd_k));
  const float l2_eps = 1.0e-6f;  // 参考 common.cuh:152 inverse_norm 的 +1e-6

  std::vector<float> gated(static_cast<std::size_t>(g.vd), 0.0f);
  std::vector<float> q_h(g.gdn_hd_k);
  std::vector<float> k_h(g.gdn_hd_k);
  std::vector<float> head_out(g.gdn_hd_v);
  std::vector<float> head_norm(g.gdn_hd_v);

  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    const std::uint32_t hk = hv / g.gdn_group;
    for (std::uint32_t d = 0; d < g.gdn_hd_k; ++d) {
      q_h[d] = conv_out[static_cast<std::size_t>(hk) * g.gdn_hd_k + d];
      k_h[d] = conv_out[static_cast<std::size_t>(g.kd) + static_cast<std::size_t>(hk) * g.gdn_hd_k + d];
    }
    l2norm_scaled_cpu(q_h.data(), g.gdn_hd_k, l2_eps, qk_scale);
    l2norm_scaled_cpu(k_h.data(), g.gdn_hd_k, l2_eps, 1.0f);

    const float* v_h = conv_out.data() + conv_base_v + static_cast<std::size_t>(hv) * g.gdn_hd_v;
    const float* z_h = qkvz_out.data() + gate_base + static_cast<std::size_t>(hv) * g.gdn_hd_v;
    float* S = st.ssm.data() + static_cast<std::size_t>(hv) * g.gdn_hd_v * g.gdn_hd_k;
    const float alpha = alpha_decay[hv];
    const float beta = beta_val[hv];

    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      float* row = S + static_cast<std::size_t>(dv) * g.gdn_hd_k;
      float pred = 0.0f;
      for (std::uint32_t dk = 0; dk < g.gdn_hd_k; ++dk) pred += row[dk] * k_h[dk];
      const float delta = beta * (v_h[dv] - alpha * pred);
      float o = 0.0f;
      for (std::uint32_t dk = 0; dk < g.gdn_hd_k; ++dk) {
        row[dk] = alpha * row[dk] + delta * k_h[dk];
        o += row[dk] * q_h[dk];
      }
      head_out[dv] = o;
    }

    // gated RMSNorm：先乘可学 gamma 的 RMSNorm，再乘 sigmoid(z) 输出门
    // （依据 executor.cpp:7041 gated_rmsnorm 的 GateActivation::Sigmoid；gamma 语义见 d128.cuh:36-40）。
    rmsnorm_cpu(head_out.data(), ssm_norm, g.gdn_hd_v, g.eps, head_norm.data());
    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      gated[static_cast<std::size_t>(hv) * g.gdn_hd_v + dv] =
          head_norm[dv] * sigmoid_cpu(z_h[dv]);
    }
  }

  const Matrix& out_proj = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::GdnOut),
                                       g.vd);
  if (out_proj.rows != g.hidden) {
    throw Error(Error::Code::Contract, "model: GDN out rows mismatch",
                "layer=" + std::to_string(layer) + " rows=" + std::to_string(out_proj.rows) +
                    " expected=" + std::to_string(g.hidden));
  }
  out.assign(static_cast<std::size_t>(g.hidden), 0.0f);
  matvec(out_proj, gated.data(), out.data());
}

/// QSA 全注意力单步：GQA + partial RoPE + q/k norm + sigmoid 输出门 + indexer block 选择。
void full_attn_step(const Geometry& g, const arch::Profile& p, const arch::ArchAdapter& adapter,
                    const WeightTable& w, std::uint32_t layer, const std::vector<float>& xn,
                    Session::FullAttnState& st, std::uint32_t position, std::vector<float>& out) {
  const Matrix& attn_q = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnQ),
                                     g.hidden);
  if (attn_q.rows != 2ull * g.q_dim) {
    throw Error(Error::Code::Contract, "model: attn_q rows mismatch",
                "layer=" + std::to_string(layer) + " rows=" + std::to_string(attn_q.rows) +
                    " expected=" + std::to_string(2 * g.q_dim));
  }
  const Matrix& attn_k = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnK),
                                     g.hidden);
  const Matrix& attn_v = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnV),
                                     g.hidden);
  if (attn_k.rows != g.kv_dim || attn_v.rows != g.kv_dim) {
    throw Error(Error::Code::Contract, "model: attn_k/attn_v rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const Matrix& q_norm_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnQNorm),
                                       g.head_dim);
  const Matrix& k_norm_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnKNorm),
                                       g.head_dim);
  const float* q_norm = norm_row(q_norm_m, "attn_q_norm");
  const float* k_norm = norm_row(k_norm_m, "attn_k_norm");

  const std::vector<float> qgate = matvec_vec(attn_q, xn.data());
  const std::vector<float> k_row = matvec_vec(attn_k, xn.data());
  const std::vector<float> v_row = matvec_vec(attn_v, xn.data());

  // K/V 头归一化 + partial RoPE（split-half NeoX，绝对位置）；V 不归一不旋转
  std::vector<float> k_hat(g.kv_dim);
  for (std::uint32_t kh = 0; kh < g.n_kv_heads; ++kh) {
    float* dst = k_hat.data() + static_cast<std::size_t>(kh) * g.head_dim;
    const float* src = k_row.data() + static_cast<std::size_t>(kh) * g.head_dim;
    rmsnorm_cpu(src, k_norm, g.head_dim, g.eps, dst);
    rope_partial_neox_cpu(dst, g.head_dim, g.rotary_dim, g.rope_theta, position);
  }

  // 追加到 KV 缓存
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row.begin(), v_row.end());

  // indexer K 缓存（单 KV 头）：投影 + norm + partial RoPE（旋转宽度 = qsa_index_rope_dim = idx_dim）
  std::vector<float> q_idx;
  if (g.indexer) {
    const Matrix& idx_q_m = need_matrix(w,
        adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexQ), g.hidden);
    if (idx_q_m.rows != static_cast<std::uint64_t>(g.idx_heads) * g.idx_dim) {
      throw Error(Error::Code::Contract, "model: indexer q_proj rows mismatch",
                  "layer=" + std::to_string(layer));
    }
    const Matrix& idx_k_m = need_matrix(w,
        adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexK), g.hidden);
    if (idx_k_m.rows != g.idx_dim) {
      throw Error(Error::Code::Contract, "model: indexer k_proj rows mismatch",
                  "layer=" + std::to_string(layer));
    }
    const std::string q_norm_name = adapter.tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
    const Matrix& idx_qn = need_matrix(w, q_norm_name, g.idx_dim);
    const Matrix& idx_kn = need_matrix(w, indexer_k_norm_name(q_norm_name), g.idx_dim);
    const float* idx_q_norm_w = norm_row(idx_qn, "indexer q_norm");
    const float* idx_k_norm_w = norm_row(idx_kn, "indexer k_norm");

    q_idx = matvec_vec(idx_q_m, xn.data());
    for (std::uint32_t ih = 0; ih < g.idx_heads; ++ih) {
      float* dst = q_idx.data() + static_cast<std::size_t>(ih) * g.idx_dim;
      std::vector<float> tmp(dst, dst + g.idx_dim);
      rmsnorm_cpu(tmp.data(), idx_q_norm_w, g.idx_dim, g.eps, dst);
      rope_partial_neox_cpu(dst, g.idx_dim, g.idx_dim, g.rope_theta, position);
    }
    std::vector<float> k_idx = matvec_vec(idx_k_m, xn.data());
    rmsnorm_cpu(k_idx.data(), idx_k_norm_w, g.idx_dim, g.eps, k_idx.data());
    rope_partial_neox_cpu(k_idx.data(), g.idx_dim, g.idx_dim, g.rope_theta, position);
    st.indexer_keys.insert(st.indexer_keys.end(), k_idx.begin(), k_idx.end());
  }

  const std::uint32_t n_pos = position + 1;
  // 稀疏选择条件：启用 indexer 且当前位置超过 budget（裁决：位置数 <= qsa_index_topk 走稠密 fallback）
  const bool sparse = g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk;
  std::vector<std::uint32_t> selected_blocks;
  if (sparse) {
    selected_blocks = select_indexer_blocks(q_idx, st.indexer_keys.data(), n_pos, position,
                                            g.idx_heads, g.idx_dim, g.idx_compress,
                                            g.idx_budget_blocks);
  }
  auto token_allowed = [&](std::uint32_t pos) {
    if (!sparse) return true;
    const std::uint32_t blk = pos / g.idx_compress;
    return std::find(selected_blocks.begin(), selected_blocks.end(), blk) !=
           selected_blocks.end();
  };

  const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(g.head_dim));
  std::vector<float> combined(static_cast<std::size_t>(g.q_dim), 0.0f);
  std::vector<float> q_head(g.head_dim);
  std::vector<float> scores(n_pos);

  for (std::uint32_t h = 0; h < g.n_heads; ++h) {
    const float* gate = qgate.data() + static_cast<std::size_t>(h) * 2 * g.head_dim + g.head_dim;
    const float* q_raw = qgate.data() + static_cast<std::size_t>(h) * 2 * g.head_dim;
    rmsnorm_cpu(q_raw, q_norm, g.head_dim, g.eps, q_head.data());
    rope_partial_neox_cpu(q_head.data(), g.head_dim, g.rotary_dim, g.rope_theta, position);

    const std::uint32_t kh = h / g.gqa_ratio;
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!token_allowed(pos)) {
        scores[pos] = -std::numeric_limits<float>::infinity();
        continue;
      }
      const float* kk = st.keys.data() + static_cast<std::size_t>(pos) * g.kv_dim +
                        static_cast<std::size_t>(kh) * g.head_dim;
      float s = 0.0f;
      for (std::uint32_t d = 0; d < g.head_dim; ++d) s += q_head[d] * kk[d];
      s *= inv_sqrt_hd;
      scores[pos] = s;
      max_score = std::max(max_score, s);
    }
    float denom = 0.0f;
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (scores[pos] == -std::numeric_limits<float>::infinity()) continue;
      scores[pos] = std::exp(scores[pos] - max_score);
      denom += scores[pos];
    }
    float* dst = combined.data() + static_cast<std::size_t>(h) * g.head_dim;
    if (denom > 0.0f) {
      for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
        const float prob = scores[pos] / denom;
        // 被稀疏遮掉的 pos 在 scores 里保留 -inf；不能只判 ==0（-inf/denom = -inf）。
        if (!(prob > 0.0f)) continue;
        const float* vv = st.values.data() + static_cast<std::size_t>(pos) * g.kv_dim +
                          static_cast<std::size_t>(kh) * g.head_dim;
        for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] += prob * vv[d];
      }
    }
    // 输出门：attn_q 的 gate 半区按 head 交错存储（gguf_plan.cpp plan_attention），sigmoid 门控。
    for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] *= sigmoid_cpu(gate[d]);
  }

  const Matrix& attn_o = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::AttnO),
                                     g.q_dim);
  if (attn_o.rows != g.hidden) {
    throw Error(Error::Code::Contract, "model: attn_output rows mismatch",
                "layer=" + std::to_string(layer));
  }
  out.assign(static_cast<std::size_t>(g.hidden), 0.0f);
  matvec(attn_o, combined.data(), out.data());
}

void dense_mlp_step(const Geometry& g, const arch::Profile& p, const arch::ArchAdapter& adapter,
                    const WeightTable& w, std::uint32_t layer, const std::vector<float>& xn,
                    std::vector<float>& out) {
  const Matrix& gate_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MlpGate),
                                     g.hidden);
  const Matrix& up_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MlpUp),
                                   g.hidden);
  if (gate_m.rows == 0 || up_m.rows != gate_m.rows) {
    throw Error(Error::Code::Contract, "model: dense MLP rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::uint32_t width = static_cast<std::uint32_t>(gate_m.rows);
  const Matrix& down_m = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MlpDown),
                                     width);
  if (down_m.rows != g.hidden) {
    throw Error(Error::Code::Contract, "model: dense MLP down rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::vector<float> gate = matvec_vec(gate_m, xn.data());
  const std::vector<float> up = matvec_vec(up_m, xn.data());
  std::vector<float> prod(width);
  for (std::uint32_t i = 0; i < width; ++i) prod[i] = silu_cpu(gate[i]) * up[i];
  out.assign(static_cast<std::size_t>(g.hidden), 0.0f);
  matvec(down_m, prod.data(), out.data());
}

/// MoE：router(softmax) + group-limited top-k + renormalize + 路由专家聚合 + shared expert（sigmoid 门）。
/// 形状依据 ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp::plan_moe（gate_exps/up_exps 按 expert 堆叠）。
void moe_step(const Geometry& g, const arch::Profile& p, const arch::ArchAdapter& adapter,
              const WeightTable& w, std::uint32_t layer, const std::vector<float>& xn,
              std::vector<float>& out) {
  const arch::MoeDesc& moe = p.moe;
  const std::string router_name = adapter.tensor_name(p, layer, arch::TensorRole::MoeGate);
  const Matrix& router = need_matrix(w, router_name, g.hidden);
  if (router.rows != moe.n_experts) {
    throw Error(Error::Code::Contract, "model: MoE router rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::vector<float> router_logits = matvec_vec(router, xn.data());
  const std::vector<MoeRouteEntry> route = compute_moe_route(moe, router_logits);

  const std::string gate_exps_name = adapter.tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const Matrix& gate_exps = need_matrix(w, gate_exps_name, g.hidden);
  const Matrix& up_exps = need_matrix(w, moe_up_exps_name(gate_exps_name), g.hidden);
  if (gate_exps.rows != up_exps.rows || gate_exps.rows % moe.n_experts != 0) {
    throw Error(Error::Code::Contract, "model: MoE gate/up expert stack shape mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::uint32_t exp_w = static_cast<std::uint32_t>(gate_exps.rows / moe.n_experts);
  const Matrix& down_exps = need_matrix(w,
      adapter.tensor_name(p, layer, arch::TensorRole::MoeExpDown), exp_w);
  if (down_exps.rows != static_cast<std::uint64_t>(moe.n_experts) * g.hidden) {
    throw Error(Error::Code::Contract, "model: MoE down_exps rows mismatch",
                "layer=" + std::to_string(layer));
  }

  out.assign(static_cast<std::size_t>(g.hidden), 0.0f);
  std::vector<float> prod(exp_w);
  std::vector<float> y_e(static_cast<std::size_t>(g.hidden));

  for (const MoeRouteEntry& entry : route) {
    const std::uint64_t e = entry.expert;
    const float* g_row_base = gate_exps.row(e * exp_w);
    const float* u_row_base = up_exps.row(e * exp_w);
    for (std::uint32_t i = 0; i < exp_w; ++i) {
      const float* gr = g_row_base + static_cast<std::size_t>(i) * g.hidden;
      const float* ur = u_row_base + static_cast<std::size_t>(i) * g.hidden;
      float ga = 0.0f, ua = 0.0f;
      for (std::uint64_t c = 0; c < g.hidden; ++c) {
        ga += gr[c] * xn[c];
        ua += ur[c] * xn[c];
      }
      prod[i] = silu_cpu(ga) * ua;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      const float* dr = down_exps.row(e * g.hidden + o);
      float acc = 0.0f;
      for (std::uint32_t i = 0; i < exp_w; ++i) acc += dr[i] * prod[i];
      y_e[o] = acc;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) out[o] += entry.weight * y_e[o];
  }

  if (moe.shared_experts > 0) {
    const Matrix& shared_router = need_matrix(w, shared_router_gate_name(router_name), g.hidden);
    const float* score_row = norm_row(shared_router, "MoE shared router gate");
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c) score += score_row[c] * xn[c];
    const float shared_gate = sigmoid_cpu(score);

    const Matrix& s_gate = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedGate), g.hidden);
    const Matrix& s_up = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedUp), g.hidden);
    if (s_gate.rows == 0 || s_up.rows != s_gate.rows) {
      throw Error(Error::Code::Contract, "model: MoE shared expert shape mismatch",
                  "layer=" + std::to_string(layer));
    }
    const std::uint32_t sw = static_cast<std::uint32_t>(s_gate.rows);
    const Matrix& s_down = need_matrix(w, adapter.tensor_name(p, layer, arch::TensorRole::MoeSharedDown), sw);
    if (s_down.rows != g.hidden) {
      throw Error(Error::Code::Contract, "model: MoE shared down rows mismatch",
                  "layer=" + std::to_string(layer));
    }
    const std::vector<float> sg = matvec_vec(s_gate, xn.data());
    const std::vector<float> su = matvec_vec(s_up, xn.data());
    std::vector<float> sp(sw);
    for (std::uint32_t i = 0; i < sw; ++i) sp[i] = silu_cpu(sg[i]) * su[i];
    std::vector<float> sh_out(static_cast<std::size_t>(g.hidden), 0.0f);
    matvec(s_down, sp.data(), sh_out.data());
    for (std::uint64_t o = 0; o < g.hidden; ++o) out[o] += shared_gate * sh_out[o];
  }
}

}  // namespace

CpuReferenceModel::CpuReferenceModel(const arch::Profile& profile, const arch::ArchAdapter& adapter,
                                     const WeightTable& weights)
    : profile_(profile), adapter_(adapter), weights_(weights), geom_(std::make_shared<detail::Geometry>()) {
  if (profile.n_layers == 0 || profile.hidden == 0 || profile.vocab == 0) {
    throw Error(Error::Code::Contract, "model: profile has zero n_layers/hidden/vocab");
  }
  if (profile.layer_kinds.size() != profile.n_layers) {
    throw Error(Error::Code::Contract, "model: layer_kinds size != n_layers",
                std::to_string(profile.layer_kinds.size()) + " vs " +
                    std::to_string(profile.n_layers));
  }

  Geometry& g = *geom_;
  g.n_layers = profile.n_layers;
  g.hidden = profile.hidden;
  g.vocab = profile.vocab;
  g.eps = profile.input_norm.eps > 0.0f ? profile.input_norm.eps : 1.0e-6f;

  g.tok_emb_name = adapter.tensor_name(profile, 0, arch::TensorRole::TokenEmbedding);
  g.final_norm_name = adapter.tensor_name(profile, 0, arch::TensorRole::FinalNorm);
  g.lm_head_name = adapter.tensor_name(profile, 0, arch::TensorRole::LmHead);

  // HC（hyper-connection）：has_hc() 为真时前向走多流残差栈（宽度 hc_count * hidden），
  // 绝不静默回落单流；HC 张量缺失会在前向里抛 Error{Contract}。语义见 hyper_connection.cpp。
  if (profile.has_hc()) {
    if (profile.hc_lowrank == 0) {
      throw Error(Error::Code::Contract, "model: profile has_hc() but hc_lowrank == 0");
    }
    g.hc = true;
    g.hc_streams = profile.hc_count;
    g.hc_lowrank = profile.hc_lowrank;
    g.hc_width = g.hc_streams * static_cast<std::uint32_t>(g.hidden);
    g.final_hc_up_name = final_hc_name(g.final_norm_name, "up");
    g.final_hc_down_name = final_hc_name(g.final_norm_name, "down");
  }

  const arch::AttentionDesc& a = profile.attn;
  g.rope_theta = a.rope_theta;
  g.rotary_dim = a.partial_rotary_dim;

  bool any_full = false, any_linear = false;
  for (std::uint32_t l = 0; l < g.n_layers; ++l) {
    const bool full = layer_is_full_attn(profile, l);
    any_full = any_full || full;
    any_linear = any_linear || !full;
  }
  if (any_full) {
    if (a.n_heads == 0 || a.n_kv_heads == 0 || a.head_dim == 0 || a.n_heads % a.n_kv_heads != 0) {
      throw Error(Error::Code::Contract, "model: invalid full-attention geometry");
    }
    g.n_heads = a.n_heads;
    g.n_kv_heads = a.n_kv_heads;
    g.head_dim = a.head_dim;
    g.q_dim = a.n_heads * a.head_dim;
    g.kv_dim = a.n_kv_heads * a.head_dim;
    g.gqa_ratio = a.n_heads / a.n_kv_heads;
    if (g.rotary_dim > a.head_dim) {
      throw Error(Error::Code::Contract, "model: partial_rotary_dim > head_dim");
    }
    if (a.qsa_enabled) {
      if (a.qsa_index_heads == 0 || a.qsa_index_rope_dim == 0) {
        throw Error(Error::Code::Contract, "model: qsa_enabled but indexer geometry zero");
      }
      g.indexer = true;
      g.idx_heads = a.qsa_index_heads;
      g.idx_dim = a.qsa_index_rope_dim;
      g.idx_compress = Provisional::qsa_index_compress_ratio(a);
      const std::uint32_t budget = a.qsa_index_topk == 0 ? 1u : a.qsa_index_topk;
      g.idx_budget_blocks = std::max<std::uint32_t>(1u, budget / g.idx_compress);
    }
  }
  if (any_linear) {
    if (a.gdn_num_k_heads == 0 || a.gdn_num_v_heads == 0 || a.gdn_head_qk == 0 ||
        a.gdn_head_v == 0 || a.gdn_conv_kernel == 0) {
      throw Error(Error::Code::Contract, "model: invalid GDN geometry");
    }
    if (a.gdn_num_v_heads % a.gdn_num_k_heads != 0) {
      throw Error(Error::Code::Contract, "model: gdn value heads not a multiple of key heads");
    }
    g.gdn_k_heads = a.gdn_num_k_heads;
    g.gdn_v_heads = a.gdn_num_v_heads;
    g.gdn_hd_k = a.gdn_head_qk;
    g.gdn_hd_v = a.gdn_head_v;
    g.kd = g.gdn_k_heads * g.gdn_hd_k;
    g.vd = g.gdn_v_heads * g.gdn_hd_v;
    g.conv_ch = 2 * g.kd + g.vd;
    g.conv_k = a.gdn_conv_kernel;
    g.gdn_group = g.gdn_v_heads / g.gdn_k_heads;
  }

  g.layer_full.resize(g.n_layers);
  g.layer_moe.resize(g.n_layers);
  g.layer_prefix.resize(g.n_layers);
  g.attn_norm_name.resize(g.n_layers);
  g.ffn_norm_name.resize(g.n_layers);
  g.dt_bias_name.resize(g.n_layers);
  for (std::uint32_t l = 0; l < g.n_layers; ++l) {
    g.layer_full[l] = layer_is_full_attn(profile, l);
    g.layer_moe[l] = layer_uses_moe(profile, l);
    g.layer_prefix[l] = layer_prefix_of_layer(profile, adapter, l, g.layer_full[l]);
    g.attn_norm_name[l] = layer_attn_norm_name(g.layer_prefix[l]);
    g.ffn_norm_name[l] = layer_ffn_norm_name(g.layer_prefix[l]);
    g.dt_bias_name[l] = layer_dt_bias_name(g.layer_prefix[l]);
    if (!g.layer_full[l] && !g.layer_moe[l] && profile.mlp.intermediate == 0) {
      throw Error(Error::Code::Contract, "model: dense MLP layer with mlp.intermediate == 0",
                  "layer=" + std::to_string(l));
    }
  }
}

CpuReferenceModel::~CpuReferenceModel() = default;

const arch::Profile& CpuReferenceModel::profile() const noexcept { return profile_; }
std::uint32_t CpuReferenceModel::hidden_size() const noexcept {
  return static_cast<std::uint32_t>(geom_->hidden);
}
std::uint32_t CpuReferenceModel::vocab_size() const noexcept {
  return static_cast<std::uint32_t>(geom_->vocab);
}

void CpuReferenceModel::reset(Session& session) const {
  const Geometry& g = *geom_;
  session.position = 0;
  session.gdn.assign(g.n_layers, Session::GdnLayerState{});
  session.full.assign(g.n_layers, Session::FullAttnState{});
  for (std::uint32_t l = 0; l < g.n_layers; ++l) {
    if (g.layer_full[l]) {
      session.full[l].keys.clear();
      session.full[l].values.clear();
      session.full[l].indexer_keys.clear();
    } else {
      session.gdn[l].conv_hist.assign(
          static_cast<std::size_t>(g.conv_k > 1 ? g.conv_k - 1 : 0) * g.conv_ch, 0.0f);
      session.gdn[l].ssm.assign(
          static_cast<std::size_t>(g.gdn_v_heads) * g.gdn_hd_v * g.gdn_hd_k, 0.0f);
    }
  }
}

void CpuReferenceModel::project_lm_head(const float* hidden, std::vector<float>& logits) const {
  const Geometry& g = *geom_;
  const Matrix& lm = need_matrix(weights_, g.lm_head_name, g.hidden);
  if (lm.rows != g.vocab) {
    throw Error(Error::Code::Contract, "model: lm_head rows != vocab",
                "rows=" + std::to_string(lm.rows) + " vocab=" + std::to_string(g.vocab));
  }
  logits.assign(static_cast<std::size_t>(g.vocab), 0.0f);
  // 按行分块（kLmHeadChunkRows）遍历，便于后续接 GPU 的 lm_head 候选裁剪（lmhead_prune）。
  for (std::uint64_t r0 = 0; r0 < lm.rows; r0 += kLmHeadChunkRows) {
    const std::uint64_t r1 = std::min<std::uint64_t>(lm.rows, r0 + kLmHeadChunkRows);
    for (std::uint64_t r = r0; r < r1; ++r) {
      const float* row = lm.row(r);
      float acc = 0.0f;
      for (std::uint64_t c = 0; c < g.hidden; ++c) acc += row[c] * hidden[c];
      logits[static_cast<std::size_t>(r)] = acc;
    }
  }
}

void CpuReferenceModel::forward(const std::vector<int>& tokens, std::uint32_t start_pos,
                                Session& session, std::vector<float>* last_hidden,
                                std::vector<float>* logits) const {
  const Geometry& g = *geom_;
  if (tokens.empty()) {
    throw Error(Error::Code::InvalidArgument, "model: forward called with empty token list");
  }
  if (session.gdn.size() != g.n_layers || session.full.size() != g.n_layers) {
    reset(session);
  }
  if (start_pos != session.position) {
    throw Error(Error::Code::Contract, "model: forward start_pos != session.position",
                std::to_string(start_pos) + " vs " + std::to_string(session.position));
  }

  const Matrix& tok_emb = need_matrix(weights_, g.tok_emb_name, g.hidden);
  if (tok_emb.rows != g.vocab) {
    throw Error(Error::Code::Contract, "model: token embedding rows != vocab");
  }

  // HC 读：down_inject 前 lowrank 行是 down、后 streams 行是 inject（ninfer-t10
  // src/models/qwen4_exp/load/gguf_plan.cpp:378-381）；
  // final mixer 无 inject（单独 output_hc_down 张量）。
  auto hc_read = [&](const std::string& norm_name, const std::string& up_name,
                     const std::string& down_name, const std::string& inject_name,
                     const std::vector<float>& stack, std::vector<float>& mixed,
                     std::vector<float>* inject) {
    const Matrix& nm = need_matrix(weights_, norm_name, g.hc_width);
    const float* norm_row_ptr = norm_row(nm, "hc norm");
    const Matrix& upm = need_matrix(weights_, up_name, g.hc_lowrank);
    if (upm.rows != g.hc_width) {
      throw Error(Error::Code::Contract, "model: hc up rows mismatch",
                  up_name + " rows=" + std::to_string(upm.rows) +
                      " expected=" + std::to_string(g.hc_width));
    }
    const float* down_ptr = nullptr;
    const float* inject_rows = nullptr;
    if (!inject_name.empty()) {
      const Matrix& di = need_matrix(weights_, inject_name, g.hc_width);
      const std::uint64_t need_rows = static_cast<std::uint64_t>(g.hc_lowrank) + g.hc_streams;
      if (di.rows != need_rows) {
        throw Error(Error::Code::Contract, "model: hc down_inject rows mismatch",
                    inject_name + " rows=" + std::to_string(di.rows) +
                        " expected=" + std::to_string(need_rows));
      }
      down_ptr = di.data.data();
      inject_rows = di.data.data() +
                    static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;
    } else {
      const Matrix& dm = need_matrix(weights_, down_name, g.hc_width);
      if (dm.rows != g.hc_lowrank) {
        throw Error(Error::Code::Contract, "model: hc down rows mismatch",
                    down_name + " rows=" + std::to_string(dm.rows) +
                        " expected=" + std::to_string(g.hc_lowrank));
      }
      down_ptr = dm.data.data();
    }
    hyper_connection_read_cpu(g.hc_streams, static_cast<std::uint32_t>(g.hidden), g.hc_lowrank,
                              stack.data(), norm_row_ptr, down_ptr, upm.data.data(), inject_rows,
                              g.eps, mixed, inject);
  };

  std::vector<float> h(static_cast<std::size_t>(g.hidden), 0.0f);
  std::vector<float> xn(static_cast<std::size_t>(g.hidden), 0.0f);
  std::vector<float> mixer_out;
  std::vector<float> ffn_out;
  std::vector<float> final_hidden(static_cast<std::size_t>(g.hidden), 0.0f);

  for (int token : tokens) {
    if (token < 0 || static_cast<std::uint64_t>(token) >= g.vocab) {
      throw Error(Error::Code::InvalidArgument, "model: token id out of vocab",
                  std::to_string(token) + " (vocab=" + std::to_string(g.vocab) + ")");
    }
    const float* emb = tok_emb.row(static_cast<std::uint64_t>(token));

    if (g.hc) {
      // 多流残差栈：每 token 把 embedding 展开到每个 stream（hyper_connection_expand 语义）。
      std::vector<float> stack(static_cast<std::size_t>(g.hc_width));
      for (std::uint32_t c = 0; c < g.hc_streams; ++c) {
        std::copy(emb, emb + g.hidden, stack.begin() + static_cast<std::size_t>(c) * g.hidden);
      }
      std::vector<float> mixed;
      std::vector<float> inject;
      for (std::uint32_t l = 0; l < g.n_layers; ++l) {
        const std::string prefix = g.layer_prefix[l];
        hc_read(layer_hc_name(prefix, "attn", "norm"), layer_hc_name(prefix, "attn", "up"),
                "", layer_hc_name(prefix, "attn", "down_inject"), stack, mixed, &inject);
        if (g.layer_full[l]) {
          full_attn_step(g, profile_, adapter_, weights_, l, mixed, session.full[l],
                         session.position, mixer_out);
        } else {
          gdn_step(g, profile_, adapter_, weights_, l, mixed, session.gdn[l], mixer_out);
        }
        hyper_connection_write_cpu(g.hc_streams, static_cast<std::uint32_t>(g.hidden), stack,
                                   mixer_out.data(), inject.data());

        hc_read(layer_hc_name(prefix, "ffn", "norm"), layer_hc_name(prefix, "ffn", "up"), "",
                layer_hc_name(prefix, "ffn", "down_inject"), stack, mixed, &inject);
        if (g.layer_moe[l]) {
          moe_step(g, profile_, adapter_, weights_, l, mixed, ffn_out);
        } else {
          dense_mlp_step(g, profile_, adapter_, weights_, l, mixed, ffn_out);
        }
        hyper_connection_write_cpu(g.hc_streams, static_cast<std::uint32_t>(g.hidden), stack,
                                   ffn_out.data(), inject.data());
      }
      // final mixer（output_hc_*，无 inject）：读已完成的残差栈得到最终 hidden
      hc_read(g.final_norm_name, g.final_hc_up_name, g.final_hc_down_name, "", stack,
              final_hidden, nullptr);
    } else {
      std::copy(emb, emb + g.hidden, h.begin());
      for (std::uint32_t l = 0; l < g.n_layers; ++l) {
        // 单流残差路径（仅 has_hc()==false 的合成 Profile）：前置 RMSNorm 的权重名 provisional。
        const Matrix& an = need_matrix(weights_, g.attn_norm_name[l], g.hidden);
        rmsnorm_cpu(h.data(), norm_row(an, "attn_norm"), static_cast<std::uint32_t>(g.hidden),
                    g.eps, xn.data());
        if (g.layer_full[l]) {
          full_attn_step(g, profile_, adapter_, weights_, l, xn, session.full[l],
                         session.position, mixer_out);
        } else {
          gdn_step(g, profile_, adapter_, weights_, l, xn, session.gdn[l], mixer_out);
        }
        for (std::uint64_t i = 0; i < g.hidden; ++i) h[i] += mixer_out[i];

        const Matrix& fn = need_matrix(weights_, g.ffn_norm_name[l], g.hidden);
        rmsnorm_cpu(h.data(), norm_row(fn, "ffn_norm"), static_cast<std::uint32_t>(g.hidden),
                    g.eps, xn.data());
        if (g.layer_moe[l]) {
          moe_step(g, profile_, adapter_, weights_, l, xn, ffn_out);
        } else {
          dense_mlp_step(g, profile_, adapter_, weights_, l, xn, ffn_out);
        }
        for (std::uint64_t i = 0; i < g.hidden; ++i) h[i] += ffn_out[i];
      }
      const Matrix& final_norm_m = need_matrix(weights_, g.final_norm_name, g.hidden);
      rmsnorm_cpu(h.data(), norm_row(final_norm_m, "final norm"),
                  static_cast<std::uint32_t>(g.hidden), g.eps, final_hidden.data());
    }
    ++session.position;
  }

  if (last_hidden != nullptr) *last_hidden = final_hidden;
  if (logits != nullptr) project_lm_head(final_hidden.data(), *logits);
}

}  // namespace pt10::model
