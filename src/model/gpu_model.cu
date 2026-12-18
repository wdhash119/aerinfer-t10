// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_model.cu — M2-2b GPU 全模型前向编排实现（owner: w-model）。
// 见 gpu_model.hpp 的设计说明。本文件是 .cu（GPU kernel 调用 + H2D/D2H 编排）。
//
// 正确性优先：每个 GPU kernel 都 H2D→launch→sync→D2H（与 fused 的 gemv_host 同模式），
// 不做异步流水。这是参考实现；性能调优推后走 engine-tuning-kit。

#include "gpu_model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "geom.hpp"
#include "gpu_mixers.hpp"
#include "gpu_ops.hpp"
#include "tp_forward.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"

namespace pt10::model {

namespace {

// ---------------------------------------------------------------------------
// CUDA 主机侧辅助（H2D / D2H / HC read-write 封装）
// ---------------------------------------------------------------------------

/// H2D：主机 vector 拷到 device（调用方 cudaFree）。
template <typename T>
T* dalloc_and_copy(const std::vector<T>& host) {
  T* d = nullptr;
  cuda_check(cudaMalloc(&d, host.size() * sizeof(T)), "gpu_model: cudaMalloc");
  cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
             "gpu_model: cudaMemcpy H2D");
  return d;
}

/// D2H：device 拷回主机 vector。
template <typename T>
void d2h(std::vector<T>& host, const T* dev) {
  cuda_check(cudaMemcpy(host.data(), dev, host.size() * sizeof(T), cudaMemcpyDeviceToHost),
             "gpu_model: cudaMemcpy D2H");
}

/// 主机侧 HC read 封装：H2D 输入 -> gpu_hc_read -> D2H 输出（正确性优先，每步往返）。
/// gpu_hc_read 是 device kernel，主机指针会 illegal access，故必须 H2D。
void hc_read_host(const std::vector<float>& stack, const Matrix& norm, const Matrix& up,
                  const Matrix& down, const float* inject_rows, std::uint32_t streams,
                  std::uint32_t hidden, std::uint32_t lowrank, float eps, float offset,
                  std::vector<float>& mixed, std::vector<float>* inject) {
  float* d_stack = dalloc_and_copy(stack);
  float* d_norm = dalloc_and_copy(norm.data);
  float* d_up = dalloc_and_copy(up.data);
  float* d_down = dalloc_and_copy(down.data);
  // inject_rows 是 down_inject 矩阵的后 streams 行：[streams, hc_width]，hc_width=streams*hidden。
  // GPU hc_inject_kernel 读 inject_rows[c*hc_width .. (c+1)*hc_width)，c<streams，共
  // streams*hc_width = streams*streams*hidden 个元素（不是 streams*hidden）。
  float* d_inject_rows = nullptr;
  if (inject_rows != nullptr) {
    const std::size_t n_inject = static_cast<std::size_t>(streams) * streams * hidden;
    d_inject_rows = dalloc_and_copy(std::vector<float>(inject_rows, inject_rows + n_inject));
  }
  float* d_mixed = dalloc_and_copy(std::vector<float>(hidden, 0.0f));
  float* d_inject = nullptr;
  if (inject != nullptr) {
    d_inject = dalloc_and_copy(std::vector<float>(streams * hidden, 0.0f));
  }
  kernels::gpu_hc_read(d_stack, d_norm, d_up, d_down, d_inject_rows, streams, hidden, lowrank,
                       offset, eps, d_mixed, d_inject);
  cuda_check(cudaDeviceSynchronize(), "gpu_model: hc_read sync");
  d2h(mixed, d_mixed);
  if (inject != nullptr && d_inject != nullptr) {
    inject->assign(streams * hidden, 0.0f);
    d2h(*inject, d_inject);
  }
  cudaFree(d_stack);
  cudaFree(d_norm);
  cudaFree(d_up);
  cudaFree(d_down);
  if (d_inject_rows != nullptr) cudaFree(d_inject_rows);
  cudaFree(d_mixed);
  if (d_inject != nullptr) cudaFree(d_inject);
}

/// 主机侧 HC write 封装：H2D -> gpu_hc_write -> D2H。
void hc_write_host(std::vector<float>& stack, const std::vector<float>& y,
                   const std::vector<float>& inject, std::uint32_t streams,
                   std::uint32_t hidden) {
  float* d_stack = dalloc_and_copy(stack);
  float* d_y = dalloc_and_copy(y);
  float* d_inject = dalloc_and_copy(inject);
  kernels::gpu_hc_write(d_stack, d_y, d_inject, streams, hidden);
  cuda_check(cudaDeviceSynchronize(), "gpu_model: hc_write sync");
  d2h(stack, d_stack);
  cudaFree(d_stack);
  cudaFree(d_y);
  cudaFree(d_inject);
}

/// 取权重并校验列数（缺失/列数不符抛 Contract）。GgufWeightTable 的 find 返回稳定指针，
/// 同层窗口内有效（见 real_weights.hpp 契约）。
const Matrix& need(const WeightTable& w, const std::string& name, std::uint64_t cols,
                   const char* what) {
  const Matrix* m = w.find(name);
  if (m == nullptr) throw Error(Error::Code::Contract, "gpu_model: missing weight", what);
  if (!m->valid()) throw Error(Error::Code::Contract, "gpu_model: empty/invalid tensor", what);
  if (m->cols != cols) {
    throw Error(Error::Code::Contract, "gpu_model: cols mismatch",
                std::string(what) + " cols=" + std::to_string(m->cols) +
                    " expected=" + std::to_string(cols));
  }
  return *m;
}



}  // namespace

// ---------------------------------------------------------------------------
// 几何提取
// ---------------------------------------------------------------------------

GpuModelGeom gpu_model_geom(const arch::Profile& p) {
  GpuModelGeom g;
  g.n_layers = p.n_layers;
  g.hidden = p.hidden;
  g.vocab = p.vocab;
  g.hc = p.has_hc();
  g.hc_streams = p.hc_count;
  g.hc_lowrank = p.hc_lowrank;
  g.hc_width = p.hc_count * p.hidden;
  g.eps = p.input_norm.eps > 0.0f ? p.input_norm.eps : 1.0e-6f;
  const arch::AttentionDesc& a = p.attn;
  g.n_heads = a.n_heads;
  g.n_kv_heads = a.n_kv_heads;
  g.head_dim = a.head_dim;
  g.q_dim = a.n_heads * a.head_dim;
  g.kv_dim = a.n_kv_heads * a.head_dim;
  g.rotary_dim = a.partial_rotary_dim;
  g.rope_theta = a.rope_theta;
  g.gqa_ratio = a.n_kv_heads > 0 ? a.n_heads / a.n_kv_heads : 1;
  g.indexer = a.qsa_enabled && a.qsa_index_topk > 0;
  g.idx_heads = a.qsa_index_heads;
  g.idx_dim = a.qsa_index_rope_dim;
  g.idx_compress = 4;  // Provisional::qsa_index_compress_ratio()
  g.idx_budget_blocks = g.indexer ? a.qsa_index_topk / g.idx_compress : 1;
  g.qsa_topk = a.qsa_index_topk;
  g.gdn_k_heads = a.gdn_num_k_heads;
  g.gdn_v_heads = a.gdn_num_v_heads;
  g.gdn_hd_k = a.gdn_head_qk;
  g.gdn_hd_v = a.gdn_head_v;
  g.kd = a.gdn_num_k_heads * a.gdn_head_qk;
  g.vd = a.gdn_num_v_heads * a.gdn_head_v;
  g.conv_k = a.gdn_conv_kernel;
  // conv 通道 = q/k/v 拼接：2*kd + vd（与 fused::layer_geom 一致；ssm_conv1d ne=[4,8192]）。
  g.conv_ch = 2ull * g.kd + g.vd;
  g.gdn_group = g.gdn_k_heads > 0 ? g.gdn_v_heads / g.gdn_k_heads : 1;
  g.layer_kinds = p.layer_kinds;
  g.layer_full.assign(p.n_layers, false);
  g.layer_moe.assign(p.n_layers, false);
  g.layer_has_ple = p.layer_has_ple;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    g.layer_full[l] = layer_is_full_attn(p, l);
    g.layer_moe[l] = layer_uses_moe(p, l);
  }
  return g;
}

// ---------------------------------------------------------------------------
// 状态重置
// ---------------------------------------------------------------------------

void GpuModelState::reset(std::uint32_t n_layers) {
  position = 0;
  gdn.assign(n_layers, GdnSlot{});
  full.assign(n_layers, FullSlot{});
}

// ---------------------------------------------------------------------------
// GPU 整模型前向（HC 路径）
// ---------------------------------------------------------------------------

void gpu_forward_hc(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                    const std::vector<int>& tokens, GpuModelState& st,
                    std::vector<float>* last_hidden, std::vector<float>* logits) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::uint32_t hidden = g.hidden;
  const std::uint32_t hcw = g.hc_width;

  if (!g.hc) {
    throw Error(Error::Code::Contract, "gpu_model: only HC path is wired in M2-2b");
  }
  if (tokens.empty()) return;

  // embedding：tok_emb [vocab, hidden]，取 token 行（token_embd 常驻，窗口淘汰不影响）。
  const Matrix& tok_emb = need(w, adapter->tensor_name(p, 0, arch::TensorRole::TokenEmbedding),
                               hidden, "token_embd");
  if (tok_emb.rows != g.vocab) {
    throw Error(Error::Code::Contract, "gpu_model: tok_emb rows != vocab");
  }

  // 每 token 一条 HC 残差栈（本步内跨层保留）；final_hidden 只在最后一层写。
  // 循环序 = 层在外、token 在内（prefill 等价重排）：同一层的权重窗口跨 token 复用，
  // 避免每个 token 重新 decode 整层 F32（decode 是主要开销，~3x）；每层状态（KV/GDN）
  // 仍按 token 顺序推进，逐 (layer, token) 的算子输入与串行逐 token 完全一致。
  const std::size_t ntok = tokens.size();
  std::vector<std::vector<float>> stacks(ntok, std::vector<float>(hcw, 0.0f));
  std::vector<std::vector<float>> finals(ntok, std::vector<float>(hidden, 0.0f));
  for (std::size_t t = 0; t < ntok; ++t) {
    const int token = tokens[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model: token id out of vocab");
    }
    const float* emb = tok_emb.row(static_cast<std::uint64_t>(token));
    for (std::uint32_t c = 0; c < g.hc_streams; ++c) {
      std::copy(emb, emb + hidden, stacks[t].begin() + static_cast<std::size_t>(c) * hidden);
    }
  }

  const fused::LayerGeom fg = fused::layer_geom(p);  // 每层几何相同（同 Profile）
  const std::uint32_t pos_base = st.position;
  const bool progress = std::getenv("PT10_GPU_PROGRESS") != nullptr;
  auto t_begin = std::chrono::steady_clock::now();
  std::vector<float> mixed(hidden, 0.0f);
  std::vector<float> inject;
  std::vector<float> mixer_out(hidden, 0.0f);
  std::vector<float> ffn_out(hidden, 0.0f);

  for (std::uint32_t l = 0; l < g.n_layers; ++l) {
    auto t_layer = std::chrono::steady_clock::now();
    const std::string prefix = layer_prefix_of_layer(p, *adapter, l, g.layer_full[l]);

    // 每层 HC 与 router 权重只在本层内有效（GgufWeightTable 同层窗口），按层取一次跨 token 复用。
    const Matrix& nm_a = need(w, layer_hc_name(prefix, "attn", "norm"), g.hc_width, "hc_attn_norm");
    const Matrix& up_a = need(w, layer_hc_name(prefix, "attn", "up"), g.hc_lowrank, "hc_attn_up");
    const Matrix& di_a =
        need(w, layer_hc_name(prefix, "attn", "down_inject"), g.hc_width, "hc_attn_down_inject");
    if (up_a.rows != g.hc_width) throw Error(Error::Code::Contract, "gpu_model: hc attn up rows");
    const std::uint64_t need_rows = g.hc_lowrank + g.hc_streams;
    if (di_a.rows != need_rows)
      throw Error(Error::Code::Contract, "gpu_model: hc attn down rows");
    const float* inject_rows_a =
        di_a.data.data() + static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;

    const Matrix& nm_f = need(w, layer_hc_name(prefix, "ffn", "norm"), g.hc_width, "hc_ffn_norm");
    const Matrix& up_f = need(w, layer_hc_name(prefix, "ffn", "up"), g.hc_lowrank, "hc_ffn_up");
    const Matrix& di_f =
        need(w, layer_hc_name(prefix, "ffn", "down_inject"), g.hc_width, "hc_ffn_down_inject");
    if (up_f.rows != g.hc_width) throw Error(Error::Code::Contract, "gpu_model: hc ffn up rows");
    if (di_f.rows != need_rows)
      throw Error(Error::Code::Contract, "gpu_model: hc ffn down rows");
    const float* inject_rows_f =
        di_f.data.data() + static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;

    for (std::size_t t = 0; t < ntok; ++t) {
      std::vector<float>& stack = stacks[t];

      // --- HC read (attn, 带 inject) ---
      inject.assign(g.hc_streams * hidden, 0.0f);
      hc_read_host(stack, nm_a, up_a, di_a, inject_rows_a, g.hc_streams, hidden, g.hc_lowrank,
                   g.eps, 1.0f, mixed, &inject);

      // --- mixer：GDN 或 FullAttn+QSA（fused::*_mixer）---
      if (g.layer_full[l]) {
        fused::FullState fst;
        fst.keys = st.full[l].keys;
        fst.values = st.full[l].values;
        fst.indexer_keys = st.full[l].indexer_keys;
        fused::full_attn_mixer(fg, w, p, l, mixed, fst, pos_base + static_cast<std::uint32_t>(t),
                               mixer_out);
        st.full[l].keys = std::move(fst.keys);
        st.full[l].values = std::move(fst.values);
        st.full[l].indexer_keys = std::move(fst.indexer_keys);
      } else {
        fused::GdnState gst;
        gst.conv_hist = st.gdn[l].conv_hist;
        gst.ssm = st.gdn[l].ssm;
        fused::gdn_mixer(fg, w, p, l, mixed, gst, mixer_out);
        st.gdn[l].conv_hist = std::move(gst.conv_hist);
        st.gdn[l].ssm = std::move(gst.ssm);
      }

      // --- HC write (attn) ---
      hc_write_host(stack, mixer_out, inject, g.hc_streams, hidden);

      // --- HC read (ffn, 带 inject) ---
      inject.assign(g.hc_streams * hidden, 0.0f);
      hc_read_host(stack, nm_f, up_f, di_f, inject_rows_f, g.hc_streams, hidden, g.hc_lowrank,
                   g.eps, 1.0f, mixed, &inject);

      // --- FFN：MoE（fused::moe_ffn；dense 留缺口记录）---
      if (g.layer_moe[l]) {
        fused::moe_ffn(fg, w, p, l, mixed, ffn_out);
      } else {
        throw Error(Error::Code::Contract, "gpu_model: dense FFN not wired in M2-2b",
                    "layer=" + std::to_string(l));
      }

      // --- HC write (ffn) ---
      hc_write_host(stack, ffn_out, inject, g.hc_streams, hidden);
    }

    if (progress) {
      const double lms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_layer)
                             .count();
      const double tot = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_begin)
                             .count();
      std::fprintf(stderr, "[gpu-model] layer %2u/%u %s %s %.0f ms (cum %.1f s)\n", l,
                   g.n_layers, g.layer_full[l] ? "full" : "gdn ", g.layer_moe[l] ? "moe" : "dns",
                   lms, tot / 1000.0);
      std::fflush(stderr);
    }
  }
  st.position += static_cast<std::uint32_t>(ntok);

  // --- final HC 混合（output_hc_*，无 inject）---
  // HC 路径：final_hidden 由 hc_read(output_hc_norm, output_hc_up, output_hc_down) 直接
  // 得到，就是 lm_head 的输入（与 model.cpp:810 一致），**不再过 final_norm**。
  {
    const std::string final_norm_name =
        adapter->tensor_name(p, 0, arch::TensorRole::FinalNorm);  // output_hc_norm.weight
    const std::string up_name = final_hc_name(final_norm_name, "up");
    const std::string down_name = final_hc_name(final_norm_name, "down");
    const Matrix& nm = need(w, final_norm_name, g.hc_width, "output_hc_norm");
    const Matrix& up = need(w, up_name, g.hc_lowrank, "output_hc_up");
    // output_hc_down 形状 [lowrank, hc_width]（hc_lo_kernel 每行 width=streams*hidden）。
    const Matrix& down = need(w, down_name, g.hc_width, "output_hc_down");
    if (up.rows != g.hc_width)
      throw Error(Error::Code::Contract, "gpu_model: output_hc_up rows");
    if (down.rows != g.hc_lowrank)
      throw Error(Error::Code::Contract, "gpu_model: output_hc_down rows");
    for (std::size_t t = 0; t < ntok; ++t) {
      hc_read_host(stacks[t], nm, up, down, nullptr, g.hc_streams, hidden, g.hc_lowrank, g.eps,
                   1.0f, finals[t], nullptr);
    }
  }

  const std::vector<float>& final_hidden = finals[ntok - 1];
  if (last_hidden != nullptr) *last_hidden = final_hidden;
  if (logits != nullptr) {
    // lm_head（GPU）：HC 路径 final_hidden 直接投影（不过 final_norm，见上）。
    const Matrix& lm =
        need(w, adapter->tensor_name(p, 0, arch::TensorRole::LmHead), hidden, "lm_head");
    if (lm.rows != g.vocab)
      throw Error(Error::Code::Contract, "gpu_model: lm_head rows != vocab");
    logits->assign(g.vocab, 0.0f);
    float* d_hid = dalloc_and_copy(final_hidden);
    float* d_lm = dalloc_and_copy(lm.data);
    float* d_logits = dalloc_and_copy(std::vector<float>(g.vocab, 0.0f));
    kernels::gpu_lm_head(d_hid, d_lm, g.vocab, hidden, d_logits);
    cuda_check(cudaDeviceSynchronize(), "gpu_model: lm_head sync");
    d2h(*logits, d_logits);
    cudaFree(d_hid);
    cudaFree(d_lm);
    cudaFree(d_logits);
  }
}








// ---------------------------------------------------------------------------
// M2-3 Phase B：gpu_model 的 TP 分片 + allreduce 路径（T-9）
// ---------------------------------------------------------------------------

namespace {

void tp_allreduce_host(const parallel::RankRuntime& rt, std::vector<float>& v) {
  if (v.empty()) return;
  float* d = nullptr;
  cuda_check(cudaMalloc(&d, v.size() * sizeof(float)), "tp allreduce alloc");
  cuda_check(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice),
             "tp allreduce H2D");
  parallel::tp_allreduce_sum(rt, d, v.size());
  cuda_check(cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "tp allreduce D2H");
  cudaFree(d);
}

/// y[r] = rows 区间 [rb,re) 的第 r 行 · x（行切片连续，H2D 只拷该区间）。
void gemv_rows_host(const Matrix& m, std::uint64_t rb, std::uint64_t re,
                    const std::vector<float>& x, std::vector<float>& y) {
  if (rb >= re || re > m.rows) throw Error(Error::Code::Contract, "tp gemv_rows: bad row range");
  if (x.size() != m.cols) throw Error(Error::Code::Contract, "tp gemv_rows: x width mismatch");
  const std::uint64_t rn = re - rb;
  y.assign(static_cast<std::size_t>(rn), 0.0f);
  const std::size_t nw = static_cast<std::size_t>(rn) * static_cast<std::size_t>(m.cols);
  float* dw = nullptr;
  float* dx = nullptr;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dw, nw * sizeof(float)), "tp gemv_rows alloc w");
  cuda_check(cudaMalloc(&dx, x.size() * sizeof(float)), "tp gemv_rows alloc x");
  cuda_check(cudaMalloc(&dy, y.size() * sizeof(float)), "tp gemv_rows alloc y");
  cuda_check(cudaMemcpy(dw, m.data.data() + rb * m.cols, nw * sizeof(float),
                        cudaMemcpyHostToDevice), "tp gemv_rows H2D w");
  cuda_check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice),
             "tp gemv_rows H2D x");
  kernels::gemv_f32(dw, dx, static_cast<std::int64_t>(rn), static_cast<std::int64_t>(m.cols), dy);
  cuda_check(cudaDeviceSynchronize(), "tp gemv_rows sync");
  cuda_check(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "tp gemv_rows D2H");
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(dy);
}

/// y = m[:, cb:ce] · x_local（列区在行内不连续：用零填充后的整行 gemv 取列子集，语义等价）。
void gemv_cols_host(const Matrix& m, std::uint64_t cb, std::uint64_t ce,
                    const std::vector<float>& x_local, std::vector<float>& y) {
  if (cb > ce || ce > m.cols) throw Error(Error::Code::Contract, "tp gemv_cols: bad col range");
  if (x_local.size() != ce - cb)
    throw Error(Error::Code::Contract, "tp gemv_cols: x length mismatch");
  std::vector<float> xpad(static_cast<std::size_t>(m.cols), 0.0f);
  std::copy(x_local.begin(), x_local.end(), xpad.begin() + static_cast<std::ptrdiff_t>(cb));
  fused::gemv_host(m, xpad, y);
}

/// TP FullAttn mixer（dense 路径）：本地 q head 子集 + 按 view 的 k/v + ColSplit attn_output。
void tp_full_attn_mixer(const fused::LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                        std::uint32_t layer, const std::vector<float>& xn, fused::FullState& st,
                        std::uint32_t position, const parallel::TpWeightProvider& pv,
                        const parallel::RankRuntime& rt, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const auto need_t = [&](arch::TensorRole role, const char* what) -> const Matrix& {
    const Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr)
      throw Error(Error::Code::Contract, std::string("tp_full_attn: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    return *m;
  };
  const Matrix& attn_q = need_t(arch::TensorRole::AttnQ, "attn_q.weight");
  const Matrix& attn_k = need_t(arch::TensorRole::AttnK, "attn_k.weight");
  const Matrix& attn_v = need_t(arch::TensorRole::AttnV, "attn_v.weight");
  const parallel::TpWeightView vq =
      pv.view_layer(layer, "attn_q.weight", attn_q.cols, attn_q.rows);
  const parallel::TpWeightView vk =
      pv.view_layer(layer, "attn_k.weight", attn_k.cols, attn_k.rows);
  const parallel::TpWeightView vv =
      pv.view_layer(layer, "attn_v.weight", attn_v.cols, attn_v.rows);
  if (!vq.owned || !vk.owned || !vv.owned)
    throw Error(Error::Code::Contract, "tp_full_attn: tensor not owned by this rank");

  const bool q_split = vq.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t q_rb = q_split ? vq.rows_begin : 0;
  const std::uint64_t q_re = q_split ? vq.rows_end : attn_q.rows;
  if (q_rb % (2ull * g.head_dim) != 0 || (q_re - q_rb) % (2ull * g.head_dim) != 0)
    throw Error(Error::Code::Contract, "tp_full_attn: attn_q rows not head aligned");
  const std::uint32_t heads_local = static_cast<std::uint32_t>((q_re - q_rb) / (2 * g.head_dim));
  const std::uint32_t q_head_base = static_cast<std::uint32_t>(q_rb / (2 * g.head_dim));

  const bool kv_split = vk.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t kv_rb = kv_split ? vk.rows_begin : 0;
  const std::uint64_t kv_re = kv_split ? vk.rows_end : attn_k.rows;
  if (kv_rb % g.head_dim != 0 || (kv_re - kv_rb) % g.head_dim != 0)
    throw Error(Error::Code::Contract, "tp_full_attn: attn_k rows not head aligned");
  const std::uint32_t kv_heads_local = static_cast<std::uint32_t>((kv_re - kv_rb) / g.head_dim);
  const std::uint32_t kv_head_base = static_cast<std::uint32_t>(kv_rb / g.head_dim);
  const bool v_split = vv.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t v_rb = v_split ? vv.rows_begin : 0;
  const std::uint64_t v_re = v_split ? vv.rows_end : attn_v.rows;
  if (v_re - v_rb != kv_re - kv_rb)
    throw Error(Error::Code::Contract, "tp_full_attn: attn_v row count != attn_k");
  if (heads_local == 0 || kv_heads_local == 0)
    throw Error(Error::Code::Contract, "tp_full_attn: zero local heads");

  // 1) q/k/v 投影（只算本地行区间）。
  std::vector<float> qgate_local, k_row_local, v_row_local;
  gemv_rows_host(attn_q, q_rb, q_re, xn, qgate_local);
  gemv_rows_host(attn_k, kv_rb, kv_re, xn, k_row_local);
  gemv_rows_host(attn_v, v_rb, v_re, xn, v_row_local);

  // 2) K 本地头 rmsnorm + partial RoPE。
  const Matrix& k_norm_m = need_t(arch::TensorRole::AttnKNorm, "attn_k_norm.weight");
  const std::size_t kdim_local = static_cast<std::size_t>(kv_heads_local) * g.head_dim;
  std::vector<float> k_hat(kdim_local, 0.0f);
  {
    float* dk = nullptr;
    float* dkn = nullptr;
    float* dknorm = nullptr;
    cuda_check(cudaMalloc(&dk, kdim_local * sizeof(float)), "tp alloc k_row");
    cuda_check(cudaMalloc(&dkn, kdim_local * sizeof(float)), "tp alloc k_hat");
    cuda_check(cudaMalloc(&dknorm, k_norm_m.data.size() * sizeof(float)), "tp alloc k_norm");
    cuda_check(cudaMemcpy(dk, k_row_local.data(), kdim_local * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D k_row");
    cuda_check(cudaMemcpy(dknorm, k_norm_m.data.data(), k_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D k_norm");
    kernels::gpu_rmsnorm(dk, dknorm, static_cast<std::int64_t>(kv_heads_local),
                         static_cast<std::int64_t>(g.head_dim), g.eps, dkn);
    kernels::gpu_rope_partial_neox(nullptr, dkn, 0, static_cast<std::int64_t>(kv_heads_local),
                                   static_cast<std::int64_t>(g.head_dim),
                                   static_cast<std::int64_t>(g.rotary_dim), g.rope_theta,
                                   static_cast<std::int64_t>(position), nullptr);
    cuda_check(cudaDeviceSynchronize(), "tp sync k norm/rope");
    cuda_check(cudaMemcpy(k_hat.data(), dkn, kdim_local * sizeof(float),
                          cudaMemcpyDeviceToHost), "tp D2H k_hat");
    cudaFree(dk);
    cudaFree(dkn);
    cudaFree(dknorm);
  }
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row_local.begin(), v_row_local.end());

  // 3) dense only：稀疏 QSA 需要跨 rank q 头的 indexer 选择，Phase B 不接。
  const std::uint32_t n_pos = position + 1;
  if (st.keys.size() != static_cast<std::size_t>(n_pos) * kdim_local)
    throw Error(Error::Code::Contract, "tp_full_attn: KV cache size mismatch");
  if (g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk)
    throw Error(Error::Code::Unsupported,
                "gpu_model tp: sparse QSA path not wired (dense only; n_pos > qsa_index_topk)");

  // 4) Q 本地头 rmsnorm + partial RoPE。
  const Matrix& q_norm_m = need_t(arch::TensorRole::AttnQNorm, "attn_q_norm.weight");
  std::vector<float> q_raw(static_cast<std::size_t>(heads_local) * g.head_dim);
  std::vector<float> gate_local(q_raw.size());
  for (std::uint32_t hl = 0; hl < heads_local; ++hl) {
    for (std::uint32_t d = 0; d < g.head_dim; ++d) {
      q_raw[static_cast<std::size_t>(hl) * g.head_dim + d] =
          qgate_local[(static_cast<std::size_t>(hl) * 2 * g.head_dim) + d];
      gate_local[static_cast<std::size_t>(hl) * g.head_dim + d] =
          qgate_local[(static_cast<std::size_t>(hl) * 2 * g.head_dim) + g.head_dim + d];
    }
  }
  std::vector<float> q_hat(q_raw.size(), 0.0f);
  {
    float* dqr = nullptr;
    float* dqn = nullptr;
    float* dqn_w = nullptr;
    cuda_check(cudaMalloc(&dqr, q_raw.size() * sizeof(float)), "tp alloc q_raw");
    cuda_check(cudaMalloc(&dqn, q_hat.size() * sizeof(float)), "tp alloc q_hat");
    cuda_check(cudaMalloc(&dqn_w, q_norm_m.data.size() * sizeof(float)), "tp alloc q_norm");
    cuda_check(cudaMemcpy(dqr, q_raw.data(), q_raw.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D q_raw");
    cuda_check(cudaMemcpy(dqn_w, q_norm_m.data.data(), q_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D q_norm");
    kernels::gpu_rmsnorm(dqr, dqn_w, static_cast<std::int64_t>(heads_local),
                         static_cast<std::int64_t>(g.head_dim), g.eps, dqn);
    kernels::gpu_rope_partial_neox(dqn, nullptr, static_cast<std::int64_t>(heads_local), 0,
                                   static_cast<std::int64_t>(g.head_dim),
                                   static_cast<std::int64_t>(g.rotary_dim), g.rope_theta,
                                   static_cast<std::int64_t>(position), nullptr);
    cuda_check(cudaDeviceSynchronize(), "tp sync q norm/rope");
    cuda_check(cudaMemcpy(q_hat.data(), dqn, q_hat.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "tp D2H q_hat");
    cudaFree(dqr);
    cudaFree(dqn);
    cudaFree(dqn_w);
  }

  // 5) 按本地头复制对应 KV head（gpu_full_attn 的 GQA 映射是均匀 h/(nh/nkv)，
  //    这里把每个本地头所需 kv 头展开成 [n_pos, heads_local, hd]，等价于 n_heads=n_kv_heads）。
  const std::uint32_t gqa = g.n_heads / g.n_kv_heads;
  std::vector<float> keys_rep(static_cast<std::size_t>(n_pos) * heads_local * g.head_dim);
  std::vector<float> values_rep(keys_rep.size());
  for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
    for (std::uint32_t hl = 0; hl < heads_local; ++hl) {
      const std::uint32_t h_glob = q_head_base + hl;
      const std::uint32_t kh_glob = h_glob / gqa;
      if (kh_glob < kv_head_base || kh_glob >= kv_head_base + kv_heads_local)
        throw Error(Error::Code::Contract, "tp_full_attn: kv head mapping out of local range");
      const std::uint32_t kh_loc = kh_glob - kv_head_base;
      const std::size_t src =
          static_cast<std::size_t>(pos) * kdim_local + static_cast<std::size_t>(kh_loc) * g.head_dim;
      const std::size_t dst =
          (static_cast<std::size_t>(pos) * heads_local + hl) * g.head_dim;
      std::copy(st.keys.begin() + src, st.keys.begin() + src + g.head_dim,
                keys_rep.begin() + dst);
      std::copy(st.values.begin() + src, st.values.begin() + src + g.head_dim,
                values_rep.begin() + dst);
    }
  }

  // 6) 注意力本体（本地 heads_local 个 head）。
  std::vector<float> combined_local(q_raw.size(), 0.0f);
  {
    const std::size_t nrep = keys_rep.size();
    float* dq = nullptr;
    float* dkeys = nullptr;
    float* dvals = nullptr;
    float* dgate = nullptr;
    float* dout = nullptr;
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dq, q_hat.size() * sizeof(float)), "tp alloc q");
    cuda_check(cudaMalloc(&dkeys, nrep * sizeof(float)), "tp alloc keys");
    cuda_check(cudaMalloc(&dvals, nrep * sizeof(float)), "tp alloc vals");
    cuda_check(cudaMalloc(&dgate, gate_local.size() * sizeof(float)), "tp alloc gate");
    cuda_check(cudaMalloc(&dout, combined_local.size() * sizeof(float)), "tp alloc out");
    cuda_check(cudaMalloc(&dy, combined_local.size() * sizeof(float)), "tp alloc y");
    cuda_check(cudaMemcpy(dq, q_hat.data(), q_hat.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D q");
    cuda_check(cudaMemcpy(dkeys, keys_rep.data(), nrep * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D keys");
    cuda_check(cudaMemcpy(dvals, values_rep.data(), nrep * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D vals");
    cuda_check(cudaMemcpy(dgate, gate_local.data(), gate_local.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp H2D gate");
    kernels::gpu_full_attn(dq, dkeys, dvals, static_cast<std::int64_t>(n_pos),
                           static_cast<std::int64_t>(heads_local),
                           static_cast<std::int64_t>(heads_local),
                           static_cast<std::int64_t>(g.head_dim), dout, dgate, dy, nullptr);
    cuda_check(cudaDeviceSynchronize(), "tp sync full_attn");
    cuda_check(cudaMemcpy(combined_local.data(), dy, combined_local.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "tp D2H out");
    cudaFree(dq);
    cudaFree(dkeys);
    cudaFree(dvals);
    cudaFree(dgate);
    cudaFree(dout);
    cudaFree(dy);
  }

  // 7) attn_output：ColSplit → partial hidden → allreduce。
  const Matrix& attn_o = need_t(arch::TensorRole::AttnO, "attn_output.weight");
  const parallel::TpWeightView vo =
      pv.view_layer(layer, "attn_output.weight", attn_o.cols, attn_o.rows);
  if (!vo.owned) throw Error(Error::Code::Contract, "tp_full_attn: attn_output not owned");
  if (vo.mode != parallel::TpShardMode::ColSplit && vo.mode != parallel::TpShardMode::Replicated)
    throw Error(Error::Code::Contract, "tp_full_attn: attn_output unexpected shard mode");
  const std::uint64_t cb = vo.mode == parallel::TpShardMode::ColSplit ? vo.cols_begin : 0;
  const std::uint64_t ce = vo.mode == parallel::TpShardMode::ColSplit ? vo.cols_end : attn_o.cols;
  const std::uint64_t comb_base = static_cast<std::uint64_t>(q_head_base) * g.head_dim;
  if (cb < comb_base || ce > comb_base + static_cast<std::uint64_t>(heads_local) * g.head_dim)
    throw Error(Error::Code::Contract, "tp_full_attn: attn_output cols vs local heads mismatch");
  std::vector<float> comb_slice(combined_local.begin() + static_cast<std::ptrdiff_t>(cb - comb_base),
                                combined_local.begin() + static_cast<std::ptrdiff_t>(ce - comb_base));
  gemv_cols_host(attn_o, cb, ce, comb_slice, out);
  if (vo.mode == parallel::TpShardMode::ColSplit) tp_allreduce_host(rt, out);
}

/// TP MoE FFN：router replicated + 仅本 rank 持有的专家 + shared expert 分片；
/// routed（+shared 分片）partial 合成 1 次 allreduce(hidden)。
void tp_moe_ffn(const fused::LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                std::uint32_t layer, const std::vector<float>& xn,
                const parallel::TpWeightProvider& pv, const parallel::RankRuntime& rt,
                std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const arch::MoeDesc& moe = p.moe;
  const auto need_n = [&](const std::string& name, const char* what) -> const Matrix& {
    const Matrix* m = w.find(name);
    if (m == nullptr)
      throw Error(Error::Code::Contract, std::string("tp_moe: missing weight ") + what + " (" +
                                             name + ")", "layer=" + std::to_string(layer));
    return *m;
  };
  const std::string router_name = adapter->tensor_name(p, layer, arch::TensorRole::MoeGate);
  const Matrix& router = need_n(router_name, "ffn_gate_inp");
  if (router.rows != moe.n_experts)
    throw Error(Error::Code::Contract, "tp_moe: router rows mismatch");
  std::vector<float> router_logits;
  gemv_rows_host(router, 0, router.rows, xn, router_logits);

  const std::uint32_t top_k = moe.experts_per_token;
  std::vector<std::int32_t> g_expert(top_k, -1);
  std::vector<float> g_weight(top_k, 0.0f);
  {
    float* dlogits = nullptr;
    std::int32_t* d_expert = nullptr;
    float* d_weight = nullptr;
    cuda_check(cudaMalloc(&dlogits, router_logits.size() * sizeof(float)), "tp moe alloc logits");
    cuda_check(cudaMalloc(&d_expert, (std::size_t)top_k * sizeof(std::int32_t)),
               "tp moe alloc expert");
    cuda_check(cudaMalloc(&d_weight, (std::size_t)top_k * sizeof(float)), "tp moe alloc weight");
    cuda_check(cudaMemcpy(dlogits, router_logits.data(), router_logits.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "tp moe H2D logits");
    cuda_check(cudaMemset(d_expert, 0xFF, (std::size_t)top_k * sizeof(std::int32_t)),
               "tp moe memset expert");
    kernels::gpu_moe_route(dlogits, static_cast<std::int64_t>(moe.n_experts),
                           static_cast<std::int64_t>(top_k), moe.score_function == "sigmoid",
                           static_cast<std::int64_t>(moe.n_group),
                           static_cast<std::int64_t>(moe.topk_group), moe.renormalize, d_expert,
                           d_weight);
    cuda_check(cudaDeviceSynchronize(), "tp moe sync route");
    cuda_check(cudaMemcpy(g_expert.data(), d_expert, (std::size_t)top_k * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost), "tp moe D2H expert");
    cuda_check(cudaMemcpy(g_weight.data(), d_weight, (std::size_t)top_k * sizeof(float),
                          cudaMemcpyDeviceToHost), "tp moe D2H weight");
    cudaFree(dlogits);
    cudaFree(d_expert);
    cudaFree(d_weight);
  }

  const std::string gate_exps_name =
      adapter->tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const Matrix& gate_exps = need_n(gate_exps_name, "ffn_gate_exps");
  const Matrix& up_exps = need_n(model::moe_up_exps_name(gate_exps_name), "ffn_up_exps");
  const Matrix& down_exps =
      need_n(adapter->tensor_name(p, layer, arch::TensorRole::MoeExpDown), "ffn_down_exps");
  if (gate_exps.rows != up_exps.rows || gate_exps.rows % moe.n_experts != 0)
    throw Error(Error::Code::Contract, "tp_moe: expert stack shape mismatch");
  const std::uint32_t exp_w = static_cast<std::uint32_t>(gate_exps.rows / moe.n_experts);

  out.assign(static_cast<std::size_t>(g.hidden), 0.0f);
  std::vector<float> y_e;
  for (std::size_t i = 0; i < g_expert.size(); ++i) {
    if (g_expert[i] < 0) continue;
    if (!pv.owns_expert(static_cast<std::uint32_t>(g_expert[i]))) continue;
    fused::moe_expert_ffn(gate_exps, up_exps, down_exps,
                          static_cast<std::uint64_t>(g_expert[i]), exp_w, g.hidden, xn, y_e);
    for (std::uint64_t o = 0; o < g.hidden; ++o)
      out[static_cast<std::size_t>(o)] += g_weight[i] * y_e[static_cast<std::size_t>(o)];
  }

  // shared expert：gate/up RowSplit + down ColSplit（与 provider 规则对齐）→ partial；
  // 若规则回落为 Replicated，则每 rank 拿到完整 shared 输出，在 allreduce 之后再加。
  bool has_shared = moe.shared_experts > 0;
  bool shared_split = false;
  float shared_gate = 0.0f;
  std::vector<float> sh_out;
  if (has_shared) {
    const Matrix& shared_router = need_n(model::shared_router_gate_name(router_name),
                                         "ffn_gate_inp_shexp");
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c)
      score += shared_router.at(0, c) * xn[static_cast<std::size_t>(c)];
    shared_gate = model::sigmoid_cpu(score);
    const Matrix& s_gate = need_n(adapter->tensor_name(p, layer, arch::TensorRole::MoeSharedGate),
                                  "ffn_gate_shexp");
    const Matrix& s_up = need_n(adapter->tensor_name(p, layer, arch::TensorRole::MoeSharedUp),
                                "ffn_up_shexp");
    const Matrix& s_down =
        need_n(adapter->tensor_name(p, layer, arch::TensorRole::MoeSharedDown), "ffn_down_shexp");
    const parallel::TpWeightView vg =
        pv.view_layer(layer, "ffn_gate_shexp.weight", s_gate.cols, s_gate.rows);
    const parallel::TpWeightView vu =
        pv.view_layer(layer, "ffn_up_shexp.weight", s_up.cols, s_up.rows);
    const parallel::TpWeightView vd =
        pv.view_layer(layer, "ffn_down_shexp.weight", s_down.cols, s_down.rows);
    shared_split = vg.mode == parallel::TpShardMode::RowSplit &&
                   vu.mode == parallel::TpShardMode::RowSplit &&
                   vd.mode == parallel::TpShardMode::ColSplit;
    std::vector<float> sg, su, sp;
    if (shared_split) {
      if (vg.rows_begin != vd.cols_begin || vg.rows_end != vd.cols_end ||
          vu.rows_begin != vg.rows_begin || vu.rows_end != vg.rows_end)
        throw Error(Error::Code::Contract, "tp_moe: shared expert shard ranges misaligned");
      const std::uint64_t rb = vg.rows_begin, re = vg.rows_end;
      gemv_rows_host(s_gate, rb, re, xn, sg);
      gemv_rows_host(s_up, vu.rows_begin, vu.rows_end, xn, su);
      sp.assign(sg.size(), 0.0f);
      for (std::size_t i = 0; i < sg.size(); ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
      gemv_cols_host(s_down, vd.cols_begin, vd.cols_end, sp, sh_out);
    } else {
      gemv_rows_host(s_gate, 0, s_gate.rows, xn, sg);
      gemv_rows_host(s_up, 0, s_up.rows, xn, su);
      const std::size_t sw = sg.size();
      sp.assign(sw, 0.0f);
      for (std::size_t i = 0; i < sw; ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
      gemv_rows_host(s_down, 0, s_down.rows, sp, sh_out);
    }
  }

  if (has_shared && shared_split) {
    for (std::uint64_t o = 0; o < g.hidden; ++o)
      out[static_cast<std::size_t>(o)] += shared_gate * sh_out[static_cast<std::size_t>(o)];
  }
  // routed 输出在 tp>1 时是 partial（专家按 expert_ids 分片）；与 shared 分片合并后 1 次 allreduce。
  if (pv.tp() > 1 || (has_shared && shared_split)) tp_allreduce_host(rt, out);
  if (has_shared && !shared_split) {
    for (std::uint64_t o = 0; o < g.hidden; ++o)
      out[static_cast<std::size_t>(o)] += shared_gate * sh_out[static_cast<std::size_t>(o)];
  }
}

}  // namespace

void gpu_forward_hc_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                       const std::vector<int>& tokens, GpuModelState& st,
                       std::vector<float>* last_hidden, std::vector<float>* logits,
                       const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::uint32_t hidden = g.hidden;
  const std::uint32_t hcw = g.hc_width;
  if (!g.hc) throw Error(Error::Code::Contract, "gpu_model tp: only HC path is wired");
  if (tokens.empty()) return;

  const std::string tok_emb_name = adapter->tensor_name(p, 0, arch::TensorRole::TokenEmbedding);
  const Matrix& tok_emb = need(w, tok_emb_name, hidden, "token_embd");
  if (tok_emb.rows != g.vocab) throw Error(Error::Code::Contract, "gpu_model tp: tok_emb rows");
  const parallel::TpWeightView vte = tp.view(tok_emb_name, hidden, g.vocab);
  const bool emb_split = vte.mode == parallel::TpShardMode::VocabSplit ||
                         vte.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t emb_rb = emb_split ? vte.rows_begin : 0;
  const std::uint64_t emb_re = emb_split ? vte.rows_end : g.vocab;

  const std::size_t ntok = tokens.size();
  std::vector<std::vector<float>> stacks(ntok, std::vector<float>(hcw, 0.0f));
  std::vector<std::vector<float>> finals(ntok, std::vector<float>(hidden, 0.0f));
  for (std::size_t t = 0; t < ntok; ++t) {
    const int token = tokens[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g.vocab)
      throw Error(Error::Code::InvalidArgument, "gpu_model tp: token id out of vocab");
    std::vector<float> partial(hidden, 0.0f);
    if (static_cast<std::uint64_t>(token) >= emb_rb &&
        static_cast<std::uint64_t>(token) < emb_re) {
      const float* emb = tok_emb.row(static_cast<std::uint64_t>(token));
      std::copy(emb, emb + hidden, partial.begin());
    }
    if (emb_split) tp_allreduce_host(rt, partial);
    for (std::uint32_t c = 0; c < g.hc_streams; ++c)
      std::copy(partial.begin(), partial.end(),
                stacks[t].begin() + static_cast<std::size_t>(c) * hidden);
  }

  const fused::LayerGeom fg = fused::layer_geom(p);
  const std::uint32_t pos_base = st.position;
  const bool progress = std::getenv("PT10_GPU_PROGRESS") != nullptr;
  auto t_begin = std::chrono::steady_clock::now();
  std::vector<float> mixed(hidden, 0.0f);
  std::vector<float> inject;
  std::vector<float> mixer_out(hidden, 0.0f);
  std::vector<float> ffn_out(hidden, 0.0f);

  for (std::uint32_t l = 0; l < g.n_layers; ++l) {
    auto t_layer = std::chrono::steady_clock::now();
    const std::string prefix = layer_prefix_of_layer(p, *adapter, l, g.layer_full[l]);
    const Matrix& nm_a = need(w, layer_hc_name(prefix, "attn", "norm"), g.hc_width, "hc_attn_norm");
    const Matrix& up_a = need(w, layer_hc_name(prefix, "attn", "up"), g.hc_lowrank, "hc_attn_up");
    const Matrix& di_a =
        need(w, layer_hc_name(prefix, "attn", "down_inject"), g.hc_width, "hc_attn_down_inject");
    if (up_a.rows != g.hc_width) throw Error(Error::Code::Contract, "gpu_model tp: hc attn up rows");
    const std::uint64_t need_rows = g.hc_lowrank + g.hc_streams;
    if (di_a.rows != need_rows)
      throw Error(Error::Code::Contract, "gpu_model tp: hc attn down rows");
    const float* inject_rows_a =
        di_a.data.data() + static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;
    const Matrix& nm_f = need(w, layer_hc_name(prefix, "ffn", "norm"), g.hc_width, "hc_ffn_norm");
    const Matrix& up_f = need(w, layer_hc_name(prefix, "ffn", "up"), g.hc_lowrank, "hc_ffn_up");
    const Matrix& di_f =
        need(w, layer_hc_name(prefix, "ffn", "down_inject"), g.hc_width, "hc_ffn_down_inject");
    if (up_f.rows != g.hc_width) throw Error(Error::Code::Contract, "gpu_model tp: hc ffn up rows");
    if (di_f.rows != need_rows)
      throw Error(Error::Code::Contract, "gpu_model tp: hc ffn down rows");
    const float* inject_rows_f =
        di_f.data.data() + static_cast<std::size_t>(g.hc_lowrank) * g.hc_width;

    for (std::size_t t = 0; t < ntok; ++t) {
      std::vector<float>& stack = stacks[t];
      inject.assign(g.hc_streams * hidden, 0.0f);
      hc_read_host(stack, nm_a, up_a, di_a, inject_rows_a, g.hc_streams, hidden, g.hc_lowrank,
                   g.eps, 1.0f, mixed, &inject);
      if (g.layer_full[l]) {
        fused::FullState fst;
        fst.keys = st.full[l].keys;
        fst.values = st.full[l].values;
        fst.indexer_keys = st.full[l].indexer_keys;
        tp_full_attn_mixer(fg, w, p, l, mixed, fst, pos_base + static_cast<std::uint32_t>(t), tp,
                           rt, mixer_out);
        st.full[l].keys = std::move(fst.keys);
        st.full[l].values = std::move(fst.values);
        st.full[l].indexer_keys = std::move(fst.indexer_keys);
      } else {
        // GDN：Phase A 全 Replicated，无 allreduce。
        fused::GdnState gst;
        gst.conv_hist = st.gdn[l].conv_hist;
        gst.ssm = st.gdn[l].ssm;
        fused::gdn_mixer(fg, w, p, l, mixed, gst, mixer_out);
        st.gdn[l].conv_hist = std::move(gst.conv_hist);
        st.gdn[l].ssm = std::move(gst.ssm);
      }
      hc_write_host(stack, mixer_out, inject, g.hc_streams, hidden);

      inject.assign(g.hc_streams * hidden, 0.0f);
      hc_read_host(stack, nm_f, up_f, di_f, inject_rows_f, g.hc_streams, hidden, g.hc_lowrank,
                   g.eps, 1.0f, mixed, &inject);
      if (g.layer_moe[l]) {
        tp_moe_ffn(fg, w, p, l, mixed, tp, rt, ffn_out);
      } else {
        throw Error(Error::Code::Contract, "gpu_model tp: dense FFN not wired");
      }
      hc_write_host(stack, ffn_out, inject, g.hc_streams, hidden);
    }
    if (progress) {
      const double lms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_layer).count();
      const double tot = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_begin).count();
      std::fprintf(stderr, "[gpu-model-tp] rank=%u layer %2u/%u %.0f ms (cum %.1f s)\n",
                   tp.tp_rank(), l, g.n_layers, lms, tot / 1000.0);
      std::fflush(stderr);
    }
  }
  st.position += static_cast<std::uint32_t>(ntok);

  // final HC（Replicated，无通信）。
  {
    const std::string final_norm_name =
        adapter->tensor_name(p, 0, arch::TensorRole::FinalNorm);
    const std::string up_name = final_hc_name(final_norm_name, "up");
    const std::string down_name = final_hc_name(final_norm_name, "down");
    const Matrix& nm = need(w, final_norm_name, g.hc_width, "output_hc_norm");
    const Matrix& up = need(w, up_name, g.hc_lowrank, "output_hc_up");
    const Matrix& down = need(w, down_name, g.hc_width, "output_hc_down");
    if (up.rows != g.hc_width) throw Error(Error::Code::Contract, "gpu_model tp: hc up rows");
    if (down.rows != g.hc_lowrank) throw Error(Error::Code::Contract, "gpu_model tp: hc down rows");
    for (std::size_t t = 0; t < ntok; ++t)
      hc_read_host(stacks[t], nm, up, down, nullptr, g.hc_streams, hidden, g.hc_lowrank, g.eps,
                   1.0f, finals[t], nullptr);
  }
  const std::vector<float>& final_hidden = finals[ntok - 1];
  if (last_hidden != nullptr) *last_hidden = final_hidden;
  if (logits != nullptr) {
    const std::string lm_name = adapter->tensor_name(p, 0, arch::TensorRole::LmHead);
    const Matrix& lm = need(w, lm_name, hidden, "lm_head");
    if (lm.rows != g.vocab) throw Error(Error::Code::Contract, "gpu_model tp: lm_head rows");
    const parallel::TpWeightView vlm = tp.view(lm_name, hidden, g.vocab);
    if (vlm.mode == parallel::TpShardMode::RowSplit) {
      const std::uint64_t rb = vlm.rows_begin, re = vlm.rows_end;
      const std::uint64_t nloc = re - rb;
      std::vector<float> local_logits;
      gemv_rows_host(lm, rb, re, final_hidden, local_logits);
      const int dev = rt.options().topology.device_ids.empty()
                          ? static_cast<int>(rt.rank())
                          : rt.options().topology.device_ids[rt.rank()];
      float* dl = nullptr;
      float* dw = nullptr;
      cuda_check(cudaMalloc(&dl, nloc * sizeof(float)), "tp lm_head alloc local");
      cuda_check(cudaMalloc(&dw, g.vocab * sizeof(float)), "tp lm_head alloc whole");
      cuda_check(cudaMemcpy(dl, local_logits.data(), nloc * sizeof(float),
                            cudaMemcpyHostToDevice), "tp lm_head H2D local");
      DeviceBuffer lb(dl, nloc * sizeof(float), dev);
      DeviceBuffer wb(dw, static_cast<std::size_t>(g.vocab) * sizeof(float), dev);
      parallel::tp_allgather_rows(rt, lb, wb);
      logits->assign(g.vocab, 0.0f);
      cuda_check(cudaMemcpy(logits->data(), dw, static_cast<std::size_t>(g.vocab) * sizeof(float),
                            cudaMemcpyDeviceToHost), "tp lm_head D2H whole");
      cudaFree(dl);
      cudaFree(dw);
    } else {
      fused::gemv_host(lm, final_hidden, *logits);
    }
  }
}

}  // namespace pt10::model