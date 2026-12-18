// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_mixers.hpp — M2-2b GPU 单层 mixer 编排（从 tests/kernels/test_gpu_ops.cu
// 的 fused 命名空间复制，owner: w-model）。本头是 gpu_model.cu 的内部实现细节，
// 不对外暴露（不被 gpu_model.hpp 引用）。
//
// 来源与正确性：fused::{gdn_mixer, full_attn_mixer, moe_ffn} 已由 T-2（w-kernel2）对拍验证
// （真实 bundle layer0 GDN / layer3 FullAttn+QSA 实测 rel mean ~2e-5，见 test_gpu_ops.cu 的
// real-gate 注释）。本头文件是它们的复制，供 gpu_model.cu 的整模型编排复用；
// 不改 tests/kernels/**（不在 w-model ownedScope）。语义若需调整，应回到 T-2 的 fused 源头。
//
// 与 test_gpu_ops.cu 的差异：仅把 cuda_check 宏内联到本头文件（test_gpu_ops.cu 的宏在匿名
// namespace 不可跨文件复用）。
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "geom.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"

#ifndef PT10_GPU_MIXERS_CUDA_CHECK
#define cuda_check(call, what)                                                         \
  do {                                                                                 \
    cudaError_t e__ = (call);                                                          \
    if (e__ != cudaSuccess) {                                                          \
      std::printf("CUDA ERROR %s: %s\n", (what), cudaGetErrorString(e__));             \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)
#endif

namespace fused {

using namespace pt10;
using namespace pt10::model;
using namespace pt10::kernels;

// 单层前向的几何（从 Profile 提取，与 model.cpp 的 Geometry 同构的子集）。
struct LayerGeom {
  std::uint32_t hidden = 0;
  std::uint32_t hc_streams = 0;  // 0 = 单流残差（合成 Profile）
  std::uint32_t hc_lowrank = 0;
  std::uint32_t hc_width = 0;
  // FullAttn
  std::uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0;
  std::uint32_t q_dim = 0, kv_dim = 0;
  std::uint32_t rotary_dim = 0;
  float rope_theta = 0.0f;
  std::uint32_t gqa_ratio = 1;
  bool indexer = false;
  std::uint32_t idx_heads = 0, idx_dim = 0, idx_compress = 4, idx_budget_blocks = 1;
  // GDN
  std::uint32_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_hd_k = 0, gdn_hd_v = 0;
  std::uint32_t kd = 0, vd = 0, conv_ch = 0, conv_k = 4, gdn_group = 1;
  float eps = 1.0e-6f;
};

LayerGeom layer_geom(const arch::Profile& p) {
  LayerGeom g;
  g.hidden = p.hidden;
  g.eps = p.input_norm.eps > 0.0f ? p.input_norm.eps : 1.0e-6f;
  g.hc_streams = p.hc_count;
  g.hc_lowrank = p.hc_lowrank;
  g.hc_width = p.hc_count * p.hidden;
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
  g.idx_budget_blocks = a.qsa_index_topk / g.idx_compress;
  g.gdn_k_heads = a.gdn_num_k_heads;
  g.gdn_v_heads = a.gdn_num_v_heads;
  g.gdn_hd_k = a.gdn_head_qk;
  g.gdn_hd_v = a.gdn_head_v;
  g.kd = g.gdn_k_heads * g.gdn_hd_k;
  g.vd = g.gdn_v_heads * g.gdn_hd_v;
  g.conv_ch = 2 * g.kd + g.vd;
  g.conv_k = a.gdn_conv_kernel;
  g.gdn_group = g.gdn_k_heads > 0 ? g.gdn_v_heads / g.gdn_k_heads : 1;
  return g;
}

// 单层 GPU 前向：xn（已 norm 的输入）-> mixer_out。只覆盖本任务需要的层类型：
// GDN（conv1d+gate+state+gated norm+out proj）与 FullAttn（q/k norm+rope+KV 追加+注意力+gate）。
// HC 读/写由调用方直接调 gpu_hc_read / gpu_hc_write（含 inject 路径）完成，
// 这里只算 mixer 本体。
struct GdnState {
  std::vector<float> conv_hist;  // [(conv_k-1)*conv_ch]，最旧在前（与 CPU Session 同构）
  std::vector<float> ssm;        // [v_heads, hd_v, hd_k]
};
struct FullState {
  std::vector<float> keys;          // [seq, kv_dim]
  std::vector<float> values;        // [seq, kv_dim]
  std::vector<float> indexer_keys;  // [seq, idx_dim]
};

// GDN mixer：xn -> out（hidden）。权重布局与 model.cpp gdn_step 一致。
// gemv_f32 的 host 封装：H2D 权重与输入 -> gemv -> D2H 输出（正确性优先，每步往返）。
// gemv_f32 期望 device 指针，直接传 host 指针会 illegal memory access。
void gemv_host(const model::Matrix& m, const std::vector<float>& x, std::vector<float>& y) {
  y.assign((std::size_t)m.rows, 0.0f);
  float* dw = nullptr;
  float* dx = nullptr;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dw, m.data.size() * sizeof(float)), "gemv_host alloc w");
  cuda_check(cudaMalloc(&dx, x.size() * sizeof(float)), "gemv_host alloc x");
  cuda_check(cudaMalloc(&dy, y.size() * sizeof(float)), "gemv_host alloc y");
  cuda_check(cudaMemcpy(dw, m.data.data(), m.data.size() * sizeof(float), cudaMemcpyHostToDevice),
           "gemv_host H2D w");
  cuda_check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice),
           "gemv_host H2D x");
  pt10::kernels::gemv_f32(dw, dx, (std::int64_t)m.rows, (std::int64_t)m.cols, dy);
  cuda_check(cudaDeviceSynchronize(), "gemv_host sync");
  cuda_check(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "gemv_host D2H y");
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(dy);
}

void gdn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
               std::uint32_t layer, const std::vector<float>& xn, GdnState& st,
               std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/false);
  // 必选权重判空：缺失时报 Contract 错误（与 model.cpp need_matrix 语义一致）。
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::gdn_mixer: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  // 1) qkvz 投影：[2*kd+2*vd, hidden] × xn
  const model::Matrix& qkvz = need(arch::TensorRole::GdnQkv, "attn_qkv_gate.weight");
  // gemv_f32 期望 device 指针：H2D 权重与输入，D2H 输出（正确性优先，每步往返）。
  std::vector<float> qkvz_out((std::size_t)qkvz.rows);
  {
    float* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dw, qkvz.data.size() * sizeof(float)), "alloc qkvz w");
    cuda_check(cudaMalloc(&dx, xn.size() * sizeof(float)), "alloc xn");
    cuda_check(cudaMalloc(&dy, qkvz_out.size() * sizeof(float)), "alloc qkvz out");
    cuda_check(cudaMemcpy(dw, qkvz.data.data(), qkvz.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D qkvz w");
    cuda_check(cudaMemcpy(dx, xn.data(), xn.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D xn");
    pt10::kernels::gemv_f32(dw, dx, (std::int64_t)qkvz.rows, (std::int64_t)qkvz.cols, dy);
    cuda_check(cudaDeviceSynchronize(), "sync qkvz gemv");
    cuda_check(cudaMemcpy(qkvz_out.data(), dy, qkvz_out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H qkvz out");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
  }

  // 2) conv1d：历史 [conv_k-1, conv_ch] + 当前 [conv_ch] -> [ch=conv_ch, conv_ch] 输入。
  //    GPU conv 输入布局 [ch, hist+1, conv_ch]：ch 维 = conv_ch 个通道，hist+1 步。
  //    注意：conv 的「通道」就是 conv_ch（q/k/v 拼接），每个通道独立做 1D 卷积。
  const model::Matrix& conv_w = need(arch::TensorRole::GdnConvW, "ssm_conv1d.weight");
  const float* conv_b = nullptr;
  if (const model::Matrix* cb = w.find(adapter->tensor_name(p, layer, arch::TensorRole::GdnConvB))) {
    conv_b = cb->data.data();
  }
  std::vector<float> conv_in((std::size_t)g.conv_ch * (g.conv_k) * g.conv_ch);
  // 历史步（最旧在前）：conv_hist[j*conv_ch + c]
  for (std::uint32_t j = 0; j + 1 < g.conv_k; ++j) {
    for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
      conv_in[((std::size_t)c * g.conv_k + j) * g.conv_ch + c] = st.conv_hist[(std::size_t)j * g.conv_ch + c];
    }
  }
  // 当前步：qkvz_out 前 conv_ch 个
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
    conv_in[((std::size_t)c * g.conv_k + (g.conv_k - 1)) * g.conv_ch + c] = qkvz_out[c];
  }
  // GPU conv 输出布局 [ch, conv_ch]（ch*conv_ch 个元素）；GDN 场景 ch=conv_ch，
  // 取对角线 y[c*conv_ch+c] 作为通道 c 的卷积输出。
  std::vector<float> conv_out_full((std::size_t)g.conv_ch * g.conv_ch, 0.0f);
  std::vector<float> conv_out((std::size_t)g.conv_ch);
  {
    float* dconv_in = nullptr;
    float* dconv_w = nullptr;
    float* dconv_b = nullptr;
    float* dconv_out = nullptr;
    cuda_check(cudaMalloc(&dconv_in, conv_in.size() * sizeof(float)), "alloc conv_in");
    cuda_check(cudaMalloc(&dconv_w, conv_w.data.size() * sizeof(float)), "alloc conv_w");
    cuda_check(cudaMalloc(&dconv_out, conv_out_full.size() * sizeof(float)), "alloc conv_out");
    cuda_check(cudaMemcpy(dconv_in, conv_in.data(), conv_in.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D conv_in");
    cuda_check(cudaMemcpy(dconv_w, conv_w.data.data(), conv_w.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D conv_w");
    if (conv_b != nullptr) {
      cuda_check(cudaMalloc(&dconv_b, (std::size_t)g.conv_ch * sizeof(float)), "alloc conv_b");
      cuda_check(cudaMemcpy(dconv_b, conv_b, (std::size_t)g.conv_ch * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D conv_b");
    }
    gpu_causal_conv1d_silu(dconv_in, dconv_w, dconv_b, (std::int64_t)g.conv_ch,
                           (std::int64_t)g.conv_ch, (std::int64_t)(g.conv_k - 1), dconv_out);
    cuda_check(cudaDeviceSynchronize(), "sync conv1d");
    cuda_check(cudaMemcpy(conv_out_full.data(), dconv_out, conv_out_full.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H conv_out");
    for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
      conv_out[c] = conv_out_full[(std::size_t)c * g.conv_ch + c];  // 对角线
    }
    cudaFree(dconv_in);
    cudaFree(dconv_w);
    cudaFree(dconv_b);
    cudaFree(dconv_out);
  }
  // 更新历史（与 CPU 一致：丢掉最旧，追加当前）
  if (g.conv_k > 1) {
    st.conv_hist.erase(st.conv_hist.begin(),
                       st.conv_hist.begin() + g.conv_ch);
    st.conv_hist.insert(st.conv_hist.end(), qkvz_out.begin(),
                        qkvz_out.begin() + g.conv_ch);
  }

  // 3) beta/alpha 投影 + 门控
  const model::Matrix& ba = need(arch::TensorRole::GdnDown, "ssm_beta_alpha.weight");
  std::vector<float> ba_out;
  gemv_host(ba, xn, ba_out);
  const model::Matrix& a_mat = need(arch::TensorRole::GdnAlog, "ssm_a");
  std::vector<float> dt_bias((std::size_t)g.gdn_v_heads, 0.0f);
  if (const model::Matrix* dtb = w.find(model::layer_dt_bias_name(prefix))) {
    dt_bias.resize(dtb->rows * dtb->cols);
    std::copy(dtb->data.begin(), dtb->data.end(), dt_bias.begin());
  }
  std::vector<float> alpha((std::size_t)g.gdn_v_heads), beta((std::size_t)g.gdn_v_heads);
  {
    float* dba = nullptr;
    float* da_log = nullptr;
    float* ddt = nullptr;
    float* dalpha = nullptr;
    float* dbeta = nullptr;
    cuda_check(cudaMalloc(&dba, ba_out.size() * sizeof(float)), "alloc ba");
    cuda_check(cudaMalloc(&da_log, a_mat.data.size() * sizeof(float)), "alloc a_log");
    cuda_check(cudaMalloc(&ddt, dt_bias.size() * sizeof(float)), "alloc dt_bias");
    cuda_check(cudaMalloc(&dalpha, alpha.size() * sizeof(float)), "alloc alpha");
    cuda_check(cudaMalloc(&dbeta, beta.size() * sizeof(float)), "alloc beta");
    cuda_check(cudaMemcpy(dba, ba_out.data(), ba_out.size() * sizeof(float), cudaMemcpyHostToDevice),
               "H2D ba");
    cuda_check(cudaMemcpy(da_log, a_mat.data.data(), a_mat.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D a_log");
    cuda_check(cudaMemcpy(ddt, dt_bias.data(), dt_bias.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D dt_bias");
    gpu_gdn_gate(dba, da_log, ddt, (std::int64_t)g.gdn_v_heads, dalpha, dbeta);
    cuda_check(cudaDeviceSynchronize(), "sync gdn_gate");
    cuda_check(cudaMemcpy(alpha.data(), dalpha, alpha.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H alpha");
    cuda_check(cudaMemcpy(beta.data(), dbeta, beta.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H beta");
    cudaFree(dba);
    cudaFree(da_log);
    cudaFree(ddt);
    cudaFree(dalpha);
    cudaFree(dbeta);
  }

  // 4) 每 head：q/k L2 norm -> state 递推 -> gated RMSNorm
  const model::Matrix& ssm_norm_m = need(arch::TensorRole::GdnNorm, "ssm_norm.weight");
  std::vector<float> gated((std::size_t)g.vd);
  const float qk_scale = 1.0f / std::sqrt((float)g.gdn_hd_k);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    const std::uint32_t hk = hv / g.gdn_group;
    std::vector<float> q_h((std::size_t)g.gdn_hd_k), k_h((std::size_t)g.gdn_hd_k);
    for (std::uint32_t d = 0; d < g.gdn_hd_k; ++d) {
      q_h[d] = conv_out[(std::size_t)hk * g.gdn_hd_k + d];
      k_h[d] = conv_out[(std::size_t)g.kd + (std::size_t)hk * g.gdn_hd_k + d];
    }
    // L2 norm（q 用 qk_scale，k 用 1.0）
    {
      float* dq = nullptr;
      float* dk = nullptr;
      cuda_check(cudaMalloc(&dq, q_h.size() * sizeof(float)), "alloc q");
      cuda_check(cudaMalloc(&dk, k_h.size() * sizeof(float)), "alloc k");
      cuda_check(cudaMemcpy(dq, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D q");
      cuda_check(cudaMemcpy(dk, k_h.data(), k_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D k");
      gpu_l2norm_scaled(dq, 1, (std::int64_t)g.gdn_hd_k, 1e-6f, qk_scale);
      gpu_l2norm_scaled(dk, 1, (std::int64_t)g.gdn_hd_k, 1e-6f, 1.0f);
      cuda_check(cudaDeviceSynchronize(), "sync l2norm");
      cuda_check(cudaMemcpy(q_h.data(), dq, q_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H q");
      cuda_check(cudaMemcpy(k_h.data(), dk, k_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "D2H k");
      cudaFree(dq);
      cudaFree(dk);
    }
    const float* v_h = conv_out.data() + 2 * g.kd + (std::size_t)hv * g.gdn_hd_v;
    const float* z_h = qkvz_out.data() + 2 * g.kd + g.vd + (std::size_t)hv * g.gdn_hd_v;
    float* S = st.ssm.data() + (std::size_t)hv * g.gdn_hd_v * g.gdn_hd_k;
    std::vector<float> head_out((std::size_t)g.gdn_hd_v);
    {
      float* dq = nullptr;
      float* dk = nullptr;
      float* dv = nullptr;
      float* dalpha = nullptr;
      float* dbeta = nullptr;
      float* dssm = nullptr;
      float* dout = nullptr;
      cuda_check(cudaMalloc(&dq, q_h.size() * sizeof(float)), "alloc q");
      cuda_check(cudaMalloc(&dk, k_h.size() * sizeof(float)), "alloc k");
      cuda_check(cudaMalloc(&dv, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc v");
      cuda_check(cudaMalloc(&dalpha, sizeof(float)), "alloc alpha");
      cuda_check(cudaMalloc(&dbeta, sizeof(float)), "alloc beta");
      cuda_check(cudaMalloc(&dssm, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float)),
                 "alloc ssm");
      cuda_check(cudaMalloc(&dout, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc out");
      cuda_check(cudaMemcpy(dq, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D q");
      cuda_check(cudaMemcpy(dk, k_h.data(), k_h.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "H2D k");
      cuda_check(cudaMemcpy(dv, v_h, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D v");
      cuda_check(cudaMemcpy(dalpha, &alpha[hv], sizeof(float), cudaMemcpyHostToDevice),
                 "H2D alpha");
      cuda_check(cudaMemcpy(dbeta, &beta[hv], sizeof(float), cudaMemcpyHostToDevice), "H2D beta");
      cuda_check(cudaMemcpy(dssm, S, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D ssm");
      gpu_gdn_state_step(dq, dk, dv, dalpha, dbeta, dssm, 1, (std::int64_t)g.gdn_hd_v,
                         (std::int64_t)g.gdn_hd_k, dout);
      cuda_check(cudaDeviceSynchronize(), "sync gdn_state");
      cuda_check(cudaMemcpy(head_out.data(), dout, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H head_out");
      cuda_check(cudaMemcpy(S, dssm, (std::size_t)g.gdn_hd_v * g.gdn_hd_k * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H ssm");
      cudaFree(dq);
      cudaFree(dk);
      cudaFree(dv);
      cudaFree(dalpha);
      cudaFree(dbeta);
      cudaFree(dssm);
      cudaFree(dout);
    }
    // gated RMSNorm：rmsnorm(head_out, ssm_norm) * sigmoid(z)
    std::vector<float> head_norm((std::size_t)g.gdn_hd_v);
    {
      float* dhead = nullptr;
      float* dz = nullptr;
      float* dnorm = nullptr;
      float* dy = nullptr;
      cuda_check(cudaMalloc(&dhead, head_out.size() * sizeof(float)), "alloc head");
      cuda_check(cudaMalloc(&dz, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc z");
      cuda_check(cudaMalloc(&dnorm, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc norm");
      cuda_check(cudaMalloc(&dy, (std::size_t)g.gdn_hd_v * sizeof(float)), "alloc y");
      cuda_check(cudaMemcpy(dhead, head_out.data(), head_out.size() * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D head");
      cuda_check(cudaMemcpy(dz, z_h, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D z");
      cuda_check(cudaMemcpy(dnorm, ssm_norm_m.data.data(), (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "H2D norm");
      // gated RMSNorm：gpu_gdn_out_norm 直接完成 rmsnorm(head_out, ssm_norm) * sigmoid(z)。
      gpu_gdn_out_norm(dhead, dz, dnorm, 1, (std::int64_t)g.gdn_hd_v, g.eps, dy);
      cuda_check(cudaDeviceSynchronize(), "sync gdn_out_norm");
      cuda_check(cudaMemcpy(head_norm.data(), dy, (std::size_t)g.gdn_hd_v * sizeof(float),
                            cudaMemcpyDeviceToHost),
                 "D2H head_norm");
      cudaFree(dhead);
      cudaFree(dz);
      cudaFree(dnorm);
      cudaFree(dy);
    }
    for (std::uint32_t d = 0; d < g.gdn_hd_v; ++d) {
      gated[(std::size_t)hv * g.gdn_hd_v + d] = head_norm[d];
    }
  }

  // 5) out proj：[hidden, vd] × gated -> out
  const model::Matrix& out_proj = need(arch::TensorRole::GdnOut, "ssm_out.weight");
  gemv_host(out_proj, gated, out);
}

// FullAttn mixer：xn -> out（hidden）。权重布局与 model.cpp full_attn_step 一致。
// n_pos <= qsa_index_topk 或 indexer 关闭时走稠密；否则用 select_indexer_blocks 选块并
// 展开成逐位置遮罩传给 gpu_full_attn（与 model.cpp full_attn_step 的 token_allowed 同构）。
void full_attn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                     std::uint32_t layer, const std::vector<float>& xn, FullState& st,
                     std::uint32_t position, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/true);
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::full_attn_mixer: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };

  // 1) q/k/v 投影。attn_q 行 = 2*q_dim（前半 q、后半 gate，按 head 交错）。
  const model::Matrix& attn_q = need(arch::TensorRole::AttnQ, "attn_q.weight");
  const model::Matrix& attn_k = need(arch::TensorRole::AttnK, "attn_k.weight");
  const model::Matrix& attn_v = need(arch::TensorRole::AttnV, "attn_v.weight");
  std::vector<float> qgate, k_row, v_row;
  gemv_host(attn_q, xn, qgate);
  gemv_host(attn_k, xn, k_row);
  gemv_host(attn_v, xn, v_row);

  // 2) K 头归一 + partial RoPE（split-half NeoX，绝对位置）；V 不归一不旋转。
  const model::Matrix& k_norm_m = need(arch::TensorRole::AttnKNorm, "attn_k_norm.weight");
  std::vector<float> k_hat((std::size_t)g.kv_dim);
  {
    float* dk = nullptr;
    cuda_check(cudaMalloc(&dk, k_hat.size() * sizeof(float)), "alloc k_hat");
    cuda_check(cudaMemcpy(dk, k_row.data(), k_hat.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D k_row");
    // rmsnorm：[n_kv_heads, head_dim] × k_norm（gpu_rmsnorm 期望 device 指针，权重先 H2D）
    float* dkn = nullptr;
    float* dknorm = nullptr;
    cuda_check(cudaMalloc(&dkn, (std::size_t)g.n_kv_heads * g.head_dim * sizeof(float)),
             "alloc k_hat out");
    cuda_check(cudaMalloc(&dknorm, k_norm_m.data.size() * sizeof(float)), "alloc k_norm");
    cuda_check(cudaMemcpy(dknorm, k_norm_m.data.data(), k_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D k_norm");
    gpu_rmsnorm(dk, dknorm, (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim,
              g.eps, dkn);
    cudaFree(dknorm);
    cuda_check(cudaDeviceSynchronize(), "sync k rmsnorm");
    // partial RoPE：只旋转 k（q 传 nullptr 等价于 q_rows=0）
    gpu_rope_partial_neox(nullptr, dkn, 0, (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim,
                        (std::int64_t)g.rotary_dim, g.rope_theta, (std::int64_t)position, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync k rope");
    cuda_check(cudaMemcpy(k_hat.data(), dkn, k_hat.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
             "D2H k_hat");
    cudaFree(dk);
    cudaFree(dkn);
  }
  // 追加到 KV 缓存
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row.begin(), v_row.end());

  // 3) indexer K 缓存（单 KV 头）：投影 + norm + partial RoPE（旋转宽度 = idx_dim）。
  std::vector<float> q_idx;
  if (g.indexer) {
    const model::Matrix& idx_q_m = need(arch::TensorRole::QsaIndexQ, "indexer.q_proj.weight");
    const model::Matrix& idx_k_m = need(arch::TensorRole::QsaIndexK, "indexer.k_proj.weight");
    const std::string q_norm_name = adapter->tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
    const model::Matrix* idx_qn = w.find(q_norm_name);
    const model::Matrix* idx_kn = w.find(model::indexer_k_norm_name(q_norm_name));
    if (idx_qn == nullptr || idx_kn == nullptr) {
      throw Error(Error::Code::Contract, "fused::full_attn_mixer: missing indexer norm weight",
                  "layer=" + std::to_string(layer));
    }
    q_idx.clear();
    std::vector<float> k_idx;
    gemv_host(idx_q_m, xn, q_idx);
    gemv_host(idx_k_m, xn, k_idx);
    // q_idx 每 head 归一 + rope；k_idx 整体归一 + rope。用 GPU 算子。
    float* dq = nullptr;
    float* dkk = nullptr;
    cuda_check(cudaMalloc(&dq, q_idx.size() * sizeof(float)), "alloc q_idx");
    cuda_check(cudaMalloc(&dkk, k_idx.size() * sizeof(float)), "alloc k_idx");
    cuda_check(cudaMemcpy(dq, q_idx.data(), q_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D q_idx");
    cuda_check(cudaMemcpy(dkk, k_idx.data(), k_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D k_idx");
    // q：[idx_heads, idx_dim] × idx_q_norm，然后 rope（rotary_dim = idx_dim，全旋转）
    // gpu_rmsnorm 期望 device 指针，权重先 H2D
    float* dqn_w = nullptr;
    float* dkn_w = nullptr;
    cuda_check(cudaMalloc(&dqn_w, idx_qn->data.size() * sizeof(float)), "alloc idx_q_norm");
    cuda_check(cudaMalloc(&dkn_w, idx_kn->data.size() * sizeof(float)), "alloc idx_k_norm");
    cuda_check(cudaMemcpy(dqn_w, idx_qn->data.data(), idx_qn->data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D idx_q_norm");
    cuda_check(cudaMemcpy(dkn_w, idx_kn->data.data(), idx_kn->data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D idx_k_norm");
    gpu_rmsnorm(dq, dqn_w, (std::int64_t)g.idx_heads, (std::int64_t)g.idx_dim,
              g.eps, dq);
    gpu_rope_partial_neox(dq, nullptr, (std::int64_t)g.idx_heads, 0, (std::int64_t)g.idx_dim,
                        (std::int64_t)g.idx_dim, g.rope_theta, (std::int64_t)position, nullptr);
    // k：[1, idx_dim] × idx_k_norm，然后 rope
    gpu_rmsnorm(dkk, dkn_w, 1, (std::int64_t)g.idx_dim, g.eps, dkk);
    gpu_rope_partial_neox(nullptr, dkk, 0, 1, (std::int64_t)g.idx_dim, (std::int64_t)g.idx_dim,
                        g.rope_theta, (std::int64_t)position, nullptr);
    cudaFree(dqn_w);
    cudaFree(dkn_w);
    cuda_check(cudaDeviceSynchronize(), "sync indexer norm+rope");
    cuda_check(cudaMemcpy(q_idx.data(), dq, q_idx.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H q_idx");
    cuda_check(cudaMemcpy(k_idx.data(), dkk, k_idx.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H k_idx");
    cudaFree(dq);
    cudaFree(dkk);
    st.indexer_keys.insert(st.indexer_keys.end(), k_idx.begin(), k_idx.end());
  }

  // 4) 注意力。gpu_full_attn 支持可选的逐位置遮罩（pos_mask）：
  //    n_pos > qsa_index_topk 且启用 indexer 时走 QSA 稀疏路径（select_indexer_blocks
  //    选块 -> 展开成遮罩）；否则稠密（mask = null）。
  const std::uint32_t n_pos = position + 1;
  const bool sparse = g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk;
  std::vector<std::uint8_t> pos_mask;
  if (sparse) {
    const std::vector<std::uint32_t> selected = select_indexer_blocks(
        q_idx, st.indexer_keys.data(), n_pos, position, g.idx_heads, g.idx_dim, g.idx_compress,
        g.idx_budget_blocks);
    pos_mask.assign(n_pos, 0);
    for (std::uint32_t b : selected) {
      const std::uint32_t begin = b * g.idx_compress;
      const std::uint32_t end = std::min((b + 1) * g.idx_compress, n_pos);
      for (std::uint32_t pos = begin; pos < end; ++pos) pos_mask[pos] = 1;
    }
  }
  // q：[n_heads, head_dim]，每 head 归一 + rope
  const model::Matrix& q_norm_m = need(arch::TensorRole::AttnQNorm, "attn_q_norm.weight");
  std::vector<float> q_hat((std::size_t)g.q_dim);
  std::vector<float> gate_compact((std::size_t)g.q_dim);
  {
    float* dq = nullptr;
    cuda_check(cudaMalloc(&dq, qgate.size() * sizeof(float)), "alloc qgate");
    cuda_check(cudaMemcpy(dq, qgate.data(), qgate.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D qgate");
    // q 半区：[n_heads, head_dim]（前半），归一 + rope
    float* dqn = nullptr;
    cuda_check(cudaMalloc(&dqn, (std::size_t)g.q_dim * sizeof(float)), "alloc q_hat");
    // qgate 布局 [n_heads, 2*head_dim]：前半 head_dim 是 q，后半是 gate。
    // gpu_rmsnorm 需要连续 [n_heads, head_dim]，但 qgate 是交错的，先抽取到紧凑缓冲。
    std::vector<float> q_raw((std::size_t)g.q_dim);
    for (std::uint32_t h = 0; h < g.n_heads; ++h) {
      for (std::uint32_t d = 0; d < g.head_dim; ++d) {
        q_raw[(std::size_t)h * g.head_dim + d] =
            qgate[(std::size_t)h * 2 * g.head_dim + d];
        gate_compact[(std::size_t)h * g.head_dim + d] =
            qgate[(std::size_t)h * 2 * g.head_dim + g.head_dim + d];
      }
    }
    float* dqr = nullptr;
    cuda_check(cudaMalloc(&dqr, q_raw.size() * sizeof(float)), "alloc q_raw");
    cuda_check(cudaMemcpy(dqr, q_raw.data(), q_raw.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D q_raw");
    // gpu_rmsnorm 期望 device 指针，q_norm 权重先 H2D
    float* dqn_w = nullptr;
    cuda_check(cudaMalloc(&dqn_w, q_norm_m.data.size() * sizeof(float)), "alloc q_norm");
    cuda_check(cudaMemcpy(dqn_w, q_norm_m.data.data(), q_norm_m.data.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
             "H2D q_norm");
    gpu_rmsnorm(dqr, dqn_w, (std::int64_t)g.n_heads, (std::int64_t)g.head_dim,
              g.eps, dqn);
    cudaFree(dqn_w);
    gpu_rope_partial_neox(dqn, nullptr, (std::int64_t)g.n_heads, 0, (std::int64_t)g.head_dim,
                        (std::int64_t)g.rotary_dim, g.rope_theta, (std::int64_t)position, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync q norm+rope");
    cuda_check(cudaMemcpy(q_hat.data(), dqn, q_hat.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H q_hat");
    cudaFree(dq);
    cudaFree(dqr);
    cudaFree(dqn);
  }

  // KV 缓存上传（每步追加后全量上传；正确性优先，不做增量）。
  float* dkeys = nullptr;
  float* dvalues = nullptr;
  float* dq_hat = nullptr;
  float* dgate = nullptr;
  float* dcombined = nullptr;
  float* dy = nullptr;
  const std::size_t keys_bytes = st.keys.size() * sizeof(float);
  const std::size_t values_bytes = st.values.size() * sizeof(float);
  cuda_check(cudaMalloc(&dkeys, keys_bytes), "alloc keys");
  cuda_check(cudaMalloc(&dvalues, values_bytes), "alloc values");
  cuda_check(cudaMalloc(&dq_hat, q_hat.size() * sizeof(float)), "alloc q_hat");
  cuda_check(cudaMalloc(&dgate, gate_compact.size() * sizeof(float)), "alloc gate");
  cuda_check(cudaMalloc(&dcombined, (std::size_t)g.q_dim * sizeof(float)), "alloc combined");
  cuda_check(cudaMalloc(&dy, (std::size_t)g.q_dim * sizeof(float)), "alloc y");
  cuda_check(cudaMemcpy(dkeys, st.keys.data(), keys_bytes, cudaMemcpyHostToDevice), "H2D keys");
  cuda_check(cudaMemcpy(dvalues, st.values.data(), values_bytes, cudaMemcpyHostToDevice),
           "H2D values");
  cuda_check(cudaMemcpy(dq_hat, q_hat.data(), q_hat.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D q_hat");
  cuda_check(cudaMemcpy(dgate, gate_compact.data(), gate_compact.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
           "H2D gate");
  // gpu_full_attn：out = 注意力加权，y = out * sigmoid(gate)。稀疏时传 pos_mask。
  float* dmask = nullptr;
  if (!pos_mask.empty()) {
    cuda_check(cudaMalloc(&dmask, pos_mask.size()), "alloc pos_mask");
    cuda_check(cudaMemcpy(dmask, pos_mask.data(), pos_mask.size(), cudaMemcpyHostToDevice),
               "H2D pos_mask");
  }
  gpu_full_attn(dq_hat, dkeys, dvalues, (std::int64_t)n_pos, (std::int64_t)g.n_heads,
              (std::int64_t)g.n_kv_heads, (std::int64_t)g.head_dim, dcombined, dgate, dy,
              dmask ? reinterpret_cast<const unsigned char*>(dmask) : nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync full_attn");
  std::vector<float> combined_y((std::size_t)g.q_dim);
  cuda_check(cudaMemcpy(combined_y.data(), dy, combined_y.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
           "D2H combined");
  cudaFree(dkeys);
  cudaFree(dvalues);
  cudaFree(dq_hat);
  cudaFree(dgate);
  cudaFree(dcombined);
  cudaFree(dy);
  if (dmask) cudaFree(dmask);

  // 5) out proj：[hidden, q_dim] × combined -> out
  const model::Matrix& attn_o = need(arch::TensorRole::AttnO, "attn_o.weight");
  gemv_host(attn_o, combined_y, out);
}

// ---------------------------------------------------------------------------
// CPU 参考 mixer（照抄 model.cpp gdn_step / full_attn_step 逻辑，用 ops.cpp 的 CPU 算子）。
// 用于与 fused::*_mixer（GPU 路径）逐元素对拍。CpuReferenceModel 只暴露整模型 forward，
// 无单层 step 接口；gdn_step/full_attn_step 在匿名 namespace 内不可见，故在此重建 CPU 参考。
// 这是**同源转录参考**，不是 CpuReferenceModel 本体；其语义正确性由 M2-1 的
// tests/model/test_real_weights.cpp 独立验证。
// ---------------------------------------------------------------------------
void cpu_gdn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                   std::uint32_t layer, const std::vector<float>& xn, GdnState& st,
                   std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const std::string prefix =
      model::layer_prefix_of_layer(p, *adapter, layer, /*full_attn=*/false);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "cpu_gdn_mixer: missing weight");
    return *m;
  };
  const auto matvec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint32_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      for (std::uint32_t c = 0; c < m.cols; ++c) acc += m.at(r, c) * x[c];
      y[r] = acc;
    }
    return y;
  };

  const model::Matrix& qkvz = need(arch::TensorRole::GdnQkv);
  const std::vector<float> qkvz_out = matvec(qkvz, xn.data());

  // conv1d（taps 最旧->最新，fused SiLU）
  const model::Matrix& conv_w = need(arch::TensorRole::GdnConvW);
  std::vector<float> conv_b;
  const bool has_bias =
      [&]() {
        if (const model::Matrix* cb = w.find(adapter->tensor_name(p, layer, arch::TensorRole::GdnConvB))) {
          conv_b.assign(cb->data.begin(), cb->data.end());
          return true;
        }
        return false;
      }();
  const std::uint32_t K = g.conv_k;
  std::vector<float> cur((std::size_t)g.conv_ch);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) cur[c] = qkvz_out[c];
  std::vector<float> conv_out((std::size_t)g.conv_ch, 0.0f);
  for (std::uint32_t c = 0; c < g.conv_ch; ++c) {
    const float* wr = conv_w.row(c);
    float acc = has_bias ? conv_b[c] : 0.0f;
    for (std::uint32_t j = 0; j < K; ++j) {
      const float xval = (j + 1 < K) ? st.conv_hist[(std::size_t)j * g.conv_ch + c] : cur[c];
      acc += wr[j] * xval;
    }
    conv_out[c] = model::silu_cpu(acc);
  }
  if (K > 1) {
    std::move(st.conv_hist.begin() + g.conv_ch, st.conv_hist.end(), st.conv_hist.begin());
    std::copy(cur.begin(), cur.end(), st.conv_hist.end() - g.conv_ch);
  }

  // beta/alpha 门控
  const model::Matrix& ba = need(arch::TensorRole::GdnDown);
  const std::vector<float> ba_out = matvec(ba, xn.data());
  const model::Matrix& a_mat = need(arch::TensorRole::GdnAlog);
  const float* a_log = a_mat.data.data();
  std::vector<float> dt_bias((std::size_t)g.gdn_v_heads, 0.0f);
  if (const model::Matrix* dtb = w.find(model::layer_dt_bias_name(prefix))) {
    for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) dt_bias[hv] = dtb->at(0, hv);
  }
  std::vector<float> alpha_decay((std::size_t)g.gdn_v_heads, 0.0f);
  std::vector<float> beta_val((std::size_t)g.gdn_v_heads, 0.0f);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    beta_val[hv] = model::sigmoid_cpu(ba_out[hv]);
    const float alpha_logit = ba_out[g.gdn_v_heads + hv] + dt_bias[hv];
    const float log_g = -std::exp(a_log[hv]) * model::softplus_cpu(alpha_logit);
    alpha_decay[hv] = std::exp(log_g);
  }

  const model::Matrix& ssm_norm_m = need(arch::TensorRole::GdnNorm);
  const float* ssm_norm = ssm_norm_m.data.data();
  const std::uint64_t conv_base_v = 2ull * g.kd;
  const std::uint64_t gate_base = 2ull * g.kd + g.vd;
  const float qk_scale = 1.0f / std::sqrt((float)g.gdn_hd_k);
  const float l2_eps = 1.0e-6f;
  std::vector<float> gated((std::size_t)g.vd, 0.0f);
  std::vector<float> q_h((std::size_t)g.gdn_hd_k);
  std::vector<float> k_h((std::size_t)g.gdn_hd_k);
  std::vector<float> head_out((std::size_t)g.gdn_hd_v);
  std::vector<float> head_norm((std::size_t)g.gdn_hd_v);
  for (std::uint32_t hv = 0; hv < g.gdn_v_heads; ++hv) {
    const std::uint32_t hk = hv / g.gdn_group;
    for (std::uint32_t d = 0; d < g.gdn_hd_k; ++d) {
      q_h[d] = conv_out[(std::size_t)hk * g.gdn_hd_k + d];
      k_h[d] = conv_out[(std::size_t)g.kd + (std::size_t)hk * g.gdn_hd_k + d];
    }
    model::l2norm_scaled_cpu(q_h.data(), g.gdn_hd_k, l2_eps, qk_scale);
    model::l2norm_scaled_cpu(k_h.data(), g.gdn_hd_k, l2_eps, 1.0f);
    const float* v_h = conv_out.data() + conv_base_v + (std::size_t)hv * g.gdn_hd_v;
    const float* z_h = qkvz_out.data() + gate_base + (std::size_t)hv * g.gdn_hd_v;
    float* S = st.ssm.data() + (std::size_t)hv * g.gdn_hd_v * g.gdn_hd_k;
    const float alpha = alpha_decay[hv];
    const float beta = beta_val[hv];
    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      float* row = S + (std::size_t)dv * g.gdn_hd_k;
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
    model::rmsnorm_cpu(head_out.data(), ssm_norm, g.gdn_hd_v, g.eps, head_norm.data());
    for (std::uint32_t dv = 0; dv < g.gdn_hd_v; ++dv) {
      gated[(std::size_t)hv * g.gdn_hd_v + dv] = head_norm[dv] * model::sigmoid_cpu(z_h[dv]);
    }
  }

  const model::Matrix& out_proj = need(arch::TensorRole::GdnOut);
  out.assign((std::size_t)out_proj.rows, 0.0f);
  for (std::uint32_t r = 0; r < out_proj.rows; ++r) {
    float acc = 0.0f;
    for (std::uint32_t c = 0; c < out_proj.cols; ++c) acc += out_proj.at(r, c) * gated[c];
    out[r] = acc;
  }
}

// CPU FullAttn mixer（照抄 model.cpp full_attn_step；稠密与 QSA 稀疏两条路径都覆盖，
// 稀疏条件与 token_allowed 同构）。
void cpu_full_attn_mixer(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                         std::uint32_t layer, const std::vector<float>& xn, FullState& st,
                         std::uint32_t position, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "cpu_full_attn_mixer: missing weight");
    return *m;
  };
  const auto matvec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint32_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      for (std::uint32_t c = 0; c < m.cols; ++c) acc += m.at(r, c) * x[c];
      y[r] = acc;
    }
    return y;
  };

  const model::Matrix& attn_q = need(arch::TensorRole::AttnQ);
  const model::Matrix& attn_k = need(arch::TensorRole::AttnK);
  const model::Matrix& attn_v = need(arch::TensorRole::AttnV);
  const std::vector<float> qgate = matvec(attn_q, xn.data());
  const std::vector<float> k_row = matvec(attn_k, xn.data());
  const std::vector<float> v_row = matvec(attn_v, xn.data());

  const model::Matrix& q_norm_m = need(arch::TensorRole::AttnQNorm);
  const model::Matrix& k_norm_m = need(arch::TensorRole::AttnKNorm);
  const float* q_norm = q_norm_m.data.data();
  const float* k_norm = k_norm_m.data.data();

  std::vector<float> k_hat((std::size_t)g.kv_dim);
  for (std::uint32_t kh = 0; kh < g.n_kv_heads; ++kh) {
    float* dst = k_hat.data() + (std::size_t)kh * g.head_dim;
    const float* src = k_row.data() + (std::size_t)kh * g.head_dim;
    model::rmsnorm_cpu(src, k_norm, g.head_dim, g.eps, dst);
    model::rope_partial_neox_cpu(dst, g.head_dim, g.rotary_dim, g.rope_theta, position);
  }
  st.keys.insert(st.keys.end(), k_hat.begin(), k_hat.end());
  st.values.insert(st.values.end(), v_row.begin(), v_row.end());

  // indexer q/k 缓存（与 GPU 路径同一份投影/norm/rope 结果）；只在稀疏选择时用到。
  std::vector<float> q_idx;
  if (g.indexer) {
    const model::Matrix& idx_q_m = need(arch::TensorRole::QsaIndexQ);
    const model::Matrix& idx_k_m = need(arch::TensorRole::QsaIndexK);
    const std::string q_norm_name = adapter->tensor_name(p, layer, arch::TensorRole::QsaIndexNorm);
    const model::Matrix* idx_qn = w.find(q_norm_name);
    const model::Matrix* idx_kn = w.find(model::indexer_k_norm_name(q_norm_name));
    if (idx_qn == nullptr || idx_kn == nullptr) {
      throw Error(Error::Code::Contract, "cpu_full_attn_mixer: missing indexer norm weight");
    }
    q_idx = matvec(idx_q_m, xn.data());
    std::vector<float> k_idx = matvec(idx_k_m, xn.data());
    for (std::uint32_t h = 0; h < g.idx_heads; ++h) {
      model::rmsnorm_cpu(q_idx.data() + (std::size_t)h * g.idx_dim, idx_qn->data.data(),
                         g.idx_dim, g.eps, q_idx.data() + (std::size_t)h * g.idx_dim);
      model::rope_partial_neox_cpu(q_idx.data() + (std::size_t)h * g.idx_dim, g.idx_dim, g.idx_dim,
                                   g.rope_theta, position);
    }
    model::rmsnorm_cpu(k_idx.data(), idx_kn->data.data(), g.idx_dim, g.eps, k_idx.data());
    model::rope_partial_neox_cpu(k_idx.data(), g.idx_dim, g.idx_dim, g.rope_theta, position);
    st.indexer_keys.insert(st.indexer_keys.end(), k_idx.begin(), k_idx.end());
  }

  const std::uint32_t n_pos = position + 1;
  // QSA 稀疏条件与 model.cpp:357 一致；token_allowed 与 model.cpp:364-370 同构。
  const bool sparse = g.indexer && p.attn.qsa_index_topk > 0 && n_pos > p.attn.qsa_index_topk;
  std::vector<std::uint8_t> allowed(n_pos, 1);
  if (sparse) {
    std::fill(allowed.begin(), allowed.end(), 0);
    const std::vector<std::uint32_t> selected = select_indexer_blocks(
        q_idx, st.indexer_keys.data(), n_pos, position, g.idx_heads, g.idx_dim, g.idx_compress,
        g.idx_budget_blocks);
    for (std::uint32_t b : selected) {
      const std::uint32_t begin = b * g.idx_compress;
      const std::uint32_t end = std::min((b + 1) * g.idx_compress, n_pos);
      for (std::uint32_t pos = begin; pos < end; ++pos) allowed[pos] = 1;
    }
  }
  const float inv_sqrt_hd = 1.0f / std::sqrt((float)g.head_dim);
  std::vector<float> combined((std::size_t)g.q_dim, 0.0f);
  std::vector<float> q_head((std::size_t)g.head_dim);
  // 每个 head 独立的作用域 scores，避免跨 head 残留（未打分位置读到的必须是本 head 的值）。
  for (std::uint32_t h = 0; h < g.n_heads; ++h) {
    std::vector<float> scores((std::size_t)n_pos, 0.0f);
    const float* gate = qgate.data() + (std::size_t)h * 2 * g.head_dim + g.head_dim;
    const float* q_raw = qgate.data() + (std::size_t)h * 2 * g.head_dim;
    model::rmsnorm_cpu(q_raw, q_norm, g.head_dim, g.eps, q_head.data());
    model::rope_partial_neox_cpu(q_head.data(), g.head_dim, g.rotary_dim, g.rope_theta, position);
    const std::uint32_t kh = h / g.gqa_ratio;
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      const float* kk = st.keys.data() + (std::size_t)pos * g.kv_dim + (std::size_t)kh * g.head_dim;
      float s = 0.0f;
      for (std::uint32_t d = 0; d < g.head_dim; ++d) s += q_head[d] * kk[d];
      s *= inv_sqrt_hd;
      scores[pos] = s;
      max_score = std::max(max_score, s);
    }
    float denom = 0.0f;
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      scores[pos] = std::exp(scores[pos] - max_score);
      denom += scores[pos];
    }
    float* dst = combined.data() + (std::size_t)h * g.head_dim;
    // scores[] 在打分循环里对 allowed 的位置才赋值，未打分的位置保持 0（不是 -inf）；
    // 第二个循环用同一 allowed 过滤，因此不会被读到。
    for (std::uint32_t pos = 0; pos < n_pos; ++pos) {
      if (!allowed[pos]) continue;
      const float prob = scores[pos] / denom;
      if (!(prob > 0.0f)) continue;
      const float* vv = st.values.data() + (std::size_t)pos * g.kv_dim + (std::size_t)kh * g.head_dim;
      for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] += prob * vv[d];
    }
    for (std::uint32_t d = 0; d < g.head_dim; ++d) dst[d] *= model::sigmoid_cpu(gate[d]);
  }

  const model::Matrix& attn_o = need(arch::TensorRole::AttnO);
  out.assign((std::size_t)attn_o.rows, 0.0f);
  for (std::uint32_t r = 0; r < attn_o.rows; ++r) {
    float acc = 0.0f;
    for (std::uint32_t c = 0; c < attn_o.cols; ++c) acc += attn_o.at(r, c) * combined[c];
    out[r] = acc;
  }
}


// ---------------------------------------------------------------------------
// MoE FFN：路由（GPU）+ 专家 SwiGLU 加权和 + shared expert（GPU）。
// 语义对齐 model.cpp moe_step:455-545。专家权重是 per-expert 堆叠的大矩阵
// （gate_exps/up_exps 行 = n_experts*intermediate，down_exps 行 = n_experts*hidden），
// 这里用既有 gemv_f32 走 host 往返（正确性优先；量化权重路径见 M3 的 gemv_quant/mmvq）。
// ---------------------------------------------------------------------------

/// 单个 expert 的 SwiGLU：prod[i] = silu(gate_row_i · xn) * up_row_i · xn，
/// 再 y[o] = Σ_i down_row_oi * prod[i]。与 model.cpp:487-505 的累加顺序一致。
void moe_expert_ffn(const model::Matrix& gate_exps, const model::Matrix& up_exps,
                    const model::Matrix& down_exps, std::uint64_t expert, std::uint32_t exp_w,
                    std::uint32_t hidden, const std::vector<float>& xn, std::vector<float>& y) {
  y.assign(hidden, 0.0f);
  std::vector<float> prod(exp_w, 0.0f);
  for (std::uint32_t i = 0; i < exp_w; ++i) {
    const float* gr = gate_exps.row((expert * exp_w + i));
    const float* ur = up_exps.row((expert * exp_w + i));
    float ga = 0.0f;
    for (std::uint64_t c = 0; c < hidden; ++c) ga += gr[c] * xn[c];
    float ua = 0.0f;
    for (std::uint64_t c = 0; c < hidden; ++c) ua += ur[c] * xn[c];
    prod[i] = model::silu_cpu(ga) * ua;
  }
  for (std::uint64_t o = 0; o < hidden; ++o) {
    const float* dr = down_exps.row(expert * hidden + o);
    float acc = 0.0f;
    for (std::uint32_t i = 0; i < exp_w; ++i) acc += dr[i] * prod[i];
    y[(std::size_t)o] = acc;
  }
}

/// MoE 前向：xn -> out。GPU 路径 = gpu_moe_route 选路由 + moe_expert_ffn 聚合 +
/// shared expert（sigmoid gate）。CPU 参考 = fused::cpu_moe_step（同源转录）。
void moe_ffn(const LayerGeom& g, const WeightTable& w, const arch::Profile& p, std::uint32_t layer,
             const std::vector<float>& xn, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const arch::MoeDesc& moe = p.moe;
  const std::string router_name = adapter->tensor_name(p, layer, arch::TensorRole::MoeGate);
  const auto need = [&](arch::TensorRole role, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::moe_ffn: missing weight ") + what,
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  // 按张量名查（专家 up / shared router gate 没有独立 TensorRole，是兄弟张量，
  // 名字派生见 geom.hpp::moe_up_exps_name / shared_router_gate_name）。
  const auto need_name = [&](const std::string& name, const char* what) -> const model::Matrix& {
    const model::Matrix* m = w.find(name);
    if (m == nullptr) {
      throw Error(Error::Code::Contract, std::string("fused::moe_ffn: missing weight ") + what +
                                             " (" + name + ")",
                  "layer=" + std::to_string(layer));
    }
    return *m;
  };
  const model::Matrix& router = need(arch::TensorRole::MoeGate, "ffn_gate.weight");
  if (router.rows != moe.n_experts) {
    throw Error(Error::Code::Contract, "fused::moe_ffn: router rows mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::vector<float> logits = [&]() {
    std::vector<float> y((std::size_t)router.rows);
    gemv_host(router, xn, y);
    return y;
  }();

  // 路由：GPU kernel。sel_expert/sel_weight 容量 top_k；实际写出数量由 kernel 决定。
  const std::uint32_t top_k = moe.experts_per_token;
  std::vector<std::int32_t> g_expert(top_k, -1);
  std::vector<float> g_weight(top_k, 0.0f);
  {
    float* dlogits = nullptr;
    std::int32_t* d_expert = nullptr;
    float* d_weight = nullptr;
    cuda_check(cudaMalloc(&dlogits, logits.size() * sizeof(float)), "moe alloc logits");
    cuda_check(cudaMalloc(&d_expert, (std::size_t)top_k * sizeof(std::int32_t)), "moe alloc expert");
    cuda_check(cudaMalloc(&d_weight, (std::size_t)top_k * sizeof(float)), "moe alloc weight");
    cuda_check(cudaMemcpy(dlogits, logits.data(), logits.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "moe H2D logits");
    gpu_moe_route(dlogits, (std::int64_t)moe.n_experts, (std::int64_t)top_k,
                  moe.score_function == "sigmoid", (std::int64_t)moe.n_group,
                  (std::int64_t)moe.topk_group, moe.renormalize, d_expert, d_weight);
    cuda_check(cudaDeviceSynchronize(), "moe sync route");
    cuda_check(cudaMemcpy(g_expert.data(), d_expert, (std::size_t)top_k * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost),
               "moe D2H expert");
    cuda_check(cudaMemcpy(g_weight.data(), d_weight, (std::size_t)top_k * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "moe D2H weight");
    cudaFree(dlogits);
    cudaFree(d_expert);
    cudaFree(d_weight);
  }

  const std::string gate_exps_name =
      adapter->tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const model::Matrix& gate_exps = need(arch::TensorRole::MoeExpGateUp, "ffn_exps.gate");
  const model::Matrix& up_exps = need_name(model::moe_up_exps_name(gate_exps_name), "ffn_exps.up");
  const model::Matrix& down_exps = need(arch::TensorRole::MoeExpDown, "ffn_exps.down");
  if (gate_exps.rows != up_exps.rows || gate_exps.rows % moe.n_experts != 0) {
    throw Error(Error::Code::Contract, "fused::moe_ffn: expert stack shape mismatch",
                "layer=" + std::to_string(layer));
  }
  const std::uint32_t exp_w = (std::uint32_t)(gate_exps.rows / moe.n_experts);

  out.assign((std::size_t)g.hidden, 0.0f);
  std::vector<float> y_e;
  for (std::size_t i = 0; i < g_expert.size(); ++i) {
    if (g_expert[i] < 0) continue;  // kernel 未写出的槽位
    moe_expert_ffn(gate_exps, up_exps, down_exps, (std::uint64_t)g_expert[i], exp_w, g.hidden, xn,
                   y_e);
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += g_weight[i] * y_e[(std::size_t)o];
    }
  }

  // shared expert：gate = sigmoid(score_row · xn)，输出按该 gate 加权累加。
  if (moe.shared_experts > 0) {
    const model::Matrix& shared_router =
        need_name(model::shared_router_gate_name(router_name), "ffn_shared_gate router");
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c) score += shared_router.at(0, c) * xn[(std::size_t)c];
    const float shared_gate = model::sigmoid_cpu(score);
    const model::Matrix& s_gate = need(arch::TensorRole::MoeSharedGate, "ffn_shared.gate");
    const model::Matrix& s_up = need(arch::TensorRole::MoeSharedUp, "ffn_shared.up");
    const model::Matrix& s_down = need(arch::TensorRole::MoeSharedDown, "ffn_shared.down");
    if (s_gate.rows == 0 || s_up.rows != s_gate.rows) {
      throw Error(Error::Code::Contract, "fused::moe_ffn: shared expert shape mismatch",
                  "layer=" + std::to_string(layer));
    }
    const std::uint32_t sw = (std::uint32_t)s_gate.rows;
    std::vector<float> sg, su;
    gemv_host(s_gate, xn, sg);
    gemv_host(s_up, xn, su);
    std::vector<float> sp(sw, 0.0f);
    for (std::uint32_t i = 0; i < sw; ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
    std::vector<float> sh_out;
    gemv_host(s_down, sp, sh_out);
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += shared_gate * sh_out[(std::size_t)o];
    }
  }
}


// ---------------------------------------------------------------------------
// CPU MoE 参考（同源转录，照抄 model.cpp moe_step:455-545）。
// 与 fused::moe_ffn 对拍：路由用 compute_moe_route（ops.cpp），专家聚合与 shared
// expert 用与 model.cpp 相同的顺序求和。
// ---------------------------------------------------------------------------
void cpu_moe_step(const LayerGeom& g, const WeightTable& w, const arch::Profile& p,
                  std::uint32_t layer, const std::vector<float>& xn, std::vector<float>& out) {
  const auto adapter = arch::create_adapter(p.kind);
  const arch::MoeDesc& moe = p.moe;
  const std::string router_name = adapter->tensor_name(p, layer, arch::TensorRole::MoeGate);
  const auto need = [&](arch::TensorRole role) -> const model::Matrix& {
    const model::Matrix* m = w.find(adapter->tensor_name(p, layer, role));
    if (m == nullptr) throw Error(Error::Code::Contract, "fused::cpu_moe_step: missing weight");
    return *m;
  };
  const auto need_name = [&](const std::string& name) -> const model::Matrix& {
    const model::Matrix* m = w.find(name);
    if (m == nullptr) throw Error(Error::Code::Contract, "fused::cpu_moe_step: missing weight");
    return *m;
  };
  const auto matvec_vec = [](const model::Matrix& m, const float* x) {
    std::vector<float> y((std::size_t)m.rows);
    for (std::uint64_t r = 0; r < m.rows; ++r) {
      float acc = 0.0f;
      const float* row = m.row(r);
      for (std::uint64_t c = 0; c < m.cols; ++c) acc += row[c] * x[c];
      y[(std::size_t)r] = acc;
    }
    return y;
  };

  const model::Matrix& router = need(arch::TensorRole::MoeGate);
  const std::vector<float> router_logits = matvec_vec(router, xn.data());
  const std::vector<MoeRouteEntry> route = compute_moe_route(moe, router_logits);

  const std::string gate_exps_name =
      adapter->tensor_name(p, layer, arch::TensorRole::MoeExpGateUp);
  const model::Matrix& gate_exps = need(arch::TensorRole::MoeExpGateUp);
  const model::Matrix& up_exps = need_name(model::moe_up_exps_name(gate_exps_name));
  const model::Matrix& down_exps = need(arch::TensorRole::MoeExpDown);
  const std::uint32_t exp_w = (std::uint32_t)(gate_exps.rows / moe.n_experts);

  out.assign((std::size_t)g.hidden, 0.0f);
  std::vector<float> prod(exp_w, 0.0f);
  std::vector<float> y_e((std::size_t)g.hidden, 0.0f);
  for (const MoeRouteEntry& entry : route) {
    const std::uint64_t e = entry.expert;
    const float* g_base = gate_exps.row(e * exp_w);
    const float* u_base = up_exps.row(e * exp_w);
    for (std::uint32_t i = 0; i < exp_w; ++i) {
      const float* gr = g_base + (std::size_t)i * g.hidden;
      const float* ur = u_base + (std::size_t)i * g.hidden;
      float ga = 0.0f;
      float ua = 0.0f;
      for (std::uint64_t c = 0; c < g.hidden; ++c) {
        ga += gr[c] * xn[(std::size_t)c];
        ua += ur[c] * xn[(std::size_t)c];
      }
      prod[i] = model::silu_cpu(ga) * ua;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      const float* dr = down_exps.row(e * g.hidden + o);
      float acc = 0.0f;
      for (std::uint32_t i = 0; i < exp_w; ++i) acc += dr[i] * prod[i];
      y_e[(std::size_t)o] = acc;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += entry.weight * y_e[(std::size_t)o];
    }
  }

  if (moe.shared_experts > 0) {
    const model::Matrix& shared_router = need_name(model::shared_router_gate_name(router_name));
    float score = 0.0f;
    for (std::uint64_t c = 0; c < g.hidden; ++c) {
      score += shared_router.at(0, c) * xn[(std::size_t)c];
    }
    const float shared_gate = model::sigmoid_cpu(score);
    const model::Matrix& s_gate = need(arch::TensorRole::MoeSharedGate);
    const model::Matrix& s_up = need(arch::TensorRole::MoeSharedUp);
    const model::Matrix& s_down = need(arch::TensorRole::MoeSharedDown);
    const std::uint32_t sw = (std::uint32_t)s_gate.rows;
    const std::vector<float> sg = matvec_vec(s_gate, xn.data());
    const std::vector<float> su = matvec_vec(s_up, xn.data());
    std::vector<float> sp(sw, 0.0f);
    for (std::uint32_t i = 0; i < sw; ++i) sp[i] = model::silu_cpu(sg[i]) * su[i];
    std::vector<float> sh_out((std::size_t)g.hidden, 0.0f);
    for (std::uint64_t o = 0; o < s_down.rows; ++o) {
      const float* dr = s_down.row(o);
      float acc = 0.0f;
      for (std::uint32_t i = 0; i < sw; ++i) acc += dr[i] * sp[i];
      sh_out[(std::size_t)o] = acc;
    }
    for (std::uint64_t o = 0; o < g.hidden; ++o) {
      out[(std::size_t)o] += shared_gate * sh_out[(std::size_t)o];
    }
  }
}

}  // namespace fused
