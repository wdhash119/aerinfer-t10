// SPDX-License-Identifier: Apache-2.0
// GPU 非 GEMV 算子（M2-2，owner: w-kernel2）。
//
// 定位（看板 T-2 方针）：先参考 ninfer-t10（Apache-2.0）与 references/shale（MIT）写
// **正确性优先**的直译版朴素 GPU 算子；性能调优推后到 M3。本文件只声明公共 API，
// 实现全部在 gpu_ops.cu（sm_75，CUDA 13.4 工具链，无 fast math，-ffp-contract=off）。
//
// 数值口径（与 src/model 的 CPU 参考逐条对齐，来源标在实现文件里）：
//   - 全部输入输出为 fp32 行主序；权重为行主序 [rows, cols]（Matrix 约定）。
//   - 归约顺序与 CPU 参考一致：块内固定树归约（每 block 256 线程），不做 warp shuffle
//     跨线程的部分和合并（保持确定性，且与 CPU 顺序求和的误差分布可比）。
//   - sigmoid/silu/softplus/rmsnorm/l2norm/rope/conv1d/GDN/QSA 选择/MoE 路由/HC 的
//     语义逐条对齐 src/model/ops.cpp、src/model/model.cpp、src/model/hyper_connection.cpp。
//   - MoE 路由的 tie-break（同权按 expert 升序）与 renormalize 语义在 GPU 侧逐条复现，
//     路由结果（expert id + weight）与 CPU 参考逐位一致（见 tests/kernels 对拍）。
//
// 状态/缓存（GDN、FullAttention）的几何与初始清零由调用方负责：
//   - GdnState{conv_hist, ssm}、FullAttnState{keys, values, indexer_keys} 的布局在
//     tests/kernels/test_gpu_ops.cu 的 fused 命名空间里定义，字段与 Session::GdnLayerState /
//     Session::FullAttnState（model.hpp:179-186）同构，初始清零与 CpuReferenceModel::reset
//     （model.cpp:664-681）一致：conv_hist 全 0、ssm 全 0、KV 缓存为空后逐步追加。
//     本文件只按固定布局读写，不持有状态。
//
// 本文件是**声明**；实现文件 gpu_ops.cu 含全部 kernel 与 provenance 注释。

#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::kernels {

// ---------------------------------------------------------------------------
// 基础逐元素 / 归约算子
// ---------------------------------------------------------------------------

/// y[i] = 1/(1+exp(-x[i]))，n 个。CPU 参考：ops.cpp sigmoid_cpu。
void gpu_sigmoid(const float* x, float* y, std::int64_t n, void* stream = nullptr);

/// y[i] = x[i] * sigmoid(x[i])，n 个。CPU 参考：ops.cpp silu_cpu。
void gpu_silu(const float* x, float* y, std::int64_t n, void* stream = nullptr);

/// y[i] = log1p(exp(x[i]))（x>20 时取 x[i]），n 个。CPU 参考：ops.cpp softplus_cpu。
void gpu_softplus(const float* x, float* y, std::int64_t n, void* stream = nullptr);

/// rows 行 × cols 列，逐行 RMSNorm：y = x * rsqrt(mean(x^2)+eps) * weight（weight 每行
/// cols 个，或 null 视为全 1）。CPU 参考：ops.cpp rmsnorm_cpu。
void gpu_rmsnorm(const float* x, const float* weight, std::int64_t rows, std::int64_t cols,
                 float eps, float* y, void* stream = nullptr);

/// rows 行 × cols 列，逐行 L2 归一化缩放：v *= scale / sqrt(sum(x^2)+eps)。
/// q/k 每头 L2 norm 用 eps=1e-6、scale=1/sqrt(hd)（GDN）或 1.0（FullAttn）。
/// CPU 参考：ops.cpp l2norm_scaled_cpu。
void gpu_l2norm_scaled(float* v, std::int64_t rows, std::int64_t cols, float eps, float scale,
                       void* stream = nullptr);

/// split-half（NeoX）partial RoPE：只旋转每个 head 的前 rotary_dim 维，通道 p 与
/// p + rotary_dim/2 配对；theta=rope_theta；绝对位置。q/k 同调用内处理（q_rows 行、
/// k_rows 行，q_dim/k_dim 为总维度，head_dim 为每 head 维度）。
/// CPU 参考：ops.cpp rope_partial_neox_cpu。
void gpu_rope_partial_neox(float* q, float* k, std::int64_t q_rows, std::int64_t k_rows,
                           std::int64_t head_dim, std::int64_t rotary_dim, float theta,
                           std::int64_t position, void* stream = nullptr);

// ---------------------------------------------------------------------------
// 逐层算子
// ---------------------------------------------------------------------------

/// 深度可分 causal conv1d（kernel=4，fused SiLU）。
/// x: [ch, hist+1, conv_ch]（行主：先通道，再历史步 0=最旧..hist=当前 token，再通道）；
/// w: [ch, 4]（最旧→最新）；bias: [conv_ch]（可 null，真实 bundle 无 ssm_conv1d.bias）。
/// y: [ch, conv_ch]（当前 token 卷积输出，SiLU 后）。
/// CPU 参考：model.cpp gdn_step 的 conv 段（conv_hist[j*conv_ch+c]，j 最旧→最新）+
/// ninfer-t10 kernel/causal_conv1d.cuh。
void gpu_causal_conv1d_silu(const float* x, const float* w, const float* bias, std::int64_t ch,
                            std::int64_t conv_ch, std::int64_t hist, float* y,
                            void* stream = nullptr);

/// GDN 门控：beta = sigmoid(ba[hv])，alpha = exp(-exp(a_log[hv]) * softplus(ba[vh + hv] + dt_bias[hv]))。
/// ba: [2*gdn_v_heads]（attn_qkv_gate 的 beta/alpha 行）；a_log: [gdn_v_heads]；
/// dt_bias: [gdn_v_heads]（可 null）；alpha_out/beta_out: [gdn_v_heads]。
void gpu_gdn_gate(const float* ba, const float* a_log, const float* dt_bias, std::int64_t v_heads,
                  float* alpha_out, float* beta_out, void* stream = nullptr);

/// GDN 状态递推（单 token，B=1）：
///   delta = beta * (v - alpha * (S·k))；S = alpha*S + delta⊗k；out = S·q。
/// S: [v_heads, hd_v, hd_k] 行主（状态布局见 model.cpp gdn_step）。
/// q/k/v: [v_heads, hd]；out: [v_heads, hd_v]。
/// CPU 参考：model.cpp gdn_step 的递推段（recurrent.cuh:151-163）。
void gpu_gdn_state_step(const float* q, const float* k, const float* v, const float* alpha,
                        const float* beta, float* ssm, std::int64_t v_heads, std::int64_t hd_v,
                        std::int64_t hd_k, float* out, void* stream = nullptr);

/// GDN 输出 gated RMSNorm：y = rmsnorm(v_out, ssm_norm, hd_v) * sigmoid(z)。
/// v_out: [v_heads, hd_v]；z: [v_heads, hd_v]（gate 行）；ssm_norm: [hd_v]。
void gpu_gdn_out_norm(const float* v_out, const float* z, const float* ssm_norm,
                      std::int64_t v_heads, std::int64_t hd_v, float eps, float* y,
                      void* stream = nullptr);

/// 单层 FullAttention 前向（B=1 decode 单 token）：
///   q/k/v 已投影并做过 L2 norm 与 partial RoPE；KV cache 追加；
///   GQA 分组（n_heads/n_kv_heads）；softmax 因果注意力；输出 × sigmoid(gate)。
/// 本函数只算注意力本体（不含投影/缓存追加），缓存追加由调用方做。
/// q: [n_heads, head_dim]；k/v: [n_kv_heads, head_dim]；keys/values: [n_pos, n_kv_heads, head_dim]
/// （行主，n_pos 含当前 token）；out: [n_heads, head_dim]；gate: [n_heads, head_dim]。
///
/// pos_mask（可 null）：长度 n_pos 的 0/1 遮罩，非零元素参与 softmax，零元素跳过。
/// null = 稠密因果注意力（全部 n_pos 参与）。QSA 稀疏路径由调用方用
/// gpu_qsa_select_blocks 选出的块展开成逐位置遮罩后传入；全遮罩时回退稠密语义。
void gpu_full_attn(const float* q, const float* keys, const float* values, std::int64_t n_pos,
                   std::int64_t n_heads, std::int64_t n_kv_heads, std::int64_t head_dim,
                   float* out, const float* gate, float* y, const unsigned char* pos_mask = nullptr,
                   void* stream = nullptr);

/// MoE 路由：router_logits[n_experts] -> top-k (expert, weight)（按权重降序、同权按
/// expert 升序），softmax 或 sigmoid 打分，可选 group 约束与 renormalize。
/// 结果写入 sel_expert[k] / sel_weight[k]。
/// CPU 参考：ops.cpp compute_moe_route（tie-break 语义逐条复现）。
void gpu_moe_route(const float* router_logits, std::int64_t n_experts, std::int64_t top_k,
                   bool sigmoid_score, std::int64_t n_group, std::int64_t topk_group, bool renorm,
                   std::int32_t* sel_expert, float* sel_weight, void* stream = nullptr);

/// QSA indexer block 选择（ops.cpp:167-220 语义）：q_heads [index_heads, index_dim]，
/// k_cache [n_pos, index_dim]；输出 selected_blocks（升序）与 count（写入 *out_count）。
/// center_block = position / compress_ratio 恒选；budget = max(1, block_budget)。
/// scores/picked 由调用方提供（长度 n_blocks；picked 为 int，长度 n_blocks）。
void gpu_qsa_select_blocks(const float* q_heads, const float* k_cache, std::int64_t n_pos,
                           std::int64_t position, std::int64_t index_heads, std::int64_t index_dim,
                           std::int64_t compress_ratio, std::int64_t block_budget,
                           float* scores, int* picked, std::int64_t* out_count, void* stream = nullptr);

/// HC 读（hyper-connection read）：残差流 xs [streams, hidden] -> xn [streams, hidden]。
/// xn = xs / rms * (offset + norm)；lo = silu(down·xn / n)；gate = sigmoid(up·lo)；
/// mixed = (1/n) Σ_c gate * xn。输出 mixed: [hidden]（供 mixer 用）。
///
/// inject_rows（可 null，形状 [streams, width]，width = streams*hidden）非 null 且
/// inject_out 非 null 时额外计算 inject[c] = 2*sigmoid((inject_row_c · xn) / n)。
/// inject_out 为 null 时跳过 inject 阶段（与 CPU 参考的 inject_rows != nullptr 条件一致）。
/// CPU 参考：hyper_connection.cpp hc_read（provenance ninfer-t10 hyper_connection.h:13-42）。
void gpu_hc_read(const float* xs, const float* norm, const float* up, const float* down,
                 const float* inject_rows, std::int64_t streams, std::int64_t hidden,
                 std::int64_t lowrank, float offset, float eps, float* mixed,
                 float* inject_out = nullptr, void* stream = nullptr);

/// HC 读（显式 scratch 版）：xn_buf [width]、lo_buf [lowrank]、gate_buf [width] 由调用方提供，
/// 避免内部 cudaMalloc/cudaFree（同步语义见实现注释；循环调用时用此版本复用缓冲）。
void gpu_hc_read_with_scratch(const float* xs, const float* norm, const float* up,
                              const float* down, const float* inject_rows, std::int64_t streams,
                              std::int64_t hidden, std::int64_t lowrank, float offset, float eps,
                              float* mixed, float* xn_buf, float* lo_buf, float* gate_buf,
                              float* inject_out = nullptr, void* stream = nullptr);

/// HC 写（hyper-connection write）：y [hidden] 注入残差流 stack [streams, hidden]：
///   stack[c, d] += y[d] * inject[c]。inject: [streams]。
/// CPU 参考：hyper_connection.cpp hc_write。
void gpu_hc_write(float* stack, const float* y, const float* inject, std::int64_t streams,
                  std::int64_t hidden, void* stream = nullptr);

// ---------------------------------------------------------------------------
// 组合算子（单 token，全部 fp32；由 tests/kernels 的 fused 命名空间组装单层前向）
// ---------------------------------------------------------------------------

/// embedding lookup：tok_emb [vocab, hidden] 行主；tokens [n]；out [n, hidden]。
void gpu_embedding_lookup(const float* tok_emb, const int32_t* tokens, std::int64_t n,
                          std::int64_t vocab, std::int64_t hidden, float* out,
                          void* stream = nullptr);

/// final norm：对 mixed [hidden] 做 RMSNorm（eps 取 profile）。
void gpu_final_norm(const float* x, const float* norm, std::int64_t hidden, float eps, float* y,
                    void* stream = nullptr);

/// lm_head：hidden [hidden] × lm [vocab, hidden] -> logits [vocab]。
/// 语义与 CpuReferenceModel::project_lm_head（model.cpp:683-701）一致：每行一个
/// block，block 内顺序/树归约；不做候选行裁剪（裁剪属于 lmhead_prune 路线）。
void gpu_lm_head(const float* hidden_vec, const float* lm, std::int64_t vocab, std::int64_t hidden,
                 float* logits, void* stream = nullptr);

}  // namespace pt10::kernels