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

#include "pt10/types.hpp"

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

/// M15: 设备端位置指针版 partial RoPE（*d_pos 为当前 token 绝对位置），供 CUDA Graph 回放。
void gpu_rope_partial_neox_dpos(float* q, float* k, std::int64_t q_rows, std::int64_t k_rows,
                                std::int64_t head_dim, std::int64_t rotary_dim, float theta,
                                const std::int32_t* d_pos, void* stream = nullptr);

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

/// GDN 状态递推（group 折叠输入，M11-4）：q/k 直接为 [k_heads, hd_k]（不物化 expand_heads），
/// 逻辑 hv 头使用 hk = hv / (v_heads / k_heads) 的 q/k；其余布局与算术和 gpu_gdn_state_step
/// 逐位一致（S: [v_heads, hd_v, hd_k]；v: [v_heads, hd_v]；out: [v_heads, hd_v]）。
void gpu_gdn_state_step_grouped(const float* q, const float* k, const float* v,
                                const float* alpha, const float* beta, float* ssm,
                                std::int64_t v_heads, std::int64_t k_heads, std::int64_t hd_v,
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

/// M15: 设备端位置指针版 FullAttention（n_pos = *d_pos + 1），供 CUDA Graph 回放；
/// use_fast 控制是否走 fast_kernel（与 gpu_full_attn 的 n_pos>8 条件逐位一致）。
void gpu_full_attn_dpos(const float* q, const float* keys, const float* values,
                        const std::int32_t* d_pos, std::int64_t n_heads, std::int64_t n_kv_heads,
                        std::int64_t head_dim, float* out, const float* gate, float* y,
                        const unsigned char* pos_mask = nullptr, bool use_fast = true,
                        void* stream = nullptr);

/// M23-1: FP16 KV Cache 版 FullAttention（keys_f16/values_f16 为 __half [n_pos, n_kv_heads, head_dim]），
/// 支持直接 GQA 索引（无需 rep_keys/rep_values），在线 softmax 与输出保持 FP32。
void gpu_full_attn_kv_f16(const float* q, const void* keys_f16, const void* values_f16,
                          std::int64_t n_pos, std::int64_t n_heads, std::int64_t n_kv_heads,
                          std::int64_t head_dim, float* out, const float* gate, float* y,
                          const unsigned char* pos_mask = nullptr, void* stream = nullptr,
                          std::int64_t gqa = 0, std::int64_t q_head_base = 0,
                          std::int64_t kv_head_base = 0,
                          const std::int32_t* block_table = nullptr,
                          std::int64_t block_size = 0);
void gpu_full_attn_kv_f16_dpos(const float* q, const void* keys_f16, const void* values_f16,
                               const std::int32_t* d_pos, std::int64_t n_heads,
                               std::int64_t n_kv_heads, std::int64_t head_dim, float* out,
                               const float* gate, float* y, const unsigned char* pos_mask = nullptr,
                               void* stream = nullptr, std::int64_t gqa = 0,
                               std::int64_t q_head_base = 0, std::int64_t kv_head_base = 0,
                               const std::int32_t* block_table = nullptr,
                               std::int64_t block_size = 0);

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

/// QSA 选中块 -> 逐位置遮罩（设备端展开，替代调用方 host 循环；M11-1/T-2）：
/// picked[0..n_blocks-1]（device int，非 0 = 选中）按 compress 展开成 mask_out[0..n_pos-1]
/// （device unsigned char，只写 0/1）。语义与旧 host 实现逐字节一致（先全 0，再对每个
/// b < n_blocks 且 picked[b] != 0 把 [b*compress, min((b+1)*compress, n_pos)) 填 1）：
///   mask_out[pos] = (pos/compress < n_blocks && picked[pos/compress] != 0) ? 1 : 0。
/// 因此 n_pos 尾部（非 compress 倍数）与 n_blocks*compress < n_pos 的尾部均为 0。
/// 纯异步：与同 stream 上先前的 gpu_qsa_select_blocks 顺序保证 picked 可见（无须 host 同步）。
/// n_pos == 0 或 n_blocks == 0 时仍写入全 0（n_pos > 0、n_blocks == 0）；n_pos == 0 为 no-op；
/// compress <= 0、n_pos < 0、n_blocks < 0、必要指针为空抛 Error{InvalidArgument}。
void gpu_qsa_expand_mask(const int* picked, std::int64_t n_blocks, std::int64_t compress,
                         std::int64_t n_pos, unsigned char* mask_out, void* stream = nullptr);

/// M15: 设备端位置指针版 QSA block 选择与 mask 展开（pos=*d_pos, n_pos=pos+1），供 CUDA Graph 回放。
void gpu_qsa_select_blocks_dpos(const float* q_heads, const float* k_cache,
                                const std::int32_t* d_pos, std::int64_t max_blocks,
                                std::int64_t index_heads, std::int64_t index_dim,
                                std::int64_t compress_ratio, std::int64_t block_budget,
                                float* scores, int* picked, std::int64_t* out_count,
                                void* stream = nullptr);
void gpu_qsa_expand_mask_dpos(const int* picked, std::int64_t compress, const std::int32_t* d_pos,
                              std::int64_t max_pos, unsigned char* mask_out,
                              void* stream = nullptr);

/// M25-2: 批量 QSA block 选择（Prefill 长上下文 pos >= qsa_topk 专用）：
/// q_heads_batch [ntok, q_stride]（每行 index_heads * index_dim），k_cache [n_pos_max, index_dim]；
/// 对 t ∈ [0, ntok)，center_pos = pos_base + t, n_blocks_t = center_pos / compress_ratio + 1；
/// 输出 picked_batch [ntok, max_blocks]（unsigned char 0/1；越界块置 0），scores_batch [ntok, max_blocks]。
void gpu_qsa_select_blocks_batch(const float* q_heads_batch, std::int64_t q_stride,
                                 const float* k_cache, std::int64_t ntok, std::int64_t pos_base,
                                 std::int64_t max_blocks, std::int64_t index_heads,
                                 std::int64_t index_dim, std::int64_t compress_ratio,
                                 std::int64_t block_budget, float* scores_batch,
                                 unsigned char* picked_batch, void* stream = nullptr);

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

/// M12-3：HC 读（Q8_0 直读版，decode 单 token）。
/// up_q8 [streams*hidden, lowrank]、down_q8 [lowrank, streams*hidden]、inject_q8 [streams,
/// streams*hidden]（可 null）为 GGUF 原生 Q8_0 行主权重（34B/32 值块）；不再把权重展开成 F32。
/// 要求 width=streams*hidden 与 lowrank 均为 32 的倍数（否则 Error{InvalidArgument}），
/// 其余几何参数与 gpu_hc_read_with_scratch 同义（gate_buf 不再需要）。
/// 每个解码值 w=__fmul_rn(half_to_float(d),(float)q) 与 dequant_row 逐位相同，累加用
/// __fmaf_rn 复现旧核 FFMA，256 槽位顺序与固定树归约与旧核一致 → mixed/xn/lo/inject_out
/// 与「Q8_0 先 dequant_row 成 F32 再走 gpu_hc_read_with_scratch」逐位一致。
void gpu_hc_read_q8_with_scratch(const float* xs, const float* norm, const void* up_q8,
                                 const void* down_q8, const void* inject_q8,
                                 std::int64_t streams, std::int64_t hidden,
                                 std::int64_t lowrank, float offset, float eps, float* mixed,
                                 float* xn_buf, float* lo_buf, float* inject_out = nullptr,
                                 void* stream = nullptr);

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

// ---------------------------------------------------------------------------
// 设备端小算子 / 融合算子（M3-2 additive；供 GPU 驻留管线使用）
//
// 通用约定（全部函数）：
//   - 指针参数均为 device 指针，fp32 行主序（另有 uint16/int32 标注的除外）；
//   - 异步：kernel 排入 `stream`（nullptr = default stream），函数立即返回，不做 H2D/D2H、
//     不做内部 cudaDeviceSynchronize；调用方按需同步/跨流建依赖，可用同一 stream 串联；
//   - 标量参数（float scale 等）按值传入；需要“device 上的动态标量”（如 MoE 路由权重）用
//     名字带 `_dev` 的版本，直接读 device 指针，避免 D2H 同步；
//   - 非法几何（n/rows/cols/heads/head_dim <= 0 等）在 host 侧抛 Error{InvalidArgument}；
//   - 逐元素运算用显式 __fmul_rn/__fadd_rn（不收缩 FMA），与 CPU 参考顺序一致。
// ---------------------------------------------------------------------------

/// y[i] = a[i] + b[i]（n 个元素）。y 可与 a 或 b 别名。
void gpu_add(const float* a, const float* b, float* y, std::int64_t n, void* stream = nullptr);

/// y[i] = a[i] * b[i]（n 个元素）。y 可与 a 或 b 别名。
void gpu_mul(const float* a, const float* b, float* y, std::int64_t n, void* stream = nullptr);

/// y[i] = y[i] + scale * x[i]（n 个元素）。y 可与 x 别名（原地累加）。
void gpu_axpy(float* y, const float* x, float scale, std::int64_t n, void* stream = nullptr);

/// y[i] = y[i] + scale_dev[0] * x[i]（n 个元素，scale 在 device 上，单元素 fp32）。
/// MoE 专家加权合入（替代逐专家 host 循环/D2H 读权重）。y 可与 x 别名。scale_dev 必须有效。
void gpu_add_scaled_dev(float* y, const float* x, const float* scale_dev, std::int64_t n,
                        void* stream = nullptr);

/// y[i] = scale_dev[0] * x[i]（n 个元素，覆盖写）。y 可与 x 别名。
void gpu_scale_dev(const float* x, const float* scale_dev, float* y, std::int64_t n,
                   void* stream = nullptr);

/// 加权和：x [k, n] 行主（第 j 行 x + j*n），w_dev [k]（device fp32 权重），y [n]。
/// y[i] = Σ_{j=0}^{k-1} w_dev[j] * x[j*n + i]（j 升序累加，与 CPU 参考逐项同序）。
/// 多专家输出合并 / routed+shared 合并；y 不得与 x 别名。
void gpu_weighted_sum(const float* x, const float* w_dev, std::int64_t k, std::int64_t n,
                      float* y, void* stream = nullptr);

/// SwiGLU：y[i] = silu(gate[i]) * up[i] = gate[i] / (1 + exp(-gate[i])) * up[i]（n 个元素）。
/// 与 gpu_silu + 乘 同式；y 可与 gate 或 up 之一别名（逐元素读后写）。
void gpu_silu_mul(const float* gate, const float* up, float* y, std::int64_t n,
                  void* stream = nullptr);

/// bias add：x [rows, cols] 行主，bias [cols]（可 null，视为全 0 拷贝），y [rows, cols]。
/// y[r, c] = x[r, c] + bias[c]。y 可与 x 别名。
void gpu_bias_add(const float* x, const float* bias, std::int64_t rows, std::int64_t cols, float* y,
                  void* stream = nullptr);

/// FullAttn q/gate 拆分（真实 bundle 中 attn_q 投影按 head 交错存 [q(hd), gate(hd)]）：
/// src [heads, 2*head_dim] → q [heads, head_dim]、gate [heads, head_dim]：
///   q[h*hd + d]    = src[h*2*hd + d]
///   gate[h*hd + d] = src[h*2*hd + hd + d]
void gpu_deinterleave_qgate(const float* src, std::int64_t heads, std::int64_t head_dim, float* q,
                            float* gate, void* stream = nullptr);

/// head 复制（GQA/GDN 分组扩张）：src [src_heads, head_dim] → dst [dst_heads, head_dim]，
/// 要求 dst_heads % src_heads == 0；group = dst_heads / src_heads；
/// dst[h*hd + d] = src[(h / group)*hd + d]（即 h=h_kv 的 kv head 覆盖连续 group 个 dst head）。
/// dst 不得与 src 别名（除非两者相同且 src_heads==dst_heads）。
void gpu_expand_heads(const float* src, std::int64_t src_heads, std::int64_t dst_heads,
                      std::int64_t head_dim, float* dst, void* stream = nullptr);

/// bfloat16 → fp32（n 个元素）：src 为 bf16 位型 uint16，dst 为 fp32；按位左移 16，逐位精确。
void gpu_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream = nullptr);

/// fp16（IEEE binary16）→ fp32（n 个元素）：src 为 uint16 位型，dst 为 fp32；逐位精确。
void gpu_f16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream = nullptr);

/// 行 gather：table [rows, row_len] 行主，idx [n]（device int32，每项为行号），
/// out [n, row_len]：out[i*row_len + c] = table[idx[i]*row_len + c]。out 不得与 table 别名。
void gpu_gather_rows(const float* table, const int32_t* idx, std::int64_t n, std::int64_t row_len,
                     float* out, void* stream = nullptr);

// ---------------------------------------------------------------------------
// MoE 批处理内核（M8-1 additive；T-36，owner: worker-moe-kernels，实现 src/kernels/moe_batch.cu）
//
// 通用约定：
//   - 全部行主布局、激活/输出 fp32；m = 批内 token 数，m == 0 一律 no-op（不发射 kernel）；
//   - 非法几何（rows/cols/n_experts/n_group <= 0、m < 0、cols 非块对齐、不支持的 dtype 等）
//     在 host 侧抛 Error{InvalidArgument} / {Unsupported}；发射后 ck(cudaGetLastError())
//     与既有 gpu_ops 一致，错误抛 Error{Device}；
//   - 除 gather/scatter 的 idx 校验外纯异步：kernel 排入 stream（nullptr = default stream），
//     不做 H2D/D2H、不做内部同步；
//   - gather/scatter 例外：对 device idx 做一次同步 H2D 镜像校验（见各自注释）。
// ---------------------------------------------------------------------------

/// 批量 GEMV（fp32 权重）：W[rows, cols] 行主，X[m, cols] 行主，Y[m, rows] 行主；
/// Y[t*rows + r] = sum_c W[r*cols + c] * X[t*cols + c]。
/// 每 warp 负责一行、一次处理连续 T=8 个 token（权重块与 float4 激活复用）；每个 (t,r) 的
/// 逐元素 fmaf 顺序与 warp shuffle 归约树与 gemv_f32 相同 → 结果逐位一致（tests/kernels 实测）。
void gpu_gemv_f32_multi(const float* W, std::int64_t rows, std::int64_t cols, const float* X,
                        std::int64_t m, float* Y, void* stream = nullptr);

/// 批量量化 GEMV：W 为与 gemv_quant 同布局的 raw GGUF 块量化权重（dtype 支持 Q8_0/Q4_0/
/// Q4_K/Q5_K/Q6_K/IQ4_NL；不支持抛 Error{Unsupported}；cols 必须为块元素数整数倍，否则
/// Error{InvalidArgument}）。X[m, cols] 行主 fp32，Y[m, rows] 行主：
/// Y[t*rows + r] = gemv_quant(W row r, X[t])。
/// 每块权重解码一次后复用于 T=8 个连续 token；每 token 的累加器划分与合并式同 gemv_quant，
/// 结果与逐 token gemv_quant 逐位一致（实测；测试同时核对相对误差 <= 1e-6 门）。
void gpu_gemv_quant_multi(const void* W, DType dtype, std::int64_t rows, std::int64_t cols,
                          const float* X, std::int64_t m, float* Y, void* stream = nullptr);

/// 批量 MoE 路由：logits[m, n_experts] 行主 -> sel_expert[m, top_k] int32 与
/// sel_weight[m, top_k] float（行主）。单次 launch，每 token 一个 block；每 token 的语义与
/// gpu_moe_route 逐条一致（sigmoid/softmax 打分、group 约束、top-k、同分 expert 升序 tie-break、
/// renorm）。与 gpu_moe_route 相同：实际写出槽位数 <= top_k（group 过滤可能不足），**未写槽位
/// 不修改**（需要 -1 哨兵时调用方预先 memset/填充）；几何限制相同：m >= 0、n_experts <= 4096、
/// n_group <= 256、n_experts/top_k > 0，否则 Error{InvalidArgument}。m == 0 no-op。
void gpu_moe_route_multi(const float* logits, std::int64_t m, std::int64_t n_experts,
                         std::int64_t top_k, bool sigmoid_score, std::int64_t n_group,
                         std::int64_t topk_group, bool renorm, std::int32_t* sel_expert,
                         float* sel_weight, void* stream = nullptr);

/// 行 gather（多 token）：Y[j*cols + c] = X[idx[j]*cols + c]，j in [0, m)，c in [0, cols)；
/// idx 为 device int32 数组（长度 m），允许重复。**同步校验**：函数把 idx 镜像到 host
/// （stream 有序 cudaMemcpyAsync + cudaStreamSynchronize）并检查 0 <= idx[j] < n_rows，
/// 越界抛 Error{InvalidArgument}（不发射 kernel）；通过后发射异步 kernel。m == 0 no-op
/// （不做校验）；n_rows/cols <= 0 或 m < 0 抛 InvalidArgument。X 不得与 Y 别名。
void gpu_gather_rows_f32(const float* X, std::int64_t n_rows, std::int64_t cols,
                         const int32_t* idx, std::int64_t m, float* Y, void* stream = nullptr);

/// 行加权 scatter-add：Y[idx[j]*cols + c] += scale[j] * X[j*cols + c]（__fmul_rn/__fadd_rn，
/// 同 gpu_add_scaled_dev 口径）。要求**同一调用内 idx 互不重复**（MoE 每专家 segment 天然满足），
/// 因此无需原子操作、写冲突不存在。**同步校验**（同 gather）：把 device idx 镜像到 host，
/// 任一 idx 越出 [0, n_rows) **或出现重复** 抛 Error{InvalidArgument}（不发射 kernel）；
/// 通过后发射异步 kernel。scale 为 device fp32 数组（长度 m）。m == 0 no-op；n_rows/cols <= 0
/// 或 m < 0 抛 InvalidArgument。Y 可与 X 别名（逐元素读后写，但需要 idx 唯一性仍成立）。
void gpu_scatter_add_rows_f32(float* Y, std::int64_t n_rows, std::int64_t cols, const float* X,
                              const int32_t* idx, const float* scale, std::int64_t m,
                              void* stream = nullptr);

/// 行加权累加：Y[j*cols + c] += scale[j] * X[j*cols + c]（__fmul_rn/__fadd_rn）；
/// Y/X [m, cols] 行主，scale [m] device fp32。Y 可与 X 别名。纯异步、无 idx 校验。
/// m == 0 no-op；cols <= 0 或 m < 0 抛 InvalidArgument。
void gpu_add_scaled_rows_f32(float* Y, std::int64_t m, std::int64_t cols, const float* X,
                             const float* scale, void* stream = nullptr);


// ---------------------------------------------------------------------------
// M13-P0（T-24）：设备端 MoE decode（device-route）+ 专家指针表。仅在
// PT10_GPU_DEVICE_ROUTE=1 的 decode（ntok==1）分支由 gpu_forward_fast/tp_fast 调用；
// 默认关闭时下列 API 不被调用，既有路径逐字节不变。
//
// 逐位契约：每 (layer, expert, row) 的 GEMV 点积/归约与 dot_gemv.cu 的 gemv_quant_kernel /
// gemv_f32_kernel 完全同口径（quant_row_dot<Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL> 与
// warp_partial_f32 的逐字复制 + 同一 warp_reduce_sum 树）；gate/up 各自得到 g/u 后按
// glue::silu_mul_kernel 同表达式 `g / (1.0f + expf(-g)) * u` 写 prod；down 每行按槽
// 0..top_k-1 顺序 `acc = __fmaf_rn(y, w_i, acc)`（与 add_scaled_dev 的 FFMA 口径一致），
// shared 按同一式最后加。空槽（sel_expert<0）与不可用表项（ptr_table==0，如 TP 非 owned
// 专家）跳过；routed 槽位顺序与旧逐槽调用完全一致 → 输出逐位相同。
// ---------------------------------------------------------------------------

/// 每 (layer, role) 专家切片元数据（设备数组 [n_layers*3]；role: 0=gate,1=up,2=down）。
struct GpuDevRouteMeta {
  std::uint32_t dtype;       ///< DType 枚举值（F32 或 6 种 quant）
  std::uint32_t rows;        ///< 该角色切片行数（gate/up=exp_w；down=hidden）
  std::uint32_t cols;        ///< 该角色切片列数（gate/up=hidden；down=exp_w）
  std::uint32_t row_bytes;   ///< 每行原始字节
  std::uint32_t slice_bytes; ///< 每专家切片字节
  std::uint32_t class_id;    ///< 单卡 arena 尺寸 class（TP 无意义）
};

/// 单卡 arena 尺寸 class（设备数组；按 slice_bytes 归类，避免槽位浪费）。
struct GpuDevRouteClass {
  std::uint64_t base;        ///< 该类 arena 起始设备地址
  std::uint64_t slot_bytes;  ///< 槽位大小（>= 该类最大 slice_bytes，256B 对齐）
  std::uint32_t nslots;      ///< 槽位数
  std::uint32_t owner_offset;///< 该类槽位在全局 slot_owner[] 的起始下标
};

/// 设备端路由分配（单卡 arena 环）：对 d_expert 的 top_k 槽 × 3 role 检查 state；
/// 未驻留者从对应 class 环分配槽位（驱逐受害者：state 置 0、ptr_table 回退 host_ptr），
/// 写 ptr_table=arena 槽位、route_src=host_ptr、route_dst=arena 槽位；已驻留者
/// route_src/route_dst=0。e<0 跳过；e>=n_experts 置 error_flag。全部在 device 完成。
void gpu_devroute_assign(const std::int32_t* sel_expert, std::int64_t top_k, std::int64_t layer,
                         std::int64_t n_experts, const std::uint64_t* host_ptr,
                         std::uint64_t* ptr_table, unsigned char* state,
                         const GpuDevRouteMeta* meta, const GpuDevRouteClass* classes,
                         std::uint64_t* class_counter, std::uint32_t* slot_owner,
                         std::uint64_t* route_src, std::uint64_t* route_dst,
                         std::int32_t* error_flag, void* stream = nullptr);

/// 设备端切片拷贝：对 route_dst[i]!=0 的条目把 host-mapped 原始字节（route_src）复制到
/// arena 槽位（route_dst）；字节数 = meta[layer*3 + i%3].slice_bytes；每切片
/// blocks_per_slice 个 block 并行（dtype 无关）。
void gpu_devroute_copy(const std::uint64_t* route_src, const std::uint64_t* route_dst,
                       const GpuDevRouteMeta* meta, std::int64_t layer, std::int64_t n_entries,
                       std::int64_t blocks_per_slice, void* stream = nullptr);

/// MoE routed gate/up/silu 融合核：grid=(ceil(exp_w/8), top_k)；每 warp 一行，gate 与 up
/// 两次行点积（逐位同 gemv_quant/gemv_f32），lane0 计算 silu_mul 写 prod[slot*exp_w+row]。
void gpu_devroute_gate_up_silu(const std::int32_t* sel_expert,
                               const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                               std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                               std::int64_t exp_w, const float* x, float* prod,
                               std::int32_t* error_flag = nullptr, void* stream = nullptr);

/// MoE routed down + 槽序累加融合核：grid=ceil(hidden/8)；每 warp 一行，按槽 0..top_k-1
/// 顺序点积并 `acc=__fmaf_rn(y, w_i, acc)`（同 add_scaled_dev）；add_shared_now 时最后
/// `acc=__fmaf_rn(sh[row], sgate[0], acc)`；写 out[row]（替代 zero_fill + down gemv +
/// n×add_scaled + 可选 shared add）。
void gpu_devroute_down_accum(const std::int32_t* sel_expert, const float* sel_weight,
                             const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                             std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                             std::int64_t exp_w, std::int64_t hidden, const float* prod,
                             float* out, int add_shared_now, const float* sh,
                             const float* sgate, void* stream = nullptr);

/// M16-3a：小批次（1 <= ntok <= 8）HC Q8_0 直读批核（每块权重仅从显存读 1 次，逐位同单 token 版）。
void gpu_hc_read_q8_batch(const float* const* stacks_dev, const float* norm, const void* up_q8,
                          const void* down_q8, const void* inject_q8, std::int64_t streams,
                          std::int64_t hidden, std::int64_t lowrank, float offset, float eps,
                          std::int64_t ntok, float* mixed_b, float* xn_b, float* lo_b,
                          float* inject_b, void* stream = nullptr);

/// M16-3a：小批次（ntok >= 1）设备端路由 gate/up/silu 批核（grid.z = ntok，1 次发射覆盖整批）。
void gpu_devroute_gate_up_silu_batch(const std::int32_t* sel_expert,
                                     const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                                     std::int64_t layer, std::int64_t n_experts,
                                     std::int64_t top_k, std::int64_t exp_w, std::int64_t hidden,
                                     std::int64_t ntok, const float* x_b, float* prod_b,
                                     std::int32_t* error_flag = nullptr, void* stream = nullptr);

/// M16-3a：小批次（ntok >= 1）设备端路由 down + 累加批核（grid.y = ntok，1 次发射覆盖整批）。
void gpu_devroute_down_accum_batch(const std::int32_t* sel_expert, const float* sel_weight,
                                   const std::uint64_t* ptr_table, const GpuDevRouteMeta* meta,
                                   std::int64_t layer, std::int64_t n_experts, std::int64_t top_k,
                                   std::int64_t exp_w, std::int64_t hidden, std::int64_t ntok,
                                   const float* prod_b, float* out_b, int add_shared_now,
                                   const float* sh_b, const float* sgate_b, void* stream = nullptr);

}  // namespace pt10::kernels