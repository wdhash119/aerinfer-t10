// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_glue.hpp — M3-1 私有 glue kernel 声明（仅 src/model 内部使用）。
//
// 背景：GPU 驻留前向管线需要的少量逐元素/小重排算子，现有 src/kernels/gpu_ops.hpp 未覆盖。
// 为不改 src/kernels/**（worker-kernel 归属），这些算子先以 src/model 私有实现落地（本仓库
// Apache-2.0，自写；语义逐条对齐 src/model/ops.cpp / model.cpp 与 src/kernels/gpu_ops.cu）。
// 若 worker-kernel 后续提供公共版，可无痛替换。全部 fp32 行主序、默认流（stream=nullptr/0）、
// 不做 fast-math 特化；输入输出指针由调用方保证在 device 上。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::model::glue {

/// y[i] = silu(gate[i]) * up[i]（SwiGLU 乘积）。CPU 参考：model.cpp
/// `model::silu_cpu(ga) * ua`；silu_cpu = x * sigmoid_cpu(x)。
void silu_mul(const float* gate, const float* up, float* y, std::int64_t n, void* stream = nullptr);

/// y[i] += scale_dev[0] * x[i]（MoE 专家加权累加 / shared expert 合并）。scale 放在 device
/// 上，避免为取 1 个 float 做 D2H 同步（gpu_moe_route 的输出 sel_weight 本身就是 device 数组）。
void add_scaled_dev(float* y, const float* x, const float* scale_dev, std::int64_t n,
                    void* stream = nullptr);

/// y[i] = 0（MoE 输出累加前的清零）。
void zero_fill(float* y, std::int64_t n, void* stream = nullptr);

/// FullAttn qgate 解交错：src 布局 [heads, 2*head_dim]（每 head 前半 q、后半 gate）→
/// q[heads, head_dim] 与 gate[heads, head_dim]（与 model.cpp/full_attn 的 q_raw/gate 抽取
/// 同构）。
void deinterleave_qgate(const float* src, float* q, float* gate, std::int64_t heads,
                        std::int64_t head_dim, void* stream = nullptr);

/// 头复制：src [src_heads, head_dim] → dst [dst_heads, head_dim]，dst[h] = src[h / group]，
/// group = dst_heads / src_heads（GDN 的 k_heads→v_heads，gdn_group = v_heads/k_heads）。
void expand_heads(const float* src, float* dst, std::int64_t src_heads, std::int64_t dst_heads,
                  std::int64_t head_dim, void* stream = nullptr);

/// BF16/F16 → F32 逐元素转换（indexer q_proj/k_proj 在真实 bundle 里是 BF16）。
void cast_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n,
                      void* stream = nullptr);
void cast_f16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream = nullptr);

/// GDN depthwise causal conv1d + fused SiLU（device 驻留布局，替代原 [ch,hist+1,conv_ch] 的
/// 1 GB 中间缓冲路径）：
///   cur[conv_ch]              当前 token 的 qkvz 前 conv_ch 通道
///   hist[(K-1)*conv_ch]       历史步（最旧在前，j=0..K-2）；本函数只读
///   w[conv_ch, K]             conv_w 行主（每通道 K 个 tap，最旧→最新；真实 bundle 为
///                             ssm_conv1d.weight F32 [K, conv_ch]，2D 视图即 [conv_ch, K]）
///   bias[conv_ch]（可 null）
///   y[conv_ch]                y[c] = silu(bias[c] + Σ_{j=0..K-1} w[c*K+j] * (j<K-1 ? hist[j*conv_ch+c] : cur[c]))
/// 语义对齐 model.cpp gdn_step 的 conv 段（与旧 gpu_causal_conv1d_silu 的对角线取值等价）。
void gdn_conv1d_silu(const float* cur, const float* hist, const float* w, const float* bias,
                     std::int64_t conv_ch, std::int64_t K, float* y, void* stream = nullptr);

/// GDN 历史更新（原地左移）：hist[j*conv_ch+c] = (j < K-2) ? hist[(j+1)*conv_ch+c] : cur[c]。
/// 与 model.cpp `std::move(begin+conv_ch, end, begin); copy(cur, begin)` 同构。
void gdn_hist_shift(float* hist, const float* cur, std::int64_t conv_ch, std::int64_t K,
                    void* stream = nullptr);

/// 行广播：dst[r*n + i] = row[i]，r ∈ [0, reps)（embedding 行 → HC 残差流初始化）。
void broadcast_row(const float* row, float* dst, std::int64_t reps, std::int64_t n,
                   void* stream = nullptr);

/// M8-5（T-44）slot-major 专家输出写出：out[row_idx[j]*cols + c] = x[j*cols + c]，
/// j ∈ [0, m)，c ∈ [0, cols)。x 为该专家批量 down GEMV 的输出 [m, cols]，row_idx 为
/// device int32 槽位行号（host 侧由 (slot, token) 唯一构造并保证范围，不做 D2H 校验/同步）。
void scatter_store_rows(const float* x, float* out, const std::int32_t* row_idx,
                        std::int64_t m, std::int64_t cols, void* stream = nullptr);

/// M8-5（T-44）逐行加权累加，**与旧 add_scaled_dev_kernel 同 FFMA 口径**：
///   y[t*cols + c] = fmaf(scale_rows[t], x[t*cols + c], y[t*cols + c])
/// （glue::add_scaled_dev 在 -fmad=true 下编译为 FFMA；src/kernels 的
/// gpu_add_scaled_rows_f32 用 __fmul_rn/__fadd_rn 不收缩，逐位对拍会差 1 ULP）。
/// 用于批处理 slot 顺序 combine 与 shared expert 累加，使 batch == 旧逐 token 逐位一致。
void add_scaled_rows_dev(float* y, const float* x, const float* scale_rows, std::int64_t m,
                         std::int64_t cols, void* stream = nullptr);

/// M29：单遍融合多槽位（k=0..top_k-1）加权累加，float4 向量化并保持与逐 slot 调用
/// `add_scaled_rows_dev` 完全相同的升序 fmaf 口径，将 `y` 的读写从 top_k 次压降至 1 次。
void add_scaled_slots_dev(float* y, const float* yslot, const float* wslot, std::int64_t top_k,
                          std::int64_t m, std::int64_t cols, void* stream = nullptr);

}  // namespace pt10::model::glue
