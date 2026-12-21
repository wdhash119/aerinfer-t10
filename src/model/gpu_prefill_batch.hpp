// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_prefill_batch.hpp — M9-1（T-48）单卡预填批处理内核接口。
//
// 把 HC read/write、GDN 与 FullAttn 的逐 token 阶段按「跨 token 批处理 + 权重跨 token 复用」
// 重新实现，每个 (token, 行/流) 的算术与归约顺序精确复现既有单 token kernel（256 线程树归约
// 等价映射到 32 lane warp 的 8 段局部部分和 + 5 级 shuffle 树），结果逐位一致。
// 仅被 src/model/gpu_forward_fast.cu 的批处理路径调用；缓冲由调用方（ppool_）提供。
#ifndef PT10_MODEL_GPU_PREFILL_BATCH_HPP
#define PT10_MODEL_GPU_PREFILL_BATCH_HPP

#include <cstddef>
#include <cstdint>

namespace pt10::model::prefill {

/// 批 HC read：对 ntok 个 token 的 stack 指针（stacks_dev 为 device 端 float* 数组，长度 ntok）
/// 顺序执行 xn → 融合(lo+inject) → 融合(gate+mixed) 三个批处理 kernel（M11-3 起不再物化
/// gate 中间张量；接口移除 gate 缓冲参数）。
/// 输出布局：mixed/xn [ntok, width]（width=streams*hidden），lo [ntok, lowrank]，
/// inject_out [ntok, streams]。算术与 kernels::gpu_hc_read_with_scratch 逐位一致。
/// down 为 [lowrank+streams, width] 连续权重（前 lowrank 行产 lo，后 streams 行对应
/// inject_rows）；inject_rows/inject_out 均为空时跳过 inject。
void hc_read_batch(const float* const* stacks_dev, const float* norm, const float* up,
                   const float* down, const float* inject_rows, long long streams, long long hidden,
                   long long lowrank, float offset, float eps, long long ntok, float* mixed,
                   float* xn, float* lo, float* inject_out, void* stream);

/// 批 HC write：对每个 token 的 stack[c,d] += y[t,d]*inject[t,c]（与 kernels::gpu_hc_write 同表达式）。
void hc_write_batch(const float* const* stacks_dev, const float* y, const float* inject,
                    long long streams, long long hidden, long long ntok, void* stream);

/// 批 GDN conv1d+SiLU 与历史移位（逐 token 顺序语义；hist 原地更新，最终与旧路径逐位相同）。
/// qkvz 布局 [ntok, qkvz_stride]（前 conv_ch 列有效）；conv_out [ntok, conv_out_stride]。
void gdn_conv_silu_batch(const float* qkvz, long long qkvz_stride, float* hist, const float* w,
                         const float* bias, long long conv_ch, long long K, long long ntok,
                         float* conv_out, long long conv_out_stride, void* stream);

/// 批 GDN 门控：ba [ntok, 2*v_heads] → alpha/beta [ntok, v_heads]。
void gdn_gate_batch(const float* ba, const float* a_log, const float* dt_bias, long long v_heads,
                    long long ntok, float* alpha_out, float* beta_out, void* stream);

/// 批 L2 norm（原地）：对每个 token 的 base+t*token_stride+offset 起 rows 行 cols 列做归一化。
void l2norm_scaled_batch(float* base, long long token_stride, long long offset, long long rows,
                         long long cols, float eps, float scale, long long ntok, void* stream);

/// 批 expand_heads：src[t, src_offset + src_heads*hd] → dst[t, dst_heads*hd]（GQA 复制）。
void expand_heads_batch(const float* src, long long token_stride, long long src_offset,
                        long long src_heads, long long dst_heads, long long head_dim,
                        long long ntok, float* dst, void* stream);

/// 批 GDN 状态递推（逐 token 顺序；原地更新 ssm，输出 out[t, v_heads, hd_v]）。
/// M11-4：q/k 直接按 group=v_heads/k_heads 索引（hk=hv/group），等价于旧 expand_heads 物化；
/// 逐位一致。
void gdn_state_step_batch(const float* q, const float* k, const float* v, long long v_offset,
                          long long q_stride, long long k_stride, long long v_stride,
                          long long k_heads, const float* alpha, const float* beta, float* ssm,
                          long long v_heads, long long hd_v, long long hd_k, long long ntok,
                          float* out, long long out_stride, void* stream);

/// 批 GDN 输出 gated RMSNorm：v_out/z → y。
void gdn_out_norm_batch(const float* v_out, long long v_stride, const float* z, long long z_offset,
                        long long z_stride, const float* ssm_norm, long long v_heads,
                        long long hd_v, float eps, long long ntok, float* y, long long y_stride,
                        void* stream);

/// 批 RMSNorm：x/y 可按 token/行 stride 指定（支持原地 x==y，如 K/V、indexer q/k）。
void rmsnorm_batch(const float* x, long long x_stride, const float* weight, long long rows,
                   long long cols, float eps, long long ntok, float* y, long long y_stride,
                   void* stream);

/// 批 partial RoPE（split-half NeoX）：每 token 位置 pos_base+t，逐 token/head 与旧 kernel
/// 同表达式（powf/cosf/sinf 同顺序）。
void rope_batch(float* base, long long token_stride, long long rows_per_token, long long head_dim,
                long long rotary_dim, float theta, long long pos_base, long long ntok,
                void* stream);

/// 批 interleaved 3D M-RoPE（Qwen3-VL / Qwen4exp，sections=[T,H,W] 如 [11,11,10]）。
/// pos_thw_dev: 设备端 [ntok, 3] int32 (t, h, w)；当 t==h==w 时与 rope_batch 等价。
void mrope_batch(float* base, long long token_stride, long long rows_per_token, long long head_dim,
                 long long rotary_dim, float theta, const std::int32_t* pos_thw_dev,
                 int sec_h, int sec_w, long long ntok, void* stream);

/// 批 deinterleave qgate：src [ntok, 2*q_dim] → q/gate [ntok, q_dim]（q_dim=heads*head_dim）。

/// M10-1（T-55）：无 host 校验的行 gather（设备 kernel）：Y[j, c] = X[idx[j], c]，
/// j ∈ [0, m), c ∈ [0, cols)。结果与 kernels::gpu_gather_rows_f32 逐位相同，但**不做**
/// idx 的 D2H 镜像/范围校验/stream 同步 —— 调用方必须保证 idx[j] ∈ [0, n_rows) 且 m >= 0
/// （moe_batch_step 中 idx 由 host 侧按 token 升序构造并保证 t ∈ [0, ntok)）。
void gather_rows_f32_unchecked(const float* x, long long n_rows, long long cols,
                               const std::int32_t* idx, long long m, float* y, void* stream);
/// M28：融合行 gather + FP32->FP16（直接输出 __half* y_f16，跳过 FP32 中间缓冲与 f32_to_f16）。
void gather_rows_f32_to_f16_unchecked(const float* x, long long n_rows, long long cols,
                                      const std::int32_t* idx, long long m, void* y_f16,
                                      void* stream);
/// M28：融合 SwiGLU silu(g)*u + 限幅 [-65504, 65504] FP16 输出（供 MoE down_proj TC GEMM）。
void silu_mul_to_f16_clamped(const float* g, const float* u, std::size_t n, void* y_f16,
                             void* stream);
void deinterleave_qgate_batch(const float* src, long long src_stride, float* q, float* gate,
                              long long q_stride, long long heads, long long head_dim,
                              long long ntok, void* stream);

/// M18-1：cuBLAS 预填 GEMM（行主 Y[m, rows] = X[m, cols] * W[rows, cols]^T）。
/// use_fp16=false 走 FP32 cublasSgemm；use_fp16=true 走 FP16 Tensor Core + FP32 累加。
void cublas_gemm_nt(const float* w_f32, std::int64_t rows, std::int64_t cols, const float* x_f32,
                    std::int64_t m, float* y_f32, bool use_fp16, void* stream);

/// M18-1：返回当前设备可复用的 F32 临时显存（用于量化权重整块反量化后喂 cublas_gemm_nt）。
float* cublas_f32_scratch(std::size_t n_floats);

/// M19-1：返回当前设备可复用的 F16 临时显存（__half*，供 dequant_row_f16 直出后喂 cublas_gemm_nt_wf16）。
void* cublas_f16_scratch(std::size_t n_halfs);

/// M19-1：权重已为 FP16（__half*）时的 cuBLAS Tensor Core GEMM（仅转换 x_f32 -> x_f16）。
void cublas_gemm_nt_wf16(const void* w_f16, std::int64_t rows, std::int64_t cols,
                         const float* x_f32, std::int64_t m, float* y_f32, void* stream);

/// M28：将 x_f32 一次性转为 FP16 存入当前设备可复用 x_f16 缓冲并返回指针（供多投影共享）。
const void* cublas_prepare_x_f16(const float* x_f32, std::size_t n_floats, void* stream);

/// M28：权重与输入均已为 FP16（__half*）时的 cuBLAS Tensor Core GEMM（零 f32_to_f16 转换）。
void cublas_gemm_nt_wf16_xf16(const void* w_f16, std::int64_t rows, std::int64_t cols,
                              const void* x_f16, std::int64_t m, float* y_f32, void* stream);

/// M28：权重为 FP32、输入已为 FP16（__half*）时的 cuBLAS Tensor Core GEMM（仅转换 w_f32）。
void cublas_gemm_nt_wf32_xf16(const float* w_f32, std::int64_t rows, std::int64_t cols,
                              const void* x_f16, std::int64_t m, float* y_f32, void* stream);

/// M18-1：cuBLAS 加速的预填批量 HC read（ntok >= 32）。
/// 与 hc_read_batch 同签名/语义，内部用 cublas_gemm_nt 替代 lo+inject 与 gate 标量 GEMM，
/// 并按 512-token 分块限制 gate_raw 临时显存（<= 16 MiB）。
void hc_read_batch_cublas(const float* const* stacks_dev, const float* norm, const float* up,
                          const float* down, const float* inject_rows, long long streams,
                          long long hidden, long long lowrank, float offset, float eps,
                          long long ntok, float* mixed, float* xn, float* lo, float* inject_out,
                          bool use_fp16, void* stream);

}  // namespace pt10::model::prefill

#endif  // PT10_MODEL_GPU_PREFILL_BATCH_HPP
