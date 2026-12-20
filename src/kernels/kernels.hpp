// SPDX-License-Identifier: Apache-2.0
// prototype-t10 内核层伞头：本域自有内核声明 + 移植内核的公共类型（后者在别处）。
// 移植来的声明在各自 hpp 里（fdec_int8tc_sm75.hpp / fattn_q8_sm75.hpp / lmhead_prune_sm75.hpp），
// 本头在末尾 include 它们；shale 移植的 KvQ8 / Likeliest（MIT）在同目录 shale_types.hpp，
// 本头 include 它，消费者无需改 include。
#pragma once

#include <cstddef>
#include <cstdint>

#include "pt10/types.hpp"
#include "shale_types.hpp"

namespace pt10::kernels {

// ---------------------------------------------------------------------------
// 自写：点积与解码 GEMV（B=1 decode 主力路径，直接读 GGUF 块，不 repack）。
// 权重块布局与 GGUF 一致（block_q8_0=34B/32 值、block_q4_0=18B/32、block_q4_K=144B/256、
// block_q5_K=176B/256、block_q6_K=210B/256）；cols 必须是块元素数的整数倍，否则 Error{InvalidArgument}。
// ---------------------------------------------------------------------------

/// out = a·b（fp32）。
void dot_f32(const float* a, const float* b, std::int64_t n, float* out, void* stream = nullptr);

/// y[i] = Σ_j w[i*cols + j] * x[j]（fp32，行主权重）。
void gemv_f32(const float* w, const float* x, std::int64_t rows, std::int64_t cols, float* y,
              void* stream = nullptr);

/// 量化 GEMV：权重按 GGUF 块直读，x 为 fp32。dtype ∈ {Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL}。
void gemv_quant(const void* w, DType dtype, std::int64_t rows, std::int64_t cols, const float* x, float* y,
                void* stream = nullptr);

/// 整块反量化成 fp32（n 个元素，dtype ∈ {Q8_0,Q4_0,Q4_K,Q5_K,Q6_K,IQ4_NL}），供 CPU/GPU 逐位对拍。
void dequant_row(const void* w, DType dtype, std::int64_t n, float* out, void* stream = nullptr);

/// M19-1：整块直接反量化成 fp16（out_f16 为 __half*，跳过 F32 中间缓冲与 f32_to_f16 转换）。
void dequant_row_f16(const void* w, DType dtype, std::int64_t n, void* out_f16,
                     void* stream = nullptr);

/// 该 dtype 每块字节数（GGUF 原生）；不支持返回 0。
std::size_t gemv_block_bytes(DType dtype);
/// 该 dtype 每块元素数；不支持返回 0。
std::int64_t gemv_block_elements(DType dtype);

// ---------------------------------------------------------------------------
// 自写（照配方重写）：MMQ 路线 — 激活先量化成 Q8_1 块（llama.cpp block_q8_1 布局：
// half2(d, sum) + 32×int8 = 36B/32 值），再对 M 行激活做多行 GEMV（dp4a，int32 精确点积，
// fp 缩放）。配方来源：shale engine/src/poly/mmq.cu + vendored llama.cpp ggml-cuda
// mmq-vec-dot.cuh 的 dp4a 路径（MIT）；本文件不复制其模板机器，是照配方重写。
// ---------------------------------------------------------------------------

/// x（rows × cols fp32，行主）量化为 Q8_1 块图；xq 容量见 mmq_q8_1_bytes。
void mmq_quantize_q8_1(const float* x, void* xq, std::int64_t cols, std::int64_t rows, void* stream = nullptr);
/// rows 行 Q8_1 块图字节数（含 128 块尾部余量，对齐 llama 的 pad512 习惯的简化版）。
std::size_t mmq_q8_1_bytes(std::int64_t cols, std::int64_t rows);

/// y[m*w_rows + i] = Σ_j W[i, j] * Xq[m, j]；W 为 GGUF 块直读（同 gemv_quant 的 dtype 集合），
/// Xq 为 mmq_quantize_q8_1 的产物（rows 行）。m ∈ [1, 8]。
void mmvq(const void* w, DType dtype, std::int64_t w_rows, std::int64_t w_cols, const void* xq,
          std::int64_t m, float* y, void* stream = nullptr);

/// M13-TrackB（T-25）：decode 单行激活量化（cols/32 个 Q8_1 块，逐位同 mmq_quantize_q8_1
/// 每块算术；不做尾部清零，容量只需 mmvq_xq_bytes(cols)，无 128 块 pad）。
std::size_t mmvq_xq_bytes(std::int64_t cols);
void mmvq_quantize_x(const float* x, void* xq, std::int64_t cols, void* stream = nullptr);

/// M13-TrackB（T-25）：decode m=1 fused DP4A GEMV（单 kernel 内先把 x 量化到共享 Q8_1 再走
/// mmvq_row_* 同序累加；与 mmvq(同一 xq, m=1) 逐位一致，不增加额外量化 launch）。
void mmvq_fused(const void* w, DType dtype, std::int64_t w_rows, std::int64_t w_cols, const float* x,
                float* y, void* stream = nullptr);

/// M13-TrackB（T-25）：sm_75 Tensor Core 量化 GEMM（Q8_0 权重 + Q8_1 激活，IMMA m8n8k16
/// s8s8；默认关闭，PT10_TC_GEMM=1 时由 model 分发函数调用）。有损路径（激活 int8 量化），
/// 不参与默认逐位黄金口径。xq_scratch 容量 mmq_q8_1_bytes(cols, m)（内部先用
/// mmq_quantize_q8_1 量化 X[m, cols] 行主）。y[t*rows + i]，cols 为 32 的倍数。
std::size_t tc_q8_gemm_xq_bytes(std::int64_t cols, std::int64_t m);
void tc_q8_gemm_q8_0(const void* w, std::int64_t rows, std::int64_t cols, const float* x,
                     void* xq_scratch, std::int64_t m, float* y, void* stream = nullptr);
/// M13-TrackB（T-25）：双路 Q8_1 激活（hi+lo，默认 TC 精度模式）：x ≈ q1*d1 + q2*d2，hi 块逐位同
/// mmq_quantize_q8_1；权重仍 Q8_0 直读 IMMA；scratch 容量 tc_q8_gemm_xq_bytes_dual(cols, m)。
std::size_t tc_q8_gemm_xq_bytes_dual(std::int64_t cols, std::int64_t m);
void tc_q8_gemm_q8_0_dual(const void* w, std::int64_t rows, std::int64_t cols, const float* x,
                          void* xq_scratch, std::int64_t m, float* y, void* stream = nullptr);

}  // namespace pt10::kernels

// 移植内核的声明（各自 hpp 内含 provenance 与契约注释）。
#include "fattn_q8_sm75.hpp"
#include "fdec_int8tc_sm75.hpp"
#include "lmhead_prune_sm75.hpp"