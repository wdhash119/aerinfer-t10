// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/poly/fdec_int8tc_sm75.{cu,hpp} @ a8dc9f388181be32e863747226e333b640d8c99a
//
// sm_75 (Turing) 原生 mma.sync.aligned.m8n8k16.{s8,u8}.s8.s32 + ldmatrix 的 Q8_0 Flash-Decode。
// head_dim ∈ {64, 128, 256}，gqa_ratio ∈ {1, 2, 4, 8}；接口适配 pt10::kernels（KvQ8 / Likeliest）。
// T10 支持 IMMA.8816（m8n8k16），不支持 m16n8k16/32（sm_80+）与 bf16 Tensor Core。
// w-kernel 移植修正：1tile kernel Phase 3 的 l_loc 归约原用 full-mask __shfl_xor_sync，在 m_new<=-1e30f
// 的 lane-group（如 nq = M*G < 8 时的空行）会 warp 分歧死锁；已改用 __activemask()（见 .cu 行内注释）。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::kernels {

struct KvQ8;

/// 运行时/设备可用性（仅 sm_75 且 STRATA_FDEC_INT8TC != 0）。
bool fdec_int8tc_available();

/// 稠密 Q8_0 Flash-Decode，M=n ∈ [1, 8]，dim ∈ {64, 128, 256}，gqa ∈ {1, 2, 4, 8}。
/// 几何或 scratch 不足时返回 false 且不启动内核。
bool fdec_q8_int8tc_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, std::int64_t pos, int n, const long long* at,
                         int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch,
                         std::size_t scratch_floats, void* stream, bool whole = false, float* ml_out = nullptr,
                         int ring = 0, void* q8_out = nullptr, const float* gate_qg = nullptr);

/// QSA 稀疏 Q8_0 Flash-Decode，rows ∈ [1, 16]，dim ∈ {64, 128, 256}，gqa ∈ {1, 2, 4, 8}。
bool fdec_qsa_q8_int8tc_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, const int32_t* sel_ids, int sel_cap,
                             const int32_t* sel_count, float* out, float* scratch, std::size_t scratch_floats,
                             int dim, int n_head, int kv_heads, int rows, float scale, int ring, void* stream,
                             std::int64_t pos = 0, const long long* at = nullptr, int hot_margin = 16,
                             void* q8_out = nullptr, const float* gate_qg = nullptr);

}  // namespace pt10::kernels
