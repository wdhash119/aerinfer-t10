// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/poly/fattn_q8_sm75.{cu,hpp} @ a8dc9f388181be32e863747226e333b640d8c99a
//
// sm_75 (Turing) mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 融合 Q8_0 FlashAttention。
// 移植范围与改写边界（见 docs/CONTRACTS.md 四）：
//   - dim == 128 的稠密路径：移植自 shale（MIT）。
//   - dim == 256：shale 的 fattn_q8_sm75 只保证 head-dim 128 的稠密路径；d256 为**照配方重写**
//     （自写 Apache-2.0，见 fattn_q8_d256.cu），不复用 shale 代码，单独声明。
//   - dim == 64：v0 标 Unsupported（返回 false）。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::kernels {

struct KvQ8;

/// 仅 sm_75。
bool fattn_q8_sm75_available();

/// 稠密 Q8_0 FlashAttention：dim=128 走移植路径，dim=256 走自写 d256 重写路径；d256 之外的其它 dim 返回 false。
/// `n` 个 query 行（起始逻辑位置 pos）对 keys [0, pos+n) 做因果（或 whole 全注意力）。
bool fattn_q8_dense_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, std::int64_t pos, int n, float* out, int dim,
                         int n_head, int kv_heads, float scale, void* stream, bool whole = false,
                         float* ml_out = nullptr, int ring = 0);

/// 自写 d256 重写内核的显式入口（与移植的 d128 路径分离，便于 provenance 审计）。
bool fattn_q8_dense_d256_rewritten(const float* q, KvQ8 kq8, KvQ8 vq8, std::int64_t pos, int n, float* out,
                                   int dim, int n_head, int kv_heads, float scale, void* stream, bool whole = false,
                                   float* ml_out = nullptr, int ring = 0);

/// QSA 稀疏路径 v0 未移植（返回 false）。
bool fattn_q8_qsa_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, const int32_t* sel_ids, int sel_cap,
                       const int32_t* sel_count, float* out, int dim, int n_head, int kv_heads, int rows,
                       float scale, int ring, void* stream, std::int64_t pos = 0, const long long* at = nullptr,
                       int hot_margin = 16, float* scratch_buf = nullptr, std::size_t scratch_floats = 0);

}  // namespace pt10::kernels
