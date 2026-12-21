// SPDX-License-Identifier: Apache-2.0
// KV 每 token 字节预算（私有头，owner: w-kvple）+ rk4v4/rk8v4/sealkv 码表与工厂。
//
// 口径来源（.context/tuning-2026-12/10-rk4v4-ppl.md §145 与 04-bottlenecks-levers.md §82）：
//   目标模型 Qwen4ExpMoE：40 层中 10 层全注意力；每层 K/V 各 512 值（n_kv_heads=2 ×
//   head_dim=256），另有每层索引器 K 128 值 × F16 = 256 B/token，不随 KV 位宽缩小。
//   - rk4v4：K 4 bit/值 + G64 FP16 尺度 = 272 B/layer；V 4 bit/值 + G32 FP16 尺度 = 288 B/layer；
//            纯 KV = 560 B/layer，+ 索引器 256 B = 816 B/layer；×10 层 = 8,160 B/token。
//   - rk8v4：K 8 bit/值 + G64 FP16 尺度 = 528 B/layer；V 同 rk4v4 = 288 B/layer；
//            纯 KV = 816 B/layer，+ 索引器 256 B = 1,072 B/layer；×10 层 = 10,720 B/token。
//   - sealkv：K G64 INT8 + G64 FP16 尺度 + 每 token 顶部异常通道索引与 FP16 残差保护；
//             V G32 INT4 + FP16 尺度；索引器 K F16。
//   - 比值 8,160 / 10,720 = 0.7612（与 NInfer 实测 rk4v4/rk8v4 = 0.7612× 一致）。
//
// 公共头 include/pt10/kv.hpp 的 KvFormat 保持冻结不修改；
// rk8v4 / sealkv 通过本文件私有工厂提供，并通过 CLI `--kv-dtype` / `PT10_KV_DTYPE` 选择。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "pt10/kv.hpp"

namespace pt10::kv {

/// 逻辑列拆分：K 列、V 列（value_from_key 时为 0）、索引器 K 列。
struct KvColumns {
  std::uint32_t k_cols = 0;
  std::uint32_t v_cols = 0;
  std::uint32_t idx_cols = 0;
  std::uint32_t total_cols() const noexcept { return k_cols + v_cols + idx_cols; }
};

inline KvColumns kv_columns(const LayerGeom& g) noexcept {
  KvColumns c;
  c.k_cols = g.n_kv_heads * g.head_dim;
  c.v_cols = g.value_from_key ? 0u : c.k_cols;
  c.idx_cols = g.indexer_present ? g.indexer_dim : 0u;
  return c;
}

inline std::size_t ceil_div(std::size_t a, std::size_t b) noexcept {
  return b == 0 ? 0 : (a + b - 1) / b;
}

/// rk4v4 纯 KV 分量：K = 4 bit/值 + 每 64 值一个 FP16 尺度（4.25 bit/值）；
/// V = 4 bit/值 + 每 32 值一个 FP16 尺度（4.5 bit/值）。
/// 索引器 K 不随 KV 位宽缩小，固定 F16（每层 indexer_dim × 2 B）。
inline std::size_t rk4v4_k_bytes(std::uint32_t cols) noexcept {
  return ceil_div(cols, 2) + ceil_div(cols, 64) * 2;
}
inline std::size_t rk4v4_v_bytes(std::uint32_t cols) noexcept {
  return ceil_div(cols, 2) + ceil_div(cols, 32) * 2;
}
inline std::size_t rk4v4_indexer_bytes(std::uint32_t cols) noexcept {
  return static_cast<std::size_t>(cols) * 2;
}

/// rk8v4 纯 KV 分量：K = 8 bit/值 + 每 64 值一个 FP16 尺度。
inline std::size_t rk8v4_k_bytes(std::uint32_t cols) noexcept {
  return static_cast<std::size_t>(cols) + ceil_div(cols, 64) * 2;
}

/// rk8v4 口径预算：目标模型标准几何 → 1,072 B/layer，×10 层 = 10,720 B/token。
std::size_t bytes_per_token_rk8v4(const LayerGeom& g);

/// sealkv 异常通道保护数量（按 K 向量维度每 64 维保留 1 个 top-magnitude FP16 残差槽，至少 4 个）。
inline std::size_t sealkv_outlier_slots(std::uint32_t k_cols) noexcept {
  if (k_cols == 0) return 0;
  const std::size_t s = ceil_div(k_cols, 64);
  return s < 4 ? 4 : (s > k_cols ? k_cols : s);
}

/// sealkv 字节预算：rk8v4 主体 + 每槽 {uint16 idx, fp16 val}（4 B/槽）。
std::size_t bytes_per_token_sealkv(const LayerGeom& g);

/// Q8_0 口径：32 值/块，每块 34 B（2 B FP16 scale + 32 B int8），索引器 F16。
inline std::size_t q8_0_kv_bytes(std::uint32_t cols) noexcept {
  return ceil_div(cols, 32) * 34;
}

/// rk4v4 Lloyd-Max 16 档对称码表（单位 = 64 值分组 RMS）与判定阈值。
/// （8 正幅值 + 符号位）。
inline constexpr float kRk4V4ReconMag[8] = {
    0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f};
inline constexpr float kRk4V4Threshold[7] = {
    0.25825f, 0.52245f, 0.79960f, 1.09930f, 1.43715f, 1.84355f, 2.40080f};
/// 4-bit 索引查表展开成对称 INT8 码（±{6,18,31,44,58,75,96,127}），供 INT8 QK 核复用。
inline constexpr std::int8_t kRk4V4Int8Mag[8] = {6, 18, 31, 44, 58, 75, 96, 127};

/// 归一化 Sylvester Hadamard 旋转（1/sqrt(n)，n 为 2 的幂）。
void hadamard_normalized(float* x, std::size_t n, std::vector<float>& scratch);

/// 私有工厂：创建 rk8v4 / sealkv 编解码器，或按 CLI 名称创建任意受支持 codec。
std::unique_ptr<KvCodec> create_rk8v4_codec();
std::unique_ptr<KvCodec> create_sealkv_codec();
/// 支持名称（大小写不敏感）：f16/fp16, f32/fp32, int8/q8/q8_0, rk8v4, rk4v4, sealkv。
std::unique_ptr<KvCodec> create_kv_codec_by_name(std::string_view name);

}  // namespace pt10::kv
