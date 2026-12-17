// SPDX-License-Identifier: Apache-2.0
// KV 每 token 字节预算（私有头，owner: w-kvple）+ rk4v4 码表常量接入点。
//
// 口径来源（.context/tuning-2026-12/10-rk4v4-ppl.md §145 与 04-bottlenecks-levers.md §82）：
//   目标模型 Qwen4ExpMoE：40 层中 10 层全注意力；每层 K/V 各 512 值（n_kv_heads=2 ×
//   head_dim=256），另有每层索引器 K 128 值 × F16 = 256 B/token，不随 KV 位宽缩小。
//   - rk4v4：K 4 bit/值 + G64 FP16 尺度 = 272 B/layer；V 4 bit/值 + G32 FP16 尺度 = 288 B/layer；
//            纯 KV = 560 B/layer，+ 索引器 256 B = 816 B/layer；×10 层 = 8,160 B/token。
//   - rk8v4：K 8 bit/值 + G64 FP16 尺度 = 528 B/layer；V 同 rk4v4 = 288 B/layer；
//            纯 KV = 816 B/layer，+ 索引器 256 B = 1,072 B/layer；×10 层 = 10,720 B/token。
//   - 比值 8,160 / 10,720 = 0.7612（与 NInfer 实测 rk4v4/rk8v4 = 0.7612× 一致）。
//
// 公共头 include/pt10/kv.hpp 的 KvFormat 没有 RK8V4 枚举，协调器裁决（2026-12-17）：
//   不修改冻结头；rk8v4 口径用本文件的私有预算函数 bytes_per_token_rk8v4(g) 保留，
//   供测试对齐 NInfer 实测校验点（10,720 B/token）。
//   v1 落地 rk4v4 时，若需要统一枚举，届时再发 decision_needed 讨论是否把 RK8V4 加进 KvFormat。
#pragma once

#include <cstddef>
#include <cstdint>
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
  return cols / 2 + ceil_div(cols, 64) * 2;
}
inline std::size_t rk4v4_v_bytes(std::uint32_t cols) noexcept {
  return cols / 2 + ceil_div(cols, 32) * 2;
}
inline std::size_t rk4v4_indexer_bytes(std::uint32_t cols) noexcept {
  return static_cast<std::size_t>(cols) * 2;
}

/// rk8v4 口径预算（私有校验点；公共头无 RK8V4 枚举，见文件头注释）。
/// 目标模型标准几何（n_kv_heads=2, head_dim=256, value_from_key=false,
/// indexer_present=true, indexer_dim=128）→ 1,072 B/layer，×10 层 = 10,720 B/token。
std::size_t bytes_per_token_rk8v4(const LayerGeom& g);

/// Q8_0 口径：32 值/块，每块 34 B（2 B FP16 scale + 32 B int8），索引器 F16。
inline std::size_t q8_0_kv_bytes(std::uint32_t cols) noexcept {
  return ceil_div(cols, 32) * 34;
}

/// rk4v4 Lloyd-Max 16 档对称码表（单位 = 64 值分组 RMS）与判定阈值。
/// 取自 engine-tuning-kit rk4v4-kv-quantization 参考（8 正幅值 + 符号位）。
/// v1 接入点：Rk4V4Codec::encode/decode 直接用这些常量 + hadamard_normalized()，
/// 不需要改 KvCodec 接口形状。
inline constexpr float kRk4V4ReconMag[8] = {
    0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f};
inline constexpr float kRk4V4Threshold[7] = {
    0.25825f, 0.52245f, 0.79960f, 1.09930f, 1.43715f, 1.84355f, 2.40080f};
/// 4-bit 索引查表展开成对称 INT8 码（±{6,18,31,44,58,75,96,127}），供 INT8 QK 核复用。
inline constexpr std::int8_t kRk4V4Int8Mag[8] = {6, 18, 31, 44, 58, 75, 96, 127};

/// 归一化 Sylvester Hadamard 旋转（1/sqrt(n)，n 为 2 的幂）。v1 rk4v4 编码
/// 路径会用到；当前已随库实现并被单测覆盖（正交性 / 内积不变）。
void hadamard_normalized(float* x, std::size_t n, std::vector<float>& scratch);

}  // namespace pt10::kv
