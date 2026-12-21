// SPDX-License-Identifier: Apache-2.0
// KvCodec 实现：F16、F32、Q8_0 (int8)、RK4V4（Hadamard + Lloyd-Max）、
// RK8V4（Hadamard + INT8 K / INT4 V）、SealKV（INT8 K + top-magnitude 异常通道保护 + INT4 V）。
#include "pt10/kv.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "kv_budget.hpp"
#include "pt10/tensor.hpp"

namespace pt10::kv {
namespace {

// 源/目标布局（KvCodec::encode/decode 约定）：
//   src floats = [K: k_cols][V: v_cols][indexer: idx_cols]，按 token 展开；
//   dst bytes  = 与 bytes_per_token(g, fmt) 等长。

inline std::uint8_t quant_lloyd_max_4bit(float x_norm) {
  const std::uint8_t sign = x_norm < 0.0f ? 0x8u : 0x0u;
  const float a = std::fabs(x_norm);
  std::uint8_t mag = 0;
  while (mag < 7 && a > kRk4V4Threshold[mag]) ++mag;
  return static_cast<std::uint8_t>(sign | mag);
}

inline float dequant_lloyd_max_4bit(std::uint8_t code) {
  const float m = kRk4V4ReconMag[code & 0x7u];
  return (code & 0x8u) ? -m : m;
}

inline void encode_indexer_f16(const float* src, std::uint32_t idx_cols, std::uint8_t* dst) {
  if (!idx_cols) return;
  auto* out = reinterpret_cast<std::uint16_t*>(dst);
  for (std::uint32_t i = 0; i < idx_cols; ++i) out[i] = f32_to_f16(src[i]);
}

inline void decode_indexer_f16(const std::uint8_t* src, std::uint32_t idx_cols, float* dst) {
  if (!idx_cols) return;
  const auto* in = reinterpret_cast<const std::uint16_t*>(src);
  for (std::uint32_t i = 0; i < idx_cols; ++i) dst[i] = f16_to_f32(in[i]);
}

// 若 head_dim 为 2 的幂则对每个 KV head 做归一化 Hadamard 旋转（正交且自逆）。
inline void rotate_heads_hadamard(std::uint32_t n_kv_heads, std::uint32_t head_dim, float* data) {
  if (head_dim == 0 || (head_dim & (head_dim - 1)) != 0) return;
  std::vector<float> scratch;
  for (std::uint32_t h = 0; h < n_kv_heads; ++h) {
    hadamard_normalized(data + static_cast<std::size_t>(h) * head_dim, head_dim, scratch);
  }
}

// V 编码：G32 对称 INT4（[-7, +7] 映射到 nibble [0..15]，存为 q+8）+ 每 32 值 1 个 FP16 scale。
void encode_v_g32_i4(const float* src, std::uint32_t cols, std::uint8_t* dst) {
  if (!cols) return;
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 32));
  const std::size_t packed_bytes = ceil_div(cols, 2);
  auto* scales = reinterpret_cast<std::uint16_t*>(dst + packed_bytes);
  std::memset(dst, 0, packed_bytes);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 32;
    const std::uint32_t cnt = std::min<std::uint32_t>(32, cols - base);
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) amax = std::fmax(amax, std::fabs(src[base + i]));
    const float d = amax / 7.0f;
    scales[grp] = f32_to_f16(d);
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) {
      float v = std::fmax(-7.0f, std::fmin(7.0f, src[base + i] * inv));
      const int q = static_cast<int>(std::lrintf(v)) + 8;  // [1..15]
      const std::uint8_t nib = static_cast<std::uint8_t>(std::max(0, std::min(15, q)));
      const std::uint32_t idx = base + i;
      if ((idx & 1u) == 0u) dst[idx >> 1] |= nib;
      else dst[idx >> 1] |= static_cast<std::uint8_t>(nib << 4);
    }
  }
}

void decode_v_g32_i4(const std::uint8_t* src, std::uint32_t cols, float* dst) {
  if (!cols) return;
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 32));
  const std::size_t packed_bytes = ceil_div(cols, 2);
  const auto* scales = reinterpret_cast<const std::uint16_t*>(src + packed_bytes);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 32;
    const std::uint32_t cnt = std::min<std::uint32_t>(32, cols - base);
    const float d = f16_to_f32(scales[grp]);
    for (std::uint32_t i = 0; i < cnt; ++i) {
      const std::uint32_t idx = base + i;
      const std::uint8_t byte = src[idx >> 1];
      const std::uint8_t nib = (idx & 1u) == 0u ? (byte & 0x0Fu) : (byte >> 4);
      dst[idx] = d * static_cast<float>(static_cast<int>(nib) - 8);
    }
  }
}

// K 编码（RK4V4）：Hadamard 旋转 + G64 RMS 归一化 + Lloyd-Max 4-bit 打包 + FP16 RMS scale。
void encode_k_g64_rk4(const LayerGeom& g, const float* src, std::uint32_t cols, std::uint8_t* dst) {
  if (!cols) return;
  std::vector<float> rot(src, src + cols);
  rotate_heads_hadamard(g.n_kv_heads, g.head_dim, rot.data());
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 64));
  const std::size_t packed_bytes = ceil_div(cols, 2);
  auto* scales = reinterpret_cast<std::uint16_t*>(dst + packed_bytes);
  std::memset(dst, 0, packed_bytes);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 64;
    const std::uint32_t cnt = std::min<std::uint32_t>(64, cols - base);
    float sum_sq = 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) sum_sq += rot[base + i] * rot[base + i];
    const float rms = cnt > 0 ? std::sqrt(sum_sq / static_cast<float>(cnt)) : 0.0f;
    scales[grp] = f32_to_f16(rms);
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) {
      const std::uint8_t code = quant_lloyd_max_4bit(rot[base + i] * inv);
      const std::uint32_t idx = base + i;
      if ((idx & 1u) == 0u) dst[idx >> 1] |= code;
      else dst[idx >> 1] |= static_cast<std::uint8_t>(code << 4);
    }
  }
}

void decode_k_g64_rk4(const LayerGeom& g, const std::uint8_t* src, std::uint32_t cols, float* dst) {
  if (!cols) return;
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 64));
  const std::size_t packed_bytes = ceil_div(cols, 2);
  const auto* scales = reinterpret_cast<const std::uint16_t*>(src + packed_bytes);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 64;
    const std::uint32_t cnt = std::min<std::uint32_t>(64, cols - base);
    const float rms = f16_to_f32(scales[grp]);
    for (std::uint32_t i = 0; i < cnt; ++i) {
      const std::uint32_t idx = base + i;
      const std::uint8_t byte = src[idx >> 1];
      const std::uint8_t code = (idx & 1u) == 0u ? (byte & 0x0Fu) : (byte >> 4);
      dst[idx] = rms * dequant_lloyd_max_4bit(code);
    }
  }
  rotate_heads_hadamard(g.n_kv_heads, g.head_dim, dst);
}

// K 编码（RK8V4）：Hadamard 旋转 + G64 INT8 + FP16 scale。
void encode_k_g64_rk8(const LayerGeom& g, const float* src, std::uint32_t cols, std::uint8_t* dst) {
  if (!cols) return;
  std::vector<float> rot(src, src + cols);
  rotate_heads_hadamard(g.n_kv_heads, g.head_dim, rot.data());
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 64));
  auto* scales = reinterpret_cast<std::uint16_t*>(dst + cols);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 64;
    const std::uint32_t cnt = std::min<std::uint32_t>(64, cols - base);
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) amax = std::fmax(amax, std::fabs(rot[base + i]));
    const float d = amax / 127.0f;
    scales[grp] = f32_to_f16(d);
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) {
      float v = std::fmax(-127.0f, std::fmin(127.0f, rot[base + i] * inv));
      dst[base + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(std::lrintf(v)));
    }
  }
}

void decode_k_g64_rk8(const LayerGeom& g, const std::uint8_t* src, std::uint32_t cols, float* dst) {
  if (!cols) return;
  const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(cols, 64));
  const auto* scales = reinterpret_cast<const std::uint16_t*>(src + cols);
  for (std::uint32_t grp = 0; grp < groups; ++grp) {
    const std::uint32_t base = grp * 64;
    const std::uint32_t cnt = std::min<std::uint32_t>(64, cols - base);
    const float d = f16_to_f32(scales[grp]);
    for (std::uint32_t i = 0; i < cnt; ++i) {
      dst[base + i] = d * static_cast<float>(static_cast<std::int8_t>(src[base + i]));
    }
  }
  rotate_heads_hadamard(g.n_kv_heads, g.head_dim, dst);
}

class F16Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::F16; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    return kv_columns(g).total_cols() * 2;
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const std::uint32_t n = kv_columns(g).total_cols();
    auto* out = reinterpret_cast<std::uint16_t*>(dst);
    for (std::uint32_t i = 0; i < n; ++i) out[i] = f32_to_f16(src[i]);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const std::uint32_t n = kv_columns(g).total_cols();
    const auto* in = reinterpret_cast<const std::uint16_t*>(src);
    for (std::uint32_t i = 0; i < n; ++i) dst[i] = f16_to_f32(in[i]);
  }
};

class F32Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::F32; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    return kv_columns(g).total_cols() * 4;
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const std::uint32_t n = kv_columns(g).total_cols();
    std::memcpy(dst, src, static_cast<std::size_t>(n) * 4);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const std::uint32_t n = kv_columns(g).total_cols();
    std::memcpy(dst, src, static_cast<std::size_t>(n) * 4);
  }
};

// Q8_0：每 32 值一块，块 = {FP16 scale, 32×int8}（34 B），与 GGUF Q8_0 一致。
// 索引器 K 保持 F16（不参与量化）。
void q8_encode_blocks(const float* src, std::uint32_t cols, std::uint8_t* dst) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(ceil_div(cols, 32));
  std::size_t off = 0;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint32_t base = b * 32;
    const std::uint32_t cnt = (cols - base) < 32 ? (cols - base) : 32;
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < cnt; ++i) amax = std::fmax(amax, std::fabs(src[base + i]));
    const float d = amax / 127.0f;
    const std::uint16_t d16 = f32_to_f16(d);
    std::memcpy(dst + off, &d16, 2);
    off += 2;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    for (std::uint32_t i = 0; i < 32; ++i) {
      std::int8_t q = 0;
      if (i < cnt) {
        float v = src[base + i] * inv;
        v = std::fmax(-127.0f, std::fmin(127.0f, v));
        q = static_cast<std::int8_t>(std::lrintf(v));
      }
      dst[off + i] = static_cast<std::uint8_t>(q);
    }
    off += 32;
  }
}

void q8_decode_blocks(const std::uint8_t* src, std::uint32_t cols, float* dst) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(ceil_div(cols, 32));
  std::size_t off = 0;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint32_t base = b * 32;
    const std::uint32_t cnt = (cols - base) < 32 ? (cols - base) : 32;
    std::uint16_t d16 = 0;
    std::memcpy(&d16, src + off, 2);
    off += 2;
    const float d = f16_to_f32(d16);
    for (std::uint32_t i = 0; i < 32; ++i) {
      if (i < cnt) {
        const std::int8_t q = static_cast<std::int8_t>(src[off + i]);
        dst[base + i] = d * static_cast<float>(q);
      }
    }
    off += 32;
  }
}

class Q8_0Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::Q8_0; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    const KvColumns c = kv_columns(g);
    return q8_0_kv_bytes(c.k_cols) + q8_0_kv_bytes(c.v_cols) +
           static_cast<std::size_t>(c.idx_cols) * 2;
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = q8_0_kv_bytes(c.k_cols);
    q8_encode_blocks(src, c.k_cols, dst);
    if (c.v_cols) {
      q8_encode_blocks(src + c.k_cols, c.v_cols, dst + off);
      off += q8_0_kv_bytes(c.v_cols);
    }
    encode_indexer_f16(src + c.k_cols + c.v_cols, c.idx_cols, dst + off);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = q8_0_kv_bytes(c.k_cols);
    q8_decode_blocks(src, c.k_cols, dst);
    if (c.v_cols) {
      q8_decode_blocks(src + off, c.v_cols, dst + c.k_cols);
      off += q8_0_kv_bytes(c.v_cols);
    }
    decode_indexer_f16(src + off, c.idx_cols, dst + c.k_cols + c.v_cols);
  }
};

// RK4V4：Hadamard + G64 Lloyd-Max 4-bit K + G32 INT4 V + F16 索引器。
class Rk4V4Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::RK4V4; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    const KvColumns c = kv_columns(g);
    return rk4v4_k_bytes(c.k_cols) + rk4v4_v_bytes(c.v_cols) +
           rk4v4_indexer_bytes(c.idx_cols);
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = 0;
    encode_k_g64_rk4(g, src, c.k_cols, dst + off);
    off += rk4v4_k_bytes(c.k_cols);
    if (c.v_cols) {
      encode_v_g32_i4(src + c.k_cols, c.v_cols, dst + off);
      off += rk4v4_v_bytes(c.v_cols);
    }
    encode_indexer_f16(src + c.k_cols + c.v_cols, c.idx_cols, dst + off);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = 0;
    decode_k_g64_rk4(g, src + off, c.k_cols, dst);
    off += rk4v4_k_bytes(c.k_cols);
    if (c.v_cols) {
      decode_v_g32_i4(src + off, c.v_cols, dst + c.k_cols);
      off += rk4v4_v_bytes(c.v_cols);
    }
    decode_indexer_f16(src + off, c.idx_cols, dst + c.k_cols + c.v_cols);
  }
};

// RK8V4（私有格式，不改动冻结枚举 KvFormat）：Hadamard + G64 INT8 K + G32 INT4 V + F16 索引器。
class Rk8V4Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::Q8_0; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    return bytes_per_token_rk8v4(g);
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = 0;
    encode_k_g64_rk8(g, src, c.k_cols, dst + off);
    off += rk8v4_k_bytes(c.k_cols);
    if (c.v_cols) {
      encode_v_g32_i4(src + c.k_cols, c.v_cols, dst + off);
      off += rk4v4_v_bytes(c.v_cols);
    }
    encode_indexer_f16(src + c.k_cols + c.v_cols, c.idx_cols, dst + off);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = 0;
    decode_k_g64_rk8(g, src + off, c.k_cols, dst);
    off += rk8v4_k_bytes(c.k_cols);
    if (c.v_cols) {
      decode_v_g32_i4(src + off, c.v_cols, dst + c.k_cols);
      off += rk4v4_v_bytes(c.v_cols);
    }
    decode_indexer_f16(src + off, c.idx_cols, dst + c.k_cols + c.v_cols);
  }
};

// SealKV 风格混合量化：
//   - K：剔除 top-magnitude 异常通道后做 G64 INT8 量化，异常通道以 (uint16 idx, fp16 val) 精确保存，
//        消除长上下文中异常值拉大分组 scale 导致的量化误差。
//   - V：G32 对称 INT4 打包 + FP16 scale。
//   - 索引器 K：F16 保持不变。
class SealKvCodec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::Q8_0; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    return bytes_per_token_sealkv(g);
  }
  void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const override {
    const KvColumns c = kv_columns(g);
    const std::size_t slots = sealkv_outlier_slots(c.k_cols);
    std::vector<float> k_clean(src, src + c.k_cols);
    std::vector<std::uint16_t> out_idx(slots, 0);
    std::vector<std::uint16_t> out_val(slots, 0);

    if (slots > 0) {
      std::vector<std::pair<float, std::uint32_t>> mags;
      mags.reserve(c.k_cols);
      for (std::uint32_t i = 0; i < c.k_cols; ++i) {
        mags.emplace_back(std::fabs(src[i]), i);
      }
      std::partial_sort(mags.begin(), mags.begin() + static_cast<std::ptrdiff_t>(slots), mags.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      for (std::size_t s = 0; s < slots; ++s) {
        const std::uint32_t col = mags[s].second;
        out_idx[s] = static_cast<std::uint16_t>(col);
        out_val[s] = f32_to_f16(src[col]);
        k_clean[col] = 0.0f;
      }
    }

    std::size_t off = 0;
    // 无旋转直接写 G64 INT8（避免异常通道污染其它维度）
    const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(c.k_cols, 64));
    auto* scales = reinterpret_cast<std::uint16_t*>(dst + off + c.k_cols);
    for (std::uint32_t grp = 0; grp < groups; ++grp) {
      const std::uint32_t base = grp * 64;
      const std::uint32_t cnt = std::min<std::uint32_t>(64, c.k_cols - base);
      float amax = 0.0f;
      for (std::uint32_t i = 0; i < cnt; ++i) amax = std::fmax(amax, std::fabs(k_clean[base + i]));
      const float d = amax / 127.0f;
      scales[grp] = f32_to_f16(d);
      const float inv = d > 0.0f ? 1.0f / d : 0.0f;
      for (std::uint32_t i = 0; i < cnt; ++i) {
        float v = std::fmax(-127.0f, std::fmin(127.0f, k_clean[base + i] * inv));
        dst[off + base + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(std::lrintf(v)));
      }
    }
    off += rk8v4_k_bytes(c.k_cols);
    if (slots > 0) {
      std::memcpy(dst + off, out_idx.data(), slots * 2);
      off += slots * 2;
      std::memcpy(dst + off, out_val.data(), slots * 2);
      off += slots * 2;
    }
    if (c.v_cols) {
      encode_v_g32_i4(src + c.k_cols, c.v_cols, dst + off);
      off += rk4v4_v_bytes(c.v_cols);
    }
    encode_indexer_f16(src + c.k_cols + c.v_cols, c.idx_cols, dst + off);
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const KvColumns c = kv_columns(g);
    const std::size_t slots = sealkv_outlier_slots(c.k_cols);
    std::size_t off = 0;
    const std::uint32_t groups = static_cast<std::uint32_t>(ceil_div(c.k_cols, 64));
    const auto* scales = reinterpret_cast<const std::uint16_t*>(src + off + c.k_cols);
    for (std::uint32_t grp = 0; grp < groups; ++grp) {
      const std::uint32_t base = grp * 64;
      const std::uint32_t cnt = std::min<std::uint32_t>(64, c.k_cols - base);
      const float d = f16_to_f32(scales[grp]);
      for (std::uint32_t i = 0; i < cnt; ++i) {
        dst[base + i] = d * static_cast<float>(static_cast<std::int8_t>(src[off + base + i]));
      }
    }
    off += rk8v4_k_bytes(c.k_cols);
    if (slots > 0) {
      const auto* out_idx = reinterpret_cast<const std::uint16_t*>(src + off);
      off += slots * 2;
      const auto* out_val = reinterpret_cast<const std::uint16_t*>(src + off);
      off += slots * 2;
      for (std::size_t s = 0; s < slots; ++s) {
        const std::uint32_t col = out_idx[s];
        if (col < c.k_cols) dst[col] = f16_to_f32(out_val[s]);
      }
    }
    if (c.v_cols) {
      decode_v_g32_i4(src + off, c.v_cols, dst + c.k_cols);
      off += rk4v4_v_bytes(c.v_cols);
    }
    decode_indexer_f16(src + off, c.idx_cols, dst + c.k_cols + c.v_cols);
  }
};

std::string lower_ascii(std::string_view sv) {
  std::string s(sv);
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

}  // namespace

std::string to_string(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::F16:
      return "F16";
    case KvFormat::F32:
      return "F32";
    case KvFormat::RK4V4:
      return "RK4V4";
    case KvFormat::Q8_0:
      return "Q8_0";
  }
  return "Unknown";
}

std::unique_ptr<KvCodec> KvCodec::create(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::F16:
      return std::make_unique<F16Codec>();
    case KvFormat::F32:
      return std::make_unique<F32Codec>();
    case KvFormat::Q8_0:
      return std::make_unique<Q8_0Codec>();
    case KvFormat::RK4V4:
      return std::make_unique<Rk4V4Codec>();
  }
  throw Error(Error::Code::Unsupported, "KvCodec::create: unknown KvFormat enum value");
}

std::unique_ptr<KvCodec> create_rk8v4_codec() {
  return std::make_unique<Rk8V4Codec>();
}

std::unique_ptr<KvCodec> create_sealkv_codec() {
  return std::make_unique<SealKvCodec>();
}

std::unique_ptr<KvCodec> create_kv_codec_by_name(std::string_view name) {
  const std::string key = lower_ascii(name);
  if (key == "f16" || key == "fp16") return std::make_unique<F16Codec>();
  if (key == "f32" || key == "fp32") return std::make_unique<F32Codec>();
  if (key == "int8" || key == "q8" || key == "q8_0") return std::make_unique<Q8_0Codec>();
  if (key == "rk4v4") return std::make_unique<Rk4V4Codec>();
  if (key == "rk8v4") return std::make_unique<Rk8V4Codec>();
  if (key == "sealkv") return std::make_unique<SealKvCodec>();
  throw Error(Error::Code::InvalidArgument, "unknown kv format: " + std::string(name));
}

std::size_t bytes_per_token(const LayerGeom& g, KvFormat fmt) {
  return KvCodec::create(fmt)->bytes_per_token(g);
}

std::size_t bytes_per_token_rk8v4(const LayerGeom& g) {
  const KvColumns c = kv_columns(g);
  return rk8v4_k_bytes(c.k_cols) + rk4v4_v_bytes(c.v_cols) + rk4v4_indexer_bytes(c.idx_cols);
}

std::size_t bytes_per_token_sealkv(const LayerGeom& g) {
  const KvColumns c = kv_columns(g);
  return rk8v4_k_bytes(c.k_cols) + sealkv_outlier_slots(c.k_cols) * 4 +
         rk4v4_v_bytes(c.v_cols) + rk4v4_indexer_bytes(c.idx_cols);
}

void hadamard_normalized(float* x, std::size_t n, std::vector<float>& scratch) {
  if (n == 0) return;
  if ((n & (n - 1)) != 0) {
    throw Error(Error::Code::InvalidArgument, "hadamard_normalized: n must be power of two");
  }
  scratch.assign(x, x + n);
  for (std::size_t len = 1; len < n; len <<= 1) {
    for (std::size_t i = 0; i < n; i += (len << 1)) {
      for (std::size_t j = 0; j < len; ++j) {
        const float a = scratch[i + j];
        const float b = scratch[i + j + len];
        scratch[i + j] = a + b;
        scratch[i + j + len] = a - b;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(n));
  for (std::size_t i = 0; i < n; ++i) x[i] = scratch[i] * inv;
}

}  // namespace pt10::kv
