// SPDX-License-Identifier: Apache-2.0
// KvCodec 实现：F16（v0 默认）、F32、Q8_0；RK4V4 为 v1 留位（Unsupported）。
#include "pt10/kv.hpp"

#include <cmath>
#include <cstring>

#include "kv_budget.hpp"
#include "pt10/tensor.hpp"

namespace pt10::kv {
namespace {

// 源/目标布局（KvCodec::encode/decode 约定）：
//   src floats = [K: k_cols][V: v_cols][indexer: idx_cols]，按 token 展开；
//   dst bytes  = 与 bytes_per_token(g, fmt) 等长。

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
    if (c.idx_cols) {
      const float* idx = src + c.k_cols + c.v_cols;
      auto* out = reinterpret_cast<std::uint16_t*>(dst + off);
      for (std::uint32_t i = 0; i < c.idx_cols; ++i) out[i] = f32_to_f16(idx[i]);
    }
  }
  void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const override {
    const KvColumns c = kv_columns(g);
    std::size_t off = q8_0_kv_bytes(c.k_cols);
    q8_decode_blocks(src, c.k_cols, dst);
    if (c.v_cols) {
      q8_decode_blocks(src + off, c.v_cols, dst + c.k_cols);
      off += q8_0_kv_bytes(c.v_cols);
    }
    if (c.idx_cols) {
      const auto* in = reinterpret_cast<const std::uint16_t*>(src + off);
      float* idx = dst + c.k_cols + c.v_cols;
      for (std::uint32_t i = 0; i < c.idx_cols; ++i) idx[i] = f16_to_f32(in[i]);
    }
  }
};

// v1 留位：bytes_per_token 已按 rk4v4 真实布局给出（容量预算可用），
// 编解码在 v1 接入（kRk4V4ReconMag/kRk4V4Threshold/kRk4V4Int8Mag + hadamard_normalized，
// 均在 kv_budget.hpp 中，接口形状不变）。
class Rk4V4Codec final : public KvCodec {
 public:
  KvFormat format() const noexcept override { return KvFormat::RK4V4; }
  std::size_t bytes_per_token(const LayerGeom& g) const override {
    const KvColumns c = kv_columns(g);
    return rk4v4_k_bytes(c.k_cols) + rk4v4_v_bytes(c.v_cols) +
           rk4v4_indexer_bytes(c.idx_cols);
  }
  void encode(const LayerGeom& /*g*/, const float* /*src*/, std::uint8_t* /*dst*/) const override {
    throw Error(Error::Code::Unsupported,
                "KvCodec RK4V4 encode is reserved for v1 (Lloyd-Max + Hadamard rotation); "
                "v0 uses F16");
  }
  void decode(const LayerGeom& /*g*/, const std::uint8_t* /*src*/, float* /*dst*/) const override {
    throw Error(Error::Code::Unsupported,
                "KvCodec RK4V4 decode is reserved for v1 (Lloyd-Max + Hadamard rotation); "
                "v0 uses F16");
  }
};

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

std::size_t bytes_per_token(const LayerGeom& g, KvFormat fmt) {
  return KvCodec::create(fmt)->bytes_per_token(g);
}

std::size_t bytes_per_token_rk8v4(const LayerGeom& g) {
  const KvColumns c = kv_columns(g);
  const std::size_t k_bytes = c.k_cols + ceil_div(c.k_cols, 64) * 2;
  const std::size_t v_bytes = rk4v4_v_bytes(c.v_cols);
  return k_bytes + v_bytes + rk4v4_indexer_bytes(c.idx_cols);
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
