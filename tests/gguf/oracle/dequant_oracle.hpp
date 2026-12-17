// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/include/strata/artifact/dequant.hpp @ a8dc9f388181be32e863747226e333b640d8c99a
//
// tests/gguf 的独立 oracle：从 shale 的 dequant.hpp 原样摘出 pt10 已支持类型的标量反量化
// 函数（其自身转写自 ggml-quants.c @ 3cf03257），只去掉了对 strata/artifact/gguf_reader.hpp
// 的依赖（只用到 fp16_to_fp32 / read_u16），放在 pt10_oracle 命名空间里与 src/gguf/dequant.cpp
// 逐位对拍。shale 是 MIT，保留原许可。
//
// 说明：oracle 与 src/gguf 的解码器同源（都来自 ggml 公式），因此单靠它不足以证明正确性；
// tests/gguf/test_decode.cpp 另有手写的块级期望值（scale 打包、super-block 分组、nibble
// 顺序、Q6_K 的 d 在块尾等）做第二重独立校验，避免循环论证。
#pragma once

#include <cstdint>
#include <cstring>

namespace pt10_oracle {

inline float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h >> 15) & 1u;
  uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
  if (exp == 0) {
    if (man == 0) {
      f = sign << 31;
    } else {
      exp = 127 - 15 + 1;
      while (!(man & 0x400u)) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFu;
      f = (sign << 31) | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    f = (sign << 31) | 0x7F800000u | (man << 13);
  } else {
    f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

inline uint16_t read_u16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// ---- Q8_0: 32 elements from a 34-byte block. ----
inline void dequantize_q8_0(const uint8_t* block, float* out) {
  const float d = fp16_to_fp32(read_u16(block));
  const int8_t* qs = (const int8_t*)(block + 2);
  for (int j = 0; j < 32; ++j) out[j] = (float)qs[j] * d;
}

// ---- Q4_0: 32 elements from an 18-byte block. Low nibble is element j, high nibble is j+16. ----
inline void dequantize_q4_0(const uint8_t* block, float* out) {
  const float d = fp16_to_fp32(read_u16(block));
  const uint8_t* qs = block + 2;
  for (int j = 0; j < 16; ++j) {
    out[j] = (float)((int)(qs[j] & 0x0F) - 8) * d;
    out[j + 16] = (float)((int)(qs[j] >> 4) - 8) * d;
  }
}

// ---- IQ4_NL: 32 elements from an 18-byte block. ----
static const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,  38,  53,  69,  89,  113};
inline void dequantize_iq4_nl(const uint8_t* block, float* out) {
  const float d = fp16_to_fp32(read_u16(block));
  const uint8_t* qs = block + 2;
  for (int j = 0; j < 16; ++j) {
    out[j] = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
    out[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
  }
}

// ---- Q6_K: 256 elements from a 210-byte super-block. ----
inline void dequantize_q6_K(const uint8_t* block, float* out) {
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const int8_t* sc = (const int8_t*)(block + 192);
  const float d = fp16_to_fp32(read_u16(block + 208));
  float* y = out;
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = (int)((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l + 0] = d * (float)sc[is + 0] * (float)q1;
      y[l + 32] = d * (float)sc[is + 2] * (float)q2;
      y[l + 64] = d * (float)sc[is + 4] * (float)q3;
      y[l + 96] = d * (float)sc[is + 6] * (float)q4;
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// ---- Q4_K: 256 elements from a 144-byte super-block. ----
inline void dequantize_q4_K(const uint8_t* block, float* out) {
  const float d = fp16_to_fp32(read_u16(block));
  const float mn = fp16_to_fp32(read_u16(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* q = block + 16;
  float* y = out;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc, m;
    get_scale_min_k4(is + 0, scales, sc, m);
    const float d1 = d * (float)sc, m1 = mn * (float)m;
    get_scale_min_k4(is + 1, scales, sc, m);
    const float d2 = d * (float)sc, m2 = mn * (float)m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}

// ---- Q5_K: 256 elements from a 176-byte super-block. ----
inline void dequantize_q5_K(const uint8_t* block, float* out) {
  const float d = fp16_to_fp32(read_u16(block));
  const float mn = fp16_to_fp32(read_u16(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* qh = block + 16;
  const uint8_t* ql = block + 48;
  float* y = out;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc, m;
    get_scale_min_k4(is + 0, scales, sc, m);
    const float d1 = d * (float)sc, m1 = mn * (float)m;
    get_scale_min_k4(is + 1, scales, sc, m);
    const float d2 = d * (float)sc, m2 = mn * (float)m;
    for (int l = 0; l < 32; ++l)
      *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l)
      *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
    ql += 32;
    is += 2;
    u1 = (uint8_t)(u1 << 2);
    u2 = (uint8_t)(u2 << 2);
  }
}

}  // namespace pt10_oracle
