// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/include/strata/artifact/dequant.hpp @ a8dc9f388181be32e863747226e333b640d8c99a
//
// 块量化解码器（CPU 参考实现）。Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K / IQ4_NL 的块布局与
// 标度公式转写自 shale 的 dequant.hpp（其自身转写自 ggml-quants.c @ 3cf03257）；
// 超块里 6-bit scale/min 的打包拆解（k_scale_min_k4）、Q5_K 第五位掩码每 64 元素左移 2 位、
// Q6_K 的 d 在块尾，这些"凭记忆必错"的细节以 shale 转录为准，并在 tests/gguf 里与
// oracle + 手写块级期望值双向对拍。
//
// 本文件只做算术：输入是 GGUF 原生块字节（小端），输出 256/32 个 float。
#include "gguf_internal.hpp"

#include <cstring>

#include "pt10/tensor.hpp"

namespace pt10 {
namespace {

inline std::uint16_t read_u16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(static_cast<unsigned>(p[0]) |
                                    (static_cast<unsigned>(p[1]) << 8));
}

// f16 -> f32 用公共头里的 pt10::f16_to_f32（src/tensor/tensor.cpp 实现，含次正规数）。
inline float half_to_float(const std::uint8_t* p) { return f16_to_f32(read_u16(p)); }

// IQ4_NL 非线性 4-bit 码表（ggml-common.h kvalues_iq4nl @ 3cf03257，经 shale 转录）。
const std::int8_t kValuesIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89,  113};

// Q4_K / Q5_K 的 6-bit scale/min 解包。j ∈ [0,8)：前 4 组低 4 位直接来自 q[j] / q[j+4]，
// 后 4 组低 4 位来自 q[j+4] 的两个半字节、高 2 位来自前半段字节的 bit6..7。
inline void scale_min_k4_impl(int j, const std::uint8_t* q, std::uint8_t& sc, std::uint8_t& m) {
  if (j < 4) {
    sc = static_cast<std::uint8_t>(q[j] & 63u);
    m = static_cast<std::uint8_t>(q[j + 4] & 63u);
  } else {
    sc = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

}  // namespace

void k_scale_min_k4(int j, const std::uint8_t* q12, std::uint8_t& sc, std::uint8_t& m) {
  scale_min_k4_impl(j, q12, sc, m);
}

// ---- Q8_0: 32 elements / 34 bytes = { fp16 d; int8 qs[32] } ----
void decode_block_q8_0(const std::uint8_t* block, float* out) {
  const float d = half_to_float(block);
  const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(block + 2);
  for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(qs[j]) * d;
}

// ---- Q4_0: 32 elements / 18 bytes = { fp16 d; uint8 qs[16] }，低半字节是 j，高半字节是 j+16 ----
void decode_block_q4_0(const std::uint8_t* block, float* out) {
  const float d = half_to_float(block);
  const std::uint8_t* qs = block + 2;
  for (int j = 0; j < 16; ++j) {
    out[j] = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
    out[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
  }
}

// ---- Q4_K: 256 elements / 144 bytes = { fp16 d; fp16 dmin; uint8 scales[12]; uint8 qs[128] } ----
// 每 32 元素用一组 (sc, m)：v = d*sc*q - dmin*m，q 取 4-bit 无符号（两个 32 组共用一个 qs 字节的
// 低/高半字节，每组 32 字节）。8 组 scale 打进 12 字节，拆法见 scale_min_k4_impl。
void decode_block_q4_k(const std::uint8_t* block, float* out) {
  const float d = half_to_float(block);
  const float mn = half_to_float(block + 2);
  const std::uint8_t* scales = block + 4;  // 12
  const std::uint8_t* q = block + 16;      // 128
  float* y = out;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    std::uint8_t sc = 0, m = 0;
    scale_min_k4_impl(is + 0, scales, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = mn * static_cast<float>(m);
    scale_min_k4_impl(is + 1, scales, sc, m);
    const float d2 = d * static_cast<float>(sc);
    const float m2 = mn * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}

// ---- Q5_K: 256 elements / 176 bytes = { fp16 d; fp16 dmin; scales[12]; qh[32]; qs[128] } ----
// 与 Q4_K 同构，多 32 字节第五位平面 qh：每组 64 元素用掩码 u1/u2 取第 5 位，掩码每 64 元素
// 左移 2 位（1,4,16,64 / 2,8,32,128）。
void decode_block_q5_k(const std::uint8_t* block, float* out) {
  const float d = half_to_float(block);
  const float mn = half_to_float(block + 2);
  const std::uint8_t* scales = block + 4;  // 12
  const std::uint8_t* qh = block + 16;     // 32
  const std::uint8_t* ql = block + 48;     // 128
  float* y = out;
  int is = 0;
  std::uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    std::uint8_t sc = 0, m = 0;
    scale_min_k4_impl(is + 0, scales, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = mn * static_cast<float>(m);
    scale_min_k4_impl(is + 1, scales, sc, m);
    const float d2 = d * static_cast<float>(sc);
    const float m2 = mn * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) {
      const int q5 = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
      *y++ = d1 * static_cast<float>(q5) - m1;
    }
    for (int l = 0; l < 32; ++l) {
      const int q5 = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
      *y++ = d2 * static_cast<float>(q5) - m2;
    }
    ql += 32;
    is += 2;
    u1 = static_cast<std::uint8_t>(u1 << 2);
    u2 = static_cast<std::uint8_t>(u2 << 2);
  }
}

// ---- Q6_K: 256 elements / 210 bytes = { uint8 ql[128]; uint8 qh[64]; int8 scales[16]; fp16 d } ----
// 分两个 128 元素半块处理；每 32 组内四个输出位置用不同的 int8 scale（is+0/2/4/6），
// 6-bit 值 = 4-bit ql 半字节 + 用 qh 的 2-bit 补到高 2 位，再减 32 偏置。
void decode_block_q6_k(const std::uint8_t* block, float* out) {
  const std::uint8_t* ql = block;                         // 128
  const std::uint8_t* qh = block + 128;                   // 64
  const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(block + 192);  // 16
  const float d = half_to_float(block + 208);
  float* y = out;
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
      y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
      y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
      y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

// ---- IQ4_NL: 32 elements / 18 bytes = { fp16 d; uint8 qs[16] } + 非线性码表 ----
void decode_block_iq4_nl(const std::uint8_t* block, float* out) {
  const float d = half_to_float(block);
  const std::uint8_t* qs = block + 2;
  for (int j = 0; j < 16; ++j) {
    out[j] = d * static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]);
    out[j + 16] = d * static_cast<float>(kValuesIq4Nl[qs[j] >> 4]);
  }
}

bool ggml_type_decodable(std::uint32_t ggml_type) {
  switch (ggml_type) {
    case 2:   // Q4_0
    case 8:   // Q8_0
    case 12:  // Q4_K
    case 13:  // Q5_K
    case 14:  // Q6_K
    case 20:  // IQ4_NL
      return true;
    default:
      return false;
  }
}

void decode_block(std::uint32_t ggml_type, const std::uint8_t* block, float* out) {
  switch (ggml_type) {
    case 2:
      decode_block_q4_0(block, out);
      return;
    case 8:
      decode_block_q8_0(block, out);
      return;
    case 12:
      decode_block_q4_k(block, out);
      return;
    case 13:
      decode_block_q5_k(block, out);
      return;
    case 14:
      decode_block_q6_k(block, out);
      return;
    case 20:
      decode_block_iq4_nl(block, out);
      return;
    default:
      throw Error(Error::Code::Unsupported, "quantized block decode not supported",
                  std::string("ggml type id ") + std::to_string(ggml_type) + " (" +
                      gguf_type_name(ggml_type) + ")");
  }
}

}  // namespace pt10
