// SPDX-License-Identifier: Apache-2.0
// 块量化解码的逐位对拍 + 手写块级期望值 + 真实权重块抽样。
//
// 三重校验（防循环论证）：
//   A. 手写期望值：手工构造块字节，按"块布局规范"直接写出字面期望结果（不调用任何解码器），
//      覆盖 Q8_0 的 int8 尺度、Q4_0 半字节顺序、Q4_K/Q5_K 的 6-bit scale/min 打包与
//      super-block 分组、Q5_K 第五位掩码每 64 元素左移 2 位、Q6_K 的 d 在块尾 + 16 个
//      int8 scale 按 is+{0,2,4,6} 取用、IQ4_NL 非线性码表。
//   B. oracle 对拍：tests/gguf/oracle/dequant_oracle.hpp（shale dequant.hpp @ a8dc9f3，MIT）
//      在固定种子随机块 + 真实权重块上逐位（float bit pattern）比对。
//   C. 真实 GGUF：从真实 Qwen4 text 权重按偏移读取若干块（只读 144/176/210/34 字节，
//      绝不整读权重），与 oracle 对拍；对小张量走 GgufFile::decode_to_cpu 全量解码校验。
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "gguf_internal.hpp"
#include "gguf_test_util.hpp"
#include "oracle/dequant_oracle.hpp"
#include "pt10/gguf.hpp"
#include "pt10/tensor.hpp"
#include "pt10/types.hpp"

namespace {

using pt10::DType;
using pt10::Error;
using pt10::TensorInfo;
using namespace pt10test;

bool bits_equal(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

// 固定种子 xorshift，避免不同平台 rand() 差异。
struct Rng {
  std::uint32_t s = 0x1234567u;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
};

// f16 位模式常量（手算）：0x3C00=1.0, 0x4000=2.0, 0xB800=-0.5, 0x3800=0.5, 0x3E00=1.5, 0x4200=3.0
const std::uint8_t kOne[2] = {0x00, 0x3C};
void put_half(std::uint8_t* p, std::uint8_t lo, std::uint8_t hi) {
  p[0] = lo;
  p[1] = hi;
}

void test_q8_0_hand() {
  // 块 = { fp16 d = 1.0 (0x3C00); int8 qs[32] }；期望 v[j] = qs[j] * 1.0
  std::uint8_t blk[34] = {0};
  put_half(blk, 0x00, 0x3C);
  const int qs[32] = {0,  1,  -1,  2,  -2,  3,  -3,  4,  -4,  5,  -5,  6,  -6,  7,  -7,  8,
                      -8, 9,  -9,  10, -10, 11, -11, 12, -12, 13, -13, 14, -14, 15, 127, -128};
  for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qs[j]));
  float out[32];
  pt10::decode_block_q8_0(blk, out);
  for (int j = 0; j < 32; ++j) CHECK(bits_equal(out[j], static_cast<float>(qs[j])));
  // 尺度 d = -0.5 (0xB800)：v[j] = qs[j] * -0.5
  put_half(blk, 0x00, 0xB8);
  float out2[32];
  pt10::decode_block_q8_0(blk, out2);
  for (int j = 0; j < 32; ++j) CHECK(bits_equal(out2[j], static_cast<float>(qs[j]) * -0.5f));
  // oracle 对拍（这个块）
  float orc[32];
  pt10_oracle::dequantize_q8_0(blk, orc);
  for (int j = 0; j < 32; ++j) CHECK(std::memcmp(&out2[j], &orc[j], 4) == 0);
}

void test_iq4_nl_hand() {
  // 块 = { fp16 d = 1.0; uint8 qs[16] }，低半字节 = 元素 j，高半字节 = 元素 j+16。
  // 码表（ggml-common.h kvalues_iq4nl，按规范字面值）：
  const int table[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  std::uint8_t blk[18] = {0};
  put_half(blk, 0x00, 0x3C);  // d = 1.0
  for (int j = 0; j < 16; ++j) {
    const int lo = j;
    const int hi = 15 - j;
    blk[2 + j] = static_cast<std::uint8_t>(lo | (hi << 4));
  }
  float out[32];
  pt10::decode_block_iq4_nl(blk, out);
  for (int j = 0; j < 16; ++j) {
    CHECK(bits_equal(out[j], static_cast<float>(table[j])));
    CHECK(bits_equal(out[j + 16], static_cast<float>(table[15 - j])));
  }
  // 具体抽查：qs[0] = 0x0F -> 低半字节 15? 重新设：qs[0] = 0x10 => out[0]=table[0]=-127, out[16]=table[1]=-104
  blk[2] = 0x10;
  blk[17] = 0x8F;  // qs[15]：低=F -> out[15]=table[15]=113；高=8 -> out[31]=table[8]=1
  pt10::decode_block_iq4_nl(blk, out);
  CHECK(bits_equal(out[0], -127.0f));
  CHECK(bits_equal(out[16], -104.0f));
  CHECK(bits_equal(out[15], 113.0f));
  CHECK(bits_equal(out[31], 1.0f));
}

void test_q4_k_scale_packing() {
  // 6-bit scale/min 打包表（手算）：
  // q = {0x2A,0x81,0x3F,0x40, 0xAB,0xCD,0xEF,0x13, 0x57,0x9B,0xDF,0x24}
  // j<4: sc = q[j]&63, m = q[j+4]&63；j>=4: sc = (q[j+4]&0xF)|((q[j-4]>>6)<<4),
  //      m = (q[j+4]>>4)|((q[j]>>6)<<4)
  const std::uint8_t q[12] = {0x2A, 0x81, 0x3F, 0x40, 0xAB, 0xCD,
                              0xEF, 0x13, 0x57, 0x9B, 0xDF, 0x24};
  const std::uint8_t want_sc[8] = {42, 1, 63, 0, 7, 43, 15, 20};
  const std::uint8_t want_m[8] = {43, 13, 47, 19, 37, 57, 61, 2};
  for (int j = 0; j < 8; ++j) {
    std::uint8_t sc = 0, m = 0;
    pt10::k_scale_min_k4(j, q, sc, m);
    CHECK_EQ(static_cast<int>(sc), static_cast<int>(want_sc[j]));
    CHECK_EQ(static_cast<int>(m), static_cast<int>(want_m[j]));
    std::uint8_t osc = 0, om = 0;
    pt10_oracle::get_scale_min_k4(j, q, osc, om);
    CHECK_EQ(static_cast<int>(sc), static_cast<int>(osc));
    CHECK_EQ(static_cast<int>(m), static_cast<int>(om));
  }
}

// 构造 scales 使 8 组 (sc, m) 全为 (1, 2)（手算：q[0..3]=1, q[4..7]=2, q[8..11]=0x21）。
void fill_scales_sc1_m2(std::uint8_t* scales12) {
  for (int i = 0; i < 4; ++i) scales12[i] = 1;
  for (int i = 4; i < 8; ++i) scales12[i] = 2;
  for (int i = 8; i < 12; ++i) scales12[i] = 0x21;
}

void test_q4_k_hand() {
  // block = { fp16 d; fp16 dmin; scales[12]; qs[128] }
  std::uint8_t blk[144] = {0};
  put_half(blk, 0x00, 0x3C);      // d = 1.0
  put_half(blk + 2, 0x00, 0x3C);  // dmin = 1.0
  fill_scales_sc1_m2(blk + 4);
  // qs[t] = (t%16) | ((15 - t%16) << 4)
  for (int t = 0; t < 128; ++t) {
    const int m = t % 16;
    blk[16 + t] = static_cast<std::uint8_t>(m | ((15 - m) << 4));
  }
  float out[256];
  pt10::decode_block_q4_k(blk, out);
  // 期望：v = d*sc*q - dmin*m = q - 2。
  // 64 个输出一组，依次消耗 qs 的 32 字节；组内前 32 个取低半字节，后 32 个取高半字节。
  for (int g = 0; g < 4; ++g) {
    for (int l = 0; l < 32; ++l) {
      const int t = g * 32 + l;
      const int lo = t % 16;
      const int hi = 15 - lo;
      CHECK(bits_equal(out[g * 64 + l], static_cast<float>(lo - 2)));
      CHECK(bits_equal(out[g * 64 + 32 + l], static_cast<float>(hi - 2)));
    }
  }
  // 具体几个字面点：out[0] = qs[0]低(=0)-2 = -2；out[15] = 15-2 = 13；
  // out[32] = qs[0]高(=15)-2 = 13；out[33] = qs[1]高(=14)-2 = 12；out[47] = qs[15]高(=0)-2 = -2
  CHECK(bits_equal(out[0], -2.0f));
  CHECK(bits_equal(out[15], 13.0f));
  CHECK(bits_equal(out[32], 13.0f));
  CHECK(bits_equal(out[33], 12.0f));
  CHECK(bits_equal(out[47], -2.0f));
  CHECK(bits_equal(out[64], -2.0f));   // 第 2 组重新从 qs[32] 开始（t%16 = 0）
  CHECK(bits_equal(out[255], -2.0f));

  // 换 d=2.0, dmin=0.5：v = 2*q - 0.5*2 = 2q - 1（全部可精确表示）
  put_half(blk, 0x00, 0x40);      // d = 2.0
  put_half(blk + 2, 0x00, 0x38);  // dmin = 0.5
  float out2[256];
  pt10::decode_block_q4_k(blk, out2);
  for (int g = 0; g < 4; ++g) {
    for (int l = 0; l < 32; ++l) {
      const int t = g * 32 + l;
      const int lo = t % 16;
      const int hi = 15 - lo;
      CHECK(bits_equal(out2[g * 64 + l], static_cast<float>(2 * lo - 1)));
      CHECK(bits_equal(out2[g * 64 + 32 + l], static_cast<float>(2 * hi - 1)));
    }
  }
  float orc[256];
  pt10_oracle::dequantize_q4_K(blk, orc);
  for (int j = 0; j < 256; ++j) CHECK(std::memcmp(&out2[j], &orc[j], 4) == 0);
}

void test_q5_k_hand() {
  // block = { fp16 d; fp16 dmin; scales[12]; qh[32]; qs[128] }
  // scales 全 (1,2)，d=1, dmin=1 → v = q5 - 2；ql 全 0 → q5 = (qh 第 5 位) ? 16 : 0。
  std::uint8_t blk[176] = {0};
  put_half(blk, 0x00, 0x3C);
  put_half(blk + 2, 0x00, 0x3C);
  fill_scales_sc1_m2(blk + 4);
  std::uint8_t* qh = blk + 16;
  std::uint8_t* ql = blk + 48;
  for (int t = 0; t < 128; ++t) ql[t] = 0;
  // 每组 64 元素用掩码 u1/u2 = {1,2}, {4,8}, {16,32}, {64,128}，qh 不随组推进：
  //   qh[0]=0xFF 让 4 组的低位/高位第 5 位全开；
  //   qh[1]=0x01 -> 只组 0 低位；qh[2]=0x02 -> 只组 0 高位；qh[3]=0x04 -> 只组 1 低位；
  //   qh[4]=0x08 -> 只组 1 高位；qh[5]=0x10 -> 组 2 低位；qh[6]=0x20 -> 组 2 高位；
  //   qh[7]=0x40 -> 组 3 低位；qh[8]=0x80 -> 组 3 高位。
  qh[0] = 0xFF;
  qh[1] = 0x01;
  qh[2] = 0x02;
  qh[3] = 0x04;
  qh[4] = 0x08;
  qh[5] = 0x10;
  qh[6] = 0x20;
  qh[7] = 0x40;
  qh[8] = 0x80;
  float out[256];
  pt10::decode_block_q5_k(blk, out);
  int n14 = 0;
  for (int j = 0; j < 256; ++j) {
    if (bits_equal(out[j], 14.0f)) ++n14;
    else CHECK(bits_equal(out[j], -2.0f));
  }
  CHECK_EQ(n14, 16);  // 8 个来自 qh[0]（4 组 ×高低）+ 8 个来自 qh[1..8] 各自对应的组/半
  CHECK(bits_equal(out[0], 14.0f));    // 组0 低位 l=0
  CHECK(bits_equal(out[1], 14.0f));    // 组0 低位 l=1
  CHECK(bits_equal(out[32], 14.0f));   // 组0 高位 l=0
  CHECK(bits_equal(out[34], 14.0f));   // 组0 高位 l=2 (qh[2]=0x02)
  CHECK(bits_equal(out[64], 14.0f));   // 组1 低位 l=0
  CHECK(bits_equal(out[67], 14.0f));   // 组1 低位 l=3 (qh[3]=0x04)
  CHECK(bits_equal(out[96], 14.0f));   // 组1 高位 l=0
  CHECK(bits_equal(out[100], 14.0f));  // 组1 高位 l=4 (qh[4]=0x08)
  CHECK(bits_equal(out[128], 14.0f));  // 组2 低位 l=0
  CHECK(bits_equal(out[133], 14.0f));  // 组2 低位 l=5 (qh[5]=0x10)
  CHECK(bits_equal(out[160], 14.0f));  // 组2 高位 l=0
  CHECK(bits_equal(out[166], 14.0f));  // 组2 高位 l=6 (qh[6]=0x20)
  CHECK(bits_equal(out[192], 14.0f));  // 组3 低位 l=0
  CHECK(bits_equal(out[199], 14.0f));  // 组3 低位 l=7 (qh[7]=0x40)
  CHECK(bits_equal(out[224], 14.0f));  // 组3 高位 l=0
  CHECK(bits_equal(out[232], 14.0f));  // 组3 高位 l=8 (qh[8]=0x80)
  CHECK(bits_equal(out[2], -2.0f));
  float orc[256];
  pt10_oracle::dequantize_q5_K(blk, orc);
  for (int j = 0; j < 256; ++j) CHECK(std::memcmp(&out[j], &orc[j], 4) == 0);
}

void test_q6_k_hand() {
  // block = { ql[128]; qh[64]; int8 sc[16]; fp16 d }；d 在块尾 offset 208。
  // 子测 1：ql=qh=0（q=-32），sc = {1..16}，d=1.0，验证 super-block 分组与 is+{0,2,4,6} 取 scale。
  std::uint8_t blk[210] = {0};
  for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<std::uint8_t>(i + 1);
  put_half(blk + 208, 0x00, 0x3C);  // d = 1.0
  float out[256];
  pt10::decode_block_q6_k(blk, out);
  for (int l = 0; l < 32; ++l) {
    const int is = l / 16;  // 0 或 1
    // 前半块（n=0）：sc 基址 0 → sc[is], sc[is+2], sc[is+4], sc[is+6] = is+1, is+3, is+5, is+7
    const int b0 = is + 1, b1 = is + 3, b2 = is + 5, b3 = is + 7;
    CHECK(bits_equal(out[l + 0], static_cast<float>(b0 * -32)));
    CHECK(bits_equal(out[l + 32], static_cast<float>(b1 * -32)));
    CHECK(bits_equal(out[l + 64], static_cast<float>(b2 * -32)));
    CHECK(bits_equal(out[l + 96], static_cast<float>(b3 * -32)));
  }
  for (int l = 0; l < 32; ++l) {
    const int is = l / 16;
    const int b0 = 8 + is + 1, b1 = 8 + is + 3, b2 = 8 + is + 5, b3 = 8 + is + 7;
    CHECK(bits_equal(out[128 + l + 0], static_cast<float>(b0 * -32)));
    CHECK(bits_equal(out[128 + l + 32], static_cast<float>(b1 * -32)));
    CHECK(bits_equal(out[128 + l + 64], static_cast<float>(b2 * -32)));
    CHECK(bits_equal(out[128 + l + 96], static_cast<float>(b3 * -32)));
  }
  // 具体字面点：out[0] = 1*-32 = -32；out[32] = 3*-32 = -96；out[48] = 3*-32（l=16,is=1,b1=4 → -128）
  CHECK(bits_equal(out[0], -32.0f));
  CHECK(bits_equal(out[32], -96.0f));
  CHECK(bits_equal(out[48], -128.0f));
  CHECK(bits_equal(out[128], 9 * -32.0f));
  CHECK(bits_equal(out[128 + 48], 12 * -32.0f));

  // 子测 2：ql/qh 选位。d=1，sc 全 1；l=0：
  //   qh[0] = 0b11100100: q1=0(低2位), q2=1, q3=2, q4=3；ql[0]=0x15(低5 高1)，ql[32]=0x0A
  //   q1 = (5 | 0<<4) - 32 = -27
  //   q2 = (10 | 1<<4) - 32 = 26 - 32 = -6
  //   q3 = (1 | 2<<4) - 32 = 33 - 32 = 1
  //   q4 = (0 | 3<<4) - 32 = 48 - 32 = 16
  // 用 sc[0]=1, sc[2]=3, sc[4]=5, sc[6]=7（其余 0）-> out[0]=-27, out[32]=3*-6=-18,
  //   out[64]=5*1=5, out[96]=7*16=112
  std::uint8_t blk2[210] = {0};
  blk2[0] = 0x15;
  blk2[32] = 0x0A;
  blk2[128] = 0xE4;
  const std::int8_t sc2[16] = {1, 0, 3, 0, 5, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 16; ++i) blk2[192 + i] = static_cast<std::uint8_t>(sc2[i]);
  put_half(blk2 + 208, 0x00, 0x3C);
  float out2[256];
  pt10::decode_block_q6_k(blk2, out2);
  CHECK(bits_equal(out2[0], -27.0f));
  CHECK(bits_equal(out2[32], -18.0f));
  CHECK(bits_equal(out2[64], 5.0f));
  CHECK(bits_equal(out2[96], 112.0f));
  float orc[256];
  pt10_oracle::dequantize_q6_K(blk2, orc);
  for (int j = 0; j < 256; ++j) CHECK(std::memcmp(&out2[j], &orc[j], 4) == 0);
}

// ---- 随机块：逐位对拍 oracle ----
template <typename OracleFn>
void fuzz_block(std::uint32_t ggml_type, std::size_t block_bytes, std::size_t block_elems,
                OracleFn oracle, int iters) {
  Rng rng;
  std::uint8_t blk[256];
  float got[256];
  float want[256];
  for (int it = 0; it < iters; ++it) {
    for (std::size_t i = 0; i < block_bytes; ++i) blk[i] = static_cast<std::uint8_t>(rng.next() & 0xFF);
    // 让 fp16 scale 落在正常范围（指数 1..30），避免 NaN 让 memcmp 语义复杂。
    blk[0] = static_cast<std::uint8_t>(rng.next() & 0xFF);
    blk[1] = static_cast<std::uint8_t>((blk[1] & 0x80) | (static_cast<unsigned>((rng.next() % 26) + 2) << 2) | (blk[1] & 0x03));
    pt10::decode_block(ggml_type, blk, got);
    oracle(blk, want);
    bool same = true;
    for (std::size_t j = 0; j < block_elems; ++j) {
      if (std::memcmp(&got[j], &want[j], sizeof(float)) != 0) same = false;
    }
    CHECK(same);
  }
}

void test_fuzz_vs_oracle() {
  fuzz_block(8, 34, 32, [](const std::uint8_t* b, float* o) { pt10_oracle::dequantize_q8_0(b, o); }, 200);
  fuzz_block(20, 18, 32, [](const std::uint8_t* b, float* o) { pt10_oracle::dequantize_iq4_nl(b, o); }, 200);
  fuzz_block(12, 144, 256, [](const std::uint8_t* b, float* o) { pt10_oracle::dequantize_q4_K(b, o); }, 200);
  fuzz_block(13, 176, 256, [](const std::uint8_t* b, float* o) { pt10_oracle::dequantize_q5_K(b, o); }, 200);
  fuzz_block(14, 210, 256, [](const std::uint8_t* b, float* o) { pt10_oracle::dequantize_q6_K(b, o); }, 200);
}

// ---- 不支持类型 / 标量原样拷贝 / decode_tensor ----

void test_unsupported_and_raw() {
  // 协调器裁决：除 Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL（+F16/F32/BF16 原样）之外一律 Unsupported。
  const std::uint32_t unsupported[] = {2 /*Q4_0*/, 3 /*Q4_1*/, 6 /*Q5_0*/, 7 /*Q5_1*/, 9 /*Q8_1*/,
                                       10 /*Q2_K*/, 11 /*Q3_K*/, 15 /*Q8_K*/, 16 /*IQ2_XXS*/,
                                       17 /*IQ2_XS*/, 18 /*IQ3_XXS*/, 19 /*IQ1_S*/, 21 /*IQ3_S*/,
                                       22 /*IQ2_S*/, 23 /*IQ4_XS*/, 29 /*IQ1_M*/, 99 /*unknown*/};
  std::uint8_t blk[256] = {0};
  float tmp[256];
  for (const std::uint32_t t : unsupported) {
    CHECK(!pt10::ggml_type_decodable(t));
    CHECK_THROWS_CODE(pt10::decode_block(t, blk, tmp), Error::Code::Unsupported);
    std::vector<std::byte> out;
    CHECK(!pt10::decode_tensor_raw(t, 32, blk, sizeof(blk), out));
  }
  // 标量原样拷贝：F32
  std::vector<std::uint8_t> f32(16);
  for (int i = 0; i < 16; ++i) f32[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(i * 7 + 1);
  std::vector<std::byte> out;
  CHECK(pt10::decode_tensor_raw(0, 4, f32.data(), f32.size(), out));
  CHECK_EQ(out.size(), std::size_t(16));
  CHECK(std::memcmp(out.data(), f32.data(), 16) == 0);
  // F16 / BF16 / I8 / I32 原样
  for (const std::uint32_t t : {1u, 30u, 24u, 26u}) {
    const std::uint64_t nelem = (t == 26u) ? 2 : 8;
    std::vector<std::byte> o2;
    CHECK(pt10::decode_tensor_raw(t, nelem, f32.data(), 16, o2));
    CHECK_EQ(o2.size(), static_cast<std::size_t>(t == 26u ? 8 : (t == 1u || t == 30u ? 16 : 8)));
  }
  // nelem 不是块元素整数倍 -> InvalidArgument
  CHECK_THROWS_CODE(pt10::decode_tensor_raw(8, 33, blk, 64, out), Error::Code::InvalidArgument);
  // 字节不足 -> Io
  CHECK_THROWS_CODE(pt10::decode_tensor_raw(8, 32, blk, 33, out), Error::Code::Io);

  // TensorInfo 通道：Q4_0 -> false（Unsupported）；F16 -> 原样；Q8_0 -> F32 流
  TensorInfo ti;
  ti.name = "t";
  ti.dtype = DType::Q4_0;
  ti.shape = pt10::Shape({32});
  ti.n_bytes = 18;
  CHECK(!pt10::decode_tensor(ti, blk, out));
  ti.dtype = DType::F16;
  ti.shape = pt10::Shape({8});
  ti.n_bytes = 16;
  CHECK(pt10::decode_tensor(ti, f32.data(), out));
  CHECK_EQ(out.size(), std::size_t(16));

  // 合成 GGUF：Q8_0 张量 decode_to_cpu 得 F32 流；Q4_0 张量报 Error{Unsupported}
  TempDir dir("decode");
  GgufBuilder b;
  b.kv_string("general.architecture", "qwen4exp");
  {
    std::vector<std::uint8_t> q8(34, 0);
    put_half(q8.data(), 0x00, 0x3C);  // d = 1
    q8[2] = 5;
    q8[3] = static_cast<std::uint8_t>(-3);
    b.add_tensor("blk.0.ok.weight", 8, {32}, q8);
    std::vector<std::uint8_t> q4(18, 0);
    b.add_tensor("blk.0.bad.weight", 2, {32}, q4);  // Q4_0：不支持
  }
  const std::string p = dir.file("decode.gguf");
  b.write_to(p);
  pt10::GgufFile f = pt10::GgufFile::open(p);
  pt10::CpuTensor ok = f.decode_to_cpu("blk.0.ok.weight");
  CHECK(ok.dtype == DType::F32);
  CHECK_EQ(ok.bytes.size(), std::size_t(128));
  const float* fp = reinterpret_cast<const float*>(ok.bytes.data());
  CHECK(bits_equal(fp[0], 5.0f));
  CHECK(bits_equal(fp[1], -3.0f));
  CHECK_THROWS_CODE(f.decode_to_cpu("blk.0.bad.weight"), Error::Code::Unsupported);
}

// ---- 真实权重块抽样（只读若干块，不整读权重）----

bool read_at(const std::string& path, std::uint64_t offset, std::uint8_t* buf, std::size_t n) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(n));
  return in.gcount() == static_cast<std::streamsize>(n);
}

void test_real_blocks(const std::string& gguf_path) {
  pt10::GgufFile f = pt10::GgufFile::open(gguf_path);
  struct Probe {
    const char* name;
    std::uint32_t type;
    std::size_t block_bytes;
    std::size_t block_elems;
  };
  // 真实 text 权重里的 5 种块量类型各抽一个张量
  const Probe probes[] = {
      {"blk.0.ffn_gate_exps.weight", 12, 144, 256},  // Q4_K
      {"blk.0.ffn_down_exps.weight", 13, 176, 256},  // Q5_K
      {"blk.0.attn_qkv_gate.weight", 8, 34, 32},     // Q8_0
      {"token_embd.weight", 20, 18, 32},             // IQ4_NL
  };
  // Q6_K：output.weight 是 Q6_K；blk.16.ffn_down_exps 也是 Q6_K
  {
    const TensorInfo* t = f.find("output.weight");
    CHECK(t != nullptr);
    if (t != nullptr) {
      CHECK(t->dtype == DType::Q6_K);
      std::uint8_t blk[210];
      float got[256], orc[256];
      for (int k = 0; k < 3; ++k) {
        CHECK(read_at(gguf_path, t->file_offset + static_cast<std::uint64_t>(k * 210), blk, 210));
        pt10::decode_block(14, blk, got);
        pt10_oracle::dequantize_q6_K(blk, orc);
        CHECK(std::memcmp(got, orc, sizeof(got)) == 0);
      }
    }
  }
  for (const Probe& pr : probes) {
    const TensorInfo* t = f.find(pr.name);
    CHECK(t != nullptr);
    if (t == nullptr) continue;
    std::uint8_t blk[256];
    float got[256], orc[256];
    const std::uint64_t span = t->n_bytes;
    const int probes_n = span / pr.block_bytes > 3 ? 3 : static_cast<int>(span / pr.block_bytes);
    for (int k = 0; k < probes_n; ++k) {
      CHECK(read_at(gguf_path, t->file_offset + static_cast<std::uint64_t>(k) * pr.block_bytes, blk,
                    pr.block_bytes));
      pt10::decode_block(pr.type, blk, got);
      switch (pr.type) {
        case 12: pt10_oracle::dequantize_q4_K(blk, orc); break;
        case 13: pt10_oracle::dequantize_q5_K(blk, orc); break;
        case 8: pt10_oracle::dequantize_q8_0(blk, orc); break;
        case 20: pt10_oracle::dequantize_iq4_nl(blk, orc); break;
        default: break;
      }
      bool same = true;
      for (std::size_t j = 0; j < pr.block_elems; ++j) {
        if (std::memcmp(&got[j], &orc[j], 4) != 0) same = false;
      }
      CHECK(same);
    }
  }
  // 真实小张量全量 decode_to_cpu（不超过 1 MiB 量级）：
  //   blk.0.ssm_beta_alpha.weight = Q8_0 [2048,64] -> 131072 elems -> 512 KiB F32
  //   blk.0.ffn_gate_inp.weight   = F32 [2048,256] -> 2 MiB 原样
  //   blk.1.ple_conv1d.weight     = F16 [4,8192] -> 64 KiB 原样
  {
    const TensorInfo* t = f.find("blk.0.ssm_beta_alpha.weight");
    CHECK(t != nullptr);
    if (t != nullptr && t->dtype == DType::Q8_0 && t->shape.nelement() == 131072) {
      pt10::CpuTensor c = f.decode_to_cpu("blk.0.ssm_beta_alpha.weight");
      CHECK(c.dtype == DType::F32);
      CHECK_EQ(c.bytes.size(), std::size_t(131072 * 4));
      // 头 32 个元素与原始块手工重算一致：v[j] = int8(qs[j]) * d
      std::uint8_t blk[34];
      CHECK(read_at(gguf_path, t->file_offset, blk, 34));
      const float d = pt10::f16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
      const float* got = reinterpret_cast<const float*>(c.bytes.data());
      bool ok = true;
      for (int j = 0; j < 32; ++j) {
        const float want = static_cast<float>(static_cast<std::int8_t>(blk[2 + j])) * d;
        if (std::memcmp(&got[j], &want, 4) != 0) ok = false;
      }
      CHECK(ok);
    }
  }
  {
    const TensorInfo* t = f.find("blk.1.ple_conv1d.weight");
    CHECK(t != nullptr);
    if (t != nullptr && t->dtype == DType::F16) {
      pt10::CpuTensor c = f.decode_to_cpu("blk.1.ple_conv1d.weight");
      CHECK(c.dtype == DType::F16);
      CHECK_EQ(c.bytes.size(), std::size_t(t->n_bytes));
    }
  }
  {
    const TensorInfo* t = f.find("token_embd.weight");
    CHECK(t != nullptr);
    if (t != nullptr) {
      CHECK(t->dtype == DType::IQ4_NL);
      // 只解前 2 块（32 元素）验证通道：不从文件解码整张（0.474 GiB -> 2 GB F32）。
      CHECK_EQ(t->n_bytes, static_cast<std::uint64_t>(508559360 / 32) * 18);
    }
  }
}

}  // namespace

// 由 pt10_test_gguf 的 main（test_header.cpp）调用；失败数累计在 pt10test::failures()。
int run_decode_tests() {
  test_q8_0_hand();
  test_iq4_nl_hand();
  test_q4_k_scale_packing();
  test_q4_k_hand();
  test_q5_k_hand();
  test_q6_k_hand();
  test_fuzz_vs_oracle();
  test_unsupported_and_raw();

  // 真实 bundle：默认 WS-DEVGUET 路径；文件不存在时 SKIP（不 FAIL）。
  const char* kDefaultText =
      "/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
      "Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf";
  const char* env = std::getenv("PT10_QWEN4_TEXT_GGUF");
  const std::string real_path = (env != nullptr && env[0] != '\0') ? env : kDefaultText;
  if (std::filesystem::exists(real_path)) {
    test_real_blocks(real_path);
    std::cout << "[real] sampled real-weight blocks from " << real_path << "\n";
  } else {
    std::cout << "[skip] real GGUF not found: " << real_path << "\n";
  }
  return 0;
}
