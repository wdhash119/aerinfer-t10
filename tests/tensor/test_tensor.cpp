// SPDX-License-Identifier: Apache-2.0
// tests/tensor：DType 表（名字/块几何/标志位）、Shape、slice_rows*、F16 位操作。
// 全部为 CPU 主机侧测试，不碰 GPU。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "pt10/tensor.hpp"
#include "pt10/types.hpp"

namespace {

using pt10::CpuTensor;
using pt10::DType;
using pt10::Error;
using pt10::Shape;
using pt10::TensorRef;

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    ++g_checks;                                                                       \
    if (!(cond)) {                                                                    \
      ++g_failures;                                                                   \
      std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
    }                                                                                 \
  } while (0)

void check_dtype_table() {
  struct Row {
    DType dt;
    const char* name;
    std::size_t elems;
    std::size_t bytes;
    bool quant;
    bool floating;
  };
  // 块几何对照 ggml block_q* 定义（Q8_0 34B/32、Q4_K 144B/256、Q5_K 176B/256、
  // Q6_K 210B/256、IQ4_NL 18B/32 ...）。
  const Row rows[] = {
      {DType::U8, "U8", 1, 1, false, false},           {DType::I8, "I8", 1, 1, false, false},
      {DType::I32, "I32", 1, 4, false, false},         {DType::I64, "I64", 1, 8, false, false},
      {DType::F32, "F32", 1, 4, false, true},          {DType::F16, "F16", 1, 2, false, true},
      {DType::BF16, "BF16", 1, 2, false, true},        {DType::Q4_0, "Q4_0", 32, 18, true, false},
      {DType::Q8_0, "Q8_0", 32, 34, true, false},      {DType::Q4_K, "Q4_K", 256, 144, true, false},
      {DType::Q5_K, "Q5_K", 256, 176, true, false},    {DType::Q6_K, "Q6_K", 256, 210, true, false},
      {DType::Q2_K, "Q2_K", 256, 84, true, false},     {DType::IQ3_XXS, "IQ3_XXS", 256, 98, true, false},
      {DType::IQ4_XS, "IQ4_XS", 256, 136, true, false}, {DType::IQ4_NL, "IQ4_NL", 32, 18, true, false},
  };
  for (const Row& r : rows) {
    CHECK(pt10::to_string(r.dt) == r.name);
    DType back = DType::Unknown;
    CHECK(pt10::dtype_from_name(r.name, back));
    CHECK(back == r.dt);
    CHECK(pt10::dtype_block_elements(r.dt) == r.elems);
    CHECK(pt10::dtype_block_bytes(r.dt) == r.bytes);
    CHECK(pt10::dtype_is_block_quantized(r.dt) == r.quant);
    CHECK(pt10::dtype_is_floating(r.dt) == r.floating);
  }
  CHECK(pt10::to_string(DType::Unknown) == "Unknown");
  CHECK(pt10::dtype_block_elements(DType::Unknown) == 0);
  CHECK(pt10::dtype_block_bytes(DType::Unknown) == 0);
  CHECK(pt10::dtype_row_bytes(DType::Unknown, 100) == 0);
  DType dummy = DType::F32;
  CHECK(!pt10::dtype_from_name("Q4_1", dummy));
  CHECK(!pt10::dtype_from_name("", dummy));

  // 行字节：块量化按块向上取整
  CHECK(pt10::dtype_row_bytes(DType::Q8_0, 0) == 0);
  CHECK(pt10::dtype_row_bytes(DType::Q8_0, 32) == 34);
  CHECK(pt10::dtype_row_bytes(DType::Q8_0, 33) == 68);
  CHECK(pt10::dtype_row_bytes(DType::Q8_0, 64) == 68);
  CHECK(pt10::dtype_row_bytes(DType::Q4_K, 256) == 144);
  CHECK(pt10::dtype_row_bytes(DType::Q4_K, 512) == 288);
  CHECK(pt10::dtype_row_bytes(DType::Q5_K, 256) == 176);
  CHECK(pt10::dtype_row_bytes(DType::Q6_K, 256) == 210);
  CHECK(pt10::dtype_row_bytes(DType::IQ4_NL, 32) == 18);
  CHECK(pt10::dtype_row_bytes(DType::IQ4_NL, 2048) == 64 * 18);
  CHECK(pt10::dtype_row_bytes(DType::F32, 7) == 28);
  CHECK(pt10::dtype_row_bytes(DType::F16, 3) == 6);
  CHECK(pt10::dtype_row_bytes(DType::BF16, 3) == 6);
  CHECK(pt10::dtype_row_bytes(DType::I8, 5) == 5);
}

void check_shape() {
  Shape s({4, 2, 3});
  CHECK(s.nelement() == 24);
  CHECK(s.ndim() == 3);
  CHECK(!s.empty());
  Shape e;
  CHECK(e.empty());
  CHECK(e.nelement() == 1);
  CHECK(s == Shape({4, 2, 3}));
  CHECK(!(s == Shape({4, 2})));
  Shape d{{1, 2, 3, 4}};
  CHECK(d.nelement() == 24);
}

float f16v(std::uint16_t bits) { return pt10::f16_to_f32(bits); }

void check_f16() {
  CHECK(f16v(0x0000) == 0.0f);
  CHECK(std::signbit(f16v(0x8000)));
  CHECK(f16v(0x3C00) == 1.0f);
  CHECK(f16v(0xBC00) == -1.0f);
  CHECK(f16v(0x4000) == 2.0f);
  CHECK(f16v(0x3800) == 0.5f);
  CHECK(f16v(0x4200) == 3.0f);
  CHECK(f16v(0x7BFF) == 65504.0f);
  // 最大次正规 = 1023 * 2^-24；最小次正规 = 2^-24
  CHECK(f16v(0x03FF) == std::ldexp(1023.0f, -24));
  CHECK(f16v(0x0001) == std::ldexp(1.0f, -24));
  CHECK(f16v(0x8001) == -std::ldexp(1.0f, -24));
  CHECK(std::isinf(f16v(0x7C00)) && f16v(0x7C00) > 0);
  CHECK(std::isinf(f16v(0xFC00)) && f16v(0xFC00) < 0);
  CHECK(std::isnan(f16v(0x7E00)));
  // 0x3555 = 1365/4096 = 0.333251953125（精确）
  CHECK(f16v(0x3555) == 0.333251953125f);

  using u16 = std::uint16_t;
  CHECK(pt10::f32_to_f16(0.0f) == u16(0x0000));
  CHECK(pt10::f32_to_f16(-0.0f) == u16(0x8000));
  CHECK(pt10::f32_to_f16(1.0f) == u16(0x3C00));
  CHECK(pt10::f32_to_f16(-1.0f) == u16(0xBC00));
  CHECK(pt10::f32_to_f16(2.0f) == u16(0x4000));
  CHECK(pt10::f32_to_f16(0.5f) == u16(0x3800));
  CHECK(pt10::f32_to_f16(65504.0f) == u16(0x7BFF));
  CHECK(pt10::f32_to_f16(65520.0f) == u16(0x7C00));  // 溢出 -> inf
  CHECK(pt10::f32_to_f16(-70000.0f) == u16(0xFC00));
  // RNE 次正规 / tie-to-even
  CHECK(pt10::f32_to_f16(std::ldexp(1.0f, -24)) == u16(0x0001));
  CHECK(pt10::f32_to_f16(std::ldexp(1.0f, -25)) == u16(0x0000));   // tie -> 偶数 0
  CHECK(pt10::f32_to_f16(std::ldexp(3.0f, -25)) == u16(0x0002));   // 1.5*2^-24 -> 偶数 2
  CHECK(pt10::f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == u16(0x3C00));   // tie -> 偶数尾数
  CHECK(pt10::f32_to_f16(1.0f + 3.0f * std::ldexp(1.0f, -11)) == u16(0x3C02));
  // f16 -> f32 -> f16 往返精确（跳过 NaN）
  bool roundtrip_ok = true;
  for (unsigned bits = 0; bits <= 0xFFFFu; ++bits) {
    if ((bits >> 10 & 0x1Fu) == 0x1Fu && (bits & 0x3FFu) != 0) continue;  // NaN
    const float f = pt10::f16_to_f32(static_cast<std::uint16_t>(bits));
    const std::uint16_t back = pt10::f32_to_f16(f);
    if (back != static_cast<std::uint16_t>(bits)) roundtrip_ok = false;
  }
  CHECK(roundtrip_ok);
}

void check_slices() {
  // F32 {3,4}：3 行 × 16 字节
  CpuTensor src;
  src.dtype = DType::F32;
  src.shape = Shape({3, 4});
  src.name = "f32";
  src.bytes.resize(3 * 4 * 4);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      const float v = static_cast<float>(r * 10 + c);
      std::memcpy(src.bytes.data() + (static_cast<std::size_t>(r) * 4 + static_cast<std::size_t>(c)) * 4,
                  &v, 4);
    }
  }
  const CpuTensor mid = pt10::slice_rows_cpu(src, 1, 3);
  CHECK(mid.dtype == DType::F32);
  CHECK(mid.shape == Shape({2, 4}));
  CHECK(mid.bytes.size() == 32);
  const float* p = reinterpret_cast<const float*>(mid.bytes.data());
  CHECK(p[0] == 10.0f);
  CHECK(p[4] == 20.0f);
  CHECK(p[7] == 23.0f);
  const CpuTensor empty = pt10::slice_rows_cpu(src, 2, 2);
  CHECK(empty.shape == Shape({0, 4}));
  CHECK(empty.bytes.empty());
  bool threw = false;
  try {
    (void)pt10::slice_rows_cpu(src, 2, 1);
  } catch (const Error& e) {
    threw = e.code() == Error::Code::InvalidArgument;
  }
  CHECK(threw);
  threw = false;
  try {
    (void)pt10::slice_rows_cpu(src, 0, 4);
  } catch (const Error& e) {
    threw = e.code() == Error::Code::InvalidArgument;
  }
  CHECK(threw);

  // TensorRef slice：Q8_0 {4 行, 64 列} → 行跨距 68 字节
  std::vector<std::uint8_t> backing(4 * 68, 0);
  for (std::size_t i = 0; i < backing.size(); ++i) backing[i] = static_cast<std::uint8_t>(i & 0xFF);
  TensorRef ref;
  ref.buf = pt10::DeviceBuffer(backing.data(), backing.size(), 0);
  ref.dtype = DType::Q8_0;
  ref.shape = Shape({4, 64});
  ref.layout = pt10::Layout::RowMajor;
  ref.name = "q8";
  const TensorRef s = pt10::slice_rows(ref, 1, 3);
  CHECK(s.shape == Shape({2, 64}));
  CHECK(s.buf.bytes() == 2 * 68);
  CHECK(s.buf.data() == static_cast<void*>(backing.data() + 68));
  CHECK(s.dtype == DType::Q8_0);
  CHECK(s.layout == pt10::Layout::RowMajor);
  threw = false;
  try {
    (void)pt10::slice_rows(ref, 0, 5);
  } catch (const Error& e) {
    threw = e.code() == Error::Code::InvalidArgument;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  check_dtype_table();
  check_shape();
  check_f16();
  check_slices();
  std::cout << "pt10_test_tensor: checks=" << g_checks << " failures=" << g_failures << "\n";
  return g_failures == 0 ? 0 : 1;
}
