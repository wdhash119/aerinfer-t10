// SPDX-License-Identifier: Apache-2.0
// tests/tensor：DType 表（名字/块几何/标志位）、Shape、slice_rows*、F16 位操作。
// 全部为 CPU 主机侧测试，不碰 GPU（slice_rows 只搬 DeviceBuffer 里的地址）。
// 切片用例一律用非方阵（dims[0] != dims[1]）：方阵会让两种行轴约定给出同样字节，测不出错。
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

// 断言表达式抛出 Error{want}。返回 true 表示行为符合预期，供 CHECK 直接用。
template <typename F>
bool throws_code(F&& fn, Error::Code want) {
  try {
    fn();
  } catch (const Error& e) {
    return e.code() == want;
  } catch (...) {
    return false;
  }
  return false;
}

// 主机侧 CpuTensor 行切片：非方阵、转置对照、1D 边界、越界报错。
void check_slices_cpu() {
  // dims = {4,3}：ne[0]=4 → 每行 4 个 float（行跨距 16 B），ne[1]=3 → 3 行。
  // 字节按 GGUF 线性序写入：元素 (i0,i1) 在 (i1*4 + i0)*4。
  CpuTensor src;
  src.dtype = DType::F32;
  src.shape = Shape({4, 3});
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
  CHECK(mid.shape == Shape({4, 2}));      // 行数落在 dims[1]
  CHECK(mid.bytes.size() == 2 * 4 * 4);   // 行跨距 = dims[0]*4 = 16 B（旧口径会算成 12 B）
  const float* p = reinterpret_cast<const float*>(mid.bytes.data());
  CHECK(p[0] == 10.0f);  // 第 1 行首元素
  CHECK(p[3] == 13.0f);  // 第 1 行末元素
  CHECK(p[4] == 20.0f);  // 第 2 行首元素
  CHECK(p[7] == 23.0f);  // 第 2 行末元素
  const CpuTensor last = pt10::slice_rows_cpu(src, 2, 3);
  CHECK(last.bytes.size() == 16);
  CHECK(std::memcmp(last.bytes.data(), src.bytes.data() + 2 * 16, 16) == 0);
  const CpuTensor empty = pt10::slice_rows_cpu(src, 2, 2);
  CHECK(empty.shape == Shape({4, 0}));
  CHECK(empty.bytes.empty());
  CHECK(throws_code([&] { (void)pt10::slice_rows_cpu(src, 2, 1); }, Error::Code::InvalidArgument));
  CHECK(throws_code([&] { (void)pt10::slice_rows_cpu(src, 0, 4); }, Error::Code::InvalidArgument));

  // 同一批字节换个 ne：{3,4} = 每行 3 个 float（12 B）、共 4 行。
  // 与上面一组对照，直接把「行轴 = dims[1]」钉住：旧口径会把首行读成 16 B。
  CpuTensor transposed = src;
  transposed.shape = Shape({3, 4});
  const CpuTensor head = pt10::slice_rows_cpu(transposed, 0, 1);
  CHECK(head.shape == Shape({3, 1}));
  CHECK(head.bytes.size() == 12);
  const float* q = reinterpret_cast<const float*>(head.bytes.data());
  CHECK(q[0] == 0.0f && q[1] == 1.0f && q[2] == 2.0f);

  // 1D：整个张量就是 1 行，行跨距 = 全部字节。旧口径把 dims[0] 当行数，
  // 会允许 (0,2) 切出 64 B（超出张量尾部 32 B）而不报错。
  CpuTensor vec;
  vec.dtype = DType::F32;
  vec.shape = Shape({8});
  vec.name = "vec";
  vec.bytes.resize(8 * 4);
  for (std::size_t i = 0; i < vec.bytes.size(); ++i) vec.bytes[i] = static_cast<std::byte>(i);
  const CpuTensor whole = pt10::slice_rows_cpu(vec, 0, 1);
  CHECK(whole.bytes.size() == 32);
  CHECK(whole.bytes == vec.bytes);
  CHECK(whole.shape == Shape({8}));
  CHECK(pt10::slice_rows_cpu(vec, 1, 1).bytes.empty());
  CHECK(throws_code([&] { (void)pt10::slice_rows_cpu(vec, 0, 2); }, Error::Code::InvalidArgument));
}

// 块量化张量的设备视图行切片：Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_NL 各一个非方阵。
// 行跨距全部手写成字面常量（整块数 × 块字节），不调用 dtype_row_bytes，避免用实现验证实现。
void check_slices_quant() {
  struct QuantCase {
    DType dt;
    std::uint64_t cols;  // dims[0] = ne[0]
    std::uint64_t rows;  // dims[1] = ne[1]
    std::size_t stride;  // 手算行跨距
    std::size_t wrong;   // 把 dims[1] 当行宽会得到跨距（旧口径），必须与 stride 不同
  };
  const QuantCase cases[] = {
      {DType::Q4_K, 512, 3, 2 * 144, 1 * 144},   // 512/256=2 块 × 144 B
      {DType::Q5_K, 768, 4, 3 * 176, 1 * 176},   // 768/256=3 块 × 176 B
      {DType::Q6_K, 512, 3, 2 * 210, 1 * 210},   // 512/256=2 块 × 210 B
      {DType::Q8_0, 64, 4, 2 * 34, 1 * 34},      // 64/32=2 块 × 34 B
      {DType::IQ4_NL, 96, 7, 3 * 18, 1 * 18},    // 96/32=3 块 × 18 B
  };
  for (const QuantCase& c : cases) {
    CHECK(c.stride != c.wrong);  // 这个用例必须能分辨行轴，否则等于没测
    std::vector<std::uint8_t> backing(c.stride * static_cast<std::size_t>(c.rows));
    for (std::size_t i = 0; i < backing.size(); ++i) {
      backing[i] = static_cast<std::uint8_t>((i * 7 + 3) & 0xFF);
    }
    TensorRef ref;
    ref.dtype = c.dt;
    ref.shape = Shape({c.cols, c.rows});
    ref.layout = pt10::Layout::BlockPacked;
    ref.name = pt10::to_string(c.dt);
    ref.buf = pt10::DeviceBuffer(backing.data(), backing.size(), 0);

    const std::uint64_t take = 2;  // 每个用例都切第 1..3 行
    const TensorRef s = pt10::slice_rows(ref, 1, 1 + take);
    CHECK(s.shape == Shape({c.cols, take}));
    CHECK(s.buf.bytes() == take * c.stride);
    CHECK(s.buf.data() == static_cast<void*>(backing.data() + c.stride));
    CHECK(s.dtype == c.dt);
    CHECK(s.layout == pt10::Layout::BlockPacked);  // 不得偷改布局
    CHECK(s.name == ref.name);
    CHECK(std::memcmp(s.buf.data(), backing.data() + c.stride, take * c.stride) == 0);
    // 行跨距既等于按 dims[0] 手算值，也等于公开 helper 的口径（后者由 dtype 表用例钉住）
    CHECK(s.buf.bytes() / take == c.stride);
    CHECK(s.buf.bytes() / take == pt10::dtype_row_bytes(c.dt, c.cols));
    // 全切片：行跨距 × 行数 = 该张量在 GGUF 目录里的 n_bytes（整块行前提）
    const TensorRef all = pt10::slice_rows(ref, 0, c.rows);
    CHECK(all.buf.bytes() == backing.size());
    CHECK(all.buf.bytes() == c.stride * static_cast<std::size_t>(c.rows));
    CHECK(all.buf.data() == ref.buf.data());
    CHECK(all.shape == Shape({c.cols, c.rows}));
    CHECK(throws_code([&] { (void)pt10::slice_rows(ref, 0, c.rows + 1); }, Error::Code::InvalidArgument));
    CHECK(throws_code([&] { (void)pt10::slice_rows(ref, 2, 1); }, Error::Code::InvalidArgument));
  }

  // BlockPacked 但没有块几何（Unknown）：必须报 Error{Contract}，不能悄悄切。
  std::vector<std::uint8_t> unk(64, 0);
  TensorRef uref;
  uref.dtype = DType::Unknown;
  uref.shape = Shape({64, 4});
  uref.layout = pt10::Layout::BlockPacked;
  uref.name = "unknown";
  uref.buf = pt10::DeviceBuffer(unk.data(), unk.size(), 0);
  CHECK(throws_code([&] { (void)pt10::slice_rows(uref, 0, 1); }, Error::Code::Contract));

  // 真实模型尺度（只做地址算术，不解引用）：token_embd.weight 是 IQ4_NL [2048, 248320]。
  // 行跨距 = 64 块 × 18 B = 1152 B；n_bytes = 1152 × 248320 = 286,064,640 B
  //（= 508,559,360 元素 / 32 × 18，与 tests/gguf 对真实目录的断言一致）。
  std::vector<std::uint8_t> anchor(1, 0);
  TensorRef embd;
  embd.dtype = DType::IQ4_NL;
  embd.shape = Shape({2048, 248320});
  embd.layout = pt10::Layout::BlockPacked;
  embd.name = "token_embd.weight";
  embd.buf = pt10::DeviceBuffer(anchor.data(), 1152ull * 248320ull, 0);
  const TensorRef rows = pt10::slice_rows(embd, 1000, 1004);
  CHECK(rows.shape == Shape({2048, 4}));
  CHECK(rows.buf.bytes() == 4ull * 1152ull);
  CHECK(rows.buf.data() == static_cast<void*>(anchor.data() + 1000ull * 1152ull));
  CHECK(pt10::slice_rows(embd, 0, 248320).buf.bytes() == 1152ull * 248320ull);
  CHECK(throws_code([&] { (void)pt10::slice_rows(embd, 0, 248321); }, Error::Code::InvalidArgument));
}

// RowMajor 未量化张量的极端非方阵：真实权重 blk.1.ple_conv1d.weight 是 F16 [4, 8192]，
// 每行 4 个 F16 = 8 B、共 8192 行；旧口径看成「4 行 × 16384 B/行」，两个轴都错。
void check_slices_wide_rows() {
  std::vector<std::uint8_t> conv(4 * 8192 * 2);
  for (std::size_t i = 0; i < conv.size(); ++i) conv[i] = static_cast<std::uint8_t>((i * 11 + 5) & 0xFF);
  TensorRef ref;
  ref.dtype = DType::F16;
  ref.shape = Shape({4, 8192});
  ref.layout = pt10::Layout::RowMajor;
  ref.name = "ple_conv1d";
  ref.buf = pt10::DeviceBuffer(conv.data(), conv.size(), 0);
  const TensorRef head = pt10::slice_rows(ref, 0, 1);
  CHECK(head.shape == Shape({4, 1}));
  CHECK(head.buf.bytes() == 8);
  CHECK(std::memcmp(head.buf.data(), conv.data(), 8) == 0);
  const TensorRef tail = pt10::slice_rows(ref, 8191, 8192);
  CHECK(tail.buf.bytes() == 8);
  CHECK(tail.buf.data() == static_cast<void*>(conv.data() + 8191ull * 8ull));
  CHECK(std::memcmp(tail.buf.data(), conv.data() + 8191ull * 8ull, 8) == 0);
  const TensorRef all = pt10::slice_rows(ref, 0, 8192);
  CHECK(all.buf.bytes() == conv.size());  // 65536 B = 目录里的 n_bytes
  CHECK(throws_code([&] { (void)pt10::slice_rows(ref, 0, 8193); }, Error::Code::InvalidArgument));
}

void check_slices() {
  check_slices_cpu();
  check_slices_quant();
  check_slices_wide_rows();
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
