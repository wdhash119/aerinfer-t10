// SPDX-License-Identifier: Apache-2.0
// Shape / CpuTensor / slice_rows / F16 位操作。F16 转换转写自 shale
// engine/include/strata/artifact/dequant.hpp 的 fp16_to_fp32（MIT，含次正规数
// 处理）；f32_to_f16 为本仓库自写（round-to-nearest-even，含次正规与溢出）。
#include "pt10/tensor.hpp"

#include <cstring>

namespace pt10 {

std::uint64_t Shape::nelement() const noexcept {
  std::uint64_t n = 1;
  for (const std::uint64_t d : dims) n *= d;
  return n;
}

namespace {

// 行轴约定（与 GGUF 目录、TensorInfo::n_bytes、docs/CONTRACTS.md 同一口径）：
//   dims[0] = ne[0] = 一行的连续元素数（GGUF 最快变化维）
//   dims[1] = ne[1] = 行数
//   行跨距 = dtype_row_bytes(dtype, dims[0])（块量化按整块向上取整）
// 依据：src/gguf/gguf_file.cpp 算 TensorInfo::n_bytes 用 cols=dims[0]、rows=nelem/dims[0]、
// rb=ggml_row_bytes(type, cols)，两者不一致就会静默切错轴（非方阵张量如 token_embd.weight
// IQ4_NL [2048,248320]：行跨距 1152 B，不是 64 B）。
// 1D/0D：整个张量视为 1 行（行跨距 = 全字节），行号只允许 0/1。
// ≥ 3D：只沿线性行轴（宽 ne[0]）切，行数上界取 dims[1]，结果形状也只改写 dims[1]；
// 高维的展开不在本 API 里表达。
std::uint64_t row_count(const Shape& shape) {
  return shape.dims.size() < 2 ? 1 : shape.dims[1];
}

// slice_rows 需要 dtype 的行跨距，但 TensorRef 不带 TensorInfo；这里用
// shape.dims[0]（=ne[0]）+ dtype 几何重算，与 GgufFile 写 n_bytes 时同一函数、同一轴。
std::size_t ref_row_bytes(const TensorRef& src) {
  const std::uint64_t cols = src.shape.dims.empty() ? src.shape.nelement() : src.shape.dims[0];
  return dtype_row_bytes(src.dtype, cols);
}

// 把结果形状的行轴改成本次切出的行数。1D/0D 没有行轴那一维可改（行数只能为 0 或 1，
// 空切片保留原形状但字节数为 0）。
void set_row_count(Shape& shape, std::uint64_t rows) {
  if (shape.dims.size() >= 2) shape.dims[1] = rows;
}

}  // namespace

TensorRef slice_rows(const TensorRef& src, std::uint64_t row_begin, std::uint64_t row_end) {
  const std::uint64_t rows = row_count(src.shape);
  if (row_begin > row_end || row_end > rows) {
    throw Error(Error::Code::InvalidArgument, "slice_rows out of range",
                "rows=" + std::to_string(rows) + " begin=" + std::to_string(row_begin) +
                    " end=" + std::to_string(row_end));
  }
  const std::size_t stride = ref_row_bytes(src);
  if (src.layout == Layout::BlockPacked) {
    // 块边界纪律：每行必须是整块，否则行边界落在块内部，切出来的是半块。
    const std::size_t bb = dtype_block_bytes(src.dtype);
    if (bb == 0 || stride % bb != 0) {
      throw Error(Error::Code::Contract, "slice_rows on BlockPacked needs whole-block rows",
                  "row stride " + std::to_string(stride) + " is not a multiple of block bytes " +
                      std::to_string(bb) + " for tensor " + src.name);
    }
  }
  TensorRef out;
  out.dtype = src.dtype;
  out.shape = src.shape;
  set_row_count(out.shape, row_end - row_begin);
  out.layout = src.layout;
  out.name = src.name;
  char* base = static_cast<char*>(src.buf.data());
  out.buf = DeviceBuffer(base + static_cast<std::size_t>(row_begin) * stride,
                         static_cast<std::size_t>(row_end - row_begin) * stride, src.buf.device());
  return out;
}

CpuTensor slice_rows_cpu(const CpuTensor& src, std::uint64_t row_begin, std::uint64_t row_end) {
  const std::uint64_t rows = row_count(src.shape);
  if (row_begin > row_end || row_end > rows) {
    throw Error(Error::Code::InvalidArgument, "slice_rows_cpu out of range",
                "rows=" + std::to_string(rows) + " begin=" + std::to_string(row_begin) +
                    " end=" + std::to_string(row_end));
  }
  // 行宽 = dims[0]（=ne[0]）。decode_to_cpu 的输出按 GGUF 线性顺序排元素（块量化解码后
  // 是 F32 流，每元素 4 B），所以行跨距 = dims[0] * 元素字节数。
  const std::uint64_t cols = src.shape.dims.empty() ? src.shape.nelement() : src.shape.dims[0];
  const std::size_t elem = dtype_is_block_quantized(src.dtype)
                              ? 4  // decode_to_cpu 对块量化输出 F32
                              : dtype_block_bytes(src.dtype);
  if (elem == 0) return src;  // Unknown：原样返回
  const std::size_t stride = static_cast<std::size_t>(cols) * elem;
  CpuTensor out;
  out.dtype = src.dtype;
  out.shape = src.shape;
  set_row_count(out.shape, row_end - row_begin);
  out.name = src.name;
  const std::byte* base = src.bytes.data();
  out.bytes.assign(base + static_cast<std::size_t>(row_begin) * stride,
                   base + static_cast<std::size_t>(row_end) * stride);
  return out;
}

// ---- F16 ----

// 转写自 shale dequant.hpp 的 fp16_to_fp32（含次正规数与 inf/nan 路径）。
float f16_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = (std::uint32_t)(bits >> 15) & 1u;
  std::uint32_t exp = (bits >> 10) & 0x1Fu;
  std::uint32_t man = bits & 0x3FFu;
  std::uint32_t f;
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

// f32 -> f16，round-to-nearest-even，支持次正规输出与 inf/NaN。
std::uint16_t f32_to_f16(float value) noexcept {
  std::uint32_t w;
  std::memcpy(&w, &value, 4);
  const std::uint32_t sign = (w >> 31) & 1u;
  const std::uint32_t exp = (w >> 23) & 0xFFu;
  const std::uint32_t man = w & 0x7FFFFFu;
  if (exp == 0xFF) {  // inf / NaN
    const std::uint16_t h = static_cast<std::uint16_t>((sign << 15) | 0x7C00u | (man ? 0x200u : 0u));
    return h;
  }
  const std::int32_t e16 = static_cast<std::int32_t>(exp) - 127 + 15;
  if (e16 >= 0x1F) {  // 溢出到 inf
    return static_cast<std::uint16_t>((sign << 15) | 0x7C00u);
  }
  if (e16 > 0) {  // 正规数：截断 13 位尾数，RNE
    std::uint32_t m10 = man >> 13;
    const std::uint32_t round_bit = (man >> 12) & 1u;
    const std::uint32_t sticky = man & 0x0FFFu;
    if (round_bit && (sticky || (m10 & 1u))) ++m10;
    if (m10 == 0x400u) {  // 舍入进位成下一个指数
      m10 = 0;
      return static_cast<std::uint16_t>((sign << 15) | static_cast<std::uint32_t>(e16 + 1) << 10);
    }
    return static_cast<std::uint16_t>((sign << 15) | (static_cast<std::uint32_t>(e16) << 10) | m10);
  }
  // 次正规（e16 <= 0）：目标 = round(value * 2^24)，value = (0x800000|man) * 2^(exp-150)
  const std::uint32_t mant = man | 0x800000u;
  const std::int32_t shift = 126 - static_cast<std::int32_t>(exp);  // 右移量
  std::uint32_t m10;
  if (shift >= 32) {
    m10 = (shift == 32 && man != 0) ? 1u : 0u;  // 恰好一半且非零 -> RNE 进位
  } else {
    m10 = mant >> shift;
    const std::uint32_t round_bit = (mant >> (shift - 1)) & 1u;
    const std::uint32_t sticky = (shift == 1) ? 0u : (mant & ((1u << (shift - 1)) - 1u));
    if (round_bit && (sticky || (m10 & 1u))) ++m10;
  }
  return static_cast<std::uint16_t>((sign << 15) | m10);
}

}  // namespace pt10
