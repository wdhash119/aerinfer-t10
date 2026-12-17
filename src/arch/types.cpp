// SPDX-License-Identifier: Apache-2.0
// types.hpp 的实现：DType 名称表、块量化形状表与行字节计算。
// 块形状数值与 ggml-common.h 对齐（参照 ninfer-t10 src/core/qtype.h 的
// gguf_block_shape 表，2026-12-17 核对）；逐位门由 tests 对真实 bundle 把关。
#include "pt10/types.hpp"

#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>

namespace pt10 {
namespace {

struct DtypeInfo {
  DType dt;
  std::string_view name;   ///< 与 GGUF 类型名一致
  std::size_t block_elements;
  std::size_t block_bytes;  ///< 非块量化时为 0
  std::size_t element_bytes;  ///< 非块量化时每元素字节
};

// clang-format off
constexpr DtypeInfo kDtypeTable[] = {
  // { dt,        name,        block_elements, block_bytes, element_bytes }
  { DType::Unknown,  "Unknown",   1,  0, 0 },
  { DType::U8,       "U8",        1,  0, 1 },
  { DType::I8,       "I8",        1,  0, 1 },
  { DType::I32,      "I32",       1,  0, 4 },
  { DType::I64,      "I64",       1,  0, 8 },
  { DType::F32,      "F32",       1,  0, 4 },
  { DType::F16,      "F16",       1,  0, 2 },
  { DType::BF16,     "BF16",      1,  0, 2 },
  { DType::Q4_0,     "Q4_0",     32, 18, 0 },
  { DType::Q4_K,     "Q4_K",    256, 144, 0 },
  { DType::Q5_K,     "Q5_K",    256, 176, 0 },
  { DType::Q6_K,     "Q6_K",    256, 210, 0 },
  { DType::Q8_0,     "Q8_0",     32, 34, 0 },
  { DType::IQ3_XXS,  "IQ3_XXS", 256,  98, 0 },
  { DType::IQ4_XS,   "IQ4_XS",  256, 136, 0 },
  { DType::Q2_K,     "Q2_K",    256,  84, 0 },
};
// clang-format on

const DtypeInfo& info_of(DType dt) {
  for (const auto& row : kDtypeTable) {
    if (row.dt == dt) return row;
  }
  return kDtypeTable[0];  // Unknown
}

}  // namespace

std::string to_string(DType dt) { return std::string(info_of(dt).name); }

bool dtype_from_name(std::string_view name, DType& out) {
  for (const auto& row : kDtypeTable) {
    if (row.name == name) {
      out = row.dt;
      return true;
    }
  }
  return false;
}

bool dtype_is_block_quantized(DType dt) {
  const auto& info = info_of(dt);
  return info.block_elements > 1;
}

bool dtype_is_floating(DType dt) {
  return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

std::size_t dtype_block_elements(DType dt) {
  const auto& info = info_of(dt);
  return info.block_elements > 0 ? info.block_elements : 1;
}

std::size_t dtype_block_bytes(DType dt) {
  const auto& info = info_of(dt);
  if (info.block_elements > 1) return info.block_bytes;
  return info.element_bytes;
}

std::size_t dtype_row_bytes(DType dt, std::uint64_t ne) {
  const auto& info = info_of(dt);
  if (info.block_elements > 1) {
    const std::uint64_t blocks =
        (ne + info.block_elements - 1) / info.block_elements;  // 向上取整到整块
    return static_cast<std::size_t>(blocks) * info.block_bytes;
  }
  return static_cast<std::size_t>(ne) * info.element_bytes;
}

}  // namespace pt10