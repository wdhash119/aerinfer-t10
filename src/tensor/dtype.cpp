// SPDX-License-Identifier: Apache-2.0
// DType 元数据：名字映射与块几何表。块几何与 llama.cpp/ggml 的类型表一致
// （Q4_0 32/18、Q8_0 32/34、Q2_K 256/84、Q4_K 256/144、Q5_K 256/176、
// Q6_K 256/210、IQ3_XXS 256/98、IQ4_XS 256/136、IQ4_NL 32/18），与 shale dequant.hpp
// 的 block 尺寸互相印证。
#include "pt10/types.hpp"

#include <cstddef>
#include <unordered_map>

namespace pt10 {
namespace {

struct BlockGeom {
  std::size_t elements;
  std::size_t bytes;
};

// 元素类型块几何恒为 1 元素；量化类型见 ggml 的 block_q* 定义。
const BlockGeom& geom_of(DType dt) {
  static const std::unordered_map<DType, BlockGeom> kTable = {
      {DType::U8, {1, 1}},       {DType::I8, {1, 1}},      {DType::I32, {1, 4}},
      {DType::I64, {1, 8}},      {DType::F32, {1, 4}},     {DType::F16, {1, 2}},
      {DType::BF16, {1, 2}},     {DType::Q4_0, {32, 18}},  {DType::Q8_0, {32, 34}},
      {DType::Q2_K, {256, 84}},  {DType::Q4_K, {256, 144}}, {DType::Q5_K, {256, 176}},
      {DType::Q6_K, {256, 210}}, {DType::IQ3_XXS, {256, 98}}, {DType::IQ4_XS, {256, 136}},
      {DType::IQ4_NL, {32, 18}},
  };
  static const BlockGeom kUnknown = {0, 0};
  auto it = kTable.find(dt);
  return it == kTable.end() ? kUnknown : it->second;
}

const char* name_of(DType dt) {
  switch (dt) {
    case DType::U8: return "U8";
    case DType::I8: return "I8";
    case DType::I32: return "I32";
    case DType::I64: return "I64";
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::Q4_0: return "Q4_0";
    case DType::Q4_K: return "Q4_K";
    case DType::Q5_K: return "Q5_K";
    case DType::Q6_K: return "Q6_K";
    case DType::Q8_0: return "Q8_0";
    case DType::IQ3_XXS: return "IQ3_XXS";
    case DType::IQ4_XS: return "IQ4_XS";
    case DType::IQ4_NL: return "IQ4_NL";
    case DType::Q2_K: return "Q2_K";
    case DType::Unknown: return "Unknown";
  }
  return "?";
}

}  // namespace

std::string to_string(DType dt) { return name_of(dt); }

bool dtype_from_name(std::string_view name, DType& out) {
  static const std::unordered_map<std::string, DType> kByName = {
      {"U8", DType::U8},           {"I8", DType::I8},         {"I32", DType::I32},
      {"I64", DType::I64},         {"F32", DType::F32},       {"F16", DType::F16},
      {"BF16", DType::BF16},       {"Q4_0", DType::Q4_0},     {"Q4_K", DType::Q4_K},
      {"Q5_K", DType::Q5_K},       {"Q6_K", DType::Q6_K},     {"Q8_0", DType::Q8_0},
      {"IQ3_XXS", DType::IQ3_XXS}, {"IQ4_XS", DType::IQ4_XS}, {"IQ4_NL", DType::IQ4_NL},
     {"Q2_K", DType::Q2_K},
  };
  auto it = kByName.find(std::string(name));
  if (it == kByName.end()) return false;
  out = it->second;
  return true;
}

bool dtype_is_block_quantized(DType dt) {
  switch (dt) {
    case DType::Q4_0:
    case DType::Q8_0:
    case DType::Q2_K:
    case DType::Q4_K:
    case DType::Q5_K:
    case DType::Q6_K:
    case DType::IQ3_XXS:
    case DType::IQ4_XS:
    case DType::IQ4_NL:
      return true;
    default:
      return false;
  }
}

bool dtype_is_floating(DType dt) {
  return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

std::size_t dtype_block_elements(DType dt) { return geom_of(dt).elements; }
std::size_t dtype_block_bytes(DType dt) { return geom_of(dt).bytes; }

std::size_t dtype_row_bytes(DType dt, std::uint64_t ne) {
  const BlockGeom& g = geom_of(dt);
  if (g.elements == 0) return 0;  // Unknown：调用方应按文件偏移 bracket 推
  if (g.elements == 1) return static_cast<std::size_t>(ne) * g.bytes;
  const std::size_t blocks = static_cast<std::size_t>((ne + g.elements - 1) / g.elements);
  return blocks * g.bytes;
}

}  // namespace pt10
