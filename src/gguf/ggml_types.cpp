// SPDX-License-Identifier: Apache-2.0
// ggml_type 标准序号表 -> pt10::DType 的显式映射 + 目录字节数几何 + 整张量解码分派。
// 序号对照 llama.cpp ggml/include/ggml.h（GGML_TYPE_*）：6=Q5_0, 7=Q5_1, 8=Q8_0, 9=Q8_1,
// 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 30=BF16。DType 与 ggml type id 解耦，必须显式
// switch，禁止 static_cast<DType>(id)。
#include "gguf_internal.hpp"

#include <cstring>

namespace pt10 {
namespace {

struct GgmlTypeRow {
  std::uint32_t id;
  const char* name;
  std::uint32_t block_elems;
  std::uint32_t block_bytes;
};

// 标准 ggml_type 全表（元素数与块字节数来自 ggml 的 ggml_blck_size / 类型尺寸）。
// 本仓库不解码的类型也列出，只用于在 DType 未收录时算目录 n_bytes 与打印名字。
const GgmlTypeRow kGgmlTypes[] = {
    {0, "F32", 1, 4},         {1, "F16", 1, 2},         {2, "Q4_0", 32, 18},
    {3, "Q4_1", 32, 20},      {6, "Q5_0", 32, 22},      {7, "Q5_1", 32, 24},
    {8, "Q8_0", 32, 34},      {9, "Q8_1", 32, 36},      {10, "Q2_K", 256, 84},
    {11, "Q3_K", 256, 110},   {12, "Q4_K", 256, 144},   {13, "Q5_K", 256, 176},
    {14, "Q6_K", 256, 210},   {15, "Q8_K", 256, 292},   {16, "IQ2_XXS", 256, 66},
    {17, "IQ2_XS", 256, 74},  {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50},
    {20, "IQ4_NL", 32, 18},   {21, "IQ3_S", 256, 110},  {22, "IQ2_S", 256, 82},
    {23, "IQ4_XS", 256, 136}, {24, "I8", 1, 1},         {25, "I16", 1, 2},
    {26, "I32", 1, 4},        {27, "I64", 1, 8},        {28, "F64", 1, 8},
    {29, "IQ1_M", 256, 56},   {30, "BF16", 1, 2},
};

}  // namespace

GgmlTypeGeom ggml_type_geom(std::uint32_t ggml_type) {
  for (const GgmlTypeRow& r : kGgmlTypes) {
    if (r.id == ggml_type) return GgmlTypeGeom{r.name, r.block_elems, r.block_bytes};
  }
  return GgmlTypeGeom{"?", 0, 0};
}

const char* gguf_type_name(std::uint32_t gguf_type) {
  const GgmlTypeGeom g = ggml_type_geom(gguf_type);
  return g.block_elems == 0 ? "?" : g.name;
}

DType dtype_from_gguf_type(std::uint32_t t) {
  switch (t) {
    case 0: return DType::F32;
    case 1: return DType::F16;
    case 2: return DType::Q4_0;
    case 8: return DType::Q8_0;
    case 10: return DType::Q2_K;
    case 12: return DType::Q4_K;
    case 13: return DType::Q5_K;
    case 14: return DType::Q6_K;
    case 18: return DType::IQ3_XXS;
    case 20: return DType::IQ4_NL;
    case 23: return DType::IQ4_XS;
    case 24: return DType::I8;
    case 26: return DType::I32;
    case 27: return DType::I64;
    case 30: return DType::BF16;
    default: return DType::Unknown;
  }
}

std::uint32_t gguf_type_from_dtype(DType dt) {
  switch (dt) {
    case DType::F32: return 0;
    case DType::F16: return 1;
    case DType::Q4_0: return 2;
    case DType::Q8_0: return 8;
    case DType::Q2_K: return 10;
    case DType::Q4_K: return 12;
    case DType::Q5_K: return 13;
    case DType::Q6_K: return 14;
    case DType::IQ3_XXS: return 18;
    case DType::IQ4_NL: return 20;
    case DType::IQ4_XS: return 23;
    case DType::I8: return 24;
    case DType::I32: return 26;
    case DType::I64: return 27;
    case DType::BF16: return 30;
    case DType::Unknown:
    case DType::U8:  // ggml 无 U8 存储类型；U8 只在 decode_tensor 里按原样字节处理
      return kGgmlTypeInvalid;
  }
  return kGgmlTypeInvalid;
}

std::size_t ggml_row_bytes(std::uint32_t ggml_type, std::uint64_t cols) {
  const GgmlTypeGeom g = ggml_type_geom(ggml_type);
  if (g.block_elems == 0) return 0;
  if (g.block_elems == 1) return static_cast<std::size_t>(cols) * g.block_bytes;
  const std::uint64_t be = g.block_elems;
  const std::uint64_t blocks = (cols + be - 1) / be;
  return static_cast<std::size_t>(blocks) * g.block_bytes;
}

namespace {

// 非量化（标量元素）raw type：按字节原样拷贝。
bool raw_copy_supported(std::uint32_t t) {
  switch (t) {
    case 0:   // F32
    case 1:   // F16
    case 24:  // I8
    case 25:  // I16
    case 26:  // I32
    case 27:  // I64
    case 28:  // F64
    case 30:  // BF16
      return true;
    default:
      return false;
  }
}

}  // namespace

bool decode_tensor_raw(std::uint32_t ggml_type, std::uint64_t nelem, const std::uint8_t* data,
                       std::size_t nbytes, std::vector<std::byte>& out) {
  const GgmlTypeGeom g = ggml_type_geom(ggml_type);
  if (g.block_elems == 0) return false;

  if (g.block_elems == 1) {
    if (!raw_copy_supported(ggml_type)) return false;
    if (nelem > static_cast<std::uint64_t>(SIZE_MAX) / g.block_bytes) {
      throw Error(Error::Code::InvalidArgument, "tensor too large to decode");
    }
    const std::size_t need = static_cast<std::size_t>(nelem) * g.block_bytes;
    if (nbytes < need) throw Error(Error::Code::Io, "truncated tensor data");
    const std::byte* p = reinterpret_cast<const std::byte*>(data);
    out.assign(p, p + need);
    return true;
  }

  if (!ggml_type_decodable(ggml_type)) return false;
  const std::uint64_t be = g.block_elems;
  if (nelem % be != 0) {
    throw Error(Error::Code::InvalidArgument, "tensor nelement is not a multiple of block elements",
                std::to_string(nelem) + " % " + std::to_string(be) + " != 0 (" +
                    gguf_type_name(ggml_type) + ")");
  }
  const std::uint64_t blocks = nelem / be;
  const std::uint64_t need = blocks * g.block_bytes;
  if (nbytes < need) {
    throw Error(Error::Code::Io, "truncated tensor data",
                "need " + std::to_string(need) + " bytes, have " + std::to_string(nbytes));
  }
  if (nelem > static_cast<std::uint64_t>(SIZE_MAX) / 4) {
    throw Error(Error::Code::InvalidArgument, "tensor too large to decode");
  }
  out.resize(static_cast<std::size_t>(nelem) * 4);
  float tmp[256];
  for (std::uint64_t b = 0; b < blocks; ++b) {
    const std::uint8_t* src = data + static_cast<std::size_t>(b) * g.block_bytes;
    decode_block(ggml_type, src, tmp);
    std::memcpy(out.data() + static_cast<std::size_t>(b) * be * 4, tmp,
                static_cast<std::size_t>(be) * sizeof(float));
  }
  return true;
}

bool decode_tensor(const TensorInfo& ti, const std::uint8_t* data, std::vector<std::byte>& out) {
  if (ti.dtype == DType::Unknown) return false;
  const std::uint64_t nelem = ti.shape.nelement();
  if (ti.dtype == DType::U8) {
    if (ti.n_bytes < nelem) throw Error(Error::Code::Io, "truncated tensor data");
    const std::byte* p = reinterpret_cast<const std::byte*>(data);
    out.assign(p, p + static_cast<std::size_t>(nelem));
    return true;
  }
  const std::uint32_t raw = gguf_type_from_dtype(ti.dtype);
  if (raw == kGgmlTypeInvalid) return false;
  return decode_tensor_raw(raw, nelem, data, static_cast<std::size_t>(ti.n_bytes), out);
}

}  // namespace pt10
