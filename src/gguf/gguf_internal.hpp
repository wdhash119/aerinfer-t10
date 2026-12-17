// SPDX-License-Identifier: Apache-2.0
// src/gguf 私有头：mmap、KV 存储、ggml type 映射、块解码器声明。
// 公共 API 在 include/pt10/gguf.hpp（冻结）；本头只供 src/gguf 内部与
// tests/gguf 使用（pt10_gguf 把本目录加进 PUBLIC include path）。
#pragma once

#include "pt10/types.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace pt10 {

// ---- GGUF metadata value types（GGUF spec）----
enum GGUFType : std::uint32_t {
  kGGUFU8 = 0,
  kGGUFI8 = 1,
  kGGUFU16 = 2,
  kGGUFI16 = 3,
  kGGUFU32 = 4,
  kGGUFI32 = 5,
  kGGUFF32 = 6,
  kGGUFBool = 7,
  kGGUFString = 8,
  kGGUFArray = 9,
  kGGUFU64 = 10,
  kGGUFI64 = 11,
  kGGUFF64 = 12,
};

// ggml type id -> pt10::DType。未收录的（Q4_1/Q5_0/Q5_1/Q8_1/IQ1_*/IQ2_*/
// IQ3_S/IQ4_NL/I16/F64/IQ1_M 等）映射到 Unknown：目录仍列出，解码报
// Error{Unsupported}。序号与 llama.cpp ggml.h 的 ggml_type 一致。
DType dtype_from_gguf_type(std::uint32_t gguf_type);
const char* gguf_type_name(std::uint32_t gguf_type);

// 块解码器：输入 dtype_block_bytes 的块，输出 256（K 型）/32（Q8_0）个 float。
// 与 tests/gguf/oracle/dequant.hpp（shale 转写）逐位对拍。
void decode_block_q8_0(const std::uint8_t* block, float* out);
void decode_block_q4_k(const std::uint8_t* block, float* out);
void decode_block_q6_k(const std::uint8_t* block, float* out);

// 整张量解码：块量化 -> F32 流（每元素 4 字节，行主序）；
// F32/F16/BF16/I8/I32/I64/U8 -> 原样字节。返回 false = dtype 不支持。
bool decode_tensor(const TensorInfo& ti, const std::uint8_t* data, std::vector<std::byte>& out);

// ---- 只读 mmap（POSIX / Win32 双实现）----
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept;

  /// 失败抛 Error{Io}。
  void open(const std::string& path);
  const std::uint8_t* base() const noexcept { return static_cast<const std::uint8_t*>(base_); }
  std::size_t size() const noexcept { return size_; }

 private:
  void* base_ = nullptr;
  std::size_t size_ = 0;
  std::string path_;
#ifdef _WIN32
  void* mapping_ = nullptr;
  void* handle_ = nullptr;  // CreateFileA 句柄
#else
  int fd_ = -1;
#endif
};

}  // namespace pt10
