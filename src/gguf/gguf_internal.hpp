// SPDX-License-Identifier: Apache-2.0
// src/gguf 私有头：mmap、ggml type 映射与块几何、块解码器声明。
// 公共 API 在 include/pt10/gguf.hpp（冻结）；本头只供 src/gguf 内部与
// tests/gguf 使用（pt10_gguf 把本目录加进 PUBLIC include path）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pt10/gguf.hpp"
#include "pt10/types.hpp"

namespace pt10 {

// ---- GGUF metadata value types（GGUF spec；type 字段是 u32）----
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

// ---- ggml_type 标准序号（llama.cpp ggml.h：6=Q5_0, 7=Q5_1, 8=Q8_0, 9=Q8_1,
// 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 30=BF16）。不能与旧稿里的错位表混用。
constexpr std::uint32_t kGgmlTypeInvalid = 0xFFFFFFFFu;

// 每种 ggml type 的块几何（用于在 DType 未收录时也能算目录 n_bytes）。
struct GgmlTypeGeom {
  const char* name;            ///< 标准名（"Q8_0" / "IQ4_NL" / ...），未知为 "?"
  std::uint32_t block_elems;   ///< 0 = 未知类型
  std::uint32_t block_bytes;
};

/// 覆盖 ggml_type 的完整标准表（含本仓库不解码的类型，只为算字节数）。
GgmlTypeGeom ggml_type_geom(std::uint32_t ggml_type);

/// ggml type id -> pt10::DType。DType 未收录的（Q4_1/Q5_0/Q5_1/Q8_1/IQ*_*/I16/F64 等）
/// 返回 DType::Unknown：目录仍列出、n_bytes 用 ggml_type_geom 算，解码报
/// Error{Unsupported}。
DType dtype_from_gguf_type(std::uint32_t gguf_type);

/// DType -> ggml type id（decode_tensor 用）；未收录返回 kGgmlTypeInvalid。
std::uint32_t gguf_type_from_dtype(DType dt);

/// 标准 ggml 类型名（"F32" / "Q4_K" / ...），未知为 "?"。
const char* gguf_type_name(std::uint32_t gguf_type);

// ---- 块解码器（逐位对拍：tests/gguf/oracle/dequant_oracle.hpp 为 shale 转写 oracle，
//      另有 tests/gguf/test_decode.cpp 里手写的块级期望值防循环论证）----

constexpr std::size_t kQK_K = 256;    ///< K 型 super-block 元素数（Q4_K/Q5_K/Q6_K）
constexpr std::size_t kQK8_0 = 32;    ///< Q8_0 块元素数
constexpr std::size_t kQK4_NL = 32;   ///< IQ4_NL 块元素数

/// 各类型单块解码：out 需要 dtype_block_elements 个 float。
void decode_block_q8_0(const std::uint8_t* block, float* out);
void decode_block_q4_k(const std::uint8_t* block, float* out);
void decode_block_q5_k(const std::uint8_t* block, float* out);
void decode_block_q6_k(const std::uint8_t* block, float* out);
void decode_block_iq4_nl(const std::uint8_t* block, float* out);

/// Q4_K/Q5_K 共用的 6-bit scale/min 解包（j ∈ [0,8)）。单独暴露给测试验证 scale 打包。
void k_scale_min_k4(int j, const std::uint8_t* q12, std::uint8_t& sc, std::uint8_t& m);

/// 是否支持该 raw ggml type 的块解码。
bool ggml_type_decodable(std::uint32_t ggml_type);

/// 按 raw ggml type 解一块；不支持抛 Error{Unsupported}，out 大小同 block_elems。
void decode_block(std::uint32_t ggml_type, const std::uint8_t* block, float* out);

/// 整张量按 raw ggml type 解码：
///   - 有解码器的块量化 -> F32 流（每元素 4 字节，行主序）
///   - F32/F16/BF16/I8/I16/I32/I64/F64 -> 原样字节拷贝
/// 不支持的（未解码的量化 / 未知 type）返回 false。nbytes 不足抛 Error{Io}，
/// nelem 不是块元素数整数倍抛 Error{InvalidArgument}。
bool decode_tensor_raw(std::uint32_t ggml_type, std::uint64_t nelem, const std::uint8_t* data,
                       std::size_t nbytes, std::vector<std::byte>& out);

/// 按 TensorInfo.dtype 解码（DType 未收录返回 false）。
bool decode_tensor(const TensorInfo& ti, const std::uint8_t* data, std::vector<std::byte>& out);

/// 行字节数：一行 cols 个元素占多少字节（按块向上取整到整块）。
std::size_t ggml_row_bytes(std::uint32_t ggml_type, std::uint64_t cols);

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
  const std::string& path() const noexcept { return path_; }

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

// ---- bundle manifest（.gguf-bundle：JSON，gguf-bundle-v1）----
struct BundleManifest {
  bool present = false;
  std::string path;
  std::string format;
  std::string name;
  std::string architecture;
  /// 组件名 -> 绝对路径（按 components 出现顺序）；仅保留 .gguf 组件供 parts() 使用。
  std::vector<std::pair<std::string, std::string>> components;
  std::vector<std::pair<std::string, std::string>> non_gguf_components;  ///< sidecar 等

  const std::string* component(std::string_view key) const;
};

/// 解析 .gguf-bundle JSON manifest（最小 JSON 解析，不引第三方）。解析失败抛 Error{Io}。
BundleManifest parse_bundle_manifest(const std::string& path);

/// 把一个路径（单个 .gguf / -of- 分片之一 / 普通目录）展开成应打开的分片文件绝对路径（按序）。
///  `-NNNNN-of-MMMMM.gguf` 分片按文件名序号排序；目录中若有 manifest 优先由调用方处理。
std::vector<std::string> expand_gguf_paths(const std::string& path);

}  // namespace pt10
