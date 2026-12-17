// SPDX-License-Identifier: Apache-2.0
// prototype-t10 公共基础类型（冻结头 · 改动需协调器裁决）
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pt10 {

/// 张量元素类型。块量化项的命名与 GGUF 的 ggml type 序号解耦，
/// 由 src/gguf 负责把 GGUF 的 type id 映射到这里。
enum class DType : std::uint8_t {
  Unknown = 0,
  U8,
  I8,
  I32,
  I64,
  F32,
  F16,
  BF16,
  Q4_0,
  Q4_K,
  Q5_K,
  Q6_K,
  Q8_0,
  IQ3_XXS,
  IQ4_XS,
  /// 32 元素 / 18 字节：f16 scale + 16 字节 nibble 索引，值 = d * kvalues_iq4nl[nibble]。
  /// 真实 bundle 的 token_embd.weight 用这个类型，没有它词嵌入无法解码。
  IQ4_NL,
  Q2_K,
};

/// 人类可读名（与 GGUF 字符串一致，便于直接比对 bundle 里的 type 名）。
std::string to_string(DType dt);
bool dtype_from_name(std::string_view name, DType& out);
bool dtype_is_block_quantized(DType dt);
bool dtype_is_floating(DType dt);

/// 块量化：每块元素数（F16/F32 等返回 1）与每块字节数。
std::size_t dtype_block_elements(DType dt);
std::size_t dtype_block_bytes(DType dt);

/// 一行 ne 个元素占多少字节（块量化按 ne 向上取整到整块）。
std::size_t dtype_row_bytes(DType dt, std::uint64_t ne);

/// 全错误通道：公共 API 一律抛 Error，不用错误码返回，避免各处自行约定。
class Error : public std::runtime_error {
 public:
  enum class Code {
    Io,             ///< 文件不存在、截断、mmap 失败
    Unsupported,    ///< 没实现的 arch / dtype / 量化 / 算子
    InvalidArgument,
    Capacity,       ///< 显存或 KV 池不够，附带需要多少
    Device,         ///< CUDA 调用失败
    Parallel,       ///< rank 通信、rendezvous、shard 不一致
    Numerics,       ///< 数值门失败
    Contract,       ///< 违反 docs/CONTRACTS.md 的约定
    Internal,
  };

  Error(Code code, std::string message)
      : std::runtime_error(std::move(message)), code_(code) {}
  Error(Code code, std::string message, std::string detail)
      : std::runtime_error(std::move(message) + ": " + detail), code_(code) {}

  Code code() const noexcept { return code_; }

 private:
  Code code_;
};

}  // namespace pt10
