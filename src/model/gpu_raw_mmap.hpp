// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_raw_mmap.hpp — M3-1：只读文件映射（POSIX mmap / Win32 CreateFileMapping）。
//
// 用途：真实 GGUF 权重的 raw 量化字节直接喂 cudaMemcpy（H2D），不在主机堆上复制权重
// （避免 F32 解码 ~3 GB/层）。映射为私有只读 file-backed：这些页计入 page cache 而不是
// 进程 Anonymous（主机 Anonymous 峰值门 ≤8 GB 的口径）。设计同 src/gguf/gguf_file.cpp 的
// MappedFile（本仓库 Apache-2.0），独立一份是为了不改 src/gguf 与冻结头 include/pt10/gguf.hpp。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace pt10::model {

class RawFileMap {
 public:
  RawFileMap() = default;
  ~RawFileMap();
  RawFileMap(const RawFileMap&) = delete;
  RawFileMap& operator=(const RawFileMap&) = delete;
  RawFileMap(RawFileMap&& o) noexcept;

  /// 只读映射 path（失败抛 Error{Io}）；重复调用先关闭旧映射。
  void open(const std::string& path);

  bool is_open() const noexcept { return base_ != nullptr; }
  const std::uint8_t* base() const noexcept { return static_cast<const std::uint8_t*>(base_); }
  std::size_t size() const noexcept { return size_; }
  const std::string& path() const noexcept { return path_; }

 private:
  void close() noexcept;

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

}  // namespace pt10::model
