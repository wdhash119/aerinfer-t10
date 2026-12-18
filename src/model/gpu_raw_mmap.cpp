// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_raw_mmap.cpp — 只读文件映射实现（POSIX mmap / Win32 CreateFileMapping）。
#include "gpu_raw_mmap.hpp"

#include <utility>

#include "pt10/types.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pt10::model {

RawFileMap::~RawFileMap() { close(); }

RawFileMap::RawFileMap(RawFileMap&& o) noexcept
    : base_(o.base_), size_(o.size_), path_(std::move(o.path_))
#ifdef _WIN32
      , mapping_(o.mapping_), handle_(o.handle_)
#else
      , fd_(o.fd_)
#endif
{
  o.base_ = nullptr;
  o.size_ = 0;
#ifdef _WIN32
  o.mapping_ = nullptr;
  o.handle_ = nullptr;
#else
  o.fd_ = -1;
#endif
}

void RawFileMap::close() noexcept {
#ifdef _WIN32
  if (base_ && mapping_) UnmapViewOfFile(base_);
  if (mapping_) CloseHandle(mapping_);
  if (handle_ && handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
  mapping_ = nullptr;
  handle_ = nullptr;
#else
  if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
#endif
  base_ = nullptr;
  size_ = 0;
}

void RawFileMap::open(const std::string& path) {
  close();
  path_ = path;
#ifdef _WIN32
  handle_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle_ == INVALID_HANDLE_VALUE) {
    handle_ = nullptr;
    throw Error(Error::Code::Io, "raw_mmap: open failed", path);
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(handle_, &sz)) {
    CloseHandle(handle_);
    handle_ = nullptr;
    throw Error(Error::Code::Io, "raw_mmap: GetFileSizeEx failed", path);
  }
  size_ = static_cast<std::size_t>(sz.QuadPart);
  if (size_ == 0) {
    CloseHandle(handle_);
    handle_ = nullptr;
    throw Error(Error::Code::Io, "raw_mmap: empty file", path);
  }
  mapping_ = CreateFileMappingA(handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping_) {
    CloseHandle(handle_);
    handle_ = nullptr;
    throw Error(Error::Code::Io, "raw_mmap: CreateFileMapping failed", path);
  }
  base_ = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, size_);
  if (!base_) {
    CloseHandle(mapping_);
    mapping_ = nullptr;
    CloseHandle(handle_);
    handle_ = nullptr;
    throw Error(Error::Code::Io, "raw_mmap: MapViewOfFile failed", path);
  }
#else
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw Error(Error::Code::Io, "raw_mmap: open failed", path);
  struct stat st{};
  if (::fstat(fd_, &st) != 0) {
    ::close(fd_);
    fd_ = -1;
    throw Error(Error::Code::Io, "raw_mmap: fstat failed", path);
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd_);
    fd_ = -1;
    throw Error(Error::Code::Io, "raw_mmap: empty file", path);
  }
  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (p == MAP_FAILED) {
    ::close(fd_);
    fd_ = -1;
    throw Error(Error::Code::Io, "raw_mmap: mmap failed", path);
  }
  base_ = p;
#endif
}

}  // namespace pt10::model
