// SPDX-License-Identifier: Apache-2.0
// GGUF 直读实现：mmap + header/metadata/张量目录解析 + 访问器 + decode/upload。
// 不依赖 ggml：类型映射在 gguf_internal.hpp，块解码器在 dequant.cpp。
#include "pt10/gguf.hpp"

#include "gguf_internal.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>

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

namespace pt10 {
namespace {

std::uint32_t rd_u32(const std::uint8_t* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
         (std::uint32_t(p[3]) << 24);
}
std::uint64_t rd_u64(const std::uint8_t* p) {
  return std::uint64_t(rd_u32(p)) | (std::uint64_t(rd_u32(p + 4)) << 32);
}

std::size_t type_size(std::uint32_t t) {
  switch (t) {
    case kGGUFU8:
    case kGGUFI8:
    case kGGUFBool:
      return 1;
    case kGGUFU16:
    case kGGUFI16:
      return 2;
    case kGGUFU32:
    case kGGUFI32:
    case kGGUFF32:
      return 4;
    case kGGUFU64:
    case kGGUFI64:
    case kGGUFF64:
      return 8;
    default:
      return 0;  // string / array：变长
  }
}

const char* type_name(std::uint32_t t) {
  switch (t) {
    case kGGUFU8: return "u8";
    case kGGUFI8: return "i8";
    case kGGUFU16: return "u16";
    case kGGUFI16: return "i16";
    case kGGUFU32: return "u32";
    case kGGUFI32: return "i32";
    case kGGUFF32: return "f32";
    case kGGUFBool: return "bool";
    case kGGUFString: return "string";
    case kGGUFArray: return "array";
    case kGGUFU64: return "u64";
    case kGGUFI64: return "i64";
    case kGGUFF64: return "f64";
    default: return "?";
  }
}

// 解析游标：越界即 Error{Io}。
struct Reader {
  const std::uint8_t* p;
  std::size_t n;
  std::size_t pos = 0;

  void need(std::size_t k) const {
    if (k > n - pos) throw Error(Error::Code::Io, "truncated GGUF");
  }
  std::uint32_t u32() {
    need(4);
    std::uint32_t v = rd_u32(p + pos);
    pos += 4;
    return v;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t v = rd_u64(p + pos);
    pos += 8;
    return v;
  }
  std::string string() {
    std::uint64_t len = u64();
    need(static_cast<std::size_t>(len));
    std::string s(reinterpret_cast<const char*>(p + pos), static_cast<std::size_t>(len));
    pos += static_cast<std::size_t>(len);
    return s;
  }
};

}  // namespace

// ---- MappedFile ----

MappedFile::~MappedFile() {
#ifdef _WIN32
  if (mapping_) UnmapViewOfFile(base_);
  if (handle_ && handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
  if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
#endif
}

MappedFile::MappedFile(MappedFile&& o) noexcept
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

void MappedFile::open(const std::string& path) {
  path_ = path;
#ifdef _WIN32
  handle_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle_ == INVALID_HANDLE_VALUE)
    throw Error(Error::Code::Io, "open failed", path);
  LARGE_INTEGER sz{};
  GetFileSizeEx(handle_, &sz);
  size_ = static_cast<std::size_t>(sz.QuadPart);
  if (size_ == 0) throw Error(Error::Code::Io, "empty file", path);
  mapping_ = CreateFileMappingA(handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping_) throw Error(Error::Code::Io, "CreateFileMapping", path);
  base_ = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, size_);
  if (!base_) throw Error(Error::Code::Io, "MapViewOfFile", path);
#else
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw Error(Error::Code::Io, "open failed", path);
  struct stat st{};
  if (::fstat(fd_, &st) != 0) throw Error(Error::Code::Io, "fstat failed", path);
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) throw Error(Error::Code::Io, "empty file", path);
  base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (base_ == MAP_FAILED) throw Error(Error::Code::Io, "mmap failed", path);
#endif
}

// ---- dtype 映射 ----

DType dtype_from_gguf_type(std::uint32_t t) {
  switch (t) {
    case 0: return DType::F32;
    case 1: return DType::F16;
    case 2: return DType::Q4_0;
    case 7: return DType::Q8_0;
    case 10: return DType::Q2_K;
    case 12: return DType::Q4_K;
    case 13: return DType::Q5_K;
    case 14: return DType::Q6_K;
    case 18: return DType::IQ3_XXS;
    case 23: return DType::IQ4_XS;
    case 24: return DType::I8;
    case 26: return DType::I32;
    case 27: return DType::I64;
    case 30: return DType::BF16;
    default: return DType::Unknown;
  }
}

const char* gguf_type_name(std::uint32_t t) {
  switch (t) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 5: return "Q5_0";
    case 6: return "Q5_1";
    case 7: return "Q8_0";
    case 8: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 24: return "I8";
    case 25: return "I16";
    case 26: return "I32";
    case 27: return "I64";
    case 28: return "F64";
    case 29: return "IQ1_M";
    case 30: return "BF16";
    default: return "?";
  }
}

// ---- GgufFile::Impl ----

struct GgufFile::KVEntry {
  std::uint32_t type = 0;    // 标量类型；数组时为数组类型
  std::uint32_t elem = 0;    // 数组元素类型；非数组为 0
  std::vector<std::uint8_t> raw;     // 标量负载或定宽数组元素
  std::vector<std::string> strings;  // string 标量或 string 数组元素
};

struct GgufFile::Impl {
  MappedFile file;
  std::uint32_t version = 0;
  std::uint64_t n_tensors = 0;
  std::uint64_t n_kv = 0;
  std::uint64_t data_offset = 0;  // 对齐后的数据区起点
  std::map<std::string, KVEntry> kv;
  std::vector<TensorInfo> tensors;             // 按名字典序
  std::map<std::string, std::size_t> index;    // name -> tensors 下标
};

GgufFile::GgufFile() : impl_(std::make_shared<Impl>()) {}
GgufFile::~GgufFile() = default;
GgufFile::GgufFile(GgufFile&&) noexcept = default;
GgufFile& GgufFile::operator=(GgufFile&&) noexcept = default;

GgufFile GgufFile::open(const std::string& path) {
  GgufFile f;
  Impl& im = *f.impl_;
  im.file.open(path);
  const std::uint8_t* base = im.file.base();
  const std::size_t n = im.file.size();
  Reader r{base, n};

  if (r.u32() != 0x46554747u) throw Error(Error::Code::Io, "bad GGUF magic", path);
  im.version = r.u32();
  if (im.version != 2 && im.version != 3)
    throw Error(Error::Code::Unsupported, "GGUF version", "got " + std::to_string(im.version));
  im.n_tensors = r.u64();
  im.n_kv = im.version == 3 ? r.u64() : std::uint64_t(r.u32());

  // ---- metadata KV ----
  for (std::uint64_t i = 0; i < im.n_kv; ++i) {
    std::string key = r.string();
    std::uint32_t type = r.u32();
    KVEntry e;
    e.type = type;
    if (type == kGGUFArray) {
      e.elem = r.u32();
      const std::uint64_t len = r.u64();
      if (e.elem == kGGUFString) {
        e.strings.reserve(static_cast<std::size_t>(len));
        for (std::uint64_t k = 0; k < len; ++k) e.strings.push_back(r.string());
      } else {
        const std::size_t es = type_size(e.elem);
        if (es == 0) throw Error(Error::Code::Unsupported, "array elem type", gguf_type_name(e.elem));
        r.need(es * static_cast<std::size_t>(len));
        e.raw.resize(es * static_cast<std::size_t>(len));
        std::memcpy(e.raw.data(), base + r.pos, e.raw.size());
        r.pos += e.raw.size();
      }
    } else if (type == kGGUFString) {
      e.strings.resize(1);
      e.strings[0] = r.string();
    } else {
      const std::size_t es = type_size(type);
      if (es == 0) throw Error(Error::Code::Io, "bad KV type", type_name(type));
      r.need(es);
      e.raw.resize(es);
      std::memcpy(e.raw.data(), base + r.pos, es);
      r.pos += es;
    }
    im.kv.emplace(std::move(key), std::move(e));
  }

  // ---- 张量目录 ----
  im_tensors_clear(im);  // placeholder removed below
  return f;
}

}  // namespace pt10
