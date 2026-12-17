// SPDX-License-Identifier: Apache-2.0
// GgufFile 实现：mmap + header/metadata/张量目录解析 + 访问器 + decode/upload。
// 不依赖 ggml：type 映射在 ggml_types.cpp，块解码器在 dequant.cpp。
//
// 约定：
//   * TensorInfo.file_offset 是**该分片文件内的绝对偏移**（= data_offset + 目录里的相对偏移），
//     直接 base + file_offset 就是张量首字节。
//   * 目录按名字字典序返回（稳定），与文件内目录顺序无关。
//   * n_bytes 按 ggml 行几何计算（ne[0] 为一行，行内按块向上取整），并在 open 时验证
//     所有张量区间不越界、互不重叠。
#include "pt10/gguf.hpp"

#include "gguf_internal.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <unordered_map>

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

std::size_t scalar_size(std::uint32_t t) {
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

bool is_int_type(std::uint32_t t) {
  return t == kGGUFU8 || t == kGGUFI8 || t == kGGUFU16 || t == kGGUFI16 || t == kGGUFU32 ||
         t == kGGUFI32 || t == kGGUFU64 || t == kGGUFI64 || t == kGGUFBool;
}
bool is_float_type(std::uint32_t t) { return t == kGGUFF32 || t == kGGUFF64; }

// 解析游标：越界即 Error{Io}。
struct Reader {
  const std::uint8_t* p;
  std::size_t n;
  std::size_t pos = 0;

  void need(std::size_t k) const {
    if (pos > n || k > n - pos) throw Error(Error::Code::Io, "truncated GGUF");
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
    const std::uint64_t len = u64();
    if (len > n - pos) throw Error(Error::Code::Io, "truncated GGUF string");
    std::string s(reinterpret_cast<const char*>(p + pos), static_cast<std::size_t>(len));
    pos += static_cast<std::size_t>(len);
    return s;
  }
  template <typename T>
  T pod() {
    T v{};
    need(sizeof(T));
    std::memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
};

struct KVEntry {
  std::uint32_t type = 0;   // gguf value type（数组时为 kGGUFArray）
  std::uint32_t elem = 0;   // 数组元素类型
  std::uint64_t n = 0;      // 数组长度
  std::int64_t i = 0;       // 整数/bool 标量
  double f = 0.0;           // f32/f64 标量
  std::string s;            // string 标量
  std::vector<std::string> strs;
  std::vector<std::int64_t> ints;
  std::vector<double> flts;
};

std::string elem_summary(const KVEntry& e) {
  std::ostringstream os;
  switch (e.type) {
    case kGGUFU8: os << static_cast<unsigned>(e.i); break;
    case kGGUFI8: os << e.i; break;
    case kGGUFU16:
    case kGGUFU32:
    case kGGUFU64:
    case kGGUFI16:
    case kGGUFI32:
    case kGGUFI64:
      os << e.i;
      break;
    case kGGUFF32:
    case kGGUFF64:
      os.precision(9);
      os << e.f;
      break;
    case kGGUFBool:
      os << (e.i != 0 ? "true" : "false");
      break;
    case kGGUFString:
      os << e.s;
      break;
    case kGGUFArray: {
      std::ostringstream arr;
      if (e.elem == kGGUFString) {
        arr << "array<string>[" << e.strs.size() << "]";
      } else if (is_int_type(e.elem)) {
        arr << "array<" << (e.elem == kGGUFBool ? "bool" : "int") << ">[" << e.ints.size() << "]";
      } else if (is_float_type(e.elem)) {
        arr << "array<float>[" << e.flts.size() << "]";
      } else {
        arr << "array<type" << e.elem << ">[" << e.n << "]";
      }
      os << arr.str();
      break;
    }
    default:
      os << "<?>";
  }
  return os.str();
}

}  // namespace

// ---- MappedFile ----

MappedFile::~MappedFile() {
#ifdef _WIN32
  if (base_ && mapping_) UnmapViewOfFile(base_);
  if (mapping_) CloseHandle(mapping_);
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
  if (handle_ == INVALID_HANDLE_VALUE) throw Error(Error::Code::Io, "open failed", path);
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(handle_, &sz)) {
    CloseHandle(handle_);
    handle_ = nullptr;
    throw Error(Error::Code::Io, "GetFileSizeEx failed", path);
  }
  size_ = static_cast<std::size_t>(sz.QuadPart);
  if (size_ == 0) throw Error(Error::Code::Io, "empty file", path);
  mapping_ = CreateFileMappingA(handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping_) throw Error(Error::Code::Io, "CreateFileMapping failed", path);
  base_ = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, size_);
  if (!base_) throw Error(Error::Code::Io, "MapViewOfFile failed", path);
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

// ---- GgufFile::Impl ----

struct GgufFile::Impl {
  std::string path;
  MappedFile file;
  std::uint32_t version = 0;
  std::uint64_t n_tensors = 0;
  std::uint64_t n_kv = 0;
  std::uint64_t data_offset = 0;  // 对齐后的数据区起点（文件绝对偏移）
  std::map<std::string, KVEntry> kv;
  std::vector<TensorInfo> tensors;                     // 按名字典序
  std::map<std::string, std::size_t> index;            // name -> tensors 下标
  std::map<std::string, std::uint32_t> raw_types;      // name -> ggml type id
};

GgufFile::GgufFile() : impl_(std::make_shared<Impl>()) {}
GgufFile::~GgufFile() = default;
GgufFile::GgufFile(GgufFile&&) noexcept = default;
GgufFile& GgufFile::operator=(GgufFile&&) noexcept = default;

GgufFile GgufFile::open(const std::string& path) {
  GgufFile f;
  Impl& im = *f.impl_;
  im.path = path;
  im.file.open(path);
  const std::uint8_t* base = im.file.base();
  const std::size_t n = im.file.size();
  Reader r{base, n, 0};

  if (r.u32() != 0x46554747u) throw Error(Error::Code::Io, "bad GGUF magic", path);
  im.version = r.u32();
  if (im.version != 2 && im.version != 3) {
    throw Error(Error::Code::Unsupported, "GGUF version", "got " + std::to_string(im.version));
  }
  im.n_tensors = r.u64();
  im.n_kv = im.version == 3 ? r.u64() : static_cast<std::uint64_t>(r.u32());

  // ---- metadata KV ----
  for (std::uint64_t i = 0; i < im.n_kv; ++i) {
    std::string key = r.string();
    const std::uint32_t type = r.u32();
    KVEntry e;
    e.type = type;
    if (type == kGGUFArray) {
      e.elem = r.u32();
      const std::uint64_t len = r.u64();
      e.n = len;
      if (e.elem == kGGUFString) {
        e.strs.reserve(static_cast<std::size_t>(len));
        for (std::uint64_t k = 0; k < len; ++k) e.strs.push_back(r.string());
      } else if (is_int_type(e.elem)) {
        e.ints.reserve(static_cast<std::size_t>(len));
        for (std::uint64_t k = 0; k < len; ++k) {
          std::int64_t v = 0;
          switch (e.elem) {
            case kGGUFU8: v = static_cast<std::int64_t>(r.pod<std::uint8_t>()); break;
            case kGGUFI8: v = static_cast<std::int64_t>(r.pod<std::int8_t>()); break;
            case kGGUFU16: v = static_cast<std::int64_t>(r.pod<std::uint16_t>()); break;
            case kGGUFI16: v = static_cast<std::int64_t>(r.pod<std::int16_t>()); break;
            case kGGUFU32: v = static_cast<std::int64_t>(r.pod<std::uint32_t>()); break;
            case kGGUFI32: v = static_cast<std::int64_t>(r.pod<std::int32_t>()); break;
            case kGGUFU64: v = static_cast<std::int64_t>(r.pod<std::uint64_t>()); break;
            case kGGUFI64: v = r.pod<std::int64_t>(); break;
            default: v = r.pod<std::uint8_t>() != 0 ? 1 : 0; break;  // bool
          }
          e.ints.push_back(v);
        }
      } else if (is_float_type(e.elem)) {
        e.flts.reserve(static_cast<std::size_t>(len));
        for (std::uint64_t k = 0; k < len; ++k) {
          e.flts.push_back(e.elem == kGGUFF32 ? static_cast<double>(r.pod<float>())
                                              : r.pod<double>());
        }
      } else {
        throw Error(Error::Code::Unsupported, "GGUF array element type",
                    gguf_type_name(e.elem) + std::string(" for key ") + key);
      }
    } else if (type == kGGUFString) {
      e.s = r.string();
    } else if (is_int_type(type)) {
      switch (type) {
        case kGGUFU8: e.i = static_cast<std::int64_t>(r.pod<std::uint8_t>()); break;
        case kGGUFI8: e.i = static_cast<std::int64_t>(r.pod<std::int8_t>()); break;
        case kGGUFU16: e.i = static_cast<std::int64_t>(r.pod<std::uint16_t>()); break;
        case kGGUFI16: e.i = static_cast<std::int64_t>(r.pod<std::int16_t>()); break;
        case kGGUFU32: e.i = static_cast<std::int64_t>(r.pod<std::uint32_t>()); break;
        case kGGUFI32: e.i = static_cast<std::int64_t>(r.pod<std::int32_t>()); break;
        case kGGUFU64: e.i = static_cast<std::int64_t>(r.pod<std::uint64_t>()); break;
        case kGGUFI64: e.i = r.pod<std::int64_t>(); break;
        default: e.i = r.pod<std::uint8_t>() != 0 ? 1 : 0; break;  // bool
      }
    } else if (is_float_type(type)) {
      e.f = type == kGGUFF32 ? static_cast<double>(r.pod<float>()) : r.pod<double>();
    } else {
      throw Error(Error::Code::Unsupported, "GGUF KV value type",
                  std::to_string(type) + " for key " + key);
    }
    im.kv.emplace(std::move(key), std::move(e));
  }

  // ---- 张量目录 ----
  struct RawT {
    std::string name;
    std::uint32_t ggml_type = kGgmlTypeInvalid;
    Shape shape;
    std::uint64_t rel_offset = 0;
  };
  std::vector<RawT> raw;
  raw.reserve(static_cast<std::size_t>(im.n_tensors));
  for (std::uint64_t i = 0; i < im.n_tensors; ++i) {
    RawT t;
    t.name = r.string();
    const std::uint32_t nd = r.u32();
    if (nd > 8) throw Error(Error::Code::Io, "tensor ndim too large", t.name);
    t.shape.dims.resize(nd);
    for (std::uint32_t d = 0; d < nd; ++d) t.shape.dims[d] = r.u64();
    t.ggml_type = r.u32();
    t.rel_offset = r.u64();
    raw.push_back(std::move(t));
  }

  // 数据区起点 = 目录结束处按 general.alignment（缺省 32）向上对齐。
  std::uint64_t align = 32;
  auto alt = im.kv.find("general.alignment");
  if (alt != im.kv.end() && alt->second.type == kGGUFU32 && alt->second.i > 0) {
    align = static_cast<std::uint64_t>(alt->second.i);
  }
  if (align == 0) align = 32;
  im.data_offset = (static_cast<std::uint64_t>(r.pos) + align - 1) / align * align;

  // 计算每个张量的字节数（按行几何）；缺几何的 type 用相邻偏移区间兜底（n_bytes=0 标记）。
  for (RawT& t : raw) {
    TensorInfo ti;
    ti.name = t.name;
    ti.dtype = dtype_from_gguf_type(t.ggml_type);
    ti.shape = t.shape;
    ti.file_offset = im.data_offset + t.rel_offset;
    ti.part_index = 0;
    const GgmlTypeGeom g = ggml_type_geom(t.ggml_type);
    const std::uint64_t nelem = t.shape.nelement();
    if (g.block_elems == 0) {
      ti.n_bytes = 0;  // 兜底：下面按文件内偏移区间补
    } else if (nelem == 0) {
      ti.n_bytes = 0;
    } else {
      const std::uint64_t cols = t.shape.dims.empty() ? nelem : t.shape.dims.front();
      const std::uint64_t rows = cols == 0 ? 0 : nelem / cols;
      const std::size_t rb = ggml_row_bytes(t.ggml_type, cols);
      ti.n_bytes = static_cast<std::uint64_t>(rb) * rows;
    }
    im.tensors.push_back(std::move(ti));
    im.raw_types[t.name] = t.ggml_type;
  }

  // 用数据区大小做两道校验：缺几何的类型兜底出 n_bytes；全部张量不越界、互不重叠。
  const std::uint64_t data_bytes =
      im.data_offset <= n ? static_cast<std::uint64_t>(n) - im.data_offset : 0;
  std::vector<std::size_t> order(im.tensors.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (im.tensors[a].file_offset != im.tensors[b].file_offset) {
      return im.tensors[a].file_offset < im.tensors[b].file_offset;
    }
    return im.tensors[a].name < im.tensors[b].name;
  });
  for (std::size_t k = 0; k < order.size(); ++k) {
    TensorInfo& ti = im.tensors[order[k]];
    if (ti.file_offset < im.data_offset) {
      throw Error(Error::Code::Io, "tensor offset before data section", ti.name);
    }
    if (k + 1 < order.size()) {
      const TensorInfo& nx = im.tensors[order[k + 1]];
      const std::uint64_t span = nx.file_offset - ti.file_offset;
      if (ti.n_bytes == 0) ti.n_bytes = span;  // 缺几何：用下一张量的起点兜底
      if (ti.n_bytes > span) {
        throw Error(Error::Code::Io, "overlapping tensor extents",
                    ti.name + " (" + std::to_string(ti.n_bytes) + "B > span " +
                        std::to_string(span) + "B)");
      }
    } else {
      const std::uint64_t end = im.data_offset + data_bytes;
      if (ti.n_bytes == 0) ti.n_bytes = ti.file_offset <= end ? end - ti.file_offset : 0;
      if (ti.file_offset + ti.n_bytes > end) {
        throw Error(Error::Code::Io, "tensor extends past end of file", ti.name);
      }
    }
  }

  // 按名字典序重排 + 建索引。
  std::sort(im.tensors.begin(), im.tensors.end(),
            [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });
  for (std::size_t i = 0; i < im.tensors.size(); ++i) {
    im.index[im.tensors[i].name] = i;
  }
  return f;
}

// ---- 访问器 ----

const std::string& GgufFile::path() const { return impl_->path; }
std::uint32_t GgufFile::version() const noexcept { return impl_->version; }
std::uint64_t GgufFile::data_offset() const noexcept { return impl_->data_offset; }
std::size_t GgufFile::n_tensors() const noexcept { return impl_->tensors.size(); }
std::size_t GgufFile::n_kv() const noexcept { return impl_->kv.size(); }
std::uint64_t GgufFile::file_size() const noexcept { return impl_->file.size(); }

std::string GgufFile::architecture() const { return get_string("general.architecture"); }

std::string GgufFile::model_name() const {
  const std::string name = get_string("general.name");
  if (!name.empty()) return name;
  return std::filesystem::path(impl_->path).filename().string();
}

bool GgufFile::has(std::string_view key) const noexcept {
  return impl_->kv.find(std::string(key)) != impl_->kv.end();
}

std::string GgufFile::get_string(std::string_view key, const std::string& fallback) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end() || it->second.type != kGGUFString) return fallback;
  return it->second.s;
}

std::int64_t GgufFile::get_i64(std::string_view key, std::int64_t fallback) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return fallback;
  const KVEntry& e = it->second;
  if (is_int_type(e.type)) return e.i;
  if (is_float_type(e.type)) return static_cast<std::int64_t>(e.f);
  return fallback;
}

std::int32_t GgufFile::get_i32(std::string_view key, std::int32_t fallback) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return fallback;
  const KVEntry& e = it->second;
  if (is_int_type(e.type)) return static_cast<std::int32_t>(e.i);
  if (is_float_type(e.type)) return static_cast<std::int32_t>(e.f);
  return fallback;
}

float GgufFile::get_f32(std::string_view key, float fallback) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return fallback;
  const KVEntry& e = it->second;
  if (is_float_type(e.type)) return static_cast<float>(e.f);
  if (is_int_type(e.type)) return static_cast<float>(e.i);
  return fallback;
}

bool GgufFile::get_bool(std::string_view key, bool fallback) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return fallback;
  const KVEntry& e = it->second;
  if (is_int_type(e.type)) return e.i != 0;
  return fallback;
}

std::vector<std::string> GgufFile::get_string_array(std::string_view key) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return {};
  const KVEntry& e = it->second;
  if (e.type == kGGUFArray && e.elem == kGGUFString) return e.strs;
  if (e.type == kGGUFString) return {e.s};
  return {};
}

std::vector<std::int32_t> GgufFile::get_i32_array(std::string_view key) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return {};
  const KVEntry& e = it->second;
  if (e.type != kGGUFArray || !is_int_type(e.elem)) return {};
  std::vector<std::int32_t> out;
  out.reserve(e.ints.size());
  for (const std::int64_t v : e.ints) out.push_back(static_cast<std::int32_t>(v));
  return out;
}

std::vector<float> GgufFile::get_f32_array(std::string_view key) const {
  const auto it = impl_->kv.find(std::string(key));
  if (it == impl_->kv.end()) return {};
  const KVEntry& e = it->second;
  if (e.type != kGGUFArray || !is_float_type(e.elem)) return {};
  std::vector<float> out;
  out.reserve(e.flts.size());
  for (const double v : e.flts) out.push_back(static_cast<float>(v));
  return out;
}

std::vector<std::pair<std::string, std::string>> GgufFile::kv_pairs() const {
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(impl_->kv.size());
  for (const auto& kv : impl_->kv) out.emplace_back(kv.first, elem_summary(kv.second));
  return out;
}

// ---- 张量目录 ----

std::vector<TensorInfo> GgufFile::tensors() const { return impl_->tensors; }

const TensorInfo* GgufFile::find(std::string_view name) const {
  const auto it = impl_->index.find(std::string(name));
  if (it == impl_->index.end()) return nullptr;
  return &impl_->tensors[it->second];
}

std::vector<TensorInfo> GgufFile::with_prefix(std::string_view prefix) const {
  std::vector<TensorInfo> out;
  for (const TensorInfo& t : impl_->tensors) {
    if (t.name.size() >= prefix.size() && t.name.compare(0, prefix.size(), prefix) == 0) {
      out.push_back(t);
    }
  }
  return out;
}

std::vector<std::string> GgufFile::tensor_names() const {
  std::vector<std::string> out;
  out.reserve(impl_->tensors.size());
  for (const TensorInfo& t : impl_->tensors) out.push_back(t.name);
  return out;
}

// ---- 解码 / 上传 ----

CpuTensor GgufFile::decode_to_cpu(std::string_view name) const {
  const TensorInfo* ti = find(name);
  if (ti == nullptr) {
    throw Error(Error::Code::InvalidArgument, "decode_to_cpu: no such tensor", std::string(name));
  }
  const std::uint32_t raw = impl_->raw_types.at(ti->name);
  const std::uint8_t* data = impl_->file.base() + ti->file_offset;
  const std::uint64_t nelem = ti->shape.nelement();

  CpuTensor out;
  out.name = ti->name;
  out.shape = ti->shape;

  if (ti->dtype == DType::U8) {
    if (ti->n_bytes < nelem) throw Error(Error::Code::Io, "truncated tensor data", ti->name);
    const std::byte* p = reinterpret_cast<const std::byte*>(data);
    out.bytes.assign(p, p + static_cast<std::size_t>(nelem));
    out.dtype = DType::U8;
    return out;
  }
  std::vector<std::byte> decoded;
  if (!decode_tensor_raw(raw, nelem, data, static_cast<std::size_t>(ti->n_bytes), decoded)) {
    throw Error(Error::Code::Unsupported, "decode_to_cpu: unsupported dtype",
                ti->name + " (" + gguf_type_name(raw) + " / " + to_string(ti->dtype) + ")");
  }
  out.bytes = std::move(decoded);
  // 块量化解码成 F32 流；非量化保持原 dtype（原样字节）。
  out.dtype = ggml_type_geom(raw).block_elems > 1 ? DType::F32 : ti->dtype;
  return out;
}

TensorRef GgufFile::upload(std::string_view name, DeviceArena& arena) const {
  const TensorInfo* ti = find(name);
  if (ti == nullptr) {
    throw Error(Error::Code::InvalidArgument, "upload: no such tensor", std::string(name));
  }
  if (ti->dtype == DType::Unknown) {
    throw Error(Error::Code::Unsupported, "upload: tensor dtype not in pt10::DType",
                ti->name + " (" + gguf_type_name(impl_->raw_types.at(ti->name)) + ")");
  }
  if (ti->n_bytes == 0 || ti->n_bytes > SIZE_MAX) {
    throw Error(Error::Code::Capacity, "upload: tensor byte size invalid", ti->name);
  }
  // 直传 GGUF 原生字节（量化块保持 BlockPacked，内核按 dtype 直读；见 kernels.hpp gemv_quant）。
  DeviceBuffer buf = arena.allocate(static_cast<std::size_t>(ti->n_bytes));
  const void* host = impl_->file.base() + ti->file_offset;
  copy(host, buf, CopyKind::HostToDevice);

  TensorRef ref;
  ref.buf = buf;
  ref.dtype = ti->dtype;
  ref.shape = ti->shape;
  ref.layout = dtype_is_block_quantized(ti->dtype) ? Layout::BlockPacked : Layout::RowMajor;
  ref.name = ti->name;
  return ref;
}

std::vector<TensorRef> GgufFile::load_layer(std::uint32_t layer, DeviceArena& arena,
                                            std::string_view role_prefix) const {
  const std::string prefix = "blk." + std::to_string(layer) + ".";
  std::vector<TensorRef> out;
  for (const TensorInfo& t : impl_->tensors) {
    if (t.name.size() <= prefix.size() || t.name.compare(0, prefix.size(), prefix) != 0) continue;
    const std::string suffix = t.name.substr(prefix.size());
    if (!role_prefix.empty() && suffix.compare(0, role_prefix.size(), role_prefix) != 0) continue;
    out.push_back(upload(t.name, arena));
  }
  return out;
}

// ---- 词表 ----

VocabMeta GgufFile::vocab() const {
  VocabMeta m;
  m.tokens = get_string_array("tokenizer.ggml.tokens");
  m.scores = get_f32_array("tokenizer.ggml.scores");
  m.token_type = get_i32_array("tokenizer.ggml.token_type");
  // merges：GGUF 存 "left right" 字符串，VocabMeta 要 token id 对（下标即 merge rank）。
  std::unordered_map<std::string, std::int32_t> token_to_id;
  token_to_id.reserve(m.tokens.size());
  for (std::size_t i = 0; i < m.tokens.size(); ++i) {
    token_to_id.emplace(m.tokens[i], static_cast<std::int32_t>(i));
  }
  for (const std::string& s : get_string_array("tokenizer.ggml.merges")) {
    const std::size_t sp = s.find(' ');
    if (sp == std::string::npos) continue;
    const auto l = token_to_id.find(s.substr(0, sp));
    const auto r = token_to_id.find(s.substr(sp + 1));
    if (l == token_to_id.end() || r == token_to_id.end()) continue;
    m.merges.emplace_back(l->second, r->second);
  }
  auto read_ids = [&](const char* plural, const char* singular) {
    std::vector<std::int32_t> v = get_i32_array(plural);
    if (v.empty() && has(singular)) v.push_back(get_i32(singular, -1));
    return v;
  };
  m.bos_token_ids = read_ids("tokenizer.ggml.bos_token_ids", "tokenizer.ggml.bos_token_id");
  m.eos_token_ids = read_ids("tokenizer.ggml.eos_token_ids", "tokenizer.ggml.eos_token_id");
  m.padding_token_ids =
      read_ids("tokenizer.ggml.padding_token_ids", "tokenizer.ggml.padding_token_id");
  m.eot_token_ids = read_ids("tokenizer.ggml.eot_token_ids", "tokenizer.ggml.eot_token_id");
  m.add_bos_token_ids =
      read_ids("tokenizer.ggml.add_bos_token_ids", "tokenizer.ggml.add_bos_token_id");
  m.nl_tokens_ids = read_ids("tokenizer.ggml.nl_tokens_ids", "tokenizer.ggml.nl_token_id");
  m.bos_token_id = get_i32("tokenizer.ggml.bos_token_id", -1);
  m.eos_token_id = get_i32("tokenizer.ggml.eos_token_id", -1);
  m.add_bos_token = get_bool("tokenizer.ggml.add_bos_token", false);
  m.byte_fallback = get_bool("tokenizer.ggml.byte_fallback", false);
  m.is_reversible = get_bool("tokenizer.ggml.is_reversible", false);
  m.tokenizer_type = get_string("tokenizer.ggml.model");
  m.chat_template = get_string("tokenizer.chat_template");
  auto read_str_list = [&](const char* key) {
    std::vector<std::string> v = get_string_array(key);
    if (v.empty() && has(key)) {
      const std::string s = get_string(key);
      if (!s.empty()) v.push_back(s);
    }
    return v;
  };
  m.pre = read_str_list("tokenizer.ggml.pre");
  m.suff = read_str_list("tokenizer.ggml.suff");
  m.line_sep = read_str_list("tokenizer.ggml.line_sep");
  // specials：CONTROL(3) / USER_DEFINED(4) 型 token（分词器侧还会自己按 token_type 再建表）。
  for (std::size_t i = 0; i < m.tokens.size() && i < m.token_type.size(); ++i) {
    if (m.token_type[i] == 3 || m.token_type[i] == 4) m.specials.push_back(m.tokens[i]);
  }
  return m;
}

}  // namespace pt10
