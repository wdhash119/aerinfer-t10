// SPDX-License-Identifier: Apache-2.0
// PLE 表实现（owner: w-kvple）：mmap 真实 GGUF 表 + 三档驻留策略与降级链路 +
// CPU 查表参考。真实表：openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf
// （单张量 per_layer_token_embd.weight，Q8_0，dims [128, 160003584]，行 136 B）。
#include "pt10/ple.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "ple_internal.hpp"

namespace pt10::ple {
namespace {

constexpr std::uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr std::size_t kGpuHeadroomBytes = 512ull * 1024ull * 1024ull;

std::string fmt_bytes(std::uint64_t b) {
  std::ostringstream os;
  double v = static_cast<double>(b);
  if (b >= kGiB) {
    os.setf(std::ios::fixed);
    os.precision(2);
    os << v / static_cast<double>(kGiB) << " GiB";
  } else if (b >= 1024ull * 1024ull) {
    os.setf(std::ios::fixed);
    os.precision(1);
    os << v / (1024.0 * 1024.0) << " MiB";
  } else {
    os << b << " B";
  }
  return os.str();
}

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool icontains(const std::string& hay, const std::string& needle) {
  return lower(hay).find(lower(needle)) != std::string::npos;
}

// ---- 最小 GGUF 头解析（只读映射内存的头部，不触碰张量数据页）----

class Reader {
 public:
  Reader(const std::uint8_t* p, std::size_t n) : p_(p), n_(n) {}
  std::size_t offset() const noexcept { return off_; }
  void need(std::size_t k) const {
    if (off_ + k > n_) {
      throw Error(Error::Code::Io, "PLE: truncated GGUF header");
    }
  }
  std::uint8_t u8() {
    need(1);
    return p_[off_++];
  }
  std::uint16_t u16() {
    need(2);
    std::uint16_t v = 0;
    std::memcpy(&v, p_ + off_, 2);
    off_ += 2;
    return v;
  }
  std::uint32_t u32() {
    need(4);
    std::uint32_t v = 0;
    std::memcpy(&v, p_ + off_, 4);
    off_ += 4;
    return v;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t v = 0;
    std::memcpy(&v, p_ + off_, 8);
    off_ += 8;
    return v;
  }
  std::string str() {
    const std::uint64_t len = u64();
    if (len > n_ - off_) {
      throw Error(Error::Code::Io, "PLE: truncated GGUF string");
    }
    std::string s(reinterpret_cast<const char*>(p_ + off_), static_cast<std::size_t>(len));
    off_ += static_cast<std::size_t>(len);
    return s;
  }
  void skip(std::uint64_t bytes) {
    if (bytes > n_ - off_) throw Error(Error::Code::Io, "PLE: truncated GGUF value");
    off_ += static_cast<std::size_t>(bytes);
  }

 private:
  const std::uint8_t* p_;
  std::size_t n_;
  std::size_t off_ = 0;
};

// GGUF value type id -> 标量字节数 / 是否字符串 / 数组；未知返回 0。
void skip_value(Reader& r, std::uint32_t type, int depth = 0) {
  if (depth > 4) throw Error(Error::Code::Io, "PLE: nested GGUF array too deep");
  switch (type) {
    case 0:
    case 1:
    case 7:
      r.skip(1);
      return;
    case 2:
    case 3:
      r.skip(2);
      return;
    case 4:
    case 5:
    case 6:
      r.skip(4);
      return;
    case 10:
    case 11:
    case 12:
      r.skip(8);
      return;
    case 8: {
      const std::uint64_t n = r.u64();
      r.skip(n);
      return;
    }
    case 9: {
      const std::uint32_t et = r.u32();
      const std::uint64_t n = r.u64();
      for (std::uint64_t i = 0; i < n; ++i) skip_value(r, et, depth + 1);
      return;
    }
    default:
      throw Error(Error::Code::Unsupported, "PLE: unknown GGUF metadata value type " +
                                                std::to_string(type));
  }
}

bool read_scalar_uint(Reader& r, std::uint32_t type, std::uint64_t& out) {
  switch (type) {
    case 0:
    case 7:
      out = r.u8();
      return true;
    case 1: {
      std::int8_t v = static_cast<std::int8_t>(r.u8());
      out = static_cast<std::uint64_t>(static_cast<std::int64_t>(v));
      return true;
    }
    case 2:
      out = r.u16();
      return true;
    case 3: {
      std::int16_t v = static_cast<std::int16_t>(r.u16());
      out = static_cast<std::uint64_t>(static_cast<std::int64_t>(v));
      return true;
    }
    case 4:
      out = r.u32();
      return true;
    case 5: {
      std::int32_t v = static_cast<std::int32_t>(r.u32());
      out = static_cast<std::uint64_t>(static_cast<std::int64_t>(v));
      return true;
    }
    case 10:
      out = r.u64();
      return true;
    case 11: {
      std::int64_t v = static_cast<std::int64_t>(r.u64());
      out = static_cast<std::uint64_t>(v);
      return true;
    }
    default:
      return false;
  }
}

float half_to_float(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // subnormal
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct ParsedTable {
  std::uint64_t rows = 0;
  std::uint64_t columns = 0;
  std::uint32_t entry_bytes = 0;
  std::uint32_t ngram_size = 0;
  int ggml_type = -1;
  std::size_t data_offset = 0;
};

ParsedTable parse_ple_gguf(const std::uint8_t* base, std::size_t size) {
  if (size < 24 || std::memcmp(base, "GGUF", 4) != 0) {
    throw Error(Error::Code::Unsupported, "PLE: table file is not a GGUF v2/v3 file");
  }
  Reader r(base, size);
  r.skip(4);
  const std::uint32_t version = r.u32();
  if (version < 2 || version > 3) {
    throw Error(Error::Code::Unsupported, "PLE: unsupported GGUF version " +
                                              std::to_string(version));
  }
  const std::uint64_t n_tensors = r.u64();
  const std::uint64_t n_kv = r.u64();
  if (n_tensors == 0 || n_tensors > 100000 || n_kv > 1000000) {
    throw Error(Error::Code::Io, "PLE: implausible GGUF header counts");
  }

  std::uint64_t alignment = 32;
  std::uint32_t ngram = 0;
  for (std::uint64_t i = 0; i < n_kv; ++i) {
    const std::string key = r.str();
    const std::uint32_t type = r.u32();
    if (type == 8) {
      const std::string s = r.str();
      (void)s;
    } else {
      std::uint64_t v = 0;
      if (read_scalar_uint(r, type, v)) {
        if (key == "general.alignment") alignment = v;
        if (icontains(key, "ngram")) ngram = static_cast<std::uint32_t>(v);
      } else {
        skip_value(r, type);
      }
    }
  }

  std::string chosen_name;
  std::vector<std::uint64_t> chosen_dims;
  std::uint32_t chosen_type = 0;
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    const std::string name = r.str();
    const std::uint32_t ndim = r.u32();
    if (ndim > 8) throw Error(Error::Code::Io, "PLE: implausible tensor rank");
    std::vector<std::uint64_t> dims(ndim);
    for (std::uint32_t d = 0; d < ndim; ++d) dims[d] = r.u64();
    const std::uint32_t type = r.u32();
    (void)r.u64();  // offset（数据区起点另算）
    if (chosen_name.empty() || icontains(name, "per_layer_token_embd")) {
      chosen_name = name;
      chosen_dims = dims;
      chosen_type = type;
    }
  }
  if (chosen_name.empty() || chosen_dims.size() < 2) {
    throw Error(Error::Code::Io, "PLE: GGUF has no 2-D PLE tensor");
  }
  const std::uint64_t columns = chosen_dims[0];
  std::uint64_t rows = 1;
  for (std::size_t d = 1; d < chosen_dims.size(); ++d) rows *= chosen_dims[d];
  std::uint64_t row_bytes = 0;
  switch (chosen_type) {
    case 0:  // F32
      row_bytes = columns * 4;
      break;
    case 1:  // F16
      row_bytes = columns * 2;
      break;
    case 8:  // Q8_0
      if (columns % 32 != 0) {
        throw Error(Error::Code::Contract, "PLE: Q8_0 row width not multiple of 32");
      }
      row_bytes = (columns / 32) * 34;
      break;
    default:
      throw Error(Error::Code::Unsupported,
                  "PLE: unsupported GGUF tensor type id " + std::to_string(chosen_type));
  }
  const std::size_t header_end = r.offset();
  const std::size_t align = alignment > 0 ? static_cast<std::size_t>(alignment) : 32;
  const std::size_t data_off = (header_end + align - 1) / align * align;
  if (rows != 0 && row_bytes > (size - std::min(size, data_off)) / rows) {
    throw Error(Error::Code::Io, "PLE: tensor exceeds file size",
                "need " + std::to_string(rows * row_bytes) + " B from offset " +
                    std::to_string(data_off) + ", file " + std::to_string(size) + " B");
  }
  ParsedTable t;
  t.rows = rows;
  t.columns = columns;
  t.entry_bytes = static_cast<std::uint32_t>(row_bytes);
  t.ngram_size = ngram;
  t.ggml_type = static_cast<int>(chosen_type);
  t.data_offset = data_off;
  return t;
}

std::string resolve_ple_path(const std::string& model_path_or_dir, const arch::PleDesc& desc) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path given(model_path_or_dir);
  std::vector<fs::path> candidates;

  auto add_candidate = [&](const fs::path& p) {
    if (!p.empty() && fs::is_regular_file(p, ec)) candidates.push_back(p);
  };

  if (fs::is_directory(given, ec)) {
    if (!desc.artifact_path_hint.empty()) {
      add_candidate(fs::path(desc.artifact_path_hint));
      add_candidate(given / desc.artifact_path_hint);
    }
    for (const auto& e : fs::directory_iterator(given, ec)) {
      if (!e.is_regular_file()) continue;
      const std::string n = e.path().filename().string();
      if (icontains(n, "ple") && icontains(n, ".gguf")) candidates.push_back(e.path());
    }
  } else if (fs::is_regular_file(given, ec)) {
    if (!desc.artifact_path_hint.empty()) {
      add_candidate(given.parent_path() / desc.artifact_path_hint);
      add_candidate(fs::path(desc.artifact_path_hint));
    }
    const std::string name = given.filename().string();
    if (icontains(name, ".gguf-bundle")) {
      // gguf-bundle-v1 JSON manifest：只读这一个小文件，找含 "ple" 的 .gguf 组件。
      std::ifstream in(given, std::ios::binary);
      std::stringstream ss;
      ss << in.rdbuf();
      const std::string text = ss.str();
      std::size_t pos = 0;
      while ((pos = text.find('"', pos)) != std::string::npos) {
        const std::size_t end = text.find('"', pos + 1);
        if (end == std::string::npos) break;
        const std::string tok = text.substr(pos + 1, end - pos - 1);
        if (icontains(tok, "ple") && icontains(tok, ".gguf")) {
          add_candidate(given.parent_path() / tok);
          add_candidate(fs::path(tok));
        }
        pos = end + 1;
      }
    } else if (icontains(name, "ple") && icontains(name, ".gguf")) {
      candidates.push_back(given);
    } else {
      // 给定的是 text GGUF：在同目录找含 ple 的 GGUF。
      for (const auto& e : fs::directory_iterator(given.parent_path(), ec)) {
        if (!e.is_regular_file()) continue;
        const std::string n = e.path().filename().string();
        if (icontains(n, "ple") && icontains(n, ".gguf")) candidates.push_back(e.path());
      }
    }
  }
  if (candidates.empty()) {
    throw Error(Error::Code::Io, "PLE: cannot locate PLE table file from " + model_path_or_dir);
  }
  // 优先与 hint 匹配的名字，否则按路径字典序取第一个，保证确定性。
  if (!desc.artifact_path_hint.empty()) {
    const std::string hint_name = fs::path(desc.artifact_path_hint).filename().string();
    for (const auto& c : candidates) {
      if (c.filename().string() == hint_name) return c.string();
    }
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates.front().string();
}

}  // namespace

// ---- Impl ----

class PleTable::Impl {
 public:
  int fd = -1;
  const std::uint8_t* base = nullptr;        // mmap 文件起点
  std::size_t map_bytes = 0;
  std::size_t tensor_offset = 0;             // 张量数据在文件内的偏移（GGUF header 之后）
  const std::uint8_t* tensor_base = nullptr; // host_base()：表数据起点
  std::string path;
  std::uint64_t rows = 0;
  std::uint64_t columns = 0;
  std::uint32_t ngram_size = 0;
  std::uint32_t entry_bytes = 0;
  int ggml_type = -1;
  bool valid = false;

  Residency effective = Residency::HostMmapOnly;
  std::size_t pinned_bytes = 0;
  std::size_t mirrored_bytes = 0;
  std::string note;
  void* pinned_region = nullptr;  // cudaHostRegister 的页对齐区域 或 cudaHostAlloc 的 staging
  bool pinned_registered = false;
  void* mirror_ptr = nullptr;
  void* device_base = nullptr;

  ~Impl() {
    release();
    if (base != nullptr && base != MAP_FAILED) ::munmap(const_cast<std::uint8_t*>(base), map_bytes);
    if (fd >= 0) ::close(fd);
  }

  void release() {
    if (pinned_region != nullptr) {
      if (pinned_registered) {
        cuda_api::host_unregister(pinned_region);
      } else {
        cuda_api::free_pinned(pinned_region);
      }
      pinned_region = nullptr;
      pinned_registered = false;
    }
    if (mirror_ptr != nullptr) {
      cuda_api::free_mem(mirror_ptr);
      mirror_ptr = nullptr;
    }
    pinned_bytes = 0;
    mirrored_bytes = 0;
    device_base = nullptr;
    effective = Residency::HostMmapOnly;
  }

  bool try_pin(std::size_t request, std::string& why) {
    if (request == 0) {
      why = "pin budget is 0";
      return false;
    }
    const std::uint64_t avail = read_mem_available_bytes();
    const std::uint64_t safe_limit = avail / 2;
    if (request > safe_limit) {
      why = "requested " + fmt_bytes(request) + " > host safe pin limit " +
            fmt_bytes(safe_limit) + " (MemAvailable " + fmt_bytes(avail) +
            ", policy = at most 50% of available), fell back to mmap";
      return false;
    }
    if (!cuda_api::device_count_ok()) {
      why = "no visible CUDA device, fell back to mmap";
      return false;
    }
    constexpr std::uintptr_t kPage = 4096;
    auto align_down = [](std::uintptr_t v) { return v & ~(kPage - 1); };
    auto align_up = [](std::uintptr_t v) { return (v + kPage - 1) & ~(kPage - 1); };
    // 路径 1：cudaHostRegister 直接注册 mmap 里覆盖表前缀的页对齐区域（零拷贝）。
    const std::uintptr_t tbase = reinterpret_cast<std::uintptr_t>(tensor_base);
    const std::uintptr_t region_start = align_down(tbase);
    const std::uintptr_t map_end =
        align_up(reinterpret_cast<std::uintptr_t>(base) + map_bytes);
    std::uintptr_t region_end = align_up(tbase + request);
    if (region_end > map_end) region_end = map_end;
    if (region_end <= region_start) region_end = region_start + kPage;
    std::string err;
    if (cuda_api::host_register(reinterpret_cast<void*>(region_start),
                                region_end - region_start, err)) {
      pinned_region = reinterpret_cast<void*>(region_start);
      pinned_registered = true;
      pinned_bytes = request;
      device_base = const_cast<std::uint8_t*>(tensor_base);
      effective = Residency::PinnedHostUva;
      return true;
    }
    // 路径 2：注册 file-backed mmap 被驱动拒绝时，分配 pinned staging 并拷贝表前缀。
    std::string err2;
    void* staged = cuda_api::alloc_pinned(request, err2);
    if (staged == nullptr) {
      why = err + "; " + err2 + ", fell back to mmap";
      return false;
    }
    std::memcpy(staged, tensor_base, request);
    std::string err3;
    void* dev = cuda_api::pinned_device_ptr(staged, err3);
    if (dev == nullptr) {
      cuda_api::free_pinned(staged);
      why = err + "; " + err3 + ", fell back to mmap";
      return false;
    }
    pinned_region = staged;
    pinned_registered = false;
    pinned_bytes = request;
    device_base = dev;
    effective = Residency::PinnedHostUva;
    return true;
  }

  void request(Residency want, std::size_t budget_bytes) {
    release();
    note.clear();
    if (!valid) {
      note = "table is not open";
      return;
    }
    const std::size_t request = std::min<std::size_t>(budget_bytes, map_bytes);
    if (want == Residency::HostMmapOnly) {
      return;
    }
    if (want == Residency::PinnedHostUva) {
      std::string why;
      if (!try_pin(request, why)) {
        effective = Residency::HostMmapOnly;
        note = why;
      }
      return;
    }
    if (want == Residency::GpuMirrorPartial) {
      std::string prefix;
      const std::size_t gpu_free = cuda_api::gpu_free_bytes();
      const std::size_t gpu_limit =
          gpu_free > kGpuHeadroomBytes ? gpu_free - kGpuHeadroomBytes : 0;
      std::size_t bytes = std::min(request, gpu_limit);
      std::uint64_t rows_mirror =
          entry_bytes > 0 ? static_cast<std::uint64_t>(bytes / entry_bytes) : 0;
      if (rows_mirror > rows) rows_mirror = rows;
      bytes = static_cast<std::size_t>(rows_mirror) * entry_bytes;
      if (bytes == 0) {
        prefix = "GPU mirror unavailable (GPU free " + fmt_bytes(gpu_free) +
                 ", requested " + fmt_bytes(request) + "); ";
      } else {
        std::string err;
        void* p = cuda_api::alloc(bytes, err);
        if (p == nullptr) {
          prefix = err + "; ";
        } else if (!cuda_api::copy_h2d(p, tensor_base, bytes, err)) {
          cuda_api::free_mem(p);
          prefix = err + "; ";
        } else {
          mirror_ptr = p;
          mirrored_bytes = bytes;
          device_base = p;
          effective = Residency::GpuMirrorPartial;
          if (bytes < request) {
            note = "mirrored first " + fmt_bytes(bytes) + " of requested " +
                   fmt_bytes(request) + " (" + std::to_string(rows_mirror) + " of " +
                   std::to_string(rows) + " rows); remainder stays on host mmap";
          }
          return;
        }
      }
      // GPU 镜像失败：按降级链尝试 PinnedHostUva，再退 HostMmapOnly。
      std::string why;
      if (try_pin(request, why)) {
        note = prefix + "degraded to PinnedHostUva (" + fmt_bytes(pinned_bytes) + " pinned)";
      } else {
        effective = Residency::HostMmapOnly;
        note = prefix + why;
      }
      return;
    }
    note = "unknown Residency enum value, fell back to mmap";
  }
};

// ---- 公共接口 ----

std::string to_string(Residency r) {
  switch (r) {
    case Residency::HostMmapOnly:
      return "HostMmapOnly";
    case Residency::PinnedHostUva:
      return "PinnedHostUva";
    case Residency::GpuMirrorPartial:
      return "GpuMirrorPartial";
  }
  return "Unknown";
}

PleTable::PleTable() : impl_(std::make_shared<Impl>()) {}
PleTable::~PleTable() = default;

PleTable PleTable::open_mmap(const std::string& path) {
  PleTable t;
  auto& im = *t.impl_;
  im.path = path;
  im.fd = ::open(path.c_str(), O_RDONLY);
  if (im.fd < 0) {
    throw Error(Error::Code::Io, "PLE: cannot open file: " + path);
  }
  struct stat st {};
  if (::fstat(im.fd, &st) != 0 || st.st_size <= 0) {
    ::close(im.fd);
    im.fd = -1;
    throw Error(Error::Code::Io, "PLE: cannot stat file: " + path);
  }
  im.map_bytes = static_cast<std::size_t>(st.st_size);
  void* m = ::mmap(nullptr, im.map_bytes, PROT_READ, MAP_SHARED, im.fd, 0);
  if (m == MAP_FAILED) {
    ::close(im.fd);
    im.fd = -1;
    im.map_bytes = 0;
    throw Error(Error::Code::Io, "PLE: mmap failed: " + path);
  }
  im.base = static_cast<const std::uint8_t*>(m);

  const ParsedTable pt = parse_ple_gguf(im.base, im.map_bytes);
  im.tensor_offset = pt.data_offset;
  im.tensor_base = im.base + pt.data_offset;
  im.rows = pt.rows;
  im.columns = pt.columns;
  im.entry_bytes = pt.entry_bytes;
  im.ngram_size = pt.ngram_size;
  im.ggml_type = pt.ggml_type;
  im.valid = true;
  im.effective = Residency::HostMmapOnly;
  return t;
}

PleTable PleTable::open_from_bundle(const std::string& model_path_or_dir,
                                    const arch::PleDesc& desc) {
  const std::string p = resolve_ple_path(model_path_or_dir, desc);
  PleTable t = open_mmap(p);
  auto& im = *t.impl_;
  if (desc.ngram_size != 0) im.ngram_size = desc.ngram_size;
  if (desc.table_cols != 0 && desc.table_cols != im.columns) {
    throw Error(Error::Code::Contract, "PLE: table columns mismatch with profile",
                "profile " + std::to_string(desc.table_cols) + ", file " +
                    std::to_string(im.columns));
  }
  if (desc.table_rows != 0 && desc.table_rows != im.rows) {
    throw Error(Error::Code::Contract, "PLE: table rows mismatch with profile",
                "profile " + std::to_string(desc.table_rows) + ", file " +
                    std::to_string(im.rows));
  }
  return t;
}

bool PleTable::valid() const noexcept { return impl_ && impl_->valid; }
const std::string& PleTable::path() const { return impl_->path; }
std::uint64_t PleTable::rows() const noexcept { return impl_->rows; }
std::uint64_t PleTable::columns() const noexcept { return impl_->columns; }
std::size_t PleTable::file_bytes() const noexcept { return impl_->map_bytes; }
std::uint32_t PleTable::ngram_size() const noexcept { return impl_->ngram_size; }
std::uint32_t PleTable::entry_bytes() const noexcept { return impl_->entry_bytes; }
const void* PleTable::host_base() const noexcept { return impl_->tensor_base; }
Residency PleTable::residency() const noexcept { return impl_->effective; }
std::size_t PleTable::pinned_bytes() const noexcept { return impl_->pinned_bytes; }
std::size_t PleTable::mirrored_bytes() const noexcept { return impl_->mirrored_bytes; }

void PleTable::request_residency(Residency want, std::size_t budget_bytes) {
  impl_->request(want, budget_bytes);
}

const void* PleTable::device_readable_base() const noexcept { return impl_->device_base; }

PleTable::Status PleTable::status() const {
  Status s;
  s.effective = impl_->effective;
  s.pinned_bytes = impl_->pinned_bytes;
  s.mirrored_bytes = impl_->mirrored_bytes;
  s.degradation_note = impl_->note;
  return s;
}

std::vector<LayerPlePlan> plans_for_layers(const arch::Profile& p) {
  std::vector<LayerPlePlan> out(p.n_layers);
  const arch::PleDesc& d = p.ple;
  if (!d.enabled) return out;
  // 区间 [start_layer, end_layer)；end_layer==0 视为到末层。
  const std::uint32_t begin = std::min(d.start_layer, p.n_layers);
  const std::uint32_t end = d.end_layer == 0 ? p.n_layers : std::min(d.end_layer, p.n_layers);
  for (std::uint32_t l = begin; l < end; ++l) {
    bool has_ple = true;
    if (p.layer_has_ple.size() == p.n_layers) has_ple = p.layer_has_ple[l];
    if (!has_ple) continue;
    LayerPlePlan plan;
    plan.active = true;
    // kv_len_shrink 是百分比口径（每 token 缩短的 KV 比例，0..100）。
    if (d.kv_len_shrink > 0) {
      plan.shrink_numerator = d.kv_len_shrink;
      plan.shrink_denominator = 100;
    } else {
      plan.shrink_numerator = 0;
      plan.shrink_denominator = 1;
    }
    plan.conv_present = d.conv_kernel > 0;
    plan.conv_kernel = d.conv_kernel;
    out[l] = plan;
  }
  return out;
}

// ---- CPU 查表参考实现 ----

void dequant_row_q8_0(const void* row, std::uint32_t columns, float* out) {
  if (columns % 32 != 0) {
    throw Error(Error::Code::InvalidArgument, "dequant_row_q8_0: columns must be multiple of 32");
  }
  const auto* p = static_cast<const std::uint8_t*>(row);
  const std::uint32_t blocks = columns / 32;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::size_t off = static_cast<std::size_t>(b) * 34;
    std::uint16_t d16 = 0;
    std::memcpy(&d16, p + off, 2);
    const float d = half_to_float(d16);
    for (std::uint32_t i = 0; i < 32; ++i) {
      const std::int8_t q = static_cast<std::int8_t>(p[off + 2 + i]);
      out[b * 32 + i] = d * static_cast<float>(q);
    }
  }
}

void ple_lookup_rows_cpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                         float* out) {
  if (!table.valid()) {
    throw Error(Error::Code::InvalidArgument, "ple_lookup_rows_cpu: table is not open");
  }
  const auto* base = static_cast<const std::uint8_t*>(table.host_base());
  const std::uint32_t cols = static_cast<std::uint32_t>(table.columns());
  const std::size_t eb = table.entry_bytes();
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t row = row_ids[i];
    if (row >= table.rows()) {
      throw Error(Error::Code::InvalidArgument, "PLE lookup row out of range",
                  std::to_string(row) + " >= " + std::to_string(table.rows()));
    }
    // 只读取该行 entry_bytes（mmap 按页缺页读入，不整表常驻）。
    dequant_row_q8_0(base + row * eb, cols, out + i * cols);
  }
}

// ---- 主机可用内存 ----

std::uint64_t read_mem_available_bytes() {
  if (const char* ov = std::getenv("PT10_PLE_AVAIL_BYTES_OVERRIDE")) {
    return std::strtoull(ov, nullptr, 10);
  }
  std::ifstream in("/proc/meminfo");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream ls(line.substr(13));
      std::uint64_t kb = 0;
      if (ls >> kb) return kb * 1024ull;
    }
  }
  const long pages = ::sysconf(_SC_AVPHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    return static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size);
  }
  return 0;
}

}  // namespace pt10::ple
