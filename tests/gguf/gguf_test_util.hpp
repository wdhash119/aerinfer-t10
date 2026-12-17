// SPDX-License-Identifier: Apache-2.0
// tests/gguf 公共工具：合成 GGUF v3 写入器（不依赖任何实现代码，独立按 GGUF spec 拼字节）、
// 临时文件/目录管理与断言宏。合成文件用于验证解析器的元数据类型、目录几何、四种 bundle 形态，
// 以及"不支持的量化必须报 Error{Unsupported}"。
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace pt10test {

inline void put_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
inline void put_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
inline void put_f32(std::vector<std::uint8_t>& b, float v) {
  std::uint32_t w = 0;
  std::memcpy(&w, &v, 4);
  put_u32(b, w);
}
inline void put_f64(std::vector<std::uint8_t>& b, double v) {
  std::uint64_t w = 0;
  std::memcpy(&w, &v, 8);
  put_u64(b, w);
}
inline void put_bytes(std::vector<std::uint8_t>& b, const void* p, std::size_t n) {
  const std::uint8_t* q = static_cast<const std::uint8_t*>(p);
  b.insert(b.end(), q, q + n);
}
inline void put_str(std::vector<std::uint8_t>& b, const std::string& s) {
  put_u64(b, s.size());
  put_bytes(b, s.data(), s.size());
}
inline std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct TensorSpec {
  std::string name;
  std::uint32_t ggml_type = 0;
  std::vector<std::uint64_t> dims;
  std::vector<std::uint8_t> data;
};

class GgufBuilder {
 public:
  std::uint32_t alignment = 32;

  void kv_string(const std::string& k, const std::string& v) {
    put_str(kv_, k);
    put_u32(kv_, 8);
    put_str(kv_, v);
    ++n_kv_;
  }
  void kv_u32(const std::string& k, std::uint32_t v) {
    put_str(kv_, k);
    put_u32(kv_, 4);
    put_u32(kv_, v);
    ++n_kv_;
  }
  void kv_i32(const std::string& k, std::int32_t v) {
    put_str(kv_, k);
    put_u32(kv_, 5);
    put_u32(kv_, static_cast<std::uint32_t>(v));
    ++n_kv_;
  }
  void kv_u64(const std::string& k, std::uint64_t v) {
    put_str(kv_, k);
    put_u32(kv_, 10);
    put_u64(kv_, v);
    ++n_kv_;
  }
  void kv_i64(const std::string& k, std::int64_t v) {
    put_str(kv_, k);
    put_u32(kv_, 11);
    put_u64(kv_, static_cast<std::uint64_t>(v));
    ++n_kv_;
  }
  void kv_f32(const std::string& k, float v) {
    put_str(kv_, k);
    put_u32(kv_, 6);
    put_f32(kv_, v);
    ++n_kv_;
  }
  void kv_bool(const std::string& k, bool v) {
    put_str(kv_, k);
    put_u32(kv_, 7);
    kv_.push_back(v ? 1 : 0);
    ++n_kv_;
  }
  void kv_string_array(const std::string& k, const std::vector<std::string>& vs) {
    put_str(kv_, k);
    put_u32(kv_, 9);
    put_u32(kv_, 8);
    put_u64(kv_, vs.size());
    for (const std::string& s : vs) put_str(kv_, s);
    ++n_kv_;
  }
  void kv_i32_array(const std::string& k, const std::vector<std::int32_t>& vs) {
    put_str(kv_, k);
    put_u32(kv_, 9);
    put_u32(kv_, 5);
    put_u64(kv_, vs.size());
    for (const std::int32_t v : vs) put_u32(kv_, static_cast<std::uint32_t>(v));
    ++n_kv_;
  }
  void kv_f32_array(const std::string& k, const std::vector<float>& vs) {
    put_str(kv_, k);
    put_u32(kv_, 9);
    put_u32(kv_, 6);
    put_u64(kv_, vs.size());
    for (const float v : vs) put_f32(kv_, v);
    ++n_kv_;
  }
  void kv_u8(const std::string& k, std::uint8_t v) {
    put_str(kv_, k);
    put_u32(kv_, 0);
    kv_.push_back(v);
    ++n_kv_;
  }

  void add_tensor(const std::string& name, std::uint32_t ggml_type,
                  const std::vector<std::uint64_t>& dims, const std::vector<std::uint8_t>& data) {
    TensorSpec t;
    t.name = name;
    t.ggml_type = ggml_type;
    t.dims = dims;
    t.data = data;
    tensors_.push_back(std::move(t));
  }

  std::vector<std::uint8_t> build() const {
    std::vector<std::uint8_t> out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);  // version 3
    put_u64(out, tensors_.size());
    put_u64(out, n_kv_);
    out.insert(out.end(), kv_.begin(), kv_.end());

    // 目录字节数：name(u64+bytes) + nd(u32) + dims(u64*n) + type(u32) + rel_off(u64)
    std::size_t dir_bytes = 0;
    for (const TensorSpec& t : tensors_) {
      dir_bytes += 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8;
    }
    const std::size_t data_offset = align_up(out.size() + dir_bytes, alignment);

    std::vector<std::uint64_t> rel(tensors_.size(), 0);
    std::uint64_t cur = 0;
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      cur = align_up(static_cast<std::size_t>(cur), alignment);
      rel[i] = cur;
      cur += tensors_[i].data.size();
    }

    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      const TensorSpec& t = tensors_[i];
      put_str(out, t.name);
      put_u32(out, static_cast<std::uint32_t>(t.dims.size()));
      for (const std::uint64_t d : t.dims) put_u64(out, d);
      put_u32(out, t.ggml_type);
      put_u64(out, rel[i]);
    }
    while (out.size() < data_offset) out.push_back(0);
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      const TensorSpec& t = tensors_[i];
      const std::size_t at = data_offset + static_cast<std::size_t>(rel[i]);
      if (out.size() < at) out.resize(at, 0);
      out.insert(out.end(), t.data.begin(), t.data.end());
    }
    return out;
  }

  void write_to(const std::string& path) const {
    const std::vector<std::uint8_t> bytes = build();
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    if (!o) throw std::runtime_error("cannot write " + path);
    o.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!o) throw std::runtime_error("write failed " + path);
  }

 private:
  std::vector<std::uint8_t> kv_;
  std::uint64_t n_kv_ = 0;
  std::vector<TensorSpec> tensors_;
};

// 进程内唯一的临时目录；析构时清理。
class TempDir {
 public:
  explicit TempDir(const std::string& tag) {
    path_ = (std::filesystem::temp_directory_path() /
             ("pt10_test_" + tag + "_" +
              std::to_string(static_cast<long long>(
                  std::chrono::steady_clock::now().time_since_epoch().count()))))
                .string();
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  const std::string& path() const { return path_; }
  std::string file(const std::string& name) const { return path_ + "/" + name; }

 private:
  std::string path_;
};

// 断言：失败打印文件:行并退出非零（ctest 判 FAIL）。成功不噪音。
inline int& failures() {
  static int n = 0;
  return n;
}
inline int& checks() {
  static int n = 0;
  return n;
}
#define CHECK(cond)                                                                      \
  do {                                                                                   \
    ++::pt10test::checks();                                                              \
    if (!(cond)) {                                                                       \
      ++::pt10test::failures();                                                          \
      std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
    }                                                                                    \
  } while (0)

#define CHECK_EQ(a, b)                                                                     \
  do {                                                                                     \
    ++::pt10test::checks();                                                                \
    const auto va_ = (a);                                                                  \
    const auto vb_ = (b);                                                                  \
    if (!(va_ == vb_)) {                                                                   \
      ++::pt10test::failures();                                                            \
      std::cerr << "CHECK_EQ FAILED " << __FILE__ << ":" << __LINE__ << ": " #a " == " #b   \
                << " (got " << va_ << " vs " << vb_ << ")\n";                              \
    }                                                                                      \
  } while (0)

// 运行一段预期抛 Error{code} 的代码。
#define CHECK_THROWS_CODE(expr, want_code)                                               \
  do {                                                                                   \
    ++::pt10test::checks();                                                              \
    bool threw_ = false;                                                                 \
    try {                                                                                \
      expr;                                                                              \
    } catch (const ::pt10::Error& e_) {                                                  \
      threw_ = true;                                                                     \
      if (e_.code() != (want_code)) {                                                    \
        ++::pt10test::failures();                                                        \
        std::cerr << "CHECK_THROWS_CODE FAILED " << __FILE__ << ":" << __LINE__          \
                  << ": wrong code for " #expr << " (" << static_cast<int>(e_.code())     \
                  << " != " << static_cast<int>(want_code) << ")\n";                     \
      }                                                                                  \
    } catch (const std::exception& e_) {                                                 \
      threw_ = true;                                                                     \
      ++::pt10test::failures();                                                          \
      std::cerr << "CHECK_THROWS_CODE FAILED " << __FILE__ << ":" << __LINE__            \
                << ": wrong exception type: " << e_.what() << "\n";                      \
    }                                                                                    \
    if (!threw_) {                                                                       \
      ++::pt10test::failures();                                                          \
      std::cerr << "CHECK_THROWS_CODE FAILED " << __FILE__ << ":" << __LINE__            \
                << ": did not throw: " #expr << "\n";                                    \
    }                                                                                    \
  } while (0)

inline int report(const char* name) {
  std::cout << name << ": checks=" << checks() << " failures=" << failures() << "\n";
  return failures() == 0 ? 0 : 1;
}

}  // namespace pt10test
