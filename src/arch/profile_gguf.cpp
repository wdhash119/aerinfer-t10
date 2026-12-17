// SPDX-License-Identifier: Apache-2.0
// GgufFile -> MetadataSource 适配器 + profile_from_gguf 入口。
// 纯构建逻辑在 profile_builder.cpp（不依赖 GgufFile，离线可测）；本文件只做转发。
#include "pt10/gguf.hpp"
#include "profile_source.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace pt10::arch {
namespace {

class GgufMetadataSource final : public MetadataSource {
 public:
  explicit GgufMetadataSource(const GgufFile& file) : file_(file) {}

  std::string architecture() const override { return file_.architecture(); }
  std::string model_name() const override { return file_.model_name(); }

  bool has(std::string_view key) const override { return file_.has(key); }
  std::string get_string(std::string_view key, const std::string& fallback) const override {
    return file_.get_string(key, fallback);
  }
  std::int64_t get_i64(std::string_view key, std::int64_t fallback) const override {
    return file_.get_i64(key, fallback);
  }
  float get_f32(std::string_view key, float fallback) const override {
    return file_.get_f32(key, fallback);
  }
  bool get_bool(std::string_view key, bool fallback) const override {
    return file_.get_bool(key, fallback);
  }
  std::vector<std::int64_t> get_i64_array(std::string_view key) const override {
    // GgufFile 只暴露 i32 数组读取；GGUF 的 bool 数组按 0/1 存在 i32 视图里。
    const auto v = file_.get_i32_array(key);
    return std::vector<std::int64_t>(v.begin(), v.end());
  }
  std::vector<std::string> get_string_array(std::string_view key) const override {
    return file_.get_string_array(key);
  }

 private:
  const GgufFile& file_;
};

}  // namespace

Profile profile_from_gguf(const GgufFile& file) {
  const GgufMetadataSource src(file);
  return build_profile_from(src);
}

}  // namespace pt10::arch
