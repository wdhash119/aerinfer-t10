// SPDX-License-Identifier: Apache-2.0
// 域内私有头：Profile 纯构建层与 GgufFile 解耦的接口。
//
// profile_builder.cpp 只依赖本接口，不 include gguf.hpp 的实现；
// profile_gguf.cpp 把 GgufFile 适配成 MetadataSource。这样 tests/arch
// 可以用内存字典驱动 build_profile_from，不等 w-loader 的 GgufFile 落地。
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/arch.hpp"

namespace pt10::arch {

/// build_profile_from 需要的键值视图。方法形状与 GgufFile 的读取接口一致
/// （缺省回落语义相同），GgufFile 适配器逐方法转发。
class MetadataSource {
 public:
  virtual ~MetadataSource() = default;

  virtual std::string architecture() const = 0;  ///< general.architecture
  virtual std::string model_name() const = 0;    ///< general.name，缺省回落文件名

  virtual bool has(std::string_view key) const = 0;
  virtual std::string get_string(std::string_view key, const std::string& fallback = {}) const = 0;
  virtual std::int64_t get_i64(std::string_view key, std::int64_t fallback = 0) const = 0;
  virtual float get_f32(std::string_view key, float fallback = 0.0f) const = 0;
  virtual bool get_bool(std::string_view key, bool fallback = false) const = 0;
  virtual std::vector<std::int64_t> get_i64_array(std::string_view key) const = 0;
  virtual std::vector<std::string> get_string_array(std::string_view key) const = 0;
};

/// 纯函数：键值视图 -> Profile。未知 architecture 抛 Error{Unsupported}，
/// message 带上收到的 architecture 字符串。kind 判定规则见 docs/ARCHITECTURE.md：
/// architecture == "qwen4exp" 且 expert_count > 0 => Qwen4ExpMoE；
/// architecture == "qwen4exp" 且无专家 => Qwen4Dense；其余 => 抛 Unsupported。
Profile build_profile_from(const MetadataSource& src);

}  // namespace pt10::arch