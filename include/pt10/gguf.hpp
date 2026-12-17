// SPDX-License-Identifier: Apache-2.0
// GGUF 直读：mmap + metadata + 张量目录 + 按层惰性加载 + 块量化 CPU 解码。
// 不依赖 ggml：类型系统来自 pt10::DType，映射表在 src/gguf 内部。
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/device.hpp"
#include "pt10/tensor.hpp"
#include "pt10/types.hpp"

namespace pt10 {

/// 分词器所需的 GGUF 元数据（一次读出，Tokenizer 不再回读文件）。
struct VocabMeta {
  std::vector<std::string> tokens;
  std::vector<float> scores;
  std::vector<std::int32_t> token_type;       ///< GGUF TOKEN_TYPE
  std::vector<std::pair<std::int32_t, std::int32_t>> merges;
  std::vector<std::int32_t> bos_token_ids, eos_token_ids, padding_token_ids, eot_token_ids;
  std::vector<std::int32_t> add_bos_token_ids, nl_tokens_ids;
  std::int32_t bos_token_id = -1, eos_token_id = -1;
  bool add_bos_token = false;
  bool byte_fallback = false;
  bool is_reversible = false;
  std::string tokenizer_type;                 ///< "llama-bpe" / "llama-cpp" / ...
  std::string chat_template;                  ///< Jinja 原文
  std::vector<std::string> pre, suff, line_sep;
  std::map<std::int32_t, std::int32_t> token_merges;  ///< BPE rank 加速表（由 merges 构造）
  std::vector<std::string> specials;          ///< 需按 special 解析的标记
};

struct TensorInfo {
  std::string name;
  DType dtype = DType::Unknown;
  Shape shape;
  std::uint64_t file_offset = 0;   ///< 在该分片文件内的偏移
  std::uint64_t n_bytes = 0;
  int part_index = 0;              ///< 属于 GgufBundle 的第几个分片
};

/// 单个 GGUF 文件。open 只 mmap + 读 header/目录，不搬数据。
class GgufFile {
 public:
  GgufFile();
  ~GgufFile();
  GgufFile(GgufFile&&) noexcept;
  GgufFile& operator=(GgufFile&&) noexcept;

  static GgufFile open(const std::string& path);

  const std::string& path() const;
  std::uint32_t version() const noexcept;
  std::uint64_t data_offset() const noexcept;
  std::size_t n_tensors() const noexcept;
  std::size_t n_kv() const noexcept;
  std::uint64_t file_size() const noexcept;

  /// architecture == general.architecture；Qwen4 的目标值是小写 "qwen4exp"。
  std::string architecture() const;
  std::string model_name() const;  ///< general.name，缺省时回落文件名

  bool has(std::string_view key) const noexcept;
  std::string get_string(std::string_view key, const std::string& fallback = {}) const;
  std::int32_t get_i32(std::string_view key, std::int32_t fallback = 0) const;
  std::int64_t get_i64(std::string_view key, std::int64_t fallback = 0) const;
  float get_f32(std::string_view key, float fallback = 0.0f) const;
  bool get_bool(std::string_view key, bool fallback = false) const;
  std::vector<std::string> get_string_array(std::string_view key) const;
  std::vector<std::int32_t> get_i32_array(std::string_view key) const;
  std::vector<float> get_f32_array(std::string_view key) const;
  std::vector<std::pair<std::string, std::string>> kv_pairs() const;  ///< dump 工具用

  /// 张量目录（按名字典序稳定）。缺失抛 Error{Io}。
  std::vector<TensorInfo> tensors() const;
  const TensorInfo* find(std::string_view name) const;
  std::vector<TensorInfo> with_prefix(std::string_view prefix) const;
  std::vector<std::string> tensor_names() const;

  /// 解码到主机。块量化走 CPU 解码器（逐位门由 tests 把关）。
  CpuTensor decode_to_cpu(std::string_view name) const;
  /// 解码/直传后上传到 arena，返回可直接喂内核的 TensorRef。
  TensorRef upload(std::string_view name, DeviceArena& arena) const;
  /// 按层惰性加载：只取该层（可选 role 前缀过滤）的张量。
  std::vector<TensorRef> load_layer(std::uint32_t layer, DeviceArena& arena,
                                     std::string_view role_prefix = {}) const;

  VocabMeta vocab() const;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

/// bundle：目标模型可能以「单文件 / 多分片（-00001-of-0000N）/ 目录式 bundle」
/// 三种形态出现；GgufBundle 统一成一个视图，张量定位到具体分片。
class GgufBundle {
 public:
  GgufBundle();
  ~GgufBundle();

  /// 接受 .gguf 文件路径或含 GGUF 分片的目录。
  static GgufBundle open(const std::string& path_or_dir);

  const std::vector<GgufFile>& parts() const;
  const GgufFile& primary() const;  ///< metadata 来源分片
  std::size_t n_parts() const noexcept;

  std::vector<TensorInfo> tensors() const;
  const TensorInfo* find(std::string_view name) const;
  CpuTensor decode_to_cpu(std::string_view name) const;
  TensorRef upload(std::string_view name, DeviceArena& arena) const;
  std::vector<TensorRef> load_layer(std::uint32_t layer, DeviceArena& arena,
                                     std::string_view role_prefix = {}) const;
  VocabMeta vocab() const;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

/// 给 pt10-info：把 metadata、张量目录、按 dtype 的字节分布、缺失的预期张量
/// 打成一份可核对的报告文本（w-loader 用它产出 docs/BUNDLE-QWEN4.md）。
std::string describe_bundle(const GgufBundle& bundle);

}  // namespace pt10
