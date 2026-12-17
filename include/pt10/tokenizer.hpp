// SPDX-License-Identifier: Apache-2.0
// 分词器：GGUF vocab + BPE + chat template。模板从 GGUF metadata 取 Jinja 原文，
// v0 只要求实现目标模型模板实际用到的构造子集，不支持项必须能在 status 里查出来。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/gguf.hpp"
#include "pt10/types.hpp"

namespace pt10 {

struct Message {
  std::string role;     ///< "system" | "user" | "assistant" | "tool"
  std::string content;  ///< 纯文本；多模态 v1 再说
  std::string name;     ///< 可空
};

class Tokenizer {
 public:
  Tokenizer();
  virtual ~Tokenizer();

  static std::unique_ptr<Tokenizer> from_gguf(const GgufFile& file);

  virtual std::vector<int> encode(std::string_view text, bool add_bos, bool parse_special) const = 0;
  virtual std::string decode(const std::vector<int>& tokens, bool keep_special) const = 0;

  /// 流式解码：new_tokens 是新增 token，carry 保存跨 token 的不完整 UTF-8 字节。
  /// 返回可安全外发的文本（可能为空，直到多字节序列凑齐）。
  virtual std::string decode_incremental(const std::vector<int>& new_tokens,
                                         std::vector<int>* carry) const = 0;

  virtual std::string apply_chat_template(const std::vector<Message>& messages,
                                         bool add_generation_prompt) const = 0;

  virtual std::int32_t bos_token() const noexcept = 0;
  virtual std::int32_t eos_token() const noexcept = 0;
  virtual std::vector<std::int32_t> eos_tokens() const = 0;   ///< 可能多个（如 MiniMax 的两个 eot）
  virtual std::size_t vocab_size() const = 0;
  virtual bool supports(std::string_view feature) const = 0;  ///< "chat_template"、"byte_fallback"、"byte_level"

  struct Status {
    std::string tokenizer_type;
    std::size_t vocab_size = 0;
    bool byte_fallback = false;
    bool chat_template_present = false;
    std::vector<std::string> unsupported_template_constructs;  ///< 明确列出降级项
  };
  virtual Status status() const = 0;
};

}  // namespace pt10
