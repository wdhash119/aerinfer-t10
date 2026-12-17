// SPDX-License-Identifier: Apache-2.0
// 测试用合成分词器：token id 0..39 映射到单字符，用于 decode 循环的 stop / cancel / eos 断言。
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/tokenizer.hpp"

namespace pt10::test {

class SyntheticTokenizer final : public Tokenizer {
 public:
  explicit SyntheticTokenizer(std::int32_t eos = -1, std::size_t vocab = 64)
      : eos_(eos), vocab_(vocab) {}

  std::vector<int> encode(std::string_view text, bool, bool) const override {
    std::vector<int> out;
    out.reserve(text.size());
    for (unsigned char c : text) out.push_back(static_cast<int>(c));
    return out;
  }

  std::string decode(const std::vector<int>& tokens, bool keep_special) const override {
    std::string out;
    for (int t : tokens) {
      if (!keep_special && t == eos_) continue;
      out += piece(t);
    }
    return out;
  }

  std::string decode_incremental(const std::vector<int>& new_tokens,
                                 std::vector<int>* carry) const override {
    (void)carry;
    std::string out;
    for (int t : new_tokens) out += piece(t);
    return out;
  }

  std::string apply_chat_template(const std::vector<Message>&, bool) const override { return {}; }
  std::int32_t bos_token() const noexcept override { return -1; }
  std::int32_t eos_token() const noexcept override { return eos_; }
  std::vector<std::int32_t> eos_tokens() const override {
    if (eos_ >= 0) return {eos_};
    return {};
  }
  std::size_t vocab_size() const override { return vocab_; }
  bool supports(std::string_view) const override { return false; }
  Status status() const override {
    Status s;
    s.tokenizer_type = "synthetic";
    s.vocab_size = vocab_;
    return s;
  }

  std::string piece(std::int32_t token) const {
    if (token >= 0 && token < 26) return std::string(1, static_cast<char>('a' + token));
    if (token >= 26 && token < 36) return std::string(1, static_cast<char>('0' + (token - 26)));
    if (token == 36) return " ";
    if (token == 37) return ".";
    if (token == 38) return ",";
    if (token == 39) return "!";
    if (token >= 40 && token < 66) return std::string(1, static_cast<char>('A' + (token - 40)));
    return "<" + std::to_string(token) + ">";
  }

 private:
  std::int32_t eos_ = -1;
  std::size_t vocab_ = 64;
};

}  // namespace pt10::test
