// SPDX-License-Identifier: Apache-2.0
// GGUF vocab → BPE 分词器（GPT-2/llama.cpp 语义）：
//   - 预分词用 GPT-2 encoder.py 的正则子集（'s/'t/… 缩写、?字母数字串、?标点串、空白串）；
//   - 词内 BPE 按 merges rank 合并，整词不在词表时退化为「最长词表前缀 + 递归」；
//   - 字节兜底：256 个 GPT-2 byte-to-unicode 单字符 token（Qwen4 vocab 全为 NORMAL 型，已实测）；
//   - 特殊 token（token_type=CONTROL）在 parse_special 时按最长匹配切出。
// 语义参考 ninfer-t10 src/models/qwen3_5/frontend/tokenizer.cpp（Apache-2.0）与
// llama.cpp 的 BPE 约定，本实现为独立自写，无逐行复制。
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pt10/tokenizer.hpp"
#include "pt10/types.hpp"

namespace pt10::jinja_mini {
class Template;
}

namespace pt10 {

/// C++17 没有 std::hash<pair>；merge rank 表的键哈希（w-api）。
struct PairHash {
  std::size_t operator()(const std::pair<int, int>& p) const noexcept {
    const std::uint64_t h = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.first)) << 32) |
                            static_cast<std::uint32_t>(p.second);
    // splitmix64 finalizer
    std::uint64_t z = h + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::size_t>(z ^ (z >> 31));
  }
};

/// GPT-2 byte-to-unicode 表与正/反向映射是实现细节：定义在 bpe_tokenizer.cpp 的
/// 匿名命名空间里，不在本头导出（测试与调用方都只经由 BpeTokenizer）。

/// 从 VocabMeta 构造的 BPE 分词器。构造即建好 merge rank 表与特殊 token 表。
class BpeTokenizer final : public Tokenizer {
 public:
  BpeTokenizer() = default;
  explicit BpeTokenizer(VocabMeta meta);

  static std::unique_ptr<Tokenizer> from_gguf(const GgufFile& file);

  std::vector<int> encode(std::string_view text, bool add_bos, bool parse_special) const override;
  std::string decode(const std::vector<int>& tokens, bool keep_special) const override;
  std::string decode_incremental(const std::vector<int>& new_tokens,
                                 std::vector<int>* carry) const override;
  std::string apply_chat_template(const std::vector<Message>& messages,
                                 bool add_generation_prompt) const override;

  std::int32_t bos_token() const noexcept override { return meta_.bos_token_id; }
  std::int32_t eos_token() const noexcept override { return meta_.eos_token_id; }
  std::vector<std::int32_t> eos_tokens() const override;
  std::size_t vocab_size() const override { return meta_.tokens.size(); }
  bool supports(std::string_view feature) const override;
  Status status() const override;

  /// meta.add_bos_token 的直读（默认生成钩子决定 encode 的 add_bos 用）。
  bool add_bos_default() const noexcept { return meta_.add_bos_token; }
  const VocabMeta& vocab_meta() const noexcept { return meta_; }

 private:
  /// 特殊 token 最长匹配切分。返回 [(text段, token_id 或 -1)]。
  struct Segment {
    std::string text;
    int token_id = -1;  // >=0 表示特殊 token 本身
  };
  std::vector<Segment> split_specials(std::string_view text) const;
  /// GPT-2 正则子集预分词。
  std::vector<std::string> pretokenize(std::string_view text) const;
  /// 单段 BPE：返回 token id 序列（含字节兜底）。
  std::vector<int> bpe_segment(std::string_view text) const;
  std::string decode_token_bytes(std::int32_t id, std::string& scratch) const;

  VocabMeta meta_;
  std::unordered_map<std::string, int> token_to_id_;
  /// pair(token id a, token id b) → merge rank（下标即 rank）。
  std::unordered_map<std::pair<int, int>, int, PairHash> merge_rank_;
  /// 特殊 token 字符串 → id（CONTROL/USER_DEFINED 型）。
  std::unordered_map<std::string, int> special_to_id_;
  std::vector<std::int32_t> eos_tokens_;
  /// status().unsupported_template_constructs 的缓存（jinja 解析时填）。
  mutable std::vector<std::string> unsupported_;
  /// chat template 的惰性编译缓存（BpeTokenizer 构造后不可变）。
  mutable std::shared_ptr<jinja_mini::Template> template_cache_;
  void ensure_template() const;
};

}  // namespace pt10