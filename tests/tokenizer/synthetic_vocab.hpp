// SPDX-License-Identifier: Apache-2.0
// 合成小词表：给 tests/server 与 tests/tokenizer 共用，不依赖 GGUF/pt10_gguf。
//
// 词表布局（id: 字符串）：
//   0 "a"   1 "b"   2 "c"   3 "the"   4 "Ġ"(U+0120=byte 0x20)
//   5 "Ġthe" 6 "Ġa" 7 "ab"  8 "Ã"(U+00C3=byte 0xC3) 9 "©"(U+00A9=byte 0xA9)
//   10 "<"  11 "|"  12 ">"  13 "<|special|>"(CONTROL)
//   14 "s"  15 "p"  16 "e"  17 "i"  18 "l"
//   19 "æ"(U+00E6=byte 0xE6) 20 "¨"(U+00A8=byte 0xA8) 21 "¡"(U+00A1=byte 0xA1)
// merges（VocabMeta 语义：pair(token id a, token id b)，vector 下标 = rank）：
//   rank0: ("a","b") -> "ab"；rank1: ("Ġ","the") -> "Ġthe"。
// 注意：真实 GGUF 的 merges 是字符串对（"Ġ the"），由 w-loader 转成 id 对；
// 这里直接给 id 对以锁定消费语义。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <algorithm>
#include <vector>

#include "pt10/gguf.hpp"  // VocabMeta

namespace pt10::test {

inline VocabMeta make_synthetic_meta() {
  VocabMeta m;
  m.tokens = {
      "a",     "b",      "c",     "the",  "\u0120", "\u0120the", "\u0120a", "ab",
      "\u00c3", "\u00a9", "<",    "|",    ">",      "<|special|>",
      "s",     "p",      "e",     "i",    "l",
      "\u00e6", "\u00a8", "\u00a1",
  };
  // 补齐 256 个 GPT-2 byte-to-unicode 单字节 token（已存在的字符不重复追加），
  // 使合成词表也能编码任意文本（模板渲染结果、HTTP JSON 等）。
  {
    auto b2u = [](int b) -> std::string {
      int cp = b;
      if (!((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF))) {
        const int n0 = (b < 0x21) ? b : (b < 0x7F ? 0 : (b < 0xA1 ? 0 : (b == 0xAD ? 0 : 0)));
        (void)n0;
        int n = 0;
        for (int x = 0; x < b; ++x) {
          if (!((x >= '!' && x <= '~') || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE && x <= 0xFF))) ++n;
        }
        cp = 256 + n;
      }
      std::string s;
      if (cp < 0x80) s += char(cp);
      else if (cp < 0x800) { s += char(0xC0 | (cp >> 6)); s += char(0x80 | (cp & 0x3F)); }
      else { s += char(0xE0 | (cp >> 12)); s += char(0x80 | ((cp >> 6) & 0x3F)); s += char(0x80 | (cp & 0x3F)); }
      return s;
    };
    for (int b = 0; b < 256; ++b) {
      const std::string sym = b2u(b);
      if (std::find(m.tokens.begin(), m.tokens.end(), sym) == m.tokens.end())
        m.tokens.push_back(sym);
    }
  }
  m.scores.assign(m.tokens.size(), 0.0f);
  m.token_type.assign(m.tokens.size(), 1);
  m.token_type[13] = 3;  // CONTROL
  m.merges = {{0, 1}, {4, 3}};
  m.bos_token_id = -1;
  m.eos_token_id = 13;
  m.eos_token_ids = {13};
  m.padding_token_ids = {};
  m.add_bos_token = false;
  m.byte_fallback = true;
  m.is_reversible = true;
  m.tokenizer_type = "synthetic-bpe";
  m.chat_template =
      "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n"
      "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
  m.specials = {"<|special|>"};
  for (std::size_t k = 0; k < m.merges.size(); ++k) {
    m.token_merges[m.merges[k].first] = static_cast<std::int32_t>(k);
  }
  return m;
}

// 合成词表下的确定性期望（测试断言用）。
inline const std::vector<int>& kSyntheticEncodeThe() {
  static const std::vector<int> v = {3};
  return v;
}
inline const std::vector<int>& kSyntheticEncodeSpaceThe() {
  static const std::vector<int> v = {5};  // "Ġthe" 整词命中
  return v;
}
inline const std::vector<int>& kSyntheticEncodeAb() {
  static const std::vector<int> v = {7};  // merge (a,b)
  return v;
}
inline const std::vector<int>& kSyntheticEncodeAbc() {
  static const std::vector<int> v = {7, 2};  // "ab" + "c"（最长前缀）
  return v;
}
inline const std::vector<int>& kSyntheticEncodeEacute() {
  static const std::vector<int> v = {8, 9};  // 字节兜底 Ã ©
  return v;
}

}  // namespace pt10::test