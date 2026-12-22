// SPDX-License-Identifier: Apache-2.0
// BPE 分词器实现。语义要点：
//   - 预分词 = GPT-2 encoder.py 正则子集（缩写、可选前导空格 + 字母/数字/标点串、空白串）；
//     CJK 按 \p{L} 处理（整段一个 piece；词表无 Han 合并时走字节兜底，往返仍一致）；
//   - 词内 BPE：pair id → merge rank（VocabMeta.merges 下标即 rank；pair 为 token id 对，
//     语义假设已在看板向 w-loader 报备），全量合并后查词表，不在则「最长词表前缀 + 递归」；
//   - 兜底：256 个 GPT-2 byte-to-unicode 单字符 token（Qwen4 词表实测全为 NORMAL 型）；
//   - decode：token 字符串按 byte-to-unicode 反表还原字节再 UTF-8 解码；
//     CONTROL 型 token 默认跳过（keep_special 保留）；
//   - decode_incremental：carry 保存跨 token 的不完整 UTF-8 尾部字节。
#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <functional>

#include "tokenizer/jinja_mini.hpp"

namespace pt10 {
namespace {

// ---------------------------------------------------------------- UTF-8

std::uint32_t utf8_decode_at(const std::string& s, std::size_t i, std::size_t& len) {
  const unsigned char u = static_cast<unsigned char>(s[i]);
  if (u < 0x80) { len = 1; return u; }
  if ((u & 0xE0) == 0xC0 && i + 1 < s.size()) {
    len = 2;
    return ((u & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
  }
  if ((u & 0xF0) == 0xE0 && i + 2 < s.size()) {
    len = 3;
    return ((u & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3F);
  }
  if ((u & 0xF8) == 0xF0 && i + 3 < s.size()) {
    len = 4;
    return ((u & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3F);
  }
  len = 1;
  return u;  // 孤立续字节：按原值透出
}

void utf8_append(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) out += char(cp);
  else if (cp < 0x800) {
    out += char(0xC0 | (cp >> 6));
    out += char(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += char(0xE0 | (cp >> 12));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  } else {
    out += char(0xF0 | (cp >> 18));
    out += char(0x80 | ((cp >> 12) & 0x3F));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  }
}

// ---------------------------------------------------------------- 类别判定（GPT-2 子集）

bool is_letter_cp(std::uint32_t cp) {
  if (cp < 128) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  if (cp < 0x2E8) {
    // Latin-1 补充 / 扩展 / IPA / 希腊 / 西里尔 / 组合符等
    return (cp >= 0xAA && cp <= 0x24F && cp != 0xAD) ||  // 0xAD soft hyphen 除外
           (cp >= 0x250 && cp <= 0x2FF && cp != 0xAD) ||
           (cp >= 0x300 && cp <= 0x36F) ||  // 组合附加符
           (cp >= 0x370 && cp <= 0x3FF) ||  // 希腊
           (cp >= 0x400 && cp <= 0x4FF);    // 西里尔
  }
  if (cp >= 0x531 && cp <= 0x58F) return true;   // 亚美尼亚
  if (cp >= 0x5D0 && cp <= 0x5EA) return true;   // 希伯来
  if (cp >= 0x620 && cp <= 0x64A) return true;   // 阿拉伯
  if (cp >= 0x3041 && cp <= 0x30FA) return true; // 假名
  if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK 扩展 A
  if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK 基本
  if (cp >= 0xAC00 && cp <= 0xD7A3) return true; // 谚文
  if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK 兼容
  return false;
}

bool is_digit_cp(std::uint32_t cp) {
  return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) ||
         (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_space_cp(std::uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
         cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// ---------------------------------------------------------------- byte-to-unicode

const std::array<std::uint32_t, 256>& byte_to_unicode_table() {
  static const std::array<std::uint32_t, 256> table = [] {
    std::array<std::uint32_t, 256> t{};
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    int n = 0;
    std::vector<int> all = bs;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        all.push_back(256 + n);
        ++n;
      } else {
        // 找到 b 在 bs 里的位置，保持 all 与 bs 同构
      }
    }
    // 重建：bs 前段是原样，后段是补充；all 对应
    std::vector<int> bs2;
    std::vector<int> cs2;
    for (int b = '!'; b <= '~'; ++b) { bs2.push_back(b); cs2.push_back(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { bs2.push_back(b); cs2.push_back(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { bs2.push_back(b); cs2.push_back(b); }
    n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs2.begin(), bs2.end(), b) == bs2.end()) {
        bs2.push_back(b);
        cs2.push_back(256 + n);
        ++n;
      }
    }
    for (std::size_t k = 0; k < bs2.size(); ++k) t[static_cast<unsigned char>(bs2[k])] = cs2[k];
    return t;
  }();
  return table;
}

std::string byte_to_unicode_char(unsigned char b) {
  std::string out;
  utf8_append(out, byte_to_unicode_table()[b]);
  return out;
}

bool byte_from_unicode_codepoint(std::uint32_t cp, unsigned char& out) {
  static const auto rev = [] {
    std::unordered_map<std::uint32_t, unsigned char> m;
    const auto& t = byte_to_unicode_table();
    for (int b = 0; b < 256; ++b) m[t[b]] = static_cast<unsigned char>(b);
    return m;
  }();
  auto it = rev.find(cp);
  if (it == rev.end()) return false;
  out = it->second;
  return true;
}

}  // namespace

// ---------------------------------------------------------------- BpeTokenizer

BpeTokenizer::BpeTokenizer(VocabMeta meta) : meta_(std::move(meta)) {
  token_to_id_.reserve(meta_.tokens.size());
  for (std::size_t i = 0; i < meta_.tokens.size(); ++i) {
    token_to_id_.emplace(meta_.tokens[i], static_cast<int>(i));  // 首现优先
  }
  special_to_id_.clear();
  for (std::size_t i = 0; i < meta_.tokens.size(); ++i) {
    const std::int32_t ty = i < meta_.token_type.size() ? meta_.token_type[i] : 1;
    if (ty == 3 || ty == 4) special_to_id_.emplace(meta_.tokens[i], static_cast<int>(i));
  }
  for (const auto& s : meta_.specials) special_to_id_.emplace(s, token_to_id_.count(s) ? token_to_id_[s] : -1);
  // 删除无效项
  for (auto it = special_to_id_.begin(); it != special_to_id_.end();) {
    if (it->second < 0) it = special_to_id_.erase(it);
    else ++it;
  }
  merge_rank_.reserve(meta_.merges.size() * 2);
  for (std::size_t k = 0; k < meta_.merges.size(); ++k) {
    merge_rank_.emplace(meta_.merges[k], static_cast<int>(k));
  }
  eos_tokens_ = meta_.eos_token_ids;
  if (eos_tokens_.empty() && meta_.eos_token_id >= 0) eos_tokens_.push_back(meta_.eos_token_id);
}

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const GgufFile& file) {
#ifdef PT10_HAS_GGUF
  return std::unique_ptr<Tokenizer>(new BpeTokenizer(file.vocab()));
#else
  (void)file;
  throw Error(Error::Code::Contract,
              "Tokenizer::from_gguf requires pt10_gguf (GgufFile::vocab not linked)");
#endif
}

// ---------------------------------------------------------------- 特殊 token 切分

std::vector<BpeTokenizer::Segment> BpeTokenizer::split_specials(std::string_view text) const {
  std::vector<Segment> segs;
  Segment cur;
  const std::string s{text};
  std::size_t i = 0;
  // 特殊 token 按长度降序做最长匹配
  static std::vector<std::string> ordered;  // 每实例重建太贵？special 只有 ~33 个，直接建
  (void)ordered;
  std::vector<std::pair<std::string, int>> specials;
  specials.reserve(special_to_id_.size());
  for (const auto& kv : special_to_id_) specials.emplace_back(kv.first, kv.second);
  std::sort(specials.begin(), specials.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  auto flush = [&]() {
    if (!cur.text.empty()) {
      segs.push_back(cur);
      cur = Segment{};
    }
  };
  while (i < s.size()) {
    bool hit = false;
    for (const auto& sp : specials) {
      if (sp.first.size() <= s.size() - i && s.compare(i, sp.first.size(), sp.first) == 0) {
        flush();
        Segment seg;
        seg.text = sp.first;
        seg.token_id = sp.second;
        segs.push_back(seg);
        i += sp.first.size();
        hit = true;
        break;
      }
    }
    if (hit) continue;
    std::size_t len = 1;
    utf8_decode_at(s, i, len);
    cur.text += s.substr(i, len);
    i += len;
  }
  flush();
  return segs;
}

// ---------------------------------------------------------------- 预分词（GPT-2 子集）

std::vector<std::string> BpeTokenizer::pretokenize(std::string_view text) const {
  std::vector<std::string> pieces;
  const std::string s{text};
  const std::size_t n = s.size();
  std::size_t i = 0;

  while (i < n) {
    std::uint32_t cp = 0;
    std::size_t clen = 1;
    cp = utf8_decode_at(s, i, clen);

    // 1) 缩写：'s 't 're 've 'm 'll 'd
    if (cp == '\'' && i + 1 < n) {
      static const char* kCon[] = {"s", "t", "re", "ve", "m", "ll", "d"};
      bool hit = false;
      for (const char* c : kCon) {
        const std::size_t l = std::strlen(c);
        if (i + 1 + l <= n && s.compare(i + 1, l, c) == 0) {
          pieces.push_back(s.substr(i, 1 + l));
          i += 1 + l;
          hit = true;
          break;
        }
      }
      if (hit) continue;
    }

    // 2)/3)/4) 可选前导空格 + 字母/数字/标点串
    auto try_run = [&](bool (*cls)(std::uint32_t)) -> bool {
      std::size_t j = i;
      std::size_t spaces = 0;
      // 最多一个前导空格（GPT-2 的 ' ?'）
      std::uint32_t c0 = 0;
      std::size_t l0 = 1;
      c0 = utf8_decode_at(s, j, l0);
      if (is_space_cp(c0)) {
        spaces = 1;
        j += l0;
      }
      if (j >= n) return false;
      std::uint32_t cj = 0;
      std::size_t lj = 1;
      cj = utf8_decode_at(s, j, lj);
      if (!cls(cj) || is_space_cp(cj)) return false;
      std::size_t k = j;
      while (k < n) {
        std::uint32_t ck = 0;
        std::size_t lk = 1;
        ck = utf8_decode_at(s, k, lk);
        if (!cls(ck) || is_space_cp(ck)) break;
        k += lk;
      }
      pieces.push_back(s.substr(i, k - i));
      i = k;
      (void)spaces;
      return true;
    };
    if (try_run(is_letter_cp)) continue;
    if (try_run(is_digit_cp)) continue;
    // 标点/符号串：[^\s\p{L}\p{N}]+
    auto try_punct = [&]() -> bool {
      std::size_t j = i;
      std::uint32_t c0 = 0;
      std::size_t l0 = 1;
      c0 = utf8_decode_at(s, j, l0);
      if (is_space_cp(c0)) j += l0;
      if (j >= n) return false;
      std::uint32_t cj = 0;
      std::size_t lj = 1;
      cj = utf8_decode_at(s, j, lj);
      if (is_space_cp(cj) || is_letter_cp(cj) || is_digit_cp(cj)) return false;
      std::size_t k = j;
      while (k < n) {
        std::uint32_t ck = 0;
        std::size_t lk = 1;
        ck = utf8_decode_at(s, k, lk);
        if (is_space_cp(ck) || is_letter_cp(ck) || is_digit_cp(ck)) break;
        k += lk;
      }
      pieces.push_back(s.substr(i, k - i));
      i = k;
      return true;
    };
    if (try_punct()) continue;

    // 5)/6) 空白串
    {
      std::size_t k = i;
      while (k < n) {
        std::uint32_t ck = 0;
        std::size_t lk = 1;
        ck = utf8_decode_at(s, k, lk);
        if (!is_space_cp(ck)) break;
        k += lk;
      }
      pieces.push_back(s.substr(i, k - i));
      i = k;
    }
  }
  return pieces;
}

// ---------------------------------------------------------------- BPE 单段

std::vector<int> BpeTokenizer::bpe_segment(std::string_view text) const {
  if (text.empty()) return {};
  // UTF-8 → byte-to-unicode 符号串（每个符号是一个字节的 GPT-2 表示）。
  std::string su;
  su.reserve(text.size());
  for (const char c : text) su += byte_to_unicode_char(static_cast<unsigned char>(c));

  std::vector<std::string> initial;
  for (std::size_t k = 0; k < su.size();) {
    std::size_t l = 1;
    utf8_decode_at(su, k, l);
    initial.push_back(su.substr(k, l));
    k += l;
  }

  auto id_of = [&](const std::string& sym) -> int {
    auto it = token_to_id_.find(sym);
    return it == token_to_id_.end() ? -1 : it->second;
  };

  // 以「符号串」为单位递归（不再把符号串当原始字节二次编码），避免多字节符号膨胀。
  std::function<std::vector<int>(const std::vector<std::string>&, bool)> solve;
  solve = [&](const std::vector<std::string>& input, bool do_merge) -> std::vector<int> {
    std::vector<std::string> syms = input;
    if (syms.empty()) return {};
    if (do_merge) {
      while (syms.size() > 1) {
        int best_rank = INT32_MAX;
        std::size_t best_i = 0;
        bool found = false;
        for (std::size_t k = 0; k + 1 < syms.size(); ++k) {
          const int ia = id_of(syms[k]);
          const int ib = id_of(syms[k + 1]);
          if (ia < 0 || ib < 0) continue;
          auto it = merge_rank_.find({ia, ib});
          if (it == merge_rank_.end()) continue;
          if (it->second < best_rank) { best_rank = it->second; best_i = k; found = true; }
        }
        if (!found) break;
        const std::string a = syms[best_i];
        const std::string b = syms[best_i + 1];
        const std::string merged = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (std::size_t k = 0; k < syms.size();) {
          if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
            next.push_back(merged);
            k += 2;
          } else {
            next.push_back(syms[k]);
            ++k;
          }
        }
        syms.swap(next);
      }
    }
    std::vector<int> ids;
    std::string word;
    for (const auto& sym : syms) word += sym;
    auto it = token_to_id_.find(word);
    if (it != token_to_id_.end()) {
      ids.push_back(it->second);
      return ids;
    }
    // 最长词表前缀（按符号数）。
    for (std::size_t len = syms.size() - 1; len >= 1; --len) {
      std::string prefix;
      for (std::size_t k = 0; k < len; ++k) prefix += syms[k];
      auto pit = token_to_id_.find(prefix);
      if (pit != token_to_id_.end()) {
        ids.push_back(pit->second);
        std::vector<std::string> rest(syms.begin() + static_cast<std::ptrdiff_t>(len), syms.end());
        // 剩余部分先尝试 BPE 合并（若剩余符号可再合并），再递归。
        auto tail = solve(rest, true);
        ids.insert(ids.end(), tail.begin(), tail.end());
        return ids;
      }
    }
    // 字节兜底：syms 已经是 byte-to-unicode 单字符符号，直接逐个查表。
    for (const auto& sym : syms) {
      auto bit = token_to_id_.find(sym);
      if (bit == token_to_id_.end())
        throw Error(Error::Code::Unsupported, "byte fallback token missing", sym);
      ids.push_back(bit->second);
    }
    return ids;
  };
  return solve(initial, true);
}

// ---------------------------------------------------------------- encode / decode

std::vector<int> BpeTokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
  std::vector<int> ids;
  if (add_bos && meta_.bos_token_id >= 0) ids.push_back(meta_.bos_token_id);
  const auto segments = parse_special ? split_specials(text)
                                      : std::vector<Segment>{Segment{std::string{text}, -1}};
  for (const auto& seg : segments) {
    if (seg.token_id >= 0) {
      ids.push_back(seg.token_id);
      continue;
    }
    for (const auto& piece : pretokenize(seg.text)) {
      auto part = bpe_segment(piece);
      ids.insert(ids.end(), part.begin(), part.end());
    }
  }
  return ids;
}

std::string BpeTokenizer::decode_token_bytes(std::int32_t id, std::string& scratch) const {
  scratch.clear();
  if (id < 0 || static_cast<std::size_t>(id) >= meta_.tokens.size()) return scratch;
  const std::string& tok = meta_.tokens[id];
  for (std::size_t k = 0; k < tok.size();) {
    std::size_t l = 1;
    const std::uint32_t cp = utf8_decode_at(tok, k, l);
    unsigned char b = 0;
    if (byte_from_unicode_codepoint(cp, b)) {
      scratch += char(b);
    } else {
      // 非 byte-to-unicode 像的码点（如 [PADn] 里的 ASCII 实际也在表内；兜底直存）
      scratch += tok.substr(k, l);
    }
    k += l;
  }
  return scratch;
}

std::string BpeTokenizer::decode(const std::vector<int>& tokens, bool keep_special) const {
  std::string bytes;
  std::string scratch;
  for (const int id : tokens) {
    if (!keep_special && id >= 0 && static_cast<std::size_t>(id) < meta_.token_type.size() &&
        (meta_.token_type[id] == 3 || meta_.token_type[id] == 4)) {
      continue;  // CONTROL / USER_DEFINED
    }
    bytes += decode_token_bytes(id, scratch);
  }
  return bytes;  // 调用方按 UTF-8 解释；非法序列原样保留（round-trip 用）
}

std::string BpeTokenizer::decode_incremental(const std::vector<int>& new_tokens,
                                             std::vector<int>* carry) const {
  std::string buf;
  if (carry) {
    for (const int b : *carry) buf += char(static_cast<unsigned char>(b));
    carry->clear();
  }
  std::string scratch;
  for (const int id : new_tokens) {
    if (id >= 0 && static_cast<std::size_t>(id) < meta_.token_type.size() &&
        (meta_.token_type[id] == 3 || meta_.token_type[id] == 4)) {
      const std::string& tok_s = meta_.tokens[id];
      if (tok_s == "<think>" || tok_s == "</think>" ||
          tok_s == "<tool_call>" || tok_s == "</tool_call>") {
        buf += tok_s;
      }
      continue;
    }
    buf += decode_token_bytes(id, scratch);
  }
  // 找完整 UTF-8 前缀边界：从尾部回看最多 3 个续字节 + 1 个首字节
  std::size_t cut = buf.size();
  if (cut > 0) {
    std::size_t k = cut;
    std::size_t cont = 0;
    while (k > 0 && cont < 3 &&
           (static_cast<unsigned char>(buf[k - 1]) & 0xC0) == 0x80) {
      --k;
      ++cont;
    }
    if (k > 0) {
      const unsigned char lead = static_cast<unsigned char>(buf[k - 1]);
      std::size_t need = 1;
      if ((lead & 0xE0) == 0xC0) need = 2;
      else if ((lead & 0xF0) == 0xE0) need = 3;
      else if ((lead & 0xF8) == 0xF0) need = 4;
      else if ((lead & 0x80) == 0) need = 1;
      if (cut - (k - 1) < need) {
        cut = k - 1;  // 首字节也不完整：从它之前切
      }
    }
  }
  std::string out = buf.substr(0, cut);
  if (carry) {
    for (std::size_t k = cut; k < buf.size(); ++k)
      carry->push_back(static_cast<unsigned char>(buf[k]));
  }
  return out;
}

// ---------------------------------------------------------------- chat template

std::string BpeTokenizer::apply_chat_template(const std::vector<Message>& messages,
                                              bool add_generation_prompt) const {
  if (meta_.chat_template.empty()) {
    // 无模板：退化为拼接（降级行为，API.md 记录）
    std::string out;
    for (const auto& m : messages) {
      out += m.role;
      out += ": ";
      out += m.content;
      out += '\n';
    }
    if (add_generation_prompt) out += "assistant: ";
    return out;
  }
  json_mini::Array arr;
  for (const auto& m : messages) {
    json_mini::Object mo;
    mo.emplace_back("role", json_mini::Value::string(m.role));
    mo.emplace_back("content", json_mini::Value::string(m.content));
    if (!m.name.empty()) mo.emplace_back("name", json_mini::Value::string(m.name));
    arr.push_back(json_mini::Value::object(std::move(mo)));
  }
  json_mini::Value ctx = json_mini::Value::object({
      {"messages", json_mini::Value::array(std::move(arr))},
      {"add_generation_prompt", json_mini::Value::boolean(add_generation_prompt)},
  });
  // 模板编译缓存（惰性；BpeTokenizer 构造后不可变，无并发写）
  ensure_template();
  if (!template_cache_) return {};
  return template_cache_->render(ctx);
}

void BpeTokenizer::ensure_template() const {
  if (template_cache_ || meta_.chat_template.empty()) return;
  try {
    std::vector<std::string> unsup;
    auto t = jinja_mini::Template::parse(meta_.chat_template, &unsup);
    template_cache_ = std::move(t);
    for (const auto& u : unsup) {
      if (std::find(unsupported_.begin(), unsupported_.end(), u) == unsupported_.end())
        unsupported_.push_back(u);
    }
  } catch (const Error& e) {
    unsupported_.push_back("template-parse-error: " + std::string(e.what()));
    template_cache_.reset();
  }
}

bool BpeTokenizer::supports(std::string_view feature) const {
  if (feature == "chat_template") return !meta_.chat_template.empty();
  if (feature == "byte_fallback" || feature == "byte_level") {
    for (int b = 0; b < 256; ++b) {
      const std::string bc = byte_to_unicode_char(static_cast<unsigned char>(b));
      if (!token_to_id_.count(bc)) return false;
    }
    return true;
  }
  return false;
}

std::vector<std::int32_t> BpeTokenizer::eos_tokens() const { return eos_tokens_; }

Tokenizer::Status BpeTokenizer::status() const {
  ensure_template();  // 解析期收集不支持的构造（status 需反映模板编译结果）
  if (template_cache_) {
    for (const auto& u : template_cache_->unsupported_constructs()) {
      if (std::find(unsupported_.begin(), unsupported_.end(), u) == unsupported_.end())
        unsupported_.push_back(u);
    }
  }
  Status st;
  st.tokenizer_type = meta_.tokenizer_type.empty() ? std::string("bpe") : meta_.tokenizer_type;
  st.vocab_size = meta_.tokens.size();
  st.byte_fallback = meta_.byte_fallback || supports("byte_fallback");
  st.chat_template_present = !meta_.chat_template.empty();
  st.unsupported_template_constructs = unsupported_;
  return st;
}

// add_bos_default 在头文件内 inline 定义。

}  // namespace pt10