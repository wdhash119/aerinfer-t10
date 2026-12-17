// SPDX-License-Identifier: Apache-2.0
// pt10_test_tokenizer：BPE 编解码、特殊 token、decode_incremental UTF-8 续接、
// Jinja 子集 chat template、status；以及真实 Qwen4 词表（PT10_QWEN4_GGUF 环境变量，
// 缺文件自动跳过）的 20 条中英样本往返 + 模板渲染结构断言。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>

#include "pt10/tokenizer.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/synthetic_vocab.hpp"

#ifdef PT10_HAS_GGUF
#include "pt10/gguf.hpp"
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (cond) {                                                                \
      ++g_pass;                                                                \
    } else {                                                                   \
      ++g_fail;                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
    }                                                                          \
  } while (0)

#define CHECK_EQ(a, b)                                                                     \
  do {                                                                                     \
    const auto& va_ = (a);                                                                 \
    const auto& vb_ = (b);                                                                 \
    if (va_ == vb_) {                                                                      \
      ++g_pass;                                                                            \
    } else {                                                                               \
      ++g_fail;                                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);          \
      std::fprintf(stderr, "  lhs.size=%zu rhs.size=%zu\n",                              \
                   static_cast<std::size_t>(std::distance(std::begin(va_), std::end(va_))),\
                   static_cast<std::size_t>(std::distance(std::begin(vb_), std::end(vb_))));\
    }                                                                                      \
  } while (0)

std::string join_ids(const std::vector<int>& ids) {
  std::string out;
  for (const int i : ids) {
    out += std::to_string(i);
    out += ',';
  }
  return out;
}
[[maybe_unused]] void keep_join_ids() { (void)join_ids({1, 2}); }

// ---------------------------------------------------------------- 迷你 GGUF 读取器
// 只取 tokenizer.* 键。注意：value type 字段是 u32（远程实测 73 个 KV 全部解析通过）。

struct JVal {
  int type = 0;
  uint64_t u = 0;
  int32_t i = 0;
  double d = 0.0;
  bool b = false;
  std::string s;
  std::vector<JVal> arr;
};

struct MiniGguf {
  std::ifstream f;
  bool bad = false;

  uint64_t rd(int n) {
    unsigned char buf[8];
    if (!f.read(reinterpret_cast<char*>(buf), n)) { bad = true; return 0; }
    uint64_t v = 0;
    for (int k = n - 1; k >= 0; --k) v = (v << 8) | buf[k];
    return v;
  }
  uint64_t u64() { return rd(8); }
  uint32_t u32() { return static_cast<uint32_t>(rd(4)); }
  int32_t i32() { return static_cast<int32_t>(rd(4)); }
  bool boolean() { return rd(1) != 0; }
  std::string str() {
    const uint64_t n = u64();
    std::string s(static_cast<std::size_t>(n), '\0');
    if (n && !f.read(s.data(), static_cast<std::streamsize>(n))) bad = true;
    return s;
  }
  JVal val(int t) {
    JVal v;
    v.type = t;
    switch (t) {
      case 0: v.u = rd(1); break;                                   // UINT8
      case 1: v.i = static_cast<int8_t>(rd(1)); break;              // INT8
      case 2: v.u = rd(2); break;                                   // UINT16
      case 3: v.i = static_cast<int16_t>(rd(2)); break;             // INT16
      case 4: v.u = rd(4); break;                                   // UINT32
      case 5: v.i = i32(); break;                                   // INT32
      case 6: { const uint32_t bits = u32(); float fv; std::memcpy(&fv, &bits, 4); v.d = fv; break; }
      case 7: v.b = boolean(); break;                               // BOOL
      case 8: v.s = str(); break;                                   // STRING
      case 9: {                                                     // ARRAY
        const int at = static_cast<int>(u32());
        const uint64_t n = u64();
        v.arr.reserve(static_cast<std::size_t>(n));
        for (uint64_t k = 0; k < n; ++k) v.arr.push_back(val(at));
        break;
      }
      case 10: v.u = u64(); break;                                  // UINT64
      case 11: { const uint64_t x = u64(); v.i = static_cast<int32_t>(x); v.u = x; break; }  // INT64
      case 12: { const uint64_t bits = u64(); double dv; std::memcpy(&dv, &bits, 8); v.d = dv; break; }  // FLOAT64
      default: bad = true; break;
    }
    return v;
  }
};

bool read_tokenizer_meta(const std::string& path, pt10::VocabMeta& out) {
  MiniGguf g;
  g.f.open(path, std::ios::binary);
  if (!g.f) return false;
  char magic[4];
  if (!g.f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
  g.u32();  // version
  g.u64();  // n_tensors
  const uint64_t n_kv = g.u64();
  for (uint64_t k = 0; k < n_kv && !g.bad; ++k) {
    const std::string key = g.str();
    const int t = static_cast<int>(g.u32());  // value type 是 u32（远程实测）
    const JVal v = g.val(t);
    if (key == "tokenizer.ggml.tokens") {
      out.tokens.reserve(v.arr.size());
      for (const auto& x : v.arr) out.tokens.push_back(x.s);
    } else if (key == "tokenizer.ggml.token_type") {
      for (const auto& x : v.arr) out.token_type.push_back(x.i);
    } else if (key == "tokenizer.ggml.merges") {
      // 字符串对 "left right" → id 对；下标即 rank（与 BpeTokenizer 消费语义一致）。
      std::unordered_map<std::string, int> id_of;
      for (std::size_t i = 0; i < out.tokens.size(); ++i) id_of.emplace(out.tokens[i], static_cast<int>(i));
      for (const auto& x : v.arr) {
        const std::size_t sp = x.s.find(' ');
        if (sp == std::string::npos) continue;
        auto la = id_of.find(x.s.substr(0, sp));
        auto ra = id_of.find(x.s.substr(sp + 1));
        if (la == id_of.end() || ra == id_of.end()) continue;
        out.merges.emplace_back(la->second, ra->second);
      }
    } else if (key == "tokenizer.ggml.eos_token_id") {
      out.eos_token_id = v.i;
      out.eos_token_ids.push_back(v.i);
    } else if (key == "tokenizer.ggml.padding_token_id") {
      out.padding_token_ids.push_back(v.i);
    } else if (key == "tokenizer.ggml.add_bos_token") {
      out.add_bos_token = v.b;
    } else if (key == "tokenizer.ggml.byte_fallback") {
      out.byte_fallback = v.b;
    } else if (key == "tokenizer.chat_template") {
      out.chat_template = v.s;
    } else if (key == "tokenizer.ggml.model") {
      out.tokenizer_type = v.s;
    }
  }
  return !g.bad;
}

// ---------------------------------------------------------------- 合成词表测试

void test_synthetic() {
  pt10::BpeTokenizer tok(pt10::test::make_synthetic_meta());

  // encode：整词命中 / merge / 最长前缀 / 字节兜底
  CHECK_EQ(tok.encode("the", false, false), pt10::test::kSyntheticEncodeThe());
  CHECK_EQ(tok.encode(" the", false, false), pt10::test::kSyntheticEncodeSpaceThe());
  CHECK_EQ(tok.encode("ab", false, false), pt10::test::kSyntheticEncodeAb());
  CHECK_EQ(tok.encode("abc", false, false), pt10::test::kSyntheticEncodeAbc());
  CHECK_EQ(tok.encode("\xc3\xa9", false, false), pt10::test::kSyntheticEncodeEacute());  // "é"

  // 特殊 token：parse_special 切出 CONTROL id；不解析时按普通文本
  const auto sp = tok.encode("<|special|>the", false, true);
  CHECK(sp.size() == 2 && sp[0] == 13 && sp[1] == 3);
  const auto sp2 = tok.encode("<|special|>the", false, false);
  CHECK(sp2.size() > 2 || (sp2.size() == 2 && sp2[0] != 13));

  // decode：CONTROL 默认跳过，keep_special 保留
  CHECK(tok.decode({13, 3}, false) == "the");
  CHECK(tok.decode({13, 3}, true) == "<|special|>the");

  // 往返
  for (const char* s : {"the", " the", "ab", "abc", "\xc3\xa9", "a", "c", "the the"}) {
    const auto ids = tok.encode(s, false, false);
    CHECK(tok.decode(ids, true) == s);
  }

  // decode_incremental：2 字节字符跨 token 续接
  {
    std::vector<int> carry;
    const auto ids = tok.encode("\xc3\xa9", false, false);  // {8, 9}
    CHECK(ids.size() == 2);
    CHECK(tok.decode_incremental({ids[0]}, &carry).empty());
    CHECK(carry.size() == 1 && carry[0] == 0xC3);
    CHECK(tok.decode_incremental({ids[1]}, &carry) == "\xc3\xa9");
    CHECK(carry.empty());
  }
  // 3 字节字符逐字节续接
  {
    std::vector<int> carry;
    CHECK(tok.decode_incremental({19}, &carry).empty());   // æ
    CHECK(tok.decode_incremental({20}, &carry).empty());   // ¨
    CHECK(tok.decode_incremental({21}, &carry) == "\xe6\xa8\xa1");  // 模
  }
  // 无 carry（逐 token 完整）
  {
    std::vector<int> carry;
    CHECK(tok.decode_incremental({3}, &carry) == "the");
    CHECK(carry.empty());
  }

  // chat template（合成模板）
  std::vector<pt10::Message> msgs = {
      {"user", "hello", ""},
      {"assistant", "hi", ""},
  };
  const std::string syn_gen = tok.apply_chat_template(msgs, true);
  const std::string syn_nogen = tok.apply_chat_template(msgs, false);
  if (syn_gen != "user: hello\nassistant: hi\nassistant: ")
    std::fprintf(stderr, "[syn] template gen got: [%s]\n", syn_gen.c_str());
  if (syn_nogen != "user: hello\nassistant: hi\n")
    std::fprintf(stderr, "[syn] template nogen got: [%s]\n", syn_nogen.c_str());
  CHECK(syn_gen == "user: hello\nassistant: hi\nassistant: ");
  CHECK(syn_nogen == "user: hello\nassistant: hi\n");

  // status / supports
  const auto st = tok.status();
  CHECK(st.tokenizer_type == "synthetic-bpe");
  CHECK(st.vocab_size == pt10::test::make_synthetic_meta().tokens.size());
  CHECK(st.vocab_size >= 256);
  CHECK(st.byte_fallback);
  CHECK(st.chat_template_present);
  CHECK(st.unsupported_template_constructs.empty());
  CHECK(tok.supports("chat_template"));
  CHECK(!tok.supports("nonsense"));
  CHECK(tok.bos_token() == -1);
  CHECK(tok.eos_token() == 13);
  CHECK(tok.eos_tokens().size() == 1 && tok.eos_tokens()[0] == 13);
  CHECK(tok.vocab_size() == st.vocab_size);
}

// ---------------------------------------------------------------- Qwen4 chat template fixture

void test_qwen4_template_fixture() {
  // tests/tokenizer/qwen4_chat_template.jinja 是上游 fixture（ninfer-t10/tests/fixtures/qwen4/）与
  // 真实 GGUF tokenizer.chat_template 键的逐字节副本（md5 658d7d9733f04b5e8fb1a75bf69bbeab），
  // 只多了文件首部的来源/许可注释块；那对注释带空白控制，不影响下面任何渲染断言。
  const std::string path = std::string(PT10_TEST_DIR) + "/qwen4_chat_template.jinja";
  std::ifstream f(path, std::ios::binary);
  CHECK(static_cast<bool>(f));
  const std::string tmpl((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  CHECK(tmpl.size() > 10000);
  CHECK(tmpl.find("<|im_start|>system") != std::string::npos);

  pt10::VocabMeta meta = pt10::test::make_synthetic_meta();
  meta.chat_template = tmpl;
  meta.tokenizer_type = "fixture-bpe";
  pt10::BpeTokenizer tok(meta);

  std::vector<pt10::Message> msgs = {
      {"system", "You are helpful.", ""},
      {"user", "\xe4\xbd\xa0\xe5\xa5\xbd", ""},  // 你好
      {"assistant", "hi", ""},
      {"user", "again", ""},
  };
  const std::string rendered = tok.apply_chat_template(msgs, true);
  CHECK(rendered.rfind("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", 0) == 0);
  CHECK(rendered.find("<|im_start|>system\nYou are helpful.<|im_end|>\n") != std::string::npos);
  CHECK(rendered.find("<|im_start|>user\n\xe4\xbd\xa0\xe5\xa5\xbd<|im_end|>\n") != std::string::npos);
  CHECK(rendered.find("<|im_start|>assistant\n<think>") != std::string::npos);
  if (rendered.find("</think>hi<|im_end|>") == std::string::npos)
    std::fprintf(stderr, "[fixture] rendered:\n%s\n", rendered.c_str());
  CHECK(rendered.find("</think>hi<|im_end|>") != std::string::npos);
  const std::string tail = "<|im_start|>assistant\n<think>";
  CHECK(rendered.size() >= tail.size() &&
        rendered.compare(rendered.size() - tail.size(), tail.size(), tail) == 0);
  auto st = tok.status();
  CHECK(st.chat_template_present);
  CHECK(st.unsupported_template_constructs.empty());

  // 不支持的构造必须能从 status() 列出来（解析期 stmt + 求值期 filter）。
  pt10::VocabMeta bad = meta;
  bad.chat_template = "{% include 'x' %}{{ x | batch(2) }}";
  pt10::BpeTokenizer bad_tok(bad);
  (void)bad_tok.apply_chat_template({{"user", "hi", ""}}, true);
  auto bst = bad_tok.status();
  bool saw_stmt = false, saw_filter = false;
  for (const auto& u : bst.unsupported_template_constructs) {
    if (u == "stmt:include") saw_stmt = true;
    if (u == "filter:batch") saw_filter = true;
  }
  CHECK(saw_stmt);
  CHECK(saw_filter);
}

// ---------------------------------------------------------------- 真实词表测试

void test_real_bundle(const std::string& path) {
  pt10::VocabMeta meta;
  if (!read_tokenizer_meta(path, meta)) {
    std::fprintf(stderr, "[skip] real bundle: cannot read %s\n", path.c_str());
    return;
  }
  if (meta.tokens.empty()) {
    std::fprintf(stderr, "[skip] real bundle: no vocab in %s\n", path.c_str());
    return;
  }
  std::fprintf(stderr, "[real] vocab=%zu merges=%zu template=%zu bytes\n",
               meta.tokens.size(), meta.merges.size(), meta.chat_template.size());
  pt10::BpeTokenizer tok(meta);

  // from_gguf 路径（需要 pt10_gguf）
#ifdef PT10_HAS_GGUF
  {
    auto file = pt10::GgufFile::open(path);
    auto tok2 = pt10::Tokenizer::from_gguf(file);
    CHECK(tok2->vocab_size() == meta.tokens.size());
  }
#endif

  // 20 条中英样本：encode -> decode 字节一致
  const std::vector<std::string> samples = {
      "Hello, world!",
      "The quick brown fox jumps over the lazy dog.",
      "\xe6\xa8\xa1\xe5\x9e\x8b\xe6\x8e\xa8\xe7\x90\x86\xe5\xbc\x95\xe6\x93\x8e",  // 模型推理引擎
      "\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81",  // 你好，世界！
      "Qwen4-35B-A3B \xe5\x9c\xa8 4 \xe5\xbc\xa0 T10 \xe4\xb8\x8a\xe8\xb7\x91 35B \xe6\xa8\xa1\xe5\x9e\x8b\xe3\x80\x82",
      "KV cache \xe6\xaf\x8f token 10720 \xe5\xad\x97\xe8\x8a\x82\xe3\x80\x82",
      "\xf0\x9f\xa6\x80 rust \xe4\xb8\x8e \xf0\x9f\x90\x8d python",
      "  leading and trailing spaces  ",
      "tab\there",
      "newline\nhere",
      "mixed \xe4\xb8\xad\xe8\x8b\xb1 mixed 12345",
      "don't",
      "it's a test",
      "\xc3\xa9moji-caf\xc3\xa9 na\xc3\xafve",
      " punctuation!!! ??? ... ",
      "\xe6\x95\xb0\xe5\xad\x97 0123456789 \xe4\xb8\x8e 3.14159",
      "\xe5\x85\xa8\xe8\xa7\x92\uff23\uff21\uff26\xc3\x89\xe4\xb8\x8e\xe5\x8d\x8a\xe8\xa7\x92" "CAFE",
      "emoji: \xf0\x9f\x8e\x89\xf0\x9f\x9a\x80\xf0\x9f\x8c\x8d test",
      "repeated re re re rec recur recursive",
      "\xe9\x95\xbf\xe6\x96\x87\xe6\x9c\xac" +
          [] { std::string s; for (int i = 0; i < 200; ++i) s += "\xe6\xb5\x8b"; return s; }() +
          "\xe9\x95\xbf\xe6\x96\x87\xe6\x9c\xac",
  };
  CHECK(samples.size() == 20);
  int identical = 0;
  int identical_no_special = 0;
  for (const auto& s : samples) {
    const auto ids = tok.encode(s, /*add_bos=*/false, /*parse_special=*/false);
    // keep_special=true：即使文本里恰好出现 CONTROL 串也保持一致
    const std::string back = tok.decode(ids, /*keep_special=*/true);
    if (back == s) ++identical;
    const std::string back2 = tok.decode(ids, /*keep_special=*/false);
    if (back2 == s) ++identical_no_special;
    else std::fprintf(stderr, "[real] mismatch(sample %zu): [%s]\n", static_cast<std::size_t>(&s - samples.data()), back2.c_str());
  }
  std::fprintf(stderr, "[real] roundtrip identical: %d/20 (keep_special), %d/20 (skip control)\n",
               identical, identical_no_special);
  CHECK(identical == 20);
  CHECK(identical_no_special >= 18);

  // decode_incremental：真实词表下 3 字节汉字逐字节续接
  {
    // 任意文本逐 token 流式解码：拼接结果必须等于原文，末尾 carry 为空。
    std::vector<int> carry;
    const std::string s = "\xe6\xa8\xa1\xe5\x9e\x8b river 123";
    const auto ids = tok.encode(s, false, false);
    std::string acc;
    for (std::size_t k = 0; k < ids.size(); ++k) acc += tok.decode_incremental({ids[k]}, &carry);
    acc += tok.decode_incremental({}, &carry);
    CHECK(acc == s);
    CHECK(carry.empty());
    // 词表含字节兜底 token；用 æ ¨ ¡ 三个字节 token 验证 3 字节汉字的跨 token 续接。
    const auto& vt = tok.vocab_meta().tokens;
    auto find_sym = [&](const std::string& sym) -> int {
      for (std::size_t k = 0; k < vt.size(); ++k)
        if (vt[k] == sym) return static_cast<int>(k);
      return -1;
    };
    const int i_ae = find_sym("\xc3\xa6");  // æ = byte 0xE6
    const int i_dia = find_sym("\xc2\xa8"); // ¨ = byte 0xA8
    const int i_iexcl = find_sym("\xc2\xa1"); // ¡ = byte 0xA1
    if (i_ae >= 0 && i_dia >= 0 && i_iexcl >= 0) {
      std::vector<int> car;
      CHECK(tok.decode_incremental({i_ae}, &car).empty());
      CHECK(tok.decode_incremental({i_dia}, &car).empty());
      CHECK(tok.decode_incremental({i_iexcl}, &car) == "\xe6\xa8\xa1");
      CHECK(car.empty());
    } else {
      std::fprintf(stderr, "[skip] real byte-token symbols not found\n");
    }
  }

  // chat template 渲染（Qwen4 真模板）
  const auto st = tok.status();
  CHECK(st.chat_template_present);
  std::fprintf(stderr, "[real] unsupported_template_constructs:");
  for (const auto& u : st.unsupported_template_constructs) std::fprintf(stderr, " %s", u.c_str());
  std::fprintf(stderr, "\n");
  CHECK(st.unsupported_template_constructs.empty());

  std::vector<pt10::Message> msgs = {
      {"system", "You are a helpful assistant.", ""},
      {"user", "\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c", ""},  // 你好，世界
  };
  const std::string rendered = tok.apply_chat_template(msgs, true);
  std::fprintf(stderr, "[real] rendered template:\n---\n%s\n---\n", rendered.c_str());
  const std::string sys_head = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
  CHECK(rendered.rfind(sys_head, 0) == 0);
  CHECK(rendered.find("<|im_start|>user\n\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c<|im_end|>\n") !=
        std::string::npos);
  const std::string tail = "<|im_start|>assistant\n<think>";
  CHECK(rendered.size() >= tail.size() &&
        rendered.compare(rendered.size() - tail.size(), tail.size(), tail) == 0);
  const std::string rendered_nogen = tok.apply_chat_template(msgs, false);
  CHECK(rendered_nogen.find("<|im_start|>assistant\n<think>") == std::string::npos);
  CHECK(rendered.size() > rendered_nogen.size());
}

}  // namespace

int main() {
  test_synthetic();
  test_qwen4_template_fixture();

  const char* env = std::getenv("PT10_QWEN4_GGUF");
  if (env && *env) {
    std::ifstream probe(env);
    if (probe) {
      test_real_bundle(env);
    } else {
      std::fprintf(stderr, "[skip] PT10_QWEN4_GGUF=%s not found\n", env);
    }
  } else {
    std::fprintf(stderr, "[skip] PT10_QWEN4_GGUF not set\n");
  }

  std::fprintf(stderr, "test_tokenizer: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}