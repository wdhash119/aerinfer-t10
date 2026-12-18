// SPDX-License-Identifier: Apache-2.0
// PLE 前向数值门（owner: w-kvple2，M2-4 T-4）：
//   1) n-gram 哈希常量派生 / 上下文 / row id（含 EOS 截断）与手写参考 + 真实常量锚点对拍；
//   2) 合成小表上的查表解码 + head-slowest 拼接（CPU + 可选 GPU 朴素解码）；
//   3) PLE block 投影与注入（projection / groupnorm / signed-sqrt gate / dilated causal conv /
//      history 推进）与手写 FP64 参考对拍（tolerance 1e-5）；
//   4) 真实 PLE 表抽样：只 seek 固定 token 的 16 个 head 行（48 行 ≈ 6.5 KiB），
//      与文件独立读取 + 手算 Q8_0 解码逐项核对；有 CUDA 时另跑 GPU 解码对拍与三驻留路径。
// 真实表/真实 manifest 不存在时对应子测试打印 [SKIP]，不 FAIL。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "ple_forward.hpp"
#include "ple_internal.hpp"
#include "pt10/gguf.hpp"
#include "pt10/ple.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

// ---- 独立 Q8_0 行解码（不与库共用代码）----

std::uint16_t f32_to_half(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
  std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

float half_to_f32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      const float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

std::vector<float> oracle_q8_row(const std::uint8_t* row, std::uint32_t cols) {
  std::vector<float> out(cols);
  for (std::uint32_t b = 0; b < cols / 32; ++b) {
    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
    const std::uint16_t d16 =
        static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
    const float d = half_to_f32(d16);
    for (std::uint32_t i = 0; i < 32; ++i) {
      const std::int8_t q = static_cast<std::int8_t>(blk[2 + i]);
      out[static_cast<std::size_t>(b) * 32 + i] = d * static_cast<float>(q);
    }
  }
  return out;
}

// ---- 合成 GGUF 表（Q8_0 [cols, rows]）----

void append_u32(std::vector<std::uint8_t>& v, std::uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void append_u64(std::vector<std::uint8_t>& v, std::uint64_t x) {
  for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void append_str(std::vector<std::uint8_t>& v, const std::string& s) {
  append_u64(v, s.size());
  v.insert(v.end(), s.begin(), s.end());
}

std::vector<std::uint8_t> build_synthetic_gguf(std::uint64_t rows, std::uint32_t cols) {
  std::vector<std::uint8_t> h;
  h.insert(h.end(), {'G', 'G', 'U', 'F'});
  append_u32(h, 3);
  append_u64(h, 1);
  append_u64(h, 3);
  append_str(h, "general.architecture");
  append_u32(h, 8);
  append_str(h, "qwen4exp");
  append_str(h, "general.name");
  append_u32(h, 8);
  append_str(h, "synthetic-ple-forward");
  append_str(h, "ple.ngram_size");
  append_u32(h, 4);
  append_u32(h, 3);
  append_str(h, "per_layer_token_embd.weight");
  append_u32(h, 2);
  append_u64(h, cols);
  append_u64(h, rows);
  append_u32(h, 8);  // Q8_0
  append_u64(h, 0);
  while (h.size() % 32 != 0) h.push_back(0);
  const std::size_t data_offset = h.size();
  const std::size_t row_bytes = static_cast<std::size_t>(cols) / 32 * 34;
  h.resize(data_offset + static_cast<std::size_t>(rows) * row_bytes);
  std::uint8_t* base = h.data() + data_offset;
  for (std::uint64_t r = 0; r < rows; ++r) {
    std::uint8_t* row = base + static_cast<std::size_t>(r) * row_bytes;
    for (std::uint32_t b = 0; b < cols / 32; ++b) {
      std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
      const float d = 0.01f * static_cast<float>((r + b) % 9 + 1);
      const std::uint16_t d16 = f32_to_half(d);
      blk[0] = static_cast<std::uint8_t>(d16 & 0xff);
      blk[1] = static_cast<std::uint8_t>(d16 >> 8);
      for (std::uint32_t i = 0; i < 32; ++i) {
        const int q = static_cast<int>((r * 31 + b * 17 + i * 7) % 255) - 127;
        blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      }
    }
  }
  return h;
}

// ---- 真实常量锚点（来自 ninfer-t10 ngram_hash.cpp 公式，已与真实 GGUF metadata 实测对齐）----

constexpr std::uint64_t kRealHeadVocab[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
constexpr std::uint64_t kRealHeadOffsets[16] = {
    0,       10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
constexpr std::uint64_t kRealMultipliers[3] = {23703573157769ULL, 20109073645365ULL,
                                               8052911324071ULL};
constexpr std::uint64_t kRealRows = 160003584ULL;
// tokens {1,2,3}（序列起点，eos=248044）第 3 个 token 的 16 个 row id 锚点。
constexpr std::uint64_t kToken3RowIds[16] = {
    1764879,  10601432, 26138404, 37791997, 49446328, 57408059, 68871835, 78489922,
    86709308, 91127701, 104383366, 118802336, 121360669, 132058981, 142294433, 158812204};

pt10::ple::PleNgramSpec real_spec() {
  pt10::ple::PleNgramSpec s;
  s.vocab_size = 248320;
  s.ngram_size = 3;
  s.heads_per_ngram = 8;
  s.ple_layer_index = 0;
  s.vocab_base = 10000000;
  s.divisible_by = 512;
  s.seed = 1234;
  return s;
}

pt10::ple::PleNgramSpec small_spec() {
  pt10::ple::PleNgramSpec s;
  s.vocab_size = 32;
  s.ngram_size = 3;
  s.heads_per_ngram = 8;
  s.ple_layer_index = 0;
  s.vocab_base = 32;
  s.divisible_by = 8;
  s.seed = 1234;
  return s;
}

bool naive_is_prime(std::uint64_t n) {
  if (n < 2) return false;
  if (n % 2 == 0) return n == 2;
  for (std::uint64_t d = 3; d * d <= n; d += 2) {
    if (n % d == 0) return false;
  }
  return true;
}

// 独立 row-id 参考：直接按定义算（order=3 显式展开前驱与 EOS 截断）。
void ref_row_ids_order3(const pt10::ple::PleNgramConstants& c, const std::vector<std::int32_t>& toks,
                        std::int32_t eos, std::vector<std::uint64_t>& out) {
  std::int32_t prev1 = eos, prev2 = eos;
  out.clear();
  for (const std::int32_t tok : toks) {
    const std::int32_t w0 = tok;
    const std::int32_t w1 = prev1;
    const std::int32_t w2 = (prev1 == eos) ? eos : prev2;
    // order=2 heads 0..7
    const std::uint64_t mixed2 =
        (static_cast<std::uint64_t>(w0) * c.multipliers[0]) ^
        (static_cast<std::uint64_t>(w1) * c.multipliers[1]);
    for (std::uint32_t slot = 0; slot < c.heads_per_order; ++slot) {
      const std::uint32_t h = slot;
      out.push_back(mixed2 % c.head_vocab[h] + c.head_offset[h]);
    }
    // order=3 heads 8..15
    const std::uint64_t mixed3 = mixed2 ^ (static_cast<std::uint64_t>(w2) * c.multipliers[2]);
    for (std::uint32_t slot = 0; slot < c.heads_per_order; ++slot) {
      const std::uint32_t h = c.heads_per_order + slot;
      out.push_back(mixed3 % c.head_vocab[h] + c.head_offset[h]);
    }
    prev2 = prev1;
    prev1 = tok;
  }
}

void test_constants() {
  const auto real = pt10::ple::derive_ple_ngram_constants(real_spec());
  check(real.order == 3 && real.heads_per_order == 8 && real.heads() == 16,
        "real constants: order 3 / heads_per_order 8 / 16 heads");
  for (int i = 0; i < 3; ++i) {
    check(real.multipliers[i] == kRealMultipliers[i],
          "real multiplier[" + std::to_string(i) + "] == " + std::to_string(kRealMultipliers[i]));
  }
  for (int i = 0; i < 16; ++i) {
    check(real.head_vocab[i] == kRealHeadVocab[i],
          "real head_vocab[" + std::to_string(i) + "]");
    check(real.head_offset[i] == kRealHeadOffsets[i],
          "real head_offset[" + std::to_string(i) + "]");
  }
  check(real.rows == kRealRows, "real rows == 160,003,584 (got " + std::to_string(real.rows) + ")");
  check(pt10::ple::ple_ngram_fingerprint(real) != 0, "fingerprint non-zero");
  check(pt10::ple::ple_ngram_fingerprint(real) ==
            pt10::ple::ple_ngram_fingerprint(pt10::ple::derive_ple_ngram_constants(real_spec())),
        "fingerprint deterministic");

  // 小合成 spec：素数表用独立 naive 判定复算
  const auto small = pt10::ple::derive_ple_ngram_constants(small_spec());
  check(small.heads() == 16 && small.order == 3 && small.heads_per_order == 8,
        "small constants shape");
  std::vector<std::uint64_t> primes;
  for (std::uint64_t cand = 32; primes.size() < 16; ++cand) {
    if (naive_is_prime(cand)) primes.push_back(cand);
  }
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < 16; ++i) {
    check(small.head_vocab[i] == primes[i], "small head_vocab[" + std::to_string(i) + "]");
    check(small.head_offset[i] == off, "small head_offset[" + std::to_string(i) + "]");
    off += primes[i];
  }
  check(small.rows == (off + 7) / 8 * 8,
        "small rows rounded to divisible_by=8 (got " + std::to_string(small.rows) + ")");

  // ple_layer_index=1 跳过前面 16 个素数，乘子随 base_seed 改变
  pt10::ple::PleNgramSpec s1 = small_spec();
  s1.ple_layer_index = 1;
  const auto layer1 = pt10::ple::derive_ple_ngram_constants(s1);
  check(layer1.heads() == 16, "layer1 heads 16");
  check(layer1.head_vocab[0] > small.head_vocab[15], "layer1 primes skip layer0 heads");
  check(layer1.head_vocab[0] != small.head_vocab[0] && layer1.multipliers[0] != small.multipliers[0],
        "layer1 differs from layer0");
  std::vector<std::uint64_t> primes_skip;
  for (std::uint64_t cand = 32; primes_skip.size() < 32; ++cand) {
    if (naive_is_prime(cand)) primes_skip.push_back(cand);
  }
  for (std::size_t i = 0; i < 16; ++i) {
    check(layer1.head_vocab[i] == primes_skip[16 + i],
          "layer1 head_vocab[" + std::to_string(i) + "] continues prime sequence");
  }

  // 非法 spec 抛 Error{InvalidArgument}
  bool threw = false;
  try {
    pt10::ple::PleNgramSpec bad;
    (void)pt10::ple::derive_ple_ngram_constants(bad);
  } catch (const pt10::Error& e) {
    threw = e.code() == pt10::Error::Code::InvalidArgument;
  }
  check(threw, "invalid spec throws InvalidArgument");
  std::printf("[test] constants + anchors PASS\n");
}

void test_row_ids() {
  const auto c = pt10::ple::derive_ple_ngram_constants(small_spec());
  const std::int32_t eos = 30;
  const std::uint32_t vocab = 32;
  const std::vector<std::int32_t> toks = {5, 7, 30, 9, 9, 0, 31};
  auto ctx = pt10::ple::PleNgramContext::sequence_start(c, eos);
  check(ctx.previous.size() == 2 && ctx.previous[0] == eos && ctx.previous[1] == eos,
        "sequence_start previous = [eos, eos]");
  std::vector<std::uint64_t> got(toks.size() * c.heads());
  pt10::ple::ple_ngram_row_ids(c, toks.data(), toks.size(), eos, vocab, ctx, got.data());
  std::vector<std::uint64_t> ref;
  ref_row_ids_order3(c, toks, eos, ref);
  check(got.size() == ref.size(), "row ids size");
  bool same = got.size() == ref.size();
  for (std::size_t i = 0; same && i < got.size(); ++i) same = got[i] == ref[i];
  check(same, "row ids match independent reference");
  for (std::size_t t = 0; t < toks.size(); ++t) {
    for (std::uint32_t h = 0; h < c.heads(); ++h) {
      const std::uint64_t id = got[t * c.heads() + h];
      check(id >= c.head_offset[h] && id < c.head_offset[h] + c.head_vocab[h],
            "row id within head segment");
    }
  }
  check(ctx.previous.size() == 2 && ctx.previous[0] == 31 && ctx.previous[1] == 0,
        "context advanced to last two tokens newest-first");

  // EOS 截断：EOS 之后的 token 与从序列起点单独算的结果一致（更旧前驱读作 EOS）。
  {
    const std::vector<std::int32_t> seq = {5, 7, eos, 9};
    auto c1 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    std::vector<std::uint64_t> all(seq.size() * c.heads());
    pt10::ple::ple_ngram_row_ids(c, seq.data(), seq.size(), eos, vocab, c1, all.data());
    auto c2 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    std::vector<std::uint64_t> fresh(c.heads());
    const std::int32_t last = 9;
    pt10::ple::ple_ngram_row_ids(c, &last, 1, eos, vocab, c2, fresh.data());
    bool eq = true;
    for (std::uint32_t h = 0; h < c.heads(); ++h) {
      eq = eq && all[3 * c.heads() + h] == fresh[h];
    }
    check(eq, "token after EOS hashes as sequence-start context");
    // token 自身的 EOS 不截断自己的上下文：token 7 的上下文仍是 (7,5) 而非 (7,eos)
    std::vector<std::int32_t> no_eos = {5, 7};
    auto c3 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    std::vector<std::uint64_t> a3(2 * c.heads());
    pt10::ple::ple_ngram_row_ids(c, no_eos.data(), no_eos.size(), eos, vocab, c3, a3.data());
    bool eq7 = true;
    for (std::uint32_t h = 0; h < c.heads(); ++h) eq7 = eq7 && all[1 * c.heads() + h] == a3[1 * c.heads() + h];
    check(eq7, "token 7 row ids independent of following EOS");
  }

  // 非法 token / eos 越界抛 Error
  auto ctx_bad = pt10::ple::PleNgramContext::sequence_start(c, eos);
  std::vector<std::uint64_t> tmp(c.heads());
  const std::int32_t bad_tok = 32;
  bool threw_tok = false;
  try {
    pt10::ple::ple_ngram_row_ids(c, &bad_tok, 1, eos, vocab, ctx_bad, tmp.data());
  } catch (const pt10::Error& e) {
    threw_tok = e.code() == pt10::Error::Code::InvalidArgument;
  }
  check(threw_tok, "token outside vocab throws InvalidArgument");
  bool threw_eos = false;
  try {
    pt10::ple::ple_ngram_row_ids(c, &toks[0], 1, 32, vocab, ctx_bad, tmp.data());
  } catch (const pt10::Error& e) {
    threw_eos = e.code() == pt10::Error::Code::InvalidArgument;
  }
  check(threw_eos, "EOS outside vocab throws InvalidArgument");
  std::printf("[test] row ids + EOS cut PASS\n");
}

void test_embed_cpu_and_gpu() {
  namespace fs = std::filesystem;
  const auto c = pt10::ple::derive_ple_ngram_constants(small_spec());
  constexpr std::uint32_t kCols = 128;
  const std::uint64_t rows = c.rows;
  const std::vector<std::uint8_t> bytes = build_synthetic_gguf(rows, kCols);
  const fs::path tmp = fs::temp_directory_path() / "pt10_test_ple_forward_synth.gguf";
  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(tmp.string());
  check(t.valid(), "synthetic table open");
  check(t.rows() == rows && t.columns() == kCols && t.entry_bytes() == 136,
        "synthetic table shape rows/128/136");

  const std::int32_t eos = 30;
  const std::uint32_t vocab = 32;
  const std::vector<std::int32_t> toks = {5, 7, 30, 9};
  const std::size_t heads = c.heads();
  const std::size_t embed_dim = heads * kCols;
  check(embed_dim == 2048, "embed_dim = 16 * 128 = 2048");

  // row ids 与独立参考
  std::vector<std::uint64_t> ref_ids;
  ref_row_ids_order3(c, toks, eos, ref_ids);

  // CPU embed
  std::vector<float> cpu_out(toks.size() * embed_dim, -1.0f);
  auto ctx = pt10::ple::PleNgramContext::sequence_start(c, eos);
  pt10::ple::ple_ngram_embed_cpu(t, c, toks.data(), toks.size(), eos, vocab, ctx, cpu_out.data());
  check(ctx.previous[0] == 9 && ctx.previous[1] == eos, "cpu embed advanced context");

  const std::size_t data_off = bytes.size() - static_cast<std::size_t>(rows) * 136;
  double max_diff = 0.0;
  bool found_distinct = false;
  for (std::size_t ti = 0; ti < toks.size(); ++ti) {
    for (std::size_t h = 0; h < heads; ++h) {
      const std::uint64_t id = ref_ids[ti * heads + h];
      const std::vector<float> want =
          oracle_q8_row(bytes.data() + data_off + id * 136, kCols);
      const float* got = cpu_out.data() + (ti * heads + h) * kCols;
      for (std::uint32_t j = 0; j < kCols; ++j) {
        max_diff = std::max(max_diff,
                            std::fabs(static_cast<double>(got[j]) - static_cast<double>(want[j])));
      }
      if (h + 1 < heads) {
        const float* nxt = cpu_out.data() + (ti * heads + h + 1) * kCols;
        found_distinct = found_distinct || (got[0] != nxt[0]);
      }
      // 行字节也与构造文件一致（防表数据偏移错位）
      const auto* host = static_cast<const std::uint8_t*>(t.host_base());
      check(std::memcmp(host + id * 136, bytes.data() + data_off + id * 136, 136) == 0,
            "synthetic host row bytes equal file row");
    }
  }
  check(max_diff <= 1e-6, "cpu embed vs oracle max_diff=" + std::to_string(max_diff) + " <= 1e-6");
  check(found_distinct, "heads are distinct (head-slowest layout non-degenerate)");
  std::printf("[INFO] synth cpu embed: tokens=%zu rows=%llu heads=%zu cols=%u embed=%zu "
              "max_diff=%.3g\n",
              toks.size(), static_cast<unsigned long long>(rows), heads, kCols, embed_dim,
              max_diff);

  // GPU 解码对拍（有可见 CUDA 设备时）
  if (!pt10::ple::cuda_api::device_count_ok()) {
    std::printf("[SKIP] gpu lookup: no visible CUDA device\n");
  } else {
    std::string err;
    // 直接从请求行号（模拟任意 ids）
    std::vector<std::uint64_t> some_ids(ref_ids.begin(), ref_ids.begin() + 5);
    std::vector<float> g_out(some_ids.size() * kCols, -1.0f);
    std::vector<float> c_out(some_ids.size() * kCols, -1.0f);
    pt10::ple::ple_lookup_rows_f32_cpu(t, some_ids.data(), some_ids.size(), c_out.data());
    const bool ok = pt10::ple::ple_lookup_rows_f32_gpu(t, some_ids.data(), some_ids.size(),
                                                       g_out.data(), err);
    check(ok, "gpu lookup rows ok: " + err);
    if (ok) {
      check(max_abs_diff(c_out, g_out) <= 1e-6,
            "gpu rows decode matches cpu (max=" + std::to_string(max_abs_diff(c_out, g_out)) + ")");
    }
    // GPU 版 n-gram embed（HostMmapOnly → 行暂存路径）
    std::vector<float> g_embed(toks.size() * embed_dim, -1.0f);
    auto ctx2 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const bool ok2 =
        pt10::ple::ple_ngram_embed_gpu(t, c, toks.data(), toks.size(), eos, vocab, ctx2,
                                       g_embed.data(), err);
    check(ok2, "gpu ngram embed ok: " + err);
    if (ok2) {
      check(max_abs_diff(cpu_out, g_embed) <= 1e-6,
            "gpu ngram embed matches cpu (max=" + std::to_string(max_abs_diff(cpu_out, g_embed)) + ")");
      check(ctx2.previous == ctx.previous, "gpu embed advanced context identically");
    }

    // 三驻留路径：HostMmapOnly（上面已跑，默认）→ GpuMirrorPartial 整表镜像（直接读设备窗口）
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, t.file_bytes());
    {
      const auto st = t.status();
      check(st.effective == pt10::ple::Residency::GpuMirrorPartial && st.mirrored_bytes == rows * 136,
            "synthetic full mirror effective GpuMirrorPartial rows*136 (eff=" +
                pt10::ple::to_string(st.effective) + " mirrored=" +
                std::to_string(st.mirrored_bytes) + ")");
      std::vector<std::uint64_t> ids = {0, rows / 2, rows - 2};
      std::vector<float> go(ids.size() * kCols, -1.0f), co(ids.size() * kCols, -1.0f);
      pt10::ple::ple_lookup_rows_f32_cpu(t, ids.data(), ids.size(), co.data());
      const bool ok3 = pt10::ple::ple_lookup_rows_f32_gpu(t, ids.data(), ids.size(), go.data(), err);
      check(ok3, "gpu lookup via GpuMirrorPartial direct window ok: " + err);
      if (ok3) {
        check(max_abs_diff(co, go) <= 1e-6,
              "gpu GpuMirrorPartial decode matches cpu (max=" +
                  std::to_string(max_abs_diff(co, go)) + ")");
      }
    }
    // PinnedHostUva 前缀（只 pin 3 行）：行 {0,2} 在窗口内直读，行 rows-1 退暂存
    t.request_residency(pt10::ple::Residency::PinnedHostUva, 3 * 136);
    {
      const auto st = t.status();
      if (st.effective == pt10::ple::Residency::PinnedHostUva &&
          st.pinned_bytes == 3 * 136) {
        std::vector<std::uint64_t> ids = {0, 2, rows - 1};
        std::vector<float> go(ids.size() * kCols, -1.0f), co(ids.size() * kCols, -1.0f);
        pt10::ple::ple_lookup_rows_f32_cpu(t, ids.data(), ids.size(), co.data());
        const bool ok4 =
            pt10::ple::ple_lookup_rows_f32_gpu(t, ids.data(), ids.size(), go.data(), err);
        check(ok4, "gpu lookup via PinnedHostUva mixed direct/staged ok: " + err);
        if (ok4) {
          check(max_abs_diff(co, go) <= 1e-6,
                "gpu PinnedHostUva mixed decode matches cpu (max=" +
                    std::to_string(max_abs_diff(co, go)) + ")");
        }
        std::printf("[INFO] synthetic residency paths gpu decode: HostMmapOnly + GpuMirrorPartial"
                    "(full) + PinnedHostUva(3 rows mixed)\n");
      } else {
        std::printf("[SKIP] PinnedHostUva sub-path degraded: effective=%s note='%s'\n",
                    pt10::ple::to_string(st.effective).c_str(), st.degradation_note.c_str());
      }
    }
    t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);
  }

  std::error_code ec;
  fs::remove(tmp, ec);
  std::printf("[test] synth lookup + head-slowest embed PASS\n");
}

// ---- PLE block CPU 参考的独立 FP64 实现 ----

struct RefWeights {
  std::vector<float> key, value, norm_key, norm_query, norm_conv, conv;
};

struct RefInject {
  std::uint32_t streams = 0, hidden = 0, embed_dim = 0, taps = 4, dilation = 3;
  float eps = 1e-6f;
  bool unit_offset = true;
};

void ref_groupnorm(const std::vector<double>& x, const std::vector<float>& w,
                   std::uint32_t streams, std::uint32_t hidden, double eps, bool unit_offset,
                   std::vector<double>& out) {
  out.assign(x.size(), 0.0);
  const double offset = unit_offset ? 1.0 : 0.0;
  for (std::uint32_t c = 0; c < streams; ++c) {
    double squares = 0.0;
    for (std::uint32_t d = 0; d < hidden; ++d) {
      const double v = x[static_cast<std::size_t>(c) * hidden + d];
      squares += v * v;
    }
    const double scale =
        1.0 / std::sqrt(squares / static_cast<double>(hidden) + eps);
    for (std::uint32_t d = 0; d < hidden; ++d) {
      const std::size_t i = static_cast<std::size_t>(c) * hidden + d;
      out[i] = x[i] * scale * (offset + static_cast<double>(w[i]));
    }
  }
}

void ref_linear(const std::vector<float>& x, const std::vector<float>& w, std::uint32_t out_dim,
                std::uint32_t in_dim, std::vector<float>& out) {
  out.assign(out_dim, 0.0f);
  for (std::uint32_t o = 0; o < out_dim; ++o) {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < in_dim; ++i) {
      sum += static_cast<double>(w[static_cast<std::size_t>(o) * in_dim + i]) * x[i];
    }
    out[o] = static_cast<float>(sum);
  }
}

// 独立 FP64 PLE block 参考：输入 stack/key/value/history（均按头注布局），输出新 stack/history。
void ref_ple_inject(const std::vector<float>& stack_in, const std::vector<float>& key,
                    const std::vector<float>& value, const RefWeights& w, const RefInject& g,
                    const std::vector<float>& history_in, std::vector<double>& stack_out,
                    std::vector<double>& history_out) {
  const std::size_t width = static_cast<std::size_t>(g.streams) * g.hidden;
  const std::size_t hist_len = static_cast<std::size_t>(g.taps - 1) * g.dilation;
  const double offset = g.unit_offset ? 1.0 : 0.0;
  std::vector<double> kv(width), stack_d(width), qv(width);
  for (std::size_t i = 0; i < width; ++i) {
    kv[i] = key[i];
    stack_d[i] = stack_in[i];
  }
  std::vector<double> k, q;
  ref_groupnorm(kv, w.norm_key, g.streams, g.hidden, g.eps, g.unit_offset, k);
  ref_groupnorm(stack_d, w.norm_query, g.streams, g.hidden, g.eps, g.unit_offset, q);

  double vsq = 0.0;
  for (std::uint32_t d = 0; d < g.hidden; ++d) {
    vsq += static_cast<double>(value[d]) * value[d];
  }
  const double vms = vsq / g.hidden;

  std::vector<double> norm_N(width), gate(g.streams);
  for (std::uint32_t c = 0; c < g.streams; ++c) {
    double dot = 0.0;
    for (std::uint32_t d = 0; d < g.hidden; ++d) {
      dot += k[static_cast<std::size_t>(c) * g.hidden + d] *
             q[static_cast<std::size_t>(c) * g.hidden + d];
    }
    const double s = dot / std::sqrt(static_cast<double>(g.hidden));
    const double sr =
        (s == 0.0) ? 0.0 : std::copysign(std::sqrt(std::max(std::fabs(s), 1e-6)), s);
    const double gg = 1.0 / (1.0 + std::exp(-sr));
    gate[c] = gg;
    const double cscale = 1.0 / std::sqrt(gg * gg * vms + static_cast<double>(g.eps));
    for (std::uint32_t d = 0; d < g.hidden; ++d) {
      const std::size_t i = static_cast<std::size_t>(c) * g.hidden + d;
      norm_N[i] = gg * value[d] * cscale * (offset + w.norm_conv[i]);
    }
  }

  stack_out = stack_d;
  for (std::uint32_t c = 0; c < g.streams; ++c) {
    for (std::uint32_t d = 0; d < g.hidden; ++d) {
      const std::size_t ch = static_cast<std::size_t>(c) * g.hidden + d;
      double sum = 0.0;
      for (std::uint32_t j = 0; j < g.taps; ++j) {
        const int pos = 0 - static_cast<int>(g.dilation) *
                                static_cast<int>(g.taps - 1 - j);
        double nval;
        if (pos >= 0) {
          nval = norm_N[ch];  // 当前位置 t=0
        } else {
          const std::size_t row = hist_len + static_cast<std::size_t>(pos);
          nval = history_in[row * width + ch];
        }
        sum += static_cast<double>(w.conv[ch * g.taps + j]) * nval;
      }
      const double conv = sum / (1.0 + std::exp(-sum));
      const double G = gate[c] * value[d];
      stack_out[ch] = stack_d[ch] + G + conv;
    }
  }

  history_out.assign(hist_len * width, 0.0);
  if (hist_len != 0) {
    for (std::size_t r = 0; r + 1 < hist_len; ++r) {
      for (std::size_t ch = 0; ch < width; ++ch) {
        history_out[r * width + ch] = history_in[(r + 1) * width + ch];
      }
    }
    for (std::size_t ch = 0; ch < width; ++ch) {
      history_out[(hist_len - 1) * width + ch] = norm_N[ch];
    }
  }
}

std::vector<float> make_values(std::size_t n, std::uint32_t seed, float lo, float hi) {
  std::vector<float> out(n);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>((s >> 8) & 0xffffu) / 65535.0f;
    out[i] = lo + (hi - lo) * u;
  }
  return out;
}

void test_inject_cpu() {
  const std::uint32_t streams = 4, hidden = 6, embed_dim = 5, taps = 4, dilation = 3;
  const std::size_t width = static_cast<std::size_t>(streams) * hidden;
  const std::size_t hist_len = static_cast<std::size_t>(taps - 1) * dilation;
  const float eps = 1e-6f;

  for (const bool unit_offset : {true, false}) {
    RefInject g;
    g.streams = streams;
    g.hidden = hidden;
    g.embed_dim = embed_dim;
    g.taps = taps;
    g.dilation = dilation;
    g.eps = eps;
    g.unit_offset = unit_offset;

    RefWeights w;
    w.key = make_values(width * embed_dim, 11u, -0.5f, 0.5f);
    w.value = make_values(hidden * embed_dim, 23u, -0.5f, 0.5f);
    w.norm_key = make_values(width, 37u, -0.5f, 0.8f);
    w.norm_query = make_values(width, 41u, -0.5f, 0.8f);
    w.norm_conv = make_values(width, 43u, -0.5f, 0.8f);
    w.conv = make_values(width * taps, 47u, -0.5f, 0.5f);

    // 3 个 token 的 emb；每个 token 的初始 stack 独立，history 跨 token 共享。
    const std::size_t n_tokens = 3;
    std::vector<std::vector<float>> emb(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) {
      emb[t] = make_values(embed_dim, static_cast<std::uint32_t>(101 + t * 7), -0.5f, 0.5f);
    }
    const std::vector<float> stack0 = make_values(width, 59u, -0.5f, 0.5f);

    // 参考实现逐 token 推进（FP64）
    std::vector<float> ref_history(hist_len * width, 0.0f);
    std::vector<std::vector<double>> ref_stacks(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) {
      std::vector<float> key_t, value_t;
      ref_linear(emb[t], w.key, width, embed_dim, key_t);
      ref_linear(emb[t], w.value, hidden, embed_dim, value_t);
      std::vector<double> st_out, h_out;
      ref_ple_inject(stack0, key_t, value_t, w, g, ref_history, st_out, h_out);
      ref_stacks[t] = st_out;
      for (std::size_t i = 0; i < h_out.size(); ++i) {
        ref_history[i] = static_cast<float>(h_out[i]);
      }
    }

    // API：project + inject
    pt10::ple::PleInjectWeightsF32 iw;
    iw.key = w.key.data();
    iw.value = w.value.data();
    iw.norm_key = w.norm_key.data();
    iw.norm_query = w.norm_query.data();
    iw.norm_conv = w.norm_conv.data();
    iw.conv = w.conv.data();
    iw.unit_offset = unit_offset;
    std::vector<float> history(hist_len * width, 0.0f);
    double worst = 0.0;
    std::vector<std::vector<float>> api_stacks(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) {
      std::vector<float> key_t(width), value_t(hidden);
      pt10::ple::ple_project_cpu(emb[t].data(), embed_dim, w.key.data(), w.value.data(), streams,
                                 hidden, key_t.data(), value_t.data());
      // 投影与独立 FP64 linear 对比（结果写 float）
      std::vector<float> ref_key, ref_value;
      ref_linear(emb[t], w.key, width, embed_dim, ref_key);
      ref_linear(emb[t], w.value, hidden, embed_dim, ref_value);
      for (std::size_t i = 0; i < width; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(key_t[i]) - ref_key[i]));
      }
      for (std::size_t i = 0; i < hidden; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(value_t[i]) - ref_value[i]));
      }
      std::vector<float> st = stack0;
      pt10::ple::ple_inject_cpu(st.data(), key_t.data(), value_t.data(), iw, streams, hidden,
                                taps, dilation, eps, history.data());
      api_stacks[t] = st;
      for (std::size_t i = 0; i < width; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(st[i]) - ref_stacks[t][i]));
      }
    }
    // history 对比（float API vs float 化的 FP64 参考，容差 1e-5）
    double hdiff = 0.0;
    for (std::size_t i = 0; i < history.size(); ++i) {
      hdiff = std::max(hdiff, std::fabs(static_cast<double>(history[i]) - ref_history[i]));
    }
    check(worst <= 1e-5, "inject vs FP64 reference worst=" + std::to_string(worst) +
                             " (unit_offset=" + (unit_offset ? "true" : "false") + ")");
    check(hdiff <= 1e-5, "history vs FP64 reference max=" + std::to_string(hdiff));
    double delta = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      delta = std::max(delta,
                       std::fabs(static_cast<double>(api_stacks[0][i]) - stack0[i]));
    }
    check(delta > 1e-3, "ple inject changes stack vs no-PLE (max delta=" +
                            std::to_string(delta) + ")");
    std::printf("[INFO] inject cpu unit_offset=%d: worst_vs_fp64=%.3g history_max=%.3g "
                "delta_vs_no_ple(t0 max)=%.3g\n",
                unit_offset ? 1 : 0, worst, hdiff, delta);

    // ple_block_cpu 与 project+inject 一致
    {
      std::vector<float> h2(hist_len * width, 0.0f);
      std::vector<float> st2 = stack0;
      pt10::ple::ple_block_cpu(st2.data(), emb[0].data(), iw, streams, hidden, embed_dim, taps,
                               dilation, eps, h2.data());
      double d = 0.0;
      for (std::size_t i = 0; i < width; ++i) {
        d = std::max(d, std::fabs(static_cast<double>(st2[i]) - api_stacks[0][i]));
      }
      check(d == 0.0, "ple_block_cpu == project + ple_inject_cpu bitwise");
    }

    // 纯函数确定性：从相同初态重跑 3 token，stack/history 逐位相同
    {
      std::vector<float> history_re(hist_len * width, 0.0f);
      std::vector<std::vector<float>> stacks_re(n_tokens);
      for (std::size_t t = 0; t < n_tokens; ++t) {
        std::vector<float> key_t(width), value_t(hidden);
        pt10::ple::ple_project_cpu(emb[t].data(), embed_dim, w.key.data(), w.value.data(),
                                   streams, hidden, key_t.data(), value_t.data());
        std::vector<float> stt = stack0;
        pt10::ple::ple_inject_cpu(stt.data(), key_t.data(), value_t.data(), iw, streams, hidden,
                                  taps, dilation, eps, history_re.data());
        stacks_re[t] = stt;
      }
      check(stacks_re == api_stacks, "inject deterministic (stacks bitwise)");
      check(history_re == history, "inject deterministic (history bitwise)");
    }
  }
  std::printf("[test] inject cpu (layout/gate/conv/history/unit_offset) PASS\n");
}

void test_real_table() {
  namespace fs = std::filesystem;
  const char* envp = std::getenv("PT10_QWEN4_PLE_GGUF");
  const std::string path =
      (envp != nullptr && envp[0] != '\0')
          ? std::string(envp)
          : std::string("/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
                        "Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf");
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    std::printf("[SKIP] real PLE table not found: %s\n", path.c_str());
    return;
  }
  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(path);
  check(t.valid(), "real table open");
  check(t.rows() == kRealRows, "real rows == 160003584 (got " + std::to_string(t.rows()) + ")");
  check(t.columns() == 128, "real columns == 128");
  check(t.entry_bytes() == 136, "real entry_bytes == 136");
  check(t.file_bytes() == 21760487616ull, "real file_bytes == 21,760,487,616");
  check(t.rows() * t.entry_bytes() == 21760487424ull, "real tensor bytes == 21,760,487,424");

  const auto c = pt10::ple::derive_ple_ngram_constants(real_spec());
  check(c.rows == t.rows(), "derived rows == real table rows");

  const std::int32_t eos = 248044;
  const std::uint32_t vocab = 248320;
  const std::vector<std::int32_t> toks = {1, 2, 3};
  std::vector<std::uint64_t> ids(toks.size() * c.heads());
  auto ctx = pt10::ple::PleNgramContext::sequence_start(c, eos);
  pt10::ple::ple_ngram_row_ids(c, toks.data(), toks.size(), eos, vocab, ctx, ids.data());
  std::vector<std::uint64_t> ref_ids;
  ref_row_ids_order3(c, toks, eos, ref_ids);
  check(ids == ref_ids, "real tokens {1,2,3} row ids match independent reference");
  bool anchor_ok = true;
  for (int h = 0; h < 16; ++h) {
    anchor_ok = anchor_ok && ids[2 * 16 + h] == kToken3RowIds[h];
  }
  check(anchor_ok, "real token 3 row ids match hardcoded anchor");
  // 所有 id 在各自 head 段内且 < rows
  for (std::size_t t0 = 0; t0 < toks.size(); ++t0) {
    for (std::uint32_t h = 0; h < c.heads(); ++h) {
      const std::uint64_t id = ids[t0 * c.heads() + h];
      check(id >= c.head_offset[h] && id < c.head_offset[h] + c.head_vocab[h],
            "real row id within head segment");
    }
  }
  // EOS 截断实测：{1, eos, 2} 的 token 2 行号 == 起点单独 {2} 的行号
  {
    const std::vector<std::int32_t> seq = {1, eos, 2};
    std::vector<std::uint64_t> all(seq.size() * c.heads());
    auto ca = pt10::ple::PleNgramContext::sequence_start(c, eos);
    pt10::ple::ple_ngram_row_ids(c, seq.data(), seq.size(), eos, vocab, ca, all.data());
    std::vector<std::uint64_t> fresh(c.heads());
    auto cb = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const std::int32_t two = 2;
    pt10::ple::ple_ngram_row_ids(c, &two, 1, eos, vocab, cb, fresh.data());
    bool eq = true;
    for (std::uint32_t h = 0; h < c.heads(); ++h) eq = eq && all[2 * c.heads() + h] == fresh[h];
    check(eq, "real EOS cut: token after EOS hashes as sequence start");
  }

  // 真实查表：只读 3 token × 16 head = 48 行（48*136 = 6528 B）
  const std::size_t embed_dim = c.heads() * 128;
  std::vector<float> embed(toks.size() * embed_dim, -1.0f);
  auto ctx2 = pt10::ple::PleNgramContext::sequence_start(c, eos);
  pt10::ple::ple_ngram_embed_cpu(t, c, toks.data(), toks.size(), eos, vocab, ctx2, embed.data());
  check(ctx2.previous.size() == 2 && ctx2.previous[0] == 3 && ctx2.previous[1] == 2,
        "real embed advanced context to [3,2]");

  // 独立读取：文件里张量数据起点 = file_bytes - rows*entry_bytes（本文件单张量、头 192 B）
  const std::size_t data_off =
      t.file_bytes() - static_cast<std::size_t>(t.rows()) * t.entry_bytes();
  check(data_off == 192, "real tensor data offset == 192 B (got " + std::to_string(data_off) + ")");
  std::ifstream fin(path, std::ios::binary);
  check(fin.good(), "real table reopen ifstream");
  double max_diff = 0.0;
  bool bytes_ok = true;
  for (std::size_t t0 = 0; t0 < toks.size(); ++t0) {
    for (std::uint32_t h = 0; h < c.heads(); ++h) {
      const std::uint64_t id = ids[t0 * c.heads() + h];
      std::vector<std::uint8_t> raw(136);
      fin.seekg(static_cast<std::streamoff>(data_off + id * 136), std::ios::beg);
      fin.read(reinterpret_cast<char*>(raw.data()), 136);
      if (!fin.good()) bytes_ok = false;
      const auto* host = static_cast<const std::uint8_t*>(t.host_base());
      bytes_ok = bytes_ok && std::memcmp(raw.data(), host + id * 136, 136) == 0;
      const std::vector<float> want = oracle_q8_row(raw.data(), 128);
      const float* got = embed.data() + (t0 * c.heads() + h) * 128;
      for (std::uint32_t j = 0; j < 128; ++j) {
        max_diff = std::max(max_diff,
                            std::fabs(static_cast<double>(got[j]) - static_cast<double>(want[j])));
      }
    }
  }
  check(bytes_ok, "real file row bytes == mmap host_base rows (48 sampled)");
  check(max_diff <= 1e-6, "real embed vs file-seek oracle max_diff=" + std::to_string(max_diff));
  std::printf("[INFO] real PLE sample: path=%s rows=%llu cols=%llu data_off=%zu tokens={1,2,3} "
              "rows_sampled=%zu max_diff=%.3g\n",
              path.c_str(), static_cast<unsigned long long>(t.rows()),
              static_cast<unsigned long long>(t.columns()), data_off, ids.size(), max_diff);
  std::printf("[INFO] real token3: row[0]=%llu row[8]=%llu; emb[t3][0..3] = %.5f %.5f %.5f %.5f\n",
              static_cast<unsigned long long>(ids[2 * 16]),
              static_cast<unsigned long long>(ids[2 * 16 + 8]),
              embed[2 * embed_dim + 0], embed[2 * embed_dim + 1], embed[2 * embed_dim + 2],
              embed[2 * embed_dim + 3]);

  if (!pt10::ple::cuda_api::device_count_ok()) {
    std::printf("[SKIP] real gpu lookup: no visible CUDA device\n");
  } else {
    std::string err;
    // HostMmapOnly：选中行 H2D 暂存后 GPU 解码
    std::vector<float> g_embed(toks.size() * embed_dim, -1.0f);
    auto gctx = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const bool ok = pt10::ple::ple_ngram_embed_gpu(t, c, toks.data(), toks.size(), eos, vocab,
                                                   gctx, g_embed.data(), err);
    check(ok, "real gpu embed ok: " + err);
    if (ok) {
      const double d = max_abs_diff(embed, g_embed);
      check(d <= 1e-6, "real gpu embed matches cpu max=" + std::to_string(d));
      std::printf("[INFO] real gpu embed (HostMmapOnly staged): max_diff=%.3g\n", d);
    }
    // PinnedHostUva 256 KiB 前缀（1927 行）：行 0/1 直读设备窗口
    t.request_residency(pt10::ple::Residency::PinnedHostUva, 262144);
    {
      const auto st = t.status();
      check(st.pinned_bytes % t.entry_bytes() == 0 && st.pinned_bytes == 262072,
            "real pinned 256KiB -> 262072 B (got " + std::to_string(st.pinned_bytes) + ")");
      if (st.effective == pt10::ple::Residency::PinnedHostUva) {
        const std::uint64_t rows2[2] = {0, 1};
        std::vector<float> go(2 * 128, -1.0f), co(2 * 128, -1.0f);
        pt10::ple::ple_lookup_rows_f32_cpu(t, rows2, 2, co.data());
        const bool ok2 =
            pt10::ple::ple_lookup_rows_f32_gpu(t, rows2, 2, go.data(), err);
        check(ok2, "real gpu lookup via PinnedHostUva direct window ok: " + err);
        if (ok2) {
          const double d2 = max_abs_diff(co, go);
          check(d2 <= 1e-6, "real pinned gpu decode matches cpu max=" + std::to_string(d2));
          std::printf("[INFO] real gpu PinnedHostUva direct window (rows 0,1): max_diff=%.3g "
                      "effective=%s pinned=%zu\n",
                      d2, pt10::ple::to_string(st.effective).c_str(), st.pinned_bytes);
        }
      } else {
        std::printf("[INFO] real PinnedHostUva degraded: effective=%s note='%s'\n",
                    pt10::ple::to_string(st.effective).c_str(), st.degradation_note.c_str());
      }
    }
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, 262144);
    {
      const auto st = t.status();
      if (st.effective == pt10::ple::Residency::GpuMirrorPartial && st.mirrored_bytes == 262072) {
        const std::uint64_t rows2[2] = {0, 1926};
        std::vector<float> go(2 * 128, -1.0f), co(2 * 128, -1.0f);
        pt10::ple::ple_lookup_rows_f32_cpu(t, rows2, 2, co.data());
        const bool ok3 = pt10::ple::ple_lookup_rows_f32_gpu(t, rows2, 2, go.data(), err);
        check(ok3, "real gpu lookup via GpuMirrorPartial direct window ok: " + err);
        if (ok3) {
          const double d3 = max_abs_diff(co, go);
          check(d3 <= 1e-6, "real mirror gpu decode matches cpu max=" + std::to_string(d3));
          std::printf("[INFO] real gpu GpuMirrorPartial direct window (rows 0,1926): "
                      "max_diff=%.3g effective=%s mirrored=%zu\n",
                      d3, pt10::ple::to_string(st.effective).c_str(), st.mirrored_bytes);
        }
      } else {
        std::printf("[INFO] real GpuMirrorPartial effective=%s mirrored=%zu note='%s'\n",
                    pt10::ple::to_string(st.effective).c_str(), st.mirrored_bytes,
                    st.degradation_note.c_str());
      }
    }
    t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);
  }
  std::printf("[test] real table sampling (48 rows) + GPU paths PASS\n");
}

void test_gguf_metadata() {
  namespace fs = std::filesystem;
  const char* envp = std::getenv("PT10_QWEN4_MANIFEST");
  const std::string manifestpath =
      (envp != nullptr && envp[0] != '\0')
          ? std::string(envp)
          : std::string("/public/llm/models/qwen/qwen4-35b-a3b-gguf/"
                        "Qwen4-35B-A3B-OpenUncensored.gguf-bundle");
  std::error_code ec;
  if (!fs::exists(manifestpath, ec)) {
    std::printf("[SKIP] real bundle manifest not found: %s\n", manifestpath.c_str());
    return;
  }
  const pt10::GgufBundle bundle = pt10::GgufBundle::open(manifestpath);
  const pt10::GgufFile& text = bundle.primary();
  const auto spec = pt10::ple::ple_ngram_spec_from_gguf(text, 248320);
  check(spec.vocab_size == 248320 && spec.ngram_size == 3 && spec.heads_per_ngram == 8 &&
            spec.ple_layer_index == 0 && spec.vocab_base == 10000000 &&
            spec.divisible_by == 512 && spec.seed == 1234,
        "spec from real GGUF metadata matches qwen4exp defaults");
  const auto c = pt10::ple::ple_ngram_constants_from_gguf(text, 248320);
  check(c.rows == kRealRows && c.heads() == 16, "constants from real GGUF rows==160003584 heads==16");
  for (int i = 0; i < 16; ++i) {
    check(c.head_vocab[i] == kRealHeadVocab[i] && c.head_offset[i] == kRealHeadOffsets[i],
          "constants from real GGUF match anchors (head " + std::to_string(i) + ")");
  }
  check(text.get_i64("qwen4exp.ple.eos_token_id", -1) == 248044, "GGUF ple.eos_token_id=248044");
  check(text.get_i64("qwen4exp.ple.conv_kernel", -1) == 4, "GGUF ple.conv_kernel=4");
  check(text.get_i64("qwen4exp.embedding_length_per_layer_input", -1) == 128,
        "GGUF embedding_length_per_layer_input=128 (above concludes ple_embed_dim=2048)");
  const auto layers = text.get_i32_array("qwen4exp.ple.layers");
  check(layers.size() == 1 && layers[0] == 1, "GGUF ple.layers=[1] (0-based blk.1)");
  std::printf("[INFO] real GGUF metadata: ngram=%u heads_per_ngram=%u eos=%lld conv_kernel=%lld "
              "layers=[%d] emb_per_layer_input=%lld rows=%llu\n",
              spec.ngram_size, spec.heads_per_ngram,
              static_cast<long long>(text.get_i64("qwen4exp.ple.eos_token_id", -1)),
              static_cast<long long>(text.get_i64("qwen4exp.ple.conv_kernel", -1)),
              layers.empty() ? -1 : layers[0],
              static_cast<long long>(text.get_i64("qwen4exp.embedding_length_per_layer_input", -1)),
              static_cast<unsigned long long>(c.rows));
  std::printf("[test] real GGUF PLE metadata PASS\n");
}

}  // namespace

int main() {
  try {
    test_constants();
    test_row_ids();
    test_embed_cpu_and_gpu();
    test_inject_cpu();
    test_real_table();
    test_gguf_metadata();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures == 0) {
    std::printf("pt10_test_ple_forward: ALL PASS\n");
    return 0;
  }
  std::printf("pt10_test_ple_forward: FAIL (%d failures)\n", g_failures);
  return 1;
}
