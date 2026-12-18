// SPDX-License-Identifier: Apache-2.0
// pt10_test_ple_gpu — M4-3 PLE GPU 基础模块对拍测试（owner: worker-ple，T-9）。
//
// 覆盖（全部对照 ple_forward.cpp 的 CPU 参考）：
//   1) 合成 Q8_0 表上的设备端查表 / n-gram embed（head-slowest 布局）与
//      ple_lookup_rows_f32_cpu / ple_ngram_embed_cpu 逐项对拍；分次递归 == 单次调用、
//      sequence_start reset、越界/未打开表错误路径、context 仅在成功时推进；
//   2) PLE block 注入设备版（PleGpuInjector）对照 ple_block_cpu：
//      - 小几何：streams/taps/dilation 组合、unit_offset true/false、taps=1 无 history、
//        dilation>1 多 token 递归、reset_history / set_history_from_host / copy_history_to_host；
//      - 权重 dtype 矩阵：F32 / BF16 key+value + F16 conv / 全 BF16 / 全 F16；
//      - 真实几何（streams=4,hidden=2048,embed_dim=2048,taps=4,dilation=3）合成权重
//        （BF16 key/value + F32 norms + F16 conv，与真实 bundle dtype 一致）2 token 对拍；
//      - 非退化（stack 确实被改变）、确定性（重复调用逐位相同）、inject_tokens == inject_token；
//   3) 错误路径：未 configure / 零维度 / 空权重指针 / 空 stack / stride 过小 / 空 history 指针。
//   4) 真实 PLE 表 opt-in（PT10_REAL_WEIGHTS=1）：真实 Q8_0 [128,160003584] mmap 表 +
//      真实 n-gram 常量 tokens{1,2,3} eos=248044，只取 48 行（6,528 B）解码并与 CPU 对拍，
//      记录 VmRSS 变化；env 未设或表缺失时 SKIP 并最终返回 77。
//
// 数值门：|gpu - cpu| <= atol + rtol * |cpu|（逐元素），各用例打印实测 worst_abs /
// worst_ratio（ratio <= 1 通过）。tolerance 常量显式写在调用处，不是恒真断言。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ple_forward.hpp"
#include "ple_gpu.hpp"

namespace {

int g_failures = 0;
bool g_real_skipped = false;

void check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

void ensure(bool cond, const std::string& what, const std::string& err = {}) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s%s%s\n", what.c_str(), err.empty() ? "" : ": ", err.c_str());
    ++g_failures;
  }
}

// ---------------------------------------------------------------------------
// 数值门
// ---------------------------------------------------------------------------

struct Gate {
  double atol;
  double rtol;
};

struct GateResult {
  double worst_abs = 0.0;
  double worst_ratio = 0.0;
  std::size_t worst_index = 0;
  bool pass = true;
};

GateResult compare_gate(const std::vector<float>& got, const std::vector<float>& want, Gate g) {
  GateResult r;
  if (got.size() != want.size()) {
    r.pass = false;
    r.worst_ratio = 1e30;
    return r;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    const double allowed = g.atol + g.rtol * std::fabs(static_cast<double>(want[i]));
    const double ratio = allowed > 0.0 ? d / allowed : (d == 0.0 ? 0.0 : 1e30);
    if (d > r.worst_abs) r.worst_abs = d;
    if (ratio > r.worst_ratio) {
      r.worst_ratio = ratio;
      r.worst_index = i;
    }
  }
  r.pass = r.worst_ratio <= 1.0;
  return r;
}

void check_gate(const std::vector<float>& got, const std::vector<float>& want, Gate g,
                const std::string& tag) {
  const GateResult r = compare_gate(got, want, g);
  check(r.pass, tag + " gate failed: worst_abs=" + std::to_string(r.worst_abs) +
                    " worst_ratio=" + std::to_string(r.worst_ratio) + " at index " +
                    std::to_string(r.worst_index));
  std::printf("[INFO] %s: n=%zu worst_abs=%.6g worst_ratio=%.4f (gate atol=%.3g rtol=%.3g)\n",
              tag.c_str(), got.size(), r.worst_abs, r.worst_ratio, g.atol, g.rtol);
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// ---------------------------------------------------------------------------
// 随机值 / BF16 / F16 独立编解码（测试侧不依赖库内实现）
// ---------------------------------------------------------------------------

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

std::uint16_t f32_to_bf16(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::uint16_t f32_to_f16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                    (mant >> 13));
}

float f16_to_f32(std::uint16_t h) {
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

struct Encoded {
  pt10::ple::gpu::PleGpuDType dtype = pt10::ple::gpu::PleGpuDType::F32;
  std::vector<std::uint8_t> bytes;
  std::vector<float> effective;  // 按 dtype 量化后再读回的 F32 值（CPU 参考用同一数值）
};

Encoded encode_tensor(const std::vector<float>& src, pt10::ple::gpu::PleGpuDType dt) {
  using pt10::ple::gpu::PleGpuDType;
  Encoded e;
  e.dtype = dt;
  const std::size_t n = src.size();
  e.effective.resize(n);
  if (dt == PleGpuDType::F32) {
    e.bytes.resize(n * sizeof(float));
    if (n != 0) std::memcpy(e.bytes.data(), src.data(), n * sizeof(float));
    e.effective = src;
  } else if (dt == PleGpuDType::BF16) {
    std::vector<std::uint16_t> tmp(n);
    for (std::size_t i = 0; i < n; ++i) {
      tmp[i] = f32_to_bf16(src[i]);
      e.effective[i] = bf16_to_f32(tmp[i]);
    }
    e.bytes.resize(n * sizeof(std::uint16_t));
    if (n != 0) std::memcpy(e.bytes.data(), tmp.data(), n * sizeof(std::uint16_t));
  } else {
    std::vector<std::uint16_t> tmp(n);
    for (std::size_t i = 0; i < n; ++i) {
      tmp[i] = f32_to_f16(src[i]);
      e.effective[i] = f16_to_f32(tmp[i]);
    }
    e.bytes.resize(n * sizeof(std::uint16_t));
    if (n != 0) std::memcpy(e.bytes.data(), tmp.data(), n * sizeof(std::uint16_t));
  }
  return e;
}

// ---------------------------------------------------------------------------
// 合成 Q8_0 表构建（GGUF v3）
// ---------------------------------------------------------------------------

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
  append_str(h, "synthetic-ple-gpu");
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
      const std::uint16_t d16 = f32_to_f16(d);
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

// ---------------------------------------------------------------------------
// 1) 合成 Q8_0 表 + 设备端查表 / n-gram embed
// ---------------------------------------------------------------------------

struct HostWeights {
  std::vector<float> key, value, norm_key, norm_query, norm_conv, conv;
};

void test_ngram_lookup_device() {
  namespace fs = std::filesystem;
  using namespace pt10::ple::gpu;
  const auto c = pt10::ple::derive_ple_ngram_constants(small_spec());
  constexpr std::uint32_t kCols = 128;
  const std::uint64_t rows = c.rows;
  const std::vector<std::uint8_t> bytes = build_synthetic_gguf(rows, kCols);
  const fs::path tmp = fs::temp_directory_path() / "pt10_test_ple_gpu_synth.gguf";
  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(tmp.string());
  ensure(t.valid(), "synthetic table open");
  const std::int32_t eos = 30;
  const std::uint32_t vocab = 32;
  const std::vector<std::int32_t> toks = {5, 7, 30, 9};
  const std::size_t heads = c.heads();
  const std::size_t embed_dim = heads * kCols;

  // CPU 参考 embed
  std::vector<float> cpu_embed(toks.size() * embed_dim, -1.0f);
  auto ctx_cpu = pt10::ple::PleNgramContext::sequence_start(c, eos);
  pt10::ple::ple_ngram_embed_cpu(t, c, toks.data(), toks.size(), eos, vocab, ctx_cpu,
                                 cpu_embed.data());

  // GPU 设备端查表（一次 4 token）
  PleGpuBuffer dev_out;
  std::string err;
  ensure(dev_out.allocate(cpu_embed.size() * sizeof(float), err), "dev_out allocate", err);
  std::vector<float> gpu_embed(cpu_embed.size(), -1.0f);
  auto ctx_gpu = pt10::ple::PleNgramContext::sequence_start(c, eos);
  const bool ok = ngram_embed_device(t, c, toks.data(), toks.size(), eos, vocab, ctx_gpu,
                                     static_cast<float*>(dev_out.data()), err);
  ensure(ok, "ngram_embed_device ok", err);
  if (ok) {
    std::string derr;
    ensure(dev_out.download(gpu_embed.data(), gpu_embed.size() * sizeof(float), derr),
           "dev_out download", derr);
    check_gate(gpu_embed, cpu_embed, Gate{1e-6, 1e-6}, "synth ngram embed device vs cpu");
    check(bitwise_equal(gpu_embed, cpu_embed),
          "synth ngram embed device == cpu bitwise (Q8_0 decode exact)");
  }
  check(ctx_gpu.previous == ctx_cpu.previous, "ngram context advanced identically");

  // 分次调用：{5,7} + {30,9} == 单次 {5,7,30,9}
  {
    std::vector<float> split_embed(cpu_embed.size(), -1.0f);
    auto ctx2 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    std::string e2;
    PleGpuBuffer dev_head, dev_tail;
    bool ok_split = dev_head.allocate(2 * embed_dim * sizeof(float), e2) &&
                    dev_tail.allocate(2 * embed_dim * sizeof(float), e2);
    if (ok_split) {
      ok_split = ngram_embed_device(t, c, toks.data(), 2, eos, vocab, ctx2,
                                    static_cast<float*>(dev_head.data()), e2);
    }
    if (ok_split) {
      ok_split = ngram_embed_device(t, c, toks.data() + 2, 2, eos, vocab, ctx2,
                                    static_cast<float*>(dev_tail.data()), e2);
    }
    if (ok_split) {
      ok_split = dev_head.download(split_embed.data(), 2 * embed_dim * sizeof(float), e2) &&
                 dev_tail.download(split_embed.data() + 2 * embed_dim,
                                   2 * embed_dim * sizeof(float), e2);
    }
    ensure(ok_split, "split ngram embed calls ok", e2);
    if (ok_split) {
      check(bitwise_equal(split_embed, cpu_embed),
            "split {5,7}+{30,9} embed == single call bitwise");
      check(ctx2.previous == ctx_cpu.previous, "split context == single call context");
    }
  }

  // 直接行查表（任意 ids）对照 ple_lookup_rows_f32_cpu
  {
    const std::vector<std::uint64_t> ids = {0, rows / 2, rows - 2, 7};
    std::vector<float> c_out(ids.size() * kCols, -1.0f);
    pt10::ple::ple_lookup_rows_f32_cpu(t, ids.data(), ids.size(), c_out.data());
    PleGpuBuffer dev_rows;
    std::string e;
    ensure(dev_rows.allocate(c_out.size() * sizeof(float), e), "dev_rows allocate", e);
    const bool ok_rows =
        lookup_rows_device(t, ids.data(), ids.size(), static_cast<float*>(dev_rows.data()), e);
    ensure(ok_rows, "lookup_rows_device ok", e);
    if (ok_rows && dev_rows.bytes() == c_out.size() * sizeof(float)) {
      std::vector<float> g_out(c_out.size(), -1.0f);
      std::string de;
      if (dev_rows.download(g_out.data(), g_out.size() * sizeof(float), de)) {
        check(bitwise_equal(g_out, c_out),
              "lookup_rows_device == ple_lookup_rows_f32_cpu bitwise");
      } else {
        ensure(false, "dev_rows download", de);
      }
    }
  }

  // 错误路径
  {
    pt10::ple::PleTable empty;
    std::string e;
    float* dummy = static_cast<float*>(dev_out.data());
    check(!lookup_rows_device(empty, nullptr, 1, dummy, e) && !e.empty(),
          "lookup_rows_device rejects invalid table with error");
  }
  {
    const std::uint64_t bad_id = rows + 5;
    std::string e;
    float* dummy = static_cast<float*>(dev_out.data());
    check(!lookup_rows_device(t, &bad_id, 1, dummy, e) && !e.empty(),
          "lookup_rows_device rejects out-of-range row");
  }
  {
    const std::uint64_t id0 = 0;
    std::string e;
    float* out_ptr = static_cast<float*>(dev_out.data());
    check(!lookup_rows_device(t, &id0, 1, nullptr, e) && !e.empty(),
          "lookup_rows_device rejects null dev_out");
    check(!lookup_rows_device(t, nullptr, 1, out_ptr, e) && !e.empty(),
          "lookup_rows_device rejects null row_ids");
  }
  {
    const std::int32_t bad_tok = 32;  // == vocab_size
    auto ctx3 = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const auto before = ctx3.previous;
    std::string e;
    check(!ngram_embed_device(t, c, &bad_tok, 1, eos, vocab, ctx3,
                              static_cast<float*>(dev_out.data()), e) &&
              !e.empty(),
          "ngram_embed_device rejects token outside vocab");
    check(ctx3.previous == before, "failed ngram_embed_device keeps context unchanged");
  }

  // inject_token_ngram 端到端（合成表：heads*cols=2048 == embed_dim）
  {
    auto make_weights_for = [](const PleGpuParams& q, std::uint32_t seed_base, HostWeights& out) {
      const std::size_t w = static_cast<std::size_t>(q.streams) * q.hidden;
      out.key = make_values(w * q.embed_dim, seed_base + 1, -0.5f, 0.5f);
      out.value = make_values(static_cast<std::size_t>(q.hidden) * q.embed_dim, seed_base + 2,
                              -0.5f, 0.5f);
      out.norm_key = make_values(w, seed_base + 3, -0.5f, 0.8f);
      out.norm_query = make_values(w, seed_base + 4, -0.5f, 0.8f);
      out.norm_conv = make_values(w, seed_base + 5, -0.5f, 0.8f);
      out.conv = make_values(w * q.taps, seed_base + 6, -0.5f, 0.5f);
    };
    auto source_of = [](const HostWeights& hw) {
      PleGpuWeightsSource s;
      s.key = PleGpuTensor{hw.key.data(), PleGpuDType::F32};
      s.value = PleGpuTensor{hw.value.data(), PleGpuDType::F32};
      s.norm_key = PleGpuTensor{hw.norm_key.data(), PleGpuDType::F32};
      s.norm_query = PleGpuTensor{hw.norm_query.data(), PleGpuDType::F32};
      s.norm_conv = PleGpuTensor{hw.norm_conv.data(), PleGpuDType::F32};
      s.conv = PleGpuTensor{hw.conv.data(), PleGpuDType::F32};
      return s;
    };

    const PleGpuParams p{1, 4, 2048, 2, 1, 1e-6f, true};
    const std::size_t width = 4;
    HostWeights hw;
    make_weights_for(p, 1300u, hw);
    PleGpuWeightsSource src = source_of(hw);
    PleGpuWeightBuffer wb;
    PleGpuInjector inj;
    std::string e;
    ensure(wb.upload(p, src, e), "inject_token_ngram weight upload", e);
    ensure(inj.configure(p, wb.view(), e), "inject_token_ngram configure", e);

    const std::int32_t one_tok = 5;
    std::vector<std::uint64_t> ids1(heads);
    auto ctx_ids = pt10::ple::PleNgramContext::sequence_start(c, eos);
    pt10::ple::ple_ngram_row_ids(c, &one_tok, 1, eos, vocab, ctx_ids, ids1.data());
    std::vector<float> emb1(heads * kCols);
    pt10::ple::ple_lookup_rows_f32_cpu(t, ids1.data(), heads, emb1.data());
    std::vector<float> stack_in = make_values(width, 1399u, -0.5f, 0.5f);
    std::vector<float> hist_cpu(static_cast<std::size_t>(p.taps - 1) * p.dilation * width, 0.0f);
    std::vector<float> st_cpu = stack_in;
    pt10::ple::PleInjectWeightsF32 iw;
    iw.key = hw.key.data();
    iw.value = hw.value.data();
    iw.norm_key = hw.norm_key.data();
    iw.norm_query = hw.norm_query.data();
    iw.norm_conv = hw.norm_conv.data();
    iw.conv = hw.conv.data();
    iw.unit_offset = p.unit_offset;
    pt10::ple::ple_block_cpu(st_cpu.data(), emb1.data(), iw, p.streams, p.hidden, p.embed_dim,
                             p.taps, p.dilation, p.eps, hist_cpu.data());

    PleGpuBuffer dev_stack;
    ensure(dev_stack.allocate(width * sizeof(float), e), "inject_token_ngram dev stack", e);
    ensure(dev_stack.upload(stack_in.data(), width * sizeof(float), e),
           "inject_token_ngram upload stack", e);
    auto ctx_chain = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const bool ok_chain =
        inj.inject_token_ngram(t, c, one_tok, eos, vocab, ctx_chain,
                               static_cast<float*>(dev_stack.data()), e);
    ensure(ok_chain, "inject_token_ngram ok", e);
    std::vector<float> st_gpu(width, -1.0f);
    ensure(dev_stack.download(st_gpu.data(), width * sizeof(float), e),
           "inject_token_ngram download", e);
    check_gate(st_gpu, st_cpu, Gate{1e-5, 1e-5}, "inject_token_ngram vs cpu block");
    check(ctx_chain.previous == ctx_ids.previous, "inject_token_ngram advanced context");

    // 几何不匹配：embed_dim != heads*columns → 失败且 context 不推进
    PleGpuParams pbad = p;
    pbad.embed_dim = 8;
    HostWeights hw2;
    make_weights_for(pbad, 1400u, hw2);
    PleGpuWeightsSource src2 = source_of(hw2);
    PleGpuWeightBuffer wb2;
    PleGpuInjector inj2;
    std::string e2;
    ensure(wb2.upload(pbad, src2, e2), "inject_token_ngram mismatch upload", e2);
    ensure(inj2.configure(pbad, wb2.view(), e2), "inject_token_ngram mismatch configure", e2);
    auto ctx_bad = pt10::ple::PleNgramContext::sequence_start(c, eos);
    const auto before = ctx_bad.previous;
    std::string e3;
    check(!inj2.inject_token_ngram(t, c, one_tok, eos, vocab, ctx_bad,
                                   static_cast<float*>(dev_stack.data()), e3) &&
              !e3.empty(),
          "inject_token_ngram rejects embed_dim mismatch");
    check(ctx_bad.previous == before,
          "failed inject_token_ngram keeps context unchanged");
  }

  std::error_code ec;
  fs::remove(tmp, ec);
  std::printf("[test] ngram lookup/embed device PASS\n");
}

// ---------------------------------------------------------------------------
// 2) PLE block 注入设备版 vs ple_block_cpu
// ---------------------------------------------------------------------------

struct InjectCase {
  std::string name;
  pt10::ple::gpu::PleGpuParams params;
  pt10::ple::gpu::PleGpuDType key_dtype = pt10::ple::gpu::PleGpuDType::F32;
  pt10::ple::gpu::PleGpuDType value_dtype = pt10::ple::gpu::PleGpuDType::F32;
  pt10::ple::gpu::PleGpuDType norm_dtype = pt10::ple::gpu::PleGpuDType::F32;
  pt10::ple::gpu::PleGpuDType conv_dtype = pt10::ple::gpu::PleGpuDType::F32;
  std::size_t n_tokens = 3;
  std::uint32_t seed = 11u;
  Gate gate{1e-5, 1e-5};
};

void cpu_inject_sequence(const HostWeights& w, const pt10::ple::gpu::PleGpuParams& p,
                         const std::vector<std::vector<float>>& embs,
                         const std::vector<std::vector<float>>& stacks_in,
                         std::vector<std::vector<float>>& stacks_out,
                         std::vector<std::vector<float>>& hist_before,
                         std::vector<float>& history_out) {
  pt10::ple::PleInjectWeightsF32 iw;
  iw.key = w.key.data();
  iw.value = w.value.data();
  iw.norm_key = w.norm_key.data();
  iw.norm_query = w.norm_query.data();
  iw.norm_conv = w.norm_conv.data();
  iw.conv = w.conv.data();
  iw.unit_offset = p.unit_offset;
  const std::size_t width = static_cast<std::size_t>(p.streams) * p.hidden;
  const std::size_t hist_len = static_cast<std::size_t>(p.taps - 1) * p.dilation;
  std::vector<float> history(hist_len * width, 0.0f);
  stacks_out.resize(embs.size());
  hist_before.resize(embs.size());
  for (std::size_t t = 0; t < embs.size(); ++t) {
    hist_before[t] = history;
    std::vector<float> st = stacks_in[t];
    pt10::ple::ple_block_cpu(st.data(), embs[t].data(), iw, p.streams, p.hidden, p.embed_dim,
                             p.taps, p.dilation, p.eps, history.data());
    stacks_out[t] = st;
  }
  history_out = history;
}

void run_inject_case(const InjectCase& c) {
  using namespace pt10::ple::gpu;
  const PleGpuParams& p = c.params;
  const std::size_t width = static_cast<std::size_t>(p.streams) * p.hidden;
  const std::size_t hist_len = static_cast<std::size_t>(p.taps - 1) * p.dilation;
  const std::string tag = "inject[" + c.name + "]";

  // 主机权重（相同 seed 让同几何不同开关的输入可比）
  HostWeights hw;
  hw.key = make_values(width * p.embed_dim, c.seed + 1, -0.5f, 0.5f);
  hw.value =
      make_values(static_cast<std::size_t>(p.hidden) * p.embed_dim, c.seed + 2, -0.5f, 0.5f);
  hw.norm_key = make_values(width, c.seed + 3, -0.5f, 0.8f);
  hw.norm_query = make_values(width, c.seed + 4, -0.5f, 0.8f);
  hw.norm_conv = make_values(width, c.seed + 5, -0.5f, 0.8f);
  hw.conv = make_values(width * p.taps, c.seed + 6, -0.5f, 0.5f);

  // 按 dtype 编码；CPU 参考用编码后读回的同一组数值
  Encoded ek = encode_tensor(hw.key, c.key_dtype);
  Encoded ev = encode_tensor(hw.value, c.value_dtype);
  Encoded enk = encode_tensor(hw.norm_key, c.norm_dtype);
  Encoded enq = encode_tensor(hw.norm_query, c.norm_dtype);
  Encoded enc = encode_tensor(hw.norm_conv, c.norm_dtype);
  Encoded ecv = encode_tensor(hw.conv, c.conv_dtype);
  HostWeights eff;
  eff.key = ek.effective;
  eff.value = ev.effective;
  eff.norm_key = enk.effective;
  eff.norm_query = enq.effective;
  eff.norm_conv = enc.effective;
  eff.conv = ecv.effective;

  // 上传 device 权重（同时测试 PleGpuWeightBuffer 的 dtype 保留上传）
  PleGpuWeightsSource src;
  src.key = PleGpuTensor{ek.bytes.data(), ek.dtype};
  src.value = PleGpuTensor{ev.bytes.data(), ev.dtype};
  src.norm_key = PleGpuTensor{enk.bytes.data(), enk.dtype};
  src.norm_query = PleGpuTensor{enq.bytes.data(), enq.dtype};
  src.norm_conv = PleGpuTensor{enc.bytes.data(), enc.dtype};
  src.conv = PleGpuTensor{ecv.bytes.data(), ecv.dtype};
  PleGpuWeightBuffer wb;
  std::string err;
  ensure(wb.upload(p, src, err), tag + " weight upload", err);
  if (wb.view().key.data == nullptr) return;
  const std::size_t full_f32_bytes =
      (width * p.embed_dim + static_cast<std::size_t>(p.hidden) * p.embed_dim + 3 * width +
       width * p.taps) * sizeof(float);
  check(wb.device_bytes() > 0 && wb.device_bytes() <= full_f32_bytes,
        tag + " device_bytes sane (" + std::to_string(wb.device_bytes()) + " <= " +
            std::to_string(full_f32_bytes) + ")");

  PleGpuInjector inj;
  ensure(inj.configure(p, wb.view(), err), tag + " configure", err);
  ensure(inj.configured(), tag + " configured flag");
  check(inj.history_floats() == hist_len * width, tag + " history_floats");
  check(inj.params().streams == p.streams && inj.params().hidden == p.hidden &&
            inj.params().embed_dim == p.embed_dim && inj.params().taps == p.taps &&
            inj.params().dilation == p.dilation && inj.params().eps == p.eps &&
            inj.params().unit_offset == p.unit_offset,
        tag + " params echoed");
  const std::size_t scratch_bytes =
      (4 * width + p.hidden + p.streams + 1 + p.embed_dim + hist_len * width) * sizeof(float);
  std::printf("[INFO] %s: streams=%u hidden=%u embed=%u taps=%u dilation=%u unit_offset=%d "
              "hist_len=%zu width=%zu device_scratch~%zu B weights=%zu B Dtypes=%d/%d/%d/%d\n",
              tag.c_str(), p.streams, p.hidden, p.embed_dim, p.taps, p.dilation,
              p.unit_offset ? 1 : 0, hist_len, width, scratch_bytes, wb.device_bytes(),
              static_cast<int>(c.key_dtype), static_cast<int>(c.value_dtype),
              static_cast<int>(c.norm_dtype), static_cast<int>(c.conv_dtype));

  // 输入
  std::vector<std::vector<float>> embs(c.n_tokens);
  std::vector<std::vector<float>> stacks_in(c.n_tokens);
  std::vector<float> embs_flat(c.n_tokens * p.embed_dim);
  std::vector<float> stacks_flat(c.n_tokens * width);
  for (std::size_t t = 0; t < c.n_tokens; ++t) {
    embs[t] = make_values(p.embed_dim, 101u + static_cast<std::uint32_t>(t) * 7u, -0.5f, 0.5f);
    stacks_in[t] = make_values(width, 211u + static_cast<std::uint32_t>(t) * 13u, -0.5f, 0.5f);
    std::memcpy(embs_flat.data() + t * p.embed_dim, embs[t].data(),
                p.embed_dim * sizeof(float));
    std::memcpy(stacks_flat.data() + t * width, stacks_in[t].data(), width * sizeof(float));
  }

  // CPU 参考
  std::vector<std::vector<float>> cpu_stacks, cpu_hist_before;
  std::vector<float> cpu_hist;
  cpu_inject_sequence(eff, p, embs, stacks_in, cpu_stacks, cpu_hist_before, cpu_hist);
  std::vector<float> cpu_stacks_flat(c.n_tokens * width);
  for (std::size_t t = 0; t < c.n_tokens; ++t) {
    std::memcpy(cpu_stacks_flat.data() + t * width, cpu_stacks[t].data(), width * sizeof(float));
  }

  // device 输入缓冲 + inject_tokens
  PleGpuBuffer dev_stacks, dev_embs;
  ensure(dev_stacks.allocate(stacks_flat.size() * sizeof(float), err), tag + " dev_stacks", err);
  ensure(dev_embs.allocate(embs_flat.size() * sizeof(float), err), tag + " dev_embs", err);
  ensure(dev_stacks.upload(stacks_flat.data(), stacks_flat.size() * sizeof(float), err),
         tag + " upload stacks", err);
  ensure(dev_embs.upload(embs_flat.data(), embs_flat.size() * sizeof(float), err),
         tag + " upload embs", err);
  const bool inj_ok = inj.inject_tokens(static_cast<float*>(dev_stacks.data()), width,
                                        static_cast<const float*>(dev_embs.data()), p.embed_dim,
                                        c.n_tokens, err);
  ensure(inj_ok, tag + " inject_tokens ok", err);
  std::vector<float> gpu_stacks_flat(stacks_flat.size(), -7.0f);
  {
    std::string de;
    ensure(dev_stacks.download(gpu_stacks_flat.data(), gpu_stacks_flat.size() * sizeof(float), de),
           tag + " download stacks", de);
  }
  std::vector<float> gpu_hist(cpu_hist.size(), -7.0f);
  if (!cpu_hist.empty()) {
    std::string he;
    ensure(inj.copy_history_to_host(gpu_hist.data(), he), tag + " copy_history_to_host", he);
  }

  check_gate(gpu_stacks_flat, cpu_stacks_flat, c.gate, tag + " stacks vs cpu");
  if (!cpu_hist.empty()) {
    check_gate(gpu_hist, cpu_hist, c.gate, tag + " history vs cpu");
  }

  // 非退化：stack 确实被 PLE 改变
  {
    double max_delta = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      max_delta = std::max(max_delta, std::fabs(static_cast<double>(gpu_stacks_flat[i]) -
                                                stacks_in[0][i]));
    }
    check(max_delta > 1e-3, tag + " stack changed vs no-PLE (max_delta=" +
                                std::to_string(max_delta) + ")");
    std::printf("[INFO] %s: t0 max|stack_out - stack_in|=%.6g\n", tag.c_str(), max_delta);
  }

  // 确定性：reset_history + 重新上传 + 再跑 inject_tokens，逐位相同
  {
    std::string e2;
    ensure(dev_stacks.upload(stacks_flat.data(), stacks_flat.size() * sizeof(float), e2),
           tag + " re-upload stacks", e2);
    ensure(inj.reset_history(e2), tag + " reset_history", e2);
    const bool ok2 = inj.inject_tokens(static_cast<float*>(dev_stacks.data()), width,
                                       static_cast<const float*>(dev_embs.data()), p.embed_dim,
                                       c.n_tokens, e2);
    ensure(ok2, tag + " inject_tokens rerun", e2);
    std::vector<float> gpu_stacks2(stacks_flat.size(), -9.0f);
    ensure(dev_stacks.download(gpu_stacks2.data(), gpu_stacks2.size() * sizeof(float), e2),
           tag + " download rerun", e2);
    std::vector<float> gpu_hist2(cpu_hist.size(), -9.0f);
    if (!cpu_hist.empty()) {
      ensure(inj.copy_history_to_host(gpu_hist2.data(), e2), tag + " history rerun", e2);
    }
    check(bitwise_equal(gpu_stacks2, gpu_stacks_flat), tag + " deterministic stacks (bitwise)");
    if (!cpu_hist.empty()) {
      check(bitwise_equal(gpu_hist2, gpu_hist), tag + " deterministic history (bitwise)");
    }
  }

  // inject_token 循环 == inject_tokens（逐位）
  {
    std::string e2;
    ensure(dev_stacks.upload(stacks_flat.data(), stacks_flat.size() * sizeof(float), e2),
           tag + " re-upload stacks for token loop", e2);
    ensure(inj.reset_history(e2), tag + " reset for token loop", e2);
    float* start = static_cast<float*>(dev_stacks.data());
    const float* embs_ptr = static_cast<const float*>(dev_embs.data());
    bool loop_ok = true;
    for (std::size_t t = 0; t < c.n_tokens && loop_ok; ++t) {
      loop_ok = inj.inject_token(start + t * width, embs_ptr + t * p.embed_dim, e2);
    }
    ensure(loop_ok, tag + " inject_token loop", e2);
    std::vector<float> gpu_stacks3(stacks_flat.size(), -11.0f);
    ensure(dev_stacks.download(gpu_stacks3.data(), gpu_stacks3.size() * sizeof(float), e2),
           tag + " download token loop", e2);
    std::vector<float> gpu_hist3(cpu_hist.size(), -11.0f);
    if (!cpu_hist.empty()) {
      ensure(inj.copy_history_to_host(gpu_hist3.data(), e2), tag + " history token loop", e2);
    }
    check(bitwise_equal(gpu_stacks3, gpu_stacks_flat),
          tag + " inject_token loop == inject_tokens bitwise");
    if (!cpu_hist.empty()) {
      check(bitwise_equal(gpu_hist3, gpu_hist),
            tag + " inject_token loop history == inject_tokens bitwise");
    }
  }

  // reset_history 语义：reset 后单跑 token 0 应与 CPU token 0（零 history）一致
  {
    std::string e2;
    ensure(dev_stacks.upload(stacks_in[0].data(), width * sizeof(float), e2),
           tag + " upload token0 stack", e2);
    ensure(inj.reset_history(e2), tag + " reset_history (token0)", e2);
    ensure(inj.inject_token(static_cast<float*>(dev_stacks.data()),
                            static_cast<const float*>(dev_embs.data()), e2),
           tag + " inject token0 after reset", e2);
    std::vector<float> st0(width, -13.0f);
    ensure(dev_stacks.download(st0.data(), st0.size() * sizeof(float), e2),
           tag + " download token0", e2);
    check_gate(st0, cpu_stacks[0], c.gate, tag + " reset_history == cpu zero-history token0");
  }

  // set_history_from_host 语义：设入 hist_before[last] 后单跑最后一个 token == CPU 完整递归结果
  if (hist_len != 0 && c.n_tokens >= 2) {
    const std::size_t last = c.n_tokens - 1;
    std::string e2;
    ensure(inj.set_history_from_host(cpu_hist_before[last].data(), e2),
           tag + " set_history_from_host", e2);
    ensure(dev_stacks.upload(stacks_in[last].data(), width * sizeof(float), e2),
           tag + " upload last stack", e2);
    ensure(inj.inject_token(static_cast<float*>(dev_stacks.data()),
                            static_cast<const float*>(dev_embs.data()) + last * p.embed_dim, e2),
           tag + " inject last token with restored history", e2);
    std::vector<float> st_last(width, -17.0f);
    ensure(dev_stacks.download(st_last.data(), st_last.size() * sizeof(float), e2),
           tag + " download last token", e2);
    check_gate(st_last, cpu_stacks[last], c.gate,
               tag + " set_history_from_host == cpu recursive state");
  }
}

void test_inject_small() {
  using namespace pt10::ple::gpu;
  std::printf("=== inject small geometry ===\n");

  // A/B: 相同权重与输入，unit_offset true vs false
  InjectCase a;
  a.name = "small_u1_F32";
  a.params = PleGpuParams{4, 6, 5, 4, 3, 1e-6f, true};
  a.n_tokens = 3;
  run_inject_case(a);

  InjectCase b = a;
  b.name = "small_u0_F32";
  b.params.unit_offset = false;
  run_inject_case(b);

  // 显式比较 unit_offset true/false（同一权重、同一输入），防止开关被忽略
  {
    const PleGpuParams p_true{2, 5, 4, 3, 2, 1e-6f, true};
    PleGpuParams p_f = p_true;
    p_f.unit_offset = false;
    HostWeights hw;
    const std::size_t width = 2 * 5;
    hw.key = make_values(width * 4, 1, -0.5f, 0.5f);
    hw.value = make_values(5 * 4, 2, -0.5f, 0.5f);
    hw.norm_key = make_values(width, 3, -0.5f, 0.8f);
    hw.norm_query = make_values(width, 4, -0.5f, 0.8f);
    hw.norm_conv = make_values(width, 5, -0.5f, 0.8f);
    hw.conv = make_values(width * 3, 6, -0.5f, 0.5f);
    PleGpuWeightsSource src;
    src.key = PleGpuTensor{hw.key.data(), PleGpuDType::F32};
    src.value = PleGpuTensor{hw.value.data(), PleGpuDType::F32};
    src.norm_key = PleGpuTensor{hw.norm_key.data(), PleGpuDType::F32};
    src.norm_query = PleGpuTensor{hw.norm_query.data(), PleGpuDType::F32};
    src.norm_conv = PleGpuTensor{hw.norm_conv.data(), PleGpuDType::F32};
    src.conv = PleGpuTensor{hw.conv.data(), PleGpuDType::F32};
    const std::vector<float> emb = make_values(4, 77, -0.5f, 0.5f);
    const std::vector<float> st0 = make_values(width, 88, -0.5f, 0.5f);
    std::vector<float> outs[2];
    const PleGpuParams* ps[2] = {&p_true, &p_f};
    for (int mode = 0; mode < 2; ++mode) {
      PleGpuWeightBuffer wb;
      PleGpuInjector inj;
      PleGpuBuffer ds, de;
      std::string e;
      if (!wb.upload(*ps[mode], src, e)) {
        ensure(false, "unit_offset compare upload", e);
        return;
      }
      if (!inj.configure(*ps[mode], wb.view(), e)) {
        ensure(false, "unit_offset compare configure", e);
        return;
      }
      if (!ds.allocate(width * sizeof(float), e) || !de.allocate(4 * sizeof(float), e) ||
          !ds.upload(st0.data(), width * sizeof(float), e) ||
          !de.upload(emb.data(), 4 * sizeof(float), e) ||
          !inj.inject_token(static_cast<float*>(ds.data()),
                            static_cast<const float*>(de.data()), e)) {
        ensure(false, "unit_offset compare run", e);
        return;
      }
      outs[mode].resize(width);
      if (!ds.download(outs[mode].data(), width * sizeof(float), e)) {
        ensure(false, "unit_offset compare download", e);
        return;
      }
    }
    double d = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      d = std::max(d, std::fabs(static_cast<double>(outs[0][i]) - outs[1][i]));
    }
    check(d > 1e-3, "unit_offset true vs false changes output (max diff=" + std::to_string(d) + ")");
    std::printf("[INFO] unit_offset true vs false output max diff=%.6g\n", d);
  }

  // C: taps=1 → 无 history；streams=2, hidden=8, embed_dim=6
  {
    InjectCase c;
    c.name = "taps1_no_hist_F32";
    c.params = PleGpuParams{2, 8, 6, 1, 1, 1e-6f, true};
    c.n_tokens = 2;
    c.seed = 23u;
    run_inject_case(c);
  }

  // D: taps=3, dilation=2（history_len=4>1），多 token 递归
  {
    InjectCase d;
    d.name = "dilation2_F32";
    d.params = PleGpuParams{3, 5, 4, 3, 2, 1e-6f, true};
    d.n_tokens = 4;
    d.seed = 37u;
    run_inject_case(d);
  }

  // E: BF16 key/value + F32 norms + F16 conv（与真实 bundle dtype 一致）
  {
    InjectCase e;
    e.name = "small_BF16_F16conv";
    e.params = PleGpuParams{4, 16, 12, 4, 3, 1e-6f, true};
    e.key_dtype = PleGpuDType::BF16;
    e.value_dtype = PleGpuDType::BF16;
    e.norm_dtype = PleGpuDType::F32;
    e.conv_dtype = PleGpuDType::F16;
    e.n_tokens = 3;
    e.seed = 41u;
    run_inject_case(e);
  }

  // F: 全 BF16 权重（norm/conv 也走 BF16 解码路径）
  {
    InjectCase f;
    f.name = "all_BF16";
    f.params = PleGpuParams{2, 10, 8, 3, 2, 1e-6f, false};
    f.key_dtype = PleGpuDType::BF16;
    f.value_dtype = PleGpuDType::BF16;
    f.norm_dtype = PleGpuDType::BF16;
    f.conv_dtype = PleGpuDType::BF16;
    f.n_tokens = 3;
    f.seed = 53u;
    run_inject_case(f);
  }

  // G: 全 F16 权重
  {
    InjectCase g;
    g.name = "all_F16";
    g.params = PleGpuParams{2, 10, 8, 3, 2, 1e-6f, true};
    g.key_dtype = PleGpuDType::F16;
    g.value_dtype = PleGpuDType::F16;
    g.norm_dtype = PleGpuDType::F16;
    g.conv_dtype = PleGpuDType::F16;
    g.n_tokens = 2;
    g.seed = 59u;
    run_inject_case(g);
  }

  std::printf("[test] inject small geometry + dtype matrix PASS\n");
}

void test_inject_real_geometry() {
  using namespace pt10::ple::gpu;
  std::printf(
      "=== inject real geometry (synthetic weights: BF16 key/value + F32 norms + F16 conv) ===\n");
  InjectCase r;
  r.name = "real_geom_synth";
  r.params = PleGpuParams{4, 2048, 2048, 4, 3, 1e-6f, true};
  r.key_dtype = PleGpuDType::BF16;
  r.value_dtype = PleGpuDType::BF16;
  r.norm_dtype = PleGpuDType::F32;
  r.conv_dtype = PleGpuDType::F16;
  r.n_tokens = 2;
  r.seed = 71u;
  // 真实几何 2048 维点积：GPU float 块归约 vs CPU double 串行累加；
  // 实测 worst_abs ~2e-6（见 [INFO]），门收紧到 atol=2e-5 / rtol=2e-5（实测 ratio ~0.05）。
  r.gate = Gate{2e-5, 2e-5};
  run_inject_case(r);
  std::printf("[test] inject real geometry synthetic PASS\n");
}

void test_error_paths() {
  using namespace pt10::ple::gpu;
  std::string err;
  {
    PleGpuInjector inj;
    float dummy = 0.0f;
    check(!inj.inject_token(&dummy, &dummy, err) && !err.empty(),
          "unconfigured inject_token returns error");
    check(!inj.last_error().empty(), "last_error recorded");
    check(inj.history_floats() == 0 && inj.device_history() == nullptr,
          "unconfigured history empty/null");
  }
  {
    // 零维度拒绝
    const PleGpuParams bad{0, 6, 5, 4, 3, 1e-6f, true};
    std::vector<float> w(4, 0.25f);
    PleGpuWeightsSource src;
    src.key = PleGpuTensor{w.data(), PleGpuDType::F32};
    src.value = PleGpuTensor{w.data(), PleGpuDType::F32};
    src.norm_key = PleGpuTensor{w.data(), PleGpuDType::F32};
    src.norm_query = PleGpuTensor{w.data(), PleGpuDType::F32};
    src.norm_conv = PleGpuTensor{w.data(), PleGpuDType::F32};
    src.conv = PleGpuTensor{w.data(), PleGpuDType::F32};
    PleGpuWeightBuffer wb;
    std::string e;
    check(!wb.upload(bad, src, e) && !e.empty(), "weight upload rejects zero dims");
  }
  {
    // 合法小配置后检查空指针 / stride / history 错误路径
    const PleGpuParams p{2, 4, 3, 2, 1, 1e-6f, true};
    const std::size_t width = static_cast<std::size_t>(p.streams) * p.hidden;
    HostWeights hw;
    hw.key = make_values(width * p.embed_dim, 1, -0.5f, 0.5f);
    hw.value = make_values(static_cast<std::size_t>(p.hidden) * p.embed_dim, 2, -0.5f, 0.5f);
    hw.norm_key = make_values(width, 3, -0.5f, 0.8f);
    hw.norm_query = make_values(width, 4, -0.5f, 0.8f);
    hw.norm_conv = make_values(width, 5, -0.5f, 0.8f);
    hw.conv = make_values(width * p.taps, 6, -0.5f, 0.5f);
    PleGpuWeightsSource src;
    src.key = PleGpuTensor{hw.key.data(), PleGpuDType::F32};
    src.value = PleGpuTensor{hw.value.data(), PleGpuDType::F32};
    src.norm_key = PleGpuTensor{hw.norm_key.data(), PleGpuDType::F32};
    src.norm_query = PleGpuTensor{hw.norm_query.data(), PleGpuDType::F32};
    src.norm_conv = PleGpuTensor{hw.norm_conv.data(), PleGpuDType::F32};
    src.conv = PleGpuTensor{hw.conv.data(), PleGpuDType::F32};
    PleGpuWeightBuffer wb;
    std::string e;
    if (!wb.upload(p, src, e)) {
      ensure(false, "error-path weight upload", e);
      return;
    }
    PleGpuInjector inj;
    if (!inj.configure(p, wb.view(), e)) {
      ensure(false, "error-path configure", e);
      return;
    }
    check(!inj.inject_token(nullptr, nullptr, e) && !e.empty(),
          "inject_token rejects null stack/emb");
    std::string e2;
    float* fake_stack = static_cast<float*>(const_cast<void*>(wb.view().key.data));
    const float* fake_emb = static_cast<const float*>(wb.view().value.data);
    check(!inj.inject_tokens(fake_stack, 1, fake_emb, 1, 2, e2) && !e2.empty(),
          "inject_tokens rejects too-small strides");
    std::string e3;
    check(!inj.set_history_from_host(nullptr, e3) && !e3.empty(),
          "set_history_from_host rejects null host pointer");
    std::string e4;
    std::vector<float> h(inj.history_floats(), 0.0f);
    ensure(inj.history_floats() > 0 && inj.copy_history_to_host(h.data(), e4),
           "copy_history_to_host ok", e4);
    std::string e5;
    check(!inj.copy_history_to_host(nullptr, e5) && !e5.empty(),
          "copy_history_to_host rejects null host pointer");
    // 空指针权重 configure 拒绝
    PleGpuWeights dev_ok = wb.view();
    dev_ok.norm_conv.data = nullptr;
    PleGpuInjector inj2;
    std::string e6;
    check(!inj2.configure(p, dev_ok, e6) && !e6.empty(),
          "configure rejects null device weight pointer");
  }
  std::printf("[test] error paths PASS\n");
}

// ---------------------------------------------------------------------------
// 4) 真实 PLE 表/常量 opt-in（PT10_REAL_WEIGHTS=1）
// ---------------------------------------------------------------------------

constexpr std::uint64_t kRealHeadVocab[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
constexpr std::uint64_t kRealHeadOffsets[16] = {
    0,       10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
constexpr std::uint64_t kRealMultipliers[3] = {23703573157769ULL, 20109073645365ULL,
                                               8052911324071ULL};
constexpr std::uint64_t kRealRows = 160003584ULL;
constexpr std::uint64_t kToken3RowIds[16] = {
    1764879,  10601432, 26138404, 37791997, 49446328, 57408059, 68871835, 78489922,
    86709308, 91127701, 104383366, 118802336, 121360669, 132058981, 142294433, 158812204};

long long read_proc_status_kb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind(key, 0) == 0) {
      std::istringstream ls(line.substr(std::strlen(key)));
      long long kb = -1;
      ls >> kb;
      return kb;
    }
  }
  return -1;
}

void test_real_table_optin() {
  namespace fs = std::filesystem;
  using namespace pt10::ple::gpu;
  const char* envp = std::getenv("PT10_REAL_WEIGHTS");
  if (envp == nullptr || envp[0] == '\0' || std::strcmp(envp, "0") == 0) {
    std::printf("[SKIP] real PLE table opt-in: PT10_REAL_WEIGHTS not set (rc=77 if no failures)\n");
    g_real_skipped = true;
    return;
  }
  const char* gpath = std::getenv("PT10_QWEN4_PLE_GGUF");
  const std::string path =
      (gpath != nullptr && gpath[0] != '\0')
          ? std::string(gpath)
          : std::string("/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
                        "Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf");
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    std::printf("[SKIP] real PLE table not found: %s (rc=77 if no failures)\n", path.c_str());
    g_real_skipped = true;
    return;
  }
  const long long rss_before = read_proc_status_kb("VmRSS:");

  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(path);
  ensure(t.valid(), "real PLE table open");
  check(t.rows() == kRealRows, "real table rows == 160003584");
  check(t.columns() == 128 && t.entry_bytes() == 136, "real table cols=128 entry=136");
  const auto c = pt10::ple::derive_ple_ngram_constants(real_spec());
  check(c.rows == kRealRows && c.heads() == 16 && c.order == 3,
        "real n-gram constants rows/heads/order");
  for (int i = 0; i < 3; ++i) {
    check(c.multipliers[i] == kRealMultipliers[i],
          "real multiplier[" + std::to_string(i) + "] anchor");
  }
  for (int i = 0; i < 16; ++i) {
    check(c.head_vocab[i] == kRealHeadVocab[i] && c.head_offset[i] == kRealHeadOffsets[i],
          "real head vocab/offset anchor " + std::to_string(i));
  }

  const std::int32_t eos = 248044;
  const std::uint32_t vocab = 248320;
  const std::vector<std::int32_t> toks = {1, 2, 3};
  {
    std::vector<std::uint64_t> ids(toks.size() * c.heads());
    auto ctx_ids = pt10::ple::PleNgramContext::sequence_start(c, eos);
    pt10::ple::ple_ngram_row_ids(c, toks.data(), toks.size(), eos, vocab, ctx_ids, ids.data());
    for (int h = 0; h < 16; ++h) {
      check(ids[2 * 16 + h] == kToken3RowIds[h],
            "real token3 row id anchor " + std::to_string(h));
    }
  }

  const std::size_t embed_dim = static_cast<std::size_t>(c.heads()) * 128;
  std::vector<float> cpu_embed(toks.size() * embed_dim, -1.0f);
  auto ctx_cpu = pt10::ple::PleNgramContext::sequence_start(c, eos);
  pt10::ple::ple_ngram_embed_cpu(t, c, toks.data(), toks.size(), eos, vocab, ctx_cpu,
                                 cpu_embed.data());

  PleGpuBuffer dev_out;
  std::string err;
  ensure(dev_out.allocate(cpu_embed.size() * sizeof(float), err), "real dev_out allocate", err);
  std::vector<float> gpu_embed(cpu_embed.size(), -1.0f);
  auto ctx_gpu = pt10::ple::PleNgramContext::sequence_start(c, eos);
  const bool ok = ngram_embed_device(t, c, toks.data(), toks.size(), eos, vocab, ctx_gpu,
                                     static_cast<float*>(dev_out.data()), err);
  ensure(ok, "real ngram_embed_device ok", err);
  if (ok) {
    std::string de;
    ensure(dev_out.download(gpu_embed.data(), gpu_embed.size() * sizeof(float), de),
           "real dev_out download", de);
    check_gate(gpu_embed, cpu_embed, Gate{1e-6, 1e-6}, "real table ngram embed device vs cpu");
    check(bitwise_equal(gpu_embed, cpu_embed),
          "real table ngram embed device == cpu bitwise");
  }
  check(ctx_gpu.previous == ctx_cpu.previous, "real ngram context advanced to [3,2]");
  const std::size_t staging_bytes = toks.size() * c.heads() * t.entry_bytes();
  check(staging_bytes == 6528, "real staging bytes == 48 rows * 136 B = 6528");

  const long long rss_after = read_proc_status_kb("VmRSS:");
  std::printf("[INFO] real PLE table: path=%s rows=%llu cols=%llu entry=136 embed_dim=%zu "
              "tokens={1,2,3} eos=%d staging_bytes=%zu (48 rows x 136 B; no full-table decode) "
              "VmRSS before=%lld KB after=%lld KB delta=%lld KB\n",
              path.c_str(), static_cast<unsigned long long>(t.rows()),
              static_cast<unsigned long long>(t.columns()), embed_dim, eos, staging_bytes,
              rss_before, rss_after, rss_after - rss_before);
  if (rss_before > 0 && rss_after > 0) {
    const long long delta_kb = rss_after - rss_before;
    check(delta_kb <= 128 * 1024,
          "real table VmRSS delta <= 128 MiB (got " + std::to_string(delta_kb) + " KB)");
  }
  std::printf("[test] real table/constants opt-in PASS\n");
}

}  // namespace

int main() {
  try {
    // GPU 可用性探测（无设备时 SKIP rc=77）
    {
      pt10::ple::gpu::PleGpuBuffer probe;
      std::string e;
      if (!probe.allocate(16, e)) {
        std::printf("[SKIP] pt10_test_ple_gpu: no visible CUDA device (%s)\n", e.c_str());
        return 77;
      }
    }
    test_ngram_lookup_device();
    test_inject_small();
    test_inject_real_geometry();
    test_error_paths();
    test_real_table_optin();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures == 0) {
    if (g_real_skipped) {
      std::printf("pt10_test_ple_gpu: ALL PASS (real table SKIP rc=77)\n");
      return 77;
    }
    std::printf("pt10_test_ple_gpu: ALL PASS\n");
    return 0;
  }
  std::printf("pt10_test_ple_gpu: FAIL (%d failures)\n", g_failures);
  return 1;
}
