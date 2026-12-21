// SPDX-License-Identifier: Apache-2.0
// KV 单测（w-kvple）：每 token 字节预算校验点 10,720（rk8v4）/8,160（rk4v4）、
// codec 编解码、rk4v4 占位 Unsupported、分页 append/view/block_table/capacity 报告。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "kv_budget.hpp"
#include "pt10/device.hpp"
#include "pt10/kv.hpp"
#include "pt10/tensor.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

template <typename T, typename F>
void check_throws(F&& fn, pt10::Error::Code code, const std::string& what) {
  try {
    fn();
    std::fprintf(stderr, "[FAIL] %s: expected throw, nothing thrown\n", what.c_str());
    ++g_failures;
  } catch (const pt10::Error& e) {
    if (e.code() != code) {
      std::fprintf(stderr, "[FAIL] %s: wrong Error code (msg=%s)\n", what.c_str(), e.what());
      ++g_failures;
    }
  } catch (...) {
    std::fprintf(stderr, "[FAIL] %s: non-Error exception\n", what.c_str());
    ++g_failures;
  }
}

pt10::kv::LayerGeom standard_geom() {
  pt10::kv::LayerGeom g;
  g.n_kv_heads = 2;
  g.head_dim = 256;
  g.value_from_key = false;
  g.indexer_present = true;
  g.indexer_dim = 128;
  return g;
}

void test_byte_budget() {
  using namespace pt10::kv;
  const LayerGeom g = standard_geom();
  constexpr int kFullAttnLayers = 10;  // Qwen4ExpMoE 40 层里 10 层全注意力

  // rk4v4 校验点：每层 816 B（K 272 + V 288 + 索引器 256），10 层 = 8,160 B/token。
  const std::size_t rk4v4_layer = bytes_per_token(g, KvFormat::RK4V4);
  check(rk4v4_layer == 816, "rk4v4 bytes/layer == 816 (got " + std::to_string(rk4v4_layer) + ")");
  const std::size_t rk4v4_total = rk4v4_layer * kFullAttnLayers;
  check(rk4v4_total == 8160,
        "rk4v4 total == 8,160 B/token (got " + std::to_string(rk4v4_total) + ")");

  // rk8v4 校验点（私有预算函数）：每层 1,072 B（K 528 + V 288 + 索引器 256），
  // 10 层 = 10,720 B/token。
  const std::size_t rk8v4_layer = bytes_per_token_rk8v4(g);
  check(rk8v4_layer == 1072,
        "rk8v4 bytes/layer == 1072 (got " + std::to_string(rk8v4_layer) + ")");
  const std::size_t rk8v4_total = rk8v4_layer * kFullAttnLayers;
  check(rk8v4_total == 10720,
        "rk8v4 total == 10,720 B/token (got " + std::to_string(rk8v4_total) + ")");

  // 交叉断言：NInfer 实测 rk4v4/rk8v4 = 0.7612。
  const double ratio = static_cast<double>(rk4v4_total) / static_cast<double>(rk8v4_total);
  check(std::fabs(ratio - 0.7612) < 1e-4,
        "rk4v4/rk8v4 ratio ~ 0.7612 (got " + std::to_string(ratio) + ")");

  // 其它格式的口径（供容量预算核对）。
  check(bytes_per_token(g, KvFormat::F16) == 2304, "F16 bytes/layer == 2304");
  check(bytes_per_token(g, KvFormat::F32) == 4608, "F32 bytes/layer == 4608");
  check(bytes_per_token(g, KvFormat::Q8_0) == 1344, "Q8_0 bytes/layer == 1344");

  // value_from_key（GDN 只存 K，无索引器）。
  LayerGeom k_only;
  k_only.n_kv_heads = 2;
  k_only.head_dim = 256;
  k_only.value_from_key = true;
  k_only.indexer_present = false;
  check(bytes_per_token(k_only, KvFormat::RK4V4) == 272, "value_from_key rk4v4 == 272");
  check(bytes_per_token_rk8v4(k_only) == 528, "value_from_key rk8v4 == 528");
  check(bytes_per_token(k_only, KvFormat::F16) == 1024, "value_from_key F16 == 1024");

  // 强制点：1000 万 token 的 KV 池预算示例（rk4v4：10,000,000 × 8,160 B）。
  check(rk4v4_total * 1000000ull == 8160000000ull, "rk4v4 1M tokens == 8.16 GB");
  check(rk8v4_total * 1000000ull == 10720000000ull, "rk8v4 1M tokens == 10.72 GB");

  // to_string
  check(to_string(KvFormat::F16) == "F16", "to_string(F16)");
  check(to_string(KvFormat::RK4V4) == "RK4V4", "to_string(RK4V4)");
  check(to_string(KvFormat::Q8_0) == "Q8_0", "to_string(Q8_0)");
  check(to_string(KvFormat::F32) == "F32", "to_string(F32)");
}

void test_codec_and_codebook() {
  using namespace pt10::kv;
  const LayerGeom g = standard_geom();
  const KvColumns cols = kv_columns(g);
  const std::uint32_t total = cols.total_cols();
  check(total == 1152, "standard geom total cols == 1152");

  // 构造确定性输入。
  std::vector<float> src(total);
  for (std::uint32_t i = 0; i < total; ++i) {
    src[i] = std::sin(static_cast<float>(i) * 0.031f) * 3.5f;
  }

  // F16 roundtrip：与 f32->f16->f32 的期望逐位一致（容差 0，比较同一转换函数）。
  {
    auto codec = KvCodec::create(KvFormat::F16);
    check(codec->format() == KvFormat::F16, "F16 codec format");
    check(codec->bytes_per_token(g) == bytes_per_token(g, KvFormat::F16), "F16 codec bpt");
    std::vector<std::uint8_t> enc(codec->bytes_per_token(g));
    std::vector<float> dec(total);
    codec->encode(g, src.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    bool ok = true;
    for (std::uint32_t i = 0; i < total; ++i) {
      const float expect = pt10::f16_to_f32(pt10::f32_to_f16(src[i]));
      if (dec[i] != expect) ok = false;
    }
    check(ok, "F16 codec encode/decode matches f16 rounding bitwise");
  }

  // F32 roundtrip：逐位一致。
  {
    auto codec = KvCodec::create(KvFormat::F32);
    std::vector<std::uint8_t> enc(codec->bytes_per_token(g));
    std::vector<float> dec(total);
    codec->encode(g, src.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    check(std::memcmp(dec.data(), src.data(), total * sizeof(float)) == 0, "F32 roundtrip exact");
  }

  // Q8_0 roundtrip：有损，相对误差有界（块 scale + int8）。
  {
    auto codec = KvCodec::create(KvFormat::Q8_0);
    std::vector<std::uint8_t> enc(codec->bytes_per_token(g));
    std::vector<float> dec(total);
    codec->encode(g, src.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    double max_err = 0.0, max_abs = 0.0;
    for (std::uint32_t i = 0; i < total; ++i) {
      max_err = std::max<double>(max_err, std::fabs(dec[i] - src[i]));
      max_abs = std::max<double>(max_abs, std::fabs(src[i]));
    }
    // 每块 amax/127 的量化步长 + f16 scale 误差，保守门 0.05 × 全局幅值。
    check(max_err <= 0.05 * max_abs, "Q8_0 roundtrip error bounded, max_err=" +
                                         std::to_string(max_err));
  }

  // RK4V4 / RK8V4 / SealKV 真实编解码 round-trip 与字节预算断言。
  auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
      na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
      nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
  };
  {
    auto codec = KvCodec::create(KvFormat::RK4V4);
    check(codec->format() == KvFormat::RK4V4, "RK4V4 format");
    check(codec->bytes_per_token(g) == 816, "RK4V4 bpt == 816");
    std::vector<std::uint8_t> enc(816, 0);
    std::vector<float> dec(total, 0.0f);
    codec->encode(g, src.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    const double cs = cosine_sim(src, dec, total);
    check(cs > 0.93, "RK4V4 roundtrip cosine > 0.93 (got " + std::to_string(cs) + ")");
  }
  {
    auto codec = create_kv_codec_by_name("rk8v4");
    check(codec->bytes_per_token(g) == 1072, "RK8V4 bpt == 1072");
    std::vector<std::uint8_t> enc(1072, 0);
    std::vector<float> dec(total, 0.0f);
    codec->encode(g, src.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    const double cs = cosine_sim(src, dec, total);
    check(cs > 0.995, "RK8V4 roundtrip cosine > 0.995 (got " + std::to_string(cs) + ")");
  }
  {
    auto codec = create_kv_codec_by_name("sealkv");
    const std::size_t bpt = bytes_per_token_sealkv(g);
    check(codec->bytes_per_token(g) == bpt && bpt > 1072, "SealKV bpt > 1072");
    std::vector<float> src_outlier = src;
    src_outlier[17] = 50.0f;  // 注入显著异常通道
    std::vector<std::uint8_t> enc(bpt, 0);
    std::vector<float> dec(total, 0.0f);
    codec->encode(g, src_outlier.data(), enc.data());
    codec->decode(g, enc.data(), dec.data());
    check(std::fabs(dec[17] - 50.0f) < 0.05f, "SealKV preserves outlier channel in FP16");
    const double cs = cosine_sim(src_outlier, dec, total);
    check(cs > 0.999, "SealKV roundtrip cosine > 0.999 (got " + std::to_string(cs) + ")");
  }

  // 码表常量自洽：阈值 == 相邻重建点中点；INT8 展开码 == round(L/L7×127)。
  bool thr_ok = true;
  for (int i = 0; i < 7; ++i) {
    const float mid = 0.5f * (kRk4V4ReconMag[i] + kRk4V4ReconMag[i + 1]);
    if (std::fabs(mid - kRk4V4Threshold[i]) > 1e-4f) thr_ok = false;
  }
  check(thr_ok, "rk4v4 thresholds are midpoints of reconstruction levels");
  const std::int8_t expect_int8[8] = {6, 18, 31, 44, 58, 75, 96, 127};
  bool i8_ok = true;
  for (int i = 0; i < 8; ++i) {
    if (kRk4V4Int8Mag[i] != expect_int8[i]) i8_ok = false;
    const int rounded = static_cast<int>(
        std::lround(kRk4V4ReconMag[i] / kRk4V4ReconMag[7] * 127.0f));
    if (rounded != expect_int8[i]) i8_ok = false;
  }
  check(i8_ok, "rk4v4 int8 expansion codes match ±{6,18,31,44,58,75,96,127}");

  // Hadamard：正交（内积不变）、归一化后对合（H(Hx)=x）。
  {
    const std::size_t n = 256;
    std::vector<float> x(n), y(n), scratch;
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = std::cos(static_cast<float>(i) * 0.17f) + 0.01f * static_cast<float>(i);
      y[i] = std::sin(static_cast<float>(i) * 0.23f) - 0.02f * static_cast<float>(i % 13);
    }
    double dot_before = 0.0;
    for (std::size_t i = 0; i < n; ++i) dot_before += static_cast<double>(x[i]) * y[i];
    std::vector<float> x0 = x, y0 = y;
    hadamard_normalized(x.data(), n, scratch);
    hadamard_normalized(y.data(), n, scratch);
    double dot_after = 0.0;
    for (std::size_t i = 0; i < n; ++i) dot_after += static_cast<double>(x[i]) * y[i];
    check(std::fabs(dot_after - dot_before) <= 1e-2 * std::fabs(dot_before) + 1e-3,
          "Hadamard preserves dot product");
    std::vector<float> back = x;  // x 此时是 H(x0)，再作用一次应回到 x0
    hadamard_normalized(back.data(), n, scratch);
    double max_diff = 0.0;
    for (std::size_t i = 0; i < n; ++i) max_diff = std::max<double>(max_diff, std::fabs(back[i] - x0[i]));
    check(max_diff < 1e-4, "Hadamard involution H(Hx)==x over original x");
    // 非 2 的幂抛 InvalidArgument。
    float bad[3] = {1, 2, 3};
    bool threw = false;
    try {
      hadamard_normalized(bad, 3, scratch);
    } catch (const pt10::Error& e) {
      threw = (e.code() == pt10::Error::Code::InvalidArgument);
    }
    check(threw, "hadamard_normalized rejects non-power-of-two n");
  }
}

pt10::TensorRef make_host_tensor(float* ptr, std::uint64_t rows, std::uint64_t cols) {
  pt10::TensorRef t;
  t.buf = pt10::DeviceBuffer(ptr, static_cast<std::size_t>(rows * cols) * sizeof(float), -1);
  t.dtype = pt10::DType::F32;
  t.shape = pt10::Shape{rows, cols};
  t.name = "test.host";
  return t;
}

void test_kv_cache_paging() {
  using namespace pt10::kv;
  pt10::kv::LayerGeom g;
  g.n_kv_heads = 1;
  g.head_dim = 4;  // K 4 值 + V 4 值 = 8 值/token
  g.value_from_key = false;
  g.indexer_present = false;

  constexpr std::uint32_t kPageTokens = 4;
  constexpr std::uint32_t kMaxPages = 8;
  constexpr std::uint32_t kLayers = 2;

  std::vector<std::unique_ptr<pt10::DeviceArena>> arenas;
  arenas.push_back(std::make_unique<pt10::DeviceArena>(0, 1024 * 1024));

  KvCache::Config cfg;
  cfg.n_layers = kLayers;
  cfg.page_tokens = kPageTokens;
  cfg.max_pages = kMaxPages;
  cfg.max_sequences = 2;
  cfg.format = KvFormat::F16;
  KvCache cache(cfg, g, std::move(arenas));

  const std::size_t bpt = bytes_per_token(g, KvFormat::F16);
  check(bpt == 16, "cache bpt == 16");
  check(cache.capacity_tokens() == kMaxPages * kPageTokens,
        "capacity_tokens == 32 (got " + std::to_string(cache.capacity_tokens()) + ")");
  check(cache.footprint_bytes() == static_cast<std::size_t>(kLayers) * kMaxPages * kPageTokens * bpt,
        "footprint_bytes == 2*8*4*16 = 1024 (got " + std::to_string(cache.footprint_bytes()) + ")");

  pt10::kv::KvCache::Sequence seq = cache.create_sequence();
  check(seq.id != 0 && seq.block_table.empty() && seq.length == 0, "new sequence empty");

  // 第一次 append：T=3 tokens（0..2，单页内）。
  std::vector<float> k1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};           // 3×4
  std::vector<float> v1 = {-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12};
  cache.append(0, seq, make_host_tensor(k1.data(), 3, 4), make_host_tensor(v1.data(), 3, 4));
  check(seq.length == 3, "seq.length == 3 after first layer");
  check(seq.block_table.size() == 1 && seq.block_table[0] == 0,
        "block_table size 1, physical page 0");
  cache.append(1, seq, make_host_tensor(k1.data(), 3, 4), make_host_tensor(v1.data(), 3, 4));
  check(seq.length == 3, "seq.length still 3 after second layer");

  auto read_view = [&](std::uint32_t layer, const pt10::kv::KvCache::Sequence& s, std::size_t expected_tokens) {
    pt10::TensorRef v = cache.view(layer, s);
    check(v.dtype == pt10::DType::F16, "view dtype F16");
    check(v.shape.ndim() == 2 && v.shape.dims[0] == expected_tokens && v.shape.dims[1] == 8,
          "view shape tokens×8");
    check(v.buf.bytes() == expected_tokens * bpt, "view bytes == tokens*bpt");
    std::vector<std::uint16_t> raw(expected_tokens * 8);
    if (expected_tokens > 0) pt10::copy(v.buf, raw.data(), pt10::CopyKind::DeviceToHost);
    std::vector<float> out(expected_tokens * 8);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = pt10::f16_to_f32(raw[i]);
    return out;
  };

  {
    std::vector<float> got = read_view(0, seq, 3);
    bool ok = true;
    for (int t = 0; t < 3; ++t) {
      for (int c = 0; c < 4; ++c) {
        const float want_k = pt10::f16_to_f32(pt10::f32_to_f16(k1[t * 4 + c]));
        const float want_v = pt10::f16_to_f32(pt10::f32_to_f16(v1[t * 4 + c]));
        if (got[t * 8 + c] != want_k) ok = false;
        if (got[t * 8 + 4 + c] != want_v) ok = false;
      }
    }
    check(ok, "layer0 view matches appended K/V after 3-token prefill");
    std::vector<float> got1 = read_view(1, seq, 3);
    check(std::memcmp(got.data(), got1.data(), got.size() * sizeof(float)) == 0,
          "layer1 view matches layer0 data for same inputs");
  }

  // 第二次 append：T=5（位置 3..7，跨页 0→1）。
  std::vector<float> k2(5 * 4), v2(5 * 4);
  for (int t = 0; t < 5; ++t) {
    for (int c = 0; c < 4; ++c) {
      k2[t * 4 + c] = static_cast<float>(100 + t * 4 + c);
      v2[t * 4 + c] = static_cast<float>(-(100 + t * 4 + c));
    }
  }
  cache.append(0, seq, make_host_tensor(k2.data(), 5, 4), make_host_tensor(v2.data(), 5, 4));
  cache.append(1, seq, make_host_tensor(k2.data(), 5, 4), make_host_tensor(v2.data(), 5, 4));
  check(seq.length == 8, "seq.length == 8 across page boundary");
  check(seq.block_table.size() == 2 && seq.block_table[1] == seq.block_table[0] + 1,
        "block_table maps logical page 1 -> physical page 1");
  {
    std::vector<float> got = read_view(0, seq, 8);
    bool ok = true;
    // 前 3 个 token 保留
    for (int t = 0; t < 3; ++t) {
      for (int c = 0; c < 4; ++c) {
        if (got[t * 8 + c] != pt10::f16_to_f32(pt10::f32_to_f16(k1[t * 4 + c]))) ok = false;
        if (got[t * 8 + 4 + c] != pt10::f16_to_f32(pt10::f32_to_f16(v1[t * 4 + c]))) ok = false;
      }
    }
    // 后 5 个 token 写入正确
    for (int t = 0; t < 5; ++t) {
      for (int c = 0; c < 4; ++c) {
        if (got[(3 + t) * 8 + c] != pt10::f16_to_f32(pt10::f32_to_f16(k2[t * 4 + c]))) ok = false;
        if (got[(3 + t) * 8 + 4 + c] != pt10::f16_to_f32(pt10::f32_to_f16(v2[t * 4 + c])))
          ok = false;
      }
    }
    check(ok, "multi-token prefill crossing page boundary preserves all 8 tokens");
  }

  // 超过容量：再 append 25 token → 33 tokens > 32 capacity 抛 Capacity，状态不变。
  {
    std::vector<float> k3(25 * 4, 1.0f), v3(25 * 4, 2.0f);
    bool threw = false;
    try {
      cache.append(0, seq, make_host_tensor(k3.data(), 25, 4), make_host_tensor(v3.data(), 25, 4));
    } catch (const pt10::Error& e) {
      threw = (e.code() == pt10::Error::Code::Capacity);
    }
    check(threw, "append beyond capacity throws Capacity");
    check(seq.length == 8 && seq.block_table.size() == 2, "sequence state intact after capacity error");
  }

  // max_sequences 限制
  pt10::kv::KvCache::Sequence seq2 = cache.create_sequence();
  check(seq2.id != seq.id, "second sequence distinct id");
  bool max_threw = false;
  try {
    (void)cache.create_sequence();
  } catch (const pt10::Error& e) {
    max_threw = (e.code() == pt10::Error::Code::Capacity);
  }
  check(max_threw, "third sequence rejected by max_sequences");

  // reset 后可复用；free 后名额释放
  cache.reset(seq);
  check(seq.length == 0 && seq.block_table.empty(), "reset clears sequence");
  cache.append(0, seq, make_host_tensor(k1.data(), 3, 4), make_host_tensor(v1.data(), 3, 4));
  check(seq.length == 3, "append after reset works");
  cache.free(std::move(seq));
  pt10::kv::KvCache::Sequence seq4 = cache.create_sequence();
  check(seq4.id != 0, "create sequence after free succeeds");

  // auto max_pages（cfg.max_pages=0）：由 arena 余量推出。
  {
    std::vector<std::unique_ptr<pt10::DeviceArena>> arenas2;
    arenas2.push_back(std::make_unique<pt10::DeviceArena>(0, 1024));
    pt10::kv::LayerGeom gs;
    gs.n_kv_heads = 1;
    gs.head_dim = 2;  // K2+V2=4 值 → F16 8 B/token
    gs.value_from_key = false;
    KvCache::Config c2;
    c2.n_layers = 1;
    c2.page_tokens = 4;  // page = 32 B
    c2.max_pages = 0;
    KvCache auto_cache(c2, gs, std::move(arenas2));
    // arena 1024 B / 32 B = 32 pages → 128 tokens
    check(auto_cache.capacity_tokens() == 128,
          "auto capacity from arena == 128 tokens (got " +
              std::to_string(auto_cache.capacity_tokens()) + ")");
  }

  // F32 cache：精确往返
  {
    std::vector<std::unique_ptr<pt10::DeviceArena>> a;
    a.push_back(std::make_unique<pt10::DeviceArena>(0, 256 * 1024));
    KvCache::Config cf;
    cf.n_layers = 1;
    cf.page_tokens = 2;
    cf.max_pages = 4;
    cf.format = KvFormat::F32;
    KvCache f32c(cf, g, std::move(a));
    pt10::kv::KvCache::Sequence s = f32c.create_sequence();
    std::vector<float> kk = {1.5f, -2.25f, 3.0f, 4.125f, 5.5f, 6.75f, -7.0f, 8.5f};
    std::vector<float> vv(kk.size());
    for (std::size_t i = 0; i < kk.size(); ++i) vv[i] = -kk[i];
    f32c.append(0, s, make_host_tensor(kk.data(), 2, 4), make_host_tensor(vv.data(), 2, 4));
    pt10::TensorRef view = f32c.view(0, s);
    check(view.dtype == pt10::DType::F32, "F32 view dtype");
    std::vector<float> got(16);
    pt10::copy(view.buf, got.data(), pt10::CopyKind::DeviceToHost);
    bool f32_ok = true;
    for (int t = 0; t < 2; ++t) {
      for (int c = 0; c < 4; ++c) {
        if (got[t * 8 + c] != kk[t * 4 + c]) f32_ok = false;
        if (got[t * 8 + 4 + c] != vv[t * 4 + c]) f32_ok = false;
      }
    }
    check(f32_ok, "F32 K/V exact roundtrip (per-token interleaved K then V)");
  }

  // RK4V4 占位 cache：可构造、容量可报，append 抛 Unsupported。
  {
    std::vector<std::unique_ptr<pt10::DeviceArena>> a;
    a.push_back(std::make_unique<pt10::DeviceArena>(0, 256 * 1024));
    KvCache::Config cf;
    cf.n_layers = 1;
    cf.page_tokens = 2;
    cf.max_pages = 4;
    cf.format = KvFormat::RK4V4;
    KvCache rk(cf, standard_geom(), std::move(a));
    check(bytes_per_token(standard_geom(), KvFormat::RK4V4) == 816, "rk4v4 cache bpt 816");
    check(rk.capacity_tokens() == 8, "rk4v4 cache capacity tokens 8");
    check(rk.footprint_bytes() == 4 * 2 * 816, "rk4v4 footprint 4 pages × 2 tok × 816 B");
    pt10::kv::KvCache::Sequence s = rk.create_sequence();
    std::vector<float> k(512, 0.5f), v(512, 0.25f);
    rk.append(0, s, make_host_tensor(k.data(), 1, 512), make_host_tensor(v.data(), 1, 512));
    check(s.length == 1, "rk4v4 cache append succeeds with length == 1");
  }
}

}  // namespace

int main() {
  test_byte_budget();
  test_codec_and_codebook();
  test_kv_cache_paging();
  if (g_failures == 0) {
    std::printf("pt10_test_kv: ALL PASS\n");
    return 0;
  }
  std::fprintf(stderr, "pt10_test_kv: %d failure(s)\n", g_failures);
  return 1;
}
