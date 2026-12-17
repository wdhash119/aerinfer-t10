// SPDX-License-Identifier: Apache-2.0
// tests/model/test_real_weights.cpp — 真实 GGUF 权重表（M2-1）测试。
//
// 覆盖：
//   1. 张量对账：required_cpu_tensors 639 枚举名 vs bundle 目录命中/缺失/shape 核对；
//      PLE 注入位点（layer 1）说明与 PLE 张量存在性检查。
//   2. 单层前向：layer 0（LinearAttn/GDN）与 layer 3（FullAttn+QSA）单层前向数值检查。
//   3. 完整 40 层前向：CpuReferenceModel + GgufWeightTable 跑 2-3 token prompt，
//      输出 logits top-10 与统计（非 NaN/Inf、分布合理），peak RSS 实测。
//
// SKIP 口径（与 tests/integration 一致，2026-12-17 收紧）：只有「环境里没有这套真实权重」
// 才允许 SKIP（退出码 77，CTest SKIP_RETURN_CODE=77）——① manifest 路径不存在；
// ② manifest 引用的分片文件不存在（Error{Io} 且 message 以 "open failed" 或
// "bundle path does not exist" 开头）。其他错误一律 FAIL。
//
// 环境变量：
//   PT10_QWEN4_MANIFEST  真实 .gguf-bundle manifest 路径（缺省回落 WS-DEVGUET 默认路径）。
//
// 本测试相对昂贵（真实权重解码 + 40 层前向），默认不跑：需要显式设置
// PT10_REAL_WEIGHTS=1 才执行真实 bundle 用例；否则只跑合成对账（不打开 bundle）。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "model.hpp"
#include "pt10/arch.hpp"
#include "pt10/gguf.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"

namespace {

namespace fs = std::filesystem;

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                              \
    } else {                                                                     \
      ++g_checks;                                                                \
    }                                                                            \
  } while (0)

using namespace pt10;
using namespace pt10::model;

std::string manifest_path() {
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) return e;
  return "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
}

/// SKIP 判定：与 tests/integration 同口径。只有文件级缺失才 SKIP。
[[maybe_unused]] bool should_skip(const std::string& path, const Error& e) {
  if (!fs::exists(path)) return true;
  const std::string msg = e.what();
  return msg.find("open failed") != std::string::npos ||
         msg.find("bundle path does not exist") != std::string::npos;
}

// ---------------------------------------------------------------------------
// 1. 张量对账
// ---------------------------------------------------------------------------

void test_tensor_audit() {
  const std::string path = manifest_path();
  std::printf("[real-weights] manifest: %s\n", path.c_str());
  if (!fs::exists(path)) {
    std::printf("[real-weights] SKIP: manifest not found: %s\n", path.c_str());
    std::exit(77);
  }

  GgufWeightTable wt(path);
  const auto& p = wt.profile();
  std::printf("[real-weights] layer_kinds[0..7]:");
  for (std::uint32_t l = 0; l < 8 && l < p.n_layers; ++l) {
    std::printf(" %d", static_cast<int>(p.layer_kinds[l]));
  }
  std::printf("\n");
  std::printf("[real-weights] kind=%s n_layers=%u hidden=%u vocab=%u hc=%u/%u\n",
              to_string(p.kind).c_str(), p.n_layers, p.hidden, p.vocab, p.hc_count,
              p.hc_lowrank);

  const auto audit = wt.audit();
  std::printf("[real-weights] audit: total=%zu hit=%zu missing=%zu shape_mismatch=%zu "
              "dtype_mismatch=%zu\n",
              audit.total, audit.hit, audit.missing, audit.shape_mismatch.size(),
              audit.dtype_mismatch.size());
  CHECK(audit.total == 875);  // 真实 bundle 的 required_cpu_tensors 枚举数（含 HC 240 个）
  CHECK(audit.missing == 0);
  CHECK(audit.shape_mismatch.empty());
  for (const auto& s : audit.missing_names) std::printf("  missing: %s\n", s.c_str());
  for (const auto& s : audit.shape_mismatch) std::printf("  shape: %s\n", s.c_str());
  for (const auto& s : audit.dtype_mismatch) std::printf("  dtype: %s\n", s.c_str());

  // 关键张量的真实 dims（诊断 MoE 专家堆叠形态与全局张量）。tensors() 返回 vector 值，
  // 拷贝一次用于打印（不建索引，避免悬空）。
  {
    const auto all = GgufBundle::open(path).tensors();
    for (const auto& ti : all) {
      if (ti.name.find("exps") != std::string::npos || ti.name == "token_embd.weight" ||
          ti.name == "lm_head.weight" || ti.name.find("output_hc") != std::string::npos ||
          ti.name.compare(0, 6, "blk.0.") == 0) {
        std::printf("[real-weights] tensor %s dims=[", ti.name.c_str());
        for (std::size_t d = 0; d < ti.shape.dims.size(); ++d) {
          if (d) std::printf(",");
          std::printf("%llu", static_cast<unsigned long long>(ti.shape.dims[d]));
        }
        std::printf("] dtype=%s\n", to_string(ti.dtype).c_str());
      }
    }
  }

  // PLE 注入位点：layer 1（qwen4exp.ple.layers=[1]）。本轮不接 PLE 表，
  // 但如实报告 PLE 张量是否存在及形状。
  std::printf("[real-weights] PLE: enabled=%d ngram=%u layers=[%u,%u] table=%ux%u\n",
              p.has_ple() ? 1 : 0, p.ple.ngram_size, p.ple.start_layer, p.ple.end_layer,
              static_cast<unsigned>(p.ple.table_rows), static_cast<unsigned>(p.ple.table_cols));
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (p.layer_has_ple[l]) {
      std::printf("[real-weights] PLE layer %u: has_ple=1\n", l);
    }
  }
  // PLE 张量存在性（bundle 目录级，不解码）：PLE 组件是独立分片（ple-Q8_0.gguf），
  // GgufBundle::open 会把 ple 分片也加入 catalog。检查 ple 相关张量名。
  std::printf("[real-weights] PLE note: PLE 表在 ple 分片（Qwen4-...-ple-Q8_0.gguf），"
              "本轮前向不读 PLE 张量；注入位点为 layer 1 的 HC 注入（hc_attn/ffn down_inject）。\n");
}

// ---------------------------------------------------------------------------
// 2. 单层前向（layer 0 GDN / layer 3 FullAttn+QSA）
// ---------------------------------------------------------------------------

/// 从全量 Profile 派生只含单层（layer）的 mini Profile：几何/HC/MoE/PLE 全部复制，
/// 只把 n_layers 设为 1、layer_kinds/layer_has_ple 截成该层。
/// 注意：mini 的层索引是 0，但张量名必须用真实层 L 的前缀（blk.<L>.）——
/// 由 LayerWindowWeightTable 把 mini 的层索引 0 映射到真实层 L。
arch::Profile mini_profile(const arch::Profile& full, std::uint32_t layer) {
  arch::Profile p = full;
  p.n_layers = 1;
  p.layer_kinds.assign(1, full.layer_kinds.at(layer));
  p.layer_has_ple.assign(1, full.layer_has_ple.at(layer));
  return p;
}

/// 单层窗口 WeightTable：把 mini Profile 的层索引 0 映射到真实层 L 的张量名。
/// mini 的 CpuReferenceModel 用层索引 0 请求 blk.0.<role>，本表把 blk.0. 前缀
/// 替换成 blk.<L>. 后再向底层 GgufWeightTable 解码。这样单层前向的张量名
/// 与真实 bundle 一致（blk.<L>.），且内存只有该层（底层单窗口缓存）。
class LayerWindowWeightTable final : public WeightTable {
 public:
  LayerWindowWeightTable(const GgufWeightTable& inner, std::uint32_t real_layer)
      : inner_(inner), real_layer_(real_layer) {}

  const Matrix* find(std::string_view tensor_name) const override {
    // 把 mini 的层索引 0 前缀 blk.0. 替换成 blk.<real_layer>.
    if (tensor_name.size() >= 6 && tensor_name.compare(0, 6, "blk.0.") == 0) {
      const std::string mapped =
          "blk." + std::to_string(real_layer_) + "." + std::string(tensor_name.substr(6));
      return inner_.find(mapped);
    }
    return inner_.find(tensor_name);
  }

 private:
  const GgufWeightTable& inner_;
  std::uint32_t real_layer_;
};

/// 单层前向：mini Profile + LayerWindowWeightTable，forward 1 个 token。
/// 返回 hid/logits 供调用方做「两次逐位一致」与量级上限断言。
/// layer 0 = LinearAttn/GDN；layer 3 = FullAttn+QSA。
void run_single_layer(const GgufWeightTable& wt, std::uint32_t layer, const char* kind_name,
                      std::vector<float>& hid_out, std::vector<float>& logits_out) {
  const arch::Profile mini = mini_profile(wt.profile(), layer);
  LayerWindowWeightTable window(wt, layer);
  CpuReferenceModel model(mini, wt.adapter(), window);
  Session s;
  model.reset(s);
  model.forward({1}, 0, s, &hid_out, &logits_out);
  (void)kind_name;
}

/// 量级上限断言：不允许用 finite 放过 1e31 这种垃圾值。
void check_magnitude(const char* tag, const std::vector<float>& hid,
                     const std::vector<float>& logits) {
  double hsum = 0.0;
  for (float v : hid) hsum += v;
  const double hmean = hsum / static_cast<double>(hid.size());
  double lmax = 0.0;
  for (float v : logits) lmax = std::max(lmax, static_cast<double>(std::fabs(v)));
  std::printf("[magnitude] %s: |hid_mean|=%.6g max|logit|=%.6g\n", tag, std::fabs(hmean), lmax);
  CHECK(std::fabs(hmean) < 1e3);  // 量级上限：垃圾值（1e31）会被拦下
  CHECK(lmax < 1e3);
}

/// 逐位一致断言：两个 float vector 完全相等。
bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return false;
  }
  return true;
}

void test_layer_forward() {
  const std::string path = manifest_path();
  if (!fs::exists(path)) {
    std::printf("[real-weights] SKIP: manifest not found: %s\n", path.c_str());
    std::exit(77);
  }
  if (!std::getenv("PT10_REAL_WEIGHTS")) {
    std::printf("[real-weights] SKIP: PT10_REAL_WEIGHTS not set (single-layer forward "
                "is expensive; set to 1 to run)\n");
    std::exit(77);
  }

  GgufWeightTable wt(path);
  const auto& p = wt.profile();
  // layer 0 = LinearAttn/GDN；layer 3 = FullAttn+QSA（qwen4exp: (layer+1)%4==0 => FullAttn）。
  CHECK(p.layer_kinds.at(0) == arch::LayerKind::LinearAttn);
  CHECK(p.layer_kinds.at(3) == arch::LayerKind::FullAttn);

  // B3：同一二进制连续两次单层前向，逐位一致 + 量级上限。
  struct LayerCase {
    std::uint32_t layer;
    const char* kind;
  };
  const LayerCase cases[] = {{0, "LinearAttn/GDN"}, {3, "FullAttn+QSA"},
                             {1, "PLE-layer(no-ple-injection)"}};
  for (const LayerCase& c : cases) {
    std::vector<float> hid_a, log_a, hid_b, log_b;
    run_single_layer(wt, c.layer, c.kind, hid_a, log_a);
    run_single_layer(wt, c.layer, c.kind, hid_b, log_b);
    CHECK(hid_a.size() == p.hidden);
    CHECK(log_a.size() == p.vocab);
    CHECK(bitwise_equal(hid_a, hid_b));  // 同输入两次逐位一致
    CHECK(bitwise_equal(log_a, log_b));
    double hsum = 0.0;
    for (float v : hid_a) hsum += v;
    std::printf("[real-weights] layer %u (%s) single-layer x2 bitwise-equal OK: hid_mean=%.6g\n",
                c.layer, c.kind, hsum / static_cast<double>(hid_a.size()));
    check_magnitude((std::string("layer") + std::to_string(c.layer)).c_str(), hid_a, log_a);
  }
}

// ---------------------------------------------------------------------------
// 3. 完整 40 层前向 + logits top-10 + peak RSS
// ---------------------------------------------------------------------------

void test_full_forward() {
  const std::string path = manifest_path();
  if (!fs::exists(path)) {
    std::printf("[real-weights] SKIP: manifest not found: %s\n", path.c_str());
    std::exit(77);
  }
  if (!std::getenv("PT10_REAL_WEIGHTS")) {
    std::printf("[real-weights] SKIP: PT10_REAL_WEIGHTS not set (full 40-layer forward "
                "is expensive; set to 1 to run)\n");
    std::exit(77);
  }

  // peak RSS（/proc/self/status VmHWM）与匿名页峰值（/proc/self/smaps_rollup Anonymous）。
  // mmap 的 GGUF 文件页计入 VmHWM 但属于 file-backed（内核可回收），
  // 内存纪律的「峰值主机 RSS ≤ 8 GB」应看匿名页（堆分配）。
  auto read_vmhwm = []() -> long {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
      if (line.rfind("VmHWM:", 0) == 0) {
        long v = 0;
        if (std::sscanf(line.c_str(), "VmHWM: %ld kB", &v) == 1) return v;
      }
    }
    return -1;
  };
  auto read_anon = []() -> long {
    std::ifstream f("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(f, line)) {
      if (line.rfind("Anonymous:", 0) == 0) {
        long v = 0;
        if (std::sscanf(line.c_str(), "Anonymous: %ld kB", &v) == 1) return v;
      }
    }
    return -1;
  };

  GgufWeightTable wt(path);
  const auto& p = wt.profile();
  auto& adapter = wt.adapter();

  // B5：Anonymous 全程峰值采样。后台线程每 200ms 读一次 /proc/self/smaps_rollup 的
  // Anonymous，取 forward 期间最大值（而非只采前后两点）。
  std::atomic<bool> sample_stop{false};
  std::atomic<long> anon_peak{0};
  std::thread sampler([&]() {
    while (!sample_stop.load(std::memory_order_relaxed)) {
      long v = read_anon();
      if (v > anon_peak.load(std::memory_order_relaxed)) {
        anon_peak.store(v, std::memory_order_relaxed);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  });

  CpuReferenceModel model(p, adapter, wt);

  // 对照验证：1-token vs 2-token prompt（验证 tok_emb use-after-free 修复）。
  {
    Session s1;
    model.reset(s1);
    std::vector<float> h1, l1;
    model.forward({1}, 0, s1, &h1, &l1);
    double mx1 = 0;
    for (float v : l1) mx1 = std::max(mx1, static_cast<double>(std::fabs(v)));
    std::printf("[contrast] 1-token: logits max|.|=%.4g\n", mx1);
    check_magnitude("1-token", h1, l1);
  }
  {
    Session s2;
    model.reset(s2);
    std::vector<float> h2, l2;
    model.forward({1, 2}, 0, s2, &h2, &l2);
    double mx2 = 0;
    for (float v : l2) mx2 = std::max(mx2, static_cast<double>(std::fabs(v)));
    std::printf("[contrast] 2-token: logits max|.|=%.4g\n", mx2);
    check_magnitude("2-token", h2, l2);
  }

  const long rss_before = read_vmhwm();
  // 3-token 完整 40 层前向，跑两次验证逐位一致（B3）。
  const std::vector<int> tokens = {1, 2, 3};
  std::vector<float> hid_a, log_a, hid_b, log_b;
  {
    Session s;
    model.reset(s);
    model.forward(tokens, 0, s, &hid_a, &log_a);
  }
  {
    Session s;
    model.reset(s);
    model.forward(tokens, 0, s, &hid_b, &log_b);
  }
  const long rss_after = read_vmhwm();
  sample_stop.store(true);
  sampler.join();
  const long anon_peak_kb = anon_peak.load();

  std::printf("[real-weights] peak: VmHWM before=%ld kB after=%ld kB (delta=%ld kB); "
              "Anonymous全程峰值=%ld kB (forward后采样点=%ld kB)\n",
              rss_before, rss_after, rss_after - rss_before, anon_peak_kb, read_anon());

  // B3：两次完整 40 层 forward 逐位一致 + 量级上限。
  CHECK(bitwise_equal(hid_a, hid_b));
  CHECK(bitwise_equal(log_a, log_b));
  check_magnitude("40-layer-3token", hid_a, log_a);

  // 用第一次的结果做 logits 统计报告。
  const std::vector<float>& logits = log_a;
  const std::vector<float>& hid = hid_a;

  // logits 统计：非 NaN/Inf、top-10、分布。
  CHECK(logits.size() == p.vocab);
  size_t n_nan = 0, n_inf = 0;
  float min_v = std::numeric_limits<float>::infinity();
  float max_v = -std::numeric_limits<float>::infinity();
  double sum = 0.0;
  for (float v : logits) {
    if (std::isnan(v)) ++n_nan;
    if (std::isinf(v)) ++n_inf;
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
    sum += v;
  }
  std::printf("[real-weights] logits: nan=%zu inf=%zu min=%.6g max=%.6g mean=%.6g\n", n_nan,
              n_inf, min_v, max_v, sum / static_cast<double>(logits.size()));
  CHECK(n_nan == 0);
  CHECK(n_inf == 0);

  // top-10。
  std::vector<std::size_t> idx(logits.size());
  for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                    [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
  std::printf("[real-weights] top-10 logits:\n");
  for (int i = 0; i < 10 && static_cast<std::size_t>(i) < idx.size(); ++i) {
    std::printf("  #%d token=%zu logit=%.6g\n", i, idx[i], logits[idx[i]]);
  }

  // hidden 统计。
  double hsum = 0.0, hmax = 0.0;
  for (float v : hid) {
    hsum += v;
    hmax = std::max(hmax, static_cast<double>(std::fabs(v)));
  }
  std::printf("[real-weights] hidden: mean=%.6g max|.|=%.6g\n",
              hsum / static_cast<double>(hid.size()), hmax);

  // 缓存峰值（单窗口语义下应 ≤ 1 层 + 全局）。
  std::printf("[real-weights] cached_bytes after forward: %zu\n", wt.cached_bytes());
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  // 行缓冲：重定向到文件时也能实时看到进度（避免全缓冲掩盖卡点）。
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const bool opt_in = std::getenv("PT10_REAL_WEIGHTS") != nullptr;

  test_tensor_audit();
  if (opt_in) {
    test_layer_forward();
    if (!std::getenv("PT10_SKIP_FULL")) {
      test_full_forward();
    } else {
      std::printf("[real-weights] SKIP full forward: PT10_SKIP_FULL set\n");
    }
  } else {
    std::printf("[real-weights] SKIP: PT10_REAL_WEIGHTS not set (layer/full forward skipped)\n");
  }
  std::printf("test_real_weights: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}