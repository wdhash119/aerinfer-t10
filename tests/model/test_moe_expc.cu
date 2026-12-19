// SPDX-License-Identifier: Apache-2.0
// tests/model/test_moe_expc.cu — M11-5 专家热池：decode 异步上传 + prefill bypass 只读热池命中。
//
// 覆盖：
//   1) decode moe_step 异步专家上传 vs 旧同步路径（PT10_MOE_DECODE_ASYNC=1/0）逐位对拍：
//      hidden/logits/状态逐位相等，expert cache 计数（hits/misses/bytes_saved/fallbacks）一致；
//      覆盖默认缓存与预算=0（lpool fallback）两条上传路径。
//   2) prefill bypass（ntok>=512）只读热池命中：先用非 bypass 调用预热 expert cache，再做
//      bypass 大 prefill —— 命中命中数/bytes_saved 上升、entry_bytes/entry_count/evictions
//      不变（不插入/不驱逐）、未命中仍 fallback 上传；输出与冷表 bypass 与旧逐 token 路径
//      逐位一致；bypass 后 pin 正确释放（随后小预算仍可驱逐旧条目）。
//   3) 可选真实 bundle 冷/热 benchmark（PT10_MOE_EXPC_REAL=1 + PT10_REAL_WEIGHTS=1）：
//      冷池 one-shot；或先预热（decode repeat / 短非 bypass prefill）再 one-shot，核四 dump sha256。

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "pt10/arch.hpp"
#include "pt10/types.hpp"

#include "gpu_dev.hpp"
#include "gpu_model.hpp"
#include "model.hpp"
#include "real_weights.hpp"

using namespace pt10;
using namespace pt10::model;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                          \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                             \
      std::printf(__VA_ARGS__);                                                    \
      std::printf("\n");                                                           \
      std::fflush(stdout);                                                         \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

struct EnvVarState {
  std::string name;
  bool had = false;
  std::string value;
};

class EnvGuard {
 public:
  EnvGuard() = default;
  ~EnvGuard() {
    for (auto it = vars_.rbegin(); it != vars_.rend(); ++it) {
      if (it->had) {
        setenv(it->name.c_str(), it->value.c_str(), 1);
      } else {
        unsetenv(it->name.c_str());
      }
    }
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;
  void save(const std::string& name) {
    for (const auto& v : vars_) {
      if (v.name == name) return;
    }
    EnvVarState s;
    s.name = name;
    if (const char* e = std::getenv(name.c_str())) {
      s.had = true;
      s.value = e;
    }
    vars_.push_back(std::move(s));
  }
  void set(const char* name, const std::string& value) {
    save(name);
    setenv(name, value.c_str(), 1);
  }
  void unset(const char* name) {
    save(name);
    unsetenv(name);
  }

 private:
  std::vector<EnvVarState> vars_;
};

bool env_flag_on(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

int parse_int_env(const char* name, int def) {
  const char* e = std::getenv(name);
  return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  return m;
}

void init_synth_state(const arch::Profile& p, const GpuModelGeom& g, GpuModelState& st) {
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign(static_cast<std::size_t>(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign(static_cast<std::size_t>(g.gdn_v_heads) * g.gdn_hd_v * g.gdn_hd_k,
                           0.0f);
    }
  }
}

double synth_state_diff(const arch::Profile& p, const GpuModelGeom& g, const GpuModelState& a,
                        const GpuModelState& b) {
  double m = 0.0;
  auto upd = [&](const std::vector<float>& x, const std::vector<float>& y) {
    if (x.size() != y.size()) {
      m = 1e30;
      return;
    }
    m = std::max(m, max_abs_diff(x, y));
  };
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_full[l]) {
      upd(a.full[l].keys, b.full[l].keys);
      upd(a.full[l].values, b.full[l].values);
      upd(a.full[l].indexer_keys, b.full[l].indexer_keys);
    } else {
      upd(a.gdn[l].conv_hist, b.gdn[l].conv_hist);
      upd(a.gdn[l].ssm, b.gdn[l].ssm);
    }
  }
  return m;
}

std::vector<int> pattern_tokens(std::size_t n, std::uint32_t vocab, std::uint32_t mul,
                                std::uint32_t add) {
  std::vector<int> t(n);
  for (std::size_t i = 0; i < n; ++i) {
    t[i] = static_cast<int>((i * mul + add) % vocab);
  }
  return t;
}

// ---------------------------------------------------------------------------
// 1) decode 异步 vs 同步逐位对拍
// ---------------------------------------------------------------------------
struct DecRun {
  std::vector<float> hidden, logits;
  GpuModelState st;
};

DecRun run_decode_seq(const arch::Profile& p, const GpuModelGeom& g, const WeightTable& w,
                      bool cached_tt) {
  (void)cached_tt;
  DecRun r;
  init_synth_state(p, g, r.st);
  const std::vector<int> seq = {1, 2, 3, 1, 5};
  for (int tok : seq) {
    gpu_forward_hc(g, p, w, {tok}, r.st, &r.hidden, &r.logits);
  }
  return r;
}

void test_decode_async_parity() {
  std::printf("[moe-expc] decode 异步专家上传 vs 同步逐位对拍\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) {
    std::printf("[moe-expc] SKIP: 合成 Profile 无 HC\n");
    return;
  }
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_MOE_DECODE_ASYNC");
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  // 单 token 走 moe_step；强制非批处理避免 auto 阈值干扰。
  env.set("PT10_GPU_MOE_BATCH", "0");
  env.unset("PT10_GPU_EXPERT_CACHE_MB");

  // 两张内容相同但对象不同的表：key 含表指针 → 两边都从冷缓存开始，避免互相命中。
  SyntheticWeights w_ref(211, p, *adapter);
  SyntheticWeights w_cand(211, p, *adapter);

  env.set("PT10_MOE_DECODE_ASYNC", "0");
  gpu_expert_cache_reset_stats();
  const DecRun ref = run_decode_seq(p, g, w_ref, true);
  const GpuExpertCacheInfo ref_info = gpu_expert_cache_info();

  env.set("PT10_MOE_DECODE_ASYNC", "1");
  gpu_expert_cache_reset_stats();
  const DecRun cand = run_decode_seq(p, g, w_cand, true);
  const GpuExpertCacheInfo cand_info = gpu_expert_cache_info();

  const double dl = max_abs_diff(ref.logits, cand.logits);
  const double dh = max_abs_diff(ref.hidden, cand.hidden);
  const double ds = synth_state_diff(p, g, ref.st, cand.st);
  std::printf("[moe-expc] decode async(0/1): diff logits=%.3e hidden=%.3e state=%.3e | "
              "sync(cache h=%zu m=%zu saved=%zu fb=%zu) async(cache h=%zu m=%zu saved=%zu "
              "fb=%zu)\n",
              dl, dh, ds, ref_info.hits, ref_info.misses, ref_info.bytes_saved,
              ref_info.fallbacks, cand_info.hits, cand_info.misses, cand_info.bytes_saved,
              cand_info.fallbacks);
  CHECK(dl == 0.0 && dh == 0.0 && ds == 0.0,
        "decode async vs sync diverge: logits=%.3e hidden=%.3e state=%.3e", dl, dh, ds);
  CHECK(ref_info.hits == cand_info.hits && ref_info.misses == cand_info.misses &&
            ref_info.bytes_saved == cand_info.bytes_saved &&
            ref_info.fallbacks == cand_info.fallbacks,
        "decode async cache stats differ: sync h=%zu m=%zu s=%zu fb=%zu vs async h=%zu m=%zu "
        "s=%zu fb=%zu",
        ref_info.hits, ref_info.misses, ref_info.bytes_saved, ref_info.fallbacks, cand_info.hits,
        cand_info.misses, cand_info.bytes_saved, cand_info.fallbacks);
  CHECK(cand_info.misses > 0, "decode cache produced no misses (%zu)", cand_info.misses);

  // 预算=0（lpool fallback 上传路径）下同样逐位一致。
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0");
  env.set("PT10_MOE_DECODE_ASYNC", "0");
  gpu_expert_cache_reset_stats();
  const DecRun ref0 = run_decode_seq(p, g, w_ref, false);
  const GpuExpertCacheInfo ref0_info = gpu_expert_cache_info();
  env.set("PT10_MOE_DECODE_ASYNC", "1");
  gpu_expert_cache_reset_stats();
  const DecRun cand0 = run_decode_seq(p, g, w_ref, false);
  const GpuExpertCacheInfo cand0_info = gpu_expert_cache_info();
  const double dl0 = max_abs_diff(ref0.logits, cand0.logits);
  const double dh0 = max_abs_diff(ref0.hidden, cand0.hidden);
  const double ds0 = synth_state_diff(p, g, ref0.st, cand0.st);
  std::printf("[moe-expc] decode async(0/1) fallback(budget=0): diff logits=%.3e hidden=%.3e "
              "state=%.3e | sync(h=%zu m=%zu fb=%zu) async(h=%zu m=%zu fb=%zu)\n",
              dl0, dh0, ds0, ref0_info.hits, ref0_info.misses, ref0_info.fallbacks,
              cand0_info.hits, cand0_info.misses, cand0_info.fallbacks);
  CHECK(dl0 == 0.0 && dh0 == 0.0 && ds0 == 0.0,
        "decode async vs sync (fallback) diverge: logits=%.3e hidden=%.3e state=%.3e", dl0, dh0,
        ds0);
  CHECK(cand0_info.fallbacks > 0 && cand0_info.fallbacks == ref0_info.fallbacks &&
            cand0_info.hits == 0 && ref0_info.hits == 0,
        "decode fallback stats differ: sync fb=%zu async fb=%zu hits=%zu/%zu",
        ref0_info.fallbacks, cand0_info.fallbacks, ref0_info.hits, cand0_info.hits);
  env.unset("PT10_GPU_EXPERT_CACHE_MB");  // 恢复给下一测试用 EnvGuard 原值
}

// ---------------------------------------------------------------------------
// 2) bypass 只读热池命中
// ---------------------------------------------------------------------------
void test_bypass_readonly_hit() {
  std::printf("[moe-expc] prefill bypass 只读热池命中/统计/缓存安全\n");
  arch::Profile p = default_synthetic_profile(arch::ModelKind::Qwen4ExpMoE);
  p.hc_count = 4;
  p.hc_lowrank = p.hidden / 8;
  if (!p.has_hc()) return;
  const GpuModelGeom g = gpu_model_geom(p);
  auto adapter = arch::create_adapter(p.kind);
  std::uint32_t moe_layers = 0;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (g.layer_moe[l]) ++moe_layers;
  }
  EnvGuard env;
  env.save("PT10_GPU_MOE_BATCH");
  env.save("PT10_MOE_DECODE_ASYNC");
  env.save("PT10_GPU_EXPERT_CACHE_MB");
  env.unset("PT10_GPU_MOE_BATCH");  // auto：ntok>=8 批处理，ntok>=512 触发 bypass
  env.unset("PT10_MOE_DECODE_ASYNC");
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0.5");  // 512 KiB：可容纳 120 个 2048B 切片

  SyntheticWeights w_warm(301, p, *adapter);
  SyntheticWeights w_cold(301, p, *adapter);  // 同内容不同表对象 → bypass 冷缓存对照

  // (a) 非 bypass 预热：ntok=64 (<512)。每层去重后最多 10 专家 ×3 切片 = 120 条。
  const std::vector<int> warm_toks = pattern_tokens(64, p.vocab, 13, 7);
  gpu_expert_cache_reset_stats();
  const GpuExpertCacheInfo i0 = gpu_expert_cache_info();
  {
    GpuModelState st;
    init_synth_state(p, g, st);
    gpu_forward_hc(g, p, w_warm, warm_toks, st, nullptr, nullptr);
  }
  GpuExpertCacheInfo i1 = gpu_expert_cache_info();
  (void)i1;
  // 再跑一轮不同 token，确保全部 expert 都被选中并缓存（每层去重后 slices 全命中）。
  for (int attempt = 0; attempt < 4; ++attempt) {
    const std::vector<int> toks = pattern_tokens(64, p.vocab, 7 + 2 * attempt, 3 + attempt);
    GpuModelState st;
    init_synth_state(p, g, st);
    gpu_forward_hc(g, p, w_warm, toks, st, nullptr, nullptr);
  }
  const GpuExpertCacheInfo i1b = gpu_expert_cache_info();
  // 旧测试条目可能在设预算时被逐出，entry_count 差值不可靠；预热新增缓存条目数用
  // 非 fallback 的 miss 计数（每次 miss 插入一条；本预算 0.5 MiB 下 120 条可全容纳）。
  const std::size_t cached_entries =
      (i1b.misses - i0.misses) - (i1b.fallbacks - i0.fallbacks);
  const std::size_t cached_bytes = i1b.entry_bytes;
  std::printf("[moe-expc] warm(non-bypass): new cached=%zu entry_bytes=%zu "
              "(miss_add=%zu hits_add=%zu fallbacks_add=%zu)\n",
              cached_entries, cached_bytes, i1b.misses - i0.misses, i1b.hits - i0.hits,
              i1b.fallbacks - i0.fallbacks);
  CHECK(cached_entries > 0 && cached_bytes == cached_entries * 2048,
        "warm cache unexpected: entries=%zu bytes=%zu", cached_entries, cached_bytes);

  // (b) bypass 大 prefill（ntok=512）：热表应只读命中，冷表全 miss fallback。
  const std::vector<int> big_toks = pattern_tokens(512, p.vocab, 13, 7);
  GpuModelState st_warm, st_cold, st_legacy;
  init_synth_state(p, g, st_warm);
  init_synth_state(p, g, st_cold);
  init_synth_state(p, g, st_legacy);
  std::vector<float> h_warm, l_warm, h_cold, l_cold;
  const GpuExpertCacheInfo b0 = gpu_expert_cache_info();
  gpu_forward_hc(g, p, w_warm, big_toks, st_warm, &h_warm, &l_warm);
  const GpuExpertCacheInfo b1 = gpu_expert_cache_info();
  gpu_forward_hc(g, p, w_cold, big_toks, st_cold, &h_cold, &l_cold);
  const GpuExpertCacheInfo b2 = gpu_expert_cache_info();
  const std::size_t warm_hits = b1.hits - b0.hits;
  const std::size_t warm_miss = b1.misses - b0.misses;
  const std::size_t warm_saved = b1.bytes_saved - b0.bytes_saved;
  const std::size_t warm_fb = b1.fallbacks - b0.fallbacks;
  const std::size_t warm_ev = b1.evictions - b0.evictions;
  const std::size_t cold_hits = b2.hits - b1.hits;
  const std::size_t cold_fb = b2.fallbacks - b1.fallbacks;
  const std::size_t cold_saved = b2.bytes_saved - b1.bytes_saved;
  std::printf("[moe-expc] bypass(hit): hits=+%zu misses=+%zu saved=+%zu fb=+%zu evict=+%zu "
              "entry_bytes %zu->%zu entry_count %zu->%zu\n",
              warm_hits, warm_miss, warm_saved, warm_fb, warm_ev, b0.entry_bytes, b1.entry_bytes,
              b0.entry_count, b1.entry_count);
  std::printf("[moe-expc] bypass(cold): hits=+%zu saved=+%zu fb=+%zu\n", cold_hits, cold_saved,
              cold_fb);
  CHECK(warm_hits > 0, "bypass read-only warm table had no hits");
  CHECK(warm_saved == warm_hits * 2048, "bypass bytes_saved=%zu != hits=%zu * 2048", warm_saved,
        warm_hits);
  // 512 token 覆盖全部 10 个专家 → bypass 命中数 = 预热缓存条目数。
  CHECK(warm_hits == cached_entries,
        "bypass hits=%zu != cached entries=%zu (all experts expected selected)", warm_hits,
        cached_entries);
  // 512 token 覆盖全部 10 专家 → 预热缓存的 120 切片全部命中，无 miss/fallback。
  CHECK(warm_miss == 0 && warm_fb == 0, "bypass warm miss/fb: miss=%zu fb=%zu", warm_miss,
        warm_fb);
  CHECK(warm_ev == 0, "bypass must not evict: evictions=+%zu", warm_ev);
  CHECK(b1.entry_bytes == b0.entry_bytes && b1.entry_count == b0.entry_count,
        "bypass modified cache membership: bytes %zu->%zu count %zu->%zu", b0.entry_bytes,
        b1.entry_bytes, b0.entry_count, b1.entry_count);
  CHECK(cold_hits == 0 && cold_saved == 0 && cold_fb > 0,
        "bypass cold table should miss: hits=%zu saved=%zu fb=%zu", cold_hits, cold_saved,
        cold_fb);
  const double bl = max_abs_diff(l_warm, l_cold), bh = max_abs_diff(h_warm, h_cold);
  CHECK(bl == 0.0 && bh == 0.0, "bypass hit vs cold diverge: logits=%.3e hidden=%.3e", bl, bh);

  // (c) 旧逐 token 路径（batch=0）同 token 序列对拍。
  env.set("PT10_GPU_MOE_BATCH", "0");
  std::vector<float> h_leg, l_leg;
  gpu_forward_hc(g, p, w_cold, big_toks, st_legacy, &h_leg, &l_leg);
  env.unset("PT10_GPU_MOE_BATCH");
  const double ll = max_abs_diff(l_leg, l_warm), lh = max_abs_diff(h_leg, h_warm);
  std::printf("[moe-expc] bypass vs legacy(non-batch) {{512}}: diff logits=%.3e hidden=%.3e\n", ll,
              lh);
  CHECK(ll == 0.0 && lh == 0.0, "bypass vs legacy diverge: logits=%.3e hidden=%.3e", ll, lh);

  // (d) pin 安全：bypass 命中 pin 的条目在调用结束应已 unpin；把预算降到 0.05MiB 后
  //     新调用触发 LRU 驱逐旧条目（若 pin 泄漏则旧条目不可驱逐）。
  env.set("PT10_GPU_EXPERT_CACHE_MB", "0.05");
  const GpuExpertCacheInfo e0 = gpu_expert_cache_info();
  SyntheticWeights w_new(307, p, *adapter);
  {
    GpuModelState st;
    init_synth_state(p, g, st);
    gpu_forward_hc(g, p, w_new, warm_toks, st, nullptr, nullptr);
  }
  const GpuExpertCacheInfo e1 = gpu_expert_cache_info();
  const std::size_t ev = e1.evictions - e0.evictions;
  std::printf("[moe-expc] pin release/eviction: evictions=+%zu slab=%zu budget=%zu\n", ev,
              e1.slab_bytes, e1.budget_bytes);
  CHECK(ev > 0, "old entries were not evictable after bypass pins (evictions=+%zu)", ev);
  CHECK(e1.slab_bytes <= e1.budget_bytes, "evicted cache exceeds budget: slab=%zu budget=%zu",
        e1.slab_bytes, e1.budget_bytes);
  (void)moe_layers;
}

// ---------------------------------------------------------------------------
// 3) 可选真实 bundle 冷/热 benchmark
// ---------------------------------------------------------------------------
void write_floats(const std::string& path, const std::vector<float>& v) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::printf("[moe-expc] cannot open dump %s\n", path.c_str());
    ++g_fail;
    return;
  }
  const bool ok = v.empty() || std::fwrite(v.data(), sizeof(float), v.size(), f) == v.size();
  std::fclose(f);
  if (!ok) ++g_fail;
}

void init_real_state(GpuModelState& st, const arch::Profile& p, const GpuModelGeom& g) {
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign(static_cast<std::size_t>(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign(static_cast<std::size_t>(g.gdn_v_heads) * g.gdn_hd_v * g.gdn_hd_k,
                           0.0f);
    }
  }
}

std::vector<int> real_tokens(std::size_t n, std::uint32_t vocab) {
  std::vector<int> t(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (i == 0) {
      t[i] = 0;
    } else if (i == 1) {
      t[i] = static_cast<int>(vocab - 1);
    } else if (i == 2) {
      t[i] = 1;
    } else if (i == 3) {
      t[i] = 2;
    } else if (i == 4) {
      t[i] = 3;
    } else {
      t[i] = 1 + static_cast<int>((i * 37u + 11u) % 997u);
    }
  }
  return t;
}

int run_real_bench() {
  const char* manifest_env = std::getenv("PT10_QWEN4_MANIFEST");
  const std::string manifest =
      manifest_env ? manifest_env
                   : "/public/llm/models/qwen/qwen4-35b-a3b-gguf/"
                     "Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
  if (!std::filesystem::exists(manifest)) {
    std::printf("[moe-expc-real] SKIP: manifest not found: %s\n", manifest.c_str());
    return 77;
  }
  if (!env_flag_on("PT10_REAL_WEIGHTS")) {
    std::printf("[moe-expc-real] SKIP: PT10_REAL_WEIGHTS not set\n");
    return 77;
  }
  using Clock = std::chrono::steady_clock;
  GgufWeightTable wt(manifest);
  const arch::Profile& p = wt.profile();
  const GpuModelGeom g = gpu_model_geom(p);
  const std::string mode =
      std::getenv("PT10_MOE_EXPC_MODE") ? std::getenv("PT10_MOE_EXPC_MODE") : "cold";
  const int N = parse_int_env("PT10_LONGCTX_N", static_cast<int>(p.attn.qsa_index_topk) + 8);
  const int next_tok = parse_int_env("PT10_LONGCTX_NEXT", 4960);
  const int warm_decode = parse_int_env("PT10_MOE_EXPC_WARM_DECODE", 8);
  const int warm_prefill = parse_int_env("PT10_MOE_EXPC_WARM_PREFILL", 0);
  const std::string dump_prefix =
      std::getenv("PT10_MOE_EXPC_DUMP_PREFIX") ? std::getenv("PT10_MOE_EXPC_DUMP_PREFIX") : "";
  std::printf("[moe-expc-real] mode=%s N=%d warm_decode=%d warm_prefill=%d\n", mode.c_str(), N,
              warm_decode, warm_prefill);

  if (mode == "warm") {
    GpuModelState ws;
    init_real_state(ws, p, g);
    if (warm_prefill > 0) {
      const std::vector<int> wtoks =
          real_tokens(static_cast<std::size_t>(warm_prefill), p.vocab);
      const auto t0 = Clock::now();
      gpu_forward_hc(g, p, wt, wtoks, ws, nullptr, nullptr);
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      std::printf("[moe-expc-real] warm prefill tokens=%d wall=%.1f ms\n", warm_prefill, ms);
      std::fflush(stdout);
    }
    for (int i = 0; i < warm_decode; ++i) {
      std::vector<float> dh, dl;
      const auto t0 = Clock::now();
      gpu_forward_hc(g, p, wt, {next_tok}, ws, &dh, &dl);
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      std::printf("[moe-expc-real] warm decode iter=%d wall=%.1f ms\n", i, ms);
      std::fflush(stdout);
    }
    const GpuExpertCacheInfo wi = gpu_expert_cache_info();
    std::printf("[moe-expc-real] after warm: hits=%zu misses=%zu saved=%.1f MB cache=%.1f MB "
                "device=%.1f MB entries=%zu\n",
                wi.hits, wi.misses, static_cast<double>(wi.bytes_saved) / 1048576.0,
                static_cast<double>(wi.entry_bytes) / 1048576.0,
                static_cast<double>(wi.slab_bytes) / 1048576.0, wi.entry_count);
    std::fflush(stdout);
  }

  // 测量 one-shot（全新 state 保证与黄金 dump 对应）。
  const GpuExpertCacheInfo c0 = gpu_expert_cache_info();
  GpuModelState st;
  init_real_state(st, p, g);
  const std::vector<int> toks = real_tokens(static_cast<std::size_t>(N), p.vocab);
  std::vector<float> hidden, logits;
  const auto t0 = Clock::now();
  gpu_forward_hc(g, p, wt, toks, st, &hidden, &logits);
  const double one_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const GpuExpertCacheInfo c1 = gpu_expert_cache_info();
  std::printf("[moe-expc-real] one-shot N=%d wall=%.1f ms | cache delta hits=%zu misses=%zu "
              "saved=%.1f MB fallbacks=%zu fb_bytes=%.1f MB evictions=%zu\n",
              N, one_ms, c1.hits - c0.hits, c1.misses - c0.misses,
              static_cast<double>(c1.bytes_saved - c0.bytes_saved) / 1048576.0,
              c1.fallbacks - c0.fallbacks,
              static_cast<double>(c1.fallback_bytes - c0.fallback_bytes) / 1048576.0,
              c1.evictions - c0.evictions);
  std::fflush(stdout);

  // 末尾 1 步 decode（与 longctx 黄金 dump 口径一致）。
  std::vector<float> dec_hidden, dec_logits;
  const auto td0 = Clock::now();
  gpu_forward_hc(g, p, wt, {next_tok}, st, &dec_hidden, &dec_logits);
  const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
  std::printf("[moe-expc-real] decode1 wall=%.1f ms top1_dummy=%zu\n", dec_ms,
              logits.empty() ? 0 : static_cast<std::size_t>(logits.size()));
  std::fflush(stdout);
  if (!dump_prefix.empty()) {
    write_floats(dump_prefix + ".hidden.f32", hidden);
    write_floats(dump_prefix + ".logits.f32", logits);
    write_floats(dump_prefix + ".dec_hidden.f32", dec_hidden);
    write_floats(dump_prefix + ".dec_logits.f32", dec_logits);
    std::printf("[moe-expc-real] drained dump prefix=%s\n", dump_prefix.c_str());
    std::fflush(stdout);
  }
  std::printf("[moe-expc-real] DONE failed=%d\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  try {
    if (env_flag_on("PT10_MOE_EXPC_REAL")) {
      return run_real_bench();
    }
    test_decode_async_parity();
    test_bypass_readonly_hit();
  } catch (const std::exception& e) {
    std::printf("[moe-expc] ERROR: %s\n", e.what());
    std::fflush(stdout);
    return 2;
  }
  std::printf("[moe-expc] DONE failed=%d\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
