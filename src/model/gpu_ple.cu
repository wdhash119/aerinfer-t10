// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_ple.cu — M4-5 PLE 接入单卡 GPU fast 前向的实现（owner: worker-ple，见 gpu_ple.hpp）。
//
// 语义逐项对齐 src/ple/ple_forward.hpp（ninfer-t10 provenance 见该文件头注）：
//   * row id：ple_ngram_row_ids（host，推进 PleNgramContext，EOS 截断）；
//   * 查表：GgufWeightTable::raw_view("per_layer_token_embd.weight") 的 mmap 字节 → 只读选中行
//     的 entry_bytes 到 device 解码（ple::gpu::lookup_rows_raw_device，不同整表 decode）；
//   * 投影 + 注入：ple::gpu::PleGpuInjector（groupnorm/unit_offset、signed-sqrt gate、
//     norm_conv、depthwise dilated conv+SiLU、stack += G+conv、history 推进）；
//   * 权重：真实 bundle 走 raw_view 的原始字节（BF16 key/value、F32 norms、F16 conv），
//     kernel 内按 dtype 解码；合成 WeightTable 走 find() 的 F32 Matrix。
#include "gpu_ple.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "geom.hpp"
#include "ple_forward.hpp"
#include "pt10/arch.hpp"
#include "pt10/ple.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"

namespace pt10::model {
namespace {

using ple::gpu::PleGpuDType;
using ple::gpu::PleGpuParams;
using ple::gpu::PleGpuWeights;
using ple::gpu::PleGpuWeightsSource;

// qwen4exp PLE 语义常量（与阶段 A / tests/ple 真实几何一致）：
//   taps = profile.ple.conv_kernel（真实 4）；history 长度 (taps-1)*dilation = 9 ⇒ dilation = 3；
//   eps = 1e-6（PleInjectWeightsF32 默认）；unit_offset = true（qwen4exp 默认）。
constexpr std::uint32_t kPleDilation = 3;
constexpr float kPleEps = 1.0e-6f;
constexpr const char* kPleTableTensorName = "per_layer_token_embd.weight";

struct LoadedWeight {
  const void* data = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  std::size_t n_bytes = 0;
  PleGpuDType dtype = PleGpuDType::F32;
};

std::size_t dtype_size_of(PleGpuDType d) {
  switch (d) {
    case PleGpuDType::F32:
      return 4;
    case PleGpuDType::BF16:
    case PleGpuDType::F16:
      return 2;
  }
  return 0;
}

void check_weight_bytes(const LoadedWeight& w, const std::string& name) {
  const std::size_t es = dtype_size_of(w.dtype);
  if (es == 0) {
    throw Error(Error::Code::Unsupported, "gpu_ple: unsupported weight dtype", name);
  }
  if (w.rows == 0 || w.cols == 0 || w.rows > (static_cast<std::uint64_t>(-1)) / w.cols) {
    throw Error(Error::Code::Contract, "gpu_ple: invalid PLE weight shape",
                name + " rows=" + std::to_string(w.rows) + " cols=" + std::to_string(w.cols));
  }
  const std::uint64_t elems = w.rows * w.cols;
  if (elems > (static_cast<std::uint64_t>(-1)) / es ||
      static_cast<std::uint64_t>(w.n_bytes) != elems * es) {
    throw Error(Error::Code::Contract, "gpu_ple: PLE weight byte size mismatch",
                name + " n_bytes=" + std::to_string(w.n_bytes) + " expected=" +
                    std::to_string(elems * es));
  }
  if (w.n_bytes != 0 && w.data == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: null PLE weight data",
                name + " n_bytes=" + std::to_string(w.n_bytes));
  }
}

PleGpuDType map_dtype(DType dt, const std::string& name) {
  switch (dt) {
    case DType::F32:
      return PleGpuDType::F32;
    case DType::BF16:
      return PleGpuDType::BF16;
    case DType::F16:
      return PleGpuDType::F16;
    default:
      throw Error(Error::Code::Unsupported, "gpu_ple: unsupported PLE weight dtype",
                  name + " dtype=" + to_string(dt));
  }
}

LoadedWeight load_ple_weight(const WeightTable& table, const GgufWeightTable* gwt,
                             const std::string& name, const char* what) {
  LoadedWeight out;
  if (gwt != nullptr) {
    GgufWeightTable::RawWeightView rv;
    if (!gwt->raw_view(name, rv)) {
      throw Error(Error::Code::Contract, "gpu_ple: missing PLE weight tensor",
                  name + " (" + what + ")");
    }
    out.data = rv.data;
    out.rows = rv.rows;
    out.cols = rv.cols;
    out.n_bytes = rv.n_bytes;
    out.dtype = map_dtype(rv.dtype, name);
    check_weight_bytes(out, name + " (" + what + ")");
    return out;
  }
  const Matrix* m = table.find(name);
  if (m == nullptr || !m->valid()) {
    throw Error(Error::Code::Contract, "gpu_ple: missing PLE weight tensor",
                name + " (" + what + ")");
  }
  out.data = m->data.data();
  out.rows = m->rows;
  out.cols = m->cols;
  out.n_bytes = m->data.size() * sizeof(float);
  out.dtype = PleGpuDType::F32;
  check_weight_bytes(out, name + " (" + what + ")");
  return out;
}

// ---------------------------------------------------------------------------
// M5-1：进程级 PLE 权重缓存（按 device + 权重表 + 张量地址/字节/几何/dtype + 内容摘要）。
// 生命周期：heap 单例故意 leak（同 T-8 缓存约定）；条目只做数值键比较，不持有 host 指针；
// 设备切换时释放；每条目记录 last_epoch，当前调用（begin..）使用中的条目不驱逐。
// ---------------------------------------------------------------------------
constexpr std::size_t kPleWeightCacheBudgetDefaultBytes = 256ull << 20;  // 256 MiB
std::uint64_t g_ple_weight_epoch = 0;

enum class PleTierMode : std::uint8_t {
  Auto = 0,
  SsdMmap = 1,
  RamPinned = 2,
  VramGpu = 3,
};

inline PleTierMode parse_ple_mode() {
  const char* e = std::getenv("PT10_PLE_MODE");
  if (e == nullptr || e[0] == '\0') return PleTierMode::Auto;
  std::string m(e);
  for (char& c : m) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (m == "ssd" || m == "mmap" || m == "disk") return PleTierMode::SsdMmap;
  if (m == "ram" || m == "pinned" || m == "host") return PleTierMode::RamPinned;
  if (m == "vram" || m == "gpu" || m == "mirror") return PleTierMode::VramGpu;
  return PleTierMode::Auto;
}

inline const char* ple_tier_mode_name(PleTierMode m) noexcept {
  switch (m) {
    case PleTierMode::SsdMmap: return "ssd";
    case PleTierMode::RamPinned: return "ram";
    case PleTierMode::VramGpu: return "vram";
    case PleTierMode::Auto:
    default: return "auto";
  }
}

inline std::size_t ple_weight_cache_budget_bytes() {
  const char* e = std::getenv("PT10_PLE_VRAM_MB");
  if (e != nullptr && e[0] != '\0') {
    const long mb = std::strtol(e, nullptr, 10);
    if (mb > 0 && mb <= 16384) {
      return static_cast<std::size_t>(mb) << 20;
    }
    if (mb == 0) {
      return kPleWeightCacheBudgetDefaultBytes;
    }
  }
  if (false && parse_ple_mode() == PleTierMode::SsdMmap) {
    return 0;  // 纯 SSD/mmap 模式默认不常驻 GPU 权重缓存
  }
  return kPleWeightCacheBudgetDefaultBytes;
}

inline std::size_t ple_ram_budget_bytes() {
  const char* e = std::getenv("PT10_PLE_RAM_MB");
  if (e != nullptr && e[0] != '\0') {
    const long mb = std::strtol(e, nullptr, 10);
    if (mb >= 0 && mb <= 262144) {
      return static_cast<std::size_t>(mb) << 20;
    }
  }
  return 0;
}

inline std::uint64_t ple_fnv1a(const void* data, std::size_t n, std::uint64_t h) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

inline std::uint64_t ple_host_digest(const void* data, std::size_t n_bytes) {
  std::uint64_t h = 1469598103934665603ull;
  if (data == nullptr || n_bytes == 0) return h;
  const unsigned char* p = static_cast<const unsigned char*>(data);
  if (n_bytes <= 4096) return ple_fnv1a(p, n_bytes, h);
  constexpr std::size_t kChunk = 64;
  constexpr std::size_t kSamples = 32;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const std::size_t off = (n_bytes - kChunk) * i / (kSamples - 1);
    h = ple_fnv1a(p + off, kChunk, h);
  }
  return h;
}

inline int ple_current_device() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  return dev;
}

struct PleWeightCacheEntry {
  std::string key;
  PleGpuWeights w;
  std::size_t bytes = 0;
  std::size_t source_bytes = 0;
  std::uint64_t last_epoch = 0;
  std::uint64_t last_touch = 0;
};

struct PleWeightCache {
  int device = -1;
  std::vector<PleWeightCacheEntry> entries;
  std::size_t total_bytes = 0;
  std::uint64_t clock = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t bytes_saved = 0;
};

inline PleWeightCache& ple_weight_cache() {
  static PleWeightCache* c = new PleWeightCache();
  return *c;
}

void ple_weight_cache_clear(PleWeightCache& c, int cur_dev) {
  if (!c.entries.empty()) {
    const int old = c.device;
    if (old >= 0 && cur_dev >= 0 && old != cur_dev) cudaSetDevice(old);
    for (auto& e : c.entries) pt10::ple::gpu::free_weights_device(&e.w);
    if (old >= 0 && cur_dev >= 0 && old != cur_dev) cudaSetDevice(cur_dev);
  }
  c.entries.clear();
  c.total_bytes = 0;
  c.device = cur_dev;
}

inline void ple_weight_cache_sync_device(PleWeightCache& c, int dev) {
  if (c.device != dev) ple_weight_cache_clear(c, dev);
}

PleWeightCacheEntry* ple_weight_cache_lookup(PleWeightCache& c, const std::string& key,
                                             std::uint64_t epoch) {
  for (auto& e : c.entries) {
    if (e.key == key) {
      e.last_epoch = epoch;
      e.last_touch = ++c.clock;
      return &e;
    }
  }
  return nullptr;
}

bool ple_weight_cache_make_room(PleWeightCache& c, std::size_t bytes, std::uint64_t epoch) {
  const std::size_t budget = ple_weight_cache_budget_bytes();
  if (budget == 0 || bytes > budget) return false;
  while (c.total_bytes + bytes > budget) {
    PleWeightCacheEntry* victim = nullptr;
    for (auto& e : c.entries) {
      if (e.last_epoch == epoch) continue;  // 当次调用在用条目不驱逐
      if (victim == nullptr || e.last_touch < victim->last_touch) victim = &e;
    }
    if (victim == nullptr) return false;
    pt10::ple::gpu::free_weights_device(&victim->w);
    c.total_bytes -= victim->bytes;
    for (std::size_t i = 0; i < c.entries.size(); ++i) {
      if (&c.entries[i] == victim) {
        c.entries.erase(c.entries.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
  }
  return true;
}

void ple_weight_cache_add(PleWeightCache& c, const std::string& key, const PleGpuWeights& w,
                          std::size_t bytes, std::size_t source_bytes, std::uint64_t epoch) {
  PleWeightCacheEntry e;
  e.key = key;
  e.w = w;
  e.bytes = bytes;
  e.source_bytes = source_bytes;
  e.last_epoch = epoch;
  e.last_touch = ++c.clock;
  c.total_bytes += bytes;
  c.entries.push_back(std::move(e));
}

void key_append_weight(std::string& k, const char* role, const std::string& name,
                       const LoadedWeight& w) {
  k += role;
  k += '=';
  k += name;
  k += ':';
  k += std::to_string(reinterpret_cast<std::uintptr_t>(w.data));
  k += ':';
  k += std::to_string(w.rows);
  k += ':';
  k += std::to_string(w.cols);
  k += ':';
  k += std::to_string(static_cast<unsigned>(w.dtype));
  k += ':';
  k += std::to_string(w.n_bytes);
  k += ':';
  k += std::to_string(ple_host_digest(w.data, w.n_bytes));
  k += ';';
}

}  // namespace

bool gpu_ple_env_enabled() {
  const char* e = std::getenv("PT10_GPU_PLE");
  if (e == nullptr || e[0] == '\0') return false;
  return std::strcmp(e, "0") != 0;
}

GpuPleCacheStats gpu_ple_cache_stats() {
  const PleWeightCache& c = ple_weight_cache();
  GpuPleCacheStats s;
  s.hits = c.hits;
  s.misses = c.misses;
  s.bytes_saved = c.bytes_saved;
  s.device_bytes = c.total_bytes;
  s.budget_bytes = ple_weight_cache_budget_bytes();
  return s;
}

void gpu_ple_cache_reset_stats() {
  PleWeightCache& c = ple_weight_cache();
  c.hits = 0;
  c.misses = 0;
  c.bytes_saved = 0;
}

GpuPleRuntime::GpuPleRuntime() = default;
GpuPleRuntime::~GpuPleRuntime() = default;

GpuPleRuntime::Layer* GpuPleRuntime::find_layer(std::uint32_t layer) noexcept {
  for (auto& lp : layers_) {
    if (lp != nullptr && lp->layer == layer) return lp.get();
  }
  return nullptr;
}

bool GpuPleRuntime::has_layer(std::uint32_t layer) const noexcept {
  for (const auto& lp : layers_) {
    if (lp != nullptr && lp->layer == layer) return true;
  }
  return false;
}

std::size_t GpuPleRuntime::weights_device_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& lp : layers_) {
    if (lp != nullptr) total += lp->weights_bytes;
  }
  return total;
}

std::size_t GpuPleRuntime::history_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& lp : layers_) {
    if (lp != nullptr) total += lp->history_floats * sizeof(float);
  }
  return total;
}

void GpuPleRuntime::begin(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& table,
                          const GpuModelState& st, std::uint32_t pos_base) {
  layers_.clear();
  owned_table_.reset();
  table_base_ = nullptr;
  table_rows_ = 0;
  table_cols_ = 0;
  table_entry_bytes_ = 0;
  table_bytes_read_ = 0;
  weight_hits_ = 0;
  weight_bytes_saved_ = 0;
  weight_epoch_ = ++g_ple_weight_epoch;

  if (!p.has_ple()) return;
  if (p.layer_has_ple.size() != p.n_layers) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.layer_has_ple size != n_layers",
                std::to_string(p.layer_has_ple.size()) + " vs " + std::to_string(p.n_layers));
  }
  std::vector<std::uint32_t> ple_layers;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (p.layer_has_ple[l]) ple_layers.push_back(l);
  }
  if (ple_layers.empty()) return;

  if (!g.hc) {
    throw Error(Error::Code::Contract, "gpu_ple: PLE injection requires the HC residual stack");
  }
  if (p.ple.ngram_size < 2) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.ngram_size < 2",
                std::to_string(p.ple.ngram_size));
  }
  const std::uint32_t taps = p.ple.conv_kernel;
  if (taps == 0) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.conv_kernel == 0");
  }
  const std::int32_t eos = p.ple.eos_token_id;
  if (eos < 0 || static_cast<std::uint32_t>(eos) >= p.vocab) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.eos_token_id invalid",
                std::to_string(eos) + " (vocab=" + std::to_string(p.vocab) + ")");
  }

  // ---- PLE 表字节视图（mmap，不整表 decode）----
  const auto* gwt = dynamic_cast<const GgufWeightTable*>(&table);
  if (const char* path = std::getenv("PT10_GPU_PLE_GGUF"); path != nullptr && path[0] != '\0') {
    owned_table_ = std::make_unique<pt10::ple::PleTable>(
        pt10::ple::PleTable::open_mmap(std::string(path)));
    if (!owned_table_->valid()) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table is not valid", std::string(path));
    }
    table_base_ = owned_table_->host_base();
    table_rows_ = owned_table_->rows();
    table_cols_ = owned_table_->columns();
    table_entry_bytes_ = owned_table_->entry_bytes();
  } else if (gwt != nullptr) {
    GgufWeightTable::RawWeightView rv;
    if (!gwt->raw_view(kPleTableTensorName, rv)) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table tensor not found in bundle",
                  kPleTableTensorName);
    }
    if (rv.dtype != DType::Q8_0 || rv.rows == 0 || rv.cols == 0 || rv.cols % 32 != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table is not Q8_0 with cols%32==0",
                  std::string(kPleTableTensorName) + " dtype=" + to_string(rv.dtype) +
                      " rows=" + std::to_string(rv.rows) + " cols=" + std::to_string(rv.cols));
    }
    const std::size_t expect_entry = static_cast<std::size_t>(rv.cols / 32) * 34;
    if (rv.n_bytes % rv.rows != 0 || rv.n_bytes / rv.rows != expect_entry) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table row stride mismatch",
                  "n_bytes=" + std::to_string(rv.n_bytes) + " rows=" + std::to_string(rv.rows) +
                      " expected_entry=" + std::to_string(expect_entry));
    }
    table_base_ = rv.data;
    table_rows_ = rv.rows;
    table_cols_ = rv.cols;
    table_entry_bytes_ = expect_entry;
  } else {
    throw Error(Error::Code::Contract,
                "gpu_ple: PT10_GPU_PLE=1 requires GgufWeightTable bundle PLE table or "
                "PT10_GPU_PLE_GGUF path");
  }
  if (table_base_ == nullptr || table_rows_ == 0 || table_cols_ == 0 ||
      table_cols_ % 32 != 0 || table_entry_bytes_ != (table_cols_ / 32) * 34) {
    throw Error(Error::Code::Contract, "gpu_ple: invalid PLE table geometry",
                "rows=" + std::to_string(table_rows_) + " cols=" + std::to_string(table_cols_) +
                    " entry_bytes=" + std::to_string(table_entry_bytes_));
  }

  // 根据 PT10_PLE_MODE / PT10_PLE_VRAM_MB / PT10_PLE_RAM_MB 应用驻留策略提示。
  {
    const PleTierMode mode = parse_ple_mode();
    const std::size_t vram_budget = ple_weight_cache_budget_bytes();
    const std::size_t ram_budget = ple_ram_budget_bytes();
    const std::size_t table_bytes = static_cast<std::size_t>(table_rows_) * table_entry_bytes_;
    static bool s_ple_logged = false;
    static PleTierMode s_last_mode = PleTierMode::Auto;
    static std::size_t s_last_vram = static_cast<std::size_t>(-1);
    static std::size_t s_last_ram = static_cast<std::size_t>(-1);
    static const void* s_last_base = nullptr;
    const bool need_apply = !s_ple_logged || s_last_mode != mode || s_last_vram != vram_budget ||
                            s_last_ram != ram_budget || s_last_base != table_base_;
    if (need_apply) {
      std::string note;
      if (owned_table_ != nullptr && owned_table_->valid()) {
        if (mode == PleTierMode::RamPinned) {
          const std::size_t req = ram_budget > 0 ? ram_budget : table_bytes;
          owned_table_->request_residency(pt10::ple::Residency::PinnedHostUva, req);
          note = owned_table_->status().degradation_note;
        } else if (mode == PleTierMode::VramGpu) {
          const std::size_t req = vram_budget > 0 ? vram_budget : kPleWeightCacheBudgetDefaultBytes;
          owned_table_->request_residency(pt10::ple::Residency::GpuMirrorPartial, req);
          note = owned_table_->status().degradation_note;
        } else if (mode == PleTierMode::SsdMmap) {
          owned_table_->request_residency(pt10::ple::Residency::HostMmapOnly, 0);
        }
      }
#if defined(__linux__)
      if (table_base_ != nullptr && table_bytes >= 4096) {
        const std::size_t advise_len =
            (mode == PleTierMode::RamPinned && ram_budget > 0)
                ? std::min(table_bytes, ram_budget)
                : std::min<std::size_t>(table_bytes, 64ull << 20);
        const int advice = (mode == PleTierMode::SsdMmap) ? MADV_RANDOM : MADV_WILLNEED;
        if (mode != PleTierMode::Auto) {
          (void)::madvise(const_cast<void*>(table_base_), advise_len, advice);
        }
      }
#endif
      if (ple_current_device() <= 0) {
        std::fprintf(stderr,
                     "[aerinfer] PLE residency: mode=%s table=%.2f GiB vram_budget=%zu MiB "
                     "ram_budget=%zu MiB%s%s\n",
                     ple_tier_mode_name(mode),
                     static_cast<double>(table_bytes) / (1024.0 * 1024.0 * 1024.0),
                     vram_budget >> 20, ram_budget >> 20,
                     note.empty() ? "" : " note=", note.c_str());
        std::fflush(stderr);
      }
      s_ple_logged = true;
      s_last_mode = mode;
      s_last_vram = vram_budget;
      s_last_ram = ram_budget;
      s_last_base = table_base_;
    }
  }

  const bool new_seq = (pos_base == 0) || !st.ple.initialized;
  if (!new_seq && st.ple.layers.size() != ple_layers.size()) {
    throw Error(Error::Code::Contract, "gpu_ple: PLE state layer count mismatch",
                std::to_string(st.ple.layers.size()) + " vs " +
                    std::to_string(ple_layers.size()));
  }

  const auto adapter = arch::create_adapter(p.kind);
  const std::size_t width = static_cast<std::size_t>(g.hc_streams) * g.hidden;
  const std::size_t hist_len = static_cast<std::size_t>(taps - 1) * kPleDilation;
  const std::size_t history_floats = hist_len * width;

  for (std::size_t idx = 0; idx < ple_layers.size(); ++idx) {
    const std::uint32_t l = ple_layers[idx];
    auto lp = std::make_unique<Layer>();
    lp->layer = l;
    lp->ordinal = static_cast<std::uint32_t>(idx);
    lp->eos = eos;
    lp->vocab_size = p.vocab;

    const std::string prefix = layer_prefix_of_layer(p, *adapter, l, g.layer_full[l]);
    const std::string key_name = adapter->tensor_name(p, l, arch::TensorRole::PleRouting);
    const std::string value_name = adapter->tensor_name(p, l, arch::TensorRole::PleDense);
    const std::string norm_key_name = adapter->tensor_name(p, l, arch::TensorRole::PleKeyNorm);
    const std::string norm_conv_name = adapter->tensor_name(p, l, arch::TensorRole::PleValueNorm);
    const std::string conv_name = adapter->tensor_name(p, l, arch::TensorRole::PleConvW);
    // qwen4exp 的 norm_query 是 norm_key 同缀兄弟张量（ArchAdapter 无独立角色）。
    const std::string norm_query_name = prefix + "ple_norm_query.weight";

    const LoadedWeight key = load_ple_weight(table, gwt, key_name, "ple_key");
    const LoadedWeight value = load_ple_weight(table, gwt, value_name, "ple_value");
    const LoadedWeight norm_key =
        load_ple_weight(table, gwt, norm_key_name, "ple_norm_key");
    const LoadedWeight norm_query =
        load_ple_weight(table, gwt, norm_query_name, "ple_norm_query");
    const LoadedWeight norm_conv =
        load_ple_weight(table, gwt, norm_conv_name, "ple_norm_conv");
    const LoadedWeight conv = load_ple_weight(table, gwt, conv_name, "ple_conv1d");

    if (key.rows != width || key.cols == 0) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_key shape mismatch",
                  key_name + " rows=" + std::to_string(key.rows) + " cols=" +
                      std::to_string(key.cols) + " expected rows=" + std::to_string(width));
    }
    const std::uint32_t embed_dim = static_cast<std::uint32_t>(key.cols);
    if (value.rows != g.hidden || value.cols != embed_dim) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_value shape mismatch",
                  value_name + " rows=" + std::to_string(value.rows) + " cols=" +
                      std::to_string(value.cols) + " expected rows=" +
                      std::to_string(g.hidden) + " cols=" + std::to_string(embed_dim));
    }
    const auto check_norm = [&](const LoadedWeight& w, const std::string& name) {
      if (w.rows * w.cols != width) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE norm shape mismatch",
                    name + " rows=" + std::to_string(w.rows) + " cols=" +
                        std::to_string(w.cols) + " expected elements=" + std::to_string(width));
      }
    };
    check_norm(norm_key, norm_key_name);
    check_norm(norm_query, norm_query_name);
    check_norm(norm_conv, norm_conv_name);
    if (conv.rows != width || conv.cols != taps) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_conv1d shape mismatch",
                  conv_name + " rows=" + std::to_string(conv.rows) + " cols=" +
                      std::to_string(conv.cols) + " expected rows=" + std::to_string(width) +
                      " cols=" + std::to_string(taps));
    }

    // n-gram 常量：embed_dim = heads * table_cols；heads = (order-1)*heads_per_ngram。
    if (embed_dim % table_cols_ != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: embed_dim not divisible by PLE table columns",
                  std::to_string(embed_dim) + " vs " + std::to_string(table_cols_));
    }
    const std::uint32_t heads = static_cast<std::uint32_t>(embed_dim / table_cols_);
    const std::uint32_t order = p.ple.ngram_size;
    if (heads == 0 || heads % (order - 1) != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: heads not divisible by (ngram_size-1)",
                  "heads=" + std::to_string(heads) + " order=" + std::to_string(order));
    }
    const std::uint32_t heads_per_ngram = heads / (order - 1);
    lp->embed_dim = embed_dim;
    lp->heads = heads;
    lp->hist_len = hist_len;
    lp->history_floats = history_floats;
    lp->constants =
        pt10::ple::ple_qwen4exp_ngram_constants(p.vocab, order, heads_per_ngram, lp->ordinal);
    if (lp->constants.rows != table_rows_) {
      throw Error(Error::Code::Contract, "gpu_ple: n-gram constants rows != PLE table rows",
                  "derived=" + std::to_string(lp->constants.rows) + " table=" +
                      std::to_string(table_rows_) +
                      " (synthetic small tables need PT10_GPU_PLE_NGRAM_* overrides)");
    }

    bool ple_unit_off = true;
    if (const char* ho = std::getenv("PT10_HC_OFFSET"); ho != nullptr && ho[0] == '0' && ho[1] == '\0') {
      ple_unit_off = false;
    } else if (const char* ae = std::getenv("PT10_QWEN4_GGUF_ALIGN"); ae != nullptr && ae[0] != '\0' && ae[0] != '0') {
      ple_unit_off = false;
    }
    lp->params = PleGpuParams{g.hc_streams, g.hidden, embed_dim, taps, kPleDilation, kPleEps, ple_unit_off};

    PleGpuWeightsSource src;
    src.key = pt10::ple::gpu::PleGpuTensor{key.data, key.dtype};
    src.value = pt10::ple::gpu::PleGpuTensor{value.data, value.dtype};
    src.norm_key = pt10::ple::gpu::PleGpuTensor{norm_key.data, norm_key.dtype};
    src.norm_query = pt10::ple::gpu::PleGpuTensor{norm_query.data, norm_query.dtype};
    src.norm_conv = pt10::ple::gpu::PleGpuTensor{norm_conv.data, norm_conv.dtype};
    src.conv = pt10::ple::gpu::PleGpuTensor{conv.data, conv.dtype};
    const std::size_t source_bytes = key.n_bytes + value.n_bytes + norm_key.n_bytes +
                                     norm_query.n_bytes + norm_conv.n_bytes + conv.n_bytes;
    const int dev = ple_current_device();
    PleWeightCache& pc = ple_weight_cache();
    ple_weight_cache_sync_device(pc, dev);
    std::string key_str;
    key_str.reserve(512);
    key_str += "ple|dev=";
    key_str += std::to_string(dev);
    key_str += "|table=";
    key_str += std::to_string(reinterpret_cast<std::uintptr_t>(&table));
    key_str += "|layer=";
    key_str += std::to_string(l);
    key_str += "|geom=";
    key_str += std::to_string(g.hc_streams) + "," + std::to_string(g.hidden) + "," +
               std::to_string(embed_dim) + "," + std::to_string(taps) + "," +
               std::to_string(kPleDilation);
    key_str += '|';
    key_append_weight(key_str, "key", key_name, key);
    key_append_weight(key_str, "value", value_name, value);
    key_append_weight(key_str, "norm_key", norm_key_name, norm_key);
    key_append_weight(key_str, "norm_query", norm_query_name, norm_query);
    key_append_weight(key_str, "norm_conv", norm_conv_name, norm_conv);
    key_append_weight(key_str, "conv", conv_name, conv);
    std::string err;
    PleWeightCacheEntry* ent =
        dev >= 0 ? ple_weight_cache_lookup(pc, key_str, weight_epoch_) : nullptr;
    if (ent != nullptr) {
      lp->weights_view = ent->w;
      lp->weights_bytes = ent->bytes;
      ++weight_hits_;
      weight_bytes_saved_ += ent->source_bytes;
      ++pc.hits;
      pc.bytes_saved += ent->source_bytes;
    } else if (dev >= 0 && pc.entries.size() < 64 &&
               ple_weight_cache_make_room(pc, source_bytes, weight_epoch_)) {
      PleGpuWeights wv{};
      std::size_t wb = 0;
      if (!pt10::ple::gpu::upload_weights_device(lp->params, src, &wv, &wb, err)) {
        throw Error(Error::Code::Device, "gpu_ple: PLE weight upload failed", err);
      }
      ple_weight_cache_add(pc, key_str, wv, wb, source_bytes, weight_epoch_);
      lp->weights_view = wv;
      lp->weights_bytes = wb;
      ++pc.misses;
    } else {
      // 预算不足/无设备：回退到当次调用所有权（PleGpuWeightBuffer RAII）。
      lp->fallback_weights = std::make_unique<pt10::ple::gpu::PleGpuWeightBuffer>();
      if (!lp->fallback_weights->upload(lp->params, src, err)) {
        throw Error(Error::Code::Device, "gpu_ple: PLE weight upload failed", err);
      }
      lp->weights_view = lp->fallback_weights->view();
      lp->weights_bytes = lp->fallback_weights->device_bytes();
      ++pc.misses;
    }
    if (!lp->injector.configure(lp->params, lp->weights_view, err)) {
      throw Error(Error::Code::Device, "gpu_ple: PLE injector configure failed", err);
    }

    if (new_seq) {
      lp->context = pt10::ple::PleNgramContext::sequence_start(lp->constants, eos);
      if (!lp->injector.reset_history(err)) {
        throw Error(Error::Code::Device, "gpu_ple: reset history failed", err);
      }
    } else {
      const GpuModelState::PleLayerState& saved = st.ple.layers[idx];
      if (saved.ngram_previous.size() != static_cast<std::size_t>(order - 1)) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE ngram context size mismatch",
                    "layer=" + std::to_string(l) + " got=" +
                        std::to_string(saved.ngram_previous.size()) +
                        " expected=" + std::to_string(order - 1));
      }
      if (saved.history.size() != history_floats) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE history size mismatch",
                    "layer=" + std::to_string(l) + " got=" + std::to_string(saved.history.size()) +
                        " expected=" + std::to_string(history_floats));
      }
      lp->context.previous = saved.ngram_previous;
      if (history_floats > 0) {
        if (!lp->injector.set_history_from_host(saved.history.data(), err)) {
          throw Error(Error::Code::Device, "gpu_ple: set history failed", err);
        }
      }
    }
    layers_.push_back(std::move(lp));
  }
}

void GpuPleRuntime::prepare_layer_tokens(std::uint32_t layer, const int* tokens,
                                        std::size_t n_tokens) {
  Layer* lp = find_layer(layer);
  if (lp == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: prepare_layer_tokens on non-PLE layer",
                std::to_string(layer));
  }
  if (n_tokens == 0) {
    lp->prepared_tokens = 0;
    return;
  }
  if (tokens == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: prepare_layer_tokens null tokens");
  }
  const std::uint32_t heads = lp->heads;
  std::vector<std::int32_t> toks(n_tokens);
  for (std::size_t i = 0; i < n_tokens; ++i) {
    toks[i] = static_cast<std::int32_t>(tokens[i]);
  }
  std::vector<std::uint64_t> ids(n_tokens * heads);
  pt10::ple::PleNgramContext next = lp->context;
  if (snap_count_ > 0) {
    const std::size_t ns = std::min(snap_count_, n_tokens);
    lp->snap_ngram.resize(ns);
    lp->snap_history.clear();
    for (std::size_t t = 0; t < n_tokens; ++t) {
      pt10::ple::ple_ngram_row_ids(lp->constants, &toks[t], 1, lp->eos, lp->vocab_size, next,
                                   ids.data() + t * heads);
      if (t < ns) {
        lp->snap_ngram[t] = next.previous;
      }
    }
  } else {
    pt10::ple::ple_ngram_row_ids(lp->constants, toks.data(), n_tokens, lp->eos, lp->vocab_size,
                                 next, ids.data());
  }
  std::string err;
  const std::size_t emb_bytes = n_tokens * lp->embed_dim * sizeof(float);
  if (!lp->emb_batch.allocate(emb_bytes, err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE emb batch allocate failed", err);
  }
  if (!pt10::ple::gpu::lookup_rows_raw_device_async(
          table_base_, table_rows_, table_cols_, table_entry_bytes_, ids.data(), ids.size(),
          static_cast<float*>(lp->emb_batch.data()), err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE table row lookup failed", err);
  }
  table_bytes_read_ += ids.size() * table_entry_bytes_;
  lp->context = std::move(next);
  lp->prepared_tokens = n_tokens;
}

void GpuPleRuntime::inject_token_prepared(std::uint32_t layer, std::size_t token_index,
                                          float* dev_stack) {
  Layer* lp = find_layer(layer);
  if (lp == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_token_prepared on non-PLE layer",
                std::to_string(layer));
  }
  if (dev_stack == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_token_prepared null stack");
  }
  if (token_index >= lp->prepared_tokens) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_token_prepared token index not prepared",
                "index=" + std::to_string(token_index) + " prepared=" +
                    std::to_string(lp->prepared_tokens));
  }
  const float* emb =
      static_cast<const float*>(lp->emb_batch.data()) + token_index * lp->embed_dim;
  std::string err;
  if (!lp->injector.inject_token(dev_stack, emb, err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE inject_token failed", err);
  }
  if (token_index < snap_count_) {
    if (lp->snap_history.size() <= token_index) {
      lp->snap_history.resize(token_index + 1);
    }
    lp->snap_history[token_index].resize(lp->history_floats);
    if (lp->history_floats > 0) {
      if (!lp->injector.copy_history_to_host(lp->snap_history[token_index].data(), err)) {
        throw Error(Error::Code::Device, "gpu_ple: PLE snapshot copy failed", err);
      }
    }
  }
}

void GpuPleRuntime::inject_batch_prepared(std::uint32_t layer, float* const* dev_stacks_ptrs,
                                          float* const* host_stacks_ptrs, std::size_t n_tokens) {
  if (n_tokens == 0) return;
  if (snap_count_ > 0 || n_tokens < 2 || dev_stacks_ptrs == nullptr) {
    for (std::size_t t = 0; t < n_tokens; ++t) {
      inject_token_prepared(layer, t, host_stacks_ptrs[t]);
    }
    return;
  }
  Layer* lp = find_layer(layer);
  if (lp == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_batch_prepared on non-PLE layer",
                std::to_string(layer));
  }
  if (n_tokens > lp->prepared_tokens) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_batch_prepared token count not prepared",
                "n_tokens=" + std::to_string(n_tokens) +
                    " prepared=" + std::to_string(lp->prepared_tokens));
  }
  std::string err;
  if (!lp->injector.inject_batch_ptrs(dev_stacks_ptrs,
                                      static_cast<const float*>(lp->emb_batch.data()), n_tokens,
                                      err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE inject_batch_ptrs failed", err);
  }
}

void GpuPleRuntime::inject_token(std::uint32_t layer, std::int32_t token, float* dev_stack) {
  const int tok = static_cast<int>(token);
  prepare_layer_tokens(layer, &tok, 1);
  inject_token_prepared(layer, 0, dev_stack);
}

void GpuPleRuntime::commit_to_state(GpuModelState& st) {
  if (layers_.empty()) return;
  std::vector<GpuModelState::PleLayerState> out(layers_.size());
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    Layer& lp = *layers_[i];
    out[i].ngram_previous = lp.context.previous;
    out[i].history.resize(lp.history_floats);
    if (lp.history_floats > 0) {
      std::string err;
      if (!lp.injector.copy_history_to_host(out[i].history.data(), err)) {
        throw Error(Error::Code::Device, "gpu_ple: PLE history copy failed", err);
      }
    }
  }
  st.ple.initialized = true;
  st.ple.layers = std::move(out);
}

void GpuPleRuntime::commit_snapshot_to_state(std::size_t snap_idx, GpuModelState& st) {
  if (layers_.empty()) return;
  std::vector<GpuModelState::PleLayerState> out(layers_.size());
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const Layer& lp = *layers_[i];
    if (snap_idx >= lp.snap_ngram.size() || snap_idx >= lp.snap_history.size()) {
      throw Error(Error::Code::Internal, "gpu_ple: snapshot index out of range");
    }
    out[i].ngram_previous = lp.snap_ngram[snap_idx];
    out[i].history = lp.snap_history[snap_idx];
  }
  st.ple.initialized = true;
  st.ple.layers = std::move(out);
}

}  // namespace pt10::model
