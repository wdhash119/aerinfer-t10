// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_forward_tp_fast.cu — M4-1 TP 设备驻留全模型前向（worker-tp, T-7；见 gpu_tp_dev.hpp）。
//
// 结构复用 M3-1 单卡设备驻留管线（gpu_forward_fast.cu）的思路：
//   * 权重：GgufWeightTable::raw_view / raw_slice_view 取 mmap 原始量化字节，按
//     TpWeightProvider 视图分片加载到 device：
//       RowSplit   行区间 [rows_begin,rows_end)（连续字节切片）；
//       ColSplit   列区间 [cols_begin,cols_end)，量化块对齐校验后按行压紧为
//                  [rows, cols_local] 本地布局（不对齐抛 Contract）；
//       Expert     只上传 owns_expert 的专家切片（按专家字节偏移，层内跨 token 缓存）；
//       Replicated 整份（HC/GDN/router/按头切不整除回落的 AttnK/V/norm 等）。
//     通用 WeightTable（SyntheticWeights）走同一管线但按 F32 切片；F16/BF16 在 device
//     上转 F32；量化权重直接喂 gemv_quant，不在 TP 路径做任何整层 F32 decode。
//   * 激活/状态 device 驻留（与单卡 fast 一致）。FullAttn KV 按本地 KV 头保存，并按
//     旧 TP 的 GQA 映射展开成本地 q-head 视图喂 gpu_full_attn。
//   * 集合通信顺序/形状与旧 gpu_model.cu gpu_forward_hc_tp 完全一致：
//       embedding VocabSplit/RowSplit -> allreduce(hidden)（每 token）；
//       FullAttn attn_output ColSplit -> allreduce(hidden)（每 token·层）；
//       MoE owns_expert + shared 合并 -> 1 次 allreduce(hidden)（每 token·层）；
//       lm_head RowSplit 本地行 gemv -> tp_allgather_rows 拼回全 vocab（1 次）。
//     GDN 全 Replicated 无通信；final HC replicated。
//   * M6-2 QSA 稀疏：indexer 权重（q_proj/k_proj/norm，小张量）在各 rank 以 replicated
//     方式整份上传并本地计算，所有 rank 得到相同的 indexer K 状态与块选择（无新增集合
//     通信，短 prompt rounds/bytes 不变）；indexer K 状态随 FullAttn KV 一样跨调用
//     H2D/D2H 持久（含 pos_base>0 续接与 reset）；n_pos > qsa_topk 时走
//     gpu_qsa_select_blocks + 逐位置 mask 传入 gpu_full_attn（与单卡 fast 同公式），
//     n_pos <= qsa_topk 保持稠密（数值与集合计数不变）。
//   * M5-1 PLE：PT10_GPU_PLE=1 且 profile.has_ple() 时各 rank 以 replicated 方式在
//     layer_has_ple 层 attention HC read 之前注入 PLE（复用 gpu_ple 模块与进程级权重缓存/
//     批量异步查表）；不新增集合通信，各 rank ngram/history 状态一致，失败不提交状态。
//   * M8-3 MoE 预填批处理：PT10_GPU_MOE_BATCH=（未设/auto → ntok_>=8 批量；0 旧路径；
//     1 强制批量）。批量时每层所有 token 先完成 attention/GDN 与 HC 读写，把 ffn 输入
//     Xb[ntok,hidden] 与逆流 inject 存下；router 多 token gemv → gpu_moe_route_multi 一次
//     D2H+sync/层；host 按 owned 专家分组上传 assign_tok/assign_row/wslot；每 owned 专家
//     一次 expert_slice + gather + 批量 gate/up/down + silu + scatter_store_rows 到 slot-major
//     yslot；按 slot 升序以 glue::add_scaled_rows_dev（fmaf，同旧 add_scaled_dev 的 FFMA）
//     累积到本地 partial out[ntok,hidden]；共享专家同 FFMA 口径批量加入（split 在 allreduce
//     前、replicated 在后）；整块 [ntok*hidden] 分块 allreduce（受 exchange pool 容量约束，
//     所有 rank 分块一致）→ 逐 token hc_write。默认短序列（ntok<8 且未强制）走旧逐 token
//     路径，rounds/bytes/数值不变。
//   * M9-3（T-50）逐位对齐：slot 顺序 + fmaf 使批处理本地累加与旧路径逐位一致；RankRuntime
//     one-shot/pushreduce/HostStaging 的跨 rank 加法统一为固定 rank 升序（16 KiB Auto 阈值只
//     选实现不改数值），故合成 TP2/TP4 与真实 TP4 强制 batch vs 旧路径 logits/hidden/state
//     diff = 0.000e+00（rounds/exchange 计数保持 M8-3 值）。
#include "gpu_tp_dev.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "geom.hpp"
#include "gpu_glue.hpp"
#include "gpu_model.hpp"
#include "gpu_ops.hpp"
#include "gpu_ple.hpp"
#include "kernels.hpp"
#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"
#include "tp_forward.hpp"

namespace pt10::model {
namespace {

using Clock = std::chrono::steady_clock;

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }
}

inline double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Device 缓冲池（按层 reset 复用；256 B 对齐满足 gemv_quant/f32 的 float4 读取）。
// ---------------------------------------------------------------------------
class DevPool {
 public:
  DevPool() = default;
  ~DevPool() { release(); }
  DevPool(const DevPool&) = delete;
  DevPool& operator=(const DevPool&) = delete;

  void* alloc(std::size_t bytes, const char* what) {
    if (bytes == 0) bytes = 1;
    const std::size_t align = 256;
    const std::size_t need = (bytes + align - 1) / align * align;
    for (std::size_t i = cur_; i < chunks_.size(); ++i) {
      Chunk& c = chunks_[i];
      if (c.size - c.used >= need) {
        void* p = static_cast<char*>(c.ptr) + c.used;
        c.used += need;
        cur_ = i;
        return p;
      }
    }
    const std::size_t csize = std::max<std::size_t>(need, 4u << 20);
    void* ptr = nullptr;
    ck(cudaMalloc(&ptr, csize), what);
    chunks_.push_back(Chunk{ptr, csize, need});
    cur_ = chunks_.size() - 1;
    return ptr;
  }

  void reset() {
    cur_ = 0;
    for (Chunk& c : chunks_) c.used = 0;
  }

  std::size_t total_bytes() const {
    std::size_t b = 0;
    for (const Chunk& c : chunks_) b += c.size;
    return b;
  }

 private:
  struct Chunk {
    void* ptr;
    std::size_t size;
    std::size_t used;
  };
  void release() {
    for (Chunk& c : chunks_) {
      if (c.ptr != nullptr) cudaFree(c.ptr);
      c.ptr = nullptr;
    }
    chunks_.clear();
    cur_ = 0;
  }
  std::vector<Chunk> chunks_;
  std::size_t cur_ = 0;
};

struct HostWeight {
  const void* data = nullptr;
  std::size_t n_bytes = 0;
  DType dtype = DType::Unknown;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  bool valid() const noexcept {
    return data != nullptr && n_bytes != 0 && rows != 0 && cols != 0;
  }
};

struct HostFull {
  const void* data = nullptr;
  std::size_t n_bytes = 0;
  DType dtype = DType::Unknown;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  bool valid() const noexcept { return data != nullptr && n_bytes != 0 && rows != 0 && cols != 0; }
};

bool is_quant_gemv_dtype(DType dt) {
  return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K ||
         dt == DType::Q6_K || dt == DType::IQ4_NL;
}

std::size_t row_bytes_or_throw(DType dtype, std::uint64_t cols, const char* what,
                               const std::string& name) {
  const std::size_t rb = dtype_row_bytes(dtype, cols);
  if (rb == 0) {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model tp: weight dtype has no row geometry: ") + what,
                name + " dtype=" + to_string(dtype));
  }
  return rb;
}

struct DevWeight {
  const void* raw = nullptr;
  float* f32 = nullptr;
  DType dtype = DType::Unknown;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  bool valid() const noexcept { return raw != nullptr || f32 != nullptr; }
};

void gemv_dev(const DevWeight& w, const float* x, float* y) {
  if (w.raw != nullptr) {
    kernels::gemv_quant(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                        static_cast<std::int64_t>(w.cols), x, y, nullptr);
  } else if (w.f32 != nullptr) {
    kernels::gemv_f32(w.f32, x, static_cast<std::int64_t>(w.rows),
                      static_cast<std::int64_t>(w.cols), y, nullptr);
  } else {
    throw Error(Error::Code::Internal, "gpu_model tp: gemv on empty device weight");
  }
}

// M8-3：多 token 批量 gemv（X[m,cols] 行主 → Y[m,rows] 行主，M8-1 批量内核）。
void gemv_multi_dev(const DevWeight& w, const float* x, std::int64_t m, float* y) {
  if (w.raw != nullptr) {
    kernels::gpu_gemv_quant_multi(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                                  static_cast<std::int64_t>(w.cols), x, m, y, nullptr);
  } else if (w.f32 != nullptr) {
    kernels::gpu_gemv_f32_multi(w.f32, static_cast<std::int64_t>(w.rows),
                                static_cast<std::int64_t>(w.cols), x, m, y, nullptr);
  } else {
    throw Error(Error::Code::Internal, "gpu_model tp: gemv_multi on empty device weight");
  }
}

// M8-3（T-38）：PT10_GPU_MOE_BATCH 解析。未设/空/"auto"/无法识别 → auto；"0" → 旧路径；
// "1" → 强制批量（合成对拍）。默认 auto 阈值 8（短 3-token 真实/合成 2/4-rank 仍走旧路径）。
enum class MoeBatchMode { Auto, Off, On };
constexpr std::size_t kMoeBatchThreshold = 8;

MoeBatchMode parse_moe_batch_mode() {
  const char* e = std::getenv("PT10_GPU_MOE_BATCH");
  if (e == nullptr || e[0] == '\0' || std::strcmp(e, "auto") == 0) return MoeBatchMode::Auto;
  if (std::strcmp(e, "0") == 0) return MoeBatchMode::Off;
  if (std::strcmp(e, "1") == 0) return MoeBatchMode::On;
  return MoeBatchMode::Auto;
}

// ---------------------------------------------------------------------------
// M7-3（T-30）进程级 TP 权重缓存：跨调用缓存 TP 路径重复装载的非专家权重
// （GDN/FullAttn/HC/router/共享专家/输出 HC/lm_head/indexer q/k/norm 等；路由专家切片
// 仍按路由逐 token 上传；PLE 权重由 gpu_ple 模块自有缓存管理）。
//
// 与单卡 M6-3 相同的生命周期约定：heap 单例（不注册静态析构，设备显存随 CUDA context
// 回收）；recursive_mutex 串行化；条目由 epoch + 显式 pin（TpFastForward 析构时释放）
// 双重保护；设备切换释放未在用条目、在用条目置 orphaned 待 unpin 释放；预算由
// PT10_GPU_TP_CACHE_MB（MiB，可小数；0=禁用，仅回退流式上传）控制，默认 4 GiB；设备
// 内存按 slab（≤64 MiB、256 B 对齐）分配、逐条目 LRU 驱逐；超预算/禁用回退到调用侧
// DevPool（lpool_/ppool_）。键含 dev|表对象指针|张量名|rank 视图切片区间 |本地 rows/cols|
// 源字节|源 dtype|内容抽样摘要：RowSplit 行区间、ColSplit 列区间压紧后的偏移、Replicated
// 整份、F16/BF16 设备转 F32 结果各自独立成键/条目；命中只跳过 H2D（不改指针布局）。
// ---------------------------------------------------------------------------
constexpr std::size_t kTpWeightCacheDefaultBudgetBytes = 4096ull << 20;  // 4 GiB
constexpr std::size_t kTpWeightSlabMaxBytes = 64ull << 20;               // 64 MiB
constexpr std::size_t kTpWeightSlabAlign = 256;

inline std::size_t tp_weight_cache_budget_bytes() {
  if (const char* e = std::getenv("PT10_GPU_TP_CACHE_MB"); e != nullptr && e[0] != '\0') {
    char* end = nullptr;
    const double mb = std::strtod(e, &end);
    if (end != e && std::isfinite(mb) && mb >= 0.0) {
      const double capped = std::min(mb, 1.0e9);
      return static_cast<std::size_t>(capped * 1048576.0);
    }
  }
  return kTpWeightCacheDefaultBudgetBytes;
}

inline std::uint64_t tp_fnv1a_update(const void* data, std::size_t n, std::uint64_t h) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

/// 权重内容抽样摘要：<=4 KB 全量，否则等距 32×64 B（与单卡 M6-3 同口径）。
inline std::uint64_t tp_host_weight_digest(const void* data, std::size_t n_bytes) {
  std::uint64_t h = 1469598103934665603ull;
  if (data == nullptr || n_bytes == 0) return h;
  const unsigned char* p = static_cast<const unsigned char*>(data);
  if (n_bytes <= 4096) return tp_fnv1a_update(p, n_bytes, h);
  constexpr std::size_t kChunk = 64;
  constexpr std::size_t kSamples = 32;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const std::size_t off = (n_bytes - kChunk) * i / (kSamples - 1);
    h = tp_fnv1a_update(p + off, kChunk, h);
  }
  return h;
}

inline int tp_current_cuda_device() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  return dev;
}

struct TpWeightSlab {
  void* ptr = nullptr;
  std::size_t capacity = 0;
  std::size_t used = 0;
  std::size_t live_entries = 0;
  int device = -1;
};

struct TpCacheEntry {
  std::string key;
  TpWeightSlab* slab = nullptr;
  std::size_t offset = 0;
  DevWeight w;
  std::size_t bytes = 0;         ///< 缓存张量目标字节数（统计/驱逐用）
  std::size_t source_bytes = 0;  ///< 命中时免于 H2D 的 host 源字节
  bool orphaned = false;         ///< 设备切换时仍有 pin，延迟释放
  std::uint64_t last_epoch = 0;
  std::uint64_t last_touch = 0;
  std::uint32_t pins = 0;  ///< 正在使用的调用数（epoch 之外的第二重保护）
};

struct TpWeightCache {
  std::recursive_mutex mu;
  int device = -1;
  std::list<TpWeightSlab> slabs;
  std::list<TpCacheEntry> entries;
  std::size_t slab_bytes = 0;   ///< 已分配 slab 容量（设备占用）
  std::size_t entry_bytes = 0;  ///< 缓存张量字节合计
  std::uint64_t clock = 0;
  std::uint64_t epoch = 0;
  // 进程累计计数（gpu_tp_weight_cache_reset_stats 清零，不清条目）
  std::uint64_t hits = 0, misses = 0, bytes_saved = 0;
  std::uint64_t evictions = 0, evicted_bytes = 0;
  std::uint64_t fallbacks = 0, fallback_bytes = 0;
};

inline TpWeightCache& tp_weight_cache() {
  static TpWeightCache* c = new TpWeightCache();
  return *c;
}

inline std::size_t tp_weight_slab_align(std::size_t bytes) {
  if (bytes == 0) bytes = 1;
  return (bytes + kTpWeightSlabAlign - 1) / kTpWeightSlabAlign * kTpWeightSlabAlign;
}

inline void tp_slab_free_locked(TpWeightCache& c, std::list<TpWeightSlab>::iterator sit,
                                int cur_dev) {
  TpWeightSlab& s = *sit;
  if (s.ptr != nullptr) {
    const bool sw = (s.device >= 0 && cur_dev >= 0 && s.device != cur_dev);
    if (sw) cudaSetDevice(s.device);
    cudaFree(s.ptr);
    if (sw) cudaSetDevice(cur_dev);
    s.ptr = nullptr;
  }
  if (c.slab_bytes >= s.capacity) c.slab_bytes -= s.capacity; else c.slab_bytes = 0;
  c.slabs.erase(sit);
}

inline void tp_cache_remove_locked(TpWeightCache& c, std::list<TpCacheEntry>::iterator it,
                                   int cur_dev) {
  TpCacheEntry& e = *it;
  if (c.entry_bytes >= e.bytes) c.entry_bytes -= e.bytes; else c.entry_bytes = 0;
  if (e.slab != nullptr) {
    e.slab->live_entries -= 1;
    if (e.slab->live_entries == 0) {
      TpWeightSlab* sp = e.slab;
      for (auto sit = c.slabs.begin(); sit != c.slabs.end(); ++sit) {
        if (&*sit == sp) {
          tp_slab_free_locked(c, sit, cur_dev);
          break;
        }
      }
    }
  }
  c.entries.erase(it);
}

inline void tp_cache_sync_device_locked(TpWeightCache& c, int dev) {
  if (c.device == dev) return;
  const int cur = tp_current_cuda_device();
  for (auto it = c.entries.begin(); it != c.entries.end();) {
    if (it->pins == 0) {
      auto curit = it++;
      tp_cache_remove_locked(c, curit, cur);
    } else {
      it->orphaned = true;
      ++it;
    }
  }
  for (auto sit = c.slabs.begin(); sit != c.slabs.end();) {
    if (sit->live_entries == 0) {
      auto curit = sit++;
      tp_slab_free_locked(c, curit, cur);
    } else {
      ++sit;
    }
  }
  c.device = dev;
}

inline bool tp_cache_lookup_locked(TpWeightCache& c, const std::string& key,
                                   std::uint64_t epoch, TpCacheEntry** out) {
  for (auto& e : c.entries) {
    if (e.key != key || e.orphaned) continue;
    e.last_epoch = epoch;
    e.last_touch = ++c.clock;
    e.pins += 1;
    c.hits += 1;
    c.bytes_saved += e.source_bytes;
    *out = &e;
    return true;
  }
  return false;
}

inline bool tp_cache_alloc_locked(TpWeightCache& c, std::size_t bytes, std::uint64_t epoch,
                                  std::size_t budget, int dev, TpWeightSlab** out_slab,
                                  std::size_t* out_offset, void** out_ptr) {
  const std::size_t aligned = tp_weight_slab_align(bytes);
  if (aligned > budget) return false;
  // 预算被下调到已分配容量之下：先按 LRU 驱逐旧条目/释放 slab 直到满足预算。
  while (c.slab_bytes > budget) {
    auto victim = c.entries.end();
    for (auto it = c.entries.begin(); it != c.entries.end(); ++it) {
      if (it->pins > 0 || it->last_epoch == epoch) continue;
      if (victim == c.entries.end() || it->last_touch < victim->last_touch) victim = it;
    }
    if (victim == c.entries.end()) break;
    const std::size_t vb = victim->bytes;
    const int cur = tp_current_cuda_device();
    tp_cache_remove_locked(c, victim, cur);
    c.evictions += 1;
    c.evicted_bytes += vb;
  }
  TpWeightSlab* slab = nullptr;
  for (auto& s : c.slabs) {
    if (s.device != dev) continue;
    if (s.capacity - s.used < aligned) continue;
    if (slab == nullptr || (s.capacity - s.used) < (slab->capacity - slab->used)) slab = &s;
  }
  if (slab == nullptr) {
    std::size_t cap = kTpWeightSlabMaxBytes;
    const std::size_t pref = budget / 8;
    if (pref > 0 && pref < cap) cap = pref;
    if (cap < aligned) cap = aligned;
    cap = tp_weight_slab_align(cap);
    if (cap > budget || cap < aligned) cap = aligned;
    for (;;) {
      if (c.slab_bytes + cap <= budget) break;
      auto victim = c.entries.end();
      for (auto it = c.entries.begin(); it != c.entries.end(); ++it) {
        if (it->pins > 0 || it->last_epoch == epoch) continue;
        if (victim == c.entries.end() || it->last_touch < victim->last_touch) victim = it;
      }
      if (victim == c.entries.end()) {
        if (cap > aligned) {
          cap = aligned;
          if (c.slab_bytes + cap <= budget) break;
        }
        return false;
      }
      const std::size_t vb = victim->bytes;
      const int cur = tp_current_cuda_device();
      tp_cache_remove_locked(c, victim, cur);
      c.evictions += 1;
      c.evicted_bytes += vb;
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, cap) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    TpWeightSlab s;
    s.ptr = ptr;
    s.capacity = cap;
    s.used = 0;
    s.live_entries = 0;
    s.device = dev;
    c.slabs.push_back(s);
    c.slab_bytes += cap;
    slab = &c.slabs.back();
  }
  const std::size_t off = slab->used;
  slab->used += aligned;
  slab->live_entries += 1;
  *out_slab = slab;
  *out_offset = off;
  *out_ptr = static_cast<unsigned char*>(slab->ptr) + off;
  return true;
}

inline void tp_cache_slot_rollback_locked(TpWeightCache& c, TpWeightSlab* slab,
                                          std::size_t offset, int cur_dev) {
  if (slab == nullptr) return;
  slab->used = offset;
  slab->live_entries -= 1;
  if (slab->live_entries == 0) {
    for (auto sit = c.slabs.begin(); sit != c.slabs.end(); ++sit) {
      if (&*sit == slab) {
        tp_slab_free_locked(c, sit, cur_dev);
        break;
      }
    }
  }
}

inline TpCacheEntry* tp_cache_insert_locked(TpWeightCache& c, const std::string& key,
                                            const DevWeight& w, std::size_t bytes,
                                            std::size_t source_bytes, std::uint64_t epoch,
                                            TpWeightSlab* slab, std::size_t offset) {
  TpCacheEntry e;
  e.key = key;
  e.slab = slab;
  e.offset = offset;
  e.w = w;
  e.bytes = bytes;
  e.source_bytes = source_bytes;
  e.last_epoch = epoch;
  e.last_touch = ++c.clock;
  e.pins = 1;
  c.entry_bytes += bytes;
  c.misses += 1;
  c.entries.push_back(std::move(e));
  return &c.entries.back();
}

inline void tp_cache_unpin_all(TpWeightCache& c, std::vector<TpCacheEntry*>& pins) {
  if (pins.empty()) return;
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  const int cur = tp_current_cuda_device();
  for (TpCacheEntry* e : pins) {
    if (e->pins > 0) e->pins -= 1;
    if (e->pins == 0 && e->orphaned) {
      for (auto it = c.entries.begin(); it != c.entries.end(); ++it) {
        if (&*it == e) {
          tp_cache_remove_locked(c, it, cur);
          break;
        }
      }
    }
  }
  pins.clear();
}

inline std::string make_tp_weight_key(int dev, const WeightTable* table, const std::string& name,
                                      std::uint64_t rows_begin, std::uint64_t rows_end,
                                      std::uint64_t cols_begin, std::uint64_t cols_end,
                                      const HostWeight& h, const char* role,
                                      std::uint64_t digest) {
  std::string k;
  k.reserve(200 + name.size());
  k += role;
  k.push_back('|');
  k += name;
  k.push_back('|');
  k += std::to_string(dev);
  k.push_back('|');
  k += std::to_string(reinterpret_cast<std::uintptr_t>(table));
  k.push_back('|');
  k += std::to_string(rows_begin);
  k.push_back(',');
  k += std::to_string(rows_end);
  k.push_back('x');
  k += std::to_string(cols_begin);
  k.push_back(',');
  k += std::to_string(cols_end);
  k.push_back('|');
  k += std::to_string(h.rows);
  k.push_back('|');
  k += std::to_string(h.cols);
  k.push_back('|');
  k += std::to_string(h.n_bytes);
  k.push_back('|');
  k += std::to_string(static_cast<unsigned>(h.dtype));
  k.push_back('|');
  k += std::to_string(digest);
  return k;
}

/// 把本地 KV cache 的 [p_begin, p_begin+p_count) 位置按旧 TP 的 GQA 映射展开到
/// [p, heads_local, head_dim] 视图（n_heads=n_kv_heads=heads_local 喂 gpu_full_attn）。
__global__ void expand_kv_map_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                     int p_begin, int p_count, int heads_local, int head_dim,
                                     int kv_local_dim, int gqa, int q_head_base,
                                     int kv_head_base) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = p_count * heads_local * head_dim;
  if (idx >= total) return;
  const int d = idx % head_dim;
  const int tmp = idx / head_dim;
  const int hl = tmp % heads_local;
  const int p = p_begin + tmp / heads_local;
  const int kh_loc = (q_head_base + hl) / gqa - kv_head_base;
  // dst 布局是 [max_pos, heads_local, head_dim]：注意把 p_begin 计入目的偏移
  // （p_count 只表示本次展开的位置数，dst 不是从 0 重新开始）。
  dst[(p * heads_local + hl) * head_dim + d] =
      src[p * kv_local_dim + kh_loc * head_dim + d];
}

// ---------------------------------------------------------------------------
// 层内权重/状态/缓冲结构
// ---------------------------------------------------------------------------
struct GdnW {
  DevWeight qkvz;
  DevWeight beta_alpha;
  DevWeight ssm_out;
  const float* conv_w = nullptr;
  const float* conv_b = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const float* ssm_norm = nullptr;
  float* qkvz_out = nullptr;
  float* ba = nullptr;
  float* alpha = nullptr;
  float* beta = nullptr;
  float* conv_out = nullptr;
  float* qrep = nullptr;
  float* krep = nullptr;
  float* head_out = nullptr;
  float* gated = nullptr;
};

struct FullW {
  DevWeight attn_q;
  DevWeight attn_k;
  DevWeight attn_v;
  DevWeight attn_o;
  DevWeight idx_q;
  DevWeight idx_k;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* idx_q_norm = nullptr;
  const float* idx_k_norm = nullptr;
  float* qgate = nullptr;
  float* q_buf = nullptr;
  float* gate_buf = nullptr;
  float* attn_out = nullptr;
  float* y = nullptr;
  float* idx_q_buf = nullptr;
  float* qsa_scores = nullptr;
  int* qsa_picked = nullptr;
  std::int64_t* qsa_count = nullptr;
  unsigned char* pos_mask = nullptr;
  std::uint32_t qsa_nblocks_max = 0;
  std::vector<int> h_picked;
  std::vector<std::int64_t> h_count;
  std::vector<unsigned char> h_mask;
  std::uint32_t heads_local = 0;
  std::uint32_t q_head_base = 0;
  std::uint32_t kv_heads_local = 0;
  std::uint32_t kv_head_base = 0;
  std::uint32_t gqa = 1;
  std::uint64_t kv_local_dim = 0;
  bool attn_o_split = false;
  std::uint64_t attn_o_cols_begin = 0;
  std::uint64_t attn_o_cols_end = 0;
  std::uint64_t comb_base = 0;
  float* kv_keys = nullptr;    ///< [max_pos, kv_local_dim]
  float* kv_values = nullptr;  ///< [max_pos, kv_local_dim]
  float* rep_keys = nullptr;   ///< [max_pos, heads_local, head_dim]
  float* rep_values = nullptr; ///< [max_pos, heads_local, head_dim]
};

struct RawExps {
  const std::uint8_t* data = nullptr;
  DType dtype = DType::Unknown;
  std::uint64_t cols = 0;
  std::uint64_t rows_per_expert = 0;
  std::uint64_t n_experts = 0;
  std::size_t row_bytes = 0;
  bool valid() const noexcept {
    return data != nullptr && cols != 0 && rows_per_expert != 0 && row_bytes != 0 &&
           n_experts != 0;
  }
  std::size_t expert_bytes() const noexcept {
    return static_cast<std::size_t>(rows_per_expert) * row_bytes;
  }
};

struct MoeW {
  DevWeight router;
  DevWeight shared_router;
  bool has_shared = false;
  DevWeight s_gate;
  DevWeight s_up;
  DevWeight s_down;
  bool shared_split = false;
  std::uint32_t sw = 0;
  std::uint32_t sw_local = 0;
  RawExps gate_exps, up_exps, down_exps;
  std::uint32_t exp_w = 0;
  float* logits = nullptr;
  float* g = nullptr;
  float* u = nullptr;
  float* prod = nullptr;
  float* y_e = nullptr;
  float* sh = nullptr;
  float* sg = nullptr;
  float* su = nullptr;
  float* sp = nullptr;
  float* sscore = nullptr;
  float* sgate = nullptr;
  std::int32_t* d_expert = nullptr;
  float* d_weight = nullptr;
  std::vector<std::int32_t> h_expert;
  std::vector<float> h_weight;
  std::unordered_map<std::uint64_t, const void*> cache_gate, cache_up, cache_down;
};

struct WInfo {
  DevWeight w;
  parallel::TpShardMode mode = parallel::TpShardMode::Replicated;
  std::uint64_t rows_begin = 0, rows_end = 0, cols_begin = 0, cols_end = 0;
  std::uint64_t local_rows = 0, local_cols = 0;
};

// ---------------------------------------------------------------------------
// TP 设备驻留前向实现
// ---------------------------------------------------------------------------
class TpFastForward {
 public:
  TpFastForward(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt,
                const std::vector<int>& tokens, GpuModelState& st,
                std::vector<float>* last_hidden, std::vector<float>* logits)
      : g_(g),
        p_(p),
        w_(w),
        gwt_(dynamic_cast<const GgufWeightTable*>(&w)),
        tp_(tp),
        rt_(rt),
        tokens_(tokens),
        st_(st),
        last_hidden_(last_hidden),
        logits_(logits),
        adapter_(arch::create_adapter(p.kind)) {}
  ~TpFastForward() { tp_cache_unpin_all(tp_weight_cache(), pinned_entries_); }

  void run();

 private:
  float* palloc(std::size_t n, const char* what) {
    return static_cast<float*>(ppool_.alloc(n * sizeof(float), what));
  }
  float* lalloc(std::size_t n, const char* what) {
    return static_cast<float*>(lpool_.alloc(n * sizeof(float), what));
  }
  void h2d(void* dst, const void* src, std::size_t bytes, const char* what,
           bool sync_copy = false) {
    if (bytes == 0) return;
    if (sync_copy) {
      ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), what);
    } else {
      ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, 0), what);
    }
    bytes_uploaded_ += bytes;
  }

  bool host_full(const std::string& name, HostFull& h) const;
  DevWeight upload(const HostWeight& h, DevPool& pool, const char* what, const std::string& name,
                   bool sync_copy);
  DevWeight upload_cached(const HostWeight& h, std::uint64_t rows_begin, std::uint64_t rows_end,
                          std::uint64_t cols_begin, std::uint64_t cols_end, DevPool& pool,
                          const char* what, const std::string& name, bool sync_copy,
                          bool need_f32);
  WInfo get_weight(const std::string& name, std::uint64_t full_rows, std::uint64_t full_cols,
                   DevPool& pool, const char* what);
  DevWeight load_full(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                      DevPool& pool, const char* what, bool need_f32 = false);
  float* load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool, const char* what,
                      bool required);
  const float* ensure_f32(DevWeight& w, DevPool& pool, const char* what);
  RawExps make_exps(const std::string& name, std::uint64_t n_experts,
                    std::uint64_t rows_per_exp, std::uint64_t cols, const char* what);

  void init_embedding();
  void run_layer(std::uint32_t l);
  void load_mixer(std::uint32_t l, bool full, const std::string& prefix);
  void load_moe(std::uint32_t l);
  void prepare_state(std::uint32_t l, bool full);
  void writeback_state(std::uint32_t l, bool full);
  void launch_expand_kv(FullW& w, std::uint32_t p_begin, std::uint32_t p_count);
  void gdn_step(const float* xn, float* out);
  void full_attn_step(std::uint32_t pos, const float* xn, float* out);
  void moe_step(const float* xn, float* out);
  void moe_batch_step(const float* Xb, float* out_b);
  void allreduce_batch(float* buf, std::size_t n_floats);
  void slice_gemv_multi(const RawExps& r, const void* dslice, const float* x, std::int64_t m,
                        float* y) const;
  void slice_gemv(const RawExps& r, const void* dslice, const float* x, float* y) const;
  const void* expert_slice(const RawExps& r, std::uint64_t e,
                           std::unordered_map<std::uint64_t, const void*>& cache,
                           const char* what);
  void finish();

  const GpuModelGeom& g_;
  const arch::Profile& p_;
  const WeightTable& w_;
  const GgufWeightTable* gwt_ = nullptr;
  const parallel::TpWeightProvider& tp_;
  const parallel::RankRuntime& rt_;
  const std::vector<int>& tokens_;
  GpuModelState& st_;
  std::vector<float>* last_hidden_;
  std::vector<float>* logits_;
  std::unique_ptr<const arch::ArchAdapter> adapter_;

  std::uint32_t pos_base_ = 0;
  std::uint32_t max_pos_ = 0;
  std::size_t ntok_ = 0;
  bool progress_ = false;
  bool stats_ = false;

  DevPool ppool_;
  DevPool lpool_;

  float* mixed_ = nullptr;
  float* mixer_out_ = nullptr;
  float* ffn_out_ = nullptr;
  float* inject_ = nullptr;
  float* xn_ = nullptr;
  float* lo_ = nullptr;
  float* gate_ = nullptr;
  std::vector<float*> stacks_;
  std::vector<float*> finals_;

  GdnW gdn_;
  FullW full_;
  MoeW moe_;
  // M5-1：TP 路径 PLE（各 rank replicated 计算，无新增集合通信；语义与单卡 fast 一致）。
  GpuPleRuntime ple_;
  bool ple_on_ = false;
  struct StateDev {
    float* conv_hist = nullptr;
    float* ssm = nullptr;
    float* indexer_keys = nullptr;  ///< [max_pos, idx_dim]（g_.indexer 时）
  };
  StateDev sd_;

  std::size_t bytes_uploaded_ = 0;
  std::size_t expert_slices_ = 0;
  std::size_t route_syncs_ = 0;
  // M8-3：MoE 预填批处理开关/统计。
  MoeBatchMode moe_batch_mode_ = MoeBatchMode::Auto;
  bool moe_batch_enabled_ = false;
  std::size_t moe_batch_layers_ = 0;
  std::size_t moe_batch_calls_ = 0;
  std::size_t moe_batch_tokens_ = 0;
  std::size_t lpool_peak_ = 0;
  std::size_t ppool_bytes_ = 0;
  std::uint64_t rounds_start_ = 0;
  std::uint64_t bytes_start_ = 0;
  // M7-3：TP 权重缓存 pin / epoch / 调用前计数快照。
  std::vector<TpCacheEntry*> pinned_entries_;
  std::uint64_t epoch_ = 0;
  GpuTpWeightCacheInfo cache_t0_info_{};

  Clock::time_point run_t0_;
  bool cur_full_ = false;
};

// ---- host 权重访问 ----

bool TpFastForward::host_full(const std::string& name, HostFull& h) const {
  if (gwt_ != nullptr) {
    GgufWeightTable::RawWeightView v;
    if (!gwt_->raw_view(name, v)) return false;
    h.data = v.data;
    h.n_bytes = v.n_bytes;
    h.dtype = v.dtype;
    h.rows = v.rows;
    h.cols = v.cols;
    return h.valid();
  }
  const Matrix* m = w_.find(name);
  if (m == nullptr || !m->valid()) return false;
  h.data = m->data.data();
  h.n_bytes = m->data.size() * sizeof(float);
  h.dtype = DType::F32;
  h.rows = m->rows;
  h.cols = m->cols;
  return h.valid();
}

DevWeight TpFastForward::upload(const HostWeight& h, DevPool& pool, const char* what,
                                const std::string& name, bool sync_copy) {
  DevWeight w;
  w.rows = h.rows;
  w.cols = h.cols;
  const std::uint64_t nelem = h.rows * h.cols;
  if (h.dtype == DType::F32) {
    if (h.n_bytes != nelem * sizeof(float)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: F32 weight byte size mismatch ") + what, name);
    }
    float* d = static_cast<float*>(pool.alloc(h.n_bytes, what));
    h2d(d, h.data, h.n_bytes, what, sync_copy);
    w.f32 = d;
    w.dtype = DType::F32;
    return w;
  }
  if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
    if (h.n_bytes != nelem * 2) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: 16-bit weight byte size mismatch ") + what, name);
    }
    std::uint16_t* tmp = static_cast<std::uint16_t*>(pool.alloc(h.n_bytes, what));
    h2d(tmp, h.data, h.n_bytes, what, sync_copy);
    float* d = static_cast<float*>(pool.alloc(nelem * sizeof(float), what));
    if (h.dtype == DType::BF16) {
      glue::cast_bf16_to_f32(tmp, d, static_cast<std::int64_t>(nelem), nullptr);
    } else {
      glue::cast_f16_to_f32(tmp, d, static_cast<std::int64_t>(nelem), nullptr);
    }
    w.f32 = d;
    w.dtype = DType::F32;
    return w;
  }
  if (is_quant_gemv_dtype(h.dtype)) {
    const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, what, name);
    if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: quantized weight byte geometry mismatch ") + what,
                  name + " row_bytes=" + std::to_string(rb) +
                      " rows=" + std::to_string(h.rows) +
                      " n_bytes=" + std::to_string(h.n_bytes));
    }
    void* d = pool.alloc(h.n_bytes, what);
    h2d(d, h.data, h.n_bytes, what, sync_copy);
    w.raw = d;
    w.dtype = h.dtype;
    return w;
  }
  throw Error(Error::Code::Unsupported,
              std::string("gpu_model tp: weight dtype not supported on GPU path: ") + what,
              name + " dtype=" + to_string(h.dtype));
}

DevWeight TpFastForward::upload_cached(const HostWeight& h, std::uint64_t rows_begin,
                                       std::uint64_t rows_end, std::uint64_t cols_begin,
                                       std::uint64_t cols_end, DevPool& pool, const char* what,
                                       const std::string& name, bool sync_copy, bool need_f32) {
  const std::uint64_t nelem = h.rows * h.cols;
  const bool to_f32 = need_f32 || h.dtype == DType::F16 || h.dtype == DType::BF16;
  std::size_t cache_bytes = 0;
  if (h.dtype == DType::F32) {
    if (h.n_bytes != nelem * sizeof(float)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: F32 weight byte size mismatch ") + what, name);
    }
    cache_bytes = h.n_bytes;
  } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
    if (h.n_bytes != nelem * 2) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: 16-bit weight byte size mismatch ") + what, name);
    }
    cache_bytes = static_cast<std::size_t>(nelem * sizeof(float));
  } else if (is_quant_gemv_dtype(h.dtype)) {
    const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, what, name);
    if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: quantized weight byte geometry mismatch ") + what,
                  name + " row_bytes=" + std::to_string(rb) +
                      " rows=" + std::to_string(h.rows) +
                      " n_bytes=" + std::to_string(h.n_bytes));
    }
    cache_bytes = to_f32 ? static_cast<std::size_t>(nelem * sizeof(float)) : h.n_bytes;
  } else {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model tp: weight dtype not supported on GPU path: ") + what,
                name + " dtype=" + to_string(h.dtype));
  }

  const int dev = tp_current_cuda_device();
  const std::size_t budget = tp_weight_cache_budget_bytes();
  const std::uint64_t digest = tp_host_weight_digest(h.data, h.n_bytes);
  const char* role = to_f32 ? "tp-f32" : "tp-native";
  const std::string key = make_tp_weight_key(dev, &w_, name, rows_begin, rows_end, cols_begin,
                                             cols_end, h, role, digest);

  TpWeightCache& wc = tp_weight_cache();
  {
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    if (dev < 0 || budget == 0) {
      wc.misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += h.n_bytes;
    } else {
      tp_cache_sync_device_locked(wc, dev);
      TpCacheEntry* hit = nullptr;
      if (tp_cache_lookup_locked(wc, key, epoch_, &hit)) {
        pinned_entries_.push_back(hit);
        return hit->w;
      }
      TpWeightSlab* slab = nullptr;
      std::size_t off = 0;
      void* dst = nullptr;
      if (tp_cache_alloc_locked(wc, cache_bytes, epoch_, budget, dev, &slab, &off, &dst)) {
        DevWeight w;
        w.rows = h.rows;
        w.cols = h.cols;
        try {
          if (!to_f32) {
            h2d(dst, h.data, cache_bytes, what, sync_copy);
            if (h.dtype == DType::F32) {
              w.f32 = static_cast<float*>(dst);
              w.dtype = DType::F32;
            } else {
              w.raw = dst;
              w.dtype = h.dtype;
            }
          } else if (h.dtype == DType::F32) {
            h2d(dst, h.data, cache_bytes, what, sync_copy);
            w.f32 = static_cast<float*>(dst);
            w.dtype = DType::F32;
          } else {
            float* dst32 = static_cast<float*>(dst);
            void* tmp = pool.alloc(h.n_bytes, what);
            h2d(tmp, h.data, h.n_bytes, what, sync_copy);
            if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
              if (h.dtype == DType::BF16) {
                glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                       static_cast<std::int64_t>(nelem), nullptr);
              } else {
                glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                      static_cast<std::int64_t>(nelem), nullptr);
              }
            } else {
              kernels::dequant_row(tmp, h.dtype, static_cast<std::int64_t>(nelem), dst32,
                                   nullptr);
            }
            w.f32 = dst32;
            w.dtype = DType::F32;
          }
        } catch (...) {
          tp_cache_slot_rollback_locked(wc, slab, off, tp_current_cuda_device());
          throw;
        }
        TpCacheEntry* ent = tp_cache_insert_locked(wc, key, w, cache_bytes, h.n_bytes, epoch_,
                                                   slab, off);
        pinned_entries_.push_back(ent);
        return w;
      }
      // 预算不足/无可驱逐条目：回退到当次调用池上传（语义同原 upload）。
      wc.misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += h.n_bytes;
    }
  }
  DevWeight fb = upload(h, pool, what, name, sync_copy);
  if (need_f32) ensure_f32(fb, pool, what);
  return fb;
}

WInfo TpFastForward::get_weight(const std::string& name, std::uint64_t full_rows,
                                std::uint64_t full_cols, DevPool& pool, const char* what) {
  HostFull hf;
  if (!host_full(name, hf)) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what, name);
  }
  if (hf.rows != full_rows || hf.cols != full_cols) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: weight shape mismatch ") + what,
                name + " got=[" + std::to_string(hf.cols) + "," + std::to_string(hf.rows) +
                    "] expected=[" + std::to_string(full_cols) + "," +
                    std::to_string(full_rows) + "]");
  }
  const parallel::TpWeightView v = tp_.view(name, full_cols, full_rows);
  if (!v.owned) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model tp: weight not owned by this rank ") + what,
                name + " mode=" + parallel::to_string(v.mode) + " " + v.reason);
  }
  WInfo info;
  info.mode = v.mode;
  if (v.mode == parallel::TpShardMode::Replicated) {
    info.rows_begin = 0;
    info.rows_end = full_rows;
    info.cols_begin = 0;
    info.cols_end = full_cols;
  } else if (v.mode == parallel::TpShardMode::RowSplit) {
    if (v.rows_begin >= v.rows_end || v.rows_end > full_rows) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: bad RowSplit range ") + what,
                  name + " rows=[" + std::to_string(v.rows_begin) + "," +
                      std::to_string(v.rows_end) + ")/" + std::to_string(full_rows));
    }
    info.rows_begin = v.rows_begin;
    info.rows_end = v.rows_end;
    info.cols_begin = 0;
    info.cols_end = full_cols;
  } else if (v.mode == parallel::TpShardMode::ColSplit) {
    if (v.cols_begin >= v.cols_end || v.cols_end > full_cols) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: bad ColSplit range ") + what,
                  name + " cols=[" + std::to_string(v.cols_begin) + "," +
                      std::to_string(v.cols_end) + ")/" + std::to_string(full_cols));
    }
    info.rows_begin = 0;
    info.rows_end = full_rows;
    info.cols_begin = v.cols_begin;
    info.cols_end = v.cols_end;
  } else {
    throw Error(Error::Code::Contract,
                std::string("gpu_model tp: unsupported weight shard mode ") + what,
                name + " mode=" + parallel::to_string(v.mode));
  }
  info.local_rows = info.rows_end - info.rows_begin;
  info.local_cols = info.cols_end - info.cols_begin;

  HostWeight lh;
  lh.rows = info.local_rows;
  lh.cols = info.local_cols;
  bool packed = false;
  std::vector<std::uint8_t> tmp;
  if (gwt_ != nullptr) {
    GgufWeightTable::RawSliceView sv;
    if (!gwt_->raw_slice_view(name, info.rows_begin, info.rows_end, info.cols_begin,
                              info.cols_end, sv)) {
      throw Error(Error::Code::Contract, std::string("gpu_model tp: raw slice missing ") + what,
                  name);
    }
    if (sv.dtype != hf.dtype || sv.local_rows != info.local_rows ||
        sv.local_cols != info.local_cols) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: raw slice geometry mismatch ") + what, name);
    }
    lh.dtype = sv.dtype;
    lh.n_bytes = static_cast<std::size_t>(sv.local_rows) * sv.row_bytes;
    if (sv.contiguous) {
      lh.data = sv.base + sv.rows_begin * sv.src_row_bytes;
    } else {
      tmp.resize(lh.n_bytes);
      sv.pack_rows(tmp.data());
      lh.data = tmp.data();
      packed = true;
    }
  } else {
    if (hf.dtype != DType::F32) {
      throw Error(Error::Code::Unsupported,
                  std::string("gpu_model tp: generic weight table only supports F32: ") + what,
                  name + " dtype=" + to_string(hf.dtype));
    }
    const std::uint64_t src_row_bytes = full_cols * sizeof(float);
    const std::uint64_t row_bytes = info.local_cols * sizeof(float);
    lh.dtype = DType::F32;
    lh.n_bytes = static_cast<std::size_t>(info.local_rows * row_bytes);
    const std::uint8_t* base = static_cast<const std::uint8_t*>(hf.data);
    if (info.cols_begin == 0 && info.cols_end == full_cols) {
      lh.data = base + info.rows_begin * src_row_bytes;
    } else {
      tmp.resize(lh.n_bytes);
      for (std::uint64_t r = 0; r < info.local_rows; ++r) {
        std::memcpy(tmp.data() + r * row_bytes,
                    base + (info.rows_begin + r) * src_row_bytes +
                        info.cols_begin * sizeof(float),
                    static_cast<std::size_t>(row_bytes));
      }
      lh.data = tmp.data();
      packed = true;
    }
  }
  info.w = upload_cached(lh, info.rows_begin, info.rows_end, info.cols_begin, info.cols_end,
                         pool, what, name, packed, false);
  return info;
}

DevWeight TpFastForward::load_full(const std::string& name, std::uint64_t rows,
                                   std::uint64_t cols, DevPool& pool, const char* what,
                                   bool need_f32) {
  HostFull hf;
  if (!host_full(name, hf)) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what, name);
  }
  if (hf.rows != rows || hf.cols != cols) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: weight shape mismatch ") + what,
                name + " got=[" + std::to_string(hf.cols) + "," + std::to_string(hf.rows) +
                    "] expected=[" + std::to_string(cols) + "," + std::to_string(rows) + "]");
  }
  HostWeight h;
  h.data = hf.data;
  h.n_bytes = hf.n_bytes;
  h.dtype = hf.dtype;
  h.rows = hf.rows;
  h.cols = hf.cols;
  return upload_cached(h, 0, hf.rows, 0, hf.cols, pool, what, name, false, need_f32);
}

float* TpFastForward::load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool,
                                   const char* what, bool required) {
  HostFull hf;
  if (!host_full(name, hf)) {
    if (required) {
      throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what, name);
    }
    return nullptr;
  }
  if (hf.rows * hf.cols != n) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: vector length mismatch ") + what,
                name + " got=" + std::to_string(hf.rows * hf.cols) +
                    " expected=" + std::to_string(n));
  }
  HostWeight h;
  h.data = hf.data;
  h.n_bytes = hf.n_bytes;
  h.dtype = hf.dtype;
  h.rows = hf.rows;
  h.cols = hf.cols;
  DevWeight w = upload_cached(h, 0, hf.rows, 0, hf.cols, pool, what, name, false, true);
  return w.f32;
}

const float* TpFastForward::ensure_f32(DevWeight& w, DevPool& pool, const char* what) {
  if (w.f32 != nullptr) return w.f32;
  if (w.raw == nullptr) {
    throw Error(Error::Code::Internal, "gpu_model tp: ensure_f32 on empty weight", what);
  }
  const std::uint64_t nelem = w.rows * w.cols;
  float* d = static_cast<float*>(pool.alloc(nelem * sizeof(float), what));
  kernels::dequant_row(w.raw, w.dtype, static_cast<std::int64_t>(nelem), d, nullptr);
  w.f32 = d;
  return d;
}

RawExps TpFastForward::make_exps(const std::string& name, std::uint64_t n_experts,
                                 std::uint64_t rows_per_exp, std::uint64_t cols,
                                 const char* what) {
  HostFull h;
  if (!host_full(name, h)) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what, name);
  }
  if (h.cols != cols || h.rows != n_experts * rows_per_exp) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model tp: expert stack shape mismatch ") + what,
                name + " got=[" + std::to_string(h.cols) + "," + std::to_string(h.rows) +
                    "] expected cols=" + std::to_string(cols) +
                    " rows=" + std::to_string(n_experts * rows_per_exp));
  }
  if (!(h.dtype == DType::F32 || is_quant_gemv_dtype(h.dtype))) {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model tp: expert dtype not supported: ") + what,
                name + " dtype=" + to_string(h.dtype));
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, what, name);
  if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model tp: expert stack byte geometry mismatch ") + what, name);
  }
  RawExps r;
  r.data = static_cast<const std::uint8_t*>(h.data);
  r.dtype = h.dtype;
  r.cols = h.cols;
  r.rows_per_expert = rows_per_exp;
  r.n_experts = n_experts;
  r.row_bytes = rb;
  return r;
}

void TpFastForward::slice_gemv(const RawExps& r, const void* dslice, const float* x,
                               float* y) const {
  if (r.dtype == DType::F32) {
    kernels::gemv_f32(static_cast<const float*>(dslice), x,
                      static_cast<std::int64_t>(r.rows_per_expert),
                      static_cast<std::int64_t>(r.cols), y, nullptr);
  } else {
    kernels::gemv_quant(dslice, r.dtype, static_cast<std::int64_t>(r.rows_per_expert),
                        static_cast<std::int64_t>(r.cols), x, y, nullptr);
  }
}

void TpFastForward::slice_gemv_multi(const RawExps& r, const void* dslice, const float* x,
                                     std::int64_t m, float* y) const {
  if (r.dtype == DType::F32) {
    kernels::gpu_gemv_f32_multi(static_cast<const float*>(dslice),
                                static_cast<std::int64_t>(r.rows_per_expert),
                                static_cast<std::int64_t>(r.cols), x, m, y, nullptr);
  } else {
    kernels::gpu_gemv_quant_multi(dslice, r.dtype,
                                  static_cast<std::int64_t>(r.rows_per_expert),
                                  static_cast<std::int64_t>(r.cols), x, m, y, nullptr);
  }
}

const void* TpFastForward::expert_slice(const RawExps& r, std::uint64_t e,
                                        std::unordered_map<std::uint64_t, const void*>& cache,
                                        const char* what) {
  auto it = cache.find(e);
  if (it != cache.end()) return it->second;
  const std::size_t bytes = r.expert_bytes();
  void* d = lpool_.alloc(bytes, what);
  h2d(d, r.data + e * bytes, bytes, what);
  cache.emplace(e, d);
  ++expert_slices_;
  return d;
}

// ---- embedding：本地 vocab 行区间内取 token 行 raw 字节 -> F32 partial -> allreduce -> 广播 ----

void TpFastForward::init_embedding() {
  const std::uint32_t hidden = g_.hidden;
  const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
  HostFull h;
  if (!host_full(tok_name, h)) {
    throw Error(Error::Code::Contract, "gpu_model tp: missing weight", "token_embd");
  }
  if (h.cols != hidden) {
    throw Error(Error::Code::Contract, "gpu_model tp: token_embd cols mismatch", tok_name);
  }
  if (h.rows != g_.vocab) {
    throw Error(Error::Code::Contract, "gpu_model tp: token_embd rows != vocab", tok_name);
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, hidden, "token_embd", tok_name);
  if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
    throw Error(Error::Code::Contract, "gpu_model tp: token_embd byte geometry", tok_name);
  }
  if (!(h.dtype == DType::F32 || h.dtype == DType::F16 || h.dtype == DType::BF16 ||
        is_quant_gemv_dtype(h.dtype))) {
    throw Error(Error::Code::Unsupported, "gpu_model tp: token_embd dtype", to_string(h.dtype));
  }
  const parallel::TpWeightView v = tp_.view(tok_name, hidden, g_.vocab);
  if (!v.owned) {
    throw Error(Error::Code::Contract, "gpu_model tp: token_embd not owned", tok_name);
  }
  const bool emb_split = v.mode == parallel::TpShardMode::VocabSplit ||
                         v.mode == parallel::TpShardMode::RowSplit;
  if (!emb_split && v.mode != parallel::TpShardMode::Replicated) {
    throw Error(Error::Code::Contract, "gpu_model tp: unexpected token_embd shard mode",
                tok_name + " mode=" + parallel::to_string(v.mode));
  }
  const std::uint64_t emb_rb = emb_split ? v.rows_begin : 0;
  const std::uint64_t emb_re = emb_split ? v.rows_end : g_.vocab;
  if (emb_split && (emb_rb >= emb_re || emb_re > g_.vocab)) {
    throw Error(Error::Code::Contract, "gpu_model tp: bad token_embd row range", tok_name);
  }

  void* row_raw = ppool_.alloc(rb, "tp_emb_row_raw");
  float* partial = palloc(hidden, "tp_emb_partial");
  for (std::size_t t = 0; t < tokens_.size(); ++t) {
    const int token = tokens_[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g_.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model tp: token id out of vocab");
    }
    const std::uint64_t utok = static_cast<std::uint64_t>(token);
    if (utok >= emb_rb && utok < emb_re) {
      const void* src_row = static_cast<const std::uint8_t*>(h.data) + utok * rb;
      if (h.dtype == DType::F32) {
        h2d(partial, src_row, hidden * sizeof(float), "tp emb row H2D");
      } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
        h2d(row_raw, src_row, rb, "tp emb row H2D");
        if (h.dtype == DType::BF16) {
          glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(row_raw), partial, hidden,
                                 nullptr);
        } else {
          glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_raw), partial, hidden,
                                nullptr);
        }
      } else {
        h2d(row_raw, src_row, rb, "tp emb row H2D");
        kernels::dequant_row(row_raw, h.dtype, static_cast<std::int64_t>(hidden), partial,
                             nullptr);
      }
    } else {
      glue::zero_fill(partial, hidden);
    }
    if (emb_split) {
      parallel::tp_allreduce_sum(rt_, partial, hidden);
    }
    glue::broadcast_row(partial, stacks_[t], g_.hc_streams, hidden, nullptr);
  }
}

// ---- 层内权重 ----

void TpFastForward::load_mixer(std::uint32_t l, bool full, const std::string& prefix) {
  const std::uint32_t hidden = g_.hidden;
  if (full) {
    FullW& w = full_;
    w = FullW{};
    const std::uint64_t q_dim = g_.q_dim;
    const std::uint64_t kv_dim = g_.kv_dim;
    const std::uint32_t hd = g_.head_dim;
    if (g_.n_heads == 0 || g_.n_kv_heads == 0 || hd == 0) {
      throw Error(Error::Code::Contract, "gpu_model tp: bad attention geometry");
    }
    const std::uint32_t gqa = g_.n_heads / g_.n_kv_heads;
    if (gqa == 0) throw Error(Error::Code::Contract, "gpu_model tp: gqa == 0");
    w.gqa = gqa;

    // attn_q: RowSplit（本地 head）或 Replicated 回落（整份 head）。
    WInfo qinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnQ),
                             2 * q_dim, hidden, lpool_, "attn_q.weight");
    if (qinfo.mode != parallel::TpShardMode::RowSplit &&
        qinfo.mode != parallel::TpShardMode::Replicated) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_q unexpected shard mode",
                  parallel::to_string(qinfo.mode));
    }
    const std::uint64_t q_rb =
        qinfo.mode == parallel::TpShardMode::RowSplit ? qinfo.rows_begin : 0;
    const std::uint64_t q_re =
        qinfo.mode == parallel::TpShardMode::RowSplit ? qinfo.rows_end : 2 * q_dim;
    if (q_rb % (2ull * hd) != 0 || (q_re - q_rb) % (2ull * hd) != 0) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_q rows not head aligned");
    }
    w.heads_local = static_cast<std::uint32_t>((q_re - q_rb) / (2 * hd));
    w.q_head_base = static_cast<std::uint32_t>(q_rb / (2 * hd));
    if (w.heads_local == 0) throw Error(Error::Code::Contract, "gpu_model tp: zero local heads");
    w.attn_q = qinfo.w;
    const std::uint64_t q_dim_local = static_cast<std::uint64_t>(w.heads_local) * hd;
    w.comb_base = static_cast<std::uint64_t>(w.q_head_base) * hd;

    // attn_k / attn_v：按 view（TP2 RowSplit / TP4 Replicated）。
    WInfo kinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnK), kv_dim,
                             hidden, lpool_, "attn_k.weight");
    if (kinfo.mode != parallel::TpShardMode::RowSplit &&
        kinfo.mode != parallel::TpShardMode::Replicated) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_k unexpected shard mode",
                  parallel::to_string(kinfo.mode));
    }
    const bool k_split = kinfo.mode == parallel::TpShardMode::RowSplit;
    const std::uint64_t kv_rb = k_split ? kinfo.rows_begin : 0;
    const std::uint64_t kv_re = k_split ? kinfo.rows_end : kv_dim;
    if (kv_rb % hd != 0 || (kv_re - kv_rb) % hd != 0) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_k rows not head aligned");
    }
    w.kv_heads_local = static_cast<std::uint32_t>((kv_re - kv_rb) / hd);
    w.kv_head_base = static_cast<std::uint32_t>(kv_rb / hd);
    if (w.kv_heads_local == 0) {
      throw Error(Error::Code::Contract, "gpu_model tp: zero local kv heads");
    }
    w.kv_local_dim = kv_re - kv_rb;
    w.attn_k = kinfo.w;

    WInfo vinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnV), kv_dim,
                             hidden, lpool_, "attn_v.weight");
    if (vinfo.mode != parallel::TpShardMode::RowSplit &&
        vinfo.mode != parallel::TpShardMode::Replicated) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_v unexpected shard mode",
                  parallel::to_string(vinfo.mode));
    }
    const bool v_split = vinfo.mode == parallel::TpShardMode::RowSplit;
    const std::uint64_t v_rb = v_split ? vinfo.rows_begin : 0;
    const std::uint64_t v_re = v_split ? vinfo.rows_end : kv_dim;
    if (v_re - v_rb != kv_re - kv_rb) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_v row count != attn_k");
    }
    if (v_rb != kv_rb) {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_v row range != attn_k");
    }
    w.attn_v = vinfo.w;

    // 本地 q head -> 本地 kv head 映射校验（与旧 TP keys_rep 的 GQA 展开一致）。
    for (std::uint32_t hl = 0; hl < w.heads_local; ++hl) {
      const std::uint32_t h_glob = w.q_head_base + hl;
      if (h_glob >= g_.n_heads) {
        throw Error(Error::Code::Contract, "gpu_model tp: q head out of range");
      }
      const std::uint32_t kh_glob = h_glob / gqa;
      if (kh_glob >= g_.n_kv_heads) {
        throw Error(Error::Code::Contract, "gpu_model tp: kv head out of range");
      }
      if (kh_glob < w.kv_head_base || kh_glob >= w.kv_head_base + w.kv_heads_local) {
        throw Error(Error::Code::Contract, "gpu_model tp: kv head mapping out of local range");
      }
    }

    // attn_output：ColSplit（partial hidden -> allreduce）或 Replicated 回落。
    WInfo oinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnO), hidden,
                             q_dim, lpool_, "attn_output.weight");
    if (oinfo.mode == parallel::TpShardMode::ColSplit) {
      if (oinfo.cols_begin < w.comb_base || oinfo.cols_end > w.comb_base + q_dim_local) {
        throw Error(Error::Code::Contract,
                    "gpu_model tp: attn_output cols vs local heads mismatch");
      }
      w.attn_o = oinfo.w;
      w.attn_o_split = true;
      w.attn_o_cols_begin = oinfo.cols_begin;
      w.attn_o_cols_end = oinfo.cols_end;
    } else if (oinfo.mode == parallel::TpShardMode::Replicated) {
      if (!(w.comb_base == 0 && q_dim_local == q_dim)) {
        throw Error(Error::Code::Contract,
                    "gpu_model tp: replicated attn_output requires full local q heads");
      }
      w.attn_o = oinfo.w;
      w.attn_o_split = false;
    } else {
      throw Error(Error::Code::Contract, "gpu_model tp: attn_output unexpected shard mode",
                  parallel::to_string(oinfo.mode));
    }

    w.q_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::AttnQNorm), hd,
                            lpool_, "attn_q_norm.weight", true);
    w.k_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::AttnKNorm), hd,
                            lpool_, "attn_k_norm.weight", true);

    // M6-2：QSA indexer 权重按 replicated 整份上传（不按 shard plan 的 RowSplit 切）：小张量，
    // 各 rank 本地算出完全相同的块选择，且零新增集合通信。量化权重仍走 gemv_quant，无 F32 回退。
    if (g_.indexer) {
      if (g_.idx_heads == 0 || g_.idx_dim == 0) {
        throw Error(Error::Code::Contract, "gpu_model tp: qsa indexer geometry zero",
                    "layer=" + std::to_string(l));
      }
      const std::uint64_t idx_dim = g_.idx_dim;
      const std::string idx_qn = adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexNorm);
      w.idx_q = load_full(adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexQ),
                          static_cast<std::uint64_t>(g_.idx_heads) * idx_dim, hidden, lpool_,
                          "indexer.q_proj.weight");
      w.idx_k = load_full(adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexK), idx_dim,
                          hidden, lpool_, "indexer.k_proj.weight");
      w.idx_q_norm = load_f32_vec(idx_qn, idx_dim, lpool_, "indexer.q_norm.weight", true);
      w.idx_k_norm = load_f32_vec(indexer_k_norm_name(idx_qn), idx_dim, lpool_,
                                  "indexer.k_norm.weight", true);
    }

    w.qgate = lalloc(2 * q_dim_local, "tp_full_qgate");
    w.q_buf = lalloc(q_dim_local, "tp_full_q_buf");
    w.gate_buf = lalloc(q_dim_local, "tp_full_gate_buf");
    w.attn_out = lalloc(q_dim_local, "tp_full_attn_out");
    w.y = lalloc(q_dim_local, "tp_full_y");
    const std::size_t kv_elems = static_cast<std::size_t>(w.kv_heads_local) * hd;
    const std::size_t rep_elems = static_cast<std::size_t>(w.heads_local) * hd;
    w.kv_keys = lalloc(static_cast<std::size_t>(max_pos_) * kv_elems, "tp_kv_keys");
    w.kv_values = lalloc(static_cast<std::size_t>(max_pos_) * kv_elems, "tp_kv_values");
    w.rep_keys = lalloc(static_cast<std::size_t>(max_pos_) * rep_elems, "tp_rep_keys");
    w.rep_values = lalloc(static_cast<std::size_t>(max_pos_) * rep_elems, "tp_rep_values");
    if (w.kv_local_dim != kv_elems) {
      throw Error(Error::Code::Internal, "gpu_model tp: kv_local_dim mismatch");
    }
    if (g_.indexer) {
      w.idx_q_buf = lalloc(static_cast<std::size_t>(g_.idx_heads) * g_.idx_dim, "tp_full_idx_q");
      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
      w.qsa_nblocks_max = (max_pos_ - 1) / compress + 1;
      w.qsa_scores = lalloc(w.qsa_nblocks_max, "tp_full_qsa_scores");
      w.qsa_picked =
          static_cast<int*>(lpool_.alloc(w.qsa_nblocks_max * sizeof(int), "tp_full_qsa_picked"));
      w.qsa_count = static_cast<std::int64_t*>(
          lpool_.alloc(sizeof(std::int64_t), "tp_full_qsa_count"));
      w.pos_mask =
          static_cast<unsigned char*>(lpool_.alloc(max_pos_, "tp_full_pos_mask"));
      w.h_picked.assign(w.qsa_nblocks_max, 0);
      w.h_count.assign(1, 0);
      w.h_mask.assign(max_pos_, 0);
    }
  } else {
    GdnW& w = gdn_;
    w = GdnW{};
    const std::uint64_t kd = g_.kd;
    const std::uint64_t vd = g_.vd;
    const std::uint64_t conv_ch = g_.conv_ch;
    const std::uint32_t v_heads = g_.gdn_v_heads;
    const std::uint32_t hd_v = g_.gdn_hd_v;
    w.qkvz = load_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnQkv),
                       2 * kd + 2 * vd, hidden, lpool_, "attn_qkv_gate.weight");
    w.beta_alpha = load_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnDown),
                             2ull * v_heads, hidden, lpool_, "ssm_beta_alpha.weight");
    w.ssm_out = load_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hidden, vd,
                          lpool_, "ssm_out.weight");
    w.conv_w = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnConvW),
                            conv_ch * g_.conv_k, lpool_, "ssm_conv1d.weight", true);
    w.conv_b = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnConvB), conv_ch,
                            lpool_, "ssm_conv1d.bias", false);
    w.a_log = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnAlog), v_heads,
                           lpool_, "ssm_a", true);
    w.dt_bias = load_f32_vec(layer_dt_bias_name(prefix), v_heads, lpool_, "ssm_dt.bias", false);
    w.ssm_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnNorm), hd_v,
                              lpool_, "ssm_norm.weight", true);
    w.qkvz_out = lalloc(2 * kd + 2 * vd, "tp_gdn_qkvz_out");
    w.ba = lalloc(2ull * v_heads, "tp_gdn_ba");
    w.alpha = lalloc(v_heads, "tp_gdn_alpha");
    w.beta = lalloc(v_heads, "tp_gdn_beta");
    w.conv_out = lalloc(conv_ch, "tp_gdn_conv_out");
    w.qrep = lalloc(static_cast<std::size_t>(v_heads) * g_.gdn_hd_k, "tp_gdn_qrep");
    w.krep = lalloc(static_cast<std::size_t>(v_heads) * g_.gdn_hd_k, "tp_gdn_krep");
    w.head_out = lalloc(static_cast<std::size_t>(v_heads) * hd_v, "tp_gdn_head_out");
    w.gated = lalloc(vd, "tp_gdn_gated");
  }
}

void TpFastForward::load_moe(std::uint32_t l) {
  MoeW& m = moe_;
  m = MoeW{};
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint64_t n_experts = md.n_experts;
  const std::uint32_t top_k = md.experts_per_token;
  const std::string router_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeGate);
  m.router = load_full(router_name, n_experts, hidden, lpool_, "ffn_gate_inp.weight");
  if (md.shared_experts > 0) {
    m.has_shared = true;
    m.shared_router = load_full(shared_router_gate_name(router_name), 1, hidden, lpool_,
                                "ffn_gate_inp_shexp.weight");
    m.sw = md.intermediate;
    const std::string sg_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedGate);
    const std::string su_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedUp);
    const std::string sd_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedDown);
    const parallel::TpWeightView vg = tp_.view(sg_name, hidden, m.sw);
    const parallel::TpWeightView vu = tp_.view(su_name, hidden, m.sw);
    const parallel::TpWeightView vd = tp_.view(sd_name, m.sw, hidden);
    const bool shared_split = vg.mode == parallel::TpShardMode::RowSplit &&
                              vu.mode == parallel::TpShardMode::RowSplit &&
                              vd.mode == parallel::TpShardMode::ColSplit;
    if (shared_split) {
      if (!vg.owned || !vu.owned || !vd.owned) {
        throw Error(Error::Code::Contract, "gpu_model tp: shared expert not owned",
                    "layer=" + std::to_string(l));
      }
      if (vg.rows_begin >= vg.rows_end || vg.rows_end > m.sw ||
          vu.rows_begin != vg.rows_begin || vu.rows_end != vg.rows_end ||
          vd.cols_begin != vg.rows_begin || vd.cols_end != vg.rows_end) {
        throw Error(Error::Code::Contract, "gpu_model tp: shared expert shard ranges misaligned",
                    "layer=" + std::to_string(l));
      }
      m.shared_split = true;
      m.sw_local = static_cast<std::uint32_t>(vg.rows_end - vg.rows_begin);
      WInfo ig = get_weight(sg_name, m.sw, hidden, lpool_, "ffn_gate_shexp.weight");
      WInfo iu = get_weight(su_name, m.sw, hidden, lpool_, "ffn_up_shexp.weight");
      WInfo id = get_weight(sd_name, hidden, m.sw, lpool_, "ffn_down_shexp.weight");
      if (ig.local_rows != m.sw_local || ig.local_cols != hidden ||
          iu.local_rows != m.sw_local || iu.local_cols != hidden ||
          id.local_rows != hidden || id.local_cols != m.sw_local) {
        throw Error(Error::Code::Contract, "gpu_model tp: shared expert local shape mismatch",
                    "layer=" + std::to_string(l));
      }
      m.s_gate = ig.w;
      m.s_up = iu.w;
      m.s_down = id.w;
    } else {
      m.shared_split = false;
      m.sw_local = m.sw;
      m.s_gate = load_full(sg_name, m.sw, hidden, lpool_, "ffn_gate_shexp.weight");
      m.s_up = load_full(su_name, m.sw, hidden, lpool_, "ffn_up_shexp.weight");
      m.s_down = load_full(sd_name, hidden, m.sw, lpool_, "ffn_down_shexp.weight");
    }
  }
  m.exp_w = md.intermediate;
  const std::string gate_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpGateUp);
  m.gate_exps = make_exps(gate_name, n_experts, m.exp_w, hidden, "ffn_gate_exps.weight");
  m.up_exps =
      make_exps(moe_up_exps_name(gate_name), n_experts, m.exp_w, hidden, "ffn_up_exps.weight");
  m.down_exps = make_exps(adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpDown), n_experts,
                          hidden, m.exp_w, "ffn_down_exps.weight");
  m.logits = lalloc(n_experts, "tp_moe_logits");
  m.g = lalloc(m.exp_w, "tp_moe_g");
  m.u = lalloc(m.exp_w, "tp_moe_u");
  m.prod = lalloc(m.exp_w, "tp_moe_prod");
  m.y_e = lalloc(hidden, "tp_moe_y_e");
  if (m.has_shared) {
    m.sh = lalloc(hidden, "tp_moe_sh");
    m.sg = lalloc(m.sw_local, "tp_moe_sg");
    m.su = lalloc(m.sw_local, "tp_moe_su");
    m.sp = lalloc(m.sw_local, "tp_moe_sp");
    m.sscore = lalloc(1, "tp_moe_sscore");
    m.sgate = lalloc(1, "tp_moe_sgate");
  }
  m.d_expert =
      static_cast<std::int32_t*>(lpool_.alloc(top_k * sizeof(std::int32_t), "tp_moe_d_expert"));
  m.d_weight = lalloc(top_k, "tp_moe_d_weight");
  m.h_expert.assign(top_k, -1);
  m.h_weight.assign(top_k, 0.0f);
  ck(cudaMemsetAsync(m.d_expert, 0xFF, top_k * sizeof(std::int32_t), 0), "tp moe memset expert");
}

// ---- 层状态 ----

void TpFastForward::launch_expand_kv(FullW& w, std::uint32_t p_begin, std::uint32_t p_count) {
  if (p_count == 0) return;
  const std::uint64_t total = static_cast<std::uint64_t>(p_count) * w.heads_local * g_.head_dim;
  if (total == 0) return;
  const int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
  const int p_begin_i = static_cast<int>(p_begin);
  const int p_count_i = static_cast<int>(p_count);
  expand_kv_map_kernel<<<blocks, threads, 0, 0>>>(
      w.kv_keys, w.rep_keys, p_begin_i, p_count_i, static_cast<int>(w.heads_local),
      static_cast<int>(g_.head_dim), static_cast<int>(w.kv_local_dim), static_cast<int>(w.gqa),
      static_cast<int>(w.q_head_base), static_cast<int>(w.kv_head_base));
  ck(cudaGetLastError(), "tp expand keys launch");
  expand_kv_map_kernel<<<blocks, threads, 0, 0>>>(
      w.kv_values, w.rep_values, p_begin_i, p_count_i, static_cast<int>(w.heads_local),
      static_cast<int>(g_.head_dim), static_cast<int>(w.kv_local_dim), static_cast<int>(w.gqa),
      static_cast<int>(w.q_head_base), static_cast<int>(w.kv_head_base));
  ck(cudaGetLastError(), "tp expand values launch");
}

void TpFastForward::prepare_state(std::uint32_t l, bool full) {
  if (full) {
    FullW& w = full_;
    const std::size_t n = static_cast<std::size_t>(pos_base_) * w.kv_local_dim;
    GpuModelState::FullSlot& fs = st_.full[l];
    if (fs.keys.size() != n || fs.values.size() != n) {
      throw Error(Error::Code::Contract, "gpu_model tp: full-attn KV cache size mismatch",
                  "layer=" + std::to_string(l) + " keys=" + std::to_string(fs.keys.size()) +
                      " values=" + std::to_string(fs.values.size()) +
                      " expected=" + std::to_string(n));
    }
    if (n > 0) {
      h2d(w.kv_keys, fs.keys.data(), n * sizeof(float), "tp kv keys H2D");
      h2d(w.kv_values, fs.values.data(), n * sizeof(float), "tp kv values H2D");
      launch_expand_kv(w, 0, pos_base_);
    }
    if (g_.indexer) {
      const std::size_t ni = static_cast<std::size_t>(pos_base_) * g_.idx_dim;
      if (fs.indexer_keys.size() != ni) {
        throw Error(Error::Code::Contract,
                    "gpu_model tp: full-attn indexer KV cache size mismatch",
                    "layer=" + std::to_string(l) +
                        " got=" + std::to_string(fs.indexer_keys.size()) +
                        " expected=" + std::to_string(ni));
      }
      sd_.indexer_keys =
          lalloc(static_cast<std::size_t>(max_pos_) * g_.idx_dim, "tp_indexer_keys");
      if (ni > 0) {
        h2d(sd_.indexer_keys, fs.indexer_keys.data(), ni * sizeof(float),
            "tp indexer keys H2D");
      }
    }
  } else {
    const std::size_t nh = static_cast<std::size_t>(g_.conv_k - 1) * g_.conv_ch;
    const std::size_t ns =
        static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k;
    sd_.conv_hist = lalloc(nh, "tp_gdn_conv_hist");
    sd_.ssm = lalloc(ns, "tp_gdn_ssm");
    GpuModelState::GdnSlot& gs = st_.gdn[l];
    if (gs.conv_hist.size() == nh) {
      h2d(sd_.conv_hist, gs.conv_hist.data(), nh * sizeof(float), "tp gdn conv_hist H2D");
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.conv_hist, static_cast<std::int64_t>(nh));
    } else {
      throw Error(Error::Code::Contract, "gpu_model tp: GDN conv_hist size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.conv_hist.size()) +
                      " expected=" + std::to_string(nh));
    }
    if (gs.ssm.size() == ns) {
      h2d(sd_.ssm, gs.ssm.data(), ns * sizeof(float), "tp gdn ssm H2D");
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.ssm, static_cast<std::int64_t>(ns));
    } else {
      throw Error(Error::Code::Contract, "gpu_model tp: GDN ssm size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.ssm.size()) +
                      " expected=" + std::to_string(ns));
    }
  }
}

void TpFastForward::writeback_state(std::uint32_t l, bool full) {
  if (full) {
    FullW& w = full_;
    GpuModelState::FullSlot& fs = st_.full[l];
    const std::size_t n = static_cast<std::size_t>(max_pos_) * w.kv_local_dim;
    fs.keys.assign(n, 0.0f);
    fs.values.assign(n, 0.0f);
    ck(cudaMemcpyAsync(fs.keys.data(), w.kv_keys, n * sizeof(float), cudaMemcpyDeviceToHost, 0),
       "tp kv keys D2H");
    ck(cudaMemcpyAsync(fs.values.data(), w.kv_values, n * sizeof(float), cudaMemcpyDeviceToHost,
                       0),
       "tp kv values D2H");
    if (g_.indexer) {
      const std::size_t ni = static_cast<std::size_t>(max_pos_) * g_.idx_dim;
      fs.indexer_keys.assign(ni, 0.0f);
      ck(cudaMemcpyAsync(fs.indexer_keys.data(), sd_.indexer_keys, ni * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "tp indexer keys D2H");
    } else {
      // 与单卡 fast state_cache_commit 对齐：非 indexer profile 清空 indexer_keys。
      fs.indexer_keys.clear();
    }
  } else {
    GpuModelState::GdnSlot& gs = st_.gdn[l];
    const std::size_t nh = static_cast<std::size_t>(g_.conv_k - 1) * g_.conv_ch;
    const std::size_t ns =
        static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k;
    gs.conv_hist.assign(nh, 0.0f);
    gs.ssm.assign(ns, 0.0f);
    ck(cudaMemcpyAsync(gs.conv_hist.data(), sd_.conv_hist, nh * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "tp gdn conv_hist D2H");
    ck(cudaMemcpyAsync(gs.ssm.data(), sd_.ssm, ns * sizeof(float), cudaMemcpyDeviceToHost, 0),
       "tp gdn ssm D2H");
  }
}

// ---- 单层 mixer / MoE ----

void TpFastForward::gdn_step(const float* xn, float* out) {
  GdnW& w = gdn_;
  const std::uint32_t kd = g_.kd;
  const std::uint32_t vd = g_.vd;
  const std::uint32_t conv_ch = g_.conv_ch;
  const std::uint32_t K = g_.conv_k;
  const std::uint32_t v_heads = g_.gdn_v_heads;
  const std::uint32_t k_heads = g_.gdn_k_heads;
  const std::uint32_t hd_k = g_.gdn_hd_k;
  const std::uint32_t hd_v = g_.gdn_hd_v;
  gemv_dev(w.qkvz, xn, w.qkvz_out);
  glue::gdn_conv1d_silu(w.qkvz_out, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K, w.conv_out,
                        nullptr);
  glue::gdn_hist_shift(sd_.conv_hist, w.qkvz_out, conv_ch, K, nullptr);
  gemv_dev(w.beta_alpha, xn, w.ba);
  kernels::gpu_gdn_gate(w.ba, w.a_log, w.dt_bias, v_heads, w.alpha, w.beta, nullptr);
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));
  kernels::gpu_l2norm_scaled(w.conv_out, k_heads, hd_k, 1.0e-6f, qk_scale, nullptr);
  kernels::gpu_l2norm_scaled(w.conv_out + kd, k_heads, hd_k, 1.0e-6f, 1.0f, nullptr);
  glue::expand_heads(w.conv_out, w.qrep, k_heads, v_heads, hd_k, nullptr);
  glue::expand_heads(w.conv_out + kd, w.krep, k_heads, v_heads, hd_k, nullptr);
  kernels::gpu_gdn_state_step(w.qrep, w.krep, w.conv_out + 2 * kd, w.alpha, w.beta, sd_.ssm,
                             v_heads, hd_v, hd_k, w.head_out, nullptr);
  kernels::gpu_gdn_out_norm(w.head_out, w.qkvz_out + 2 * kd + vd, w.ssm_norm, v_heads, hd_v,
                            g_.eps, w.gated, nullptr);
  gemv_dev(w.ssm_out, w.gated, out);
}

void TpFastForward::full_attn_step(std::uint32_t pos, const float* xn, float* out) {
  FullW& w = full_;
  const std::uint32_t n_heads = g_.n_heads;
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t n_pos = pos + 1;
  const std::int64_t ipos = static_cast<std::int64_t>(pos);
  if (w.q_head_base + w.heads_local > n_heads) {
    throw Error(Error::Code::Internal, "gpu_model tp: local q heads overflow");
  }

  gemv_dev(w.attn_q, xn, w.qgate);
  float* k_slot = w.kv_keys + static_cast<std::size_t>(pos) * w.kv_local_dim;
  gemv_dev(w.attn_k, xn, k_slot);
  kernels::gpu_rmsnorm(k_slot, w.k_norm, w.kv_heads_local, hd, g_.eps, k_slot, nullptr);
  kernels::gpu_rope_partial_neox(nullptr, k_slot, 0, w.kv_heads_local, hd, g_.rotary_dim,
                                 g_.rope_theta, ipos, nullptr);
  gemv_dev(w.attn_v, xn, w.kv_values + static_cast<std::size_t>(pos) * w.kv_local_dim);

  // M6-2：indexer q/k（replicated 全权重，各 rank 本地计算，与单卡 fast 同序同公式）；
  // indexer K 每个 token 都写入本地状态缓存（供跨阈值/多步 decode 使用）。
  if (g_.indexer) {
    const std::uint32_t idx_heads = g_.idx_heads;
    const std::uint32_t idx_dim = g_.idx_dim;
    float* ik_slot = sd_.indexer_keys + static_cast<std::size_t>(pos) * idx_dim;
    gemv_dev(w.idx_q, xn, w.idx_q_buf);
    gemv_dev(w.idx_k, xn, ik_slot);
    kernels::gpu_rmsnorm(w.idx_q_buf, w.idx_q_norm, idx_heads, idx_dim, g_.eps, w.idx_q_buf,
                         nullptr);
    kernels::gpu_rope_partial_neox(w.idx_q_buf, nullptr, idx_heads, 0, idx_dim, idx_dim,
                                   g_.rope_theta, ipos, nullptr);
    kernels::gpu_rmsnorm(ik_slot, w.idx_k_norm, 1, idx_dim, g_.eps, ik_slot, nullptr);
    kernels::gpu_rope_partial_neox(nullptr, ik_slot, 0, 1, idx_dim, idx_dim, g_.rope_theta,
                                   ipos, nullptr);
  }

  glue::deinterleave_qgate(w.qgate, w.q_buf, w.gate_buf, w.heads_local, hd, nullptr);
  kernels::gpu_rmsnorm(w.q_buf, w.q_norm, w.heads_local, hd, g_.eps, w.q_buf, nullptr);
  kernels::gpu_rope_partial_neox(w.q_buf, nullptr, w.heads_local, 0, hd, g_.rotary_dim,
                                 g_.rope_theta, ipos, nullptr);

  // QSA 稀疏：仅 n_pos > qsa_topk 时启用（与单卡 fast 同条件）；各 rank 选中块一致。
  const unsigned char* dmask = nullptr;
  if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
    const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
    const std::uint32_t n_blocks = pos / compress + 1;
    if (n_blocks > w.qsa_nblocks_max) {
      throw Error(Error::Code::Internal, "gpu_model tp: qsa n_blocks overflow");
    }
    kernels::gpu_qsa_select_blocks(w.idx_q_buf, sd_.indexer_keys, n_pos, pos, g_.idx_heads,
                                   g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores,
                                   w.qsa_picked, w.qsa_count, nullptr);
    ck(cudaMemcpyAsync(w.h_picked.data(), w.qsa_picked, n_blocks * sizeof(int),
                       cudaMemcpyDeviceToHost, 0),
       "tp qsa picked D2H");
    ck(cudaMemcpyAsync(w.h_count.data(), w.qsa_count, sizeof(std::int64_t),
                       cudaMemcpyDeviceToHost, 0),
       "tp qsa count D2H");
    ck(cudaStreamSynchronize(0), "tp qsa mask sync");
    for (std::uint32_t i = 0; i < n_pos; ++i) w.h_mask[i] = 0;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
      if (!w.h_picked[b]) continue;
      const std::uint32_t begin = b * compress;
      const std::uint32_t end = std::min((b + 1) * compress, n_pos);
      for (std::uint32_t q = begin; q < end; ++q) w.h_mask[q] = 1;
    }
    h2d(w.pos_mask, w.h_mask.data(), n_pos, "tp pos_mask H2D");
    dmask = w.pos_mask;
  }

  // 把本 token 的本地 KV 按 GQA 映射展开到本地 q-head 视图（历史位置已在 prepare/前步展开）。
  launch_expand_kv(w, pos, 1);
  kernels::gpu_full_attn(w.q_buf, w.rep_keys, w.rep_values, n_pos, w.heads_local,
                         w.heads_local, hd, w.attn_out, w.gate_buf, w.y, dmask, nullptr);

  if (w.attn_o_split) {
    const std::uint64_t offset = w.attn_o_cols_begin - w.comb_base;
    gemv_dev(w.attn_o, w.y + offset, out);
    parallel::tp_allreduce_sum(rt_, out, g_.hidden);
  } else {
    gemv_dev(w.attn_o, w.y, out);
  }
}

void TpFastForward::moe_step(const float* xn, float* out) {
  MoeW& m = moe_;
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t top_k = md.experts_per_token;
  gemv_dev(m.router, xn, m.logits);
  kernels::gpu_moe_route(m.logits, static_cast<std::int64_t>(md.n_experts),
                         static_cast<std::int64_t>(top_k), md.score_function == "sigmoid",
                         static_cast<std::int64_t>(md.n_group),
                         static_cast<std::int64_t>(md.topk_group), md.renormalize, m.d_expert,
                         m.d_weight, nullptr);
  ck(cudaMemcpyAsync(m.h_expert.data(), m.d_expert, top_k * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost, 0),
     "tp moe expert D2H");
  ck(cudaMemcpyAsync(m.h_weight.data(), m.d_weight, top_k * sizeof(float),
                     cudaMemcpyDeviceToHost, 0),
     "tp moe weight D2H");
  ck(cudaStreamSynchronize(0), "tp moe route sync");
  ++route_syncs_;

  glue::zero_fill(out, hidden);
  for (std::uint32_t i = 0; i < top_k; ++i) {
    const std::int32_t e = m.h_expert[i];
    if (e < 0) continue;
    const std::uint64_t ue = static_cast<std::uint64_t>(e);
    if (ue >= md.n_experts) {
      throw Error(Error::Code::Contract, "gpu_model tp: moe route expert out of range",
                  std::to_string(e));
    }
    if (!tp_.owns_expert(static_cast<std::uint32_t>(ue))) continue;
    const void* dg = expert_slice(m.gate_exps, ue, m.cache_gate, "tp_exp_gate");
    const void* du = expert_slice(m.up_exps, ue, m.cache_up, "tp_exp_up");
    const void* dd = expert_slice(m.down_exps, ue, m.cache_down, "tp_exp_down");
    slice_gemv(m.gate_exps, dg, xn, m.g);
    slice_gemv(m.up_exps, du, xn, m.u);
    glue::silu_mul(m.g, m.u, m.prod, m.exp_w, nullptr);
    slice_gemv(m.down_exps, dd, m.prod, m.y_e);
    glue::add_scaled_dev(out, m.y_e, m.d_weight + i, hidden, nullptr);
  }
  if (m.has_shared) {
    gemv_dev(m.shared_router, xn, m.sscore);
    kernels::gpu_sigmoid(m.sscore, m.sgate, 1, nullptr);
    gemv_dev(m.s_gate, xn, m.sg);
    gemv_dev(m.s_up, xn, m.su);
    glue::silu_mul(m.sg, m.su, m.sp, m.sw_local, nullptr);
    gemv_dev(m.s_down, m.sp, m.sh);
    if (m.shared_split) {
      glue::add_scaled_dev(out, m.sh, m.sgate, hidden, nullptr);
    }
  }
  // routed（专家分片 partial）与 shared 分片合并后 1 次 allreduce(hidden)；
  // 条件与旧实现一致：tp > 1 或 shared 按分片切分。
  if (tp_.tp() > 1 || (m.has_shared && m.shared_split)) {
    parallel::tp_allreduce_sum(rt_, out, hidden);
  }
  if (m.has_shared && !m.shared_split) {
    glue::add_scaled_dev(out, m.sh, m.sgate, hidden, nullptr);
  }
}

// M8-3：整块 partial_out[ntok*hidden] 的分块 allreduce。RankRuntime 的 allreduce 需要
// 交换池容纳 4*tp*chunk 字节（one-shot 为 4*tp*bytes）；长 ntok 时单次整块会超出
// 测试/Engine 当前 32 MiB 交换池，因此按 options().exchange_pool_bytes 保守分块，所有
// rank 用相同参数（ntok/hidden/tp/pool 一致）得到相同的分块序列，不死锁。单小块
// （如真实 3-token 强制批量 24 KiB）仍为 1 次调用。
void TpFastForward::allreduce_batch(float* buf, std::size_t n_floats) {
  if (n_floats == 0) return;
  const std::size_t tp = tp_.tp() > 0 ? tp_.tp() : 1u;
  const std::size_t pool = rt_.options().exchange_pool_bytes;
  // 每块保证 4*tp*chunk_bytes <= pool/2（chunk 取 4 float 的倍数）。
  std::size_t max_floats = (pool / (8u * tp)) / sizeof(float);
  max_floats = (max_floats / 4u) * 4u;
  if (max_floats < 4u) max_floats = 4u;
  std::size_t off = 0;
  while (off < n_floats) {
    const std::size_t n = std::min<std::size_t>(max_floats, n_floats - off);
    parallel::tp_allreduce_sum(rt_, buf + off, n);
    off += n;
  }
}

// M8-3（T-38）+ M9-3（T-50）：TP 路径 MoE 预填批处理（逐位对齐版）。
//   Xb [ntok, hidden]（ffn 输入 mixed，由调用方在 token 遍历阶段写入）→
//   out_b [ntok, hidden]：本地 routed partial（仅 owned 专家）+ shared（按旧 TP 规则）
//   合并后整块做一次（或按交换池分块）设备 allreduce，与旧逐 token 路径逐位等价：
//     * 旧：每 token out = Σ_{slot i, owned e_i} w_i * expert_e_i(x) + (shared_split ? sh*σ : 0)
//           一次 allreduce(hidden)，再对 Replicated shared 加 sh*σ；
//     * 新：每 owned 专家 e 收集选择它的 token，gather→gate/up/silu/down→
//           glue::scatter_store_rows 写入 slot-major yslot[slot, ntok, hidden]；全部专家后
//           按 slot k = 0..top_k-1 升序用 glue::add_scaled_rows_dev（显式 fmaf，对齐旧
//           glue::add_scaled_dev 在 -fmad=true 下的 FFMA）逐 slot 累加到 out_b；无效槽位
//           （e<0 或非 owns_expert）wslot=0 且 yslot 行清零（fmaf(0,0,out)=out，有限值不变）；
//       shared 同样用 glue::add_scaled_rows_dev 批量加入（split 时在 allreduce 前，
//       replicated 时在 allreduce 后），与旧路径同 FFMA 口径与先后顺序。
//   allreduce 的跨 rank 求和顺序由 RankRuntime 固定为 rank0..R-1 升序（one-shot / pushreduce /
//   HostStaging 同序，见 src/parallel/cuda_exchange.cu 与 rank_runtime.cpp 的 M9-3 注释），
//   逐元素结果与集合实现/chunk/消息长度无关；本函数不改集合调用次数/参数（所有 rank 同序同参）。
void TpFastForward::moe_batch_step(const float* Xb, float* out_b) {
  MoeW& m = moe_;
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t top_k = md.experts_per_token;
  const std::uint64_t n_experts = md.n_experts;
  const std::int64_t mtok = static_cast<std::int64_t>(ntok_);
  const std::int64_t tk = static_cast<std::int64_t>(top_k);

  // 1) router logits [ntok, n_experts] → route_multi → 一次 D2H + stream sync/层。
  float* batch_logits = lalloc(ntok_ * n_experts, "tp_moe_batch_logits");
  gemv_multi_dev(m.router, Xb, mtok, batch_logits);
  std::int32_t* d_sel =
      static_cast<std::int32_t*>(lpool_.alloc(ntok_ * top_k * sizeof(std::int32_t),
                                              "tp_moe_batch_sel"));
  float* d_selw = lalloc(ntok_ * top_k, "tp_moe_batch_selw");
  // route_multi 与 gpu_moe_route 一致：未写槽位不修改，先填 -1 哨兵（group 过滤可能 < top_k）。
  ck(cudaMemsetAsync(d_sel, 0xFF, ntok_ * top_k * sizeof(std::int32_t), 0),
     "tp moe batch sel memset");
  kernels::gpu_moe_route_multi(batch_logits, mtok, static_cast<std::int64_t>(n_experts), tk,
                               md.score_function == "sigmoid", static_cast<std::int64_t>(md.n_group),
                               static_cast<std::int64_t>(md.topk_group), md.renormalize, d_sel,
                               d_selw, nullptr);
  std::vector<std::int32_t> h_sel(ntok_ * top_k);
  std::vector<float> h_selw(ntok_ * top_k);
  ck(cudaMemcpyAsync(h_sel.data(), d_sel, h_sel.size() * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost, 0),
     "tp moe batch expert D2H");
  ck(cudaMemcpyAsync(h_selw.data(), d_selw, h_selw.size() * sizeof(float),
                     cudaMemcpyDeviceToHost, 0),
     "tp moe batch weight D2H");
  ck(cudaStreamSynchronize(0), "tp moe batch route sync");
  ++route_syncs_;

  // 2) host 按 owned 专家分组（跳过 e<0 与非 owns_expert）；M9-3：slot-major 权重与行号。
  const std::size_t total_slots = ntok_ * top_k;
  if (total_slots > static_cast<std::size_t>(0x7fffffff)) {
    throw Error(Error::Code::Contract, "gpu_model tp: moe batch slots overflow");
  }
  std::vector<std::uint32_t> counts(n_experts, 0);
  for (std::size_t t = 0; t < ntok_; ++t) {
    for (std::uint32_t k = 0; k < top_k; ++k) {
      const std::int32_t e = h_sel[t * top_k + k];
      if (e < 0) continue;
      if (static_cast<std::uint64_t>(e) >= n_experts) {
        throw Error(Error::Code::Contract, "gpu_model tp: moe batch route expert out of range",
                    std::to_string(e));
      }
      if (!tp_.owns_expert(static_cast<std::uint32_t>(e))) continue;
      // gpu_moe_route/top-k 不会选重复专家；若路由语义被破坏则 scatter_add 唯一 idx
      // 假定失效，显式拒绝（各 rank 路由相同，抛错前未进入集合）。
      for (std::uint32_t k2 = 0; k2 < k; ++k2) {
        if (h_sel[t * top_k + k2] == e) {
          throw Error(Error::Code::Internal,
                      "gpu_model tp: moe batch duplicate expert in route",
                      "token=" + std::to_string(t) + " expert=" + std::to_string(e));
        }
      }
      counts[e]++;
    }
  }
  std::vector<std::uint32_t> offsets(n_experts + 1, 0);
  std::uint32_t max_c = 0;
  for (std::uint64_t e = 0; e < n_experts; ++e) {
    offsets[e + 1] = offsets[e] + counts[e];
    max_c = std::max(max_c, counts[e]);
  }
  const std::size_t total = offsets[n_experts];
  std::vector<std::int32_t> h_atok(total, 0);
  std::vector<std::int32_t> h_arow(total, 0);
  // slot-major 权重 [top_k, ntok]：无效/非 owned 槽位保持 0，对应 yslot 行保持清零。
  std::vector<float> h_wslot(total_slots, 0.0f);
  {
    std::vector<std::uint32_t> cursor(offsets.begin(), offsets.end() - 1);
    for (std::size_t t = 0; t < ntok_; ++t) {
      for (std::uint32_t k = 0; k < top_k; ++k) {
        const std::int32_t e = h_sel[t * top_k + k];
        if (e < 0) continue;
        if (!tp_.owns_expert(static_cast<std::uint32_t>(e))) continue;
        const std::size_t row = static_cast<std::size_t>(k) * ntok_ + t;
        h_wslot[row] = h_selw[t * top_k + k];
        const std::uint32_t pos = cursor[e]++;
        h_atok[pos] = static_cast<std::int32_t>(t);
        h_arow[pos] = static_cast<std::int32_t>(row);
      }
    }
  }
  std::int32_t* d_atok = nullptr;
  std::int32_t* d_arow = nullptr;
  if (total > 0) {
    d_atok = static_cast<std::int32_t*>(lpool_.alloc(total * sizeof(std::int32_t),
                                                     "tp_moe_batch_assign_tok"));
    d_arow = static_cast<std::int32_t*>(lpool_.alloc(total * sizeof(std::int32_t),
                                                     "tp_moe_batch_assign_row"));
    h2d(d_atok, h_atok.data(), total * sizeof(std::int32_t), "tp moe batch assign_tok H2D");
    h2d(d_arow, h_arow.data(), total * sizeof(std::int32_t), "tp moe batch assign_row H2D");
  }
  // M9-3：slot-major 专家输出暂存 [top_k, ntok, hidden] + slot 权重 [top_k, ntok]（本层
  // lpool_，层内复用、下层次 reset 释放；2056 token/top8/hidden2048 时 yslot≈128.5 MiB）。
  float* yslot = lalloc(total_slots * hidden, "tp_moe_batch_yslot");
  float* wslot = lalloc(total_slots, "tp_moe_batch_wslot");
  h2d(wslot, h_wslot.data(), total_slots * sizeof(float), "tp moe batch wslot H2D");

  // 3) 清空 yslot 与输出，逐 owned 专家批量计算并写回 slot-major yslot。
  ck(cudaMemsetAsync(yslot, 0, total_slots * hidden * sizeof(float), 0),
     "tp moe batch yslot zero");
  glue::zero_fill(out_b, mtok * hidden, nullptr);
  float* Xg = nullptr;
  float* bG = nullptr;
  float* bU = nullptr;
  float* bP = nullptr;
  float* bY = nullptr;
  if (max_c > 0) {
    Xg = lalloc(static_cast<std::size_t>(max_c) * hidden, "tp_moe_batch_xg");
    bG = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_g");
    bU = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_u");
    bP = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_prod");
    bY = lalloc(static_cast<std::size_t>(max_c) * hidden, "tp_moe_batch_y");
  }
  for (std::uint64_t e = 0; e < n_experts; ++e) {
    const std::uint32_t me = counts[e];
    if (me == 0) continue;  // 只保留了 owns_expert 的分组
    const std::uint64_t ue = e;
    const std::uint32_t off = offsets[e];
    const std::int64_t me_i = static_cast<std::int64_t>(me);
    const std::int32_t* dtok = d_atok + off;
    const void* dg = expert_slice(m.gate_exps, ue, m.cache_gate, "tp_exp_gate");
    const void* du = expert_slice(m.up_exps, ue, m.cache_up, "tp_exp_up");
    const void* dd = expert_slice(m.down_exps, ue, m.cache_down, "tp_exp_down");
    kernels::gpu_gather_rows_f32(Xb, mtok, hidden, dtok, me_i, Xg, nullptr);
    slice_gemv_multi(m.gate_exps, dg, Xg, me_i, bG);
    slice_gemv_multi(m.up_exps, du, Xg, me_i, bU);
    glue::silu_mul(bG, bU, bP, me_i * static_cast<std::int64_t>(m.exp_w), nullptr);
    slice_gemv_multi(m.down_exps, dd, bP, me_i, bY);
    // M9-3：按 host 构造的 slot*ntok+token 行号写入 slot-major yslot（无同步校验）。
    glue::scatter_store_rows(bY, yslot, d_arow + off, me_i, hidden, nullptr);
  }
  // M9-3：按旧路径槽位顺序（k=0..top_k-1）以 FFMA(fmaf) 口径累积：无效/非 owned 槽位
  // wslot=0 且 yslot 行清零，fmaf(0,0,out)=out（有限值不变）。
  for (std::uint32_t k = 0; k < top_k; ++k) {
    glue::add_scaled_rows_dev(out_b,
                              yslot + static_cast<std::size_t>(k) * ntok_ * hidden,
                              wslot + static_cast<std::size_t>(k) * ntok_,
                              static_cast<std::int64_t>(ntok_),
                              static_cast<std::int64_t>(hidden), nullptr);
  }

  // 4) 共享专家批量（与旧 TP 语义一致：shared_split 在 allreduce 前加入本地 partial，
  //    Replicated shared 在 allreduce 后加入；均用 FFMA 口径 add_scaled_rows_dev）。
  float* sh_b = nullptr;
  float* sgate_b = nullptr;
  if (m.has_shared) {
    float* sc = lalloc(ntok_, "tp_moe_batch_sscore");
    sgate_b = lalloc(ntok_, "tp_moe_batch_sgate");
    float* sg_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sg");
    float* su_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_su");
    float* sp_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sp");
    sh_b = lalloc(ntok_ * hidden, "tp_moe_batch_sh");
    gemv_multi_dev(m.shared_router, Xb, mtok, sc);
    kernels::gpu_sigmoid(sc, sgate_b, mtok, nullptr);
    gemv_multi_dev(m.s_gate, Xb, mtok, sg_b);
    gemv_multi_dev(m.s_up, Xb, mtok, su_b);
    glue::silu_mul(sg_b, su_b, sp_b,
                   static_cast<std::int64_t>(ntok_) * static_cast<std::int64_t>(m.sw_local),
                   nullptr);
    gemv_multi_dev(m.s_down, sp_b, mtok, sh_b);
    if (m.shared_split) {
      glue::add_scaled_rows_dev(out_b, sh_b, sgate_b, static_cast<std::int64_t>(ntok_),
                                static_cast<std::int64_t>(hidden), nullptr);
    }
  }
  if (tp_.tp() > 1 || (m.has_shared && m.shared_split)) {
    allreduce_batch(out_b, ntok_ * static_cast<std::size_t>(hidden));
  }
  if (m.has_shared && !m.shared_split) {
    glue::add_scaled_rows_dev(out_b, sh_b, sgate_b, static_cast<std::int64_t>(ntok_),
                              static_cast<std::int64_t>(hidden), nullptr);
  }
}

// ---- 单层执行 ----

void TpFastForward::run_layer(std::uint32_t l) {
  const Clock::time_point t_layer = Clock::now();
  cur_full_ = g_.layer_full[l];
  lpool_.reset();
  sd_ = StateDev{};
  gdn_ = GdnW{};
  full_ = FullW{};
  moe_ = MoeW{};

  const std::uint32_t hidden = g_.hidden;
  const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);

  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, lpool_,
                                   "hc_attn_norm.weight", true);
  DevWeight up_a_w = load_full(layer_hc_name(prefix, "attn", "up"), width, lowrank, lpool_,
                               "hc_attn_up.weight", true);
  DevWeight di_a_w = load_full(layer_hc_name(prefix, "attn", "down_inject"),
                               lowrank + g_.hc_streams, width, lpool_,
                               "hc_attn_down_inject.weight", true);
  const float* up_a = ensure_f32(up_a_w, lpool_, "hc_attn_up.weight");
  const float* di_a = ensure_f32(di_a_w, lpool_, "hc_attn_down_inject.weight");
  const float* inj_a = di_a + static_cast<std::size_t>(lowrank) * width;

  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, lpool_,
                                   "hc_ffn_norm.weight", true);
  DevWeight up_f_w = load_full(layer_hc_name(prefix, "ffn", "up"), width, lowrank, lpool_,
                               "hc_ffn_up.weight", true);
  DevWeight di_f_w = load_full(layer_hc_name(prefix, "ffn", "down_inject"),
                               lowrank + g_.hc_streams, width, lpool_,
                               "hc_ffn_down_inject.weight", true);
  const float* up_f = ensure_f32(up_f_w, lpool_, "hc_ffn_up.weight");
  const float* di_f = ensure_f32(di_f_w, lpool_, "hc_ffn_down_inject.weight");
  const float* inj_f = di_f + static_cast<std::size_t>(lowrank) * width;

  load_mixer(l, cur_full_, prefix);
  if (!g_.layer_moe[l]) {
    throw Error(Error::Code::Contract, "gpu_model tp: dense FFN not wired on GPU path",
                "layer=" + std::to_string(l));
  }
  load_moe(l);
  prepare_state(l, cur_full_);
  lpool_peak_ = std::max(lpool_peak_, lpool_.total_bytes());

  // M5-1：PLE 层先一次性批量查表（n_tokens×heads 行 → 一次异步 H2D），token 循环内消费。
  if (ple_on_ && ple_.has_layer(l)) {
    ple_.prepare_layer_tokens(l, tokens_.data(), ntok_);
  }
  if (!moe_batch_enabled_) {
    for (std::size_t t = 0; t < ntok_; ++t) {
      const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
      float* stack = stacks_[t];
      // M5-1：PLE 在 PLE 层 attention HC read 之前向残差栈注入（各 rank replicated）。
      if (ple_on_ && ple_.has_layer(l)) {
        ple_.inject_token_prepared(l, t, stack);
      }
      kernels::gpu_hc_read_with_scratch(stack, nm_a, up_a, di_a, inj_a, g_.hc_streams, hidden,
                                        lowrank, 1.0f, g_.eps, mixed_, xn_, lo_, gate_, inject_,
                                        nullptr);
      if (cur_full_) {
        full_attn_step(pos, mixed_, mixer_out_);
      } else {
        gdn_step(mixed_, mixer_out_);
      }
      kernels::gpu_hc_write(stack, mixer_out_, inject_, g_.hc_streams, hidden, nullptr);
      kernels::gpu_hc_read_with_scratch(stack, nm_f, up_f, di_f, inj_f, g_.hc_streams, hidden,
                                        lowrank, 1.0f, g_.eps, mixed_, xn_, lo_, gate_, inject_,
                                        nullptr);
      moe_step(mixed_, ffn_out_);
      kernels::gpu_hc_write(stack, ffn_out_, inject_, g_.hc_streams, hidden, nullptr);
    }
  } else {
    // M8-3：预填批处理。phase1：逐 token attention/GDN + HC 读写，ffn 输入与 inject 存行；
    // phase2：整层一次批量 MoE（含 allreduce）；phase3：逐 token hc_write。
    float* Xb = lalloc(ntok_ * hidden, "tp_moe_batch_xb");
    float* inj_b = lalloc(ntok_ * g_.hc_streams, "tp_moe_batch_inject");
    float* out_b = lalloc(ntok_ * hidden, "tp_moe_batch_outb");
    for (std::size_t t = 0; t < ntok_; ++t) {
      const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
      float* stack = stacks_[t];
      if (ple_on_ && ple_.has_layer(l)) {
        ple_.inject_token_prepared(l, t, stack);
      }
      kernels::gpu_hc_read_with_scratch(stack, nm_a, up_a, di_a, inj_a, g_.hc_streams, hidden,
                                        lowrank, 1.0f, g_.eps, mixed_, xn_, lo_, gate_, inject_,
                                        nullptr);
      if (cur_full_) {
        full_attn_step(pos, mixed_, mixer_out_);
      } else {
        gdn_step(mixed_, mixer_out_);
      }
      kernels::gpu_hc_write(stack, mixer_out_, inject_, g_.hc_streams, hidden, nullptr);
      kernels::gpu_hc_read_with_scratch(stack, nm_f, up_f, di_f, inj_f, g_.hc_streams, hidden,
                                        lowrank, 1.0f, g_.eps, Xb + t * hidden, xn_, lo_, gate_,
                                        inj_b + t * g_.hc_streams, nullptr);
    }
    moe_batch_step(Xb, out_b);
    lpool_peak_ = std::max(lpool_peak_, lpool_.total_bytes());
    ++moe_batch_layers_;
    ++moe_batch_calls_;
    moe_batch_tokens_ += ntok_;
    for (std::size_t t = 0; t < ntok_; ++t) {
      kernels::gpu_hc_write(stacks_[t], out_b + t * hidden, inj_b + t * g_.hc_streams,
                            g_.hc_streams, hidden, nullptr);
    }
  }
  writeback_state(l, cur_full_);

  if (progress_) {
    ck(cudaStreamSynchronize(0), "gpu_model tp: layer sync");
    const double lms = ms_since(t_layer);
    const double tot = ms_since(run_t0_);
    std::fprintf(stderr, "[gpu-model-tp-fast] rank=%u layer %2u/%u %s %s %.0f ms (cum %.1f s)\n",
                 tp_.tp_rank(), l, g_.n_layers, cur_full_ ? "full" : "gdn ",
                 g_.layer_moe[l] ? "moe" : "dns", lms, tot / 1000.0);
    std::fflush(stderr);
  }
}

// ---- final HC + lm_head ----

void TpFastForward::finish() {
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
  DevWeight up_w = load_full(final_hc_name(final_norm_name, "up"), width, lowrank, ppool_,
                             "output_hc_up.weight", true);
  DevWeight down_w = load_full(final_hc_name(final_norm_name, "down"), lowrank, width, ppool_,
                               "output_hc_down.weight", true);
  const float* up = ensure_f32(up_w, ppool_, "output_hc_up.weight");
  const float* down = ensure_f32(down_w, ppool_, "output_hc_down.weight");
  for (std::size_t t = 0; t < ntok_; ++t) {
    kernels::gpu_hc_read_with_scratch(stacks_[t], nm, up, down, nullptr, streams, hidden, lowrank,
                                      1.0f, g_.eps, finals_[t], xn_, lo_, gate_, nullptr,
                                      nullptr);
  }
  if (last_hidden_ != nullptr) {
    last_hidden_->assign(hidden, 0.0f);
    ck(cudaMemcpyAsync(last_hidden_->data(), finals_[ntok_ - 1], hidden * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "tp final hidden D2H");
  }
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    WInfo lm = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
    float* d_whole = palloc(g_.vocab, "tp_logits");
    if (lm.mode == parallel::TpShardMode::RowSplit) {
      const std::uint64_t nloc = lm.local_rows;
      if (nloc == 0 || lm.local_cols != hidden) {
        throw Error(Error::Code::Contract, "gpu_model tp: lm_head local shape mismatch");
      }
      float* d_local = palloc(static_cast<std::size_t>(nloc), "tp_local_logits");
      gemv_dev(lm.w, finals_[ntok_ - 1], d_local);
      const int dev = rt_.options().topology.device_ids.empty()
                          ? static_cast<int>(rt_.rank())
                          : rt_.options().topology.device_ids[rt_.rank()];
      DeviceBuffer lb(d_local, static_cast<std::size_t>(nloc) * sizeof(float), dev);
      DeviceBuffer wb(d_whole, static_cast<std::size_t>(g_.vocab) * sizeof(float), dev);
      parallel::tp_allgather_rows(rt_, lb, wb);
    } else if (lm.mode == parallel::TpShardMode::Replicated) {
      gemv_dev(lm.w, finals_[ntok_ - 1], d_whole);
    } else {
      throw Error(Error::Code::Contract, "gpu_model tp: unexpected lm_head shard mode",
                  parallel::to_string(lm.mode));
    }
    logits_->assign(g_.vocab, 0.0f);
    ck(cudaMemcpyAsync(logits_->data(), d_whole,
                       static_cast<std::size_t>(g_.vocab) * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "tp logits D2H");
  }
  ck(cudaStreamSynchronize(0), "gpu_model tp: final sync");
  ppool_bytes_ = ppool_.total_bytes();
}

void TpFastForward::run() {
  if (!g_.hc) {
    throw Error(Error::Code::Contract, "gpu_model tp: only HC path is wired");
  }
  if (tokens_.empty()) return;
  ntok_ = tokens_.size();
  pos_base_ = st_.position;
  max_pos_ = pos_base_ + static_cast<std::uint32_t>(ntok_);
  progress_ = std::getenv("PT10_GPU_PROGRESS") != nullptr;
  stats_ = std::getenv("PT10_GPU_STATS") != nullptr;
  moe_batch_mode_ = parse_moe_batch_mode();
  moe_batch_enabled_ = moe_batch_mode_ == MoeBatchMode::On ||
                       (moe_batch_mode_ == MoeBatchMode::Auto && ntok_ >= kMoeBatchThreshold);
  rounds_start_ = rt_.exchange_rounds();
  bytes_start_ = rt_.exchange_bytes();
  {
    TpWeightCache& wc = tp_weight_cache();
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    epoch_ = ++wc.epoch;
  }
  cache_t0_info_ = gpu_tp_weight_cache_info();

  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t hcw = g_.hc_width;
  mixed_ = palloc(hidden, "mixed");
  mixer_out_ = palloc(hidden, "mixer_out");
  ffn_out_ = palloc(hidden, "ffn_out");
  inject_ = palloc(g_.hc_streams, "inject");
  xn_ = palloc(hcw, "hc_xn");
  lo_ = palloc(g_.hc_lowrank, "hc_lo");
  gate_ = palloc(hcw, "hc_gate");
  stacks_.resize(ntok_);
  finals_.resize(ntok_);
  for (std::size_t t = 0; t < ntok_; ++t) {
    stacks_[t] = palloc(hcw, "stack");
    finals_[t] = palloc(hidden, "final");
  }
  ppool_bytes_ = ppool_.total_bytes();
  if (gpu_ple_env_enabled()) {
    ple_.begin(g_, p_, w_, st_, pos_base_);
    ple_on_ = ple_.active();
  }
  init_embedding();
  run_t0_ = Clock::now();
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) run_layer(l);
  st_.position += static_cast<std::uint32_t>(ntok_);
  const Clock::time_point t_final = Clock::now();
  finish();
  if (ple_on_) ple_.commit_to_state(st_);
  if (stats_) {
    const std::uint64_t rounds = rt_.exchange_rounds() - rounds_start_;
    const std::uint64_t xbytes = rt_.exchange_bytes() - bytes_start_;
    std::fprintf(stderr,
                 "[gpu-model-tp-fast] rank=%u tp=%u layers=%u tokens=%zu bytes_uploaded=%.1f MB "
                 "expert_slices=%zu route_syncs=%zu lpool_peak=%.1f MB ppool=%.1f MB "
                 "rounds=%llu exchange_bytes=%llu layers_wall=%.1f ms final_wall=%.1f ms "
                 "moe_batch_layers=%zu moe_batch_calls=%zu moe_batch_tokens=%zu\n",
                 tp_.tp_rank(), tp_.tp(), g_.n_layers, ntok_,
                 static_cast<double>(bytes_uploaded_) / 1048576.0, expert_slices_, route_syncs_,
                 static_cast<double>(lpool_peak_) / 1048576.0,
                 static_cast<double>(ppool_bytes_) / 1048576.0, (unsigned long long)rounds,
                 (unsigned long long)xbytes,
                 std::chrono::duration<double, std::milli>(t_final - run_t0_).count(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t_final).count(),
                 moe_batch_layers_, moe_batch_calls_, moe_batch_tokens_);
    const GpuTpWeightCacheInfo ci = gpu_tp_weight_cache_info();
    const auto tpc_delta = [](std::size_t a, std::size_t b) { return a >= b ? a - b : 0; };
    std::fprintf(stderr,
                 "[gpu-model-tp-cache] rank=%u hits=%zu misses=%zu bytes_saved=%.1f MB "
                 "cache=%.1f MB cache_device=%.1f MB cache_budget=%.1f MB entries=%zu "
                 "evicted_entries=%zu evicted_bytes=%.1f MB fallbacks=%zu "
                 "fallback_bytes=%.1f MB\n",
                 tp_.tp_rank(), tpc_delta(ci.hits, cache_t0_info_.hits),
                 tpc_delta(ci.misses, cache_t0_info_.misses),
                 static_cast<double>(tpc_delta(ci.bytes_saved, cache_t0_info_.bytes_saved)) /
                     1048576.0,
                 static_cast<double>(ci.entry_bytes) / 1048576.0,
                 static_cast<double>(ci.slab_bytes) / 1048576.0,
                 static_cast<double>(ci.budget_bytes) / 1048576.0, ci.entry_count,
                 tpc_delta(ci.evictions, cache_t0_info_.evictions),
                 static_cast<double>(tpc_delta(ci.evicted_bytes, cache_t0_info_.evicted_bytes)) /
                     1048576.0,
                 tpc_delta(ci.fallbacks, cache_t0_info_.fallbacks),
                 static_cast<double>(tpc_delta(ci.fallback_bytes, cache_t0_info_.fallback_bytes)) /
                     1048576.0);
    if (ple_on_) {
      const pt10::ple::gpu::PleGpuStagingStats pst = pt10::ple::gpu::ple_gpu_staging_stats();
      std::fprintf(stderr,
                   "[gpu-ple] rank=%u layers=%zu weights_device=%.1f MB table_read=%.1f KB "
                   "history=%.1f KB weight_hits=%zu bytes_saved=%.1f MB ple_cache=%.1f MB "
                   "stage_bytes=%zu stage_grows=%llu stage_async=%llu stage_sync=%llu "
                   "stage_waits=%llu\n",
                   tp_.tp_rank(), ple_.layer_count(),
                   static_cast<double>(ple_.weights_device_bytes()) / 1048576.0,
                   static_cast<double>(ple_.table_bytes_read()) / 1024.0,
                   static_cast<double>(ple_.history_bytes()) / 1024.0, ple_.weight_hits(),
                   static_cast<double>(ple_.weight_bytes_saved()) / 1048576.0,
                   static_cast<double>(gpu_ple_cache_stats().device_bytes) / 1048576.0,
                   pst.stage_bytes, (unsigned long long)pst.grow_count,
                   (unsigned long long)pst.async_calls, (unsigned long long)pst.sync_calls,
                   (unsigned long long)pst.wait_count);
    }
    std::fflush(stderr);
  }
}

}  // namespace

GpuTpWeightCacheInfo gpu_tp_weight_cache_info() {
  TpWeightCache& c = tp_weight_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  GpuTpWeightCacheInfo info;
  info.hits = c.hits;
  info.misses = c.misses;
  info.bytes_saved = c.bytes_saved;
  info.evictions = c.evictions;
  info.evicted_bytes = c.evicted_bytes;
  info.fallbacks = c.fallbacks;
  info.fallback_bytes = c.fallback_bytes;
  info.entry_bytes = c.entry_bytes;
  info.slab_bytes = c.slab_bytes;
  info.budget_bytes = tp_weight_cache_budget_bytes();
  info.entry_count = c.entries.size();
  return info;
}

void gpu_tp_weight_cache_reset_stats() {
  TpWeightCache& c = tp_weight_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  c.hits = 0;
  c.misses = 0;
  c.bytes_saved = 0;
  c.evictions = 0;
  c.evicted_bytes = 0;
  c.fallbacks = 0;
  c.fallback_bytes = 0;
}

void gpu_forward_hc_tp_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                            const std::vector<int>& tokens, GpuModelState& st,
                            std::vector<float>* last_hidden, std::vector<float>* logits,
                            const parallel::TpWeightProvider& tp,
                            const parallel::RankRuntime& rt) {
  TpFastForward ff(g, p, w, tp, rt, tokens, st, last_hidden, logits);
  try {
    ff.run();
  } catch (...) {
    cudaStreamSynchronize(0);
    throw;
  }
}

}  // namespace pt10::model
