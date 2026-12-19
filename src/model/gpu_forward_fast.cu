// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_forward_fast.cu — M3-1 GPU 驻留全模型前向（worker-core, T-1；见 gpu_dev.hpp）。
//
// 数值口径：与旧 gpu_model.cu（逐算子 H2D/sync/D2H，F32 解码权重）逐算子同构，只是把
// 权重换成「原始量化字节直传 + gemv_quant / F32 直传 + gemv_f32」，激活留在 device。
// 每个步骤的 CPU/旧 GPU 参考在注释里标出（src/model/model.cpp、gpu_mixers.hpp、
// src/kernels/gpu_ops.cu、src/kernels/dot_gemv.cu）。
//
// 并发/流语义：全部 kernel 与拷贝在 legacy default stream（stream 0）上按序执行；只有
// MoE 路由结果（每 (层, token) 32 B，用于决定上传哪些专家切片）与最终 hidden/logits 做 D2H。
#include "gpu_dev.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "full_attn_batch.hpp"
#include "geom.hpp"
#include "gpu_glue.hpp"
#include "gpu_model.hpp"
#include "gpu_ops.hpp"
#include "gpu_ple.hpp"
#include "gpu_prefill_batch.hpp"
#include "kernels.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"

namespace pt10::model {
namespace {

using kernels::GpuDevRouteClass;
using kernels::GpuDevRouteMeta;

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
// Device 缓冲池：按层 reset() 复用（避免每张量 cudaMalloc/cudaFree 的同步开销）。
// 每次分配按 256 B 对齐（gemv_quant 的 K-quant 路径与 gemv_f32 用 float4 读 x/权重，
// 要求 16 B 对齐；256 B 对齐对两者都够）。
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

// ---------------------------------------------------------------------------
// 权重来源抽象：GgufWeightTable（raw mmap 字节）或通用 WeightTable（F32 Matrix）。
// ---------------------------------------------------------------------------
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

class WeightSource {
 public:
  virtual ~WeightSource() = default;
  virtual HostWeight get(std::string_view name) const = 0;
  /// M13-P0：源数据是否为只读文件 mmap（可按页 cudaHostRegisterReadOnly；非 mmap 需自有 pinned 副本）。
  virtual bool raw_mmap() const noexcept { return false; }
};

/// 真实 GGUF：mmap 原始字节（块量化保持 GGUF 原块，不解码成 F32）。
class GgufWeightSource final : public WeightSource {
 public:
  explicit GgufWeightSource(const GgufWeightTable& wt) : wt_(wt) {}
  bool raw_mmap() const noexcept override { return true; }
  HostWeight get(std::string_view name) const override {
    GgufWeightTable::RawWeightView v;
    if (!wt_.raw_view(name, v)) return HostWeight{};
    HostWeight h;
    h.data = v.data;
    h.n_bytes = v.n_bytes;
    h.dtype = v.dtype;
    h.rows = v.rows;
    h.cols = v.cols;
    return h;
  }

 private:
  const GgufWeightTable& wt_;
};

/// 通用 WeightTable（SyntheticWeights / 测试替身）：F32 Matrix 视图，走同一 device 管线。
class TableWeightSource final : public WeightSource {
 public:
  explicit TableWeightSource(const WeightTable& w) : w_(w) {}
  HostWeight get(std::string_view name) const override {
    const Matrix* m = w_.find(name);
    if (m == nullptr || !m->valid()) return HostWeight{};
    HostWeight h;
    h.data = m->data.data();
    h.n_bytes = m->data.size() * sizeof(float);
    h.dtype = DType::F32;
    h.rows = m->rows;
    h.cols = m->cols;
    return h;
  }

 private:
  const WeightTable& w_;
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
                std::string("gpu_model: weight dtype has no row geometry: ") + what,
                name + " dtype=" + to_string(dtype));
  }
  return rb;
}

/// device 权重：raw 指针（量化原始字节，走 gemv_quant）或 f32 指针（F32/已转 F32）。
struct DevWeight {
  const void* raw = nullptr;
  float* f32 = nullptr;
  DType dtype = DType::Unknown;  ///< raw 的 dtype（仅 raw 非空时有效）
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  bool valid() const noexcept { return raw != nullptr || f32 != nullptr; }
};

// ---------------------------------------------------------------------------
// M13-TrackB（T-25，worker-trackb）：两个默认关闭的 opt-in 开关（严格隔离 Track A）：
//   PT10_MMVQ=1     decode m=1 量化 GEMV 走 DP4A mmvq（共享激活处只量化一次）；
//                   有损（激活 Q8_1 量化），默认关时全部原函数逐字节不变。
//   PT10_TC_GEMM=1  prefill 批量 Q8_0 GEMM（m>=128）走 sm_75 IMMA；有损。
// 设备暂存缓冲进程级惰性分配（按当前 device 校验；xq 很小，TC 工作区最大 ~10MB 级）。
// ---------------------------------------------------------------------------
bool trackb_flag_on(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

struct TrackBBuf {
  void* p = nullptr;
  std::size_t cap = 0;
  int dev = -1;
};

void* trackb_buf(TrackBBuf& b, std::size_t bytes, const char* what) {
  int dev = 0;
  ck(cudaGetDevice(&dev), what);
  if (b.p != nullptr && (b.dev != dev || b.cap < bytes)) {
    cudaFree(b.p);
    b.p = nullptr;
    b.cap = 0;
    b.dev = -1;
  }
  if (b.p == nullptr) {
    const std::size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    ck(cudaMalloc(&b.p, alloc_bytes), what);
    b.cap = alloc_bytes;
    b.dev = dev;
  }
  return b.p;
}

TrackBBuf g_tb_mmvq_xq;
TrackBBuf g_tb_tc_xq;
bool g_tb_mmvq_on = false;
bool g_tb_tc_on = false;
bool g_tb_tc_dual = true;  // PT10_TC_GEMM_MODE=single 时退单级 Q8_1（实验/微基准）
constexpr std::int64_t kTrackBTcMinM = 128;

bool trackb_mmvq_dtype_ok(DType dt) {
  switch (dt) {
    case DType::Q8_0:
    case DType::Q4_0:
    case DType::Q4_K:
    case DType::Q5_K:
    case DType::Q6_K:
    case DType::IQ4_NL:
      return true;
    default:
      return false;
  }
}

bool trackb_mmvq_w_ok(const DevWeight& w, std::int64_t x_cols) {
  if (!g_tb_mmvq_on || w.raw == nullptr) return false;
  if (static_cast<std::int64_t>(w.cols) != x_cols) return false;
  if (!trackb_mmvq_dtype_ok(w.dtype)) return false;
  const std::int64_t be = kernels::gemv_block_elements(w.dtype);
  if (be == 0 || w.cols == 0 || w.cols % 32 != 0 || w.cols % (std::uint64_t)be != 0) return false;
  return true;
}

const void* trackb_mmvq_prepare(const float* x, std::int64_t cols) {
  const std::size_t need = kernels::mmvq_xq_bytes(cols);
  void* buf = trackb_buf(g_tb_mmvq_xq, need, "trackb mmvq xq");
  kernels::mmvq_quantize_x(x, buf, cols, nullptr);
  return buf;
}

void trackb_gemv_dev_xq(const DevWeight& w, const void* xq, float* y) {
  kernels::mmvq(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                static_cast<std::int64_t>(w.cols), xq, 1, y, nullptr);
}

void gemv_dev(const DevWeight& w, const float* x, float* y) {
  if (w.raw != nullptr) {
    kernels::gemv_quant(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                        static_cast<std::int64_t>(w.cols), x, y, nullptr);
  } else if (w.f32 != nullptr) {
    kernels::gemv_f32(w.f32, x, static_cast<std::int64_t>(w.rows),
                      static_cast<std::int64_t>(w.cols), y, nullptr);
  } else {
    throw Error(Error::Code::Internal, "gpu_model: gemv on empty device weight");
  }
}

/// M8-2（T-37）：批量 GEMV（X[m, cols] 行主 → Y[m, rows] 行主）；raw 量化权重走
/// gpu_gemv_quant_multi，F32 权重走 gpu_gemv_f32_multi（两者均与逐 token 结果逐位一致，
/// 见 src/kernels/gpu_ops.hpp 的 M8-1 契约）。m >= 0（0 为 no-op）。
void gemv_dev_multi(const DevWeight& w, const float* x, std::int64_t m, float* y) {
  if (g_tb_tc_on && w.raw != nullptr && w.dtype == DType::Q8_0 && m >= kTrackBTcMinM &&
      w.rows > 0 && w.cols > 0 && w.cols % 32 == 0) {
    if (g_tb_tc_dual) {
      const std::size_t need =
          kernels::tc_q8_gemm_xq_bytes_dual(static_cast<std::int64_t>(w.cols), m);
      void* buf = trackb_buf(g_tb_tc_xq, need, "trackb tc xq");
      kernels::tc_q8_gemm_q8_0_dual(w.raw, static_cast<std::int64_t>(w.rows),
                                    static_cast<std::int64_t>(w.cols), x, buf, m, y, nullptr);
    } else {
      const std::size_t need = kernels::tc_q8_gemm_xq_bytes(static_cast<std::int64_t>(w.cols), m);
      void* buf = trackb_buf(g_tb_tc_xq, need, "trackb tc xq");
      kernels::tc_q8_gemm_q8_0(w.raw, static_cast<std::int64_t>(w.rows),
                               static_cast<std::int64_t>(w.cols), x, buf, m, y, nullptr);
    }
    return;
  }
  if (w.raw != nullptr) {
    kernels::gpu_gemv_quant_multi(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                                  static_cast<std::int64_t>(w.cols), x, m, y, nullptr);
  } else if (w.f32 != nullptr) {
    kernels::gpu_gemv_f32_multi(w.f32, static_cast<std::int64_t>(w.rows),
                                static_cast<std::int64_t>(w.cols), x, m, y, nullptr);
  } else {
    throw Error(Error::Code::Internal, "gpu_model: batch gemv on empty device weight");
  }
}

// ---------------------------------------------------------------------------
// M4-2（T-8）/ M6-3（T-24）/ M7-2（T-29）进程级缓存：全局权重（lm_head / output_hc_* / embedding）
// + 非专家层权重（GDN / FullAttn / HC / router / 共享专家 / dense FFN）+ 模型状态（KV/GDN）
// + routed expert 切片（gate/up/down_exps 按 layer+expert，独立缓存实例与独立预算）。
//
// 生命周期：进程级 heap 单例（故意不设静态析构，避免 CUDA runtime 卸载后的析构顺序问题；
// 设备显存在进程退出时由 CUDA context 回收）；缓存条目只做数值键比较（device id + 权重表
// 对象地址 + 张量 host 数据地址/字节数/几何/dtype + 内容抽样摘要），从不持有/解引用 host
// 地址；权重表切换、设备切换、几何/内容变化都表现为 miss 并重新装载。所有缓存操作由
// recursive_mutex 串行化；在用条目由 epoch 与显式 pin（FastForward 析构时释放）双重保护，
// 不会被驱逐或在设备切换时释放。设备内存按 slab 分配（大块 cudaMalloc，降低首调开销），
// 逐条目 LRU 驱逐；预算默认 4 GiB，可由 PT10_GPU_LAYER_CACHE_MB（MiB，可小数；0=禁用
// 缓存、仅回退流式上传）覆盖；单张量超过预算或无可驱逐条目时回退到调用侧池上传。
// host 状态影子只用于校验 GpuModelState 未被外部改写与增量写回。
// ---------------------------------------------------------------------------
constexpr std::size_t kStateCacheBudgetBytes = 768ull << 20;    // 768 MiB（设备状态缓存上限）
constexpr std::size_t kEmbdRowCacheBudgetBytes = 8ull << 20;    // 8 MiB（embedding 行缓存上限）
constexpr std::size_t kWeightCacheDefaultBudgetBytes = 4096ull << 20;   // 4 GiB
constexpr std::size_t kExpertCacheDefaultBudgetBytes = 6144ull << 20;  // 6 GiB（routed expert 切片）
constexpr std::size_t kWeightSlabMaxBytes = 64ull << 20;               // 64 MiB 逻辑 slab 容量
constexpr std::size_t kWeightArenaChunkBytes = 512ull << 20;           // 512 MiB 物理 chunk（切 8 个 slab）
constexpr std::size_t kWeightSlabAlign = 256;

/// M8-2（T-37）MoE/FFN 预填批处理开关与阈值。PT10_GPU_MOE_BATCH：未设/auto →
/// ntok_ >= kMoeBatchMinTokens 走批处理；0 强制旧逐 token 路径；1 强制批处理（合成对拍）。
constexpr std::size_t kMoeBatchMinTokens = 8;
/// M10-1（T-55 第二道纠偏）：大批量批处理预填的 expert cache bypass 阈值。批处理预填中
/// 每 (层, 专家) 只使用一次，缓存 6 GiB 切片对一次性长上下文 prefill 无跨调用复用价值；
/// ntok >= 512 时 routed 专家切片直接走 lpool fallback 异步上传（不做 cache lookup/digest/
/// slab 分配/插入，不改/不清已有 cache），保留 decode 与普通小 ntok（含合成测试 ntok<=32）
/// 的缓存语义与计数断言。阈值可避免短序列合成/回归路径行为变化。
constexpr std::size_t kMoeBatchCacheBypassMinTokens = 512;
enum class MoeBatchMode { kAuto, kOff, kOn };

/// 进程级批处理统计累积器（与 weight/expert cache 统计同样只增不减，reset 清零）。
GpuMoeBatchInfo g_moe_batch_info;
std::mutex g_moe_batch_mu;

/// 缓存预算解析：env 为 MiB（可小数，0=禁用，非法/负→默认），上限 1e9 MiB。
inline std::size_t cache_budget_bytes_from_env(const char* env_name, std::size_t default_bytes) {
  if (const char* e = std::getenv(env_name); e != nullptr && e[0] != '\0') {
    char* end = nullptr;
    const double mb = std::strtod(e, &end);
    if (end != e && std::isfinite(mb) && mb >= 0.0) {
      const double capped = std::min(mb, 1.0e9);
      return static_cast<std::size_t>(capped * 1048576.0);
    }
  }
  return default_bytes;
}

/// M6-3：非专家权重/全局权重缓存预算（PT10_GPU_LAYER_CACHE_MB，默认 4 GiB）。
inline std::size_t weight_cache_budget_bytes() {
  return cache_budget_bytes_from_env("PT10_GPU_LAYER_CACHE_MB", kWeightCacheDefaultBudgetBytes);
}

/// M7-2：routed expert 切片缓存预算（PT10_GPU_EXPERT_CACHE_MB，默认 6 GiB；0=禁用）。
inline std::size_t expert_cache_budget_bytes() {
  return cache_budget_bytes_from_env("PT10_GPU_EXPERT_CACHE_MB", kExpertCacheDefaultBudgetBytes);
}

inline std::uint64_t mix64_final(std::uint64_t z) {
  z ^= z >> 30;
  z *= 0xbf58476d1ce4e5b9ull;
  z ^= z >> 27;
  z *= 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

/// M10-1（T-55）：按 64-bit 字处理的双累加器摘要更新（覆盖与旧 FNV 相同的字节范围；
/// 摘要值本身不是外部契约，仅用于区分地址复用/内容改写）。
inline void digest_update(const unsigned char* p, std::size_t n, std::uint64_t& a,
                          std::uint64_t& b) {
  constexpr std::uint64_t kMul1 = 0x9e3779b185ebca87ull;
  constexpr std::uint64_t kMul2 = 0xc2b2ae3d27d4eb4full;
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    std::uint64_t w1, w2;
    std::memcpy(&w1, p + i, 8);
    std::memcpy(&w2, p + i + 8, 8);
    a = (a ^ w1) * kMul1;
    b = (b ^ w2) * kMul2;
  }
  for (; i + 8 <= n; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, p + i, 8);
    a = (a ^ w) * kMul1;
  }
  if (i < n) {
    std::uint64_t tail = 0;
    const std::size_t rem = n - i;
    for (std::size_t k = 0; k < rem; ++k) {
      tail |= static_cast<std::uint64_t>(p[i + k]) << (8 * k);
    }
    b = (b ^ tail ^ (static_cast<std::uint64_t>(rem) << 56)) * kMul2;
  }
}

/// 权重内容抽样摘要：<=4 KB 全量，否则等距 32×64 B。用于区分地址复用但内容不同的表。
inline std::uint64_t host_weight_digest(const void* data, std::size_t n_bytes) {
  std::uint64_t a = 0x9e3779b97f4a7c15ull;
  std::uint64_t b = 0x243f6a8885a308d3ull;
  if (data == nullptr || n_bytes == 0) return mix64_final(a ^ b);
  const unsigned char* p = static_cast<const unsigned char*>(data);
  if (n_bytes <= 4096) {
    digest_update(p, n_bytes, a, b);
  } else {
    constexpr std::size_t kChunk = 64;
    constexpr std::size_t kSamples = 32;
    for (std::size_t i = 0; i < kSamples; ++i) {
      const std::size_t off = (n_bytes - kChunk) * i / (kSamples - 1);
      digest_update(p + off, kChunk, a, b);
    }
  }
  return mix64_final(a * 0x9e3779b185ebca87ull ^ (b * 0xc2b2ae3d27d4eb4full) ^ n_bytes);
}

inline int current_cuda_device() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  return dev;
}

std::uint64_t g_call_epoch = 0;  ///< 每次 gpu_forward_hc 调用 +1（保护当次调用在用的缓存条目）

struct WeightSlab {
  void* ptr = nullptr;
  std::size_t capacity = 0;
  std::size_t used = 0;
  std::size_t live_entries = 0;
  int device = -1;
};

struct WeightCacheEntry {
  std::string key;
  WeightSlab* slab = nullptr;
  std::size_t offset = 0;
  DevWeight w;
  std::size_t bytes = 0;         ///< 缓存张量字节数（统计/驱逐用）
  std::size_t source_bytes = 0;  ///< 命中时免于 H2D 的 host 源字节
  bool is_layer = false;
  bool orphaned = false;  ///< 设备切换时仍有 pin，延迟释放
  std::uint64_t last_epoch = 0;
  std::uint64_t last_touch = 0;
  std::uint32_t pins = 0;  ///< 正在使用的调用数（epoch 之外的第二重保护）
  // M10-1（T-55）：侵入式 LRU 链（head=最小 last_touch；touch/插入移到 tail；O(1) 驱逐）。
  WeightCacheEntry* lru_prev = nullptr;
  WeightCacheEntry* lru_next = nullptr;
  bool in_lru = false;
};

struct WeightCache {
  std::recursive_mutex mu;
  int device = -1;
  std::list<WeightSlab> slabs;
  // M10-1（T-55）：条目改为堆分配 + 侵入式 LRU 链（lru_head 最旧 / lru_tail 最新），
  // 驱逐查找 O(1)（unpinned==0 时直接无 victim；否则从 head 起跳过 pin/本 epoch 即得
  // 最小 last_touch，与旧全表扫描的 victim 选择逐项等价）。entry_count 替代 entries.size()。
  WeightCacheEntry* lru_head = nullptr;
  WeightCacheEntry* lru_tail = nullptr;
  std::size_t entry_count = 0;
  std::size_t unpinned = 0;  ///< pins==0 的条目数（alloc 快路径：0 则无可驱逐项）
  // M10-1：slab 物理块池（512MiB chunk 切 64MiB 逻辑 slab；slab 释放回到 free_blocks
  // 复用，避免每次 cudaMalloc/cudaFree 设备同步；逻辑 slab 容量/布局/字节计数语义不变）。
  struct ArenaChunk {
    void* ptr = nullptr;
    std::size_t size = 0;
    std::size_t used = 0;
    int device = -1;
  };
  struct FreeBlock {
    void* ptr = nullptr;
    std::size_t size = 0;
    int device = -1;
  };
  std::vector<ArenaChunk> chunks;
  std::vector<FreeBlock> free_blocks;
  // M7-2：key → entry 的 O(1) 命中索引（条目指针稳定）。expert 缓存可积累上万个
  // 切片条目，原先对 entries 线性扫描会使每次查找变成 O(N)（实测 decode 每步 +25–35 ms），
  // 故所有实例统一走哈希索引；insert 登记、remove 注销（仅当指回本条目时）。
  std::unordered_map<std::string, WeightCacheEntry*> by_key;
  std::size_t slab_bytes = 0;        ///< 已分配 slab 容量（设备占用）
  std::size_t entry_bytes = 0;       ///< 缓存张量字节合计
  std::size_t layer_entry_bytes = 0; ///< 非专家层权重张量字节合计
  std::uint64_t clock = 0;
  // 进程累计计数（gpu_weight_cache_reset_stats 清零，不清条目）
  std::uint64_t hits = 0, misses = 0, layer_hits = 0, layer_misses = 0;
  std::uint64_t bytes_saved = 0, layer_bytes_saved = 0;
  std::uint64_t evictions = 0, evicted_bytes = 0;
  std::uint64_t fallbacks = 0, fallback_bytes = 0;
};

inline WeightCache& weight_cache() {
  static WeightCache* c = new WeightCache();
  return *c;
}

/// M7-2：routed expert 切片缓存（与 weight_cache() 同构的独立实例：自有 mutex/slabs/entries/
/// 预算/统计；不共享 slab 池，预算分别按 PT10_GPU_EXPERT_CACHE_MB 与 PT10_GPU_LAYER_CACHE_MB）。
inline WeightCache& expert_cache() {
  static WeightCache* c = new WeightCache();
  return *c;
}

inline std::size_t weight_slab_align(std::size_t bytes) {
  if (bytes == 0) bytes = 1;
  return (bytes + kWeightSlabAlign - 1) / kWeightSlabAlign * kWeightSlabAlign;
}

/// M10-1（T-55）：LRU 链操作（O(1)）。
inline void weight_lru_unlink(WeightCache& c, WeightCacheEntry* e) {
  if (!e->in_lru) return;
  if (e->lru_prev != nullptr) e->lru_prev->lru_next = e->lru_next;
  else c.lru_head = e->lru_next;
  if (e->lru_next != nullptr) e->lru_next->lru_prev = e->lru_prev;
  else c.lru_tail = e->lru_prev;
  e->lru_prev = nullptr;
  e->lru_next = nullptr;
  e->in_lru = false;
}

inline void weight_lru_append(WeightCache& c, WeightCacheEntry* e) {
  e->lru_prev = c.lru_tail;
  e->lru_next = nullptr;
  if (c.lru_tail != nullptr) c.lru_tail->lru_next = e;
  else c.lru_head = e;
  c.lru_tail = e;
  e->in_lru = true;
}

/// 释放一个 slab（调用方持锁）：把其物理块放回 free_blocks（不立即 cudaFree，避免同步）；
/// 逻辑容量记账与旧实现一致。
inline void weight_slab_free_locked(WeightCache& c, std::list<WeightSlab>::iterator sit,
                                    int cur_dev) {
  (void)cur_dev;
  WeightSlab& s = *sit;
  if (s.ptr != nullptr) {
    c.free_blocks.push_back(WeightCache::FreeBlock{s.ptr, s.capacity, s.device});
    s.ptr = nullptr;
  }
  if (c.slab_bytes >= s.capacity) c.slab_bytes -= s.capacity;
  else c.slab_bytes = 0;
  c.slabs.erase(sit);
}

/// 移除并释放一个条目；若其 slab 已无 live 条目则顺带释放 slab（调用方持锁）。
inline void weight_cache_remove_locked(WeightCache& c, WeightCacheEntry* e, int cur_dev) {
  {
    auto kit = c.by_key.find(e->key);
    if (kit != c.by_key.end() && kit->second == e) c.by_key.erase(kit);
  }
  if (c.entry_bytes >= e->bytes) c.entry_bytes -= e->bytes;
  else c.entry_bytes = 0;
  if (e->is_layer) {
    if (c.layer_entry_bytes >= e->bytes) c.layer_entry_bytes -= e->bytes;
    else c.layer_entry_bytes = 0;
  }
  if (e->pins == 0 && c.unpinned > 0) c.unpinned -= 1;
  weight_lru_unlink(c, e);
  if (c.entry_count > 0) c.entry_count -= 1;
  if (e->slab != nullptr) {
    e->slab->live_entries -= 1;
    if (e->slab->live_entries == 0) {
      WeightSlab* sp = e->slab;
      for (auto sit = c.slabs.begin(); sit != c.slabs.end(); ++sit) {
        if (&*sit == sp) {
          weight_slab_free_locked(c, sit, cur_dev);
          break;
        }
      }
    }
  }
  delete e;
}

/// 设备切换：释放未在用的条目/slab；在用（有 pin）的标记 orphaned 待 unpin 时释放。
inline void weight_cache_sync_device_locked(WeightCache& c, int dev) {
  if (c.device == dev) return;
  const int cur = current_cuda_device();
  for (WeightCacheEntry* e = c.lru_head; e != nullptr;) {
    WeightCacheEntry* next = e->lru_next;
    if (e->pins == 0) {
      weight_cache_remove_locked(c, e, cur);
    } else {
      e->orphaned = true;
    }
    e = next;
  }
  for (auto sit = c.slabs.begin(); sit != c.slabs.end();) {
    if (sit->live_entries == 0) {
      auto curit = sit++;
      weight_slab_free_locked(c, curit, cur);
    } else {
      ++sit;
    }
  }
  c.device = dev;
}

/// 命中查找 + pin（调用方持锁）。O(1)：经 by_key 哈希索引取条目；orphaned（设备切换延迟
/// 释放）条目视为未命中（随后 insert 会以同一 key 覆盖索引指向新条目）。
inline bool weight_cache_lookup_locked(WeightCache& c, const std::string& key,
                                       std::uint64_t epoch, bool is_layer,
                                       WeightCacheEntry** out) {
  auto kit = c.by_key.find(key);
  if (kit == c.by_key.end()) return false;
  WeightCacheEntry* e = kit->second;
  if (e->orphaned) return false;
  e->last_epoch = epoch;
  e->last_touch = ++c.clock;
  if (e->pins == 0 && c.unpinned > 0) c.unpinned -= 1;
  e->pins += 1;
  weight_lru_unlink(c, e);
  weight_lru_append(c, e);
  c.hits += 1;
  c.bytes_saved += e->source_bytes;
  if (is_layer) {
    c.layer_hits += 1;
    c.layer_bytes_saved += e->source_bytes;
  }
  *out = e;
  return true;
}

/// M10-1（T-55）：O(1) 快路径 + LRU 头查找驱逐对象。旧实现在「本 epoch 全 pin、无 victim」
/// 时仍线性扫 10,152 条；现在 unpinned==0 直接返回 nullptr，否则从 LRU 头（最小 last_touch）
/// 跳过 pin/当前 epoch 条目后取第一个，等价于旧 min-last_touch 选择（clock 唯一无平局）。
inline WeightCacheEntry* weight_cache_lru_victim_locked(WeightCache& c, std::uint64_t epoch) {
  if (c.unpinned == 0) return nullptr;
  for (WeightCacheEntry* e = c.lru_head; e != nullptr; e = e->lru_next) {
    if (e->pins > 0 || e->last_epoch == epoch) continue;
    return e;
  }
  return nullptr;
}

/// 为新条目分配槽位（调用方持锁）：优先复用已有 slab 剩余空间，否则在预算内分配新 slab
/// （超预算时按 LRU 驱逐未被本 epoch/pin 保护的条目）。失败返回 false（调用方回退流式上传）。
inline bool weight_cache_alloc_locked(WeightCache& c, std::size_t bytes, std::uint64_t epoch,
                                      std::size_t budget, int dev, WeightSlab** out_slab,
                                      std::size_t* out_offset, void** out_ptr,
                                      bool* out_device_oom = nullptr) {
  if (out_device_oom != nullptr) *out_device_oom = false;
  const std::size_t aligned = weight_slab_align(bytes);
  if (aligned > budget) return false;
  // 预算被下调到已分配容量之下：先按 LRU 驱逐旧条目/释放 slab 直到满足预算。
  while (c.slab_bytes > budget) {
    WeightCacheEntry* victim = weight_cache_lru_victim_locked(c, epoch);
    if (victim == nullptr) break;
    const std::size_t vb = victim->bytes;
    weight_cache_remove_locked(c, victim, dev);
    c.evictions += 1;
    c.evicted_bytes += vb;
  }
  WeightSlab* slab = nullptr;
  for (auto& s : c.slabs) {
    if (s.device != dev) continue;
    if (s.capacity - s.used < aligned) continue;
    if (slab == nullptr || (s.capacity - s.used) < (slab->capacity - slab->used)) slab = &s;
  }
  if (slab == nullptr) {
    std::size_t cap = kWeightSlabMaxBytes;
    const std::size_t pref = budget / 8;
    if (pref > 0 && pref < cap) cap = pref;
    if (cap < aligned) cap = aligned;
    cap = weight_slab_align(cap);
    if (cap > budget || cap < aligned) cap = aligned;
    for (;;) {
      if (c.slab_bytes + cap <= budget) break;
      WeightCacheEntry* victim = weight_cache_lru_victim_locked(c, epoch);
      if (victim == nullptr) {
        if (cap > aligned) {
          cap = aligned;
          if (c.slab_bytes + cap <= budget) break;
        }
        return false;
      }
      const std::size_t vb = victim->bytes;
      weight_cache_remove_locked(c, victim, dev);
      c.evictions += 1;
      c.evicted_bytes += vb;
    }
    void* ptr = nullptr;
    // 1) 复用已释放 slab 的物理块（同设备、容量足够，取最小合适块；多余部分继续留池）。
    std::size_t best = c.free_blocks.size();
    for (std::size_t i = 0; i < c.free_blocks.size(); ++i) {
      const auto& fb = c.free_blocks[i];
      if (fb.device != dev || fb.size < cap) continue;
      if (best == c.free_blocks.size() || fb.size < c.free_blocks[best].size) best = i;
    }
    if (best != c.free_blocks.size()) {
      const WeightCache::FreeBlock fb = c.free_blocks[best];
      c.free_blocks[best] = c.free_blocks.back();
      c.free_blocks.pop_back();
      ptr = fb.ptr;
      if (fb.size > cap) {
        c.free_blocks.push_back(WeightCache::FreeBlock{
            static_cast<unsigned char*>(fb.ptr) + cap, fb.size - cap, dev});
      }
    } else {
      // 2) 从已有大 chunk 切一块；否则按 min(512MiB, budget) 申请新 chunk。
      for (auto& ch : c.chunks) {
        if (ch.device != dev || ch.size - ch.used < cap) continue;
        ptr = static_cast<unsigned char*>(ch.ptr) + ch.used;
        ch.used += cap;
        break;
      }
      if (ptr == nullptr) {
        std::size_t chunk_bytes = std::min<std::size_t>(kWeightArenaChunkBytes, budget);
        if (chunk_bytes < cap) chunk_bytes = cap;
        chunk_bytes = weight_slab_align(chunk_bytes);
        cudaError_t cerr = cudaMalloc(&ptr, chunk_bytes);
        if (cerr != cudaSuccess) {
          (void)cudaGetLastError();
          // M11-5：区分「预算不足/暂无可驱逐项」与「设备 OOM」以便调用侧给出明确提示。
          if (out_device_oom != nullptr) *out_device_oom = true;
          return false;
        }
        c.chunks.push_back(WeightCache::ArenaChunk{ptr, chunk_bytes, cap, dev});
      }
    }
    WeightSlab s;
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

inline void weight_cache_slot_rollback_locked(WeightCache& c, WeightSlab* slab,
                                              std::size_t offset, int cur_dev) {
  if (slab == nullptr) return;
  slab->used = offset;
  slab->live_entries -= 1;
  if (slab->live_entries == 0) {
    for (auto sit = c.slabs.begin(); sit != c.slabs.end(); ++sit) {
      if (&*sit == slab) {
        weight_slab_free_locked(c, sit, cur_dev);
        break;
      }
    }
  }
}

/// 记录一个已填充的条目（调用方持锁，槽位已分配）。初始 pin=1。
inline WeightCacheEntry* weight_cache_insert_locked(WeightCache& c, const std::string& key,
                                                    const DevWeight& w, std::size_t bytes,
                                                    std::size_t source_bytes, bool is_layer,
                                                    std::uint64_t epoch, WeightSlab* slab,
                                                    std::size_t offset) {
  WeightCacheEntry* ptr = new WeightCacheEntry();
  ptr->key = key;
  ptr->slab = slab;
  ptr->offset = offset;
  ptr->w = w;
  ptr->bytes = bytes;
  ptr->source_bytes = source_bytes;
  ptr->is_layer = is_layer;
  ptr->last_epoch = epoch;
  ptr->last_touch = ++c.clock;
  ptr->pins = 1;
  try {
    c.by_key[ptr->key] = ptr;
  } catch (...) {
    delete ptr;
    throw;
  }
  weight_lru_append(c, ptr);
  ++c.entry_count;
  c.entry_bytes += bytes;
  if (is_layer) c.layer_entry_bytes += bytes;
  c.misses += 1;
  if (is_layer) c.layer_misses += 1;
  return ptr;
}

/// 释放 pin；orphaned 且 pin 归零的条目在此延迟释放（调用方传 pins 指针列表）。
inline void weight_cache_unpin_all(WeightCache& c, std::vector<WeightCacheEntry*>& pins) {
  if (pins.empty()) return;
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  const int cur = current_cuda_device();
  for (WeightCacheEntry* e : pins) {
    if (e->pins > 0) {
      e->pins -= 1;
      if (e->pins == 0) {
        c.unpinned += 1;
        if (e->orphaned) weight_cache_remove_locked(c, e, cur);
      }
    }
  }
  pins.clear();
}

inline std::string make_weight_key(int dev, const WeightTable* table, const std::string& name,
                                   const HostWeight& h, const char* role, std::uint64_t digest) {
  std::string k;
  k.reserve(160 + name.size());
  k += role;
  k.push_back('|');
  k += name;
  k.push_back('|');
  k += std::to_string(dev);
  k.push_back('|');
  k += std::to_string(reinterpret_cast<std::uintptr_t>(table));
  k.push_back('|');
  k += std::to_string(reinterpret_cast<std::uintptr_t>(h.data));
  k.push_back('|');
  k += std::to_string(h.n_bytes);
  k.push_back('|');
  k += std::to_string(static_cast<unsigned>(h.dtype));
  k.push_back('|');
  k += std::to_string(h.rows);
  k.push_back('|');
  k += std::to_string(h.cols);
  k.push_back('|');
  k += std::to_string(digest);
  return k;
}

// ---------------------------------------------------------------------------
// embedding token 行设备缓存（默认模式；不预传整表，避免首次调用额外 286 MB H2D）
// ---------------------------------------------------------------------------
struct EmbdRowCache {
  int device = -1;
  std::string identity;
  std::vector<void*> slabs;
  std::size_t slab_size = 0;
  std::size_t cur_used = 0;
  std::size_t total_bytes = 0;
  std::unordered_map<std::uint64_t, const void*> rows;  ///< token id -> device row ptr
  std::uint64_t hits = 0, misses = 0, bytes_saved = 0;

  void reset(int dev) {
    for (void* p : slabs) {
      if (p != nullptr) cudaFree(p);
    }
    slabs.clear();
    slab_size = 0;
    cur_used = 0;
    total_bytes = 0;
    rows.clear();
    identity.clear();
    device = dev;
  }
  void sync_device(int dev) {
    if (device != dev) reset(dev);
  }
  void set_identity(const std::string& id) {
    if (id == identity) return;
    for (void* p : slabs) {
      if (p != nullptr) cudaFree(p);
    }
    slabs.clear();
    slab_size = 0;
    cur_used = 0;
    total_bytes = 0;
    rows.clear();
    identity = id;
  }
  const void* find(std::uint64_t token) const {
    const auto it = rows.find(token);
    return it == rows.end() ? nullptr : it->second;
  }
  /// 分配一个行槽位；预算不足返回 nullptr（调用方回退到 per-call 上传）。
  void* alloc_slot(std::size_t row_bytes) {
    if (row_bytes == 0) return nullptr;
    const std::size_t aligned = (row_bytes + 63) / 64 * 64;
    if (total_bytes + aligned > kEmbdRowCacheBudgetBytes) return nullptr;
    if (slabs.empty() || cur_used + aligned > slab_size) {
      std::size_t slab = std::max<std::size_t>(aligned, 256u << 10);
      if (total_bytes + slab > kEmbdRowCacheBudgetBytes) slab = aligned;
      void* p = nullptr;
      if (cudaMalloc(&p, slab) != cudaSuccess) return nullptr;
      slabs.push_back(p);
      slab_size = slab;
      cur_used = 0;
      total_bytes += slab;
    }
    void* ptr = static_cast<char*>(slabs.back()) + cur_used;
    cur_used += aligned;
    return ptr;
  }
};

inline EmbdRowCache& embd_row_cache() {
  static EmbdRowCache* c = new EmbdRowCache();
  return *c;
}

// ---------------------------------------------------------------------------
// 设备端模型状态缓存（FullAttn KV/indexer KV 按槽位持久；GDN conv/ssm 持久）。
// ---------------------------------------------------------------------------
struct StateLayerDev {
  float* conv = nullptr;     ///< [(K-1)*conv_ch]
  float* ssm = nullptr;      ///< [v_heads, hd_v, hd_k]
  float* keys = nullptr;     ///< [cap_pos, kv_dim]
  float* values = nullptr;   ///< [cap_pos, kv_dim]
  float* indexer = nullptr;  ///< [cap_pos, idx_dim]（g_.indexer 时）
};

struct StateCache {
  int device = -1;
  std::uint64_t geom_hash = 0;
  bool valid = false;
  std::uint32_t n_layers = 0;
  std::uint32_t cached_position = 0;
  std::uint32_t cap_pos = 0;
  std::uint32_t kv_dim = 0;
  std::uint32_t idx_dim = 0;
  std::uint32_t conv_n = 0;
  std::uint32_t ssm_n = 0;
  bool indexer = false;
  std::vector<bool> layer_full;
  std::vector<StateLayerDev> layers;
  // host 状态影子（校验外部改写 + 增量提交）
  std::vector<std::vector<float>> sh_conv, sh_ssm, sh_keys, sh_values, sh_idx;
  std::size_t device_bytes = 0;
  std::uint64_t hits = 0, misses = 0;
  // M11-1（T-3）：resident 模式（PT10_GPU_STATE_RESIDENT=1）下设备缓存为权威、host st_ 暂不写回。
  // resident_owner 指向 host 仍停在 resident_host_pos 的 GpuModelState；host 被改写/切设备/换几何时作废。
  bool resident_owned = false;
  const GpuModelState* resident_owner = nullptr;
  std::uint32_t resident_host_pos = 0;
};

inline StateCache& state_cache() {
  static StateCache* c = new StateCache();
  return *c;
}

inline void state_cache_free_buffers(StateCache& c, int cur_dev) {
  const int old = c.device;
  bool switched = false;
  if (old >= 0 && cur_dev >= 0 && old != cur_dev) {
    cudaSetDevice(old);
    switched = true;
  }
  for (auto& l : c.layers) {
    if (l.conv != nullptr) cudaFree(l.conv);
    if (l.ssm != nullptr) cudaFree(l.ssm);
    if (l.keys != nullptr) cudaFree(l.keys);
    if (l.values != nullptr) cudaFree(l.values);
    if (l.indexer != nullptr) cudaFree(l.indexer);
  }
  if (switched) cudaSetDevice(cur_dev);
  c.layers.clear();
  c.sh_conv.clear();
  c.sh_ssm.clear();
  c.sh_keys.clear();
  c.sh_values.clear();
  c.sh_idx.clear();
  c.layer_full.clear();
  c.device_bytes = 0;
  c.cap_pos = 0;
  c.valid = false;
  c.resident_owned = false;
  c.resident_owner = nullptr;
  c.resident_host_pos = 0;
}

inline void state_cache_sync_device(StateCache& c, int dev) {
  if (c.device != dev) {
    state_cache_free_buffers(c, dev);
    c.device = dev;
    c.n_layers = 0;
    c.geom_hash = 0;
    c.cached_position = 0;
  }
}

inline std::uint64_t state_geom_hash(const GpuModelGeom& g) {
  std::uint64_t h = 1469598103934665603ull;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(g.n_layers);
  mix(g.hidden);
  mix(g.kv_dim);
  mix(g.idx_dim);
  mix(g.indexer ? 1u : 0u);
  mix(g.idx_compress);
  mix(g.conv_k);
  mix(g.conv_ch);
  mix(g.gdn_v_heads);
  mix(g.gdn_hd_v);
  mix(g.gdn_hd_k);
  for (std::uint32_t l = 0; l < g.n_layers; ++l) mix(g.layer_full[l] ? 1u : 0u);
  return h;
}

// ---- M11-1：state cache 校验/物化/基线辅助（默认 kSyncHost 语义不变） ----

// host st_ 与 shadow 在 pos_base 处逐字节一致（与旧 state_cache_validate 同语义，但只用 sc 几何）。
inline bool state_cache_validate_state(const StateCache& sc, const GpuModelState& st,
                                       std::uint32_t pos_base) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos_base) * sc.kv_dim;
      const GpuModelState::FullSlot& fs = st.full[l];
      if (fs.keys.size() != n || fs.values.size() != n) return false;
      if (sc.sh_keys[l].size() != n || sc.sh_values[l].size() != n) return false;
      if (n > 0) {
        if (std::memcmp(fs.keys.data(), sc.sh_keys[l].data(), n * sizeof(float)) != 0) return false;
        if (std::memcmp(fs.values.data(), sc.sh_values[l].data(), n * sizeof(float)) != 0)
          return false;
      }
      if (sc.indexer) {
        const std::size_t ni = static_cast<std::size_t>(pos_base) * sc.idx_dim;
        if (fs.indexer_keys.size() != ni) return false;
        if (sc.sh_idx[l].size() != ni) return false;
        if (ni > 0 &&
            std::memcmp(fs.indexer_keys.data(), sc.sh_idx[l].data(), ni * sizeof(float)) != 0)
          return false;
      }
    } else {
      const std::size_t nh = sc.conv_n;
      const std::size_t ns = sc.ssm_n;
      const GpuModelState::GdnSlot& gs = st.gdn[l];
      if (gs.conv_hist.size() != nh || gs.ssm.size() != ns) return false;
      if (sc.sh_conv[l].size() != nh || sc.sh_ssm[l].size() != ns) return false;
      if (nh > 0 &&
          std::memcmp(gs.conv_hist.data(), sc.sh_conv[l].data(), nh * sizeof(float)) != 0)
        return false;
      if (ns > 0 && std::memcmp(gs.ssm.data(), sc.sh_ssm[l].data(), ns * sizeof(float)) != 0)
        return false;
    }
  }
  return true;
}

// resident 基线核对：pos_base==0 时 host GDN 空向量等价于全零（与 prepare_state 的 zero_fill 语义一致）。
inline bool state_cache_baseline_matches(const StateCache& sc, const GpuModelState& st,
                                         std::uint32_t pos_base) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos_base) * sc.kv_dim;
      const GpuModelState::FullSlot& fs = st.full[l];
      if (fs.keys.size() != n || fs.values.size() != n) return false;
      if (sc.sh_keys[l].size() != n || sc.sh_values[l].size() != n) return false;
      if (n > 0) {
        if (std::memcmp(fs.keys.data(), sc.sh_keys[l].data(), n * sizeof(float)) != 0) return false;
        if (std::memcmp(fs.values.data(), sc.sh_values[l].data(), n * sizeof(float)) != 0)
          return false;
      }
      if (sc.indexer) {
        const std::size_t ni = static_cast<std::size_t>(pos_base) * sc.idx_dim;
        if (fs.indexer_keys.size() != ni) return false;
        if (sc.sh_idx[l].size() != ni) return false;
        if (ni > 0 &&
            std::memcmp(fs.indexer_keys.data(), sc.sh_idx[l].data(), ni * sizeof(float)) != 0)
          return false;
      }
    } else {
      const std::size_t nh = sc.conv_n;
      const std::size_t ns = sc.ssm_n;
      const GpuModelState::GdnSlot& gs = st.gdn[l];
      if (sc.sh_conv[l].size() != nh || sc.sh_ssm[l].size() != ns) return false;
      auto matches = [](const std::vector<float>& host, const std::vector<float>& sh,
                        std::size_t n, bool allow_empty_zero) {
        if (host.size() == n) {
          return n == 0 || std::memcmp(host.data(), sh.data(), n * sizeof(float)) == 0;
        }
        if (!allow_empty_zero || !host.empty()) return false;
        for (std::size_t i = 0; i < n; ++i) {
          if (sh[i] != 0.0f) return false;
        }
        return true;
      };
      if (!matches(gs.conv_hist, sc.sh_conv[l], nh, pos_base == 0)) return false;
      if (!matches(gs.ssm, sc.sh_ssm[l], ns, pos_base == 0)) return false;
    }
  }
  return true;
}

// host 向量尺寸/形状与 resident 基线一致（cheap，仅比较 size 与 position，不做内容 memcmp）。
inline bool state_cache_host_shape_ok(const StateCache& sc, const GpuModelState& st,
                                      std::uint32_t host_pos) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  if (sc.sh_keys.size() != sc.n_layers || sc.sh_values.size() != sc.n_layers ||
      sc.sh_idx.size() != sc.n_layers || sc.sh_conv.size() != sc.n_layers ||
      sc.sh_ssm.size() != sc.n_layers)
    return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(host_pos) * sc.kv_dim;
      if (st.full[l].keys.size() != n || st.full[l].values.size() != n) return false;
      if (sc.sh_keys[l].size() != n || sc.sh_values[l].size() != n) return false;
      if (sc.indexer) {
        const std::size_t ni = static_cast<std::size_t>(host_pos) * sc.idx_dim;
        if (st.full[l].indexer_keys.size() != ni || sc.sh_idx[l].size() != ni) return false;
      }
    } else {
      const std::size_t nh = sc.conv_n;
      const std::size_t ns = sc.ssm_n;
      if (sc.sh_conv[l].size() != nh || sc.sh_ssm[l].size() != ns) return false;
      const bool conv_ok = st.gdn[l].conv_hist.size() == nh ||
                           (host_pos == 0 && st.gdn[l].conv_hist.empty());
      const bool ssm_ok =
          st.gdn[l].ssm.size() == ns || (host_pos == 0 && st.gdn[l].ssm.empty());
      if (!conv_ok || !ssm_ok) return false;
    }
  }
  return true;
}

// 把当前 host 状态（pos_base 前缀 / GDN）作为 resident 基线写入 shadow（不触碰 GPU）。
// pos_base==0 时 GDN 空向量规范化为全零 shadow（与 prepare_state 零填充一致）。
inline void state_cache_shadow_from_host(StateCache& sc, const GpuModelState& st,
                                         std::uint32_t pos_base) {
  (void)pos_base;
  sc.sh_keys.assign(sc.n_layers, {});
  sc.sh_values.assign(sc.n_layers, {});
  sc.sh_idx.assign(sc.n_layers, {});
  sc.sh_conv.assign(sc.n_layers, {});
  sc.sh_ssm.assign(sc.n_layers, {});
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      if (st.full.size() == sc.n_layers) {
        sc.sh_keys[l] = st.full[l].keys;
        sc.sh_values[l] = st.full[l].values;
        if (sc.indexer) sc.sh_idx[l] = st.full[l].indexer_keys;
      }
    } else {
      const std::size_t nh = sc.conv_n;
      const std::size_t ns = sc.ssm_n;
      if (st.gdn.size() == sc.n_layers && st.gdn[l].conv_hist.size() == nh) {
        sc.sh_conv[l] = st.gdn[l].conv_hist;
      } else {
        sc.sh_conv[l].assign(nh, 0.0f);
      }
      if (st.gdn.size() == sc.n_layers && st.gdn[l].ssm.size() == ns) {
        sc.sh_ssm[l] = st.gdn[l].ssm;
      } else {
        sc.sh_ssm[l].assign(ns, 0.0f);
      }
    }
  }
}

// 惰性物化：device 权威状态 -> host GpuModelState（全量 D2H + shadow 同步 + position 更新）。
// 调用前须由调用方核对 host 基线（state_cache_baseline_matches）且 st.position==cached_position。
inline void state_cache_materialize_host(StateCache& sc, GpuModelState& st) {
  int prev_dev = -1;
  (void)cudaGetDevice(&prev_dev);
  const bool switched = sc.device >= 0 && prev_dev >= 0 && sc.device != prev_dev;
  if (switched) (void)cudaSetDevice(sc.device);
  const std::uint32_t pos = sc.cached_position;
  st.full.resize(sc.n_layers);
  st.gdn.resize(sc.n_layers);
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    const StateLayerDev& slot = sc.layers[l];
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos) * sc.kv_dim;
      GpuModelState::FullSlot& fs = st.full[l];
      fs.keys.resize(n);
      fs.values.resize(n);
      if (n > 0) {
        ck(cudaMemcpy(fs.keys.data(), slot.keys, n * sizeof(float), cudaMemcpyDeviceToHost),
           "state materialize keys D2H");
        ck(cudaMemcpy(fs.values.data(), slot.values, n * sizeof(float), cudaMemcpyDeviceToHost),
           "state materialize values D2H");
      }
      if (sc.indexer) {
        const std::size_t ni = static_cast<std::size_t>(pos) * sc.idx_dim;
        fs.indexer_keys.resize(ni);
        if (ni > 0) {
          ck(cudaMemcpy(fs.indexer_keys.data(), slot.indexer, ni * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "state materialize indexer D2H");
        }
        sc.sh_idx[l] = fs.indexer_keys;
      } else {
        fs.indexer_keys.clear();
        sc.sh_idx[l].clear();
      }
      sc.sh_keys[l] = fs.keys;
      sc.sh_values[l] = fs.values;
    } else {
      GpuModelState::GdnSlot& gs = st.gdn[l];
      gs.conv_hist.resize(sc.conv_n);
      gs.ssm.resize(sc.ssm_n);
      if (sc.conv_n > 0) {
        ck(cudaMemcpy(gs.conv_hist.data(), slot.conv, sc.conv_n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "state materialize conv D2H");
      }
      if (sc.ssm_n > 0) {
        ck(cudaMemcpy(gs.ssm.data(), slot.ssm, sc.ssm_n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "state materialize ssm D2H");
      }
      sc.sh_conv[l] = gs.conv_hist;
      sc.sh_ssm[l] = gs.ssm;
    }
  }
  st.position = pos;
  sc.resident_owned = false;
  sc.resident_owner = nullptr;
  if (switched) (void)cudaSetDevice(prev_dev);
}

// ---------------------------------------------------------------------------
// 层内权重/状态/缓冲结构（lpool_ 里的指针，每层 reset 后重新装载）
// ---------------------------------------------------------------------------
struct GdnW {
  DevWeight qkvz;        ///< [2*kd+2*vd, hidden]
  DevWeight beta_alpha;  ///< [2*v_heads, hidden]
  DevWeight ssm_out;     ///< [hidden, vd]
  const float* conv_w = nullptr;   ///< [conv_ch, K] F32（device）
  const float* conv_b = nullptr;   ///< [conv_ch] 可空
  const float* a_log = nullptr;    ///< [v_heads]
  const float* dt_bias = nullptr;  ///< [v_heads] 可空
  const float* ssm_norm = nullptr; ///< [hd_v]
  float* qkvz_out = nullptr;  ///< [2*kd+2*vd]
  float* ba = nullptr;        ///< [2*v_heads]
  float* alpha = nullptr;     ///< [v_heads]
  float* beta = nullptr;      ///< [v_heads]
  float* conv_out = nullptr;  ///< [conv_ch]（SiLU 后；q/k 段被 L2 norm in-place）
  float* head_out = nullptr;  ///< [v_heads, hd_v]
  float* gated = nullptr;     ///< [vd]
};

struct FullW {
  DevWeight attn_q;  ///< [2*q_dim, hidden]（每 head 前半 q、后半 gate）
  DevWeight attn_k;  ///< [kv_dim, hidden]
  DevWeight attn_v;  ///< [kv_dim, hidden]
  DevWeight attn_o;  ///< [hidden, q_dim]
  DevWeight idx_q;   ///< [idx_heads*idx_dim, hidden]（BF16→F32）
  DevWeight idx_k;   ///< [idx_dim, hidden]
  const float* q_norm = nullptr;      ///< [head_dim]
  const float* k_norm = nullptr;      ///< [head_dim]
  const float* idx_q_norm = nullptr;  ///< [idx_dim]
  const float* idx_k_norm = nullptr;  ///< [idx_dim]
  float* qgate = nullptr;     ///< [2*q_dim]
  float* q_buf = nullptr;     ///< [q_dim]
  float* gate_buf = nullptr;  ///< [q_dim]
  float* attn_out = nullptr;  ///< [q_dim]（gpu_full_attn 的 out 槽，下游不用）
  float* y = nullptr;         ///< [q_dim]（out * sigmoid(gate)）
  float* idx_q_buf = nullptr; ///< [idx_heads*idx_dim]
  float* qsa_scores = nullptr;
  int* qsa_picked = nullptr;
  std::int64_t* qsa_count = nullptr;
  unsigned char* pos_mask = nullptr;
  std::uint32_t qsa_nblocks_max = 0;
  std::vector<int> h_picked;
  std::vector<std::int64_t> h_count;
  std::vector<unsigned char> h_mask;
};

struct RawExps {
  const std::uint8_t* data = nullptr;  ///< host mmap（专家 0 起始）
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

/// M7-2：routed expert 切片缓存键 = expert|role|dev|权重表对象|layer|expert|host 数据基址|
/// 切片字节|dtype|cols|rows_per_expert|n_experts|内容摘要。layer/expert/role 显式入键
/// （不同层/不同角色即使地址巧合也不串用）；摘要用于识别外部改写/地址复用。
inline std::string make_expert_key(int dev, const WeightTable* table, std::uint32_t layer,
                                   std::uint64_t expert, const char* role, const RawExps& r,
                                   std::uint64_t digest) {
  std::string k;
  k.reserve(176);
  k += "expert|";
  k += role;
  k.push_back('|');
  k += std::to_string(dev);
  k.push_back('|');
  k += std::to_string(reinterpret_cast<std::uintptr_t>(table));
  k.push_back('|');
  k += std::to_string(layer);
  k.push_back('|');
  k += std::to_string(expert);
  k.push_back('|');
  k += std::to_string(reinterpret_cast<std::uintptr_t>(r.data));
  k.push_back('|');
  k += std::to_string(r.expert_bytes());
  k.push_back('|');
  k += std::to_string(static_cast<unsigned>(r.dtype));
  k.push_back('|');
  k += std::to_string(r.cols);
  k.push_back('|');
  k += std::to_string(r.rows_per_expert);
  k.push_back('|');
  k += std::to_string(r.n_experts);
  k.push_back('|');
  k += std::to_string(digest);
  return k;
}

struct MoeW {
  DevWeight router;          ///< [n_experts, hidden] F32
  DevWeight shared_router;   ///< [1, hidden] F32（可空）
  bool has_shared = false;
  DevWeight s_gate;          ///< [sw, hidden]
  DevWeight s_up;            ///< [sw, hidden]
  DevWeight s_down;          ///< [hidden, sw]
  RawExps gate_exps, up_exps, down_exps;
  std::uint32_t exp_w = 0;
  std::uint32_t sw = 0;
  float* logits = nullptr;  ///< [n_experts]
  float* g = nullptr;       ///< [exp_w]
  float* u = nullptr;       ///< [exp_w]
  float* prod = nullptr;    ///< [exp_w]
  float* y_e = nullptr;     ///< [hidden]
  float* sh = nullptr;      ///< [hidden]
  float* sg = nullptr;      ///< [sw]
  float* su = nullptr;      ///< [sw]
  float* sp = nullptr;      ///< [sw]
  float* sscore = nullptr;  ///< [1]
  float* sgate = nullptr;   ///< [1]
  std::int32_t* d_expert = nullptr;  ///< [top_k]
  float* d_weight = nullptr;         ///< [top_k]
  std::vector<std::int32_t> h_expert;
  std::vector<float> h_weight;
  std::unordered_map<std::uint64_t, const void*> cache_gate, cache_up, cache_down;
};

// ---------------------------------------------------------------------------
// GPU 驻留前向实现
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// M10-1（T-55）：批处理 MoE 专家切片异步 H2D（pinned staging + 非阻塞 copy stream）。
//
// 主机线程把 mmap 源切片 memcpy 到 pinned 环形槽位（CPU），再在 copy_stream 上
// cudaMemcpyAsync 到设备目标；每个有上传的专家解析完记录一个 done event，主计算 stream
// 在使用该专家权重前 cudaStreamWaitEvent。目标地址生命周期由调用方保证：缓存命中/新插入
// 条目在本次调用全程 pin（epoch+pin 保护，不会被驱逐/设备切换释放）；回退条目在层窗口
// lpool_（下一次 lpool_.reset 之前不会被复用，且每层 MoE 路由的 D2H+stream sync 在专家
// 处理前已排空主 stream，所以跨层复用不与在途 DMA 重叠）。
// 语义：每个切片的字节、enqueue 顺序以及缓存查找/分配/插入/驱逐/回退/统计行为与同步
// h2d 路径完全一致；只是把 H2D 与主 stream 计算重叠。Slots 环形复用，复用前等待该槽位
// 上一次 DMA 完成。析构/shutdown 先同步 copy stream 再释放 pinned 缓冲与事件/流。
// ---------------------------------------------------------------------------
class MoeExpertUploader {
 public:
  // M11-4：kSlots 6→24（3 slices/expert → 8 个在途专家，~15MB pinned），配合 moe_batch_step
  // 深度预取（D=7）让 copy_stream 持续有队列、不再每次专家切换等一个 2MB DMA。
  static constexpr std::size_t kSlots = 24;
  static constexpr std::size_t kDoneRing = 64;

  MoeExpertUploader() = default;
  ~MoeExpertUploader() { shutdown(); }
  MoeExpertUploader(const MoeExpertUploader&) = delete;
  MoeExpertUploader& operator=(const MoeExpertUploader&) = delete;

  void ensure_init() {
    if (ready_) return;
    ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking),
       "moe expert upload stream create");
    for (std::size_t i = 0; i < kSlots; ++i) {
      ck(cudaEventCreateWithFlags(&slots_[i].done, cudaEventDisableTiming),
         "moe expert upload slot event");
    }
    for (std::size_t i = 0; i < kDoneRing; ++i) {
      ck(cudaEventCreateWithFlags(&done_ev_[i], cudaEventDisableTiming),
         "moe expert upload done event");
    }
    ready_ = true;
  }

  /// 入队一次异步 H2D（host_src 在调用返回后可复用；dst 由调用方保护生命周期）。
  void enqueue(void* dst, const void* src, std::size_t bytes, const char* what) {
    ensure_init();
    Slot& s = slots_[next_];
    next_ = (next_ + 1) % kSlots;
    if (s.pending) {
      ck(cudaEventSynchronize(s.done), what);
      s.pending = false;
    }
    if (s.cap < bytes) {
      if (s.buf != nullptr) {
        cudaFreeHost(s.buf);
        s.buf = nullptr;
        s.cap = 0;
      }
      ck(cudaHostAlloc(&s.buf, bytes, cudaHostAllocDefault), what);
      s.cap = bytes;
    }
    std::memcpy(s.buf, src, bytes);
    cudaError_t err = cudaMemcpyAsync(dst, s.buf, bytes, cudaMemcpyHostToDevice, copy_stream_);
    if (err != cudaSuccess) throw Error(Error::Code::Device, what, cudaGetErrorString(err));
    err = cudaEventRecord(s.done, copy_stream_);
    if (err != cudaSuccess) {
      (void)cudaStreamSynchronize(copy_stream_);
      throw Error(Error::Code::Device, what, cudaGetErrorString(err));
    }
    s.pending = true;
  }

  /// M11-5：decode 专用直传（不做 pinned 拷贝，直接从调用方 host 源在 copy_stream 上异步
  /// H2D；pageable 源的 staging 拷贝在 API 内同步完成，DMA 与主 stream 计算重叠）。
  /// 目标生命周期由调用方保证（cache pin / lpool 层窗口 + 主 stream 事件等待）。
  void enqueue_direct(void* dst, const void* src, std::size_t bytes, const char* what) {
    ensure_init();
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy_stream_);
    if (err != cudaSuccess) throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }

  void record_done(std::size_t ring_slot) {
    ck(cudaEventRecord(done_ev_[ring_slot], copy_stream_), "moe expert upload event record");
  }
  void wait_on_main(std::size_t ring_slot) {
    ck(cudaStreamWaitEvent(0, done_ev_[ring_slot], 0), "moe expert upload event wait");
  }
  void shutdown() {
    if (!ready_) return;
    (void)cudaStreamSynchronize(copy_stream_);
    for (std::size_t i = 0; i < kSlots; ++i) {
      if (slots_[i].buf != nullptr) {
        (void)cudaFreeHost(slots_[i].buf);
        slots_[i].buf = nullptr;
      }
      if (slots_[i].done != nullptr) {
        (void)cudaEventDestroy(slots_[i].done);
        slots_[i].done = nullptr;
      }
      slots_[i].cap = 0;
      slots_[i].pending = false;
    }
    for (std::size_t i = 0; i < kDoneRing; ++i) {
      if (done_ev_[i] != nullptr) {
        (void)cudaEventDestroy(done_ev_[i]);
        done_ev_[i] = nullptr;
      }
    }
    if (copy_stream_ != nullptr) {
      (void)cudaStreamDestroy(copy_stream_);
      copy_stream_ = nullptr;
    }
    next_ = 0;
    ready_ = false;
  }

 private:
  struct Slot {
    void* buf = nullptr;
    std::size_t cap = 0;
    cudaEvent_t done = nullptr;
    bool pending = false;
  };
  Slot slots_[kSlots];
  cudaEvent_t done_ev_[kDoneRing] = {};
  cudaStream_t copy_stream_ = nullptr;
  std::size_t next_ = 0;
  bool ready_ = false;
};

// ---------------------------------------------------------------------------
// M12-3（T-18）：lmhead_prune_sm75 精确贪心 argmax 接入（opt-in：PT10_GPU_LMHEAD_PRUNE=1，
// 默认关）。
//
// 背景：真实 bundle 的 output.weight 是 Q6_K [vocab=248320, hidden=2048]（417 MB）。
// lmhead_prune_sm75（shale MIT 移植，已在 src/kernels）从只读 Q6_K 构建 PlaneA 粗索引
// （15,520 tile × 8 superblock × 1856 B ≈ 230 MB）后分两阶段给出 0-ULP 精确贪心 argmax
// （temp==0 / T=1..8）。它是贪心专用：只产出 Likeliest{token, prob=1.0f}，不产出全量
// logits，所以本接入只在显式 opt-in 且调用方已要求「仅贪心 top1」时启用，不改变默认
// 采样语义：
//   * PT10_GPU_LMHEAD_PRUNE=1（默认不设）：lm_head 不再跑全量 gemv_quant；picks 的 token
//     写回 logits_ 时仅置该位置 1.0f、其余为 0.0f（供 host sampler 的 argmax 取到该 token），
//     last_hidden 仍按旧路径 D2H。注意此模式下 logits_ 不再是真实 logits（不能用于
//     temperature>0 / top-k / 概率）；dump 也不能与黄金 logits 对拍。engine 入口已在
//     generate() 对「PRUNE 开、非 VERIFY、!params.greedy()」显式抛 Unsupported（F2 防线）；
//     直接调用 model API 的调用方自行保证贪心语义。
//   * PT10_GPU_LMHEAD_PRUNE_VERIFY=1 与 PRUNE 同时设：仍跑全量 gemv_quant 并输出完整
//     logits（dump 保持黄金），只用 prune 结果与全量 argmax 逐位对账并打印日志，用于真
//     实 bundle 的等价性验证与耗时对比。
// 生命周期：进程级单例（同权重缓存约定，不设静态析构）。持有自己的 lm_head 设备拷贝
// （d_q6k，一次性 H2D）+ PlaneA 工作区，与 layer/global 权重缓存完全解耦，因此
// weight cache 驱逐不会造成悬空指针；Prune 运行时仅在 weight 身份（表/数据指针/字节/
// 几何/设备）变化时重建。若 dtype 不是 Q6_K、几何不匹配（hidden!=2048 或 vocab%16!=0）、
// 非 sm_75 或 init 失败，一律回退到旧全量 gemv_quant 路径。
// ---------------------------------------------------------------------------
struct LmHeadPruneRuntime {
  std::mutex mu;
  bool ready = false;
  bool failed = false;
  const WeightTable* table = nullptr;
  const void* data = nullptr;
  std::size_t n_bytes = 0;
  int dev = -1;
  int n_out = 0;
  int n_in = 0;
  kernels::LmHeadPruneSm75State st{};
  void* d_q6k = nullptr;
  float* d_h = nullptr;
  kernels::Likeliest* d_picks = nullptr;
  std::size_t picks_calls = 0;
};

LmHeadPruneRuntime& lmhead_prune_rt() {
  static LmHeadPruneRuntime* rt = new LmHeadPruneRuntime();  // 进程生命周期
  return *rt;
}

/// 尝试用 lmhead_prune_sm75 对 final_dev[hidden] 做贪心 argmax。成功写 *token_out 返回 true；
/// 几何/dtype/设备不匹配或 init/picks 失败返回 false（调用方回退全量 gemv_quant）。
bool lmhead_prune_try_pick(const HostWeight& h, const WeightTable* table, int dev,
                           const float* final_dev, int hidden, int vocab, bool stats_on,
                           int* token_out) {
  if (h.data == nullptr || h.dtype != DType::Q6_K || h.rows != (std::uint64_t)vocab ||
      h.cols != (std::uint64_t)hidden) {
    return false;
  }
  if (hidden != 2048 || (vocab % 16) != 0) return false;
  const std::size_t row_bytes = dtype_row_bytes(DType::Q6_K, (std::uint64_t)hidden);
  if (row_bytes == 0 || h.n_bytes != (std::size_t)vocab * row_bytes) return false;
  if (!kernels::lmhead_prune_sm75_available()) return false;

  LmHeadPruneRuntime& rt = lmhead_prune_rt();
  std::lock_guard<std::mutex> lk(rt.mu);
  const bool same_key = rt.table == table && rt.data == h.data && rt.n_bytes == h.n_bytes &&
                        rt.dev == dev && rt.n_out == vocab && rt.n_in == hidden;
  if (same_key && rt.failed) return false;
  if (!same_key || (!rt.ready && !rt.failed)) {
    // 清理旧状态后重建（仅在 key 变化或首次调用时发生）。
    if (rt.st.ready) kernels::lmhead_prune_sm75_destroy(&rt.st);
    if (rt.d_q6k != nullptr) cudaFree(rt.d_q6k);
    if (rt.d_h != nullptr) cudaFree(rt.d_h);
    if (rt.d_picks != nullptr) cudaFree(rt.d_picks);
    rt.st = kernels::LmHeadPruneSm75State{};
    rt.d_q6k = nullptr;
    rt.d_h = nullptr;
    rt.d_picks = nullptr;
    rt.ready = false;
    rt.failed = false;
    rt.picks_calls = 0;
    const Clock::time_point t_init0 = Clock::now();
    void* dq = nullptr;
    float* dh = nullptr;
    kernels::Likeliest* dp = nullptr;
    bool ok = cudaMalloc(&dq, h.n_bytes) == cudaSuccess &&
              cudaMalloc(&dh, (std::size_t)hidden * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dp, 8 * sizeof(kernels::Likeliest)) == cudaSuccess;
    if (ok) {
      ok = cudaMemcpyAsync(dq, h.data, h.n_bytes, cudaMemcpyHostToDevice, 0) == cudaSuccess &&
           cudaStreamSynchronize(0) == cudaSuccess;
    }
    if (ok) ok = kernels::lmhead_prune_sm75_init(&rt.st, dq, vocab, hidden, nullptr);
    if (!ok) {
      if (dp != nullptr) cudaFree(dp);
      if (dh != nullptr) cudaFree(dh);
      if (dq != nullptr) cudaFree(dq);
      kernels::lmhead_prune_sm75_destroy(&rt.st);  // init 内部已 destroy 时为 no-op，防御式清理
      rt.table = table;
      rt.data = h.data;
      rt.n_bytes = h.n_bytes;
      rt.dev = dev;
      rt.n_out = vocab;
      rt.n_in = hidden;
      rt.failed = true;
      std::fprintf(stderr,
                   "[gpu-lmhead-prune] init FAILED (fallback to full gemv_quant) vocab=%d "
                   "hidden=%d bytes=%zu\n",
                   vocab, hidden, h.n_bytes);
      std::fflush(stderr);
      return false;
    }
    rt.d_q6k = dq;
    rt.d_h = dh;
    rt.d_picks = dp;
    rt.table = table;
    rt.data = h.data;
    rt.n_bytes = h.n_bytes;
    rt.dev = dev;
    rt.n_out = vocab;
    rt.n_in = hidden;
    rt.ready = true;
    rt.failed = false;
    const double init_ms = ms_since(t_init0);
    const std::size_t n_tiles = (std::size_t)((vocab + 15) / 16);
    const std::size_t plane_a = n_tiles * (std::size_t)(hidden / 256) * 1856u;
    std::fprintf(stderr,
                 "[gpu-lmhead-prune] init ok vocab=%d hidden=%d q6k_copy=%.1f MB planeA=%.1f MB "
                 "init_ms=%.1f (includes %.1f MB H2D + PlaneA build) dev=%d\n",
                 vocab, hidden, static_cast<double>(h.n_bytes) / 1048576.0,
                 static_cast<double>(plane_a) / 1048576.0, init_ms,
                 static_cast<double>(h.n_bytes) / 1048576.0, dev);
    std::fflush(stderr);
  }
  if (!rt.ready) return false;
  ck(cudaMemcpyAsync(rt.d_h, final_dev, (std::size_t)hidden * sizeof(float),
                     cudaMemcpyDeviceToDevice, 0),
     "lmhead_prune final D2D");
  const bool picked = kernels::lmhead_prune_sm75_picks(&rt.st, rt.d_h, rt.d_picks, 1, nullptr);
  if (!picked) {
    (void)cudaGetLastError();
    if (stats_on) {
      std::fprintf(stderr, "[gpu-lmhead-prune] picks returned false -> full gemv fallback\n");
      std::fflush(stderr);
    }
    return false;
  }
  kernels::Likeliest lik{};
  ck(cudaStreamSynchronize(0), "lmhead_prune sync");
  ck(cudaMemcpy(&lik, rt.d_picks, sizeof(kernels::Likeliest), cudaMemcpyDeviceToHost),
     "lmhead_prune picks D2H");
  if (lik.token < 0 || lik.token >= vocab) return false;
  ++rt.picks_calls;
  *token_out = lik.token;
  if (stats_on) {
    std::fprintf(stderr, "[gpu-lmhead-prune] picks=1 token=%d calls=%zu\n", lik.token,
                 rt.picks_calls);
    std::fflush(stderr);
  }
  return true;
}

// ---------------------------------------------------------------------------
// M13-P0（T-24）：单卡设备端 MoE decode（device-route）运行时。
//   - 全量路由专家字节 <= 预算（合成小几何）：build 期整份上传设备（ptr_table 直接指向设备
//     切片，无 host 映射/无 assign/copy）。
//   - 真实 bundle（全专家 ~20.4GB > 预算 6GiB）：表项初始指向 cudaHostRegisterReadOnly|
//     Mapped 的原始 mmap 切片（零拷贝可读）；设备 arena（预算字节，按 slice_bytes 分
//     size-class 环）在每层 route 后由设备 assign 核分配/驱逐，copy 核把 host-mapped 切片
//     拷入 arena，之后 ptr_table 指向设备槽；受害者表项回退 host-mapped 指针。全程无 host
//     同步；build 失败/预算不足/几何不支持自动禁用并回退旧逐槽同步路径。
// ---------------------------------------------------------------------------
struct DevRouteSingleRuntime {
  bool active = false;
  bool built = false;
  bool last_build_disabled = false;
  int device = -1;
  std::uint64_t sig = 0;
  int mode = 0;  ///< 0=off, 1=full_resident, 2=host_mapped_arena
  std::uint32_t n_layers = 0, n_experts = 0, top_k = 0, hidden = 0, exp_w = 0;
  std::uint64_t* host_ptr_dev = nullptr;
  std::uint64_t* ptr_dev = nullptr;
  unsigned char* state_dev = nullptr;
  GpuDevRouteMeta* meta_dev = nullptr;
  GpuDevRouteClass* classes_dev = nullptr;
  std::uint64_t* class_counter_dev = nullptr;
  std::uint32_t* slot_owner_dev = nullptr;
  void* arena = nullptr;
  std::size_t arena_bytes = 0;
  std::size_t full_arena_bytes = 0;
  std::vector<std::pair<std::uintptr_t, std::size_t>> registered;
  std::vector<void*> pinned_bufs;
  std::size_t registered_bytes = 0;
  std::size_t total_expert_bytes = 0;
  std::uint32_t n_classes = 0;
  std::size_t n_slots_total = 0;
  double build_ms = 0.0;
};

inline DevRouteSingleRuntime& devroute_single_runtime() {
  static DevRouteSingleRuntime* r = new DevRouteSingleRuntime();
  return *r;
}

inline void devroute_single_release(DevRouteSingleRuntime& r) {
  for (const auto& pr : r.registered) {
    (void)cudaHostUnregister(reinterpret_cast<void*>(pr.first));
  }
  r.registered.clear();
  for (void* p : r.pinned_bufs) (void)cudaFreeHost(p);
  r.pinned_bufs.clear();
  auto free_dev = [](auto*& p) {
    if (p != nullptr) {
      (void)cudaFree(reinterpret_cast<void*>(p));
      p = nullptr;
    }
  };
  free_dev(r.host_ptr_dev);
  free_dev(r.ptr_dev);
  free_dev(r.state_dev);
  free_dev(r.meta_dev);
  free_dev(r.classes_dev);
  free_dev(r.class_counter_dev);
  free_dev(r.slot_owner_dev);
  if (r.arena != nullptr) {
    (void)cudaFree(r.arena);
    r.arena = nullptr;
  }
  const std::uint64_t keep_sig = r.sig;
  const int keep_dev = r.device;
  r = DevRouteSingleRuntime{};
  r.built = true;
  r.sig = keep_sig;
  r.device = keep_dev;
  r.last_build_disabled = true;
}

class FastForward {
 public:
  FastForward(const GpuModelGeom& g, const arch::Profile& p, const WeightSource& src,
              const WeightTable* table, const std::vector<int>& tokens, GpuModelState& st,
              std::vector<float>* last_hidden, std::vector<float>* logits)
      : g_(g),
        p_(p),
        src_(src),
        table_(table),
        tokens_(tokens),
        st_(st),
        last_hidden_(last_hidden),
        logits_(logits),
        adapter_(arch::create_adapter(p.kind)) {}

  ~FastForward() {
    // M10-1（T-55）：先排空异步专家上传 copy stream，再释放缓存 pin / 存储。
    uploader_.shutdown();
    if (!pinned_entries_.empty()) {
      weight_cache_unpin_all(weight_cache(), pinned_entries_);
      pinned_entries_.clear();
    }
    // M7-2：expert 缓存 pin 与层/全局缓存分开（两个实例各自 unpin）。
    if (!pinned_expert_entries_.empty()) {
      weight_cache_unpin_all(expert_cache(), pinned_expert_entries_);
      pinned_expert_entries_.clear();
    }
  }

  void run();

 private:
  float* palloc(std::size_t n, const char* what) {
    return static_cast<float*>(ppool_.alloc(n * sizeof(float), what));
  }
  float* lalloc(std::size_t n, const char* what) {
    return static_cast<float*>(lpool_.alloc(n * sizeof(float), what));
  }

  void h2d(void* dst, const void* src, std::size_t bytes, const char* what) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, 0), what);
    bytes_uploaded_ += bytes;
  }

  DevWeight upload(const HostWeight& h, DevPool& pool, const char* what,
                   const std::string& name);
  DevWeight load_weight(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                        DevPool& pool, const char* what, bool need_f32 = false);
  float* load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool, const char* what,
                      bool required);
  const float* ensure_f32(DevWeight& w, DevPool& pool, const char* what);
  RawExps make_exps(const std::string& name, std::uint64_t n_experts, std::uint64_t rows_per_exp,
                    std::uint64_t cols, const char* what);
  // M4-2/M6-3 跨调用权重缓存（全局权重 + 非专家层权重）
  DevWeight cached_weight(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                          const char* what, bool need_f32, bool is_layer, DevPool& pool);
  const float* cached_f32_vec(const std::string& name, std::uint64_t n, const char* what,
                              bool required);
  void init_embedding_fullcache(const std::string& name, std::uint64_t hidden, float* row_f32);

  void init_embedding();
  void run_layer(std::uint32_t l);
  void load_mixer(std::uint32_t l, bool full, const std::string& prefix);
  void load_moe(std::uint32_t l);
  void load_dense(std::uint32_t l);
  void prepare_state(std::uint32_t l, bool full);
  bool state_cache_validate(std::uint32_t pos_base);
  void state_cache_prepare(std::uint32_t max_pos, int dev);
  void state_cache_commit();
  void invalidate_state_cache();
  void gdn_step(const float* xn, float* out);
  void dense_step(const float* xn, float* out);
  void full_attn_step(std::uint32_t pos, const float* xn, float* out);
  void moe_step(const float* xn, float* out);
  bool dev_route_prepare();
  void moe_step_dev_route(const float* xn, float* out);
  void slice_gemv(const RawExps& r, const void* dslice, const float* x, float* y) const;
  void slice_gemv_multi(const RawExps& r, const void* dslice, const float* x, std::size_t m,
                        float* y) const;
  // M8-2（T-37）：预填批处理（MoeW/dense 层 phase2 批量 FFN；缓冲惰性分配在 ppool_）。
  void ensure_batch_buffers();
  void moe_batch_step(std::uint32_t l);
  void dense_batch_step();
  // M9-1（T-48）：批处理 mixer 阶段（HC/GDN/FullAttn 跨 token 批处理，逐位一致）。
  void gdn_batch_step();
  void full_attn_batch_step();
  const void* expert_slice(const RawExps& r, std::uint64_t e,
                           std::unordered_map<std::uint64_t, const void*>& cache,
                           const char* what);
  template <bool kAsync>
  const void* expert_slice_impl(const RawExps& r, std::uint64_t e,
                                std::unordered_map<std::uint64_t, const void*>& cache,
                                const char* what, bool* did_upload, bool bypass_cache,
                                bool direct_upload = false);
  /// M10-1（T-55）：批量路径专用，缓存语义与 expert_slice 逐项相同，miss 的 H2D 走 pinned
  /// 异步 staging（did_upload 返回本调用是否实际 enqueue 了上传）。M11-5：bypass_cache=true
  /// 时先对 expert cache 做只读查找（命中直接返回已有设备指针并 pin，不插入/不驱逐/不改
  /// LRU）；未命中仍走 lpool fallback 上传（仅计入 miss/fallback 计数）。
  const void* expert_slice_async(const RawExps& r, std::uint64_t e,
                                 std::unordered_map<std::uint64_t, const void*>& cache,
                                 const char* what, bool* did_upload, bool bypass_cache,
                                 bool direct_upload = false);
  void finish();

  const GpuModelGeom& g_;
  const arch::Profile& p_;
  const WeightSource& src_;
  const WeightTable* table_ = nullptr;
  const std::vector<int>& tokens_;
  GpuModelState& st_;
  std::vector<float>* last_hidden_;
  std::vector<float>* logits_;
  std::unique_ptr<const arch::ArchAdapter> adapter_;

  std::uint32_t pos_base_ = 0;
  std::uint32_t max_pos_ = 0;
  std::size_t ntok_ = 0;
  bool progress_ = false;
  bool breakdown_ = false;
  bool stats_ = false;

  DevPool ppool_;  ///< 整次调用常驻（残差栈、scratch、final/lm_head）
  DevPool lpool_;  ///< 层窗口（每层 reset 复用）

  float* mixed_ = nullptr;
  float* mixer_out_ = nullptr;
  float* ffn_out_ = nullptr;
  float* inject_ = nullptr;
  float* xn_ = nullptr;
  float* lo_ = nullptr;
  float* gate_ = nullptr;
  std::vector<float*> stacks_;
  float* final_ = nullptr;

  GdnW gdn_;
  FullW full_;
  MoeW moe_;
  struct DenseW {
    DevWeight gate;  ///< [mlp_width, hidden]
    DevWeight up;    ///< [mlp_width, hidden]
    DevWeight down;  ///< [hidden, mlp_width]
    float* g = nullptr;
    float* u = nullptr;
    float* prod = nullptr;
    std::uint32_t width = 0;
  };
  DenseW dense_;
  struct StateDev {
    float* conv_hist = nullptr;  ///< [(K-1)*conv_ch]
    float* ssm = nullptr;        ///< [v_heads, hd_v, hd_k]
    float* keys = nullptr;       ///< [max_pos, kv_dim]
    float* values = nullptr;     ///< [max_pos, kv_dim]
    float* indexer_keys = nullptr;  ///< [max_pos, idx_dim]
  };
  StateDev sd_;

  // M4-2：跨调用缓存/统计状态
  std::uint64_t epoch_ = 0;
  bool use_state_cache_ = false;
  bool state_cache_hit_ = false;
  bool state_cache_used_ = false;
  bool state_cache_resident_ = false;
  std::vector<StateLayerDev> call_state_;
  std::size_t state_upload_bytes_ = 0;
  std::size_t state_writeback_bytes_ = 0;
  // M4-5：PLE 运行时（仅 PT10_GPU_PLE=1 且 profile.has_ple() 时 active）。
  GpuPleRuntime ple_;
  bool ple_on_ = false;
  std::size_t state_cache_saved_bytes_ = 0;
  std::size_t weight_hits_ = 0;
  std::size_t weight_misses_ = 0;
  std::size_t weight_saved_bytes_ = 0;
  std::size_t layer_weight_hits_ = 0;
  std::size_t layer_misses_ = 0;
  std::size_t layer_saved_bytes_ = 0;
  GpuWeightCacheInfo cache_t0_info_{};
  std::vector<WeightCacheEntry*> pinned_entries_;
  // M7-2：routed expert 切片跨调用缓存（独立实例/预算/统计；不影响上面的层/全局缓存语义）。
  GpuExpertCacheInfo expert_t0_info_{};
  std::vector<WeightCacheEntry*> pinned_expert_entries_;
  std::size_t expert_budget_ = 0;  ///< M11-5：本次调用解析的 expert cache 预算（避免每切片 getenv）
  int call_dev_ = -1;              ///< M11-5：本次调用 CUDA 设备（避免每切片 cudaGetDevice）
  std::size_t expert_hits_ = 0;
  std::size_t expert_misses_ = 0;
  std::size_t expert_saved_bytes_ = 0;
  std::size_t expert_fallbacks_ = 0;
  std::size_t expert_fallback_bytes_ = 0;
  std::size_t embd_row_hits_ = 0;
  std::size_t embd_row_saved_bytes_ = 0;
  bool embd_full_cache_ = false;
  bool lm_head_hit_ = false;
  std::size_t output_hc_hits_ = 0;

  std::size_t bytes_uploaded_ = 0;
  std::size_t expert_slices_ = 0;
  std::size_t route_syncs_ = 0;
  std::size_t lpool_peak_ = 0;
  std::size_t ppool_bytes_ = 0;

  // M8-2（T-37）：MoE/FFN 预填批处理。
  struct MoeBatchBufs {
    bool allocated = false;
    std::uint32_t max_cols = 0;
    float* xb = nullptr;            ///< [ntok, hidden] 各 token 的 FFN 输入（ffn HC read mixed）
    float* out = nullptr;           ///< [ntok, hidden] 批量 FFN 输出（phase3 HC write 用）
    float* ye = nullptr;            ///< [ntok, hidden] routed 专家输出暂存
    float* sye = nullptr;           ///< M11-4 [ntok, hidden] shared 专家输出（提前计算，combine 后加）
    float* xg = nullptr;            ///< [ntok, max_cols] 每个专家 gather 后的输入 Xg
    float* ge = nullptr;            ///< [ntok, max_cols] gate / shared gate 投影
    float* ue = nullptr;            ///< [ntok, max_cols] up / shared up 投影
    float* pe = nullptr;            ///< [ntok, max_cols] SwiGLU 乘积
    float* logits = nullptr;        ///< [ntok, n_experts] router logits
    std::int32_t* sel_e = nullptr;  ///< [ntok, top_k] 路由 expert（未写槽位 -1）
    float* sel_w = nullptr;         ///< [ntok, top_k] 路由权重
    std::int32_t* assign_t = nullptr;  ///< [total <= ntok*top_k] 按 expert 分组的 token idx
    float* yslot = nullptr;         ///< [top_k, ntok, hidden] slot-major routed 专家输出暂存
    float* wslot = nullptr;         ///< [top_k, ntok] slot-major 路由权重（无效槽 0）
    std::int32_t* assign_row = nullptr;  ///< [total] slot-major 行号 slot*ntok + token
    float* inject_f = nullptr;      ///< [ntok, streams] 各 token 的 ffn HC inject
    float* sgate = nullptr;         ///< [ntok] shared expert sigmoid 标量
    float* sscore = nullptr;        ///< [ntok] shared_router 输出 [ntok, 1]
    std::vector<std::int32_t> h_sel_e;
    std::vector<float> h_sel_w;
    std::vector<std::uint32_t> counts, offsets;
    std::vector<std::size_t> expert_order;  ///< M10-1：非空专家按 token 序首次出现排序
    std::vector<std::size_t> proc_order;    ///< M11-4：实际处理顺序（bypass 时重/轻交错）
    std::vector<std::int32_t> h_assign_t;
    std::vector<std::int32_t> h_assign_row;
    std::vector<float> h_wslot;
  };
  // M9-1（T-48）：批处理 HC/GDN/FullAttn 阶段缓冲（ppool_ 惰性一次分配；HC 与 mixer 阶段
  // 对同一 scratch 区域按阶段复用，见 ensure_batch_buffers）。
  struct PrefillBufs {
    float** stacks_dev = nullptr;  ///< device 端 float*[ntok] 残差栈指针表
    std::vector<float*> h_stacks;  ///< 上传用 host 影子（生命周期覆盖调用）
    float* mixed = nullptr;        ///< [ntok, hidden] HC read(attn) 输出 / mixer 输入
    float* mixer_out = nullptr;    ///< [ntok, hidden] mixer 输出
    float* inject_a = nullptr;     ///< [ntok, streams] HC attn inject
    float* xn = nullptr;           ///< HC scratch [ntok, width]
    float* lo = nullptr;           ///< HC scratch [ntok, lowrank]（M11-3 起不再分配 gate 中间张量）
    float* qkvz = nullptr;         ///< GDN scratch [ntok, 2kd+2vd]
    float* ba = nullptr;           ///< GDN scratch [ntok, 2*v_heads]
    float* alpha = nullptr;        ///< GDN scratch [ntok, v_heads]
    float* beta = nullptr;         ///< GDN scratch [ntok, v_heads]
    float* conv_out = nullptr;     ///< GDN scratch [ntok, conv_ch]
    float* head_out = nullptr;     ///< GDN scratch [ntok, v_heads, hd_v]
    float* gated = nullptr;        ///< GDN scratch [ntok, vd]
    float* qgate = nullptr;        ///< FullAttn scratch [ntok, 2*q_dim]
    float* q_buf = nullptr;        ///< FullAttn scratch [ntok, q_dim]
    float* gate_buf = nullptr;     ///< FullAttn scratch [ntok, q_dim]
    float* y = nullptr;            ///< FullAttn scratch [ntok, q_dim]
    float* idx_q = nullptr;        ///< FullAttn scratch [ntok, idx_heads*idx_dim]
    float* attn_out = nullptr;     ///< FullAttn 单 token 注意力输出 scratch [q_dim]
  };
  MoeBatchBufs batch_;
  PrefillBufs pre_;
  MoeExpertUploader uploader_;  ///< M10-1：批处理专家切片异步 H2D（仅批量路径使用）
  bool moe_batch_on_ = false;
  bool decode_async_ = true;  ///< M11-5：decode moe_step 专家异步预取（PT10_MOE_DECODE_ASYNC=0 关闭）
  bool hc_q8_direct_ = true;  ///< M12-3：HC Q8_0 权重直读（PT10_HC_Q8_DIRECT=0 退回 F32 展开路径）
  float* hc8_scr_up_ = nullptr;            ///< prefill 批处理临时 F32 scratch（整次 forward 复用；ppool_）
  float* hc8_scr_di_ = nullptr;
  std::size_t hc8_scr_up_n_ = 0;           ///< scratch 容量（float 个数）
  std::size_t hc8_scr_di_n_ = 0;
  bool lmhead_prune_ = false;         ///< M12-3：lmhead_prune_sm75 贪心接入（PT10_GPU_LMHEAD_PRUNE=1）
  bool lmhead_prune_verify_ = false;  ///< M12-3：保留全量 logits 只对账（PT10_GPU_LMHEAD_PRUNE_VERIFY=1）
  // M13-P0：设备端路由 decode（仅 ntok==1 非批处理 + PT10_GPU_DEVICE_ROUTE=1）。
  bool dev_route_on_ = false;
  float* dr_prod_ = nullptr;
  std::uint64_t* dr_route_src_ = nullptr;
  std::uint64_t* dr_route_dst_ = nullptr;
  std::int32_t* dr_err_ = nullptr;
  MoeBatchMode moe_batch_mode_ = MoeBatchMode::kAuto;
  const char* moe_batch_mode_name_ = "auto";
  std::size_t moe_batch_layers_ = 0;
  std::size_t dense_batch_layers_ = 0;
  std::size_t moe_batch_tokens_ = 0;
  std::size_t moe_batch_experts_ = 0;
  std::size_t old_route_syncs_ = 0;

  Clock::time_point run_t0_;
  std::uint32_t cur_layer_ = 0;
  bool cur_full_ = false;
  std::size_t cur_ntok_ = 0;
};

// ---- 权重装载 ----

DevWeight FastForward::upload(const HostWeight& h, DevPool& pool, const char* what,
                              const std::string& name) {
  DevWeight w;
  w.rows = h.rows;
  w.cols = h.cols;
  const std::uint64_t nelem = h.rows * h.cols;
  if (h.dtype == DType::F32) {
    if (h.n_bytes != nelem * sizeof(float)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model: F32 weight byte size mismatch ") + what, name);
    }
    float* d = static_cast<float*>(pool.alloc(h.n_bytes, what));
    h2d(d, h.data, h.n_bytes, what);
    w.f32 = d;
    w.dtype = DType::F32;
    return w;
  }
  if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
    if (h.n_bytes != nelem * 2) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model: 16-bit weight byte size mismatch ") + what, name);
    }
    std::uint16_t* tmp = static_cast<std::uint16_t*>(pool.alloc(h.n_bytes, what));
    h2d(tmp, h.data, h.n_bytes, what);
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
                  std::string("gpu_model: quantized weight byte geometry mismatch ") + what,
                  name + " row_bytes=" + std::to_string(rb) + " rows=" + std::to_string(h.rows) +
                      " n_bytes=" + std::to_string(h.n_bytes));
    }
    void* d = pool.alloc(h.n_bytes, what);
    h2d(d, h.data, h.n_bytes, what);
    w.raw = d;
    w.dtype = h.dtype;
    return w;
  }
  throw Error(Error::Code::Unsupported,
              std::string("gpu_model: weight dtype not supported on GPU path: ") + what,
              name + " dtype=" + to_string(h.dtype));
}

DevWeight FastForward::load_weight(const std::string& name, std::uint64_t rows,
                                   std::uint64_t cols, DevPool& pool, const char* what,
                                   bool need_f32) {
  // M6-3：层权重也走进程级跨调用缓存（键含 device/表/数据地址/字节/几何/dtype/摘要）；
  // 预算不足/禁用时回退到调用侧池上传（pool 为 lpool_ → 层窗口复用）。
  return cached_weight(name, rows, cols, what, need_f32, true, pool);
}

float* FastForward::load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool,
                                 const char* what, bool required) {
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    if (required) {
      throw Error(Error::Code::Contract, std::string("gpu_model: missing weight ") + what, name);
    }
    return nullptr;
  }
  if (h.rows * h.cols != n) {
    throw Error(Error::Code::Contract, std::string("gpu_model: vector length mismatch ") + what,
                name + " got=" + std::to_string(h.rows * h.cols) + " expected=" +
                    std::to_string(n));
  }
  DevWeight w = cached_weight(name, h.rows, h.cols, what, true, true, pool);
  return const_cast<float*>(w.f32);
}

const float* FastForward::ensure_f32(DevWeight& w, DevPool& pool, const char* what) {
  if (w.f32 != nullptr) return w.f32;
  if (w.raw == nullptr) {
    throw Error(Error::Code::Internal, "gpu_model: ensure_f32 on empty weight", what);
  }
  const std::uint64_t nelem = w.rows * w.cols;
  float* d = static_cast<float*>(pool.alloc(nelem * sizeof(float), what));
  kernels::dequant_row(w.raw, w.dtype, static_cast<std::int64_t>(nelem), d, nullptr);
  w.f32 = d;
  return d;
}

// ---- M4-2/M6-3 跨调用权重缓存（全局权重 + 非专家层权重）----

DevWeight FastForward::cached_weight(const std::string& name, std::uint64_t rows,
                                     std::uint64_t cols, const char* what, bool need_f32,
                                     bool is_layer, DevPool& pool) {
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    throw Error(Error::Code::Contract, std::string("gpu_model: missing weight ") + what, name);
  }
  if (h.rows != rows || h.cols != cols) {
    throw Error(Error::Code::Contract, std::string("gpu_model: weight shape mismatch ") + what,
                name + " got=[" + std::to_string(h.cols) + "," + std::to_string(h.rows) +
                    "] expected=[" + std::to_string(cols) + "," + std::to_string(rows) + "]");
  }
  const std::uint64_t nelem = rows * cols;
  const bool to_f32 = need_f32 || h.dtype == DType::F16 || h.dtype == DType::BF16;
  std::size_t cache_bytes = 0;
  if (h.dtype == DType::F32) {
    if (h.n_bytes != nelem * sizeof(float)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model: F32 weight byte size mismatch ") + what, name);
    }
    cache_bytes = h.n_bytes;
  } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
    if (h.n_bytes != nelem * 2) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model: 16-bit weight byte size mismatch ") + what, name);
    }
    cache_bytes = static_cast<std::size_t>(nelem * sizeof(float));
  } else if (is_quant_gemv_dtype(h.dtype)) {
    const std::size_t rb = row_bytes_or_throw(h.dtype, cols, what, name);
    if (static_cast<std::uint64_t>(rb) * rows != h.n_bytes) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model: quantized weight byte geometry mismatch ") + what,
                  name + " row_bytes=" + std::to_string(rb) + " rows=" + std::to_string(rows) +
                      " n_bytes=" + std::to_string(h.n_bytes));
    }
    cache_bytes = to_f32 ? static_cast<std::size_t>(nelem * sizeof(float)) : h.n_bytes;
  } else {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model: weight dtype not supported on GPU path: ") + what,
                name + " dtype=" + to_string(h.dtype));
  }

  const int dev = current_cuda_device();
  const std::size_t budget = weight_cache_budget_bytes();
  const std::uint64_t digest = host_weight_digest(h.data, h.n_bytes);
  const char* role = is_layer ? (to_f32 ? "layer-f32" : "layer-native")
                              : (to_f32 ? "f32" : "native");
  const std::string key = make_weight_key(dev, table_, name, h, role, digest);

  WeightCache& wc = weight_cache();
  {
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    if (dev < 0 || budget == 0) {
      wc.misses += 1;
      if (is_layer) wc.layer_misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += h.n_bytes;
      weight_misses_ += 1;
      if (is_layer) layer_misses_ += 1;
    } else {
      weight_cache_sync_device_locked(wc, dev);
      WeightCacheEntry* hit = nullptr;
      if (weight_cache_lookup_locked(wc, key, epoch_, is_layer, &hit)) {
        pinned_entries_.push_back(hit);
        ++weight_hits_;
        weight_saved_bytes_ += hit->source_bytes;
        if (is_layer) {
          ++layer_weight_hits_;
          layer_saved_bytes_ += hit->source_bytes;
        }
        return hit->w;
      }
      WeightSlab* slab = nullptr;
      std::size_t off = 0;
      void* dst = nullptr;
      if (weight_cache_alloc_locked(wc, cache_bytes, epoch_, budget, dev, &slab, &off, &dst)) {
        DevWeight w;
        w.rows = rows;
        w.cols = cols;
        try {
          if (!to_f32) {
            h2d(dst, h.data, cache_bytes, what);
            if (h.dtype == DType::F32) {
              w.f32 = static_cast<float*>(dst);
              w.dtype = DType::F32;
            } else {
              w.raw = dst;
              w.dtype = h.dtype;
            }
          } else if (h.dtype == DType::F32) {
            h2d(dst, h.data, cache_bytes, what);
            w.f32 = static_cast<float*>(dst);
            w.dtype = DType::F32;
          } else {
            float* dst32 = static_cast<float*>(dst);
            void* tmp = pool.alloc(h.n_bytes, what);
            h2d(tmp, h.data, h.n_bytes, what);
            if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
              if (h.dtype == DType::BF16) {
                glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                       static_cast<std::int64_t>(nelem), nullptr);
              } else {
                glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                      static_cast<std::int64_t>(nelem), nullptr);
              }
            } else {
              kernels::dequant_row(tmp, h.dtype, static_cast<std::int64_t>(nelem), dst32, nullptr);
            }
            w.f32 = dst32;
            w.dtype = DType::F32;
          }
        } catch (...) {
          weight_cache_slot_rollback_locked(wc, slab, off, current_cuda_device());
          throw;
        }
        WeightCacheEntry* ent = weight_cache_insert_locked(wc, key, w, cache_bytes, h.n_bytes,
                                                            is_layer, epoch_, slab, off);
        pinned_entries_.push_back(ent);
        weight_misses_ += 1;
        if (is_layer) layer_misses_ += 1;
        return w;
      }
      // 预算不足/无可驱逐条目：回退到当次调用池上传（语义同上）。
      wc.misses += 1;
      if (is_layer) wc.layer_misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += h.n_bytes;
      weight_misses_ += 1;
      if (is_layer) layer_misses_ += 1;
    }
  }
  DevWeight fb = upload(h, pool, what, name);
  if (need_f32) ensure_f32(fb, pool, what);
  return fb;
}

const float* FastForward::cached_f32_vec(const std::string& name, std::uint64_t n,
                                         const char* what, bool required) {
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    if (required) {
      throw Error(Error::Code::Contract, std::string("gpu_model: missing weight ") + what, name);
    }
    return nullptr;
  }
  if (h.rows * h.cols != n) {
    throw Error(Error::Code::Contract, std::string("gpu_model: vector length mismatch ") + what,
                name + " got=" + std::to_string(h.rows * h.cols) + " expected=" +
                    std::to_string(n));
  }
  DevWeight w = cached_weight(name, h.rows, h.cols, what, true, false, ppool_);
  return w.f32;
}

RawExps FastForward::make_exps(const std::string& name, std::uint64_t n_experts,
                               std::uint64_t rows_per_exp, std::uint64_t cols,
                               const char* what) {
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    throw Error(Error::Code::Contract, std::string("gpu_model: missing weight ") + what, name);
  }
  if (h.cols != cols || h.rows != n_experts * rows_per_exp) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model: expert stack shape mismatch ") + what,
                name + " got=[" + std::to_string(h.cols) + "," + std::to_string(h.rows) +
                    "] expected cols=" + std::to_string(cols) + " rows=" +
                    std::to_string(n_experts * rows_per_exp));
  }
  if (!(h.dtype == DType::F32 || is_quant_gemv_dtype(h.dtype))) {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model: expert dtype not supported: ") + what,
                name + " dtype=" + to_string(h.dtype));
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, what, name);
  if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model: expert stack byte geometry mismatch ") + what, name);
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

void FastForward::slice_gemv(const RawExps& r, const void* dslice, const float* x,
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

/// M8-2（T-37）：专家切片的批量 GEMV（m 个 token 共用一份权重块；m >= 0）。
void FastForward::slice_gemv_multi(const RawExps& r, const void* dslice, const float* x,
                                   std::size_t m, float* y) const {
  const std::int64_t mm = static_cast<std::int64_t>(m);
  if (r.dtype == DType::F32) {
    kernels::gpu_gemv_f32_multi(static_cast<const float*>(dslice),
                                static_cast<std::int64_t>(r.rows_per_expert),
                                static_cast<std::int64_t>(r.cols), x, mm, y, nullptr);
  } else {
    kernels::gpu_gemv_quant_multi(dslice, r.dtype,
                                  static_cast<std::int64_t>(r.rows_per_expert),
                                  static_cast<std::int64_t>(r.cols), x, mm, y, nullptr);
  }
}

bool trackb_mmvq_slice_ok(const RawExps& r, std::int64_t x_cols) {
  if (!g_tb_mmvq_on) return false;
  if (static_cast<std::int64_t>(r.cols) != x_cols) return false;
  if (!trackb_mmvq_dtype_ok(r.dtype)) return false;
  const std::int64_t be = kernels::gemv_block_elements(r.dtype);
  if (be == 0 || r.cols == 0 || r.cols % 32 != 0 || r.cols % (std::uint64_t)be != 0) return false;
  return true;
}

void trackb_slice_gemv_xq(const RawExps& r, const void* dslice, const void* xq, float* y) {
  kernels::mmvq(dslice, r.dtype, static_cast<std::int64_t>(r.rows_per_expert),
                static_cast<std::int64_t>(r.cols), xq, 1, y, nullptr);
}

// ---- M8-2（T-37）：MoE/FFN 预填批处理 ----
//
// 重排（仅当 moe_batch_on_ 时启用；HC/attention/GDN/PLE 仍逐 token 顺序执行）：
//   phase1  逐 token：PLE inject(可选) → HC read(attn) → mixer → HC write(attn) →
//                     HC read(ffn)，mixed 直接写入 Xb[t*hidden]，ffn inject 写入
//                     inject_f[t*streams]（Xb/inject_f 由 ppool_ 惰性一次分配）。
//   phase2  批量 FFN（每层一次）：MoE = router gemv_f32/quant_multi → route_multi（单次
//           launch）→ 一次 sel/w D2H + stream sync → host 按 expert 分组 counts/offsets/
//           assign_tok/assign_row/wslot → H2D 小缓冲 → out 清零 → 对每个非空 expert：
//           expert_slice（沿用 M7-2 缓存）→ gather Xb → gate/up 批量 GEMV → silu_mul →
//           down 批量 GEMV → scatter_store_rows 到 slot-major Yslot[i*ntok + token]；全部专家
//           后按 slot i = 0..top_k-1 逐个 glue::add_scaled_rows_dev(out += wslot_i * Yslot_i，
//           fmaf 同旧 add_scaled_dev 的 FFMA)；shared expert：shared_router 批量 → sigmoid →
//           s_gate/s_up 批量 → silu_mul → s_down 批量 → glue::add_scaled_rows_dev 到 out。
//           dense 层 = gate/up 批量 → silu_mul → down 批量。
//   phase3  逐 token：HC write(ffn)（out[t] 与 inject_f[t]）。
//
// 数值说明（M8-5/T-44）：M8-1 的 multi GEMV/route 与单 token 版本逐位一致；combine 用
// slot-major Yslot 按旧路径的槽位顺序（i 升序，无效槽权重 0/行保持 0）与同一 add-scaled
// 表达式累积，故批处理与旧逐 token 路径逐位一致（合成/真实对拍 diff 0.000e+00）。
// 异常/回滚：缓冲均在 ppool_（随本次调用释放）；host 状态仅在 state_cache_commit 提交，
// 中途抛错不改 st_（与旧路径一致）。
void FastForward::ensure_batch_buffers() {
  MoeBatchBufs& bb = batch_;
  if (bb.allocated) return;
  const std::size_t ntok = ntok_;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  std::uint32_t max_cols = 1;
  std::uint32_t n_experts = 1;
  std::uint32_t top_k = 1;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (g_.layer_moe[l]) {
      max_cols = std::max(max_cols, p_.moe.intermediate);
      n_experts = std::max(n_experts, p_.moe.n_experts);
      top_k = std::max(top_k, p_.moe.experts_per_token);
    } else {
      max_cols = std::max(max_cols, p_.mlp.intermediate);
    }
  }
  bb.max_cols = max_cols;
  bb.xb = palloc(ntok * hidden, "moe_batch_xb");
  bb.out = palloc(ntok * hidden, "moe_batch_out");
  bb.ye = palloc(ntok * hidden, "moe_batch_ye");
  bb.sye = palloc(ntok * hidden, "moe_batch_sye");
  // gather 后的专家输入行宽是 hidden（不是 intermediate）；旧实现按 max_cols 分配会在
  // cnt*hidden > ntok*max_cols 时越界写坏相邻的 gate 缓冲（M8-2 调试发现）。
  bb.xg = palloc(ntok * hidden, "moe_batch_xg");
  bb.ge = palloc(ntok * max_cols, "moe_batch_ge");
  bb.ue = palloc(ntok * max_cols, "moe_batch_ue");
  bb.pe = palloc(ntok * max_cols, "moe_batch_pe");
  bb.logits = palloc(ntok * n_experts, "moe_batch_logits");
  bb.sel_e = static_cast<std::int32_t*>(
      ppool_.alloc(ntok * top_k * sizeof(std::int32_t), "moe_batch_sel_e"));
  bb.sel_w = palloc(ntok * top_k, "moe_batch_sel_w");
  bb.assign_t = static_cast<std::int32_t*>(
      ppool_.alloc(ntok * top_k * sizeof(std::int32_t), "moe_batch_assign_t"));
  bb.inject_f = palloc(ntok * streams, "moe_batch_inject_f");
  bb.sgate = palloc(ntok, "moe_batch_sgate");
  bb.sscore = palloc(ntok, "moe_batch_sscore");
  // M8-5（T-44）：slot-major 专家输出暂存 [top_k, ntok, hidden] + slot 权重 [top_k, ntok]
  // + 行号 [ntok*top_k]（均在本次调用 ppool_ 内，结束随 ppool_ 释放；hidden=2048/top8、
  // 2056 token 时 yslot ≈ 134.7 MB）。
  bb.yslot = palloc(ntok * top_k * hidden, "moe_batch_yslot");
  bb.wslot = palloc(ntok * top_k, "moe_batch_wslot");
  bb.assign_row = static_cast<std::int32_t*>(
      ppool_.alloc(ntok * top_k * sizeof(std::int32_t), "moe_batch_assign_row"));
  bb.h_sel_e.resize(ntok * top_k);
  bb.h_sel_w.resize(ntok * top_k);

  // M9-1（T-48）：批处理 HC/GDN/FullAttn 阶段缓冲。mid phase scratch 按阶段复用：
  // HC read(attn: xn/lo/gate) → mixer(GDN 或 FullAttn 中间缓冲) → HC read(ffn: xn/lo/gate)
  // 三组生命周期互斥，共用 max(HC, GDN, FullAttn) 的 scratch 区；mixed/mixer_out/inject_a
  // 跨阶段保留。N=2056 实测额外设备显存 ≈ 338 MB（scratch 303 MB + 2*ntok*hidden）。
  {
    PrefillBufs& pb = pre_;
    const std::size_t ntok_sz = ntok;
    const std::size_t width = g_.hc_width;
    const std::size_t lowrank = g_.hc_lowrank;
    const std::size_t hidden_sz = hidden;
    const std::size_t streams_sz = streams;
    const std::size_t kd = g_.kd;
    const std::size_t vd = g_.vd;
    const std::size_t conv_ch = g_.conv_ch;
    const std::size_t v_heads = g_.gdn_v_heads;
    const std::size_t hd_v = g_.gdn_hd_v;
    const std::size_t q_dim = g_.q_dim;
    const std::size_t idx_total =
        g_.indexer ? static_cast<std::size_t>(g_.idx_heads) * g_.idx_dim : 0;
    const std::size_t hc_floats = ntok_sz * (width + lowrank);
    // M11-4：qrep/krep 不再物化（state 核 group 折叠直接读 conv_out）。
    const std::size_t gdn_floats =
        ntok_sz * ((2 * kd + 2 * vd) + conv_ch + v_heads * hd_v + vd + 2 * v_heads + v_heads +
                   v_heads);
    const std::size_t fa_floats = ntok_sz * (5 * q_dim + idx_total) + q_dim;
    std::size_t scratch_floats = std::max(hc_floats, std::max(gdn_floats, fa_floats));
    if (scratch_floats == 0) scratch_floats = 1;
    pb.mixed = palloc(ntok_sz * hidden_sz, "prefill_mixed");
    pb.mixer_out = palloc(ntok_sz * hidden_sz, "prefill_mixer_out");
    pb.inject_a = palloc(ntok_sz * streams_sz, "prefill_inject_a");
    float* scratch = palloc(scratch_floats, "prefill_scratch");
    // HC scratch 视图（M11-3：gate 已由融合 kernel 消费，不再物化）
    pb.xn = scratch;
    pb.lo = pb.xn + ntok_sz * width;
    // GDN scratch 视图
    pb.qkvz = scratch;
    pb.conv_out = pb.qkvz + ntok_sz * (2 * kd + 2 * vd);
    pb.head_out = pb.conv_out + ntok_sz * conv_ch;
    pb.gated = pb.head_out + ntok_sz * vd;
    pb.ba = pb.gated + ntok_sz * vd;
    pb.alpha = pb.ba + ntok_sz * 2 * v_heads;
    pb.beta = pb.alpha + ntok_sz * v_heads;
    // FullAttn scratch 视图
    pb.qgate = scratch;
    pb.q_buf = pb.qgate + ntok_sz * 2 * q_dim;
    pb.gate_buf = pb.q_buf + ntok_sz * q_dim;
    pb.y = pb.gate_buf + ntok_sz * q_dim;
    pb.idx_q = pb.y + ntok_sz * q_dim;
    pb.attn_out = pb.idx_q + ntok_sz * idx_total;
    // 残差栈指针表（device 端 float*[ntok]；不改变 bytes_uploaded_ 记账口径）
    pb.stacks_dev =
        static_cast<float**>(ppool_.alloc(ntok_sz * sizeof(float*), "prefill_stack_ptrs"));
    pb.h_stacks = stacks_;
    ck(cudaMemcpyAsync(pb.stacks_dev, pb.h_stacks.data(), ntok_sz * sizeof(float*),
                       cudaMemcpyHostToDevice, 0),
       "prefill stack pointers H2D");
  }
  bb.allocated = true;
}

void FastForward::dense_batch_step() {
  DenseW& d = dense_;
  MoeBatchBufs& bb = batch_;
  const std::size_t ntok = ntok_;
  gemv_dev_multi(d.gate, bb.xb, static_cast<std::int64_t>(ntok), bb.ge);
  gemv_dev_multi(d.up, bb.xb, static_cast<std::int64_t>(ntok), bb.ue);
  glue::silu_mul(bb.ge, bb.ue, bb.pe, static_cast<std::int64_t>(ntok * d.width), nullptr);
  gemv_dev_multi(d.down, bb.pe, static_cast<std::int64_t>(ntok), bb.out);
  ++dense_batch_layers_;
}

// M9-1（T-48）：批处理 GDN mixer（30 层）。token 无关投影用 gemv_dev_multi 跨 token 复用权重；
// conv1d+历史移位与 state 递推在 kernel 内按 token 升序顺序推进（语义同旧逐 token 调用）；
// 其余 l2norm/gate/expand/out_norm 按 (token, head) 并行批量执行，逐位一致。
void FastForward::gdn_batch_step() {
  GdnW& w = gdn_;
  const long long ntok = static_cast<long long>(ntok_);
  const std::uint32_t kd = g_.kd;
  const std::uint32_t vd = g_.vd;
  const std::uint32_t conv_ch = g_.conv_ch;
  const std::uint32_t K = g_.conv_k;
  const std::uint32_t v_heads = g_.gdn_v_heads;
  const std::uint32_t k_heads = g_.gdn_k_heads;
  const std::uint32_t hd_k = g_.gdn_hd_k;
  const std::uint32_t hd_v = g_.gdn_hd_v;
  const long long qkvz_rows = 2ll * kd + 2ll * vd;
  const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
  gemv_dev_multi(w.qkvz, pre_.mixed, ntok, pre_.qkvz);
  gemv_dev_multi(w.beta_alpha, pre_.mixed, ntok, pre_.ba);
  prefill::gdn_conv_silu_batch(pre_.qkvz, qkvz_rows, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch,
                               K, ntok, pre_.conv_out, conv_ch, nullptr);
  prefill::gdn_gate_batch(pre_.ba, w.a_log, w.dt_bias, v_heads, ntok, pre_.alpha, pre_.beta,
                          nullptr);
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));
  prefill::l2norm_scaled_batch(pre_.conv_out, conv_ch, 0, k_heads, hd_k, 1.0e-6f, qk_scale, ntok,
                               nullptr);
  prefill::l2norm_scaled_batch(pre_.conv_out, conv_ch, kd, k_heads, hd_k, 1.0e-6f, 1.0f, ntok,
                               nullptr);
  // M11-4：state 核直接按 group 折叠索引 conv_out 里的 q/k（hk=hv/group），去掉两次
  // expand_heads_batch 物化（~67MB qrep/krep 读写）。
  prefill::gdn_state_step_batch(pre_.conv_out, pre_.conv_out + kd, pre_.conv_out, 2ll * kd,
                                conv_ch, conv_ch, conv_ch, k_heads, pre_.alpha, pre_.beta,
                                sd_.ssm, v_heads, hd_v, hd_k, ntok, pre_.head_out, hv_stride,
                                nullptr);
  prefill::gdn_out_norm_batch(pre_.head_out, hv_stride, pre_.qkvz, 2ll * kd + vd, qkvz_rows,
                              w.ssm_norm, v_heads, hd_v, g_.eps, ntok, pre_.gated, vd, nullptr);
  gemv_dev_multi(w.ssm_out, pre_.gated, ntok, pre_.mixer_out);
}

// M9-1（T-48）：批处理 FullAttn mixer（10 层）。投影批量写入连续 token 行（K/V、indexer K
// 直接落 KV cache 的 pos_base_+t 槽位）；norm/RoPE/deinterleave 批处理；最后 attn_o 批量投影到
// mixer_out。
// M10-4（T-63）：attention 本体不再全部逐 token 调 kernels::gpu_full_attn。每层把连续稠密前缀
// token（无 QSA 稀疏 dmask：n_pos <= qsa_topk 或 QSA 未启用；且 n_pos=pos_base_+t+1 > 8 满足旧
// fast 条件、head_dim%4==0 且 q_buf/keys/values 16B 对齐）一次调用
// kernels::gpu_full_attn_batch_dense（q/gate/y 分别指向批缓冲 pre_.q_buf/pre_.gate_buf/pre_.y
// 的 step 行，stride=q_dim，keys/values 行距 kv_dim=n_kv_heads*hd，pos_base=pos_base_+batch_lo）；
// 其 y 与逐 token 调旧 gpu_full_attn(dm=nullptr) 逐位相同。开头 n_pos<=8 的通用回退 token 与尾部
// n_pos>qsa_topk 的 QSA 稀疏 dmask token 仍按原顺序逐 token 调未改动的
// kernels::gpu_full_attn（dmask 构造/pos_mask/n_pos/QSA 统计语义不变；旧 out scratch
// w.attn_out 仅在逐 token 路径使用）。
void FastForward::full_attn_batch_step() {
  FullW& w = full_;
  const long long ntok = static_cast<long long>(ntok_);
  const std::uint64_t kv_dim = g_.kv_dim;
  const std::uint32_t n_heads = g_.n_heads;
  const std::uint32_t n_kv_heads = g_.n_kv_heads;
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t q_dim = g_.q_dim;
  const std::uint32_t idx_heads = g_.idx_heads;
  const std::uint32_t idx_dim = g_.idx_dim;
  const long long q_dim_ll = q_dim;
  const long long idx_stride = static_cast<long long>(idx_heads) * idx_dim;
  const long long pos_base_ll = static_cast<long long>(pos_base_);

  gemv_dev_multi(w.attn_q, pre_.mixed, ntok, pre_.qgate);
  float* keys_base = sd_.keys + static_cast<std::size_t>(pos_base_) * kv_dim;
  float* values_base = sd_.values + static_cast<std::size_t>(pos_base_) * kv_dim;
  gemv_dev_multi(w.attn_k, pre_.mixed, ntok, keys_base);
  gemv_dev_multi(w.attn_v, pre_.mixed, ntok, values_base);
  if (g_.indexer) {
    gemv_dev_multi(w.idx_q, pre_.mixed, ntok, pre_.idx_q);
    gemv_dev_multi(w.idx_k, pre_.mixed, ntok,
                   sd_.indexer_keys + static_cast<std::size_t>(pos_base_) * idx_dim);
  }
  prefill::rmsnorm_batch(keys_base, static_cast<long long>(kv_dim), w.k_norm, n_kv_heads, hd,
                         g_.eps, ntok, keys_base, static_cast<long long>(kv_dim), nullptr);
  prefill::rope_batch(keys_base, static_cast<long long>(kv_dim), n_kv_heads, hd, g_.rotary_dim,
                      g_.rope_theta, pos_base_ll, ntok, nullptr);
  if (g_.indexer) {
    float* ik_base = sd_.indexer_keys + static_cast<std::size_t>(pos_base_) * idx_dim;
    prefill::rmsnorm_batch(pre_.idx_q, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps, ntok,
                           pre_.idx_q, idx_stride, nullptr);
    prefill::rope_batch(pre_.idx_q, idx_stride, idx_heads, idx_dim, idx_dim, g_.rope_theta,
                        pos_base_ll, ntok, nullptr);
    prefill::rmsnorm_batch(ik_base, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, ntok, ik_base,
                           idx_dim, nullptr);
    prefill::rope_batch(ik_base, idx_dim, 1, idx_dim, idx_dim, g_.rope_theta, pos_base_ll, ntok,
                        nullptr);
  }
  prefill::deinterleave_qgate_batch(pre_.qgate, 2ll * q_dim_ll, pre_.q_buf, pre_.gate_buf,
                                    q_dim_ll, n_heads, hd, ntok, nullptr);
  prefill::rmsnorm_batch(pre_.q_buf, q_dim_ll, w.q_norm, n_heads, hd, g_.eps, ntok, pre_.q_buf,
                         q_dim_ll, nullptr);
  prefill::rope_batch(pre_.q_buf, q_dim_ll, n_heads, hd, g_.rotary_dim, g_.rope_theta,
                      pos_base_ll, ntok, nullptr);

  // M10-4（T-63）：批量 attention 的三段连续区间（n_pos=pos_base_+t+1 随 t 单调增）：
  //   [0, gen_end)             n_pos<=8：旧通用回退路径逐 token；
  //   [batch_lo, batch_hi)     n_pos>8 稠密快路径：一次 gpu_full_attn_batch_dense；
  //   [dense_end, ntok)        仅 QSA 启用时存在：n_pos>qsa_topk 稀疏 dmask 逐 token。
  // dense_end = ntok，或（QSA 启用时）满足 pos_base_+t+1 <= qsa_topk 的 token 数；几何不满足
  // 批量核 fast 条件时 batch_lo=batch_hi=gen_end，稠密段退回首调旧 gpu_full_attn（同旧行为）。
  const bool qsa_sparse_on = g_.indexer && g_.qsa_topk > 0;
  long long dense_end = ntok;
  if (qsa_sparse_on) {
    dense_end = std::min(ntok, std::max(0LL, static_cast<long long>(g_.qsa_topk) - pos_base_ll));
  }
  const long long gen_end = std::min(dense_end, std::max(0LL, 8LL - pos_base_ll));
  const bool attn_batch_geom =
      (hd % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(pre_.q_buf) & 15u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(sd_.keys) & 15u) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(sd_.values) & 15u) == 0);
  const long long batch_lo = gen_end;
  const long long batch_hi = attn_batch_geom ? dense_end : gen_end;
  if (batch_lo < batch_hi) {
    const long long btok = batch_hi - batch_lo;
    kernels::gpu_full_attn_batch_dense(
        pre_.q_buf + static_cast<std::size_t>(batch_lo) * q_dim_ll, q_dim_ll, sd_.keys,
        sd_.values, static_cast<long long>(kv_dim), static_cast<long long>(n_heads),
        static_cast<long long>(n_kv_heads), static_cast<long long>(hd),
        pre_.gate_buf + static_cast<std::size_t>(batch_lo) * q_dim_ll, q_dim_ll,
        pre_.y + static_cast<std::size_t>(batch_lo) * q_dim_ll, q_dim_ll, btok,
        static_cast<std::uint32_t>(pos_base_ll + batch_lo), nullptr);
  }

  for (long long t = 0; t < ntok; ++t) {
    if (t >= batch_lo && t < batch_hi) continue;  // 已由批量 attention 一次写 y 行
    const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
    const std::uint32_t n_pos = pos + 1;
    const unsigned char* dmask = nullptr;
    if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
      const std::uint32_t n_blocks = pos / compress + 1;
      if (n_blocks > w.qsa_nblocks_max) {
        throw Error(Error::Code::Internal, "gpu_model: qsa n_blocks overflow");
      }
      const float* idx_q_t = pre_.idx_q + static_cast<std::size_t>(t) * idx_stride;
      kernels::gpu_qsa_select_blocks(idx_q_t, sd_.indexer_keys, n_pos, pos, g_.idx_heads,
                                     g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores,
                                     w.qsa_picked, w.qsa_count, nullptr);
      // M11-1（T-2）：设备端展开 picked -> pos_mask（消除 picked/count D2H、stream 同步、host 循环
      // 与 pos_mask H2D）；与 select_blocks 同在默认 stream，顺序保证 picked 可见。
      kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask, nullptr);
      dmask = w.pos_mask;
    }
    const float* q_row = pre_.q_buf + static_cast<std::size_t>(t) * q_dim_ll;
    const float* gate_row = pre_.gate_buf + static_cast<std::size_t>(t) * q_dim_ll;
    float* y_row = pre_.y + static_cast<std::size_t>(t) * q_dim_ll;
    kernels::gpu_full_attn(q_row, sd_.keys, sd_.values, n_pos, n_heads, n_kv_heads, hd,
                           pre_.attn_out, gate_row, y_row, dmask, nullptr);
  }
  gemv_dev_multi(w.attn_o, pre_.y, ntok, pre_.mixer_out);
}

void FastForward::moe_batch_step(std::uint32_t l) {
  (void)l;
  MoeW& m = moe_;
  MoeBatchBufs& bb = batch_;
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::size_t ntok = ntok_;
  const std::size_t n_experts = md.n_experts;
  const std::size_t top_k = md.experts_per_token;
  ensure_batch_buffers();
  // router logits [ntok, n_experts]（F32 走 gemv_f32_multi；量化 router 走 quant_multi）。
  gemv_dev_multi(m.router, bb.xb, static_cast<std::int64_t>(ntok), bb.logits);
  // M8-1 route_multi 与 gpu_moe_route 相同：不修改未写槽位 → 调用前填 -1 哨兵。
  const std::size_t total_slots = ntok * top_k;
  ck(cudaMemsetAsync(bb.sel_e, 0xFF, total_slots * sizeof(std::int32_t), 0),
     "moe batch sel memset");
  kernels::gpu_moe_route_multi(
      bb.logits, static_cast<std::int64_t>(ntok), static_cast<std::int64_t>(md.n_experts),
      static_cast<std::int64_t>(top_k), md.score_function == "sigmoid",
      static_cast<std::int64_t>(md.n_group), static_cast<std::int64_t>(md.topk_group),
      md.renormalize, bb.sel_e, bb.sel_w, nullptr);
  // 每层唯一一次路由 D2H + stream sync（旧路径为每 (层, token) 一次）。
  ck(cudaMemcpyAsync(bb.h_sel_e.data(), bb.sel_e, total_slots * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost, 0),
     "moe batch expert D2H");
  ck(cudaMemcpyAsync(bb.h_sel_w.data(), bb.sel_w, total_slots * sizeof(float),
                     cudaMemcpyDeviceToHost, 0),
     "moe batch weight D2H");
  ck(cudaStreamSynchronize(0), "moe batch route sync");
  ++route_syncs_;

  // M8-5（T-44）：slot-major 行号 = slot*ntok + token（combine 与旧路径槽位 i 升序对齐）。
  if (total_slots > static_cast<std::size_t>(0x7fffffff)) {
    throw Error(Error::Code::Contract, "gpu_model: moe batch slots overflow");
  }
  bb.h_wslot.resize(total_slots);
  // host 按 expert 分组：counts/offsets[n_experts+1]、assign_tok/assign_row[total]。
  // 跳过 e<0 槽位；越界 expert 报 Contract（与旧 moe_step 同）。tokens 按 t 升序、槽位 i 升序。
  bb.counts.assign(n_experts, 0);
  bb.expert_order.clear();
  // M10-1（T-55）：expert_order = 非空专家按 token-major 槽位序（t 升序、i 升序）首次出现
  // 的顺序，与旧逐 token 路径的 expert_slice 调用顺序完全一致（逐位/缓存等价）。这使首次
  // 预填后的 expert cache 成员/LRU 顺序与旧路径一致，修复长上下文批处理预填后 decode 的
  // 缓存命中/驱逐差异；数值与集合不变。
  for (std::size_t idx = 0; idx < total_slots; ++idx) {
    const std::int32_t e = bb.h_sel_e[idx];
    if (e < 0) continue;
    if (static_cast<std::uint64_t>(e) >= md.n_experts) {
      throw Error(Error::Code::Contract, "gpu_model: moe batch route expert out of range",
                  std::to_string(e));
    }
    const std::size_t eu = static_cast<std::size_t>(e);
    if (bb.counts[eu] == 0) bb.expert_order.push_back(eu);
    bb.counts[eu] += 1;
  }
  bb.offsets.assign(n_experts + 1, 0);
  for (std::size_t e = 0; e < n_experts; ++e) {
    bb.offsets[e + 1] = bb.offsets[e] + bb.counts[e];
  }
  const std::size_t total = bb.offsets[n_experts];
  bb.h_assign_t.resize(total);
  bb.h_assign_row.resize(total);
  {
    // 路由在 token 内不重复选同一 expert（top-k 取自不同 expert 排序）→ 同一 expert 段内
    // token 互不相同 → gather 的 token idx 唯一性成立；行号 (slot,token) 天然唯一。
    std::vector<std::uint32_t> cursor(bb.offsets.begin(), bb.offsets.end() - 1);
    for (std::size_t t = 0; t < ntok; ++t) {
      for (std::size_t i = 0; i < top_k; ++i) {
        const std::size_t idx = t * top_k + i;
        const std::int32_t e = bb.h_sel_e[idx];
        bb.h_wslot[i * ntok + t] = (e >= 0) ? bb.h_sel_w[idx] : 0.0f;
        if (e < 0) continue;
        const std::size_t pos = cursor[static_cast<std::size_t>(e)]++;
        bb.h_assign_t[pos] = static_cast<std::int32_t>(t);
        bb.h_assign_row[pos] = static_cast<std::int32_t>(i * ntok + t);
      }
    }
  }
  if (total > 0) {
    h2d(bb.assign_t, bb.h_assign_t.data(), total * sizeof(std::int32_t), "moe batch assign_tok");
    h2d(bb.assign_row, bb.h_assign_row.data(), total * sizeof(std::int32_t),
        "moe batch assign_row");
  }
  h2d(bb.wslot, bb.h_wslot.data(), top_k * ntok * sizeof(float), "moe batch wslot");
  ck(cudaMemsetAsync(bb.yslot, 0, top_k * ntok * hidden * sizeof(float), 0),
     "moe batch yslot zero");
  ck(cudaMemsetAsync(bb.out, 0, ntok * hidden * sizeof(float), 0), "moe batch out zero");

  // M10-1（T-55）+ M11-4：专家流水线。主机按处理顺序解析 cache 目标与异步上传（深度预取 D=7），
  // GPU 在 copy event 之后计算当前专家；共享专家在首批 DMA 入队后立即在主 stream 计算（结果写
  // bb.sye，combine 后再加到 out，加法顺序与原路径逐位一致），隐藏首批冷启动 DMA。
  // bypass_cache（大批量预填）时按 counts 重/轻交错处理顺序以平滑 DMA/计算重叠；slot-major
  // Yslot 保证 combine 仍按槽位 i 升序，数值逐位不变（bypass 不读写 expert cache，无副作用差）。
  // 非 bypass（小 batch）保持 token-major 首次出现顺序（缓存 LRU 副作用与旧路径一致）。
  const std::size_t n_active = bb.expert_order.size();
  const bool bypass_cache = ntok >= kMoeBatchCacheBypassMinTokens;
  bb.proc_order.clear();
  if (bypass_cache && n_active > 1) {
    std::vector<std::size_t> sorted(bb.expert_order.begin(), bb.expert_order.end());
    std::stable_sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
      return bb.counts[a] > bb.counts[b];
    });
    bb.proc_order.resize(n_active);
    std::size_t front = 0, back = n_active - 1;
    for (std::size_t i = 0; i < n_active; ++i) {
      if ((i & 1u) == 0) {
        bb.proc_order[i] = sorted[front++];
      } else {
        bb.proc_order[i] = sorted[back--];
      }
    }
  } else {
    bb.proc_order = bb.expert_order;
  }
  const std::vector<std::size_t>& order = bb.proc_order;
  struct ExpertPtrs {
    const void* g;
    const void* u;
    const void* d;
  };
  // 深度预取 D=7（24 个 pinned 槽位 = 8 个专家 ×3 切片；当前专家 + 7 个在途/待算）。
  constexpr std::size_t kPrefetchDepth = 7;
  ExpertPtrs pending[MoeExpertUploader::kDoneRing];
  bool pending_has_ev[MoeExpertUploader::kDoneRing] = {};
  auto resolve_expert = [&](std::size_t k) {
    const std::size_t e = order[k];
    const std::uint64_t ue = static_cast<std::uint64_t>(e);
    bool ug = false, uu = false, ud = false;
    ExpertPtrs p{nullptr, nullptr, nullptr};
    p.g = expert_slice_async(m.gate_exps, ue, m.cache_gate, "exp_gate", &ug, bypass_cache);
    p.u = expert_slice_async(m.up_exps, ue, m.cache_up, "exp_up", &uu, bypass_cache);
    p.d = expert_slice_async(m.down_exps, ue, m.cache_down, "exp_down", &ud, bypass_cache);
    const bool has_ev = (ug || uu || ud);
    const std::size_t ev_slot = k % MoeExpertUploader::kDoneRing;
    pending[ev_slot] = p;
    pending_has_ev[ev_slot] = has_ev;
    if (has_ev) uploader_.record_done(ev_slot);
  };
  const std::size_t pre = std::min<std::size_t>(kPrefetchDepth, n_active);
  const auto launch_shared = [&]() {
    if (!m.has_shared) return;
    gemv_dev_multi(m.shared_router, bb.xb, static_cast<std::int64_t>(ntok), bb.sscore);
    kernels::gpu_sigmoid(bb.sscore, bb.sgate, static_cast<std::int64_t>(ntok), nullptr);
    gemv_dev_multi(m.s_gate, bb.xb, static_cast<std::int64_t>(ntok), bb.ge);
    gemv_dev_multi(m.s_up, bb.xb, static_cast<std::int64_t>(ntok), bb.ue);
    glue::silu_mul(bb.ge, bb.ue, bb.pe, static_cast<std::int64_t>(ntok * m.sw), nullptr);
    gemv_dev_multi(m.s_down, bb.pe, static_cast<std::int64_t>(ntok), bb.sye);
  };
  if (n_active > 0) {
    resolve_expert(0);
    if (m.has_shared) launch_shared();
    for (std::size_t k = 1; k < pre; ++k) resolve_expert(k);
  } else if (m.has_shared) {
    launch_shared();
  }
  for (std::size_t k = 0; k < n_active; ++k) {
    const std::size_t slot = k % MoeExpertUploader::kDoneRing;
    if (pending_has_ev[slot]) uploader_.wait_on_main(slot);
    const ExpertPtrs cur = pending[slot];
    const std::size_t e = order[k];
    const std::size_t cnt = bb.counts[e];
    const std::size_t off = bb.offsets[e];
    prefill::gather_rows_f32_unchecked(bb.xb, static_cast<long long>(ntok),
                                       static_cast<long long>(hidden), bb.assign_t + off,
                                       static_cast<long long>(cnt), bb.xg, nullptr);
    slice_gemv_multi(m.gate_exps, cur.g, bb.xg, cnt, bb.ge);
    slice_gemv_multi(m.up_exps, cur.u, bb.xg, cnt, bb.ue);
    glue::silu_mul(bb.ge, bb.ue, bb.pe, static_cast<std::int64_t>(cnt * m.exp_w), nullptr);
    slice_gemv_multi(m.down_exps, cur.d, bb.pe, cnt, bb.ye);
    // M8-5：专家输出暂存到 slot-major Yslot[slot*ntok + token]；combine 按 slot 顺序再做。
    glue::scatter_store_rows(bb.ye, bb.yslot, bb.assign_row + off,
                             static_cast<std::int64_t>(cnt),
                             static_cast<std::int64_t>(hidden), nullptr);
    if (k + pre < n_active) resolve_expert(k + pre);
  }
  const std::size_t nonempty = n_active;
  // M8-5（T-44）slot 顺序累积：与旧 moe_step 的 `for i: out += w_i * y_e` 同顺序
  // （i = 0..top_k-1）且同一 FFMA 口径（glue::add_scaled_rows_dev = fmaf(s, x, y)，对齐
  // add_scaled_dev_kernel 在 -fmad=true 下的 FFMA）→ 逐位一致；无效槽位 w=0 且 Yslot 行清零
  // （memset），out + 0*x 不改变 out。
  for (std::size_t i = 0; i < top_k; ++i) {
    glue::add_scaled_rows_dev(bb.out, bb.yslot + i * ntok * hidden, bb.wslot + i * ntok,
                              static_cast<std::int64_t>(ntok),
                              static_cast<std::int64_t>(hidden), nullptr);
  }
  if (m.has_shared) {
    // 与旧 moe_step 的 glue::add_scaled_dev(out, m.sh, m.sgate) 同 FFMA 口径（逐位对齐）；
    // 值已在 launch_shared() 中提前算出，这里只按原顺序（routed combine 之后）加到 out。
    glue::add_scaled_rows_dev(bb.out, bb.sye, bb.sgate, static_cast<std::int64_t>(ntok),
                              static_cast<std::int64_t>(hidden), nullptr);
  }
  if (std::getenv("PT10_MOE_BATCH_DEBUG") && ntok == 3) {
    ck(cudaStreamSynchronize(0), "dbg");
    std::vector<std::int32_t> se(total_slots);
    std::vector<float> sw(total_slots), oh(ntok * hidden), xh(ntok * hidden);
    ck(cudaMemcpy(se.data(), bb.sel_e, total_slots * 4, cudaMemcpyDeviceToHost), "dbg");
    ck(cudaMemcpy(sw.data(), bb.sel_w, total_slots * 4, cudaMemcpyDeviceToHost), "dbg");
    ck(cudaMemcpy(oh.data(), bb.out, oh.size() * 4, cudaMemcpyDeviceToHost), "dbg");
    ck(cudaMemcpy(xh.data(), bb.xb, xh.size() * 4, cudaMemcpyDeviceToHost), "dbg");
    std::fprintf(stderr, "[dbg-batch] l=%u ntok=%zu total=%zu counts:", cur_layer_, ntok, total);
    for (std::uint32_t c : bb.counts) std::fprintf(stderr, " %u", c);
    std::fprintf(stderr, "\n");
    for (std::size_t t = 0; t < total_slots; ++t) {
      std::fprintf(stderr, "  slot t=%zu i=%zu e=%d w=%.6f\n", t / top_k, t % top_k, se[t], sw[t]);
    }
    for (std::size_t t = 0; t < ntok; ++t) {
      std::fprintf(stderr, "  t=%zu xb[0..2]=%.6f %.6f %.6f out[0..2]=%.6f %.6f %.6f\n", t,
                   xh[t * hidden], xh[t * hidden + 1], xh[t * hidden + 2], oh[t * hidden],
                   oh[t * hidden + 1], oh[t * hidden + 2]);
    }
  }
  ++moe_batch_layers_;
  moe_batch_tokens_ += ntok;
  moe_batch_experts_ += nonempty;
}

// M7-2（T-29）：routed expert 切片跨调用 VRAM 缓存。
//   * cache 仍是「层内」去重表（MoeW::cache_*，每层重建）：同一层同一专家多 token 复用时只查
//     一次全局 expert 缓存；全局缓存跨调用保留，命中直接返回 device 指针（免 H2D）。
//   * 首次调用不增额外 H2D：miss 时上传进 cache slab（而非 lpool_），仅预算不足/禁用才回退
//     lpool_ 上传（与改动前逐字节同语义，记账计入 expert_fallbacks/expert_fallback_bytes）。
//   * 在用保护：hit/insert 都会 pin（FastForward 析构统一 unpin）且 last_epoch==当次 epoch，
//     本调用内不会被驱逐/设备切换释放；跨调用条目才可被 LRU 驱逐。
template <bool kAsync>
const void* FastForward::expert_slice_impl(
    const RawExps& r, std::uint64_t e,
    std::unordered_map<std::uint64_t, const void*>& cache, const char* what,
    bool* did_upload, bool bypass_cache, bool direct_upload) {
  if (did_upload != nullptr) *did_upload = false;
  auto it = cache.find(e);
  if (it != cache.end()) return it->second;
  const std::size_t bytes = r.expert_bytes();
  const std::uint8_t* host_src = r.data + e * bytes;
  void* d = nullptr;
  bool need_upload = true;
  WeightCache& ec = expert_cache();
  if (bypass_cache) {
    // M11-5：bypass 只读热池命中。仍不做插入/驱逐/LRU touch（不改变缓存成员与顺序），
    // 但先按 key（含内容摘要）只读查 expert_cache：命中直接返回已有设备指针（pin 保护本次
    // 调用；预算=0/设备切换/未命中不视为命中），免于重复 H2D；未命中保持 lpool_ 上传
    // （统计与预算=0/回退口径一致：misses/fallbacks/fallback_bytes 自洽）。
    bool ro_hit = false;
    const int ro_dev = call_dev_;
    const std::size_t ro_budget = expert_budget_;
    {
      std::lock_guard<std::recursive_mutex> lk(ec.mu);
      // 冷池/设备不一致快路径：无条目可比对时跳过 digest/key 构造（与旧 bypass 开销一致）。
      if (ro_dev >= 0 && ro_budget != 0 && ec.device == ro_dev && ec.entry_count > 0) {
        const std::uint64_t ro_digest = host_weight_digest(host_src, bytes);
        const std::string ro_key =
            make_expert_key(ro_dev, table_, cur_layer_, e, what, r, ro_digest);
        auto kit = ec.by_key.find(ro_key);
        if (kit != ec.by_key.end()) {
          WeightCacheEntry* ent = kit->second;
          if (!ent->orphaned) {
            // pin 防止本次调用期间被其他调用驱逐/设备切换释放；不改 last_touch/LRU。
            if (ent->pins == 0 && ec.unpinned > 0) ec.unpinned -= 1;
            ent->pins += 1;
            pinned_expert_entries_.push_back(ent);
            ec.hits += 1;
            ec.bytes_saved += ent->source_bytes;
            ++expert_hits_;
            expert_saved_bytes_ += ent->source_bytes;
            d = const_cast<void*>(ent->w.raw);
            ro_hit = true;
          }
        }
      }
      if (!ro_hit) {
        // 未命中：不碰已有缓存条目/slab/LRU/evictions；目标入本次调用 lpool_。
        ec.misses += 1;
        ec.fallbacks += 1;
        ec.fallback_bytes += bytes;
      }
    }
    if (ro_hit) {
      cache.emplace(e, d);
      ++expert_slices_;
      return d;
    }
    ++expert_misses_;
    ++expert_fallbacks_;
    expert_fallback_bytes_ += bytes;
    d = lpool_.alloc(bytes, what);
    if constexpr (kAsync) {
      if (direct_upload) {
        uploader_.enqueue_direct(d, host_src, bytes, what);
      } else {
        uploader_.enqueue(d, host_src, bytes, what);
      }
      bytes_uploaded_ += bytes;
    } else {
      h2d(d, host_src, bytes, what);
    }
    if (did_upload != nullptr) *did_upload = true;
    cache.emplace(e, d);
    ++expert_slices_;
    return d;
  }
  const int dev = call_dev_;
  const std::size_t budget = expert_budget_;
  {
    std::lock_guard<std::recursive_mutex> lk(ec.mu);
    if (dev < 0 || budget == 0) {
      // 禁用（预算 0）或无可用设备：每次回退到 lpool_ 上传（同 M6-3 权重缓存的禁用口径）。
      ec.misses += 1;
      ec.fallbacks += 1;
      ec.fallback_bytes += bytes;
      ++expert_misses_;
      ++expert_fallbacks_;
      expert_fallback_bytes_ += bytes;
    } else {
      weight_cache_sync_device_locked(ec, dev);
      const std::uint64_t digest = host_weight_digest(host_src, bytes);
      const std::string key = make_expert_key(dev, table_, cur_layer_, e, what, r, digest);
      WeightCacheEntry* hit = nullptr;
      if (weight_cache_lookup_locked(ec, key, epoch_, false, &hit)) {
        pinned_expert_entries_.push_back(hit);
        ++expert_hits_;
        expert_saved_bytes_ += hit->source_bytes;
        d = const_cast<void*>(hit->w.raw);
        need_upload = false;
      } else {
        WeightSlab* slab = nullptr;
        std::size_t off = 0;
        void* dst = nullptr;
        bool device_oom = false;
        if (weight_cache_alloc_locked(ec, bytes, epoch_, budget, dev, &slab, &off, &dst,
                                      &device_oom)) {
          try {
            if constexpr (kAsync) {
              if (direct_upload) {
                uploader_.enqueue_direct(dst, host_src, bytes, what);
              } else {
                uploader_.enqueue(dst, host_src, bytes, what);
              }
              bytes_uploaded_ += bytes;
            } else {
              h2d(dst, host_src, bytes, what);
            }
          } catch (...) {
            weight_cache_slot_rollback_locked(ec, slab, off, current_cuda_device());
            throw;
          }
          if (did_upload != nullptr) *did_upload = true;
          DevWeight w;
          w.raw = dst;
          w.dtype = r.dtype;
          w.rows = r.rows_per_expert;
          w.cols = r.cols;
          WeightCacheEntry* ent = weight_cache_insert_locked(ec, key, w, bytes, bytes, false,
                                                              epoch_, slab, off);
          pinned_expert_entries_.push_back(ent);
          ++expert_misses_;
          d = dst;
          need_upload = false;
        } else {
          // 预算不足/无可驱逐条目/设备 OOM：回退到当次调用 lpool_ 上传（语义不变）。
          // M11-5：预算超出物理显存导致 cudaMalloc 失败时只告警一次（回退保持正确性）。
          if (device_oom) {
            static std::once_flag oom_warn_once;
            std::call_once(oom_warn_once, [budget]() {
              std::fprintf(stderr,
                           "[gpu-expert-cache] WARN: PT10_GPU_EXPERT_CACHE_MB budget=%.1f MB "
                           "exceeds free device memory (cudaMalloc failed); falling back to "
                           "per-call upload\n",
                           static_cast<double>(budget) / 1048576.0);
              std::fflush(stderr);
            });
          }
          ec.misses += 1;
          ec.fallbacks += 1;
          ec.fallback_bytes += bytes;
          ++expert_misses_;
          ++expert_fallbacks_;
          expert_fallback_bytes_ += bytes;
        }
      }
    }
  }
  if (need_upload) {
    d = lpool_.alloc(bytes, what);
    if constexpr (kAsync) {
      if (direct_upload) {
        uploader_.enqueue_direct(d, host_src, bytes, what);
      } else {
        uploader_.enqueue(d, host_src, bytes, what);
      }
      bytes_uploaded_ += bytes;
    } else {
      h2d(d, host_src, bytes, what);
    }
    if (did_upload != nullptr) *did_upload = true;
  }
  cache.emplace(e, d);
  ++expert_slices_;
  return d;
}

const void* FastForward::expert_slice(const RawExps& r, std::uint64_t e,
                                      std::unordered_map<std::uint64_t, const void*>& cache,
                                      const char* what) {
  return expert_slice_impl<false>(r, e, cache, what, nullptr, false);
}

const void* FastForward::expert_slice_async(const RawExps& r, std::uint64_t e,
                                            std::unordered_map<std::uint64_t, const void*>& cache,
                                            const char* what, bool* did_upload,
                                            bool bypass_cache, bool direct_upload) {
  return expert_slice_impl<true>(r, e, cache, what, did_upload, bypass_cache, direct_upload);
}

// ---- embedding：默认只上传 token 行（行缓存跨调用命中）；PT10_GPU_CACHE_EMBD=1 时整表缓存 ----

void FastForward::init_embedding_fullcache(const std::string& name, std::uint64_t hidden,
                                           float* row_f32) {
  DevWeight w = cached_weight(name, g_.vocab, hidden, "token_embd", false, false, ppool_);
  const std::size_t rb =
      w.raw != nullptr ? row_bytes_or_throw(w.dtype, hidden, "token_embd", name) : 0;
  for (std::size_t t = 0; t < tokens_.size(); ++t) {
    const int token = tokens_[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g_.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model: token id out of vocab");
    }
    if (w.f32 != nullptr) {
      const float* row = w.f32 + static_cast<std::size_t>(token) * hidden;
      glue::broadcast_row(row, stacks_[t], g_.hc_streams, hidden, nullptr);
    } else {
      const void* row = static_cast<const unsigned char*>(w.raw) +
                        static_cast<std::size_t>(token) * rb;
      kernels::dequant_row(row, w.dtype, static_cast<std::int64_t>(hidden), row_f32, nullptr);
      glue::broadcast_row(row_f32, stacks_[t], g_.hc_streams, hidden, nullptr);
    }
  }
}

void FastForward::init_embedding() {
  const std::uint32_t hidden = g_.hidden;
  const std::string name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    throw Error(Error::Code::Contract, "gpu_model: missing weight", "token_embd");
  }
  if (h.cols != hidden) {
    throw Error(Error::Code::Contract, "gpu_model: token_embd cols mismatch", name);
  }
  if (h.rows != g_.vocab) {
    throw Error(Error::Code::Contract, "gpu_model: token_embd rows != vocab", name);
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, hidden, "token_embd", name);
  if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) {
    throw Error(Error::Code::Contract, "gpu_model: token_embd byte geometry", name);
  }
  if (!(h.dtype == DType::F32 || h.dtype == DType::F16 || h.dtype == DType::BF16 ||
        is_quant_gemv_dtype(h.dtype))) {
    throw Error(Error::Code::Unsupported, "gpu_model: token_embd dtype", to_string(h.dtype));
  }
  float* row_f32 = palloc(hidden, "emb_row_f32");
  embd_full_cache_ = false;
  if (const char* e = std::getenv("PT10_GPU_CACHE_EMBD")) {
    if (*e != '\0' && std::strcmp(e, "0") != 0) embd_full_cache_ = true;
  }
  if (embd_full_cache_) {
    init_embedding_fullcache(name, hidden, row_f32);
    return;
  }

  void* row_raw = ppool_.alloc(rb, "emb_row_raw");
  const bool direct_f32 = (h.dtype == DType::F32);
  const int dev = current_cuda_device();
  EmbdRowCache& rc = embd_row_cache();
  rc.sync_device(dev);
  const std::uint64_t digest = host_weight_digest(h.data, h.n_bytes);
  rc.set_identity(make_weight_key(dev, table_, name, h, "emb_row", digest));
  for (std::size_t t = 0; t < tokens_.size(); ++t) {
    const int token = tokens_[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g_.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model: token id out of vocab");
    }
    const void* src_row =
        static_cast<const std::uint8_t*>(h.data) + static_cast<std::size_t>(token) * rb;
    const void* row_src = nullptr;
    const void* cached = dev >= 0 ? rc.find(static_cast<std::uint64_t>(token)) : nullptr;
    if (cached != nullptr) {
      row_src = cached;
      ++rc.hits;
      rc.bytes_saved += rb;
      ++embd_row_hits_;
      embd_row_saved_bytes_ += rb;
    } else {
      void* slot = dev >= 0 ? rc.alloc_slot(rb) : nullptr;
      if (slot != nullptr) {
        h2d(slot, src_row, rb, "emb row H2D");
        rc.rows.emplace(static_cast<std::uint64_t>(token), slot);
        ++rc.misses;
        row_src = slot;
      } else {
        h2d(row_raw, src_row, rb, "emb row H2D");
        row_src = row_raw;
      }
    }
    if (direct_f32) {
      glue::broadcast_row(static_cast<const float*>(row_src), stacks_[t], g_.hc_streams, hidden,
                          nullptr);
    } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
      if (h.dtype == DType::BF16) {
        glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(row_src), row_f32, hidden,
                               nullptr);
      } else {
        glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_src), row_f32, hidden,
                              nullptr);
      }
      glue::broadcast_row(row_f32, stacks_[t], g_.hc_streams, hidden, nullptr);
    } else {
      kernels::dequant_row(row_src, h.dtype, static_cast<std::int64_t>(hidden), row_f32, nullptr);
      glue::broadcast_row(row_f32, stacks_[t], g_.hc_streams, hidden, nullptr);
    }
  }
}

// ---- 层内权重 ----

void FastForward::load_mixer(std::uint32_t l, bool full, const std::string& prefix) {
  const std::uint32_t hidden = g_.hidden;
  if (full) {
    FullW& w = full_;
    w = FullW{};
    const std::uint64_t q_dim = g_.q_dim;
    const std::uint64_t kv_dim = g_.kv_dim;
    w.attn_q = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnQ), 2 * q_dim,
                           hidden, lpool_, "attn_q.weight");
    w.attn_k = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnK), kv_dim, hidden,
                           lpool_, "attn_k.weight");
    w.attn_v = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnV), kv_dim, hidden,
                           lpool_, "attn_v.weight");
    w.attn_o = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnO), hidden, q_dim,
                           lpool_, "attn_output.weight");
    w.q_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::AttnQNorm), g_.head_dim,
                            lpool_, "attn_q_norm.weight", true);
    w.k_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::AttnKNorm), g_.head_dim,
                            lpool_, "attn_k_norm.weight", true);
    if (g_.indexer) {
      const std::uint64_t idx_dim = g_.idx_dim;
      const std::string idx_qn = adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexNorm);
      w.idx_q = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexQ),
                            static_cast<std::uint64_t>(g_.idx_heads) * idx_dim, hidden, lpool_,
                            "indexer.q_proj.weight");
      w.idx_k = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::QsaIndexK), idx_dim,
                            hidden, lpool_, "indexer.k_proj.weight");
      w.idx_q_norm = load_f32_vec(idx_qn, idx_dim, lpool_, "indexer.q_norm.weight", true);
      w.idx_k_norm =
          load_f32_vec(indexer_k_norm_name(idx_qn), idx_dim, lpool_, "indexer.k_norm.weight", true);
    }
    w.qgate = lalloc(2 * q_dim, "full_qgate");
    w.q_buf = lalloc(q_dim, "full_q_buf");
    w.gate_buf = lalloc(q_dim, "full_gate_buf");
    w.attn_out = lalloc(q_dim, "full_attn_out");
    w.y = lalloc(q_dim, "full_y");
    if (g_.indexer) {
      w.idx_q_buf = lalloc(static_cast<std::size_t>(g_.idx_heads) * g_.idx_dim, "full_idx_q");
      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
      w.qsa_nblocks_max = (max_pos_ - 1) / compress + 1;
      w.qsa_scores = lalloc(w.qsa_nblocks_max, "full_qsa_scores");
      w.qsa_picked =
          static_cast<int*>(lpool_.alloc(w.qsa_nblocks_max * sizeof(int), "full_qsa_picked"));
      w.qsa_count = static_cast<std::int64_t*>(lpool_.alloc(sizeof(std::int64_t), "full_qsa_count"));
      w.pos_mask =
          static_cast<unsigned char*>(lpool_.alloc(max_pos_, "full_pos_mask"));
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
    w.qkvz = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::GdnQkv), 2 * kd + 2 * vd,
                         hidden, lpool_, "attn_qkv_gate.weight");
    w.beta_alpha = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::GdnDown),
                               2ull * v_heads, hidden, lpool_, "ssm_beta_alpha.weight");
    w.ssm_out = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hidden, vd,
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
    w.qkvz_out = lalloc(2 * kd + 2 * vd, "gdn_qkvz_out");
    w.ba = lalloc(2ull * v_heads, "gdn_ba");
    w.alpha = lalloc(v_heads, "gdn_alpha");
    w.beta = lalloc(v_heads, "gdn_beta");
    w.conv_out = lalloc(conv_ch, "gdn_conv_out");
    w.head_out = lalloc(static_cast<std::size_t>(v_heads) * hd_v, "gdn_head_out");
    w.gated = lalloc(vd, "gdn_gated");
  }
}

void FastForward::load_moe(std::uint32_t l) {
  MoeW& m = moe_;
  m = MoeW{};
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint64_t n_experts = md.n_experts;
  const std::uint32_t top_k = md.experts_per_token;
  const std::string router_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeGate);
  m.router = load_weight(router_name, n_experts, hidden, lpool_, "ffn_gate_inp.weight");
  if (md.shared_experts > 0) {
    m.has_shared = true;
    m.shared_router =
        load_weight(shared_router_gate_name(router_name), 1, hidden, lpool_,
                    "ffn_gate_inp_shexp.weight");
    m.sw = md.intermediate;
    m.s_gate = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedGate), m.sw,
                           hidden, lpool_, "ffn_gate_shexp.weight");
    m.s_up = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedUp), m.sw, hidden,
                         lpool_, "ffn_up_shexp.weight");
    m.s_down = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::MoeSharedDown), hidden,
                           m.sw, lpool_, "ffn_down_shexp.weight");
  }
  m.exp_w = md.intermediate;
  const std::string gate_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpGateUp);
  m.gate_exps = make_exps(gate_name, n_experts, m.exp_w, hidden, "ffn_gate_exps.weight");
  m.up_exps =
      make_exps(moe_up_exps_name(gate_name), n_experts, m.exp_w, hidden, "ffn_up_exps.weight");
  m.down_exps = make_exps(adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpDown), n_experts,
                          hidden, m.exp_w, "ffn_down_exps.weight");
  m.logits = lalloc(n_experts, "moe_logits");
  m.g = lalloc(m.exp_w, "moe_g");
  m.u = lalloc(m.exp_w, "moe_u");
  m.prod = lalloc(m.exp_w, "moe_prod");
  m.y_e = lalloc(hidden, "moe_y_e");
  if (m.has_shared) {
    m.sh = lalloc(hidden, "moe_sh");
    m.sg = lalloc(m.sw, "moe_sg");
    m.su = lalloc(m.sw, "moe_su");
    m.sp = lalloc(m.sw, "moe_sp");
    m.sscore = lalloc(1, "moe_sscore");
    m.sgate = lalloc(1, "moe_sgate");
  }
  m.d_expert =
      static_cast<std::int32_t*>(lpool_.alloc(top_k * sizeof(std::int32_t), "moe_d_expert"));
  m.d_weight = lalloc(top_k, "moe_d_weight");
  m.h_expert.assign(top_k, -1);
  m.h_weight.assign(top_k, 0.0f);
  ck(cudaMemsetAsync(m.d_expert, 0xFF, top_k * sizeof(std::int32_t), 0), "moe memset expert");
}

// ---- 层状态（GDN conv/ssm；FullAttn KV/indexer KV）M4-2：跨调用设备状态缓存 ----

bool FastForward::state_cache_validate(std::uint32_t pos_base) {
  return state_cache_validate_state(state_cache(), st_, pos_base);
}

void FastForward::state_cache_prepare(std::uint32_t max_pos, int dev) {
  StateCache& sc = state_cache();
  state_cache_sync_device(sc, dev);
  call_state_.assign(g_.n_layers, StateLayerDev{});
  use_state_cache_ = false;
  state_cache_hit_ = false;
  state_cache_used_ = false;
  {
    const char* sr = std::getenv("PT10_GPU_STATE_RESIDENT");
    state_cache_resident_ = (sr != nullptr && sr[0] != '\0' && std::strcmp(sr, "0") != 0);
  }

  const std::uint32_t conv_n = static_cast<std::uint32_t>(
      static_cast<std::size_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) * g_.conv_ch);
  const std::uint32_t ssm_n = static_cast<std::uint32_t>(
      static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k);
  const std::uint32_t kv_dim = g_.kv_dim;
  const std::uint32_t idx_dim = g_.idx_dim;
  auto bytes_at = [&](std::uint32_t cap) -> std::size_t {
    std::size_t b = 0;
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) {
        b += static_cast<std::size_t>(cap) * kv_dim * 2 * sizeof(float);
        if (g_.indexer) b += static_cast<std::size_t>(cap) * idx_dim * sizeof(float);
      } else {
        b += (static_cast<std::size_t>(conv_n) + ssm_n) * sizeof(float);
      }
    }
    return b;
  };
  if (dev < 0 || bytes_at(max_pos) > kStateCacheBudgetBytes) {
    sc.valid = false;  // 当次调用临时缓冲（仍做增量写回）；旧设备状态作废
    // M11-1：退出 any resident 归属，避免后续调用误用陈旧 host GDN/阴影（无 full 层场景尤其）。
    sc.resident_owned = false;
    sc.resident_owner = nullptr;
    sc.resident_host_pos = 0;
    return;
  }
  use_state_cache_ = true;
  state_cache_used_ = true;

  const std::uint64_t gh = state_geom_hash(g_);
  bool geom_match = sc.n_layers == g_.n_layers && sc.geom_hash == gh && sc.kv_dim == kv_dim &&
                    sc.idx_dim == idx_dim && sc.conv_n == conv_n && sc.ssm_n == ssm_n &&
                    sc.indexer == g_.indexer && sc.layers.size() == g_.n_layers &&
                    sc.layer_full.size() == g_.n_layers &&
                    sc.sh_conv.size() == g_.n_layers && sc.sh_ssm.size() == g_.n_layers &&
                    sc.sh_keys.size() == g_.n_layers && sc.sh_values.size() == g_.n_layers &&
                    sc.sh_idx.size() == g_.n_layers;
  if (geom_match) {
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (sc.layer_full[l] != g_.layer_full[l]) geom_match = false;
    }
  }
  if (!geom_match) {
    state_cache_free_buffers(sc, dev);
    sc.device = dev;
    sc.n_layers = g_.n_layers;
    sc.geom_hash = gh;
    sc.kv_dim = kv_dim;
    sc.idx_dim = idx_dim;
    sc.conv_n = conv_n;
    sc.ssm_n = ssm_n;
    sc.indexer = g_.indexer;
    sc.layer_full = g_.layer_full;
    sc.layers.assign(g_.n_layers, StateLayerDev{});
    sc.sh_conv.assign(g_.n_layers, {});
    sc.sh_ssm.assign(g_.n_layers, {});
    sc.sh_keys.assign(g_.n_layers, {});
    sc.sh_values.assign(g_.n_layers, {});
    sc.sh_idx.assign(g_.n_layers, {});
    sc.valid = false;
    sc.cached_position = 0;
    sc.cap_pos = 0;
    sc.device_bytes = 0;
  }

  // M11-1：resident 所有权处理（惰性物化回 host / 切回 sync / 换 state 对象 / position 跳变）。
  bool resident_fast_hit = false;
  if (sc.resident_owned) {
    const bool same_owner = (sc.resident_owner == &st_);
    const bool shape_ok = same_owner && state_cache_host_shape_ok(sc, st_, sc.resident_host_pos);
    if (state_cache_resident_ && same_owner && shape_ok && sc.valid &&
        sc.cached_position == pos_base_ && st_.position == pos_base_) {
      // resident 命中：设备状态权威；跳过 host memcmp 校验与 D2H/shadow 写回。
      resident_fast_hit = true;
    } else if (same_owner && shape_ok && sc.valid && st_.position == sc.cached_position &&
               state_cache_baseline_matches(sc, st_, sc.resident_host_pos)) {
      // 同一 st_ 切回 sync（或离开 resident）且 host 未被改写：从设备缓存惰性物化回 host。
      state_cache_materialize_host(sc, st_);
    } else if (!same_owner && sc.valid && sc.resident_owner != nullptr) {
      // 换了 GpuModelState 对象：先尝试把旧 owner 的设备状态物化回其 host（host 未被改写时），
      // 避免丢弃其已推进状态；否则保守丢弃设备缓存（不得让新对象复用旧设备状态）。
      GpuModelState* old = const_cast<GpuModelState*>(sc.resident_owner);
      if (old->position == sc.cached_position &&
          state_cache_baseline_matches(sc, *old, sc.resident_host_pos)) {
        state_cache_materialize_host(sc, *old);
      } else {
        sc.resident_owned = false;
        sc.resident_owner = nullptr;
        sc.valid = false;
      }
    } else {
      // host 被改写 / position 跳变 / cache 失效：不得误用陈旧设备状态。
      sc.resident_owned = false;
      sc.resident_owner = nullptr;
      sc.valid = false;
    }
  }

  bool hit = sc.valid && sc.cached_position == pos_base_ && st_.full.size() == g_.n_layers &&
             st_.gdn.size() == g_.n_layers;
  if (hit && !resident_fast_hit) hit = state_cache_validate(pos_base_);
  state_cache_hit_ = hit;
  if (hit) {
    ++sc.hits;
    std::size_t saved = 0;
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) {
        saved += static_cast<std::size_t>(pos_base_) * kv_dim * 2 * sizeof(float);
        if (g_.indexer) saved += static_cast<std::size_t>(pos_base_) * idx_dim * sizeof(float);
        saved += static_cast<std::size_t>(max_pos) * kv_dim * 2 * sizeof(float);
        if (g_.indexer) saved += static_cast<std::size_t>(max_pos) * idx_dim * sizeof(float);
      } else {
        saved += (static_cast<std::size_t>(conv_n) + ssm_n) * sizeof(float) * 2;
      }
    }
    state_cache_saved_bytes_ += saved;
  } else {
    ++sc.misses;
    sc.valid = false;
    sc.resident_owned = false;
    sc.resident_owner = nullptr;
  }
  if (hit) sc.cached_position = pos_base_;  // 保持既有位置（growth 复制旧区间用）

  // 容量（按需增长；命中时保留旧 KV 区间 D2D）
  if (max_pos > sc.cap_pos) {
    std::uint32_t new_cap = sc.cap_pos > 0 ? sc.cap_pos + sc.cap_pos / 2 + 16 : max_pos;
    if (new_cap < max_pos) new_cap = max_pos;
    if (bytes_at(new_cap) > kStateCacheBudgetBytes) new_cap = std::max(max_pos, sc.cap_pos);
    const std::uint32_t old_cap = sc.cap_pos;
    const bool preserve = hit && old_cap > 0 && sc.cached_position > 0;
    std::vector<float*> old_ptrs;
    if (preserve) old_ptrs.reserve(static_cast<std::size_t>(g_.n_layers) * 3);
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      StateLayerDev& sl = sc.layers[l];
      if (g_.layer_full[l]) {
        const std::size_t kv_bytes = static_cast<std::size_t>(new_cap) * kv_dim * sizeof(float);
        const std::size_t idx_bytes =
            g_.indexer ? static_cast<std::size_t>(new_cap) * idx_dim * sizeof(float) : 0;
        float* nk = nullptr;
        float* nv = nullptr;
        float* ni = nullptr;
        ck(cudaMalloc(reinterpret_cast<void**>(&nk), kv_bytes), "state cache keys");
        ck(cudaMalloc(reinterpret_cast<void**>(&nv), kv_bytes), "state cache values");
        if (g_.indexer) ck(cudaMalloc(reinterpret_cast<void**>(&ni), idx_bytes), "state cache indexer");
        if (preserve && sc.cached_position > 0) {
          const std::size_t old_kv =
              static_cast<std::size_t>(sc.cached_position) * kv_dim * sizeof(float);
          const std::size_t old_i =
              g_.indexer ? static_cast<std::size_t>(sc.cached_position) * idx_dim * sizeof(float) : 0;
          if (sl.keys != nullptr) {
            ck(cudaMemcpyAsync(nk, sl.keys, old_kv, cudaMemcpyDeviceToDevice, 0),
               "state cache grow keys");
          }
          if (sl.values != nullptr) {
            ck(cudaMemcpyAsync(nv, sl.values, old_kv, cudaMemcpyDeviceToDevice, 0),
               "state cache grow values");
          }
          if (g_.indexer && sl.indexer != nullptr) {
            ck(cudaMemcpyAsync(ni, sl.indexer, old_i, cudaMemcpyDeviceToDevice, 0),
               "state cache grow indexer");
          }
        }
        if (sl.keys != nullptr) old_ptrs.push_back(sl.keys);
        if (sl.values != nullptr) old_ptrs.push_back(sl.values);
        if (sl.indexer != nullptr) old_ptrs.push_back(sl.indexer);
        sl.keys = nk;
        sl.values = nv;
        sl.indexer = ni;
      } else if (sl.conv == nullptr) {
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.conv),
                  static_cast<std::size_t>(conv_n) * sizeof(float)),
           "state cache conv_hist");
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.ssm),
                  static_cast<std::size_t>(ssm_n) * sizeof(float)),
           "state cache ssm");
      }
    }
    if (preserve && !old_ptrs.empty()) {
      ck(cudaStreamSynchronize(0), "state cache grow sync");
    }
    if (!old_ptrs.empty()) {
      for (float* p : old_ptrs) cudaFree(p);
    }
    sc.cap_pos = new_cap;
    sc.device_bytes = bytes_at(new_cap);
  }
}

void FastForward::prepare_state(std::uint32_t l, bool full) {
  StateLayerDev slot{};
  if (full) {
    const std::uint64_t kv_dim = g_.kv_dim;
    if (use_state_cache_) {
      slot = state_cache().layers[l];
    } else {
      slot.keys = static_cast<float*>(ppool_.alloc(
          static_cast<std::size_t>(max_pos_) * kv_dim * sizeof(float), "full_keys"));
      slot.values = static_cast<float*>(ppool_.alloc(
          static_cast<std::size_t>(max_pos_) * kv_dim * sizeof(float), "full_values"));
      if (g_.indexer) {
        slot.indexer = static_cast<float*>(ppool_.alloc(
            static_cast<std::size_t>(max_pos_) * g_.idx_dim * sizeof(float), "full_indexer_keys"));
      }
    }
    sd_.keys = slot.keys;
    sd_.values = slot.values;
    sd_.indexer_keys = slot.indexer;
    call_state_[l] = slot;
    const std::size_t n = static_cast<std::size_t>(pos_base_) * kv_dim;
    GpuModelState::FullSlot& fs = st_.full[l];
    if (!state_cache_hit_) {
      if (fs.keys.size() != n || fs.values.size() != n) {
        throw Error(Error::Code::Contract, "gpu_model: full-attn KV cache size mismatch",
                    "layer=" + std::to_string(l) + " keys=" + std::to_string(fs.keys.size()) +
                        " values=" + std::to_string(fs.values.size()) +
                        " expected=" + std::to_string(n));
      }
      if (n > 0) {
        h2d(sd_.keys, fs.keys.data(), n * sizeof(float), "kv keys H2D");
        h2d(sd_.values, fs.values.data(), n * sizeof(float), "kv values H2D");
        state_upload_bytes_ += 2 * n * sizeof(float);
      }
    }
    if (g_.indexer) {
      const std::size_t ni = static_cast<std::size_t>(pos_base_) * g_.idx_dim;
      if (!state_cache_hit_) {
        if (fs.indexer_keys.size() != ni) {
          throw Error(Error::Code::Contract, "gpu_model: full-attn indexer KV cache size mismatch",
                      "layer=" + std::to_string(l) + " got=" +
                          std::to_string(fs.indexer_keys.size()) +
                          " expected=" + std::to_string(ni));
        }
        if (ni > 0) {
          h2d(sd_.indexer_keys, fs.indexer_keys.data(), ni * sizeof(float), "indexer keys H2D");
          state_upload_bytes_ += ni * sizeof(float);
        }
      }
    }
  } else {
    const std::size_t nh =
        static_cast<std::size_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) * g_.conv_ch;
    const std::size_t ns =
        static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k;
    if (use_state_cache_) {
      slot = state_cache().layers[l];
    } else {
      slot.conv =
          static_cast<float*>(ppool_.alloc(nh * sizeof(float), "gdn_conv_hist"));
      slot.ssm = static_cast<float*>(ppool_.alloc(ns * sizeof(float), "gdn_ssm"));
    }
    sd_.conv_hist = slot.conv;
    sd_.ssm = slot.ssm;
    call_state_[l] = slot;
    GpuModelState::GdnSlot& gs = st_.gdn[l];
    if (state_cache_hit_) {
      // resident 模式：设备缓存为权威，host 向量可能停在旧 pos 且尺寸不匹配，跳过 host 上传。
    } else if (gs.conv_hist.size() == nh) {
      h2d(sd_.conv_hist, gs.conv_hist.data(), nh * sizeof(float), "gdn conv_hist H2D");
      state_upload_bytes_ += nh * sizeof(float);
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.conv_hist, static_cast<std::int64_t>(nh));
    } else {
      throw Error(Error::Code::Contract, "gpu_model: GDN conv_hist size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.conv_hist.size()) +
                      " expected=" + std::to_string(nh));
    }
    if (state_cache_hit_) {
    } else if (gs.ssm.size() == ns) {
      h2d(sd_.ssm, gs.ssm.data(), ns * sizeof(float), "gdn ssm H2D");
      state_upload_bytes_ += ns * sizeof(float);
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.ssm, static_cast<std::int64_t>(ns));
    } else {
      throw Error(Error::Code::Contract, "gpu_model: GDN ssm size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.ssm.size()) +
                      " expected=" + std::to_string(ns));
    }
  }
}

void FastForward::state_cache_commit() {
  // M11-1：resident 模式跳过 D2H 与 shadow 拷贝；设备缓存为权威，仅推进 position/valid。
  if (use_state_cache_ && state_cache_resident_) {
    StateCache& sc = state_cache();
    const bool was_owned = sc.resident_owned && sc.resident_owner == &st_;
    if (!was_owned) {
      // 首次进入 resident（或 miss）：把 shadow 基线对齐到当前 host（pos_base_ 前缀）。
      if (!state_cache_hit_) state_cache_shadow_from_host(sc, st_, pos_base_);
      sc.resident_owned = true;
      sc.resident_owner = &st_;
      sc.resident_host_pos = pos_base_;
    }
    sc.valid = true;
    sc.cached_position = max_pos_;
    state_writeback_bytes_ = 0;
    if (ple_on_) ple_.commit_to_state(st_);
    st_.position = max_pos_;
    return;
  }
  const std::size_t kv_stride = g_.kv_dim;
  const std::size_t idx_stride = g_.idx_dim;
  const std::size_t old_kv_n = static_cast<std::size_t>(pos_base_) * kv_stride;
  const std::size_t new_kv_n = static_cast<std::size_t>(max_pos_) * kv_stride;
  const std::size_t old_i_n = static_cast<std::size_t>(pos_base_) * idx_stride;
  const std::size_t new_i_n = static_cast<std::size_t>(max_pos_) * idx_stride;
  std::size_t wb = 0;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (g_.layer_full[l]) {
      GpuModelState::FullSlot& fs = st_.full[l];
      StateLayerDev& slot = call_state_[l];
      if (fs.keys.size() != new_kv_n) fs.keys.resize(new_kv_n);
      if (fs.values.size() != new_kv_n) fs.values.resize(new_kv_n);
      ck(cudaMemcpyAsync(fs.keys.data() + old_kv_n, slot.keys + old_kv_n,
                         (new_kv_n - old_kv_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "kv keys D2H");
      ck(cudaMemcpyAsync(fs.values.data() + old_kv_n, slot.values + old_kv_n,
                         (new_kv_n - old_kv_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "kv values D2H");
      wb += 2 * (new_kv_n - old_kv_n) * sizeof(float);
      if (g_.indexer) {
        if (fs.indexer_keys.size() != new_i_n) fs.indexer_keys.resize(new_i_n);
        ck(cudaMemcpyAsync(fs.indexer_keys.data() + old_i_n, slot.indexer + old_i_n,
                           (new_i_n - old_i_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
           "indexer keys D2H");
        wb += (new_i_n - old_i_n) * sizeof(float);
      } else {
        fs.indexer_keys.clear();
      }
    } else {
      const std::size_t nh =
          static_cast<std::size_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) * g_.conv_ch;
      const std::size_t ns =
          static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k;
      GpuModelState::GdnSlot& gs = st_.gdn[l];
      StateLayerDev& slot = call_state_[l];
      if (gs.conv_hist.size() != nh) gs.conv_hist.resize(nh);
      if (gs.ssm.size() != ns) gs.ssm.resize(ns);
      ck(cudaMemcpyAsync(gs.conv_hist.data(), slot.conv, nh * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "gdn conv_hist D2H");
      ck(cudaMemcpyAsync(gs.ssm.data(), slot.ssm, ns * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "gdn ssm D2H");
      wb += (nh + ns) * sizeof(float);
    }
  }
  ck(cudaStreamSynchronize(0), "state commit D2H sync");
  state_writeback_bytes_ = wb;
  if (use_state_cache_) {
    StateCache& sc = state_cache();
    auto update_shadow = [&](std::vector<float>& sh, const std::vector<float>& host,
                             std::size_t old_n) {
      if (state_cache_hit_ && sh.size() == old_n) {
        sh.resize(host.size());
        if (host.size() > old_n) {
          std::memcpy(sh.data() + old_n, host.data() + old_n,
                      (host.size() - old_n) * sizeof(float));
        }
      } else {
        sh = host;
      }
    };
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) {
        const GpuModelState::FullSlot& fs = st_.full[l];
        update_shadow(sc.sh_keys[l], fs.keys, old_kv_n);
        update_shadow(sc.sh_values[l], fs.values, old_kv_n);
        if (g_.indexer) {
          update_shadow(sc.sh_idx[l], fs.indexer_keys, old_i_n);
        } else {
          sc.sh_idx[l].clear();
        }
      } else {
        const GpuModelState::GdnSlot& gs = st_.gdn[l];
        update_shadow(sc.sh_conv[l], gs.conv_hist, 0);
        update_shadow(sc.sh_ssm[l], gs.ssm, 0);
      }
    }
    sc.valid = true;
    sc.cached_position = max_pos_;
  }
  // M4-5：PLE 状态与其它 host 状态一样推迟到成功提交阶段（失败时保持原样）。
  if (ple_on_) ple_.commit_to_state(st_);
  st_.position = max_pos_;
}

void FastForward::invalidate_state_cache() {
  StateCache& sc = state_cache();
  sc.valid = false;
  sc.cached_position = 0;
  sc.resident_owned = false;
  sc.resident_owner = nullptr;
  sc.resident_host_pos = 0;
}

// ---- 单层 mixer / dense FFN / MOE 步骤 ----

void FastForward::gdn_step(const float* xn, float* out) {
  GdnW& w = gdn_;
  const std::uint32_t kd = g_.kd;
  const std::uint32_t vd = g_.vd;
  const std::uint32_t conv_ch = g_.conv_ch;
  const std::uint32_t K = g_.conv_k;
  const std::uint32_t v_heads = g_.gdn_v_heads;
  const std::uint32_t k_heads = g_.gdn_k_heads;
  const std::uint32_t hd_k = g_.gdn_hd_k;
  const std::uint32_t hd_v = g_.gdn_hd_v;
  // Track B（PT10_MMVQ=1）：qkvz/beta_alpha 共享 xn 的 Q8_1 量化（未开启/几何不符走旧逐位路径）。
  const void* xq_xn = nullptr;
  const std::int64_t xq_cols = static_cast<std::int64_t>(w.qkvz.cols);
  if (g_tb_mmvq_on && trackb_mmvq_w_ok(w.qkvz, xq_cols) &&
      trackb_mmvq_w_ok(w.beta_alpha, xq_cols)) {
    xq_xn = trackb_mmvq_prepare(xn, xq_cols);
  }
  if (xq_xn && trackb_mmvq_w_ok(w.qkvz, xq_cols)) {
    trackb_gemv_dev_xq(w.qkvz, xq_xn, w.qkvz_out);
  } else {
    gemv_dev(w.qkvz, xn, w.qkvz_out);
  }
  // conv1d（device 驻留 history）：y[c] = silu(b + Σ_j w[c,j] * hist/cur[c])。
  glue::gdn_conv1d_silu(w.qkvz_out, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K, w.conv_out,
                        nullptr);
  glue::gdn_hist_shift(sd_.conv_hist, w.qkvz_out, conv_ch, K, nullptr);
  if (xq_xn && trackb_mmvq_w_ok(w.beta_alpha, xq_cols)) {
    trackb_gemv_dev_xq(w.beta_alpha, xq_xn, w.ba);
  } else {
    gemv_dev(w.beta_alpha, xn, w.ba);
  }
  kernels::gpu_gdn_gate(w.ba, w.a_log, w.dt_bias, v_heads, w.alpha, w.beta, nullptr);
  // q/k 每头 L2 norm（conv_out 前 kd 为 q、接 kd 为 k）：CPU 参考对每个 v-head 用 hk=hv/group
  // 重复同一 k-head 的归一化，结果等价于对 k_heads 各算一次。
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));
  kernels::gpu_l2norm_scaled(w.conv_out, k_heads, hd_k, 1.0e-6f, qk_scale, nullptr);
  kernels::gpu_l2norm_scaled(w.conv_out + kd, k_heads, hd_k, 1.0e-6f, 1.0f, nullptr);
  // M11-4：state 核直接按 group 折叠索引 conv_out 的 q/k，跳过两次 expand_heads 物化。
  kernels::gpu_gdn_state_step_grouped(w.conv_out, w.conv_out + kd, w.conv_out + 2 * kd, w.alpha,
                                      w.beta, sd_.ssm, v_heads, k_heads, hd_v, hd_k, w.head_out,
                                      nullptr);
  kernels::gpu_gdn_out_norm(w.head_out, w.qkvz_out + 2 * kd + vd, w.ssm_norm, v_heads, hd_v,
                            g_.eps, w.gated, nullptr);
  gemv_dev(w.ssm_out, w.gated, out);
}

void FastForward::full_attn_step(std::uint32_t pos, const float* xn, float* out) {
  FullW& w = full_;
  const std::uint64_t kv_dim = g_.kv_dim;
  const std::uint32_t n_heads = g_.n_heads;
  const std::uint32_t n_kv_heads = g_.n_kv_heads;
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t n_pos = pos + 1;
  const std::int64_t ipos = static_cast<std::int64_t>(pos);

  // Track B（PT10_MMVQ=1）：q/k/v 共享 xn 的 Q8_1 量化；三者任一几何不符则整组走旧路径。
  const void* xq_xn = nullptr;
  const std::int64_t xq_cols = static_cast<std::int64_t>(w.attn_q.cols);
  if (g_tb_mmvq_on && w.attn_q.rows >= 256 && w.attn_k.rows >= 256 &&
      w.attn_v.rows >= 256 &&
      trackb_mmvq_w_ok(w.attn_q, xq_cols) && trackb_mmvq_w_ok(w.attn_k, xq_cols) &&
      trackb_mmvq_w_ok(w.attn_v, xq_cols)) {
    xq_xn = trackb_mmvq_prepare(xn, xq_cols);
  }
  if (xq_xn) trackb_gemv_dev_xq(w.attn_q, xq_xn, w.qgate);
  else gemv_dev(w.attn_q, xn, w.qgate);
  // K：投影直接落到 KV cache 当前槽 → rmsnorm + partial RoPE（原地，均安全）。
  float* k_slot = sd_.keys + static_cast<std::size_t>(pos) * kv_dim;
  if (xq_xn) trackb_gemv_dev_xq(w.attn_k, xq_xn, k_slot);
  else gemv_dev(w.attn_k, xn, k_slot);
  kernels::gpu_rmsnorm(k_slot, w.k_norm, n_kv_heads, hd, g_.eps, k_slot, nullptr);
  kernels::gpu_rope_partial_neox(nullptr, k_slot, 0, n_kv_heads, hd, g_.rotary_dim, g_.rope_theta,
                                 ipos, nullptr);
  // V：投影直接落到 KV cache 当前槽（不归一无旋转）。
  if (xq_xn) trackb_gemv_dev_xq(w.attn_v, xq_xn, sd_.values + static_cast<std::size_t>(pos) * kv_dim);
  else gemv_dev(w.attn_v, xn, sd_.values + static_cast<std::size_t>(pos) * kv_dim);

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
    kernels::gpu_rope_partial_neox(nullptr, ik_slot, 0, 1, idx_dim, idx_dim, g_.rope_theta, ipos,
                                   nullptr);
  }

  // Q/gate 解交错（qgate [n_heads, 2*hd]）→ q rmsnorm + partial RoPE。
  glue::deinterleave_qgate(w.qgate, w.q_buf, w.gate_buf, n_heads, hd, nullptr);
  kernels::gpu_rmsnorm(w.q_buf, w.q_norm, n_heads, hd, g_.eps, w.q_buf, nullptr);
  kernels::gpu_rope_partial_neox(w.q_buf, nullptr, n_heads, 0, hd, g_.rotary_dim, g_.rope_theta,
                                 ipos, nullptr);

  // QSA 稀疏：仅 n_pos > qsa_topk 时启用（与旧 full_attn_mixer / CPU 参考同条件）。
  const unsigned char* dmask = nullptr;
  if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
    const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
    const std::uint32_t n_blocks = pos / compress + 1;
    if (n_blocks > w.qsa_nblocks_max) {
      throw Error(Error::Code::Internal, "gpu_model: qsa n_blocks overflow");
    }
    kernels::gpu_qsa_select_blocks(w.idx_q_buf, sd_.indexer_keys, n_pos, pos, g_.idx_heads,
                                   g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores,
                                   w.qsa_picked, w.qsa_count, nullptr);
    // M11-1（T-2）：设备端展开 picked -> pos_mask（同 batch 调用点；默认 stream 顺序保证）。
    kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask, nullptr);
    dmask = w.pos_mask;
  }
  kernels::gpu_full_attn(w.q_buf, sd_.keys, sd_.values, n_pos, n_heads, n_kv_heads, hd, w.attn_out,
                         w.gate_buf, w.y, dmask, nullptr);
  gemv_dev(w.attn_o, w.y, out);
}

// M13-P0（T-24）：构建/校验单卡设备路由表（仅 ntok==1 非批处理 decode；失败自动回退）。
bool FastForward::dev_route_prepare() {
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t n_layers = g_.n_layers;
  const std::uint64_t n_experts = md.n_experts;
  const std::uint64_t top_k = md.experts_per_token;
  const std::uint64_t hidden = g_.hidden;
  const std::uint64_t exp_w = md.intermediate;
  if (md.n_experts == 0 || top_k == 0 || exp_w == 0) return false;
  if (top_k > 32 || static_cast<std::uint64_t>(n_layers) * n_experts * 3 > 0xFFFFFFFEull) {
    return false;
  }
  const int dev = call_dev_;
  const std::size_t budget = expert_budget_;
  const std::size_t n_ptr = static_cast<std::size_t>(n_layers) * n_experts * 3;

  // 收集每 (layer,role) 的 host 权重视图 + 元数据；计算签名。
  std::vector<HostWeight> hws(static_cast<std::size_t>(n_layers) * 3);
  std::vector<GpuDevRouteMeta> meta_host(static_cast<std::size_t>(n_layers) * 3);
  std::vector<std::uint32_t> role_slice_bytes(static_cast<std::size_t>(n_layers) * 3, 0);
  std::uint64_t sig = 1469598103934665603ull;
  auto mix = [&sig](std::uint64_t v) {
    sig ^= v;
    sig *= 1099511628211ull;
    sig ^= sig >> 29;
  };
  mix(reinterpret_cast<std::uintptr_t>(table_));
  mix(static_cast<std::uint64_t>(dev));
  mix(n_layers);
  mix(n_experts);
  mix(top_k);
  mix(hidden);
  mix(exp_w);
  const char* roles[3] = {"devroute_gate", "devroute_up", "devroute_down"};
  std::size_t total_bytes = 0;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if (!g_.layer_moe[l]) continue;
    const std::string gate_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpGateUp);
    const std::string up_name = moe_up_exps_name(gate_name);
    const std::string down_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpDown);
    const std::string names[3] = {gate_name, up_name, down_name};
    for (int role = 0; role < 3; ++role) {
      const std::uint64_t rpe = (role == 2) ? hidden : exp_w;
      const std::uint64_t cols = (role == 2) ? exp_w : hidden;
      HostWeight h = src_.get(names[role]);
      if (!h.valid() || h.cols != cols || h.rows != n_experts * rpe) return false;
      if (!(h.dtype == DType::F32 || is_quant_gemv_dtype(h.dtype))) return false;
      const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, roles[role], names[role]);
      if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) return false;
      if (h.dtype != DType::F32) {
        const std::int64_t be = kernels::gemv_block_elements(h.dtype);
        if (be <= 0 || (cols % static_cast<std::uint64_t>(be)) != 0) return false;
      }
      const std::size_t sb = static_cast<std::size_t>(rpe) * rb;
      if (sb == 0 || sb > 0xFFFFFFFFull) return false;
      if (static_cast<std::size_t>(n_experts) * sb != h.n_bytes) return false;
      hws[static_cast<std::size_t>(l) * 3 + role] = h;
      role_slice_bytes[static_cast<std::size_t>(l) * 3 + role] = static_cast<std::uint32_t>(sb);
      GpuDevRouteMeta m{};
      m.dtype = static_cast<std::uint32_t>(h.dtype);
      m.rows = static_cast<std::uint32_t>(rpe);
      m.cols = static_cast<std::uint32_t>(cols);
      m.row_bytes = static_cast<std::uint32_t>(rb);
      m.slice_bytes = static_cast<std::uint32_t>(sb);
      m.class_id = 0;
      meta_host[static_cast<std::size_t>(l) * 3 + role] = m;
      total_bytes += static_cast<std::size_t>(n_experts) * sb;
      mix(reinterpret_cast<std::uintptr_t>(h.data));
      mix(h.n_bytes);
      mix(static_cast<std::uint64_t>(h.dtype));
      mix(h.rows);
      mix(h.cols);
    }
  }
  if (total_bytes == 0) return false;

  DevRouteSingleRuntime& r = devroute_single_runtime();
  if (r.built && r.sig == sig && r.device == dev) return r.active;
  if (r.built) devroute_single_release(r);
  r = DevRouteSingleRuntime{};
  r.built = true;
  r.active = false;
  r.sig = sig;
  r.device = dev;
  r.n_layers = n_layers;
  r.n_experts = static_cast<std::uint32_t>(n_experts);
  r.top_k = static_cast<std::uint32_t>(top_k);
  r.hidden = static_cast<std::uint32_t>(hidden);
  r.exp_w = static_cast<std::uint32_t>(exp_w);
  r.total_expert_bytes = total_bytes;
  const Clock::time_point t_build = Clock::now();
  auto fail = [&]() -> bool {
    (void)cudaGetLastError();
    devroute_single_release(r);
    return false;
  };
  if (budget == 0) return fail();

  if (total_bytes <= budget) {
    // ---- 全量常驻（合成小几何等）：整份上传设备，ptr_table 直接指向设备切片 ----
    r.mode = 1;
    r.arena_bytes = total_bytes;
    r.full_arena_bytes = total_bytes;
    void* arena = nullptr;
    if (cudaMalloc(&arena, total_bytes) != cudaSuccess) return fail();
    r.arena = arena;
    if (cudaMalloc(reinterpret_cast<void**>(&r.meta_dev),
                   meta_host.size() * sizeof(GpuDevRouteMeta)) != cudaSuccess) {
      return fail();
    }
    if (cudaMalloc(reinterpret_cast<void**>(&r.ptr_dev), n_ptr * sizeof(std::uint64_t)) !=
        cudaSuccess) {
      return fail();
    }
    std::vector<std::uint64_t> ptrs(n_ptr, 0);
    std::size_t off = 0;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      if (!g_.layer_moe[l]) continue;
      for (int role = 0; role < 3; ++role) {
        const HostWeight& h = hws[static_cast<std::size_t>(l) * 3 + role];
        const std::size_t sb = role_slice_bytes[static_cast<std::size_t>(l) * 3 + role];
        if (cudaMemcpy(static_cast<char*>(arena) + off, h.data, h.n_bytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
          return fail();
        }
        for (std::uint64_t e = 0; e < n_experts; ++e) {
          ptrs[((static_cast<std::size_t>(l) * n_experts) + e) * 3 + role] =
              reinterpret_cast<std::uint64_t>(static_cast<char*>(arena) + off + e * sb);
        }
        off += static_cast<std::size_t>(n_experts) * sb;
      }
    }
    if (off != total_bytes) return fail();
    if (cudaMemcpy(r.meta_dev, meta_host.data(), meta_host.size() * sizeof(GpuDevRouteMeta),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(r.ptr_dev, ptrs.data(), n_ptr * sizeof(std::uint64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      return fail();
    }
    r.active = true;
    r.last_build_disabled = false;
    r.build_ms = ms_since(t_build);
    return true;
  }

  // ---- host-mapped + device arena（真实 bundle：全专家字节 > 预算）----
  // 若 (i) 实验：需显式 PT10_GPU_DEVICE_ROUTE_SINGLE_UVA=1（cudaHostRegister 20GB 一次
  // ~12-24s + 20GB pinned 主机内存，32 步 decode 下得不偿失）；否则按方案 (ii) 自动回退
  // 旧逐层同步路径（输出逐字节不变，route_syncs 不变），不阻塞主路径。
  {
    const char* uva = std::getenv("PT10_GPU_DEVICE_ROUTE_SINGLE_UVA");
    if (uva == nullptr || std::strcmp(uva, "1") != 0) return fail();
  }
  r.mode = 2;
  // 尺寸 class（按 slice_bytes 归类；≤8 类，否则回退旧路径）。
  std::map<std::uint32_t, std::uint32_t> cls_of;
  std::vector<std::uint32_t> cls_bytes;
  std::vector<std::uint64_t> cls_count;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if (!g_.layer_moe[l]) continue;
    for (int role = 0; role < 3; ++role) {
      const std::size_t k = static_cast<std::size_t>(l) * 3 + role;
      const std::uint32_t sb = role_slice_bytes[k];
      auto it = cls_of.find(sb);
      if (it == cls_of.end()) {
        if (cls_bytes.size() >= 8) return fail();
        const std::uint32_t id = static_cast<std::uint32_t>(cls_bytes.size());
        cls_of.emplace(sb, id);
        cls_bytes.push_back(sb);
        cls_count.push_back(0);
        it = cls_of.find(sb);
      }
      const std::uint32_t cid = it->second;
      meta_host[k].class_id = cid;
      cls_count[cid] += n_experts;
    }
  }
  const std::size_t n_classes = cls_bytes.size();
  if (n_classes == 0) return fail();
  const std::size_t min_slots = static_cast<std::size_t>(top_k) * 3 + 8;
  std::vector<std::uint64_t> cls_slot_bytes(n_classes);
  std::uint64_t total_demand = 0;
  for (std::size_t c = 0; c < n_classes; ++c) {
    cls_slot_bytes[c] = (static_cast<std::uint64_t>(cls_bytes[c]) + 255ull) & ~255ull;
    total_demand += cls_count[c] * cls_slot_bytes[c];
  }
  const std::size_t arena_bytes = budget;
  void* arena = nullptr;
  if (cudaMalloc(&arena, arena_bytes) != cudaSuccess) return fail();
  r.arena = arena;
  r.arena_bytes = arena_bytes;
  std::vector<GpuDevRouteClass> classes_host(n_classes);
  std::size_t owner_off = 0;
  std::uint64_t arena_off = 0;
  const std::uint64_t arena_addr = reinterpret_cast<std::uint64_t>(arena);
  for (std::size_t c = 0; c < n_classes; ++c) {
    // nslots = arena_bytes * count / total_demand（slot_bytes 约去；long double 避免乘法溢出）。
    const std::uint64_t nslots64 = static_cast<std::uint64_t>(
        static_cast<long double>(arena_bytes) * static_cast<long double>(cls_count[c]) /
        static_cast<long double>(total_demand != 0 ? total_demand : 1));
    if (nslots64 < min_slots) return fail();
    const std::uint32_t nslots = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(nslots64, 0x7FFFFFFFull));
    arena_off = (arena_off + 255ull) & ~255ull;
    if (arena_off + static_cast<std::uint64_t>(nslots) * cls_slot_bytes[c] > arena_bytes) {
      return fail();
    }
    GpuDevRouteClass cl{};
    cl.base = arena_addr + arena_off;
    cl.slot_bytes = cls_slot_bytes[c];
    cl.nslots = nslots;
    cl.owner_offset = static_cast<std::uint32_t>(owner_off);
    classes_host[c] = cl;
    arena_off += static_cast<std::uint64_t>(nslots) * cls_slot_bytes[c];
    owner_off += nslots;
  }
  r.n_classes = static_cast<std::uint32_t>(n_classes);
  r.n_slots_total = owner_off;

  // 取得每 (l,role) 张量的 device-accessible 基址：
  //   - mmap 源：页面合并后 cudaHostRegisterReadOnly|Mapped（只读映射，含邻近页也只被设备读）；
  //   - 非 mmap 源（合成 F32 host 向量）：拷入自有 cudaHostAllocMapped pinned 缓冲（避免按页注册
  //     覆盖堆上其它对象）。
  std::vector<std::uint64_t> tensor_dev(static_cast<std::size_t>(n_layers) * 3, 0);
  if (src_.raw_mmap()) {
    std::vector<std::pair<std::uintptr_t, std::size_t>> raw_ranges;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      if (!g_.layer_moe[l]) continue;
      for (int role = 0; role < 3; ++role) {
        const HostWeight& h = hws[static_cast<std::size_t>(l) * 3 + role];
        const std::uintptr_t a =
            reinterpret_cast<std::uintptr_t>(h.data) & ~static_cast<std::uintptr_t>(4095);
        const std::uintptr_t e = (reinterpret_cast<std::uintptr_t>(h.data) + h.n_bytes + 4095u) &
                                 ~static_cast<std::uintptr_t>(4095);
        raw_ranges.emplace_back(a, static_cast<std::size_t>(e - a));
      }
    }
    std::sort(raw_ranges.begin(), raw_ranges.end());
    std::vector<std::pair<std::uintptr_t, std::size_t>> merged;
    for (const auto& pr : raw_ranges) {
      if (!merged.empty() && pr.first <= merged.back().first + merged.back().second) {
        const std::uintptr_t end = pr.first + pr.second;
        const std::uintptr_t cur_end = merged.back().first + merged.back().second;
        if (end > cur_end) merged.back().second = static_cast<std::size_t>(end - merged.back().first);
      } else {
        merged.push_back(pr);
      }
    }
    r.registered.reserve(merged.size());
    for (const auto& pr : merged) {
      cudaError_t err = cudaHostRegister(reinterpret_cast<void*>(pr.first), pr.second,
                                         cudaHostRegisterReadOnly | cudaHostRegisterMapped);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        err = cudaHostRegister(reinterpret_cast<void*>(pr.first), pr.second, cudaHostRegisterMapped);
      }
      if (err != cudaSuccess) return fail();
      r.registered.emplace_back(pr.first, pr.second);
      r.registered_bytes += pr.second;
    }
    std::vector<std::uint64_t> range_dev(merged.size(), 0);
    for (std::size_t i = 0; i < merged.size(); ++i) {
      void* dp = nullptr;
      if (cudaHostGetDevicePointer(&dp, reinterpret_cast<void*>(merged[i].first), 0) !=
          cudaSuccess) {
        return fail();
      }
      range_dev[i] = reinterpret_cast<std::uint64_t>(dp);
    }
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      if (!g_.layer_moe[l]) continue;
      for (int role = 0; role < 3; ++role) {
        const std::size_t k = static_cast<std::size_t>(l) * 3 + role;
        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(hws[k].data);
        for (std::size_t i = 0; i < merged.size(); ++i) {
          if (a >= merged[i].first && a < merged[i].first + merged[i].second) {
            tensor_dev[k] = range_dev[i] + static_cast<std::uint64_t>(a - merged[i].first);
            break;
          }
        }
        if (tensor_dev[k] == 0) return fail();
      }
    }
  } else {
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      if (!g_.layer_moe[l]) continue;
      for (int role = 0; role < 3; ++role) {
        const std::size_t k = static_cast<std::size_t>(l) * 3 + role;
        const HostWeight& h = hws[k];
        void* buf = nullptr;
        if (cudaHostAlloc(&buf, h.n_bytes, cudaHostAllocMapped) != cudaSuccess) return fail();
        r.pinned_bufs.push_back(buf);
        if (std::memcpy(buf, h.data, h.n_bytes) == nullptr) return fail();
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, buf, 0) != cudaSuccess) return fail();
        tensor_dev[k] = reinterpret_cast<std::uint64_t>(dp);
        r.registered_bytes += h.n_bytes;
      }
    }
  }
  std::vector<std::uint64_t> host_ptrs(n_ptr, 0);
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if (!g_.layer_moe[l]) continue;
    for (int role = 0; role < 3; ++role) {
      const std::size_t k = static_cast<std::size_t>(l) * 3 + role;
      const std::uint64_t base = tensor_dev[k];
      if (base == 0) return fail();
      const std::size_t sb = role_slice_bytes[k];
      for (std::uint64_t e = 0; e < n_experts; ++e) {
        host_ptrs[((static_cast<std::size_t>(l) * n_experts) + e) * 3 + role] = base + e * sb;
      }
    }
  }
  if (cudaMalloc(reinterpret_cast<void**>(&r.host_ptr_dev), n_ptr * sizeof(std::uint64_t)) !=
          cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.ptr_dev), n_ptr * sizeof(std::uint64_t)) !=
          cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.state_dev), n_ptr) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.meta_dev),
                 meta_host.size() * sizeof(GpuDevRouteMeta)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.classes_dev),
                 n_classes * sizeof(GpuDevRouteClass)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.class_counter_dev),
                 n_classes * sizeof(std::uint64_t)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&r.slot_owner_dev),
                 owner_off * sizeof(std::uint32_t)) != cudaSuccess) {
    return fail();
  }
  std::vector<std::uint32_t> owners(owner_off, 0xFFFFFFFFu);
  if (cudaMemcpy(r.host_ptr_dev, host_ptrs.data(), n_ptr * sizeof(std::uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(r.ptr_dev, host_ptrs.data(), n_ptr * sizeof(std::uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(r.state_dev, 0, n_ptr) != cudaSuccess ||
      cudaMemcpy(r.meta_dev, meta_host.data(), meta_host.size() * sizeof(GpuDevRouteMeta),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(r.classes_dev, classes_host.data(), n_classes * sizeof(GpuDevRouteClass),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(r.class_counter_dev, 0, n_classes * sizeof(std::uint64_t)) != cudaSuccess ||
      cudaMemcpy(r.slot_owner_dev, owners.data(), owner_off * sizeof(std::uint32_t),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    return fail();
  }
  r.active = true;
  r.last_build_disabled = false;
  r.build_ms = ms_since(t_build);
  (void)roles;
  return true;
}

void FastForward::moe_step_dev_route(const float* xn, float* out) {
  MoeW& m = moe_;
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t top_k = md.experts_per_token;
  DevRouteSingleRuntime& dr = devroute_single_runtime();
  gemv_dev(m.router, xn, m.logits);
  kernels::gpu_moe_route(m.logits, static_cast<std::int64_t>(md.n_experts),
                         static_cast<std::int64_t>(top_k), md.score_function == "sigmoid",
                         static_cast<std::int64_t>(md.n_group),
                         static_cast<std::int64_t>(md.topk_group), md.renormalize, m.d_expert,
                         m.d_weight, nullptr);
  // 设备端路由：当前层 d_expert 在设备上直接驱动表项分配/copy/融合 GEMV，无 host D2H/sync。
  if (dr.mode == 2) {
    kernels::gpu_devroute_assign(
        m.d_expert, static_cast<std::int64_t>(top_k), static_cast<std::int64_t>(cur_layer_),
        static_cast<std::int64_t>(md.n_experts), dr.host_ptr_dev, dr.ptr_dev, dr.state_dev,
        dr.meta_dev, dr.classes_dev, dr.class_counter_dev, dr.slot_owner_dev, dr_route_src_,
        dr_route_dst_, dr_err_, nullptr);
    kernels::gpu_devroute_copy(dr_route_src_, dr_route_dst_, dr.meta_dev,
                               static_cast<std::int64_t>(cur_layer_),
                               static_cast<std::int64_t>(top_k) * 3, 4, nullptr);
  }
  if (m.has_shared) {
    gemv_dev(m.shared_router, xn, m.sscore);
    kernels::gpu_sigmoid(m.sscore, m.sgate, 1, nullptr);
    gemv_dev(m.s_gate, xn, m.sg);
    gemv_dev(m.s_up, xn, m.su);
    glue::silu_mul(m.sg, m.su, m.sp, m.sw, nullptr);
    gemv_dev(m.s_down, m.sp, m.sh);
  }
  kernels::gpu_devroute_gate_up_silu(
      m.d_expert, dr.ptr_dev, dr.meta_dev, static_cast<std::int64_t>(cur_layer_),
      static_cast<std::int64_t>(md.n_experts), static_cast<std::int64_t>(top_k),
      static_cast<std::int64_t>(m.exp_w), xn, dr_prod_, dr_err_, nullptr);
  kernels::gpu_devroute_down_accum(
      m.d_expert, m.d_weight, dr.ptr_dev, dr.meta_dev, static_cast<std::int64_t>(cur_layer_),
      static_cast<std::int64_t>(md.n_experts), static_cast<std::int64_t>(top_k),
      static_cast<std::int64_t>(m.exp_w), static_cast<std::int64_t>(hidden), dr_prod_, out,
      m.has_shared ? 1 : 0, m.has_shared ? m.sh : nullptr,
      m.has_shared ? m.sgate : nullptr, nullptr);
}

void FastForward::moe_step(const float* xn, float* out) {
  if (dev_route_on_) {
    moe_step_dev_route(xn, out);
    return;
  }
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
  // 路由结果 D2H（top_k 个 int32 + float；每 (层, token) 一次，是选择专家切片的唯一同步点）。
  ck(cudaMemcpyAsync(m.h_expert.data(), m.d_expert, top_k * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost, 0),
     "moe expert D2H");
  ck(cudaMemcpyAsync(m.h_weight.data(), m.d_weight, top_k * sizeof(float),
                     cudaMemcpyDeviceToHost, 0),
     "moe weight D2H");
  ck(cudaStreamSynchronize(0), "moe route sync");
  ++route_syncs_;
  ++old_route_syncs_;

  glue::zero_fill(out, hidden);
  // Track B（PT10_MMVQ=1）：shared/routed 的 gate/up 共享 xn，层内只量化一次（down 保持旧路径）。
  const void* xq_xn = nullptr;
  if (g_tb_mmvq_on && hidden >= 32 && (hidden % 32 == 0)) {
    xq_xn = trackb_mmvq_prepare(xn, static_cast<std::int64_t>(hidden));
  }
  // M11-5：decode 专家异步预取。最终加序保持与旧路径逐位一致：routed 槽位 i=0..top_k-1
  // 依次 add_scaled_dev(out, y_e, w_i)，再 add_scaled_dev(out, sh, sgate)。shared expert 在
  // 首批专家 DMA 入队后先算到 m.sh（独立缓冲，不参与 routed 累加顺序），隐藏首批冷启 DMA。
  const auto run_shared = [&]() {
    if (!m.has_shared) return;
    gemv_dev(m.shared_router, xn, m.sscore);
    kernels::gpu_sigmoid(m.sscore, m.sgate, 1, nullptr);
    if (xq_xn && trackb_mmvq_w_ok(m.s_gate, static_cast<std::int64_t>(hidden))) {
      trackb_gemv_dev_xq(m.s_gate, xq_xn, m.sg);
    } else {
      gemv_dev(m.s_gate, xn, m.sg);
    }
    if (xq_xn && trackb_mmvq_w_ok(m.s_up, static_cast<std::int64_t>(hidden))) {
      trackb_gemv_dev_xq(m.s_up, xq_xn, m.su);
    } else {
      gemv_dev(m.s_up, xn, m.su);
    }
    glue::silu_mul(m.sg, m.su, m.sp, m.sw, nullptr);
    gemv_dev(m.s_down, m.sp, m.sh);
  };
  // 有效槽位（跳过 e<0；越界报 Contract，与旧路径同）按槽位 i 升序。
  struct DecSlot {
    std::uint32_t i;
    std::uint64_t ue;
  };
  std::vector<DecSlot> active;
  active.reserve(top_k);
  for (std::uint32_t i = 0; i < top_k; ++i) {
    const std::int32_t e = m.h_expert[i];
    if (e < 0) continue;  // kernel 未写出的槽位
    const std::uint64_t ue = static_cast<std::uint64_t>(e);
    if (ue >= md.n_experts) {
      throw Error(Error::Code::Contract, "gpu_model: moe route expert out of range",
                  std::to_string(e));
    }
    active.push_back(DecSlot{i, ue});
  }
  const std::size_t n_active = active.size();
  bool used_async = false;
  // M11-5：decode 每 token 的 slice 命中查找/digest 与 H2D 均为 host 侧开销，不能一次性把
  // top_k 全部解析完（会令主 stream 空闲、host 串行拖慢 decode）。深度 2：先解析首 2 个专家
  // 后立即启动 shared/专家 0 计算，其余专家在持有 GPU 队列时逐个解析，与主 stream 计算
  // 重叠（miss 的 DMA 走 enqueue_direct 在 copy stream 上直传 pageable 源，用 copy event
  // 让主 stream 在该专家计算前等待，避免 pinned 槽位 memcpy 的额外 host 开销）。
  constexpr std::size_t kDecPrefetch = 2;
  if (decode_async_ && n_active > 0 && n_active <= MoeExpertUploader::kDoneRing) {
    const std::size_t depth = std::min(n_active, kDecPrefetch);
    struct DecPtrs {
      const void* g;
      const void* u;
      const void* d;
    };
    std::vector<DecPtrs> ptrs(n_active, DecPtrs{nullptr, nullptr, nullptr});
    std::vector<char> has_ev(n_active, 0);
    try {
      uploader_.ensure_init();
      auto resolve = [&](std::size_t k) {
        const std::uint64_t ue = active[k].ue;
        bool ug = false, uu = false, ud = false;
        DecPtrs p;
        p.g = expert_slice_async(m.gate_exps, ue, m.cache_gate, "exp_gate", &ug, false, true);
        p.u = expert_slice_async(m.up_exps, ue, m.cache_up, "exp_up", &uu, false, true);
        p.d = expert_slice_async(m.down_exps, ue, m.cache_down, "exp_down", &ud, false, true);
        ptrs[k] = p;
        has_ev[k] = (ug || uu || ud) ? 1 : 0;
        if (has_ev[k]) uploader_.record_done(k % MoeExpertUploader::kDoneRing);
      };
      for (std::size_t k = 0; k < depth; ++k) resolve(k);
      used_async = true;
      run_shared();
      for (std::size_t k = 0; k < n_active; ++k) {
        if (has_ev[k]) uploader_.wait_on_main(k % MoeExpertUploader::kDoneRing);
        const DecPtrs cur = ptrs[k];
        const std::uint32_t i = active[k].i;
        if (xq_xn && trackb_mmvq_slice_ok(m.gate_exps, static_cast<std::int64_t>(hidden))) {
          trackb_slice_gemv_xq(m.gate_exps, cur.g, xq_xn, m.g);
        } else {
          slice_gemv(m.gate_exps, cur.g, xn, m.g);
        }
        if (xq_xn && trackb_mmvq_slice_ok(m.up_exps, static_cast<std::int64_t>(hidden))) {
          trackb_slice_gemv_xq(m.up_exps, cur.u, xq_xn, m.u);
        } else {
          slice_gemv(m.up_exps, cur.u, xn, m.u);
        }
        glue::silu_mul(m.g, m.u, m.prod, m.exp_w, nullptr);
        slice_gemv(m.down_exps, cur.d, m.prod, m.y_e);
        glue::add_scaled_dev(out, m.y_e, m.d_weight + i, hidden, nullptr);
        if (k + depth < n_active) resolve(k + depth);
      }
      if (m.has_shared) glue::add_scaled_dev(out, m.sh, m.sgate, hidden, nullptr);
    } catch (...) {
      // 异步上传/事件失败：排空 copy stream 后回退同步路径（清本层去重表，重新取切片）。
      uploader_.shutdown();
      m.cache_gate.clear();
      m.cache_up.clear();
      m.cache_down.clear();
      glue::zero_fill(out, hidden);
      used_async = false;
    }
  }
  if (!used_async) {
    for (std::size_t k = 0; k < n_active; ++k) {
      const std::uint32_t i = active[k].i;
      const std::uint64_t ue = active[k].ue;
      const void* dg = expert_slice(m.gate_exps, ue, m.cache_gate, "exp_gate");
      const void* du = expert_slice(m.up_exps, ue, m.cache_up, "exp_up");
      const void* dd = expert_slice(m.down_exps, ue, m.cache_down, "exp_down");
      if (xq_xn && trackb_mmvq_slice_ok(m.gate_exps, static_cast<std::int64_t>(hidden))) {
        trackb_slice_gemv_xq(m.gate_exps, dg, xq_xn, m.g);
      } else {
        slice_gemv(m.gate_exps, dg, xn, m.g);
      }
      if (xq_xn && trackb_mmvq_slice_ok(m.up_exps, static_cast<std::int64_t>(hidden))) {
        trackb_slice_gemv_xq(m.up_exps, du, xq_xn, m.u);
      } else {
        slice_gemv(m.up_exps, du, xn, m.u);
      }
      glue::silu_mul(m.g, m.u, m.prod, m.exp_w, nullptr);
      slice_gemv(m.down_exps, dd, m.prod, m.y_e);
      glue::add_scaled_dev(out, m.y_e, m.d_weight + i, hidden, nullptr);
    }
    if (m.has_shared) {
      run_shared();
      glue::add_scaled_dev(out, m.sh, m.sgate, hidden, nullptr);
    }
  }
}

void FastForward::load_dense(std::uint32_t l) {
  DenseW& d = dense_;
  d = DenseW{};
  const std::uint32_t hidden = g_.hidden;
  const std::string gate_name = adapter_->tensor_name(p_, l, arch::TensorRole::MlpGate);
  HostWeight gh = src_.get(gate_name);
  if (!gh.valid()) {
    throw Error(Error::Code::Contract, "gpu_model: missing weight", "ffn_gate.weight");
  }
  if (gh.cols != hidden || gh.rows == 0) {
    throw Error(Error::Code::Contract, "gpu_model: dense FFN shape mismatch", gate_name);
  }
  const std::uint32_t width = static_cast<std::uint32_t>(gh.rows);
  d.width = width;
  d.gate = load_weight(gate_name, width, hidden, lpool_, "ffn_gate.weight");
  d.up = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::MlpUp), width, hidden,
                     lpool_, "ffn_up.weight");
  d.down = load_weight(adapter_->tensor_name(p_, l, arch::TensorRole::MlpDown), hidden, width,
                       lpool_, "ffn_down.weight");
  d.g = lalloc(width, "dense_g");
  d.u = lalloc(width, "dense_u");
  d.prod = lalloc(width, "dense_prod");
}

void FastForward::dense_step(const float* xn, float* out) {
  DenseW& d = dense_;
  const void* xq_xn = nullptr;
  const std::int64_t xq_cols = static_cast<std::int64_t>(d.gate.cols);
  if (g_tb_mmvq_on && trackb_mmvq_w_ok(d.gate, xq_cols) &&
      trackb_mmvq_w_ok(d.up, xq_cols)) {
    xq_xn = trackb_mmvq_prepare(xn, xq_cols);
  }
  if (xq_xn) {
    trackb_gemv_dev_xq(d.gate, xq_xn, d.g);
    trackb_gemv_dev_xq(d.up, xq_xn, d.u);
  } else {
    gemv_dev(d.gate, xn, d.g);
    gemv_dev(d.up, xn, d.u);
  }
  glue::silu_mul(d.g, d.u, d.prod, d.width, nullptr);
  gemv_dev(d.down, d.prod, out);
}

// ---- 单层执行 ----

void FastForward::run_layer(std::uint32_t l) {
  const Clock::time_point t_layer = Clock::now();
  cur_layer_ = l;
  cur_full_ = g_.layer_full[l];
  lpool_.reset();
  sd_ = StateDev{};
  gdn_ = GdnW{};
  full_ = FullW{};
  moe_ = MoeW{};
  dense_ = DenseW{};
  cur_ntok_ = 0;

  const std::uint32_t hidden = g_.hidden;
  const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);

  double bd_load = 0, bd_hc = 0, bd_mixer = 0, bd_moe = 0, bd_state = 0;
  Clock::time_point mark = Clock::now();
  auto bd_split = [&](double& acc) {
    if (!breakdown_) return;
    ck(cudaStreamSynchronize(0), "breakdown sync");
    const Clock::time_point now = Clock::now();
    acc += std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
  };

  // ---- 本层 HC 权重 -------
  // M12-3：Q8_0 的 up/down_inject 改为「原生字节驻留」：
  //   * decode 单 token：kernels::gpu_hc_read_q8_with_scratch 在设备核内解码直读
  //     （逐位等价于 dequant_row→F32→旧核，免掉 1.35 GB F32 展开与 3.76× 带宽）；
  //   * prefill 批处理：旧 M11-3 批核受 shared 带宽限制（64B/cycle/SM），实测 Q8 解码到
  //     shared 反慢 ~0.7%，故每层 dequant_row 到临时 F32 scratch（同值，仍不持久驻留 F32）
  //     后走原 prefill::hc_read_batch，逐位与基线相同；
  //   * 其它 dtype（F32/F16/BF16/非 Q8_0 量化）：旧路径（need_f32=true 由缓存转 F32）。
  // PT10_HC_Q8_DIRECT=0 可强制旧路径（两层展开均在缓存内）。
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t streams = g_.hc_streams;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, lpool_,
                                   "hc_attn_norm.weight", true);
  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, lpool_,
                                   "hc_ffn_norm.weight", true);
  const std::string hc_up_names[2] = {layer_hc_name(prefix, "attn", "up"),
                                      layer_hc_name(prefix, "ffn", "up")};
  const std::string hc_di_names[2] = {layer_hc_name(prefix, "attn", "down_inject"),
                                      layer_hc_name(prefix, "ffn", "down_inject")};
  const char* const hc_up_what[2] = {"hc_attn_up.weight", "hc_ffn_up.weight"};
  const char* const hc_di_what[2] = {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"};
  const float* hc_up_f32[2] = {nullptr, nullptr};
  const float* hc_di_f32[2] = {nullptr, nullptr};
  const float* hc_inj_f32[2] = {nullptr, nullptr};
  const void* hc_up_q8[2] = {nullptr, nullptr};
  const void* hc_di_q8[2] = {nullptr, nullptr};
  const void* hc_inj_q8[2] = {nullptr, nullptr};
  for (int side = 0; side < 2; ++side) {
    const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
    HostWeight hu = src_.get(hc_up_names[side]);
    const bool want_q8 = q8_geom && hu.dtype == DType::Q8_0;
    DevWeight upw =
        load_weight(hc_up_names[side], width, lowrank, lpool_, hc_up_what[side], !want_q8);
    DevWeight diw = load_weight(hc_di_names[side], lowrank + streams, width, lpool_,
                                hc_di_what[side], !want_q8);
    if (want_q8 && upw.raw != nullptr && upw.dtype == DType::Q8_0 && diw.raw != nullptr &&
        diw.dtype == DType::Q8_0) {
      hc_up_q8[side] = upw.raw;
      hc_di_q8[side] = diw.raw;
      hc_inj_q8[side] =
          static_cast<const unsigned char*>(diw.raw) +
          static_cast<std::size_t>(lowrank) *
              row_bytes_or_throw(DType::Q8_0, width, "hc_q8_row_bytes", hc_di_what[side]);
    } else {
      hc_up_f32[side] = ensure_f32(upw, lpool_, hc_up_what[side]);
      hc_di_f32[side] = ensure_f32(diw, lpool_, hc_di_what[side]);
      hc_inj_f32[side] = hc_di_f32[side] + static_cast<std::size_t>(lowrank) * width;
    }
  }
  const bool hc_q8_a = hc_up_q8[0] != nullptr;
  const bool hc_q8_f = hc_up_q8[1] != nullptr;
  // prefill 批处理用：把某侧 Q8 权重 dequant_row 到本 forward 内复用的 F32 scratch（逐层
  // 覆写，故只占一份 33.8 MB 而不持久驻留 1.35 GB；与旧 F32 展开缓存逐位同值）。
  // 必须从 ppool_ 分配：生命周期=整次 forward（随 FastForward 析构释放）；lpool_ 每层
  // run_layer 开头会 reset()，若从其分配并缓存成员指针，第 2 层起会把已被本层其它张量
  // 复用的旧地址交给 dequant_row 覆写（PT10_GPU_LAYER_CACHE_MB=0 等 load 用量大的配置下
  // 直接破坏本层缓冲 → NaN）。
  auto prep_hc_q8_scratch = [&](int side) {
    const std::size_t n_up = static_cast<std::size_t>(width) * lowrank;
    const std::size_t n_di = static_cast<std::size_t>(lowrank + streams) * width;
    if (hc8_scr_up_ == nullptr || hc8_scr_up_n_ < n_up) {
      hc8_scr_up_ = static_cast<float*>(ppool_.alloc(n_up * sizeof(float), "hc_q8_scratch_up"));
      hc8_scr_up_n_ = n_up;
    }
    if (hc8_scr_di_ == nullptr || hc8_scr_di_n_ < n_di) {
      hc8_scr_di_ = static_cast<float*>(ppool_.alloc(n_di * sizeof(float), "hc_q8_scratch_di"));
      hc8_scr_di_n_ = n_di;
    }
    kernels::dequant_row(hc_up_q8[side], DType::Q8_0, static_cast<std::int64_t>(n_up),
                         hc8_scr_up_, nullptr);
    kernels::dequant_row(hc_di_q8[side], DType::Q8_0, static_cast<std::int64_t>(n_di),
                         hc8_scr_di_, nullptr);
    hc_up_f32[side] = hc8_scr_up_;
    hc_di_f32[side] = hc8_scr_di_;
    hc_inj_f32[side] = hc8_scr_di_ + static_cast<std::size_t>(lowrank) * width;
  };

  load_mixer(l, cur_full_, prefix);
  if (g_.layer_moe[l]) {
    load_moe(l);
  } else {
    load_dense(l);
  }
  prepare_state(l, cur_full_);
  lpool_peak_ = std::max(lpool_peak_, lpool_.total_bytes());
  bd_split(bd_load);

  // M5-1：PLE 层先一次性批量查表（n_tokens×heads 行 → 一次异步 H2D），token 循环内消费。
  if (ple_on_ && ple_.has_layer(l)) {
    ple_.prepare_layer_tokens(l, tokens_.data(), ntok_);
  }
  if (moe_batch_on_) {
    // ---- M9-1（T-48）批处理层：HC/GDN/FullAttn 全部跨 token 批处理 + 权重跨 token 复用。
    // phase A: (PLE 注入) → 批量 HC read(attn)；phase B: 批量 mixer(GDN/FullAttn) →
    // 批量 HC write(attn) + 批量 HC read(ffn)（输出直落 Xb/inject_f）；phase C: 批量 FFN；
    // phase D: 批量 HC write(ffn)。每个 token 的算术/归约顺序与逐 token 路径逐位一致。
    ensure_batch_buffers();
    if (ple_on_ && ple_.has_layer(l)) {
      for (std::size_t t = 0; t < ntok_; ++t) {
        ple_.inject_token_prepared(l, t, stacks_[t]);
      }
    }
    if (hc_q8_a) prep_hc_q8_scratch(0);
    prefill::hc_read_batch(pre_.stacks_dev, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                           streams, hidden, lowrank, 1.0f, g_.eps, static_cast<long long>(ntok_),
                           pre_.mixed, pre_.xn, pre_.lo, pre_.inject_a, nullptr);
    bd_split(bd_hc);
    if (cur_full_) {
      full_attn_batch_step();
    } else {
      gdn_batch_step();
    }
    bd_split(bd_mixer);
    prefill::hc_write_batch(pre_.stacks_dev, pre_.mixer_out, pre_.inject_a, streams, hidden,
                            static_cast<long long>(ntok_), nullptr);
    if (hc_q8_f) prep_hc_q8_scratch(1);
    prefill::hc_read_batch(pre_.stacks_dev, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                           streams, hidden, lowrank, 1.0f, g_.eps, static_cast<long long>(ntok_),
                           batch_.xb, pre_.xn, pre_.lo, batch_.inject_f, nullptr);
    bd_split(bd_hc);
    if (g_.layer_moe[l]) {
      moe_batch_step(l);
    } else {
      dense_batch_step();
    }
    bd_split(bd_moe);
    prefill::hc_write_batch(pre_.stacks_dev, batch_.out, batch_.inject_f, streams, hidden,
                            static_cast<long long>(ntok_), nullptr);
    bd_split(bd_hc);
    cur_ntok_ += ntok_;
  } else {
    for (std::size_t t = 0; t < ntok_; ++t) {
      const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
      float* stack = stacks_[t];
      // M4-5：PLE 在 PLE 层（真实 blk.1）的 attention HC read 之前向残差栈注入（opt-in）。
      if (ple_on_ && ple_.has_layer(l)) {
        ple_.inject_token_prepared(l, t, stack);
      }
      if (hc_q8_a) {
        kernels::gpu_hc_read_q8_with_scratch(stack, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                             streams, hidden, lowrank, 1.0f, g_.eps, mixed_,
                                             xn_, lo_, inject_, nullptr);
      } else {
        kernels::gpu_hc_read_with_scratch(stack, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                          streams, hidden, lowrank, 1.0f, g_.eps, mixed_, xn_,
                                          lo_, gate_, inject_, nullptr);
      }
      bd_split(bd_hc);
      if (cur_full_) {
        full_attn_step(pos, mixed_, mixer_out_);
      } else {
        gdn_step(mixed_, mixer_out_);
      }
      bd_split(bd_mixer);
      kernels::gpu_hc_write(stack, mixer_out_, inject_, streams, hidden, nullptr);
      if (hc_q8_f) {
        kernels::gpu_hc_read_q8_with_scratch(stack, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                             streams, hidden, lowrank, 1.0f, g_.eps, mixed_,
                                             xn_, lo_, inject_, nullptr);
      } else {
        kernels::gpu_hc_read_with_scratch(stack, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                          streams, hidden, lowrank, 1.0f, g_.eps, mixed_, xn_,
                                          lo_, gate_, inject_, nullptr);
      }
      bd_split(bd_hc);
      if (g_.layer_moe[l]) {
        moe_step(mixed_, ffn_out_);
      } else {
        dense_step(mixed_, ffn_out_);
      }
      bd_split(bd_moe);
      kernels::gpu_hc_write(stack, ffn_out_, inject_, streams, hidden, nullptr);
      bd_split(bd_hc);
      ++cur_ntok_;
    }
  }
  // M4-2：状态写回推迟到整次前向（finish）成功后统一提交（见 state_cache_commit），
  // 异常时 host 状态与 position 保持不变。
  bd_split(bd_state);

  if (progress_ || breakdown_) {
    ck(cudaStreamSynchronize(0), "gpu_model: layer sync");
  }
  if (progress_) {
    const double lms = ms_since(t_layer);
    const double tot = ms_since(run_t0_);
    std::fprintf(stderr, "[gpu-model] layer %2u/%u %s %s %.0f ms (cum %.1f s)\n", l, g_.n_layers,
                 cur_full_ ? "full" : "gdn ", g_.layer_moe[l] ? "moe" : "dns", lms, tot / 1000.0);
    std::fflush(stderr);
  }
  if (breakdown_) {
    std::fprintf(stderr,
                 "[gpu-model-bd] layer %2u %s %s load=%.1f hc=%.1f mixer=%.1f moe=%.1f state=%.1f ms"
                 " experts_uploaded=%zu\n",
                 l, cur_full_ ? "full" : "gdn ", g_.layer_moe[l] ? "moe" : "dns", bd_load, bd_hc,
                 bd_mixer, bd_moe, bd_state, moe_.cache_gate.size() + moe_.cache_up.size() +
                                             moe_.cache_down.size());
    std::fflush(stderr);
  }
}

// ---- final HC + lm_head ----

void FastForward::finish() {
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const std::size_t hc_hits_before = weight_hits_;
  const float* nm = cached_f32_vec(final_norm_name, width, "output_hc_norm.weight", true);
  const std::string final_up_name = final_hc_name(final_norm_name, "up");
  const std::string final_down_name = final_hc_name(final_norm_name, "down");
  const float* up = cached_f32_vec(final_up_name,
                                   static_cast<std::uint64_t>(width) * lowrank,
                                   "output_hc_up.weight", true);
  const float* down = cached_f32_vec(final_down_name,
                                     static_cast<std::uint64_t>(lowrank) * width,
                                     "output_hc_down.weight", true);
  output_hc_hits_ += weight_hits_ - hc_hits_before;
  // M11-1：final HC 只对最后一个 token 计算（last_hidden_/lm_head 只使用该结果）。
  kernels::gpu_hc_read_with_scratch(stacks_[ntok_ - 1], nm, up, down, nullptr, streams, hidden,
                                   lowrank, 1.0f, g_.eps, final_, xn_, lo_, gate_, nullptr,
                                   nullptr);
  if (last_hidden_ != nullptr) {
    last_hidden_->assign(hidden, 0.0f);
    ck(cudaMemcpyAsync(last_hidden_->data(), final_, hidden * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "final hidden D2H");
  }
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    int pruned_tok = -1;
    bool pruned = false;
    if (lmhead_prune_) {
      HostWeight lh = src_.get(lm_name);
      pruned = lmhead_prune_try_pick(lh, table_, call_dev_, final_, static_cast<int>(hidden),
                                     static_cast<int>(g_.vocab), stats_ || breakdown_,
                                     &pruned_tok);
    }
    if (pruned && !lmhead_prune_verify_) {
      // 贪心专用稀疏输出：仅 picked token 置 1.0f（host sampler 的 argmax 取到该 token），
      // 其余置 0.0f；不产出真实 logits（opt-in 语义，默认路径不进入这里）。
      logits_->assign(g_.vocab, 0.0f);
      (*logits_)[static_cast<std::size_t>(pruned_tok)] = 1.0f;
    } else {
      const std::size_t lm_hits_before = weight_hits_;
      DevWeight lm = cached_weight(lm_name, g_.vocab, hidden, "lm_head", false, false, ppool_);
      if (weight_hits_ > lm_hits_before) lm_head_hit_ = true;
      float* d_logits =
          static_cast<float*>(ppool_.alloc(static_cast<std::size_t>(g_.vocab) * sizeof(float), "logits"));
      gemv_dev(lm, final_, d_logits);
      logits_->assign(g_.vocab, 0.0f);
      ck(cudaMemcpyAsync(logits_->data(), d_logits,
                         static_cast<std::size_t>(g_.vocab) * sizeof(float), cudaMemcpyDeviceToHost,
                         0),
         "logits D2H");
      if (pruned && lmhead_prune_verify_) {
        // 先等 D2H 完成再逐项对账（仅 VERIFY 模式；正常路径的同步在 finish 末尾）。
        ck(cudaStreamSynchronize(0), "lm_head verify sync");
        std::size_t argmax = 0;
        float best = -3.0e38f;
        float second = -3.0e38f;
        for (std::size_t i = 0; i < logits_->size(); ++i) {
          const float v = (*logits_)[i];
          if (v > best) {
            second = best;
            best = v;
            argmax = i;
          } else if (v > second) {
            second = v;
          }
        }
        const bool match = (argmax == static_cast<std::size_t>(pruned_tok));
        std::fprintf(stderr,
                     "[gpu-lmhead-prune-verify] tokens=%zu picked=%d full_argmax=%zu match=%d "
                     "logit=%.6f second=%.6f gap=%.6f\n",
                     ntok_, pruned_tok, argmax, match ? 1 : 0, best, second, best - second);
        std::fflush(stderr);
      }
    }
  }
  ck(cudaStreamSynchronize(0), "gpu_model: final sync");
  if (dev_route_on_ && dr_err_ != nullptr) {
    std::int32_t ef = 0;
    ck(cudaMemcpy(&ef, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
       "devroute err D2H");
    if (ef != 0) {
      throw Error(Error::Code::Contract, "gpu_model: moe route expert out of range",
                  "device-route flag");
    }
  }
  ppool_bytes_ = ppool_.total_bytes();
}

void FastForward::run() {
  if (!g_.hc) {
    throw Error(Error::Code::Contract, "gpu_model: only HC path is wired in M3-1");
  }
  if (tokens_.empty()) return;
  ntok_ = tokens_.size();
  pos_base_ = st_.position;
  max_pos_ = pos_base_ + static_cast<std::uint32_t>(ntok_);
  progress_ = std::getenv("PT10_GPU_PROGRESS") != nullptr;
  breakdown_ = std::getenv("PT10_GPU_BREAKDOWN") != nullptr;
  stats_ = std::getenv("PT10_GPU_STATS") != nullptr;
  // M8-2（T-37）：PT10_GPU_MOE_BATCH 解析（未设/auto → ntok_ >= 阈值；0 旧路径；1 强制批处理）。
  {
    const char* mb = std::getenv("PT10_GPU_MOE_BATCH");
    if (mb == nullptr || mb[0] == '\0' || std::strcmp(mb, "auto") == 0) {
      moe_batch_mode_ = MoeBatchMode::kAuto;
      moe_batch_mode_name_ = "auto";
    } else if (std::strcmp(mb, "0") == 0) {
      moe_batch_mode_ = MoeBatchMode::kOff;
      moe_batch_mode_name_ = "0";
    } else if (std::strcmp(mb, "1") == 0) {
      moe_batch_mode_ = MoeBatchMode::kOn;
      moe_batch_mode_name_ = "1";
    } else {
      // 未知值按 auto 处理（不改变默认行为；值本身通过 stats 行可观察）。
      moe_batch_mode_ = MoeBatchMode::kAuto;
      moe_batch_mode_name_ = "auto(invalid)";
    }
    moe_batch_on_ = moe_batch_mode_ == MoeBatchMode::kOn ||
                    (moe_batch_mode_ == MoeBatchMode::kAuto && ntok_ >= kMoeBatchMinTokens);
  }
  epoch_ = ++g_call_epoch;
  cache_t0_info_ = gpu_weight_cache_info();
  expert_t0_info_ = gpu_expert_cache_info();
  expert_budget_ = expert_cache_budget_bytes();
  call_dev_ = current_cuda_device();
  // M11-5：expert cache 预算设备上限守卫。预算本身是上限而非预分配，但配置值不可行时
  // 会在运行中撞到设备 OOM（可能先由工作池 cudaMalloc 失败抛出难定位的 "out of memory"）。
  // 这里按 设备总显存 >= expert + layer + state + 工作缓冲预留(1.5GiB) 做启动前校验，
  // 超限给出明确 InvalidArgument（不改变状态/不崩溃）。
  if (expert_budget_ > 0) {
    std::size_t dev_free = 0, dev_total = 0;
    if (cudaMemGetInfo(&dev_free, &dev_total) == cudaSuccess && dev_total > 0) {
      constexpr std::size_t kWorkingReserveBytes = 1536ull << 20;
      const std::size_t layer_budget = weight_cache_budget_bytes();
      const std::size_t need =
          expert_budget_ + layer_budget + kStateCacheBudgetBytes + kWorkingReserveBytes;
      if (need > dev_total) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "need=%zu MB > device=%zu MB (expert_budget=%zu layer_budget=%zu "
                      "state=%zu reserve=%zu)",
                      need / 1048576, dev_total / 1048576, expert_budget_ / 1048576,
                      layer_budget / 1048576, kStateCacheBudgetBytes / 1048576,
                      kWorkingReserveBytes / 1048576);
        throw Error(Error::Code::InvalidArgument,
                    "gpu_model: PT10_GPU_EXPERT_CACHE_MB exceeds device memory budget", detail);
      }
    }
  }
  // M13-TrackB：两个默认关闭的 opt-in 开关（仅精确 "1" 开启）。
  g_tb_mmvq_on = trackb_flag_on("PT10_MMVQ");
  g_tb_tc_on = trackb_flag_on("PT10_TC_GEMM");
  {
    const char* md = std::getenv("PT10_TC_GEMM_MODE");
    g_tb_tc_dual = !(md != nullptr && std::strcmp(md, "single") == 0);
  }
  // M11-5：decode moe_step 异步专家上传开关（默认开；仅 "0" 关闭，回退旧同步路径）。
  {
    const char* da = std::getenv("PT10_MOE_DECODE_ASYNC");
    decode_async_ = !(da != nullptr && da[0] == '0' && da[1] == '\0');
  }
  // M12-3：HC Q8_0 直读开关（默认开；仅 "0" 退回旧 F32 展开路径）。
  {
    const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
    hc_q8_direct_ = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
  }
  // M12-3：lmhead_prune_sm75 接入（opt-in，默认关）；VERIFY 仅用于对账。
  {
    const char* lp = std::getenv("PT10_GPU_LMHEAD_PRUNE");
    lmhead_prune_ = (lp != nullptr && lp[0] == '1');
    const char* lv = std::getenv("PT10_GPU_LMHEAD_PRUNE_VERIFY");
    lmhead_prune_verify_ = lmhead_prune_ && (lv != nullptr && lv[0] == '1');
  }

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
  final_ = palloc(hidden, "final");
  for (std::size_t t = 0; t < ntok_; ++t) {
    stacks_[t] = palloc(hcw, "stack");
  }
  // M13-P0：设备端路由 decode（仅 ntok==1 非批处理 + PT10_GPU_DEVICE_ROUTE=1；失败自动回退旧路径）。
  dev_route_on_ = false;
  dr_prod_ = nullptr;
  dr_route_src_ = nullptr;
  dr_route_dst_ = nullptr;
  dr_err_ = nullptr;
  {
    const char* drv = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (drv != nullptr && std::strcmp(drv, "1") == 0 && ntok_ == 1 && !moe_batch_on_) {
      if (dev_route_prepare()) {
        dev_route_on_ = true;
        const std::size_t ktop = static_cast<std::size_t>(p_.moe.experts_per_token);
        const std::size_t kprod = ktop * static_cast<std::size_t>(p_.moe.intermediate);
        dr_prod_ = palloc(kprod, "devroute_prod");
        dr_route_src_ = static_cast<std::uint64_t*>(
            ppool_.alloc(ktop * 3 * sizeof(std::uint64_t), "devroute_route_src"));
        dr_route_dst_ = static_cast<std::uint64_t*>(
            ppool_.alloc(ktop * 3 * sizeof(std::uint64_t), "devroute_route_dst"));
        dr_err_ = static_cast<std::int32_t*>(ppool_.alloc(sizeof(std::int32_t), "devroute_err"));
        ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "devroute err clear");
      }
    }
  }
  ppool_bytes_ = ppool_.total_bytes();
  try {
    // M4-5：PT10_GPU_PLE=1 时初始化 PLE 运行时（表视图/权重上传/状态恢复或重置）。
    if (gpu_ple_env_enabled()) {
      ple_.begin(g_, p_, *table_, st_, pos_base_);
      ple_on_ = ple_.active();
    }
    state_cache_prepare(max_pos_, current_cuda_device());
    init_embedding();
    run_t0_ = Clock::now();
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) run_layer(l);
    const Clock::time_point t_final = Clock::now();
    finish();
    state_cache_commit();
    // M8-2：本次调用成功后累加批处理全局统计。
    {
      std::lock_guard<std::mutex> lk(g_moe_batch_mu);
      g_moe_batch_info.batch_layers += moe_batch_layers_;
      g_moe_batch_info.dense_batch_layers += dense_batch_layers_;
      g_moe_batch_info.batch_tokens += moe_batch_tokens_;
      g_moe_batch_info.batch_experts += moe_batch_experts_;
      g_moe_batch_info.batch_route_syncs += moe_batch_layers_;
      g_moe_batch_info.old_route_syncs += old_route_syncs_;
      g_moe_batch_info.route_syncs += route_syncs_;
      g_moe_batch_info.expert_slices += expert_slices_;
    }
    if (stats_) {
      std::fprintf(stderr,
                   "[gpu-moe-batch] mode=%s enabled=%d batch_layers=%zu dense_batch_layers=%zu "
                   "batch_tokens=%zu batch_experts=%zu batch_route_syncs=%zu old_route_syncs=%zu "
                   "route_syncs=%zu expert_slices=%zu\n",
                   moe_batch_mode_name_, moe_batch_on_ ? 1 : 0, moe_batch_layers_,
                   dense_batch_layers_, moe_batch_tokens_, moe_batch_experts_, moe_batch_layers_,
                   old_route_syncs_, route_syncs_, expert_slices_);
    }
    if (stats_) {
      const StateCache& sc = state_cache();
      const EmbdRowCache& ec = embd_row_cache();
      const GpuWeightCacheInfo ci = gpu_weight_cache_info();
      auto delta = [](std::size_t now, std::size_t before) {
        return now >= before ? now - before : 0;
      };
      const std::size_t evicted_delta = delta(ci.evictions, cache_t0_info_.evictions);
      const std::size_t evicted_bytes_delta = delta(ci.evicted_bytes, cache_t0_info_.evicted_bytes);
      const std::size_t fallback_delta = delta(ci.fallbacks, cache_t0_info_.fallbacks);
      const std::size_t fallback_bytes_delta = delta(ci.fallback_bytes, cache_t0_info_.fallback_bytes);
      const double layers_ms =
          std::chrono::duration<double, std::milli>(t_final - run_t0_).count();
      const double final_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_final).count();
      std::fprintf(stderr,
                   "[gpu-model-fast] layers=%u tokens=%zu bytes_uploaded=%.1f MB expert_slices=%zu "
                   "route_syncs=%zu lpool_peak=%.1f MB ppool=%.1f MB layers_wall=%.1f ms final_wall=%.1f ms\n",
                   g_.n_layers, ntok_, static_cast<double>(bytes_uploaded_) / 1048576.0,
                   expert_slices_, route_syncs_, static_cast<double>(lpool_peak_) / 1048576.0,
                   static_cast<double>(ppool_bytes_) / 1048576.0, layers_ms, final_ms);
      if (dev_route_on_) {
        const DevRouteSingleRuntime& dr = devroute_single_runtime();
        std::fprintf(stderr,
                     "[gpu-model-devroute] active=1 mode=%d classes=%u slots=%zu arena=%.1f MB "
                     "registered=%.1f MB build_ms=%.1f total_expert=%.1f MB route_syncs=%zu\n",
                     dr.mode, dr.n_classes, dr.n_slots_total,
                     static_cast<double>(dr.arena_bytes) / 1048576.0,
                     static_cast<double>(dr.registered_bytes) / 1048576.0, dr.build_ms,
                     static_cast<double>(dr.total_expert_bytes) / 1048576.0, route_syncs_);
      }
      std::fprintf(stderr,
                   "[gpu-model-cache] weight_hits=%zu bytes_saved=%.1f MB lm_head_hit=%d "
                   "output_hc_hits=%zu token_embd_mode=%s embd_row_hits=%zu "
                   "weight_cache=%.1f MB state_cache_hit=%d state_upload=%.1f MB "
                   "state_writeback=%.1f MB state_saved=%.1f MB state_cache=%.1f MB "
                   "weight_cache_total_hits=%zu embd_row_total_hits=%zu "
                   "weight_misses=%zu layer_weight_hits=%zu layer_misses=%zu "
                   "layer_bytes_saved=%.1f MB layer_cache=%.1f MB cache_device=%.1f MB "
                   "cache_budget=%.1f MB evicted_entries=%zu evicted_bytes=%.1f MB "
                   "fallbacks=%zu fallback_bytes=%.1f MB\n",
                   weight_hits_, static_cast<double>(weight_saved_bytes_) / 1048576.0,
                   lm_head_hit_ ? 1 : 0, output_hc_hits_,
                   embd_full_cache_ ? "full" : "row", embd_row_hits_,
                   static_cast<double>(ci.entry_bytes) / 1048576.0, state_cache_hit_ ? 1 : 0,
                   static_cast<double>(state_upload_bytes_) / 1048576.0,
                   static_cast<double>(state_writeback_bytes_) / 1048576.0,
                   static_cast<double>(state_cache_saved_bytes_) / 1048576.0,
                   static_cast<double>(sc.device_bytes) / 1048576.0, ci.hits, ec.hits,
                   weight_misses_, layer_weight_hits_, layer_misses_,
                   static_cast<double>(layer_saved_bytes_) / 1048576.0,
                   static_cast<double>(ci.layer_entry_bytes) / 1048576.0,
                   static_cast<double>(ci.slab_bytes) / 1048576.0,
                   static_cast<double>(ci.budget_bytes) / 1048576.0, evicted_delta,
                   static_cast<double>(evicted_bytes_delta) / 1048576.0, fallback_delta,
                   static_cast<double>(fallback_bytes_delta) / 1048576.0);
      const GpuExpertCacheInfo exi = gpu_expert_cache_info();
      const std::size_t expert_evicted_delta = delta(exi.evictions, expert_t0_info_.evictions);
      const std::size_t expert_evicted_bytes_delta =
          delta(exi.evicted_bytes, expert_t0_info_.evicted_bytes);
      std::fprintf(stderr,
                   "[gpu-expert-cache] expert_weight_hits=%zu expert_weight_misses=%zu "
                   "expert_bytes_saved=%.1f MB expert_cache=%.1f MB expert_cache_device=%.1f MB "
                   "expert_cache_budget=%.1f MB expert_cache_evictions=%zu "
                   "expert_evicted_bytes=%.1f MB expert_fallbacks=%zu "
                   "expert_fallback_bytes=%.1f MB expert_entries=%zu\n",
                   expert_hits_, expert_misses_,
                   static_cast<double>(expert_saved_bytes_) / 1048576.0,
                   static_cast<double>(exi.entry_bytes) / 1048576.0,
                   static_cast<double>(exi.slab_bytes) / 1048576.0,
                   static_cast<double>(exi.budget_bytes) / 1048576.0, expert_evicted_delta,
                   static_cast<double>(expert_evicted_bytes_delta) / 1048576.0,
                   expert_fallbacks_, static_cast<double>(expert_fallback_bytes_) / 1048576.0,
                   exi.entry_count);
      if (ple_on_) {
        const pt10::ple::gpu::PleGpuStagingStats pst = pt10::ple::gpu::ple_gpu_staging_stats();
        std::fprintf(stderr,
                     "[gpu-ple] layers=%zu weights_device=%.1f MB table_read=%.1f KB "
                     "history=%.1f KB weight_hits=%zu bytes_saved=%.1f MB ple_cache=%.1f MB "
                     "stage_bytes=%zu stage_grows=%llu stage_async=%llu stage_sync=%llu "
                     "stage_waits=%llu\n",
                     ple_.layer_count(),
                     static_cast<double>(ple_.weights_device_bytes()) / 1048576.0,
                     static_cast<double>(ple_.table_bytes_read()) / 1024.0,
                     static_cast<double>(ple_.history_bytes()) / 1024.0,
                     ple_.weight_hits(),
                     static_cast<double>(ple_.weight_bytes_saved()) / 1048576.0,
                     static_cast<double>(pt10::model::gpu_ple_cache_stats().device_bytes) /
                         1048576.0,
                     pst.stage_bytes, (unsigned long long)pst.grow_count,
                     (unsigned long long)pst.async_calls, (unsigned long long)pst.sync_calls,
                     (unsigned long long)pst.wait_count);
      }
      std::fflush(stderr);
    }
  } catch (...) {
    invalidate_state_cache();
    throw;
  }
}

}  // namespace

void gpu_state_cache_materialize(GpuModelState& st) {
  StateCache& sc = state_cache();
  if (!sc.resident_owned || sc.resident_owner != &st) return;
  if (!sc.valid || st.position != sc.cached_position ||
      !state_cache_baseline_matches(sc, st, sc.resident_host_pos)) {
    sc.resident_owned = false;
    sc.resident_owner = nullptr;
    sc.valid = false;
    return;
  }
  state_cache_materialize_host(sc, st);
}

GpuWeightCacheInfo gpu_weight_cache_info() {
  WeightCache& c = weight_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  GpuWeightCacheInfo info;
  info.hits = c.hits;
  info.misses = c.misses;
  info.layer_hits = c.layer_hits;
  info.layer_misses = c.layer_misses;
  info.bytes_saved = c.bytes_saved;
  info.layer_bytes_saved = c.layer_bytes_saved;
  info.evictions = c.evictions;
  info.evicted_bytes = c.evicted_bytes;
  info.fallbacks = c.fallbacks;
  info.fallback_bytes = c.fallback_bytes;
  info.entry_bytes = c.entry_bytes;
  info.layer_entry_bytes = c.layer_entry_bytes;
  info.slab_bytes = c.slab_bytes;
  info.budget_bytes = weight_cache_budget_bytes();
  info.entry_count = c.entry_count;
  return info;
}

void gpu_weight_cache_reset_stats() {
  WeightCache& c = weight_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  c.hits = c.misses = c.layer_hits = c.layer_misses = 0;
  c.bytes_saved = c.layer_bytes_saved = 0;
  c.evictions = c.evicted_bytes = 0;
  c.fallbacks = c.fallback_bytes = 0;
}

GpuExpertCacheInfo gpu_expert_cache_info() {
  WeightCache& c = expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  GpuExpertCacheInfo info;
  info.hits = c.hits;
  info.misses = c.misses;
  info.bytes_saved = c.bytes_saved;
  info.entry_bytes = c.entry_bytes;
  info.evictions = c.evictions;
  info.evicted_bytes = c.evicted_bytes;
  info.fallbacks = c.fallbacks;
  info.fallback_bytes = c.fallback_bytes;
  info.slab_bytes = c.slab_bytes;
  info.budget_bytes = expert_cache_budget_bytes();
  info.entry_count = c.entry_count;
  return info;
}

void gpu_expert_cache_reset_stats() {
  WeightCache& c = expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  c.hits = c.misses = 0;
  c.bytes_saved = 0;
  c.evictions = c.evicted_bytes = 0;
  c.fallbacks = c.fallback_bytes = 0;
}

GpuMoeBatchInfo gpu_moe_batch_info() {
  std::lock_guard<std::mutex> lk(g_moe_batch_mu);
  return g_moe_batch_info;
}

void gpu_moe_batch_reset_stats() {
  std::lock_guard<std::mutex> lk(g_moe_batch_mu);
  g_moe_batch_info = GpuMoeBatchInfo{};
}

GpuDevRouteInfo gpu_devroute_info() {
  const DevRouteSingleRuntime& r = devroute_single_runtime();
  GpuDevRouteInfo info;
  info.active = r.active;
  info.built = r.built;
  info.last_build_disabled = r.last_build_disabled;
  info.mode = r.mode;
  info.device = r.device;
  info.n_layers = r.n_layers;
  info.n_experts = r.n_experts;
  info.top_k = r.top_k;
  info.n_classes = r.n_classes;
  info.n_slots_total = r.n_slots_total;
  info.arena_bytes = r.arena_bytes;
  info.full_arena_bytes = r.full_arena_bytes;
  info.registered_bytes = r.registered_bytes;
  info.total_expert_bytes = r.total_expert_bytes;
  info.build_ms = r.build_ms;
  return info;
}

void gpu_devroute_reset() {
  DevRouteSingleRuntime& r = devroute_single_runtime();
  devroute_single_release(r);
  r = DevRouteSingleRuntime{};
}

void gpu_forward_hc_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                         const std::vector<int>& tokens, GpuModelState& st,
                         std::vector<float>* last_hidden, std::vector<float>* logits) {
  std::unique_ptr<WeightSource> src;
  if (const auto* gwt = dynamic_cast<const GgufWeightTable*>(&w)) {
    src = std::make_unique<GgufWeightSource>(*gwt);
  } else {
    src = std::make_unique<TableWeightSource>(w);
  }
  FastForward ff(g, p, *src, &w, tokens, st, last_hidden, logits);
  try {
    ff.run();
  } catch (...) {
    cudaStreamSynchronize(0);
    throw;
  }
}

}  // namespace pt10::model
