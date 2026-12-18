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
#include "gpu_tp_dev.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
  WInfo get_weight(const std::string& name, std::uint64_t full_rows, std::uint64_t full_cols,
                   DevPool& pool, const char* what);
  DevWeight load_full(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                      DevPool& pool, const char* what);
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
  std::size_t lpool_peak_ = 0;
  std::size_t ppool_bytes_ = 0;
  std::uint64_t rounds_start_ = 0;
  std::uint64_t bytes_start_ = 0;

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
  info.w = upload(lh, pool, what, name, packed);
  return info;
}

DevWeight TpFastForward::load_full(const std::string& name, std::uint64_t rows,
                                   std::uint64_t cols, DevPool& pool, const char* what) {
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
  return upload(h, pool, what, name, false);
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
  DevWeight w = upload(h, pool, what, name, false);
  return const_cast<float*>(ensure_f32(w, pool, what));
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
                               "hc_attn_up.weight");
  DevWeight di_a_w = load_full(layer_hc_name(prefix, "attn", "down_inject"),
                               lowrank + g_.hc_streams, width, lpool_,
                               "hc_attn_down_inject.weight");
  const float* up_a = ensure_f32(up_a_w, lpool_, "hc_attn_up.weight");
  const float* di_a = ensure_f32(di_a_w, lpool_, "hc_attn_down_inject.weight");
  const float* inj_a = di_a + static_cast<std::size_t>(lowrank) * width;

  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, lpool_,
                                   "hc_ffn_norm.weight", true);
  DevWeight up_f_w = load_full(layer_hc_name(prefix, "ffn", "up"), width, lowrank, lpool_,
                               "hc_ffn_up.weight");
  DevWeight di_f_w = load_full(layer_hc_name(prefix, "ffn", "down_inject"),
                               lowrank + g_.hc_streams, width, lpool_,
                               "hc_ffn_down_inject.weight");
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
                             "output_hc_up.weight");
  DevWeight down_w = load_full(final_hc_name(final_norm_name, "down"), lowrank, width, ppool_,
                               "output_hc_down.weight");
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
  rounds_start_ = rt_.exchange_rounds();
  bytes_start_ = rt_.exchange_bytes();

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
                 "rounds=%llu exchange_bytes=%llu layers_wall=%.1f ms final_wall=%.1f ms\n",
                 tp_.tp_rank(), tp_.tp(), g_.n_layers, ntok_,
                 static_cast<double>(bytes_uploaded_) / 1048576.0, expert_slices_, route_syncs_,
                 static_cast<double>(lpool_peak_) / 1048576.0,
                 static_cast<double>(ppool_bytes_) / 1048576.0, (unsigned long long)rounds,
                 (unsigned long long)xbytes,
                 std::chrono::duration<double, std::milli>(t_final - run_t0_).count(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t_final).count());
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
