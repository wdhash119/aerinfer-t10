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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "geom.hpp"
#include "gpu_glue.hpp"
#include "gpu_model.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"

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
};

/// 真实 GGUF：mmap 原始字节（块量化保持 GGUF 原块，不解码成 F32）。
class GgufWeightSource final : public WeightSource {
 public:
  explicit GgufWeightSource(const GgufWeightTable& wt) : wt_(wt) {}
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
  float* qrep = nullptr;      ///< [v_heads, hd_k]
  float* krep = nullptr;      ///< [v_heads, hd_k]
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
class FastForward {
 public:
  FastForward(const GpuModelGeom& g, const arch::Profile& p, const WeightSource& src,
              const std::vector<int>& tokens, GpuModelState& st,
              std::vector<float>* last_hidden, std::vector<float>* logits)
      : g_(g),
        p_(p),
        src_(src),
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

  void h2d(void* dst, const void* src, std::size_t bytes, const char* what) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, 0), what);
    bytes_uploaded_ += bytes;
  }

  DevWeight upload(const HostWeight& h, DevPool& pool, const char* what,
                   const std::string& name);
  DevWeight load_weight(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                        DevPool& pool, const char* what);
  float* load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool, const char* what,
                      bool required);
  const float* ensure_f32(DevWeight& w, DevPool& pool, const char* what);
  RawExps make_exps(const std::string& name, std::uint64_t n_experts, std::uint64_t rows_per_exp,
                    std::uint64_t cols, const char* what);

  void init_embedding();
  void run_layer(std::uint32_t l);
  void load_mixer(std::uint32_t l, bool full, const std::string& prefix);
  void load_moe(std::uint32_t l);
  void prepare_state(std::uint32_t l, bool full);
  void writeback_state(std::uint32_t l, bool full);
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
  const WeightSource& src_;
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
  std::vector<float*> finals_;

  GdnW gdn_;
  FullW full_;
  MoeW moe_;
  struct StateDev {
    float* conv_hist = nullptr;  ///< [(K-1)*conv_ch]
    float* ssm = nullptr;        ///< [v_heads, hd_v, hd_k]
    float* keys = nullptr;       ///< [max_pos, kv_dim]
    float* values = nullptr;     ///< [max_pos, kv_dim]
    float* indexer_keys = nullptr;  ///< [max_pos, idx_dim]
  };
  StateDev sd_;

  std::size_t bytes_uploaded_ = 0;
  std::size_t expert_slices_ = 0;
  std::size_t route_syncs_ = 0;
  std::size_t lpool_peak_ = 0;
  std::size_t ppool_bytes_ = 0;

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
                                   std::uint64_t cols, DevPool& pool, const char* what) {
  HostWeight h = src_.get(name);
  if (!h.valid()) {
    throw Error(Error::Code::Contract, std::string("gpu_model: missing weight ") + what, name);
  }
  if (h.rows != rows || h.cols != cols) {
    throw Error(Error::Code::Contract, std::string("gpu_model: weight shape mismatch ") + what,
                name + " got=[" + std::to_string(h.cols) + "," + std::to_string(h.rows) +
                    "] expected=[" + std::to_string(cols) + "," + std::to_string(rows) + "]");
  }
  return upload(h, pool, what, name);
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
  DevWeight w = upload(h, pool, what, name);
  return const_cast<float*>(ensure_f32(w, pool, what));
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

const void* FastForward::expert_slice(const RawExps& r, std::uint64_t e,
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

// ---- embedding：只把 token 行的 raw 字节上传，再在 device 上转 F32 并广播到各 HC 流 ----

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
  void* row_raw = ppool_.alloc(rb, "emb_row_raw");
  float* row_f32 = palloc(hidden, "emb_row_f32");
  const bool direct_f32 = (h.dtype == DType::F32);
  for (std::size_t t = 0; t < tokens_.size(); ++t) {
    const int token = tokens_[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g_.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model: token id out of vocab");
    }
    const void* src_row =
        static_cast<const std::uint8_t*>(h.data) + static_cast<std::size_t>(token) * rb;
    h2d(row_raw, src_row, rb, "emb row H2D");
    if (direct_f32) {
      glue::broadcast_row(static_cast<const float*>(row_raw), stacks_[t], g_.hc_streams, hidden,
                          nullptr);
    } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
      if (h.dtype == DType::BF16) {
        glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(row_raw), row_f32, hidden,
                               nullptr);
      } else {
        glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_raw), row_f32, hidden,
                              nullptr);
      }
      glue::broadcast_row(row_f32, stacks_[t], g_.hc_streams, hidden, nullptr);
    } else {
      kernels::dequant_row(row_raw, h.dtype, static_cast<std::int64_t>(hidden), row_f32, nullptr);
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
    w.qrep = lalloc(static_cast<std::size_t>(v_heads) * g_.gdn_hd_k, "gdn_qrep");
    w.krep = lalloc(static_cast<std::size_t>(v_heads) * g_.gdn_hd_k, "gdn_krep");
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

// ---- 层状态（GDN conv/ssm；FullAttn KV/indexer KV）----

void FastForward::prepare_state(std::uint32_t l, bool full) {
  if (full) {
    const std::uint64_t kv_dim = g_.kv_dim;
    sd_.keys = lalloc(static_cast<std::size_t>(max_pos_) * kv_dim, "full_keys");
    sd_.values = lalloc(static_cast<std::size_t>(max_pos_) * kv_dim, "full_values");
    const std::size_t n = static_cast<std::size_t>(pos_base_) * kv_dim;
    GpuModelState::FullSlot& fs = st_.full[l];
    if (fs.keys.size() != n || fs.values.size() != n) {
      throw Error(Error::Code::Contract, "gpu_model: full-attn KV cache size mismatch",
                  "layer=" + std::to_string(l) + " keys=" + std::to_string(fs.keys.size()) +
                      " values=" + std::to_string(fs.values.size()) +
                      " expected=" + std::to_string(n));
    }
    if (n > 0) {
      h2d(sd_.keys, fs.keys.data(), n * sizeof(float), "kv keys H2D");
      h2d(sd_.values, fs.values.data(), n * sizeof(float), "kv values H2D");
    }
    if (g_.indexer) {
      const std::size_t ni = static_cast<std::size_t>(pos_base_) * g_.idx_dim;
      sd_.indexer_keys =
          lalloc(static_cast<std::size_t>(max_pos_) * g_.idx_dim, "full_indexer_keys");
      if (fs.indexer_keys.size() != ni) {
        throw Error(Error::Code::Contract, "gpu_model: full-attn indexer KV cache size mismatch",
                    "layer=" + std::to_string(l) + " got=" +
                        std::to_string(fs.indexer_keys.size()) +
                        " expected=" + std::to_string(ni));
      }
      if (ni > 0) {
        h2d(sd_.indexer_keys, fs.indexer_keys.data(), ni * sizeof(float), "indexer keys H2D");
      }
    }
  } else {
    const std::size_t nh = static_cast<std::size_t>(g_.conv_k - 1) * g_.conv_ch;
    const std::size_t ns =
        static_cast<std::size_t>(g_.gdn_v_heads) * g_.gdn_hd_v * g_.gdn_hd_k;
    sd_.conv_hist = lalloc(nh, "gdn_conv_hist");
    sd_.ssm = lalloc(ns, "gdn_ssm");
    GpuModelState::GdnSlot& gs = st_.gdn[l];
    if (gs.conv_hist.size() == nh) {
      h2d(sd_.conv_hist, gs.conv_hist.data(), nh * sizeof(float), "gdn conv_hist H2D");
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.conv_hist, static_cast<std::int64_t>(nh));
    } else {
      throw Error(Error::Code::Contract, "gpu_model: GDN conv_hist size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.conv_hist.size()) +
                      " expected=" + std::to_string(nh));
    }
    if (gs.ssm.size() == ns) {
      h2d(sd_.ssm, gs.ssm.data(), ns * sizeof(float), "gdn ssm H2D");
    } else if (pos_base_ == 0) {
      glue::zero_fill(sd_.ssm, static_cast<std::int64_t>(ns));
    } else {
      throw Error(Error::Code::Contract, "gpu_model: GDN ssm size mismatch",
                  "layer=" + std::to_string(l) + " got=" + std::to_string(gs.ssm.size()) +
                      " expected=" + std::to_string(ns));
    }
  }
}

void FastForward::writeback_state(std::uint32_t l, bool full) {
  if (full) {
    GpuModelState::FullSlot& fs = st_.full[l];
    const std::size_t n = static_cast<std::size_t>(max_pos_) * g_.kv_dim;
    fs.keys.assign(n, 0.0f);
    fs.values.assign(n, 0.0f);
    ck(cudaMemcpyAsync(fs.keys.data(), sd_.keys, n * sizeof(float), cudaMemcpyDeviceToHost, 0),
       "kv keys D2H");
    ck(cudaMemcpyAsync(fs.values.data(), sd_.values, n * sizeof(float), cudaMemcpyDeviceToHost, 0),
       "kv values D2H");
    if (g_.indexer) {
      const std::size_t ni = static_cast<std::size_t>(max_pos_) * g_.idx_dim;
      fs.indexer_keys.assign(ni, 0.0f);
      ck(cudaMemcpyAsync(fs.indexer_keys.data(), sd_.indexer_keys, ni * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "indexer keys D2H");
    } else {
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
       "gdn conv_hist D2H");
    ck(cudaMemcpyAsync(gs.ssm.data(), sd_.ssm, ns * sizeof(float), cudaMemcpyDeviceToHost, 0),
       "gdn ssm D2H");
  }
}

// ---- 单层 mixer / MOE 步骤 ----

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
  gemv_dev(w.qkvz, xn, w.qkvz_out);
  // conv1d（device 驻留 history）：y[c] = silu(b + Σ_j w[c,j] * hist/cur[c])。
  glue::gdn_conv1d_silu(w.qkvz_out, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K, w.conv_out,
                        nullptr);
  glue::gdn_hist_shift(sd_.conv_hist, w.qkvz_out, conv_ch, K, nullptr);
  gemv_dev(w.beta_alpha, xn, w.ba);
  kernels::gpu_gdn_gate(w.ba, w.a_log, w.dt_bias, v_heads, w.alpha, w.beta, nullptr);
  // q/k 每头 L2 norm（conv_out 前 kd 为 q、接 kd 为 k）：CPU 参考对每个 v-head 用 hk=hv/group
  // 重复同一 k-head 的归一化，结果等价于对 k_heads 各算一次。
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

void FastForward::full_attn_step(std::uint32_t pos, const float* xn, float* out) {
  FullW& w = full_;
  const std::uint64_t kv_dim = g_.kv_dim;
  const std::uint32_t n_heads = g_.n_heads;
  const std::uint32_t n_kv_heads = g_.n_kv_heads;
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t n_pos = pos + 1;
  const std::int64_t ipos = static_cast<std::int64_t>(pos);

  gemv_dev(w.attn_q, xn, w.qgate);
  // K：投影直接落到 KV cache 当前槽 → rmsnorm + partial RoPE（原地，均安全）。
  float* k_slot = sd_.keys + static_cast<std::size_t>(pos) * kv_dim;
  gemv_dev(w.attn_k, xn, k_slot);
  kernels::gpu_rmsnorm(k_slot, w.k_norm, n_kv_heads, hd, g_.eps, k_slot, nullptr);
  kernels::gpu_rope_partial_neox(nullptr, k_slot, 0, n_kv_heads, hd, g_.rotary_dim, g_.rope_theta,
                                 ipos, nullptr);
  // V：投影直接落到 KV cache 当前槽（不归一无旋转）。
  gemv_dev(w.attn_v, xn, sd_.values + static_cast<std::size_t>(pos) * kv_dim);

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
    ck(cudaMemcpyAsync(w.h_picked.data(), w.qsa_picked, n_blocks * sizeof(int),
                       cudaMemcpyDeviceToHost, 0),
       "qsa picked D2H");
    ck(cudaMemcpyAsync(w.h_count.data(), w.qsa_count, sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                       0),
       "qsa count D2H");
    ck(cudaStreamSynchronize(0), "qsa mask sync");
    for (std::uint32_t i = 0; i < n_pos; ++i) w.h_mask[i] = 0;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
      if (!w.h_picked[b]) continue;
      const std::uint32_t begin = b * compress;
      const std::uint32_t end = std::min((b + 1) * compress, n_pos);
      for (std::uint32_t q = begin; q < end; ++q) w.h_mask[q] = 1;
    }
    h2d(w.pos_mask, w.h_mask.data(), n_pos, "pos_mask H2D");
    dmask = w.pos_mask;
  }
  kernels::gpu_full_attn(w.q_buf, sd_.keys, sd_.values, n_pos, n_heads, n_kv_heads, hd, w.attn_out,
                         w.gate_buf, w.y, dmask, nullptr);
  gemv_dev(w.attn_o, w.y, out);
}

void FastForward::moe_step(const float* xn, float* out) {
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

  glue::zero_fill(out, hidden);
  for (std::uint32_t i = 0; i < top_k; ++i) {
    const std::int32_t e = m.h_expert[i];
    if (e < 0) continue;  // kernel 未写出的槽位
    const std::uint64_t ue = static_cast<std::uint64_t>(e);
    if (ue >= md.n_experts) {
      throw Error(Error::Code::Contract, "gpu_model: moe route expert out of range",
                  std::to_string(e));
    }
    const void* dg = expert_slice(m.gate_exps, ue, m.cache_gate, "exp_gate");
    const void* du = expert_slice(m.up_exps, ue, m.cache_up, "exp_up");
    const void* dd = expert_slice(m.down_exps, ue, m.cache_down, "exp_down");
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
    glue::silu_mul(m.sg, m.su, m.sp, m.sw, nullptr);
    gemv_dev(m.s_down, m.sp, m.sh);
    glue::add_scaled_dev(out, m.sh, m.sgate, hidden, nullptr);
  }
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

  // ---- 本层 HC 权重（up/down 的 Q8_0 在 device 上 dequant_row 成 F32 给 gpu_hc_read）----
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t streams = g_.hc_streams;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, lpool_,
                                   "hc_attn_norm.weight", true);
  DevWeight up_a_w = load_weight(layer_hc_name(prefix, "attn", "up"), width, lowrank, lpool_,
                                 "hc_attn_up.weight");
  DevWeight di_a_w = load_weight(layer_hc_name(prefix, "attn", "down_inject"), lowrank + streams,
                                 width, lpool_, "hc_attn_down_inject.weight");
  const float* up_a = ensure_f32(up_a_w, lpool_, "hc_attn_up.weight");
  const float* di_a = ensure_f32(di_a_w, lpool_, "hc_attn_down_inject.weight");
  const float* inj_a = di_a + static_cast<std::size_t>(lowrank) * width;

  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, lpool_,
                                   "hc_ffn_norm.weight", true);
  DevWeight up_f_w = load_weight(layer_hc_name(prefix, "ffn", "up"), width, lowrank, lpool_,
                                 "hc_ffn_up.weight");
  DevWeight di_f_w = load_weight(layer_hc_name(prefix, "ffn", "down_inject"), lowrank + streams,
                                 width, lpool_, "hc_ffn_down_inject.weight");
  const float* up_f = ensure_f32(up_f_w, lpool_, "hc_ffn_up.weight");
  const float* di_f = ensure_f32(di_f_w, lpool_, "hc_ffn_down_inject.weight");
  const float* inj_f = di_f + static_cast<std::size_t>(lowrank) * width;

  load_mixer(l, cur_full_, prefix);
  if (!g_.layer_moe[l]) {
    throw Error(Error::Code::Contract, "gpu_model: dense FFN not wired on GPU path",
                "layer=" + std::to_string(l));
  }
  load_moe(l);
  prepare_state(l, cur_full_);
  lpool_peak_ = std::max(lpool_peak_, lpool_.total_bytes());
  bd_split(bd_load);

  for (std::size_t t = 0; t < ntok_; ++t) {
    const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
    float* stack = stacks_[t];
    kernels::gpu_hc_read_with_scratch(stack, nm_a, up_a, di_a, inj_a, streams, hidden, lowrank,
                                      1.0f, g_.eps, mixed_, xn_, lo_, gate_, inject_, nullptr);
    bd_split(bd_hc);
    if (cur_full_) {
      full_attn_step(pos, mixed_, mixer_out_);
    } else {
      gdn_step(mixed_, mixer_out_);
    }
    bd_split(bd_mixer);
    kernels::gpu_hc_write(stack, mixer_out_, inject_, streams, hidden, nullptr);
    kernels::gpu_hc_read_with_scratch(stack, nm_f, up_f, di_f, inj_f, streams, hidden, lowrank,
                                      1.0f, g_.eps, mixed_, xn_, lo_, gate_, inject_, nullptr);
    bd_split(bd_hc);
    moe_step(mixed_, ffn_out_);
    bd_split(bd_moe);
    kernels::gpu_hc_write(stack, ffn_out_, inject_, streams, hidden, nullptr);
    bd_split(bd_hc);
    ++cur_ntok_;
  }
  writeback_state(l, cur_full_);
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
  const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
  DevWeight up_w =
      load_weight(final_hc_name(final_norm_name, "up"), width, lowrank, ppool_, "output_hc_up.weight");
  DevWeight down_w = load_weight(final_hc_name(final_norm_name, "down"), lowrank, width, ppool_,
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
       "final hidden D2H");
  }
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    DevWeight lm = load_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
    float* d_logits =
        static_cast<float*>(ppool_.alloc(static_cast<std::size_t>(g_.vocab) * sizeof(float), "logits"));
    gemv_dev(lm, finals_[ntok_ - 1], d_logits);
    logits_->assign(g_.vocab, 0.0f);
    ck(cudaMemcpyAsync(logits_->data(), d_logits,
                       static_cast<std::size_t>(g_.vocab) * sizeof(float), cudaMemcpyDeviceToHost,
                       0),
       "logits D2H");
  }
  ck(cudaStreamSynchronize(0), "gpu_model: final sync");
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
  init_embedding();
  run_t0_ = Clock::now();
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) run_layer(l);
  st_.position += static_cast<std::uint32_t>(ntok_);
  const Clock::time_point t_final = Clock::now();
  finish();
  if (stats_) {
    std::fprintf(stderr,
                 "[gpu-model-fast] layers=%u tokens=%zu bytes_uploaded=%.1f MB expert_slices=%zu "
                 "route_syncs=%zu lpool_peak=%.1f MB ppool=%.1f MB layers_wall=%.1f ms final_wall=%.1f ms\n",
                 g_.n_layers, ntok_, static_cast<double>(bytes_uploaded_) / 1048576.0,
                 expert_slices_, route_syncs_, static_cast<double>(lpool_peak_) / 1048576.0,
                 static_cast<double>(ppool_bytes_) / 1048576.0,
                 std::chrono::duration<double, std::milli>(t_final - run_t0_).count(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t_final).count());
    std::fflush(stderr);
  }
}

}  // namespace

void gpu_forward_hc_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                         const std::vector<int>& tokens, GpuModelState& st,
                         std::vector<float>* last_hidden, std::vector<float>* logits) {
  std::unique_ptr<WeightSource> src;
  if (const auto* gwt = dynamic_cast<const GgufWeightTable*>(&w)) {
    src = std::make_unique<GgufWeightSource>(*gwt);
  } else {
    src = std::make_unique<TableWeightSource>(w);
  }
  FastForward ff(g, p, *src, tokens, st, last_hidden, logits);
  try {
    ff.run();
  } catch (...) {
    cudaStreamSynchronize(0);
    throw;
  }
}

}  // namespace pt10::model
