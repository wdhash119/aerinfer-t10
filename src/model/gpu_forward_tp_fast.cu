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
#include "kv_quant_gpu.cuh"
#include "vision_inject.hpp"

#include <cuda_fp16.h>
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

#include "full_attn_batch.hpp"
#include "geom.hpp"
#include "gpu_glue.hpp"
#include "gpu_model.hpp"
#include "gpu_ops.hpp"
#include "gpu_ple.hpp"
#include "gpu_prefill_batch.hpp"
#include "kernels.hpp"
#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/types.hpp"
#include "../parallel/exchange_internal.hpp"
#include "real_weights.hpp"
#include "tp_forward.hpp"

namespace pt10::model {
namespace {

// M14-3：RowSplit lm_head 本地 Top-K / Argmax 设备端归约核（单 block 256 线程，支持 K=1..64）。
// 按 (val, -gid) 严格全序（同分取更小全局 token id，与 sample_token 贪心口径逐位一致）
// 迭代提取前 K 个局部候选，打包为 [val0, bits(gid0), val1, bits(gid1), ...]，末尾 0 填充至
// n_pair_floats（4 的倍数，16B 对齐以适配 tp_allgather_rows）。
__global__ void k_local_topk_f32(const float* __restrict__ x, std::uint32_t n,
                                 std::uint32_t row_base, int k_want, int n_pair_floats,
                                 float* __restrict__ out) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  __shared__ float sv[kWarps];
  __shared__ std::uint32_t sid[kWarps];
  __shared__ float s_prev_v;
  __shared__ std::uint32_t s_prev_id;

  if (tid == 0) {
    s_prev_v = 0.0f;
    s_prev_id = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int k = 0; k < k_want; ++k) {
    const float pv = s_prev_v;
    const std::uint32_t pid = s_prev_id;
    float bv = -INFINITY;
    std::uint32_t bid = 0xFFFFFFFFu;
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kThreads) {
      const float v = x[i];
      if (isnan(v)) continue;
      const std::uint32_t gid = row_base + i;
      if (k > 0) {
        if (pid == 0xFFFFFFFFu) continue;
        if (!(v < pv || (v == pv && gid > pid))) continue;
      }
      if (bid == 0xFFFFFFFFu || v > bv || (v == bv && gid < bid)) {
        bv = v;
        bid = gid;
      }
    }
    // warp 内归约
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const std::uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
      if (oid != 0xFFFFFFFFu &&
          (bid == 0xFFFFFFFFu || ov > bv || (ov == bv && oid < bid))) {
        bv = ov;
        bid = oid;
      }
    }
    if (lane == 0) {
      sv[wid] = bv;
      sid[wid] = bid;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = -INFINITY;
      std::uint32_t fbid = 0xFFFFFFFFu;
      for (int w = 0; w < kWarps; ++w) {
        const float ov = sv[w];
        const std::uint32_t oid = sid[w];
        if (oid != 0xFFFFFFFFu &&
            (fbid == 0xFFFFFFFFu || ov > fbv || (ov == fbv && oid < fbid))) {
          fbv = ov;
          fbid = oid;
        }
      }
      out[2 * k + 0] = fbv;
      out[2 * k + 1] = __uint_as_float(fbid);
      s_prev_v = fbv;
      s_prev_id = fbid;
    }
    __syncthreads();
  }
  for (int i = 2 * k_want + tid; i < n_pair_floats; i += kThreads) {
    out[i] = 0.0f;
  }
}

int parse_tp_lmhead_topk() {
  if (const char* e = std::getenv("PT10_GPU_TP_LMHEAD_TOPK")) {
    if (e[0] != '\0') {
      const long v = std::strtol(e, nullptr, 10);
      if (v >= 1) return static_cast<int>(v > 64 ? 64 : v);
      return 0;
    }
  }
  if (const char* e = std::getenv("PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX")) {
    if (e[0] == '1' && e[1] == '\0') return 1;
  }
  return 0;
}

inline bool parse_tp_graph_enabled() {
  const char* e = std::getenv("PT10_GPU_TP_GRAPH");
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

inline bool parse_prefill_comm_overlap() {
  const char* e = std::getenv("PT10_PREFILL_COMM_OVERLAP");
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

struct TpPrefillOverlapCtx {
  cudaStream_t comm_stream = nullptr;
  cudaEvent_t ev_comp[8] = {};
  cudaEvent_t ev_done = nullptr;
  void ensure() {
    if (comm_stream != nullptr) return;
    if (cudaError_t e = cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking);
        e != cudaSuccess) {
      throw Error(Error::Code::Internal, "tp prefill overlap comm_stream create",
                  cudaGetErrorString(e));
    }
    for (int i = 0; i < 8; ++i) {
      if (cudaError_t e = cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming);
          e != cudaSuccess) {
        throw Error(Error::Code::Internal, "tp prefill overlap ev_comp create",
                    cudaGetErrorString(e));
      }
    }
    if (cudaError_t e = cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming);
        e != cudaSuccess) {
      throw Error(Error::Code::Internal, "tp prefill overlap ev_done create",
                  cudaGetErrorString(e));
    }
  }
};

inline TpPrefillOverlapCtx& tp_prefill_overlap_ctx() {
  static TpPrefillOverlapCtx* ctx = new TpPrefillOverlapCtx();
  return *ctx;
}

struct CommStreamGuard {
  void* prev = nullptr;
  explicit CommStreamGuard(cudaStream_t s) : prev(parallel::detail::get_comm_stream()) {
    parallel::detail::set_comm_stream(static_cast<void*>(s));
  }
  ~CommStreamGuard() { parallel::detail::set_comm_stream(prev); }
};

// M15: 融合写入当前 token K/V 到 kv_keys/kv_values[pos] 并按 GQA 映射展开到 rep_keys/rep_values[pos]，
// 位置由设备标量 *d_pos 给出，供 CUDA Graph 回放。
__global__ void scatter_expand_kv_dpos_kernel(
    const float* __restrict__ k_cur, const float* __restrict__ v_cur,
    float* __restrict__ kv_keys, float* __restrict__ kv_values,
    float* __restrict__ rep_keys, float* __restrict__ rep_values,
    const std::int32_t* __restrict__ d_pos, int heads_local, int head_dim,
    int kv_local_dim, int gqa, int q_head_base, int kv_head_base) {
  const int pos = *d_pos;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid < kv_local_dim) {
    const std::size_t kv_off = static_cast<std::size_t>(pos) * kv_local_dim + tid;
    kv_keys[kv_off] = k_cur[tid];
    kv_values[kv_off] = v_cur[tid];
  }
  const int rep_dim = heads_local * head_dim;
  if (tid < rep_dim) {
    const int hl = tid / head_dim;
    const int d = tid % head_dim;
    const int kh_local = (q_head_base + hl) / gqa - kv_head_base;
    const int src = kh_local * head_dim + d;
    const std::size_t rep_off = static_cast<std::size_t>(pos) * rep_dim + tid;
    rep_keys[rep_off] = k_cur[src];
    rep_values[rep_off] = v_cur[src];
  }
}

__global__ void scatter_vec_dpos_kernel(const float* __restrict__ src,
                                        float* __restrict__ dst_table,
                                        const std::int32_t* __restrict__ d_pos,
                                        int dim) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid < dim) {
    const int pos = *d_pos;
    dst_table[static_cast<std::size_t>(pos) * dim + tid] = src[tid];
  }
}

// M16: MTP eh_proj 融合展开：dst[c, d] = stream_proj[c, d] + tok_proj[d]
__global__ void k_mtp_expand_stack(const float* __restrict__ stream_proj,
                                   const float* __restrict__ tok_proj,
                                   float* __restrict__ dst,
                                   int streams, int hidden) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = streams * hidden;
  if (idx >= total) return;
  const int d = idx % hidden;
  dst[idx] = stream_proj[idx] + tok_proj[d];
}

inline bool qwen4_gguf_align_enabled() {
  const char* e = std::getenv("PT10_QWEN4_GGUF_ALIGN");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline float parse_hc_offset() {
  const char* e = std::getenv("PT10_HC_OFFSET");
  if (e != nullptr && e[0] != '\0') return std::strtof(e, nullptr);
  return qwen4_gguf_align_enabled() ? 0.0f : 1.0f;
}

inline float parse_mtp_hc_offset() {
  const char* e = std::getenv("PT10_GPU_TP_MTP_HC_OFFSET");
  if (e == nullptr || e[0] == '\0') return parse_hc_offset();
  return std::strtof(e, nullptr);
}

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

  void release() {
    for (Chunk& c : chunks_) {
      if (c.ptr != nullptr) cudaFree(c.ptr);
      c.ptr = nullptr;
    }
    chunks_.clear();
    cur_ = 0;
  }

 private:
  struct Chunk {
    void* ptr;
    std::size_t size;
    std::size_t used;
  };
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

void gemv_dev(const DevWeight& w, const float* x, float* y, void* stream = nullptr) {
  if (w.raw != nullptr) {
    kernels::gemv_quant(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                        static_cast<std::int64_t>(w.cols), x, y, stream);
  } else if (w.f32 != nullptr) {
    kernels::gemv_f32(w.f32, x, static_cast<std::int64_t>(w.rows),
                      static_cast<std::int64_t>(w.cols), y, stream);
  } else {
    throw Error(Error::Code::Internal, "gpu_model tp: gemv on empty device weight");
  }
}

// M13-TrackB（T-25，worker-trackb）：TP 预填批处理 Q8_0 GEMM 的 sm_75 IMMA 分发（opt-in
// PT10_TC_GEMM=1，默认关；有损路径）。仅改 gemv_multi_dev 分发，不动消/路由/StateCache/批核
// 控制流；暂存按当前 device 惰性分配。TP decode（m=1）不启用，保持 Track A。
bool g_tp_tc_on = false;
bool g_tp_tc_dual = true;
struct TpTrackBBuf {
  void* p = nullptr;
  std::size_t cap = 0;
  int dev = -1;
};
TpTrackBBuf g_tp_tc_xq;
constexpr std::int64_t kTpTrackBTcMinM = 128;

void* tp_trackb_tc_buf(std::size_t bytes) {
  int dev = 0;
  ck(cudaGetDevice(&dev), "tp trackb tc dev");
  TpTrackBBuf& b = g_tp_tc_xq;
  if (b.p != nullptr && (b.dev != dev || b.cap < bytes)) {
    cudaFree(b.p);
    b.p = nullptr;
    b.cap = 0;
    b.dev = -1;
  }
  if (b.p == nullptr) {
    const std::size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    ck(cudaMalloc(&b.p, alloc_bytes), "tp trackb tc xq");
    b.cap = alloc_bytes;
    b.dev = dev;
  }
  return b.p;
}

enum class PrefillCublasMode { Off, Fp32, Fp16 };

PrefillCublasMode parse_prefill_cublas_mode() {
  const char* e = std::getenv("PT10_PREFILL_CUBLAS");
  if (e == nullptr || e[0] == '\0' || std::strcmp(e, "1") == 0 || std::strcmp(e, "fp32") == 0) {
    return PrefillCublasMode::Fp32;
  }
  if (std::strcmp(e, "fp16") == 0) return PrefillCublasMode::Fp16;
  return PrefillCublasMode::Off;
}

bool parse_moe_fp16_down() {
  const char* e = std::getenv("PT10_MOE_FP16_DOWN");
  if (e == nullptr || e[0] == '\0') return true;
  return std::strcmp(e, "0") != 0;
}

// M8-3：多 token 批量 gemv（X[m,cols] 行主 → Y[m,rows] 行主，M8-1 批量内核；M18-1 m>=32 走 cuBLAS）。
void gemv_multi_dev(const DevWeight& w, const float* x, std::int64_t m, float* y,
                    cudaStream_t stream = nullptr) {
  if (g_tp_tc_on && w.raw != nullptr && w.dtype == DType::Q8_0 && m >= kTpTrackBTcMinM &&
      w.rows > 0 && w.cols > 0 && w.cols % 32 == 0) {
    if (g_tp_tc_dual) {
      const std::size_t need =
          kernels::tc_q8_gemm_xq_bytes_dual(static_cast<std::int64_t>(w.cols), m);
      void* buf = tp_trackb_tc_buf(need);
      kernels::tc_q8_gemm_q8_0_dual(w.raw, static_cast<std::int64_t>(w.rows),
                                    static_cast<std::int64_t>(w.cols), x, buf, m, y, stream);
    } else {
      const std::size_t need = kernels::tc_q8_gemm_xq_bytes(static_cast<std::int64_t>(w.cols), m);
      void* buf = tp_trackb_tc_buf(need);
      kernels::tc_q8_gemm_q8_0(w.raw, static_cast<std::int64_t>(w.rows),
                               static_cast<std::int64_t>(w.cols), x, buf, m, y, stream);
    }
    return;
  }
  const PrefillCublasMode cublas_mode = parse_prefill_cublas_mode();
  if (cublas_mode != PrefillCublasMode::Off && m >= 32 && w.rows > 0 && w.cols > 0) {
    const bool use_fp16 = (cublas_mode == PrefillCublasMode::Fp16);
    if (w.f32 != nullptr) {
      prefill::cublas_gemm_nt(w.f32, static_cast<std::int64_t>(w.rows),
                              static_cast<std::int64_t>(w.cols), x, m, y, use_fp16, stream);
      return;
    }
    if (w.raw != nullptr && kernels::gemv_block_bytes(w.dtype) > 0) {
      const std::size_t n_elems =
          static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols);
      if (use_fp16) {
        void* w_f16 = prefill::cublas_f16_scratch(n_elems);
        kernels::dequant_row_f16(w.raw, w.dtype, static_cast<std::int64_t>(n_elems), w_f16, stream);
        prefill::cublas_gemm_nt_wf16(w_f16, static_cast<std::int64_t>(w.rows),
                                     static_cast<std::int64_t>(w.cols), x, m, y, stream);
      } else {
        float* w_tmp = prefill::cublas_f32_scratch(n_elems);
        kernels::dequant_row(w.raw, w.dtype, static_cast<std::int64_t>(n_elems), w_tmp, stream);
        prefill::cublas_gemm_nt(w_tmp, static_cast<std::int64_t>(w.rows),
                                static_cast<std::int64_t>(w.cols), x, m, y, false, stream);
      }
      return;
    }
  }
  if (w.raw != nullptr) {
    kernels::gpu_gemv_quant_multi(w.raw, w.dtype, static_cast<std::int64_t>(w.rows),
                                  static_cast<std::int64_t>(w.cols), x, m, y, stream);
  } else if (w.f32 != nullptr) {
    kernels::gpu_gemv_f32_multi(w.f32, static_cast<std::int64_t>(w.rows),
                                static_cast<std::int64_t>(w.cols), x, m, y, stream);
  } else {
    throw Error(Error::Code::Internal, "gpu_model tp: gemv_multi on empty device weight");
  }
}

// M28：输入已预转为 FP16（x_f16）时的多投影共享入口（跳过重复 f32_to_f16）。
void gemv_multi_dev_xf16(const DevWeight& w, const void* x_f16, const float* x_f32, std::int64_t m,
                         float* y, cudaStream_t stream = nullptr) {
  if (x_f16 != nullptr && m >= 32 && w.rows > 0 && w.cols > 0 &&
      !(g_tp_tc_on && w.raw != nullptr && w.dtype == DType::Q8_0 && m >= kTpTrackBTcMinM &&
        w.cols % 32 == 0)) {
    if (w.f32 != nullptr) {
      prefill::cublas_gemm_nt_wf32_xf16(w.f32, static_cast<std::int64_t>(w.rows),
                                        static_cast<std::int64_t>(w.cols), x_f16, m, y, stream);
      return;
    }
    if (w.raw != nullptr && kernels::gemv_block_bytes(w.dtype) > 0) {
      const std::size_t n_elems =
          static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols);
      void* w_f16 = prefill::cublas_f16_scratch(n_elems);
      kernels::dequant_row_f16(w.raw, w.dtype, static_cast<std::int64_t>(n_elems), w_f16, stream);
      prefill::cublas_gemm_nt_wf16_xf16(w_f16, static_cast<std::int64_t>(w.rows),
                                        static_cast<std::int64_t>(w.cols), x_f16, m, y, stream);
      return;
    }
  }
  gemv_multi_dev(w, x_f32, m, y, stream);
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

// ---------------------------------------------------------------------------
// M12-2（T-20）TP 路由专家切片跨调用 VRAM 缓存。
//
// 背景：TP 路径的路由专家切片此前只存在于调用内 lpool_（按层 reset），每 token/次前向都
// 重新 H2D（TP4 decode ~150 MB/tok、TP2 ~302 MB/tok）。本缓存与 TpWeightCache 分开管理
// （预算独立 env PT10_GPU_TP_EXPERT_CACHE_MB），把按 owned 专家切出的原始权重字节常驻
// VRAM：命中时直接把设备指针交给现有 gemv_quant/gemv_f32（不改算术/布局/流序，故逐位
// 等价）；未命中上传进缓存；预算不足按 LRU 驱逐整条目，仍不足则回退旧 lpool_ 上传。
//
// 约定：
//   * PT10_GPU_TP_EXPERT_CACHE_MB：MiB（可小数）；未设/0/非法=禁用（旧路径逐字节不变）；
//     默认禁用保持安全不回归。
//   * 键含 dev|基表对象(&w_)|host 切片基址|张量名哈希|专家号|dtype|几何(rows_per_expert,
//     cols,row_bytes)|内容抽样摘要（32×8 B = 256 B，覆盖整个切片）；换表/改内容/换几何/
//     换设备/换 rank 全部 miss，不发生跨模型脏读。
//   * slab ≤64 MiB、256 B 对齐；slab 内空闲区间首适配 + 相邻合并；条目从 LRU 尾驱逐；
//     当前 epoch（一次 forward run）用到的条目不可被驱逐，跨调用前一次 run 结尾已在
//     stream 0 同步，故跨 epoch 驱逐/释放安全。
//   * 启动前守卫：预算 > 设备总显存 → InvalidArgument（明确报错）；预算内 cudaMalloc
//     失败/无可驱逐条目 → 安全回退旧 lpool_ 路径并计入 fallbacks。
constexpr std::size_t kTpExpertSlabMaxBytes = 64ull << 20;  // 64 MiB

inline std::size_t tp_expert_cache_budget_bytes() {
  const char* e = std::getenv("PT10_GPU_TP_EXPERT_CACHE_MB");
  if (e == nullptr || e[0] == '\0') return 0;
  char* end = nullptr;
  const double mb = std::strtod(e, &end);
  if (end == e || !std::isfinite(mb) || mb <= 0.0) return 0;
  const double capped = std::min(mb, 1.0e9);
  return static_cast<std::size_t>(capped * 1048576.0);
}

/// 专家切片内容抽样摘要（≤256 B 全量；否则等距 32×8 B），用于键/防换表脏读。
inline std::uint64_t tp_host_slice_digest(const void* data, std::size_t n_bytes) {
  std::uint64_t h = 1469598103934665603ull ^
                    (static_cast<std::uint64_t>(n_bytes) * 1099511628211ull);
  if (data == nullptr || n_bytes == 0) return h;
  const unsigned char* p = static_cast<const unsigned char*>(data);
  std::uint64_t x = 0;
  if (n_bytes <= 256) {
    std::size_t off = 0;
    for (; off + 8 <= n_bytes; off += 8) {
      std::memcpy(&x, p + off, 8);
      h = (h ^ x) * 1099511628211ull;
    }
    for (; off < n_bytes; ++off) h = (h ^ p[off]) * 1099511628211ull;
    return h;
  }
  constexpr std::size_t kChunk = 8;
  constexpr std::size_t kSamples = 32;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const std::size_t off = (n_bytes - kChunk) * i / (kSamples - 1);
    std::memcpy(&x, p + off, kChunk);
    h = (h ^ x) * 1099511628211ull;
  }
  return h;
}

struct TpExpertKey {
  std::uint64_t table = 0;          ///< &w_（基表对象身份）
  std::uint64_t data = 0;           ///< 专家栈 host 基址（raw_view 指针）
  std::uint64_t name_hash = 0;      ///< 张量名 FNV1a
  std::uint64_t digest = 0;         ///< 切片内容抽样摘要
  std::uint64_t expert = 0;
  std::uint64_t rows_per_expert = 0;
  std::uint64_t cols = 0;
  std::uint64_t row_bytes = 0;
  std::uint32_t dtype = 0;
  std::int32_t dev = -1;
  bool operator==(const TpExpertKey& o) const noexcept {
    return table == o.table && data == o.data && name_hash == o.name_hash &&
           digest == o.digest && expert == o.expert &&
           rows_per_expert == o.rows_per_expert && cols == o.cols &&
           row_bytes == o.row_bytes && dtype == o.dtype && dev == o.dev;
  }
};

struct TpExpertKeyHash {
  std::size_t operator()(const TpExpertKey& k) const noexcept {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](std::uint64_t v) {
      h ^= v;
      h *= 1099511628211ull;
      h ^= h >> 29;
    };
    mix(k.table);
    mix(k.data);
    mix(k.name_hash);
    mix(k.digest);
    mix(k.expert);
    mix(k.rows_per_expert);
    mix(k.cols);
    mix(k.row_bytes);
    mix(k.dtype);
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.dev)));
    return static_cast<std::size_t>(h);
  }
};

struct TpExpertSlab {
  void* ptr = nullptr;
  std::size_t capacity = 0;
  int device = -1;
  std::size_t live_entries = 0;
  /// 空闲区间按 offset 升序、互不相邻（释放时合并）。
  std::vector<std::pair<std::size_t, std::size_t>> free_ranges;
};

struct TpExpertEntry {
  TpExpertKey key;
  TpExpertSlab* slab = nullptr;
  std::size_t offset = 0;
  std::size_t bytes = 0;
  std::size_t aligned = 0;
  std::uint64_t last_epoch = 0;
  bool pinned = false;  ///< M13-P0：device-route 指针表引用，禁止驱逐
};

struct TpExpertCache {
  std::recursive_mutex mu;
  int device = -1;
  std::list<TpExpertSlab> slabs;
  /// LRU：front=最近使用。
  std::list<TpExpertEntry> lru;
  std::unordered_map<TpExpertKey, std::list<TpExpertEntry>::iterator, TpExpertKeyHash> index;
  std::size_t slab_bytes = 0;
  std::size_t entry_bytes = 0;
  std::uint64_t epoch = 0;
  std::uint64_t hits = 0, misses = 0, bytes_saved = 0;
  std::uint64_t evictions = 0, evicted_bytes = 0;
  std::uint64_t fallbacks = 0, fallback_bytes = 0;
};

inline TpExpertCache& tp_expert_cache() {
  static TpExpertCache* c = new TpExpertCache();
  return *c;
}

inline void tp_expert_slab_free_locked(TpExpertCache& c, std::list<TpExpertSlab>::iterator sit,
                                       int cur_dev) {
  TpExpertSlab& s = *sit;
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

inline bool tp_expert_slab_take(TpExpertSlab& s, std::size_t aligned, std::size_t* off) {
  for (auto it = s.free_ranges.begin(); it != s.free_ranges.end(); ++it) {
    if (it->second < aligned) continue;
    *off = it->first;
    if (it->second == aligned) {
      s.free_ranges.erase(it);
    } else {
      it->first += aligned;
      it->second -= aligned;
    }
    return true;
  }
  return false;
}

inline void tp_expert_slab_give(TpExpertSlab& s, std::size_t off, std::size_t aligned) {
  auto it = s.free_ranges.begin();
  while (it != s.free_ranges.end() && it->first < off) ++it;
  it = s.free_ranges.insert(it, {off, aligned});
  if (it != s.free_ranges.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second == it->first) {
      prev->second += it->second;
      it = s.free_ranges.erase(it);
      it = prev;
    }
  }
  auto next = std::next(it);
  if (next != s.free_ranges.end() && it->first + it->second == next->first) {
    it->second += next->second;
    s.free_ranges.erase(next);
  }
}

inline void tp_expert_cache_sync_device_locked(TpExpertCache& c, int dev) {
  if (c.device == dev) return;
  const int cur = tp_current_cuda_device();
  while (!c.slabs.empty()) tp_expert_slab_free_locked(c, c.slabs.begin(), cur);
  c.lru.clear();
  c.index.clear();
  c.slab_bytes = 0;
  c.entry_bytes = 0;
  c.device = dev;
}

inline void tp_expert_release_slot_locked(TpExpertCache& c, TpExpertSlab* s, std::size_t off,
                                          std::size_t aligned) {
  if (s == nullptr) return;
  tp_expert_slab_give(*s, off, aligned);
  if (s->live_entries > 0) s->live_entries -= 1;
  if (s->live_entries == 0) {
    const int cur = tp_current_cuda_device();
    for (auto sit = c.slabs.begin(); sit != c.slabs.end(); ++sit) {
      if (&*sit == s) {
        tp_expert_slab_free_locked(c, sit, cur);
        break;
      }
    }
  }
}

inline void tp_expert_remove_locked(TpExpertCache& c, std::list<TpExpertEntry>::iterator it) {
  TpExpertEntry& e = *it;
  c.index.erase(e.key);
  if (c.entry_bytes >= e.bytes) c.entry_bytes -= e.bytes; else c.entry_bytes = 0;
  tp_expert_release_slot_locked(c, e.slab, e.offset, e.aligned);
  c.lru.erase(it);
}

inline bool tp_expert_evict_one_locked(TpExpertCache& c, std::uint64_t epoch) {
  for (auto it = c.lru.end(); it != c.lru.begin();) {
    --it;
    if (it->last_epoch == epoch || it->pinned) continue;
    const std::size_t b = it->bytes;
    tp_expert_remove_locked(c, it);
    c.evictions += 1;
    c.evicted_bytes += b;
    return true;
  }
  return false;
}

/// 取得 aligned 字节槽位（优先现有 slab 空闲区间，其次在预算内新建 slab，再其次驱逐
/// 非当前 epoch 的 LRU 条目直到可放置）；失败返回 false（调用方走旧 lpool_ 回退）。
inline bool tp_expert_alloc_locked(TpExpertCache& c, std::size_t bytes, std::uint64_t epoch,
                                   std::size_t budget, int dev, TpExpertSlab** out_slab,
                                   std::size_t* out_off, std::size_t* out_aligned) {
  const std::size_t aligned = tp_weight_slab_align(bytes);
  *out_aligned = aligned;
  // 预算下调（env 变更）或先前超额：先驱逐旧 epoch 条目直到已分配 slab 容量回到预算内；
  // 当前 epoch 条目保留（仍被本次前向的局部表引用）；若仍超预算则拒绝新分配（走回退）。
  while (c.slab_bytes > budget) {
    if (!tp_expert_evict_one_locked(c, epoch)) break;
  }
  if (c.slab_bytes > budget) return false;
  auto take_existing = [&]() -> bool {
    for (auto& s : c.slabs) {
      if (s.device != dev) continue;
      if (tp_expert_slab_take(s, aligned, out_off)) {
        s.live_entries += 1;
        *out_slab = &s;
        return true;
      }
    }
    return false;
  };
  if (take_existing()) return true;
  std::size_t failed_slab_bytes = static_cast<std::size_t>(-1);
  auto new_slab = [&]() -> bool {
    if (aligned > budget) return false;
    if (c.slab_bytes + aligned > budget) return false;
    if (failed_slab_bytes != static_cast<std::size_t>(-1) &&
        c.slab_bytes >= failed_slab_bytes) {
      return false;
    }
    std::size_t cap = std::min(kTpExpertSlabMaxBytes, budget - c.slab_bytes);
    cap = cap / kTpWeightSlabAlign * kTpWeightSlabAlign;
    if (cap < aligned) cap = aligned;
    if (c.slab_bytes + cap > budget) cap = aligned;
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, cap) != cudaSuccess) {
      (void)cudaGetLastError();
      failed_slab_bytes = c.slab_bytes;
      return false;
    }
    TpExpertSlab s;
    s.ptr = ptr;
    s.capacity = cap;
    s.device = dev;
    s.live_entries = 1;
    if (cap > aligned) s.free_ranges.push_back({aligned, cap - aligned});
    c.slabs.push_back(std::move(s));
    c.slab_bytes += cap;
    *out_slab = &c.slabs.back();
    *out_off = 0;
    return true;
  };
  if (new_slab()) return true;
  while (tp_expert_evict_one_locked(c, epoch)) {
    if (take_existing()) return true;
    if (new_slab()) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// M13-P0（T-24）：TP 设备端 MoE decode（device-route）运行时。
//   首次 decode（ntok==1、非批处理、env PT10_GPU_DEVICE_ROUTE=1）时把全部 owned 专家切片
//   推进既有 M12-2 TpExpertCache（预算不足/回退则自动禁用并回退旧逐槽路径），pin 全部条目
//   防止驱逐；随后把 [layer][expert][3 role] 设备指针表（owned=设备指针、非 owned=0）与
//   每 (layer,role) 元数据表 H2D 到进程级设备缓存；之后每层 moe_step 只发设备端融合核，
//   去掉逐层 route D2H + stream sync。
// ---------------------------------------------------------------------------
inline bool tp_expert_cache_verify_and_pin(const std::vector<std::uint64_t>& ptrs) {
  TpExpertCache& c = tp_expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  for (auto& e : c.lru) e.pinned = true;
  for (std::uint64_t p : ptrs) {
    if (p == 0) continue;  // 非 owned 槽位（表项 0，核内跳过）
    bool found = false;
    for (const auto& s : c.slabs) {
      if (s.ptr == nullptr) continue;
      const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(s.ptr);
      if (p >= b && p < b + s.capacity) {
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

inline void tp_expert_cache_unpin_all() {
  TpExpertCache& c = tp_expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  for (auto& e : c.lru) e.pinned = false;
}

struct TpDevRouteRuntime {
  bool active = false;
  bool built = false;
  int device = -1;
  std::uint64_t sig = 0;
  std::uintptr_t fast_wt = 0;
  std::uint32_t fast_rank = 0, fast_tp = 0, fast_layer0 = 0;
  std::uintptr_t fast_data0 = 0;
  std::uint32_t n_layers = 0, n_experts = 0, top_k = 0, hidden = 0, exp_w = 0;
  GpuDevRouteMeta* meta_dev = nullptr;
  std::uint64_t* ptr_dev = nullptr;
  double preload_ms = 0.0;
  std::size_t preload_slices = 0;      ///< 本次预加载 owned 切片数
  std::size_t preload_new_entries = 0; ///< 新入缓存条目（misses delta）
  std::size_t preload_bytes = 0;       ///< 新上传字节
  std::size_t preload_hits = 0;        ///< 预加载时命中（已在缓存）
  bool last_build_disabled = false;
};

inline TpDevRouteRuntime& tp_devroute_runtime() {
  static TpDevRouteRuntime* r = new TpDevRouteRuntime();
  return *r;
}

inline void tp_devroute_release(TpDevRouteRuntime& r) {
  tp_expert_cache_unpin_all();
  if (r.meta_dev != nullptr) {
    (void)cudaFree(r.meta_dev);
    r.meta_dev = nullptr;
  }
  if (r.ptr_dev != nullptr) {
    (void)cudaFree(r.ptr_dev);
    r.ptr_dev = nullptr;
  }
  const std::uint64_t keep_sig = r.sig;
  const int keep_dev = r.device;
  r = TpDevRouteRuntime{};
  r.sig = keep_sig;
  r.device = keep_dev;
  r.built = true;
  r.active = false;
  r.last_build_disabled = true;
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
// M12-1：TP 跨调用 GPU 状态缓存（与单卡 M11-1 StateCache 同设计，按 TP 本地切片布局）。
//   默认 sync：设备缓存加速（命中免历史上传，写回仅提交新位置）；host GpuModelState 仍在
//   每次成功后完整可见（与旧路径语义一致）。
//   PT10_GPU_STATE_RESIDENT=1：设备缓存为权威、跳过 host memcmp 校验与 D2H/shadow 写回，
//   host st_ 暂留旧 position（resident_host_pos）；切回 sync/换 owner/position 跳变/设备变化时
//   惰性物化回 host 或丢弃，失败不提交。
//   TP 特有：同时持久化 GQA 展开后的 rep_keys/rep_values（仅新位置扩展，免每调用重展历史）。
// ---------------------------------------------------------------------------
constexpr std::size_t kTpStateCacheBudgetBytes = 768ull << 20;

// M24-2: Paged KV Block Pool 开关与参数（PT10_PAGED_KV=1 自动启用 FP16 KV 池化，
// 消除单槽连续 cap_pos 预留碎片，支持 8K-32K 超长上下文跨槽动态按块分配与回收）。
inline bool parse_paged_kv_enabled() {
  const char* e = std::getenv("PT10_PAGED_KV");
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

inline std::uint32_t parse_paged_kv_block_size() {
  const char* e = std::getenv("PT10_PAGED_KV_BLOCK");
  std::uint32_t v = 64u;
  if (e != nullptr && e[0] != '\0') {
    const long parsed = std::strtol(e, nullptr, 10);
    if (parsed >= 32 && parsed <= 256 && (parsed % 32) == 0) {
      v = static_cast<std::uint32_t>(parsed);
    }
  }
  return v;
}

inline std::size_t parse_paged_kv_budget_mb() {
  const char* e = std::getenv("PT10_PAGED_KV_MB");
  std::size_t v = 1024u;
  if (e != nullptr && e[0] != '\0') {
    const long parsed = std::strtol(e, nullptr, 10);
    if (parsed >= 64 && parsed <= 12288) {
      v = static_cast<std::size_t>(parsed);
    }
  }
  return v;
}

// M23-1: FP16 KV Cache 压缩开关（PT10_GPU_KV_FP16=1 或 PT10_PAGED_KV=1 时直接以 __half 存本地 K/V，
// 省去 FP32 keys/values 与 GQA 展开的 rep_keys/rep_values，TP4 下 FullAttn KV 显存降低 10x）。
inline bool parse_gpu_kv_fp16_enabled() {
  if (parse_paged_kv_enabled()) return true;
  const char* e = std::getenv("PT10_GPU_KV_FP16");
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

// P5: GPU KV Cache 量化格式开关（PT10_KV_DTYPE=f16|int8|q8_0|rk8v4|rk4v4|sealkv）。
inline pt10::gpu_kv::GpuKvFormat parse_gpu_kv_dtype() {
  const char* e = std::getenv("PT10_KV_DTYPE");
  if (e == nullptr || e[0] == '\0') return pt10::gpu_kv::GpuKvFormat::F16;
  return pt10::gpu_kv::parse_format_name(e);
}

__global__ void copy_kv_f32_to_f16_kernel(const float* __restrict__ k_src,
                                          const float* __restrict__ v_src,
                                          __half* __restrict__ k_dst,
                                          __half* __restrict__ v_dst, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    k_dst[idx] = __float2half_rn(k_src[idx]);
    v_dst[idx] = __float2half_rn(v_src[idx]);
  }
}

__global__ void copy_kv_f32_to_f16_paged_kernel(const float* __restrict__ k_src,
                                                const float* __restrict__ v_src,
                                                __half* __restrict__ k_pool_layer,
                                                __half* __restrict__ v_pool_layer,
                                                const std::int32_t* __restrict__ block_table,
                                                int block_size, std::uint32_t pos_base,
                                                std::size_t ntok, std::size_t kv_local_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = ntok * kv_local_dim;
  if (idx < total) {
    const std::size_t t = idx / kv_local_dim;
    const std::size_t d = idx - t * kv_local_dim;
    const std::size_t pos = static_cast<std::size_t>(pos_base) + t;
    const std::size_t bs = static_cast<std::size_t>(block_size);
    const std::size_t blk = pos / bs;
    const std::size_t off_in_blk = pos - blk * bs;
    const std::size_t phys_pos = static_cast<std::size_t>(block_table[blk]) * bs + off_in_blk;
    const std::size_t dst_off = phys_pos * kv_local_dim + d;
    k_pool_layer[dst_off] = __float2half_rn(k_src[idx]);
    v_pool_layer[dst_off] = __float2half_rn(v_src[idx]);
  }
}

__global__ void copy_kv_f16_paged_to_contig_kernel(const __half* __restrict__ k_pool_layer,
                                                   const __half* __restrict__ v_pool_layer,
                                                   __half* __restrict__ k_dst,
                                                   __half* __restrict__ v_dst,
                                                   const std::int32_t* __restrict__ block_table,
                                                   int block_size, std::size_t n_pos,
                                                   std::size_t kv_local_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_pos * kv_local_dim;
  if (idx < total) {
    const std::size_t pos = idx / kv_local_dim;
    const std::size_t d = idx - pos * kv_local_dim;
    const std::size_t bs = static_cast<std::size_t>(block_size);
    const std::size_t blk = pos / bs;
    const std::size_t off_in_blk = pos - blk * bs;
    const std::size_t phys_pos = static_cast<std::size_t>(block_table[blk]) * bs + off_in_blk;
    const std::size_t src_off = phys_pos * kv_local_dim + d;
    k_dst[idx] = k_pool_layer[src_off];
    v_dst[idx] = v_pool_layer[src_off];
  }
}

__global__ void copy_kv_f16_contig_to_paged_kernel(const __half* __restrict__ k_src,
                                                   const __half* __restrict__ v_src,
                                                   __half* __restrict__ k_pool_layer,
                                                   __half* __restrict__ v_pool_layer,
                                                   const std::int32_t* __restrict__ block_table,
                                                   int block_size, std::size_t n_pos,
                                                   std::size_t kv_local_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_pos * kv_local_dim;
  if (idx < total) {
    const std::size_t pos = idx / kv_local_dim;
    const std::size_t d = idx - pos * kv_local_dim;
    const std::size_t bs = static_cast<std::size_t>(block_size);
    const std::size_t blk = pos / bs;
    const std::size_t off_in_blk = pos - blk * bs;
    const std::size_t phys_pos = static_cast<std::size_t>(block_table[blk]) * bs + off_in_blk;
    const std::size_t dst_off = phys_pos * kv_local_dim + d;
    k_pool_layer[dst_off] = k_src[idx];
    v_pool_layer[dst_off] = v_src[idx];
  }
}

__global__ void scatter_kv_f16_dpos_kernel(const float* __restrict__ k_cur,
                                           const float* __restrict__ v_cur,
                                           __half* __restrict__ kv_keys_f16,
                                           __half* __restrict__ kv_values_f16,
                                           const std::int32_t* __restrict__ d_pos,
                                           int kv_local_dim,
                                           const std::int32_t* __restrict__ block_table = nullptr,
                                           int block_size = 0) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < kv_local_dim) {
    const int p = *d_pos;
    const std::size_t phys_pos =
        (block_table != nullptr)
            ? (static_cast<std::size_t>(block_table[p / block_size]) *
                   static_cast<std::size_t>(block_size) +
               static_cast<std::size_t>(p % block_size))
            : static_cast<std::size_t>(p);
    const std::size_t off =
        phys_pos * static_cast<std::size_t>(kv_local_dim) + static_cast<std::size_t>(idx);
    kv_keys_f16[off] = __float2half_rn(k_cur[idx]);
    kv_values_f16[off] = __float2half_rn(v_cur[idx]);
  }
}

constexpr std::uint32_t kMaxPagedBlocks = 1024u;
constexpr int kMaxPagedDevices = 16;

struct TpPagedKvPool {
  std::mutex mu;
  int device = -1;
  std::uint32_t n_layers = 0;
  std::uint32_t n_full_layers = 0;
  std::uint32_t kv_local_dim = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t block_size = 0;
  std::uint32_t num_blocks = 0;
  pt10::gpu_kv::GpuKvFormat kv_fmt = pt10::gpu_kv::GpuKvFormat::F16;
  std::size_t k_qrow_bytes = 0;
  std::size_t v_qrow_bytes = 0;
  std::vector<int> layer_to_full;
  __half* k_pool = nullptr;
  __half* v_pool = nullptr;
  std::uint8_t* k_qpool = nullptr;
  std::uint8_t* v_qpool = nullptr;
  std::vector<std::int32_t> free_blocks;

  static std::size_t calc_k_plane_bytes(pt10::gpu_kv::GpuKvFormat fmt, std::uint32_t kvd) {
    using namespace pt10::gpu_kv;
    switch (fmt) {
      case GpuKvFormat::Q8_0: return q8_0_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::RK8V4: return rk8v4_k_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::RK4V4: return rk4v4_k_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::SEALKV: return sealkv_k_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::F16:
      default: return static_cast<std::size_t>(kvd) * sizeof(__half);
    }
  }
  static std::size_t calc_v_plane_bytes(pt10::gpu_kv::GpuKvFormat fmt, std::uint32_t kvd) {
    using namespace pt10::gpu_kv;
    switch (fmt) {
      case GpuKvFormat::Q8_0: return q8_0_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::RK8V4:
      case GpuKvFormat::RK4V4:
      case GpuKvFormat::SEALKV: return i4_g32_v_plane_bytes(static_cast<int>(kvd));
      case GpuKvFormat::F16:
      default: return static_cast<std::size_t>(kvd) * sizeof(__half);
    }
  }

  std::size_t layer_stride_elems() const {
    return static_cast<std::size_t>(num_blocks) * static_cast<std::size_t>(block_size) *
           static_cast<std::size_t>(kv_local_dim);
  }
  __half* k_layer(std::uint32_t l) const {
    return k_pool + static_cast<std::size_t>(layer_to_full[l]) * layer_stride_elems();
  }
  __half* v_layer(std::uint32_t l) const {
    return v_pool + static_cast<std::size_t>(layer_to_full[l]) * layer_stride_elems();
  }
  std::size_t k_qlayer_stride_bytes() const {
    return static_cast<std::size_t>(num_blocks) * static_cast<std::size_t>(block_size) *
           k_qrow_bytes;
  }
  std::size_t v_qlayer_stride_bytes() const {
    return static_cast<std::size_t>(num_blocks) * static_cast<std::size_t>(block_size) *
           v_qrow_bytes;
  }
  std::uint8_t* k_qlayer(std::uint32_t l) const {
    return k_qpool + static_cast<std::size_t>(layer_to_full[l]) * k_qlayer_stride_bytes();
  }
  std::uint8_t* v_qlayer(std::uint32_t l) const {
    return v_qpool + static_cast<std::size_t>(layer_to_full[l]) * v_qlayer_stride_bytes();
  }

  bool compress_block_to_qpool(std::uint32_t l, std::int32_t phys_blk,
                               cudaStream_t stream = nullptr) const {
    if (k_qpool == nullptr || v_qpool == nullptr || kv_fmt == pt10::gpu_kv::GpuKvFormat::F16) {
      return false;
    }
    if (l >= n_layers || layer_to_full[l] < 0 || phys_blk < 0 ||
        static_cast<std::uint32_t>(phys_blk) >= num_blocks) {
      return false;
    }
    const std::size_t tok_off = static_cast<std::size_t>(phys_blk) * block_size;
    const __half* k_src = k_layer(l) + tok_off * kv_local_dim;
    const __half* v_src = v_layer(l) + tok_off * kv_local_dim;
    std::uint8_t* k_dst = k_qlayer(l) + tok_off * k_qrow_bytes;
    std::uint8_t* v_dst = v_qlayer(l) + tok_off * v_qrow_bytes;
    const int hd = head_dim > 0 ? static_cast<int>(head_dim) : static_cast<int>(kv_local_dim);
    ck(pt10::gpu_kv::launch_kv_quant_encode(kv_fmt, k_src, v_src, k_dst, v_dst,
                                            static_cast<int>(block_size),
                                            static_cast<int>(kv_local_dim), hd, stream),
       "paged_kv quant encode");
    return true;
  }

  bool decompress_block_from_qpool(std::uint32_t l, std::int32_t phys_blk,
                                   cudaStream_t stream = nullptr) const {
    if (k_qpool == nullptr || v_qpool == nullptr || kv_fmt == pt10::gpu_kv::GpuKvFormat::F16) {
      return false;
    }
    if (l >= n_layers || layer_to_full[l] < 0 || phys_blk < 0 ||
        static_cast<std::uint32_t>(phys_blk) >= num_blocks) {
      return false;
    }
    const std::size_t tok_off = static_cast<std::size_t>(phys_blk) * block_size;
    const std::uint8_t* k_src = k_qlayer(l) + tok_off * k_qrow_bytes;
    const std::uint8_t* v_src = v_qlayer(l) + tok_off * v_qrow_bytes;
    __half* k_dst = k_layer(l) + tok_off * kv_local_dim;
    __half* v_dst = v_layer(l) + tok_off * kv_local_dim;
    const int hd = head_dim > 0 ? static_cast<int>(head_dim) : static_cast<int>(kv_local_dim);
    ck(pt10::gpu_kv::launch_kv_quant_decode(kv_fmt, k_src, v_src, k_dst, v_dst,
                                            static_cast<int>(block_size),
                                            static_cast<int>(kv_local_dim), hd, stream),
       "paged_kv quant decode");
    return true;
  }

  bool ensure_init(int dev, const std::vector<bool>& layer_full, std::uint32_t kvd,
                   std::uint32_t blk_sz, std::size_t budget_mb, std::uint32_t hd = 0) {
    std::lock_guard<std::mutex> lk(mu);
    std::uint32_t nf = 0;
    for (bool f : layer_full) {
      if (f) ++nf;
    }
    if (dev < 0 || nf == 0 || kvd == 0 || blk_sz == 0) return false;
    const auto want_fmt = parse_gpu_kv_dtype();
    if (k_pool != nullptr && device == dev && n_layers == layer_full.size() &&
        n_full_layers == nf && kv_local_dim == kvd && block_size == blk_sz &&
        kv_fmt == want_fmt) {
      return true;
    }
    if (k_pool != nullptr || k_qpool != nullptr) {
      int cur = -1;
      (void)cudaGetDevice(&cur);
      if (device >= 0 && cur != device) (void)cudaSetDevice(device);
      if (k_pool != nullptr) cudaFree(k_pool);
      if (v_pool != nullptr) cudaFree(v_pool);
      if (k_qpool != nullptr) cudaFree(k_qpool);
      if (v_qpool != nullptr) cudaFree(v_qpool);
      if (cur >= 0 && cur != device) (void)cudaSetDevice(cur);
      k_pool = nullptr;
      v_pool = nullptr;
      k_qpool = nullptr;
      v_qpool = nullptr;
      k_qrow_bytes = 0;
      v_qrow_bytes = 0;
      free_blocks.clear();
      num_blocks = 0;
    }
    const std::size_t bytes_per_block = static_cast<std::size_t>(nf) * blk_sz * kvd * 2u * sizeof(__half);
    const std::size_t budget_bytes = budget_mb << 20;
    const std::size_t nb = budget_bytes / bytes_per_block;
    if (nb == 0) return false;
    int cur = -1;
    (void)cudaGetDevice(&cur);
    if (cur != dev) ck(cudaSetDevice(dev), "paged_kv setDevice");
    const std::size_t half_bytes =
        static_cast<std::size_t>(nf) * nb * blk_sz * kvd * sizeof(__half);
    ck(cudaMalloc(reinterpret_cast<void**>(&k_pool), half_bytes), "paged_kv k_pool");
    ck(cudaMalloc(reinterpret_cast<void**>(&v_pool), half_bytes), "paged_kv v_pool");
    std::size_t qk_row = 0;
    std::size_t qv_row = 0;
    std::size_t k_qbytes = 0;
    std::size_t v_qbytes = 0;
    if (want_fmt != pt10::gpu_kv::GpuKvFormat::F16) {
      qk_row = calc_k_plane_bytes(want_fmt, kvd);
      qv_row = calc_v_plane_bytes(want_fmt, kvd);
      k_qbytes = static_cast<std::size_t>(nf) * nb * blk_sz * qk_row;
      v_qbytes = static_cast<std::size_t>(nf) * nb * blk_sz * qv_row;
      ck(cudaMalloc(reinterpret_cast<void**>(&k_qpool), k_qbytes), "paged_kv k_qpool");
      ck(cudaMalloc(reinterpret_cast<void**>(&v_qpool), v_qbytes), "paged_kv v_qpool");
      if (dev == 0) {
        const std::size_t f16_b = static_cast<std::size_t>(kvd) * 2u * sizeof(__half);
        const std::size_t q_b = qk_row + qv_row;
        const double ratio = f16_b > 0 ? static_cast<double>(q_b) / static_cast<double>(f16_b) : 1.0;
        std::fprintf(stderr,
                     "[aerinfer] TpPagedKvPool quantized backing enabled: fmt=%s blocks=%u "
                     "tok/layer=%u q_bytes/tok=%zu (%.3fx F16, f16=%zu) qpool=%.1f MiB\n",
                     pt10::gpu_kv::format_name(want_fmt), static_cast<unsigned>(nb),
                     static_cast<unsigned>(nb * blk_sz), q_b, ratio, f16_b,
                     static_cast<double>(k_qbytes + v_qbytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
      }
    }
    if (cur >= 0 && cur != dev) (void)cudaSetDevice(cur);
    device = dev;
    n_layers = static_cast<std::uint32_t>(layer_full.size());
    n_full_layers = nf;
    kv_local_dim = kvd;
    head_dim = hd;
    block_size = blk_sz;
    num_blocks = static_cast<std::uint32_t>(nb);
    kv_fmt = want_fmt;
    k_qrow_bytes = qk_row;
    v_qrow_bytes = qv_row;
    layer_to_full.assign(n_layers, -1);
    int fi = 0;
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      if (layer_full[l]) layer_to_full[l] = fi++;
    }
    free_blocks.resize(nb);
    for (std::size_t i = 0; i < nb; ++i) {
      free_blocks[i] = static_cast<std::int32_t>(nb - 1u - i);
    }
    return true;
  }
};

inline TpPagedKvPool& tp_paged_kv_pool(int dev) {
  static TpPagedKvPool* pools[kMaxPagedDevices] = {};
  if (dev < 0 || dev >= kMaxPagedDevices) {
    throw Error(Error::Code::InvalidArgument, "tp_paged_kv_pool: device out of range",
                std::to_string(dev));
  }
  if (pools[dev] == nullptr) pools[dev] = new TpPagedKvPool();
  return *pools[dev];
}

struct TpStateLayerDev {
  float* conv = nullptr;        ///< [(K-1)*conv_ch]
  float* ssm = nullptr;         ///< [v_heads, hd_v, hd_k]
  float* keys = nullptr;        ///< [cap_pos, kv_local_dim]
  float* values = nullptr;      ///< [cap_pos, kv_local_dim]
  float* rep_keys = nullptr;    ///< [cap_pos, heads_local * head_dim]
  float* rep_values = nullptr;  ///< [cap_pos, heads_local * head_dim]
  __half* keys_f16 = nullptr;   ///< [cap_pos, kv_local_dim] (M23-1 PT10_GPU_KV_FP16=1)
  __half* values_f16 = nullptr; ///< [cap_pos, kv_local_dim] (M23-1 PT10_GPU_KV_FP16=1)
  float* indexer = nullptr;     ///< [cap_pos, idx_dim]（g_.indexer 时）
};

struct TpStateCache {
  int device = -1;
  std::uint64_t geom_hash = 0;
  bool valid = false;
  std::uint32_t n_layers = 0;
  std::uint32_t cached_position = 0;
  std::uint32_t cap_pos = 0;
  std::uint32_t idx_cap_pos = 0;  ///< M25-1: Paged KV + QSA indexer 时的独立 indexer 容量
  std::uint32_t kv_local_dim = 0;
  std::uint32_t rep_dim = 0;   ///< heads_local * head_dim
  std::uint32_t idx_dim = 0;
  std::uint32_t conv_n = 0;
  std::uint32_t ssm_n = 0;
  bool indexer = false;
  bool kv_fp16 = false;        ///< M23-1: FullAttn KV 以 __half 紧凑存储
  bool kv_paged = false;       ///< M24-2: FullAttn KV 由全局 TpPagedKvPool 按块分配
  std::uint32_t page_block_size = 0;
  std::vector<std::int32_t> h_block_table;
  std::int32_t* d_block_table = nullptr;  ///< [kMaxPagedBlocks] 固定设备端块表（不随扩容重分配）
  bool plan_known = false;     ///< 至少一个 full 层已登记布局
  std::uint32_t plan_heads_local = 0;
  std::uint32_t plan_kv_heads_local = 0;
  std::uint32_t plan_q_head_base = 0;
  std::uint32_t plan_kv_head_base = 0;
  std::uint32_t plan_gqa = 0;
  std::vector<bool> layer_full;
  std::vector<TpStateLayerDev> layers;
  // host 状态影子（校验外部改写 + 增量提交）
  std::vector<std::vector<float>> sh_conv, sh_ssm, sh_keys, sh_values, sh_idx;
  std::size_t device_bytes = 0;
  std::uint64_t hits = 0, misses = 0;
  bool resident_owned = false;
  const GpuModelState* resident_owner = nullptr;
  std::uint32_t resident_host_pos = 0;
  std::uint64_t alloc_gen = 0;
};

inline int& active_tp_slot_ref() {
  static int slot = 0;
  return slot;
}

inline TpStateCache& tp_state_cache_for(int slot_id) {
  static TpStateCache* slots[kMaxTpSlots] = {};
  if (slot_id < 0 || slot_id >= kMaxTpSlots) {
    throw Error(Error::Code::InvalidArgument, "tp_state_cache_for: slot_id out of range",
                std::to_string(slot_id));
  }
  if (slots[slot_id] == nullptr) slots[slot_id] = new TpStateCache();
  return *slots[slot_id];
}

inline TpStateCache& tp_state_cache() {
  return tp_state_cache_for(active_tp_slot_ref());
}

inline void tp_paged_kv_release_blocks(TpStateCache& c) {
  if (!c.kv_paged || c.h_block_table.empty() || c.device < 0 || c.device >= kMaxPagedDevices) {
    c.h_block_table.clear();
    if (c.kv_paged) c.cap_pos = 0;
    return;
  }
  TpPagedKvPool& pool = tp_paged_kv_pool(c.device);
  {
    std::lock_guard<std::mutex> lk(pool.mu);
    for (std::int32_t bid : c.h_block_table) {
      pool.free_blocks.push_back(bid);
    }
  }
  c.h_block_table.clear();
  c.cap_pos = 0;
}

inline bool tp_paged_kv_ensure_blocks(TpStateCache& c, std::uint32_t need_pos, int dev) {
  if (!c.kv_paged || c.page_block_size == 0) return false;
  const std::uint32_t blk_sz = c.page_block_size;
  const std::uint32_t need_blocks =
      (need_pos == 0u) ? 1u : ((need_pos + blk_sz - 1u) / blk_sz);
  if (need_blocks > kMaxPagedBlocks) {
    throw Error(Error::Code::InvalidArgument, "tp_paged_kv_ensure_blocks: context exceeds kMaxPagedBlocks",
                std::to_string(need_pos));
  }
  if (c.d_block_table == nullptr) {
    ck(cudaMalloc(reinterpret_cast<void**>(&c.d_block_table),
                  static_cast<std::size_t>(kMaxPagedBlocks) * sizeof(std::int32_t)),
       "paged_kv d_block_table");
    ++c.alloc_gen;
  }
  const std::size_t old_n = c.h_block_table.size();
  if (old_n >= need_blocks) {
    c.cap_pos = static_cast<std::uint32_t>(old_n) * blk_sz;
    return true;
  }
  const std::size_t add = static_cast<std::size_t>(need_blocks) - old_n;
  TpPagedKvPool& pool = tp_paged_kv_pool(dev);
  {
    std::lock_guard<std::mutex> lk(pool.mu);
    if (pool.free_blocks.size() < add) return false;
    c.h_block_table.reserve(need_blocks);
    for (std::size_t i = 0; i < add; ++i) {
      c.h_block_table.push_back(pool.free_blocks.back());
      pool.free_blocks.pop_back();
    }
  }
  ck(cudaMemcpyAsync(c.d_block_table + old_n, c.h_block_table.data() + old_n,
                     add * sizeof(std::int32_t), cudaMemcpyHostToDevice, 0),
     "paged_kv update d_block_table");
  c.cap_pos = static_cast<std::uint32_t>(c.h_block_table.size()) * blk_sz;
  return true;
}

inline void tp_paged_kv_ensure_indexer(TpStateCache& c, std::uint32_t need_pos, bool preserve) {
  if (!c.kv_paged || !c.indexer || c.idx_dim == 0 || need_pos <= c.idx_cap_pos) return;
  const std::uint32_t new_cap =
      std::max<std::uint32_t>(need_pos + 1024u, c.idx_cap_pos * 2u);
  const std::size_t idx_bytes = static_cast<std::size_t>(new_cap) * c.idx_dim * sizeof(float);
  std::vector<void*> old_ptrs;
  old_ptrs.reserve(c.layers.size());
  for (std::uint32_t l = 0; l < c.n_layers; ++l) {
    if (!c.layer_full[l]) continue;
    TpStateLayerDev& sl = c.layers[l];
    float* ni = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&ni), idx_bytes), "paged_kv grow indexer");
    if (preserve && sl.indexer != nullptr && c.cached_position > 0) {
      const std::size_t old_i =
          static_cast<std::size_t>(c.cached_position) * c.idx_dim * sizeof(float);
      ck(cudaMemcpyAsync(ni, sl.indexer, old_i, cudaMemcpyDeviceToDevice, 0),
         "paged_kv copy indexer");
    }
    if (sl.indexer != nullptr) old_ptrs.push_back(sl.indexer);
    sl.indexer = ni;
  }
  if (preserve && !old_ptrs.empty()) {
    ck(cudaStreamSynchronize(0), "paged_kv grow indexer sync");
  }
  for (void* p : old_ptrs) cudaFree(p);
  c.idx_cap_pos = new_cap;
  ++c.alloc_gen;
}

inline void tp_state_cache_free_buffers(TpStateCache& c, int cur_dev) {
  const int old = c.device;
  bool switched = false;
  if (old >= 0 && cur_dev >= 0 && old != cur_dev) {
    cudaSetDevice(old);
    switched = true;
  }
  if (c.kv_paged) {
    tp_paged_kv_release_blocks(c);
  }
  for (auto& l : c.layers) {
    if (l.conv != nullptr) cudaFree(l.conv);
    if (l.ssm != nullptr) cudaFree(l.ssm);
    if (l.keys != nullptr) cudaFree(l.keys);
    if (l.values != nullptr) cudaFree(l.values);
    if (l.rep_keys != nullptr) cudaFree(l.rep_keys);
    if (l.rep_values != nullptr) cudaFree(l.rep_values);
    if (!c.kv_paged) {
      if (l.keys_f16 != nullptr) cudaFree(l.keys_f16);
      if (l.values_f16 != nullptr) cudaFree(l.values_f16);
    }
    if (l.indexer != nullptr) cudaFree(l.indexer);
  }
  if (c.d_block_table != nullptr) {
    cudaFree(c.d_block_table);
    c.d_block_table = nullptr;
  }
  if (switched) cudaSetDevice(cur_dev);
  c.layers.clear();
  c.sh_conv.clear();
  c.sh_ssm.clear();
  c.sh_keys.clear();
  c.sh_values.clear();
  c.sh_idx.clear();
  c.layer_full.clear();
  c.kv_paged = false;
  c.page_block_size = 0;
  c.idx_cap_pos = 0;
  c.device_bytes = 0;
  c.cap_pos = 0;
  c.valid = false;
  c.plan_known = false;
  c.resident_owned = false;
  c.resident_owner = nullptr;
  c.resident_host_pos = 0;
  ++c.alloc_gen;
}

inline void tp_state_cache_sync_device(TpStateCache& c, int dev) {
  if (c.device != dev) {
    tp_state_cache_free_buffers(c, dev);
    c.device = dev;
    c.n_layers = 0;
    c.geom_hash = 0;
    c.cached_position = 0;
    c.kv_local_dim = 0;
    c.rep_dim = 0;
    c.idx_dim = 0;
    c.plan_known = false;
  }
}

inline std::uint64_t tp_state_geom_hash(const GpuModelGeom& g) {
  std::uint64_t h = 1469598103934665603ull;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(g.n_layers);
  mix(g.hidden);
  mix(g.indexer ? 1u : 0u);
  mix(g.idx_dim);
  mix(g.conv_k);
  mix(g.conv_ch);
  mix(g.gdn_v_heads);
  mix(g.gdn_hd_v);
  mix(g.gdn_hd_k);
  for (std::uint32_t l = 0; l < g.n_layers; ++l) mix(g.layer_full[l] ? 1u : 0u);
  return h;
}

// host st_ 与 shadow 在 pos_base 处逐字节一致。
inline bool tp_state_validate_state(const TpStateCache& sc, const GpuModelState& st,
                                    std::uint32_t pos_base) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos_base) * sc.kv_local_dim;
      const GpuModelState::FullSlot& fs = st.full[l];
      if (fs.keys.size() != n || fs.values.size() != n) return false;
      if (sc.sh_keys[l].size() != n || sc.sh_values[l].size() != n) return false;
      if (n > 0) {
        if (std::memcmp(fs.keys.data(), sc.sh_keys[l].data(), n * sizeof(float)) != 0)
          return false;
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

// resident 基线核对：pos_base==0 时 host GDN 空向量等价于全零（与 prepare_state zero_fill 一致）。
inline bool tp_state_baseline_matches(const TpStateCache& sc, const GpuModelState& st,
                                      std::uint32_t pos_base) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos_base) * sc.kv_local_dim;
      const GpuModelState::FullSlot& fs = st.full[l];
      if (fs.keys.size() != n || fs.values.size() != n) return false;
      if (sc.sh_keys[l].size() != n || sc.sh_values[l].size() != n) return false;
      if (n > 0) {
        if (std::memcmp(fs.keys.data(), sc.sh_keys[l].data(), n * sizeof(float)) != 0)
          return false;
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
      } else if (!fs.indexer_keys.empty()) {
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

// host 形状与 resident 基线一致（cheap，不做内容 memcmp）。
inline bool tp_state_host_shape_ok(const TpStateCache& sc, const GpuModelState& st,
                                   std::uint32_t host_pos) {
  if (st.full.size() != sc.n_layers || st.gdn.size() != sc.n_layers) return false;
  if (sc.layer_full.size() != sc.n_layers || sc.layers.size() != sc.n_layers) return false;
  if (sc.sh_keys.size() != sc.n_layers || sc.sh_values.size() != sc.n_layers ||
      sc.sh_idx.size() != sc.n_layers || sc.sh_conv.size() != sc.n_layers ||
      sc.sh_ssm.size() != sc.n_layers)
    return false;
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(host_pos) * sc.kv_local_dim;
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

inline void tp_state_shadow_from_host(TpStateCache& sc, const GpuModelState& st) {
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
inline void tp_state_materialize_host(TpStateCache& sc, GpuModelState& st) {
  int prev_dev = -1;
  (void)cudaGetDevice(&prev_dev);
  const bool switched = sc.device >= 0 && prev_dev >= 0 && sc.device != prev_dev;
  if (switched) (void)cudaSetDevice(sc.device);
  const std::uint32_t pos = sc.cached_position;
  st.full.resize(sc.n_layers);
  st.gdn.resize(sc.n_layers);
  for (std::uint32_t l = 0; l < sc.n_layers; ++l) {
    const TpStateLayerDev& slot = sc.layers[l];
    if (sc.layer_full[l]) {
      const std::size_t n = static_cast<std::size_t>(pos) * sc.kv_local_dim;
      GpuModelState::FullSlot& fs = st.full[l];
      fs.keys.resize(n);
      fs.values.resize(n);
      if (n > 0) {
        ck(cudaMemcpy(fs.keys.data(), slot.keys, n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "tp state materialize keys D2H");
        ck(cudaMemcpy(fs.values.data(), slot.values, n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "tp state materialize values D2H");
      }
      if (sc.indexer) {
        const std::size_t ni = static_cast<std::size_t>(pos) * sc.idx_dim;
        fs.indexer_keys.resize(ni);
        if (ni > 0) {
          ck(cudaMemcpy(fs.indexer_keys.data(), slot.indexer, ni * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "tp state materialize indexer D2H");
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
           "tp state materialize conv D2H");
      }
      if (sc.ssm_n > 0) {
        ck(cudaMemcpy(gs.ssm.data(), slot.ssm, sc.ssm_n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "tp state materialize ssm D2H");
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

inline void tp_state_cache_invalidate() {
  TpStateCache& sc = tp_state_cache();
  sc.valid = false;
  sc.cached_position = 0;
  sc.resident_owned = false;
  sc.resident_owner = nullptr;
  sc.resident_host_pos = 0;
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
  float* rep_keys = nullptr;     ///< [max_pos, heads_local, head_dim]
  float* rep_values = nullptr;   ///< [max_pos, heads_local, head_dim]
  __half* kv_keys_f16 = nullptr;   ///< [max_pos, kv_local_dim] 或 paged pool 基址 (M23-1/M24-2)
  __half* kv_values_f16 = nullptr; ///< [max_pos, kv_local_dim] 或 paged pool 基址 (M23-1/M24-2)
  const std::int32_t* kv_block_table = nullptr;  ///< M24-2: Paged KV 设备端块表
  std::uint32_t kv_block_size = 0;               ///< M24-2: Paged KV 块大小（32 的倍数）
  float* k_cur = nullptr;        ///< [kv_local_dim] (M15 d_pos graph scratch)
  float* v_cur = nullptr;      ///< [kv_local_dim] (M15 d_pos graph scratch)
  float* ik_cur = nullptr;     ///< [idx_dim] (M15 d_pos graph scratch)
};

// ---------------------------------------------------------------------------
// M15-2: TP Decode 全链路 CUDA Graph 缓存（进程级单卡单实例；opt-in PT10_GPU_TP_GRAPH=1）
// ---------------------------------------------------------------------------
struct TpGraphKey {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uintptr_t weight_table = 0;
  std::uintptr_t rt_ptr = 0;
  std::uint64_t state_alloc_gen = 0;
  std::uint32_t cap_pos = 0;
  std::uint64_t weight_evictions = 0;
  std::uint64_t expert_evictions = 0;
  bool attn_fast = false;
  bool qsa_active = false;
  bool ple_on = false;
  bool gdn_shard = false;
  bool hc_q8_direct = false;
  bool want_last_hidden = false;
  bool want_logits = false;
  int lm_topk = 0;

  bool operator==(const TpGraphKey& o) const noexcept {
    return device == o.device && geom_hash == o.geom_hash && weight_table == o.weight_table &&
           rt_ptr == o.rt_ptr && state_alloc_gen == o.state_alloc_gen && cap_pos == o.cap_pos &&
           weight_evictions == o.weight_evictions && expert_evictions == o.expert_evictions &&
           attn_fast == o.attn_fast && qsa_active == o.qsa_active && ple_on == o.ple_on &&
           gdn_shard == o.gdn_shard && hc_q8_direct == o.hc_q8_direct &&
           want_last_hidden == o.want_last_hidden && want_logits == o.want_logits &&
           lm_topk == o.lm_topk;
  }
};

struct TpDecodeGraphCache {
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_to_ple = nullptr;
  cudaEvent_t ev_from_ple = nullptr;
  DevPool ppool;
  DevPool lpool;
  std::int32_t* d_pos = nullptr;
  std::int32_t* h_pos = nullptr;
  std::int32_t* h_err = nullptr;
  float* h_pairs = nullptr;
  std::size_t h_pairs_cap = 0;
  float* h_last_hidden = nullptr;
  std::size_t h_last_hidden_cap = 0;

  bool valid = false;
  TpGraphKey key{};
  std::vector<cudaGraphExec_t> seg_execs;
  std::vector<std::uint32_t> ple_layers;

  // 持久输出与输入地址（replay 复用）
  float* d_stack0 = nullptr;
  float* d_final = nullptr;
  float* d_whole_logits = nullptr;
  float* d_pair_whole = nullptr;
  void* d_emb_row_raw = nullptr;
  std::size_t emb_rb = 0;
  float* d_emb_partial = nullptr;
  std::size_t n_pair_floats = 0;
  int k_eff = 0;
  bool lm_topk_active = false;

  std::uint64_t hits = 0;
  std::uint64_t captures = 0;

  // M15.5：lm_topk 稀疏写回跟踪（避免每步 248320-float / 1MB memset）
  const float* last_logits_ptr = nullptr;
  std::size_t last_logits_size = 0;
  std::vector<std::uint32_t> last_logits_ids;

  void clear_execs() {
    for (cudaGraphExec_t e : seg_execs) {
      if (e != nullptr) cudaGraphExecDestroy(e);
    }
    seg_execs.clear();
    ple_layers.clear();
    last_logits_ids.clear();
    last_logits_ptr = nullptr;
    last_logits_size = 0;
    valid = false;
  }

  void ensure_device(int dev) {
    if (device == dev && stream != nullptr) return;
    const int prev = device;
    if (prev >= 0 && prev != dev) {
      cudaSetDevice(prev);
      clear_execs();
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
      if (ev_to_ple != nullptr) {
        cudaEventDestroy(ev_to_ple);
        ev_to_ple = nullptr;
      }
      if (ev_from_ple != nullptr) {
        cudaEventDestroy(ev_from_ple);
        ev_from_ple = nullptr;
      }
      cudaSetDevice(dev);
    } else {
      clear_execs();
    }
    device = dev;
    if (stream == nullptr) {
      ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "tp graph stream create");
    }
    if (ev_to_ple == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_to_ple, cudaEventDisableTiming), "tp graph ev_to_ple");
    }
    if (ev_from_ple == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_from_ple, cudaEventDisableTiming), "tp graph ev_from_ple");
    }
    if (h_pos == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_pos), sizeof(std::int32_t)), "tp graph h_pos");
    }
    if (h_err == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_err), sizeof(std::int32_t)), "tp graph h_err");
    }
  }

  void ensure_h_pairs(std::size_t n_floats) {
    if (n_floats <= h_pairs_cap && h_pairs != nullptr) return;
    if (h_pairs != nullptr) {
      cudaFreeHost(h_pairs);
      h_pairs = nullptr;
      h_pairs_cap = 0;
    }
    const std::size_t cap = std::max<std::size_t>(n_floats, 64u);
    ck(cudaMallocHost(reinterpret_cast<void**>(&h_pairs), cap * sizeof(float)), "tp graph h_pairs");
    h_pairs_cap = cap;
  }

  void ensure_h_last_hidden(std::size_t n_floats) {
    if (n_floats <= h_last_hidden_cap && h_last_hidden != nullptr) return;
    if (h_last_hidden != nullptr) {
      cudaFreeHost(h_last_hidden);
      h_last_hidden = nullptr;
      h_last_hidden_cap = 0;
    }
    ck(cudaMallocHost(reinterpret_cast<void**>(&h_last_hidden), n_floats * sizeof(float)),
       "tp graph h_last_hidden");
    h_last_hidden_cap = n_floats;
  }
};

inline TpDecodeGraphCache& tp_decode_graph_cache() {
  static TpDecodeGraphCache* slots[kMaxTpSlots] = {};
  const int s = active_tp_slot_ref();
  if (slots[s] == nullptr) slots[s] = new TpDecodeGraphCache();
  return *slots[s];
}

// ---------------------------------------------------------------------------
// M16-3b: MTP Verify 固定小批次（2 <= ntok <= 8）CUDA Graph 缓存
// ---------------------------------------------------------------------------
struct TpVerifyGraphKey {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uintptr_t weight_table = 0;
  std::uintptr_t rt_ptr = 0;
  std::uint64_t state_alloc_gen = 0;
  std::uint32_t cap_pos = 0;
  std::size_t weight_evictions = 0;
  std::size_t expert_evictions = 0;
  std::uint32_t ntok = 0;
  bool capture_snaps = false;
  std::uint32_t snap_count = 0;
  std::uint64_t snap_ptr_sig = 0;
  bool attn_fast = false;
  bool qsa_active = false;
  bool ple_on = false;
  bool gdn_shard = false;
  bool hc_q8_direct = false;

  bool operator==(const TpVerifyGraphKey& o) const noexcept {
    return device == o.device && geom_hash == o.geom_hash && weight_table == o.weight_table &&
           rt_ptr == o.rt_ptr && state_alloc_gen == o.state_alloc_gen && cap_pos == o.cap_pos &&
           weight_evictions == o.weight_evictions && expert_evictions == o.expert_evictions &&
           ntok == o.ntok && capture_snaps == o.capture_snaps && snap_count == o.snap_count &&
           snap_ptr_sig == o.snap_ptr_sig && attn_fast == o.attn_fast &&
           qsa_active == o.qsa_active && ple_on == o.ple_on && gdn_shard == o.gdn_shard &&
           hc_q8_direct == o.hc_q8_direct;
  }
};

struct TpVerifyGraphCache {
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_to_ple = nullptr;
  cudaEvent_t ev_from_ple = nullptr;
  cudaEvent_t ev_done = nullptr;
  DevPool ppool;
  DevPool lpool;
  std::int32_t* d_pos = nullptr;
  std::int32_t* h_pos = nullptr;
  std::int32_t* h_err = nullptr;

  bool valid = false;
  TpVerifyGraphKey key{};
  std::vector<cudaGraphExec_t> seg_execs;
  std::vector<std::uint32_t> ple_layers;

  float* d_stacks[8] = {};
  float** d_stacks_dev = nullptr;
  void* d_emb_row_raw = nullptr;
  std::size_t emb_rb = 0;
  float* d_emb_partial = nullptr;

  std::uint64_t hits = 0;
  std::uint64_t captures = 0;

  void clear_execs() {
    for (cudaGraphExec_t e : seg_execs) {
      if (e != nullptr) cudaGraphExecDestroy(e);
    }
    seg_execs.clear();
    ple_layers.clear();
    valid = false;
  }

  void ensure_device(int dev) {
    if (device == dev && stream != nullptr) return;
    const int prev = device;
    if (prev >= 0 && prev != dev) {
      cudaSetDevice(prev);
      clear_execs();
      if (stream != nullptr) { cudaStreamDestroy(stream); stream = nullptr; }
      if (ev_to_ple != nullptr) { cudaEventDestroy(ev_to_ple); ev_to_ple = nullptr; }
      if (ev_from_ple != nullptr) { cudaEventDestroy(ev_from_ple); ev_from_ple = nullptr; }
      if (ev_done != nullptr) { cudaEventDestroy(ev_done); ev_done = nullptr; }
      cudaSetDevice(dev);
    } else {
      clear_execs();
    }
    device = dev;
    if (stream == nullptr) {
      ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "tp vgraph stream create");
    }
    if (ev_to_ple == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_to_ple, cudaEventDisableTiming), "tp vgraph ev_to_ple");
    }
    if (ev_from_ple == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_from_ple, cudaEventDisableTiming), "tp vgraph ev_from_ple");
    }
    if (ev_done == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "tp vgraph ev_done");
    }
    if (h_pos == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_pos), 8 * sizeof(std::int32_t)),
         "tp vgraph h_pos");
    }
    if (h_err == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_err), sizeof(std::int32_t)),
         "tp vgraph h_err");
    }
  }
};

inline TpVerifyGraphCache& tp_verify_graph_cache() {
  static TpVerifyGraphCache* slots[kMaxTpSlots] = {};
  const int s = active_tp_slot_ref();
  if (slots[s] == nullptr) slots[s] = new TpVerifyGraphCache();
  return *slots[s];
}

// ---------------------------------------------------------------------------
// M16 (Track B): MTP blk.40 持久设备状态（MTP KV cache + GDN 回滚快照 + scratch）
// ---------------------------------------------------------------------------
struct TpMtpRuntime {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uint32_t cap_pos = 0;
  std::uint32_t kv_local_dim = 0;
  std::uint32_t rep_dim = 0;
  std::uint32_t idx_dim = 0;
  bool indexer = false;

  // blk.40 独立 FullAttn KV cache
  float* kv_keys = nullptr;
  float* kv_values = nullptr;
  float* rep_keys = nullptr;
  float* rep_values = nullptr;
  float* indexer_keys = nullptr;

  // GDN 回滚快照：[slot][layer]
  std::uint32_t snap_slots = 0;
  std::uint32_t snap_n_layers = 0;
  std::uint32_t snap_conv_n = 0;
  std::uint32_t snap_ssm_n = 0;
  std::vector<std::vector<float*>> snap_conv;
  std::vector<std::vector<float*>> snap_ssm;

  // MTP 持久 scratch
  std::uint32_t width = 0;
  std::uint32_t hidden = 0;
  float* d_mtp_stack = nullptr;   ///< [width] 跨步串联输出栈
  float* d_work_stack = nullptr;  ///< [width] 单步工作栈
  float* d_emb = nullptr;         ///< [hidden]
  float* d_emb_norm = nullptr;    ///< [hidden]
  float* d_hid_norm = nullptr;    ///< [width]
  float* d_tok_proj = nullptr;    ///< [hidden]
  float* d_stream_proj = nullptr; ///< [width]
  float* d_mtp_final = nullptr;   ///< [hidden]

  void free_kv(int cur_dev) {
    const bool sw = (device >= 0 && cur_dev >= 0 && device != cur_dev);
    if (sw) cudaSetDevice(device);
    if (kv_keys) cudaFree(kv_keys);
    if (kv_values) cudaFree(kv_values);
    if (rep_keys) cudaFree(rep_keys);
    if (rep_values) cudaFree(rep_values);
    if (indexer_keys) cudaFree(indexer_keys);
    if (sw) cudaSetDevice(cur_dev);
    kv_keys = kv_values = rep_keys = rep_values = indexer_keys = nullptr;
    cap_pos = 0;
  }

  void free_snaps(int cur_dev) {
    const bool sw = (device >= 0 && cur_dev >= 0 && device != cur_dev);
    if (sw) cudaSetDevice(device);
    for (auto& v : snap_conv) {
      for (float* p : v) {
        if (p) cudaFree(p);
      }
    }
    for (auto& v : snap_ssm) {
      for (float* p : v) {
        if (p) cudaFree(p);
      }
    }
    if (sw) cudaSetDevice(cur_dev);
    snap_conv.clear();
    snap_ssm.clear();
    snap_slots = 0;
    snap_n_layers = 0;
    snap_conv_n = 0;
    snap_ssm_n = 0;
  }

  void free_scratch(int cur_dev) {
    const bool sw = (device >= 0 && cur_dev >= 0 && device != cur_dev);
    if (sw) cudaSetDevice(device);
    if (d_mtp_stack) cudaFree(d_mtp_stack);
    if (d_work_stack) cudaFree(d_work_stack);
    if (d_emb) cudaFree(d_emb);
    if (d_emb_norm) cudaFree(d_emb_norm);
    if (d_hid_norm) cudaFree(d_hid_norm);
    if (d_tok_proj) cudaFree(d_tok_proj);
    if (d_stream_proj) cudaFree(d_stream_proj);
    if (d_mtp_final) cudaFree(d_mtp_final);
    if (sw) cudaSetDevice(cur_dev);
    d_mtp_stack = d_work_stack = d_emb = d_emb_norm = d_hid_norm = nullptr;
    d_tok_proj = d_stream_proj = d_mtp_final = nullptr;
    width = hidden = 0;
  }

  void sync_device_and_geom(int dev, std::uint64_t ghash) {
    if (device != dev || geom_hash != ghash) {
      free_kv(dev);
      free_snaps(dev);
      free_scratch(dev);
      device = dev;
      geom_hash = ghash;
    }
  }

  void ensure_scratch(std::uint32_t w, std::uint32_t h) {
    if (d_mtp_stack != nullptr && width == w && hidden == h) return;
    free_scratch(device);
    ck(cudaMalloc(&d_mtp_stack, static_cast<std::size_t>(w) * sizeof(float)), "mtp d_mtp_stack");
    ck(cudaMalloc(&d_work_stack, static_cast<std::size_t>(w) * sizeof(float)), "mtp d_work_stack");
    ck(cudaMalloc(&d_emb, static_cast<std::size_t>(h) * sizeof(float)), "mtp d_emb");
    ck(cudaMalloc(&d_emb_norm, static_cast<std::size_t>(h) * sizeof(float)), "mtp d_emb_norm");
    ck(cudaMalloc(&d_hid_norm, static_cast<std::size_t>(w) * sizeof(float)), "mtp d_hid_norm");
    ck(cudaMalloc(&d_tok_proj, static_cast<std::size_t>(h) * sizeof(float)), "mtp d_tok_proj");
    ck(cudaMalloc(&d_stream_proj, static_cast<std::size_t>(w) * sizeof(float)),
       "mtp d_stream_proj");
    ck(cudaMalloc(&d_mtp_final, static_cast<std::size_t>(h) * sizeof(float)), "mtp d_mtp_final");
    width = w;
    hidden = h;
  }

  void ensure_kv(std::uint32_t need_pos, std::uint32_t kvd, std::uint32_t repd, bool has_idx,
                 std::uint32_t idxd, std::uint32_t valid_pos) {
    if (kv_keys != nullptr && cap_pos >= need_pos && kv_local_dim == kvd && rep_dim == repd &&
        indexer == has_idx && idx_dim == idxd) {
      return;
    }
    const std::uint32_t new_cap =
        std::max<std::uint32_t>(need_pos + 256u, std::max<std::uint32_t>(cap_pos * 2u, 512u));
    float* nk = nullptr;
    float* nv = nullptr;
    float* nrk = nullptr;
    float* nrv = nullptr;
    float* ni = nullptr;
    ck(cudaMalloc(&nk, static_cast<std::size_t>(new_cap) * kvd * sizeof(float)), "mtp kv_keys");
    ck(cudaMalloc(&nv, static_cast<std::size_t>(new_cap) * kvd * sizeof(float)), "mtp kv_values");
    ck(cudaMalloc(&nrk, static_cast<std::size_t>(new_cap) * repd * sizeof(float)), "mtp rep_keys");
    ck(cudaMalloc(&nrv, static_cast<std::size_t>(new_cap) * repd * sizeof(float)),
       "mtp rep_values");
    if (has_idx) {
      ck(cudaMalloc(&ni, static_cast<std::size_t>(new_cap) * idxd * sizeof(float)), "mtp idx_keys");
    }
    // M26-1: 零初始化新分配的 MTP blk.40 KV，确保 Prefix Cache 恢复或 Chunked Prefill 后
    // pos_base_ > 0 时前缀区 [0, pos_base_) 确定性无 NaN。
    ck(cudaMemsetAsync(nk, 0, static_cast<std::size_t>(new_cap) * kvd * sizeof(float), 0),
       "mtp zero kv_keys");
    ck(cudaMemsetAsync(nv, 0, static_cast<std::size_t>(new_cap) * kvd * sizeof(float), 0),
       "mtp zero kv_values");
    ck(cudaMemsetAsync(nrk, 0, static_cast<std::size_t>(new_cap) * repd * sizeof(float), 0),
       "mtp zero rep_keys");
    ck(cudaMemsetAsync(nrv, 0, static_cast<std::size_t>(new_cap) * repd * sizeof(float), 0),
       "mtp zero rep_values");
    if (has_idx && ni != nullptr) {
      ck(cudaMemsetAsync(ni, 0, static_cast<std::size_t>(new_cap) * idxd * sizeof(float), 0),
         "mtp zero idx_keys");
    }
    if (kv_keys != nullptr && valid_pos > 0 && kv_local_dim == kvd && rep_dim == repd &&
        indexer == has_idx && idx_dim == idxd) {
      const std::uint32_t copy_pos = std::min(valid_pos, cap_pos);
      ck(cudaMemcpy(nk, kv_keys, static_cast<std::size_t>(copy_pos) * kvd * sizeof(float),
                    cudaMemcpyDeviceToDevice),
         "mtp grow kv_keys");
      ck(cudaMemcpy(nv, kv_values, static_cast<std::size_t>(copy_pos) * kvd * sizeof(float),
                    cudaMemcpyDeviceToDevice),
         "mtp grow kv_values");
      ck(cudaMemcpy(nrk, rep_keys, static_cast<std::size_t>(copy_pos) * repd * sizeof(float),
                    cudaMemcpyDeviceToDevice),
         "mtp grow rep_keys");
      ck(cudaMemcpy(nrv, rep_values, static_cast<std::size_t>(copy_pos) * repd * sizeof(float),
                    cudaMemcpyDeviceToDevice),
         "mtp grow rep_values");
      if (has_idx && indexer_keys != nullptr) {
        ck(cudaMemcpy(ni, indexer_keys, static_cast<std::size_t>(copy_pos) * idxd * sizeof(float),
                      cudaMemcpyDeviceToDevice),
           "mtp grow idx_keys");
      }
    }
    free_kv(device);
    kv_keys = nk;
    kv_values = nv;
    rep_keys = nrk;
    rep_values = nrv;
    indexer_keys = ni;
    cap_pos = new_cap;
    kv_local_dim = kvd;
    rep_dim = repd;
    indexer = has_idx;
    idx_dim = idxd;
  }

  void ensure_snaps(std::uint32_t slots, const GpuModelGeom& g, std::uint32_t conv_n,
                    std::uint32_t ssm_n) {
    if (snap_slots >= slots && snap_n_layers == g.n_layers && snap_conv_n == conv_n &&
        snap_ssm_n == ssm_n) {
      return;
    }
    if (snap_n_layers != g.n_layers || snap_conv_n != conv_n || snap_ssm_n != ssm_n) {
      free_snaps(device);
      snap_n_layers = g.n_layers;
      snap_conv_n = conv_n;
      snap_ssm_n = ssm_n;
    }
    while (snap_slots < slots) {
      std::vector<float*> vc(g.n_layers, nullptr);
      std::vector<float*> vs(g.n_layers, nullptr);
      for (std::uint32_t l = 0; l < g.n_layers; ++l) {
        if (!g.layer_full[l]) {
          if (conv_n > 0) {
            ck(cudaMalloc(&vc[l], static_cast<std::size_t>(conv_n) * sizeof(float)),
               "mtp snap_conv");
          }
          if (ssm_n > 0) {
            ck(cudaMalloc(&vs[l], static_cast<std::size_t>(ssm_n) * sizeof(float)),
               "mtp snap_ssm");
          }
        }
      }
      snap_conv.push_back(std::move(vc));
      snap_ssm.push_back(std::move(vs));
      ++snap_slots;
    }
  }
};

inline TpMtpRuntime& tp_mtp_runtime_for(int slot_id) {
  static TpMtpRuntime* slots[kMaxTpSlots] = {};
  if (slot_id < 0 || slot_id >= kMaxTpSlots) {
    throw Error(Error::Code::InvalidArgument, "gpu_model tp: mtp slot_id out of range",
                std::to_string(slot_id));
  }
  if (slots[slot_id] == nullptr) slots[slot_id] = new TpMtpRuntime();
  return *slots[slot_id];
}

inline TpMtpRuntime& tp_mtp_runtime() { return tp_mtp_runtime_for(active_tp_slot_ref()); }

// M18-4：Draft blk.40 CUDA Graph 缓存（同时缓存 kv_exec 与 full_exec，消除每轮 eh_proj +
// blk.40 + lm_head 主机发射间隙）。默认跟随 PT10_GPU_TP_GRAPH；可用 PT10_GPU_TP_MTP_GRAPH=0|1 覆写。
inline bool parse_mtp_draft_graph_enabled() {
  if (const char* e = std::getenv("PT10_GPU_TP_MTP_GRAPH")) {
    if (e[0] == '0' && e[1] == '\0') return false;
    if (e[0] == '1' && e[1] == '\0') return true;
  }
  return parse_tp_graph_enabled();
}

struct TpMtpGraphKey {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uintptr_t weight_table = 0;
  std::uintptr_t rt_ptr = 0;
  std::uintptr_t kv_keys = 0;
  std::uint32_t cap_pos = 0;
  std::uint64_t weight_evictions = 0;
  std::uint64_t expert_evictions = 0;
  bool attn_fast = false;
  bool qsa_active = false;
  bool hc_q8_direct = false;

  bool operator==(const TpMtpGraphKey& o) const noexcept {
    return device == o.device && geom_hash == o.geom_hash && weight_table == o.weight_table &&
           rt_ptr == o.rt_ptr && kv_keys == o.kv_keys && cap_pos == o.cap_pos &&
           weight_evictions == o.weight_evictions && expert_evictions == o.expert_evictions &&
           attn_fast == o.attn_fast && qsa_active == o.qsa_active &&
           hc_q8_direct == o.hc_q8_direct;
  }
};

struct TpMtpGraphCache {
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_sync = nullptr;
  DevPool ppool;
  DevPool lpool;
  std::int32_t* d_pos = nullptr;
  std::int32_t* h_pos = nullptr;
  std::int32_t* h_err = nullptr;
  float* h_pairs = nullptr;
  float* d_in_stack = nullptr;
  void* d_emb_row_raw = nullptr;
  std::size_t emb_rb = 0;
  DType emb_dtype = DType::Unknown;
  const std::uint8_t* emb_host_base = nullptr;
  bool lm_row_split = false;

  bool valid = false;
  TpMtpGraphKey key{};
  cudaGraphExec_t full_exec = nullptr;
  cudaGraphExec_t kv_exec = nullptr;

  std::uint64_t hits = 0;
  std::uint64_t captures = 0;

  void clear_execs() {
    if (full_exec != nullptr) {
      cudaGraphExecDestroy(full_exec);
      full_exec = nullptr;
    }
    if (kv_exec != nullptr) {
      cudaGraphExecDestroy(kv_exec);
      kv_exec = nullptr;
    }
    valid = false;
  }

  void ensure_device(int dev) {
    if (device == dev && stream != nullptr) return;
    const int prev = device;
    if (prev >= 0 && prev != dev) {
      cudaSetDevice(prev);
      clear_execs();
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
      if (ev_sync != nullptr) {
        cudaEventDestroy(ev_sync);
        ev_sync = nullptr;
      }
      cudaSetDevice(dev);
    } else {
      clear_execs();
    }
    device = dev;
    if (stream == nullptr) {
      ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "mtp graph stream create");
    }
    if (ev_sync == nullptr) {
      ck(cudaEventCreateWithFlags(&ev_sync, cudaEventDisableTiming), "mtp graph ev_sync create");
    }
    if (h_pos == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_pos), sizeof(std::int32_t)),
         "mtp graph h_pos alloc");
    }
    if (h_err == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_err), sizeof(std::int32_t)),
         "mtp graph h_err alloc");
    }
    if (h_pairs == nullptr) {
      ck(cudaMallocHost(reinterpret_cast<void**>(&h_pairs), 64u * sizeof(float)),
         "mtp graph h_pairs alloc");
    }
  }
};

inline TpMtpGraphCache& tp_mtp_graph_cache() {
  static TpMtpGraphCache* slots[kMaxTpSlots] = {};
  const int s = active_tp_slot_ref();
  if (slots[s] == nullptr) slots[s] = new TpMtpGraphCache();
  return *slots[s];
}

struct RawExps {
  const std::uint8_t* data = nullptr;
  DType dtype = DType::Unknown;
  std::uint64_t cols = 0;
  std::uint64_t rows_per_expert = 0;
  std::uint64_t n_experts = 0;
  std::size_t row_bytes = 0;
  std::uint64_t name_hash = 0;  ///< M12-2：张量名 FNV1a（专家缓存键）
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
  // M16 (Track B): MTP blk.40 投机解码入口
  void run_mtp_prefill(std::uint32_t k_draft, int* first_token, std::vector<int>* draft_tokens);
  void run_mtp_step(std::uint32_t k_draft, std::vector<int>* out_tokens,
                    std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                    GpuTpMtpStats* stats);

 private:
  float* palloc(std::size_t n, const char* what) {
    return static_cast<float*>(ppool_ptr_->alloc(n * sizeof(float), what));
  }
  float* lalloc(std::size_t n, const char* what) {
    return static_cast<float*>(lpool_ptr_->alloc(n * sizeof(float), what));
  }
  void h2d(void* dst, const void* src, std::size_t bytes, const char* what,
           bool sync_copy = false) {
    if (bytes == 0) return;
    if (sync_copy) {
      ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), what);
    } else {
      ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_), what);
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
  template <typename PackFn>
  DevWeight upload_cached_lazy(const HostFull& hf, std::uint64_t rows_begin, std::uint64_t rows_end,
                               std::uint64_t cols_begin, std::uint64_t cols_end,
                               std::uint64_t local_rows, std::uint64_t local_cols,
                               std::size_t local_n_bytes, DevPool& pool, const char* what,
                               const std::string& name, bool need_f32, const char* role_tag,
                               PackFn&& pack_fn);
  WInfo get_weight(const std::string& name, std::uint64_t full_rows, std::uint64_t full_cols,
                   DevPool& pool, const char* what,
                   const std::string* view_name_override = nullptr);
  DevWeight load_col_slice(const std::string& name, std::uint64_t full_rows,
                           std::uint64_t full_cols, std::uint64_t cols_begin,
                           std::uint64_t cols_end, DevPool& pool, const char* what);
  DevWeight load_full(const std::string& name, std::uint64_t rows, std::uint64_t cols,
                      DevPool& pool, const char* what, bool need_f32 = false);
  float* load_f32_vec(const std::string& name, std::uint64_t n, DevPool& pool, const char* what,
                      bool required);
  const float* ensure_f32(DevWeight& w, DevPool& pool, const char* what);
  RawExps make_exps(const std::string& name, std::uint64_t n_experts,
                    std::uint64_t rows_per_exp, std::uint64_t cols, const char* what);

 public:
  bool run_decode_batch(const std::vector<int>& slot_ids,
                        const std::vector<std::uint32_t>& positions,
                        std::vector<GpuModelState>& slot_states, std::vector<int>* out_tokens,
                        std::vector<std::vector<float>>* out_logits);
  bool run_mtp_batch_step(const std::vector<int>& slot_ids,
                          const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                          const std::vector<std::uint32_t>& next_k_draft,
                          std::vector<GpuModelState>& slot_states,
                          std::vector<std::vector<int>>* out_tokens,
                          std::vector<std::vector<int>>* out_next_drafts,
                          std::vector<std::uint32_t>* out_accepted);

 private:
  bool try_run_decode_batch_graph(const std::vector<int>& slot_ids,
                                  const std::vector<std::uint32_t>& positions,
                                  std::vector<GpuModelState>& slot_states,
                                  std::vector<std::unique_ptr<GpuPleRuntime>>& ples, bool ple_env,
                                  std::vector<int>* out_tokens,
                                  std::vector<std::vector<float>>* out_logits);
  bool try_run_mtp_batch_graph(const std::vector<int>& slot_ids,
                               const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                               const std::vector<std::uint32_t>& next_k_draft,
                               std::vector<GpuModelState>& slot_states,
                               std::vector<std::unique_ptr<GpuPleRuntime>>& ples, bool ple_env,
                               std::vector<std::vector<int>>* out_tokens,
                               std::vector<std::vector<int>>* out_next_drafts,
                               std::vector<std::uint32_t>* out_accepted);
  void init_embedding();
  void init_embedding_decode(void* row_raw, float* partial, float* dst_stack, int token_idx = 0);
  void run_layer(std::uint32_t l);
  void run_layer_graph(std::uint32_t l, bool skip_ple);
  void run_layer_verify_graph(std::uint32_t l);
  void preload_graph_weights();
  void finish_graph(TpDecodeGraphCache& gc);
  bool try_run_decode_graph();
  bool try_run_verify_graph(bool capture_snaps, std::uint32_t snap_count);
  void load_mixer(std::uint32_t l, bool full, const std::string& prefix,
                  std::uint32_t plan_layer = UINT32_MAX);
  void load_moe(std::uint32_t l, std::uint32_t plan_layer = UINT32_MAX);
  std::uint32_t last_full_layer_idx() const;
  void run_target_layers_only(bool capture_snaps, std::uint32_t snap_count);
  std::vector<int> finish_multi_argmax(std::size_t count);
  int lm_head_single_argmax(const float* d_final_vec);
  void embed_single_token(int tok_id, float* d_emb_out);
  bool try_run_mtp_one_graph(const float* d_in_stack, int tok_id, std::uint32_t mtp_pos,
                             bool kv_only, float* d_out_stack, int* out_tok);
  void run_mtp_one(const float* d_in_stack, int tok_id, std::uint32_t mtp_pos, bool kv_only,
                   float* d_out_stack, int* out_tok, bool preload_weights = true);
  void rollback_target_state(std::uint32_t new_pos, std::uint32_t snap_idx);
  struct FullLayout {
    std::uint32_t heads_local = 0;
    std::uint32_t q_head_base = 0;
    std::uint32_t kv_heads_local = 0;
    std::uint32_t kv_head_base = 0;
    std::uint32_t gqa = 1;
    std::uint64_t kv_local_dim = 0;
    bool valid = false;
  };
  FullLayout compute_full_layout(std::uint32_t l);
  void state_cache_prepare(std::uint32_t max_pos, int dev, const FullLayout& layout);
  void state_cache_commit();
  void prepare_state(std::uint32_t l, bool full);
  void writeback_state(std::uint32_t l, bool full);
  void launch_expand_kv(FullW& w, std::uint32_t p_begin, std::uint32_t p_count);
  void gdn_step(const float* xn, float* out);
  void gdn_batch_step(const float* Xb, float* out_b);
  void full_attn_step(std::uint32_t pos, const float* xn, float* out);
  void full_attn_step_dpos(const float* xn, float* out);
  void full_attn_batch_step(const float* Xb, float* out_b);
  void full_attn_batch_step_dpos(const float* Xb, float* out_b);
  void moe_step(const float* xn, float* out);
  void moe_batch_step(const float* Xb, float* out_b);
  bool dev_route_prepare();
  void ensure_batch_buffers();
  void allreduce_batch(float* buf, std::size_t n_floats);
  void gemv_multi_allreduce_overlap(const DevWeight& w, const float* in_b, std::size_t in_stride,
                                    float* out_b, std::size_t ntok);
  void slice_gemv_multi(const RawExps& r, const void* dslice, const float* x, std::int64_t m,
                        float* y) const;
  void slice_gemv_multi_xf16(const RawExps& r, const void* dslice, const void* x_f16,
                             std::int64_t m, float* y) const;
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
  DevPool* ppool_ptr_ = &ppool_;
  DevPool* lpool_ptr_ = &lpool_;
  cudaStream_t stream_ = nullptr;
  bool graph_dpos_mode_ = false;
  const std::int32_t* d_pos_ = nullptr;
  std::uint32_t graph_cap_pos_ = 0;
  bool graph_attn_fast_ = false;
  bool graph_qsa_active_ = false;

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
  // M12-1：TP 状态缓存标志/统计。
  bool use_state_cache_ = false;
  bool state_cache_hit_ = false;
  bool state_cache_resident_ = false;
  std::size_t state_upload_bytes_ = 0;
  std::size_t state_writeback_bytes_ = 0;
  std::size_t state_cache_saved_bytes_ = 0;
  // M12-2：TP 专家 VRAM 缓存 epoch（每次 run 递增）、预算/设备缓存与起始计数快照。
  std::uint64_t expert_epoch_ = 0;
  std::size_t expert_budget_ = 0;
  int expert_dev_ = -1;
  GpuTpExpertCacheInfo expert_t0_info_{};
  // M13-P0：设备端路由 decode（per-call 标志/缓冲；runtime 为进程级单例 tp_devroute_runtime）。
  bool dev_route_ = false;
  float* dr_prod_ = nullptr;
  std::int32_t* dr_err_ = nullptr;
  std::uint32_t cur_layer_ = 0;
  FullLayout full_layout_;
  // M12-1：预填批处理缓冲（ppool，整次前向复用）。
  bool batch_ready_ = false;
  float** stacks_dev_ = nullptr;
  float* b_mixed_ = nullptr;
  float* b_mixer_out_ = nullptr;
  float* b_inject_a_ = nullptr;
  float* b_xb_ = nullptr;
  float* b_inject_f_ = nullptr;
  float* b_out_ = nullptr;
  float* b_xn_ = nullptr;
  float* b_lo_ = nullptr;
  std::uint64_t rounds_start_ = 0;
  std::uint64_t bytes_start_ = 0;
  // M7-3：TP 权重缓存 pin / epoch / 调用前计数快照。
  std::vector<TpCacheEntry*> pinned_entries_;
  std::uint64_t epoch_ = 0;
  GpuTpWeightCacheInfo cache_t0_info_{};

  Clock::time_point run_t0_;
  bool cur_full_ = false;
  // M14-1：TP 路径 HC Q8_0 权重直读（默认开，PT10_HC_Q8_DIRECT=0 退回 F32 展开路径）；
  // prefill 批处理使用 ppool_ 复用 scratch（逐层覆写，不持久驻留 F32）。
  bool hc_q8_direct_ = true;
  float* hc8_scr_up_ = nullptr;
  std::size_t hc8_scr_up_n_ = 0;
  float* hc8_scr_di_ = nullptr;
  std::size_t hc8_scr_di_n_ = 0;
  // M14-2：GDN 线性注意力按头 TP 切分（opt-in，PT10_GPU_TP_GDN_SHARD=1 启用）。
  bool gdn_shard_ = false;
  std::uint32_t gdn_k_heads_local_ = 0;
  std::uint32_t gdn_k_head_base_ = 0;
  std::uint32_t gdn_v_heads_local_ = 0;
  std::uint32_t gdn_v_head_base_ = 0;
  std::uint32_t gdn_kd_local_ = 0;
  std::uint32_t gdn_vd_local_ = 0;
  std::uint32_t gdn_conv_ch_local_ = 0;
  // M16: GDN 回滚快照捕获标志
  bool capture_gdn_snaps_ = false;
  std::uint32_t gdn_snap_count_ = 0;
  // M16: MTP blk.40 预加载权重缓存（单次调用内跨步复用）
  struct MtpLayerCache {
    bool loaded = false;
    std::uint32_t mtp_layer = 0;
    std::uint32_t plan_layer = 0;
    float* enorm = nullptr;
    float* hnorm = nullptr;
    DevWeight fc_emb;
    DevWeight fc_hid;
    float* nm_a = nullptr;
    float* nm_f = nullptr;
    float* nm_head = nullptr;
    const void* hc_up_q8[3] = {nullptr, nullptr, nullptr};
    const void* hc_di_q8[3] = {nullptr, nullptr, nullptr};
    const void* hc_inj_q8[2] = {nullptr, nullptr};
    const float* hc_up_f32[3] = {nullptr, nullptr, nullptr};
    const float* hc_di_f32[3] = {nullptr, nullptr, nullptr};
    const float* hc_inj_f32[2] = {nullptr, nullptr};
    WInfo lm_head;
  };
  MtpLayerCache mtp_cache_;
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

// M14-2：零重排命中缓存上传（仅 cache miss 时调用 pack_fn 构造切片字节；命中时零 host 分配/拷贝）。
template <typename PackFn>
DevWeight TpFastForward::upload_cached_lazy(const HostFull& hf, std::uint64_t rows_begin,
                                            std::uint64_t rows_end, std::uint64_t cols_begin,
                                            std::uint64_t cols_end, std::uint64_t local_rows,
                                            std::uint64_t local_cols, std::size_t local_n_bytes,
                                            DevPool& pool, const char* what,
                                            const std::string& name, bool need_f32,
                                            const char* role_tag, PackFn&& pack_fn) {
  const std::uint64_t nelem = local_rows * local_cols;
  const bool to_f32 = need_f32 || hf.dtype == DType::F16 || hf.dtype == DType::BF16;
  std::size_t cache_bytes = 0;
  if (hf.dtype == DType::F32) {
    if (local_n_bytes != nelem * sizeof(float)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: F32 sliced weight byte size mismatch ") + what, name);
    }
    cache_bytes = local_n_bytes;
  } else if (hf.dtype == DType::F16 || hf.dtype == DType::BF16) {
    if (local_n_bytes != nelem * 2) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: 16-bit sliced weight byte size mismatch ") + what,
                  name);
    }
    cache_bytes = static_cast<std::size_t>(nelem * sizeof(float));
  } else if (is_quant_gemv_dtype(hf.dtype)) {
    const std::size_t rb = row_bytes_or_throw(hf.dtype, local_cols, what, name);
    if (static_cast<std::uint64_t>(rb) * local_rows != local_n_bytes) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: quantized sliced weight byte geometry mismatch ") +
                      what,
                  name);
    }
    cache_bytes = to_f32 ? static_cast<std::size_t>(nelem * sizeof(float)) : local_n_bytes;
  } else {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model tp: sliced weight dtype not supported on GPU path: ") + what,
                name + " dtype=" + to_string(hf.dtype));
  }

  HostWeight meta;
  meta.data = nullptr;
  meta.n_bytes = local_n_bytes;
  meta.dtype = hf.dtype;
  meta.rows = local_rows;
  meta.cols = local_cols;

  const int dev = tp_current_cuda_device();
  const std::size_t budget = tp_weight_cache_budget_bytes();
  const std::uint64_t digest = tp_host_weight_digest(hf.data, hf.n_bytes);
  const std::string role = std::string(to_f32 ? "tp-f32" : "tp-native") + role_tag;
  const std::string key = make_tp_weight_key(dev, &w_, name, rows_begin, rows_end, cols_begin,
                                             cols_end, meta, role.c_str(), digest);

  TpWeightCache& wc = tp_weight_cache();
  std::vector<std::uint8_t> packed_buf;
  {
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    if (dev < 0 || budget == 0) {
      wc.misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += local_n_bytes;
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
        packed_buf.resize(local_n_bytes);
        pack_fn(packed_buf.data());
        DevWeight w;
        w.rows = local_rows;
        w.cols = local_cols;
        try {
          if (!to_f32) {
            h2d(dst, packed_buf.data(), cache_bytes, what, true);
            if (hf.dtype == DType::F32) {
              w.f32 = static_cast<float*>(dst);
              w.dtype = DType::F32;
            } else {
              w.raw = dst;
              w.dtype = hf.dtype;
            }
          } else if (hf.dtype == DType::F32) {
            h2d(dst, packed_buf.data(), cache_bytes, what, true);
            w.f32 = static_cast<float*>(dst);
            w.dtype = DType::F32;
          } else {
            float* dst32 = static_cast<float*>(dst);
            void* tmp = pool.alloc(local_n_bytes, what);
            h2d(tmp, packed_buf.data(), local_n_bytes, what, true);
            if (hf.dtype == DType::F16 || hf.dtype == DType::BF16) {
              if (hf.dtype == DType::BF16) {
                glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                       static_cast<std::int64_t>(nelem), nullptr);
              } else {
                glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(tmp), dst32,
                                      static_cast<std::int64_t>(nelem), nullptr);
              }
            } else {
              kernels::dequant_row(tmp, hf.dtype, static_cast<std::int64_t>(nelem), dst32,
                                   nullptr);
            }
            w.f32 = dst32;
            w.dtype = DType::F32;
          }
        } catch (...) {
          tp_cache_slot_rollback_locked(wc, slab, off, tp_current_cuda_device());
          throw;
        }
        TpCacheEntry* ent = tp_cache_insert_locked(wc, key, w, cache_bytes, local_n_bytes, epoch_,
                                                   slab, off);
        pinned_entries_.push_back(ent);
        return w;
      }
      wc.misses += 1;
      wc.fallbacks += 1;
      wc.fallback_bytes += local_n_bytes;
    }
  }
  packed_buf.resize(local_n_bytes);
  pack_fn(packed_buf.data());
  meta.data = packed_buf.data();
  DevWeight fb = upload(meta, pool, what, name, true);
  if (need_f32) ensure_f32(fb, pool, what);
  return fb;
}

WInfo TpFastForward::get_weight(const std::string& name, std::uint64_t full_rows,
                                std::uint64_t full_cols, DevPool& pool, const char* what,
                                const std::string* view_name_override) {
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
  const std::string& view_name = view_name_override != nullptr ? *view_name_override : name;
  const parallel::TpWeightView v = tp_.view(view_name, full_cols, full_rows);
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
    const std::size_t n_bytes = static_cast<std::size_t>(sv.local_rows) * sv.row_bytes;
    if (sv.contiguous) {
      HostWeight lh;
      lh.rows = info.local_rows;
      lh.cols = info.local_cols;
      lh.dtype = sv.dtype;
      lh.n_bytes = n_bytes;
      lh.data = sv.base + sv.rows_begin * sv.src_row_bytes;
      info.w = upload_cached(lh, info.rows_begin, info.rows_end, info.cols_begin, info.cols_end,
                             pool, what, name, false, false);
    } else {
      info.w = upload_cached_lazy(hf, info.rows_begin, info.rows_end, info.cols_begin,
                                  info.cols_end, info.local_rows, info.local_cols, n_bytes, pool,
                                  what, name, false, "-colsplit",
                                  [&](std::uint8_t* dst) { sv.pack_rows(dst); });
    }
  } else {
    if (hf.dtype != DType::F32) {
      throw Error(Error::Code::Unsupported,
                  std::string("gpu_model tp: generic weight table only supports F32: ") + what,
                  name + " dtype=" + to_string(hf.dtype));
    }
    const std::uint64_t src_row_bytes = full_cols * sizeof(float);
    const std::uint64_t row_bytes = info.local_cols * sizeof(float);
    const std::size_t n_bytes = static_cast<std::size_t>(info.local_rows * row_bytes);
    const std::uint8_t* base = static_cast<const std::uint8_t*>(hf.data);
    if (info.cols_begin == 0 && info.cols_end == full_cols) {
      HostWeight lh;
      lh.rows = info.local_rows;
      lh.cols = info.local_cols;
      lh.dtype = DType::F32;
      lh.n_bytes = n_bytes;
      lh.data = base + info.rows_begin * src_row_bytes;
      info.w = upload_cached(lh, info.rows_begin, info.rows_end, info.cols_begin, info.cols_end,
                             pool, what, name, false, false);
    } else {
      info.w = upload_cached_lazy(
          hf, info.rows_begin, info.rows_end, info.cols_begin, info.cols_end, info.local_rows,
          info.local_cols, n_bytes, pool, what, name, false, "-colsplit",
          [&](std::uint8_t* dst) {
            for (std::uint64_t r = 0; r < info.local_rows; ++r) {
              std::memcpy(dst + r * row_bytes,
                          base + (info.rows_begin + r) * src_row_bytes +
                              info.cols_begin * sizeof(float),
                          static_cast<std::size_t>(row_bytes));
            }
          });
    }
  }
  return info;
}

DevWeight TpFastForward::load_col_slice(const std::string& name, std::uint64_t full_rows,
                                        std::uint64_t full_cols, std::uint64_t cols_begin,
                                        std::uint64_t cols_end, DevPool& pool, const char* what) {
  HostFull hf;
  if (!host_full(name, hf)) {
    throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what, name);
  }
  if (hf.rows != full_rows || hf.cols != full_cols || cols_begin >= cols_end ||
      cols_end > full_cols) {
    throw Error(Error::Code::Contract,
                std::string("gpu_model tp: col slice geometry mismatch ") + what, name);
  }
  const std::uint64_t local_cols = cols_end - cols_begin;
  if (gwt_ != nullptr) {
    GgufWeightTable::RawSliceView sv;
    if (!gwt_->raw_slice_view(name, 0, full_rows, cols_begin, cols_end, sv)) {
      throw Error(Error::Code::Contract,
                  std::string("gpu_model tp: col slice raw view missing ") + what, name);
    }
    const std::size_t n_bytes = static_cast<std::size_t>(sv.local_rows) * sv.row_bytes;
    return upload_cached_lazy(hf, 0, full_rows, cols_begin, cols_end, full_rows, local_cols,
                              n_bytes, pool, what, name, false, "-cslice",
                              [&](std::uint8_t* dst) { sv.pack_rows(dst); });
  }
  if (hf.dtype != DType::F32) {
    throw Error(Error::Code::Unsupported,
                std::string("gpu_model tp: generic col slice only supports F32: ") + what, name);
  }
  const std::uint64_t src_rb = full_cols * sizeof(float);
  const std::uint64_t dst_rb = local_cols * sizeof(float);
  const std::size_t n_bytes = static_cast<std::size_t>(full_rows * dst_rb);
  const std::uint8_t* base = static_cast<const std::uint8_t*>(hf.data);
  return upload_cached_lazy(hf, 0, full_rows, cols_begin, cols_end, full_rows, local_cols, n_bytes,
                            pool, what, name, false, "-cslice", [&](std::uint8_t* dst) {
                              for (std::uint64_t r = 0; r < full_rows; ++r) {
                                std::memcpy(dst + r * dst_rb,
                                            base + r * src_rb + cols_begin * sizeof(float),
                                            static_cast<std::size_t>(dst_rb));
                              }
                            });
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
  r.name_hash = tp_fnv1a_update(name.data(), name.size(), 1469598103934665603ull);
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
  const PrefillCublasMode cublas_mode = parse_prefill_cublas_mode();
  if (cublas_mode != PrefillCublasMode::Off && m >= 16 && r.rows_per_expert > 0 && r.cols > 0) {
    // MoE SwiGLU 中间激活幅值动态范围较大，FP16 截断会引入贪心漂移，故专家 GEMM 统一走 FP32 SGEMM。
    if (r.dtype == DType::F32) {
      prefill::cublas_gemm_nt(static_cast<const float*>(dslice),
                              static_cast<std::int64_t>(r.rows_per_expert),
                              static_cast<std::int64_t>(r.cols), x, m, y, /*use_fp16=*/false,
                              nullptr);
      return;
    }
    if (kernels::gemv_block_bytes(r.dtype) > 0) {
      const std::size_t n_elems =
          static_cast<std::size_t>(r.rows_per_expert) * static_cast<std::size_t>(r.cols);
      float* w_tmp = prefill::cublas_f32_scratch(n_elems);
      kernels::dequant_row(dslice, r.dtype, static_cast<std::int64_t>(n_elems), w_tmp, nullptr);
      prefill::cublas_gemm_nt(w_tmp, static_cast<std::int64_t>(r.rows_per_expert),
                              static_cast<std::int64_t>(r.cols), x, m, y, /*use_fp16=*/false,
                              nullptr);
      return;
    }
  }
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

void TpFastForward::slice_gemv_multi_xf16(const RawExps& r, const void* dslice, const void* x_f16,
                                          std::int64_t m, float* y) const {
  if (r.dtype == DType::F32) {
    prefill::cublas_gemm_nt_wf32_xf16(static_cast<const float*>(dslice),
                                      static_cast<std::int64_t>(r.rows_per_expert),
                                      static_cast<std::int64_t>(r.cols), x_f16, m, y, nullptr);
    return;
  }
  const std::size_t n_elems =
      static_cast<std::size_t>(r.rows_per_expert) * static_cast<std::size_t>(r.cols);
  void* w_f16 = prefill::cublas_f16_scratch(n_elems);
  kernels::dequant_row_f16(dslice, r.dtype, static_cast<std::int64_t>(n_elems), w_f16, nullptr);
  prefill::cublas_gemm_nt_wf16_xf16(w_f16, static_cast<std::int64_t>(r.rows_per_expert),
                                    static_cast<std::int64_t>(r.cols), x_f16, m, y, nullptr);
}

const void* TpFastForward::expert_slice(const RawExps& r, std::uint64_t e,
                                        std::unordered_map<std::uint64_t, const void*>& cache,
                                        const char* what) {
  auto it = cache.find(e);
  if (it != cache.end()) return it->second;
  const std::size_t bytes = r.expert_bytes();
  const std::size_t budget = expert_budget_;
  const int dev = expert_dev_;
  if (budget > 0 && dev >= 0) {
    const std::uint8_t* src = r.data + e * bytes;
    TpExpertKey key;
    key.table = reinterpret_cast<std::uintptr_t>(&w_);
    key.data = reinterpret_cast<std::uintptr_t>(r.data);
    key.name_hash = r.name_hash;
    key.digest = tp_host_slice_digest(src, bytes);
    key.expert = e;
    key.rows_per_expert = r.rows_per_expert;
    key.cols = r.cols;
    key.row_bytes = r.row_bytes;
    key.dtype = static_cast<std::uint32_t>(r.dtype);
    key.dev = dev;
    TpExpertCache& ec = tp_expert_cache();
    void* ptr = nullptr;
    {
      std::lock_guard<std::recursive_mutex> lk(ec.mu);
      tp_expert_cache_sync_device_locked(ec, dev);
      auto hit = ec.index.find(key);
      if (hit != ec.index.end()) {
        auto eit = hit->second;
        eit->last_epoch = expert_epoch_;
        ec.lru.splice(ec.lru.begin(), ec.lru, eit);
        ec.hits += 1;
        ec.bytes_saved += eit->bytes;
        ptr = static_cast<unsigned char*>(eit->slab->ptr) + eit->offset;
      } else {
        TpExpertSlab* slab = nullptr;
        std::size_t off = 0;
        std::size_t aligned = 0;
        if (tp_expert_alloc_locked(ec, bytes, expert_epoch_, budget, dev, &slab, &off, &aligned)) {
          ptr = static_cast<unsigned char*>(slab->ptr) + off;
          try {
            h2d(ptr, src, bytes, what);
          } catch (...) {
            tp_expert_release_slot_locked(ec, slab, off, aligned);
            throw;
          }
          TpExpertEntry ent;
          ent.key = key;
          ent.slab = slab;
          ent.offset = off;
          ent.bytes = bytes;
          ent.aligned = aligned;
          ent.last_epoch = expert_epoch_;
          ec.lru.push_front(ent);
          ec.index.emplace(key, ec.lru.begin());
          ec.entry_bytes += bytes;
          ec.misses += 1;
        } else {
          ec.misses += 1;
          ec.fallbacks += 1;
          ec.fallback_bytes += bytes;
          ptr = nullptr;
        }
      }
    }
    if (ptr != nullptr) {
      cache.emplace(e, ptr);
      ++expert_slices_;
      return ptr;
    }
  }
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
  const std::size_t ntok = tokens_.size();
  auto fill_row = [&](std::size_t t, float* dst) {
    const int token = tokens_[t];
    if (token < 0 || static_cast<std::uint64_t>(token) >= g_.vocab) {
      throw Error(Error::Code::InvalidArgument, "gpu_model tp: token id out of vocab");
    }
    const std::uint64_t utok = static_cast<std::uint64_t>(token);
    if (utok >= emb_rb && utok < emb_re) {
      const void* src_row = static_cast<const std::uint8_t*>(h.data) + utok * rb;
      if (h.dtype == DType::F32) {
        h2d(dst, src_row, hidden * sizeof(float), "tp emb row H2D");
      } else if (h.dtype == DType::F16 || h.dtype == DType::BF16) {
        h2d(row_raw, src_row, rb, "tp emb row H2D");
        if (h.dtype == DType::BF16) {
          glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(row_raw), dst, hidden,
                                 nullptr);
        } else {
          glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_raw), dst, hidden, nullptr);
        }
      } else {
        h2d(row_raw, src_row, rb, "tp emb row H2D");
        kernels::dequant_row(row_raw, h.dtype, static_cast<std::int64_t>(hidden), dst, nullptr);
      }
    } else {
      glue::zero_fill(dst, hidden);
    }
  };
  // M12-1：批量路径下 VocabSplit/RowSplit embedding 的每 token allreduce 合并为整块一次
  // allreduce_batch（逐元素固定 rank 升序求和，与逐 token 逐位一致）；短序列/关闭时走旧路径。
  const bool batch_emb = moe_batch_enabled_ && emb_split && ntok > 1;
  if (batch_emb) {
    float* emb_b = palloc(ntok * hidden, "tp_emb_partial_batch");
    for (std::size_t t = 0; t < ntok; ++t) fill_row(t, emb_b + t * hidden);
    allreduce_batch(emb_b, ntok * hidden);
    if (pt10::vision::has_active_embeddings()) {
      std::size_t vis_idx = 0;
      for (std::size_t t = 0; t < ntok; ++t) {
        if (tokens_[t] == pt10::vision::kImagePadTokenId) {
          if (const float* vrow = pt10::vision::lookup_active_embedding(vis_idx++, hidden)) {
            h2d(emb_b + t * hidden, vrow, hidden * sizeof(float), "tp vision emb inject");
          }
        }
      }
    }
    for (std::size_t t = 0; t < ntok; ++t) {
      glue::broadcast_row(emb_b + t * hidden, stacks_[t], g_.hc_streams, hidden, nullptr);
    }
  } else {
    float* partial = palloc(hidden, "tp_emb_partial");
    std::size_t vis_idx = 0;
    const bool has_vis = pt10::vision::has_active_embeddings();
    for (std::size_t t = 0; t < ntok; ++t) {
      fill_row(t, partial);
      if (emb_split) {
        parallel::tp_allreduce_sum(rt_, partial, hidden);
      }
      if (has_vis && tokens_[t] == pt10::vision::kImagePadTokenId) {
        if (const float* vrow = pt10::vision::lookup_active_embedding(vis_idx++, hidden)) {
          h2d(partial, vrow, hidden * sizeof(float), "tp vision emb inject");
        }
      }
      glue::broadcast_row(partial, stacks_[t], g_.hc_streams, hidden, nullptr);
    }
  }
}

void TpFastForward::init_embedding_decode(void* row_raw, float* partial, float* dst_stack,
                                          int token_idx) {
  const std::uint32_t hidden = g_.hidden;
  const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
  HostFull h;
  if (!host_full(tok_name, h)) {
    throw Error(Error::Code::Contract, "gpu_model tp: missing weight", "token_embd");
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, hidden, "token_embd", tok_name);
  const parallel::TpWeightView v = tp_.view(tok_name, hidden, g_.vocab);
  const bool emb_split = v.mode == parallel::TpShardMode::VocabSplit ||
                         v.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t emb_rb = emb_split ? v.rows_begin : 0;
  const std::uint64_t emb_re = emb_split ? v.rows_end : g_.vocab;
  const int token = tokens_[static_cast<std::size_t>(token_idx)];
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
                               stream_);
      } else {
        glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_raw), partial, hidden,
                              stream_);
      }
    } else {
      h2d(row_raw, src_row, rb, "tp emb row H2D");
      kernels::dequant_row(row_raw, h.dtype, static_cast<std::int64_t>(hidden), partial, stream_);
    }
  } else {
    glue::zero_fill(partial, hidden, stream_);
  }
  if (emb_split) {
    parallel::tp_allreduce_sum(rt_, partial, hidden);
  }
  glue::broadcast_row(partial, dst_stack, g_.hc_streams, hidden, stream_);
}

// ---- 层内权重 ----

void TpFastForward::load_mixer(std::uint32_t l, bool full, const std::string& prefix,
                               std::uint32_t plan_layer) {
  const std::uint32_t pl = (plan_layer == UINT32_MAX) ? l : plan_layer;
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
    const std::string q_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::AttnQ);
    WInfo qinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnQ),
                             2 * q_dim, hidden, lpool_, "attn_q.weight",
                             pl != l ? &q_plan : nullptr);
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
    const std::string k_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::AttnK);
    WInfo kinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnK), kv_dim,
                             hidden, lpool_, "attn_k.weight", pl != l ? &k_plan : nullptr);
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

    const std::string v_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::AttnV);
    WInfo vinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnV), kv_dim,
                             hidden, lpool_, "attn_v.weight", pl != l ? &v_plan : nullptr);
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
    const std::string o_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::AttnO);
    WInfo oinfo = get_weight(adapter_->tensor_name(p_, l, arch::TensorRole::AttnO), hidden,
                             q_dim, lpool_, "attn_output.weight", pl != l ? &o_plan : nullptr);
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
    if (w.kv_local_dim != kv_elems) {
      throw Error(Error::Code::Internal, "gpu_model tp: kv_local_dim mismatch");
    }
    // M12-1：KV/rep 设备状态由 prepare_state 从 TpStateCache（或回退临时缓冲）挂接。
    w.kv_keys = nullptr;
    w.kv_values = nullptr;
    w.rep_keys = nullptr;
    w.rep_values = nullptr;
    if (graph_dpos_mode_) {
      w.k_cur = lalloc(w.kv_local_dim, "tp_full_k_cur");
      w.v_cur = lalloc(w.kv_local_dim, "tp_full_v_cur");
      if (g_.indexer) {
        w.ik_cur = lalloc(g_.idx_dim, "tp_full_ik_cur");
      }
    }
    if (g_.indexer) {
      w.idx_q_buf = lalloc(static_cast<std::size_t>(g_.idx_heads) * g_.idx_dim, "tp_full_idx_q");
      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
      const std::uint32_t eff_max_pos = graph_dpos_mode_ ? graph_cap_pos_ : max_pos_;
      w.qsa_nblocks_max = (eff_max_pos > 0 ? (eff_max_pos - 1) / compress + 1 : 1);
      w.qsa_scores = lalloc(w.qsa_nblocks_max, "tp_full_qsa_scores");
      w.qsa_picked = static_cast<int*>(
          lpool_ptr_->alloc(w.qsa_nblocks_max * sizeof(int), "tp_full_qsa_picked"));
      w.qsa_count = static_cast<std::int64_t*>(
          lpool_ptr_->alloc(sizeof(std::int64_t), "tp_full_qsa_count"));
      w.pos_mask = static_cast<unsigned char*>(
          lpool_ptr_->alloc(eff_max_pos, "tp_full_pos_mask"));
    }
  } else {
    GdnW& w = gdn_;
    w = GdnW{};
    const std::uint64_t kd = g_.kd;
    const std::uint64_t vd = g_.vd;
    const std::uint64_t conv_ch = g_.conv_ch;
    const std::uint32_t v_heads = g_.gdn_v_heads;
    const std::uint32_t hd_k = g_.gdn_hd_k;
    const std::uint32_t hd_v = g_.gdn_hd_v;
    const std::uint64_t kd_l = gdn_kd_local_;
    const std::uint64_t vd_l = gdn_vd_local_;
    const std::uint64_t conv_ch_l = gdn_conv_ch_local_;
    const std::uint32_t v_heads_l = gdn_v_heads_local_;
    const bool gguf_align = qwen4_gguf_align_enabled();
    const std::uint32_t k_heads = g_.gdn_k_heads;
    const std::uint32_t per_key = (k_heads > 0 && v_heads % k_heads == 0) ? (v_heads / k_heads) : 1;
    const std::uint32_t k_heads_l = static_cast<std::uint32_t>(kd_l / hd_k);
    if (!gdn_shard_) {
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
      if (gguf_align) {
        const std::string an = adapter_->tensor_name(p_, l, arch::TensorRole::GdnAlog);
        HostFull hf;
        if (!host_full(an, hf) || hf.rows * hf.cols != v_heads || hf.dtype != DType::F32) {
          throw Error(Error::Code::Contract, "gpu_model tp: gdn ssm_a aligned shape/dtype", an);
        }
        const float* src_f = static_cast<const float*>(hf.data);
        DevWeight dw = upload_cached_lazy(
            hf, 0, v_heads, 0, 1, 1, v_heads, static_cast<std::size_t>(v_heads) * sizeof(float),
            lpool_, "ssm_a", an, true, "-alog-align", [&](std::uint8_t* dst) {
              float* out_f = reinterpret_cast<float*>(dst);
              for (std::uint32_t i = 0; i < v_heads; ++i) {
                const float v = src_f[i];
                out_f[i] = (v < 0.0f) ? std::log(-v) : v;
              }
            });
        w.a_log = dw.f32;
      } else {
        w.a_log = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnAlog), v_heads,
                               lpool_, "ssm_a", true);
      }
      w.dt_bias = load_f32_vec(layer_dt_bias_name(prefix), v_heads, lpool_, "ssm_dt.bias", false);
    } else {
      const std::uint64_t rank = tp_.tp_rank();
      const std::uint64_t tp_n = tp_.tp();
      const std::uint64_t k_off = static_cast<std::uint64_t>(gdn_k_head_base_) * hd_k;
      const std::uint64_t v_off = static_cast<std::uint64_t>(gdn_v_head_base_) * hd_v;
      const std::uint64_t v_chunk_elems = static_cast<std::uint64_t>(k_heads_l) * hd_v;
      // 1) attn_qkv_gate.weight [2*kd + 2*vd, hidden] -> [Q_l | K_l | V_l | Z_l]
      {
        const std::string qn = adapter_->tensor_name(p_, l, arch::TensorRole::GdnQkv);
        HostFull hf;
        if (!host_full(qn, hf) || hf.rows != 2 * kd + 2 * vd || hf.cols != hidden) {
          throw Error(Error::Code::Contract, "gpu_model tp: gdn attn_qkv_gate shape/missing", qn);
        }
        const std::size_t rb = row_bytes_or_throw(hf.dtype, hidden, "attn_qkv_gate.weight", qn);
        const std::uint64_t lrows = 2 * kd_l + 2 * vd_l;
        const std::uint8_t* src = static_cast<const std::uint8_t*>(hf.data);
        w.qkvz = upload_cached_lazy(
            hf, rank, tp_n, 0, hidden, lrows, hidden, static_cast<std::size_t>(lrows) * rb, lpool_,
            "attn_qkv_gate.weight", qn, false, gguf_align ? "-gdnqkvz-align" : "-gdnqkvz",
            [&](std::uint8_t* dst) {
              std::size_t off = 0;
              std::memcpy(dst + off, src + k_off * rb, kd_l * rb);
              off += kd_l * rb;
              std::memcpy(dst + off, src + (kd + k_off) * rb, kd_l * rb);
              off += kd_l * rb;
              if (gguf_align) {
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gv_off =
                      static_cast<std::uint64_t>(g * k_heads + gdn_k_head_base_) * hd_v;
                  std::memcpy(dst + off, src + (2 * kd + gv_off) * rb, v_chunk_elems * rb);
                  off += v_chunk_elems * rb;
                }
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gv_off =
                      static_cast<std::uint64_t>(g * k_heads + gdn_k_head_base_) * hd_v;
                  std::memcpy(dst + off, src + (2 * kd + vd + gv_off) * rb, v_chunk_elems * rb);
                  off += v_chunk_elems * rb;
                }
              } else {
                std::memcpy(dst + off, src + (2 * kd + v_off) * rb, vd_l * rb);
                off += vd_l * rb;
                std::memcpy(dst + off, src + (2 * kd + vd + v_off) * rb, vd_l * rb);
              }
            });
      }
      // 2) ssm_beta_alpha.weight [2*v_heads, hidden] -> [beta_l | alpha_l]
      {
        const std::string bn = adapter_->tensor_name(p_, l, arch::TensorRole::GdnDown);
        HostFull hf;
        if (!host_full(bn, hf) || hf.rows != 2ull * v_heads || hf.cols != hidden) {
          throw Error(Error::Code::Contract, "gpu_model tp: gdn ssm_beta_alpha shape/missing", bn);
        }
        const std::size_t rb = row_bytes_or_throw(hf.dtype, hidden, "ssm_beta_alpha.weight", bn);
        const std::uint64_t lrows = 2ull * v_heads_l;
        const std::uint8_t* src = static_cast<const std::uint8_t*>(hf.data);
        w.beta_alpha = upload_cached_lazy(
            hf, rank, tp_n, 0, hidden, lrows, hidden, static_cast<std::size_t>(lrows) * rb, lpool_,
            "ssm_beta_alpha.weight", bn, false, gguf_align ? "-gdnba-align" : "-gdnba",
            [&](std::uint8_t* dst) {
              if (gguf_align) {
                std::size_t off = 0;
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gh = g * k_heads + gdn_k_head_base_;
                  std::memcpy(dst + off, src + gh * rb, k_heads_l * rb);
                  off += k_heads_l * rb;
                }
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gh = g * k_heads + gdn_k_head_base_;
                  std::memcpy(dst + off, src + (v_heads + gh) * rb, k_heads_l * rb);
                  off += k_heads_l * rb;
                }
              } else {
                std::memcpy(dst, src + gdn_v_head_base_ * rb, v_heads_l * rb);
                std::memcpy(dst + v_heads_l * rb, src + (v_heads + gdn_v_head_base_) * rb,
                            v_heads_l * rb);
              }
            });
      }
      // 3) ssm_out.weight [hidden, vd] -> ColSplit
      {
        const std::string on = adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut);
        HostFull hf;
        if (!host_full(on, hf) || hf.rows != hidden || hf.cols != vd) {
          throw Error(Error::Code::Contract, "gpu_model tp: gdn ssm_out shape/missing", on);
        }
        if (gwt_ != nullptr) {
          if (gguf_align) {
            std::vector<GgufWeightTable::RawSliceView> svs(per_key);
            std::size_t dst_rb = 0;
            for (std::uint32_t g = 0; g < per_key; ++g) {
              const std::uint64_t c0 =
                  static_cast<std::uint64_t>(g * k_heads + gdn_k_head_base_) * hd_v;
              const std::uint64_t c1 = c0 + v_chunk_elems;
              if (!gwt_->raw_slice_view(on, 0, hidden, c0, c1, svs[g])) {
                throw Error(Error::Code::Contract,
                            "gpu_model tp: gdn ssm_out tiled raw slice missing", on);
              }
              dst_rb += svs[g].row_bytes;
            }
            const std::size_t n_bytes = static_cast<std::size_t>(hidden) * dst_rb;
            w.ssm_out = upload_cached_lazy(
                hf, rank, tp_n, 0, vd_l, hidden, vd_l, n_bytes, lpool_, "ssm_out.weight", on,
                false, "-gdnout-align", [&](std::uint8_t* dst) {
                  for (std::uint64_t r = 0; r < hidden; ++r) {
                    std::size_t off = 0;
                    for (std::uint32_t g = 0; g < per_key; ++g) {
                      const auto& sv = svs[g];
                      std::memcpy(dst + r * dst_rb + off,
                                  sv.base + (sv.rows_begin + r) * sv.src_row_bytes +
                                      sv.col_byte_offset,
                                  sv.row_bytes);
                      off += sv.row_bytes;
                    }
                  }
                });
          } else {
            GgufWeightTable::RawSliceView sv;
            if (!gwt_->raw_slice_view(on, 0, hidden, v_off, v_off + vd_l, sv)) {
              throw Error(Error::Code::Contract, "gpu_model tp: gdn ssm_out raw slice missing", on);
            }
            const std::size_t n_bytes = static_cast<std::size_t>(sv.local_rows) * sv.row_bytes;
            w.ssm_out = upload_cached_lazy(hf, 0, hidden, v_off, v_off + vd_l, hidden, vd_l, n_bytes,
                                           lpool_, "ssm_out.weight", on, false, "-gdnout",
                                           [&](std::uint8_t* dst) { sv.pack_rows(dst); });
          }
        } else {
          if (hf.dtype != DType::F32) {
            throw Error(Error::Code::Unsupported,
                        "gpu_model tp: gdn ssm_out generic table only supports F32", on);
          }
          const std::size_t src_rb = static_cast<std::size_t>(vd) * sizeof(float);
          const std::size_t dst_rb = static_cast<std::size_t>(vd_l) * sizeof(float);
          const std::uint8_t* src = static_cast<const std::uint8_t*>(hf.data);
          w.ssm_out = upload_cached_lazy(
              hf, rank, tp_n, 0, vd_l, hidden, vd_l,
              static_cast<std::size_t>(hidden) * dst_rb, lpool_, "ssm_out.weight", on, false,
              gguf_align ? "-gdnout-align" : "-gdnout", [&](std::uint8_t* dst) {
                for (std::uint64_t r = 0; r < hidden; ++r) {
                  if (gguf_align) {
                    std::size_t off = 0;
                    for (std::uint32_t g = 0; g < per_key; ++g) {
                      const std::uint64_t c0 =
                          static_cast<std::uint64_t>(g * k_heads + gdn_k_head_base_) * hd_v;
                      std::memcpy(dst + r * dst_rb + off, src + r * src_rb + c0 * sizeof(float),
                                  v_chunk_elems * sizeof(float));
                      off += v_chunk_elems * sizeof(float);
                    }
                  } else {
                    std::memcpy(dst + r * dst_rb, src + r * src_rb + v_off * sizeof(float), dst_rb);
                  }
                }
              });
        }
      }
      // 4) ssm_conv1d.weight [conv_ch * K] -> [Q_l*K | K_l*K | V_l*K]
      auto load_gdn_conv_sliced = [&](const std::string& name, std::uint64_t stride_per_ch,
                                      const char* what, bool required,
                                      const char* tag) -> float* {
        HostFull hf;
        if (!host_full(name, hf)) {
          if (required) {
            throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what,
                        name);
          }
          return nullptr;
        }
        if (hf.rows * hf.cols != conv_ch * stride_per_ch) {
          throw Error(Error::Code::Contract,
                      std::string("gpu_model tp: gdn conv vector mismatch ") + what, name);
        }
        if (hf.dtype != DType::F32 && hf.dtype != DType::F16 && hf.dtype != DType::BF16) {
          throw Error(Error::Code::Unsupported,
                      std::string("gpu_model tp: gdn conv dtype unsupported ") + what, name);
        }
        const std::size_t eb = (hf.dtype == DType::F32) ? 4u : 2u;
        const std::size_t ch_b = static_cast<std::size_t>(stride_per_ch) * eb;
        const std::uint64_t n_local = conv_ch_l * stride_per_ch;
        const std::uint8_t* src = static_cast<const std::uint8_t*>(hf.data);
        DevWeight dw = upload_cached_lazy(
            hf, rank, tp_n, 0, stride_per_ch, 1, n_local, static_cast<std::size_t>(n_local) * eb,
            lpool_, what, name, true, tag, [&](std::uint8_t* dst) {
              std::size_t off = 0;
              std::memcpy(dst + off, src + k_off * ch_b, kd_l * ch_b);
              off += kd_l * ch_b;
              std::memcpy(dst + off, src + (kd + k_off) * ch_b, kd_l * ch_b);
              off += kd_l * ch_b;
              if (gguf_align) {
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gv_off =
                      static_cast<std::uint64_t>(g * k_heads + gdn_k_head_base_) * hd_v;
                  std::memcpy(dst + off, src + (2 * kd + gv_off) * ch_b, v_chunk_elems * ch_b);
                  off += v_chunk_elems * ch_b;
                }
              } else {
                std::memcpy(dst + off, src + (2 * kd + v_off) * ch_b, vd_l * ch_b);
              }
            });
        return dw.f32;
      };
      w.conv_w = load_gdn_conv_sliced(adapter_->tensor_name(p_, l, arch::TensorRole::GdnConvW),
                                      g_.conv_k, "ssm_conv1d.weight", true,
                                      gguf_align ? "-gdnconvw-align" : "-gdnconvw");
      w.conv_b = load_gdn_conv_sliced(adapter_->tensor_name(p_, l, arch::TensorRole::GdnConvB), 1,
                                      "ssm_conv1d.bias", false,
                                      gguf_align ? "-gdnconvb-align" : "-gdnconvb");
      // 5) ssm_a / ssm_dt.bias [v_heads]
      auto load_gdn_vhead_vec = [&](const std::string& name, const char* what,
                                    bool required, bool is_alog) -> float* {
        HostFull hf;
        if (!host_full(name, hf)) {
          if (required) {
            throw Error(Error::Code::Contract, std::string("gpu_model tp: missing weight ") + what,
                        name);
          }
          return nullptr;
        }
        if (hf.rows * hf.cols != v_heads) {
          throw Error(Error::Code::Contract,
                      std::string("gpu_model tp: gdn vhead vector mismatch ") + what, name);
        }
        if (hf.dtype != DType::F32 && hf.dtype != DType::F16 && hf.dtype != DType::BF16) {
          throw Error(Error::Code::Unsupported,
                      std::string("gpu_model tp: gdn vhead dtype unsupported ") + what, name);
        }
        const std::size_t eb = (hf.dtype == DType::F32) ? 4u : 2u;
        const std::uint8_t* src = static_cast<const std::uint8_t*>(hf.data);
        const char* tag = gguf_align ? (is_alog ? "-gdnvh-alog-align" : "-gdnvh-align") : "-gdnvh";
        DevWeight dw = upload_cached_lazy(
            hf, rank, tp_n, 0, 1, 1, v_heads_l,
            static_cast<std::size_t>(v_heads_l) * eb, lpool_, what, name, true, tag,
            [&](std::uint8_t* dst) {
              if (gguf_align) {
                std::size_t off = 0;
                for (std::uint32_t g = 0; g < per_key; ++g) {
                  const std::uint64_t gh = g * k_heads + gdn_k_head_base_;
                  if (is_alog && hf.dtype == DType::F32) {
                    const float* sf = reinterpret_cast<const float*>(src) + gh;
                    float* df = reinterpret_cast<float*>(dst + off);
                    for (std::uint32_t i = 0; i < k_heads_l; ++i) {
                      const float v = sf[i];
                      df[i] = (v < 0.0f) ? std::log(-v) : v;
                    }
                  } else {
                    std::memcpy(dst + off, src + gh * eb, k_heads_l * eb);
                  }
                  off += k_heads_l * eb;
                }
              } else {
                std::memcpy(dst, src + gdn_v_head_base_ * eb, v_heads_l * eb);
              }
            });
        return dw.f32;
      };
      w.a_log = load_gdn_vhead_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnAlog),
                                   "ssm_a", true, true);
      w.dt_bias = load_gdn_vhead_vec(layer_dt_bias_name(prefix), "ssm_dt.bias", false, false);
    }
    w.ssm_norm = load_f32_vec(adapter_->tensor_name(p_, l, arch::TensorRole::GdnNorm), hd_v,
                              lpool_, "ssm_norm.weight", true);
    w.qkvz_out = lalloc(2 * kd_l + 2 * vd_l, "tp_gdn_qkvz_out");
    w.ba = lalloc(2ull * v_heads_l, "tp_gdn_ba");
    w.alpha = lalloc(v_heads_l, "tp_gdn_alpha");
    w.beta = lalloc(v_heads_l, "tp_gdn_beta");
    w.conv_out = lalloc(conv_ch_l, "tp_gdn_conv_out");
    w.qrep = lalloc(static_cast<std::size_t>(v_heads_l) * hd_k, "tp_gdn_qrep");
    w.krep = lalloc(static_cast<std::size_t>(v_heads_l) * hd_k, "tp_gdn_krep");
    w.head_out = lalloc(static_cast<std::size_t>(v_heads_l) * hd_v, "tp_gdn_head_out");
    w.gated = lalloc(vd_l, "tp_gdn_gated");
  }
}

// M13-P0：构建/校验 TP 设备路由表（只对 ntok==1 非批处理 decode 调用；失败自动回退旧路径）。
bool TpFastForward::dev_route_prepare() {
  const arch::MoeDesc& md = p_.moe;
  const std::uint64_t n_experts = md.n_experts;
  const std::uint64_t top_k = md.experts_per_token;
  const std::uint64_t hidden = g_.hidden;
  const std::uint64_t exp_w = md.intermediate;
  if (md.n_experts == 0 || top_k == 0 || exp_w == 0) return false;
  bool has_mtp_moe = false;
  if (const char* mtp_env = std::getenv("PT10_GPU_TP_MTP");
      mtp_env != nullptr && std::strcmp(mtp_env, "1") == 0) {
    HostFull hm;
    const std::string mg =
        adapter_->tensor_name(p_, g_.n_layers, arch::TensorRole::MoeExpGateUp);
    if (host_full(mg, hm) && hm.rows == n_experts * exp_w && hm.cols == hidden) {
      has_mtp_moe = true;
    }
  }
  const std::uint32_t n_layers = g_.n_layers + (has_mtp_moe ? 1u : 0u);
  if (top_k > 32 || static_cast<std::uint64_t>(n_layers) * n_experts * 3 > 0xFFFFFFFEull) return false;
  const int dev = tp_current_cuda_device();
  {
    TpDevRouteRuntime& dr = tp_devroute_runtime();
    if (dr.built && dr.device == dev &&
        dr.fast_wt == reinterpret_cast<std::uintptr_t>(&w_) &&
        dr.fast_rank == tp_.tp_rank() && dr.fast_tp == tp_.tp() &&
        dr.n_layers == n_layers && dr.n_experts == n_experts && dr.top_k == top_k &&
        dr.hidden == hidden && dr.exp_w == exp_w && dr.fast_data0 != 0) {
      HostFull h0;
      const std::string g0 =
          adapter_->tensor_name(p_, dr.fast_layer0, arch::TensorRole::MoeExpGateUp);
      if (host_full(g0, h0) && reinterpret_cast<std::uintptr_t>(h0.data) == dr.fast_data0) {
        return dr.active;
      }
    }
  }

  // 每层/角色元数据（用 host_full 取 raw 视图，不解码、不上传）。
  std::vector<RawExps> allr(static_cast<std::size_t>(n_layers) * 3);
  std::vector<GpuDevRouteMeta> meta_host(static_cast<std::size_t>(n_layers) * 3);
  std::uint64_t sig = 1469598103934665603ull;
  auto mix = [&sig](std::uint64_t v) {
    sig ^= v;
    sig *= 1099511628211ull;
    sig ^= sig >> 29;
  };
  mix(reinterpret_cast<std::uintptr_t>(&w_));
  mix(static_cast<std::uint64_t>(tp_.tp_rank()));
  mix(static_cast<std::uint64_t>(tp_.tp()));
  mix(static_cast<std::uint64_t>(dev));
  mix(n_layers);
  mix(n_experts);
  mix(top_k);
  mix(hidden);
  mix(exp_w);
  const char* roles[3] = {"tp_exp_gate", "tp_exp_up", "tp_exp_down"};
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if (l < g_.n_layers && !g_.layer_moe[l]) continue;
    const std::string gate_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpGateUp);
    const std::string up_name = moe_up_exps_name(gate_name);
    const std::string down_name = adapter_->tensor_name(p_, l, arch::TensorRole::MoeExpDown);
    const std::string names[3] = {gate_name, up_name, down_name};
    for (int role = 0; role < 3; ++role) {
      const std::uint64_t rpe = (role == 2) ? hidden : exp_w;
      const std::uint64_t cols = (role == 2) ? exp_w : hidden;
      HostFull h;
      if (!host_full(names[role], h)) return false;
      if (h.cols != cols || h.rows != n_experts * rpe) return false;
      if (!(h.dtype == DType::F32 || is_quant_gemv_dtype(h.dtype))) return false;
      const std::size_t rb = row_bytes_or_throw(h.dtype, h.cols, roles[role], names[role]);
      if (static_cast<std::uint64_t>(rb) * h.rows != h.n_bytes) return false;
      if (h.dtype != DType::F32) {
        const std::int64_t be = kernels::gemv_block_elements(h.dtype);
        if (be <= 0 || (cols % static_cast<std::uint64_t>(be)) != 0) return false;
      }
      RawExps r;
      r.data = static_cast<const std::uint8_t*>(h.data);
      r.dtype = h.dtype;
      r.cols = h.cols;
      r.rows_per_expert = rpe;
      r.n_experts = n_experts;
      r.row_bytes = rb;
      r.name_hash = tp_fnv1a_update(names[role].data(), names[role].size(), 1469598103934665603ull);
      allr[static_cast<std::size_t>(l) * 3 + role] = r;
      GpuDevRouteMeta m{};
      m.dtype = static_cast<std::uint32_t>(h.dtype);
      m.rows = static_cast<std::uint32_t>(rpe);
      m.cols = static_cast<std::uint32_t>(cols);
      m.row_bytes = static_cast<std::uint32_t>(rb);
      m.slice_bytes = static_cast<std::uint32_t>(rpe * rb);
      m.class_id = 0;
      meta_host[static_cast<std::size_t>(l) * 3 + role] = m;
      mix(reinterpret_cast<std::uintptr_t>(h.data));
      mix(h.n_bytes);
      mix(static_cast<std::uint64_t>(h.dtype));
      mix(h.rows);
      mix(h.cols);
    }
  }
  TpDevRouteRuntime& dr = tp_devroute_runtime();
  if (dr.built && dr.sig == sig && dr.device == dev) return dr.active;

  // 表结构/权重表/设备变化：重建（先解 pin 并释放设备表；缓存条目可复用）。
  if (dr.built) tp_devroute_release(dr);
  dr = TpDevRouteRuntime{};
  dr.sig = sig;
  dr.fast_wt = reinterpret_cast<std::uintptr_t>(&w_);
  dr.fast_rank = tp_.tp_rank();
  dr.fast_tp = tp_.tp();
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if ((l == g_.n_layers || g_.layer_moe[l]) &&
        allr[static_cast<std::size_t>(l) * 3].data != nullptr) {
      dr.fast_layer0 = l;
      dr.fast_data0 = reinterpret_cast<std::uintptr_t>(allr[static_cast<std::size_t>(l) * 3].data);
      break;
    }
  }
  dr.device = dev;
  dr.n_layers = n_layers;
  dr.n_experts = static_cast<std::uint32_t>(n_experts);
  dr.top_k = static_cast<std::uint32_t>(top_k);
  dr.hidden = static_cast<std::uint32_t>(hidden);
  dr.exp_w = static_cast<std::uint32_t>(exp_w);

  auto disable = [&]() -> bool {
    tp_devroute_release(dr);
    return false;
  };
  if (expert_budget_ == 0) return disable();

  // 预算预检：sum(align256(slice_bytes)) + 8 MiB 余量（slab/对齐）需在预算内。
  std::size_t total_aligned = 0;
  std::size_t n_owned_slices = 0;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    if (l < g_.n_layers && !g_.layer_moe[l]) continue;
    for (int role = 0; role < 3; ++role) {
      const RawExps& r = allr[static_cast<std::size_t>(l) * 3 + role];
      for (std::uint64_t e = 0; e < n_experts; ++e) {
        if (!tp_.owns_expert(static_cast<std::uint32_t>(e))) continue;
        const std::size_t aligned = (r.expert_bytes() + 255u) & ~static_cast<std::size_t>(255u);
        total_aligned += aligned;
        ++n_owned_slices;
      }
    }
  }
  if (total_aligned + (8ull << 20) > expert_budget_) return disable();

  // 预加载全部 owned 专家切片进 M12-2 缓存（pin 保护）。
  const Clock::time_point t0 = Clock::now();
  const GpuTpExpertCacheInfo ei0 = gpu_tp_expert_cache_info();
  const std::size_t bytes_before = bytes_uploaded_;
  std::vector<std::uint64_t> ptrs(static_cast<std::size_t>(n_layers) * n_experts * 3, 0);
  std::uint64_t preload_error = 0;
  try {
    for (std::uint32_t l = 0; l < n_layers && preload_error == 0; ++l) {
      if (l < g_.n_layers && !g_.layer_moe[l]) continue;
      for (int role = 0; role < 3 && preload_error == 0; ++role) {
        const RawExps& r = allr[static_cast<std::size_t>(l) * 3 + role];
        std::unordered_map<std::uint64_t, const void*> tmp;
        for (std::uint64_t e = 0; e < n_experts; ++e) {
          if (!tp_.owns_expert(static_cast<std::uint32_t>(e))) continue;
          const void* p = expert_slice(r, e, tmp, roles[role]);
          if (p == nullptr) {
            preload_error = 1;
            break;
          }
          ptrs[((static_cast<std::size_t>(l) * n_experts) + e) * 3 + role] =
              reinterpret_cast<std::uint64_t>(p);
        }
      }
    }
  } catch (...) {
    preload_error = 1;
  }
  if (preload_error != 0 || !tp_expert_cache_verify_and_pin(ptrs)) return disable();
  const GpuTpExpertCacheInfo ei1 = gpu_tp_expert_cache_info();
  dr.preload_ms = ms_since(t0);
  dr.preload_slices = n_owned_slices;
  dr.preload_new_entries = (ei1.misses >= ei0.misses) ? (ei1.misses - ei0.misses) : 0;
  dr.preload_bytes = (bytes_uploaded_ >= bytes_before) ? (bytes_uploaded_ - bytes_before) : 0;
  dr.preload_hits = (ei1.hits >= ei0.hits) ? (ei1.hits - ei0.hits) : 0;

  // 上传设备表：[layer][expert][3] 指针 + [layer*3] 元数据。
  const std::size_t n_ptr = static_cast<std::size_t>(n_layers) * n_experts * 3;
  if (cudaMalloc(reinterpret_cast<void**>(&dr.meta_dev),
                 meta_host.size() * sizeof(GpuDevRouteMeta)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&dr.ptr_dev), n_ptr * sizeof(std::uint64_t)) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    return disable();
  }
  if (cudaMemcpy(dr.meta_dev, meta_host.data(), meta_host.size() * sizeof(GpuDevRouteMeta),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(dr.ptr_dev, ptrs.data(), n_ptr * sizeof(std::uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    (void)cudaGetLastError();
    return disable();
  }
  dr.built = true;
  dr.active = true;
  dr.last_build_disabled = false;
  return true;
}

void TpFastForward::load_moe(std::uint32_t l, std::uint32_t plan_layer) {
  const std::uint32_t pl = (plan_layer == UINT32_MAX) ? l : plan_layer;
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
    const std::string sg_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::MoeSharedGate);
    const std::string su_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::MoeSharedUp);
    const std::string sd_plan = adapter_->tensor_name(p_, pl, arch::TensorRole::MoeSharedDown);
    const parallel::TpWeightView vg = tp_.view(sg_plan, hidden, m.sw);
    const parallel::TpWeightView vu = tp_.view(su_plan, hidden, m.sw);
    const parallel::TpWeightView vd = tp_.view(sd_plan, m.sw, hidden);
    bool shared_split = vg.mode == parallel::TpShardMode::RowSplit &&
                        vu.mode == parallel::TpShardMode::RowSplit &&
                        vd.mode == parallel::TpShardMode::ColSplit;
    if (shared_split && pl != l) {
      HostFull hf_sd;
      if (host_full(sd_name, hf_sd) && is_quant_gemv_dtype(hf_sd.dtype)) {
        const std::int64_t be = kernels::gemv_block_elements(hf_sd.dtype);
        if (be <= 0 || (vd.cols_begin % static_cast<std::uint64_t>(be)) != 0 ||
            ((vd.cols_end - vd.cols_begin) % static_cast<std::uint64_t>(be)) != 0) {
          shared_split = false;
        }
      }
    }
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
      WInfo ig = get_weight(sg_name, m.sw, hidden, lpool_, "ffn_gate_shexp.weight",
                            pl != l ? &sg_plan : nullptr);
      WInfo iu = get_weight(su_name, m.sw, hidden, lpool_, "ffn_up_shexp.weight",
                            pl != l ? &su_plan : nullptr);
      WInfo id = get_weight(sd_name, hidden, m.sw, lpool_, "ffn_down_shexp.weight",
                            pl != l ? &sd_plan : nullptr);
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
  m.d_expert = static_cast<std::int32_t*>(
      lpool_ptr_->alloc(top_k * sizeof(std::int32_t), "tp_moe_d_expert"));
  m.d_weight = lalloc(top_k, "tp_moe_d_weight");
  m.h_expert.assign(top_k, -1);
  m.h_weight.assign(top_k, 0.0f);
  ck(cudaMemsetAsync(m.d_expert, 0xFF, top_k * sizeof(std::int32_t), stream_),
     "tp moe memset expert");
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

TpFastForward::FullLayout TpFastForward::compute_full_layout(std::uint32_t l) {
  FullLayout pl;
  if (!g_.layer_full[l]) return pl;
  const std::uint64_t q_dim = g_.q_dim;
  const std::uint64_t kv_dim = g_.kv_dim;
  const std::uint32_t hd = g_.head_dim;
  if (g_.n_heads == 0 || g_.n_kv_heads == 0 || hd == 0) {
    throw Error(Error::Code::Contract, "gpu_model tp: bad attention geometry");
  }
  const std::uint32_t gqa = g_.n_heads / g_.n_kv_heads;
  if (gqa == 0) throw Error(Error::Code::Contract, "gpu_model tp: gqa == 0");
  pl.gqa = gqa;
  // attn_q: RowSplit（本地 head）或 Replicated 回落
  const std::string qname = adapter_->tensor_name(p_, l, arch::TensorRole::AttnQ);
  HostFull hq;
  if (!host_full(qname, hq)) {
    throw Error(Error::Code::Contract, "gpu_model tp: missing weight attn_q.weight", qname);
  }
  if (hq.cols != g_.hidden || hq.rows != 2 * q_dim) {
    throw Error(Error::Code::Contract, "gpu_model tp: weight shape mismatch attn_q.weight", qname);
  }
  const parallel::TpWeightView qv = tp_.view(qname, hq.cols, hq.rows);
  if (!qv.owned) {
    throw Error(Error::Code::Contract, "gpu_model tp: weight not owned by this rank attn_q.weight",
                qname);
  }
  if (qv.mode != parallel::TpShardMode::RowSplit &&
      qv.mode != parallel::TpShardMode::Replicated) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_q unexpected shard mode",
                parallel::to_string(qv.mode));
  }
  const std::uint64_t q_rb = qv.mode == parallel::TpShardMode::RowSplit ? qv.rows_begin : 0;
  const std::uint64_t q_re =
      qv.mode == parallel::TpShardMode::RowSplit ? qv.rows_end : 2 * q_dim;
  if (q_rb % (2ull * hd) != 0 || (q_re - q_rb) % (2ull * hd) != 0) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_q rows not head aligned");
  }
  pl.heads_local = static_cast<std::uint32_t>((q_re - q_rb) / (2 * hd));
  pl.q_head_base = static_cast<std::uint32_t>(q_rb / (2 * hd));
  if (pl.heads_local == 0) {
    throw Error(Error::Code::Contract, "gpu_model tp: zero local heads");
  }
  // attn_k / attn_v
  const std::string kname = adapter_->tensor_name(p_, l, arch::TensorRole::AttnK);
  const std::string vname = adapter_->tensor_name(p_, l, arch::TensorRole::AttnV);
  HostFull hk, hv;
  if (!host_full(kname, hk)) {
    throw Error(Error::Code::Contract, "gpu_model tp: missing weight attn_k.weight", kname);
  }
  if (hk.cols != g_.hidden || hk.rows != kv_dim) {
    throw Error(Error::Code::Contract, "gpu_model tp: weight shape mismatch attn_k.weight", kname);
  }
  if (!host_full(vname, hv)) {
    throw Error(Error::Code::Contract, "gpu_model tp: missing weight attn_v.weight", vname);
  }
  if (hv.cols != g_.hidden || hv.rows != kv_dim) {
    throw Error(Error::Code::Contract, "gpu_model tp: weight shape mismatch attn_v.weight", vname);
  }
  const parallel::TpWeightView kv_v = tp_.view(kname, hk.cols, hk.rows);
  const parallel::TpWeightView vv = tp_.view(vname, hv.cols, hv.rows);
  if (!kv_v.owned || !vv.owned) {
    throw Error(Error::Code::Contract,
                "gpu_model tp: weight not owned by this rank attn_k/v.weight", kname);
  }
  if (kv_v.mode != parallel::TpShardMode::RowSplit &&
      kv_v.mode != parallel::TpShardMode::Replicated) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_k unexpected shard mode",
                parallel::to_string(kv_v.mode));
  }
  if (vv.mode != parallel::TpShardMode::RowSplit &&
      vv.mode != parallel::TpShardMode::Replicated) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_v unexpected shard mode",
                parallel::to_string(vv.mode));
  }
  const bool k_split = kv_v.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t kv_rb = k_split ? kv_v.rows_begin : 0;
  const std::uint64_t kv_re = k_split ? kv_v.rows_end : kv_dim;
  if (kv_rb % hd != 0 || (kv_re - kv_rb) % hd != 0) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_k rows not head aligned");
  }
  pl.kv_heads_local = static_cast<std::uint32_t>((kv_re - kv_rb) / hd);
  pl.kv_head_base = static_cast<std::uint32_t>(kv_rb / hd);
  pl.kv_local_dim = kv_re - kv_rb;
  if (pl.kv_heads_local == 0) {
    throw Error(Error::Code::Contract, "gpu_model tp: zero local kv heads");
  }
  const bool v_split = vv.mode == parallel::TpShardMode::RowSplit;
  const std::uint64_t v_rb = v_split ? vv.rows_begin : 0;
  const std::uint64_t v_re = v_split ? vv.rows_end : kv_dim;
  if (v_re - v_rb != pl.kv_local_dim || v_rb != kv_rb) {
    throw Error(Error::Code::Contract, "gpu_model tp: attn_v row range != attn_k");
  }
  for (std::uint32_t hl = 0; hl < pl.heads_local; ++hl) {
    const std::uint32_t h_glob = pl.q_head_base + hl;
    if (h_glob >= g_.n_heads) {
      throw Error(Error::Code::Contract, "gpu_model tp: q head out of range");
    }
    const std::uint32_t kh_glob = h_glob / gqa;
    if (kh_glob >= g_.n_kv_heads) {
      throw Error(Error::Code::Contract, "gpu_model tp: kv head out of range");
    }
    if (kh_glob < pl.kv_head_base || kh_glob >= pl.kv_head_base + pl.kv_heads_local) {
      throw Error(Error::Code::Contract, "gpu_model tp: kv head mapping out of local range");
    }
  }
  pl.valid = true;
  return pl;
}

void TpFastForward::state_cache_prepare(std::uint32_t max_pos, int dev,
                                        const FullLayout& layout) {
  TpStateCache& sc = tp_state_cache();
  tp_state_cache_sync_device(sc, dev);
  use_state_cache_ = false;
  state_cache_hit_ = false;
  {
    const char* sr = std::getenv("PT10_GPU_STATE_RESIDENT");
    state_cache_resident_ = (sr != nullptr && sr[0] != '\0' && std::strcmp(sr, "0") != 0);
  }
  const std::uint32_t conv_n = static_cast<std::uint32_t>(
      static_cast<std::size_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) * gdn_conv_ch_local_);
  const std::uint32_t ssm_n = static_cast<std::uint32_t>(
      static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k);
  const std::uint32_t kv_local_dim = layout.valid ? static_cast<std::uint32_t>(layout.kv_local_dim) : 0u;
  const std::uint32_t heads_local = layout.valid ? layout.heads_local : 0u;
  const std::uint32_t rep_dim = layout.valid ? heads_local * g_.head_dim : 0u;
  const std::uint32_t idx_dim = g_.idx_dim;
  // M25-1: 所有 FP16 KV kernel 均原生支持任意 (gqa, q_head_base, kv_head_base) 映射，
  // 移除旧的 q_head_base % gqa == 0 限制，使 TP4 全部 4 个 rank 统一启用 FP16/Paged KV，
  // 根治 rank0 与 rank1..3 cap_pos 分叉导致的跨波次批解码 P2P 死锁并额外释放 rank1..3 约 1GB 显存。
  const bool want_kv_fp16 =
      parse_gpu_kv_fp16_enabled() && state_cache_resident_ && layout.valid &&
      layout.kv_heads_local > 0 && layout.gqa > 0;
  const std::uint32_t paged_blk_sz = parse_paged_kv_block_size();
  const bool want_kv_paged = want_kv_fp16 && parse_paged_kv_enabled() && dev >= 0 &&
                             dev < kMaxPagedDevices &&
                             tp_paged_kv_pool(dev).ensure_init(dev, g_.layer_full, kv_local_dim,
                                                               paged_blk_sz,
                                                               parse_paged_kv_budget_mb(),
                                                               g_.head_dim);
  auto bytes_at = [&](std::uint32_t cap) -> std::size_t {
    std::size_t b = 0;
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) {
        if (want_kv_paged) {
          // Paged KV 块由全局 TpPagedKvPool 统一承载，不计入单槽连续分配预算
        } else if (want_kv_fp16) {
          b += static_cast<std::size_t>(cap) * kv_local_dim * 2 * sizeof(__half);
        } else {
          b += static_cast<std::size_t>(cap) * kv_local_dim * 2 * sizeof(float);
          b += static_cast<std::size_t>(cap) * rep_dim * 2 * sizeof(float);
        }
        if (g_.indexer) b += static_cast<std::size_t>(cap) * idx_dim * sizeof(float);
      } else {
        b += (static_cast<std::size_t>(conv_n) + ssm_n) * sizeof(float);
      }
    }
    return b;
  };
  if (dev < 0 || bytes_at(max_pos) > kTpStateCacheBudgetBytes) {
    sc.valid = false;
    sc.resident_owned = false;
    sc.resident_owner = nullptr;
    sc.resident_host_pos = 0;
    return;
  }
  use_state_cache_ = true;
  const std::uint64_t gh = tp_state_geom_hash(g_);
  bool geom_match = sc.n_layers == g_.n_layers && sc.geom_hash == gh &&
                    sc.kv_local_dim == kv_local_dim && sc.rep_dim == rep_dim &&
                    sc.idx_dim == idx_dim && sc.conv_n == conv_n && sc.ssm_n == ssm_n &&
                    sc.indexer == g_.indexer && sc.kv_fp16 == want_kv_fp16 &&
                    sc.kv_paged == want_kv_paged &&
                    (!want_kv_paged || sc.page_block_size == paged_blk_sz) &&
                    sc.layers.size() == g_.n_layers &&
                    sc.layer_full.size() == g_.n_layers &&
                    sc.sh_conv.size() == g_.n_layers && sc.sh_ssm.size() == g_.n_layers &&
                    sc.sh_keys.size() == g_.n_layers && sc.sh_values.size() == g_.n_layers &&
                    sc.sh_idx.size() == g_.n_layers &&
                    sc.plan_known == layout.valid &&
                    (!layout.valid ||
                     (sc.plan_heads_local == layout.heads_local &&
                      sc.plan_kv_heads_local == layout.kv_heads_local &&
                      sc.plan_q_head_base == layout.q_head_base &&
                      sc.plan_kv_head_base == layout.kv_head_base && sc.plan_gqa == layout.gqa));
  if (geom_match) {
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (sc.layer_full[l] != g_.layer_full[l]) geom_match = false;
    }
  }
  if (!geom_match) {
    tp_state_cache_free_buffers(sc, dev);
    sc.device = dev;
    sc.n_layers = g_.n_layers;
    sc.geom_hash = gh;
    sc.kv_local_dim = kv_local_dim;
    sc.rep_dim = rep_dim;
    sc.idx_dim = idx_dim;
    sc.conv_n = conv_n;
    sc.ssm_n = ssm_n;
    sc.indexer = g_.indexer;
    sc.kv_fp16 = want_kv_fp16;
    sc.kv_paged = want_kv_paged;
    sc.page_block_size = want_kv_paged ? paged_blk_sz : 0u;
    sc.layer_full = g_.layer_full;
    sc.plan_known = layout.valid;
    sc.plan_heads_local = layout.heads_local;
    sc.plan_kv_heads_local = layout.kv_heads_local;
    sc.plan_q_head_base = layout.q_head_base;
    sc.plan_kv_head_base = layout.kv_head_base;
    sc.plan_gqa = layout.gqa;
    sc.layers.assign(g_.n_layers, TpStateLayerDev{});
    sc.sh_conv.assign(g_.n_layers, {});
    sc.sh_ssm.assign(g_.n_layers, {});
    sc.sh_keys.assign(g_.n_layers, {});
    sc.sh_values.assign(g_.n_layers, {});
    sc.sh_idx.assign(g_.n_layers, {});
    sc.valid = false;
    sc.cached_position = 0;
    sc.cap_pos = 0;
    sc.idx_cap_pos = 0;
    sc.device_bytes = 0;
  }

  // resident 所有权处理（惰性物化回 host / 切回 sync / 换 state 对象 / position 跳变）。
  bool resident_fast_hit = false;
  if (sc.resident_owned) {
    const bool same_owner = (sc.resident_owner == &st_);
    const bool shape_ok = same_owner && tp_state_host_shape_ok(sc, st_, sc.resident_host_pos);
    if (state_cache_resident_ && same_owner && shape_ok && sc.valid &&
        sc.cached_position == pos_base_ && st_.position == pos_base_) {
      resident_fast_hit = true;
    } else if (same_owner && shape_ok && sc.valid && st_.position == sc.cached_position &&
               tp_state_baseline_matches(sc, st_, sc.resident_host_pos)) {
      tp_state_materialize_host(sc, st_);
    } else if (!same_owner && sc.valid && sc.resident_owner != nullptr) {
      GpuModelState* old = const_cast<GpuModelState*>(sc.resident_owner);
      if (old->position == sc.cached_position &&
          tp_state_baseline_matches(sc, *old, sc.resident_host_pos)) {
        tp_state_materialize_host(sc, *old);
      } else {
        sc.resident_owned = false;
        sc.resident_owner = nullptr;
        sc.valid = false;
      }
    } else {
      sc.resident_owned = false;
      sc.resident_owner = nullptr;
      sc.valid = false;
    }
  }

  bool hit = sc.valid && sc.cached_position == pos_base_ && st_.full.size() == g_.n_layers &&
             st_.gdn.size() == g_.n_layers;
  if (hit && !resident_fast_hit) hit = tp_state_validate_state(sc, st_, pos_base_);
  state_cache_hit_ = hit;
  if (hit) {
    ++sc.hits;
    std::size_t saved = 0;
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) {
        saved += static_cast<std::size_t>(pos_base_) * kv_local_dim * 2 * sizeof(float);
        saved += static_cast<std::size_t>(pos_base_) * rep_dim * 2 * sizeof(float);
        if (g_.indexer) saved += static_cast<std::size_t>(pos_base_) * idx_dim * sizeof(float);
        saved += static_cast<std::size_t>(max_pos) * kv_local_dim * 2 * sizeof(float);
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
  if (hit) sc.cached_position = pos_base_;

  if (sc.kv_paged) {
    // 新请求复用该槽位时（!hit）立即归还旧请求占用的物理块到共享池，彻底消除单槽碎片
    if (!hit) {
      tp_paged_kv_release_blocks(sc);
    }
    TpPagedKvPool& pool = tp_paged_kv_pool(dev);
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      TpStateLayerDev& sl = sc.layers[l];
      if (g_.layer_full[l]) {
        sl.keys_f16 = pool.k_layer(l);
        sl.values_f16 = pool.v_layer(l);
      } else if (sl.conv == nullptr) {
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.conv),
                      static_cast<std::size_t>(conv_n) * sizeof(float)),
           "tp state cache conv_hist");
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.ssm),
                      static_cast<std::size_t>(ssm_n) * sizeof(float)),
           "tp state cache ssm");
      }
    }
    if (max_pos > sc.cap_pos || sc.d_block_table == nullptr) {
      if (!tp_paged_kv_ensure_blocks(sc, max_pos, dev)) {
        throw Error(Error::Code::InvalidArgument,
                    "tp_paged_kv_pool: out of physical KV blocks (increase PT10_PAGED_KV_MB)",
                    "need_pos=" + std::to_string(max_pos));
      }
    }
    if (g_.indexer && max_pos > sc.idx_cap_pos) {
      tp_paged_kv_ensure_indexer(sc, max_pos, hit && sc.cached_position > 0);
    }
    sc.device_bytes = bytes_at(sc.cap_pos);
  } else if (max_pos > sc.cap_pos) {
    std::uint32_t new_cap = sc.cap_pos > 0 ? sc.cap_pos + sc.cap_pos / 2 + 256u
                                           : std::max<std::uint32_t>(max_pos + 256u, 256u);
    if (new_cap < max_pos) new_cap = max_pos;
    if (bytes_at(new_cap) > kTpStateCacheBudgetBytes) new_cap = std::max(max_pos, sc.cap_pos);
    const std::uint32_t old_cap = sc.cap_pos;
    (void)old_cap;
    const bool preserve = hit && sc.cached_position > 0;
    std::vector<void*> old_ptrs;
    if (preserve) old_ptrs.reserve(static_cast<std::size_t>(g_.n_layers) * 5);
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      TpStateLayerDev& sl = sc.layers[l];
      if (g_.layer_full[l]) {
        const std::size_t idx_bytes =
            g_.indexer ? static_cast<std::size_t>(new_cap) * idx_dim * sizeof(float) : 0;
        float* ni = nullptr;
        if (g_.indexer) ck(cudaMalloc(reinterpret_cast<void**>(&ni), idx_bytes), "tp state cache indexer");
        if (sc.kv_fp16) {
          const std::size_t kv_f16_bytes =
              static_cast<std::size_t>(new_cap) * kv_local_dim * sizeof(__half);
          __half* nk16 = nullptr;
          __half* nv16 = nullptr;
          ck(cudaMalloc(reinterpret_cast<void**>(&nk16), kv_f16_bytes), "tp state cache keys_f16");
          ck(cudaMalloc(reinterpret_cast<void**>(&nv16), kv_f16_bytes), "tp state cache values_f16");
          if (preserve) {
            const std::size_t old_kv16 =
                static_cast<std::size_t>(sc.cached_position) * kv_local_dim * sizeof(__half);
            if (sl.keys_f16 != nullptr) {
              ck(cudaMemcpyAsync(nk16, sl.keys_f16, old_kv16, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow keys_f16");
            }
            if (sl.values_f16 != nullptr) {
              ck(cudaMemcpyAsync(nv16, sl.values_f16, old_kv16, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow values_f16");
            }
          }
          if (sl.keys_f16 != nullptr) old_ptrs.push_back(sl.keys_f16);
          if (sl.values_f16 != nullptr) old_ptrs.push_back(sl.values_f16);
          sl.keys_f16 = nk16;
          sl.values_f16 = nv16;
        } else {
          const std::size_t kv_bytes = static_cast<std::size_t>(new_cap) * kv_local_dim * sizeof(float);
          const std::size_t rep_bytes = static_cast<std::size_t>(new_cap) * rep_dim * sizeof(float);
          float* nk = nullptr;
          float* nv = nullptr;
          float* nrk = nullptr;
          float* nrv = nullptr;
          ck(cudaMalloc(reinterpret_cast<void**>(&nk), kv_bytes), "tp state cache keys");
          ck(cudaMalloc(reinterpret_cast<void**>(&nv), kv_bytes), "tp state cache values");
          ck(cudaMalloc(reinterpret_cast<void**>(&nrk), rep_bytes), "tp state cache rep keys");
          ck(cudaMalloc(reinterpret_cast<void**>(&nrv), rep_bytes), "tp state cache rep values");
          if (preserve) {
            const std::size_t old_kv =
                static_cast<std::size_t>(sc.cached_position) * kv_local_dim * sizeof(float);
            const std::size_t old_rep =
                static_cast<std::size_t>(sc.cached_position) * rep_dim * sizeof(float);
            if (sl.keys != nullptr) {
              ck(cudaMemcpyAsync(nk, sl.keys, old_kv, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow keys");
            }
            if (sl.values != nullptr) {
              ck(cudaMemcpyAsync(nv, sl.values, old_kv, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow values");
            }
            if (sl.rep_keys != nullptr) {
              ck(cudaMemcpyAsync(nrk, sl.rep_keys, old_rep, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow rep keys");
            }
            if (sl.rep_values != nullptr) {
              ck(cudaMemcpyAsync(nrv, sl.rep_values, old_rep, cudaMemcpyDeviceToDevice, 0),
                 "tp state cache grow rep values");
            }
          }
          if (sl.keys != nullptr) old_ptrs.push_back(sl.keys);
          if (sl.values != nullptr) old_ptrs.push_back(sl.values);
          if (sl.rep_keys != nullptr) old_ptrs.push_back(sl.rep_keys);
          if (sl.rep_values != nullptr) old_ptrs.push_back(sl.rep_values);
          sl.keys = nk;
          sl.values = nv;
          sl.rep_keys = nrk;
          sl.rep_values = nrv;
        }
        if (preserve && g_.indexer && sl.indexer != nullptr) {
          const std::size_t old_i =
              static_cast<std::size_t>(sc.cached_position) * idx_dim * sizeof(float);
          ck(cudaMemcpyAsync(ni, sl.indexer, old_i, cudaMemcpyDeviceToDevice, 0),
             "tp state cache grow indexer");
        }
        if (sl.indexer != nullptr) old_ptrs.push_back(sl.indexer);
        sl.indexer = ni;
      } else if (sl.conv == nullptr) {
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.conv),
                      static_cast<std::size_t>(conv_n) * sizeof(float)),
           "tp state cache conv_hist");
        ck(cudaMalloc(reinterpret_cast<void**>(&sl.ssm),
                      static_cast<std::size_t>(ssm_n) * sizeof(float)),
           "tp state cache ssm");
      }
    }
    if (preserve && !old_ptrs.empty()) {
      ck(cudaStreamSynchronize(0), "tp state cache grow sync");
    }
    for (void* p : old_ptrs) cudaFree(p);
    sc.cap_pos = new_cap;
    sc.device_bytes = bytes_at(new_cap);
    ++sc.alloc_gen;
  }
}

void TpFastForward::state_cache_commit() {
  if (!use_state_cache_) {
    if (ple_on_) ple_.commit_to_state(st_);
    st_.position = max_pos_;
    return;
  }
  TpStateCache& sc = tp_state_cache();
  if (state_cache_resident_) {
    const bool was_owned = sc.resident_owned && sc.resident_owner == &st_;
    if (!was_owned) {
      if (!state_cache_hit_) tp_state_shadow_from_host(sc, st_);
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
  const std::size_t kv_stride = sc.kv_local_dim;
  const std::size_t idx_stride = sc.idx_dim;
  const std::size_t old_kv_n = static_cast<std::size_t>(pos_base_) * kv_stride;
  const std::size_t new_kv_n = static_cast<std::size_t>(max_pos_) * kv_stride;
  const std::size_t old_i_n = static_cast<std::size_t>(pos_base_) * idx_stride;
  const std::size_t new_i_n = static_cast<std::size_t>(max_pos_) * idx_stride;
  std::size_t wb = 0;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    TpStateLayerDev& slot = sc.layers[l];
    if (g_.layer_full[l]) {
      GpuModelState::FullSlot& fs = st_.full[l];
      if (fs.keys.size() != new_kv_n) fs.keys.resize(new_kv_n);
      if (fs.values.size() != new_kv_n) fs.values.resize(new_kv_n);
      ck(cudaMemcpyAsync(fs.keys.data() + old_kv_n, slot.keys + old_kv_n,
                         (new_kv_n - old_kv_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "tp kv keys D2H");
      ck(cudaMemcpyAsync(fs.values.data() + old_kv_n, slot.values + old_kv_n,
                         (new_kv_n - old_kv_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "tp kv values D2H");
      wb += 2 * (new_kv_n - old_kv_n) * sizeof(float);
      if (g_.indexer) {
        if (fs.indexer_keys.size() != new_i_n) fs.indexer_keys.resize(new_i_n);
        ck(cudaMemcpyAsync(fs.indexer_keys.data() + old_i_n, slot.indexer + old_i_n,
                           (new_i_n - old_i_n) * sizeof(float), cudaMemcpyDeviceToHost, 0),
           "tp indexer keys D2H");
        wb += (new_i_n - old_i_n) * sizeof(float);
      } else {
        fs.indexer_keys.clear();
      }
    } else {
      GpuModelState::GdnSlot& gs = st_.gdn[l];
      const std::size_t nh = sc.conv_n;
      const std::size_t ns = sc.ssm_n;
      if (gs.conv_hist.size() != nh) gs.conv_hist.resize(nh);
      if (gs.ssm.size() != ns) gs.ssm.resize(ns);
      ck(cudaMemcpyAsync(gs.conv_hist.data(), slot.conv, nh * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "tp gdn conv_hist D2H");
      ck(cudaMemcpyAsync(gs.ssm.data(), slot.ssm, ns * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "tp gdn ssm D2H");
      wb += (nh + ns) * sizeof(float);
    }
  }
  ck(cudaStreamSynchronize(0), "tp state commit D2H sync");
  state_writeback_bytes_ = wb;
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
  if (ple_on_) ple_.commit_to_state(st_);
  st_.position = max_pos_;
}

void TpFastForward::prepare_state(std::uint32_t l, bool full) {
  TpStateCache* scp = use_state_cache_ ? &tp_state_cache() : nullptr;
  if (full) {
    FullW& w = full_;
    const std::size_t n = static_cast<std::size_t>(pos_base_) * w.kv_local_dim;
    if (scp != nullptr) {
      if (scp->kv_local_dim != w.kv_local_dim ||
          scp->rep_dim != static_cast<std::uint32_t>(w.heads_local * g_.head_dim)) {
        throw Error(Error::Code::Internal, "gpu_model tp: state cache layout mismatch");
      }
      const TpStateLayerDev& slot = scp->layers[l];
      w.kv_keys = slot.keys;
      w.kv_values = slot.values;
      w.rep_keys = slot.rep_keys;
      w.rep_values = slot.rep_values;
      w.kv_keys_f16 = slot.keys_f16;
      w.kv_values_f16 = slot.values_f16;
      w.kv_block_table = scp->kv_paged ? scp->d_block_table : nullptr;
      w.kv_block_size = scp->kv_paged ? scp->page_block_size : 0u;
      sd_.indexer_keys = g_.indexer ? slot.indexer : nullptr;
    } else {
      const std::size_t kv_elems = static_cast<std::size_t>(w.kv_heads_local) * g_.head_dim;
      const std::size_t rep_elems = static_cast<std::size_t>(w.heads_local) * g_.head_dim;
      w.kv_keys = lalloc(static_cast<std::size_t>(max_pos_) * kv_elems, "tp_kv_keys");
      w.kv_values = lalloc(static_cast<std::size_t>(max_pos_) * kv_elems, "tp_kv_values");
      w.rep_keys = lalloc(static_cast<std::size_t>(max_pos_) * rep_elems, "tp_rep_keys");
      w.rep_values = lalloc(static_cast<std::size_t>(max_pos_) * rep_elems, "tp_rep_values");
      w.kv_keys_f16 = nullptr;
      w.kv_values_f16 = nullptr;
      w.kv_block_table = nullptr;
      w.kv_block_size = 0u;
      sd_.indexer_keys =
          g_.indexer
              ? lalloc(static_cast<std::size_t>(max_pos_) * g_.idx_dim, "tp_indexer_keys")
              : nullptr;
    }
    if (!state_cache_hit_) {
      GpuModelState::FullSlot& fs = st_.full[l];
      if (fs.keys.size() != n || fs.values.size() != n) {
        throw Error(Error::Code::Contract, "gpu_model tp: full-attn KV cache size mismatch",
                    "layer=" + std::to_string(l) + " keys=" + std::to_string(fs.keys.size()) +
                        " values=" + std::to_string(fs.values.size()) +
                        " expected=" + std::to_string(n));
      }
      if (n > 0) {
        if (w.kv_keys_f16 != nullptr) {
          float* tmp_k = lalloc(n, "tp_kv_f16_up_k");
          float* tmp_v = lalloc(n, "tp_kv_f16_up_v");
          h2d(tmp_k, fs.keys.data(), n * sizeof(float), "tp kv keys H2D f16");
          h2d(tmp_v, fs.values.data(), n * sizeof(float), "tp kv values H2D f16");
          const unsigned int blks = static_cast<unsigned int>((n + 255u) / 256u);
          if (w.kv_block_table != nullptr) {
            copy_kv_f32_to_f16_paged_kernel<<<blks, 256, 0, nullptr>>>(
                tmp_k, tmp_v, w.kv_keys_f16, w.kv_values_f16, w.kv_block_table,
                static_cast<int>(w.kv_block_size), 0u, pos_base_, w.kv_local_dim);
          } else {
            copy_kv_f32_to_f16_kernel<<<blks, 256, 0, nullptr>>>(tmp_k, tmp_v, w.kv_keys_f16,
                                                                 w.kv_values_f16, n);
          }
          ck(cudaGetLastError(), "tp kv f32->f16 upload");
        } else {
          h2d(w.kv_keys, fs.keys.data(), n * sizeof(float), "tp kv keys H2D");
          h2d(w.kv_values, fs.values.data(), n * sizeof(float), "tp kv values H2D");
          launch_expand_kv(w, 0, pos_base_);
        }
        state_upload_bytes_ += 2 * n * sizeof(float);
      } else if (w.kv_keys_f16 == nullptr) {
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
        if (ni > 0) {
          h2d(sd_.indexer_keys, fs.indexer_keys.data(), ni * sizeof(float),
              "tp indexer keys H2D");
          state_upload_bytes_ += ni * sizeof(float);
        }
      }
    }
  } else {
    const std::size_t nh = static_cast<std::size_t>(g_.conv_k - 1) * gdn_conv_ch_local_;
    const std::size_t ns =
        static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k;
    if (scp != nullptr) {
      const TpStateLayerDev& slot = scp->layers[l];
      sd_.conv_hist = slot.conv;
      sd_.ssm = slot.ssm;
    } else {
      sd_.conv_hist = lalloc(nh, "tp_gdn_conv_hist");
      sd_.ssm = lalloc(ns, "tp_gdn_ssm");
    }
    if (!state_cache_hit_) {
      GpuModelState::GdnSlot& gs = st_.gdn[l];
      if (gs.conv_hist.size() == nh) {
        h2d(sd_.conv_hist, gs.conv_hist.data(), nh * sizeof(float), "tp gdn conv_hist H2D");
        state_upload_bytes_ += nh * sizeof(float);
      } else if (pos_base_ == 0) {
        glue::zero_fill(sd_.conv_hist, static_cast<std::int64_t>(nh));
      } else {
        throw Error(Error::Code::Contract, "gpu_model tp: GDN conv_hist size mismatch",
                    "layer=" + std::to_string(l) +
                        " got=" + std::to_string(gs.conv_hist.size()) +
                        " expected=" + std::to_string(nh));
      }
      if (gs.ssm.size() == ns) {
        h2d(sd_.ssm, gs.ssm.data(), ns * sizeof(float), "tp gdn ssm H2D");
        state_upload_bytes_ += ns * sizeof(float);
      } else if (pos_base_ == 0) {
        glue::zero_fill(sd_.ssm, static_cast<std::int64_t>(ns));
      } else {
        throw Error(Error::Code::Contract, "gpu_model tp: GDN ssm size mismatch",
                    "layer=" + std::to_string(l) +
                        " got=" + std::to_string(gs.ssm.size()) +
                        " expected=" + std::to_string(ns));
      }
    }
  }
}

void TpFastForward::writeback_state(std::uint32_t l, bool full) {
  // M12-1：启用状态缓存时写回统一推迟到成功后的 state_cache_commit；仅预算回退路径逐层写回。
  if (use_state_cache_) return;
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
      fs.indexer_keys.clear();
    }
  } else {
    GpuModelState::GdnSlot& gs = st_.gdn[l];
    const std::size_t nh = static_cast<std::size_t>(g_.conv_k - 1) * gdn_conv_ch_local_;
    const std::size_t ns =
        static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k;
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
  const std::uint32_t kd = gdn_kd_local_;
  const std::uint32_t vd = gdn_vd_local_;
  const std::uint32_t conv_ch = gdn_conv_ch_local_;
  const std::uint32_t K = g_.conv_k;
  const std::uint32_t v_heads = gdn_v_heads_local_;
  const std::uint32_t k_heads = gdn_k_heads_local_;
  const std::uint32_t hd_k = g_.gdn_hd_k;
  const std::uint32_t hd_v = g_.gdn_hd_v;
  gemv_dev(w.qkvz, xn, w.qkvz_out, stream_);
  glue::gdn_conv1d_silu(w.qkvz_out, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K, w.conv_out,
                        stream_);
  glue::gdn_hist_shift(sd_.conv_hist, w.qkvz_out, conv_ch, K, stream_);
  gemv_dev(w.beta_alpha, xn, w.ba, stream_);
  kernels::gpu_gdn_gate(w.ba, w.a_log, w.dt_bias, v_heads, w.alpha, w.beta, stream_);
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));
  kernels::gpu_l2norm_scaled(w.conv_out, k_heads, hd_k, 1.0e-6f, qk_scale, stream_);
  kernels::gpu_l2norm_scaled(w.conv_out + kd, k_heads, hd_k, 1.0e-6f, 1.0f, stream_);
  // M15-3a: 使用 grouped GDN 状态步进核，省去每层 2 次 expand_heads 发射（全模型 -60 核/步，逐位一致）。
  kernels::gpu_gdn_state_step_grouped(w.conv_out, w.conv_out + kd, w.conv_out + 2 * kd, w.alpha,
                                      w.beta, sd_.ssm, v_heads, k_heads, hd_v, hd_k, w.head_out,
                                      stream_);
  kernels::gpu_gdn_out_norm(w.head_out, w.qkvz_out + 2 * kd + vd, w.ssm_norm, v_heads, hd_v,
                            g_.eps, w.gated, stream_);
  gemv_dev(w.ssm_out, w.gated, out, stream_);
  if (gdn_shard_) {
    parallel::tp_allreduce_sum(rt_, out, g_.hidden);
  }
}

// M12-1 / M14-2：TP 预填批处理 GDN（支持 replicated 与按头 TP 切分）。
void TpFastForward::gdn_batch_step(const float* Xb, float* out_b) {
  GdnW& w = gdn_;
  const long long ntok = static_cast<long long>(ntok_);
  const std::uint32_t kd = gdn_kd_local_;
  const std::uint32_t vd = gdn_vd_local_;
  const std::uint32_t conv_ch = gdn_conv_ch_local_;
  const std::uint32_t K = g_.conv_k;
  const std::uint32_t v_heads = gdn_v_heads_local_;
  const std::uint32_t k_heads = gdn_k_heads_local_;
  const std::uint32_t hd_k = g_.gdn_hd_k;
  const std::uint32_t hd_v = g_.gdn_hd_v;
  const long long qkvz_rows = 2ll * kd + 2ll * vd;
  const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
  float* qkvz = lalloc(ntok_ * static_cast<std::size_t>(qkvz_rows), "tp_gdnb_qkvz");
  float* ba = lalloc(ntok_ * 2ull * v_heads, "tp_gdnb_ba");
  float* alpha = lalloc(ntok_ * static_cast<std::size_t>(v_heads), "tp_gdnb_alpha");
  float* beta = lalloc(ntok_ * static_cast<std::size_t>(v_heads), "tp_gdnb_beta");
  float* conv_out = lalloc(ntok_ * static_cast<std::size_t>(conv_ch), "tp_gdnb_conv_out");
  float* head_out = lalloc(ntok_ * static_cast<std::size_t>(hv_stride), "tp_gdnb_head_out");
  float* gated = lalloc(ntok_ * static_cast<std::size_t>(vd), "tp_gdnb_gated");
  const void* Xb_f16 = (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && ntok >= 32)
                           ? prefill::cublas_prepare_x_f16(
                                 Xb, static_cast<std::size_t>(ntok) * static_cast<std::size_t>(w.qkvz.cols),
                                 stream_)
                           : nullptr;
  gemv_multi_dev_xf16(w.qkvz, Xb_f16, Xb, ntok, qkvz, stream_);
  gemv_multi_dev_xf16(w.beta_alpha, Xb_f16, Xb, ntok, ba, stream_);
  prefill::gdn_gate_batch(ba, w.a_log, w.dt_bias, v_heads, ntok, alpha, beta, stream_);
  const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));
  if (capture_gdn_snaps_ && ntok_ > 1 && gdn_snap_count_ > 0) {
    TpMtpRuntime& mtp = tp_mtp_runtime();
    const std::size_t conv_bytes =
        static_cast<std::size_t>(K > 0 ? K - 1 : 0) * conv_ch * sizeof(float);
    const std::size_t ssm_bytes =
        static_cast<std::size_t>(v_heads) * hd_v * hd_k * sizeof(float);
    for (std::size_t t = 0; t < ntok_; ++t) {
      float* co_t = conv_out + t * static_cast<std::size_t>(conv_ch);
      prefill::gdn_conv_silu_batch(qkvz + t * static_cast<std::size_t>(qkvz_rows), qkvz_rows,
                                   sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K, 1, co_t, conv_ch,
                                   stream_);
      prefill::l2norm_scaled_batch(co_t, conv_ch, 0, k_heads, hd_k, 1.0e-6f, qk_scale, 1, stream_);
      prefill::l2norm_scaled_batch(co_t, conv_ch, kd, k_heads, hd_k, 1.0e-6f, 1.0f, 1, stream_);
      kernels::gpu_gdn_state_step_grouped(
          co_t, co_t + kd, co_t + 2 * kd, alpha + t * static_cast<std::size_t>(v_heads),
          beta + t * static_cast<std::size_t>(v_heads), sd_.ssm, v_heads, k_heads, hd_v, hd_k,
          head_out + t * static_cast<std::size_t>(hv_stride), stream_);
      if (t < gdn_snap_count_) {
        if (conv_bytes > 0) {
          ck(cudaMemcpyAsync(mtp.snap_conv[t][cur_layer_], sd_.conv_hist, conv_bytes,
                             cudaMemcpyDeviceToDevice, stream_),
             "mtp snap conv_hist");
        }
        if (ssm_bytes > 0) {
          ck(cudaMemcpyAsync(mtp.snap_ssm[t][cur_layer_], sd_.ssm, ssm_bytes,
                             cudaMemcpyDeviceToDevice, stream_),
             "mtp snap ssm");
        }
      }
    }
  } else {
    prefill::gdn_conv_silu_batch(qkvz, qkvz_rows, sd_.conv_hist, w.conv_w, w.conv_b, conv_ch, K,
                                 ntok, conv_out, conv_ch, stream_);
    prefill::l2norm_scaled_batch(conv_out, conv_ch, 0, k_heads, hd_k, 1.0e-6f, qk_scale, ntok,
                                 stream_);
    prefill::l2norm_scaled_batch(conv_out, conv_ch, kd, k_heads, hd_k, 1.0e-6f, 1.0f, ntok,
                                 stream_);
    prefill::gdn_state_step_batch(conv_out, conv_out + kd, conv_out, 2ll * kd, conv_ch, conv_ch,
                                  conv_ch, k_heads, alpha, beta, sd_.ssm, v_heads, hd_v, hd_k,
                                  ntok, head_out, hv_stride, stream_);
  }
  prefill::gdn_out_norm_batch(head_out, hv_stride, qkvz, 2ll * kd + vd, qkvz_rows, w.ssm_norm,
                              v_heads, hd_v, g_.eps, ntok, gated, vd, stream_);
  if (gdn_shard_) {
    gemv_multi_allreduce_overlap(w.ssm_out, gated, static_cast<std::size_t>(vd), out_b, ntok_);
  } else {
    gemv_multi_dev(w.ssm_out, gated, ntok, out_b, stream_);
  }
}

void TpFastForward::full_attn_step(std::uint32_t pos, const float* xn, float* out) {
  FullW& w = full_;
  const std::uint32_t n_heads = g_.n_heads;
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t n_pos = pos + 1;
  const int mrope_d = pt10::vision::has_active_embeddings()
                          ? pt10::vision::active_mrope_delta()
                          : 0;
  const std::int64_t ipos = static_cast<std::int64_t>(pos) + static_cast<std::int64_t>(mrope_d);
  if (w.q_head_base + w.heads_local > n_heads) {
    throw Error(Error::Code::Internal, "gpu_model tp: local q heads overflow");
  }

  gemv_dev(w.attn_q, xn, w.qgate);
  const bool kv16 = (w.kv_keys_f16 != nullptr);
  float* k_slot = kv16 ? lalloc(w.kv_local_dim, "tp_k_cur16")
                       : (w.kv_keys + static_cast<std::size_t>(pos) * w.kv_local_dim);
  float* v_slot = kv16 ? lalloc(w.kv_local_dim, "tp_v_cur16")
                       : (w.kv_values + static_cast<std::size_t>(pos) * w.kv_local_dim);
  gemv_dev(w.attn_k, xn, k_slot);
  kernels::gpu_rmsnorm(k_slot, w.k_norm, w.kv_heads_local, hd, g_.eps, k_slot, nullptr);
  kernels::gpu_rope_partial_neox(nullptr, k_slot, 0, w.kv_heads_local, hd, g_.rotary_dim,
                                 g_.rope_theta, ipos, nullptr);
  gemv_dev(w.attn_v, xn, v_slot);
  if (kv16) {
    const unsigned int blks = static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
    if (w.kv_block_table != nullptr) {
      copy_kv_f32_to_f16_paged_kernel<<<blks, 256, 0, nullptr>>>(
          k_slot, v_slot, w.kv_keys_f16, w.kv_values_f16, w.kv_block_table,
          static_cast<int>(w.kv_block_size), pos, 1u, w.kv_local_dim);
    } else {
      copy_kv_f32_to_f16_kernel<<<blks, 256, 0, nullptr>>>(
          k_slot, v_slot, w.kv_keys_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim,
          w.kv_values_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim, w.kv_local_dim);
    }
    ck(cudaGetLastError(), "tp full_step kv f16 store");
  }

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
    // M12-1：设备端展开 picked -> pos_mask（去 picked/count D2H + stream 同步 + host 循环）。
    kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask, nullptr);
    dmask = w.pos_mask;
  }

  if (kv16) {
    kernels::gpu_full_attn_kv_f16(w.q_buf, w.kv_keys_f16, w.kv_values_f16, n_pos, w.heads_local,
                                  w.kv_heads_local, hd, w.attn_out, w.gate_buf, w.y, dmask,
                                  nullptr, w.gqa, w.q_head_base, w.kv_head_base, w.kv_block_table,
                                  w.kv_block_size);
  } else {
    // 把本 token 的本地 KV 按 GQA 映射展开到本地 q-head 视图（历史位置已在 prepare/前步展开）。
    launch_expand_kv(w, pos, 1);
    kernels::gpu_full_attn(w.q_buf, w.rep_keys, w.rep_values, n_pos, w.heads_local,
                           w.heads_local, hd, w.attn_out, w.gate_buf, w.y, dmask, nullptr);
  }

  if (w.attn_o_split) {
    const std::uint64_t offset = w.attn_o_cols_begin - w.comb_base;
    gemv_dev(w.attn_o, w.y + offset, out);
    parallel::tp_allreduce_sum(rt_, out, g_.hidden);
  } else {
    gemv_dev(w.attn_o, w.y, out);
  }
}

// M15-1/M15-2: 设备端位置标量 *d_pos_ 驱动的 FullAttn decode（供 CUDA Graph 捕获/回放，逐位一致）。
void TpFastForward::full_attn_step_dpos(const float* xn, float* out) {
  FullW& w = full_;
  const std::uint32_t hd = g_.head_dim;
  gemv_dev(w.attn_q, xn, w.qgate, stream_);
  gemv_dev(w.attn_k, xn, w.k_cur, stream_);
  kernels::gpu_rmsnorm(w.k_cur, w.k_norm, w.kv_heads_local, hd, g_.eps, w.k_cur, stream_);
  kernels::gpu_rope_partial_neox_dpos(nullptr, w.k_cur, 0, w.kv_heads_local, hd, g_.rotary_dim,
                                      g_.rope_theta, d_pos_, stream_);
  gemv_dev(w.attn_v, xn, w.v_cur, stream_);

  // 融合写入 kv_keys/kv_values[*d_pos_] 并 GQA 展开到 rep_keys/rep_values[*d_pos_]（或 FP16 紧凑写入）
  if (w.kv_keys_f16 != nullptr) {
    const unsigned int blocks = static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
    scatter_kv_f16_dpos_kernel<<<blocks, 256, 0, stream_>>>(
        w.k_cur, w.v_cur, w.kv_keys_f16, w.kv_values_f16, d_pos_,
        static_cast<int>(w.kv_local_dim), w.kv_block_table, static_cast<int>(w.kv_block_size));
    ck(cudaGetLastError(), "tp scatter_kv_f16_dpos launch");
  } else {
    const std::uint64_t rep_dim = static_cast<std::uint64_t>(w.heads_local) * hd;
    const std::uint64_t total = std::max(rep_dim, w.kv_local_dim);
    const int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    scatter_expand_kv_dpos_kernel<<<blocks, threads, 0, stream_>>>(
        w.k_cur, w.v_cur, w.kv_keys, w.kv_values, w.rep_keys, w.rep_values, d_pos_,
        static_cast<int>(w.heads_local), static_cast<int>(hd), static_cast<int>(w.kv_local_dim),
        static_cast<int>(w.gqa), static_cast<int>(w.q_head_base),
        static_cast<int>(w.kv_head_base));
    ck(cudaGetLastError(), "tp scatter_expand_kv_dpos launch");
  }

  if (g_.indexer) {
    const std::uint32_t idx_heads = g_.idx_heads;
    const std::uint32_t idx_dim = g_.idx_dim;
    gemv_dev(w.idx_q, xn, w.idx_q_buf, stream_);
    gemv_dev(w.idx_k, xn, w.ik_cur, stream_);
    kernels::gpu_rmsnorm(w.idx_q_buf, w.idx_q_norm, idx_heads, idx_dim, g_.eps, w.idx_q_buf,
                         stream_);
    kernels::gpu_rope_partial_neox_dpos(w.idx_q_buf, nullptr, idx_heads, 0, idx_dim, idx_dim,
                                        g_.rope_theta, d_pos_, stream_);
    kernels::gpu_rmsnorm(w.ik_cur, w.idx_k_norm, 1, idx_dim, g_.eps, w.ik_cur, stream_);
    kernels::gpu_rope_partial_neox_dpos(nullptr, w.ik_cur, 0, 1, idx_dim, idx_dim, g_.rope_theta,
                                        d_pos_, stream_);
    const int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((idx_dim + threads - 1) / threads);
    scatter_vec_dpos_kernel<<<blocks, threads, 0, stream_>>>(
        w.ik_cur, sd_.indexer_keys, d_pos_, static_cast<int>(idx_dim));
    ck(cudaGetLastError(), "tp scatter_vec_dpos launch");
  }

  glue::deinterleave_qgate(w.qgate, w.q_buf, w.gate_buf, w.heads_local, hd, stream_);
  kernels::gpu_rmsnorm(w.q_buf, w.q_norm, w.heads_local, hd, g_.eps, w.q_buf, stream_);
  kernels::gpu_rope_partial_neox_dpos(w.q_buf, nullptr, w.heads_local, 0, hd, g_.rotary_dim,
                                      g_.rope_theta, d_pos_, stream_);

  const unsigned char* dmask = nullptr;
  if (graph_qsa_active_) {
    const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
    kernels::gpu_qsa_select_blocks_dpos(w.idx_q_buf, sd_.indexer_keys, d_pos_, w.qsa_nblocks_max,
                                        g_.idx_heads, g_.idx_dim, compress, g_.idx_budget_blocks,
                                        w.qsa_scores, w.qsa_picked, w.qsa_count, stream_);
    kernels::gpu_qsa_expand_mask_dpos(w.qsa_picked, compress, d_pos_, graph_cap_pos_, w.pos_mask,
                                      stream_);
    dmask = w.pos_mask;
  }

  if (w.kv_keys_f16 != nullptr) {
    kernels::gpu_full_attn_kv_f16_dpos(w.q_buf, w.kv_keys_f16, w.kv_values_f16, d_pos_,
                                       w.heads_local, w.kv_heads_local, hd, w.attn_out, w.gate_buf,
                                       w.y, dmask, stream_, w.gqa, w.q_head_base, w.kv_head_base,
                                       w.kv_block_table, w.kv_block_size);
  } else {
    kernels::gpu_full_attn_dpos(w.q_buf, w.rep_keys, w.rep_values, d_pos_, w.heads_local,
                                w.heads_local, hd, w.attn_out, w.gate_buf, w.y, dmask,
                                graph_attn_fast_, stream_);
  }

  if (w.attn_o_split) {
    const std::uint64_t offset = w.attn_o_cols_begin - w.comb_base;
    gemv_dev(w.attn_o, w.y + offset, out, stream_);
    parallel::tp_allreduce_sum(rt_, out, g_.hidden);
  } else {
    gemv_dev(w.attn_o, w.y, out, stream_);
  }
}

// M16-3b: 设备端位置数组 d_pos_[0..ntok-1] 驱动的小批次 FullAttn（供 MTP Verify CUDA Graph）。
void TpFastForward::full_attn_batch_step_dpos(const float* Xb, float* out_b) {
  FullW& w = full_;
  const long long ntok = static_cast<long long>(ntok_);
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t heads = w.heads_local;
  const std::uint32_t kv_heads = w.kv_heads_local;
  const long long qdim = static_cast<long long>(heads) * hd;
  const long long kv_stride = static_cast<long long>(w.kv_local_dim);
  const long long idx_heads = g_.idx_heads;
  const long long idx_dim = g_.idx_dim;
  const long long idx_stride = idx_heads * idx_dim;
  float* qgate = lalloc(ntok_ * static_cast<std::size_t>(2 * qdim), "tp_fullg_qgate");
  float* q_buf = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullg_q_buf");
  float* gate_buf = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullg_gate_buf");
  float* y_b = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullg_y");
  float* k_cur_b = lalloc(ntok_ * static_cast<std::size_t>(kv_stride), "tp_fullg_k");
  float* v_cur_b = lalloc(ntok_ * static_cast<std::size_t>(kv_stride), "tp_fullg_v");
  float* idx_q = nullptr;
  float* ik_cur_b = nullptr;
  if (g_.indexer) {
    idx_q = lalloc(ntok_ * static_cast<std::size_t>(idx_stride), "tp_fullg_idx_q");
    ik_cur_b = lalloc(ntok_ * static_cast<std::size_t>(idx_dim), "tp_fullg_ik");
  }

  const void* Xb_f16 = (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && ntok >= 32)
                           ? prefill::cublas_prepare_x_f16(
                                 Xb, static_cast<std::size_t>(ntok) * static_cast<std::size_t>(w.attn_q.cols),
                                 stream_)
                           : nullptr;
  gemv_multi_dev_xf16(w.attn_q, Xb_f16, Xb, ntok, qgate, stream_);
  gemv_multi_dev_xf16(w.attn_k, Xb_f16, Xb, ntok, k_cur_b, stream_);
  gemv_multi_dev_xf16(w.attn_v, Xb_f16, Xb, ntok, v_cur_b, stream_);
  if (g_.indexer) {
    gemv_multi_dev_xf16(w.idx_q, Xb_f16, Xb, ntok, idx_q, stream_);
    gemv_multi_dev_xf16(w.idx_k, Xb_f16, Xb, ntok, ik_cur_b, stream_);
  }
  prefill::rmsnorm_batch(k_cur_b, kv_stride, w.k_norm, kv_heads, hd, g_.eps, ntok, k_cur_b,
                         kv_stride, stream_);
  if (g_.indexer) {
    prefill::rmsnorm_batch(idx_q, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps, ntok,
                           idx_q, idx_stride, stream_);
    prefill::rmsnorm_batch(ik_cur_b, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, ntok, ik_cur_b,
                           idx_dim, stream_);
  }
  prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd, ntok,
                                    stream_);
  prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, ntok, q_buf, qdim, stream_);

  const std::uint64_t rep_dim = static_cast<std::uint64_t>(heads) * hd;
  const std::uint64_t kv_tot = std::max(rep_dim, w.kv_local_dim);
  const int threads = 256;
  const unsigned int kv_blocks = static_cast<unsigned int>((kv_tot + threads - 1) / threads);
  const unsigned int ik_blocks =
      static_cast<unsigned int>((static_cast<std::uint64_t>(idx_dim) + threads - 1) / threads);

  for (std::size_t t = 0; t < ntok_; ++t) {
    const std::int32_t* dpos_t = d_pos_ + t;
    float* k_t = k_cur_b + t * static_cast<std::size_t>(kv_stride);
    float* v_t = v_cur_b + t * static_cast<std::size_t>(kv_stride);
    float* q_t = q_buf + t * static_cast<std::size_t>(qdim);
    float* g_t = gate_buf + t * static_cast<std::size_t>(qdim);
    float* y_t = y_b + t * static_cast<std::size_t>(qdim);

    kernels::gpu_rope_partial_neox_dpos(nullptr, k_t, 0, kv_heads, hd, g_.rotary_dim, g_.rope_theta,
                                        dpos_t, stream_);
    if (w.kv_keys_f16 != nullptr) {
      const unsigned int kf_blocks =
          static_cast<unsigned int>((w.kv_local_dim + threads - 1) / threads);
      scatter_kv_f16_dpos_kernel<<<kf_blocks, threads, 0, stream_>>>(
          k_t, v_t, w.kv_keys_f16, w.kv_values_f16, dpos_t, static_cast<int>(w.kv_local_dim),
          w.kv_block_table, static_cast<int>(w.kv_block_size));
      ck(cudaGetLastError(), "tp fullg scatter_kv_f16_dpos");
    } else {
      scatter_expand_kv_dpos_kernel<<<kv_blocks, threads, 0, stream_>>>(
          k_t, v_t, w.kv_keys, w.kv_values, w.rep_keys, w.rep_values, dpos_t,
          static_cast<int>(heads), static_cast<int>(hd), static_cast<int>(w.kv_local_dim),
          static_cast<int>(w.gqa), static_cast<int>(w.q_head_base),
          static_cast<int>(w.kv_head_base));
      ck(cudaGetLastError(), "tp fullg scatter_expand_kv_dpos");
    }

    const unsigned char* dmask = nullptr;
    if (g_.indexer) {
      float* iq_t = idx_q + t * static_cast<std::size_t>(idx_stride);
      float* ik_t = ik_cur_b + t * static_cast<std::size_t>(idx_dim);
      kernels::gpu_rope_partial_neox_dpos(iq_t, nullptr, static_cast<std::uint32_t>(idx_heads), 0,
                                          static_cast<std::uint32_t>(idx_dim),
                                          static_cast<std::uint32_t>(idx_dim), g_.rope_theta,
                                          dpos_t, stream_);
      kernels::gpu_rope_partial_neox_dpos(nullptr, ik_t, 0, 1, static_cast<std::uint32_t>(idx_dim),
                                          static_cast<std::uint32_t>(idx_dim), g_.rope_theta,
                                          dpos_t, stream_);
      scatter_vec_dpos_kernel<<<ik_blocks, threads, 0, stream_>>>(
          ik_t, sd_.indexer_keys, dpos_t, static_cast<int>(idx_dim));
      ck(cudaGetLastError(), "tp fullg scatter_vec_dpos");

      if (graph_qsa_active_) {
        const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
        kernels::gpu_qsa_select_blocks_dpos(iq_t, sd_.indexer_keys, dpos_t, w.qsa_nblocks_max,
                                            g_.idx_heads, g_.idx_dim, compress,
                                            g_.idx_budget_blocks, w.qsa_scores, w.qsa_picked,
                                            w.qsa_count, stream_);
        kernels::gpu_qsa_expand_mask_dpos(w.qsa_picked, compress, dpos_t, graph_cap_pos_,
                                          w.pos_mask, stream_);
        dmask = w.pos_mask;
      }
    }
    kernels::gpu_rope_partial_neox_dpos(q_t, nullptr, heads, 0, hd, g_.rotary_dim, g_.rope_theta,
                                        dpos_t, stream_);
    if (graph_qsa_active_) {
      if (w.kv_keys_f16 != nullptr) {
        kernels::gpu_full_attn_kv_f16_dpos(q_t, w.kv_keys_f16, w.kv_values_f16, dpos_t, heads,
                                           kv_heads, hd, w.attn_out, g_t, y_t, dmask, stream_,
                                           w.gqa, w.q_head_base, w.kv_head_base, w.kv_block_table,
                                           w.kv_block_size);
      } else {
        kernels::gpu_full_attn_dpos(q_t, w.rep_keys, w.rep_values, dpos_t, heads, heads, hd,
                                    w.attn_out, g_t, y_t, dmask, graph_attn_fast_, stream_);
      }
    }
  }
  if (!graph_qsa_active_) {
    if (w.kv_keys_f16 != nullptr) {
      kernels::gpu_full_attn_batch_dense_kv_f16_dpos(
          q_buf, qdim, w.kv_keys_f16, w.kv_values_f16, kv_stride,
          static_cast<std::int64_t>(heads), static_cast<std::int64_t>(kv_heads),
          static_cast<std::int64_t>(hd), gate_buf, qdim, y_b, qdim, ntok, d_pos_, stream_, w.gqa,
          w.q_head_base, w.kv_head_base, w.kv_block_table, w.kv_block_size);
    } else {
      kernels::gpu_full_attn_batch_dense_dpos(q_buf, qdim, w.rep_keys, w.rep_values,
                                              static_cast<std::int64_t>(rep_dim),
                                              static_cast<std::int64_t>(heads),
                                              static_cast<std::int64_t>(heads),
                                              static_cast<std::int64_t>(hd), gate_buf, qdim, y_b,
                                              qdim, ntok, d_pos_, stream_);
    }
  }

  const std::size_t hidden = g_.hidden;
  if (w.attn_o_split) {
    const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
    const bool full_cols = (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim));
    if (full_cols) {
      gemv_multi_dev(w.attn_o, y_b, ntok, out_b, stream_);
    } else {
      for (long long t = 0; t < ntok; ++t) {
        gemv_dev(w.attn_o, y_b + static_cast<std::size_t>(t) * qdim + offset,
                 out_b + static_cast<std::size_t>(t) * hidden, stream_);
      }
    }
    allreduce_batch(out_b, ntok_ * hidden);
  } else {
    if (w.attn_o.cols != static_cast<std::uint64_t>(qdim)) {
      for (long long t = 0; t < ntok; ++t) {
        gemv_dev(w.attn_o, y_b + static_cast<std::size_t>(t) * qdim,
                 out_b + static_cast<std::size_t>(t) * hidden, stream_);
      }
    } else {
      gemv_multi_dev(w.attn_o, y_b, ntok, out_b, stream_);
    }
  }
}

// M12-1：TP 预填批处理 FullAttn（M9-1/M10-4 语义 + 本 rank 本地 KV/head 布局；
// 末尾 ColSplit attn_output 整层一次 allreduce_batch 替代逐 token；QSA 稀疏 mask 设备端展开）。
void TpFastForward::full_attn_batch_step(const float* Xb, float* out_b) {
  FullW& w = full_;
  const long long ntok = static_cast<long long>(ntok_);
  const std::uint32_t hd = g_.head_dim;
  const std::uint32_t heads = w.heads_local;
  const std::uint32_t kv_heads = w.kv_heads_local;
  const long long qdim = static_cast<long long>(heads) * hd;
  const long long kv_stride = static_cast<long long>(w.kv_local_dim);
  const long long idx_heads = g_.idx_heads;
  const long long idx_dim = g_.idx_dim;
  const long long idx_stride = idx_heads * idx_dim;
  const long long pos_base_ll = static_cast<long long>(pos_base_);
  float* qgate = lalloc(ntok_ * static_cast<std::size_t>(2 * qdim), "tp_fullb_qgate");
  float* q_buf = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullb_q_buf");
  float* gate_buf = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullb_gate_buf");
  float* y_b = lalloc(ntok_ * static_cast<std::size_t>(qdim), "tp_fullb_y");
  float* idx_q = nullptr;
  if (g_.indexer) idx_q = lalloc(ntok_ * static_cast<std::size_t>(idx_stride), "tp_fullb_idx_q");

  const void* Xb_f16 = (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && ntok >= 32)
                           ? prefill::cublas_prepare_x_f16(
                                 Xb, static_cast<std::size_t>(ntok) * static_cast<std::size_t>(w.attn_q.cols),
                                 nullptr)
                           : nullptr;
  gemv_multi_dev_xf16(w.attn_q, Xb_f16, Xb, ntok, qgate);
  const bool kv16 = (w.kv_keys_f16 != nullptr);
  float* keys_base = kv16 ? lalloc(ntok_ * w.kv_local_dim, "tp_fullb_k16")
                          : (w.kv_keys + static_cast<std::size_t>(pos_base_) * w.kv_local_dim);
  float* values_base = kv16 ? lalloc(ntok_ * w.kv_local_dim, "tp_fullb_v16")
                            : (w.kv_values + static_cast<std::size_t>(pos_base_) * w.kv_local_dim);
  gemv_multi_dev_xf16(w.attn_k, Xb_f16, Xb, ntok, keys_base);
  gemv_multi_dev_xf16(w.attn_v, Xb_f16, Xb, ntok, values_base);
  if (g_.indexer) {
    gemv_multi_dev_xf16(w.idx_q, Xb_f16, Xb, ntok, idx_q);
    gemv_multi_dev_xf16(w.idx_k, Xb_f16, Xb, ntok,
                        sd_.indexer_keys + static_cast<std::size_t>(pos_base_) * g_.idx_dim);
  }
  // P11: 视觉 prompt 启用 Qwen4exp interleaved 3D M-RoPE ([T, H, W], sections=[11, 11, 10])。
  std::int32_t* d_pos_thw = nullptr;
  int mrope_sec_h = 0, mrope_sec_w = 0;
  if (pt10::vision::has_active_embeddings()) {
    std::vector<std::int32_t> pos_thw;
    int mrope_delta = 0;
    if (pt10::vision::build_mrope_positions(tokens_, pos_base_ll, pos_thw, &mrope_delta)) {
      const std::size_t n_bytes = pos_thw.size() * sizeof(std::int32_t);
      d_pos_thw = reinterpret_cast<std::int32_t*>(ppool_.alloc(n_bytes, "tp_fullb_mrope_pos"));
      h2d(d_pos_thw, pos_thw.data(), n_bytes, "tp mrope pos H2D");
      if (g_.rotary_dim == 64) {
        mrope_sec_h = 11;
        mrope_sec_w = 10;
      } else {
        mrope_sec_h = static_cast<int>(g_.rotary_dim / 6);
        mrope_sec_w = static_cast<int>(g_.rotary_dim / 6);
      }
    }
  }
  auto apply_rope = [&](float* base, long long stride, long long rows, long long hd_v,
                        long long rdim) {
    if (d_pos_thw != nullptr) {
      prefill::mrope_batch(base, stride, rows, hd_v, rdim, g_.rope_theta, d_pos_thw,
                           mrope_sec_h, mrope_sec_w, ntok, nullptr);
    } else {
      prefill::rope_batch(base, stride, rows, hd_v, rdim, g_.rope_theta, pos_base_ll, ntok,
                          nullptr);
    }
  };
  prefill::rmsnorm_batch(keys_base, kv_stride, w.k_norm, kv_heads, hd, g_.eps, ntok, keys_base,
                         kv_stride, nullptr);
  apply_rope(keys_base, kv_stride, kv_heads, hd, g_.rotary_dim);
  if (kv16) {
    const std::size_t n_kv = ntok_ * w.kv_local_dim;
    const unsigned int blks = static_cast<unsigned int>((n_kv + 255u) / 256u);
    if (w.kv_block_table != nullptr) {
      copy_kv_f32_to_f16_paged_kernel<<<blks, 256, 0, nullptr>>>(
          keys_base, values_base, w.kv_keys_f16, w.kv_values_f16, w.kv_block_table,
          static_cast<int>(w.kv_block_size), pos_base_, ntok_, w.kv_local_dim);
    } else {
      copy_kv_f32_to_f16_kernel<<<blks, 256, 0, nullptr>>>(
          keys_base, values_base,
          w.kv_keys_f16 + static_cast<std::size_t>(pos_base_) * w.kv_local_dim,
          w.kv_values_f16 + static_cast<std::size_t>(pos_base_) * w.kv_local_dim, n_kv);
    }
    ck(cudaGetLastError(), "tp fullb kv f16 store");
  }
  if (g_.indexer) {
    float* ik_base = sd_.indexer_keys + static_cast<std::size_t>(pos_base_) * g_.idx_dim;
    prefill::rmsnorm_batch(idx_q, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps, ntok,
                           idx_q, idx_stride, nullptr);
    apply_rope(idx_q, idx_stride, idx_heads, idx_dim, idx_dim);
    prefill::rmsnorm_batch(ik_base, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, ntok, ik_base,
                           idx_dim, nullptr);
    apply_rope(ik_base, idx_dim, 1, idx_dim, idx_dim);
  }
  prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd, ntok,
                                    nullptr);
  prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, ntok, q_buf, qdim, nullptr);
  apply_rope(q_buf, qdim, heads, hd, g_.rotary_dim);

  // 本层新位置一次展开到 GQA rep 视图（FP16 模式直接 GQA 索引，无需展开）。
  if (!kv16) launch_expand_kv(w, pos_base_, ntok_);

  const bool qsa_sparse_on = g_.indexer && g_.qsa_topk > 0;
  long long dense_end = ntok;
  if (qsa_sparse_on) {
    dense_end = std::min(ntok,
                         std::max(0LL, static_cast<long long>(g_.qsa_topk) - pos_base_ll));
  }
  const long long gen_end = kv16 ? 0LL : std::min(dense_end, std::max(0LL, 8LL - pos_base_ll));
  const long long rep_stride = static_cast<long long>(heads) * hd;
  const bool attn_batch_geom =
      (hd % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(q_buf) & 15u) == 0) &&
      (kv16 ? (((reinterpret_cast<std::uintptr_t>(w.kv_keys_f16) & 7u) == 0) &&
               ((reinterpret_cast<std::uintptr_t>(w.kv_values_f16) & 7u) == 0))
            : (((reinterpret_cast<std::uintptr_t>(w.rep_keys) & 15u) == 0) &&
               ((reinterpret_cast<std::uintptr_t>(w.rep_values) & 15u) == 0)));
  const long long batch_lo = gen_end;
  const long long batch_hi = attn_batch_geom ? dense_end : gen_end;
  if (batch_lo < batch_hi) {
    if (kv16) {
      kernels::gpu_full_attn_batch_dense_kv_f16(
          q_buf + static_cast<std::size_t>(batch_lo) * qdim, qdim, w.kv_keys_f16, w.kv_values_f16,
          kv_stride, static_cast<long long>(heads), static_cast<long long>(kv_heads),
          static_cast<long long>(hd), gate_buf + static_cast<std::size_t>(batch_lo) * qdim, qdim,
          y_b + static_cast<std::size_t>(batch_lo) * qdim, qdim, batch_hi - batch_lo,
          static_cast<std::uint32_t>(pos_base_ll + batch_lo), nullptr, w.gqa, w.q_head_base,
          w.kv_head_base, w.kv_block_table, w.kv_block_size);
    } else {
      kernels::gpu_full_attn_batch_dense(
          q_buf + static_cast<std::size_t>(batch_lo) * qdim, qdim, w.rep_keys, w.rep_values,
          rep_stride, static_cast<long long>(heads), static_cast<long long>(heads),
          static_cast<long long>(hd), gate_buf + static_cast<std::size_t>(batch_lo) * qdim, qdim,
          y_b + static_cast<std::size_t>(batch_lo) * qdim, qdim, batch_hi - batch_lo,
          static_cast<std::uint32_t>(pos_base_ll + batch_lo), nullptr);
    }
  }
  // M25-2: QSA 块稀疏批量 FlashAttention Tensor Core（消除 pos >= 2048 逐 token 回退悬崖）
  long long qsa_batch_lo = ntok;
  long long qsa_batch_hi = ntok;
  if (kv16 && qsa_sparse_on && dense_end < ntok && attn_batch_geom && (hd == 128 || hd == 256) &&
      (w.kv_block_table == nullptr || (w.kv_block_size > 0 && (w.kv_block_size % 32) == 0))) {
    const long long qsa_ntok = ntok - dense_end;
    const long long qsa_pos_base = pos_base_ll + dense_end;
    const long long compress = g_.idx_compress > 0 ? static_cast<long long>(g_.idx_compress) : 1LL;
    const long long max_blocks = (pos_base_ll + ntok - 1LL) / compress + 1LL;
    float* qsa_scores_b =
        lalloc(static_cast<std::size_t>(qsa_ntok) * static_cast<std::size_t>(max_blocks),
               "tp_fullb_qsa_scores");
    auto* qsa_picked_b = static_cast<unsigned char*>(lpool_.alloc(
        static_cast<std::size_t>(qsa_ntok) * static_cast<std::size_t>(max_blocks),
        "tp_fullb_qsa_picked"));
    kernels::gpu_qsa_select_blocks_batch(
        idx_q + static_cast<std::size_t>(dense_end) * static_cast<std::size_t>(idx_stride),
        idx_stride, sd_.indexer_keys, qsa_ntok, qsa_pos_base, max_blocks, idx_heads, idx_dim,
        compress, g_.idx_budget_blocks, qsa_scores_b, qsa_picked_b, nullptr);
    kernels::gpu_full_attn_batch_dense_kv_f16(
        q_buf + static_cast<std::size_t>(dense_end) * qdim, qdim, w.kv_keys_f16, w.kv_values_f16,
        kv_stride, static_cast<long long>(heads), static_cast<long long>(kv_heads),
        static_cast<long long>(hd), gate_buf + static_cast<std::size_t>(dense_end) * qdim, qdim,
        y_b + static_cast<std::size_t>(dense_end) * qdim, qdim, qsa_ntok,
        static_cast<std::uint32_t>(qsa_pos_base), nullptr, w.gqa, w.q_head_base, w.kv_head_base,
        w.kv_block_table, w.kv_block_size, qsa_picked_b, max_blocks, compress);
    qsa_batch_lo = dense_end;
    qsa_batch_hi = ntok;
  }
  for (long long t = 0; t < ntok; ++t) {
    if ((t >= batch_lo && t < batch_hi) || (t >= qsa_batch_lo && t < qsa_batch_hi)) continue;
    const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
    const std::uint32_t n_pos = pos + 1;
    const unsigned char* dmask = nullptr;
    if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
      const std::uint32_t n_blocks = pos / compress + 1;
      if (n_blocks > w.qsa_nblocks_max) {
        throw Error(Error::Code::Internal, "gpu_model tp: qsa n_blocks overflow");
      }
      const float* idx_q_t = idx_q + static_cast<std::size_t>(t) * idx_stride;
      kernels::gpu_qsa_select_blocks(idx_q_t, sd_.indexer_keys, n_pos, pos, g_.idx_heads,
                                     g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores,
                                     w.qsa_picked, w.qsa_count, nullptr);
      kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask, nullptr);
      dmask = w.pos_mask;
    }
    const float* q_row = q_buf + static_cast<std::size_t>(t) * qdim;
    const float* gate_row = gate_buf + static_cast<std::size_t>(t) * qdim;
    float* y_row = y_b + static_cast<std::size_t>(t) * qdim;
    if (kv16) {
      kernels::gpu_full_attn_kv_f16(q_row, w.kv_keys_f16, w.kv_values_f16, n_pos, heads, kv_heads,
                                    hd, w.attn_out, gate_row, y_row, dmask, nullptr, w.gqa,
                                    w.q_head_base, w.kv_head_base, w.kv_block_table,
                                    w.kv_block_size);
    } else {
      kernels::gpu_full_attn(q_row, w.rep_keys, w.rep_values, n_pos, heads, heads, hd,
                             w.attn_out, gate_row, y_row, dmask, nullptr);
    }
  }

  const std::size_t hidden = g_.hidden;
  if (w.attn_o_split) {
    const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
    const bool full_cols = (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim));
    if (full_cols) {
      gemv_multi_allreduce_overlap(w.attn_o, y_b, static_cast<std::size_t>(qdim), out_b, ntok_);
    } else {
      for (long long t = 0; t < ntok; ++t) {
        gemv_dev(w.attn_o, y_b + static_cast<std::size_t>(t) * qdim + offset,
                 out_b + static_cast<std::size_t>(t) * hidden);
      }
      allreduce_batch(out_b, ntok_ * hidden);
    }
  } else {
    if (w.attn_o.cols != static_cast<std::uint64_t>(qdim)) {
      for (long long t = 0; t < ntok; ++t) {
        gemv_dev(w.attn_o, y_b + static_cast<std::size_t>(t) * qdim,
                 out_b + static_cast<std::size_t>(t) * hidden);
      }
    } else {
      gemv_multi_dev(w.attn_o, y_b, ntok, out_b);
    }
  }
}

void TpFastForward::moe_step(const float* xn, float* out) {
  MoeW& m = moe_;
  const arch::MoeDesc& md = p_.moe;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t top_k = md.experts_per_token;
  if (dev_route_) {
    // M13-P0：设备端路由（无每层 D2H/sync）。数值顺序与旧逐槽路径逐位一致：
    // routed 槽 0..top_k-1 顺序（非 owned 在 ptr_table 为 0 跳过）→ shared_split 时
    // shared 随后 → 1 次 allreduce → 非 split shared 最后；kernel 逐位口径见 gpu_ops.hpp。
    TpDevRouteRuntime& dr = tp_devroute_runtime();
    gemv_dev(m.router, xn, m.logits, stream_);
    kernels::gpu_moe_route(m.logits, static_cast<std::int64_t>(md.n_experts),
                           static_cast<std::int64_t>(top_k), md.score_function == "sigmoid",
                           static_cast<std::int64_t>(md.n_group),
                           static_cast<std::int64_t>(md.topk_group), md.renormalize, m.d_expert,
                           m.d_weight, stream_);
    if (m.has_shared) {
      gemv_dev(m.shared_router, xn, m.sscore, stream_);
      kernels::gpu_sigmoid(m.sscore, m.sgate, 1, stream_);
      gemv_dev(m.s_gate, xn, m.sg, stream_);
      gemv_dev(m.s_up, xn, m.su, stream_);
      glue::silu_mul(m.sg, m.su, m.sp, m.sw_local, stream_);
      gemv_dev(m.s_down, m.sp, m.sh, stream_);
    }
    kernels::gpu_devroute_gate_up_silu(
        m.d_expert, dr.ptr_dev, dr.meta_dev, static_cast<std::int64_t>(cur_layer_),
        static_cast<std::int64_t>(md.n_experts), static_cast<std::int64_t>(top_k),
        static_cast<std::int64_t>(m.exp_w), xn, dr_prod_, dr_err_, stream_);
    kernels::gpu_devroute_down_accum(
        m.d_expert, m.d_weight, dr.ptr_dev, dr.meta_dev,
        static_cast<std::int64_t>(cur_layer_), static_cast<std::int64_t>(md.n_experts),
        static_cast<std::int64_t>(top_k), static_cast<std::int64_t>(m.exp_w),
        static_cast<std::int64_t>(hidden), dr_prod_, out,
        (m.has_shared && m.shared_split) ? 1 : 0, m.has_shared ? m.sh : nullptr,
        m.has_shared ? m.sgate : nullptr, stream_);
    if (tp_.tp() > 1 || (m.has_shared && m.shared_split)) {
      parallel::tp_allreduce_sum(rt_, out, hidden);
    }
    if (m.has_shared && !m.shared_split) {
      glue::add_scaled_dev(out, m.sh, m.sgate, hidden, stream_);
    }
    return;
  }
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
// 交换池容纳真实 need：one-shot = 4*tp*bytes，push+reduce = 4*tp*align4(ceil(n/tp))*4
// （≈16n 字节，与 tp 无关，双缓冲两 parity 已计入）；长 ntok 时单次整块会超出测试/Engine
// 当前 32 MiB 交换池，因此按并行层查询的真实容量分块（tp_forward.hpp
// tp_allreduce_max_floats），所有 rank 用相同参数（ntok/hidden/tp/pool 一致）得到相同的
// 分块序列，不死锁。
// M13-TP4X：旧公式 (pool/(8*tp))/4 对 pushreduce 过度保守（TP4 1 MiB、TP2 2 MiB 上限
// → TP4 把每层 [2056,2048] 拆 17 块、TP2 拆 9 块），改为真实容量后 TP4/TP2 均为 3 块
// （n_max = tp*floor4((pool−kFlagRegionBytes)/(16*tp)) = 2,096,896 floats @32 MiB）。
// 分块只改变集合调用的分块/轮数，跨 rank 求和顺序仍固定为 rank0..R-1 升序（逐位不变）。
void TpFastForward::ensure_batch_buffers() {
  if (batch_ready_) return;
  batch_ready_ = true;
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  stacks_dev_ = static_cast<float**>(ppool_.alloc(ntok_ * sizeof(float*), "tp_b_stacks_dev"));
  ck(cudaMemcpyAsync(stacks_dev_, stacks_.data(), ntok_ * sizeof(float*),
                     cudaMemcpyHostToDevice, 0),
     "tp batch stack pointers H2D");
  b_mixed_ = palloc(ntok_ * hidden, "tp_b_mixed");
  b_mixer_out_ = palloc(ntok_ * hidden, "tp_b_mixer_out");
  b_inject_a_ = palloc(ntok_ * streams, "tp_b_inject_a");
  b_xb_ = palloc(ntok_ * hidden, "tp_b_xb");
  b_inject_f_ = palloc(ntok_ * streams, "tp_b_inject_f");
  b_out_ = palloc(ntok_ * hidden, "tp_b_out");
  b_xn_ = palloc(ntok_ * width, "tp_b_xn");
  b_lo_ = palloc(ntok_ * lowrank, "tp_b_lo");
}

void TpFastForward::allreduce_batch(float* buf, std::size_t n_floats) {
  if (n_floats == 0) return;
  // M13-TP4X：按 RankRuntime 真实容量分块（见上方注释）；对齐到 4 float 保持 16B 对齐。
  std::size_t max_floats = parallel::tp_allreduce_max_floats(rt_);
  max_floats = (max_floats / 4u) * 4u;
  if (max_floats < 4u) max_floats = 4u;
  std::size_t off = 0;
  while (off < n_floats) {
    const std::size_t n = std::min<std::size_t>(max_floats, n_floats - off);
    parallel::tp_allreduce_sum(rt_, buf + off, n);
    off += n;
  }
}

void TpFastForward::gemv_multi_allreduce_overlap(const DevWeight& w, const float* in_b,
                                                 std::size_t in_stride, float* out_b,
                                                 std::size_t ntok) {
  const std::size_t hidden = g_.hidden;
  if (!parse_prefill_comm_overlap() || stream_ != nullptr || tp_.tp() <= 1 || ntok < 256) {
    gemv_multi_dev(w, in_b, static_cast<std::int64_t>(ntok), out_b, stream_);
    allreduce_batch(out_b, ntok * hidden);
    return;
  }
  TpPrefillOverlapCtx& ov = tp_prefill_overlap_ctx();
  ov.ensure();
  const std::size_t max_floats = parallel::tp_allreduce_max_floats(rt_);
  const std::size_t max_toks = std::max<std::size_t>(64, (max_floats / hidden) & ~std::size_t(7));
  const std::size_t target_toks = std::max<std::size_t>(64, ((ntok + 3u) / 4u + 7u) & ~std::size_t(7));
  const std::size_t chunk_toks = std::min<std::size_t>(max_toks, target_toks);
  int ci = 0;
  for (std::size_t t0 = 0; t0 < ntok; t0 += chunk_toks) {
    const std::size_t ct = std::min<std::size_t>(chunk_toks, ntok - t0);
    gemv_multi_dev(w, in_b + t0 * in_stride, static_cast<std::int64_t>(ct),
                   out_b + t0 * hidden, nullptr);
    const int ev_idx = ci & 7;
    ck(cudaEventRecord(ov.ev_comp[ev_idx], nullptr), "tp overlap ev_comp record");
    ck(cudaStreamWaitEvent(ov.comm_stream, ov.ev_comp[ev_idx], 0), "tp overlap wait ev_comp");
    {
      CommStreamGuard guard(ov.comm_stream);
      allreduce_batch(out_b + t0 * hidden, ct * hidden);
    }
    ++ci;
  }
  ck(cudaEventRecord(ov.ev_done, ov.comm_stream), "tp overlap ev_done record");
  ck(cudaStreamWaitEvent(nullptr, ov.ev_done, 0), "tp overlap wait ev_done");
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
  gemv_multi_dev(m.router, Xb, mtok, batch_logits, stream_);
  std::int32_t* d_sel =
      static_cast<std::int32_t*>(lpool_ptr_->alloc(ntok_ * top_k * sizeof(std::int32_t),
                                                   "tp_moe_batch_sel"));
  float* d_selw = lalloc(ntok_ * top_k, "tp_moe_batch_selw");
  // route_multi 与 gpu_moe_route 一致：未写槽位不修改，先填 -1 哨兵（group 过滤可能 < top_k）。
  ck(cudaMemsetAsync(d_sel, 0xFF, ntok_ * top_k * sizeof(std::int32_t), stream_),
     "tp moe batch sel memset");
  kernels::gpu_moe_route_multi(batch_logits, mtok, static_cast<std::int64_t>(n_experts), tk,
                               md.score_function == "sigmoid", static_cast<std::int64_t>(md.n_group),
                               static_cast<std::int64_t>(md.topk_group), md.renormalize, d_sel,
                               d_selw, stream_);

  // M16-2 / M24-1：小批次（ntok <= 16，覆盖 MTP verify 与 B=4 K=1/2/3）启用设备端路由零同步批量 MoE：
  // 0 次每层 D2H/CPU 分组/H2D 同步 + 批量 shared expert + 单次 allreduce_batch。
  if (dev_route_ && ntok_ <= 16 && dr_prod_ != nullptr && dr_err_ != nullptr) {
    TpDevRouteRuntime& dr = tp_devroute_runtime();
    float* sh_b = nullptr;
    float* sgate_b = nullptr;
    if (m.has_shared) {
      float* sc = lalloc(ntok_, "tp_moe_batch_dr_sscore");
      sgate_b = lalloc(ntok_, "tp_moe_batch_dr_sgate");
      float* sg_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_dr_sg");
      float* su_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_dr_su");
      float* sp_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_dr_sp");
      sh_b = lalloc(ntok_ * hidden, "tp_moe_batch_dr_sh");
      const void* Xb_f16 =
          (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && mtok >= 32)
              ? prefill::cublas_prepare_x_f16(
                    Xb, static_cast<std::size_t>(mtok) * static_cast<std::size_t>(hidden), stream_)
              : nullptr;
      gemv_multi_dev_xf16(m.shared_router, Xb_f16, Xb, mtok, sc, stream_);
      kernels::gpu_sigmoid(sc, sgate_b, mtok, stream_);
      gemv_multi_dev_xf16(m.s_gate, Xb_f16, Xb, mtok, sg_b, stream_);
      gemv_multi_dev_xf16(m.s_up, Xb_f16, Xb, mtok, su_b, stream_);
      glue::silu_mul(sg_b, su_b, sp_b,
                     static_cast<std::int64_t>(ntok_) * static_cast<std::int64_t>(m.sw_local),
                     stream_);
      gemv_multi_dev(m.s_down, sp_b, mtok, sh_b, stream_);
    }
    kernels::gpu_devroute_gate_up_silu_batch(
        d_sel, dr.ptr_dev, dr.meta_dev, static_cast<std::int64_t>(cur_layer_),
        static_cast<std::int64_t>(md.n_experts), static_cast<std::int64_t>(top_k),
        static_cast<std::int64_t>(m.exp_w), static_cast<std::int64_t>(hidden), mtok, Xb, dr_prod_,
        dr_err_, stream_);
    kernels::gpu_devroute_down_accum_batch(
        d_sel, d_selw, dr.ptr_dev, dr.meta_dev, static_cast<std::int64_t>(cur_layer_),
        static_cast<std::int64_t>(md.n_experts), static_cast<std::int64_t>(top_k),
        static_cast<std::int64_t>(m.exp_w), static_cast<std::int64_t>(hidden), mtok, dr_prod_,
        out_b, (m.has_shared && m.shared_split) ? 1 : 0, m.has_shared ? sh_b : nullptr,
        m.has_shared ? sgate_b : nullptr, stream_);
    if (tp_.tp() > 1 || (m.has_shared && m.shared_split)) {
      allreduce_batch(out_b, ntok_ * static_cast<std::size_t>(hidden));
    }
    if (m.has_shared && !m.shared_split) {
      glue::add_scaled_rows_dev(out_b, sh_b, sgate_b, mtok, static_cast<std::int64_t>(hidden),
                                stream_);
    }
    return;
  }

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
  void* Xg_f16 = nullptr;
  void* bP_f16 = nullptr;
  const bool moe_fp16_gu =
      (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16) &&
      (m.gate_exps.dtype == DType::F32 || kernels::gemv_block_bytes(m.gate_exps.dtype) > 0) &&
      (m.up_exps.dtype == DType::F32 || kernels::gemv_block_bytes(m.up_exps.dtype) > 0);
  const bool moe_fp16_down =
      moe_fp16_gu && parse_moe_fp16_down() &&
      (m.down_exps.dtype == DType::F32 || kernels::gemv_block_bytes(m.down_exps.dtype) > 0);
  if (max_c > 0) {
    Xg = lalloc(static_cast<std::size_t>(max_c) * hidden, "tp_moe_batch_xg");
    bG = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_g");
    bU = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_u");
    bP = lalloc(static_cast<std::size_t>(max_c) * m.exp_w, "tp_moe_batch_prod");
    bY = lalloc(static_cast<std::size_t>(max_c) * hidden, "tp_moe_batch_y");
    if (moe_fp16_gu && max_c >= 16) {
      Xg_f16 = lpool_.alloc(static_cast<std::size_t>(max_c) * hidden * sizeof(std::uint16_t),
                            "tp_moe_batch_xg_f16");
      if (moe_fp16_down) {
        bP_f16 = lpool_.alloc(static_cast<std::size_t>(max_c) * m.exp_w * sizeof(std::uint16_t),
                              "tp_moe_batch_prod_f16");
      }
    }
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
    if (moe_fp16_gu && me_i >= 16) {
      prefill::gather_rows_f32_to_f16_unchecked(Xb, mtok, hidden, dtok, me_i, Xg_f16, nullptr);
      slice_gemv_multi_xf16(m.gate_exps, dg, Xg_f16, me_i, bG);
      slice_gemv_multi_xf16(m.up_exps, du, Xg_f16, me_i, bU);
      if (moe_fp16_down) {
        prefill::silu_mul_to_f16_clamped(
            bG, bU, static_cast<std::size_t>(me_i) * static_cast<std::size_t>(m.exp_w), bP_f16,
            nullptr);
        slice_gemv_multi_xf16(m.down_exps, dd, bP_f16, me_i, bY);
      } else {
        glue::silu_mul(bG, bU, bP, me_i * static_cast<std::int64_t>(m.exp_w), nullptr);
        slice_gemv_multi(m.down_exps, dd, bP, me_i, bY);
      }
    } else {
      prefill::gather_rows_f32_unchecked(Xb, mtok, hidden, dtok, me_i, Xg, nullptr);
      slice_gemv_multi(m.gate_exps, dg, Xg, me_i, bG);
      slice_gemv_multi(m.up_exps, du, Xg, me_i, bU);
      glue::silu_mul(bG, bU, bP, me_i * static_cast<std::int64_t>(m.exp_w), nullptr);
      slice_gemv_multi(m.down_exps, dd, bP, me_i, bY);
    }
    // M9-3：按 host 构造的 slot*ntok+token 行号写入 slot-major yslot（无同步校验）。
    glue::scatter_store_rows(bY, yslot, d_arow + off, me_i, hidden, nullptr);
  }
  // M9-3 / M29：按旧路径槽位顺序（k=0..top_k-1）单遍融合 FFMA(fmaf) 累积（float4 向量化）：
  // 无效/非 owned 槽位 wslot=0 跳过，与逐 slot add_scaled_rows_dev 逐位一致。
  glue::add_scaled_slots_dev(out_b, yslot, wslot, static_cast<std::int64_t>(top_k),
                             static_cast<std::int64_t>(ntok_),
                             static_cast<std::int64_t>(hidden), nullptr);

  // 4) 共享专家批量（与旧 TP 语义一致：shared_split 在 allreduce 前加入本地 partial，
  //    Replicated shared 在 allreduce 后加入；M21-1 在 PT10_PREFILL_COMM_OVERLAP=1 时与
  //    allreduce_batch 跨流重叠）。
  const bool want_ov = parse_prefill_comm_overlap() && stream_ == nullptr && tp_.tp() > 1 &&
                       ntok_ >= 256;
  float* sh_b = nullptr;
  float* sgate_b = nullptr;
  if (m.has_shared && !m.shared_split && want_ov) {
    TpPrefillOverlapCtx& ov = tp_prefill_overlap_ctx();
    ov.ensure();
    ck(cudaEventRecord(ov.ev_comp[0], nullptr), "tp moe ov ev_comp");
    ck(cudaStreamWaitEvent(ov.comm_stream, ov.ev_comp[0], 0), "tp moe ov wait");
    {
      CommStreamGuard guard(ov.comm_stream);
      allreduce_batch(out_b, ntok_ * static_cast<std::size_t>(hidden));
    }
    float* sc = lalloc(ntok_, "tp_moe_batch_sscore");
    sgate_b = lalloc(ntok_, "tp_moe_batch_sgate");
    float* sg_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sg");
    float* su_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_su");
    float* sp_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sp");
    sh_b = lalloc(ntok_ * hidden, "tp_moe_batch_sh");
    const void* Xb_f16 =
        (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && mtok >= 32)
            ? prefill::cublas_prepare_x_f16(
                  Xb, static_cast<std::size_t>(mtok) * static_cast<std::size_t>(hidden), nullptr)
            : nullptr;
    gemv_multi_dev_xf16(m.shared_router, Xb_f16, Xb, mtok, sc);
    kernels::gpu_sigmoid(sc, sgate_b, mtok, nullptr);
    gemv_multi_dev_xf16(m.s_gate, Xb_f16, Xb, mtok, sg_b);
    gemv_multi_dev_xf16(m.s_up, Xb_f16, Xb, mtok, su_b);
    glue::silu_mul(sg_b, su_b, sp_b,
                   static_cast<std::int64_t>(ntok_) * static_cast<std::int64_t>(m.sw_local),
                   nullptr);
    gemv_multi_dev(m.s_down, sp_b, mtok, sh_b);
    ck(cudaEventRecord(ov.ev_done, ov.comm_stream), "tp moe ov ev_done");
    ck(cudaStreamWaitEvent(nullptr, ov.ev_done, 0), "tp moe ov wait_done");
    glue::add_scaled_rows_dev(out_b, sh_b, sgate_b, static_cast<std::int64_t>(ntok_),
                              static_cast<std::int64_t>(hidden), nullptr);
    return;
  }
  if (m.has_shared && m.shared_split && want_ov) {
    TpPrefillOverlapCtx& ov = tp_prefill_overlap_ctx();
    ov.ensure();
    float* sc = lalloc(ntok_, "tp_moe_batch_sscore");
    sgate_b = lalloc(ntok_, "tp_moe_batch_sgate");
    float* sg_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sg");
    float* su_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_su");
    float* sp_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sp");
    sh_b = lalloc(ntok_ * hidden, "tp_moe_batch_sh");
    const void* Xb_f16 =
        (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && mtok >= 32)
            ? prefill::cublas_prepare_x_f16(
                  Xb, static_cast<std::size_t>(mtok) * static_cast<std::size_t>(hidden), nullptr)
            : nullptr;
    gemv_multi_dev_xf16(m.shared_router, Xb_f16, Xb, mtok, sc);
    kernels::gpu_sigmoid(sc, sgate_b, mtok, nullptr);
    gemv_multi_dev_xf16(m.s_gate, Xb_f16, Xb, mtok, sg_b);
    gemv_multi_dev_xf16(m.s_up, Xb_f16, Xb, mtok, su_b);
    glue::silu_mul(sg_b, su_b, sp_b,
                   static_cast<std::int64_t>(ntok_) * static_cast<std::int64_t>(m.sw_local),
                   nullptr);
    const std::size_t max_floats = parallel::tp_allreduce_max_floats(rt_);
    const std::size_t max_toks = std::max<std::size_t>(64, (max_floats / hidden) & ~std::size_t(7));
    const std::size_t target_toks =
        std::max<std::size_t>(64, ((ntok_ + 3u) / 4u + 7u) & ~std::size_t(7));
    const std::size_t chunk_toks = std::min<std::size_t>(max_toks, target_toks);
    int ci = 0;
    for (std::size_t t0 = 0; t0 < ntok_; t0 += chunk_toks) {
      const std::size_t ct = std::min<std::size_t>(chunk_toks, ntok_ - t0);
      gemv_multi_dev(m.s_down, sp_b + t0 * m.sw_local, static_cast<std::int64_t>(ct),
                     sh_b + t0 * hidden);
      glue::add_scaled_rows_dev(out_b + t0 * hidden, sh_b + t0 * hidden, sgate_b + t0,
                                static_cast<std::int64_t>(ct), static_cast<std::int64_t>(hidden),
                                nullptr);
      const int ev_idx = ci & 7;
      ck(cudaEventRecord(ov.ev_comp[ev_idx], nullptr), "tp moe split ov ev_comp");
      ck(cudaStreamWaitEvent(ov.comm_stream, ov.ev_comp[ev_idx], 0), "tp moe split ov wait");
      {
        CommStreamGuard guard(ov.comm_stream);
        allreduce_batch(out_b + t0 * hidden, ct * hidden);
      }
      ++ci;
    }
    ck(cudaEventRecord(ov.ev_done, ov.comm_stream), "tp moe split ov ev_done");
    ck(cudaStreamWaitEvent(nullptr, ov.ev_done, 0), "tp moe split ov wait_done");
    return;
  }
  if (m.has_shared) {
    float* sc = lalloc(ntok_, "tp_moe_batch_sscore");
    sgate_b = lalloc(ntok_, "tp_moe_batch_sgate");
    float* sg_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sg");
    float* su_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_su");
    float* sp_b = lalloc(ntok_ * m.sw_local, "tp_moe_batch_sp");
    sh_b = lalloc(ntok_ * hidden, "tp_moe_batch_sh");
    const void* Xb_f16 =
        (parse_prefill_cublas_mode() == PrefillCublasMode::Fp16 && mtok >= 32)
            ? prefill::cublas_prepare_x_f16(
                  Xb, static_cast<std::size_t>(mtok) * static_cast<std::size_t>(hidden), nullptr)
            : nullptr;
    gemv_multi_dev_xf16(m.shared_router, Xb_f16, Xb, mtok, sc);
    kernels::gpu_sigmoid(sc, sgate_b, mtok, nullptr);
    gemv_multi_dev_xf16(m.s_gate, Xb_f16, Xb, mtok, sg_b);
    gemv_multi_dev_xf16(m.s_up, Xb_f16, Xb, mtok, su_b);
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
  cur_layer_ = l;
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
  const std::uint32_t streams = g_.hc_streams;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, lpool_,
                                   "hc_attn_norm.weight", true);
  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, lpool_,
                                   "hc_ffn_norm.weight", true);
  // M14-1：移植单卡 M12-3 HC Q8_0 原生字节驻留与 decode 核内直读（PT10_HC_Q8_DIRECT=0 回退 F32）。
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
    HostFull hu;
    const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
    DevWeight upw =
        load_full(hc_up_names[side], width, lowrank, lpool_, hc_up_what[side], !want_q8);
    DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, lpool_,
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
  // prefill 批处理从 ppool_ 分配整次 forward 复用的临时 F32 scratch（不持久驻留 1.35 GB）。
  auto prep_hc_q8_scratch = [&](int side) {
    const std::size_t n_up = static_cast<std::size_t>(width) * lowrank;
    const std::size_t n_di = static_cast<std::size_t>(lowrank + streams) * width;
    if (hc8_scr_up_ == nullptr || hc8_scr_up_n_ < n_up) {
      hc8_scr_up_ = static_cast<float*>(ppool_.alloc(n_up * sizeof(float), "tp_hc_q8_scratch_up"));
      hc8_scr_up_n_ = n_up;
    }
    if (hc8_scr_di_ == nullptr || hc8_scr_di_n_ < n_di) {
      hc8_scr_di_ = static_cast<float*>(ppool_.alloc(n_di * sizeof(float), "tp_hc_q8_scratch_di"));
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
  // M13-P0：设备端路由 decode（ntok==1）强制走逐 token 路径（HC/GDN/FullAttn 单 token 核
  // 与批路径逐位等价，M12-1 已验证），从而 moe_step 可消费设备端路由/指针表；否则保持原分派。
  if (!moe_batch_enabled_ || (dev_route_ && ntok_ == 1)) {
    for (std::size_t t = 0; t < ntok_; ++t) {
      const std::uint32_t pos = pos_base_ + static_cast<std::uint32_t>(t);
      float* stack = stacks_[t];
      // M5-1：PLE 在 PLE 层 attention HC read 之前向残差栈注入（各 rank replicated）。
      if (ple_on_ && ple_.has_layer(l)) {
        ple_.inject_token_prepared(l, t, stack);
      }
      const float hc_off = parse_hc_offset();
      if (hc_q8_a) {
        kernels::gpu_hc_read_q8_with_scratch(stack, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                             streams, hidden, lowrank, hc_off, g_.eps, mixed_,
                                             xn_, lo_, inject_, nullptr);
      } else {
        kernels::gpu_hc_read_with_scratch(stack, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                          streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_,
                                          lo_, gate_, inject_, nullptr);
      }
      if (cur_full_) {
        full_attn_step(pos, mixed_, mixer_out_);
      } else {
        gdn_step(mixed_, mixer_out_);
        if (capture_gdn_snaps_ && t < gdn_snap_count_) {
          TpMtpRuntime& mtp = tp_mtp_runtime();
          const std::size_t conv_bytes =
              static_cast<std::size_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) *
              gdn_conv_ch_local_ * sizeof(float);
          const std::size_t ssm_bytes =
              static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k *
              sizeof(float);
          if (conv_bytes > 0) {
            ck(cudaMemcpyAsync(mtp.snap_conv[t][cur_layer_], sd_.conv_hist, conv_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "mtp snap conv_hist single");
          }
          if (ssm_bytes > 0) {
            ck(cudaMemcpyAsync(mtp.snap_ssm[t][cur_layer_], sd_.ssm, ssm_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "mtp snap ssm single");
          }
        }
      }
      kernels::gpu_hc_write(stack, mixer_out_, inject_, streams, hidden, nullptr);
      if (hc_q8_f) {
        kernels::gpu_hc_read_q8_with_scratch(stack, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                             streams, hidden, lowrank, hc_off, g_.eps, mixed_,
                                             xn_, lo_, inject_, nullptr);
      } else {
        kernels::gpu_hc_read_with_scratch(stack, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                          streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_,
                                          lo_, gate_, inject_, nullptr);
      }
      moe_step(mixed_, ffn_out_);
      kernels::gpu_hc_write(stack, ffn_out_, inject_, streams, hidden, nullptr);
    }
  } else {
    // M12-1：预填批处理（HC/GDN/FullAttn 批核 + HC attn/ffn 批量读写 + 批量 MoE）。
    ensure_batch_buffers();
    if (ple_on_ && ple_.has_layer(l)) {
      ple_.inject_batch_prepared(l, stacks_dev_, stacks_.data(), ntok_);
    }
    const float hc_off = parse_hc_offset();
    const PrefillCublasMode hc_cublas = parse_prefill_cublas_mode();
    if (hc_q8_a && ntok_ <= 8) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                    streams, hidden, lowrank, hc_off, g_.eps,
                                    static_cast<std::int64_t>(ntok_), b_mixed_, b_xn_, b_lo_,
                                    b_inject_a_, nullptr);
    } else {
      if (hc_q8_a) prep_hc_q8_scratch(0);
      if (hc_cublas != PrefillCublasMode::Off && ntok_ >= 32) {
        prefill::hc_read_batch_cublas(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                      streams, hidden, lowrank, hc_off, g_.eps,
                                      static_cast<long long>(ntok_), b_mixed_, b_xn_, b_lo_,
                                      b_inject_a_, hc_cublas == PrefillCublasMode::Fp16, nullptr);
      } else {
        prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                               streams, hidden, lowrank, hc_off, g_.eps,
                               static_cast<long long>(ntok_), b_mixed_, b_xn_, b_lo_, b_inject_a_,
                               nullptr);
      }
    }
    if (cur_full_) {
      full_attn_batch_step(b_mixed_, b_mixer_out_);
    } else {
      gdn_batch_step(b_mixed_, b_mixer_out_);
    }
    prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden,
                            static_cast<long long>(ntok_), nullptr);
    if (hc_q8_f && ntok_ <= 8) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                    streams, hidden, lowrank, hc_off, g_.eps,
                                    static_cast<std::int64_t>(ntok_), b_xb_, b_xn_, b_lo_,
                                    b_inject_f_, nullptr);
    } else {
      if (hc_q8_f) prep_hc_q8_scratch(1);
      if (hc_cublas != PrefillCublasMode::Off && ntok_ >= 32) {
        prefill::hc_read_batch_cublas(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                      streams, hidden, lowrank, hc_off, g_.eps,
                                      static_cast<long long>(ntok_), b_xb_, b_xn_, b_lo_,
                                      b_inject_f_, hc_cublas == PrefillCublasMode::Fp16, nullptr);
      } else {
        prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                               streams, hidden, lowrank, hc_off, g_.eps,
                               static_cast<long long>(ntok_), b_xb_, b_xn_, b_lo_, b_inject_f_,
                               nullptr);
      }
    }
    moe_batch_step(b_xb_, b_out_);
    lpool_peak_ = std::max(lpool_peak_, lpool_.total_bytes());
    ++moe_batch_layers_;
    ++moe_batch_calls_;
    moe_batch_tokens_ += ntok_;
    prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, g_.hc_streams, hidden,
                            static_cast<long long>(ntok_), nullptr);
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
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w = load_full(up_name, width, lowrank, ppool_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, ppool_, "output_hc_down.weight", !want_fin_q8);
  // M11-1 + M14-1：final HC 只对最后一个 token 计算，Q8_0 时直接核内解码。
  const float hc_off = parse_hc_offset();
  if (want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 && down_w.raw != nullptr &&
      down_w.dtype == DType::Q8_0) {
    kernels::gpu_hc_read_q8_with_scratch(stacks_[ntok_ - 1], nm, up_w.raw, down_w.raw, nullptr,
                                         streams, hidden, lowrank, hc_off, g_.eps, final_, xn_, lo_,
                                         nullptr, nullptr);
  } else {
    const float* up = ensure_f32(up_w, ppool_, "output_hc_up.weight");
    const float* down = ensure_f32(down_w, ppool_, "output_hc_down.weight");
    kernels::gpu_hc_read_with_scratch(stacks_[ntok_ - 1], nm, up, down, nullptr, streams, hidden,
                                      lowrank, hc_off, g_.eps, final_, xn_, lo_, gate_, nullptr,
                                      nullptr);
  }
  if (last_hidden_ != nullptr) {
    last_hidden_->assign(hidden, 0.0f);
    ck(cudaMemcpyAsync(last_hidden_->data(), final_, hidden * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "tp final hidden D2H");
  }
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    WInfo lm = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
    const int lm_topk = parse_tp_lmhead_topk();
    if (lm_topk > 0 && lm.mode == parallel::TpShardMode::RowSplit && tp_.tp() > 1) {
      const std::uint64_t nloc = lm.local_rows;
      if (nloc == 0 || lm.local_cols != hidden) {
        throw Error(Error::Code::Contract, "gpu_model tp: lm_head local shape mismatch");
      }
      float* d_local = palloc(static_cast<std::size_t>(nloc), "tp_local_logits");
      gemv_dev(lm.w, final_, d_local);
      const int k_eff = static_cast<int>(
          std::min<std::uint64_t>(static_cast<std::uint64_t>(lm_topk), nloc));
      const std::size_t n_pair_floats =
          ((static_cast<std::size_t>(k_eff) * 2u + 3u) / 4u) * 4u;
      const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
      float* d_pair_local = palloc(n_pair_floats, "tp_lm_topk_local");
      float* d_pair_whole = palloc(n_pair_floats * tp_sz, "tp_lm_topk_whole");
      k_local_topk_f32<<<1, 256, 0, 0>>>(d_local, static_cast<std::uint32_t>(nloc),
                                         static_cast<std::uint32_t>(lm.rows_begin), k_eff,
                                         static_cast<int>(n_pair_floats), d_pair_local);
      ck(cudaGetLastError(), "tp lm_head local topk");
      const int dev = rt_.options().topology.device_ids.empty()
                          ? static_cast<int>(rt_.rank())
                          : rt_.options().topology.device_ids[rt_.rank()];
      DeviceBuffer lb(d_pair_local, n_pair_floats * sizeof(float), dev);
      DeviceBuffer wb(d_pair_whole, n_pair_floats * tp_sz * sizeof(float), dev);
      parallel::tp_allgather_rows(rt_, lb, wb);
      std::vector<float> h_pairs(n_pair_floats * tp_sz, 0.0f);
      ck(cudaMemcpyAsync(h_pairs.data(), d_pair_whole,
                         n_pair_floats * tp_sz * sizeof(float), cudaMemcpyDeviceToHost, 0),
         "tp lm_head topk D2H");
      ck(cudaStreamSynchronize(0), "gpu_model tp: final topk sync");
      struct Cand {
        float val;
        std::uint32_t id;
      };
      std::vector<Cand> cands;
      cands.reserve(tp_sz * static_cast<std::size_t>(k_eff));
      for (std::size_t r = 0; r < tp_sz; ++r) {
        const float* base = h_pairs.data() + r * n_pair_floats;
        for (int k = 0; k < k_eff; ++k) {
          const float v = base[2 * k + 0];
          std::uint32_t gid = 0xFFFFFFFFu;
          std::memcpy(&gid, &base[2 * k + 1], sizeof(std::uint32_t));
          if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v)) {
            cands.push_back(Cand{v, gid});
          }
        }
      }
      auto better = [](const Cand& a, const Cand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
      };
      const std::size_t take = std::min<std::size_t>(static_cast<std::size_t>(lm_topk),
                                                     cands.size());
      if (take > 0) {
        std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take),
                          cands.end(), better);
      }
      if (logits_->size() != g_.vocab) {
        logits_->assign(g_.vocab, -1.0e30f);
      } else {
        std::fill(logits_->begin(), logits_->end(), -1.0e30f);
      }
      for (std::size_t i = 0; i < take; ++i) {
        (*logits_)[cands[i].id] = cands[i].val;
      }
    } else {
      float* d_whole = palloc(g_.vocab, "tp_logits");
      if (lm.mode == parallel::TpShardMode::RowSplit) {
        const std::uint64_t nloc = lm.local_rows;
        if (nloc == 0 || lm.local_cols != hidden) {
          throw Error(Error::Code::Contract, "gpu_model tp: lm_head local shape mismatch");
        }
        float* d_local = palloc(static_cast<std::size_t>(nloc), "tp_local_logits");
        gemv_dev(lm.w, final_, d_local);
        const int dev = rt_.options().topology.device_ids.empty()
                            ? static_cast<int>(rt_.rank())
                            : rt_.options().topology.device_ids[rt_.rank()];
        DeviceBuffer lb(d_local, static_cast<std::size_t>(nloc) * sizeof(float), dev);
        DeviceBuffer wb(d_whole, static_cast<std::size_t>(g_.vocab) * sizeof(float), dev);
        parallel::tp_allgather_rows(rt_, lb, wb);
      } else if (lm.mode == parallel::TpShardMode::Replicated) {
        gemv_dev(lm.w, final_, d_whole);
      } else {
        throw Error(Error::Code::Contract, "gpu_model tp: unexpected lm_head shard mode",
                    parallel::to_string(lm.mode));
      }
      if (logits_->size() != g_.vocab) {
        logits_->assign(g_.vocab, 0.0f);
      }
      ck(cudaMemcpyAsync(logits_->data(), d_whole,
                         static_cast<std::size_t>(g_.vocab) * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "tp logits D2H");
    }
  }
  ck(cudaStreamSynchronize(0), "gpu_model tp: final sync");
  if (dev_route_) {
    std::int32_t ef = 0;
    ck(cudaMemcpy(&ef, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
       "tp devroute err D2H");
    if (ef != 0) {
      throw Error(Error::Code::Contract, "gpu_model tp: moe route expert out of range",
                  "device-route flag");
    }
  }
  ppool_bytes_ = ppool_.total_bytes();
}

// ---------------------------------------------------------------------------
// M15-2: TP Decode 全链路 CUDA Graph 捕获与回放
// ---------------------------------------------------------------------------
void TpFastForward::preload_graph_weights() {
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t hidden = g_.hidden;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    lpool_ptr_->reset();
    cur_layer_ = l;
    cur_full_ = g_.layer_full[l];
    const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
    (void)load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, *lpool_ptr_,
                       "hc_attn_norm.weight", true);
    (void)load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, *lpool_ptr_,
                       "hc_ffn_norm.weight", true);
    const std::string hc_up_names[2] = {layer_hc_name(prefix, "attn", "up"),
                                        layer_hc_name(prefix, "ffn", "up")};
    const std::string hc_di_names[2] = {layer_hc_name(prefix, "attn", "down_inject"),
                                        layer_hc_name(prefix, "ffn", "down_inject")};
    const char* const hc_up_what[2] = {"hc_attn_up.weight", "hc_ffn_up.weight"};
    const char* const hc_di_what[2] = {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"};
    for (int side = 0; side < 2; ++side) {
      const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
      HostFull hu;
      const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
      DevWeight upw =
          load_full(hc_up_names[side], width, lowrank, *lpool_ptr_, hc_up_what[side], !want_q8);
      DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, *lpool_ptr_,
                                hc_di_what[side], !want_q8);
      if (!(want_q8 && upw.raw != nullptr && upw.dtype == DType::Q8_0 && diw.raw != nullptr &&
            diw.dtype == DType::Q8_0)) {
        (void)ensure_f32(upw, *lpool_ptr_, hc_up_what[side]);
        (void)ensure_f32(diw, *lpool_ptr_, hc_di_what[side]);
      }
    }
    load_mixer(l, cur_full_, prefix);
    if (!g_.layer_moe[l]) {
      throw Error(Error::Code::Contract, "gpu_model tp: dense FFN not wired on GPU path",
                  "layer=" + std::to_string(l));
    }
    load_moe(l);
  }
  lpool_ptr_->reset();
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  (void)load_f32_vec(final_norm_name, width, *lpool_ptr_, "output_hc_norm.weight", true);
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w =
      load_full(up_name, width, lowrank, *lpool_ptr_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, *lpool_ptr_, "output_hc_down.weight", !want_fin_q8);
  if (!(want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 && down_w.raw != nullptr &&
        down_w.dtype == DType::Q8_0)) {
    (void)ensure_f32(up_w, *lpool_ptr_, "output_hc_up.weight");
    (void)ensure_f32(down_w, *lpool_ptr_, "output_hc_down.weight");
  }
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    (void)get_weight(lm_name, g_.vocab, hidden, *lpool_ptr_, "lm_head");
  }
  lpool_ptr_->reset();
}

void TpFastForward::run_layer_graph(std::uint32_t l, bool skip_ple) {
  (void)skip_ple;
  cur_layer_ = l;
  cur_full_ = g_.layer_full[l];
  lpool_ptr_->reset();
  sd_ = StateDev{};
  gdn_ = GdnW{};
  full_ = FullW{};
  moe_ = MoeW{};

  const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t hidden = g_.hidden;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, *lpool_ptr_,
                                   "hc_attn_norm.weight", true);
  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, *lpool_ptr_,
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
    HostFull hu;
    const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
    DevWeight upw =
        load_full(hc_up_names[side], width, lowrank, *lpool_ptr_, hc_up_what[side], !want_q8);
    DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, *lpool_ptr_,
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
      hc_up_f32[side] = ensure_f32(upw, *lpool_ptr_, hc_up_what[side]);
      hc_di_f32[side] = ensure_f32(diw, *lpool_ptr_, hc_di_what[side]);
      hc_inj_f32[side] = hc_di_f32[side] + static_cast<std::size_t>(lowrank) * width;
    }
  }
  load_mixer(l, cur_full_, prefix);
  load_moe(l);
  prepare_state(l, cur_full_);

  const float hc_off = parse_hc_offset();
  float* stack = stacks_[0];
  if (hc_up_q8[0] != nullptr) {
    kernels::gpu_hc_read_q8_with_scratch(stack, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                         streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                         inject_, stream_);
  } else {
    kernels::gpu_hc_read_with_scratch(stack, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                      streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                      gate_, inject_, stream_);
  }
  if (cur_full_) {
    full_attn_step_dpos(mixed_, mixer_out_);
  } else {
    gdn_step(mixed_, mixer_out_);
  }
  kernels::gpu_hc_write(stack, mixer_out_, inject_, streams, hidden, stream_);
  if (hc_up_q8[1] != nullptr) {
    kernels::gpu_hc_read_q8_with_scratch(stack, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                         streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                         inject_, stream_);
  } else {
    kernels::gpu_hc_read_with_scratch(stack, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                      streams, hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                      gate_, inject_, stream_);
  }
  moe_step(mixed_, ffn_out_);
  kernels::gpu_hc_write(stack, ffn_out_, inject_, streams, hidden, stream_);
}

void TpFastForward::finish_graph(TpDecodeGraphCache& gc) {
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const float* nm = load_f32_vec(final_norm_name, width, *ppool_ptr_, "output_hc_norm.weight", true);
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w =
      load_full(up_name, width, lowrank, *ppool_ptr_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, *ppool_ptr_, "output_hc_down.weight", !want_fin_q8);
  const float hc_off = parse_hc_offset();
  if (want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 && down_w.raw != nullptr &&
      down_w.dtype == DType::Q8_0) {
    kernels::gpu_hc_read_q8_with_scratch(stacks_[0], nm, up_w.raw, down_w.raw, nullptr, streams,
                                         hidden, lowrank, hc_off, g_.eps, final_, xn_, lo_, nullptr,
                                         stream_);
  } else {
    const float* up = ensure_f32(up_w, *ppool_ptr_, "output_hc_up.weight");
    const float* down = ensure_f32(down_w, *ppool_ptr_, "output_hc_down.weight");
    kernels::gpu_hc_read_with_scratch(stacks_[0], nm, up, down, nullptr, streams, hidden, lowrank,
                                      hc_off, g_.eps, final_, xn_, lo_, gate_, nullptr, stream_);
  }
  if (last_hidden_ != nullptr) {
    ck(cudaMemcpyAsync(gc.h_last_hidden, final_, hidden * sizeof(float), cudaMemcpyDeviceToHost,
                       stream_),
       "tp graph final hidden D2H");
  }
  gc.lm_topk_active = false;
  gc.d_whole_logits = nullptr;
  gc.d_pair_whole = nullptr;
  if (logits_ != nullptr) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    WInfo lm = get_weight(lm_name, g_.vocab, hidden, *ppool_ptr_, "lm_head");
    const int lm_topk = parse_tp_lmhead_topk();
    if (lm_topk > 0 && lm.mode == parallel::TpShardMode::RowSplit && tp_.tp() > 1) {
      const std::uint64_t nloc = lm.local_rows;
      float* d_local = palloc(static_cast<std::size_t>(nloc), "tp_graph_local_logits");
      gemv_dev(lm.w, final_, d_local, stream_);
      const int k_eff = static_cast<int>(
          std::min<std::uint64_t>(static_cast<std::uint64_t>(lm_topk), nloc));
      const std::size_t n_pair_floats =
          ((static_cast<std::size_t>(k_eff) * 2u + 3u) / 4u) * 4u;
      const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
      float* d_pair_local = palloc(n_pair_floats, "tp_graph_lm_topk_local");
      float* d_pair_whole = palloc(n_pair_floats * tp_sz, "tp_graph_lm_topk_whole");
      k_local_topk_f32<<<1, 256, 0, stream_>>>(d_local, static_cast<std::uint32_t>(nloc),
                                               static_cast<std::uint32_t>(lm.rows_begin), k_eff,
                                               static_cast<int>(n_pair_floats), d_pair_local);
      ck(cudaGetLastError(), "tp graph lm_head local topk");
      const int dev = rt_.options().topology.device_ids.empty()
                          ? static_cast<int>(rt_.rank())
                          : rt_.options().topology.device_ids[rt_.rank()];
      DeviceBuffer lb(d_pair_local, n_pair_floats * sizeof(float), dev);
      DeviceBuffer wb(d_pair_whole, n_pair_floats * tp_sz * sizeof(float), dev);
      parallel::tp_allgather_rows(rt_, lb, wb);
      ck(cudaMemcpyAsync(gc.h_pairs, d_pair_whole, n_pair_floats * tp_sz * sizeof(float),
                         cudaMemcpyDeviceToHost, stream_),
         "tp graph lm_head topk D2H");
      gc.lm_topk_active = true;
      gc.d_pair_whole = d_pair_whole;
      gc.n_pair_floats = n_pair_floats;
      gc.k_eff = k_eff;
    } else {
      float* d_whole = palloc(g_.vocab, "tp_graph_logits");
      if (lm.mode == parallel::TpShardMode::RowSplit) {
        const std::uint64_t nloc = lm.local_rows;
        float* d_local = palloc(static_cast<std::size_t>(nloc), "tp_graph_local_logits");
        gemv_dev(lm.w, final_, d_local, stream_);
        const int dev = rt_.options().topology.device_ids.empty()
                            ? static_cast<int>(rt_.rank())
                            : rt_.options().topology.device_ids[rt_.rank()];
        DeviceBuffer lb(d_local, static_cast<std::size_t>(nloc) * sizeof(float), dev);
        DeviceBuffer wb(d_whole, static_cast<std::size_t>(g_.vocab) * sizeof(float), dev);
        parallel::tp_allgather_rows(rt_, lb, wb);
      } else if (lm.mode == parallel::TpShardMode::Replicated) {
        gemv_dev(lm.w, final_, d_whole, stream_);
      } else {
        throw Error(Error::Code::Contract, "gpu_model tp: unexpected lm_head shard mode",
                    parallel::to_string(lm.mode));
      }
      gc.d_whole_logits = d_whole;
    }
  }
  ck(cudaMemcpyAsync(gc.h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_),
     "tp graph devroute err D2H");
}

bool TpFastForward::try_run_decode_graph() {
  if (!parse_tp_graph_enabled() || ntok_ != 1 || !dev_route_ || !use_state_cache_ ||
      !state_cache_resident_ || progress_) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;
  TpStateCache& sc = tp_state_cache();
  if (!state_cache_hit_ && pos_base_ > 0) {
    // state_cache miss 时先走普通路径完成一次性 KV 上传，下一步起命中图回放。
    return false;
  }
  if (sc.cap_pos < max_pos_) return false;

  const std::uint32_t n_pos = pos_base_ + 1;
  const bool attn_fast = (n_pos > 8);
  const bool qsa_active = (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk);
  const int lm_topk = parse_tp_lmhead_topk();
  const GpuTpWeightCacheInfo wci = gpu_tp_weight_cache_info();
  const GpuTpExpertCacheInfo eci = gpu_tp_expert_cache_info();

  TpGraphKey want_key;
  want_key.device = dev;
  want_key.geom_hash = sc.geom_hash;
  want_key.weight_table = reinterpret_cast<std::uintptr_t>(&w_);
  want_key.rt_ptr = reinterpret_cast<std::uintptr_t>(&rt_);
  want_key.state_alloc_gen = sc.alloc_gen;
  want_key.cap_pos = sc.cap_pos;
  want_key.weight_evictions = wci.evictions;
  want_key.expert_evictions = eci.evictions;
  want_key.attn_fast = attn_fast;
  want_key.qsa_active = qsa_active;
  want_key.ple_on = ple_on_;
  want_key.gdn_shard = gdn_shard_;
  want_key.hc_q8_direct = hc_q8_direct_;
  want_key.want_last_hidden = (last_hidden_ != nullptr);
  want_key.want_logits = (logits_ != nullptr);
  want_key.lm_topk = lm_topk;

  TpDecodeGraphCache& gc = tp_decode_graph_cache();
  gc.ensure_device(dev);

  struct SavedState {
    DevPool* ppool_ptr;
    DevPool* lpool_ptr;
    cudaStream_t stream;
    bool graph_dpos_mode;
    const std::int32_t* d_pos;
    std::uint32_t graph_cap_pos;
    bool graph_attn_fast;
    bool graph_qsa_active;
    float* mixed;
    float* mixer_out;
    float* ffn_out;
    float* inject;
    float* xn;
    float* lo;
    float* gate;
    float* stack0;
    float* final_v;
    float* dr_prod;
    std::int32_t* dr_err;
  };
  const SavedState saved{ppool_ptr_, lpool_ptr_, stream_,   graph_dpos_mode_, d_pos_,
                         graph_cap_pos_, graph_attn_fast_, graph_qsa_active_, mixed_,
                         mixer_out_, ffn_out_,   inject_,   xn_,              lo_,
                         gate_,      stacks_[0], final_,    dr_prod_,         dr_err_};
  auto restore = [&]() {
    ppool_ptr_ = saved.ppool_ptr;
    lpool_ptr_ = saved.lpool_ptr;
    stream_ = saved.stream;
    graph_dpos_mode_ = saved.graph_dpos_mode;
    d_pos_ = saved.d_pos;
    graph_cap_pos_ = saved.graph_cap_pos;
    graph_attn_fast_ = saved.graph_attn_fast;
    graph_qsa_active_ = saved.graph_qsa_active;
    mixed_ = saved.mixed;
    mixer_out_ = saved.mixer_out;
    ffn_out_ = saved.ffn_out;
    inject_ = saved.inject;
    xn_ = saved.xn;
    lo_ = saved.lo;
    gate_ = saved.gate;
    stacks_[0] = saved.stack0;
    final_ = saved.final_v;
    dr_prod_ = saved.dr_prod;
    dr_err_ = saved.dr_err;
  };

  stream_ = gc.stream;
  ppool_ptr_ = &gc.ppool;
  lpool_ptr_ = &gc.lpool;
  graph_dpos_mode_ = true;
  graph_cap_pos_ = sc.cap_pos;
  graph_attn_fast_ = attn_fast;
  graph_qsa_active_ = qsa_active;

  CommStreamGuard cguard(stream_);

  bool graph_hit = (gc.valid && gc.key == want_key);
  if (!graph_hit) {
    // Capture path
    gc.clear_execs();
    gc.ppool.reset();
    gc.lpool.reset();

    // 预分配足够大的 ppool/lpool 块，确保捕获期间绝不触发 cudaMalloc。
    const std::uint32_t hidden = g_.hidden;
    const std::uint32_t hcw = g_.hc_width;
    const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
    HostFull tok_hf;
    if (!host_full(tok_name, tok_hf)) {
      restore();
      return false;
    }
    const std::size_t emb_rb = row_bytes_or_throw(tok_hf.dtype, hidden, "token_embd", tok_name);

    mixed_ = palloc(hidden, "tp_g_mixed");
    mixer_out_ = palloc(hidden, "tp_g_mixer_out");
    ffn_out_ = palloc(hidden, "tp_g_ffn_out");
    inject_ = palloc(g_.hc_streams, "tp_g_inject");
    xn_ = palloc(hcw, "tp_g_xn");
    lo_ = palloc(g_.hc_lowrank, "tp_g_lo");
    gate_ = palloc(hcw, "tp_g_gate");
    stacks_[0] = palloc(hcw, "tp_g_stack0");
    final_ = palloc(hidden, "tp_g_final");
    const std::size_t kprod = static_cast<std::size_t>(p_.moe.experts_per_token) *
                              static_cast<std::size_t>(p_.moe.intermediate);
    dr_prod_ = palloc(kprod, "tp_g_dr_prod");
    dr_err_ = static_cast<std::int32_t*>(gc.ppool.alloc(sizeof(std::int32_t), "tp_g_dr_err"));
    gc.d_pos = static_cast<std::int32_t*>(gc.ppool.alloc(sizeof(std::int32_t), "tp_g_d_pos"));
    d_pos_ = gc.d_pos;
    gc.d_stack0 = stacks_[0];
    gc.d_final = final_;
    gc.d_emb_row_raw = gc.ppool.alloc(emb_rb, "tp_g_emb_raw");
    gc.emb_rb = emb_rb;
    gc.d_emb_partial = palloc(hidden, "tp_g_emb_partial");

    if (last_hidden_ != nullptr) {
      gc.ensure_h_last_hidden(hidden);
    }
    if (logits_ != nullptr && lm_topk > 0) {
      const std::size_t n_pf = ((static_cast<std::size_t>(lm_topk) * 2u + 3u) / 4u) * 4u;
      gc.ensure_h_pairs(n_pf * static_cast<std::size_t>(tp_.tp()));
    }

    // 预分配 lm_head scratch，避免捕获中 ppool 扩容触发 cudaMalloc
    const std::size_t pre_lm_bytes =
        (static_cast<std::size_t>(g_.vocab) * 2u + 4096u) * sizeof(float);
    void* pre_lm = gc.ppool.alloc(pre_lm_bytes, "tp_g_pre_lm");
    (void)pre_lm;
    // 回到 d_emb_partial 之后的固定偏移不够简洁，改为预热 ppool 后重置再按固定顺序分配
    gc.ppool.reset();
    mixed_ = palloc(hidden, "tp_g_mixed");
    mixer_out_ = palloc(hidden, "tp_g_mixer_out");
    ffn_out_ = palloc(hidden, "tp_g_ffn_out");
    inject_ = palloc(g_.hc_streams, "tp_g_inject");
    xn_ = palloc(hcw, "tp_g_xn");
    lo_ = palloc(g_.hc_lowrank, "tp_g_lo");
    gate_ = palloc(hcw, "tp_g_gate");
    stacks_[0] = palloc(hcw, "tp_g_stack0");
    final_ = palloc(hidden, "tp_g_final");
    dr_prod_ = palloc(kprod, "tp_g_dr_prod");
    dr_err_ = static_cast<std::int32_t*>(gc.ppool.alloc(sizeof(std::int32_t), "tp_g_dr_err"));
    gc.d_pos = static_cast<std::int32_t*>(gc.ppool.alloc(sizeof(std::int32_t), "tp_g_d_pos"));
    d_pos_ = gc.d_pos;
    gc.d_stack0 = stacks_[0];
    gc.d_final = final_;
    gc.d_emb_row_raw = gc.ppool.alloc(emb_rb, "tp_g_emb_raw");
    gc.emb_rb = emb_rb;
    gc.d_emb_partial = palloc(hidden, "tp_g_emb_partial");

    // 预加载全部权重进 tp_weight_cache 并预热 lpool（确保捕获中 0 cudaMalloc / 0 权重 H2D）
    const std::size_t fb_before = gpu_tp_weight_cache_info().fallbacks;
    preload_graph_weights();
    const GpuTpWeightCacheInfo wci_after = gpu_tp_weight_cache_info();
    if (wci_after.fallbacks > fb_before) {
      // 有权重未命中缓存（如缓存预算不足），无法安全捕获，静默回退 eager
      restore();
      return false;
    }
    want_key.weight_evictions = wci_after.evictions;
    // 确保预加载与前置 stream 0 状态全部落定
    ck(cudaStreamSynchronize(0), "tp graph pre-capture sync0");
    ck(cudaStreamSynchronize(stream_), "tp graph pre-capture sync");

    // 收集 PLE 分段边界
    gc.ple_layers.clear();
    if (ple_on_) {
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (ple_.has_layer(l)) gc.ple_layers.push_back(l);
      }
    }

    // 分段捕获：每个 PLE 层前切分（无 PLE 时全模型+finish 仅 1 张图）
    std::vector<std::pair<std::uint32_t, std::uint32_t>> segs;
    std::uint32_t cur_s = 0;
    for (std::uint32_t pl : gc.ple_layers) {
      segs.push_back({cur_s, pl});
      cur_s = pl;
    }
    segs.push_back({cur_s, g_.n_layers});

    bool capturing = false;
    try {
      for (std::size_t si = 0; si < segs.size(); ++si) {
        const std::uint32_t l0 = segs[si].first;
        const std::uint32_t l1 = segs[si].second;
        const bool is_last = (si + 1 == segs.size());
        if (l0 == l1 && !is_last) {
          gc.seg_execs.push_back(nullptr);
          continue;
        }
        ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed),
           "tp graph begin capture");
        capturing = true;
        if (si == 0) {
          ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), stream_),
             "tp graph dr_err clear");
        }
        for (std::uint32_t l = l0; l < l1; ++l) {
          run_layer_graph(l, true);
        }
        if (is_last) {
          finish_graph(gc);
        }
        cudaGraph_t graph = nullptr;
        ck(cudaStreamEndCapture(stream_, &graph), "tp graph end capture");
        capturing = false;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        ck(ie, "tp graph instantiate");
        gc.seg_execs.push_back(exec);
      }
      gc.key = want_key;
      gc.valid = true;
      ++gc.captures;
    } catch (...) {
      if (capturing) {
        cudaGraph_t g_drop = nullptr;
        if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
          cudaGraphDestroy(g_drop);
        }
      }
      gc.clear_execs();
      restore();
      return false;
    }
  } else {
    ++gc.hits;
  }

  // ---- Replay path (both capture-then-replay and steady-state hit) ----
  run_t0_ = Clock::now();
  *gc.h_pos = static_cast<std::int32_t>(pos_base_);
  ck(cudaMemcpyAsync(gc.d_pos, gc.h_pos, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_),
     "tp graph d_pos H2D");
  init_embedding_decode(gc.d_emb_row_raw, gc.d_emb_partial, gc.d_stack0);

  if (gc.ple_layers.empty()) {
    ck(cudaGraphLaunch(gc.seg_execs[0], stream_), "tp graph launch");
  } else {
    for (std::uint32_t pl : gc.ple_layers) {
      ple_.prepare_layer_tokens(pl, tokens_.data(), 1);
    }
    for (std::size_t si = 0; si < gc.seg_execs.size(); ++si) {
      if (si > 0) {
        const std::uint32_t pl = gc.ple_layers[si - 1];
        ck(cudaEventRecord(gc.ev_to_ple, stream_), "tp graph ev_to_ple");
        ck(cudaStreamWaitEvent(0, gc.ev_to_ple, 0), "tp graph wait_to_ple");
        ple_.inject_token_prepared(pl, 0, gc.d_stack0);
        ck(cudaEventRecord(gc.ev_from_ple, 0), "tp graph ev_from_ple");
        ck(cudaStreamWaitEvent(stream_, gc.ev_from_ple, 0), "tp graph wait_from_ple");
      }
      if (gc.seg_execs[si] != nullptr) {
        ck(cudaGraphLaunch(gc.seg_execs[si], stream_), "tp graph launch seg");
      }
    }
  }
  if (logits_ != nullptr && !gc.lm_topk_active) {
    if (logits_->size() != g_.vocab) {
      logits_->assign(g_.vocab, 0.0f);
    }
    ck(cudaMemcpyAsync(logits_->data(), gc.d_whole_logits,
                       static_cast<std::size_t>(g_.vocab) * sizeof(float),
                       cudaMemcpyDeviceToHost, stream_),
       "tp graph logits D2H");
  }
  ck(cudaStreamSynchronize(stream_), "tp graph replay sync");
  const Clock::time_point t_done = Clock::now();

  if (*gc.h_err != 0) {
    restore();
    throw Error(Error::Code::Contract, "gpu_model tp: moe route expert out of range",
                "device-route flag");
  }
  if (last_hidden_ != nullptr) {
    last_hidden_->assign(gc.h_last_hidden, gc.h_last_hidden + g_.hidden);
  }
  if (logits_ != nullptr && gc.lm_topk_active) {
    struct Cand {
      float val;
      std::uint32_t id;
    };
    const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
    const int k_eff = gc.k_eff;
    const std::size_t n_pair_floats = gc.n_pair_floats;
    std::vector<Cand> cands;
    cands.reserve(tp_sz * static_cast<std::size_t>(k_eff));
    for (std::size_t r = 0; r < tp_sz; ++r) {
      const float* base = gc.h_pairs + r * n_pair_floats;
      for (int k = 0; k < k_eff; ++k) {
        const float v = base[2 * k + 0];
        std::uint32_t gid = 0xFFFFFFFFu;
        std::memcpy(&gid, &base[2 * k + 1], sizeof(std::uint32_t));
        if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v)) {
          cands.push_back(Cand{v, gid});
        }
      }
    }
    auto better = [](const Cand& a, const Cand& b) {
      if (a.val != b.val) return a.val > b.val;
      return a.id < b.id;
    };
    const std::size_t take =
        std::min<std::size_t>(static_cast<std::size_t>(lm_topk), cands.size());
    if (take > 0) {
      std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take),
                        cands.end(), better);
    }
    if (logits_->size() == g_.vocab && logits_->data() == gc.last_logits_ptr &&
        gc.last_logits_size == g_.vocab && !gc.last_logits_ids.empty()) {
      for (std::uint32_t old_id : gc.last_logits_ids) {
        (*logits_)[old_id] = -1.0e30f;
      }
    } else if (logits_->size() != g_.vocab) {
      logits_->assign(g_.vocab, -1.0e30f);
    } else {
      std::fill(logits_->begin(), logits_->end(), -1.0e30f);
    }
    gc.last_logits_ids.clear();
    gc.last_logits_ids.reserve(take);
    for (std::size_t i = 0; i < take; ++i) {
      (*logits_)[cands[i].id] = cands[i].val;
      gc.last_logits_ids.push_back(cands[i].id);
    }
    gc.last_logits_ptr = logits_->data();
    gc.last_logits_size = g_.vocab;
  }

  state_cache_commit();
  if (stats_) {
    const double total_ms = std::chrono::duration<double, std::milli>(t_done - run_t0_).count();
    std::fprintf(stderr,
                 "[gpu-model-tp-fast] rank=%u tp=%u layers=%u tokens=%zu graph=1 hit=%d "
                 "captures=%llu hits=%llu segs=%zu layers_wall=%.2f ms final_wall=0.00 ms\n",
                 tp_.tp_rank(), tp_.tp(), g_.n_layers, ntok_, graph_hit ? 1 : 0,
                 (unsigned long long)gc.captures, (unsigned long long)gc.hits,
                 gc.seg_execs.size(), total_ms);
    std::fflush(stderr);
  }
  restore();
  return true;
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

  // M15.5：零分配 CUDA Graph 稳态快路径（跳过 cudaMemGetInfo / 40 层检查 / ppool cudaMalloc+cudaFree / dev_route_prepare）。
  if (ntok_ == 1 && !progress_ && parse_tp_graph_enabled() && !gpu_ple_env_enabled()) {
    const char* sr = std::getenv("PT10_GPU_STATE_RESIDENT");
    const char* dr = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (sr != nullptr && sr[0] == '1' && sr[1] == '\0' && dr != nullptr && dr[0] == '1' &&
        dr[1] == '\0') {
      TpDecodeGraphCache& gc = tp_decode_graph_cache();
      TpStateCache& sc = tp_state_cache();
      if (gc.valid && gc.ple_layers.empty() && gc.seg_execs.size() == 1 &&
          gc.seg_execs[0] != nullptr && sc.valid && sc.resident_owned &&
          sc.resident_owner == &st_ && sc.cached_position == pos_base_ && sc.cap_pos >= max_pos_) {
        const int dev = tp_current_cuda_device();
        const std::uint32_t n_pos = pos_base_ + 1;
        const bool attn_fast = (n_pos > 8);
        const bool qsa_active = (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk);
        const int lm_topk = parse_tp_lmhead_topk();
        const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
        const bool want_hc_q8 = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
        const char* gs = std::getenv("PT10_GPU_TP_GDN_SHARD");
        const bool want_gdn_env = (gs != nullptr && gs[0] == '1' && gs[1] == '\0');
        if (dev == gc.key.device && gc.key.geom_hash == sc.geom_hash &&
            gc.key.weight_table == reinterpret_cast<std::uintptr_t>(&w_) &&
            gc.key.rt_ptr == reinterpret_cast<std::uintptr_t>(&rt_) &&
            gc.key.state_alloc_gen == sc.alloc_gen && gc.key.cap_pos == sc.cap_pos &&
            gc.key.attn_fast == attn_fast && gc.key.qsa_active == qsa_active &&
            !gc.key.ple_on && gc.key.hc_q8_direct == want_hc_q8 &&
            gc.key.gdn_shard == want_gdn_env &&
            gc.key.want_last_hidden == (last_hidden_ != nullptr) &&
            gc.key.want_logits == (logits_ != nullptr) && gc.key.lm_topk == lm_topk &&
            gc.key.weight_evictions == gpu_tp_weight_cache_info().evictions &&
            gc.key.expert_evictions == gpu_tp_expert_cache_info().evictions) {
          stream_ = gc.stream;
          CommStreamGuard cguard(stream_);
          run_t0_ = Clock::now();
          *gc.h_pos = static_cast<std::int32_t>(pos_base_);
          ck(cudaMemcpyAsync(gc.d_pos, gc.h_pos, sizeof(std::int32_t), cudaMemcpyHostToDevice,
                             stream_),
             "tp graph fast d_pos H2D");
          init_embedding_decode(gc.d_emb_row_raw, gc.d_emb_partial, gc.d_stack0);
          ck(cudaGraphLaunch(gc.seg_execs[0], stream_), "tp graph fast launch");
          if (logits_ != nullptr && !gc.lm_topk_active) {
            if (logits_->size() != g_.vocab) {
              logits_->assign(g_.vocab, 0.0f);
            }
            ck(cudaMemcpyAsync(logits_->data(), gc.d_whole_logits,
                               static_cast<std::size_t>(g_.vocab) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "tp graph fast logits D2H");
          }
          ck(cudaStreamSynchronize(stream_), "tp graph fast sync");
          const Clock::time_point t_done = Clock::now();
          if (*gc.h_err != 0) {
            throw Error(Error::Code::InvalidArgument,
                        "gpu_model tp: devroute expert id out of range (graph fast)");
          }
          if (last_hidden_ != nullptr) {
            last_hidden_->assign(gc.h_last_hidden, gc.h_last_hidden + g_.hidden);
          }
          if (logits_ != nullptr && gc.lm_topk_active) {
            struct Cand {
              float val;
              std::uint32_t id;
            };
            const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
            const int k_eff = gc.k_eff;
            const std::size_t n_pair_floats = gc.n_pair_floats;
            std::vector<Cand> cands;
            cands.reserve(tp_sz * static_cast<std::size_t>(k_eff));
            for (std::size_t r = 0; r < tp_sz; ++r) {
              const float* base = gc.h_pairs + r * n_pair_floats;
              for (int k = 0; k < k_eff; ++k) {
                const float v = base[2 * k + 0];
                std::uint32_t gid = 0xFFFFFFFFu;
                std::memcpy(&gid, &base[2 * k + 1], sizeof(std::uint32_t));
                if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v)) {
                  cands.push_back(Cand{v, gid});
                }
              }
            }
            auto better = [](const Cand& a, const Cand& b) {
              if (a.val != b.val) return a.val > b.val;
              return a.id < b.id;
            };
            const std::size_t take =
                std::min<std::size_t>(static_cast<std::size_t>(lm_topk), cands.size());
            if (take > 0) {
              std::partial_sort(cands.begin(),
                                cands.begin() + static_cast<std::ptrdiff_t>(take), cands.end(),
                                better);
            }
            if (logits_->size() == g_.vocab && logits_->data() == gc.last_logits_ptr &&
                gc.last_logits_size == g_.vocab && !gc.last_logits_ids.empty()) {
              for (std::uint32_t old_id : gc.last_logits_ids) {
                (*logits_)[old_id] = -1.0e30f;
              }
            } else if (logits_->size() != g_.vocab) {
              logits_->assign(g_.vocab, -1.0e30f);
            } else {
              std::fill(logits_->begin(), logits_->end(), -1.0e30f);
            }
            gc.last_logits_ids.clear();
            gc.last_logits_ids.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
              (*logits_)[cands[i].id] = cands[i].val;
              gc.last_logits_ids.push_back(cands[i].id);
            }
            gc.last_logits_ptr = logits_->data();
            gc.last_logits_size = g_.vocab;
          }
          sc.cached_position = max_pos_;
          st_.position = max_pos_;
          ++gc.hits;
          if (stats_) {
            const double total_ms =
                std::chrono::duration<double, std::milli>(t_done - run_t0_).count();
            std::fprintf(stderr,
                         "[gpu-model-tp-fast] rank=%u tp=%u layers=%u tokens=%zu graph=1 hit=1 "
                         "fast=1 captures=%llu hits=%llu segs=1 layers_wall=%.2f ms "
                         "final_wall=0.00 ms\n",
                         tp_.tp_rank(), tp_.tp(), g_.n_layers, ntok_,
                         (unsigned long long)gc.captures, (unsigned long long)gc.hits, total_ms);
            std::fflush(stderr);
          }
          return;
        }
      }
    }
  }
  // 非图快路径（如 prefill 或回退 eager）可能写入全量 logits，清空稀疏追踪。
  tp_decode_graph_cache().last_logits_ids.clear();
  moe_batch_mode_ = parse_moe_batch_mode();
  moe_batch_enabled_ = moe_batch_mode_ == MoeBatchMode::On ||
                       (moe_batch_mode_ == MoeBatchMode::Auto && ntok_ >= kMoeBatchThreshold);
  {
    const char* e = std::getenv("PT10_TC_GEMM");
    g_tp_tc_on = (e != nullptr && e[0] == '1' && e[1] == '\0');
    const char* md = std::getenv("PT10_TC_GEMM_MODE");
    g_tp_tc_dual = !(md != nullptr && std::strcmp(md, "single") == 0);
  }
  rounds_start_ = rt_.exchange_rounds();
  bytes_start_ = rt_.exchange_bytes();
  {
    TpWeightCache& wc = tp_weight_cache();
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    epoch_ = ++wc.epoch;
  }
  cache_t0_info_ = gpu_tp_weight_cache_info();
  // M12-2：TP 专家 VRAM 缓存（PT10_GPU_TP_EXPERT_CACHE_MB）。启动前守卫：预算超设备总显存
  // 明确拒绝；预算内 cudaMalloc 失败/无可驱逐条目回退旧 lpool_ 上传（不计入错误）。
  {
    const std::size_t ebudget = tp_expert_cache_budget_bytes();
    expert_budget_ = ebudget;
    expert_dev_ = tp_current_cuda_device();
    if (ebudget > 0) {
      std::size_t free_b = 0;
      std::size_t total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0 &&
          ebudget > total_b) {
        throw Error(Error::Code::InvalidArgument,
                    "gpu_model tp: expert cache budget exceeds device memory: need=" +
                        std::to_string(ebudget >> 20) + " MB > device=" +
                        std::to_string(total_b >> 20) + " MB");
      }
    }
    TpExpertCache& ec = tp_expert_cache();
    std::lock_guard<std::recursive_mutex> lk(ec.mu);
    expert_epoch_ = ++ec.epoch;
  }
  expert_t0_info_ = gpu_tp_expert_cache_info();

  // M12-1：先由首个 full 层推导本 rank full-attn 本地布局（与 load_mixer 同规则），用于
  // StateCache 几何检查；多个 full 层布局不一致时禁缓存回退临时缓冲。
  full_layout_ = FullLayout{};
  bool plan_conflict = false;
  bool layout_seen = false;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (!g_.layer_full[l]) continue;
    FullLayout pl = compute_full_layout(l);
    if (!layout_seen) {
      full_layout_ = pl;
      layout_seen = true;
    } else if (pl.heads_local != full_layout_.heads_local ||
               pl.kv_heads_local != full_layout_.kv_heads_local ||
               pl.q_head_base != full_layout_.q_head_base ||
               pl.kv_head_base != full_layout_.kv_head_base ||
               pl.kv_local_dim != full_layout_.kv_local_dim || pl.gqa != full_layout_.gqa) {
      plan_conflict = true;
    }
  }
  if (plan_conflict) full_layout_ = FullLayout{};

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
  ppool_bytes_ = ppool_.total_bytes();
  // M14-1：TP 路径 HC Q8_0 直读开关（默认开；仅 "0" 退回旧 F32 展开路径）。
  {
    const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
    hc_q8_direct_ = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
  }
  // M14-2：GDN 线性注意力按头 TP 切分（opt-in，PT10_GPU_TP_GDN_SHARD=1 启用）。
  gdn_shard_ = false;
  gdn_k_heads_local_ = g_.gdn_k_heads;
  gdn_k_head_base_ = 0;
  gdn_v_heads_local_ = g_.gdn_v_heads;
  gdn_v_head_base_ = 0;
  gdn_kd_local_ = g_.kd;
  gdn_vd_local_ = g_.vd;
  gdn_conv_ch_local_ = g_.conv_ch;
  {
    const char* gs = std::getenv("PT10_GPU_TP_GDN_SHARD");
    const std::uint32_t tp_n = tp_.tp();
    const std::uint32_t rank = tp_.tp_rank();
    if (gs != nullptr && std::strcmp(gs, "1") == 0 && tp_n > 1 && g_.gdn_k_heads > 0 &&
        g_.gdn_v_heads > 0 && (g_.gdn_k_heads % tp_n) == 0 && (g_.gdn_v_heads % tp_n) == 0 &&
        g_.gdn_v_heads >= g_.gdn_k_heads && (g_.gdn_v_heads % g_.gdn_k_heads) == 0) {
      const std::uint32_t kh_l = g_.gdn_k_heads / tp_n;
      const std::uint32_t vh_l = g_.gdn_v_heads / tp_n;
      const std::uint32_t vd_l = vh_l * g_.gdn_hd_v;
      const std::uint64_t v_off = static_cast<std::uint64_t>(rank * vh_l) * g_.gdn_hd_v;
      bool block_ok = true;
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) continue;
        HostFull hf;
        if (host_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hf)) {
          if (is_quant_gemv_dtype(hf.dtype)) {
            const std::int64_t be = kernels::gemv_block_elements(hf.dtype);
            if (be <= 0 || (vd_l % static_cast<std::uint32_t>(be)) != 0 ||
                (v_off % static_cast<std::uint64_t>(be)) != 0) {
              block_ok = false;
            }
          }
        }
        break;
      }
      if (block_ok) {
        gdn_shard_ = true;
        gdn_k_heads_local_ = kh_l;
        gdn_k_head_base_ = rank * kh_l;
        gdn_v_heads_local_ = vh_l;
        gdn_v_head_base_ = rank * vh_l;
        gdn_kd_local_ = kh_l * g_.gdn_hd_k;
        gdn_vd_local_ = vd_l;
        gdn_conv_ch_local_ = 2 * gdn_kd_local_ + gdn_vd_local_;
      }
    }
  }
  // M13-P0：设备端路由 decode（仅 ntok==1 非批处理 + env=1；失败自动回退旧逐槽路径）。
  dev_route_ = false;
  dr_prod_ = nullptr;
  dr_err_ = nullptr;
  {
    const char* dr = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (dr != nullptr && std::strcmp(dr, "1") == 0 && ntok_ == 1) {
      if (dev_route_prepare()) {
        dev_route_ = true;
        const std::size_t kprod = static_cast<std::size_t>(p_.moe.experts_per_token) *
                                  static_cast<std::size_t>(p_.moe.intermediate);
        dr_prod_ = palloc(kprod, "tp_devroute_prod");
        dr_err_ = static_cast<std::int32_t*>(ppool_.alloc(sizeof(std::int32_t), "tp_devroute_err"));
        ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "tp devroute err clear");
      }
    }
  }
  try {
    if (gpu_ple_env_enabled()) {
      ple_.begin(g_, p_, w_, st_, pos_base_);
      ple_on_ = ple_.active();
    }
    if (gdn_shard_ && pos_base_ == 0 && st_.gdn.size() == g_.n_layers) {
      const std::size_t nh_l = static_cast<std::size_t>(g_.conv_k - 1) * gdn_conv_ch_local_;
      const std::size_t ns_l =
          static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k;
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) continue;
        if (st_.gdn[l].conv_hist.size() != nh_l) st_.gdn[l].conv_hist.clear();
        if (st_.gdn[l].ssm.size() != ns_l) st_.gdn[l].ssm.clear();
      }
    }
    state_cache_prepare(max_pos_, tp_current_cuda_device(), full_layout_);
    if (plan_conflict) {
      use_state_cache_ = false;
      TpStateCache& sc0 = tp_state_cache();
      sc0.valid = false;
      sc0.resident_owned = false;
      sc0.resident_owner = nullptr;
      sc0.resident_host_pos = 0;
    }
    if (!plan_conflict && try_run_decode_graph()) {
      return;
    }
    init_embedding();
    run_t0_ = Clock::now();
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) run_layer(l);
    const Clock::time_point t_final = Clock::now();
    finish();
    state_cache_commit();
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
    {
      const GpuTpExpertCacheInfo ei = gpu_tp_expert_cache_info();
      const auto d = [](std::size_t a, std::size_t b) { return a >= b ? a - b : 0; };
      std::fprintf(stderr,
                   "[gpu-model-tp-expert] rank=%u hits=%zu misses=%zu bytes_saved=%.1f MB "
                   "cache=%.1f MB cache_device=%.1f MB budget=%.1f MB entries=%zu "
                   "evicted=%zu evicted_bytes=%.1f MB fallbacks=%zu fallback_bytes=%.1f MB\n",
                   tp_.tp_rank(), d(ei.hits, expert_t0_info_.hits),
                   d(ei.misses, expert_t0_info_.misses),
                   static_cast<double>(d(ei.bytes_saved, expert_t0_info_.bytes_saved)) / 1048576.0,
                   static_cast<double>(ei.entry_bytes) / 1048576.0,
                   static_cast<double>(ei.slab_bytes) / 1048576.0,
                   static_cast<double>(ei.budget_bytes) / 1048576.0, ei.entry_count,
                   d(ei.evictions, expert_t0_info_.evictions),
                   static_cast<double>(d(ei.evicted_bytes, expert_t0_info_.evicted_bytes)) /
                       1048576.0,
                   d(ei.fallbacks, expert_t0_info_.fallbacks),
                   static_cast<double>(d(ei.fallback_bytes, expert_t0_info_.fallback_bytes)) /
                       1048576.0);
    }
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
    {
      const TpStateCache& sc = tp_state_cache();
      std::fprintf(stderr,
                   "[gpu-tp-state] rank=%u hit=%d upload=%.1f MB writeback=%.1f MB saved=%.1f MB "
                   "cache=%.1f MB resident=%d\n",
                   tp_.tp_rank(), state_cache_hit_ ? 1 : 0,
                   static_cast<double>(state_upload_bytes_) / 1048576.0,
                   static_cast<double>(state_writeback_bytes_) / 1048576.0,
                   static_cast<double>(state_cache_saved_bytes_) / 1048576.0,
                   static_cast<double>(sc.device_bytes) / 1048576.0,
                   state_cache_resident_ ? 1 : 0);
    }
    if (dev_route_) {
      const TpDevRouteRuntime& dr = tp_devroute_runtime();
      std::fprintf(stderr,
                   "[gpu-devroute-tp] rank=%u active=1 mode=resident layers=%u experts=%u "
                   "top_k=%u preload_ms=%.1f slices=%zu hits=%zu new_entries=%zu bytes=%.1f MB "
                   "route_syncs=%zu\n",
                   tp_.tp_rank(), dr.n_layers, dr.n_experts, dr.top_k, dr.preload_ms,
                   dr.preload_slices, dr.preload_hits, dr.preload_new_entries,
                   static_cast<double>(dr.preload_bytes) / 1048576.0, route_syncs_);
    }
    std::fflush(stderr);
  }
  } catch (...) {
    tp_state_cache_invalidate();
    throw;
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

GpuTpExpertCacheInfo gpu_tp_expert_cache_info() {
  TpExpertCache& c = tp_expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  GpuTpExpertCacheInfo info;
  info.hits = static_cast<std::size_t>(c.hits);
  info.misses = static_cast<std::size_t>(c.misses);
  info.bytes_saved = static_cast<std::size_t>(c.bytes_saved);
  info.evictions = static_cast<std::size_t>(c.evictions);
  info.evicted_bytes = static_cast<std::size_t>(c.evicted_bytes);
  info.fallbacks = static_cast<std::size_t>(c.fallbacks);
  info.fallback_bytes = static_cast<std::size_t>(c.fallback_bytes);
  info.entry_bytes = c.entry_bytes;
  info.slab_bytes = c.slab_bytes;
  info.budget_bytes = tp_expert_cache_budget_bytes();
  info.entry_count = c.lru.size();
  return info;
}

void gpu_tp_expert_cache_reset_stats() {
  TpExpertCache& c = tp_expert_cache();
  std::lock_guard<std::recursive_mutex> lk(c.mu);
  c.hits = 0;
  c.misses = 0;
  c.bytes_saved = 0;
  c.evictions = 0;
  c.evicted_bytes = 0;
  c.fallbacks = 0;
  c.fallback_bytes = 0;
}

// ---------------------------------------------------------------------------
// M16 (Track B): MTP blk.40 投机解码实现（全 TP rank 同序执行，数学无损）
// ---------------------------------------------------------------------------
std::uint32_t TpFastForward::last_full_layer_idx() const {
  for (std::uint32_t l = g_.n_layers; l > 0; --l) {
    if (g_.layer_full[l - 1]) return l - 1;
  }
  throw Error(Error::Code::Contract, "gpu_model tp mtp: model has no full-attn layer");
}

// ---------------------------------------------------------------------------
// M16-3b: MTP Verify 固定小批次（2 <= ntok <= 8）CUDA Graph 捕获与回放
// ---------------------------------------------------------------------------
void TpFastForward::run_layer_verify_graph(std::uint32_t l) {
  cur_layer_ = l;
  cur_full_ = g_.layer_full[l];
  lpool_ptr_->reset();
  sd_ = StateDev{};
  gdn_ = GdnW{};
  full_ = FullW{};
  moe_ = MoeW{};

  const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t hidden = g_.hidden;
  const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width, *lpool_ptr_,
                                   "hc_attn_norm.weight", true);
  const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width, *lpool_ptr_,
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
    HostFull hu;
    const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
    DevWeight upw =
        load_full(hc_up_names[side], width, lowrank, *lpool_ptr_, hc_up_what[side], !want_q8);
    DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, *lpool_ptr_,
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
      hc_up_f32[side] = ensure_f32(upw, *lpool_ptr_, hc_up_what[side]);
      hc_di_f32[side] = ensure_f32(diw, *lpool_ptr_, hc_di_what[side]);
      hc_inj_f32[side] = hc_di_f32[side] + static_cast<std::size_t>(lowrank) * width;
    }
  }
  load_mixer(l, cur_full_, prefix);
  load_moe(l);
  prepare_state(l, cur_full_);

  const float hc_off = parse_hc_offset();
  if (hc_up_q8[0] != nullptr) {
    kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                  streams, hidden, lowrank, hc_off, g_.eps,
                                  static_cast<std::int64_t>(ntok_), b_mixed_, b_xn_, b_lo_,
                                  b_inject_a_, stream_);
  } else {
    prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0], streams,
                           hidden, lowrank, hc_off, g_.eps, static_cast<long long>(ntok_), b_mixed_,
                           b_xn_, b_lo_, b_inject_a_, stream_);
  }
  if (cur_full_) {
    full_attn_batch_step_dpos(b_mixed_, b_mixer_out_);
  } else {
    gdn_batch_step(b_mixed_, b_mixer_out_);
  }
  prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden,
                          static_cast<long long>(ntok_), stream_);
  if (hc_up_q8[1] != nullptr) {
    kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                  streams, hidden, lowrank, hc_off, g_.eps,
                                  static_cast<std::int64_t>(ntok_), b_xb_, b_xn_, b_lo_,
                                  b_inject_f_, stream_);
  } else {
    prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1], streams,
                           hidden, lowrank, hc_off, g_.eps, static_cast<long long>(ntok_), b_xb_,
                           b_xn_, b_lo_, b_inject_f_, stream_);
  }
  moe_batch_step(b_xb_, b_out_);
  prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, streams, hidden,
                          static_cast<long long>(ntok_), stream_);
}

bool TpFastForward::try_run_verify_graph(bool capture_snaps, std::uint32_t snap_count) {
  if (!parse_tp_graph_enabled()) return false;
  if (const char* mg = std::getenv("PT10_GPU_TP_MTP_GRAPH"); mg != nullptr && mg[0] == '0') {
    return false;
  }
  if (ntok_ < 2 || ntok_ > 8 || !dev_route_ || !use_state_cache_ || !state_cache_resident_ ||
      !state_cache_hit_ || progress_ || !hc_q8_direct_) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;
  TpStateCache& sc = tp_state_cache();
  if (sc.cap_pos < max_pos_) return false;
  const std::uint32_t n_pos_lo = pos_base_ + 1u;
  const std::uint32_t n_pos_hi = pos_base_ + static_cast<std::uint32_t>(ntok_);
  if (n_pos_lo <= 8u) return false;
  bool qsa_active = false;
  if (g_.indexer && g_.qsa_topk > 0) {
    const bool lo_qsa = (n_pos_lo > g_.qsa_topk);
    const bool hi_qsa = (n_pos_hi > g_.qsa_topk);
    if (lo_qsa != hi_qsa) return false;
    qsa_active = lo_qsa;
  }
  const bool attn_fast = true;

  std::uint64_t snap_sig = 0;
  if (capture_snaps && snap_count > 0) {
    TpMtpRuntime& mtp = tp_mtp_runtime();
    for (std::uint32_t s = 0; s < snap_count; ++s) {
      if (s < mtp.snap_conv.size() && !mtp.snap_conv[s].empty()) {
        snap_sig ^= reinterpret_cast<std::uintptr_t>(mtp.snap_conv[s][0]) * 1099511628211ull + s;
        snap_sig ^= reinterpret_cast<std::uintptr_t>(mtp.snap_ssm[s][0]) * 1469598103934665603ull;
      }
    }
  }

  const GpuTpWeightCacheInfo wci = gpu_tp_weight_cache_info();
  const GpuTpExpertCacheInfo eci = gpu_tp_expert_cache_info();
  TpVerifyGraphKey want_key;
  want_key.device = dev;
  want_key.geom_hash = sc.geom_hash;
  want_key.weight_table = reinterpret_cast<std::uintptr_t>(&w_);
  want_key.rt_ptr = reinterpret_cast<std::uintptr_t>(&rt_);
  want_key.state_alloc_gen = sc.alloc_gen;
  want_key.cap_pos = sc.cap_pos;
  want_key.weight_evictions = wci.evictions;
  want_key.expert_evictions = eci.evictions;
  want_key.ntok = static_cast<std::uint32_t>(ntok_);
  want_key.capture_snaps = capture_snaps;
  want_key.snap_count = capture_snaps ? snap_count : 0u;
  want_key.snap_ptr_sig = snap_sig;
  want_key.attn_fast = attn_fast;
  want_key.qsa_active = qsa_active;
  want_key.ple_on = ple_on_;
  want_key.gdn_shard = gdn_shard_;
  want_key.hc_q8_direct = hc_q8_direct_;

  TpVerifyGraphCache& gc = tp_verify_graph_cache();
  gc.ensure_device(dev);

  struct Saved {
    DevPool* ppool_ptr;
    DevPool* lpool_ptr;
    cudaStream_t stream;
    bool graph_dpos_mode;
    const std::int32_t* d_pos;
    std::uint32_t graph_cap_pos;
    bool graph_attn_fast;
    bool graph_qsa_active;
    float* dr_prod;
    std::int32_t* dr_err;
    float** stacks_dev;
    float* b_mixed;
    float* b_mixer_out;
    float* b_inject_a;
    float* b_xb;
    float* b_inject_f;
    float* b_out;
    float* b_xn;
    float* b_lo;
    bool batch_ready;
  };
  const Saved sv{ppool_ptr_, lpool_ptr_, stream_, graph_dpos_mode_, d_pos_, graph_cap_pos_,
                 graph_attn_fast_, graph_qsa_active_, dr_prod_, dr_err_, stacks_dev_, b_mixed_,
                 b_mixer_out_, b_inject_a_, b_xb_, b_inject_f_, b_out_, b_xn_, b_lo_, batch_ready_};
  auto restore = [&]() {
    ppool_ptr_ = sv.ppool_ptr;
    lpool_ptr_ = sv.lpool_ptr;
    stream_ = sv.stream;
    graph_dpos_mode_ = sv.graph_dpos_mode;
    d_pos_ = sv.d_pos;
    graph_cap_pos_ = sv.graph_cap_pos;
    graph_attn_fast_ = sv.graph_attn_fast;
    graph_qsa_active_ = sv.graph_qsa_active;
    dr_prod_ = sv.dr_prod;
    dr_err_ = sv.dr_err;
    stacks_dev_ = sv.stacks_dev;
    b_mixed_ = sv.b_mixed;
    b_mixer_out_ = sv.b_mixer_out;
    b_inject_a_ = sv.b_inject_a;
    b_xb_ = sv.b_xb;
    b_inject_f_ = sv.b_inject_f;
    b_out_ = sv.b_out;
    b_xn_ = sv.b_xn;
    b_lo_ = sv.b_lo;
    batch_ready_ = sv.batch_ready;
  };

  stream_ = gc.stream;
  ppool_ptr_ = &gc.ppool;
  lpool_ptr_ = &gc.lpool;
  graph_dpos_mode_ = true;
  graph_cap_pos_ = sc.cap_pos;
  graph_attn_fast_ = attn_fast;
  graph_qsa_active_ = qsa_active;
  CommStreamGuard cguard(stream_);

  const bool graph_hit = (gc.valid && gc.key == want_key);
  if (!graph_hit && gc.valid && gc.key.device == want_key.device &&
      gc.key.state_alloc_gen == want_key.state_alloc_gen && gc.key.ntok > want_key.ntok) {
    restore();
    return false;
  }
  if (!graph_hit) {
    gc.clear_execs();
    gc.ppool.reset();
    gc.lpool.reset();

    const std::uint32_t hidden = g_.hidden;
    const std::uint32_t hcw = g_.hc_width;
    const std::uint32_t streams = g_.hc_streams;
    const std::uint32_t lowrank = g_.hc_lowrank;
    const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
    HostFull tok_hf;
    if (!host_full(tok_name, tok_hf)) {
      restore();
      return false;
    }
    const std::size_t emb_rb = row_bytes_or_throw(tok_hf.dtype, hidden, "token_embd", tok_name);

    void* pre_l = gc.lpool.alloc(32ull << 20, "tp_vg_pre_lpool");
    (void)pre_l;
    gc.lpool.reset();

    for (std::size_t t = 0; t < ntok_; ++t) {
      gc.d_stacks[t] = palloc(hcw, "tp_vg_stack");
    }
    stacks_dev_ = static_cast<float**>(gc.ppool.alloc(ntok_ * sizeof(float*), "tp_vg_stacks_dev"));
    gc.d_stacks_dev = stacks_dev_;
    ck(cudaMemcpyAsync(stacks_dev_, gc.d_stacks, ntok_ * sizeof(float*), cudaMemcpyHostToDevice,
                       stream_),
       "tp vgraph stacks_dev H2D");
    b_mixed_ = palloc(ntok_ * hidden, "tp_vg_b_mixed");
    b_mixer_out_ = palloc(ntok_ * hidden, "tp_vg_b_mixer_out");
    b_inject_a_ = palloc(ntok_ * streams, "tp_vg_b_inject_a");
    b_xb_ = palloc(ntok_ * hidden, "tp_vg_b_xb");
    b_inject_f_ = palloc(ntok_ * streams, "tp_vg_b_inject_f");
    b_out_ = palloc(ntok_ * hidden, "tp_vg_b_out");
    b_xn_ = palloc(ntok_ * hcw, "tp_vg_b_xn");
    b_lo_ = palloc(ntok_ * lowrank, "tp_vg_b_lo");
    batch_ready_ = true;

    const std::size_t kprod = ntok_ * static_cast<std::size_t>(p_.moe.experts_per_token) *
                              static_cast<std::size_t>(p_.moe.intermediate);
    dr_prod_ = palloc(kprod, "tp_vg_dr_prod");
    dr_err_ = static_cast<std::int32_t*>(gc.ppool.alloc(sizeof(std::int32_t), "tp_vg_dr_err"));
    gc.d_pos = static_cast<std::int32_t*>(gc.ppool.alloc(8 * sizeof(std::int32_t), "tp_vg_d_pos"));
    d_pos_ = gc.d_pos;
    gc.d_emb_row_raw = gc.ppool.alloc(emb_rb, "tp_vg_emb_raw");
    gc.emb_rb = emb_rb;
    gc.d_emb_partial = palloc(hidden, "tp_vg_emb_partial");

    const std::size_t fb_before = gpu_tp_weight_cache_info().fallbacks;
    preload_graph_weights();
    const GpuTpWeightCacheInfo wci_after = gpu_tp_weight_cache_info();
    if (wci_after.fallbacks > fb_before) {
      if (tp_.tp_rank() == 0) {
        if (const char* dbg = std::getenv("PT10_GPU_TP_MTP_DEBUG");
            dbg != nullptr && dbg[0] == '1') {
          std::fprintf(stderr, "[vgraph] BAIL: preload_graph_weights fallbacks %zu -> %zu\n",
                       fb_before, wci_after.fallbacks);
        }
      }
      restore();
      return false;
    }
    want_key.weight_evictions = wci_after.evictions;
    ck(cudaStreamSynchronize(0), "tp vgraph pre-capture sync0");
    ck(cudaStreamSynchronize(stream_), "tp vgraph pre-capture sync");

    gc.ple_layers.clear();
    if (ple_on_) {
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (ple_.has_layer(l)) gc.ple_layers.push_back(l);
      }
    }
    std::vector<std::pair<std::uint32_t, std::uint32_t>> segs;
    std::uint32_t cur_s = 0;
    for (std::uint32_t pl : gc.ple_layers) {
      segs.push_back({cur_s, pl});
      cur_s = pl;
    }
    segs.push_back({cur_s, g_.n_layers});

    bool capturing = false;
    try {
      for (std::size_t si = 0; si < segs.size(); ++si) {
        const std::uint32_t l0 = segs[si].first;
        const std::uint32_t l1 = segs[si].second;
        const bool is_last = (si + 1 == segs.size());
        if (l0 == l1 && !is_last) {
          gc.seg_execs.push_back(nullptr);
          continue;
        }
        ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed),
           "tp vgraph begin capture");
        capturing = true;
        if (si == 0) {
          ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), stream_),
             "tp vgraph dr_err clear");
        }
        for (std::uint32_t l = l0; l < l1; ++l) {
          run_layer_verify_graph(l);
        }
        if (is_last) {
          ck(cudaMemcpyAsync(gc.h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                             stream_),
             "tp vgraph dr_err D2H");
        }
        cudaGraph_t graph = nullptr;
        ck(cudaStreamEndCapture(stream_, &graph), "tp vgraph end capture");
        capturing = false;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        ck(ie, "tp vgraph instantiate");
        gc.seg_execs.push_back(exec);
      }
      gc.key = want_key;
      gc.valid = true;
      ++gc.captures;
      if (tp_.tp_rank() == 0) {
        if (const char* dbg = std::getenv("PT10_GPU_TP_MTP_DEBUG");
            dbg != nullptr && dbg[0] == '1') {
          std::fprintf(stderr, "[vgraph] CAPTURED ntok=%zu segs=%zu ple=%zu\n", ntok_,
                       gc.seg_execs.size(), gc.ple_layers.size());
        }
      }
    } catch (const std::exception& e) {
      if (tp_.tp_rank() == 0) {
        if (const char* dbg = std::getenv("PT10_GPU_TP_MTP_DEBUG");
            dbg != nullptr && dbg[0] == '1') {
          std::fprintf(stderr, "[vgraph] CAPTURE EXCEPTION: %s\n", e.what());
        }
      }
      if (capturing) {
        cudaGraph_t g_drop = nullptr;
        if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
          cudaGraphDestroy(g_drop);
        }
      }
      gc.clear_execs();
      restore();
      return false;
    } catch (...) {
      if (capturing) {
        cudaGraph_t g_drop = nullptr;
        if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
          cudaGraphDestroy(g_drop);
        }
      }
      gc.clear_execs();
      restore();
      return false;
    }
  } else {
    ++gc.hits;
  }

  for (std::size_t t = 0; t < ntok_; ++t) {
    gc.h_pos[t] = static_cast<std::int32_t>(pos_base_ + static_cast<std::uint32_t>(t));
  }
  ck(cudaMemcpyAsync(gc.d_pos, gc.h_pos, ntok_ * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                     stream_),
     "tp vgraph d_pos H2D");
  for (std::size_t t = 0; t < ntok_; ++t) {
    init_embedding_decode(gc.d_emb_row_raw, gc.d_emb_partial, gc.d_stacks[t],
                          static_cast<int>(t));
  }

  if (gc.ple_layers.empty()) {
    ck(cudaGraphLaunch(gc.seg_execs[0], stream_), "tp vgraph launch");
  } else {
    for (std::uint32_t pl : gc.ple_layers) {
      ple_.prepare_layer_tokens(pl, tokens_.data(), ntok_);
    }
    for (std::size_t si = 0; si < gc.seg_execs.size(); ++si) {
      if (si > 0) {
        const std::uint32_t pl = gc.ple_layers[si - 1];
        ck(cudaEventRecord(gc.ev_to_ple, stream_), "tp vgraph ev_to_ple");
        ck(cudaStreamWaitEvent(0, gc.ev_to_ple, 0), "tp vgraph wait_to_ple");
        for (std::size_t t = 0; t < ntok_; ++t) {
          ple_.inject_token_prepared(pl, t, gc.d_stacks[t]);
        }
        ck(cudaEventRecord(gc.ev_from_ple, 0), "tp vgraph ev_from_ple");
        ck(cudaStreamWaitEvent(stream_, gc.ev_from_ple, 0), "tp vgraph wait_from_ple");
      }
      if (gc.seg_execs[si] != nullptr) {
        ck(cudaGraphLaunch(gc.seg_execs[si], stream_), "tp vgraph launch seg");
      }
    }
  }
  ck(cudaEventRecord(gc.ev_done, stream_), "tp vgraph ev_done");
  ck(cudaStreamWaitEvent(0, gc.ev_done, 0), "tp vgraph wait_done");

  for (std::size_t t = 0; t < ntok_; ++t) {
    stacks_[t] = gc.d_stacks[t];
  }
  restore();
  return true;
}

void TpFastForward::run_target_layers_only(bool capture_snaps, std::uint32_t snap_count) {
  if (!g_.hc) {
    throw Error(Error::Code::Contract, "gpu_model tp mtp: only HC path is wired");
  }
  if (tokens_.empty()) return;
  ntok_ = tokens_.size();
  pos_base_ = st_.position;
  max_pos_ = pos_base_ + static_cast<std::uint32_t>(ntok_);
  progress_ = std::getenv("PT10_GPU_PROGRESS") != nullptr;
  stats_ = std::getenv("PT10_GPU_STATS") != nullptr;
  tp_decode_graph_cache().last_logits_ids.clear();

  moe_batch_mode_ = parse_moe_batch_mode();
  moe_batch_enabled_ = moe_batch_mode_ == MoeBatchMode::On ||
                       (moe_batch_mode_ == MoeBatchMode::Auto && ntok_ >= kMoeBatchThreshold);
  {
    const char* e = std::getenv("PT10_TC_GEMM");
    g_tp_tc_on = (e != nullptr && e[0] == '1' && e[1] == '\0');
    const char* md = std::getenv("PT10_TC_GEMM_MODE");
    g_tp_tc_dual = !(md != nullptr && std::strcmp(md, "single") == 0);
  }
  rounds_start_ = rt_.exchange_rounds();
  bytes_start_ = rt_.exchange_bytes();
  {
    TpWeightCache& wc = tp_weight_cache();
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    epoch_ = ++wc.epoch;
  }
  cache_t0_info_ = gpu_tp_weight_cache_info();
  {
    const std::size_t ebudget = tp_expert_cache_budget_bytes();
    expert_budget_ = ebudget;
    expert_dev_ = tp_current_cuda_device();
    TpExpertCache& ec = tp_expert_cache();
    std::lock_guard<std::recursive_mutex> lk(ec.mu);
    expert_epoch_ = ++ec.epoch;
  }
  expert_t0_info_ = gpu_tp_expert_cache_info();

  full_layout_ = FullLayout{};
  bool plan_conflict = false;
  bool layout_seen = false;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (!g_.layer_full[l]) continue;
    FullLayout pl = compute_full_layout(l);
    if (!layout_seen) {
      full_layout_ = pl;
      layout_seen = true;
    } else if (pl.heads_local != full_layout_.heads_local ||
               pl.kv_heads_local != full_layout_.kv_heads_local ||
               pl.q_head_base != full_layout_.q_head_base ||
               pl.kv_head_base != full_layout_.kv_head_base ||
               pl.kv_local_dim != full_layout_.kv_local_dim || pl.gqa != full_layout_.gqa) {
      plan_conflict = true;
    }
  }
  if (plan_conflict || !layout_seen) {
    throw Error(Error::Code::Contract, "gpu_model tp mtp: inconsistent full-attn layout");
  }

  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t hcw = g_.hc_width;
  mixed_ = palloc(hidden, "mtp_mixed");
  mixer_out_ = palloc(hidden, "mtp_mixer_out");
  ffn_out_ = palloc(hidden, "mtp_ffn_out");
  inject_ = palloc(g_.hc_streams, "mtp_inject");
  xn_ = palloc(hcw, "mtp_hc_xn");
  lo_ = palloc(g_.hc_lowrank, "mtp_hc_lo");
  gate_ = palloc(hcw, "mtp_hc_gate");
  stacks_.resize(ntok_);
  final_ = palloc(hidden, "mtp_final");
  for (std::size_t t = 0; t < ntok_; ++t) {
    stacks_[t] = palloc(hcw, "mtp_stack");
  }

  {
    const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
    hc_q8_direct_ = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
  }
  gdn_shard_ = false;
  gdn_k_heads_local_ = g_.gdn_k_heads;
  gdn_k_head_base_ = 0;
  gdn_v_heads_local_ = g_.gdn_v_heads;
  gdn_v_head_base_ = 0;
  gdn_kd_local_ = g_.kd;
  gdn_vd_local_ = g_.vd;
  gdn_conv_ch_local_ = g_.conv_ch;
  {
    const char* gs = std::getenv("PT10_GPU_TP_GDN_SHARD");
    const std::uint32_t tp_n = tp_.tp();
    const std::uint32_t rank = tp_.tp_rank();
    if (gs != nullptr && std::strcmp(gs, "1") == 0 && tp_n > 1 && g_.gdn_k_heads > 0 &&
        g_.gdn_v_heads > 0 && (g_.gdn_k_heads % tp_n) == 0 && (g_.gdn_v_heads % tp_n) == 0 &&
        g_.gdn_v_heads >= g_.gdn_k_heads && (g_.gdn_v_heads % g_.gdn_k_heads) == 0) {
      const std::uint32_t kh_l = g_.gdn_k_heads / tp_n;
      const std::uint32_t vh_l = g_.gdn_v_heads / tp_n;
      const std::uint32_t vd_l = vh_l * g_.gdn_hd_v;
      const std::uint64_t v_off = static_cast<std::uint64_t>(rank * vh_l) * g_.gdn_hd_v;
      bool block_ok = true;
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) continue;
        HostFull hf;
        if (host_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hf)) {
          if (is_quant_gemv_dtype(hf.dtype)) {
            const std::int64_t be = kernels::gemv_block_elements(hf.dtype);
            if (be <= 0 || (vd_l % static_cast<std::uint32_t>(be)) != 0 ||
                (v_off % static_cast<std::uint64_t>(be)) != 0) {
              block_ok = false;
            }
          }
        }
        break;
      }
      if (block_ok) {
        gdn_shard_ = true;
        gdn_k_heads_local_ = kh_l;
        gdn_k_head_base_ = rank * kh_l;
        gdn_v_heads_local_ = vh_l;
        gdn_v_head_base_ = rank * vh_l;
        gdn_kd_local_ = kh_l * g_.gdn_hd_k;
        gdn_vd_local_ = vd_l;
        gdn_conv_ch_local_ = 2 * gdn_kd_local_ + gdn_vd_local_;
      }
    }
  }

  dev_route_ = false;
  dr_prod_ = nullptr;
  dr_err_ = nullptr;
  if (ntok_ <= 8) {
    const char* dr = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (dr != nullptr && std::strcmp(dr, "1") == 0 && dev_route_prepare()) {
      dev_route_ = true;
      const std::size_t kprod = ntok_ * static_cast<std::size_t>(p_.moe.experts_per_token) *
                                static_cast<std::size_t>(p_.moe.intermediate);
      dr_prod_ = palloc(kprod, "mtp_devroute_prod");
      dr_err_ = static_cast<std::int32_t*>(ppool_.alloc(sizeof(std::int32_t), "mtp_devroute_err"));
      ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "mtp devroute err clear");
    }
  }

  if (gpu_ple_env_enabled()) {
    ple_.begin(g_, p_, w_, st_, pos_base_);
    ple_on_ = ple_.active();
    if (ple_on_) ple_.enable_snapshots(capture_snaps ? snap_count : 0);
  } else {
    ple_on_ = false;
  }

  if (gdn_shard_ && pos_base_ == 0 && st_.gdn.size() == g_.n_layers) {
    const std::size_t nh_l = static_cast<std::size_t>(g_.conv_k - 1) * gdn_conv_ch_local_;
    const std::size_t ns_l =
        static_cast<std::size_t>(gdn_v_heads_local_) * g_.gdn_hd_v * g_.gdn_hd_k;
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) continue;
      if (st_.gdn[l].conv_hist.size() != nh_l) st_.gdn[l].conv_hist.clear();
      if (st_.gdn[l].ssm.size() != ns_l) st_.gdn[l].ssm.clear();
    }
  }
  const int dev = tp_current_cuda_device();
  state_cache_prepare(max_pos_, dev, full_layout_);

  TpMtpRuntime& mtp = tp_mtp_runtime();
  mtp.sync_device_and_geom(dev, tp_state_geom_hash(g_));
  mtp.ensure_scratch(hcw, hidden);
  const std::uint32_t conv_n =
      static_cast<std::uint32_t>(g_.conv_k > 0 ? g_.conv_k - 1 : 0) * gdn_conv_ch_local_;
  const std::uint32_t ssm_n = gdn_v_heads_local_ * g_.gdn_hd_v * g_.gdn_hd_k;
  if (capture_snaps && snap_count > 0) {
    mtp.ensure_snaps(snap_count, g_, conv_n, ssm_n);
  }
  capture_gdn_snaps_ = capture_snaps;
  gdn_snap_count_ = capture_snaps ? snap_count : 0;

  if (try_run_verify_graph(capture_snaps, snap_count)) {
    capture_gdn_snaps_ = false;
    gdn_snap_count_ = 0;
    state_cache_commit();
    return;
  }

  init_embedding();
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) run_layer(l);
  capture_gdn_snaps_ = false;
  gdn_snap_count_ = 0;
  state_cache_commit();
}

int TpFastForward::lm_head_single_argmax(const float* d_final_vec) {
  const std::uint32_t hidden = g_.hidden;
  if (mtp_cache_.lm_head.local_rows == 0) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    mtp_cache_.lm_head = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
  }
  const WInfo& lm = mtp_cache_.lm_head;
  const std::uint64_t nloc = lm.local_rows;
  float* d_local = lalloc(static_cast<std::size_t>(nloc), "mtp_lm_local");
  gemv_dev(lm.w, d_final_vec, d_local);
  constexpr int kPairFloats = 4;
  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  float* d_pair_local = lalloc(kPairFloats, "mtp_lm_pair_loc");
  k_local_topk_f32<<<1, 256, 0, 0>>>(d_local, static_cast<std::uint32_t>(nloc),
                                     static_cast<std::uint32_t>(lm.rows_begin), 1, kPairFloats,
                                     d_pair_local);
  ck(cudaGetLastError(), "mtp lm_head single topk");
  float h_pairs[64];
  if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
    float* d_pair_whole = lalloc(static_cast<std::size_t>(kPairFloats) * tp_sz, "mtp_lm_pair_all");
    const int dev = rt_.options().topology.device_ids.empty()
                        ? static_cast<int>(rt_.rank())
                        : rt_.options().topology.device_ids[rt_.rank()];
    DeviceBuffer lb(d_pair_local, static_cast<std::size_t>(kPairFloats) * sizeof(float), dev);
    DeviceBuffer wb(d_pair_whole, static_cast<std::size_t>(kPairFloats) * tp_sz * sizeof(float),
                    dev);
    parallel::tp_allgather_rows(rt_, lb, wb);
    ck(cudaMemcpyAsync(h_pairs, d_pair_whole,
                       static_cast<std::size_t>(kPairFloats) * tp_sz * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "mtp lm_head pair D2H");
    ck(cudaStreamSynchronize(0), "mtp lm_head sync");
    float best_v = -1.0e30f;
    std::uint32_t best_id = 0xFFFFFFFFu;
    for (std::size_t r = 0; r < tp_sz; ++r) {
      const float v = h_pairs[r * kPairFloats + 0];
      std::uint32_t gid = 0xFFFFFFFFu;
      std::memcpy(&gid, &h_pairs[r * kPairFloats + 1], sizeof(std::uint32_t));
      if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
          (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
        best_v = v;
        best_id = gid;
      }
    }
    return static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
  }
  ck(cudaMemcpyAsync(h_pairs, d_pair_local, static_cast<std::size_t>(kPairFloats) * sizeof(float),
                     cudaMemcpyDeviceToHost, 0),
     "mtp lm_head pair D2H single");
  ck(cudaStreamSynchronize(0), "mtp lm_head sync single");
  std::uint32_t gid = 0;
  std::memcpy(&gid, &h_pairs[1], sizeof(std::uint32_t));
  return static_cast<int>(gid);
}

std::vector<int> TpFastForward::finish_multi_argmax(std::size_t count) {
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w = load_full(up_name, width, lowrank, ppool_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, ppool_, "output_hc_down.weight", !want_fin_q8);
  const bool use_q8 = want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 &&
                      down_w.raw != nullptr && down_w.dtype == DType::Q8_0;
  const float* up_f32 = use_q8 ? nullptr : ensure_f32(up_w, ppool_, "output_hc_up.weight");
  const float* down_f32 = use_q8 ? nullptr : ensure_f32(down_w, ppool_, "output_hc_down.weight");

  lpool_.reset();
  float* d_finals = lalloc(count * static_cast<std::size_t>(hidden), "mtp_multi_finals");
  const float hc_off = parse_hc_offset();
  for (std::size_t t = 0; t < count; ++t) {
    float* dst = d_finals + t * static_cast<std::size_t>(hidden);
    if (use_q8) {
      kernels::gpu_hc_read_q8_with_scratch(stacks_[t], nm, up_w.raw, down_w.raw, nullptr, streams,
                                           hidden, lowrank, hc_off, g_.eps, dst, xn_, lo_, nullptr,
                                           nullptr);
    } else {
      kernels::gpu_hc_read_with_scratch(stacks_[t], nm, up_f32, down_f32, nullptr, streams, hidden,
                                        lowrank, hc_off, g_.eps, dst, xn_, lo_, gate_, nullptr,
                                        nullptr);
    }
  }
  if (mtp_cache_.lm_head.local_rows == 0) {
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    mtp_cache_.lm_head = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
  }
  const WInfo& lm = mtp_cache_.lm_head;
  const std::uint64_t nloc = lm.local_rows;
  float* d_local_all = lalloc(count * static_cast<std::size_t>(nloc), "mtp_multi_lm_local");
  gemv_multi_dev(lm.w, d_finals, static_cast<std::int64_t>(count), d_local_all);

  constexpr std::size_t kPairFloats = 4;
  const std::size_t loc_pairs_n = count * kPairFloats;
  float* d_pair_local = lalloc(loc_pairs_n, "mtp_multi_pair_loc");
  for (std::size_t t = 0; t < count; ++t) {
    k_local_topk_f32<<<1, 256, 0, 0>>>(
        d_local_all + t * static_cast<std::size_t>(nloc), static_cast<std::uint32_t>(nloc),
        static_cast<std::uint32_t>(lm.rows_begin), 1, static_cast<int>(kPairFloats),
        d_pair_local + t * kPairFloats);
  }
  ck(cudaGetLastError(), "mtp multi lm_head topk");

  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  std::vector<int> res(count, 0);
  if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
    float* d_pair_whole = lalloc(loc_pairs_n * tp_sz, "mtp_multi_pair_all");
    const int dev = rt_.options().topology.device_ids.empty()
                        ? static_cast<int>(rt_.rank())
                        : rt_.options().topology.device_ids[rt_.rank()];
    DeviceBuffer lb(d_pair_local, loc_pairs_n * sizeof(float), dev);
    DeviceBuffer wb(d_pair_whole, loc_pairs_n * tp_sz * sizeof(float), dev);
    parallel::tp_allgather_rows(rt_, lb, wb);
    std::vector<float> h_pairs(loc_pairs_n * tp_sz, 0.0f);
    ck(cudaMemcpyAsync(h_pairs.data(), d_pair_whole, h_pairs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "mtp multi pair D2H");
    ck(cudaStreamSynchronize(0), "mtp multi pair sync");
    for (std::size_t t = 0; t < count; ++t) {
      float best_v = -1.0e30f;
      std::uint32_t best_id = 0xFFFFFFFFu;
      for (std::size_t r = 0; r < tp_sz; ++r) {
        const float* base = h_pairs.data() + (r * count + t) * kPairFloats;
        const float v = base[0];
        std::uint32_t gid = 0xFFFFFFFFu;
        std::memcpy(&gid, &base[1], sizeof(std::uint32_t));
        if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
            (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
          best_v = v;
          best_id = gid;
        }
      }
      res[t] = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
    }
  } else {
    std::vector<float> h_pairs(loc_pairs_n, 0.0f);
    ck(cudaMemcpyAsync(h_pairs.data(), d_pair_local, h_pairs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "mtp multi pair D2H single");
    ck(cudaStreamSynchronize(0), "mtp multi pair sync single");
    for (std::size_t t = 0; t < count; ++t) {
      std::uint32_t gid = 0;
      std::memcpy(&gid, &h_pairs[t * kPairFloats + 1], sizeof(std::uint32_t));
      res[t] = static_cast<int>(gid);
    }
  }
  return res;
}

void TpFastForward::embed_single_token(int tok_id, float* d_emb_out) {
  const std::uint32_t hidden = g_.hidden;
  const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
  HostFull h;
  if (!host_full(tok_name, h)) {
    throw Error(Error::Code::Contract, "gpu_model tp mtp: missing weight", "token_embd");
  }
  const std::size_t rb = row_bytes_or_throw(h.dtype, hidden, "token_embd", tok_name);
  if (tok_id < 0 || static_cast<std::uint64_t>(tok_id) >= g_.vocab) {
    throw Error(Error::Code::InvalidArgument, "gpu_model tp mtp: token id out of vocab");
  }
  const std::uint64_t utok = static_cast<std::uint64_t>(tok_id);
  const void* src_row = static_cast<const std::uint8_t*>(h.data) + utok * rb;
  if (h.dtype == DType::F32) {
    h2d(d_emb_out, src_row, hidden * sizeof(float), "mtp emb H2D");
  } else {
    void* row_raw = ppool_.alloc(rb, "mtp_emb_row_raw");
    h2d(row_raw, src_row, rb, "mtp emb H2D");
    if (h.dtype == DType::BF16) {
      glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(row_raw), d_emb_out, hidden,
                             nullptr);
    } else if (h.dtype == DType::F16) {
      glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(row_raw), d_emb_out, hidden,
                            nullptr);
    } else {
      kernels::dequant_row(row_raw, h.dtype, static_cast<std::int64_t>(hidden), d_emb_out,
                           nullptr);
    }
  }
}

__global__ void k_mtp_set_i32(std::int32_t* dst, std::int32_t val) {
  *dst = val;
}

bool TpFastForward::try_run_mtp_one_graph(const float* d_in_stack, int tok_id,
                                          std::uint32_t mtp_pos, bool kv_only, float* d_out_stack,
                                          int* out_tok) {
  if (!parse_mtp_draft_graph_enabled() || progress_) return false;
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;
  const std::uint32_t mtp_l = g_.n_layers;
  const TpDevRouteRuntime& dr = tp_devroute_runtime();
  if (!dr.built || !dr.active || mtp_l >= dr.n_layers) return false;

  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  if (tok_id < 0 || static_cast<std::uint64_t>(tok_id) >= g_.vocab) return false;

  TpMtpGraphCache& dgc = tp_mtp_graph_cache();
  dgc.ensure_device(dev);

  TpMtpRuntime& mtp = tp_mtp_runtime();
  if (mtp.kv_keys == nullptr || mtp.cap_pos < mtp_pos + 1u) {
    if (dgc.stream != nullptr) {
      ck(cudaStreamSynchronize(dgc.stream), "mtp graph pre-ensure_kv sync");
    }
    const std::uint32_t plan_l = last_full_layer_idx();
    const FullLayout fl = compute_full_layout(plan_l);
    const std::uint32_t rep_dim = fl.heads_local * g_.head_dim;
    const std::uint32_t need_kv =
        std::max(mtp_pos + 1u, pos_base_ + static_cast<std::uint32_t>(ntok_) + 256u);
    mtp.ensure_kv(need_kv, static_cast<std::uint32_t>(fl.kv_local_dim), rep_dim, g_.indexer,
                  g_.idx_dim, mtp_pos);
  }
  if (mtp.kv_keys == nullptr) return false;

  const std::uint32_t n_pos = mtp_pos + 1u;
  const std::uint32_t cap_n_pos =
      kv_only ? std::max(n_pos, pos_base_ + static_cast<std::uint32_t>(ntok_)) : n_pos;
  const bool attn_fast = (cap_n_pos > 8u);
  const bool qsa_active = (g_.indexer && g_.qsa_topk > 0 && cap_n_pos > g_.qsa_topk);
  const GpuTpWeightCacheInfo wci = gpu_tp_weight_cache_info();
  const GpuTpExpertCacheInfo eci = gpu_tp_expert_cache_info();

  TpMtpGraphKey want_key;
  want_key.device = dev;
  want_key.geom_hash = mtp.geom_hash;
  want_key.weight_table = reinterpret_cast<std::uintptr_t>(&w_);
  want_key.rt_ptr = reinterpret_cast<std::uintptr_t>(&rt_);
  want_key.kv_keys = reinterpret_cast<std::uintptr_t>(mtp.kv_keys);
  want_key.cap_pos = mtp.cap_pos;
  want_key.weight_evictions = wci.evictions;
  want_key.expert_evictions = eci.evictions;
  want_key.attn_fast = attn_fast;
  want_key.qsa_active = qsa_active;
  want_key.hc_q8_direct = hc_q8_direct_;

  const bool base_match =
      dgc.valid && dgc.key.device == want_key.device && dgc.key.geom_hash == want_key.geom_hash &&
      dgc.key.weight_table == want_key.weight_table && dgc.key.rt_ptr == want_key.rt_ptr &&
      dgc.key.kv_keys == want_key.kv_keys && dgc.key.cap_pos == want_key.cap_pos &&
      dgc.key.weight_evictions == want_key.weight_evictions &&
      dgc.key.expert_evictions == want_key.expert_evictions &&
      dgc.key.hc_q8_direct == want_key.hc_q8_direct;
  const bool graph_hit =
      kv_only ? (base_match && dgc.kv_exec != nullptr)
              : (base_match && dgc.key.attn_fast == want_key.attn_fast &&
                 dgc.key.qsa_active == want_key.qsa_active && dgc.full_exec != nullptr);

  if (!graph_hit) {
    const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
    HostFull tok_hf;
    if (!host_full(tok_name, tok_hf)) return false;
    const std::size_t emb_rb = row_bytes_or_throw(tok_hf.dtype, hidden, "token_embd", tok_name);

    struct Saved {
      DevPool* ppool_ptr;
      DevPool* lpool_ptr;
      cudaStream_t stream;
      bool graph_dpos_mode;
      const std::int32_t* d_pos;
      std::uint32_t graph_cap_pos;
      bool graph_attn_fast;
      bool graph_qsa_active;
      std::uint32_t cur_layer;
      bool cur_full;
      bool dev_route;
      float* mixed;
      float* mixer_out;
      float* ffn_out;
      float* inject;
      float* xn;
      float* lo;
      float* gate;
      float* dr_prod;
      std::int32_t* dr_err;
      FullW full;
      MoeW moe;
      StateDev sd;
    };
    const Saved sv{ppool_ptr_,     lpool_ptr_,       stream_,         graph_dpos_mode_, d_pos_,
                   graph_cap_pos_, graph_attn_fast_, graph_qsa_active_, cur_layer_,     cur_full_,
                   dev_route_,     mixed_,           mixer_out_,      ffn_out_,         inject_,
                   xn_,            lo_,              gate_,           dr_prod_,         dr_err_,
                   full_,          moe_,             sd_};
    auto restore = [&]() {
      ppool_ptr_ = sv.ppool_ptr;
      lpool_ptr_ = sv.lpool_ptr;
      stream_ = sv.stream;
      graph_dpos_mode_ = sv.graph_dpos_mode;
      d_pos_ = sv.d_pos;
      graph_cap_pos_ = sv.graph_cap_pos;
      graph_attn_fast_ = sv.graph_attn_fast;
      graph_qsa_active_ = sv.graph_qsa_active;
      cur_layer_ = sv.cur_layer;
      cur_full_ = sv.cur_full;
      dev_route_ = sv.dev_route;
      mixed_ = sv.mixed;
      mixer_out_ = sv.mixer_out;
      ffn_out_ = sv.ffn_out;
      inject_ = sv.inject;
      xn_ = sv.xn;
      lo_ = sv.lo;
      gate_ = sv.gate;
      dr_prod_ = sv.dr_prod;
      dr_err_ = sv.dr_err;
      full_ = sv.full;
      moe_ = sv.moe;
      sd_ = sv.sd;
    };

    dgc.clear_execs();
    dgc.ppool.reset();
    dgc.lpool.reset();

    ppool_ptr_ = &dgc.ppool;
    lpool_ptr_ = &dgc.lpool;
    stream_ = dgc.stream;
    graph_dpos_mode_ = true;
    graph_cap_pos_ = mtp.cap_pos;
    graph_attn_fast_ = attn_fast;
    graph_qsa_active_ = qsa_active;
    cur_layer_ = mtp_l;
    cur_full_ = true;
    dev_route_ = true;

    bool capturing = false;
    try {
      CommStreamGuard cguard(stream_);

      mixed_ = palloc(hidden, "mtp_g_mixed");
      mixer_out_ = palloc(hidden, "mtp_g_mixer_out");
      ffn_out_ = palloc(hidden, "mtp_g_ffn_out");
      inject_ = palloc(streams, "mtp_g_inject");
      xn_ = palloc(width, "mtp_g_xn");
      lo_ = palloc(lowrank, "mtp_g_lo");
      gate_ = palloc(width, "mtp_g_gate");
      const std::size_t kprod = static_cast<std::size_t>(p_.moe.experts_per_token) *
                                static_cast<std::size_t>(p_.moe.intermediate);
      dr_prod_ = palloc(kprod, "mtp_g_dr_prod");
      dr_err_ = static_cast<std::int32_t*>(dgc.ppool.alloc(sizeof(std::int32_t), "mtp_g_dr_err"));
      dgc.d_pos = static_cast<std::int32_t*>(dgc.ppool.alloc(sizeof(std::int32_t), "mtp_g_d_pos"));
      d_pos_ = dgc.d_pos;
      dgc.d_in_stack = palloc(width, "mtp_g_in_stack");
      dgc.d_emb_row_raw =
          (tok_hf.dtype == DType::F32) ? nullptr : dgc.ppool.alloc(emb_rb, "mtp_g_emb_raw");
      dgc.emb_rb = emb_rb;
      dgc.emb_dtype = tok_hf.dtype;
      dgc.emb_host_base = static_cast<const std::uint8_t*>(tok_hf.data);

      const std::string prefix = "blk." + std::to_string(mtp_l) + ".";
      const std::uint32_t plan_l = last_full_layer_idx();
      const float hc_off = parse_mtp_hc_offset();

      const float* enorm =
          load_f32_vec(prefix + "nextn.enorm.weight", hidden, *ppool_ptr_, "mtp_g_enorm", true);
      const float* hnorm =
          load_f32_vec(prefix + "nextn.hnorm.weight", width, *ppool_ptr_, "mtp_g_hnorm", true);
      const std::string eh_name = prefix + "nextn.eh_proj.weight";
      const DevWeight fc_emb =
          load_col_slice(eh_name, hidden, 2ull * hidden, 0, hidden, *ppool_ptr_, "mtp_g_eh_emb");
      const DevWeight fc_hid = load_col_slice(eh_name, hidden, 2ull * hidden, hidden, 2ull * hidden,
                                              *ppool_ptr_, "mtp_g_eh_hid");
      const float* nm_a =
          load_f32_vec(prefix + "hc_attn_norm.weight", width, *ppool_ptr_, "mtp_g_nm_a", true);
      const float* nm_f =
          load_f32_vec(prefix + "hc_ffn_norm.weight", width, *ppool_ptr_, "mtp_g_nm_f", true);
      const float* nm_head = load_f32_vec(prefix + "nextn.hc_head_norm.weight", width, *ppool_ptr_,
                                          "mtp_g_nm_head", true);

      const std::string up_names[3] = {prefix + "hc_attn_up.weight", prefix + "hc_ffn_up.weight",
                                       prefix + "nextn.hc_head_up.weight"};
      const std::string di_names[3] = {prefix + "hc_attn_down_inject.weight",
                                       prefix + "hc_ffn_down_inject.weight",
                                       prefix + "nextn.hc_head_down.weight"};
      const std::uint64_t di_rows[3] = {lowrank + streams, lowrank + streams, lowrank};
      const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
      const void* hc_up_q8[3] = {};
      const void* hc_di_q8[3] = {};
      const void* hc_inj_q8[2] = {};
      const float* hc_up_f32[3] = {};
      const float* hc_di_f32[3] = {};
      const float* hc_inj_f32[2] = {};
      for (int s = 0; s < 3; ++s) {
        HostFull hu;
        const bool want_q8 = q8_geom && host_full(up_names[s], hu) && hu.dtype == DType::Q8_0;
        DevWeight upw = load_full(up_names[s], width, lowrank, *ppool_ptr_, "mtp_g_hc_up", !want_q8);
        DevWeight diw =
            load_full(di_names[s], di_rows[s], width, *ppool_ptr_, "mtp_g_hc_di", !want_q8);
        if (want_q8 && upw.raw != nullptr && upw.dtype == DType::Q8_0 && diw.raw != nullptr &&
            diw.dtype == DType::Q8_0) {
          hc_up_q8[s] = upw.raw;
          hc_di_q8[s] = diw.raw;
          if (s < 2) {
            hc_inj_q8[s] = static_cast<const unsigned char*>(diw.raw) +
                           static_cast<std::size_t>(lowrank) *
                               row_bytes_or_throw(DType::Q8_0, width, "mtp_g_hc_q8_rb", di_names[s]);
          }
        } else {
          hc_up_f32[s] = ensure_f32(upw, *ppool_ptr_, "mtp_g_hc_up");
          hc_di_f32[s] = ensure_f32(diw, *ppool_ptr_, "mtp_g_hc_di");
          if (s < 2) {
            hc_inj_f32[s] = hc_di_f32[s] + static_cast<std::size_t>(lowrank) * width;
          }
        }
      }

      const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
      const WInfo lm = get_weight(lm_name, g_.vocab, hidden, *ppool_ptr_, "mtp_g_lm_head");
      const std::uint64_t nloc = lm.local_rows;
      const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
      constexpr int kPairFloats = 4;
      float* d_lm_local = palloc(static_cast<std::size_t>(nloc), "mtp_g_lm_local");
      float* d_pair_local = palloc(kPairFloats, "mtp_g_pair_loc");
      const bool lm_row_split = (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1);
      float* d_pair_whole =
          lm_row_split ? palloc(static_cast<std::size_t>(kPairFloats) * tp_sz, "mtp_g_pair_all")
                       : nullptr;
      dgc.lm_row_split = lm_row_split;

      load_mixer(mtp_l, true, prefix, plan_l);
      load_moe(mtp_l, plan_l);
      full_.kv_keys = mtp.kv_keys;
      full_.kv_values = mtp.kv_values;
      full_.rep_keys = mtp.rep_keys;
      full_.rep_values = mtp.rep_values;
      sd_.indexer_keys = mtp.indexer_keys;

      const GpuTpWeightCacheInfo wci_after = gpu_tp_weight_cache_info();
      want_key.weight_evictions = wci_after.evictions;

      ck(cudaStreamSynchronize(0), "mtp graph pre-capture sync0");
      ck(cudaStreamSynchronize(stream_), "mtp graph pre-capture sync");

      auto emit_prefix = [&]() {
        if (dgc.emb_dtype != DType::F32) {
          if (dgc.emb_dtype == DType::BF16) {
            glue::cast_bf16_to_f32(static_cast<const std::uint16_t*>(dgc.d_emb_row_raw), mtp.d_emb,
                                   hidden, stream_);
          } else if (dgc.emb_dtype == DType::F16) {
            glue::cast_f16_to_f32(static_cast<const std::uint16_t*>(dgc.d_emb_row_raw), mtp.d_emb,
                                  hidden, stream_);
          } else {
            kernels::dequant_row(dgc.d_emb_row_raw, dgc.emb_dtype,
                                 static_cast<std::int64_t>(hidden), mtp.d_emb, stream_);
          }
        }
        kernels::gpu_rmsnorm(mtp.d_emb, enorm, 1, hidden, g_.eps, mtp.d_emb_norm, stream_);
        kernels::gpu_rmsnorm(dgc.d_in_stack, hnorm, 1, width, g_.eps, mtp.d_hid_norm, stream_);
        gemv_dev(fc_emb, mtp.d_emb_norm, mtp.d_tok_proj, stream_);
        gemv_multi_dev(fc_hid, mtp.d_hid_norm, static_cast<std::int64_t>(streams),
                       mtp.d_stream_proj, stream_);
        {
          const int total = static_cast<int>(width);
          const int threads = 256;
          const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
          k_mtp_expand_stack<<<blocks, threads, 0, stream_>>>(
              mtp.d_stream_proj, mtp.d_tok_proj, mtp.d_work_stack, static_cast<int>(streams),
              static_cast<int>(hidden));
          ck(cudaGetLastError(), "mtp_g k_mtp_expand_stack");
        }
        if (hc_up_q8[0] != nullptr) {
          kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, nm_a, hc_up_q8[0], hc_di_q8[0],
                                               hc_inj_q8[0], streams, hidden, lowrank, hc_off,
                                               g_.eps, mixed_, xn_, lo_, inject_, stream_);
        } else {
          kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, nm_a, hc_up_f32[0], hc_di_f32[0],
                                            hc_inj_f32[0], streams, hidden, lowrank, hc_off, g_.eps,
                                            mixed_, xn_, lo_, gate_, inject_, stream_);
        }
      };

      // 1) 捕获 kv_exec（kv_only=true）
      ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "mtp kv graph begin");
      capturing = true;
      emit_prefix();
      {
        FullW& w = full_;
        const std::uint32_t hd = g_.head_dim;
        gemv_dev(w.attn_k, mixed_, w.k_cur, stream_);
        kernels::gpu_rmsnorm(w.k_cur, w.k_norm, w.kv_heads_local, hd, g_.eps, w.k_cur, stream_);
        kernels::gpu_rope_partial_neox_dpos(nullptr, w.k_cur, 0, w.kv_heads_local, hd,
                                            g_.rotary_dim, g_.rope_theta, d_pos_, stream_);
        gemv_dev(w.attn_v, mixed_, w.v_cur, stream_);
        {
          const std::uint64_t rep_dim = static_cast<std::uint64_t>(w.heads_local) * hd;
          const std::uint64_t total = std::max(rep_dim, w.kv_local_dim);
          const int threads = 256;
          const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
          scatter_expand_kv_dpos_kernel<<<blocks, threads, 0, stream_>>>(
              w.k_cur, w.v_cur, w.kv_keys, w.kv_values, w.rep_keys, w.rep_values, d_pos_,
              static_cast<int>(w.heads_local), static_cast<int>(hd),
              static_cast<int>(w.kv_local_dim), static_cast<int>(w.gqa),
              static_cast<int>(w.q_head_base), static_cast<int>(w.kv_head_base));
          ck(cudaGetLastError(), "mtp kv graph scatter_expand_kv");
        }
        if (g_.indexer) {
          const std::uint32_t idx_dim = g_.idx_dim;
          gemv_dev(w.idx_k, mixed_, w.ik_cur, stream_);
          kernels::gpu_rmsnorm(w.ik_cur, w.idx_k_norm, 1, idx_dim, g_.eps, w.ik_cur, stream_);
          kernels::gpu_rope_partial_neox_dpos(nullptr, w.ik_cur, 0, 1, idx_dim, idx_dim,
                                              g_.rope_theta, d_pos_, stream_);
          const int threads = 256;
          const unsigned int blocks = static_cast<unsigned int>((idx_dim + threads - 1) / threads);
          scatter_vec_dpos_kernel<<<blocks, threads, 0, stream_>>>(
              w.ik_cur, sd_.indexer_keys, d_pos_, static_cast<int>(idx_dim));
          ck(cudaGetLastError(), "mtp kv graph scatter_vec");
        }
      }
      {
        cudaGraph_t g_kv = nullptr;
        ck(cudaStreamEndCapture(stream_, &g_kv), "mtp kv graph end");
        capturing = false;
        cudaError_t ie = cudaGraphInstantiate(&dgc.kv_exec, g_kv, nullptr, nullptr, 0);
        cudaGraphDestroy(g_kv);
        ck(ie, "mtp kv graph instantiate");
      }

      // 2) 捕获 full_exec（kv_only=false：eh_proj + blk.40 FullAttn/MoE + hc_head + lm_head）
      ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "mtp full graph begin");
      capturing = true;
      ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), stream_), "mtp full graph dr_err clear");
      emit_prefix();
      full_attn_step_dpos(mixed_, mixer_out_);
      kernels::gpu_hc_write(mtp.d_work_stack, mixer_out_, inject_, streams, hidden, stream_);
      if (hc_up_q8[1] != nullptr) {
        kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, nm_f, hc_up_q8[1], hc_di_q8[1],
                                             hc_inj_q8[1], streams, hidden, lowrank, hc_off, g_.eps,
                                             mixed_, xn_, lo_, inject_, stream_);
      } else {
        kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, nm_f, hc_up_f32[1], hc_di_f32[1],
                                          hc_inj_f32[1], streams, hidden, lowrank, hc_off, g_.eps,
                                          mixed_, xn_, lo_, gate_, inject_, stream_);
      }
      moe_step(mixed_, ffn_out_);
      kernels::gpu_hc_write(mtp.d_work_stack, ffn_out_, inject_, streams, hidden, stream_);
      ck(cudaMemcpyAsync(mtp.d_mtp_stack, mtp.d_work_stack,
                         static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToDevice,
                         stream_),
         "mtp full graph copy out_stack");
      if (hc_up_q8[2] != nullptr) {
        kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, nm_head, hc_up_q8[2], hc_di_q8[2],
                                             nullptr, streams, hidden, lowrank, hc_off, g_.eps,
                                             mtp.d_mtp_final, xn_, lo_, nullptr, stream_);
      } else {
        kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, nm_head, hc_up_f32[2], hc_di_f32[2],
                                          nullptr, streams, hidden, lowrank, hc_off, g_.eps,
                                          mtp.d_mtp_final, xn_, lo_, gate_, nullptr, stream_);
      }
      gemv_dev(lm.w, mtp.d_mtp_final, d_lm_local, stream_);
      k_local_topk_f32<<<1, 256, 0, stream_>>>(d_lm_local, static_cast<std::uint32_t>(nloc),
                                               static_cast<std::uint32_t>(lm.rows_begin), 1,
                                               kPairFloats, d_pair_local);
      ck(cudaGetLastError(), "mtp full graph local topk");
      if (lm_row_split) {
        const int rdev = rt_.options().topology.device_ids.empty()
                             ? static_cast<int>(rt_.rank())
                             : rt_.options().topology.device_ids[rt_.rank()];
        DeviceBuffer lb(d_pair_local, static_cast<std::size_t>(kPairFloats) * sizeof(float), rdev);
        DeviceBuffer wb(d_pair_whole,
                        static_cast<std::size_t>(kPairFloats) * tp_sz * sizeof(float), rdev);
        parallel::tp_allgather_rows(rt_, lb, wb);
        ck(cudaMemcpyAsync(dgc.h_pairs, d_pair_whole,
                           static_cast<std::size_t>(kPairFloats) * tp_sz * sizeof(float),
                           cudaMemcpyDeviceToHost, stream_),
           "mtp full graph pairs D2H");
      } else {
        ck(cudaMemcpyAsync(dgc.h_pairs, d_pair_local,
                           static_cast<std::size_t>(kPairFloats) * sizeof(float),
                           cudaMemcpyDeviceToHost, stream_),
           "mtp full graph pairs D2H single");
      }
      ck(cudaMemcpyAsync(dgc.h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_),
         "mtp full graph dr_err D2H");
      {
        cudaGraph_t g_full = nullptr;
        ck(cudaStreamEndCapture(stream_, &g_full), "mtp full graph end");
        capturing = false;
        cudaError_t ie = cudaGraphInstantiate(&dgc.full_exec, g_full, nullptr, nullptr, 0);
        cudaGraphDestroy(g_full);
        ck(ie, "mtp full graph instantiate");
      }

      dgc.key = want_key;
      dgc.valid = true;
      ++dgc.captures;
      restore();
    } catch (...) {
      if (capturing) {
        cudaGraph_t g_drop = nullptr;
        if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
          cudaGraphDestroy(g_drop);
        }
      }
      dgc.clear_execs();
      restore();
      return false;
    }
  }

  // Replay path
  ck(cudaEventRecord(dgc.ev_sync, 0), "mtp graph ev_sync record");
  ck(cudaStreamWaitEvent(dgc.stream, dgc.ev_sync, 0), "mtp graph ev_sync wait");
  ck(cudaMemcpyAsync(dgc.d_in_stack, d_in_stack, static_cast<std::size_t>(width) * sizeof(float),
                     cudaMemcpyDeviceToDevice, dgc.stream),
     "mtp graph in_stack D2D");
  const void* src_row = dgc.emb_host_base + static_cast<std::uint64_t>(tok_id) * dgc.emb_rb;
  void* emb_dst = (dgc.emb_dtype == DType::F32) ? static_cast<void*>(mtp.d_emb) : dgc.d_emb_row_raw;
  ck(cudaMemcpyAsync(emb_dst, src_row, dgc.emb_rb, cudaMemcpyHostToDevice, dgc.stream),
     "mtp graph emb H2D");
  k_mtp_set_i32<<<1, 1, 0, dgc.stream>>>(dgc.d_pos, static_cast<std::int32_t>(mtp_pos));
  ck(cudaGetLastError(), "mtp graph set d_pos");

  ck(cudaGraphLaunch(kv_only ? dgc.kv_exec : dgc.full_exec, dgc.stream), "mtp graph launch");
  ++dgc.hits;

  if (kv_only) {
    return true;
  }

  if (d_out_stack != nullptr && d_out_stack != mtp.d_mtp_stack) {
    ck(cudaMemcpyAsync(d_out_stack, mtp.d_mtp_stack,
                       static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToDevice,
                       dgc.stream),
       "mtp graph out_stack D2D");
  }
  ck(cudaStreamSynchronize(dgc.stream), "mtp graph replay sync");
  if (*dgc.h_err != 0) {
    throw Error(Error::Code::Device, "gpu_model tp mtp graph: devroute error",
                std::to_string(*dgc.h_err));
  }
  if (out_tok != nullptr) {
    constexpr int kPairFloats = 4;
    if (dgc.lm_row_split) {
      const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
      float best_v = -1.0e30f;
      std::uint32_t best_id = 0xFFFFFFFFu;
      for (std::size_t r = 0; r < tp_sz; ++r) {
        const float v = dgc.h_pairs[r * kPairFloats + 0];
        std::uint32_t gid = 0xFFFFFFFFu;
        std::memcpy(&gid, &dgc.h_pairs[r * kPairFloats + 1], sizeof(std::uint32_t));
        if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
            (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
          best_v = v;
          best_id = gid;
        }
      }
      *out_tok = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
    } else {
      std::uint32_t gid = 0;
      std::memcpy(&gid, &dgc.h_pairs[1], sizeof(std::uint32_t));
      *out_tok = static_cast<int>(gid);
    }
  }
  return true;
}

void TpFastForward::run_mtp_one(const float* d_in_stack, int tok_id, std::uint32_t mtp_pos,
                                bool kv_only, float* d_out_stack, int* out_tok,
                                bool preload_weights) {
  if (try_run_mtp_one_graph(d_in_stack, tok_id, mtp_pos, kv_only, d_out_stack, out_tok)) {
    return;
  }
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  const std::uint32_t mtp_l = g_.n_layers;
  const std::string prefix = "blk." + std::to_string(mtp_l) + ".";
  const float hc_off = parse_mtp_hc_offset();

  TpMtpRuntime& mtp = tp_mtp_runtime();
  if (preload_weights || !mtp_cache_.loaded) {
    lpool_.reset();
    cur_layer_ = mtp_l;
    cur_full_ = true;
    dev_route_ = false;
    {
      const TpDevRouteRuntime& dr = tp_devroute_runtime();
      if (dr.built && dr.active && mtp_l < dr.n_layers) {
        if (dr_prod_ == nullptr) {
          const std::size_t kprod = static_cast<std::size_t>(p_.moe.experts_per_token) *
                                    static_cast<std::size_t>(p_.moe.intermediate);
          dr_prod_ = palloc(kprod, "mtp_blk40_devroute_prod");
        }
        if (dr_err_ == nullptr) {
          dr_err_ = static_cast<std::int32_t*>(
              ppool_.alloc(sizeof(std::int32_t), "mtp_blk40_devroute_err"));
          ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "mtp blk40 devroute err clear");
        }
        dev_route_ = true;
      }
    }
    const std::uint32_t plan_l = last_full_layer_idx();
    mtp_cache_.mtp_layer = mtp_l;
    mtp_cache_.plan_layer = plan_l;
    mtp_cache_.enorm = load_f32_vec(prefix + "nextn.enorm.weight", hidden, ppool_,
                                    "nextn.enorm.weight", true);
    mtp_cache_.hnorm = load_f32_vec(prefix + "nextn.hnorm.weight", width, ppool_,
                                    "nextn.hnorm.weight", true);
    const std::string eh_name = prefix + "nextn.eh_proj.weight";
    mtp_cache_.fc_emb =
        load_col_slice(eh_name, hidden, 2ull * hidden, 0, hidden, ppool_, "nextn.eh_proj.emb");
    mtp_cache_.fc_hid = load_col_slice(eh_name, hidden, 2ull * hidden, hidden, 2ull * hidden,
                                       ppool_, "nextn.eh_proj.hid");

    mtp_cache_.nm_a = load_f32_vec(prefix + "hc_attn_norm.weight", width, ppool_,
                                   "mtp hc_attn_norm", true);
    mtp_cache_.nm_f = load_f32_vec(prefix + "hc_ffn_norm.weight", width, ppool_,
                                   "mtp hc_ffn_norm", true);
    mtp_cache_.nm_head = load_f32_vec(prefix + "nextn.hc_head_norm.weight", width, ppool_,
                                      "mtp hc_head_norm", true);

    const std::string up_names[3] = {prefix + "hc_attn_up.weight", prefix + "hc_ffn_up.weight",
                                     prefix + "nextn.hc_head_up.weight"};
    const std::string di_names[3] = {prefix + "hc_attn_down_inject.weight",
                                     prefix + "hc_ffn_down_inject.weight",
                                     prefix + "nextn.hc_head_down.weight"};
    const std::uint64_t di_rows[3] = {lowrank + streams, lowrank + streams, lowrank};
    const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
    for (int s = 0; s < 3; ++s) {
      HostFull hu;
      const bool want_q8 = q8_geom && host_full(up_names[s], hu) && hu.dtype == DType::Q8_0;
      DevWeight upw = load_full(up_names[s], width, lowrank, ppool_, "mtp hc_up", !want_q8);
      DevWeight diw = load_full(di_names[s], di_rows[s], width, ppool_, "mtp hc_di", !want_q8);
      if (want_q8 && upw.raw != nullptr && upw.dtype == DType::Q8_0 && diw.raw != nullptr &&
          diw.dtype == DType::Q8_0) {
        mtp_cache_.hc_up_q8[s] = upw.raw;
        mtp_cache_.hc_di_q8[s] = diw.raw;
        if (s < 2) {
          mtp_cache_.hc_inj_q8[s] =
              static_cast<const unsigned char*>(diw.raw) +
              static_cast<std::size_t>(lowrank) *
                  row_bytes_or_throw(DType::Q8_0, width, "mtp_hc_q8_rb", di_names[s]);
        }
        mtp_cache_.hc_up_f32[s] = nullptr;
        mtp_cache_.hc_di_f32[s] = nullptr;
        if (s < 2) mtp_cache_.hc_inj_f32[s] = nullptr;
      } else {
        mtp_cache_.hc_up_q8[s] = nullptr;
        mtp_cache_.hc_di_q8[s] = nullptr;
        if (s < 2) mtp_cache_.hc_inj_q8[s] = nullptr;
        mtp_cache_.hc_up_f32[s] = ensure_f32(upw, ppool_, "mtp hc_up");
        mtp_cache_.hc_di_f32[s] = ensure_f32(diw, ppool_, "mtp hc_di");
        if (s < 2) {
          mtp_cache_.hc_inj_f32[s] =
              mtp_cache_.hc_di_f32[s] + static_cast<std::size_t>(lowrank) * width;
        }
      }
    }

    // max_pos_ 用于 load_mixer 中 QSA scratch 分配，确保覆盖 mtp_pos + 16
    const std::uint32_t prev_max_pos = max_pos_;
    max_pos_ = std::max(max_pos_, mtp_pos + 16u);
    load_mixer(mtp_l, true, prefix, plan_l);
    load_moe(mtp_l, plan_l);
    max_pos_ = prev_max_pos;
    mtp_cache_.loaded = true;
  }

  // 保证 MTP KV cache 容量足够
  const std::uint32_t rep_dim = full_.heads_local * g_.head_dim;
  mtp.ensure_kv(mtp_pos + 1u, static_cast<std::uint32_t>(full_.kv_local_dim), rep_dim, g_.indexer,
                g_.idx_dim, mtp_pos);
  full_.kv_keys = mtp.kv_keys;
  full_.kv_values = mtp.kv_values;
  full_.rep_keys = mtp.rep_keys;
  full_.rep_values = mtp.rep_values;
  sd_.indexer_keys = mtp.indexer_keys;

  // 1. emb + enorm + hnorm + eh_proj
  embed_single_token(tok_id, mtp.d_emb);
  kernels::gpu_rmsnorm(mtp.d_emb, mtp_cache_.enorm, 1, hidden, g_.eps, mtp.d_emb_norm, nullptr);
  kernels::gpu_rmsnorm(d_in_stack, mtp_cache_.hnorm, 1, width, g_.eps, mtp.d_hid_norm, nullptr);
  gemv_dev(mtp_cache_.fc_emb, mtp.d_emb_norm, mtp.d_tok_proj);
  gemv_multi_dev(mtp_cache_.fc_hid, mtp.d_hid_norm, static_cast<std::int64_t>(streams),
                 mtp.d_stream_proj);
  {
    const int total = static_cast<int>(width);
    const int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    k_mtp_expand_stack<<<blocks, threads, 0, 0>>>(mtp.d_stream_proj, mtp.d_tok_proj,
                                                  mtp.d_work_stack, static_cast<int>(streams),
                                                  static_cast<int>(hidden));
    ck(cudaGetLastError(), "k_mtp_expand_stack");
  }

  // 2. blk.40 Attn HC read
  if (mtp_cache_.hc_up_q8[0] != nullptr) {
    kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, mtp_cache_.nm_a, mtp_cache_.hc_up_q8[0],
                                         mtp_cache_.hc_di_q8[0], mtp_cache_.hc_inj_q8[0], streams,
                                         hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                         inject_, nullptr);
  } else {
    kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, mtp_cache_.nm_a, mtp_cache_.hc_up_f32[0],
                                      mtp_cache_.hc_di_f32[0], mtp_cache_.hc_inj_f32[0], streams,
                                      hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_, gate_,
                                      inject_, nullptr);
  }

  if (kv_only) {
    // 仅填充 blk.40 的 K/V (+ indexer K) 槽位，跳过 Q/Attn/O/MoE/lm_head
    FullW& w = full_;
    const std::uint32_t hd = g_.head_dim;
    const std::int64_t ipos = static_cast<std::int64_t>(mtp_pos);
    float* k_slot = w.kv_keys + static_cast<std::size_t>(mtp_pos) * w.kv_local_dim;
    gemv_dev(w.attn_k, mixed_, k_slot);
    kernels::gpu_rmsnorm(k_slot, w.k_norm, w.kv_heads_local, hd, g_.eps, k_slot, nullptr);
    kernels::gpu_rope_partial_neox(nullptr, k_slot, 0, w.kv_heads_local, hd, g_.rotary_dim,
                                   g_.rope_theta, ipos, nullptr);
    gemv_dev(w.attn_v, mixed_, w.kv_values + static_cast<std::size_t>(mtp_pos) * w.kv_local_dim);
    if (g_.indexer) {
      float* ik_slot = sd_.indexer_keys + static_cast<std::size_t>(mtp_pos) * g_.idx_dim;
      gemv_dev(w.idx_k, mixed_, ik_slot);
      kernels::gpu_rmsnorm(ik_slot, w.idx_k_norm, 1, g_.idx_dim, g_.eps, ik_slot, nullptr);
      kernels::gpu_rope_partial_neox(nullptr, ik_slot, 0, 1, g_.idx_dim, g_.idx_dim, g_.rope_theta,
                                     ipos, nullptr);
    }
    launch_expand_kv(w, mtp_pos, 1);
    return;
  }

  // 3. blk.40 FullAttn + HC write
  full_attn_step(mtp_pos, mixed_, mixer_out_);
  kernels::gpu_hc_write(mtp.d_work_stack, mixer_out_, inject_, streams, hidden, nullptr);

  // 4. blk.40 FFN HC read + MoE + HC write
  if (mtp_cache_.hc_up_q8[1] != nullptr) {
    kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, mtp_cache_.nm_f, mtp_cache_.hc_up_q8[1],
                                         mtp_cache_.hc_di_q8[1], mtp_cache_.hc_inj_q8[1], streams,
                                         hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_,
                                         inject_, nullptr);
  } else {
    kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, mtp_cache_.nm_f, mtp_cache_.hc_up_f32[1],
                                      mtp_cache_.hc_di_f32[1], mtp_cache_.hc_inj_f32[1], streams,
                                      hidden, lowrank, hc_off, g_.eps, mixed_, xn_, lo_, gate_,
                                      inject_, nullptr);
  }
  moe_step(mixed_, ffn_out_);
  kernels::gpu_hc_write(mtp.d_work_stack, ffn_out_, inject_, streams, hidden, nullptr);

  if (d_out_stack != nullptr && d_out_stack != mtp.d_work_stack) {
    ck(cudaMemcpyAsync(d_out_stack, mtp.d_work_stack, static_cast<std::size_t>(width) * sizeof(float),
                       cudaMemcpyDeviceToDevice, 0),
       "mtp copy out_stack");
  }

  // 5. nextn.hc_head read + lm_head argmax
  if (mtp_cache_.hc_up_q8[2] != nullptr) {
    kernels::gpu_hc_read_q8_with_scratch(mtp.d_work_stack, mtp_cache_.nm_head,
                                         mtp_cache_.hc_up_q8[2], mtp_cache_.hc_di_q8[2], nullptr,
                                         streams, hidden, lowrank, hc_off, g_.eps, mtp.d_mtp_final,
                                         xn_, lo_, nullptr, nullptr);
  } else {
    kernels::gpu_hc_read_with_scratch(mtp.d_work_stack, mtp_cache_.nm_head,
                                      mtp_cache_.hc_up_f32[2], mtp_cache_.hc_di_f32[2], nullptr,
                                      streams, hidden, lowrank, hc_off, g_.eps, mtp.d_mtp_final,
                                      xn_, lo_, gate_, nullptr, nullptr);
  }
  if (out_tok != nullptr) {
    *out_tok = lm_head_single_argmax(mtp.d_mtp_final);
  }
}

void TpFastForward::rollback_target_state(std::uint32_t new_pos, std::uint32_t snap_idx) {
  TpStateCache& sc = tp_state_cache();
  TpMtpRuntime& mtp = tp_mtp_runtime();
  const std::size_t conv_bytes = static_cast<std::size_t>(sc.conv_n) * sizeof(float);
  const std::size_t ssm_bytes = static_cast<std::size_t>(sc.ssm_n) * sizeof(float);
  if (sc.valid) {
    for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
      if (g_.layer_full[l]) continue;
      if (conv_bytes > 0) {
        ck(cudaMemcpyAsync(sc.layers[l].conv, mtp.snap_conv[snap_idx][l], conv_bytes,
                           cudaMemcpyDeviceToDevice, 0),
           "mtp rollback conv");
      }
      if (ssm_bytes > 0) {
        ck(cudaMemcpyAsync(sc.layers[l].ssm, mtp.snap_ssm[snap_idx][l], ssm_bytes,
                           cudaMemcpyDeviceToDevice, 0),
           "mtp rollback ssm");
      }
    }
    sc.cached_position = new_pos;
    if (!sc.resident_owned) {
      ck(cudaStreamSynchronize(0), "mtp rollback sync non-resident");
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) {
          st_.full[l].keys.resize(static_cast<std::size_t>(new_pos) * sc.kv_local_dim);
          st_.full[l].values.resize(static_cast<std::size_t>(new_pos) * sc.kv_local_dim);
          sc.sh_keys[l] = st_.full[l].keys;
          sc.sh_values[l] = st_.full[l].values;
          if (sc.indexer) {
            st_.full[l].indexer_keys.resize(static_cast<std::size_t>(new_pos) * sc.idx_dim);
            sc.sh_idx[l] = st_.full[l].indexer_keys;
          }
        } else {
          if (conv_bytes > 0) {
            ck(cudaMemcpy(st_.gdn[l].conv_hist.data(), sc.layers[l].conv, conv_bytes,
                          cudaMemcpyDeviceToHost),
               "mtp rollback conv D2H");
            sc.sh_conv[l] = st_.gdn[l].conv_hist;
          }
          if (ssm_bytes > 0) {
            ck(cudaMemcpy(st_.gdn[l].ssm.data(), sc.layers[l].ssm, ssm_bytes,
                          cudaMemcpyDeviceToHost),
               "mtp rollback ssm D2H");
            sc.sh_ssm[l] = st_.gdn[l].ssm;
          }
        }
      }
    }
  }
  if (ple_on_) {
    ple_.commit_snapshot_to_state(snap_idx, st_);
  }
  st_.position = new_pos;
}

void TpFastForward::run_mtp_prefill(std::uint32_t k_draft, int* first_token,
                                    std::vector<int>* draft_tokens) {
  if (tokens_.empty()) return;
  try {
    run_target_layers_only(/*capture_snaps=*/false, 0);
    // 计算最后一个 prompt token 的贪心输出 first_token
    const std::uint32_t hidden = g_.hidden;
    const std::uint32_t streams = g_.hc_streams;
    const std::uint32_t lowrank = g_.hc_lowrank;
    const std::uint32_t width = g_.hc_width;
    const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
    const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
    const std::string up_name = final_hc_name(final_norm_name, "up");
    const std::string down_name = final_hc_name(final_norm_name, "down");
    HostFull hu_fin;
    const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                             host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
    DevWeight up_w =
        load_full(up_name, width, lowrank, ppool_, "output_hc_up.weight", !want_fin_q8);
    DevWeight down_w =
        load_full(down_name, lowrank, width, ppool_, "output_hc_down.weight", !want_fin_q8);
    const float hc_off = parse_hc_offset();
    if (want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 && down_w.raw != nullptr &&
        down_w.dtype == DType::Q8_0) {
      kernels::gpu_hc_read_q8_with_scratch(stacks_[ntok_ - 1], nm, up_w.raw, down_w.raw, nullptr,
                                           streams, hidden, lowrank, hc_off, g_.eps, final_, xn_, lo_,
                                           nullptr, nullptr);
    } else {
      const float* up = ensure_f32(up_w, ppool_, "output_hc_up.weight");
      const float* down = ensure_f32(down_w, ppool_, "output_hc_down.weight");
      kernels::gpu_hc_read_with_scratch(stacks_[ntok_ - 1], nm, up, down, nullptr, streams, hidden,
                                        lowrank, hc_off, g_.eps, final_, xn_, lo_, gate_, nullptr,
                                        nullptr);
    }
    lpool_.reset();
    const int y0 = lm_head_single_argmax(final_);
    if (first_token != nullptr) *first_token = y0;

    // MTP KV catch-up: 位置 0 .. L-2，配对 (H_p, prompt[p+1])
    TpMtpRuntime& mtp = tp_mtp_runtime();
    const std::uint32_t L = static_cast<std::uint32_t>(ntok_);
    for (std::uint32_t p = 0; p + 1u < L; ++p) {
      run_mtp_one(stacks_[p], tokens_[p + 1], pos_base_ + p, /*kv_only=*/true, nullptr, nullptr,
                  /*preload_weights=*/(p == 0));
    }

    // 初始 K 步草稿：i=0 用 (H_{L-1}, y0) @ mtp_pos = pos_base + L - 1
    if (draft_tokens != nullptr) draft_tokens->clear();
    int prev_tok = y0;
    for (std::uint32_t i = 0; i < k_draft; ++i) {
      int d_tok = 0;
      const float* in_stack = (i == 0) ? stacks_[L - 1] : mtp.d_mtp_stack;
      const bool need_load = (L <= 1 && i == 0);
      run_mtp_one(in_stack, prev_tok, pos_base_ + L - 1u + i, /*kv_only=*/false, mtp.d_mtp_stack,
                  &d_tok, /*preload_weights=*/need_load);
      if (draft_tokens != nullptr) draft_tokens->push_back(d_tok);
      prev_tok = d_tok;
    }
    if (k_draft == 0 && tp_mtp_graph_cache().stream != nullptr) {
      ck(cudaStreamSynchronize(tp_mtp_graph_cache().stream), "mtp prefill graph sync");
    }
    ck(cudaStreamSynchronize(0), "mtp prefill final sync");
  } catch (...) {
    tp_state_cache_invalidate();
    throw;
  }
}

void TpFastForward::run_mtp_step(std::uint32_t k_draft, std::vector<int>* out_tokens,
                                 std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                                 GpuTpMtpStats* stats) {
  if (tokens_.empty()) return;
  try {
    const Clock::time_point t0 = Clock::now();
    const std::size_t n_verify = tokens_.size();
    const std::uint32_t k_in = static_cast<std::uint32_t>(n_verify - 1);
    run_target_layers_only(/*capture_snaps=*/(k_in > 0), k_in);
    const std::vector<int> y = finish_multi_argmax(n_verify);
    const Clock::time_point t1 = Clock::now();

    std::uint32_t accepted = 0;
    while (accepted < k_in && y[accepted] == tokens_[accepted + 1]) {
      ++accepted;
    }
    if (tp_.tp_rank() == 0 && stats != nullptr && stats->rounds < 6) {
      if (const char* dbg = std::getenv("PT10_GPU_TP_MTP_DEBUG");
          dbg != nullptr && dbg[0] == '1') {
        std::fprintf(stderr, "[mtp-dbg] r=%llu pos=%u in=[",
                     static_cast<unsigned long long>(stats->rounds), pos_base_);
        for (std::size_t i = 0; i < tokens_.size(); ++i) {
          std::fprintf(stderr, "%s%d", i ? "," : "", tokens_[i]);
        }
        std::fprintf(stderr, "] y=[");
        for (std::size_t i = 0; i < y.size(); ++i) {
          std::fprintf(stderr, "%s%d", i ? "," : "", y[i]);
        }
        std::fprintf(stderr, "] acc=%u\n", accepted);
      }
    }
    if (out_tokens != nullptr) {
      out_tokens->assign(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(accepted + 1));
    }
    if (accepted_out != nullptr) *accepted_out = accepted;

    const std::uint32_t new_pos = pos_base_ + accepted + 1u;
    if (accepted < k_in) {
      rollback_target_state(new_pos, accepted);
    }
    const Clock::time_point t2 = Clock::now();

    // MTP KV catch-up: 位置 pos_base .. pos_base + accepted - 1，配对 (H_{pos_base+j}, y[j])
    TpMtpRuntime& mtp = tp_mtp_runtime();
    bool loaded_blk40 = false;
    for (std::uint32_t j = 0; j < accepted; ++j) {
      run_mtp_one(stacks_[j], y[j], pos_base_ + j, /*kv_only=*/true, nullptr, nullptr,
                  /*preload_weights=*/!loaded_blk40);
      loaded_blk40 = true;
    }

    // 下一轮 k_draft 步草稿：起点 (H_{pos_base+accepted}, y[accepted]) @ mtp_pos = pos_base + accepted
    if (next_drafts != nullptr) next_drafts->clear();
    int prev_tok = y[accepted];
    for (std::uint32_t i = 0; i < k_draft; ++i) {
      int d_tok = 0;
      const float* in_stack = (i == 0) ? stacks_[accepted] : mtp.d_mtp_stack;
      run_mtp_one(in_stack, prev_tok, pos_base_ + accepted + i, /*kv_only=*/false, mtp.d_mtp_stack,
                  &d_tok, /*preload_weights=*/!loaded_blk40);
      loaded_blk40 = true;
      if (next_drafts != nullptr) next_drafts->push_back(d_tok);
      prev_tok = d_tok;
    }
    if (k_draft == 0 && tp_mtp_graph_cache().stream != nullptr) {
      ck(cudaStreamSynchronize(tp_mtp_graph_cache().stream), "mtp step graph sync");
    }
    ck(cudaStreamSynchronize(0), "mtp step final sync");
    const Clock::time_point t3 = Clock::now();

    if (stats != nullptr) {
      stats->rounds += 1;
      stats->drafted += k_in;
      stats->accepted += accepted;
      stats->verify_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
      stats->rollback_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
      stats->draft_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
  } catch (...) {
    tp_state_cache_invalidate();
    throw;
  }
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

void gpu_mtp_prefill_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                        const std::vector<int>& prompt_tokens, std::uint32_t k_draft,
                        GpuModelState& st, int* first_token, std::vector<int>* draft_tokens,
                        const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt) {
  TpFastForward ff(g, p, w, tp, rt, prompt_tokens, st, nullptr, nullptr);
  try {
    ff.run_mtp_prefill(k_draft, first_token, draft_tokens);
  } catch (...) {
    cudaStreamSynchronize(0);
    throw;
  }
}

void gpu_mtp_step_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                     const std::vector<int>& verify_tokens, std::uint32_t k_draft,
                     GpuModelState& st, std::vector<int>* out_tokens,
                     std::vector<int>* next_drafts, std::uint32_t* accepted_out,
                     const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt,
                     GpuTpMtpStats* stats) {
  TpFastForward ff(g, p, w, tp, rt, verify_tokens, st, nullptr, nullptr);
  try {
    ff.run_mtp_step(k_draft, out_tokens, next_drafts, accepted_out, stats);
  } catch (...) {
    cudaStreamSynchronize(0);
    throw;
  }
}

namespace {

inline bool parse_cb_batch_graph_enabled() {
  if (!parse_tp_graph_enabled()) return false;
  if (const char* e = std::getenv("PT10_CB_BATCH_GRAPH");
      e != nullptr && e[0] == '0' && e[1] == '\0') {
    return false;
  }
  return true;
}

struct TpBatchGraphKey {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uintptr_t weight_table = 0;
  std::uintptr_t rt_ptr = 0;
  std::size_t weight_evictions = 0;
  std::size_t expert_evictions = 0;
  std::uint32_t B = 0;
  int slot_ids[kMaxTpSlots] = {};
  std::uint64_t alloc_gen[kMaxTpSlots] = {};
  std::uint32_t cap_pos[kMaxTpSlots] = {};
  std::uint32_t attn_fast_mask = 0;
  std::uint32_t qsa_active_mask = 0;
  bool ple_on = false;
  bool gdn_shard = false;
  bool hc_q8_direct = false;
  bool full_logits = false;

  bool operator==(const TpBatchGraphKey& o) const noexcept {
    if (device != o.device || geom_hash != o.geom_hash || weight_table != o.weight_table ||
        rt_ptr != o.rt_ptr || weight_evictions != o.weight_evictions ||
        expert_evictions != o.expert_evictions || B != o.B ||
        attn_fast_mask != o.attn_fast_mask || qsa_active_mask != o.qsa_active_mask ||
        ple_on != o.ple_on || gdn_shard != o.gdn_shard || hc_q8_direct != o.hc_q8_direct ||
        full_logits != o.full_logits) {
      return false;
    }
    for (std::uint32_t b = 0; b < B; ++b) {
      if (slot_ids[b] != o.slot_ids[b] || alloc_gen[b] != o.alloc_gen[b] ||
          cap_pos[b] != o.cap_pos[b]) {
        return false;
      }
    }
    return true;
  }
};

struct TpBatchDecodeGraphEntry {
  bool valid = false;
  TpBatchGraphKey key;
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_to_ple = nullptr;
  cudaEvent_t ev_from_ple = nullptr;
  DevPool ppool;
  DevPool lpool;
  std::int32_t* d_positions = nullptr;
  std::int32_t* h_positions = nullptr;
  float* d_stacks[kMaxTpSlots] = {};
  float** d_stacks_dev = nullptr;
  void* d_emb_row_raw = nullptr;
  float* d_emb_partial = nullptr;
  std::int32_t* d_dr_err = nullptr;
  std::int32_t* h_err = nullptr;
  float* h_pairs = nullptr;
  std::size_t h_pairs_cap = 0;
  float* h_logits = nullptr;
  std::size_t h_logits_cap = 0;
  std::size_t logits_nloc = 0;
  bool logits_row_split = false;
  std::vector<std::uint32_t> ple_layers;
  std::vector<cudaGraphExec_t> seg_execs;
  std::uint64_t hits = 0;
  std::uint64_t captures = 0;
  std::uint64_t last_used = 0;

  void clear_execs() {
    for (cudaGraphExec_t& e : seg_execs) {
      if (e != nullptr) {
        cudaGraphExecDestroy(e);
        e = nullptr;
      }
    }
    seg_execs.clear();
    ple_layers.clear();
    valid = false;
  }

  void ensure_device(int dev) {
    if (device == dev && stream != nullptr) return;
    clear_execs();
    ppool.release();
    lpool.release();
    if (ev_to_ple != nullptr) {
      cudaEventDestroy(ev_to_ple);
      ev_to_ple = nullptr;
    }
    if (ev_from_ple != nullptr) {
      cudaEventDestroy(ev_from_ple);
      ev_from_ple = nullptr;
    }
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (h_positions != nullptr) {
      cudaFreeHost(h_positions);
      h_positions = nullptr;
    }
    if (h_err != nullptr) {
      cudaFreeHost(h_err);
      h_err = nullptr;
    }
    if (h_pairs != nullptr) {
      cudaFreeHost(h_pairs);
      h_pairs = nullptr;
      h_pairs_cap = 0;
    }
    if (h_logits != nullptr) {
      cudaFreeHost(h_logits);
      h_logits = nullptr;
      h_logits_cap = 0;
    }
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cb batch graph stream");
    ck(cudaEventCreateWithFlags(&ev_to_ple, cudaEventDisableTiming), "cb batch graph ev_to_ple");
    ck(cudaEventCreateWithFlags(&ev_from_ple, cudaEventDisableTiming),
       "cb batch graph ev_from_ple");
    ck(cudaMallocHost(&h_positions, kMaxTpSlots * sizeof(std::int32_t)), "cb batch graph h_pos");
    ck(cudaMallocHost(&h_err, sizeof(std::int32_t)), "cb batch graph h_err");
    device = dev;
  }

  void ensure_h_pairs(std::size_t n) {
    if (n <= h_pairs_cap && h_pairs != nullptr) return;
    if (h_pairs != nullptr) {
      cudaFreeHost(h_pairs);
      h_pairs = nullptr;
      h_pairs_cap = 0;
    }
    ck(cudaMallocHost(&h_pairs, n * sizeof(float)), "cb batch graph h_pairs");
    h_pairs_cap = n;
  }

  void ensure_h_logits(std::size_t n) {
    if (n <= h_logits_cap && h_logits != nullptr) return;
    if (h_logits != nullptr) {
      cudaFreeHost(h_logits);
      h_logits = nullptr;
      h_logits_cap = 0;
    }
    ck(cudaMallocHost(&h_logits, n * sizeof(float)), "cb batch graph h_logits");
    h_logits_cap = n;
  }
};

struct TpBatchDecodeGraphCache {
  static constexpr std::size_t kMaxEntries = 4;
  TpBatchDecodeGraphEntry entries[kMaxEntries];
  std::uint64_t use_clock = 0;

  TpBatchDecodeGraphEntry& find_or_evict(const TpBatchGraphKey& want, bool* hit) {
    for (std::size_t i = 0; i < kMaxEntries; ++i) {
      if (entries[i].valid && entries[i].key == want) {
        entries[i].last_used = ++use_clock;
        *hit = true;
        return entries[i];
      }
    }
    *hit = false;
    std::size_t victim = 0;
    for (std::size_t i = 0; i < kMaxEntries; ++i) {
      if (!entries[i].valid) {
        victim = i;
        break;
      }
      if (entries[i].last_used < entries[victim].last_used) {
        victim = i;
      }
    }
    entries[victim].last_used = ++use_clock;
    return entries[victim];
  }
};

inline TpBatchDecodeGraphCache& tp_batch_decode_graph_cache() {
  static TpBatchDecodeGraphCache* c = new TpBatchDecodeGraphCache();
  return *c;
}

inline bool parse_cb_batch_mtp_graph_enabled() {
  if (!parse_cb_batch_graph_enabled()) return false;
  if (const char* e = std::getenv("PT10_CB_BATCH_MTP_GRAPH");
      e != nullptr && e[0] == '0' && e[1] == '\0') {
    return false;
  }
  return true;
}

static constexpr std::size_t kMaxMtpBatchGraphTokens = 64;

struct TpMtpBatchGraphKey {
  int device = -1;
  std::uint64_t geom_hash = 0;
  std::uintptr_t weight_table = 0;
  std::uintptr_t rt_ptr = 0;
  std::size_t weight_evictions = 0;
  std::size_t expert_evictions = 0;
  std::uint32_t B = 0;
  std::uint32_t n_verify = 0;
  int slot_ids[kMaxTpSlots] = {};
  std::uint64_t alloc_gen[kMaxTpSlots] = {};
  std::uint32_t cap_pos[kMaxTpSlots] = {};
  std::uint64_t snap_ptr_sig[kMaxTpSlots] = {};
  std::uint64_t attn_fast_mask = 0;
  std::uint64_t qsa_active_mask = 0;
  bool ple_on = false;
  bool gdn_shard = false;
  bool hc_q8_direct = false;
  bool kv_fp16 = false;

  bool operator==(const TpMtpBatchGraphKey& o) const noexcept {
    if (device != o.device || geom_hash != o.geom_hash || weight_table != o.weight_table ||
        rt_ptr != o.rt_ptr || weight_evictions != o.weight_evictions ||
        expert_evictions != o.expert_evictions || B != o.B || n_verify != o.n_verify ||
        attn_fast_mask != o.attn_fast_mask || qsa_active_mask != o.qsa_active_mask ||
        ple_on != o.ple_on || gdn_shard != o.gdn_shard || hc_q8_direct != o.hc_q8_direct ||
        kv_fp16 != o.kv_fp16) {
      return false;
    }
    for (std::uint32_t b = 0; b < B; ++b) {
      if (slot_ids[b] != o.slot_ids[b] || alloc_gen[b] != o.alloc_gen[b] ||
          cap_pos[b] != o.cap_pos[b] || snap_ptr_sig[b] != o.snap_ptr_sig[b]) {
        return false;
      }
    }
    return true;
  }
};

struct TpMtpBatchGraphEntry {
  bool valid = false;
  TpMtpBatchGraphKey key;
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_to_ple = nullptr;
  cudaEvent_t ev_from_ple = nullptr;
  DevPool ppool;
  DevPool lpool;
  std::int32_t* d_positions = nullptr;
  std::int32_t* h_positions = nullptr;
  float* d_stacks[kMaxMtpBatchGraphTokens] = {};
  float** d_stacks_dev = nullptr;
  void* d_emb_row_raw = nullptr;
  float* d_emb_partial = nullptr;
  std::int32_t* d_dr_err = nullptr;
  std::int32_t* h_err = nullptr;
  float* h_pairs = nullptr;
  std::size_t h_pairs_cap = 0;
  std::vector<std::uint32_t> ple_layers;
  std::vector<cudaGraphExec_t> seg_execs;
  std::uint64_t hits = 0;
  std::uint64_t captures = 0;
  std::uint64_t last_used = 0;

  void clear_execs() {
    for (cudaGraphExec_t& e : seg_execs) {
      if (e != nullptr) {
        cudaGraphExecDestroy(e);
        e = nullptr;
      }
    }
    seg_execs.clear();
    ple_layers.clear();
    valid = false;
  }

  void ensure_device(int dev) {
    if (device == dev && stream != nullptr) return;
    clear_execs();
    ppool.release();
    lpool.release();
    if (ev_to_ple != nullptr) {
      cudaEventDestroy(ev_to_ple);
      ev_to_ple = nullptr;
    }
    if (ev_from_ple != nullptr) {
      cudaEventDestroy(ev_from_ple);
      ev_from_ple = nullptr;
    }
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (h_positions != nullptr) {
      cudaFreeHost(h_positions);
      h_positions = nullptr;
    }
    if (h_err != nullptr) {
      cudaFreeHost(h_err);
      h_err = nullptr;
    }
    if (h_pairs != nullptr) {
      cudaFreeHost(h_pairs);
      h_pairs = nullptr;
      h_pairs_cap = 0;
    }
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cb mtp graph stream");
    ck(cudaEventCreateWithFlags(&ev_to_ple, cudaEventDisableTiming), "cb mtp graph ev_to_ple");
    ck(cudaEventCreateWithFlags(&ev_from_ple, cudaEventDisableTiming),
       "cb mtp graph ev_from_ple");
    ck(cudaMallocHost(&h_positions, kMaxMtpBatchGraphTokens * sizeof(std::int32_t)),
       "cb mtp graph h_pos");
    ck(cudaMallocHost(&h_err, sizeof(std::int32_t)), "cb mtp graph h_err");
    device = dev;
  }

  void ensure_h_pairs(std::size_t n) {
    if (n <= h_pairs_cap && h_pairs != nullptr) return;
    if (h_pairs != nullptr) {
      cudaFreeHost(h_pairs);
      h_pairs = nullptr;
      h_pairs_cap = 0;
    }
    ck(cudaMallocHost(&h_pairs, n * sizeof(float)), "cb mtp graph h_pairs");
    h_pairs_cap = n;
  }
};

struct TpMtpBatchGraphCache {
  static constexpr std::size_t kMaxEntries = 4;
  TpMtpBatchGraphEntry entries[kMaxEntries];
  std::uint64_t use_clock = 0;

  TpMtpBatchGraphEntry& find_or_evict(const TpMtpBatchGraphKey& want, bool* hit) {
    for (std::size_t i = 0; i < kMaxEntries; ++i) {
      if (entries[i].valid && entries[i].key == want) {
        entries[i].last_used = ++use_clock;
        *hit = true;
        return entries[i];
      }
    }
    *hit = false;
    std::size_t victim = 0;
    for (std::size_t i = 0; i < kMaxEntries; ++i) {
      if (!entries[i].valid) {
        victim = i;
        break;
      }
      if (entries[i].last_used < entries[victim].last_used) {
        victim = i;
      }
    }
    entries[victim].last_used = ++use_clock;
    return entries[victim];
  }
};

inline TpMtpBatchGraphCache& tp_mtp_batch_graph_cache() {
  static TpMtpBatchGraphCache* c = new TpMtpBatchGraphCache();
  return *c;
}

}  // namespace

bool TpFastForward::try_run_decode_batch_graph(
    const std::vector<int>& slot_ids, const std::vector<std::uint32_t>& positions,
    std::vector<GpuModelState>& slot_states, std::vector<std::unique_ptr<GpuPleRuntime>>& ples,
    bool ple_env, std::vector<int>* out_tokens,
    std::vector<std::vector<float>>* out_logits) {
  const std::size_t B = tokens_.size();
  if (!parse_cb_batch_graph_enabled() || !dev_route_ || B < 2 ||
      B > static_cast<std::size_t>(kMaxTpSlots)) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;

  const GpuTpWeightCacheInfo wci = gpu_tp_weight_cache_info();
  const GpuTpExpertCacheInfo eci = gpu_tp_expert_cache_info();
  const TpStateCache& sc0 = tp_state_cache_for(slot_ids[0]);
  TpBatchGraphKey want;
  want.device = dev;
  want.geom_hash = sc0.geom_hash;
  want.weight_table = reinterpret_cast<std::uintptr_t>(&w_);
  want.rt_ptr = reinterpret_cast<std::uintptr_t>(&rt_);
  want.weight_evictions = wci.evictions;
  want.expert_evictions = eci.evictions;
  want.B = static_cast<std::uint32_t>(B);
  want.gdn_shard = gdn_shard_;
  want.hc_q8_direct = hc_q8_direct_;
  bool any_ple_active = false;
  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    const TpStateCache& sc = tp_state_cache_for(sid);
    want.slot_ids[b] = sid;
    want.alloc_gen[b] = sc.alloc_gen;
    want.cap_pos[b] = sc.cap_pos;
    const std::uint32_t n_pos = positions[b] + 1u;
    if (n_pos > 8u) want.attn_fast_mask |= (1u << b);
    if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
      want.qsa_active_mask |= (1u << b);
    }
    if (ple_env && b < ples.size() && ples[b]->active()) any_ple_active = true;
  }
  want.ple_on = any_ple_active;
  want.full_logits = (out_logits != nullptr);

  bool graph_hit = false;
  TpBatchDecodeGraphEntry& ge = tp_batch_decode_graph_cache().find_or_evict(want, &graph_hit);
  ge.ensure_device(dev);

  struct SavedState {
    DevPool* ppool_ptr;
    DevPool* lpool_ptr;
    cudaStream_t stream;
    float* mixed;
    float* mixer_out;
    float* ffn_out;
    float* inject;
    float* xn;
    float* lo;
    float* gate;
    float* final_v;
    std::vector<float*> stacks;
    float** stacks_dev;
    float* b_mixed;
    float* b_mixer_out;
    float* b_inject_a;
    float* b_xb;
    float* b_inject_f;
    float* b_out;
    float* b_xn;
    float* b_lo;
    bool batch_ready;
    float* dr_prod;
    std::int32_t* dr_err;
  };
  const SavedState saved{ppool_ptr_, lpool_ptr_, stream_,     mixed_,      mixer_out_,  ffn_out_,
                         inject_,    xn_,        lo_,         gate_,       final_,      stacks_,
                         stacks_dev_, b_mixed_,  b_mixer_out_, b_inject_a_, b_xb_,      b_inject_f_,
                         b_out_,     b_xn_,      b_lo_,       batch_ready_, dr_prod_,   dr_err_};
  auto restore = [&]() {
    ppool_ptr_ = saved.ppool_ptr;
    lpool_ptr_ = saved.lpool_ptr;
    stream_ = saved.stream;
    mixed_ = saved.mixed;
    mixer_out_ = saved.mixer_out;
    ffn_out_ = saved.ffn_out;
    inject_ = saved.inject;
    xn_ = saved.xn;
    lo_ = saved.lo;
    gate_ = saved.gate;
    final_ = saved.final_v;
    stacks_ = saved.stacks;
    stacks_dev_ = saved.stacks_dev;
    b_mixed_ = saved.b_mixed;
    b_mixer_out_ = saved.b_mixer_out;
    b_inject_a_ = saved.b_inject_a;
    b_xb_ = saved.b_xb;
    b_inject_f_ = saved.b_inject_f;
    b_out_ = saved.b_out;
    b_xn_ = saved.b_xn;
    b_lo_ = saved.b_lo;
    batch_ready_ = saved.batch_ready;
    dr_prod_ = saved.dr_prod;
    dr_err_ = saved.dr_err;
  };

  stream_ = ge.stream;
  ppool_ptr_ = &ge.ppool;
  lpool_ptr_ = &ge.lpool;
  CommStreamGuard cguard(stream_);

  constexpr std::size_t kPairFloats = 4;
  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  const std::size_t loc_pairs_n = B * kPairFloats;
  const int rt_dev = rt_.options().topology.device_ids.empty()
                         ? static_cast<int>(rt_.rank())
                         : rt_.options().topology.device_ids[rt_.rank()];

  if (!graph_hit) {
    ge.clear_execs();
    ge.ppool.reset();
    ge.lpool.reset();

    const std::uint32_t hidden = g_.hidden;
    const std::uint32_t hcw = g_.hc_width;
    const std::uint32_t streams = g_.hc_streams;
    const std::uint32_t lowrank = g_.hc_lowrank;
    const std::uint32_t width = g_.hc_width;
    const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
    HostFull tok_hf;
    if (!host_full(tok_name, tok_hf)) {
      restore();
      return false;
    }
    const std::size_t emb_rb = row_bytes_or_throw(tok_hf.dtype, hidden, "token_embd", tok_name);
    const std::size_t kprod = B * static_cast<std::size_t>(p_.moe.experts_per_token) *
                              static_cast<std::size_t>(p_.moe.intermediate);

    // 预热 ppool 与 lpool，确保捕获期间零 cudaMalloc
    const std::size_t pre_ppool_bytes =
        (B * static_cast<std::size_t>(g_.vocab) + B * 12ull * hcw + kprod + 65536ull) *
        sizeof(float);
    (void)ge.ppool.alloc(pre_ppool_bytes, "cb_g_pre_ppool");
    ge.ppool.reset();
    (void)ge.lpool.alloc(48ull << 20, "cb_g_pre_lpool");
    ge.lpool.reset();

    mixed_ = palloc(hidden, "cb_g_mixed");
    mixer_out_ = palloc(hidden, "cb_g_mixer_out");
    ffn_out_ = palloc(hidden, "cb_g_ffn_out");
    inject_ = palloc(streams, "cb_g_inject");
    xn_ = palloc(hcw, "cb_g_hc_xn");
    lo_ = palloc(lowrank, "cb_g_hc_lo");
    gate_ = palloc(hcw, "cb_g_hc_gate");
    final_ = palloc(hidden, "cb_g_final");
    stacks_.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
      stacks_[b] = palloc(hcw, "cb_g_stack");
      ge.d_stacks[b] = stacks_[b];
    }
    stacks_dev_ = static_cast<float**>(ge.ppool.alloc(B * sizeof(float*), "cb_g_stacks_dev"));
    ge.d_stacks_dev = stacks_dev_;
    ck(cudaMemcpyAsync(stacks_dev_, stacks_.data(), B * sizeof(float*), cudaMemcpyHostToDevice,
                       stream_),
       "cb_g stacks_dev H2D");
    b_mixed_ = palloc(B * hidden, "cb_g_b_mixed");
    b_mixer_out_ = palloc(B * hidden, "cb_g_b_mixer_out");
    b_inject_a_ = palloc(B * streams, "cb_g_b_inject_a");
    b_xb_ = palloc(B * hidden, "cb_g_b_xb");
    b_inject_f_ = palloc(B * streams, "cb_g_b_inject_f");
    b_out_ = palloc(B * hidden, "cb_g_b_out");
    b_xn_ = palloc(B * width, "cb_g_b_xn");
    b_lo_ = palloc(B * lowrank, "cb_g_b_lo");
    batch_ready_ = true;

    dr_prod_ = palloc(kprod, "cb_g_dr_prod");
    dr_err_ = static_cast<std::int32_t*>(ge.ppool.alloc(sizeof(std::int32_t), "cb_g_dr_err"));
    ge.d_dr_err = dr_err_;
    ge.d_positions =
        static_cast<std::int32_t*>(ge.ppool.alloc(kMaxTpSlots * sizeof(std::int32_t), "cb_g_pos"));
    ge.d_emb_row_raw = ge.ppool.alloc(emb_rb, "cb_g_emb_raw");
    ge.d_emb_partial = palloc(hidden, "cb_g_emb_partial");

    ge.ensure_h_pairs(loc_pairs_n * tp_sz);
    if (want.full_logits) {
      const std::size_t max_row =
          ((static_cast<std::size_t>(g_.vocab) + tp_sz - 1u) / tp_sz) * tp_sz;
      ge.ensure_h_logits(B * std::max<std::size_t>(g_.vocab, max_row));
    }

    // 预加载全部层权重 + final HC + lm_head 到 tp_weight_cache
    const std::size_t fb_before = gpu_tp_weight_cache_info().fallbacks;
    preload_graph_weights();
    const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
    const float* nm_fin =
        load_f32_vec(final_norm_name, width, *ppool_ptr_, "output_hc_norm.weight", true);
    const std::string up_name = final_hc_name(final_norm_name, "up");
    const std::string down_name = final_hc_name(final_norm_name, "down");
    HostFull hu_fin;
    const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                             host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
    DevWeight up_w =
        load_full(up_name, width, lowrank, *ppool_ptr_, "output_hc_up.weight", !want_fin_q8);
    DevWeight down_w =
        load_full(down_name, lowrank, width, *ppool_ptr_, "output_hc_down.weight", !want_fin_q8);
    const bool use_fin_q8 = want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 &&
                            down_w.raw != nullptr && down_w.dtype == DType::Q8_0;
    const float* up_f32 =
        use_fin_q8 ? nullptr : ensure_f32(up_w, *ppool_ptr_, "output_hc_up.weight");
    const float* down_f32 =
        use_fin_q8 ? nullptr : ensure_f32(down_w, *ppool_ptr_, "output_hc_down.weight");
    const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
    const WInfo lm = get_weight(lm_name, g_.vocab, hidden, *ppool_ptr_, "lm_head");
    const GpuTpWeightCacheInfo wci_after = gpu_tp_weight_cache_info();
    if (wci_after.fallbacks > fb_before) {
      restore();
      return false;
    }
    want.weight_evictions = wci_after.evictions;

    ck(cudaStreamSynchronize(0), "cb_g pre-capture sync0");
    ck(cudaStreamSynchronize(stream_), "cb_g pre-capture sync");

    // 收集 PLE 分段边界
    ge.ple_layers.clear();
    if (any_ple_active) {
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        bool has_l = false;
        for (std::size_t b = 0; b < B; ++b) {
          if (ples[b]->active() && ples[b]->has_layer(l)) {
            has_l = true;
            break;
          }
        }
        if (has_l) ge.ple_layers.push_back(l);
      }
    }

    std::vector<std::pair<std::uint32_t, std::uint32_t>> segs;
    std::uint32_t cur_s = 0;
    for (std::uint32_t pl : ge.ple_layers) {
      segs.push_back({cur_s, pl});
      cur_s = pl;
    }
    segs.push_back({cur_s, g_.n_layers});

    const float hc_off = parse_hc_offset();
    const long long mtok = static_cast<long long>(B);
    bool capturing = false;
    try {
      for (std::size_t si = 0; si < segs.size(); ++si) {
        const std::uint32_t l0 = segs[si].first;
        const std::uint32_t l1 = segs[si].second;
        const bool is_last = (si + 1 == segs.size());
        if (l0 == l1 && !is_last) {
          ge.seg_execs.push_back(nullptr);
          continue;
        }
        ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "cb_g begin capture");
        capturing = true;
        if (si == 0) {
          ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), stream_), "cb_g dr_err clear");
        }
        for (std::uint32_t l = l0; l < l1; ++l) {
          cur_layer_ = l;
          cur_full_ = g_.layer_full[l];
          lpool_ptr_->reset();
          sd_ = StateDev{};
          gdn_ = GdnW{};
          full_ = FullW{};
          moe_ = MoeW{};

          const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
          const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width,
                                           *lpool_ptr_, "hc_attn_norm.weight", true);
          const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width,
                                           *lpool_ptr_, "hc_ffn_norm.weight", true);
          const std::string hc_up_names[2] = {layer_hc_name(prefix, "attn", "up"),
                                              layer_hc_name(prefix, "ffn", "up")};
          const std::string hc_di_names[2] = {layer_hc_name(prefix, "attn", "down_inject"),
                                              layer_hc_name(prefix, "ffn", "down_inject")};
          const char* const hc_up_what[2] = {"hc_attn_up.weight", "hc_ffn_up.weight"};
          const char* const hc_di_what[2] = {"hc_attn_down_inject.weight",
                                             "hc_ffn_down_inject.weight"};
          const float* hc_up_f32[2] = {nullptr, nullptr};
          const float* hc_di_f32[2] = {nullptr, nullptr};
          const float* hc_inj_f32[2] = {nullptr, nullptr};
          const void* hc_up_q8[2] = {nullptr, nullptr};
          const void* hc_di_q8[2] = {nullptr, nullptr};
          const void* hc_inj_q8[2] = {nullptr, nullptr};
          for (int side = 0; side < 2; ++side) {
            const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
            HostFull hu;
            const bool want_q8 =
                q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
            DevWeight upw = load_full(hc_up_names[side], width, lowrank, *lpool_ptr_,
                                      hc_up_what[side], !want_q8);
            DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, *lpool_ptr_,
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
              hc_up_f32[side] = ensure_f32(upw, *lpool_ptr_, hc_up_what[side]);
              hc_di_f32[side] = ensure_f32(diw, *lpool_ptr_, hc_di_what[side]);
              hc_inj_f32[side] = hc_di_f32[side] + static_cast<std::size_t>(lowrank) * width;
            }
          }

          load_mixer(l, cur_full_, prefix);
          load_moe(l);

          if (hc_up_q8[0] != nullptr) {
            kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                          streams, hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_,
                                          b_xn_, b_lo_, b_inject_a_, stream_);
          } else {
            prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                   streams, hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_, b_xn_,
                                   b_lo_, b_inject_a_, stream_);
          }

          if (cur_full_) {
            FullW& w = full_;
            const std::uint32_t hd = g_.head_dim;
            const std::uint32_t heads = w.heads_local;
            const std::uint32_t kv_heads = w.kv_heads_local;
            const long long qdim = static_cast<long long>(heads) * hd;
            const long long kv_stride = static_cast<long long>(w.kv_local_dim);
            const long long idx_heads = g_.idx_heads;
            const long long idx_dim = g_.idx_dim;
            const long long idx_stride = idx_heads * idx_dim;

            float* qgate = lalloc(B * static_cast<std::size_t>(2 * qdim), "cb_g_full_qgate");
            float* q_buf = lalloc(B * static_cast<std::size_t>(qdim), "cb_g_full_q_buf");
            float* gate_buf = lalloc(B * static_cast<std::size_t>(qdim), "cb_g_full_gate_buf");
            float* k_b = lalloc(B * static_cast<std::size_t>(kv_stride), "cb_g_full_k_b");
            float* v_b = lalloc(B * static_cast<std::size_t>(kv_stride), "cb_g_full_v_b");
            float* y_b = lalloc(B * static_cast<std::size_t>(qdim), "cb_g_full_y_b");
            float* idx_q_b = nullptr;
            float* idx_k_b = nullptr;

            gemv_multi_dev(w.attn_q, b_mixed_, mtok, qgate, stream_);
            gemv_multi_dev(w.attn_k, b_mixed_, mtok, k_b, stream_);
            gemv_multi_dev(w.attn_v, b_mixed_, mtok, v_b, stream_);
            prefill::rmsnorm_batch(k_b, kv_stride, w.k_norm, kv_heads, hd, g_.eps, mtok, k_b,
                                   kv_stride, stream_);
            prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd,
                                              mtok, stream_);
            prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, mtok, q_buf, qdim,
                                   stream_);

            if (g_.indexer) {
              idx_q_b = lalloc(B * static_cast<std::size_t>(idx_stride), "cb_g_full_idx_q");
              idx_k_b = lalloc(B * static_cast<std::size_t>(idx_dim), "cb_g_full_idx_k");
              gemv_multi_dev(w.idx_q, b_mixed_, mtok, idx_q_b, stream_);
              gemv_multi_dev(w.idx_k, b_mixed_, mtok, idx_k_b, stream_);
              prefill::rmsnorm_batch(idx_q_b, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps,
                                     mtok, idx_q_b, idx_stride, stream_);
              prefill::rmsnorm_batch(idx_k_b, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, mtok,
                                     idx_k_b, idx_dim, stream_);
            }

            const std::uint64_t rep_dim = static_cast<std::uint64_t>(heads) * hd;
            const std::uint64_t total_kv = std::max(rep_dim, w.kv_local_dim);
            const unsigned int kv_blocks = static_cast<unsigned int>((total_kv + 255u) / 256u);

            for (std::size_t b = 0; b < B; ++b) {
              const TpStateCache& sc_b = tp_state_cache_for(slot_ids[b]);
              const TpStateLayerDev& slot = sc_b.layers[l];
              const std::int32_t* bt_b = sc_b.kv_paged ? sc_b.d_block_table : nullptr;
              const std::uint32_t bs_b = sc_b.kv_paged ? sc_b.page_block_size : 0u;
              const std::int32_t* d_pos_b = ge.d_positions + b;
              float* kb_row = k_b + b * static_cast<std::size_t>(kv_stride);
              float* vb_row = v_b + b * static_cast<std::size_t>(kv_stride);
              float* qb_row = q_buf + b * static_cast<std::size_t>(qdim);
              float* gb_row = gate_buf + b * static_cast<std::size_t>(qdim);
              float* yb_row = y_b + b * static_cast<std::size_t>(qdim);

              kernels::gpu_rope_partial_neox_dpos(nullptr, kb_row, 0, kv_heads, hd, g_.rotary_dim,
                                                  g_.rope_theta, d_pos_b, stream_);
              kernels::gpu_rope_partial_neox_dpos(qb_row, nullptr, heads, 0, hd, g_.rotary_dim,
                                                  g_.rope_theta, d_pos_b, stream_);
              if (slot.keys_f16 != nullptr) {
                const unsigned int kf_blocks =
                    static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
                scatter_kv_f16_dpos_kernel<<<kf_blocks, 256, 0, stream_>>>(
                    kb_row, vb_row, slot.keys_f16, slot.values_f16, d_pos_b,
                    static_cast<int>(w.kv_local_dim), bt_b, static_cast<int>(bs_b));
                ck(cudaGetLastError(), "cb_g scatter_kv_f16_dpos");
              } else {
                scatter_expand_kv_dpos_kernel<<<kv_blocks, 256, 0, stream_>>>(
                    kb_row, vb_row, slot.keys, slot.values, slot.rep_keys, slot.rep_values, d_pos_b,
                    static_cast<int>(heads), static_cast<int>(hd), static_cast<int>(w.kv_local_dim),
                    static_cast<int>(w.gqa), static_cast<int>(w.q_head_base),
                    static_cast<int>(w.kv_head_base));
                ck(cudaGetLastError(), "cb_g scatter_expand_kv_dpos");
              }

              const unsigned char* dmask = nullptr;
              if (g_.indexer) {
                float* iq_row = idx_q_b + b * static_cast<std::size_t>(idx_stride);
                float* ik_row = idx_k_b + b * static_cast<std::size_t>(idx_dim);
                kernels::gpu_rope_partial_neox_dpos(
                    iq_row, nullptr, static_cast<std::uint32_t>(idx_heads), 0,
                    static_cast<std::uint32_t>(idx_dim), static_cast<std::uint32_t>(idx_dim),
                    g_.rope_theta, d_pos_b, stream_);
                kernels::gpu_rope_partial_neox_dpos(
                    nullptr, ik_row, 0, 1, static_cast<std::uint32_t>(idx_dim),
                    static_cast<std::uint32_t>(idx_dim), g_.rope_theta, d_pos_b, stream_);
                const unsigned int idx_blocks =
                    static_cast<unsigned int>((static_cast<std::uint64_t>(idx_dim) + 255u) / 256u);
                scatter_vec_dpos_kernel<<<idx_blocks, 256, 0, stream_>>>(
                    ik_row, slot.indexer, d_pos_b, static_cast<int>(idx_dim));
                ck(cudaGetLastError(), "cb_g scatter_vec_dpos");
                if ((want.qsa_active_mask & (1u << b)) != 0u) {
                  const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
                  kernels::gpu_qsa_select_blocks_dpos(iq_row, slot.indexer, d_pos_b,
                                                      w.qsa_nblocks_max, g_.idx_heads, g_.idx_dim,
                                                      compress, g_.idx_budget_blocks, w.qsa_scores,
                                                      w.qsa_picked, w.qsa_count, stream_);
                  kernels::gpu_qsa_expand_mask_dpos(w.qsa_picked, compress, d_pos_b,
                                                    want.cap_pos[b], w.pos_mask, stream_);
                  dmask = w.pos_mask;
                }
              }

              const bool attn_fast_b = (want.attn_fast_mask & (1u << b)) != 0u;
              if (slot.keys_f16 != nullptr) {
                kernels::gpu_full_attn_kv_f16_dpos(qb_row, slot.keys_f16, slot.values_f16, d_pos_b,
                                                   heads, kv_heads, hd, w.attn_out, gb_row, yb_row,
                                                   dmask, stream_, w.gqa, w.q_head_base,
                                                   w.kv_head_base, bt_b, bs_b);
              } else {
                kernels::gpu_full_attn_dpos(qb_row, slot.rep_keys, slot.rep_values, d_pos_b, heads,
                                            heads, hd, w.attn_out, gb_row, yb_row, dmask,
                                            attn_fast_b, stream_);
              }
            }

            if (w.attn_o_split) {
              const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
              if (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
                gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_, stream_);
              } else {
                for (std::size_t b = 0; b < B; ++b) {
                  gemv_dev(w.attn_o, y_b + b * static_cast<std::size_t>(qdim) + offset,
                           b_mixer_out_ + b * static_cast<std::size_t>(hidden), stream_);
                }
              }
              allreduce_batch(b_mixer_out_, B * static_cast<std::size_t>(hidden));
            } else {
              if (w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
                gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_, stream_);
              } else {
                for (std::size_t b = 0; b < B; ++b) {
                  gemv_dev(w.attn_o, y_b + b * static_cast<std::size_t>(qdim),
                           b_mixer_out_ + b * static_cast<std::size_t>(hidden), stream_);
                }
              }
            }
          } else {
            GdnW& w = gdn_;
            const std::uint32_t kd = gdn_kd_local_;
            const std::uint32_t vd = gdn_vd_local_;
            const std::uint32_t conv_ch = gdn_conv_ch_local_;
            const std::uint32_t K = g_.conv_k;
            const std::uint32_t v_heads = gdn_v_heads_local_;
            const std::uint32_t k_heads = gdn_k_heads_local_;
            const std::uint32_t hd_k = g_.gdn_hd_k;
            const std::uint32_t hd_v = g_.gdn_hd_v;
            const long long qkvz_rows = 2ll * kd + 2ll * vd;
            const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
            float* qkvz = lalloc(B * static_cast<std::size_t>(qkvz_rows), "cb_g_gdn_qkvz");
            float* ba = lalloc(B * 2ull * v_heads, "cb_g_gdn_ba");
            float* alpha = lalloc(B * static_cast<std::size_t>(v_heads), "cb_g_gdn_alpha");
            float* beta = lalloc(B * static_cast<std::size_t>(v_heads), "cb_g_gdn_beta");
            float* conv_out = lalloc(B * static_cast<std::size_t>(conv_ch), "cb_g_gdn_conv_out");
            float* head_out = lalloc(B * static_cast<std::size_t>(hv_stride), "cb_g_gdn_head_out");
            float* gated = lalloc(B * static_cast<std::size_t>(vd), "cb_g_gdn_gated");

            gemv_multi_dev(w.qkvz, b_mixed_, mtok, qkvz, stream_);
            gemv_multi_dev(w.beta_alpha, b_mixed_, mtok, ba, stream_);
            prefill::gdn_gate_batch(ba, w.a_log, w.dt_bias, v_heads, mtok, alpha, beta, stream_);
            const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));

            for (std::size_t b = 0; b < B; ++b) {
              const TpStateLayerDev& slot = tp_state_cache_for(slot_ids[b]).layers[l];
              const float* qkvz_b = qkvz + b * static_cast<std::size_t>(qkvz_rows);
              float* co_b = conv_out + b * static_cast<std::size_t>(conv_ch);
              glue::gdn_conv1d_silu(qkvz_b, slot.conv, w.conv_w, w.conv_b, conv_ch, K, co_b,
                                    stream_);
              glue::gdn_hist_shift(slot.conv, qkvz_b, conv_ch, K, stream_);
              kernels::gpu_l2norm_scaled(co_b, k_heads, hd_k, 1.0e-6f, qk_scale, stream_);
              kernels::gpu_l2norm_scaled(co_b + kd, k_heads, hd_k, 1.0e-6f, 1.0f, stream_);
              kernels::gpu_gdn_state_step_grouped(
                  co_b, co_b + kd, co_b + 2 * kd, alpha + b * static_cast<std::size_t>(v_heads),
                  beta + b * static_cast<std::size_t>(v_heads), slot.ssm, v_heads, k_heads, hd_v,
                  hd_k, head_out + b * static_cast<std::size_t>(hv_stride), stream_);
            }

            prefill::gdn_out_norm_batch(head_out, hv_stride, qkvz, 2ll * kd + vd, qkvz_rows,
                                        w.ssm_norm, v_heads, hd_v, g_.eps, mtok, gated, vd,
                                        stream_);
            gemv_multi_dev(w.ssm_out, gated, mtok, b_mixer_out_, stream_);
            if (gdn_shard_) {
              allreduce_batch(b_mixer_out_, B * static_cast<std::size_t>(hidden));
            }
          }

          prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden, mtok,
                                  stream_);
          if (hc_up_q8[1] != nullptr) {
            kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                          streams, hidden, lowrank, hc_off, g_.eps, mtok, b_xb_,
                                          b_xn_, b_lo_, b_inject_f_, stream_);
          } else {
            prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                   streams, hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_,
                                   b_lo_, b_inject_f_, stream_);
          }
          moe_batch_step(b_xb_, b_out_);
          prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, streams, hidden, mtok, stream_);
        }

        if (is_last) {
          lpool_ptr_->reset();
          float* d_finals = lalloc(B * static_cast<std::size_t>(hidden), "cb_g_finals");
          for (std::size_t b = 0; b < B; ++b) {
            float* dst = d_finals + b * static_cast<std::size_t>(hidden);
            if (use_fin_q8) {
              kernels::gpu_hc_read_q8_with_scratch(stacks_[b], nm_fin, up_w.raw, down_w.raw,
                                                   nullptr, streams, hidden, lowrank, hc_off,
                                                   g_.eps, dst, xn_, lo_, nullptr, stream_);
            } else {
              kernels::gpu_hc_read_with_scratch(stacks_[b], nm_fin, up_f32, down_f32, nullptr,
                                                streams, hidden, lowrank, hc_off, g_.eps, dst, xn_,
                                                lo_, gate_, nullptr, stream_);
            }
          }
          const std::uint64_t nloc = lm.local_rows;
          float* d_local_all = lalloc(B * static_cast<std::size_t>(nloc), "cb_g_lm_local");
          gemv_multi_dev(lm.w, d_finals, mtok, d_local_all, stream_);
          if (want.full_logits) {
            const std::size_t loc_logits_n = B * static_cast<std::size_t>(nloc);
            ge.logits_nloc = static_cast<std::size_t>(nloc);
            ge.logits_row_split = (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1);
            if (ge.logits_row_split) {
              float* d_whole_all = lalloc(loc_logits_n * tp_sz, "cb_g_lm_whole");
              DeviceBuffer lb(d_local_all, loc_logits_n * sizeof(float), rt_dev);
              DeviceBuffer wb(d_whole_all, loc_logits_n * tp_sz * sizeof(float), rt_dev);
              parallel::tp_allgather_rows(rt_, lb, wb);
              ck(cudaMemcpyAsync(ge.h_logits, d_whole_all, loc_logits_n * tp_sz * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cb_g logits D2H");
            } else {
              ck(cudaMemcpyAsync(ge.h_logits, d_local_all, loc_logits_n * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cb_g logits D2H single");
            }
          } else {
            float* d_pair_local = lalloc(loc_pairs_n, "cb_g_pair_loc");
            for (std::size_t b = 0; b < B; ++b) {
              k_local_topk_f32<<<1, 256, 0, stream_>>>(
                  d_local_all + b * static_cast<std::size_t>(nloc), static_cast<std::uint32_t>(nloc),
                  static_cast<std::uint32_t>(lm.rows_begin), 1, static_cast<int>(kPairFloats),
                  d_pair_local + b * kPairFloats);
            }
            ck(cudaGetLastError(), "cb_g lm_head topk");
            if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
              float* d_pair_whole = lalloc(loc_pairs_n * tp_sz, "cb_g_pair_all");
              DeviceBuffer lb(d_pair_local, loc_pairs_n * sizeof(float), rt_dev);
              DeviceBuffer wb(d_pair_whole, loc_pairs_n * tp_sz * sizeof(float), rt_dev);
              parallel::tp_allgather_rows(rt_, lb, wb);
              ck(cudaMemcpyAsync(ge.h_pairs, d_pair_whole, loc_pairs_n * tp_sz * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cb_g pair D2H");
            } else {
              ck(cudaMemcpyAsync(ge.h_pairs, d_pair_local, loc_pairs_n * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cb_g pair D2H single");
            }
          }
          ck(cudaMemcpyAsync(ge.h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                             stream_),
             "cb_g dr_err D2H");
        }

        cudaGraph_t graph = nullptr;
        ck(cudaStreamEndCapture(stream_, &graph), "cb_g end capture");
        capturing = false;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        ck(ie, "cb_g graph instantiate");
        ge.seg_execs.push_back(exec);
      }
      ge.key = want;
      ge.valid = true;
      ++ge.captures;
    } catch (...) {
      if (capturing) {
        cudaGraph_t g_drop = nullptr;
        if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
          cudaGraphDestroy(g_drop);
        }
      }
      ge.clear_execs();
      restore();
      return false;
    }
  } else {
    ++ge.hits;
  }

  // ---- Replay path（零 cudaMalloc、零权重锁、仅 1~2 次 cudaGraphLaunch）----
  for (std::size_t b = 0; b < B; ++b) {
    ge.h_positions[b] = static_cast<std::int32_t>(positions[b]);
  }
  ck(cudaMemcpyAsync(ge.d_positions, ge.h_positions, B * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice, stream_),
     "cb_g d_positions H2D");
  for (std::size_t b = 0; b < B; ++b) {
    init_embedding_decode(ge.d_emb_row_raw, ge.d_emb_partial, ge.d_stacks[b], static_cast<int>(b));
  }

  if (ge.ple_layers.empty()) {
    ck(cudaGraphLaunch(ge.seg_execs[0], stream_), "cb_g launch");
  } else {
    for (std::size_t si = 0; si < ge.seg_execs.size(); ++si) {
      if (si > 0) {
        const std::uint32_t pl = ge.ple_layers[si - 1];
        ck(cudaEventRecord(ge.ev_to_ple, stream_), "cb_g ev_to_ple");
        ck(cudaStreamWaitEvent(0, ge.ev_to_ple, 0), "cb_g wait_to_ple");
        for (std::size_t b = 0; b < B; ++b) {
          if (ple_env && ples[b]->active() && ples[b]->has_layer(pl)) {
            ples[b]->prepare_layer_tokens(pl, &tokens_[b], 1);
            ples[b]->inject_token_prepared(pl, 0, ge.d_stacks[b]);
          }
        }
        ck(cudaEventRecord(ge.ev_from_ple, 0), "cb_g ev_from_ple");
        ck(cudaStreamWaitEvent(stream_, ge.ev_from_ple, 0), "cb_g wait_from_ple");
      }
      if (ge.seg_execs[si] != nullptr) {
        ck(cudaGraphLaunch(ge.seg_execs[si], stream_), "cb_g launch seg");
      }
    }
  }
  ck(cudaStreamSynchronize(stream_), "cb_g replay sync");

  if (*ge.h_err != 0) {
    restore();
    throw Error(Error::Code::InvalidArgument,
                "gpu_model tp cb_batch_graph: devroute expert id out of range");
  }

  if (want.full_logits) {
    out_logits->resize(B);
    const std::size_t nloc = ge.logits_nloc;
    for (std::size_t b = 0; b < B; ++b) {
      (*out_logits)[b].resize(g_.vocab);
      if (ge.logits_row_split) {
        for (std::size_t r = 0; r < tp_sz; ++r) {
          const std::size_t dst_off = r * nloc;
          if (dst_off >= static_cast<std::size_t>(g_.vocab)) break;
          const std::size_t copy_n =
              std::min<std::size_t>(nloc, static_cast<std::size_t>(g_.vocab) - dst_off);
          std::memcpy((*out_logits)[b].data() + dst_off,
                      ge.h_logits + (r * B + b) * nloc, copy_n * sizeof(float));
        }
      } else {
        std::memcpy((*out_logits)[b].data(), ge.h_logits + b * nloc,
                    static_cast<std::size_t>(g_.vocab) * sizeof(float));
      }
    }
    if (out_tokens != nullptr) {
      out_tokens->assign(B, 0);
      for (std::size_t b = 0; b < B; ++b) {
        const auto& lv = (*out_logits)[b];
        int best_id = 0;
        float best_v = lv.empty() ? -1.0e30f : lv[0];
        for (std::size_t v = 1; v < lv.size(); ++v) {
          if (lv[v] > best_v) {
            best_v = lv[v];
            best_id = static_cast<int>(v);
          }
        }
        (*out_tokens)[b] = best_id;
      }
    }
  } else if (out_tokens != nullptr) {
    out_tokens->assign(B, 0);
    const bool row_split = (tp_sz > 1);
    if (row_split) {
      for (std::size_t b = 0; b < B; ++b) {
        float best_v = -1.0e30f;
        std::uint32_t best_id = 0xFFFFFFFFu;
        for (std::size_t r = 0; r < tp_sz; ++r) {
          const float* base = ge.h_pairs + (r * B + b) * kPairFloats;
          const float v = base[0];
          std::uint32_t gid = 0xFFFFFFFFu;
          std::memcpy(&gid, &base[1], sizeof(std::uint32_t));
          if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
              (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
            best_v = v;
            best_id = gid;
          }
        }
        (*out_tokens)[b] = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
      }
    } else {
      for (std::size_t b = 0; b < B; ++b) {
        std::uint32_t gid = 0;
        std::memcpy(&gid, &ge.h_pairs[b * kPairFloats + 1], sizeof(std::uint32_t));
        (*out_tokens)[b] = static_cast<int>(gid);
      }
    }
  }

  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    TpStateCache& sc = tp_state_cache_for(sid);
    sc.cached_position = positions[b] + 1u;
    if (ple_env && ples[b]->active()) {
      ples[b]->commit_to_state(slot_states[sid]);
    }
    slot_states[sid].position = positions[b] + 1u;
  }

  restore();
  return true;
}

bool TpFastForward::run_decode_batch(const std::vector<int>& slot_ids,
                                     const std::vector<std::uint32_t>& positions,
                                     std::vector<GpuModelState>& slot_states,
                                     std::vector<int>* out_tokens,
                                     std::vector<std::vector<float>>* out_logits) {
  const std::size_t B = tokens_.size();
  if (!g_.hc || B < 2 || B > static_cast<std::size_t>(kMaxTpSlots) ||
      slot_ids.size() != B || positions.size() != B) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;

  // 1) 初始化公共元数据（与 run() 保持一致）
  ntok_ = B;
  pos_base_ = 0;
  max_pos_ = 0;
  for (std::size_t b = 0; b < B; ++b) {
    max_pos_ = std::max(max_pos_, positions[b] + 1u);
  }
  progress_ = false;
  stats_ = std::getenv("PT10_GPU_STATS") != nullptr;
  moe_batch_enabled_ = true;
  {
    const char* e = std::getenv("PT10_TC_GEMM");
    g_tp_tc_on = (e != nullptr && e[0] == '1' && e[1] == '\0');
    const char* md = std::getenv("PT10_TC_GEMM_MODE");
    g_tp_tc_dual = !(md != nullptr && std::strcmp(md, "single") == 0);
  }
  {
    TpWeightCache& wc = tp_weight_cache();
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    epoch_ = ++wc.epoch;
  }
  {
    expert_budget_ = tp_expert_cache_budget_bytes();
    expert_dev_ = dev;
    TpExpertCache& ec = tp_expert_cache();
    std::lock_guard<std::recursive_mutex> lk(ec.mu);
    expert_epoch_ = ++ec.epoch;
  }
  full_layout_ = FullLayout{};
  bool plan_conflict = false;
  bool layout_seen = false;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (!g_.layer_full[l]) continue;
    FullLayout pl = compute_full_layout(l);
    if (!layout_seen) {
      full_layout_ = pl;
      layout_seen = true;
    } else if (pl.heads_local != full_layout_.heads_local ||
               pl.kv_heads_local != full_layout_.kv_heads_local ||
               pl.q_head_base != full_layout_.q_head_base ||
               pl.kv_head_base != full_layout_.kv_head_base ||
               pl.kv_local_dim != full_layout_.kv_local_dim || pl.gqa != full_layout_.gqa) {
      plan_conflict = true;
    }
  }
  if (plan_conflict || !layout_seen) return false;

  // 2) 检查所有槽位是否已处于 resident 命中态且容量足够（任一不满足则返回 false 回退逐槽）
  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    if (sid < 0 || sid >= kMaxTpSlots || static_cast<std::size_t>(sid) >= slot_states.size()) {
      return false;
    }
    TpStateCache& sc = tp_state_cache_for(sid);
    if (sc.valid && sc.resident_owned && sc.resident_owner == &slot_states[sid] &&
        sc.device == dev && sc.cached_position == positions[b] && sc.kv_paged) {
      if (sc.cap_pos < positions[b] + 1u) {
        if (!tp_paged_kv_ensure_blocks(sc, positions[b] + 1u, dev)) return false;
      }
      if (g_.indexer && sc.idx_cap_pos < positions[b] + 1u) {
        tp_paged_kv_ensure_indexer(sc, positions[b] + 1u, true);
      }
    }
    if (!sc.valid || !sc.resident_owned || sc.resident_owner != &slot_states[sid] ||
        sc.device != dev || sc.cached_position != positions[b] ||
        sc.cap_pos < positions[b] + 1u || sc.layers.size() != g_.n_layers ||
        sc.kv_local_dim != full_layout_.kv_local_dim ||
        sc.rep_dim != static_cast<std::uint32_t>(full_layout_.heads_local * g_.head_dim)) {
      return false;
    }
  }

  // 3) 配置 HC Q8 / GDN shard / dev_route / 每槽 PLE，优先尝试分段 CUDA Graph（零分配/零锁）
  {
    const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
    hc_q8_direct_ = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
  }
  gdn_shard_ = false;
  gdn_k_heads_local_ = g_.gdn_k_heads;
  gdn_k_head_base_ = 0;
  gdn_v_heads_local_ = g_.gdn_v_heads;
  gdn_v_head_base_ = 0;
  gdn_kd_local_ = g_.kd;
  gdn_vd_local_ = g_.vd;
  gdn_conv_ch_local_ = g_.conv_ch;
  {
    const char* gs = std::getenv("PT10_GPU_TP_GDN_SHARD");
    const std::uint32_t tp_n = tp_.tp();
    const std::uint32_t rank = tp_.tp_rank();
    if (gs != nullptr && std::strcmp(gs, "1") == 0 && tp_n > 1 && g_.gdn_k_heads > 0 &&
        g_.gdn_v_heads > 0 && (g_.gdn_k_heads % tp_n) == 0 && (g_.gdn_v_heads % tp_n) == 0 &&
        g_.gdn_v_heads >= g_.gdn_k_heads && (g_.gdn_v_heads % g_.gdn_k_heads) == 0) {
      const std::uint32_t kh_l = g_.gdn_k_heads / tp_n;
      const std::uint32_t vh_l = g_.gdn_v_heads / tp_n;
      const std::uint32_t vd_l = vh_l * g_.gdn_hd_v;
      const std::uint64_t v_off = static_cast<std::uint64_t>(rank * vh_l) * g_.gdn_hd_v;
      bool block_ok = true;
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) continue;
        HostFull hf;
        if (host_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hf)) {
          if (is_quant_gemv_dtype(hf.dtype)) {
            const std::int64_t be = kernels::gemv_block_elements(hf.dtype);
            if (be <= 0 || (vd_l % static_cast<std::uint32_t>(be)) != 0 ||
                (v_off % static_cast<std::uint64_t>(be)) != 0) {
              block_ok = false;
            }
          }
        }
        break;
      }
      if (block_ok) {
        gdn_shard_ = true;
        gdn_k_heads_local_ = kh_l;
        gdn_k_head_base_ = rank * kh_l;
        gdn_v_heads_local_ = vh_l;
        gdn_v_head_base_ = rank * vh_l;
        gdn_kd_local_ = kh_l * g_.gdn_hd_k;
        gdn_vd_local_ = vd_l;
        gdn_conv_ch_local_ = 2 * gdn_kd_local_ + gdn_vd_local_;
      }
    }
  }

  dev_route_ = false;
  dr_prod_ = nullptr;
  dr_err_ = nullptr;
  {
    const char* dr = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (dr != nullptr && std::strcmp(dr, "1") == 0 && dev_route_prepare()) {
      dev_route_ = true;
    }
  }

  std::vector<std::unique_ptr<GpuPleRuntime>> ples;
  const bool ple_env = gpu_ple_env_enabled();
  if (ple_env) {
    ples.reserve(B);
    for (std::size_t b = 0; b < B; ++b) {
      ples.push_back(std::make_unique<GpuPleRuntime>());
      ples.back()->begin(g_, p_, w_, slot_states[slot_ids[b]], positions[b]);
    }
  }

  if (try_run_decode_batch_graph(slot_ids, positions, slot_states, ples, ple_env, out_tokens,
                                 out_logits)) {
    return true;
  }

  // Eager 路径：按需分配临时 ppool 缓冲
  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t hcw = g_.hc_width;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  mixed_ = palloc(hidden, "cb_mixed");
  mixer_out_ = palloc(hidden, "cb_mixer_out");
  ffn_out_ = palloc(hidden, "cb_ffn_out");
  inject_ = palloc(streams, "cb_inject");
  xn_ = palloc(hcw, "cb_hc_xn");
  lo_ = palloc(lowrank, "cb_hc_lo");
  gate_ = palloc(hcw, "cb_hc_gate");
  final_ = palloc(hidden, "cb_final");
  stacks_.resize(B);
  for (std::size_t b = 0; b < B; ++b) {
    stacks_[b] = palloc(hcw, "cb_stack");
  }
  if (dev_route_) {
    const std::size_t kprod = B * static_cast<std::size_t>(p_.moe.experts_per_token) *
                              static_cast<std::size_t>(p_.moe.intermediate);
    dr_prod_ = palloc(kprod, "cb_devroute_prod");
    dr_err_ = static_cast<std::int32_t*>(ppool_.alloc(sizeof(std::int32_t), "cb_devroute_err"));
    ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "cb devroute err clear");
  }

  // 4) 批量 Embedding + 批量缓冲初始化
  init_embedding();
  ensure_batch_buffers();
  const float hc_off = parse_hc_offset();
  const long long mtok = static_cast<long long>(B);

  // 5) 逐层共享权重前向（每层权重仅读 1 次，所有 B 个槽位共享计算与通信）
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    cur_layer_ = l;
    cur_full_ = g_.layer_full[l];
    lpool_.reset();
    sd_ = StateDev{};
    gdn_ = GdnW{};
    full_ = FullW{};
    moe_ = MoeW{};

    const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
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
      HostFull hu;
      const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
      DevWeight upw = load_full(hc_up_names[side], width, lowrank, lpool_, hc_up_what[side],
                                !want_q8);
      DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, lpool_,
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

    load_mixer(l, cur_full_, prefix);
    if (!g_.layer_moe[l]) {
      throw Error(Error::Code::Contract, "gpu_model tp cb_batch: dense FFN not wired",
                  "layer=" + std::to_string(l));
    }
    load_moe(l);

    // 逐槽 PLE 注入（各自独立的 N-gram 上下文）
    if (ple_env) {
      for (std::size_t b = 0; b < B; ++b) {
        if (ples[b]->active() && ples[b]->has_layer(l)) {
          ples[b]->prepare_layer_tokens(l, &tokens_[b], 1);
          ples[b]->inject_token_prepared(l, 0, stacks_[b]);
        }
      }
    }

    // 批量 HC read (attn)
    if (hc_up_q8[0] != nullptr) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                    streams, hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_,
                                    b_xn_, b_lo_, b_inject_a_, nullptr);
    } else {
      prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0], streams,
                             hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_, b_xn_, b_lo_,
                             b_inject_a_, nullptr);
    }

    // Mixer：投影批量化 + 状态逐槽隔离 + 通信合并为单次 allreduce_batch
    if (cur_full_) {
      FullW& w = full_;
      const std::uint32_t hd = g_.head_dim;
      const std::uint32_t heads = w.heads_local;
      const std::uint32_t kv_heads = w.kv_heads_local;
      const long long qdim = static_cast<long long>(heads) * hd;
      const long long kv_stride = static_cast<long long>(w.kv_local_dim);
      const long long idx_heads = g_.idx_heads;
      const long long idx_dim = g_.idx_dim;
      const long long idx_stride = idx_heads * idx_dim;

      float* qgate = lalloc(B * static_cast<std::size_t>(2 * qdim), "cb_full_qgate");
      float* q_buf = lalloc(B * static_cast<std::size_t>(qdim), "cb_full_q_buf");
      float* gate_buf = lalloc(B * static_cast<std::size_t>(qdim), "cb_full_gate_buf");
      float* k_b = lalloc(B * static_cast<std::size_t>(kv_stride), "cb_full_k_b");
      float* v_b = lalloc(B * static_cast<std::size_t>(kv_stride), "cb_full_v_b");
      float* y_b = lalloc(B * static_cast<std::size_t>(qdim), "cb_full_y_b");
      float* idx_q_b = nullptr;
      float* idx_k_b = nullptr;

      gemv_multi_dev(w.attn_q, b_mixed_, mtok, qgate);
      gemv_multi_dev(w.attn_k, b_mixed_, mtok, k_b);
      gemv_multi_dev(w.attn_v, b_mixed_, mtok, v_b);
      prefill::rmsnorm_batch(k_b, kv_stride, w.k_norm, kv_heads, hd, g_.eps, mtok, k_b, kv_stride,
                             nullptr);
      prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd, mtok,
                                        nullptr);
      prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, mtok, q_buf, qdim, nullptr);

      if (g_.indexer) {
        idx_q_b = lalloc(B * static_cast<std::size_t>(idx_stride), "cb_full_idx_q");
        idx_k_b = lalloc(B * static_cast<std::size_t>(idx_dim), "cb_full_idx_k");
        gemv_multi_dev(w.idx_q, b_mixed_, mtok, idx_q_b);
        gemv_multi_dev(w.idx_k, b_mixed_, mtok, idx_k_b);
        prefill::rmsnorm_batch(idx_q_b, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps, mtok,
                               idx_q_b, idx_stride, nullptr);
        prefill::rmsnorm_batch(idx_k_b, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, mtok, idx_k_b,
                               idx_dim, nullptr);
      }

      for (std::size_t b = 0; b < B; ++b) {
        const TpStateCache& sc_b = tp_state_cache_for(slot_ids[b]);
        const TpStateLayerDev& slot = sc_b.layers[l];
        const std::int32_t* bt_b = sc_b.kv_paged ? sc_b.d_block_table : nullptr;
        const std::uint32_t bs_b = sc_b.kv_paged ? sc_b.page_block_size : 0u;
        const std::uint32_t pos = positions[b];
        const std::uint32_t n_pos = pos + 1u;
        const std::int64_t ipos = static_cast<std::int64_t>(pos);

        float* kb_row = k_b + b * static_cast<std::size_t>(kv_stride);
        float* vb_row = v_b + b * static_cast<std::size_t>(kv_stride);
        float* qb_row = q_buf + b * static_cast<std::size_t>(qdim);
        float* gb_row = gate_buf + b * static_cast<std::size_t>(qdim);
        float* yb_row = y_b + b * static_cast<std::size_t>(qdim);

        kernels::gpu_rope_partial_neox(nullptr, kb_row, 0, kv_heads, hd, g_.rotary_dim,
                                       g_.rope_theta, ipos, nullptr);
        kernels::gpu_rope_partial_neox(qb_row, nullptr, heads, 0, hd, g_.rotary_dim, g_.rope_theta,
                                       ipos, nullptr);
        if (slot.keys_f16 != nullptr) {
          const unsigned int kf_blocks = static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
          if (bt_b != nullptr) {
            copy_kv_f32_to_f16_paged_kernel<<<kf_blocks, 256, 0, nullptr>>>(
                kb_row, vb_row, slot.keys_f16, slot.values_f16, bt_b, static_cast<int>(bs_b), pos,
                1u, w.kv_local_dim);
          } else {
            copy_kv_f32_to_f16_kernel<<<kf_blocks, 256, 0, nullptr>>>(
                kb_row, vb_row, slot.keys_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim,
                slot.values_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim, w.kv_local_dim);
          }
          ck(cudaGetLastError(), "cb_batch kv f16 store");
        } else {
          ck(cudaMemcpyAsync(slot.keys + static_cast<std::size_t>(pos) * w.kv_local_dim, kb_row,
                             w.kv_local_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
             "cb_batch k store");
          ck(cudaMemcpyAsync(slot.values + static_cast<std::size_t>(pos) * w.kv_local_dim, vb_row,
                             w.kv_local_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
             "cb_batch v store");

          w.kv_keys = slot.keys;
          w.kv_values = slot.values;
          w.rep_keys = slot.rep_keys;
          w.rep_values = slot.rep_values;
          launch_expand_kv(w, pos, 1);
        }

        const unsigned char* dmask = nullptr;
        if (g_.indexer) {
          float* iq_row = idx_q_b + b * static_cast<std::size_t>(idx_stride);
          float* ik_row = idx_k_b + b * static_cast<std::size_t>(idx_dim);
          kernels::gpu_rope_partial_neox(iq_row, nullptr, static_cast<std::uint32_t>(idx_heads), 0,
                                         static_cast<std::uint32_t>(idx_dim),
                                         static_cast<std::uint32_t>(idx_dim), g_.rope_theta, ipos,
                                         nullptr);
          kernels::gpu_rope_partial_neox(nullptr, ik_row, 0, 1,
                                         static_cast<std::uint32_t>(idx_dim),
                                         static_cast<std::uint32_t>(idx_dim), g_.rope_theta, ipos,
                                         nullptr);
          ck(cudaMemcpyAsync(slot.indexer + static_cast<std::size_t>(pos) * idx_dim, ik_row,
                             static_cast<std::size_t>(idx_dim) * sizeof(float),
                             cudaMemcpyDeviceToDevice, 0),
             "cb_batch idx_k store");
          if (g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
            const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
            const std::uint32_t n_blocks = pos / compress + 1;
            if (n_blocks > w.qsa_nblocks_max) {
              throw Error(Error::Code::Internal, "gpu_model tp cb_batch: qsa n_blocks overflow");
            }
            kernels::gpu_qsa_select_blocks(iq_row, slot.indexer, n_pos, pos, g_.idx_heads,
                                           g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores,
                                           w.qsa_picked, w.qsa_count, nullptr);
            kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask,
                                         nullptr);
            dmask = w.pos_mask;
          }
        }

        if (slot.keys_f16 != nullptr) {
          kernels::gpu_full_attn_kv_f16(qb_row, slot.keys_f16, slot.values_f16, n_pos, heads,
                                        kv_heads, hd, w.attn_out, gb_row, yb_row, dmask, nullptr,
                                        w.gqa, w.q_head_base, w.kv_head_base, bt_b, bs_b);
        } else {
          kernels::gpu_full_attn(qb_row, slot.rep_keys, slot.rep_values, n_pos, heads, heads, hd,
                                 w.attn_out, gb_row, yb_row, dmask, nullptr);
        }
      }

      if (w.attn_o_split) {
        const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
        if (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
          gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_);
        } else {
          for (std::size_t b = 0; b < B; ++b) {
            gemv_dev(w.attn_o, y_b + b * static_cast<std::size_t>(qdim) + offset,
                     b_mixer_out_ + b * static_cast<std::size_t>(hidden));
          }
        }
        allreduce_batch(b_mixer_out_, B * static_cast<std::size_t>(hidden));
      } else {
        if (w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
          gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_);
        } else {
          for (std::size_t b = 0; b < B; ++b) {
            gemv_dev(w.attn_o, y_b + b * static_cast<std::size_t>(qdim),
                     b_mixer_out_ + b * static_cast<std::size_t>(hidden));
          }
        }
      }
    } else {
      GdnW& w = gdn_;
      const std::uint32_t kd = gdn_kd_local_;
      const std::uint32_t vd = gdn_vd_local_;
      const std::uint32_t conv_ch = gdn_conv_ch_local_;
      const std::uint32_t K = g_.conv_k;
      const std::uint32_t v_heads = gdn_v_heads_local_;
      const std::uint32_t k_heads = gdn_k_heads_local_;
      const std::uint32_t hd_k = g_.gdn_hd_k;
      const std::uint32_t hd_v = g_.gdn_hd_v;
      const long long qkvz_rows = 2ll * kd + 2ll * vd;
      const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
      float* qkvz = lalloc(B * static_cast<std::size_t>(qkvz_rows), "cb_gdn_qkvz");
      float* ba = lalloc(B * 2ull * v_heads, "cb_gdn_ba");
      float* alpha = lalloc(B * static_cast<std::size_t>(v_heads), "cb_gdn_alpha");
      float* beta = lalloc(B * static_cast<std::size_t>(v_heads), "cb_gdn_beta");
      float* conv_out = lalloc(B * static_cast<std::size_t>(conv_ch), "cb_gdn_conv_out");
      float* head_out = lalloc(B * static_cast<std::size_t>(hv_stride), "cb_gdn_head_out");
      float* gated = lalloc(B * static_cast<std::size_t>(vd), "cb_gdn_gated");

      gemv_multi_dev(w.qkvz, b_mixed_, mtok, qkvz);
      gemv_multi_dev(w.beta_alpha, b_mixed_, mtok, ba);
      prefill::gdn_gate_batch(ba, w.a_log, w.dt_bias, v_heads, mtok, alpha, beta, nullptr);
      const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));

      for (std::size_t b = 0; b < B; ++b) {
        const TpStateLayerDev& slot = tp_state_cache_for(slot_ids[b]).layers[l];
        const float* qkvz_b = qkvz + b * static_cast<std::size_t>(qkvz_rows);
        float* co_b = conv_out + b * static_cast<std::size_t>(conv_ch);
        glue::gdn_conv1d_silu(qkvz_b, slot.conv, w.conv_w, w.conv_b, conv_ch, K, co_b, nullptr);
        glue::gdn_hist_shift(slot.conv, qkvz_b, conv_ch, K, nullptr);
        kernels::gpu_l2norm_scaled(co_b, k_heads, hd_k, 1.0e-6f, qk_scale, nullptr);
        kernels::gpu_l2norm_scaled(co_b + kd, k_heads, hd_k, 1.0e-6f, 1.0f, nullptr);
        kernels::gpu_gdn_state_step_grouped(
            co_b, co_b + kd, co_b + 2 * kd, alpha + b * static_cast<std::size_t>(v_heads),
            beta + b * static_cast<std::size_t>(v_heads), slot.ssm, v_heads, k_heads, hd_v, hd_k,
            head_out + b * static_cast<std::size_t>(hv_stride), nullptr);
      }

      prefill::gdn_out_norm_batch(head_out, hv_stride, qkvz, 2ll * kd + vd, qkvz_rows, w.ssm_norm,
                                  v_heads, hd_v, g_.eps, mtok, gated, vd, nullptr);
      gemv_multi_dev(w.ssm_out, gated, mtok, b_mixer_out_);
      if (gdn_shard_) {
        allreduce_batch(b_mixer_out_, B * static_cast<std::size_t>(hidden));
      }
    }

    // 批量 HC write (attn) + HC read (ffn) + 批量 MoE (零同步设备路由) + HC write (ffn)
    prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden, mtok, nullptr);
    if (hc_up_q8[1] != nullptr) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                    streams, hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_,
                                    b_lo_, b_inject_f_, nullptr);
    } else {
      prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1], streams,
                             hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_, b_lo_,
                             b_inject_f_, nullptr);
    }
    moe_batch_step(b_xb_, b_out_);
    prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, streams, hidden, mtok, nullptr);
  }

  // 6) Final HC + 共享权重 lm_head（1 次权重读取服务全部 B 个槽位）
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w = load_full(up_name, width, lowrank, ppool_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, ppool_, "output_hc_down.weight", !want_fin_q8);
  const bool use_fin_q8 = want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 &&
                          down_w.raw != nullptr && down_w.dtype == DType::Q8_0;
  const float* up_f32 = use_fin_q8 ? nullptr : ensure_f32(up_w, ppool_, "output_hc_up.weight");
  const float* down_f32 = use_fin_q8 ? nullptr : ensure_f32(down_w, ppool_, "output_hc_down.weight");

  lpool_.reset();
  float* d_finals = lalloc(B * static_cast<std::size_t>(hidden), "cb_finals");
  for (std::size_t b = 0; b < B; ++b) {
    float* dst = d_finals + b * static_cast<std::size_t>(hidden);
    if (use_fin_q8) {
      kernels::gpu_hc_read_q8_with_scratch(stacks_[b], nm, up_w.raw, down_w.raw, nullptr, streams,
                                           hidden, lowrank, hc_off, g_.eps, dst, xn_, lo_, nullptr,
                                           nullptr);
    } else {
      kernels::gpu_hc_read_with_scratch(stacks_[b], nm, up_f32, down_f32, nullptr, streams, hidden,
                                        lowrank, hc_off, g_.eps, dst, xn_, lo_, gate_, nullptr,
                                        nullptr);
    }
  }

  const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
  const WInfo lm = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
  const std::uint64_t nloc = lm.local_rows;
  float* d_local_all = lalloc(B * static_cast<std::size_t>(nloc), "cb_lm_local");
  gemv_multi_dev(lm.w, d_finals, mtok, d_local_all);

  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  const int rt_dev = rt_.options().topology.device_ids.empty()
                         ? static_cast<int>(rt_.rank())
                         : rt_.options().topology.device_ids[rt_.rank()];

  if (out_logits == nullptr) {
    // 贪心快路径：每槽本地 Top-1 + 单次 tp_allgather_rows(4*B)
    constexpr std::size_t kPairFloats = 4;
    const std::size_t loc_pairs_n = B * kPairFloats;
    float* d_pair_local = lalloc(loc_pairs_n, "cb_pair_loc");
    for (std::size_t b = 0; b < B; ++b) {
      k_local_topk_f32<<<1, 256, 0, 0>>>(
          d_local_all + b * static_cast<std::size_t>(nloc), static_cast<std::uint32_t>(nloc),
          static_cast<std::uint32_t>(lm.rows_begin), 1, static_cast<int>(kPairFloats),
          d_pair_local + b * kPairFloats);
    }
    ck(cudaGetLastError(), "cb_batch lm_head topk");
    if (out_tokens != nullptr) out_tokens->assign(B, 0);
    if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
      float* d_pair_whole = lalloc(loc_pairs_n * tp_sz, "cb_pair_all");
      DeviceBuffer lb(d_pair_local, loc_pairs_n * sizeof(float), rt_dev);
      DeviceBuffer wb(d_pair_whole, loc_pairs_n * tp_sz * sizeof(float), rt_dev);
      parallel::tp_allgather_rows(rt_, lb, wb);
      std::vector<float> h_pairs(loc_pairs_n * tp_sz, 0.0f);
      ck(cudaMemcpyAsync(h_pairs.data(), d_pair_whole, h_pairs.size() * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "cb_batch pair D2H");
      ck(cudaStreamSynchronize(0), "cb_batch pair sync");
      if (out_tokens != nullptr) {
        for (std::size_t b = 0; b < B; ++b) {
          float best_v = -1.0e30f;
          std::uint32_t best_id = 0xFFFFFFFFu;
          for (std::size_t r = 0; r < tp_sz; ++r) {
            const float* base = h_pairs.data() + (r * B + b) * kPairFloats;
            const float v = base[0];
            std::uint32_t gid = 0xFFFFFFFFu;
            std::memcpy(&gid, &base[1], sizeof(std::uint32_t));
            if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
                (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
              best_v = v;
              best_id = gid;
            }
          }
          (*out_tokens)[b] = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
        }
      }
    } else {
      std::vector<float> h_pairs(loc_pairs_n, 0.0f);
      ck(cudaMemcpyAsync(h_pairs.data(), d_pair_local, h_pairs.size() * sizeof(float),
                         cudaMemcpyDeviceToHost, 0),
         "cb_batch pair D2H single");
      ck(cudaStreamSynchronize(0), "cb_batch pair sync single");
      if (out_tokens != nullptr) {
        for (std::size_t b = 0; b < B; ++b) {
          std::uint32_t gid = 0;
          std::memcpy(&gid, &h_pairs[b * kPairFloats + 1], sizeof(std::uint32_t));
          (*out_tokens)[b] = static_cast<int>(gid);
        }
      }
    }
  } else {
    // 完整 logits 路径（采样请求）
    out_logits->resize(B);
    if (out_tokens != nullptr) out_tokens->assign(B, 0);
    if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
      float* d_whole = lalloc(static_cast<std::size_t>(g_.vocab), "cb_whole_logits");
      for (std::size_t b = 0; b < B; ++b) {
        DeviceBuffer lb(d_local_all + b * static_cast<std::size_t>(nloc),
                        static_cast<std::size_t>(nloc) * sizeof(float), rt_dev);
        DeviceBuffer wb(d_whole, static_cast<std::size_t>(g_.vocab) * sizeof(float), rt_dev);
        parallel::tp_allgather_rows(rt_, lb, wb);
        (*out_logits)[b].resize(g_.vocab);
        ck(cudaMemcpyAsync((*out_logits)[b].data(), d_whole,
                           static_cast<std::size_t>(g_.vocab) * sizeof(float),
                           cudaMemcpyDeviceToHost, 0),
           "cb_batch logits D2H");
        ck(cudaStreamSynchronize(0), "cb_batch logits sync");
      }
    } else {
      for (std::size_t b = 0; b < B; ++b) {
        (*out_logits)[b].resize(g_.vocab);
        ck(cudaMemcpyAsync((*out_logits)[b].data(),
                           d_local_all + b * static_cast<std::size_t>(nloc),
                           static_cast<std::size_t>(g_.vocab) * sizeof(float),
                           cudaMemcpyDeviceToHost, 0),
           "cb_batch logits D2H single");
      }
      ck(cudaStreamSynchronize(0), "cb_batch logits sync single");
    }
    if (out_tokens != nullptr) {
      for (std::size_t b = 0; b < B; ++b) {
        const auto& lv = (*out_logits)[b];
        int best = 0;
        for (std::size_t i = 1; i < lv.size(); ++i) {
          if (lv[i] > lv[best]) best = static_cast<int>(i);
        }
        (*out_tokens)[b] = best;
      }
    }
  }

  if (dev_route_ && dr_err_ != nullptr) {
    std::int32_t h_err = 0;
    ck(cudaMemcpy(&h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
       "cb_batch dr_err D2H");
    if (h_err != 0) {
      throw Error(Error::Code::InvalidArgument,
                  "gpu_model tp cb_batch: devroute expert id out of range");
    }
  }

  // 7) 原子提交全部 B 个槽位位置与 PLE 状态
  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    TpStateCache& sc = tp_state_cache_for(sid);
    sc.cached_position = positions[b] + 1u;
    if (ple_env && ples[b]->active()) {
      ples[b]->commit_to_state(slot_states[sid]);
    }
    slot_states[sid].position = positions[b] + 1u;
  }
  return true;
}

void gpu_decode_batch_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                         const std::vector<int>& slot_ids, const std::vector<int>& tokens,
                         const std::vector<std::uint32_t>& positions,
                         std::vector<GpuModelState>& slot_states, std::vector<int>* out_tokens,
                         std::vector<std::vector<float>>* out_logits,
                         const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt) {
  const std::size_t B = tokens.size();
  if (B == 0) return;
  if (slot_ids.size() != B || positions.size() != B) {
    throw Error(Error::Code::InvalidArgument, "gpu_decode_batch_tp: mismatched vector sizes");
  }
  if (B >= 2 && B <= static_cast<std::size_t>(kMaxTpSlots) && slot_ids[0] >= 0 &&
      static_cast<std::size_t>(slot_ids[0]) < slot_states.size()) {
    TpFastForward ff(g, p, w, tp, rt, tokens, slot_states[slot_ids[0]], nullptr, nullptr);
    bool ran = false;
    try {
      ran = ff.run_decode_batch(slot_ids, positions, slot_states, out_tokens, out_logits);
    } catch (...) {
      cudaStreamSynchronize(0);
      throw;
    }
    if (ran) return;
  }
  // 回退路径：逐槽位调用 gpu_forward_hc_tp_fast（处理单槽、首步未驻留或 KV 容量自动扩容）
  const int saved_slot = active_tp_slot_ref();
  if (out_tokens != nullptr) out_tokens->assign(B, 0);
  if (out_logits != nullptr) out_logits->resize(B);
  try {
    for (std::size_t b = 0; b < B; ++b) {
      const int sid = slot_ids[b];
      gpu_tp_select_slot(sid);
      std::vector<int> one_tok = {tokens[b]};
      std::vector<float> tmp_logits;
      std::vector<float>* lp = (out_logits != nullptr) ? &(*out_logits)[b] : &tmp_logits;
      gpu_forward_hc_tp_fast(g, p, w, one_tok, slot_states[sid], nullptr, lp, tp, rt);
      if (out_tokens != nullptr && !lp->empty()) {
        int best = 0;
        for (std::size_t i = 1; i < lp->size(); ++i) {
          if ((*lp)[i] > (*lp)[best]) best = static_cast<int>(i);
        }
        (*out_tokens)[b] = best;
      }
    }
    active_tp_slot_ref() = saved_slot;
  } catch (...) {
    active_tp_slot_ref() = saved_slot;
    throw;
  }
}

bool TpFastForward::try_run_mtp_batch_graph(
    const std::vector<int>& slot_ids, const std::vector<std::uint32_t>& positions,
    std::uint32_t n_verify, const std::vector<std::uint32_t>& next_k_draft,
    std::vector<GpuModelState>& slot_states, std::vector<std::unique_ptr<GpuPleRuntime>>& ples,
    bool ple_env, std::vector<std::vector<int>>* out_tokens,
    std::vector<std::vector<int>>* out_next_drafts, std::vector<std::uint32_t>* out_accepted) {
  const std::size_t B = slot_ids.size();
  const std::size_t M = tokens_.size();
  if (!parse_cb_batch_mtp_graph_enabled() || !dev_route_ || B < 2 ||
      B > static_cast<std::size_t>(kMaxTpSlots) || n_verify < 2 ||
      M != B * static_cast<std::size_t>(n_verify) || M > 16 || M > kMaxMtpBatchGraphTokens) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;
  const std::uint32_t k_in = n_verify - 1u;

  const GpuTpWeightCacheInfo wci = gpu_tp_weight_cache_info();
  const GpuTpExpertCacheInfo eci = gpu_tp_expert_cache_info();
  const TpStateCache& sc0 = tp_state_cache_for(slot_ids[0]);
  TpMtpBatchGraphKey want;
  want.device = dev;
  want.geom_hash = sc0.geom_hash;
  want.weight_table = reinterpret_cast<std::uintptr_t>(&w_);
  want.rt_ptr = reinterpret_cast<std::uintptr_t>(&rt_);
  want.weight_evictions = wci.evictions;
  want.expert_evictions = eci.evictions;
  want.B = static_cast<std::uint32_t>(B);
  want.n_verify = n_verify;
  want.gdn_shard = gdn_shard_;
  want.hc_q8_direct = hc_q8_direct_;
  want.kv_fp16 = sc0.kv_fp16;

  bool any_ple_active = false;
  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    const TpStateCache& sc = tp_state_cache_for(sid);
    if (sc.kv_fp16 != want.kv_fp16) return false;
    want.slot_ids[b] = sid;
    want.alloc_gen[b] = sc.alloc_gen;
    want.cap_pos[b] = sc.cap_pos;
    TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
    std::uint64_t sig = 0;
    for (std::uint32_t s = 0; s < k_in; ++s) {
      if (s < mtp_b.snap_conv.size() && !mtp_b.snap_conv[s].empty()) {
        sig ^= reinterpret_cast<std::uintptr_t>(mtp_b.snap_conv[s][0]) * 1099511628211ull + s;
        sig ^= reinterpret_cast<std::uintptr_t>(mtp_b.snap_ssm[s][0]) * 1469598103934665603ull;
      }
    }
    want.snap_ptr_sig[b] = sig;
    for (std::uint32_t j = 0; j < n_verify; ++j) {
      const std::size_t m = b * static_cast<std::size_t>(n_verify) + j;
      const std::uint32_t n_pos = positions[b] + j + 1u;
      if (n_pos > 8u) want.attn_fast_mask |= (1ull << m);
      if (g_.indexer && g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
        want.qsa_active_mask |= (1ull << m);
      }
    }
    if (ple_env && b < ples.size() && ples[b]->active()) any_ple_active = true;
  }
  want.ple_on = any_ple_active;

  bool graph_hit = false;
  TpMtpBatchGraphEntry& ge = tp_mtp_batch_graph_cache().find_or_evict(want, &graph_hit);
  ge.ensure_device(dev);

  struct SavedState {
    DevPool* ppool_ptr;
    DevPool* lpool_ptr;
    cudaStream_t stream;
    float* mixed;
    float* mixer_out;
    float* ffn_out;
    float* inject;
    float* xn;
    float* lo;
    float* gate;
    float* final_v;
    std::vector<float*> stacks;
    float** stacks_dev;
    float* b_mixed;
    float* b_mixer_out;
    float* b_inject_a;
    float* b_xb;
    float* b_inject_f;
    float* b_out;
    float* b_xn;
    float* b_lo;
    bool batch_ready;
    float* dr_prod;
    std::int32_t* dr_err;
  };
  const SavedState saved{ppool_ptr_, lpool_ptr_, stream_,     mixed_,      mixer_out_,  ffn_out_,
                         inject_,    xn_,        lo_,         gate_,       final_,      stacks_,
                         stacks_dev_, b_mixed_,  b_mixer_out_, b_inject_a_, b_xb_,      b_inject_f_,
                         b_out_,     b_xn_,      b_lo_,       batch_ready_, dr_prod_,   dr_err_};
  auto restore = [&]() {
    ppool_ptr_ = saved.ppool_ptr;
    lpool_ptr_ = saved.lpool_ptr;
    stream_ = saved.stream;
    mixed_ = saved.mixed;
    mixer_out_ = saved.mixer_out;
    ffn_out_ = saved.ffn_out;
    inject_ = saved.inject;
    xn_ = saved.xn;
    lo_ = saved.lo;
    gate_ = saved.gate;
    final_ = saved.final_v;
    stacks_ = saved.stacks;
    stacks_dev_ = saved.stacks_dev;
    b_mixed_ = saved.b_mixed;
    b_mixer_out_ = saved.b_mixer_out;
    b_inject_a_ = saved.b_inject_a;
    b_xb_ = saved.b_xb;
    b_inject_f_ = saved.b_inject_f;
    b_out_ = saved.b_out;
    b_xn_ = saved.b_xn;
    b_lo_ = saved.b_lo;
    batch_ready_ = saved.batch_ready;
    dr_prod_ = saved.dr_prod;
    dr_err_ = saved.dr_err;
  };

  constexpr std::size_t kPairFloats = 4;
  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  const std::size_t loc_pairs_n = M * kPairFloats;
  const int rt_dev = rt_.options().topology.device_ids.empty()
                         ? static_cast<int>(rt_.rank())
                         : rt_.options().topology.device_ids[rt_.rank()];
  bool lm_row_split = (tp_sz > 1);

  {
    stream_ = ge.stream;
    ppool_ptr_ = &ge.ppool;
    lpool_ptr_ = &ge.lpool;
    CommStreamGuard cguard(stream_);

    if (!graph_hit) {
      ge.clear_execs();
      ge.ppool.reset();
      ge.lpool.reset();

      const std::uint32_t hidden = g_.hidden;
      const std::uint32_t hcw = g_.hc_width;
      const std::uint32_t streams = g_.hc_streams;
      const std::uint32_t lowrank = g_.hc_lowrank;
      const std::uint32_t width = g_.hc_width;
      const std::string tok_name = adapter_->tensor_name(p_, 0, arch::TensorRole::TokenEmbedding);
      HostFull tok_hf;
      if (!host_full(tok_name, tok_hf)) {
        restore();
        return false;
      }
      const std::size_t emb_rb = row_bytes_or_throw(tok_hf.dtype, hidden, "token_embd", tok_name);
      const std::size_t kprod = M * static_cast<std::size_t>(p_.moe.experts_per_token) *
                                static_cast<std::size_t>(p_.moe.intermediate);

      const std::size_t pre_ppool_bytes =
          (M * static_cast<std::size_t>(g_.vocab) + M * 12ull * hcw + kprod + 65536ull) *
          sizeof(float);
      (void)ge.ppool.alloc(pre_ppool_bytes, "cbm_g_pre_ppool");
      ge.ppool.reset();
      (void)ge.lpool.alloc(64ull << 20, "cbm_g_pre_lpool");
      ge.lpool.reset();

      mixed_ = palloc(hidden, "cbm_g_mixed");
      mixer_out_ = palloc(hidden, "cbm_g_mixer_out");
      ffn_out_ = palloc(hidden, "cbm_g_ffn_out");
      inject_ = palloc(streams, "cbm_g_inject");
      xn_ = palloc(hcw, "cbm_g_hc_xn");
      lo_ = palloc(lowrank, "cbm_g_hc_lo");
      gate_ = palloc(hcw, "cbm_g_hc_gate");
      final_ = palloc(hidden, "cbm_g_final");
      stacks_.resize(M);
      for (std::size_t m = 0; m < M; ++m) {
        stacks_[m] = palloc(hcw, "cbm_g_stack");
        ge.d_stacks[m] = stacks_[m];
      }
      stacks_dev_ = static_cast<float**>(ge.ppool.alloc(M * sizeof(float*), "cbm_g_stacks_dev"));
      ge.d_stacks_dev = stacks_dev_;
      ck(cudaMemcpyAsync(stacks_dev_, stacks_.data(), M * sizeof(float*), cudaMemcpyHostToDevice,
                         stream_),
         "cbm_g stacks_dev H2D");
      b_mixed_ = palloc(M * hidden, "cbm_g_b_mixed");
      b_mixer_out_ = palloc(M * hidden, "cbm_g_b_mixer_out");
      b_inject_a_ = palloc(M * streams, "cbm_g_b_inject_a");
      b_xb_ = palloc(M * hidden, "cbm_g_b_xb");
      b_inject_f_ = palloc(M * streams, "cbm_g_b_inject_f");
      b_out_ = palloc(M * hidden, "cbm_g_b_out");
      b_xn_ = palloc(M * width, "cbm_g_b_xn");
      b_lo_ = palloc(M * lowrank, "cbm_g_b_lo");
      batch_ready_ = true;

      dr_prod_ = palloc(kprod, "cbm_g_dr_prod");
      dr_err_ = static_cast<std::int32_t*>(ge.ppool.alloc(sizeof(std::int32_t), "cbm_g_dr_err"));
      ge.d_dr_err = dr_err_;
      ge.d_positions = static_cast<std::int32_t*>(
          ge.ppool.alloc(kMaxMtpBatchGraphTokens * sizeof(std::int32_t), "cbm_g_pos"));
      ge.d_emb_row_raw = ge.ppool.alloc(emb_rb, "cbm_g_emb_raw");
      ge.d_emb_partial = palloc(hidden, "cbm_g_emb_partial");

      ge.ensure_h_pairs(loc_pairs_n * tp_sz);

      const std::size_t fb_before = gpu_tp_weight_cache_info().fallbacks;
      preload_graph_weights();
      const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
      const float* nm_fin =
          load_f32_vec(final_norm_name, width, *ppool_ptr_, "output_hc_norm.weight", true);
      const std::string up_name = final_hc_name(final_norm_name, "up");
      const std::string down_name = final_hc_name(final_norm_name, "down");
      HostFull hu_fin;
      const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                               host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
      DevWeight up_w =
          load_full(up_name, width, lowrank, *ppool_ptr_, "output_hc_up.weight", !want_fin_q8);
      DevWeight down_w =
          load_full(down_name, lowrank, width, *ppool_ptr_, "output_hc_down.weight", !want_fin_q8);
      const bool use_fin_q8 = want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 &&
                              down_w.raw != nullptr && down_w.dtype == DType::Q8_0;
      const float* up_f32 =
          use_fin_q8 ? nullptr : ensure_f32(up_w, *ppool_ptr_, "output_hc_up.weight");
      const float* down_f32 =
          use_fin_q8 ? nullptr : ensure_f32(down_w, *ppool_ptr_, "output_hc_down.weight");
      const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
      const WInfo lm = get_weight(lm_name, g_.vocab, hidden, *ppool_ptr_, "lm_head");
      lm_row_split = (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1);
      const GpuTpWeightCacheInfo wci_after = gpu_tp_weight_cache_info();
      if (wci_after.fallbacks > fb_before) {
        restore();
        return false;
      }
      want.weight_evictions = wci_after.evictions;

      ck(cudaStreamSynchronize(0), "cbm_g pre-capture sync0");
      ck(cudaStreamSynchronize(stream_), "cbm_g pre-capture sync");

      ge.ple_layers.clear();
      if (any_ple_active) {
        for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
          bool has_l = false;
          for (std::size_t b = 0; b < B; ++b) {
            if (ples[b]->active() && ples[b]->has_layer(l)) {
              has_l = true;
              break;
            }
          }
          if (has_l) ge.ple_layers.push_back(l);
        }
      }

      std::vector<std::pair<std::uint32_t, std::uint32_t>> segs;
      std::uint32_t cur_s = 0;
      for (std::uint32_t pl : ge.ple_layers) {
        segs.push_back({cur_s, pl});
        cur_s = pl;
      }
      segs.push_back({cur_s, g_.n_layers});

      const float hc_off = parse_hc_offset();
      const long long mtok = static_cast<long long>(M);
      bool capturing = false;
      try {
        for (std::size_t si = 0; si < segs.size(); ++si) {
          const std::uint32_t l0 = segs[si].first;
          const std::uint32_t l1 = segs[si].second;
          const bool is_last = (si + 1 == segs.size());
          if (l0 == l1 && !is_last) {
            ge.seg_execs.push_back(nullptr);
            continue;
          }
          ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "cbm_g begin capture");
          capturing = true;
          if (si == 0) {
            ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), stream_), "cbm_g dr_err clear");
          }
          for (std::uint32_t l = l0; l < l1; ++l) {
            cur_layer_ = l;
            cur_full_ = g_.layer_full[l];
            lpool_ptr_->reset();
            sd_ = StateDev{};
            gdn_ = GdnW{};
            full_ = FullW{};
            moe_ = MoeW{};

            const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
            const float* nm_a = load_f32_vec(layer_hc_name(prefix, "attn", "norm"), width,
                                             *lpool_ptr_, "hc_attn_norm.weight", true);
            const float* nm_f = load_f32_vec(layer_hc_name(prefix, "ffn", "norm"), width,
                                             *lpool_ptr_, "hc_ffn_norm.weight", true);
            const std::string hc_up_names[2] = {layer_hc_name(prefix, "attn", "up"),
                                                layer_hc_name(prefix, "ffn", "up")};
            const std::string hc_di_names[2] = {layer_hc_name(prefix, "attn", "down_inject"),
                                                layer_hc_name(prefix, "ffn", "down_inject")};
            const char* const hc_up_what[2] = {"hc_attn_up.weight", "hc_ffn_up.weight"};
            const char* const hc_di_what[2] = {"hc_attn_down_inject.weight",
                                               "hc_ffn_down_inject.weight"};
            const float* hc_up_f32[2] = {nullptr, nullptr};
            const float* hc_di_f32[2] = {nullptr, nullptr};
            const float* hc_inj_f32[2] = {nullptr, nullptr};
            const void* hc_up_q8[2] = {nullptr, nullptr};
            const void* hc_di_q8[2] = {nullptr, nullptr};
            const void* hc_inj_q8[2] = {nullptr, nullptr};
            for (int side = 0; side < 2; ++side) {
              const bool q8_geom = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u);
              HostFull hu;
              const bool want_q8 =
                  q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
              DevWeight upw = load_full(hc_up_names[side], width, lowrank, *lpool_ptr_,
                                        hc_up_what[side], !want_q8);
              DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, *lpool_ptr_,
                                        hc_di_what[side], !want_q8);
              if (want_q8 && upw.raw != nullptr && upw.dtype == DType::Q8_0 &&
                  diw.raw != nullptr && diw.dtype == DType::Q8_0) {
                hc_up_q8[side] = upw.raw;
                hc_di_q8[side] = diw.raw;
                hc_inj_q8[side] =
                    static_cast<const unsigned char*>(diw.raw) +
                    static_cast<std::size_t>(lowrank) *
                        row_bytes_or_throw(DType::Q8_0, width, "hc_q8_row_bytes", hc_di_what[side]);
              } else {
                hc_up_f32[side] = ensure_f32(upw, *lpool_ptr_, hc_up_what[side]);
                hc_di_f32[side] = ensure_f32(diw, *lpool_ptr_, hc_di_what[side]);
                hc_inj_f32[side] = hc_di_f32[side] + static_cast<std::size_t>(lowrank) * width;
              }
            }

            load_mixer(l, cur_full_, prefix);
            load_moe(l);

            if (hc_up_q8[0] != nullptr) {
              kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0],
                                            hc_inj_q8[0], streams, hidden, lowrank, hc_off, g_.eps,
                                            mtok, b_mixed_, b_xn_, b_lo_, b_inject_a_, stream_);
            } else {
              prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0],
                                     streams, hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_,
                                     b_xn_, b_lo_, b_inject_a_, stream_);
            }

            if (cur_full_) {
              FullW& w = full_;
              const std::uint32_t hd = g_.head_dim;
              const std::uint32_t heads = w.heads_local;
              const std::uint32_t kv_heads = w.kv_heads_local;
              const long long qdim = static_cast<long long>(heads) * hd;
              const long long kv_stride = static_cast<long long>(w.kv_local_dim);
              const long long idx_heads = g_.idx_heads;
              const long long idx_dim = g_.idx_dim;
              const long long idx_stride = idx_heads * idx_dim;

              float* qgate = lalloc(M * static_cast<std::size_t>(2 * qdim), "cbm_g_full_qgate");
              float* q_buf = lalloc(M * static_cast<std::size_t>(qdim), "cbm_g_full_q_buf");
              float* gate_buf = lalloc(M * static_cast<std::size_t>(qdim), "cbm_g_full_gate_buf");
              float* k_b = lalloc(M * static_cast<std::size_t>(kv_stride), "cbm_g_full_k_b");
              float* v_b = lalloc(M * static_cast<std::size_t>(kv_stride), "cbm_g_full_v_b");
              float* y_b = lalloc(M * static_cast<std::size_t>(qdim), "cbm_g_full_y_b");
              float* idx_q_b = nullptr;
              float* idx_k_b = nullptr;

              gemv_multi_dev(w.attn_q, b_mixed_, mtok, qgate, stream_);
              gemv_multi_dev(w.attn_k, b_mixed_, mtok, k_b, stream_);
              gemv_multi_dev(w.attn_v, b_mixed_, mtok, v_b, stream_);
              prefill::rmsnorm_batch(k_b, kv_stride, w.k_norm, kv_heads, hd, g_.eps, mtok, k_b,
                                     kv_stride, stream_);
              prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd,
                                                mtok, stream_);
              prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, mtok, q_buf, qdim,
                                     stream_);

              if (g_.indexer) {
                idx_q_b = lalloc(M * static_cast<std::size_t>(idx_stride), "cbm_g_full_idx_q");
                idx_k_b = lalloc(M * static_cast<std::size_t>(idx_dim), "cbm_g_full_idx_k");
                gemv_multi_dev(w.idx_q, b_mixed_, mtok, idx_q_b, stream_);
                gemv_multi_dev(w.idx_k, b_mixed_, mtok, idx_k_b, stream_);
                prefill::rmsnorm_batch(idx_q_b, idx_stride, w.idx_q_norm, idx_heads, idx_dim,
                                       g_.eps, mtok, idx_q_b, idx_stride, stream_);
                prefill::rmsnorm_batch(idx_k_b, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, mtok,
                                       idx_k_b, idx_dim, stream_);
              }

              const std::uint64_t rep_dim = static_cast<std::uint64_t>(heads) * hd;
              const std::uint64_t total_kv = std::max(rep_dim, w.kv_local_dim);
              const unsigned int kv_blocks = static_cast<unsigned int>((total_kv + 255u) / 256u);

              for (std::size_t b = 0; b < B; ++b) {
                const TpStateCache& sc_b = tp_state_cache_for(slot_ids[b]);
                const TpStateLayerDev& slot = sc_b.layers[l];
                const std::int32_t* bt_b = sc_b.kv_paged ? sc_b.d_block_table : nullptr;
                const std::uint32_t bs_b = sc_b.kv_paged ? sc_b.page_block_size : 0u;
                for (std::uint32_t j = 0; j < n_verify; ++j) {
                  const std::size_t m = b * static_cast<std::size_t>(n_verify) + j;
                  const std::int32_t* d_pos_m = ge.d_positions + m;
                  float* kb_row = k_b + m * static_cast<std::size_t>(kv_stride);
                  float* vb_row = v_b + m * static_cast<std::size_t>(kv_stride);
                  float* qb_row = q_buf + m * static_cast<std::size_t>(qdim);
                  float* gb_row = gate_buf + m * static_cast<std::size_t>(qdim);
                  float* yb_row = y_b + m * static_cast<std::size_t>(qdim);

                  kernels::gpu_rope_partial_neox_dpos(nullptr, kb_row, 0, kv_heads, hd,
                                                      g_.rotary_dim, g_.rope_theta, d_pos_m,
                                                      stream_);
                  kernels::gpu_rope_partial_neox_dpos(qb_row, nullptr, heads, 0, hd, g_.rotary_dim,
                                                      g_.rope_theta, d_pos_m, stream_);
                  if (slot.keys_f16 != nullptr) {
                    const unsigned int kf_blocks =
                        static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
                    scatter_kv_f16_dpos_kernel<<<kf_blocks, 256, 0, stream_>>>(
                        kb_row, vb_row, slot.keys_f16, slot.values_f16, d_pos_m,
                        static_cast<int>(w.kv_local_dim), bt_b, static_cast<int>(bs_b));
                    ck(cudaGetLastError(), "cbm_g scatter_kv_f16_dpos");
                  } else {
                    scatter_expand_kv_dpos_kernel<<<kv_blocks, 256, 0, stream_>>>(
                        kb_row, vb_row, slot.keys, slot.values, slot.rep_keys, slot.rep_values,
                        d_pos_m, static_cast<int>(heads), static_cast<int>(hd),
                        static_cast<int>(w.kv_local_dim), static_cast<int>(w.gqa),
                        static_cast<int>(w.q_head_base), static_cast<int>(w.kv_head_base));
                    ck(cudaGetLastError(), "cbm_g scatter_expand_kv_dpos");
                  }

                  const unsigned char* dmask = nullptr;
                  if (g_.indexer) {
                    float* iq_row = idx_q_b + m * static_cast<std::size_t>(idx_stride);
                    float* ik_row = idx_k_b + m * static_cast<std::size_t>(idx_dim);
                    kernels::gpu_rope_partial_neox_dpos(
                        iq_row, nullptr, static_cast<std::uint32_t>(idx_heads), 0,
                        static_cast<std::uint32_t>(idx_dim), static_cast<std::uint32_t>(idx_dim),
                        g_.rope_theta, d_pos_m, stream_);
                    kernels::gpu_rope_partial_neox_dpos(
                        nullptr, ik_row, 0, 1, static_cast<std::uint32_t>(idx_dim),
                        static_cast<std::uint32_t>(idx_dim), g_.rope_theta, d_pos_m, stream_);
                    const unsigned int idx_blocks = static_cast<unsigned int>(
                        (static_cast<std::uint64_t>(idx_dim) + 255u) / 256u);
                    scatter_vec_dpos_kernel<<<idx_blocks, 256, 0, stream_>>>(
                        ik_row, slot.indexer, d_pos_m, static_cast<int>(idx_dim));
                    ck(cudaGetLastError(), "cbm_g scatter_vec_dpos");
                    if ((want.qsa_active_mask & (1ull << m)) != 0ull) {
                      const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
                      kernels::gpu_qsa_select_blocks_dpos(
                          iq_row, slot.indexer, d_pos_m, w.qsa_nblocks_max, g_.idx_heads,
                          g_.idx_dim, compress, g_.idx_budget_blocks, w.qsa_scores, w.qsa_picked,
                          w.qsa_count, stream_);
                      kernels::gpu_qsa_expand_mask_dpos(w.qsa_picked, compress, d_pos_m,
                                                        want.cap_pos[b], w.pos_mask, stream_);
                      dmask = w.pos_mask;
                    }
                  }

                  const bool attn_fast_m = (want.attn_fast_mask & (1ull << m)) != 0ull;
                  if (slot.keys_f16 != nullptr) {
                    kernels::gpu_full_attn_kv_f16_dpos(qb_row, slot.keys_f16, slot.values_f16,
                                                       d_pos_m, heads, kv_heads, hd, w.attn_out,
                                                       gb_row, yb_row, dmask, stream_, w.gqa,
                                                       w.q_head_base, w.kv_head_base, bt_b, bs_b);
                  } else {
                    kernels::gpu_full_attn_dpos(qb_row, slot.rep_keys, slot.rep_values, d_pos_m,
                                                heads, heads, hd, w.attn_out, gb_row, yb_row, dmask,
                                                attn_fast_m, stream_);
                  }
                }
              }

              if (w.attn_o_split) {
                const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
                if (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
                  gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_, stream_);
                } else {
                  for (std::size_t m = 0; m < M; ++m) {
                    gemv_dev(w.attn_o, y_b + m * static_cast<std::size_t>(qdim) + offset,
                             b_mixer_out_ + m * static_cast<std::size_t>(hidden), stream_);
                  }
                }
                allreduce_batch(b_mixer_out_, M * static_cast<std::size_t>(hidden));
              } else {
                if (w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
                  gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_, stream_);
                } else {
                  for (std::size_t m = 0; m < M; ++m) {
                    gemv_dev(w.attn_o, y_b + m * static_cast<std::size_t>(qdim),
                             b_mixer_out_ + m * static_cast<std::size_t>(hidden), stream_);
                  }
                }
              }
            } else {
              GdnW& w = gdn_;
              const std::uint32_t kd = gdn_kd_local_;
              const std::uint32_t vd = gdn_vd_local_;
              const std::uint32_t conv_ch = gdn_conv_ch_local_;
              const std::uint32_t K = g_.conv_k;
              const std::uint32_t v_heads = gdn_v_heads_local_;
              const std::uint32_t k_heads = gdn_k_heads_local_;
              const std::uint32_t hd_k = g_.gdn_hd_k;
              const std::uint32_t hd_v = g_.gdn_hd_v;
              const long long qkvz_rows = 2ll * kd + 2ll * vd;
              const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
              float* qkvz = lalloc(M * static_cast<std::size_t>(qkvz_rows), "cbm_g_gdn_qkvz");
              float* ba = lalloc(M * 2ull * v_heads, "cbm_g_gdn_ba");
              float* alpha = lalloc(M * static_cast<std::size_t>(v_heads), "cbm_g_gdn_alpha");
              float* beta = lalloc(M * static_cast<std::size_t>(v_heads), "cbm_g_gdn_beta");
              float* conv_out = lalloc(M * static_cast<std::size_t>(conv_ch), "cbm_g_gdn_conv_out");
              float* head_out =
                  lalloc(M * static_cast<std::size_t>(hv_stride), "cbm_g_gdn_head_out");
              float* gated = lalloc(M * static_cast<std::size_t>(vd), "cbm_g_gdn_gated");

              gemv_multi_dev(w.qkvz, b_mixed_, mtok, qkvz, stream_);
              gemv_multi_dev(w.beta_alpha, b_mixed_, mtok, ba, stream_);
              prefill::gdn_gate_batch(ba, w.a_log, w.dt_bias, v_heads, mtok, alpha, beta, stream_);
              const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));

              for (std::size_t b = 0; b < B; ++b) {
                const int sid = slot_ids[b];
                const TpStateCache& sc = tp_state_cache_for(sid);
                const TpStateLayerDev& slot = sc.layers[l];
                TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
                const std::size_t conv_bytes = static_cast<std::size_t>(sc.conv_n) * sizeof(float);
                const std::size_t ssm_bytes = static_cast<std::size_t>(sc.ssm_n) * sizeof(float);
                for (std::uint32_t j = 0; j < n_verify; ++j) {
                  const std::size_t m = b * static_cast<std::size_t>(n_verify) + j;
                  const float* qkvz_m = qkvz + m * static_cast<std::size_t>(qkvz_rows);
                  float* co_m = conv_out + m * static_cast<std::size_t>(conv_ch);
                  glue::gdn_conv1d_silu(qkvz_m, slot.conv, w.conv_w, w.conv_b, conv_ch, K, co_m,
                                        stream_);
                  glue::gdn_hist_shift(slot.conv, qkvz_m, conv_ch, K, stream_);
                  kernels::gpu_l2norm_scaled(co_m, k_heads, hd_k, 1.0e-6f, qk_scale, stream_);
                  kernels::gpu_l2norm_scaled(co_m + kd, k_heads, hd_k, 1.0e-6f, 1.0f, stream_);
                  kernels::gpu_gdn_state_step_grouped(
                      co_m, co_m + kd, co_m + 2 * kd, alpha + m * static_cast<std::size_t>(v_heads),
                      beta + m * static_cast<std::size_t>(v_heads), slot.ssm, v_heads, k_heads,
                      hd_v, hd_k, head_out + m * static_cast<std::size_t>(hv_stride), stream_);
                  if (j < k_in) {
                    if (conv_bytes > 0) {
                      ck(cudaMemcpyAsync(mtp_b.snap_conv[j][l], slot.conv, conv_bytes,
                                         cudaMemcpyDeviceToDevice, stream_),
                         "cbm_g snap conv");
                    }
                    if (ssm_bytes > 0) {
                      ck(cudaMemcpyAsync(mtp_b.snap_ssm[j][l], slot.ssm, ssm_bytes,
                                         cudaMemcpyDeviceToDevice, stream_),
                         "cbm_g snap ssm");
                    }
                  }
                }
              }

              prefill::gdn_out_norm_batch(head_out, hv_stride, qkvz, 2ll * kd + vd, qkvz_rows,
                                          w.ssm_norm, v_heads, hd_v, g_.eps, mtok, gated, vd,
                                          stream_);
              gemv_multi_dev(w.ssm_out, gated, mtok, b_mixer_out_, stream_);
              if (gdn_shard_) {
                allreduce_batch(b_mixer_out_, M * static_cast<std::size_t>(hidden));
              }
            }

            prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden, mtok,
                                    stream_);
            if (hc_up_q8[1] != nullptr) {
              kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1],
                                            hc_inj_q8[1], streams, hidden, lowrank, hc_off, g_.eps,
                                            mtok, b_xb_, b_xn_, b_lo_, b_inject_f_, stream_);
            } else {
              prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1],
                                     streams, hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_,
                                     b_lo_, b_inject_f_, stream_);
            }
            moe_batch_step(b_xb_, b_out_);
            prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, streams, hidden, mtok,
                                    stream_);
          }

          if (is_last) {
            lpool_ptr_->reset();
            float* d_finals = lalloc(M * static_cast<std::size_t>(hidden), "cbm_g_finals");
            for (std::size_t m = 0; m < M; ++m) {
              float* dst = d_finals + m * static_cast<std::size_t>(hidden);
              if (use_fin_q8) {
                kernels::gpu_hc_read_q8_with_scratch(stacks_[m], nm_fin, up_w.raw, down_w.raw,
                                                     nullptr, streams, hidden, lowrank, hc_off,
                                                     g_.eps, dst, xn_, lo_, nullptr, stream_);
              } else {
                kernels::gpu_hc_read_with_scratch(stacks_[m], nm_fin, up_f32, down_f32, nullptr,
                                                  streams, hidden, lowrank, hc_off, g_.eps, dst,
                                                  xn_, lo_, gate_, nullptr, stream_);
              }
            }
            const std::uint64_t nloc = lm.local_rows;
            float* d_local_all = lalloc(M * static_cast<std::size_t>(nloc), "cbm_g_lm_local");
            gemv_multi_dev(lm.w, d_finals, mtok, d_local_all, stream_);
            float* d_pair_local = lalloc(loc_pairs_n, "cbm_g_pair_loc");
            for (std::size_t m = 0; m < M; ++m) {
              k_local_topk_f32<<<1, 256, 0, stream_>>>(
                  d_local_all + m * static_cast<std::size_t>(nloc), static_cast<std::uint32_t>(nloc),
                  static_cast<std::uint32_t>(lm.rows_begin), 1, static_cast<int>(kPairFloats),
                  d_pair_local + m * kPairFloats);
            }
            ck(cudaGetLastError(), "cbm_g lm_head topk");
            if (lm_row_split) {
              float* d_pair_whole = lalloc(loc_pairs_n * tp_sz, "cbm_g_pair_all");
              DeviceBuffer lb(d_pair_local, loc_pairs_n * sizeof(float), rt_dev);
              DeviceBuffer wb(d_pair_whole, loc_pairs_n * tp_sz * sizeof(float), rt_dev);
              parallel::tp_allgather_rows(rt_, lb, wb);
              ck(cudaMemcpyAsync(ge.h_pairs, d_pair_whole, loc_pairs_n * tp_sz * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cbm_g pair D2H");
            } else {
              ck(cudaMemcpyAsync(ge.h_pairs, d_pair_local, loc_pairs_n * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cbm_g pair D2H single");
            }
            ck(cudaMemcpyAsync(ge.h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               stream_),
               "cbm_g dr_err D2H");
          }

          cudaGraph_t graph = nullptr;
          ck(cudaStreamEndCapture(stream_, &graph), "cbm_g end capture");
          capturing = false;
          cudaGraphExec_t exec = nullptr;
          cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
          cudaGraphDestroy(graph);
          ck(ie, "cbm_g graph instantiate");
          ge.seg_execs.push_back(exec);
        }
        ge.key = want;
        ge.valid = true;
        ++ge.captures;
      } catch (...) {
        if (capturing) {
          cudaGraph_t g_drop = nullptr;
          if (cudaStreamEndCapture(stream_, &g_drop) == cudaSuccess && g_drop != nullptr) {
            cudaGraphDestroy(g_drop);
          }
        }
        ge.clear_execs();
        restore();
        return false;
      }
    } else {
      ++ge.hits;
    }

    // ---- Replay path（零 cudaMalloc、零权重锁、仅 1~2 次 cudaGraphLaunch）----
    for (std::size_t b = 0; b < B; ++b) {
      for (std::uint32_t j = 0; j < n_verify; ++j) {
        ge.h_positions[b * static_cast<std::size_t>(n_verify) + j] =
            static_cast<std::int32_t>(positions[b] + j);
      }
    }
    ck(cudaMemcpyAsync(ge.d_positions, ge.h_positions, M * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice, stream_),
       "cbm_g d_positions H2D");
    for (std::size_t m = 0; m < M; ++m) {
      init_embedding_decode(ge.d_emb_row_raw, ge.d_emb_partial, ge.d_stacks[m],
                            static_cast<int>(m));
    }

    if (ge.ple_layers.empty()) {
      ck(cudaGraphLaunch(ge.seg_execs[0], stream_), "cbm_g launch");
    } else {
      for (std::size_t si = 0; si < ge.seg_execs.size(); ++si) {
        if (si > 0) {
          const std::uint32_t pl = ge.ple_layers[si - 1];
          ck(cudaEventRecord(ge.ev_to_ple, stream_), "cbm_g ev_to_ple");
          ck(cudaStreamWaitEvent(0, ge.ev_to_ple, 0), "cbm_g wait_to_ple");
          for (std::size_t b = 0; b < B; ++b) {
            if (ple_env && ples[b]->active() && ples[b]->has_layer(pl)) {
              ples[b]->prepare_layer_tokens(pl, &tokens_[b * n_verify], n_verify);
              for (std::uint32_t j = 0; j < n_verify; ++j) {
                ples[b]->inject_token_prepared(
                    pl, j, ge.d_stacks[b * static_cast<std::size_t>(n_verify) + j]);
              }
            }
          }
          ck(cudaEventRecord(ge.ev_from_ple, 0), "cbm_g ev_from_ple");
          ck(cudaStreamWaitEvent(stream_, ge.ev_from_ple, 0), "cbm_g wait_from_ple");
        }
        if (ge.seg_execs[si] != nullptr) {
          ck(cudaGraphLaunch(ge.seg_execs[si], stream_), "cbm_g launch seg");
        }
      }
    }
    ck(cudaStreamSynchronize(stream_), "cbm_g replay sync");
  }

  restore();

  if (*ge.h_err != 0) {
    throw Error(Error::Code::InvalidArgument,
                "gpu_model tp cb_mtp_batch_graph: devroute expert id out of range");
  }

  std::vector<int> y(M, 0);
  if (lm_row_split) {
    for (std::size_t m = 0; m < M; ++m) {
      float best_v = -1.0e30f;
      std::uint32_t best_id = 0xFFFFFFFFu;
      for (std::size_t r = 0; r < tp_sz; ++r) {
        const float* base = ge.h_pairs + (r * M + m) * kPairFloats;
        const float v = base[0];
        std::uint32_t gid = 0xFFFFFFFFu;
        std::memcpy(&gid, &base[1], sizeof(std::uint32_t));
        if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
            (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
          best_v = v;
          best_id = gid;
        }
      }
      y[m] = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
    }
  } else {
    for (std::size_t m = 0; m < M; ++m) {
      std::uint32_t gid = 0;
      std::memcpy(&gid, &ge.h_pairs[m * kPairFloats + 1], sizeof(std::uint32_t));
      y[m] = static_cast<int>(gid);
    }
  }

  if (out_tokens != nullptr) out_tokens->resize(B);
  if (out_next_drafts != nullptr) out_next_drafts->resize(B);
  if (out_accepted != nullptr) out_accepted->assign(B, 0);

  const int saved_slot = active_tp_slot_ref();
  try {
    for (std::size_t b = 0; b < B; ++b) {
      const int sid = slot_ids[b];
      const std::size_t base_m = b * static_cast<std::size_t>(n_verify);
      std::uint32_t acc = 0;
      while (acc < k_in && y[base_m + acc] == tokens_[base_m + acc + 1u]) {
        ++acc;
      }
      if (out_tokens != nullptr) {
        (*out_tokens)[b].assign(y.begin() + static_cast<std::ptrdiff_t>(base_m),
                                y.begin() + static_cast<std::ptrdiff_t>(base_m + acc + 1u));
      }
      if (out_accepted != nullptr) (*out_accepted)[b] = acc;

      const std::uint32_t new_pos = positions[b] + acc + 1u;
      TpStateCache& sc = tp_state_cache_for(sid);
      TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
      if (acc < k_in) {
        const std::size_t conv_bytes = static_cast<std::size_t>(sc.conv_n) * sizeof(float);
        const std::size_t ssm_bytes = static_cast<std::size_t>(sc.ssm_n) * sizeof(float);
        for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
          if (g_.layer_full[l]) continue;
          if (conv_bytes > 0) {
            ck(cudaMemcpyAsync(sc.layers[l].conv, mtp_b.snap_conv[acc][l], conv_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "cbm_g rollback conv");
          }
          if (ssm_bytes > 0) {
            ck(cudaMemcpyAsync(sc.layers[l].ssm, mtp_b.snap_ssm[acc][l], ssm_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "cbm_g rollback ssm");
          }
        }
        if (ple_env && ples[b]->active()) {
          ples[b]->commit_snapshot_to_state(acc, slot_states[sid]);
        }
      } else if (ple_env && ples[b]->active()) {
        ples[b]->commit_to_state(slot_states[sid]);
      }
      sc.cached_position = new_pos;
      slot_states[sid].position = new_pos;

      active_tp_slot_ref() = sid;
      pos_base_ = positions[b];
      bool loaded_blk40 = false;
      for (std::uint32_t j = 0; j < acc; ++j) {
        run_mtp_one(ge.d_stacks[base_m + j], y[base_m + j], positions[b] + j, /*kv_only=*/true,
                    nullptr, nullptr, /*preload_weights=*/!loaded_blk40);
        loaded_blk40 = true;
      }
      if (out_next_drafts != nullptr) (*out_next_drafts)[b].clear();
      int prev_tok = y[base_m + acc];
      const std::uint32_t kd_b = next_k_draft[b];
      for (std::uint32_t i = 0; i < kd_b; ++i) {
        int d_tok = 0;
        const float* in_stack = (i == 0) ? ge.d_stacks[base_m + acc] : mtp_b.d_mtp_stack;
        run_mtp_one(in_stack, prev_tok, positions[b] + acc + i, /*kv_only=*/false,
                    mtp_b.d_mtp_stack, &d_tok, /*preload_weights=*/!loaded_blk40);
        loaded_blk40 = true;
        if (out_next_drafts != nullptr) (*out_next_drafts)[b].push_back(d_tok);
        prev_tok = d_tok;
      }
      if (kd_b == 0 && tp_mtp_graph_cache().stream != nullptr) {
        ck(cudaStreamSynchronize(tp_mtp_graph_cache().stream), "cbm_g mtp graph sync");
      }
    }
    active_tp_slot_ref() = saved_slot;
  } catch (...) {
    active_tp_slot_ref() = saved_slot;
    throw;
  }
  ck(cudaStreamSynchronize(0), "cbm_g final sync");
  return true;
}

bool TpFastForward::run_mtp_batch_step(const std::vector<int>& slot_ids,
                                       const std::vector<std::uint32_t>& positions,
                                       std::uint32_t n_verify,
                                       const std::vector<std::uint32_t>& next_k_draft,
                                       std::vector<GpuModelState>& slot_states,
                                       std::vector<std::vector<int>>* out_tokens,
                                       std::vector<std::vector<int>>* out_next_drafts,
                                       std::vector<std::uint32_t>* out_accepted) {
  const std::size_t B = slot_ids.size();
  if (!g_.hc || B < 2 || B > static_cast<std::size_t>(kMaxTpSlots) || n_verify < 2 ||
      positions.size() != B || next_k_draft.size() != B ||
      tokens_.size() != B * static_cast<std::size_t>(n_verify)) {
    return false;
  }
  const int dev = tp_current_cuda_device();
  if (dev < 0) return false;

  const std::size_t M = tokens_.size();
  const std::uint32_t k_in = n_verify - 1u;
  ntok_ = M;
  pos_base_ = 0;
  max_pos_ = 0;
  for (std::size_t b = 0; b < B; ++b) {
    max_pos_ = std::max(max_pos_, positions[b] + n_verify);
  }
  progress_ = false;
  stats_ = std::getenv("PT10_GPU_STATS") != nullptr;
  moe_batch_enabled_ = true;
  {
    const char* e = std::getenv("PT10_TC_GEMM");
    g_tp_tc_on = (e != nullptr && e[0] == '1' && e[1] == '\0');
    const char* md = std::getenv("PT10_TC_GEMM_MODE");
    g_tp_tc_dual = !(md != nullptr && std::strcmp(md, "single") == 0);
  }
  {
    TpWeightCache& wc = tp_weight_cache();
    std::lock_guard<std::recursive_mutex> lk(wc.mu);
    epoch_ = ++wc.epoch;
  }
  {
    expert_budget_ = tp_expert_cache_budget_bytes();
    expert_dev_ = dev;
    TpExpertCache& ec = tp_expert_cache();
    std::lock_guard<std::recursive_mutex> lk(ec.mu);
    expert_epoch_ = ++ec.epoch;
  }
  full_layout_ = FullLayout{};
  bool plan_conflict = false;
  bool layout_seen = false;
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    if (!g_.layer_full[l]) continue;
    FullLayout pl = compute_full_layout(l);
    if (!layout_seen) {
      full_layout_ = pl;
      layout_seen = true;
    } else if (pl.heads_local != full_layout_.heads_local ||
               pl.kv_heads_local != full_layout_.kv_heads_local ||
               pl.q_head_base != full_layout_.q_head_base ||
               pl.kv_head_base != full_layout_.kv_head_base ||
               pl.kv_local_dim != full_layout_.kv_local_dim || pl.gqa != full_layout_.gqa) {
      plan_conflict = true;
    }
  }
  if (plan_conflict || !layout_seen) return false;

  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    if (sid < 0 || sid >= kMaxTpSlots || static_cast<std::size_t>(sid) >= slot_states.size()) {
      return false;
    }
    TpStateCache& sc = tp_state_cache_for(sid);
    if (sc.valid && sc.resident_owned && sc.resident_owner == &slot_states[sid] &&
        sc.device == dev && sc.cached_position == positions[b] && sc.kv_paged) {
      if (sc.cap_pos < positions[b] + n_verify) {
        if (!tp_paged_kv_ensure_blocks(sc, positions[b] + n_verify, dev)) return false;
      }
      if (g_.indexer && sc.idx_cap_pos < positions[b] + n_verify) {
        tp_paged_kv_ensure_indexer(sc, positions[b] + n_verify, true);
      }
    }
    if (!sc.valid || !sc.resident_owned || sc.resident_owner != &slot_states[sid] ||
        sc.device != dev || sc.cached_position != positions[b] ||
        sc.cap_pos < positions[b] + n_verify || sc.layers.size() != g_.n_layers ||
        sc.kv_local_dim != full_layout_.kv_local_dim ||
        sc.rep_dim != static_cast<std::uint32_t>(full_layout_.heads_local * g_.head_dim)) {
      return false;
    }
  }

  {
    const char* hq = std::getenv("PT10_HC_Q8_DIRECT");
    hc_q8_direct_ = !(hq != nullptr && hq[0] == '0' && hq[1] == '\0');
  }
  gdn_shard_ = false;
  gdn_k_heads_local_ = g_.gdn_k_heads;
  gdn_k_head_base_ = 0;
  gdn_v_heads_local_ = g_.gdn_v_heads;
  gdn_v_head_base_ = 0;
  gdn_kd_local_ = g_.kd;
  gdn_vd_local_ = g_.vd;
  gdn_conv_ch_local_ = g_.conv_ch;
  {
    const char* gs = std::getenv("PT10_GPU_TP_GDN_SHARD");
    const std::uint32_t tp_n = tp_.tp();
    const std::uint32_t rank = tp_.tp_rank();
    if (gs != nullptr && std::strcmp(gs, "1") == 0 && tp_n > 1 && g_.gdn_k_heads > 0 &&
        g_.gdn_v_heads > 0 && (g_.gdn_k_heads % tp_n) == 0 && (g_.gdn_v_heads % tp_n) == 0 &&
        g_.gdn_v_heads >= g_.gdn_k_heads && (g_.gdn_v_heads % g_.gdn_k_heads) == 0) {
      const std::uint32_t kh_l = g_.gdn_k_heads / tp_n;
      const std::uint32_t vh_l = g_.gdn_v_heads / tp_n;
      const std::uint32_t vd_l = vh_l * g_.gdn_hd_v;
      const std::uint64_t v_off = static_cast<std::uint64_t>(rank * vh_l) * g_.gdn_hd_v;
      bool block_ok = true;
      for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
        if (g_.layer_full[l]) continue;
        HostFull hf;
        if (host_full(adapter_->tensor_name(p_, l, arch::TensorRole::GdnOut), hf)) {
          if (is_quant_gemv_dtype(hf.dtype)) {
            const std::int64_t be = kernels::gemv_block_elements(hf.dtype);
            if (be <= 0 || (vd_l % static_cast<std::uint32_t>(be)) != 0 ||
                (v_off % static_cast<std::uint32_t>(be)) != 0) {
              block_ok = false;
            }
          }
        }
        break;
      }
      if (block_ok) {
        gdn_shard_ = true;
        gdn_k_heads_local_ = kh_l;
        gdn_k_head_base_ = rank * kh_l;
        gdn_v_heads_local_ = vh_l;
        gdn_v_head_base_ = rank * vh_l;
        gdn_kd_local_ = kh_l * g_.gdn_hd_k;
        gdn_vd_local_ = vd_l;
        gdn_conv_ch_local_ = 2 * gdn_kd_local_ + gdn_vd_local_;
      }
    }
  }

  dev_route_ = false;
  dr_prod_ = nullptr;
  dr_err_ = nullptr;
  {
    const char* dr = std::getenv("PT10_GPU_DEVICE_ROUTE");
    if (dr != nullptr && std::strcmp(dr, "1") == 0 && dev_route_prepare()) {
      dev_route_ = true;
    }
  }

  // 为每个槽位准备 GDN 快照缓冲与独立 PLE（开启 k_in 步快照以便精确回滚）
  for (std::size_t b = 0; b < B; ++b) {
    const int sid = slot_ids[b];
    const TpStateCache& sc = tp_state_cache_for(sid);
    TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
    if (mtp_b.device != dev) mtp_b.device = dev;
    mtp_b.ensure_snaps(k_in, g_, sc.conv_n, sc.ssm_n);
  }
  std::vector<std::unique_ptr<GpuPleRuntime>> ples;
  const bool ple_env = gpu_ple_env_enabled();
  if (ple_env) {
    ples.reserve(B);
    for (std::size_t b = 0; b < B; ++b) {
      ples.push_back(std::make_unique<GpuPleRuntime>());
      ples.back()->begin(g_, p_, w_, slot_states[slot_ids[b]], positions[b]);
      ples.back()->enable_snapshots(k_in);
    }
  }

  // M24-1: Batched MTP 分段 CUDA Graph 捕获/回放快路径
  if (dev_route_ &&
      try_run_mtp_batch_graph(slot_ids, positions, n_verify, next_k_draft, slot_states, ples,
                              ple_env, out_tokens, out_next_drafts, out_accepted)) {
    return true;
  }

  const std::uint32_t hidden = g_.hidden;
  const std::uint32_t hcw = g_.hc_width;
  const std::uint32_t streams = g_.hc_streams;
  const std::uint32_t lowrank = g_.hc_lowrank;
  const std::uint32_t width = g_.hc_width;
  mixed_ = palloc(hidden, "cbm_mixed");
  mixer_out_ = palloc(hidden, "cbm_mixer_out");
  ffn_out_ = palloc(hidden, "cbm_ffn_out");
  inject_ = palloc(streams, "cbm_inject");
  xn_ = palloc(hcw, "cbm_hc_xn");
  lo_ = palloc(lowrank, "cbm_hc_lo");
  gate_ = palloc(hcw, "cbm_hc_gate");
  final_ = palloc(hidden, "cbm_final");
  stacks_.resize(M);
  for (std::size_t m = 0; m < M; ++m) {
    stacks_[m] = palloc(hcw, "cbm_stack");
  }
  if (dev_route_) {
    const std::size_t kprod = M * static_cast<std::size_t>(p_.moe.experts_per_token) *
                              static_cast<std::size_t>(p_.moe.intermediate);
    dr_prod_ = palloc(kprod, "cbm_devroute_prod");
    dr_err_ = static_cast<std::int32_t*>(ppool_.alloc(sizeof(std::int32_t), "cbm_devroute_err"));
    ck(cudaMemsetAsync(dr_err_, 0, sizeof(std::int32_t), 0), "cbm devroute err clear");
  }

  init_embedding();
  ensure_batch_buffers();
  const float hc_off = parse_hc_offset();
  const long long mtok = static_cast<long long>(M);

  // 单次共享权重前向覆盖全部 M = B * n_verify 个校验 token（40 层权重只读 1 次）
  for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
    cur_layer_ = l;
    cur_full_ = g_.layer_full[l];
    lpool_.reset();
    sd_ = StateDev{};
    gdn_ = GdnW{};
    full_ = FullW{};
    moe_ = MoeW{};

    const std::string prefix = layer_prefix_of_layer(p_, *adapter_, l, cur_full_);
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
      HostFull hu;
      const bool want_q8 = q8_geom && host_full(hc_up_names[side], hu) && hu.dtype == DType::Q8_0;
      DevWeight upw = load_full(hc_up_names[side], width, lowrank, lpool_, hc_up_what[side],
                                !want_q8);
      DevWeight diw = load_full(hc_di_names[side], lowrank + streams, width, lpool_,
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

    load_mixer(l, cur_full_, prefix);
    if (!g_.layer_moe[l]) {
      throw Error(Error::Code::Contract, "gpu_model tp cb_mtp_batch: dense FFN not wired",
                  "layer=" + std::to_string(l));
    }
    load_moe(l);

    if (ple_env) {
      for (std::size_t b = 0; b < B; ++b) {
        if (ples[b]->active() && ples[b]->has_layer(l)) {
          ples[b]->prepare_layer_tokens(l, &tokens_[b * n_verify], n_verify);
          for (std::uint32_t j = 0; j < n_verify; ++j) {
            ples[b]->inject_token_prepared(l, j, stacks_[b * n_verify + j]);
          }
        }
      }
    }

    if (hc_up_q8[0] != nullptr) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_a, hc_up_q8[0], hc_di_q8[0], hc_inj_q8[0],
                                    streams, hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_,
                                    b_xn_, b_lo_, b_inject_a_, nullptr);
    } else {
      prefill::hc_read_batch(stacks_dev_, nm_a, hc_up_f32[0], hc_di_f32[0], hc_inj_f32[0], streams,
                             hidden, lowrank, hc_off, g_.eps, mtok, b_mixed_, b_xn_, b_lo_,
                             b_inject_a_, nullptr);
    }

    if (cur_full_) {
      FullW& w = full_;
      const std::uint32_t hd = g_.head_dim;
      const std::uint32_t heads = w.heads_local;
      const std::uint32_t kv_heads = w.kv_heads_local;
      const long long qdim = static_cast<long long>(heads) * hd;
      const long long kv_stride = static_cast<long long>(w.kv_local_dim);
      const long long idx_heads = g_.idx_heads;
      const long long idx_dim = g_.idx_dim;
      const long long idx_stride = idx_heads * idx_dim;

      float* qgate = lalloc(M * static_cast<std::size_t>(2 * qdim), "cbm_full_qgate");
      float* q_buf = lalloc(M * static_cast<std::size_t>(qdim), "cbm_full_q_buf");
      float* gate_buf = lalloc(M * static_cast<std::size_t>(qdim), "cbm_full_gate_buf");
      float* k_b = lalloc(M * static_cast<std::size_t>(kv_stride), "cbm_full_k_b");
      float* v_b = lalloc(M * static_cast<std::size_t>(kv_stride), "cbm_full_v_b");
      float* y_b = lalloc(M * static_cast<std::size_t>(qdim), "cbm_full_y_b");
      float* idx_q_b = nullptr;
      float* idx_k_b = nullptr;

      gemv_multi_dev(w.attn_q, b_mixed_, mtok, qgate);
      gemv_multi_dev(w.attn_k, b_mixed_, mtok, k_b);
      gemv_multi_dev(w.attn_v, b_mixed_, mtok, v_b);
      prefill::rmsnorm_batch(k_b, kv_stride, w.k_norm, kv_heads, hd, g_.eps, mtok, k_b, kv_stride,
                             nullptr);
      prefill::deinterleave_qgate_batch(qgate, 2 * qdim, q_buf, gate_buf, qdim, heads, hd, mtok,
                                        nullptr);
      prefill::rmsnorm_batch(q_buf, qdim, w.q_norm, heads, hd, g_.eps, mtok, q_buf, qdim, nullptr);

      if (g_.indexer) {
        idx_q_b = lalloc(M * static_cast<std::size_t>(idx_stride), "cbm_full_idx_q");
        idx_k_b = lalloc(M * static_cast<std::size_t>(idx_dim), "cbm_full_idx_k");
        gemv_multi_dev(w.idx_q, b_mixed_, mtok, idx_q_b);
        gemv_multi_dev(w.idx_k, b_mixed_, mtok, idx_k_b);
        prefill::rmsnorm_batch(idx_q_b, idx_stride, w.idx_q_norm, idx_heads, idx_dim, g_.eps, mtok,
                               idx_q_b, idx_stride, nullptr);
        prefill::rmsnorm_batch(idx_k_b, idx_dim, w.idx_k_norm, 1, idx_dim, g_.eps, mtok, idx_k_b,
                               idx_dim, nullptr);
      }

      for (std::size_t b = 0; b < B; ++b) {
        const TpStateCache& sc_b = tp_state_cache_for(slot_ids[b]);
        const TpStateLayerDev& slot = sc_b.layers[l];
        const std::int32_t* bt_b = sc_b.kv_paged ? sc_b.d_block_table : nullptr;
        const std::uint32_t bs_b = sc_b.kv_paged ? sc_b.page_block_size : 0u;
        for (std::uint32_t j = 0; j < n_verify; ++j) {
          const std::size_t m = b * static_cast<std::size_t>(n_verify) + j;
          const std::uint32_t pos = positions[b] + j;
          const std::uint32_t n_pos = pos + 1u;
          const std::int64_t ipos = static_cast<std::int64_t>(pos);

          float* kb_row = k_b + m * static_cast<std::size_t>(kv_stride);
          float* vb_row = v_b + m * static_cast<std::size_t>(kv_stride);
          float* qb_row = q_buf + m * static_cast<std::size_t>(qdim);
          float* gb_row = gate_buf + m * static_cast<std::size_t>(qdim);
          float* yb_row = y_b + m * static_cast<std::size_t>(qdim);

          kernels::gpu_rope_partial_neox(nullptr, kb_row, 0, kv_heads, hd, g_.rotary_dim,
                                         g_.rope_theta, ipos, nullptr);
          kernels::gpu_rope_partial_neox(qb_row, nullptr, heads, 0, hd, g_.rotary_dim,
                                         g_.rope_theta, ipos, nullptr);
          if (slot.keys_f16 != nullptr) {
            const unsigned int kf_blocks =
                static_cast<unsigned int>((w.kv_local_dim + 255u) / 256u);
            if (bt_b != nullptr) {
              copy_kv_f32_to_f16_paged_kernel<<<kf_blocks, 256, 0, nullptr>>>(
                  kb_row, vb_row, slot.keys_f16, slot.values_f16, bt_b, static_cast<int>(bs_b), pos,
                  1u, w.kv_local_dim);
            } else {
              copy_kv_f32_to_f16_kernel<<<kf_blocks, 256, 0, nullptr>>>(
                  kb_row, vb_row, slot.keys_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim,
                  slot.values_f16 + static_cast<std::size_t>(pos) * w.kv_local_dim, w.kv_local_dim);
            }
            ck(cudaGetLastError(), "cb_mtp_batch kv f16 store");
          } else {
            ck(cudaMemcpyAsync(slot.keys + static_cast<std::size_t>(pos) * w.kv_local_dim, kb_row,
                               w.kv_local_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
               "cb_mtp_batch k store");
            ck(cudaMemcpyAsync(slot.values + static_cast<std::size_t>(pos) * w.kv_local_dim, vb_row,
                               w.kv_local_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
               "cb_mtp_batch v store");
            w.kv_keys = slot.keys;
            w.kv_values = slot.values;
            w.rep_keys = slot.rep_keys;
            w.rep_values = slot.rep_values;
            launch_expand_kv(w, pos, 1);
          }

          const unsigned char* dmask = nullptr;
          if (g_.indexer) {
            float* iq_row = idx_q_b + m * static_cast<std::size_t>(idx_stride);
            float* ik_row = idx_k_b + m * static_cast<std::size_t>(idx_dim);
            kernels::gpu_rope_partial_neox(iq_row, nullptr, static_cast<std::uint32_t>(idx_heads),
                                           0, static_cast<std::uint32_t>(idx_dim),
                                           static_cast<std::uint32_t>(idx_dim), g_.rope_theta, ipos,
                                           nullptr);
            kernels::gpu_rope_partial_neox(nullptr, ik_row, 0, 1,
                                           static_cast<std::uint32_t>(idx_dim),
                                           static_cast<std::uint32_t>(idx_dim), g_.rope_theta, ipos,
                                           nullptr);
            ck(cudaMemcpyAsync(slot.indexer + static_cast<std::size_t>(pos) * idx_dim, ik_row,
                               static_cast<std::size_t>(idx_dim) * sizeof(float),
                               cudaMemcpyDeviceToDevice, 0),
               "cb_mtp_batch idx_k store");
            if (g_.qsa_topk > 0 && n_pos > g_.qsa_topk) {
              const std::uint32_t compress = g_.idx_compress > 0 ? g_.idx_compress : 1;
              const std::uint32_t n_blocks = pos / compress + 1;
              if (n_blocks > w.qsa_nblocks_max) {
                throw Error(Error::Code::Internal,
                            "gpu_model tp cb_mtp_batch: qsa n_blocks overflow");
              }
              kernels::gpu_qsa_select_blocks(iq_row, slot.indexer, n_pos, pos, g_.idx_heads,
                                             g_.idx_dim, compress, g_.idx_budget_blocks,
                                             w.qsa_scores, w.qsa_picked, w.qsa_count, nullptr);
              kernels::gpu_qsa_expand_mask(w.qsa_picked, n_blocks, compress, n_pos, w.pos_mask,
                                           nullptr);
              dmask = w.pos_mask;
            }
          }

          if (slot.keys_f16 != nullptr) {
            kernels::gpu_full_attn_kv_f16(qb_row, slot.keys_f16, slot.values_f16, n_pos, heads,
                                          kv_heads, hd, w.attn_out, gb_row, yb_row, dmask, nullptr,
                                          w.gqa, w.q_head_base, w.kv_head_base, bt_b, bs_b);
          } else {
            kernels::gpu_full_attn(qb_row, slot.rep_keys, slot.rep_values, n_pos, heads, heads, hd,
                                   w.attn_out, gb_row, yb_row, dmask, nullptr);
          }
        }
      }

      if (w.attn_o_split) {
        const long long offset = static_cast<long long>(w.attn_o_cols_begin - w.comb_base);
        if (offset == 0 && w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
          gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_);
        } else {
          for (std::size_t m = 0; m < M; ++m) {
            gemv_dev(w.attn_o, y_b + m * static_cast<std::size_t>(qdim) + offset,
                     b_mixer_out_ + m * static_cast<std::size_t>(hidden));
          }
        }
        allreduce_batch(b_mixer_out_, M * static_cast<std::size_t>(hidden));
      } else {
        if (w.attn_o.cols == static_cast<std::uint64_t>(qdim)) {
          gemv_multi_dev(w.attn_o, y_b, mtok, b_mixer_out_);
        } else {
          for (std::size_t m = 0; m < M; ++m) {
            gemv_dev(w.attn_o, y_b + m * static_cast<std::size_t>(qdim),
                     b_mixer_out_ + m * static_cast<std::size_t>(hidden));
          }
        }
      }
    } else {
      GdnW& w = gdn_;
      const std::uint32_t kd = gdn_kd_local_;
      const std::uint32_t vd = gdn_vd_local_;
      const std::uint32_t conv_ch = gdn_conv_ch_local_;
      const std::uint32_t K = g_.conv_k;
      const std::uint32_t v_heads = gdn_v_heads_local_;
      const std::uint32_t k_heads = gdn_k_heads_local_;
      const std::uint32_t hd_k = g_.gdn_hd_k;
      const std::uint32_t hd_v = g_.gdn_hd_v;
      const long long qkvz_rows = 2ll * kd + 2ll * vd;
      const long long hv_stride = static_cast<long long>(v_heads) * hd_v;
      float* qkvz = lalloc(M * static_cast<std::size_t>(qkvz_rows), "cbm_gdn_qkvz");
      float* ba = lalloc(M * 2ull * v_heads, "cbm_gdn_ba");
      float* alpha = lalloc(M * static_cast<std::size_t>(v_heads), "cbm_gdn_alpha");
      float* beta = lalloc(M * static_cast<std::size_t>(v_heads), "cbm_gdn_beta");
      float* conv_out = lalloc(M * static_cast<std::size_t>(conv_ch), "cbm_gdn_conv_out");
      float* head_out = lalloc(M * static_cast<std::size_t>(hv_stride), "cbm_gdn_head_out");
      float* gated = lalloc(M * static_cast<std::size_t>(vd), "cbm_gdn_gated");

      gemv_multi_dev(w.qkvz, b_mixed_, mtok, qkvz);
      gemv_multi_dev(w.beta_alpha, b_mixed_, mtok, ba);
      prefill::gdn_gate_batch(ba, w.a_log, w.dt_bias, v_heads, mtok, alpha, beta, nullptr);
      const float qk_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));

      for (std::size_t b = 0; b < B; ++b) {
        const int sid = slot_ids[b];
        const TpStateCache& sc = tp_state_cache_for(sid);
        const TpStateLayerDev& slot = sc.layers[l];
        TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
        const std::size_t conv_bytes = static_cast<std::size_t>(sc.conv_n) * sizeof(float);
        const std::size_t ssm_bytes = static_cast<std::size_t>(sc.ssm_n) * sizeof(float);
        for (std::uint32_t j = 0; j < n_verify; ++j) {
          const std::size_t m = b * static_cast<std::size_t>(n_verify) + j;
          const float* qkvz_m = qkvz + m * static_cast<std::size_t>(qkvz_rows);
          float* co_m = conv_out + m * static_cast<std::size_t>(conv_ch);
          glue::gdn_conv1d_silu(qkvz_m, slot.conv, w.conv_w, w.conv_b, conv_ch, K, co_m, nullptr);
          glue::gdn_hist_shift(slot.conv, qkvz_m, conv_ch, K, nullptr);
          kernels::gpu_l2norm_scaled(co_m, k_heads, hd_k, 1.0e-6f, qk_scale, nullptr);
          kernels::gpu_l2norm_scaled(co_m + kd, k_heads, hd_k, 1.0e-6f, 1.0f, nullptr);
          kernels::gpu_gdn_state_step_grouped(
              co_m, co_m + kd, co_m + 2 * kd, alpha + m * static_cast<std::size_t>(v_heads),
              beta + m * static_cast<std::size_t>(v_heads), slot.ssm, v_heads, k_heads, hd_v, hd_k,
              head_out + m * static_cast<std::size_t>(hv_stride), nullptr);
          if (j < k_in) {
            if (conv_bytes > 0) {
              ck(cudaMemcpyAsync(mtp_b.snap_conv[j][l], slot.conv, conv_bytes,
                                 cudaMemcpyDeviceToDevice, 0),
                 "cb_mtp_batch snap conv");
            }
            if (ssm_bytes > 0) {
              ck(cudaMemcpyAsync(mtp_b.snap_ssm[j][l], slot.ssm, ssm_bytes,
                                 cudaMemcpyDeviceToDevice, 0),
                 "cb_mtp_batch snap ssm");
            }
          }
        }
      }

      prefill::gdn_out_norm_batch(head_out, hv_stride, qkvz, 2ll * kd + vd, qkvz_rows, w.ssm_norm,
                                  v_heads, hd_v, g_.eps, mtok, gated, vd, nullptr);
      gemv_multi_dev(w.ssm_out, gated, mtok, b_mixer_out_);
      if (gdn_shard_) {
        allreduce_batch(b_mixer_out_, M * static_cast<std::size_t>(hidden));
      }
    }

    prefill::hc_write_batch(stacks_dev_, b_mixer_out_, b_inject_a_, streams, hidden, mtok, nullptr);
    if (hc_up_q8[1] != nullptr) {
      kernels::gpu_hc_read_q8_batch(stacks_dev_, nm_f, hc_up_q8[1], hc_di_q8[1], hc_inj_q8[1],
                                    streams, hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_,
                                    b_lo_, b_inject_f_, nullptr);
    } else {
      prefill::hc_read_batch(stacks_dev_, nm_f, hc_up_f32[1], hc_di_f32[1], hc_inj_f32[1], streams,
                             hidden, lowrank, hc_off, g_.eps, mtok, b_xb_, b_xn_, b_lo_,
                             b_inject_f_, nullptr);
    }
    moe_batch_step(b_xb_, b_out_);
    prefill::hc_write_batch(stacks_dev_, b_out_, b_inject_f_, streams, hidden, mtok, nullptr);
  }

  // Final HC + 共享权重 lm_head + 单次 tp_allgather_rows(4 * M)
  const std::string final_norm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::FinalNorm);
  const float* nm = load_f32_vec(final_norm_name, width, ppool_, "output_hc_norm.weight", true);
  const std::string up_name = final_hc_name(final_norm_name, "up");
  const std::string down_name = final_hc_name(final_norm_name, "down");
  HostFull hu_fin;
  const bool want_fin_q8 = hc_q8_direct_ && (lowrank % 32u == 0u) && (width % 32u == 0u) &&
                           host_full(up_name, hu_fin) && hu_fin.dtype == DType::Q8_0;
  DevWeight up_w = load_full(up_name, width, lowrank, ppool_, "output_hc_up.weight", !want_fin_q8);
  DevWeight down_w =
      load_full(down_name, lowrank, width, ppool_, "output_hc_down.weight", !want_fin_q8);
  const bool use_fin_q8 = want_fin_q8 && up_w.raw != nullptr && up_w.dtype == DType::Q8_0 &&
                          down_w.raw != nullptr && down_w.dtype == DType::Q8_0;
  const float* up_f32 = use_fin_q8 ? nullptr : ensure_f32(up_w, ppool_, "output_hc_up.weight");
  const float* down_f32 = use_fin_q8 ? nullptr : ensure_f32(down_w, ppool_, "output_hc_down.weight");

  lpool_.reset();
  float* d_finals = lalloc(M * static_cast<std::size_t>(hidden), "cbm_finals");
  for (std::size_t m = 0; m < M; ++m) {
    float* dst = d_finals + m * static_cast<std::size_t>(hidden);
    if (use_fin_q8) {
      kernels::gpu_hc_read_q8_with_scratch(stacks_[m], nm, up_w.raw, down_w.raw, nullptr, streams,
                                           hidden, lowrank, hc_off, g_.eps, dst, xn_, lo_, nullptr,
                                           nullptr);
    } else {
      kernels::gpu_hc_read_with_scratch(stacks_[m], nm, up_f32, down_f32, nullptr, streams, hidden,
                                        lowrank, hc_off, g_.eps, dst, xn_, lo_, gate_, nullptr,
                                        nullptr);
    }
  }

  const std::string lm_name = adapter_->tensor_name(p_, 0, arch::TensorRole::LmHead);
  const WInfo lm = get_weight(lm_name, g_.vocab, hidden, ppool_, "lm_head");
  const std::uint64_t nloc = lm.local_rows;
  float* d_local_all = lalloc(M * static_cast<std::size_t>(nloc), "cbm_lm_local");
  gemv_multi_dev(lm.w, d_finals, mtok, d_local_all);

  const std::size_t tp_sz = static_cast<std::size_t>(tp_.tp());
  const int rt_dev = rt_.options().topology.device_ids.empty()
                         ? static_cast<int>(rt_.rank())
                         : rt_.options().topology.device_ids[rt_.rank()];

  constexpr std::size_t kPairFloats = 4;
  const std::size_t loc_pairs_n = M * kPairFloats;
  float* d_pair_local = lalloc(loc_pairs_n, "cbm_pair_loc");
  for (std::size_t m = 0; m < M; ++m) {
    k_local_topk_f32<<<1, 256, 0, 0>>>(
        d_local_all + m * static_cast<std::size_t>(nloc), static_cast<std::uint32_t>(nloc),
        static_cast<std::uint32_t>(lm.rows_begin), 1, static_cast<int>(kPairFloats),
        d_pair_local + m * kPairFloats);
  }
  ck(cudaGetLastError(), "cb_mtp_batch lm_head topk");

  std::vector<int> y(M, 0);
  if (lm.mode == parallel::TpShardMode::RowSplit && tp_sz > 1) {
    float* d_pair_whole = lalloc(loc_pairs_n * tp_sz, "cbm_pair_all");
    DeviceBuffer lb(d_pair_local, loc_pairs_n * sizeof(float), rt_dev);
    DeviceBuffer wb(d_pair_whole, loc_pairs_n * tp_sz * sizeof(float), rt_dev);
    parallel::tp_allgather_rows(rt_, lb, wb);
    std::vector<float> h_pairs(loc_pairs_n * tp_sz, 0.0f);
    ck(cudaMemcpyAsync(h_pairs.data(), d_pair_whole, h_pairs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "cb_mtp_batch pair D2H");
    ck(cudaStreamSynchronize(0), "cb_mtp_batch pair sync");
    for (std::size_t m = 0; m < M; ++m) {
      float best_v = -1.0e30f;
      std::uint32_t best_id = 0xFFFFFFFFu;
      for (std::size_t r = 0; r < tp_sz; ++r) {
        const float* base = h_pairs.data() + (r * M + m) * kPairFloats;
        const float v = base[0];
        std::uint32_t gid = 0xFFFFFFFFu;
        std::memcpy(&gid, &base[1], sizeof(std::uint32_t));
        if (gid != 0xFFFFFFFFu && gid < g_.vocab && !std::isnan(v) &&
            (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && gid < best_id))) {
          best_v = v;
          best_id = gid;
        }
      }
      y[m] = static_cast<int>(best_id == 0xFFFFFFFFu ? 0u : best_id);
    }
  } else {
    std::vector<float> h_pairs(loc_pairs_n, 0.0f);
    ck(cudaMemcpyAsync(h_pairs.data(), d_pair_local, h_pairs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, 0),
       "cb_mtp_batch pair D2H single");
    ck(cudaStreamSynchronize(0), "cb_mtp_batch pair sync single");
    for (std::size_t m = 0; m < M; ++m) {
      std::uint32_t gid = 0;
      std::memcpy(&gid, &h_pairs[m * kPairFloats + 1], sizeof(std::uint32_t));
      y[m] = static_cast<int>(gid);
    }
  }

  if (dev_route_ && dr_err_ != nullptr) {
    std::int32_t h_err = 0;
    ck(cudaMemcpy(&h_err, dr_err_, sizeof(std::int32_t), cudaMemcpyDeviceToHost),
       "cb_mtp_batch dr_err D2H");
    if (h_err != 0) {
      throw Error(Error::Code::InvalidArgument,
                  "gpu_model tp cb_mtp_batch: devroute expert id out of range");
    }
  }

  // 逐槽独立贪心验证、精确 GDN/PLE 回滚与 blk.40 CUDA Graph 草稿
  if (out_tokens != nullptr) out_tokens->resize(B);
  if (out_next_drafts != nullptr) out_next_drafts->resize(B);
  if (out_accepted != nullptr) out_accepted->assign(B, 0);

  const int saved_slot = active_tp_slot_ref();
  try {
    for (std::size_t b = 0; b < B; ++b) {
      const int sid = slot_ids[b];
      const std::size_t base_m = b * static_cast<std::size_t>(n_verify);
      std::uint32_t acc = 0;
      while (acc < k_in && y[base_m + acc] == tokens_[base_m + acc + 1u]) {
        ++acc;
      }
      if (out_tokens != nullptr) {
        (*out_tokens)[b].assign(y.begin() + static_cast<std::ptrdiff_t>(base_m),
                                y.begin() + static_cast<std::ptrdiff_t>(base_m + acc + 1u));
      }
      if (out_accepted != nullptr) (*out_accepted)[b] = acc;

      const std::uint32_t new_pos = positions[b] + acc + 1u;
      TpStateCache& sc = tp_state_cache_for(sid);
      TpMtpRuntime& mtp_b = tp_mtp_runtime_for(sid);
      if (acc < k_in) {
        const std::size_t conv_bytes = static_cast<std::size_t>(sc.conv_n) * sizeof(float);
        const std::size_t ssm_bytes = static_cast<std::size_t>(sc.ssm_n) * sizeof(float);
        for (std::uint32_t l = 0; l < g_.n_layers; ++l) {
          if (g_.layer_full[l]) continue;
          if (conv_bytes > 0) {
            ck(cudaMemcpyAsync(sc.layers[l].conv, mtp_b.snap_conv[acc][l], conv_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "cb_mtp_batch rollback conv");
          }
          if (ssm_bytes > 0) {
            ck(cudaMemcpyAsync(sc.layers[l].ssm, mtp_b.snap_ssm[acc][l], ssm_bytes,
                               cudaMemcpyDeviceToDevice, 0),
               "cb_mtp_batch rollback ssm");
          }
        }
        if (ple_env && ples[b]->active()) {
          ples[b]->commit_snapshot_to_state(acc, slot_states[sid]);
        }
      } else if (ple_env && ples[b]->active()) {
        ples[b]->commit_to_state(slot_states[sid]);
      }
      sc.cached_position = new_pos;
      slot_states[sid].position = new_pos;

      // 切换到槽位 sid 执行 blk.40 KV catch-up + next_k_draft[b] 步草稿（复用 M18-4 Graph）
      active_tp_slot_ref() = sid;
      pos_base_ = positions[b];
      bool loaded_blk40 = false;
      for (std::uint32_t j = 0; j < acc; ++j) {
        run_mtp_one(stacks_[base_m + j], y[base_m + j], positions[b] + j, /*kv_only=*/true,
                    nullptr, nullptr, /*preload_weights=*/!loaded_blk40);
        loaded_blk40 = true;
      }
      if (out_next_drafts != nullptr) (*out_next_drafts)[b].clear();
      int prev_tok = y[base_m + acc];
      const std::uint32_t kd_b = next_k_draft[b];
      for (std::uint32_t i = 0; i < kd_b; ++i) {
        int d_tok = 0;
        const float* in_stack = (i == 0) ? stacks_[base_m + acc] : mtp_b.d_mtp_stack;
        run_mtp_one(in_stack, prev_tok, positions[b] + acc + i, /*kv_only=*/false,
                    mtp_b.d_mtp_stack, &d_tok, /*preload_weights=*/!loaded_blk40);
        loaded_blk40 = true;
        if (out_next_drafts != nullptr) (*out_next_drafts)[b].push_back(d_tok);
        prev_tok = d_tok;
      }
      if (kd_b == 0 && tp_mtp_graph_cache().stream != nullptr) {
        ck(cudaStreamSynchronize(tp_mtp_graph_cache().stream), "cb_mtp_batch graph sync");
      }
    }
    active_tp_slot_ref() = saved_slot;
  } catch (...) {
    active_tp_slot_ref() = saved_slot;
    throw;
  }
  ck(cudaStreamSynchronize(0), "cb_mtp_batch final sync");
  return true;
}

void gpu_mtp_batch_step_tp(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                           const std::vector<int>& slot_ids,
                           const std::vector<int>& flat_verify_tokens,
                           const std::vector<std::uint32_t>& positions, std::uint32_t n_verify,
                           const std::vector<std::uint32_t>& next_k_draft,
                           std::vector<GpuModelState>& slot_states,
                           std::vector<std::vector<int>>* out_tokens,
                           std::vector<std::vector<int>>* out_next_drafts,
                           std::vector<std::uint32_t>* out_accepted,
                           const parallel::TpWeightProvider& tp, const parallel::RankRuntime& rt) {
  const std::size_t B = slot_ids.size();
  if (B == 0) return;
  if (positions.size() != B || next_k_draft.size() != B || n_verify == 0 ||
      flat_verify_tokens.size() != B * static_cast<std::size_t>(n_verify)) {
    throw Error(Error::Code::InvalidArgument, "gpu_mtp_batch_step_tp: mismatched vector sizes");
  }
  if (B >= 2 && B <= static_cast<std::size_t>(kMaxTpSlots) && n_verify >= 2 && slot_ids[0] >= 0 &&
      static_cast<std::size_t>(slot_ids[0]) < slot_states.size()) {
    TpFastForward ff(g, p, w, tp, rt, flat_verify_tokens, slot_states[slot_ids[0]], nullptr,
                     nullptr);
    bool ran = false;
    try {
      ran = ff.run_mtp_batch_step(slot_ids, positions, n_verify, next_k_draft, slot_states,
                                  out_tokens, out_next_drafts, out_accepted);
    } catch (...) {
      cudaStreamSynchronize(0);
      throw;
    }
    if (ran) return;
  }
  // 回退路径：逐槽位调用 gpu_mtp_step_tp（自动扩容或单槽处理）
  const int saved_slot = active_tp_slot_ref();
  if (out_tokens != nullptr) out_tokens->resize(B);
  if (out_next_drafts != nullptr) out_next_drafts->resize(B);
  if (out_accepted != nullptr) out_accepted->assign(B, 0);
  try {
    for (std::size_t b = 0; b < B; ++b) {
      const int sid = slot_ids[b];
      gpu_tp_select_slot(sid);
      std::vector<int> vtoks(
          flat_verify_tokens.begin() + static_cast<std::ptrdiff_t>(b * n_verify),
          flat_verify_tokens.begin() + static_cast<std::ptrdiff_t>((b + 1) * n_verify));
      std::vector<int> ot, nd;
      std::uint32_t acc = 0;
      gpu_mtp_step_tp(g, p, w, vtoks, next_k_draft[b], slot_states[sid], &ot, &nd, &acc, tp, rt,
                      nullptr);
      if (out_tokens != nullptr) (*out_tokens)[b] = std::move(ot);
      if (out_next_drafts != nullptr) (*out_next_drafts)[b] = std::move(nd);
      if (out_accepted != nullptr) (*out_accepted)[b] = acc;
    }
    active_tp_slot_ref() = saved_slot;
  } catch (...) {
    active_tp_slot_ref() = saved_slot;
    throw;
  }
}

void gpu_tp_select_slot(int slot_id) {
  if (slot_id < 0 || slot_id >= kMaxTpSlots) {
    throw Error(Error::Code::InvalidArgument, "gpu_tp_select_slot: slot_id out of range",
                std::to_string(slot_id));
  }
  active_tp_slot_ref() = slot_id;
}

namespace {

struct TpPrefixEntry {
  int device = -1;
  std::uint64_t geom_hash = 0;
  bool valid = false;
  std::uint32_t n_layers = 0;
  std::uint32_t pos = 0;
  std::uint32_t kv_local_dim = 0;
  std::uint32_t rep_dim = 0;
  std::uint32_t idx_dim = 0;
  std::uint32_t conv_n = 0;
  std::uint32_t ssm_n = 0;
  bool indexer = false;
  bool kv_fp16 = false;
  bool plan_known = false;
  std::uint32_t plan_heads_local = 0;
  std::uint32_t plan_kv_heads_local = 0;
  std::uint32_t plan_q_head_base = 0;
  std::uint32_t plan_kv_head_base = 0;
  std::uint32_t plan_gqa = 0;
  std::vector<bool> layer_full;
  std::vector<TpStateLayerDev> layers;
  GpuModelState::PleState ple;
};

TpPrefixEntry& tp_prefix_entry_for(int cache_id) {
  static TpPrefixEntry entries[kMaxTpPrefixEntries];
  if (cache_id < 0 || cache_id >= kMaxTpPrefixEntries) {
    throw Error(Error::Code::InvalidArgument, "tp_prefix_entry_for: cache_id out of range",
                std::to_string(cache_id));
  }
  return entries[cache_id];
}

void tp_prefix_entry_free(TpPrefixEntry& e) {
  int cur_dev = -1;
  (void)cudaGetDevice(&cur_dev);
  const bool switched = (e.device >= 0 && cur_dev >= 0 && e.device != cur_dev);
  if (switched) (void)cudaSetDevice(e.device);
  for (auto& l : e.layers) {
    if (l.conv != nullptr) cudaFree(l.conv);
    if (l.ssm != nullptr) cudaFree(l.ssm);
    if (l.keys != nullptr) cudaFree(l.keys);
    if (l.values != nullptr) cudaFree(l.values);
    if (l.rep_keys != nullptr) cudaFree(l.rep_keys);
    if (l.rep_values != nullptr) cudaFree(l.rep_values);
    if (l.keys_f16 != nullptr) cudaFree(l.keys_f16);
    if (l.values_f16 != nullptr) cudaFree(l.values_f16);
    if (l.indexer != nullptr) cudaFree(l.indexer);
  }
  if (switched) (void)cudaSetDevice(cur_dev);
  e.layers.clear();
  e.layer_full.clear();
  e.ple = {};
  e.valid = false;
  e.pos = 0;
}

}  // namespace

void gpu_tp_reset_active_slot() {
  TpStateCache& sc = tp_state_cache();
  if (sc.kv_paged) {
    tp_paged_kv_release_blocks(sc);
    if (sc.indexer && sc.idx_cap_pos > 8192u && sc.device >= 0) {
      int cur_dev = -1;
      (void)cudaGetDevice(&cur_dev);
      const bool sw = (cur_dev >= 0 && cur_dev != sc.device);
      if (sw) (void)cudaSetDevice(sc.device);
      for (auto& l : sc.layers) {
        if (l.indexer != nullptr) {
          cudaFree(l.indexer);
          l.indexer = nullptr;
        }
      }
      if (sw) (void)cudaSetDevice(cur_dev);
      sc.idx_cap_pos = 0;
      ++sc.alloc_gen;
    }
  }
  sc.valid = false;
  sc.cached_position = 0;
  sc.resident_owned = false;
  sc.resident_owner = nullptr;
  sc.resident_host_pos = 0;
  TpMtpRuntime& mtp = tp_mtp_runtime();
  if (mtp.cap_pos > 8192u) {
    int cur_dev = -1;
    (void)cudaGetDevice(&cur_dev);
    mtp.free_kv(cur_dev);
  }
}

void gpu_tp_prefix_save(int cache_id, const GpuModelState& st) {
  TpPrefixEntry& dst = tp_prefix_entry_for(cache_id);
  const TpStateCache& src = tp_state_cache();
  if (!src.valid || src.cached_position == 0 || src.layers.size() != src.n_layers) {
    throw Error(Error::Code::Contract, "gpu_tp_prefix_save: active slot state cache not ready");
  }
  tp_prefix_entry_free(dst);
  int cur_dev = -1;
  (void)cudaGetDevice(&cur_dev);
  const bool switched = (src.device >= 0 && cur_dev >= 0 && src.device != cur_dev);
  if (switched) ck(cudaSetDevice(src.device), "prefix_save setDevice");

  dst.device = src.device;
  dst.geom_hash = src.geom_hash;
  dst.n_layers = src.n_layers;
  dst.pos = src.cached_position;
  dst.kv_local_dim = src.kv_local_dim;
  dst.rep_dim = src.rep_dim;
  dst.idx_dim = src.idx_dim;
  dst.conv_n = src.conv_n;
  dst.ssm_n = src.ssm_n;
  dst.indexer = src.indexer;
  dst.kv_fp16 = src.kv_fp16;
  dst.plan_known = src.plan_known;
  dst.plan_heads_local = src.plan_heads_local;
  dst.plan_kv_heads_local = src.plan_kv_heads_local;
  dst.plan_q_head_base = src.plan_q_head_base;
  dst.plan_kv_head_base = src.plan_kv_head_base;
  dst.plan_gqa = src.plan_gqa;
  dst.layer_full = src.layer_full;
  dst.ple = st.ple;
  dst.layers.assign(src.n_layers, TpStateLayerDev{});

  const std::size_t p = static_cast<std::size_t>(dst.pos);
  for (std::uint32_t l = 0; l < src.n_layers; ++l) {
    const TpStateLayerDev& sl = src.layers[l];
    TpStateLayerDev& dl = dst.layers[l];
    if (src.layer_full[l]) {
      if (src.kv_fp16) {
        const std::size_t b16 = p * src.kv_local_dim * sizeof(__half);
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.keys_f16), b16), "prefix_save k16");
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.values_f16), b16), "prefix_save v16");
        if (src.kv_paged && src.d_block_table != nullptr) {
          const std::size_t tot = p * src.kv_local_dim;
          const unsigned int blks = static_cast<unsigned int>((tot + 255u) / 256u);
          copy_kv_f16_paged_to_contig_kernel<<<blks, 256, 0, nullptr>>>(
              sl.keys_f16, sl.values_f16, dl.keys_f16, dl.values_f16, src.d_block_table,
              static_cast<int>(src.page_block_size), p, src.kv_local_dim);
          ck(cudaGetLastError(), "prefix_save paged->contig k16");
        } else {
          ck(cudaMemcpyAsync(dl.keys_f16, sl.keys_f16, b16, cudaMemcpyDeviceToDevice, 0),
             "prefix_save copy k16");
          ck(cudaMemcpyAsync(dl.values_f16, sl.values_f16, b16, cudaMemcpyDeviceToDevice, 0),
             "prefix_save copy v16");
        }
      } else {
        const std::size_t bkv = p * src.kv_local_dim * sizeof(float);
        const std::size_t brep = p * src.rep_dim * sizeof(float);
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.keys), bkv), "prefix_save k");
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.values), bkv), "prefix_save v");
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.rep_keys), brep), "prefix_save rk");
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.rep_values), brep), "prefix_save rv");
        ck(cudaMemcpyAsync(dl.keys, sl.keys, bkv, cudaMemcpyDeviceToDevice, 0), "prefix_save cp k");
        ck(cudaMemcpyAsync(dl.values, sl.values, bkv, cudaMemcpyDeviceToDevice, 0),
           "prefix_save cp v");
        ck(cudaMemcpyAsync(dl.rep_keys, sl.rep_keys, brep, cudaMemcpyDeviceToDevice, 0),
           "prefix_save cp rk");
        ck(cudaMemcpyAsync(dl.rep_values, sl.rep_values, brep, cudaMemcpyDeviceToDevice, 0),
           "prefix_save cp rv");
      }
      if (src.indexer) {
        const std::size_t bi = p * src.idx_dim * sizeof(float);
        ck(cudaMalloc(reinterpret_cast<void**>(&dl.indexer), bi), "prefix_save idx");
        ck(cudaMemcpyAsync(dl.indexer, sl.indexer, bi, cudaMemcpyDeviceToDevice, 0),
           "prefix_save cp idx");
      }
    } else {
      const std::size_t bc = static_cast<std::size_t>(src.conv_n) * sizeof(float);
      const std::size_t bs = static_cast<std::size_t>(src.ssm_n) * sizeof(float);
      ck(cudaMalloc(reinterpret_cast<void**>(&dl.conv), bc), "prefix_save conv");
      ck(cudaMalloc(reinterpret_cast<void**>(&dl.ssm), bs), "prefix_save ssm");
      ck(cudaMemcpyAsync(dl.conv, sl.conv, bc, cudaMemcpyDeviceToDevice, 0), "prefix_save cp conv");
      ck(cudaMemcpyAsync(dl.ssm, sl.ssm, bs, cudaMemcpyDeviceToDevice, 0), "prefix_save cp ssm");
    }
  }
  ck(cudaStreamSynchronize(0), "prefix_save sync");
  if (switched) (void)cudaSetDevice(cur_dev);
  dst.valid = true;
}

std::uint32_t gpu_tp_prefix_restore(int cache_id, GpuModelState& st) {
  const TpPrefixEntry& src = tp_prefix_entry_for(cache_id);
  if (!src.valid || src.pos == 0 || src.layers.size() != src.n_layers) {
    throw Error(Error::Code::Contract, "gpu_tp_prefix_restore: prefix cache entry invalid");
  }
  TpStateCache& sc = tp_state_cache();
  int cur_dev = -1;
  (void)cudaGetDevice(&cur_dev);
  const bool switched = (src.device >= 0 && cur_dev >= 0 && src.device != cur_dev);
  if (switched) ck(cudaSetDevice(src.device), "prefix_restore setDevice");

  const std::uint32_t paged_blk_sz = parse_paged_kv_block_size();
  const bool want_kv_paged = src.kv_fp16 && parse_paged_kv_enabled() && src.device >= 0 &&
                             src.device < kMaxPagedDevices &&
                             tp_paged_kv_pool(src.device).ensure_init(
                                 src.device, src.layer_full, src.kv_local_dim, paged_blk_sz,
                                 parse_paged_kv_budget_mb());
  const bool layout_match =
      (sc.device == src.device && sc.geom_hash == src.geom_hash && sc.n_layers == src.n_layers &&
       sc.kv_local_dim == src.kv_local_dim && sc.rep_dim == src.rep_dim &&
       sc.idx_dim == src.idx_dim && sc.conv_n == src.conv_n && sc.ssm_n == src.ssm_n &&
       sc.indexer == src.indexer && sc.kv_fp16 == src.kv_fp16 && sc.kv_paged == want_kv_paged &&
       (!want_kv_paged || sc.page_block_size == paged_blk_sz) &&
       sc.layers.size() == src.n_layers);
  if (!layout_match) {
    tp_state_cache_free_buffers(sc, src.device);
    sc.device = src.device;
    sc.geom_hash = src.geom_hash;
    sc.n_layers = src.n_layers;
    sc.kv_local_dim = src.kv_local_dim;
    sc.rep_dim = src.rep_dim;
    sc.idx_dim = src.idx_dim;
    sc.conv_n = src.conv_n;
    sc.ssm_n = src.ssm_n;
    sc.indexer = src.indexer;
    sc.kv_fp16 = src.kv_fp16;
    sc.kv_paged = want_kv_paged;
    sc.page_block_size = want_kv_paged ? paged_blk_sz : 0u;
    sc.plan_known = src.plan_known;
    sc.plan_heads_local = src.plan_heads_local;
    sc.plan_kv_heads_local = src.plan_kv_heads_local;
    sc.plan_q_head_base = src.plan_q_head_base;
    sc.plan_kv_head_base = src.plan_kv_head_base;
    sc.plan_gqa = src.plan_gqa;
    sc.layer_full = src.layer_full;
    sc.layers.assign(src.n_layers, TpStateLayerDev{});
    sc.cap_pos = 0;
    sc.idx_cap_pos = 0;
  }

  const std::uint32_t need_cap = src.pos + 256u;
  if (sc.kv_paged) {
    tp_paged_kv_release_blocks(sc);
    TpPagedKvPool& pool = tp_paged_kv_pool(src.device);
    for (std::uint32_t l = 0; l < src.n_layers; ++l) {
      TpStateLayerDev& dl = sc.layers[l];
      if (src.layer_full[l]) {
        dl.keys_f16 = pool.k_layer(l);
        dl.values_f16 = pool.v_layer(l);
      } else {
        if (dl.conv == nullptr) {
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.conv),
                        static_cast<std::size_t>(src.conv_n) * sizeof(float)),
             "prefix_restore conv");
        }
        if (dl.ssm == nullptr) {
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.ssm),
                        static_cast<std::size_t>(src.ssm_n) * sizeof(float)),
             "prefix_restore ssm");
        }
      }
    }
    if (!tp_paged_kv_ensure_blocks(sc, src.pos, src.device)) {
      throw Error(Error::Code::InvalidArgument,
                  "gpu_tp_prefix_restore: out of paged KV blocks");
    }
    if (src.indexer && src.pos > sc.idx_cap_pos) {
      tp_paged_kv_ensure_indexer(sc, src.pos, false);
    }
  } else if (sc.cap_pos < src.pos) {
    for (std::uint32_t l = 0; l < src.n_layers; ++l) {
      TpStateLayerDev& dl = sc.layers[l];
      if (src.layer_full[l]) {
        if (src.kv_fp16) {
          if (dl.keys_f16 != nullptr) cudaFree(dl.keys_f16);
          if (dl.values_f16 != nullptr) cudaFree(dl.values_f16);
          const std::size_t b16 =
              static_cast<std::size_t>(need_cap) * src.kv_local_dim * sizeof(__half);
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.keys_f16), b16), "prefix_restore k16");
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.values_f16), b16), "prefix_restore v16");
        } else {
          if (dl.keys != nullptr) cudaFree(dl.keys);
          if (dl.values != nullptr) cudaFree(dl.values);
          if (dl.rep_keys != nullptr) cudaFree(dl.rep_keys);
          if (dl.rep_values != nullptr) cudaFree(dl.rep_values);
          const std::size_t bkv =
              static_cast<std::size_t>(need_cap) * src.kv_local_dim * sizeof(float);
          const std::size_t brep =
              static_cast<std::size_t>(need_cap) * src.rep_dim * sizeof(float);
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.keys), bkv), "prefix_restore k");
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.values), bkv), "prefix_restore v");
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.rep_keys), brep), "prefix_restore rk");
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.rep_values), brep), "prefix_restore rv");
        }
        if (src.indexer) {
          if (dl.indexer != nullptr) cudaFree(dl.indexer);
          const std::size_t bi = static_cast<std::size_t>(need_cap) * src.idx_dim * sizeof(float);
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.indexer), bi), "prefix_restore idx");
        }
      } else {
        if (dl.conv == nullptr) {
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.conv),
                        static_cast<std::size_t>(src.conv_n) * sizeof(float)),
             "prefix_restore conv");
        }
        if (dl.ssm == nullptr) {
          ck(cudaMalloc(reinterpret_cast<void**>(&dl.ssm),
                        static_cast<std::size_t>(src.ssm_n) * sizeof(float)),
             "prefix_restore ssm");
        }
      }
    }
    sc.cap_pos = need_cap;
    ++sc.alloc_gen;
  }

  const std::size_t p = static_cast<std::size_t>(src.pos);
  for (std::uint32_t l = 0; l < src.n_layers; ++l) {
    const TpStateLayerDev& sl = src.layers[l];
    TpStateLayerDev& dl = sc.layers[l];
    if (src.layer_full[l]) {
      if (src.kv_fp16) {
        if (sc.kv_paged && sc.d_block_table != nullptr) {
          const std::size_t tot = p * src.kv_local_dim;
          const unsigned int blks = static_cast<unsigned int>((tot + 255u) / 256u);
          copy_kv_f16_contig_to_paged_kernel<<<blks, 256, 0, nullptr>>>(
              sl.keys_f16, sl.values_f16, dl.keys_f16, dl.values_f16, sc.d_block_table,
              static_cast<int>(sc.page_block_size), p, src.kv_local_dim);
          ck(cudaGetLastError(), "prefix_restore contig->paged k16");
        } else {
          const std::size_t b16 = p * src.kv_local_dim * sizeof(__half);
          ck(cudaMemcpyAsync(dl.keys_f16, sl.keys_f16, b16, cudaMemcpyDeviceToDevice, 0),
             "prefix_restore cp k16");
          ck(cudaMemcpyAsync(dl.values_f16, sl.values_f16, b16, cudaMemcpyDeviceToDevice, 0),
             "prefix_restore cp v16");
        }
      } else {
        const std::size_t bkv = p * src.kv_local_dim * sizeof(float);
        const std::size_t brep = p * src.rep_dim * sizeof(float);
        ck(cudaMemcpyAsync(dl.keys, sl.keys, bkv, cudaMemcpyDeviceToDevice, 0),
           "prefix_restore cp k");
        ck(cudaMemcpyAsync(dl.values, sl.values, bkv, cudaMemcpyDeviceToDevice, 0),
           "prefix_restore cp v");
        ck(cudaMemcpyAsync(dl.rep_keys, sl.rep_keys, brep, cudaMemcpyDeviceToDevice, 0),
           "prefix_restore cp rk");
        ck(cudaMemcpyAsync(dl.rep_values, sl.rep_values, brep, cudaMemcpyDeviceToDevice, 0),
           "prefix_restore cp rv");
      }
      if (src.indexer) {
        const std::size_t bi = p * src.idx_dim * sizeof(float);
        ck(cudaMemcpyAsync(dl.indexer, sl.indexer, bi, cudaMemcpyDeviceToDevice, 0),
           "prefix_restore cp idx");
      }
    } else {
      const std::size_t bc = static_cast<std::size_t>(src.conv_n) * sizeof(float);
      const std::size_t bs = static_cast<std::size_t>(src.ssm_n) * sizeof(float);
      ck(cudaMemcpyAsync(dl.conv, sl.conv, bc, cudaMemcpyDeviceToDevice, 0),
         "prefix_restore cp conv");
      ck(cudaMemcpyAsync(dl.ssm, sl.ssm, bs, cudaMemcpyDeviceToDevice, 0),
         "prefix_restore cp ssm");
    }
  }
  ck(cudaStreamSynchronize(0), "prefix_restore sync");
  if (switched) (void)cudaSetDevice(cur_dev);

  // 将 host GpuModelState 置为与 resident_host_pos=0 一致的空宿主形状，
  // 避免未分片 reset 尺寸（如 GDN conv_hist=24576 vs sharded=6144）导致 tp_state_host_shape_ok 误判未命中。
  for (std::uint32_t l = 0; l < src.n_layers; ++l) {
    if (src.layer_full[l]) {
      if (l < st.full.size()) {
        st.full[l].keys.clear();
        st.full[l].values.clear();
        st.full[l].indexer_keys.clear();
      }
    } else if (l < st.gdn.size()) {
      st.gdn[l].conv_hist.clear();
      st.gdn[l].ssm.clear();
    }
  }
  tp_state_shadow_from_host(sc, st);
  sc.cached_position = src.pos;
  sc.valid = true;
  sc.resident_owned = true;
  sc.resident_owner = &st;
  sc.resident_host_pos = 0;
  st.position = src.pos;
  st.ple = src.ple;
  return src.pos;
}

}  // namespace pt10::model
