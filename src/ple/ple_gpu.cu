// SPDX-License-Identifier: Apache-2.0
// PLE GPU 基础模块实现（owner: worker-ple，M4-3 T-9；接口见 ple_gpu.hpp）。
//
// 设备内核（全部自写，语义逐项对齐 src/ple/ple_forward.cpp 的 CPU 参考）：
//   * decode_q8_0_rows_kernel：Q8_0 行解码（与 ple_internal.hpp dequant_row_q8_0 同式：
//     block = {FP16 d, int8 qs[32]} 34 B，out = d * q）。
//   * matvec_kernel：行主权重 matvec，权重 dtype 支持 F32/BF16/F16（device 内解码）。
//   * sum_squares_kernel：value 的 mean(x^2)（groupnorm 统计量）。
//   * groupnorm_kernel：逐流 RMSNorm（gamma = offset + w，offset = unit_offset ? 1 : 0）。
//   * gate_norm_kernel：逐流 s = dot(k,q)/sqrt(hidden)、signed-sqrt gate、归一化 G（N）。
//   * conv_stack_history_kernel：depthwise dilated causal conv（taps，oldest first）+
//     SiLU + stack += G + conv + 同线程内 history 左移推进（每线程独占一个通道列，无跨线程冲突）。
// 全部在 legacy default stream（0）上按序执行；不开 fast math；-ffp-contract=off。
#include "ple_gpu.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace pt10::ple::gpu {
namespace {

constexpr int kBlockThreads = 256;

bool fail(std::string& err, const std::string& what) {
  if (err.empty()) err = "PLE gpu: " + what;
  return false;
}

std::size_t dtype_bytes(PleGpuDType d) {
  switch (d) {
    case PleGpuDType::F32:
      return 4;
    case PleGpuDType::BF16:
    case PleGpuDType::F16:
      return 2;
  }
  return 0;
}

bool dtype_valid(PleGpuDType d) {
  return d == PleGpuDType::F32 || d == PleGpuDType::BF16 || d == PleGpuDType::F16;
}

// ---------------------------------------------------------------------------
// Device 权重解码（PleGpuDType 与 kernel 参数编码一致：0=F32, 1=BF16, 2=F16）
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_bits_to_float(unsigned short h) {
  const unsigned int bits = static_cast<unsigned int>(h) << 16U;
  return __uint_as_float(bits);
}

__device__ __forceinline__ float f16_bits_to_float(unsigned short h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(__half(raw));
}

__device__ __forceinline__ float load_weight(const void* w, int dtype, long long idx) {
  if (dtype == 0) {
    return static_cast<const float*>(w)[idx];
  }
  if (dtype == 1) {
    return bf16_bits_to_float(static_cast<const unsigned short*>(w)[idx]);
  }
  return f16_bits_to_float(static_cast<const unsigned short*>(w)[idx]);
}

// ---------------------------------------------------------------------------
// 块内归约（256 线程 = 8 warp；任意 ≤ 1024 线程都可用，smem 长度 32）
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  __syncthreads();  // 保证上一轮 smem[0] 已被所有线程读走
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  const unsigned int nwarps = (blockDim.x + 31u) >> 5u;
  float total = (tid < nwarps) ? smem[tid] : 0.0f;
  if (warp == 0) {
    total = warp_reduce_sum(total);
    if (tid == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Q8_0 行解码：一个 block 一行，block 128 线程按列跨步；rows 里已是压紧的选中行。
__global__ void decode_q8_0_rows_kernel(const unsigned char* __restrict__ rows,
                                        long long row_stride, long long cols, long long n_rows,
                                        float* __restrict__ out) {
  const long long r = static_cast<long long>(blockIdx.x);
  if (r >= n_rows) return;
  const unsigned char* rowp = rows + r * row_stride;
  for (long long col = static_cast<long long>(threadIdx.x); col < cols;
       col += static_cast<long long>(blockDim.x)) {
    const unsigned char* blk = rowp + (col / 32) * 34;
    const unsigned short d16 = static_cast<unsigned short>(
        static_cast<unsigned short>(blk[0]) | (static_cast<unsigned short>(blk[1]) << 8));
    const float d = f16_bits_to_float(d16);
    const signed char q = static_cast<signed char>(blk[2 + (col % 32)]);
    out[r * cols + col] = d * static_cast<float>(q);
  }
}

// 行主权重 matvec：y[row] = sum_j W[row*cols + j] * x[j]；一个 block 一行。
__global__ void matvec_kernel(const void* __restrict__ w, int dtype, long long rows,
                              long long cols, const float* __restrict__ x,
                              float* __restrict__ y) {
  const long long row = static_cast<long long>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float smem[32];
  const long long base = row * cols;
  float acc = 0.0f;
  for (long long j = static_cast<long long>(threadIdx.x); j < cols;
       j += static_cast<long long>(blockDim.x)) {
    acc += load_weight(w, dtype, base + j) * x[j];
  }
  acc = block_reduce_sum(acc, smem);
  if (threadIdx.x == 0) y[row] = acc;
}

// value 的 mean(x^2)（单个标量写 out[0]）。
__global__ void sum_squares_kernel(const float* __restrict__ x, long long n,
                                   float* __restrict__ out) {
  __shared__ float smem[32];
  float acc = 0.0f;
  for (long long j = static_cast<long long>(threadIdx.x); j < n;
       j += static_cast<long long>(blockDim.x)) {
    const float v = x[j];
    acc += v * v;
  }
  acc = block_reduce_sum(acc, smem);
  if (threadIdx.x == 0) out[0] = acc / static_cast<float>(n);
}

// 逐流 RMSNorm：out[c,d] = x[c,d] / sqrt(mean_d x^2 + eps) * (offset + w[c,d])。
__global__ void groupnorm_kernel(const float* __restrict__ x, const void* __restrict__ w,
                                 int dtype, long long streams, long long hidden, float offset,
                                 float eps, float* __restrict__ out) {
  __shared__ float smem[32];
  const long long c = static_cast<long long>(blockIdx.x);
  if (c >= streams) return;
  const long long base = c * hidden;
  float acc = 0.0f;
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const float v = x[base + d];
    acc += v * v;
  }
  acc = block_reduce_sum(acc, smem);
  const float scale = 1.0f / sqrtf(acc / static_cast<float>(hidden) + eps);
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const long long idx = base + d;
    out[idx] = x[idx] * scale * (offset + load_weight(w, dtype, idx));
  }
}

// 逐流 gate + 归一化 G：
//   s = dot(k[c], q[c]) / sqrt(hidden)；s' = s==0 ? 0 : sign(s)*sqrt(max(|s|,1e-6))
//   gate = sigmoid(s')；conv_scale = 1/sqrt(gate^2 * vms + eps)
//   normalized[c,d] = gate * value[d] * conv_scale * (offset + norm_conv[c,d])
__global__ void gate_norm_kernel(const float* __restrict__ k, const float* __restrict__ q,
                                 const float* __restrict__ value,
                                 const void* __restrict__ norm_conv, int norm_dtype,
                                 const float* __restrict__ vms, long long streams,
                                 long long hidden, float offset, float eps,
                                 float* __restrict__ gates, float* __restrict__ normalized) {
  __shared__ float smem[32];
  const long long c = static_cast<long long>(blockIdx.x);
  if (c >= streams) return;
  const long long base = c * hidden;
  float dot = 0.0f;
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    dot += k[base + d] * q[base + d];
  }
  dot = block_reduce_sum(dot, smem);
  const float s = dot / sqrtf(static_cast<float>(hidden));
  const float sr = (s == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s);
  const float g = 1.0f / (1.0f + expf(-sr));
  if (threadIdx.x == 0) gates[c] = g;
  const float vms_val = vms[0];
  const float conv_scale = 1.0f / sqrtf(g * g * vms_val + eps);
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const long long idx = base + d;
    normalized[idx] = g * value[d] * conv_scale * (offset + load_weight(norm_conv, norm_dtype, idx));
  }
}

// 每线程一个通道 ch（width 个通道）：
//   sum = Σ_{j=0..taps-1} conv[ch*taps+j] * (j==taps-1 ? N[ch] : history[j*dilation*width+ch])
//   silu = sum / (1 + exp(-sum))；stack[ch] += gates[c]*value[d] + silu
//   然后该通道列 history 左移并写入 N[ch]（线程只碰自己列的 ch，读在写前，安全）。
__global__ void conv_stack_history_kernel(const float* __restrict__ normalized,
                                          const float* __restrict__ value,
                                          const float* __restrict__ gates,
                                          const void* __restrict__ conv_w, int conv_dtype,
                                          float* __restrict__ stack, float* __restrict__ history,
                                          long long width, long long hidden, long long taps,
                                          long long dilation, long long hist_len) {
  const long long ch = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch >= width) return;
  float sum = 0.0f;
  for (long long j = 0; j < taps; ++j) {
    float nval;
    if (j + 1 == taps) {
      nval = normalized[ch];
    } else if (hist_len != 0) {
      nval = history[j * dilation * width + ch];
    } else {
      nval = 0.0f;
    }
    sum += load_weight(conv_w, conv_dtype, ch * taps + j) * nval;
  }
  const float silu = sum / (1.0f + expf(-sum));
  const long long c = ch / hidden;
  const long long d = ch % hidden;
  const float gval = gates[c] * value[d];
  stack[ch] += gval + silu;
  if (hist_len != 0) {
    for (long long r = 0; r + 1 < hist_len; ++r) {
      history[r * width + ch] = history[(r + 1) * width + ch];
    }
    history[(hist_len - 1) * width + ch] = normalized[ch];
  }
}

// ---------------------------------------------------------------------------
// M18-3：PLE 预填批处理内核与 per-device cuBLAS handle
// ---------------------------------------------------------------------------

__global__ void decode_weight_to_f32_kernel(const void* __restrict__ w, int dtype, long long n,
                                            float* __restrict__ out) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = load_weight(w, dtype, idx);
}

__global__ void sum_squares_batch_kernel(const float* __restrict__ x, long long n,
                                         float* __restrict__ out) {
  __shared__ float smem[32];
  const long long t = static_cast<long long>(blockIdx.x);
  const float* xt = x + t * n;
  float acc = 0.0f;
  for (long long j = static_cast<long long>(threadIdx.x); j < n;
       j += static_cast<long long>(blockDim.x)) {
    const float v = xt[j];
    acc += v * v;
  }
  acc = block_reduce_sum(acc, smem);
  if (threadIdx.x == 0) out[t] = acc / static_cast<float>(n);
}

__global__ void groupnorm_batch_kernel(const float* __restrict__ x, const void* __restrict__ w,
                                       int dtype, long long streams, long long hidden, float offset,
                                       float eps, float* __restrict__ out) {
  __shared__ float smem[32];
  const long long c = static_cast<long long>(blockIdx.x);
  const long long t = static_cast<long long>(blockIdx.y);
  if (c >= streams) return;
  const long long width = streams * hidden;
  const long long base = c * hidden;
  const float* xt = x + t * width;
  float* yt = out + t * width;
  float acc = 0.0f;
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const float v = xt[base + d];
    acc += v * v;
  }
  acc = block_reduce_sum(acc, smem);
  const float scale = 1.0f / sqrtf(acc / static_cast<float>(hidden) + eps);
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const long long idx = base + d;
    yt[idx] = xt[idx] * scale * (offset + load_weight(w, dtype, idx));
  }
}

__global__ void groupnorm_ptrs_batch_kernel(float* const* __restrict__ x_ptrs,
                                            const void* __restrict__ w, int dtype,
                                            long long streams, long long hidden, float offset,
                                            float eps, float* __restrict__ out) {
  __shared__ float smem[32];
  const long long c = static_cast<long long>(blockIdx.x);
  const long long t = static_cast<long long>(blockIdx.y);
  if (c >= streams) return;
  const long long width = streams * hidden;
  const long long base = c * hidden;
  const float* xt = x_ptrs[t];
  float* yt = out + t * width;
  float acc = 0.0f;
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const float v = xt[base + d];
    acc += v * v;
  }
  acc = block_reduce_sum(acc, smem);
  const float scale = 1.0f / sqrtf(acc / static_cast<float>(hidden) + eps);
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const long long idx = base + d;
    yt[idx] = xt[idx] * scale * (offset + load_weight(w, dtype, idx));
  }
}

__global__ void gate_norm_batch_kernel(const float* __restrict__ k, const float* __restrict__ q,
                                       const float* __restrict__ value,
                                       const void* __restrict__ norm_conv, int norm_dtype,
                                       const float* __restrict__ vms, long long streams,
                                       long long hidden, float offset, float eps,
                                       float* __restrict__ gates, float* __restrict__ normalized) {
  __shared__ float smem[32];
  const long long c = static_cast<long long>(blockIdx.x);
  const long long t = static_cast<long long>(blockIdx.y);
  if (c >= streams) return;
  const long long width = streams * hidden;
  const long long base = c * hidden;
  const float* kt = k + t * width;
  const float* qt = q + t * width;
  const float* vt = value + t * hidden;
  float* nt = normalized + t * width;
  float dot = 0.0f;
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    dot += kt[base + d] * qt[base + d];
  }
  dot = block_reduce_sum(dot, smem);
  const float s = dot / sqrtf(static_cast<float>(hidden));
  const float sr = (s == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s);
  const float g = 1.0f / (1.0f + expf(-sr));
  if (threadIdx.x == 0) gates[t * streams + c] = g;
  const float vms_val = vms[t];
  const float conv_scale = 1.0f / sqrtf(g * g * vms_val + eps);
  for (long long d = static_cast<long long>(threadIdx.x); d < hidden;
       d += static_cast<long long>(blockDim.x)) {
    const long long idx = base + d;
    nt[idx] = g * vt[d] * conv_scale * (offset + load_weight(norm_conv, norm_dtype, idx));
  }
}

__global__ void conv_stack_batch_kernel(const float* __restrict__ normalized,
                                        const float* __restrict__ value,
                                        const float* __restrict__ gates,
                                        const void* __restrict__ conv_w, int conv_dtype,
                                        float* const* __restrict__ stack_ptrs,
                                        const float* __restrict__ history, long long width,
                                        long long streams, long long hidden, long long taps,
                                        long long dilation, long long hist_len) {
  const long long ch = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long t = static_cast<long long>(blockIdx.y);
  if (ch >= width) return;
  float sum = 0.0f;
  for (long long j = 0; j < taps; ++j) {
    float nval = 0.0f;
    if (j + 1 == taps) {
      nval = normalized[t * width + ch];
    } else if (hist_len != 0) {
      const long long src_t = t - (taps - 1 - j) * dilation;
      if (src_t >= 0) {
        nval = normalized[src_t * width + ch];
      } else {
        nval = history[(hist_len + src_t) * width + ch];
      }
    }
    sum += load_weight(conv_w, conv_dtype, ch * taps + j) * nval;
  }
  const float silu = sum / (1.0f + expf(-sum));
  const long long c = ch / hidden;
  const long long d = ch % hidden;
  const float gval = gates[t * streams + c] * value[t * hidden + d];
  stack_ptrs[t][ch] += gval + silu;
}

__global__ void history_update_batch_kernel(const float* __restrict__ normalized,
                                            float* __restrict__ history, long long width,
                                            long long hist_len, long long m) {
  const long long ch = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch >= width) return;
  for (long long r = 0; r < hist_len; ++r) {
    const long long src_h = r + m;
    if (src_h < hist_len) {
      history[r * width + ch] = history[src_h * width + ch];
    } else {
      history[r * width + ch] = normalized[(src_h - hist_len) * width + ch];
    }
  }
}

bool ple_cublas_handle(cublasHandle_t* out, std::string& err) {
  int dev = 0;
  cudaError_t ce = cudaGetDevice(&dev);
  if (ce != cudaSuccess || dev < 0 || dev >= 16) {
    return fail(err, "PleGpuInjector: cudaGetDevice failed for cuBLAS");
  }
  static std::mutex mu;
  static cublasHandle_t handles[16] = {};
  std::lock_guard<std::mutex> lk(mu);
  if (handles[dev] == nullptr) {
    cublasStatus_t st = cublasCreate(&handles[dev]);
    if (st != CUBLAS_STATUS_SUCCESS) {
      return fail(err, "PleGpuInjector: cublasCreate failed");
    }
    cublasSetStream(handles[dev], nullptr);
  }
  *out = handles[dev];
  return true;
}

// ---------------------------------------------------------------------------
// 主机侧小工具
// ---------------------------------------------------------------------------

bool alloc_floats(std::size_t n, float** out, std::string& err, const char* what) {
  *out = nullptr;
  if (n == 0) return true;
  const std::size_t bytes = n * sizeof(float);
  cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out), bytes);
  if (e != cudaSuccess) {
    return fail(err, std::string("cudaMalloc(") + what + "): " + cudaGetErrorString(e));
  }
  return true;
}

void free_ptr(void** p) {
  if (*p != nullptr) {
    (void)cudaFree(*p);
    *p = nullptr;
  }
}

void free_const_ptr(const void** p) {
  if (*p != nullptr) {
    (void)cudaFree(const_cast<void*>(*p));
    *p = nullptr;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// PleGpuBuffer
// ---------------------------------------------------------------------------

PleGpuBuffer::~PleGpuBuffer() { release(); }

bool PleGpuBuffer::allocate(std::size_t bytes, std::string& err) {
  if (bytes == 0) {
    release();
    return true;
  }
  if (ptr_ != nullptr && size_ >= bytes) return true;
  release();
  void* p = nullptr;
  const cudaError_t e = cudaMalloc(&p, bytes);
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuBuffer::allocate: ") + cudaGetErrorString(e));
  }
  ptr_ = p;
  size_ = bytes;
  return true;
}

void PleGpuBuffer::release() {
  if (ptr_ != nullptr) {
    (void)cudaFree(ptr_);
    ptr_ = nullptr;
  }
  size_ = 0;
}

bool PleGpuBuffer::upload(const void* host, std::size_t bytes, std::string& err) {
  if (bytes == 0) return true;
  if (ptr_ == nullptr || bytes > size_) return fail(err, "PleGpuBuffer::upload: buffer too small");
  if (host == nullptr) return fail(err, "PleGpuBuffer::upload: null host pointer");
  const cudaError_t e = cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice);
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuBuffer::upload: ") + cudaGetErrorString(e));
  }
  return true;
}

bool PleGpuBuffer::download(void* host, std::size_t bytes, std::string& err) const {
  if (bytes == 0) return true;
  if (ptr_ == nullptr || bytes > size_) return fail(err, "PleGpuBuffer::download: buffer too small");
  if (host == nullptr) return fail(err, "PleGpuBuffer::download: null host pointer");
  const cudaError_t e = cudaMemcpy(host, ptr_, bytes, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuBuffer::download: ") + cudaGetErrorString(e));
  }
  return true;
}

// ---------------------------------------------------------------------------
// PleGpuWeightBuffer
// ---------------------------------------------------------------------------

PleGpuWeightBuffer::~PleGpuWeightBuffer() { release(); }

void PleGpuWeightBuffer::release() {
  free_const_ptr(&weights_.key.data);
  free_const_ptr(&weights_.value.data);
  free_const_ptr(&weights_.norm_key.data);
  free_const_ptr(&weights_.norm_query.data);
  free_const_ptr(&weights_.norm_conv.data);
  free_const_ptr(&weights_.conv.data);
  params_ = PleGpuParams{};
  device_bytes_ = 0;
}

bool PleGpuWeightBuffer::upload(const PleGpuParams& params, const PleGpuWeightsSource& host,
                                std::string& err) {
  release();
  if (params.streams == 0 || params.hidden == 0 || params.embed_dim == 0 || params.taps == 0 ||
      params.dilation == 0) {
    return fail(err, "PleGpuWeightBuffer: zero dimension");
  }
  const std::uint64_t width = static_cast<std::uint64_t>(params.streams) * params.hidden;
  const std::uint64_t elems[6] = {
      width * params.embed_dim,                  // key
      static_cast<std::uint64_t>(params.hidden) * params.embed_dim,  // value
      width,                                    // norm_key
      width,                                    // norm_query
      width,                                    // norm_conv
      width * params.taps,                      // conv
  };
  const PleGpuTensor* src[6] = {&host.key,       &host.value,   &host.norm_key,
                                &host.norm_query, &host.norm_conv, &host.conv};
  PleGpuTensor* dst[6] = {&weights_.key,       &weights_.value,   &weights_.norm_key,
                          &weights_.norm_query, &weights_.norm_conv, &weights_.conv};
  for (int i = 0; i < 6; ++i) {
    if (src[i]->data == nullptr) return fail(err, "PleGpuWeightBuffer: null host weight pointer");
    if (!dtype_valid(src[i]->dtype)) return fail(err, "PleGpuWeightBuffer: invalid dtype");
    const std::size_t es = dtype_bytes(src[i]->dtype);
    const std::uint64_t bytes64 = elems[i] * es;
    if (bytes64 == 0 || bytes64 > (static_cast<std::uint64_t>(1) << 40)) {
      return fail(err, "PleGpuWeightBuffer: weight size overflow");
    }
    const std::size_t bytes = static_cast<std::size_t>(bytes64);
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) {
      release();
      return fail(err, std::string("PleGpuWeightBuffer: cudaMalloc: ") + cudaGetErrorString(e));
    }
    e = cudaMemcpy(d, src[i]->data, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      (void)cudaFree(d);
      release();
      return fail(err, std::string("PleGpuWeightBuffer: cudaMemcpy: ") + cudaGetErrorString(e));
    }
    dst[i]->data = d;
    dst[i]->dtype = src[i]->dtype;
    device_bytes_ += bytes;
  }
  params_ = params;
  return true;
}

PleGpuWeights PleGpuWeightBuffer::view() const noexcept { return weights_; }

// ---------------------------------------------------------------------------
// M5-1：独立 weight 上传/释放（供进程级 PLE 权重缓存复用）
// ---------------------------------------------------------------------------

void free_weights_device(PleGpuWeights* w) {
  if (w == nullptr) return;
  const void* ptrs[6] = {w->key.data,       w->value.data,   w->norm_key.data,
                         w->norm_query.data, w->norm_conv.data, w->conv.data};
  for (int i = 0; i < 6; ++i) {
    if (ptrs[i] != nullptr) (void)cudaFree(const_cast<void*>(ptrs[i]));
  }
  *w = PleGpuWeights{};
}

bool upload_weights_device(const PleGpuParams& params, const PleGpuWeightsSource& host,
                           PleGpuWeights* out, std::size_t* device_bytes, std::string& err) {
  err.clear();
  if (device_bytes != nullptr) *device_bytes = 0;
  if (out == nullptr) return fail(err, "upload_weights_device: null out");
  *out = PleGpuWeights{};
  if (params.streams == 0 || params.hidden == 0 || params.embed_dim == 0 || params.taps == 0 ||
      params.dilation == 0) {
    return fail(err, "upload_weights_device: zero dimension");
  }
  const std::uint64_t width = static_cast<std::uint64_t>(params.streams) * params.hidden;
  const std::uint64_t elems[6] = {
      width * params.embed_dim,                                       // key
      static_cast<std::uint64_t>(params.hidden) * params.embed_dim,   // value
      width,                                                          // norm_key
      width,                                                          // norm_query
      width,                                                          // norm_conv
      width * params.taps,                                            // conv
  };
  const PleGpuTensor* src[6] = {&host.key,       &host.value,   &host.norm_key,
                                &host.norm_query, &host.norm_conv, &host.conv};
  PleGpuTensor* dst[6] = {&out->key,       &out->value,   &out->norm_key,
                          &out->norm_query, &out->norm_conv, &out->conv};
  std::size_t used = 0;
  for (int i = 0; i < 6; ++i) {
    if (src[i]->data == nullptr) {
      free_weights_device(out);
      return fail(err, "upload_weights_device: null host weight pointer");
    }
    if (!dtype_valid(src[i]->dtype)) {
      free_weights_device(out);
      return fail(err, "upload_weights_device: invalid dtype");
    }
    const std::size_t es = dtype_bytes(src[i]->dtype);
    const std::uint64_t bytes64 = elems[i] * es;
    if (bytes64 == 0 || bytes64 > (static_cast<std::uint64_t>(1) << 40)) {
      free_weights_device(out);
      return fail(err, "upload_weights_device: weight size overflow");
    }
    const std::size_t bytes = static_cast<std::size_t>(bytes64);
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) {
      free_weights_device(out);
      return fail(err, std::string("upload_weights_device: cudaMalloc: ") + cudaGetErrorString(e));
    }
    e = cudaMemcpy(d, src[i]->data, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      (void)cudaFree(d);
      free_weights_device(out);
      return fail(err, std::string("upload_weights_device: cudaMemcpy: ") + cudaGetErrorString(e));
    }
    dst[i]->data = d;
    dst[i]->dtype = src[i]->dtype;
    used += bytes;
  }
  if (device_bytes != nullptr) *device_bytes = used;
  return true;
}

// ---------------------------------------------------------------------------
// 查表
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// M5-1：常驻 row staging（pinned host + device；按需增长，不按调用释放）
// ---------------------------------------------------------------------------
namespace {

struct RowStaging {
  int device = -1;
  unsigned char* host_pinned = nullptr;
  unsigned char* dev_stage = nullptr;
  std::size_t bytes = 0;
  void* event_raw = nullptr;  ///< cudaEvent_t（copy 完成事件；复用 host 缓冲前等待）
  bool pending = false;
  std::uint64_t async_calls = 0;
  std::uint64_t sync_calls = 0;
  std::uint64_t grow_count = 0;
  std::uint64_t wait_count = 0;

  cudaEvent_t ev() const { return reinterpret_cast<cudaEvent_t>(event_raw); }

  void hard_release() {
    if (event_raw != nullptr) {
      (void)cudaEventSynchronize(ev());
      (void)cudaEventDestroy(ev());
      event_raw = nullptr;
    }
    if (host_pinned != nullptr) {
      (void)cudaFreeHost(host_pinned);
      host_pinned = nullptr;
    }
    if (dev_stage != nullptr) {
      (void)cudaFree(dev_stage);
      dev_stage = nullptr;
    }
    bytes = 0;
    pending = false;
  }

  bool ensure_event(std::string& err) {
    if (event_raw != nullptr) return true;
    cudaEvent_t e = nullptr;
    const cudaError_t ce = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (ce != cudaSuccess) {
      return fail(err, std::string("row staging: cudaEventCreate: ") + cudaGetErrorString(ce));
    }
    event_raw = reinterpret_cast<void*>(e);
    return true;
  }

  /// 等上一次异步 H2D 完成（通常已由后续 kernel/最终同步完成，query 即可）。
  bool wait_pending(std::string& err) {
    if (!pending) return true;
    if (event_raw == nullptr) {
      pending = false;
      return true;
    }
    cudaError_t q = cudaEventQuery(ev());
    if (q == cudaErrorNotReady) {
      (void)cudaGetLastError();  // 清非致命状态；cudaErrorNotReady 不是粘性错误
      ++wait_count;
      q = cudaEventSynchronize(ev());
    }
    if (q != cudaSuccess) {
      pending = false;
      return fail(err, std::string("row staging: event wait: ") + cudaGetErrorString(q));
    }
    pending = false;
    return true;
  }

  bool ensure(int dev, std::size_t need, std::string& err) {
    if (device != dev) {
      hard_release();
      device = dev;
    }
    if (need <= bytes) return true;
    if (!wait_pending(err)) return false;
    if (host_pinned != nullptr) {
      (void)cudaFreeHost(host_pinned);
      host_pinned = nullptr;
    }
    if (dev_stage != nullptr) {
      (void)cudaFree(dev_stage);
      dev_stage = nullptr;
    }
    bytes = 0;
    const std::size_t alloc = (need + 255u) / 256u * 256u;
    void* hp = nullptr;
    cudaError_t e = cudaMallocHost(&hp, alloc);
    if (e != cudaSuccess) {
      return fail(err, std::string("row staging: cudaMallocHost: ") + cudaGetErrorString(e));
    }
    void* dp = nullptr;
    e = cudaMalloc(&dp, alloc);
    if (e != cudaSuccess) {
      (void)cudaFreeHost(hp);
      return fail(err, std::string("row staging: cudaMalloc: ") + cudaGetErrorString(e));
    }
    host_pinned = static_cast<unsigned char*>(hp);
    dev_stage = static_cast<unsigned char*>(dp);
    bytes = alloc;
    ++grow_count;
    return true;
  }
};

RowStaging& row_staging() {
  // 进程级常驻（故意 leak，避免 CUDA runtime 卸载后的析构顺序问题，同 T-8 缓存约定）。
  static RowStaging* s = new RowStaging();
  return *s;
}

bool lookup_rows_raw_impl(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                          std::size_t entry_bytes, const std::uint64_t* row_ids, std::size_t n,
                          float* dev_out, bool sync, const char* fn, std::string& err) {
  err.clear();
  if (n == 0) return true;
  if (host_base == nullptr || row_ids == nullptr || dev_out == nullptr) {
    return fail(err, std::string(fn) + ": null host_base/row_ids/dev_out");
  }
  if (rows == 0 || cols == 0 || cols % 32 != 0 || entry_bytes != (cols / 32) * 34) {
    return fail(err, std::string(fn) +
                          ": table geometry is not Q8_0 (cols%32==0, entry=cols/32*34)");
  }
  if (entry_bytes != 0 && n > (static_cast<std::size_t>(-1)) / entry_bytes) {
    return fail(err, std::string(fn) + ": row count * entry_bytes overflow");
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (row_ids[i] >= rows) {
      return fail(err, std::string(fn) + ": row out of range: " + std::to_string(row_ids[i]));
    }
  }
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return fail(err, std::string(fn) + ": cudaGetDevice failed");
  }
  RowStaging& st = row_staging();
  const std::size_t stage_bytes = n * entry_bytes;
  if (!st.ensure(dev, stage_bytes, err)) return false;
  // 上一次异步 H2D 可能仍在读 pinned host 缓冲；复用前轻量等待（通常已完成）。
  if (!st.wait_pending(err)) return false;
  const auto* host = static_cast<const unsigned char*>(host_base);
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(st.host_pinned + i * entry_bytes, host + row_ids[i] * entry_bytes, entry_bytes);
  }
  cudaError_t e = cudaMemcpyAsync(st.dev_stage, st.host_pinned, stage_bytes,
                                  cudaMemcpyHostToDevice, 0);
  if (e != cudaSuccess) {
    return fail(err, std::string(fn) + ": cudaMemcpyAsync H2D: " + cudaGetErrorString(e));
  }
  if (!st.ensure_event(err)) return false;
  e = cudaEventRecord(st.ev(), 0);
  if (e != cudaSuccess) {
    return fail(err, std::string(fn) + ": cudaEventRecord: " + cudaGetErrorString(e));
  }
  st.pending = true;
  const int threads = 128;
  decode_q8_0_rows_kernel<<<static_cast<unsigned int>(n), threads>>>(
      st.dev_stage, static_cast<long long>(entry_bytes), static_cast<long long>(cols),
      static_cast<long long>(n), dev_out);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string(fn) + ": kernel launch: " + cudaGetErrorString(e));
  }
  if (sync) {
    ++st.sync_calls;
    e = cudaStreamSynchronize(0);
    if (e != cudaSuccess) {
      return fail(err, std::string(fn) + ": sync: " + cudaGetErrorString(e));
    }
  } else {
    ++st.async_calls;
  }
  return true;
}

}  // namespace

bool lookup_rows_raw_device(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                            std::size_t entry_bytes, const std::uint64_t* row_ids,
                            std::size_t n, float* dev_out, std::string& err) {
  return lookup_rows_raw_impl(host_base, rows, cols, entry_bytes, row_ids, n, dev_out, true,
                              "lookup_rows_raw_device", err);
}

bool lookup_rows_raw_device_async(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                                  std::size_t entry_bytes, const std::uint64_t* row_ids,
                                  std::size_t n, float* dev_out, std::string& err) {
  return lookup_rows_raw_impl(host_base, rows, cols, entry_bytes, row_ids, n, dev_out, false,
                              "lookup_rows_raw_device_async", err);
}

PleGpuStagingStats ple_gpu_staging_stats() {
  RowStaging& s = row_staging();
  PleGpuStagingStats out;
  out.async_calls = s.async_calls;
  out.sync_calls = s.sync_calls;
  out.grow_count = s.grow_count;
  out.wait_count = s.wait_count;
  out.stage_bytes = s.bytes;
  return out;
}

void ple_gpu_staging_stats_reset() {
  RowStaging& s = row_staging();
  s.async_calls = 0;
  s.sync_calls = 0;
  s.grow_count = 0;
  s.wait_count = 0;
}

bool lookup_rows_device(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                        float* dev_out, std::string& err) {
  err.clear();
  if (!table.valid()) return fail(err, "lookup_rows_device: table is not open");
  if (n == 0) return true;
  if (row_ids == nullptr || dev_out == nullptr) {
    return fail(err, "lookup_rows_device: null row_ids/dev_out");
  }
  return lookup_rows_raw_device(table.host_base(), table.rows(), table.columns(),
                               table.entry_bytes(), row_ids, n, dev_out, err);
}

bool ngram_embed_raw_device(const void* host_base, std::uint64_t rows, std::uint64_t cols,
                            std::size_t entry_bytes, const PleNgramConstants& constants,
                            const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                            std::uint32_t vocab_size, PleNgramContext& context, float* dev_out,
                            std::string& err) {
  err.clear();
  const std::uint32_t heads = constants.heads();
  if (heads == 0) return fail(err, "ngram_embed_raw_device: constants have no heads");
  if (n_tokens == 0) return true;
  if (tokens == nullptr || dev_out == nullptr) {
    return fail(err, "ngram_embed_raw_device: null tokens/dev_out");
  }
  std::vector<std::uint64_t> ids(n_tokens * heads);
  PleNgramContext next = context;
  try {
    ple_ngram_row_ids(constants, tokens, n_tokens, eos, vocab_size, next, ids.data());
  } catch (const Error& ex) {
    return fail(err, std::string("ngram_embed_raw_device: ") + ex.what());
  }
  if (!lookup_rows_raw_device(host_base, rows, cols, entry_bytes, ids.data(), ids.size(), dev_out,
                              err)) {
    return false;
  }
  context = std::move(next);
  return true;
}

bool ngram_embed_device(const PleTable& table, const PleNgramConstants& constants,
                        const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                        std::uint32_t vocab_size, PleNgramContext& context, float* dev_out,
                        std::string& err) {
  err.clear();
  if (!table.valid()) return fail(err, "ngram_embed_device: table is not open");
  const std::uint32_t heads = constants.heads();
  if (heads == 0) return fail(err, "ngram_embed_device: constants have no heads");
  if (n_tokens == 0) return true;
  if (tokens == nullptr || dev_out == nullptr) {
    return fail(err, "ngram_embed_device: null tokens/dev_out");
  }
  return ngram_embed_raw_device(table.host_base(), table.rows(), table.columns(),
                               table.entry_bytes(), constants, tokens, n_tokens, eos, vocab_size,
                               context, dev_out, err);
}

// ---------------------------------------------------------------------------
// PleGpuInjector
// ---------------------------------------------------------------------------

PleGpuInjector::PleGpuInjector() = default;
PleGpuInjector::~PleGpuInjector() { release(); }

void PleGpuInjector::free_scratch() {
  free_ptr(reinterpret_cast<void**>(&key_raw_));
  free_ptr(reinterpret_cast<void**>(&value_raw_));
  free_ptr(reinterpret_cast<void**>(&k_));
  free_ptr(reinterpret_cast<void**>(&q_));
  free_ptr(reinterpret_cast<void**>(&normalized_));
  free_ptr(reinterpret_cast<void**>(&gates_));
  free_ptr(reinterpret_cast<void**>(&vms_));
  free_ptr(reinterpret_cast<void**>(&history_));
  free_ptr(reinterpret_cast<void**>(&emb_scratch_));
  history_len_ = 0;
}

void PleGpuInjector::release() {
  free_scratch();
  configured_ = false;
  params_ = PleGpuParams{};
  weights_ = PleGpuWeights{};
}

bool PleGpuInjector::fail(std::string& err, const std::string& msg) {
  last_error_ = msg;
  err = msg;
  return false;
}

std::size_t PleGpuInjector::history_floats() const noexcept {
  if (!configured_ || history_len_ == 0) return 0;
  return history_len_ * static_cast<std::size_t>(params_.streams) * params_.hidden;
}

bool PleGpuInjector::configure(const PleGpuParams& params, const PleGpuWeights& weights,
                               std::string& err) {
  err.clear();
  last_error_.clear();
  release();
  if (params.streams == 0 || params.hidden == 0 || params.embed_dim == 0 || params.taps == 0 ||
      params.dilation == 0) {
    return fail(err, "PleGpuInjector::configure: zero dimension");
  }
  if (!(params.eps > 0.0f)) {
    return fail(err, "PleGpuInjector::configure: eps must be positive");
  }
  const PleGpuTensor* all[6] = {&weights.key,       &weights.value,   &weights.norm_key,
                                &weights.norm_query, &weights.norm_conv, &weights.conv};
  for (int i = 0; i < 6; ++i) {
    if (all[i]->data == nullptr) {
      return fail(err, "PleGpuInjector::configure: null device weight pointer");
    }
    if (!dtype_valid(all[i]->dtype)) {
      return fail(err, "PleGpuInjector::configure: invalid weight dtype");
    }
  }
  const std::uint64_t width64 = static_cast<std::uint64_t>(params.streams) * params.hidden;
  if (width64 == 0 || width64 > (static_cast<std::uint64_t>(1) << 31)) {
    return fail(err, "PleGpuInjector::configure: width out of range");
  }
  const std::size_t width = static_cast<std::size_t>(width64);
  const std::size_t hidden = params.hidden;
  const std::size_t embed_dim = params.embed_dim;
  const std::size_t hist_len = static_cast<std::size_t>(params.taps - 1) * params.dilation;

  bool ok = alloc_floats(width, &key_raw_, err, "key_raw") &&
            alloc_floats(hidden, &value_raw_, err, "value_raw") &&
            alloc_floats(width, &k_, err, "k") && alloc_floats(width, &q_, err, "q") &&
            alloc_floats(width, &normalized_, err, "normalized") &&
            alloc_floats(params.streams, &gates_, err, "gates") &&
            alloc_floats(1, &vms_, err, "vms") &&
            alloc_floats(embed_dim, &emb_scratch_, err, "emb_scratch");
  if (ok && hist_len != 0) {
    ok = alloc_floats(hist_len * width, &history_, err, "history");
  }
  if (!ok) {
    free_scratch();
    last_error_ = err;
    return false;
  }
  if (history_ != nullptr) {
    const cudaError_t e =
        cudaMemset(history_, 0, hist_len * width * sizeof(float));
    if (e != cudaSuccess) {
      free_scratch();
      return fail(err, std::string("PleGpuInjector::configure: cudaMemset(history): ") +
                           cudaGetErrorString(e));
    }
  }
  params_ = params;
  weights_ = weights;
  history_len_ = hist_len;
  configured_ = true;
  return true;
}

bool PleGpuInjector::reset_history(std::string& err) {
  err.clear();
  last_error_.clear();
  if (!configured_) return fail(err, "PleGpuInjector::reset_history: not configured");
  const std::size_t n = history_floats();
  if (n == 0) return true;
  const cudaError_t e = cudaMemset(history_, 0, n * sizeof(float));
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector::reset_history: ") + cudaGetErrorString(e));
  }
  return true;
}

bool PleGpuInjector::set_history_from_host(const float* host_history, std::string& err) {
  err.clear();
  last_error_.clear();
  if (!configured_) return fail(err, "PleGpuInjector::set_history_from_host: not configured");
  const std::size_t n = history_floats();
  if (n == 0) return true;
  if (host_history == nullptr) {
    return fail(err, "PleGpuInjector::set_history_from_host: null host history");
  }
  const cudaError_t e = cudaMemcpy(history_, host_history, n * sizeof(float),
                                   cudaMemcpyHostToDevice);
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector::set_history_from_host: ") +
                         cudaGetErrorString(e));
  }
  return true;
}

bool PleGpuInjector::copy_history_to_host(float* host_history, std::string& err) const {
  err.clear();
  if (!configured_) {
    err = "PLE gpu: PleGpuInjector::copy_history_to_host: not configured";
    return false;
  }
  const std::size_t n = history_floats();
  if (n == 0) return true;
  if (host_history == nullptr) {
    err = "PLE gpu: PleGpuInjector::copy_history_to_host: null host history";
    return false;
  }
  const cudaError_t e = cudaMemcpy(host_history, history_, n * sizeof(float),
                                   cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    err = std::string("PLE gpu: PleGpuInjector::copy_history_to_host: ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

bool PleGpuInjector::inject_token(float* dev_stack, const float* dev_emb, std::string& err) {
  err.clear();
  last_error_.clear();
  return inject_token_impl(dev_stack, dev_emb, err);
}

bool PleGpuInjector::inject_token_impl(float* dev_stack, const float* dev_emb, std::string& err) {
  if (!configured_) return fail(err, "PleGpuInjector: not configured");
  if (dev_stack == nullptr || dev_emb == nullptr) {
    return fail(err, "PleGpuInjector::inject_token: null stack/emb");
  }
  const long long width = static_cast<long long>(params_.streams) * params_.hidden;
  const long long hidden = static_cast<long long>(params_.hidden);
  const long long embed_dim = static_cast<long long>(params_.embed_dim);
  const long long streams = static_cast<long long>(params_.streams);
  const float offset = params_.unit_offset ? 1.0f : 0.0f;
  const float eps = params_.eps;
  const int threads = kBlockThreads;
  cudaError_t e;

  // 1) key = ple_key @ emb [width]，value = ple_value @ emb [hidden]
  matvec_kernel<<<static_cast<unsigned int>(width), threads>>>(
      weights_.key.data, static_cast<int>(weights_.key.dtype), width, embed_dim, dev_emb,
      key_raw_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: matvec(key) launch: ") + cudaGetErrorString(e));
  }
  matvec_kernel<<<static_cast<unsigned int>(hidden), threads>>>(
      weights_.value.data, static_cast<int>(weights_.value.dtype), hidden, embed_dim, dev_emb,
      value_raw_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: matvec(value) launch: ") + cudaGetErrorString(e));
  }

  // 2) value mean(x^2)
  sum_squares_kernel<<<1, threads>>>(value_raw_, hidden, vms_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: sum_squares launch: ") + cudaGetErrorString(e));
  }

  // 3) groupnorm key / stack
  groupnorm_kernel<<<static_cast<unsigned int>(streams), threads>>>(
      key_raw_, weights_.norm_key.data, static_cast<int>(weights_.norm_key.dtype), streams, hidden,
      offset, eps, k_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: groupnorm(key) launch: ") +
                         cudaGetErrorString(e));
  }
  groupnorm_kernel<<<static_cast<unsigned int>(streams), threads>>>(
      dev_stack, weights_.norm_query.data, static_cast<int>(weights_.norm_query.dtype), streams,
      hidden, offset, eps, q_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: groupnorm(query) launch: ") +
                         cudaGetErrorString(e));
  }

  // 4) gate + normalized G
  gate_norm_kernel<<<static_cast<unsigned int>(streams), threads>>>(
      k_, q_, value_raw_, weights_.norm_conv.data, static_cast<int>(weights_.norm_conv.dtype),
      vms_, streams, hidden, offset, eps, gates_, normalized_);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: gate_norm launch: ") + cudaGetErrorString(e));
  }

  // 5) conv + silu + stack 更新 + history 推进
  const long long taps = static_cast<long long>(params_.taps);
  const long long dilation = static_cast<long long>(params_.dilation);
  const long long hist_len = static_cast<long long>(history_len_);
  const unsigned int blocks =
      static_cast<unsigned int>((width + kBlockThreads - 1) / kBlockThreads);
  conv_stack_history_kernel<<<blocks, threads>>>(
      normalized_, value_raw_, gates_, weights_.conv.data, static_cast<int>(weights_.conv.dtype),
      dev_stack, history_, width, hidden, taps, dilation, hist_len);
  e = cudaGetLastError();
  if (e != cudaSuccess) {
    return fail(err, std::string("PleGpuInjector: conv_stack_history launch: ") +
                         cudaGetErrorString(e));
  }
  return true;
}

bool PleGpuInjector::inject_tokens(float* dev_stacks, std::size_t stack_stride_floats,
                                    const float* dev_embs, std::size_t emb_stride_floats,
                                    std::size_t n_tokens, std::string& err) {
  err.clear();
  last_error_.clear();
  if (!configured_) return fail(err, "PleGpuInjector::inject_tokens: not configured");
  if (n_tokens == 0) return true;
  const std::size_t width = static_cast<std::size_t>(params_.streams) * params_.hidden;
  if (dev_stacks == nullptr || dev_embs == nullptr) {
    return fail(err, "PleGpuInjector::inject_tokens: null stacks/embs");
  }
  if (stack_stride_floats < width || emb_stride_floats < params_.embed_dim) {
    return fail(err, "PleGpuInjector::inject_tokens: stride smaller than tensor size");
  }
  for (std::size_t t = 0; t < n_tokens; ++t) {
    if (!inject_token_impl(dev_stacks + t * stack_stride_floats,
                           dev_embs + t * emb_stride_floats, err)) {
      last_error_ = err;
      return false;
    }
  }
  return true;
}

bool PleGpuInjector::inject_batch_ptrs(float* const* dev_stacks_ptrs, const float* dev_embs,
                                       std::size_t n_tokens, std::string& err) {
  err.clear();
  last_error_.clear();
  if (!configured_) return fail(err, "PleGpuInjector::inject_batch_ptrs: not configured");
  if (n_tokens == 0) return true;
  if (dev_stacks_ptrs == nullptr || dev_embs == nullptr) {
    return fail(err, "PleGpuInjector::inject_batch_ptrs: null stacks/embs");
  }
  cublasHandle_t handle = nullptr;
  if (!ple_cublas_handle(&handle, err)) {
    last_error_ = err;
    return false;
  }

  const long long width = static_cast<long long>(params_.streams) * params_.hidden;
  const long long hidden = static_cast<long long>(params_.hidden);
  const long long embed_dim = static_cast<long long>(params_.embed_dim);
  const long long streams = static_cast<long long>(params_.streams);
  const long long taps = static_cast<long long>(params_.taps);
  const long long dilation = static_cast<long long>(params_.dilation);
  const long long hist_len = static_cast<long long>(history_len_);
  const float offset = params_.unit_offset ? 1.0f : 0.0f;
  const float eps = params_.eps;
  const int threads = kBlockThreads;

  constexpr std::size_t kChunkMax = 256;
  const std::size_t chunk_cap = std::min(n_tokens, kChunkMax);

  // 临时显存（仅在预填批处理期间分配，返回前释放，decode 期零常驻开销）。
  float* key_w_f32_owned = nullptr;
  float* val_w_f32_owned = nullptr;
  float* key_buf = nullptr;
  float* val_buf = nullptr;
  float* q_buf = nullptr;
  float* norm_buf = nullptr;
  float* gates_buf = nullptr;
  float* vms_buf = nullptr;

  auto cleanup = [&]() {
    free_ptr(reinterpret_cast<void**>(&key_w_f32_owned));
    free_ptr(reinterpret_cast<void**>(&val_w_f32_owned));
    free_ptr(reinterpret_cast<void**>(&key_buf));
    free_ptr(reinterpret_cast<void**>(&val_buf));
    free_ptr(reinterpret_cast<void**>(&q_buf));
    free_ptr(reinterpret_cast<void**>(&norm_buf));
    free_ptr(reinterpret_cast<void**>(&gates_buf));
    free_ptr(reinterpret_cast<void**>(&vms_buf));
  };

  const float* key_w_f32 = nullptr;
  const float* val_w_f32 = nullptr;
  if (weights_.key.dtype == PleGpuDType::F32) {
    key_w_f32 = static_cast<const float*>(weights_.key.data);
  } else {
    const std::size_t key_elems = static_cast<std::size_t>(width) * embed_dim;
    if (!alloc_floats(key_elems, &key_w_f32_owned, err, "batch_key_w")) {
      cleanup();
      last_error_ = err;
      return false;
    }
    const unsigned int blk =
        static_cast<unsigned int>((key_elems + kBlockThreads - 1) / kBlockThreads);
    decode_weight_to_f32_kernel<<<blk, threads>>>(weights_.key.data,
                                                  static_cast<int>(weights_.key.dtype),
                                                  static_cast<long long>(key_elems),
                                                  key_w_f32_owned);
    key_w_f32 = key_w_f32_owned;
  }
  if (weights_.value.dtype == PleGpuDType::F32) {
    val_w_f32 = static_cast<const float*>(weights_.value.data);
  } else {
    const std::size_t val_elems = static_cast<std::size_t>(hidden) * embed_dim;
    if (!alloc_floats(val_elems, &val_w_f32_owned, err, "batch_val_w")) {
      cleanup();
      last_error_ = err;
      return false;
    }
    const unsigned int blk =
        static_cast<unsigned int>((val_elems + kBlockThreads - 1) / kBlockThreads);
    decode_weight_to_f32_kernel<<<blk, threads>>>(weights_.value.data,
                                                  static_cast<int>(weights_.value.dtype),
                                                  static_cast<long long>(val_elems),
                                                  val_w_f32_owned);
    val_w_f32 = val_w_f32_owned;
  }

  bool ok = alloc_floats(chunk_cap * static_cast<std::size_t>(width), &key_buf, err, "batch_key") &&
            alloc_floats(chunk_cap * static_cast<std::size_t>(hidden), &val_buf, err,
                         "batch_val") &&
            alloc_floats(chunk_cap * static_cast<std::size_t>(width), &q_buf, err, "batch_q") &&
            alloc_floats(chunk_cap * static_cast<std::size_t>(width), &norm_buf, err,
                         "batch_norm") &&
            alloc_floats(chunk_cap * static_cast<std::size_t>(streams), &gates_buf, err,
                         "batch_gates") &&
            alloc_floats(chunk_cap, &vms_buf, err, "batch_vms");
  if (!ok) {
    cleanup();
    last_error_ = err;
    return false;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const unsigned int width_blocks =
      static_cast<unsigned int>((width + kBlockThreads - 1) / kBlockThreads);

  for (std::size_t off = 0; off < n_tokens; off += chunk_cap) {
    const std::size_t m = std::min(chunk_cap, n_tokens - off);
    const float* emb_chunk = dev_embs + off * static_cast<std::size_t>(embed_dim);
    float* const* stacks_chunk = dev_stacks_ptrs + off;

    // 1) key_buf[m, width] = emb_chunk[m, embed_dim] @ key_w_f32[width, embed_dim]^T
    cublasStatus_t cst = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(width),
                                     static_cast<int>(m), static_cast<int>(embed_dim), &alpha,
                                     key_w_f32, static_cast<int>(embed_dim), emb_chunk,
                                     static_cast<int>(embed_dim), &beta, key_buf,
                                     static_cast<int>(width));
    if (cst != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return fail(err, "PleGpuInjector::inject_batch_ptrs: cublasSgemm(key) failed");
    }
    // 2) val_buf[m, hidden] = emb_chunk[m, embed_dim] @ val_w_f32[hidden, embed_dim]^T
    cst = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(hidden),
                      static_cast<int>(m), static_cast<int>(embed_dim), &alpha, val_w_f32,
                      static_cast<int>(embed_dim), emb_chunk, static_cast<int>(embed_dim), &beta,
                      val_buf, static_cast<int>(hidden));
    if (cst != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return fail(err, "PleGpuInjector::inject_batch_ptrs: cublasSgemm(value) failed");
    }

    // 3) sum_squares(value)
    sum_squares_batch_kernel<<<static_cast<unsigned int>(m), threads>>>(val_buf, hidden, vms_buf);

    // 4) groupnorm(key) in-place on key_buf, groupnorm(stack) -> q_buf
    const dim3 gn_grid(static_cast<unsigned int>(streams), static_cast<unsigned int>(m));
    groupnorm_batch_kernel<<<gn_grid, threads>>>(key_buf, weights_.norm_key.data,
                                                 static_cast<int>(weights_.norm_key.dtype), streams,
                                                 hidden, offset, eps, key_buf);
    groupnorm_ptrs_batch_kernel<<<gn_grid, threads>>>(
        stacks_chunk, weights_.norm_query.data, static_cast<int>(weights_.norm_query.dtype),
        streams, hidden, offset, eps, q_buf);

    // 5) gate + normalized G
    gate_norm_batch_kernel<<<gn_grid, threads>>>(
        key_buf, q_buf, val_buf, weights_.norm_conv.data,
        static_cast<int>(weights_.norm_conv.dtype), vms_buf, streams, hidden, offset, eps,
        gates_buf, norm_buf);

    // 6) parallel causal dilated conv + SiLU + stack update
    const dim3 conv_grid(width_blocks, static_cast<unsigned int>(m));
    conv_stack_batch_kernel<<<conv_grid, threads>>>(
        norm_buf, val_buf, gates_buf, weights_.conv.data, static_cast<int>(weights_.conv.dtype),
        stacks_chunk, history_, width, streams, hidden, taps, dilation, hist_len);

    // 7) history update for next chunk / decode
    if (hist_len != 0) {
      history_update_batch_kernel<<<width_blocks, threads>>>(norm_buf, history_, width, hist_len,
                                                             static_cast<long long>(m));
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
      cleanup();
      return fail(err, std::string("PleGpuInjector::inject_batch_ptrs launch: ") +
                           cudaGetErrorString(e));
    }
  }

  // cudaFree 会在释放前隐式同步 default stream，保证所有 chunk kernel 已消费完临时缓冲。
  cleanup();
  return true;
}

bool PleGpuInjector::inject_token_ngram(const PleTable& table, const PleNgramConstants& constants,
                                        std::int32_t token, std::int32_t eos,
                                        std::uint32_t vocab_size, PleNgramContext& context,
                                        float* dev_stack, std::string& err) {
  err.clear();
  last_error_.clear();
  if (!configured_) return fail(err, "PleGpuInjector::inject_token_ngram: not configured");
  if (dev_stack == nullptr) {
    return fail(err, "PleGpuInjector::inject_token_ngram: null dev_stack");
  }
  if (!table.valid()) return fail(err, "PleGpuInjector::inject_token_ngram: table is not open");
  const std::uint32_t heads = constants.heads();
  if (heads == 0) return fail(err, "PleGpuInjector::inject_token_ngram: no heads");
  if (static_cast<std::uint64_t>(heads) * table.columns() != params_.embed_dim) {
    return fail(err, "PleGpuInjector::inject_token_ngram: embed_dim != heads * table.columns()");
  }
  std::vector<std::uint64_t> ids(heads);
  PleNgramContext next = context;
  try {
    ple_ngram_row_ids(constants, &token, 1, eos, vocab_size, next, ids.data());
  } catch (const Error& ex) {
    return fail(err, std::string("PleGpuInjector::inject_token_ngram: ") + ex.what());
  }
  std::string lerr;
  if (!lookup_rows_device(table, ids.data(), heads, emb_scratch_, lerr)) {
    return fail(err, "PleGpuInjector::inject_token_ngram: " + lerr);
  }
  context = std::move(next);
  return inject_token_impl(dev_stack, emb_scratch_, err);
}

}  // namespace pt10::ple::gpu
