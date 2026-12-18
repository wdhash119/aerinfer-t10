// SPDX-License-Identifier: Apache-2.0
// PLE 的 CUDA 桥（owner: w-kvple）：pinned host 注册、显存镜像与 H2D/D2H。
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <string>

#include "ple_internal.hpp"

namespace pt10::ple::cuda_api {

bool device_count_ok() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

bool host_register(void* addr, std::size_t bytes, std::string& err) {
  if (addr == nullptr || bytes == 0) {
    err = "empty range";
    return false;
  }
  // 只读 file-backed mmap 用 cudaHostRegisterReadOnly（默认 RW 注册会被拒绝）；
  // 不支持时再退回 Default。
  cudaError_t e = cudaHostRegister(addr, bytes, cudaHostRegisterReadOnly);
  if (e != cudaSuccess) {
    const std::string first = cudaGetErrorString(e);
    e = cudaHostRegister(addr, bytes, cudaHostRegisterDefault);
    if (e != cudaSuccess) {
      err = std::string("cudaHostRegister: ") + first + " / " + cudaGetErrorString(e);
      return false;
    }
  }
  return true;
}

void host_unregister(void* addr) {
  if (addr != nullptr) {
    (void)cudaHostUnregister(addr);
    (void)cudaDeviceSynchronize();
  }
}

void* alloc(std::size_t bytes, std::string& err) {
  void* p = nullptr;
  const cudaError_t e = cudaMalloc(&p, bytes);
  if (e != cudaSuccess) {
    err = std::string("cudaMalloc: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return p;
}

void free_mem(void* ptr) {
  if (ptr != nullptr) {
    (void)cudaFree(ptr);
  }
}

void* alloc_pinned(std::size_t bytes, std::string& err) {
  void* p = nullptr;
  const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
  if (e != cudaSuccess) {
    err = std::string("cudaHostAlloc: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return p;
}

void free_pinned(void* ptr) {
  if (ptr != nullptr) (void)cudaFreeHost(ptr);
}

void* pinned_device_ptr(void* host_pinned, std::string& err) {
  void* dev = nullptr;
  const cudaError_t e = cudaHostGetDevicePointer(&dev, host_pinned, 0);
  if (e != cudaSuccess) {
    err = std::string("cudaHostGetDevicePointer: ") + cudaGetErrorString(e);
    return nullptr;
  }
  return dev;
}

bool copy_h2d(void* dst, const void* src, std::size_t bytes, std::string& err) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
  if (e != cudaSuccess) {
    err = std::string("cudaMemcpy(H2D): ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

bool copy_d2h(void* dst, const void* src, std::size_t bytes, std::string& err) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    err = std::string("cudaMemcpy(D2H): ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

std::size_t gpu_free_bytes() {
  if (const char* ov = std::getenv("PT10_PLE_GPU_FREE_OVERRIDE")) {
    return static_cast<std::size_t>(std::strtoull(ov, nullptr, 10));
  }
  if (!device_count_ok()) return 0;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return free_b;
}

}  // namespace pt10::ple::cuda_api

// ---------------------------------------------------------------------------
// M2-4 T-4：可选 GPU 查表（朴素 Q8_0 行解码，正确性优先；owner: w-kvple2）
// ---------------------------------------------------------------------------
// 语义与 CPU 参考 dequant_row_q8_0（GGUF Q8_0：32 值/块 {FP16 d, int8 qs[32]} = 34 B）一致。
// 只做「按行号取原始字节 → 解码成 F32」，不做哈希（哈希在主机侧 ple_ngram_row_ids）。
#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

#include "ple_forward.hpp"

namespace pt10::ple {
namespace {

__device__ __forceinline__ float half_bits_to_float_gpu(unsigned short h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(__half(raw));
}

// 一行一个 blockIdx.x；列维用 grid.y 覆盖（真实 cols=128 一格即可）。
// ids != nullptr 时按 ids[r]*row_stride 寻址（直接读 pinned/mirror 设备窗口内的行）；
// ids == nullptr 时按 r*row_stride 线性寻址（主机侧已把选中行压紧暂存）。
__global__ void ple_decode_q8_0_rows_kernel(const unsigned char* __restrict__ rows,
                                            const unsigned long long* __restrict__ ids,
                                            std::uint32_t cols, unsigned long long row_stride,
                                            std::size_t n_rows, float* __restrict__ out) {
  const std::size_t r = static_cast<std::size_t>(blockIdx.x);
  if (r >= n_rows) return;
  const std::uint32_t col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  const unsigned long long row =
      ids != nullptr ? ids[r] : static_cast<unsigned long long>(r);
  const unsigned char* rowp = rows + row * row_stride;
  const unsigned char* blk = rowp + static_cast<unsigned long long>(col / 32u) * 34ull;
  const unsigned short d16 = static_cast<unsigned short>(
      static_cast<unsigned short>(blk[0]) | (static_cast<unsigned short>(blk[1]) << 8));
  const float d = half_bits_to_float_gpu(d16);
  const signed char q = static_cast<signed char>(blk[2 + (col % 32u)]);
  out[r * static_cast<std::size_t>(cols) + col] = d * static_cast<float>(q);
}

bool fail(std::string& err, const std::string& what) {
  if (err.empty()) err = what;
  return false;
}

}  // namespace

bool ple_lookup_rows_f32_gpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                             float* out, std::string& err) {
  err.clear();
  if (!table.valid()) return fail(err, "PLE gpu lookup: table is not open");
  if (n == 0) return true;
  if (row_ids == nullptr || out == nullptr) return fail(err, "PLE gpu lookup: null argument");
  const std::uint32_t cols = static_cast<std::uint32_t>(table.columns());
  const std::size_t eb = table.entry_bytes();
  if (cols == 0 || cols % 32 != 0 || eb == 0) {
    return fail(err, "PLE gpu lookup: table geometry is not Q8_0 with cols%32==0");
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (row_ids[i] >= table.rows()) {
      return fail(err, "PLE gpu lookup: row out of range: " + std::to_string(row_ids[i]));
    }
  }
  if (!cuda_api::device_count_ok()) return fail(err, "PLE gpu lookup: no visible CUDA device");

  // 直接读设备可读窗口（PinnedHostUva 零拷贝 / GpuMirrorPartial 前缀）当所有行都在窗口内；
  // 否则把选中行的原始 Q8_0 字节压紧暂存到设备再解码（HostMmapOnly 或超出 mirror 的行）。
  const std::size_t window = std::max(table.pinned_bytes(), table.mirrored_bytes());
  const void* dev_base = table.device_readable_base();
  bool direct = dev_base != nullptr && window >= eb;
  if (direct) {
    const std::size_t max_rows = window / eb;
    for (std::size_t i = 0; i < n; ++i) {
      if (row_ids[i] >= max_rows) {
        direct = false;
        break;
      }
    }
  }

  unsigned char* d_rows = nullptr;
  unsigned long long* d_ids = nullptr;
  float* d_out = nullptr;
  std::vector<unsigned char> staged;
  cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&d_out), n * cols * sizeof(float));
  if (ce != cudaSuccess) return fail(err, std::string("cudaMalloc(out): ") + cudaGetErrorString(ce));
  bool ok = true;
  const void* rows_src = nullptr;
  if (direct) {
    ce = cudaMalloc(reinterpret_cast<void**>(&d_ids), n * sizeof(unsigned long long));
    if (ce != cudaSuccess) {
      ok = fail(err, std::string("cudaMalloc(ids): ") + cudaGetErrorString(ce));
    } else {
      ce = cudaMemcpy(d_ids, row_ids, n * sizeof(unsigned long long), cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) ok = fail(err, std::string("cudaMemcpy(ids H2D): ") + cudaGetErrorString(ce));
      rows_src = dev_base;
    }
  } else {
    if (!table.host_base()) {
      ok = fail(err, "PLE gpu lookup: host_base is null");
    } else {
      staged.resize(n * eb);
      const auto* host = static_cast<const unsigned char*>(table.host_base());
      for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(staged.data() + i * eb, host + row_ids[i] * eb, eb);
      }
      ce = cudaMalloc(reinterpret_cast<void**>(&d_rows), n * eb);
      if (ce != cudaSuccess) {
        ok = fail(err, std::string("cudaMalloc(rows): ") + cudaGetErrorString(ce));
      } else {
        ce = cudaMemcpy(d_rows, staged.data(), n * eb, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess)
          ok = fail(err, std::string("cudaMemcpy(rows H2D): ") + cudaGetErrorString(ce));
        rows_src = d_rows;
      }
    }
  }
  if (ok) {
    const int threads = 128;
    const unsigned grid_y = (cols + threads - 1) / threads;
    ple_decode_q8_0_rows_kernel<<<dim3(static_cast<unsigned>(n), grid_y), threads>>>(
        static_cast<const unsigned char*>(rows_src), d_ids, cols, eb, n, d_out);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      ok = fail(err, std::string("ple_decode_q8_0_rows_kernel: ") + cudaGetErrorString(ce));
    }
  }
  if (ok) {
    ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) ok = fail(err, std::string("sync: ") + cudaGetErrorString(ce));
  }
  if (ok) {
    ce = cudaMemcpy(out, d_out, n * cols * sizeof(float), cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) ok = fail(err, std::string("cudaMemcpy(out D2H): ") + cudaGetErrorString(ce));
  }
  if (d_rows != nullptr) (void)cudaFree(d_rows);
  if (d_ids != nullptr) (void)cudaFree(d_ids);
  if (d_out != nullptr) (void)cudaFree(d_out);
  return ok;
}

bool ple_ngram_embed_gpu(const PleTable& table, const PleNgramConstants& constants,
                         const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                         std::uint32_t vocab_size, PleNgramContext& context, float* out,
                         std::string& err) {
  err.clear();
  if (!table.valid()) return fail(err, "PLE gpu embed: table is not open");
  const std::uint32_t heads = constants.heads();
  if (heads == 0) return fail(err, "PLE gpu embed: constants have no heads");
  if (n_tokens != 0 && out == nullptr) return fail(err, "PLE gpu embed: null output");
  if (n_tokens == 0) return true;
  std::vector<std::uint64_t> ids(n_tokens * heads);
  try {
    ple_ngram_row_ids(constants, tokens, n_tokens, eos, vocab_size, context, ids.data());
  } catch (const Error& e) {
    return fail(err, std::string("PLE gpu embed: ") + e.what());
  }
  return ple_lookup_rows_f32_gpu(table, ids.data(), ids.size(), out, err);
}

}  // namespace pt10::ple
