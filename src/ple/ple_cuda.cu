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
