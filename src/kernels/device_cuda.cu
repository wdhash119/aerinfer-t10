// SPDX-License-Identifier: Apache-2.0
// 标定用流式只读内核（aerinfer-probe 的实测带宽分母）。不需要特殊架构特性，sm_75 直接跑。
#include "probe_support.hpp"

#include <cuda_runtime.h>
#include <cstdio>

namespace pt10::kernels {
namespace {

constexpr int kBlocks = 512;
constexpr int kThreads = 256;

__global__ void read_bw_kernel(const float4* __restrict__ p, long long n4, float* __restrict__ sink) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) {
    const float4 v = __ldg(p + i);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  if (threadIdx.x == 0) sink[blockIdx.x] = acc.x + acc.y + acc.z + acc.w;
}

}  // namespace

double run_read_bw_kernel(const void* d_buf, std::size_t bytes, float* d_sink, int iters, void* stream) {
  const long long n4 = (long long)(bytes / sizeof(float4));
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  read_bw_kernel<<<kBlocks, kThreads, 0, s>>>(reinterpret_cast<const float4*>(d_buf), n4, d_sink);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0, s);
  for (int i = 0; i < iters; ++i) {
    read_bw_kernel<<<kBlocks, kThreads, 0, s>>>(reinterpret_cast<const float4*>(d_buf), n4, d_sink);
  }
  cudaEventRecord(e1, s);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return (double)ms / (double)iters;
}

}  // namespace pt10::kernels
