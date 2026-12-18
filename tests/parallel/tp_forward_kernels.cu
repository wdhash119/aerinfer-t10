// SPDX-License-Identifier: Apache-2.0
// tests/parallel 私有：TP 前向数值自测用最小 CUDA 核（owner: w-tp）。头注见 tp_forward_kernels.hpp。
#include "tp_forward_kernels.hpp"

#include <cuda_runtime.h>

namespace pt10::parallel::testkernels {
namespace {

__global__ void gemv_local_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                  float* __restrict__ y, int out_rows, int k_local) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= out_rows) return;
  const float* wr = W + static_cast<size_t>(r) * static_cast<size_t>(k_local);
  float acc = 0.0f;
  for (int j = 0; j < k_local; ++j) acc += wr[j] * x[j];
  y[r] = acc;
}

__global__ void gate_up_silu_kernel(const float* __restrict__ gW, const float* __restrict__ uW,
                                    const float* __restrict__ x, float* __restrict__ act,
                                    int rows, int k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  const float* gr = gW + static_cast<size_t>(i) * static_cast<size_t>(k);
  const float* ur = uW + static_cast<size_t>(i) * static_cast<size_t>(k);
  float g = 0.0f;
  float u = 0.0f;
  for (int j = 0; j < k; ++j) {
    g += gr[j] * x[j];
    u += ur[j] * x[j];
  }
  // SiLU：g * sigmoid(g) = g / (1 + exp(-g))
  const float s = g / (1.0f + expf(-g));
  act[i] = s * u;
}

}  // namespace

void gemv_local(const float* dW, const float* dx, float* dy, int out_rows, int k_local) {
  if (out_rows <= 0) return;
  const int threads = 128;
  const int blocks = (out_rows + threads - 1) / threads;
  gemv_local_kernel<<<blocks, threads>>>(dW, dx, dy, out_rows, k_local);
  cudaDeviceSynchronize();
}

void gate_up_silu(const float* dGate, const float* dUp, const float* dx, float* dAct, int rows,
                  int k) {
  if (rows <= 0) return;
  const int threads = 128;
  const int blocks = (rows + threads - 1) / threads;
  gate_up_silu_kernel<<<blocks, threads>>>(dGate, dUp, dx, dAct, rows, k);
  cudaDeviceSynchronize();
}

}  // namespace pt10::parallel::testkernels
