// SPDX-License-Identifier: Apache-2.0
// tests/parallel 私有：TP 前向数值自测用最小 CUDA 核（owner: w-tp）。
// 只服务 tests/parallel/test_tp_forward.cpp；不进库、不进 src/kernels。
// 语义都是「正确性优先」的 1 thread/输出行直译版，不是性能实现。
#pragma once

namespace pt10::parallel::testkernels {

// y[r] = sum_{j=0..k_local-1} W[r*k_local + j] * x[j]，r in [0, out_rows)。
// W/x/y 都是设备指针；W 是「本 rank 的紧凑分片」（列切/行切都已打包成连续行）。
void gemv_local(const float* dW, const float* dx, float* dy, int out_rows, int k_local);

// act[i] = silu(dot(gate[i], x)) * dot(up[i], x)，i in [0, rows)；
// gate/up 是 [rows, k] 的紧凑本地行分片，x 是全长 k。
void gate_up_silu(const float* dGate, const float* dUp, const float* dx, float* dAct, int rows,
                  int k);

}  // namespace pt10::parallel::testkernels
