// SPDX-License-Identifier: Apache-2.0
// 内核标定辅助（aerinfer-probe 用）：流式只读带宽内核与 CUDA 错误检查。
#pragma once

#include <cstddef>

namespace pt10::kernels {

/// 在 stream 上跑 iters 次只读带宽内核（float4 流式读），返回平均耗时（毫秒）。
/// d_buf: 设备指针，bytes: 字节数（16 的倍数）；sink: 设备上至少 256 个 float 的写出缓冲。
double run_read_bw_kernel(const void* d_buf, std::size_t bytes, float* d_sink, int iters, void* stream);

}  // namespace pt10::kernels
