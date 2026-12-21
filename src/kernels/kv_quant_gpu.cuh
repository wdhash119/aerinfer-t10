// SPDX-License-Identifier: Apache-2.0
// GPU 端 KV Cache 量化/反量化接口（sm_75）：
// 支持 Q8_0 (int8 G32)、RK8V4 (Hadamard + G64 INT8 K / G32 INT4 V)、
// RK4V4 (Hadamard + G64 Lloyd-Max 4-bit K / G32 INT4 V)、
// SealKV (G64 INT8 K + top-magnitude 异常通道 FP16 残差 / G32 INT4 V)。
// 不修改冻结公共头 include/pt10/*.hpp。
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace pt10::gpu_kv {

enum class GpuKvFormat : int {
  F16 = 0,
  Q8_0 = 1,
  RK8V4 = 2,
  RK4V4 = 3,
  SEALKV = 4,
};

inline const char* format_name(GpuKvFormat fmt) noexcept {
  switch (fmt) {
    case GpuKvFormat::F16: return "f16";
    case GpuKvFormat::Q8_0: return "int8";
    case GpuKvFormat::RK8V4: return "rk8v4";
    case GpuKvFormat::RK4V4: return "rk4v4";
    case GpuKvFormat::SEALKV: return "sealkv";
  }
  return "f16";
}

GpuKvFormat parse_format_name(const char* name) noexcept;

/// 每 token 单个平面（K 或 V，长度为 dim）的字节数。
std::size_t q8_0_plane_bytes(int dim) noexcept;
std::size_t rk8v4_k_plane_bytes(int dim) noexcept;
std::size_t rk4v4_k_plane_bytes(int dim) noexcept;
std::size_t i4_g32_v_plane_bytes(int dim) noexcept;
std::size_t sealkv_outlier_slots(int dim) noexcept;
std::size_t sealkv_k_plane_bytes(int dim) noexcept;

/// 每 token 完整 (K + V) 字节数（不含索引器）。
std::size_t bytes_per_token_kv(GpuKvFormat fmt, int kv_dim) noexcept;

/// GPU 端批量编码：k_src / v_src 形状 [ntok, kv_dim] (__half)，输出紧凑量化平面。
/// k_dst 步长为 k_plane_bytes(fmt, kv_dim)；v_dst 步长为 v_plane_bytes(fmt, kv_dim)。
/// 当 fmt == F16 时直接 memcpy。
cudaError_t launch_kv_quant_encode(GpuKvFormat fmt,
                                   const __half* k_src, const __half* v_src,
                                   std::uint8_t* k_dst, std::uint8_t* v_dst,
                                   int ntok, int kv_dim, int head_dim,
                                   cudaStream_t stream = nullptr);

/// GPU 端批量解码：量化平面 -> [ntok, kv_dim] (__half)。
cudaError_t launch_kv_quant_decode(GpuKvFormat fmt,
                                   const std::uint8_t* k_src, const std::uint8_t* v_src,
                                   __half* k_dst, __half* v_dst,
                                   int ntok, int kv_dim, int head_dim,
                                   cudaStream_t stream = nullptr);

}  // namespace pt10::gpu_kv
