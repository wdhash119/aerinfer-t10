// SPDX-License-Identifier: Apache-2.0
// GPU 端 KV Cache 量化/反量化 CUDA kernel 实现（sm_75）。
#include "kv_quant_gpu.cuh"

#include <cctype>
#include <cmath>
#include <cstring>

namespace pt10::gpu_kv {
namespace {

__device__ __constant__ float kDevRk4Recon[8] = {
    0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f};
__device__ __constant__ float kDevRk4Thresh[7] = {
    0.25825f, 0.52245f, 0.79960f, 1.09930f, 1.43715f, 1.84355f, 2.40080f};

__device__ __forceinline__ std::uint8_t dev_quant_rk4(float x_norm) {
  const std::uint8_t sign = x_norm < 0.0f ? 0x8u : 0x0u;
  const float a = fabsf(x_norm);
  std::uint8_t mag = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    mag += (a > kDevRk4Thresh[i]) ? 1u : 0u;
  }
  return static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ float dev_dequant_rk4(std::uint8_t code) {
  const float m = kDevRk4Recon[code & 0x7u];
  return (code & 0x8u) ? -m : m;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// 对每个 64 元素组（2 个 warp 或单 warp 两元素）做归一化 Sylvester Hadamard 旋转（对合）。
// 仅用 1 个 warp（32 线程，每线程持 2 个值 x0=elem[lane], x1=elem[lane+32]），0 shared memory，0 spill。
__device__ __forceinline__ void warp_fwht64(float& x0, float& x1) {
  // 1) 线程内 butterfly (stride = 32)
  float a = x0 + x1;
  float b = x0 - x1;
  x0 = a;
  x1 = b;
  // 2) warp 内 butterfly (stride = 1..16)
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, off);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, off);
    const bool hi = (lane & off) != 0;
    x0 = hi ? (p0 - x0) : (x0 + p0);
    x1 = hi ? (p1 - x1) : (x1 + p1);
  }
  constexpr float kInvSqrt64 = 0.125f;
  x0 *= kInvSqrt64;
  x1 *= kInvSqrt64;
}

// ---------------------------------------------------------------------------
// Q8_0 (G32 symmetric INT8 + FP16 scale) — 1 warp 处理 1 个 32 元素 block
// ---------------------------------------------------------------------------
__global__ void quant_q8_g32_kernel(const __half* __restrict__ src,
                                    std::uint8_t* __restrict__ dst,
                                    int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int nblk = (dim + 31) / 32;
  const int total_blk = ntok * nblk;
  if (warp_id >= total_blk) return;

  const int tok = warp_id / nblk;
  const int blk = warp_id - tok * nblk;
  const int col = blk * 32 + lane;
  const float v = (col < dim) ? __half2float(src[static_cast<std::size_t>(tok) * dim + col]) : 0.0f;
  const float amax = warp_reduce_max(fabsf(v));
  const float d = amax / 127.0f;
  const float inv = d > 0.0f ? (1.0f / d) : 0.0f;

  std::uint8_t* out_blk = dst + static_cast<std::size_t>(tok) * row_bytes + blk * 34;
  if (lane == 0) {
    const __half dh = __float2half_rn(d);
    *reinterpret_cast<__half*>(out_blk) = dh;
  }
  float qf = fmaxf(-127.0f, fminf(127.0f, v * inv));
  out_blk[2 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(qf)));
}

__global__ void dequant_q8_g32_kernel(const std::uint8_t* __restrict__ src,
                                      __half* __restrict__ dst,
                                      int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int nblk = (dim + 31) / 32;
  const int total_blk = ntok * nblk;
  if (warp_id >= total_blk) return;

  const int tok = warp_id / nblk;
  const int blk = warp_id - tok * nblk;
  const int col = blk * 32 + lane;
  const std::uint8_t* in_blk = src + static_cast<std::size_t>(tok) * row_bytes + blk * 34;
  const float d = __half2float(*reinterpret_cast<const __half*>(in_blk));
  if (col < dim) {
    const float q = static_cast<float>(static_cast<std::int8_t>(in_blk[2 + lane]));
    dst[static_cast<std::size_t>(tok) * dim + col] = __float2half_rn(d * q);
  }
}

// ---------------------------------------------------------------------------
// V: G32 对称 INT4 打包 + FP16 scale — 1 warp 处理 1 个 32 元素 group
// ---------------------------------------------------------------------------
__global__ void quant_v_g32_i4_kernel(const __half* __restrict__ src,
                                      std::uint8_t* __restrict__ dst,
                                      int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 31) / 32;
  const int total_grp = ntok * ngrp;
  if (warp_id >= total_grp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int col = grp * 32 + lane;
  const float v = (col < dim) ? __half2float(src[static_cast<std::size_t>(tok) * dim + col]) : 0.0f;
  const float amax = warp_reduce_max(fabsf(v));
  const float d = amax / 7.0f;
  const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
  int q = static_cast<int>(rintf(fmaxf(-7.0f, fminf(7.0f, v * inv)))) + 8;
  q = max(0, min(15, q));
  const int partner_q = __shfl_xor_sync(0xFFFFFFFFu, q, 1);

  std::uint8_t* row = dst + static_cast<std::size_t>(tok) * row_bytes;
  const std::size_t packed_bytes = static_cast<std::size_t>((dim + 1) / 2);
  if ((lane & 1) == 0 && col < dim) {
    row[grp * 16 + (lane >> 1)] = static_cast<std::uint8_t>(q | (partner_q << 4));
  }
  if (lane == 0) {
    reinterpret_cast<__half*>(row + packed_bytes)[grp] = __float2half_rn(d);
  }
}

__global__ void dequant_v_g32_i4_kernel(const std::uint8_t* __restrict__ src,
                                        __half* __restrict__ dst,
                                        int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 31) / 32;
  const int total_grp = ntok * ngrp;
  if (warp_id >= total_grp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int col = grp * 32 + lane;
  const std::uint8_t* row = src + static_cast<std::size_t>(tok) * row_bytes;
  const std::size_t packed_bytes = static_cast<std::size_t>((dim + 1) / 2);
  const float d = __half2float(reinterpret_cast<const __half*>(row + packed_bytes)[grp]);
  if (col < dim) {
    const std::uint8_t byte = row[grp * 16 + (lane >> 1)];
    const int nib = (lane & 1) == 0 ? (byte & 0x0Fu) : (byte >> 4);
    dst[static_cast<std::size_t>(tok) * dim + col] =
        __float2half_rn(d * static_cast<float>(nib - 8));
  }
}

// ---------------------------------------------------------------------------
// K (RK8V4): FWHT-64 + G64 INT8 + FP16 scale — 1 warp 处理 1 个 64 元素 group
// ---------------------------------------------------------------------------
__global__ void quant_k_g64_rk8_kernel(const __half* __restrict__ src,
                                       std::uint8_t* __restrict__ dst,
                                       int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const __half* srow = src + static_cast<std::size_t>(tok) * dim;
  float x0 = (c0 < dim) ? __half2float(srow[c0]) : 0.0f;
  float x1 = (c1 < dim) ? __half2float(srow[c1]) : 0.0f;
  warp_fwht64(x0, x1);

  const float amax = warp_reduce_max(fmaxf(fabsf(x0), fabsf(x1)));
  const float d = amax / 127.0f;
  const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
  std::uint8_t* row = dst + static_cast<std::size_t>(tok) * row_bytes;
  if (c0 < dim) {
    row[c0] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, x0 * inv)))));
  }
  if (c1 < dim) {
    row[c1] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, x1 * inv)))));
  }
  if (lane == 0) {
    reinterpret_cast<__half*>(row + dim)[grp] = __float2half_rn(d);
  }
}

__global__ void dequant_k_g64_rk8_kernel(const std::uint8_t* __restrict__ src,
                                         __half* __restrict__ dst,
                                         int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const std::uint8_t* row = src + static_cast<std::size_t>(tok) * row_bytes;
  const float d = __half2float(reinterpret_cast<const __half*>(row + dim)[grp]);
  float x0 = (c0 < dim) ? (d * static_cast<float>(static_cast<std::int8_t>(row[c0]))) : 0.0f;
  float x1 = (c1 < dim) ? (d * static_cast<float>(static_cast<std::int8_t>(row[c1]))) : 0.0f;
  warp_fwht64(x0, x1);

  __half* drow = dst + static_cast<std::size_t>(tok) * dim;
  if (c0 < dim) drow[c0] = __float2half_rn(x0);
  if (c1 < dim) drow[c1] = __float2half_rn(x1);
}

// ---------------------------------------------------------------------------
// K (RK4V4): FWHT-64 + G64 RMS + Lloyd-Max 4-bit — 1 warp 处理 1 个 64 元素 group
// ---------------------------------------------------------------------------
__global__ void quant_k_g64_rk4_kernel(const __half* __restrict__ src,
                                       std::uint8_t* __restrict__ dst,
                                       int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const __half* srow = src + static_cast<std::size_t>(tok) * dim;
  float x0 = (c0 < dim) ? __half2float(srow[c0]) : 0.0f;
  float x1 = (c1 < dim) ? __half2float(srow[c1]) : 0.0f;
  warp_fwht64(x0, x1);

  const float sum_sq = warp_reduce_sum(x0 * x0 + x1 * x1);
  const float rms = sqrtf(sum_sq * (1.0f / 64.0f));
  const float inv = rms > 0.0f ? (1.0f / rms) : 0.0f;
  const std::uint8_t q0 = dev_quant_rk4(x0 * inv);
  const std::uint8_t q1 = dev_quant_rk4(x1 * inv);
  const std::uint8_t p0 = static_cast<std::uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, q0, 1));
  const std::uint8_t p1 = static_cast<std::uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, q1, 1));

  std::uint8_t* row = dst + static_cast<std::size_t>(tok) * row_bytes;
  const std::size_t packed_bytes = static_cast<std::size_t>((dim + 1) / 2);
  if ((lane & 1) == 0) {
    if (c0 < dim) row[grp * 32 + (lane >> 1)] = static_cast<std::uint8_t>(q0 | (p0 << 4));
    if (c1 < dim) row[grp * 32 + 16 + (lane >> 1)] = static_cast<std::uint8_t>(q1 | (p1 << 4));
  }
  if (lane == 0) {
    reinterpret_cast<__half*>(row + packed_bytes)[grp] = __float2half_rn(rms);
  }
}

__global__ void dequant_k_g64_rk4_kernel(const std::uint8_t* __restrict__ src,
                                         __half* __restrict__ dst,
                                         int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const std::uint8_t* row = src + static_cast<std::size_t>(tok) * row_bytes;
  const std::size_t packed_bytes = static_cast<std::size_t>((dim + 1) / 2);
  const float rms = __half2float(reinterpret_cast<const __half*>(row + packed_bytes)[grp]);
  float x0 = 0.0f, x1 = 0.0f;
  if (c0 < dim) {
    const std::uint8_t b0 = row[grp * 32 + (lane >> 1)];
    x0 = rms * dev_dequant_rk4((lane & 1) == 0 ? (b0 & 0x0Fu) : (b0 >> 4));
  }
  if (c1 < dim) {
    const std::uint8_t b1 = row[grp * 32 + 16 + (lane >> 1)];
    x1 = rms * dev_dequant_rk4((lane & 1) == 0 ? (b1 & 0x0Fu) : (b1 >> 4));
  }
  warp_fwht64(x0, x1);

  __half* drow = dst + static_cast<std::size_t>(tok) * dim;
  if (c0 < dim) drow[c0] = __float2half_rn(x0);
  if (c1 < dim) drow[c1] = __float2half_rn(x1);
}

// ---------------------------------------------------------------------------
// K (SealKV): 每 group(64) 保留 1 个 top-magnitude 异常通道 (uint16 idx, fp16 val)，
// 其余 63 值剔除异常后做 G64 INT8 量化，彻底防止单点异常拉大 scale。
// ---------------------------------------------------------------------------
__global__ void quant_k_sealkv_kernel(const __half* __restrict__ src,
                                      std::uint8_t* __restrict__ dst,
                                      int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const __half* srow = src + static_cast<std::size_t>(tok) * dim;
  float x0 = (c0 < dim) ? __half2float(srow[c0]) : 0.0f;
  float x1 = (c1 < dim) ? __half2float(srow[c1]) : 0.0f;

  // 在本 64 元素组内找幅值最大的 1 个通道（warp argmax）
  float my_mag = fabsf(x0);
  int my_col = c0;
  if (fabsf(x1) > my_mag) {
    my_mag = fabsf(x1);
    my_col = c1;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_xor_sync(0xFFFFFFFFu, my_mag, off);
    const int oc = __shfl_xor_sync(0xFFFFFFFFu, my_col, off);
    if (om > my_mag || (om == my_mag && oc < my_col)) {
      my_mag = om;
      my_col = oc;
    }
  }
  const int out_col = my_col;
  if (c0 == out_col) x0 = 0.0f;
  if (c1 == out_col) x1 = 0.0f;

  const float amax = warp_reduce_max(fmaxf(fabsf(x0), fabsf(x1)));
  const float d = amax / 127.0f;
  const float inv = d > 0.0f ? (1.0f / d) : 0.0f;

  std::uint8_t* row = dst + static_cast<std::size_t>(tok) * row_bytes;
  if (c0 < dim) {
    row[c0] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, x0 * inv)))));
  }
  if (c1 < dim) {
    row[c1] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, x1 * inv)))));
  }
  if (lane == 0) {
    reinterpret_cast<__half*>(row + dim)[grp] = __float2half_rn(d);
    const std::size_t meta_off = static_cast<std::size_t>(dim) + static_cast<std::size_t>(ngrp) * 2;
    auto* out_idx = reinterpret_cast<std::uint16_t*>(row + meta_off);
    auto* out_val = reinterpret_cast<__half*>(row + meta_off + static_cast<std::size_t>(ngrp) * 2);
    out_idx[grp] = static_cast<std::uint16_t>(out_col < dim ? out_col : 0);
    out_val[grp] = (out_col < dim) ? srow[out_col] : __float2half_rn(0.0f);
  }
}

__global__ void dequant_k_sealkv_kernel(const std::uint8_t* __restrict__ src,
                                        __half* __restrict__ dst,
                                        int ntok, int dim, std::size_t row_bytes) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ngrp = (dim + 63) / 64;
  if (warp_id >= ntok * ngrp) return;

  const int tok = warp_id / ngrp;
  const int grp = warp_id - tok * ngrp;
  const int base = grp * 64;
  const int c0 = base + lane;
  const int c1 = base + lane + 32;
  const std::uint8_t* row = src + static_cast<std::size_t>(tok) * row_bytes;
  const float d = __half2float(reinterpret_cast<const __half*>(row + dim)[grp]);
  __half* drow = dst + static_cast<std::size_t>(tok) * dim;
  if (c0 < dim) drow[c0] = __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(row[c0])));
  if (c1 < dim) drow[c1] = __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(row[c1])));
  if (lane == 0) {
    const std::size_t meta_off = static_cast<std::size_t>(dim) + static_cast<std::size_t>(ngrp) * 2;
    const auto* out_idx = reinterpret_cast<const std::uint16_t*>(row + meta_off);
    const auto* out_val = reinterpret_cast<const __half*>(row + meta_off + static_cast<std::size_t>(ngrp) * 2);
    const std::uint16_t col = out_idx[grp];
    if (col < dim) drow[col] = out_val[grp];
  }
}

}  // namespace

GpuKvFormat parse_format_name(const char* name) noexcept {
  if (!name || !name[0]) return GpuKvFormat::F16;
  char buf[16] = {};
  for (int i = 0; i < 15 && name[i]; ++i) {
    buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(name[i])));
  }
  if (std::strcmp(buf, "int8") == 0 || std::strcmp(buf, "q8") == 0 || std::strcmp(buf, "q8_0") == 0) {
    return GpuKvFormat::Q8_0;
  }
  if (std::strcmp(buf, "rk8v4") == 0) return GpuKvFormat::RK8V4;
  if (std::strcmp(buf, "rk4v4") == 0) return GpuKvFormat::RK4V4;
  if (std::strcmp(buf, "sealkv") == 0) return GpuKvFormat::SEALKV;
  return GpuKvFormat::F16;
}

std::size_t q8_0_plane_bytes(int dim) noexcept {
  return static_cast<std::size_t>((dim + 31) / 32) * 34u;
}
std::size_t rk8v4_k_plane_bytes(int dim) noexcept {
  return static_cast<std::size_t>(dim) + static_cast<std::size_t>((dim + 63) / 64) * 2u;
}
std::size_t rk4v4_k_plane_bytes(int dim) noexcept {
  return static_cast<std::size_t>((dim + 1) / 2) + static_cast<std::size_t>((dim + 63) / 64) * 2u;
}
std::size_t i4_g32_v_plane_bytes(int dim) noexcept {
  return static_cast<std::size_t>((dim + 1) / 2) + static_cast<std::size_t>((dim + 31) / 32) * 2u;
}
std::size_t sealkv_outlier_slots(int dim) noexcept {
  return static_cast<std::size_t>((dim + 63) / 64);
}
std::size_t sealkv_k_plane_bytes(int dim) noexcept {
  return rk8v4_k_plane_bytes(dim) + sealkv_outlier_slots(dim) * 4u;
}

std::size_t bytes_per_token_kv(GpuKvFormat fmt, int kv_dim) noexcept {
  switch (fmt) {
    case GpuKvFormat::F16: return static_cast<std::size_t>(kv_dim) * 4u;
    case GpuKvFormat::Q8_0: return q8_0_plane_bytes(kv_dim) * 2u;
    case GpuKvFormat::RK8V4: return rk8v4_k_plane_bytes(kv_dim) + i4_g32_v_plane_bytes(kv_dim);
    case GpuKvFormat::RK4V4: return rk4v4_k_plane_bytes(kv_dim) + i4_g32_v_plane_bytes(kv_dim);
    case GpuKvFormat::SEALKV: return sealkv_k_plane_bytes(kv_dim) + i4_g32_v_plane_bytes(kv_dim);
  }
  return static_cast<std::size_t>(kv_dim) * 4u;
}

cudaError_t launch_kv_quant_encode(GpuKvFormat fmt,
                                   const __half* k_src, const __half* v_src,
                                   std::uint8_t* k_dst, std::uint8_t* v_dst,
                                   int ntok, int kv_dim, int /*head_dim*/,
                                   cudaStream_t stream) {
  if (ntok <= 0 || kv_dim <= 0) return cudaSuccess;
  if (fmt == GpuKvFormat::F16) {
    const std::size_t bytes = static_cast<std::size_t>(ntok) * kv_dim * sizeof(__half);
    cudaError_t e = cudaMemcpyAsync(k_dst, k_src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(v_dst, v_src, bytes, cudaMemcpyDeviceToDevice, stream);
  }
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int ngrp32 = (kv_dim + 31) / 32;
  const int ngrp64 = (kv_dim + 63) / 64;
  const int blk32 = (ntok * ngrp32 + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int blk64 = (ntok * ngrp64 + kWarpsPerBlock - 1) / kWarpsPerBlock;

  if (fmt == GpuKvFormat::Q8_0) {
    const std::size_t rb = q8_0_plane_bytes(kv_dim);
    quant_q8_g32_kernel<<<blk32, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rb);
    quant_q8_g32_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, rb);
  } else if (fmt == GpuKvFormat::RK8V4) {
    quant_k_g64_rk8_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rk8v4_k_plane_bytes(kv_dim));
    quant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  } else if (fmt == GpuKvFormat::RK4V4) {
    quant_k_g64_rk4_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rk4v4_k_plane_bytes(kv_dim));
    quant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  } else if (fmt == GpuKvFormat::SEALKV) {
    quant_k_sealkv_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, sealkv_k_plane_bytes(kv_dim));
    quant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  }
  return cudaGetLastError();
}

cudaError_t launch_kv_quant_decode(GpuKvFormat fmt,
                                   const std::uint8_t* k_src, const std::uint8_t* v_src,
                                   __half* k_dst, __half* v_dst,
                                   int ntok, int kv_dim, int /*head_dim*/,
                                   cudaStream_t stream) {
  if (ntok <= 0 || kv_dim <= 0) return cudaSuccess;
  if (fmt == GpuKvFormat::F16) {
    const std::size_t bytes = static_cast<std::size_t>(ntok) * kv_dim * sizeof(__half);
    cudaError_t e = cudaMemcpyAsync(k_dst, k_src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(v_dst, v_src, bytes, cudaMemcpyDeviceToDevice, stream);
  }
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int ngrp32 = (kv_dim + 31) / 32;
  const int ngrp64 = (kv_dim + 63) / 64;
  const int blk32 = (ntok * ngrp32 + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int blk64 = (ntok * ngrp64 + kWarpsPerBlock - 1) / kWarpsPerBlock;

  if (fmt == GpuKvFormat::Q8_0) {
    const std::size_t rb = q8_0_plane_bytes(kv_dim);
    dequant_q8_g32_kernel<<<blk32, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rb);
    dequant_q8_g32_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, rb);
  } else if (fmt == GpuKvFormat::RK8V4) {
    dequant_k_g64_rk8_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rk8v4_k_plane_bytes(kv_dim));
    dequant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  } else if (fmt == GpuKvFormat::RK4V4) {
    dequant_k_g64_rk4_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, rk4v4_k_plane_bytes(kv_dim));
    dequant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  } else if (fmt == GpuKvFormat::SEALKV) {
    dequant_k_sealkv_kernel<<<blk64, kThreads, 0, stream>>>(k_src, k_dst, ntok, kv_dim, sealkv_k_plane_bytes(kv_dim));
    dequant_v_g32_i4_kernel<<<blk32, kThreads, 0, stream>>>(v_src, v_dst, ntok, kv_dim, i4_g32_v_plane_bytes(kv_dim));
  }
  return cudaGetLastError();
}

}  // namespace pt10::gpu_kv
