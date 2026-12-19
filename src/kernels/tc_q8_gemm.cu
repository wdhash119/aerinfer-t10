// SPDX-License-Identifier: Apache-2.0
// M13-TrackB（T-25，worker-trackb）：sm_75 Tensor Core 量化 GEMM（opt-in PT10_TC_GEMM=1）。
//   Y[m, rows] = X[m, cols] * W[rows, cols]^T
//   - 激活 X：Q8_1 块图（每 32 值：half d, half s, 32×int8；行主）。双路模式（默认）把 X 拆成
//     hi + lo 两级 Q8_1（x ≈ q1*half(d1) + q2*half(d2)，第二级补偿 d1 半精度舍入与舍入残差），
//     单级（PT10_TC_GEMM_MODE=single，实验）只有 hi；两者 hi 块与 mmq_quantize_q8_1 逐位同算术；
//   - 权重 W：GGUF Q8_0 块直读（34B/32 值：half d + 32×int8），不解码成 F32；
//   - 计算：mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32（Turing IMMA，参考 fdec_int8tc_sm75.cu
//     的内联 PTX 与片段布局）。每个 32 值块 = 两次 k16 mma 得 int32 精确点积，再用
//     dA[token]*dB[weight row] 做 FP32 累积（fmaf）；双路时 hi 与 lo 各一组 mma，固定顺序累加
//     （k 块升序、每块内 hi→lo），确定性。
// 有损说明：单级激活 int8 量化（±127/块）带来可测质量差异；双路把激活误差降到 ~1/127² 量级
// （仅剩两级半精度 scale 舍入与 FP32 累加顺序）。默认关闭时本文件不被调用，Track A 逐位路径
// 不变。权重指针要求 2 字节对齐（GGUF 张量 32B 对齐、Q8_0 行/块步长 34B 均为偶数，满足）；
// cols 为 32 的倍数。
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace pt10::kernels {
namespace {

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, what, cudaGetErrorString(err));
  }
}

__device__ __forceinline__ void mma_m8n8k16_s8s8(int& d0, int& d1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1}, {%2}, {%3}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a), "r"(b));
#else
  (void)d0; (void)d1; (void)a; (void)b;
#endif
}

__device__ __forceinline__ uint16_t ld_u16g(const void* p) {
  return __ldg(reinterpret_cast<const unsigned short*>(p));
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}

// 2 字节对齐地址读 32 位（Q8_0 块 qs 起始偏移 2，块步长 34 保持偶数对齐）。
__device__ __forceinline__ uint32_t ld_u32_even(const uint8_t* p) {
  const uint32_t lo = (uint32_t)ld_u16g(p);
  const uint32_t hi = (uint32_t)ld_u16g(p + 2);
  return lo | (hi << 16);
}

// Q8_1 块（mmq_gemv.cu 的 BlockQ8_1 同布局：d/s 各 half，qs[32]；共 36B，4 字节对齐）。
struct Q81Block {
  uint16_t d;
  uint16_t s;
  int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q8_1 block layout");

__device__ __forceinline__ void pack8_to_qs(int8_t* dst, const int* q) {
  uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
  d32[0] = (uint32_t)(uint8_t)(int8_t)q[0] | ((uint32_t)(uint8_t)(int8_t)q[1] << 8) |
           ((uint32_t)(uint8_t)(int8_t)q[2] << 16) | ((uint32_t)(uint8_t)(int8_t)q[3] << 24);
  d32[1] = (uint32_t)(uint8_t)(int8_t)q[4] | ((uint32_t)(uint8_t)(int8_t)q[5] << 8) |
           ((uint32_t)(uint8_t)(int8_t)q[6] << 16) | ((uint32_t)(uint8_t)(int8_t)q[7] << 24);
}

// 双路 Q8_1 量化：hi 与 mmq_quantize_q8_1 同算术（amax/127、roundf、sum*d 存 half），
// lo 对 r = x - q1*half(d1) 再做同样量化（用 half(d1) 的 float 值，补偿 half 舍入）。
__global__ void quantize_q8_1_dual_kernel(const float* __restrict__ x, Q81Block* __restrict__ out,
                                          long long cols, long long m) {
  const long long nb = cols / 32;
  const long long tot = m * nb;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  const long long row = idx / nb;
  const long long kb = idx - row * nb;
  const float* xb = x + row * cols + kb * 32;
  float v[32];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    v[j] = xb[j];
    const float av = fabsf(v[j]);
    amax = av > amax ? av : amax;
  }
  const float d = amax / 127.0f;
  const float id = amax == 0.0f ? 0.0f : 1.0f / d;
  int q1[32];
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int qi = (int)roundf(v[j] * id);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    q1[j] = qi;
    sum += qi;
  }
  Q81Block* bh = out + (row * 2 * nb + 2 * kb);
  bh->d = __half_as_ushort(__float2half(d));
  bh->s = __half_as_ushort(__float2half((float)sum * d));
  int8_t* hq = bh->qs;
#pragma unroll
  for (int j = 0; j < 32; j += 8) pack8_to_qs(hq + j, q1 + j);
  const float d1h = half_bits_to_f32(bh->d);
  float r[32];
  float amax2 = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    r[j] = v[j] - (float)q1[j] * d1h;
    const float av = fabsf(r[j]);
    amax2 = av > amax2 ? av : amax2;
  }
  const float d2 = amax2 / 127.0f;
  const float id2 = amax2 == 0.0f ? 0.0f : 1.0f / d2;
  int q2[32];
  int sum2 = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int qi = (int)roundf(r[j] * id2);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    q2[j] = qi;
    sum2 += qi;
  }
  Q81Block* bl = bh + 1;
  bl->d = __half_as_ushort(__float2half(d2));
  bl->s = __half_as_ushort(__float2half((float)sum2 * d2));
  int8_t* lq = bl->qs;
#pragma unroll
  for (int j = 0; j < 32; j += 8) pack8_to_qs(lq + j, q2 + j);
}

// blockIdx.x = n tile（权重行），blockIdx.y = m tile（token 行）。
// 每 warp 计算 32(token) × 32(weights) 输出；BM/32 × BN/32 个 warp。
template <int BM, int BN, bool DUAL>
__global__ __launch_bounds__(32 * (BM / 32) * (BN / 32)) void tc_q8_gemm_kernel(
    const uint8_t* __restrict__ w, long long rows, long long cols, const Q81Block* __restrict__ xq,
    long long m, float* __restrict__ y) {
  constexpr int kWhM = BM / 32;
  constexpr int kWn = BN / 32;
  constexpr int kWarps = kWhM * kWn;
  constexpr int kThreads = 32 * kWarps;
  constexpr int kAcc2 = DUAL ? BM : 1;
  const long long nkb = cols / 32;
  const long long xrow_nkb = DUAL ? 2 * nkb : nkb;

  __shared__ __align__(16) int8_t sA[BM][32];
  __shared__ __align__(16) int8_t sA2[kAcc2][32];
  __shared__ __align__(16) int8_t sB[BN][32];
  __shared__ float sAd[DUAL ? 2 : 1][BM];
  __shared__ float sBd[BN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const long long n0 = (long long)blockIdx.x * BN;
  const long long m0 = (long long)blockIdx.y * BM;
  const int wm = warp / kWn;
  const int wn = warp % kWn;
  const int base_r = wm * 32;
  const int base_c = wn * 32;
  const std::size_t w_row_bytes = (std::size_t)nkb * 34u;

  float acc[4][4][2];
#pragma unroll
  for (int ar = 0; ar < 4; ++ar)
#pragma unroll
    for (int bc = 0; bc < 4; ++bc)
#pragma unroll
      for (int e = 0; e < 2; ++e) acc[ar][bc][e] = 0.0f;

  constexpr int kAThreadsPerRow = 2;
  constexpr int kBThreadsPerRow = kThreads / BN >= 1 ? kThreads / BN : 1;
  const int arow = tid / kAThreadsPerRow;
  const int apart = tid % kAThreadsPerRow;
  const int brow = tid / kBThreadsPerRow;
  const int bpart = tid % kBThreadsPerRow;
  constexpr int kBChunk = 32 / kBThreadsPerRow;

  for (long long kb = 0; kb < nkb; ++kb) {
    if (arow < BM) {
      const long long row = m0 + arow;
      if (row < m) {
        const Q81Block* blk = xq + row * xrow_nkb + (DUAL ? 2 * kb : kb);
        if (apart == 0) sAd[0][arow] = half_bits_to_f32(blk->d);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(blk->qs) + apart * 4;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[arow][apart * 16]);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
        if (DUAL) {
          const Q81Block* blk2 = blk + 1;
          if (apart == 0) sAd[1][arow] = half_bits_to_f32(blk2->d);
          const uint32_t* src2 = reinterpret_cast<const uint32_t*>(blk2->qs) + apart * 4;
          uint32_t* dst2 = reinterpret_cast<uint32_t*>(&sA2[arow][apart * 16]);
          dst2[0] = src2[0];
          dst2[1] = src2[1];
          dst2[2] = src2[2];
          dst2[3] = src2[3];
        }
      } else {
        if (apart == 0) {
          sAd[0][arow] = 0.0f;
          if (DUAL) sAd[1][arow] = 0.0f;
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[arow][apart * 16]);
        dst[0] = dst[1] = dst[2] = dst[3] = 0u;
        if (DUAL) {
          uint32_t* dst2 = reinterpret_cast<uint32_t*>(&sA2[arow][apart * 16]);
          dst2[0] = dst2[1] = dst2[2] = dst2[3] = 0u;
        }
      }
    }
    if (brow < BN) {
      const long long wrow = n0 + brow;
      if (wrow < rows) {
        const uint8_t* blk = w + (std::size_t)wrow * w_row_bytes + (std::size_t)kb * 34u;
        if (bpart == 0) sBd[brow] = half_bits_to_f32(ld_u16g(blk));
        const uint8_t* src = blk + 2 + bpart * kBChunk;
#pragma unroll
        for (int j = 0; j < kBChunk; j += 4) {
          const uint32_t v = ld_u32_even(src + j);
          *reinterpret_cast<uint32_t*>(&sB[brow][bpart * kBChunk + j]) = v;
        }
      } else {
        if (bpart == 0) sBd[brow] = 0.0f;
#pragma unroll
        for (int j = 0; j < kBChunk; j += 4) {
          *reinterpret_cast<uint32_t*>(&sB[brow][bpart * kBChunk + j]) = 0u;
        }
      }
    }
    __syncthreads();

    uint32_t a0[4], a1[4], b0[4], b1[4];
    uint32_t a0l[4], a1l[4];
#pragma unroll
    for (int ar = 0; ar < 4; ++ar) {
      const int r = base_r + ar * 8 + g;
      a0[ar] = *reinterpret_cast<const uint32_t*>(&sA[r][t * 4]);
      a1[ar] = *reinterpret_cast<const uint32_t*>(&sA[r][16 + t * 4]);
      if (DUAL) {
        a0l[ar] = *reinterpret_cast<const uint32_t*>(&sA2[r][t * 4]);
        a1l[ar] = *reinterpret_cast<const uint32_t*>(&sA2[r][16 + t * 4]);
      } else {
        a0l[ar] = a1l[ar] = 0u;
      }
    }
#pragma unroll
    for (int bc = 0; bc < 4; ++bc) {
      const int c = base_c + bc * 8 + g;
      b0[bc] = *reinterpret_cast<const uint32_t*>(&sB[c][t * 4]);
      b1[bc] = *reinterpret_cast<const uint32_t*>(&sB[c][16 + t * 4]);
    }
#pragma unroll
    for (int ar = 0; ar < 4; ++ar) {
      const int rr = base_r + ar * 8 + g;
      const float da = sAd[0][rr];
      const float dal = DUAL ? sAd[1][rr] : 0.0f;
#pragma unroll
      for (int bc = 0; bc < 4; ++bc) {
        int d0 = 0, d1 = 0;
        mma_m8n8k16_s8s8(d0, d1, a0[ar], b0[bc]);
        mma_m8n8k16_s8s8(d0, d1, a1[ar], b1[bc]);
        const int c0 = base_c + bc * 8 + 2 * t;
        const float db0 = sBd[c0];
        const float db1 = sBd[c0 + 1];
        acc[ar][bc][0] = fmaf((float)d0, da * db0, acc[ar][bc][0]);
        acc[ar][bc][1] = fmaf((float)d1, da * db1, acc[ar][bc][1]);
        if (DUAL) {
          int e0 = 0, e1 = 0;
          mma_m8n8k16_s8s8(e0, e1, a0l[ar], b0[bc]);
          mma_m8n8k16_s8s8(e0, e1, a1l[ar], b1[bc]);
          acc[ar][bc][0] = fmaf((float)e0, dal * db0, acc[ar][bc][0]);
          acc[ar][bc][1] = fmaf((float)e1, dal * db1, acc[ar][bc][1]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int ar = 0; ar < 4; ++ar) {
    const long long row = m0 + base_r + ar * 8 + g;
    if (row >= m) continue;
    float* yrow = y + row * rows;
#pragma unroll
    for (int bc = 0; bc < 4; ++bc) {
      const long long col0 = n0 + base_c + bc * 8 + 2 * t;
      if (col0 < rows) yrow[col0] = acc[ar][bc][0];
      if (col0 + 1 < rows) yrow[col0 + 1] = acc[ar][bc][1];
    }
  }
}

template <int BM, int BN, bool DUAL>
void launch_tile(const void* w, long long rows, long long cols, const float* x, void* xq,
                 long long m, float* y, cudaStream_t s) {
  if (DUAL) {
    const long long tot = m * (cols / 32);
    const int threads = 128;
    const int grid = (int)((tot + threads - 1) / threads);
    quantize_q8_1_dual_kernel<<<grid, threads, 0, s>>>(x, reinterpret_cast<Q81Block*>(xq), cols, m);
    ck(cudaGetLastError(), "quantize_q8_1_dual launch");
  } else {
    mmq_quantize_q8_1(x, xq, cols, m, reinterpret_cast<void*>(s));
  }
  const unsigned gx = (unsigned)((rows + BN - 1) / BN);
  const unsigned gy = (unsigned)((m + BM - 1) / BM);
  tc_q8_gemm_kernel<BM, BN, DUAL><<<dim3(gx, gy), 32 * (BM / 32) * (BN / 32), 0, s>>>(
      reinterpret_cast<const uint8_t*>(w), rows, cols, reinterpret_cast<const Q81Block*>(xq), m, y);
  ck(cudaGetLastError(), "tc_q8_gemm launch");
}

int tile_choice() {
  const char* e = std::getenv("PT10_TC_GEMM_TILE");
  if (e != nullptr) {
    if (std::strcmp(e, "64x64") == 0) return 0;
    if (std::strcmp(e, "64x128") == 0) return 2;
    if (std::strcmp(e, "128x128") == 0) return 3;
  }
  return 1;  // 128x64
}

void dispatch(const void* w, long long rows, long long cols, const float* x, void* xq, long long m,
              float* y, cudaStream_t s, bool dual) {
  if (dual) {
    switch (tile_choice()) {
      case 0: launch_tile<64, 64, true>(w, rows, cols, x, xq, m, y, s); break;
      case 2: launch_tile<64, 128, true>(w, rows, cols, x, xq, m, y, s); break;
      case 3: launch_tile<128, 128, true>(w, rows, cols, x, xq, m, y, s); break;
      default: launch_tile<128, 64, true>(w, rows, cols, x, xq, m, y, s); break;
    }
  } else {
    switch (tile_choice()) {
      case 0: launch_tile<64, 64, false>(w, rows, cols, x, xq, m, y, s); break;
      case 2: launch_tile<64, 128, false>(w, rows, cols, x, xq, m, y, s); break;
      case 3: launch_tile<128, 128, false>(w, rows, cols, x, xq, m, y, s); break;
      default: launch_tile<128, 64, false>(w, rows, cols, x, xq, m, y, s); break;
    }
  }
}

}  // namespace

std::size_t tc_q8_gemm_xq_bytes(std::int64_t cols, std::int64_t m) {
  if (cols <= 0 || m <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument,
                "tc_q8_gemm_xq_bytes: cols must be >0 multiple of 32, m > 0");
  }
  return mmq_q8_1_bytes(cols, m);
}

std::size_t tc_q8_gemm_xq_bytes_dual(std::int64_t cols, std::int64_t m) {
  if (cols <= 0 || m <= 0 || cols % 32 != 0) {
    throw Error(Error::Code::InvalidArgument,
                "tc_q8_gemm_xq_bytes_dual: cols must be >0 multiple of 32, m > 0");
  }
  return (std::size_t)m * (std::size_t)(cols / 32) * 2u * 36u;
}

static void check_tc_args(const void* w, std::int64_t rows, std::int64_t cols, const float* x,
                          void* xq, std::int64_t m, float* y) {
  if (rows <= 0 || cols <= 0 || m <= 0 || cols % 32 != 0 || w == nullptr || x == nullptr ||
      xq == nullptr || y == nullptr) {
    throw Error(Error::Code::InvalidArgument,
                "tc_q8_gemm: invalid rows/cols/m or null pointer (cols must be multiple of 32)");
  }
}

void tc_q8_gemm_q8_0(const void* w, std::int64_t rows, std::int64_t cols, const float* x,
                     void* xq_scratch, std::int64_t m, float* y, void* stream) {
  check_tc_args(w, rows, cols, x, xq_scratch, m, y);
  dispatch(w, rows, cols, x, xq_scratch, m, y, reinterpret_cast<cudaStream_t>(stream), false);
}

void tc_q8_gemm_q8_0_dual(const void* w, std::int64_t rows, std::int64_t cols, const float* x,
                          void* xq_scratch, std::int64_t m, float* y, void* stream) {
  check_tc_args(w, rows, cols, x, xq_scratch, m, y);
  dispatch(w, rows, cols, x, xq_scratch, m, y, reinterpret_cast<cudaStream_t>(stream), true);
}

}  // namespace pt10::kernels
