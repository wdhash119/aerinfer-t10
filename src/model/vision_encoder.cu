// SPDX-License-Identifier: Apache-2.0
// src/model/vision_encoder.cu — Qwen3-VL / Qwen4-VL ViT + qwen3vl_merger CUDA 编码器实现 (sm_75)。
// 权重布局与真实 Qwen4-35B-A3B-OpenUncensored-vision-FP16.gguf 严格一致：
//   v.patch_embd.weight / .weight.1 : F16 [16, 16, 3, 1152] (GGUF dims: kw, kh, c, out)
//   v.patch_embd.bias               : F32 [1152]
//   v.position_embd.weight          : F32 [1152, 2304] (48x48)
//   v.blk.{i}.ln1/ln2.{weight,bias} : F32 [1152]
//   v.blk.{i}.attn_qkv.weight/bias  : F16 [1152, 3456] / F32 [3456]
//   v.blk.{i}.attn_out.weight/bias  : F16 [1152, 1152] / F32 [1152]
//   v.blk.{i}.ffn_up.weight/bias    : F16 [1152, 4304] / F32 [4304]
//   v.blk.{i}.ffn_down.weight/bias  : F16 [4304, 1152] / F32 [1152]
//   v.post_ln.{weight,bias}         : F32 [1152]
//   mm.0.{weight,bias}              : F16 [4608, 4608] / F32 [4608]
//   mm.2.{weight,bias}              : F16 [4608, 2048] / F32 [2048]
#include "vision_encoder.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "pt10/gguf.hpp"
#include "pt10/types.hpp"

namespace pt10::vision {
namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, std::string("vision_encoder CUDA error: ") + what,
                cudaGetErrorString(err));
  }
}

inline void ck_cublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw Error(Error::Code::Device, std::string("vision_encoder cuBLAS error: ") + what,
                std::to_string(static_cast<int>(st)));
  }
}

// ---------------------------------------------------------------- CUDA kernels

// 将双线性插值后的 RGB 图像切块并展平为 [N_patches, patch_dim]，同时做 (x - mean)/std 归一化。
__global__ void vit_extract_patches_f16_kernel(const float* __restrict__ rgb01,
                                               int img_w, int img_h,
                                               int patch_sz, int grid_w, int grid_h,
                                               float mean0, float mean1, float mean2,
                                               float inv_std0, float inv_std1, float inv_std2,
                                               __half* __restrict__ out_patches) {
  const int p_dim = 3 * patch_sz * patch_sz;
  const int n_patches = grid_h * grid_w;
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (idx >= n_patches * p_dim) return;
  const int p_idx = idx / p_dim;
  const int rem = idx - p_idx * p_dim;
  const int py = p_idx / grid_w;
  const int px = p_idx - py * grid_w;
  // GGUF dims=(kw, kh, c, out) -> 行内布局 c-slowest, kh, kw-fastest
  const int c = rem / (patch_sz * patch_sz);
  const int rc = rem - c * patch_sz * patch_sz;
  const int ky = rc / patch_sz;
  const int kx = rc - ky * patch_sz;
  const int y = py * patch_sz + ky;
  const int x = px * patch_sz + kx;
  const float val = rgb01[(y * img_w + x) * 3 + c];
  const float mean = (c == 0) ? mean0 : ((c == 1) ? mean1 : mean2);
  const float istd = (c == 0) ? inv_std0 : ((c == 1) ? inv_std1 : inv_std2);
  out_patches[idx] = __float2half_rn((val - mean) * istd);
}

// 逐行将 W0 + W1 合并为一个 F16 矩阵（单帧图像重复两次时间步等效于 W0+W1）。
__global__ void vit_add_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                   __half* __restrict__ out, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    out[idx] = __float2half_rn(__half2float(a[idx]) + __half2float(b[idx]));
  }
}

// 叠加 patch bias + 双线性插值后的 2D 位置编码（写入 FP32 残差流，避免深层 x_max > 7000 时 FP16 舍入失真）。
__global__ void vit_add_bias_pos_f32_kernel(const __half* __restrict__ proj,
                                            float* __restrict__ x_f32,
                                            const float* __restrict__ bias,
                                            const float* __restrict__ pos_embd,
                                            int pos_grid, int grid_h, int grid_w, int dim) {
  const int p_idx = static_cast<int>(blockIdx.x);
  if (p_idx >= grid_h * grid_w) return;
  const int py = p_idx / grid_w;
  const int px = p_idx - py * grid_w;

  const float fy = (grid_h > 1) ? (static_cast<float>(py) * (pos_grid - 1) / (grid_h - 1)) : 0.0f;
  const float fx = (grid_w > 1) ? (static_cast<float>(px) * (pos_grid - 1) / (grid_w - 1)) : 0.0f;
  const int y0 = min(static_cast<int>(floorf(fy)), pos_grid - 1);
  const int x0 = min(static_cast<int>(floorf(fx)), pos_grid - 1);
  const int y1 = min(y0 + 1, pos_grid - 1);
  const int x1 = min(x0 + 1, pos_grid - 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);
  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const float* p00 = pos_embd + static_cast<std::size_t>(y0 * pos_grid + x0) * dim;
  const float* p01 = pos_embd + static_cast<std::size_t>(y0 * pos_grid + x1) * dim;
  const float* p10 = pos_embd + static_cast<std::size_t>(y1 * pos_grid + x0) * dim;
  const float* p11 = pos_embd + static_cast<std::size_t>(y1 * pos_grid + x1) * dim;

  const __half* prow = proj + static_cast<std::size_t>(p_idx) * dim;
  float* row = x_f32 + static_cast<std::size_t>(p_idx) * dim;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
    const float pe = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
    row[d] = __half2float(prow[d]) + bias[d] + pe;
  }
}

// 精确 LayerNorm (FP32 残差流输入、FP32 规约、FP16 输出供 Tensor Core GEMM 使用)。
__global__ void vit_layernorm_f32_to_f16_kernel(const float* __restrict__ x,
                                                const float* __restrict__ w,
                                                const float* __restrict__ b,
                                                __half* __restrict__ out,
                                                int n_rows, int dim, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n_rows) return;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  __half* orow = out + static_cast<std::size_t>(row) * dim;

  float sum = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
    sum += xr[i];
  }
  __shared__ float sdata[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) sdata[warp] = sum;
  __syncthreads();
  const int n_warps = (blockDim.x + 31) >> 5;
  if (warp == 0) {
    float v = (lane < n_warps) ? sdata[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sdata[0] = v / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = sdata[0];

  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
    const float d = xr[i] - mean;
    sq += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  if (lane == 0) sdata[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < n_warps) ? sdata[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sdata[0] = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_std = sdata[0];

  for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
    const float v = (xr[i] - mean) * inv_std * w[i] + b[i];
    orow[i] = __float2half_rn(v);
  }
}

__global__ void vit_add_bias_f16_kernel(__half* __restrict__ x, const float* __restrict__ b,
                                        int n_rows, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(n_rows) * dim;
  if (idx < total) {
    const int col = static_cast<int>(idx % static_cast<std::size_t>(dim));
    x[idx] = __float2half_rn(__half2float(x[idx]) + b[col]);
  }
}

__global__ void vit_add_bias_gelu_f16_kernel(__half* __restrict__ x, const float* __restrict__ b,
                                             int n_rows, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(n_rows) * dim;
  if (idx < total) {
    const int col = static_cast<int>(idx % static_cast<std::size_t>(dim));
    const float v = __half2float(x[idx]) + b[col];
    const float g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    x[idx] = __float2half_rn(g);
  }
}

__global__ void vit_residual_add_bias_f32_kernel(float* __restrict__ dst_f32,
                                                 const __half* __restrict__ src,
                                                 const float* __restrict__ bias,
                                                 int n_rows, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(n_rows) * dim;
  if (idx < total) {
    const int col = static_cast<int>(idx % static_cast<std::size_t>(dim));
    dst_f32[idx] += __half2float(src[idx]) + bias[col];
  }
}

// Qwen3-VL / Qwen4-VL ViT 2D Vision RoPE (NeoX rotate_half 风格，theta = 10000)。
// 前 half/2 维频率对应行坐标 py，后 half/2 维频率对应列坐标 px；原地旋转 Q 与 K。
__global__ void vit_apply_rope_2d_f16_kernel(__half* __restrict__ qkv,
                                             int n_tok, int grid_w,
                                             int n_heads, int head_dim, float theta,
                                             int swap_xy, float sin_sign) {
  const int pair = static_cast<int>(blockIdx.x);
  const int h = pair % n_heads;
  const int qi = pair / n_heads;
  if (qi >= n_tok) return;
  const int half = head_dim / 2;
  const int quarter = half / 2;
  const int d = static_cast<int>(threadIdx.x);
  if (d >= half) return;

  const int py = qi / grid_w;
  const int px = qi - py * grid_w;
  const int k = (d >= quarter) ? (d - quarter) : d;
  const float freq = powf(theta, -static_cast<float>(2 * k) / static_cast<float>(half));
  const int coord = swap_xy ? ((d >= quarter) ? py : px) : ((d >= quarter) ? px : py);
  const float angle = static_cast<float>(coord) * freq;
  const float c = cosf(angle);
  const float s = sin_sign * sinf(angle);

  const int dim = n_heads * head_dim;
  const std::size_t qkv_off = static_cast<std::size_t>(qi) * (3 * dim) + static_cast<std::size_t>(h) * head_dim;
  // Q
  {
    __half* q = qkv + qkv_off;
    const float q0 = __half2float(q[d]);
    const float q1 = __half2float(q[d + half]);
    q[d] = __float2half_rn(q0 * c - q1 * s);
    q[d + half] = __float2half_rn(q1 * c + q0 * s);
  }
  // K
  {
    __half* kv = qkv + qkv_off + dim;
    const float k0 = __half2float(kv[d]);
    const float k1 = __half2float(kv[d + half]);
    kv[d] = __float2half_rn(k0 * c - k1 * s);
    kv[d + half] = __float2half_rn(k1 * c + k0 * s);
  }
}

// 双向多头自注意力（online softmax，无 O(N^2) 显存占用）。
// qkv 布局: [n_tok, 3 * dim]，前 dim 为 Q，中 dim 为 K，后 dim 为 V。
// 1 block 处理 1 个 (query_token, head)，blockDim.x = 32 (1 warp)。
__global__ void vit_qkv_attn_f16_kernel(const __half* __restrict__ qkv,
                                        __half* __restrict__ out,
                                        int n_tok, int n_heads, int head_dim, float scale) {
  const int pair = static_cast<int>(blockIdx.x);
  const int h = pair % n_heads;
  const int qi = pair / n_heads;
  if (qi >= n_tok) return;
  const int dim = n_heads * head_dim;
  const int qkv_stride = 3 * dim;
  const int lane = static_cast<int>(threadIdx.x);

  const __half* q_ptr = qkv + static_cast<std::size_t>(qi) * qkv_stride + h * head_dim;
  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d < head_dim) q_reg[i] = __half2float(q_ptr[d]) * scale;
  }

  float m_val = -1.0e30f;
  float l_val = 0.0f;
  for (int ki = 0; ki < n_tok; ++ki) {
    const __half* k_ptr = qkv + static_cast<std::size_t>(ki) * qkv_stride + dim + h * head_dim;
    const __half* v_ptr = qkv + static_cast<std::size_t>(ki) * qkv_stride + 2 * dim + h * head_dim;
    float dot = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      if (d < head_dim) dot += q_reg[i] * __half2float(k_ptr[d]);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    dot = __shfl_sync(0xffffffffu, dot, 0);

    const float m_new = fmaxf(m_val, dot);
    const float alpha = expf(m_val - m_new);
    const float p = expf(dot - m_new);
    l_val = l_val * alpha + p;
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      if (d < head_dim) acc[i] = acc[i] * alpha + p * __half2float(v_ptr[d]);
    }
    m_val = m_new;
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __half* o_ptr = out + static_cast<std::size_t>(qi) * dim + h * head_dim;
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d < head_dim) o_ptr[d] = __float2half_rn(acc[i] * inv_l);
  }
}

// 2x2 空间合并: [grid_h, grid_w, dim] -> [grid_h/2, grid_w/2, 4 * dim]
__global__ void vit_spatial_merge_2x2_f16_kernel(const __half* __restrict__ in,
                                                 __half* __restrict__ out,
                                                 int grid_h, int grid_w, int dim) {
  const int mh = grid_h / 2;
  const int mw = grid_w / 2;
  const int m_dim = dim * 4;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(mh * mw) * m_dim;
  if (idx >= total) return;
  const int m_tok = static_cast<int>(idx / m_dim);
  const int rem = static_cast<int>(idx % m_dim);
  const int sub = rem / dim;
  const int d = rem - sub * dim;
  const int my = m_tok / mw;
  const int mx = m_tok - my * mw;
  const int sy = sub / 2;
  const int sx = sub - sy * 2;
  const int py = my * 2 + sy;
  const int px = mx * 2 + sx;
  out[idx] = in[static_cast<std::size_t>(py * grid_w + px) * dim + d];
}

__global__ void vit_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out,
                                      std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) out[idx] = __half2float(in[idx]);
}

// cuBLAS 行主矩阵乘法包装: C[M, N] = A[M, K] * B[N, K]^T (B 为 GGUF 行主 [out=N, in=K])
void gemm_rowmajor_nt_f16(cublasHandle_t handle, int M, int N, int K,
                          const __half* A, const __half* B, __half* C) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // 列主视角: C^T[N, M] = B^T[N, K] * A^T[K, M] => op(B)=T on col-major [K,N], op(A)=N on col-major [K,M]
  ck_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         B, CUDA_R_16F, K,
                         A, CUDA_R_16F, K,
                         &beta,
                         C, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "gemm_rowmajor_nt_f16");
}

// 读取 GGUF 文件中的原始字节并直接上传 GPU。
void* load_tensor_to_gpu(FILE* fp, const GgufFile& gf, const std::string& name,
                         DType expected_dtype, std::size_t* total_bytes) {
  const TensorInfo* ti = gf.find(name);
  if (!ti) {
    throw Error(Error::Code::Contract, "vision_encoder: missing tensor in GGUF", name);
  }
  if (ti->dtype != expected_dtype) {
    throw Error(Error::Code::Unsupported, "vision_encoder: unexpected tensor dtype",
                name + " got=" + to_string(ti->dtype) + " expected=" + to_string(expected_dtype));
  }
  const std::uint64_t off = ti->file_offset;
  std::vector<std::uint8_t> host(ti->n_bytes);
  if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0 ||
      std::fread(host.data(), 1, ti->n_bytes, fp) != ti->n_bytes) {
    throw Error(Error::Code::Io, "vision_encoder: failed reading tensor bytes", name);
  }
  void* dptr = nullptr;
  ck_cuda(cudaMalloc(&dptr, ti->n_bytes), name.c_str());
  ck_cuda(cudaMemcpy(dptr, host.data(), ti->n_bytes, cudaMemcpyHostToDevice), name.c_str());
  if (total_bytes) *total_bytes += ti->n_bytes;
  return dptr;
}

// CPU 双线性缩放 RGB [h, w, 3] float01 -> [dst_h, dst_w, 3] float01
void resize_rgb_bilinear(const float* src, int sw, int sh, float* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    const float sy = (dh > 1) ? (static_cast<float>(y) * (sh - 1) / (dh - 1)) : 0.0f;
    const int y0 = std::min(static_cast<int>(std::floor(sy)), sh - 1);
    const int y1 = std::min(y0 + 1, sh - 1);
    const float wy = sy - static_cast<float>(y0);
    for (int x = 0; x < dw; ++x) {
      const float sx = (dw > 1) ? (static_cast<float>(x) * (sw - 1) / (dw - 1)) : 0.0f;
      const int x0 = std::min(static_cast<int>(std::floor(sx)), sw - 1);
      const int x1 = std::min(x0 + 1, sw - 1);
      const float wx = sx - static_cast<float>(x0);
      const float w00 = (1.0f - wy) * (1.0f - wx);
      const float w01 = (1.0f - wy) * wx;
      const float w10 = wy * (1.0f - wx);
      const float w11 = wy * wx;
      for (int c = 0; c < 3; ++c) {
        const float v = w00 * src[(y0 * sw + x0) * 3 + c] +
                        w01 * src[(y0 * sw + x1) * 3 + c] +
                        w10 * src[(y1 * sw + x0) * 3 + c] +
                        w11 * src[(y1 * sw + x1) * 3 + c];
        dst[(y * dw + x) * 3 + c] = v;
      }
    }
  }
}

}  // namespace

struct VisionBlockWeights {
  float* ln1_w = nullptr;
  float* ln1_b = nullptr;
  __half* qkv_w = nullptr;
  float* qkv_b = nullptr;
  __half* out_w = nullptr;
  float* out_b = nullptr;
  float* ln2_w = nullptr;
  float* ln2_b = nullptr;
  __half* ffn_up_w = nullptr;
  float* ffn_up_b = nullptr;
  __half* ffn_down_w = nullptr;
  float* ffn_down_b = nullptr;
};

struct VisionEncoder::Impl {
  int device = 0;
  VisionConfig cfg;
  cublasHandle_t cublas = nullptr;
  std::size_t weight_bytes = 0;

  __half* patch_w_merged = nullptr;  ///< W0 + W1: [hidden, 3*p*p]
  float* patch_b = nullptr;
  float* pos_embd = nullptr;
  float* post_ln_w = nullptr;
  float* post_ln_b = nullptr;
  __half* mm0_w = nullptr;
  float* mm0_b = nullptr;
  __half* mm2_w = nullptr;
  float* mm2_b = nullptr;
  std::vector<VisionBlockWeights> blocks;

  void release() noexcept {
    int cur = -1;
    (void)cudaGetDevice(&cur);
    if (device >= 0 && cur != device) (void)cudaSetDevice(device);
    auto dfree = [](void* p) { if (p) cudaFree(p); };
    dfree(patch_w_merged);
    dfree(patch_b);
    dfree(pos_embd);
    dfree(post_ln_w);
    dfree(post_ln_b);
    dfree(mm0_w);
    dfree(mm0_b);
    dfree(mm2_w);
    dfree(mm2_b);
    for (auto& b : blocks) {
      dfree(b.ln1_w);
      dfree(b.ln1_b);
      dfree(b.qkv_w);
      dfree(b.qkv_b);
      dfree(b.out_w);
      dfree(b.out_b);
      dfree(b.ln2_w);
      dfree(b.ln2_b);
      dfree(b.ffn_up_w);
      dfree(b.ffn_up_b);
      dfree(b.ffn_down_w);
      dfree(b.ffn_down_b);
    }
    blocks.clear();
    if (cublas) {
      cublasDestroy(cublas);
      cublas = nullptr;
    }
    if (cur >= 0 && cur != device) (void)cudaSetDevice(cur);
    weight_bytes = 0;
  }

  ~Impl() { release(); }
};

VisionEncoder::VisionEncoder() : impl_(std::make_unique<Impl>()) {}
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::valid() const noexcept { return impl_ && !impl_->blocks.empty(); }
int VisionEncoder::device() const noexcept { return impl_ ? impl_->device : -1; }
const VisionConfig& VisionEncoder::config() const noexcept { return impl_->cfg; }
std::size_t VisionEncoder::weight_device_bytes() const noexcept { return impl_ ? impl_->weight_bytes : 0; }

std::unique_ptr<VisionEncoder> VisionEncoder::load_from_gguf(const std::string& path, int device) {
  GgufFile gf = GgufFile::open(path);
  auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
  Impl& im = *enc->impl_;
  im.device = device;

  im.cfg.projector_type = gf.get_string("clip.projector_type", "qwen3vl_merger");
  im.cfg.image_size = static_cast<std::uint32_t>(gf.get_i32("clip.vision.image_size", 768));
  im.cfg.patch_size = static_cast<std::uint32_t>(gf.get_i32("clip.vision.patch_size", 16));
  im.cfg.hidden_size = static_cast<std::uint32_t>(gf.get_i32("clip.vision.embedding_length", 1152));
  im.cfg.ffn_size = static_cast<std::uint32_t>(gf.get_i32("clip.vision.feed_forward_length", 4304));
  im.cfg.num_layers = static_cast<std::uint32_t>(gf.get_i32("clip.vision.block_count", 27));
  im.cfg.num_heads = static_cast<std::uint32_t>(gf.get_i32("clip.vision.attention.head_count", 16));
  im.cfg.spatial_merge_size = static_cast<std::uint32_t>(gf.get_i32("clip.vision.spatial_merge_size", 2));
  im.cfg.projection_dim = static_cast<std::uint32_t>(gf.get_i32("clip.vision.projection_dim", 2048));
  im.cfg.layer_norm_eps = gf.get_f32("clip.vision.attention.layer_norm_epsilon", 1.0e-6f);
  im.cfg.use_gelu = gf.get_bool("clip.use_gelu", true);
  im.cfg.pos_grid_size = (im.cfg.patch_size > 0) ? (im.cfg.image_size / im.cfg.patch_size) : 48u;
  const std::vector<float> mean = gf.get_f32_array("clip.vision.image_mean");
  const std::vector<float> stdv = gf.get_f32_array("clip.vision.image_std");
  if (mean.size() == 3) {
    for (int i = 0; i < 3; ++i) im.cfg.image_mean[i] = mean[i];
  }
  if (stdv.size() == 3) {
    for (int i = 0; i < 3; ++i) im.cfg.image_std[i] = stdv[i];
  }

  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    throw Error(Error::Code::Io, "vision_encoder: cannot open file", path);
  }
  struct FileCloser {
    FILE* f;
    ~FileCloser() { if (f) std::fclose(f); }
  } closer{fp};

  int cur = -1;
  (void)cudaGetDevice(&cur);
  if (cur != device) ck_cuda(cudaSetDevice(device), "setDevice");
  ck_cublas(cublasCreate(&im.cublas), "cublasCreate");

  // 合并 temporal=2 的两个 Conv2D patch_embd 权重 (W0 + W1) -> single patch_w_merged
  __half* w0 = static_cast<__half*>(load_tensor_to_gpu(fp, gf, "v.patch_embd.weight", DType::F16, nullptr));
  const TensorInfo* ti0 = gf.find("v.patch_embd.weight");
  const std::size_t p_elems = ti0->n_bytes / sizeof(__half);
  ck_cuda(cudaMalloc(&im.patch_w_merged, ti0->n_bytes), "patch_w_merged");
  im.weight_bytes += ti0->n_bytes;
  if (gf.find("v.patch_embd.weight.1") != nullptr) {
    __half* w1 = static_cast<__half*>(load_tensor_to_gpu(fp, gf, "v.patch_embd.weight.1", DType::F16, nullptr));
    const int blocks = static_cast<int>((p_elems + 255) / 256);
    vit_add_f16_kernel<<<blocks, 256>>>(w0, w1, im.patch_w_merged, p_elems);
    ck_cuda(cudaGetLastError(), "vit_add_f16_kernel");
    cudaFree(w1);
  } else {
    ck_cuda(cudaMemcpy(im.patch_w_merged, w0, ti0->n_bytes, cudaMemcpyDeviceToDevice), "patch_w_copy");
  }
  cudaFree(w0);

  im.patch_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, "v.patch_embd.bias", DType::F32, &im.weight_bytes));
  im.pos_embd = static_cast<float*>(load_tensor_to_gpu(fp, gf, "v.position_embd.weight", DType::F32, &im.weight_bytes));
  im.post_ln_w = static_cast<float*>(load_tensor_to_gpu(fp, gf, "v.post_ln.weight", DType::F32, &im.weight_bytes));
  im.post_ln_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, "v.post_ln.bias", DType::F32, &im.weight_bytes));
  im.mm0_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, "mm.0.weight", DType::F16, &im.weight_bytes));
  im.mm0_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, "mm.0.bias", DType::F32, &im.weight_bytes));
  im.mm2_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, "mm.2.weight", DType::F16, &im.weight_bytes));
  im.mm2_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, "mm.2.bias", DType::F32, &im.weight_bytes));

  im.blocks.resize(im.cfg.num_layers);
  for (std::uint32_t i = 0; i < im.cfg.num_layers; ++i) {
    const std::string p = "v.blk." + std::to_string(i) + ".";
    VisionBlockWeights& b = im.blocks[i];
    b.ln1_w = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ln1.weight", DType::F32, &im.weight_bytes));
    b.ln1_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ln1.bias", DType::F32, &im.weight_bytes));
    b.qkv_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, p + "attn_qkv.weight", DType::F16, &im.weight_bytes));
    b.qkv_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "attn_qkv.bias", DType::F32, &im.weight_bytes));
    b.out_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, p + "attn_out.weight", DType::F16, &im.weight_bytes));
    b.out_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "attn_out.bias", DType::F32, &im.weight_bytes));
    b.ln2_w = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ln2.weight", DType::F32, &im.weight_bytes));
    b.ln2_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ln2.bias", DType::F32, &im.weight_bytes));
    b.ffn_up_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, p + "ffn_up.weight", DType::F16, &im.weight_bytes));
    b.ffn_up_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ffn_up.bias", DType::F32, &im.weight_bytes));
    b.ffn_down_w = static_cast<__half*>(load_tensor_to_gpu(fp, gf, p + "ffn_down.weight", DType::F16, &im.weight_bytes));
    b.ffn_down_b = static_cast<float*>(load_tensor_to_gpu(fp, gf, p + "ffn_down.bias", DType::F32, &im.weight_bytes));
  }

  ck_cuda(cudaDeviceSynchronize(), "load_from_gguf sync");
  if (cur >= 0 && cur != device) (void)cudaSetDevice(cur);
  return enc;
}

VisionOutput VisionEncoder::encode_rgb_u8(const std::uint8_t* rgb, int width, int height) const {
  if (!rgb || width <= 0 || height <= 0) {
    throw Error(Error::Code::InvalidArgument, "vision_encoder: invalid RGB u8 input");
  }
  const std::size_t n = static_cast<std::size_t>(width) * height * 3u;
  std::vector<float> f01(n);
  constexpr float kInv255 = 1.0f / 255.0f;
  for (std::size_t i = 0; i < n; ++i) f01[i] = static_cast<float>(rgb[i]) * kInv255;
  return encode_rgb_f32(f01.data(), width, height);
}

VisionOutput VisionEncoder::encode_rgb_f32(const float* rgb01, int width, int height) const {
  if (!valid()) throw Error(Error::Code::Contract, "vision_encoder: encoder not initialized");
  if (!rgb01 || width <= 0 || height <= 0) {
    throw Error(Error::Code::InvalidArgument, "vision_encoder: invalid RGB f32 input");
  }
  const Impl& im = *impl_;
  const VisionConfig& c = im.cfg;
  const int align = static_cast<int>(c.patch_size * c.spatial_merge_size);
  const int max_side = static_cast<int>(c.image_size);

  // 计算保持长宽比且对齐 merge*patch 的目标尺寸
  double scale = 1.0;
  if (width > max_side || height > max_side) {
    scale = static_cast<double>(max_side) / static_cast<double>(std::max(width, height));
  }
  int dw = std::max(align, static_cast<int>(std::round(width * scale / align)) * align);
  int dh = std::max(align, static_cast<int>(std::round(height * scale / align)) * align);
  dw = std::min(dw, (max_side / align) * align);
  dh = std::min(dh, (max_side / align) * align);

  std::vector<float> resized(static_cast<std::size_t>(dw) * dh * 3u);
  if (dw == width && dh == height) {
    std::memcpy(resized.data(), rgb01, resized.size() * sizeof(float));
  } else {
    resize_rgb_bilinear(rgb01, width, height, resized.data(), dw, dh);
  }

  const int grid_w = dw / static_cast<int>(c.patch_size);
  const int grid_h = dh / static_cast<int>(c.patch_size);
  const int n_tok = grid_h * grid_w;
  const int dim = static_cast<int>(c.hidden_size);
  const int ffn = static_cast<int>(c.ffn_size);
  const int p_dim = 3 * static_cast<int>(c.patch_size * c.patch_size);
  const int m_tok = (grid_h / static_cast<int>(c.spatial_merge_size)) *
                    (grid_w / static_cast<int>(c.spatial_merge_size));
  const int m_dim = dim * static_cast<int>(c.spatial_merge_size * c.spatial_merge_size);
  const int out_dim = static_cast<int>(c.projection_dim);
  const int head_dim = dim / static_cast<int>(c.num_heads);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  int cur = -1;
  (void)cudaGetDevice(&cur);
  if (cur != im.device) ck_cuda(cudaSetDevice(im.device), "encode setDevice");

  const auto t0 = std::chrono::steady_clock::now();

  float* d_rgb = nullptr;
  float* d_x_f32 = nullptr;
  __half *d_patches = nullptr, *d_tmp = nullptr, *d_norm = nullptr;
  __half *d_qkv = nullptr, *d_attn = nullptr, *d_ffn = nullptr;
  __half *d_merge = nullptr, *d_mm0 = nullptr, *d_out_f16 = nullptr;
  float* d_out_f32 = nullptr;

  auto cleanup = [&]() {
    auto df = [](void* p) { if (p) cudaFree(p); };
    df(d_rgb); df(d_x_f32); df(d_patches); df(d_norm); df(d_qkv); df(d_attn);
    df(d_tmp); df(d_ffn); df(d_merge); df(d_mm0); df(d_out_f16); df(d_out_f32);
    if (cur >= 0 && cur != im.device) (void)cudaSetDevice(cur);
  };

  try {
    ck_cuda(cudaMalloc(&d_rgb, resized.size() * sizeof(float)), "d_rgb");
    ck_cuda(cudaMemcpy(d_rgb, resized.data(), resized.size() * sizeof(float), cudaMemcpyHostToDevice), "d_rgb H2D");
    ck_cuda(cudaMalloc(&d_x_f32, static_cast<std::size_t>(n_tok) * dim * sizeof(float)), "d_x_f32");
    ck_cuda(cudaMalloc(&d_patches, static_cast<std::size_t>(n_tok) * p_dim * sizeof(__half)), "d_patches");
    ck_cuda(cudaMalloc(&d_norm, static_cast<std::size_t>(n_tok) * dim * sizeof(__half)), "d_norm");
    ck_cuda(cudaMalloc(&d_qkv, static_cast<std::size_t>(n_tok) * 3 * dim * sizeof(__half)), "d_qkv");
    ck_cuda(cudaMalloc(&d_attn, static_cast<std::size_t>(n_tok) * dim * sizeof(__half)), "d_attn");
    ck_cuda(cudaMalloc(&d_tmp, static_cast<std::size_t>(n_tok) * dim * sizeof(__half)), "d_tmp");
    ck_cuda(cudaMalloc(&d_ffn, static_cast<std::size_t>(n_tok) * ffn * sizeof(__half)), "d_ffn");
    ck_cuda(cudaMalloc(&d_merge, static_cast<std::size_t>(m_tok) * m_dim * sizeof(__half)), "d_merge");
    ck_cuda(cudaMalloc(&d_mm0, static_cast<std::size_t>(m_tok) * m_dim * sizeof(__half)), "d_mm0");
    ck_cuda(cudaMalloc(&d_out_f16, static_cast<std::size_t>(m_tok) * out_dim * sizeof(__half)), "d_out_f16");
    ck_cuda(cudaMalloc(&d_out_f32, static_cast<std::size_t>(m_tok) * out_dim * sizeof(float)), "d_out_f32");

    // 1. Patch extract + normalize + Conv projection + bias + bilinear pos_embd (into FP32 residual)
    {
      const int total = n_tok * p_dim;
      vit_extract_patches_f16_kernel<<<(total + 255) / 256, 256>>>(
          d_rgb, dw, dh, static_cast<int>(c.patch_size), grid_w, grid_h,
          c.image_mean[0], c.image_mean[1], c.image_mean[2],
          1.0f / c.image_std[0], 1.0f / c.image_std[1], 1.0f / c.image_std[2], d_patches);
      ck_cuda(cudaGetLastError(), "extract_patches");
      gemm_rowmajor_nt_f16(im.cublas, n_tok, dim, p_dim, d_patches, im.patch_w_merged, d_tmp);
      vit_add_bias_pos_f32_kernel<<<n_tok, 256>>>(
          d_tmp, d_x_f32, im.patch_b, im.pos_embd, static_cast<int>(c.pos_grid_size), grid_h, grid_w, dim);
      ck_cuda(cudaGetLastError(), "add_bias_pos");
    }

    // 2. 27 ViT blocks
    const int n_elem_x = n_tok * dim;
    const int n_elem_qkv = n_tok * 3 * dim;
    const int n_elem_ffn = n_tok * ffn;
    const int rope_mode = []() {
      const char* e = std::getenv("PT10_VIT_ROPE_MODE");
      return (e && e[0]) ? std::atoi(e) : 1;
    }();
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      const VisionBlockWeights& b = im.blocks[i];
      // ln1 -> qkv -> 2D RoPE -> attn -> out_proj + residual (FP32)
      vit_layernorm_f32_to_f16_kernel<<<n_tok, 256>>>(d_x_f32, b.ln1_w, b.ln1_b, d_norm, n_tok, dim, c.layer_norm_eps);
      gemm_rowmajor_nt_f16(im.cublas, n_tok, 3 * dim, dim, d_norm, b.qkv_w, d_qkv);
      vit_add_bias_f16_kernel<<<(n_elem_qkv + 255) / 256, 256>>>(d_qkv, b.qkv_b, n_tok, 3 * dim);
      if (rope_mode != 0) {
        const int swap_xy = (rope_mode == 2 || rope_mode == 4) ? 1 : 0;
        const float sin_sign = (rope_mode == 3 || rope_mode == 4) ? -1.0f : 1.0f;
        vit_apply_rope_2d_f16_kernel<<<n_tok * static_cast<int>(c.num_heads), 64>>>(
            d_qkv, n_tok, grid_w, static_cast<int>(c.num_heads), head_dim, 10000.0f, swap_xy, sin_sign);
      }
      vit_qkv_attn_f16_kernel<<<n_tok * static_cast<int>(c.num_heads), 32>>>(
          d_qkv, d_attn, n_tok, static_cast<int>(c.num_heads), head_dim, attn_scale);
      gemm_rowmajor_nt_f16(im.cublas, n_tok, dim, dim, d_attn, b.out_w, d_tmp);
      vit_residual_add_bias_f32_kernel<<<(n_elem_x + 255) / 256, 256>>>(d_x_f32, d_tmp, b.out_b, n_tok, dim);

      // ln2 -> ffn_up + bias + GELU -> ffn_down + bias + residual (FP32)
      vit_layernorm_f32_to_f16_kernel<<<n_tok, 256>>>(d_x_f32, b.ln2_w, b.ln2_b, d_norm, n_tok, dim, c.layer_norm_eps);
      gemm_rowmajor_nt_f16(im.cublas, n_tok, ffn, dim, d_norm, b.ffn_up_w, d_ffn);
      vit_add_bias_gelu_f16_kernel<<<(n_elem_ffn + 255) / 256, 256>>>(d_ffn, b.ffn_up_b, n_tok, ffn);
      gemm_rowmajor_nt_f16(im.cublas, n_tok, dim, ffn, d_ffn, b.ffn_down_w, d_tmp);
      vit_residual_add_bias_f32_kernel<<<(n_elem_x + 255) / 256, 256>>>(d_x_f32, d_tmp, b.ffn_down_b, n_tok, dim);
    }

    // 3. post_ln -> 2x2 spatial merge -> mm.0 + bias + GELU -> mm.2 + bias
    vit_layernorm_f32_to_f16_kernel<<<n_tok, 256>>>(d_x_f32, im.post_ln_w, im.post_ln_b, d_norm, n_tok, dim, c.layer_norm_eps);
    const std::size_t n_merge_elem = static_cast<std::size_t>(m_tok) * m_dim;
    vit_spatial_merge_2x2_f16_kernel<<<static_cast<int>((n_merge_elem + 255) / 256), 256>>>(
        d_norm, d_merge, grid_h, grid_w, dim);
    gemm_rowmajor_nt_f16(im.cublas, m_tok, m_dim, m_dim, d_merge, im.mm0_w, d_mm0);
    vit_add_bias_gelu_f16_kernel<<<static_cast<int>((n_merge_elem + 255) / 256), 256>>>(
        d_mm0, im.mm0_b, m_tok, m_dim);
    gemm_rowmajor_nt_f16(im.cublas, m_tok, out_dim, m_dim, d_mm0, im.mm2_w, d_out_f16);
    const std::size_t n_out_elem = static_cast<std::size_t>(m_tok) * out_dim;
    vit_add_bias_f16_kernel<<<static_cast<int>((n_out_elem + 255) / 256), 256>>>(
        d_out_f16, im.mm2_b, m_tok, out_dim);
    vit_f16_to_f32_kernel<<<static_cast<int>((n_out_elem + 255) / 256), 256>>>(
        d_out_f16, d_out_f32, n_out_elem);
    ck_cuda(cudaGetLastError(), "vision post/merger");

    VisionOutput out;
    out.grid_h = static_cast<std::uint32_t>(grid_h);
    out.grid_w = static_cast<std::uint32_t>(grid_w);
    out.merged_tokens = static_cast<std::uint32_t>(m_tok);
    out.dim = static_cast<std::uint32_t>(out_dim);
    out.embeddings.resize(n_out_elem);
    ck_cuda(cudaMemcpy(out.embeddings.data(), d_out_f32, n_out_elem * sizeof(float), cudaMemcpyDeviceToHost),
            "d_out_f32 D2H");
    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    cleanup();
    return out;
  } catch (...) {
    cleanup();
    throw;
  }
}

}  // namespace pt10::vision
