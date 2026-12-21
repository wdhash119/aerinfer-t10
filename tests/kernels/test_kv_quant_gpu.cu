// SPDX-License-Identifier: Apache-2.0
// GPU KV Cache 量化内核（Q8_0 / RK8V4 / RK4V4 / SealKV）正确性与吞吐实测（sm_75）。
#include "kv_quant_gpu.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_fails = 0;

void check_cuda(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[CUDA FAIL] %s: %s\n", msg, cudaGetErrorString(e));
    std::exit(1);
  }
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_fails;
  }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

void test_format(pt10::gpu_kv::GpuKvFormat fmt, double min_k_cos, double min_v_cos,
                 bool check_outlier) {
  using namespace pt10::gpu_kv;
  constexpr int kTok = 4096;
  constexpr int kDim = 512;
  constexpr int kHeadDim = 256;
  const std::size_t n_elem = static_cast<std::size_t>(kTok) * kDim;
  const std::size_t f16_bytes = n_elem * sizeof(__half);

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> h_k(n_elem), h_v(n_elem);
  std::vector<__half> h_kh(n_elem), h_vh(n_elem);
  for (std::size_t i = 0; i < n_elem; ++i) {
    h_k[i] = dist(rng);
    h_v[i] = dist(rng);
  }
  // 注入异常通道测试 SealKV 保护
  h_k[19] = 48.0f;
  for (std::size_t i = 0; i < n_elem; ++i) {
    h_kh[i] = __float2half_rn(h_k[i]);
    h_vh[i] = __float2half_rn(h_v[i]);
  }

  const std::size_t k_rb = (fmt == GpuKvFormat::F16) ? (kDim * 2u) :
                           (fmt == GpuKvFormat::Q8_0) ? q8_0_plane_bytes(kDim) :
                           (fmt == GpuKvFormat::RK8V4) ? rk8v4_k_plane_bytes(kDim) :
                           (fmt == GpuKvFormat::RK4V4) ? rk4v4_k_plane_bytes(kDim) :
                                                        sealkv_k_plane_bytes(kDim);
  const std::size_t v_rb = (fmt == GpuKvFormat::F16) ? (kDim * 2u) :
                           (fmt == GpuKvFormat::Q8_0) ? q8_0_plane_bytes(kDim) :
                                                        i4_g32_v_plane_bytes(kDim);
  const std::size_t k_bytes = static_cast<std::size_t>(kTok) * k_rb;
  const std::size_t v_bytes = static_cast<std::size_t>(kTok) * v_rb;

  __half *d_k_in = nullptr, *d_v_in = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
  std::uint8_t *d_kq = nullptr, *d_vq = nullptr;
  check_cuda(cudaMalloc(&d_k_in, f16_bytes), "malloc k_in");
  check_cuda(cudaMalloc(&d_v_in, f16_bytes), "malloc v_in");
  check_cuda(cudaMalloc(&d_k_out, f16_bytes), "malloc k_out");
  check_cuda(cudaMalloc(&d_v_out, f16_bytes), "malloc v_out");
  check_cuda(cudaMalloc(&d_kq, k_bytes), "malloc kq");
  check_cuda(cudaMalloc(&d_vq, v_bytes), "malloc vq");
  check_cuda(cudaMemcpy(d_k_in, h_kh.data(), f16_bytes, cudaMemcpyHostToDevice), "H2D k");
  check_cuda(cudaMemcpy(d_v_in, h_vh.data(), f16_bytes, cudaMemcpyHostToDevice), "H2D v");

  // Warmup
  check_cuda(launch_kv_quant_encode(fmt, d_k_in, d_v_in, d_kq, d_vq, kTok, kDim, kHeadDim), "enc warmup");
  check_cuda(launch_kv_quant_decode(fmt, d_kq, d_vq, d_k_out, d_v_out, kTok, kDim, kHeadDim), "dec warmup");
  check_cuda(cudaDeviceSynchronize(), "sync warmup");

  cudaEvent_t ev0, ev1, ev2;
  check_cuda(cudaEventCreate(&ev0), "ev0");
  check_cuda(cudaEventCreate(&ev1), "ev1");
  check_cuda(cudaEventCreate(&ev2), "ev2");
  constexpr int kIters = 20;
  check_cuda(cudaEventRecord(ev0), "rec0");
  for (int i = 0; i < kIters; ++i) {
    launch_kv_quant_encode(fmt, d_k_in, d_v_in, d_kq, d_vq, kTok, kDim, kHeadDim);
  }
  check_cuda(cudaEventRecord(ev1), "rec1");
  for (int i = 0; i < kIters; ++i) {
    launch_kv_quant_decode(fmt, d_kq, d_vq, d_k_out, d_v_out, kTok, kDim, kHeadDim);
  }
  check_cuda(cudaEventRecord(ev2), "rec2");
  check_cuda(cudaEventSynchronize(ev2), "sync bench");

  float enc_ms = 0.0f, dec_ms = 0.0f;
  check_cuda(cudaEventElapsedTime(&enc_ms, ev0, ev1), "elapsed enc");
  check_cuda(cudaEventElapsedTime(&dec_ms, ev1, ev2), "elapsed dec");
  enc_ms /= kIters;
  dec_ms /= kIters;

  std::vector<__half> h_ko(n_elem), h_vo(n_elem);
  check_cuda(cudaMemcpy(h_ko.data(), d_k_out, f16_bytes, cudaMemcpyDeviceToHost), "D2H k");
  check_cuda(cudaMemcpy(h_vo.data(), d_v_out, f16_bytes, cudaMemcpyDeviceToHost), "D2H v");
  std::vector<float> h_kf(n_elem), h_vf(n_elem);
  for (std::size_t i = 0; i < n_elem; ++i) {
    h_kf[i] = __half2float(h_ko[i]);
    h_vf[i] = __half2float(h_vo[i]);
  }
  const double k_cos = cosine_sim(h_k, h_kf);
  const double v_cos = cosine_sim(h_v, h_vf);
  const double ratio = static_cast<double>(k_bytes + v_bytes) / static_cast<double>(2 * f16_bytes);
  const float out_err = std::fabs(h_kf[19] - 48.0f);

  std::printf("[%-6s] bytes/tok=%zu (%.3fx F16) | K_cos=%.6f V_cos=%.6f | outlier_err=%.4f | enc=%.3fms dec=%.3fms\n",
              format_name(fmt), bytes_per_token_kv(fmt, kDim), ratio, k_cos, v_cos, out_err, enc_ms, dec_ms);

  check(k_cos >= min_k_cos, format_name(fmt));
  check(v_cos >= min_v_cos, format_name(fmt));
  if (check_outlier) {
    check(out_err < 0.05f, "sealkv outlier FP16 preserved");
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaEventDestroy(ev2);
  cudaFree(d_k_in);
  cudaFree(d_v_in);
  cudaFree(d_k_out);
  cudaFree(d_v_out);
  cudaFree(d_kq);
  cudaFree(d_vq);
}

}  // namespace

int main() {
  using pt10::gpu_kv::GpuKvFormat;
  test_format(GpuKvFormat::Q8_0,   0.999, 0.999, false);
  test_format(GpuKvFormat::RK8V4,  0.999, 0.990, false);
  test_format(GpuKvFormat::RK4V4,  0.990, 0.990, false);
  test_format(GpuKvFormat::SEALKV, 0.999, 0.990, true);
  if (g_fails > 0) {
    std::fprintf(stderr, "test_kv_quant_gpu: %d failure(s)\n", g_fails);
    return 1;
  }
  std::printf("test_kv_quant_gpu: ALL PASSED\n");
  return 0;
}
