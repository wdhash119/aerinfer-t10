// SPDX-License-Identifier: Apache-2.0
// tests/kernels：内核 vs CPU 参考实现对拍。
//   - 块量化解码：Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL，GPU dequant_row 与 CPU 参考逐位一致
//     （+ 手写期望值，以及 tests/kernels/oracle 的独立 Python 锚点防同源自证）
//   - gemv_f32 / gemv_quant / mmvq：相对误差 + 误差分布（6 种量化 dtype）
//   - F16 计算路径（权重 round-to-f16）：相对误差 ≤ 1e-2 且打印误差分布
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "block_decode.hpp"
#include "kernels.hpp"
#include "oracle/anchor_vectors.hpp"
#include "probe_support.hpp"

using namespace pt10;
using namespace pt10::kernels;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                \
  do {                                                  \
    if (!(cond)) {                                      \
      std::printf("  [FAIL] " __VA_ARGS__);             \
      std::printf("\n");                                \
      ++g_fail;                                         \
    }                                                   \
  } while (0)

const char* dt_name(DType dt) {
  switch (dt) {
    case DType::Q8_0: return "Q8_0";
    case DType::Q4_0: return "Q4_0";
    case DType::Q4_K: return "Q4_K";
    case DType::Q5_K: return "Q5_K";
    case DType::Q6_K: return "Q6_K";
    case DType::IQ4_NL: return "IQ4_NL";
    default: return "?";
  }
}

void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::printf("CUDA error %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

template <typename T>
T* dalloc_and_copy(const std::vector<T>& host) {
  T* d = nullptr;
  cuda_check(cudaMalloc(&d, host.size() * sizeof(T)), "cudaMalloc");
  cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
  return d;
}

std::vector<uint16_t> kHalfTable = {0x2400, 0x2800, 0x2C00, 0x3000, 0x3400, 0x3800, 0x3C00, 0xB400};

std::size_t block_bytes(DType dt) { return gemv_block_bytes(dt); }
std::int64_t block_elems(DType dt) { return gemv_block_elements(dt); }

std::vector<uint8_t> make_weight_bytes(DType dt, std::int64_t nblocks, std::mt19937& rng) {
  const std::size_t bb = block_bytes(dt);
  std::vector<uint8_t> out((std::size_t)nblocks * bb);
  auto rbyte = [&]() { return (uint8_t)(rng() & 0xFF); };
  auto rscale = [&]() { return kHalfTable[rng() % kHalfTable.size()]; };
  for (std::int64_t b = 0; b < nblocks; ++b) {
    uint8_t* p = out.data() + (std::size_t)b * bb;
    if (dt == DType::Q8_0) {
      BlockQ8_0 blk{};
      blk.d = rscale();
      for (int i = 0; i < 32; ++i) blk.qs[i] = (int8_t)((int)(rng() % 255) - 127);
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q4_0) {
      BlockQ4_0 blk{};
      blk.d = rscale();
      for (int i = 0; i < 16; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q4_K) {
      BlockQ4_K blk{};
      blk.d = rscale();
      blk.dmin = kHalfTable[rng() % 4];
      for (int i = 0; i < 12; ++i) blk.scales[i] = rbyte();
      for (int i = 0; i < 128; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q5_K) {
      BlockQ5_K blk{};
      blk.d = rscale();
      blk.dmin = kHalfTable[rng() % 4];
      for (int i = 0; i < 12; ++i) blk.scales[i] = rbyte();
      for (int i = 0; i < 32; ++i) blk.qh[i] = rbyte();
      for (int i = 0; i < 128; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::Q6_K) {
      BlockQ6_K blk{};
      for (int i = 0; i < 128; ++i) blk.ql[i] = rbyte();
      for (int i = 0; i < 64; ++i) blk.qh[i] = rbyte();
      for (int i = 0; i < 16; ++i) blk.scales[i] = (int8_t)((int)(rng() % 33) - 16);
      blk.d = rscale();
      std::memcpy(p, &blk, sizeof(blk));
    } else if (dt == DType::IQ4_NL) {
      BlockIQ4_NL blk{};
      blk.d = rscale();
      for (int i = 0; i < 16; ++i) blk.qs[i] = rbyte();
      std::memcpy(p, &blk, sizeof(blk));
    }
  }
  return out;
}

struct ErrorStats {
  double mean = 0, p50 = 0, p95 = 0, max = 0;
  std::size_t n = 0;
};

ErrorStats stats_of(std::vector<double> v) {
  ErrorStats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.n = v.size();
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / (double)v.size();
  s.p50 = v[v.size() / 2];
  s.p95 = v[(std::size_t)((double)(v.size() - 1) * 0.95)];
  s.max = v.back();
  return s;
}

void print_stats(const char* label, const ErrorStats& s) {
  std::printf("  %-26s n=%zu mean=%.3e p50=%.3e p95=%.3e max=%.3e\n", label, s.n, s.mean, s.p50, s.p95, s.max);
}

// ---------------------------------------------------------------------------
// 1) 块解码：GPU dequant_row vs CPU dequant_block 逐位一致 + 手写期望
// ---------------------------------------------------------------------------
void test_block_dequant_bitwise() {
  std::printf("[test] block dequant bitwise parity\n");
  std::mt19937 rng(1234);
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  for (DType dt : dts) {
    const std::int64_t nb = 16;
    const std::int64_t be = block_elems(dt);
    const std::int64_t n = nb * be;
    auto bytes = make_weight_bytes(dt, nb, rng);
    uint8_t* dw = dalloc_and_copy(bytes);
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, (size_t)n * sizeof(float)), "cudaMalloc out");
    dequant_row(dw, dt, n, dout);
    cuda_check(cudaDeviceSynchronize(), "sync dequant");
    std::vector<float> gpu((size_t)n);
    cuda_check(cudaMemcpy(gpu.data(), dout, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    std::vector<float> cpu((size_t)n);
    for (std::int64_t b = 0; b < nb; ++b) {
      bool ok = dequant_block(dt, bytes.data() + (size_t)b * block_bytes(dt), cpu.data() + b * be);
      CHECK(ok, "dequant_block returned false for %s", dt_name(dt));
    }
    std::size_t mismatches = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      uint32_t ga, cb;
      std::memcpy(&ga, &gpu[(size_t)i], 4);
      std::memcpy(&cb, &cpu[(size_t)i], 4);
      if (ga != cb) {
        if (mismatches == 0) std::printf("  first mismatch %s idx %lld gpu=%.9g cpu=%.9g\n", dt_name(dt), (long long)i, gpu[(size_t)i], cpu[(size_t)i]);
        ++mismatches;
      }
    }
    CHECK(mismatches == 0, "bitwise mismatch dt=%s count=%zu", dt_name(dt), mismatches);
    std::printf("  %-5s blocks=%lld elems=%lld bitwise_mismatch=%zu\n", dt_name(dt), (long long)nb, (long long)n, mismatches);
    cudaFree(dw);
    cudaFree(dout);
  }

  // 手写期望值（防循环论证）：Q8_0 d=1.0, qs[i]=i-16 -> y[i]=i-16
  {
    BlockQ8_0 b{};
    b.d = 0x3C00;
    for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t)(i - 16);
    std::vector<uint8_t> bytes(sizeof(b));
    std::memcpy(bytes.data(), &b, sizeof(b));
    uint8_t* dw = dalloc_and_copy(bytes);
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, 32 * sizeof(float)), "alloc");
    dequant_row(dw, DType::Q8_0, 32, dout);
    std::vector<float> gpu(32);
    cuda_check(cudaMemcpy(gpu.data(), dout, 32 * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    for (int i = 0; i < 32; ++i) CHECK(gpu[i] == (float)(i - 16), "Q8_0 expected y[%d]=%d got %g", i, i - 16, gpu[i]);
    cudaFree(dw);
    cudaFree(dout);
  }
  // Q4_0 d=1.0, qs[0]=0x71 -> y[0]=1-8=-7, y[16]=7-8=-1; 其余 qs=0 -> -8
  {
    BlockQ4_0 b{};
    b.d = 0x3C00;
    std::memset(b.qs, 0, sizeof(b.qs));
    b.qs[0] = 0x71;
    std::vector<uint8_t> bytes(sizeof(b));
    std::memcpy(bytes.data(), &b, sizeof(b));
    uint8_t* dw = dalloc_and_copy(bytes);
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, 32 * sizeof(float)), "alloc");
    dequant_row(dw, DType::Q4_0, 32, dout);
    std::vector<float> gpu(32);
    cuda_check(cudaMemcpy(gpu.data(), dout, 32 * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    CHECK(gpu[0] == -7.0f && gpu[16] == -1.0f && gpu[1] == -8.0f && gpu[17] == -8.0f,
          "Q4_0 expected -7/-1/-8, got %g/%g/%g/%g", gpu[0], gpu[16], gpu[1], gpu[17]);
    cudaFree(dw);
    cudaFree(dout);
  }
  // IQ4_NL d=1.0, qs[0]=0x10 -> low nibble 0 => kvalues[0]=-127 (elem 0), high nibble 1 => kvalues[1]=-104 (elem 16)
  {
    BlockIQ4_NL b{};
    b.d = 0x3C00;
    std::memset(b.qs, 0, sizeof(b.qs));
    b.qs[0] = 0x10;
    std::vector<uint8_t> bytes(sizeof(b));
    std::memcpy(bytes.data(), &b, sizeof(b));
    uint8_t* dw = dalloc_and_copy(bytes);
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, 32 * sizeof(float)), "alloc");
    dequant_row(dw, DType::IQ4_NL, 32, dout);
    std::vector<float> gpu(32);
    cuda_check(cudaMemcpy(gpu.data(), dout, 32 * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    CHECK(gpu[0] == -127.0f && gpu[16] == -104.0f && gpu[1] == -127.0f, "IQ4_NL expected -127/-104, got %g/%g",
          gpu[0], gpu[16]);
    cudaFree(dw);
    cudaFree(dout);
  }
  std::printf("  hand-written expectations checked\n");
}

// ---------------------------------------------------------------------------
// 1b) 独立锚点：Q4_K/Q5_K/Q6_K/IQ4_NL 块解码的期望值来自独立 Python/numpy 实现
//     （tests/kernels/oracle/kquant_oracle.py，公式取自 llama.cpp @ d3178706 的
//      ggml-common.h + ggml-quants.c，**不是** block_decode.hpp 同源），
//     把期望值按 IEEE-754 binary32 位型嵌入 anchor_vectors.hpp，逐位对拍 GPU 与 CPU 两侧。
// ---------------------------------------------------------------------------
void test_independent_anchors() {
  std::printf("[test] independent K-quant/IQ4_NL anchors (llama.cpp @ d3178706 oracle; not block_decode.hpp)\n");
  using namespace pt10::kernels::oracle;
  std::size_t total_elems = 0, gpu_mismatch = 0, cpu_mismatch = 0;
  for (std::size_t v = 0; v < kAnchorCount; ++v) {
    const AnchorVector& a = kAnchors[v];
    uint8_t* dw = nullptr;
    cuda_check(cudaMalloc(&dw, a.block_bytes), "alloc anchor w");
    cuda_check(cudaMemcpy(dw, a.bytes, a.block_bytes, cudaMemcpyHostToDevice), "H2D anchor w");
    float* dout = nullptr;
    cuda_check(cudaMalloc(&dout, a.n_elems * sizeof(float)), "alloc anchor out");
    dequant_row(dw, a.dtype, (std::int64_t)a.n_elems, dout);
    cuda_check(cudaDeviceSynchronize(), "sync anchor");
    std::vector<float> gpu(a.n_elems), cpu(a.n_elems);
    cuda_check(cudaMemcpy(gpu.data(), dout, a.n_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H anchor");
    const bool cpu_ok = dequant_block(a.dtype, a.bytes, cpu.data());
    CHECK(cpu_ok, "anchor %s/%s: dequant_block returned false", dt_name(a.dtype), a.name);
    std::size_t gm = 0, cm = 0;
    for (std::size_t i = 0; i < a.n_elems; ++i) {
      uint32_t gb = 0, cb = 0;
      std::memcpy(&gb, &gpu[i], 4);
      std::memcpy(&cb, &cpu[i], 4);
      if (gb != a.expected_bits[i]) {
        if (gm == 0) {
          std::printf("  first GPU mismatch %s/%s idx=%zu got=0x%08X want=0x%08X\n", dt_name(a.dtype), a.name,
                      i, gb, a.expected_bits[i]);
        }
        ++gm;
      }
      if (cb != a.expected_bits[i]) {
        if (cm == 0) {
          std::printf("  first CPU mismatch %s/%s idx=%zu got=0x%08X want=0x%08X\n", dt_name(a.dtype), a.name,
                      i, cb, a.expected_bits[i]);
        }
        ++cm;
      }
    }
    gpu_mismatch += gm;
    cpu_mismatch += cm;
    total_elems += a.n_elems;
    CHECK(gm == 0, "independent anchor %s/%s: GPU bitwise mismatch=%zu", dt_name(a.dtype), a.name, gm);
    CHECK(cm == 0, "independent anchor %s/%s: CPU bitwise mismatch=%zu", dt_name(a.dtype), a.name, cm);
    std::printf("  %-5s %-24s elems=%3zu gpu_mismatch=%zu cpu_mismatch=%zu\n", dt_name(a.dtype), a.name,
                a.n_elems, gm, cm);
    cudaFree(dw);
    cudaFree(dout);
  }
  std::printf("  anchors=%zu total_elems=%zu gpu_mismatch=%zu cpu_mismatch=%zu\n", kAnchorCount, total_elems,
              gpu_mismatch, cpu_mismatch);
}

// ---------------------------------------------------------------------------
// 2) fp32 dot / gemv
// ---------------------------------------------------------------------------
void test_dot_gemv_f32() {
  std::printf("[test] dot_f32 / gemv_f32 vs CPU\n");
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  {
    const std::int64_t n = 4096;
    std::vector<float> a((size_t)n), b((size_t)n);
    for (auto& v : a) v = uni(rng);
    for (auto& v : b) v = uni(rng);
    double ref = 0;
    for (std::int64_t i = 0; i < n; ++i) ref += (double)a[(size_t)i] * (double)b[(size_t)i];
    float *da = dalloc_and_copy(a), *db = dalloc_and_copy(b), *dout = nullptr;
    cuda_check(cudaMalloc(&dout, sizeof(float)), "alloc");
    dot_f32(da, db, n, dout);
    float got = 0;
    cuda_check(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    const double rel = std::fabs((double)got - ref) / (std::fabs(ref) + 1e-6);
    std::printf("  dot_f32 n=%lld got=%.8f ref=%.8f rel=%.3e\n", (long long)n, got, ref, rel);
    CHECK(rel < 1e-4, "dot_f32 rel too large: %.3e", rel);
    cudaFree(da); cudaFree(db); cudaFree(dout);
  }
  {
    const std::int64_t rows = 16, cols = 512;
    std::vector<float> w((size_t)(rows * cols)), x((size_t)cols), y((size_t)rows);
    for (auto& v : w) v = uni(rng);
    for (auto& v : x) v = uni(rng);
    float *dw = dalloc_and_copy(w), *dx = dalloc_and_copy(x), *dy = nullptr;
    cuda_check(cudaMalloc(&dy, (size_t)rows * sizeof(float)), "alloc");
    gemv_f32(dw, dx, rows, cols, dy);
    cuda_check(cudaMemcpy(y.data(), dy, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    double max_rel = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      double ref = 0;
      for (std::int64_t c = 0; c < cols; ++c) ref += (double)w[(size_t)(r * cols + c)] * (double)x[(size_t)c];
      const double rel = std::fabs((double)y[(size_t)r] - ref) / (std::fabs(ref) + 1e-6);
      max_rel = std::max(max_rel, rel);
    }
    std::printf("  gemv_f32 rows=%lld cols=%lld max_rel=%.3e\n", (long long)rows, (long long)cols, max_rel);
    CHECK(max_rel < 1e-5, "gemv_f32 max_rel too large: %.3e", max_rel);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
  }
}

// ---------------------------------------------------------------------------
// 3) 量化 GEMV：gemv_quant vs CPU 参考（权重经 block_decode 解码后 double 点积）
// ---------------------------------------------------------------------------
void test_gemv_quant() {
  std::printf("[test] gemv_quant vs CPU reference\n");
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  for (DType dt : dts) {
    const std::int64_t rows = 16, cols = 512;
    const std::int64_t be = block_elems(dt);
    const std::int64_t nblocks = rows * (cols / be);
    auto wbytes = make_weight_bytes(dt, nblocks, rng);
    std::vector<float> x((size_t)cols);
    for (auto& v : x) v = uni(rng);
    uint8_t* dw = dalloc_and_copy(wbytes);
    float *dx = dalloc_and_copy(x), *dy = nullptr;
    cuda_check(cudaMalloc(&dy, (size_t)rows * sizeof(float)), "alloc");
    gemv_quant(dw, dt, rows, cols, dx, dy);
    cuda_check(cudaDeviceSynchronize(), "sync gemv_quant");
    std::vector<float> y((size_t)rows);
    cuda_check(cudaMemcpy(y.data(), dy, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H");

    std::vector<double> rels, norm_rels;
    for (std::int64_t r = 0; r < rows; ++r) {
      const std::int64_t blocks_per_row = cols / be;
      double ref = 0, abs_sum = 0;
      for (std::int64_t b = 0; b < blocks_per_row; ++b) {
        float tmp[256];
        const uint8_t* p = wbytes.data() + (size_t)(r * blocks_per_row + b) * block_bytes(dt);
        dequant_block(dt, p, tmp);
        for (std::int64_t i = 0; i < be; ++i) {
          const double wv = (double)tmp[i];
          const double xv = (double)x[(size_t)(b * be + i)];
          ref += wv * xv;
          abs_sum += std::fabs(wv * xv);
        }
      }
      const double diff = std::fabs((double)y[(size_t)r] - ref);
      rels.push_back(diff / (std::fabs(ref) + 1e-6));
      norm_rels.push_back(diff / (abs_sum + 1e-12));
    }
    auto s = stats_of(rels);
    auto sn = stats_of(norm_rels);
    char label[64];
    std::snprintf(label, sizeof(label), "gemv_quant %-4s rel", dt_name(dt));
    print_stats(label, s);
    std::snprintf(label, sizeof(label), "gemv_quant %-4s norm_rel", dt_name(dt));
    print_stats(label, sn);
    CHECK(sn.max < 1e-4, "gemv_quant %s norm_rel max too large %.3e", dt_name(dt), sn.max);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
  }
}

// ---------------------------------------------------------------------------
// 4) F16 计算路径：权重 round-to-f16 后做 gemv_f32，相对误差分布 ≤ 1e-2
// ---------------------------------------------------------------------------
__global__ void round_to_f16_kernel(const float* in, float* out, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(__float2half_rn(in[i]));
}

void test_f16_path_error_distribution() {
  std::printf("[test] F16 path error distribution (weight round-to-f16)\n");
  std::mt19937 rng(555);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const std::int64_t rows = 64, cols = 1024;
  std::vector<float> w((size_t)(rows * cols)), x((size_t)cols), y((size_t)rows);
  for (auto& v : w) v = uni(rng);
  for (auto& v : x) v = uni(rng);
  float *dw32 = dalloc_and_copy(w), *dw16 = nullptr, *dx = dalloc_and_copy(x), *dy = nullptr;
  cuda_check(cudaMalloc(&dw16, w.size() * sizeof(float)), "alloc");
  cuda_check(cudaMalloc(&dy, (size_t)rows * sizeof(float)), "alloc y");
  const long long n = (long long)w.size();
  round_to_f16_kernel<<<(int)((n + 255) / 256), 256>>>(dw32, dw16, n);
  gemv_f32(dw16, dx, rows, cols, dy);
  cuda_check(cudaDeviceSynchronize(), "sync f16");
  cuda_check(cudaMemcpy(y.data(), dy, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
  std::vector<double> rels, norm_rels;
  int lt_1e4 = 0, lt_1e3 = 0, lt_1e2 = 0, gt_1e2 = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    double ref = 0, abs_sum = 0;
    for (std::int64_t c = 0; c < cols; ++c) {
      const double prod = (double)w[(size_t)(r * cols + c)] * (double)x[(size_t)c];
      ref += prod;
      abs_sum += std::fabs(prod);
    }
    const double diff = std::fabs((double)y[(size_t)r] - ref);
    const double rel = diff / (std::fabs(ref) + 1e-6);
    const double norm_rel = diff / (abs_sum + 1e-12);
    rels.push_back(rel);
    norm_rels.push_back(norm_rel);
    if (norm_rel < 1e-4) ++lt_1e4;
    else if (norm_rel < 1e-3) ++lt_1e3;
    else if (norm_rel < 1e-2) ++lt_1e2;
    else ++gt_1e2;
  }
  auto sr = stats_of(rels);
  auto sn = stats_of(norm_rels);
  print_stats("f16 path rel", sr);
  print_stats("f16 path norm_rel", sn);
  std::printf("  buckets(norm_rel): <1e-4:%d  <1e-3:%d  <1e-2:%d  >=1e-2:%d\n", lt_1e4, lt_1e3, lt_1e2, gt_1e2);
  CHECK(sn.max <= 1e-2, "F16 path max norm_rel error %.3e > 1e-2", sn.max);
  cudaFree(dw32); cudaFree(dw16); cudaFree(dx); cudaFree(dy);
}

// ---------------------------------------------------------------------------
// 5) MMQ：Q8_1 量化逐位对拍 + mmvq（m=1..4）对拍
// ---------------------------------------------------------------------------
void test_mmq() {
  std::printf("[test] mmq quantize_q8_1 + mmvq vs CPU\n");
  std::mt19937 rng(909);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  for (int m = 1; m <= 4; ++m) {
    for (DType dt : dts) {
      const std::int64_t rows = 16, cols = 512;
      const std::int64_t xnb = cols / 32;
      std::vector<float> x((size_t)(m * cols));
      for (auto& v : x) v = uni(rng);
      // 设备量化
      float* dx = dalloc_and_copy(x);
      const std::size_t xqbytes = mmq_q8_1_bytes(cols, m);
      void* dxq = nullptr;
      cuda_check(cudaMalloc(&dxq, xqbytes), "alloc xq");
      mmq_quantize_q8_1(dx, dxq, cols, m);
      cuda_check(cudaDeviceSynchronize(), "sync quant");
      std::vector<BlockQ8_1> gpu_blocks((size_t)(m * xnb));
      cuda_check(cudaMemcpy(gpu_blocks.data(), dxq, gpu_blocks.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost), "D2H xq");
      // CPU 参考：比较 qs 逐位一致 + d/s 与 float->half 近似
      std::size_t qs_mismatch = 0;
      double max_ds_rel = 0;
      for (std::int64_t row = 0; row < m; ++row) {
        for (std::int64_t b = 0; b < xnb; ++b) {
          const float* xb = x.data() + row * cols + b * 32;
          float amax = 0;
          for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
          const float d = amax / 127.0f;
          const float id = amax == 0.f ? 0.f : 1.f / d;
          int sum = 0;
          const BlockQ8_1& g = gpu_blocks[(size_t)(row * xnb + b)];
          for (int j = 0; j < 32; ++j) {
            int q = (int)std::round(xb[j] * id);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            if ((int)g.qs[j] != q) ++qs_mismatch;
            sum += q;
          }
          const float s = (float)sum * d;
          const double gd = (double)pt10_half_to_float(g.d);
          const double gs = (double)pt10_half_to_float(g.s);
          max_ds_rel = std::max(max_ds_rel, std::fabs(gd - d) / (d + 1e-9));
          max_ds_rel = std::max(max_ds_rel, std::fabs(gs - s) / (std::fabs(s) + 1e-9));
        }
      }
      CHECK(qs_mismatch == 0, "q8_1 qs mismatch m=%d dt=%s count=%zu", m, dt_name(dt), qs_mismatch);
      CHECK(max_ds_rel < 2e-3, "q8_1 d/s half rounding rel too large %.3e", max_ds_rel);

      // 权重
      const std::int64_t nblocks = rows * (cols / block_elems(dt));
      auto wbytes = make_weight_bytes(dt, nblocks, rng);
      uint8_t* dw = dalloc_and_copy(wbytes);
      float* dy = nullptr;
      cuda_check(cudaMalloc(&dy, (size_t)(m * rows) * sizeof(float)), "alloc y");
      mmvq(dw, dt, rows, cols, dxq, m, dy);
      cuda_check(cudaDeviceSynchronize(), "sync mmvq");
      std::vector<float> y((size_t)(m * rows));
      cuda_check(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");

      std::vector<double> norm_rels;
      for (std::int64_t row = 0; row < rows; ++row) {
        const std::int64_t bpr = cols / block_elems(dt);
        std::vector<double> wrow((size_t)cols);
        for (std::int64_t b = 0; b < bpr; ++b) {
          float tmp[256];
          dequant_block(dt, wbytes.data() + (size_t)(row * bpr + b) * block_bytes(dt), tmp);
          for (std::int64_t i = 0; i < block_elems(dt); ++i) wrow[(size_t)(b * block_elems(dt) + i)] = tmp[i];
        }
        for (int t = 0; t < m; ++t) {
          double ref = 0, abs_sum = 0;
          for (std::int64_t e = 0; e < cols; ++e) {
            const BlockQ8_1& xb = gpu_blocks[(size_t)(t * xnb + e / 32)];
            const double xv = (double)xb.qs[e % 32] * (double)pt10_half_to_float(xb.d);
            ref += wrow[(size_t)e] * xv;
            abs_sum += std::fabs(wrow[(size_t)e] * xv);
          }
          const double got = (double)y[(size_t)(t * rows + row)];
          norm_rels.push_back(std::fabs(got - ref) / (abs_sum + 1e-12));
        }
      }
      auto s = stats_of(norm_rels);
      char label[64];
      std::snprintf(label, sizeof(label), "mmvq m=%d %-4s norm_rel", m, dt_name(dt));
      print_stats(label, s);
      CHECK(s.max < 5e-3, "mmvq m=%d %s norm_rel max too large %.3e", m, dt_name(dt), s.max);
      cudaFree(dw); cudaFree(dx);
      cudaFree(dxq); cudaFree(dy);
    }
  }
}

// ---------------------------------------------------------------------------
// 6) fdec_int8tc_sm75（shale MIT 移植）vs CPU 参考注意力
// ---------------------------------------------------------------------------
void test_fdec_int8tc() {
  std::printf("[test] fdec_int8tc_sm75 vs CPU reference\n");
  std::mt19937 rng(2024);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  struct Cfg { int dim, n_head, kv_heads, n, pos; bool whole; };
  const Cfg cfgs[] = {{256, 4, 2, 4, 8, false}, {128, 4, 2, 4, 8, false}, {256, 4, 2, 4, 8, true}};
  for (const Cfg& c : cfgs) {
    const int G = c.n_head / c.kv_heads;
    const int rows = c.pos + c.n;
    const int kv_stride = c.kv_heads * c.dim;
    const int sc_stride = kv_stride / 32;
    const int sb = c.dim / 32;
    std::vector<int8_t> kc((size_t)rows * kv_stride), vc((size_t)rows * kv_stride);
    std::vector<uint16_t> ks((size_t)rows * sc_stride), vs((size_t)rows * sc_stride);
    for (auto& v : kc) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto& v : vc) v = (int8_t)((int)(rng() % 200) - 100);
    // 小 scale（fp16 表）
    const uint16_t small_scales[] = {0x1E00, 0x2000, 0x2200, 0x2400, 0x2600};  // ~0.0002..0.006
    for (auto& v : ks) v = small_scales[rng() % 5];
    for (auto& v : vs) v = small_scales[rng() % 5];
    std::vector<float> q((size_t)c.n * c.n_head * c.dim), out((size_t)c.n * c.n_head * c.dim, 0.f);
    for (auto& v : q) v = uni(rng);
    const float scale = 1.0f / std::sqrt((float)c.dim);

    int8_t *dkc, *dvc;
    uint16_t *dks, *dvs;
    float *dq, *dout, *dscratch;
    cuda_check(cudaMalloc(&dkc, kc.size()), "kc");
    cuda_check(cudaMalloc(&dvc, vc.size()), "vc");
    cuda_check(cudaMalloc(&dks, ks.size() * 2), "ks");
    cuda_check(cudaMalloc(&dvs, vs.size() * 2), "vs");
    cuda_check(cudaMalloc(&dq, q.size() * 4), "q");
    cuda_check(cudaMalloc(&dout, out.size() * 4), "out");
    cuda_check(cudaMalloc(&dscratch, (1u << 20) * 4), "scratch");
    cudaMemcpy(dkc, kc.data(), kc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dvc, vc.data(), vc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    KvQ8 kq8, vq8;
    kq8.codes = dkc; kq8.scales = dks;
    vq8.codes = dvc; vq8.scales = dvs;
    const bool ok = fdec_q8_int8tc_sm75(dq, kq8, vq8, c.pos, c.n, nullptr, 0, dout, c.dim, c.n_head, c.kv_heads,
                                        scale, dscratch, 1u << 20, nullptr, c.whole);
    CHECK(ok, "fdec returned false dim=%d whole=%d", c.dim, (int)c.whole);
    cuda_check(cudaDeviceSynchronize(), "sync fdec");
    cuda_check(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "D2H out");

    // CPU 参考
    auto kv_val = [&](const std::vector<int8_t>& codes, const std::vector<uint16_t>& scales, int t, int h, int d) {
      const int idx = t * kv_stride + h * c.dim + d;
      const int sidx = t * sc_stride + h * sb + d / 32;
      return (double)codes[idx] * (double)pt10_half_to_float(scales[sidx]);
    };
    double max_err = 0, norm_err = 0, ref_norm = 0;
    for (int qi = 0; qi < c.n; ++qi) {
      const int p = c.pos + qi;
      for (int qh = 0; qh < c.n_head; ++qh) {
        const int kvh = qh / G;
        const int t_end = c.whole ? rows : (p + 1);
        std::vector<double> sc(t_end);
        double mx = -1e300;
        for (int t = 0; t < t_end; ++t) {
          double dot = 0;
          for (int d = 0; d < c.dim; ++d) {
            dot += (double)q[((size_t)qi * c.n_head + qh) * c.dim + d] * kv_val(kc, ks, t, kvh, d);
          }
          sc[t] = dot * (double)scale;
          mx = std::max(mx, sc[t]);
        }
        double denom = 0;
        for (int t = 0; t < t_end; ++t) {
          sc[t] = std::exp(sc[t] - mx);
          denom += sc[t];
        }
        for (int d = 0; d < c.dim; ++d) {
          double acc = 0;
          for (int t = 0; t < t_end; ++t) acc += (sc[t] / denom) * kv_val(vc, vs, t, kvh, d);
          const double got = (double)out[((size_t)qi * c.n_head + qh) * c.dim + d];
          max_err = std::max(max_err, std::fabs(got - acc));
          norm_err += (got - acc) * (got - acc);
          ref_norm += acc * acc;
        }
      }
    }
    const double rel_l2 = std::sqrt(norm_err) / (std::sqrt(ref_norm) + 1e-9);
    std::printf("  fdec dim=%d G=%d n=%d pos=%d whole=%d max_abs=%.3e rel_l2=%.3e\n", c.dim, G, c.n, c.pos,
                (int)c.whole, max_err, rel_l2);
    CHECK(rel_l2 < 2e-2, "fdec rel_l2 too large: %.3e", rel_l2);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs); cudaFree(dq); cudaFree(dout); cudaFree(dscratch);
  }
}

// ---------------------------------------------------------------------------
// 7) fattn_q8_sm75（d128 移植路径 + d256 照配方重写路径）vs CPU 参考注意力
// ---------------------------------------------------------------------------
void test_fattn() {
  std::printf("[test] fattn_q8 dense (d128 port + d256 rewrite) vs CPU reference\n");
  std::mt19937 rng(3033);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  struct Cfg { int dim, n_head, kv_heads, n, pos; bool whole; bool expect_ok; };
  const Cfg cfgs[] = {
      {256, 4, 2, 4, 8, false, true},    // d256 重写，小 n
      {256, 4, 2, 4, 8, true, true},     // d256 重写，whole
      {256, 8, 2, 20, 8, false, true},   // d256 重写，G=4, 多 token
      {128, 4, 2, 20, 8, false, true},   // d128 shale 移植（要求 n>=16）
      {64, 4, 2, 20, 8, false, false},   // d64 v0 Unsupported
  };
  const uint16_t small_scales[] = {0x1E00, 0x2000, 0x2200, 0x2400, 0x2600};
  for (const Cfg& c : cfgs) {
    const int G = c.n_head / c.kv_heads;
    const int rows = c.pos + c.n;
    const int kv_stride = c.kv_heads * c.dim;
    const int sc_stride = kv_stride / 32;
    const int sb = c.dim / 32;
    std::vector<int8_t> kc((size_t)rows * kv_stride), vc((size_t)rows * kv_stride);
    std::vector<uint16_t> ks((size_t)rows * sc_stride), vs((size_t)rows * sc_stride);
    for (auto& v : kc) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto& v : vc) v = (int8_t)((int)(rng() % 200) - 100);
    for (auto& v : ks) v = small_scales[rng() % 5];
    for (auto& v : vs) v = small_scales[rng() % 5];
    std::vector<float> q((size_t)c.n * c.n_head * c.dim), out((size_t)c.n * c.n_head * c.dim, 0.f);
    for (auto& v : q) v = uni(rng);
    const float scale = 1.0f / std::sqrt((float)c.dim);

    int8_t *dkc, *dvc;
    uint16_t *dks, *dvs;
    float *dq, *dout;
    cuda_check(cudaMalloc(&dkc, kc.size()), "kc");
    cuda_check(cudaMalloc(&dvc, vc.size()), "vc");
    cuda_check(cudaMalloc(&dks, ks.size() * 2), "ks");
    cuda_check(cudaMalloc(&dvs, vs.size() * 2), "vs");
    cuda_check(cudaMalloc(&dq, q.size() * 4), "q");
    cuda_check(cudaMalloc(&dout, out.size() * 4), "out");
    cudaMemcpy(dkc, kc.data(), kc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dvc, vc.data(), vc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    KvQ8 kq8, vq8;
    kq8.codes = dkc; kq8.scales = dks;
    vq8.codes = dvc; vq8.scales = dvs;
    const bool ok = fattn_q8_dense_sm75(dq, kq8, vq8, c.pos, c.n, dout, c.dim, c.n_head, c.kv_heads, scale, nullptr,
                                        c.whole, nullptr, 0);
    CHECK(ok == c.expect_ok, "fattn dim=%d returned %d expected %d", c.dim, (int)ok, (int)c.expect_ok);
    if (!ok) {
      std::printf("  fattn dim=%d n=%d -> returned false (expected %d)\n", c.dim, c.n, (int)c.expect_ok);
      cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs); cudaFree(dq); cudaFree(dout);
      continue;
    }
    cuda_check(cudaDeviceSynchronize(), "sync fattn");
    cuda_check(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "D2H out");
    auto kv_val = [&](const std::vector<int8_t>& codes, const std::vector<uint16_t>& scales, int t, int h, int d) {
      const int idx = t * kv_stride + h * c.dim + d;
      const int sidx = t * sc_stride + h * sb + d / 32;
      return (double)codes[idx] * (double)pt10_half_to_float(scales[sidx]);
    };
    double max_err = 0, norm_err = 0, ref_norm = 0;
    for (int qi = 0; qi < c.n; ++qi) {
      const int p = c.pos + qi;
      for (int qh = 0; qh < c.n_head; ++qh) {
        const int kvh = qh / G;
        const int t_end = c.whole ? rows : (p + 1);
        std::vector<double> sc(t_end);
        double mx = -1e300;
        for (int t = 0; t < t_end; ++t) {
          double dotv = 0;
          for (int d = 0; d < c.dim; ++d) {
            dotv += (double)q[((size_t)qi * c.n_head + qh) * c.dim + d] * kv_val(kc, ks, t, kvh, d);
          }
          sc[t] = dotv * (double)scale;
          mx = std::max(mx, sc[t]);
        }
        double denom = 0;
        for (int t = 0; t < t_end; ++t) {
          sc[t] = std::exp(sc[t] - mx);
          denom += sc[t];
        }
        for (int d = 0; d < c.dim; ++d) {
          double acc = 0;
          for (int t = 0; t < t_end; ++t) acc += (sc[t] / denom) * kv_val(vc, vs, t, kvh, d);
          const double got = (double)out[((size_t)qi * c.n_head + qh) * c.dim + d];
          max_err = std::max(max_err, std::fabs(got - acc));
          norm_err += (got - acc) * (got - acc);
          ref_norm += acc * acc;
        }
      }
    }
    const double rel_l2 = std::sqrt(norm_err) / (std::sqrt(ref_norm) + 1e-9);
    std::printf("  fattn dim=%d G=%d n=%d pos=%d whole=%d max_abs=%.3e rel_l2=%.3e\n", c.dim, G, c.n, c.pos,
                (int)c.whole, max_err, rel_l2);
    CHECK(rel_l2 < 2e-2, "fattn dim=%d rel_l2 too large: %.3e", c.dim, rel_l2);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs); cudaFree(dq); cudaFree(dout);
  }
}

// ---------------------------------------------------------------------------
// 8) lmhead_prune_sm75（shale MIT 移植）：裁剪贪心 argmax vs CPU 参考（0-ULP 对准）
// ---------------------------------------------------------------------------
void test_lmhead_prune() {
  std::printf("[test] lmhead_prune_sm75 vs CPU exact argmax\n");
  std::mt19937 rng(8080);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const int n_out = 64;
  const int n_in = 2048;
  const int n_sb = n_in / 256;
  auto wbytes = make_weight_bytes(DType::Q6_K, (std::int64_t)n_out * n_sb, rng);
  uint8_t* dw = dalloc_and_copy(wbytes);
  LmHeadPruneSm75State st{};
  const bool inited = lmhead_prune_sm75_init(&st, dw, n_out, n_in, nullptr);
  CHECK(inited, "lmhead_prune init failed");
  if (inited) {
    for (int T : {1, 4}) {
      std::vector<float> h((size_t)T * n_in);
      for (auto& v : h) v = uni(rng);
      float* dh = dalloc_and_copy(h);
      Likeliest* dp = nullptr;
      cuda_check(cudaMalloc(&dp, (size_t)T * sizeof(Likeliest)), "picks");
      const bool ok = lmhead_prune_sm75_picks(&st, dh, dp, T, nullptr);
      cuda_check(cudaDeviceSynchronize(), "sync lmhead");
      CHECK(ok, "lmhead_prune picks returned false for T=%d", T);
      std::vector<Likeliest> picks((size_t)T);
      cuda_check(cudaMemcpy(picks.data(), dp, (size_t)T * sizeof(Likeliest), cudaMemcpyDeviceToHost), "D2H picks");
      int matches = 0;
      for (int tk = 0; tk < T; ++tk) {
        int best_row = -1;
        double best = -1e300;
        for (int r = 0; r < n_out; ++r) {
          double dot = 0;
          for (int b = 0; b < n_sb; ++b) {
            float tmp[256];
            dequant_block(DType::Q6_K, wbytes.data() + ((size_t)r * n_sb + b) * block_bytes(DType::Q6_K), tmp);
            for (int i = 0; i < 256; ++i) dot += (double)tmp[i] * (double)h[(size_t)tk * n_in + b * 256 + i];
          }
          if (dot > best) { best = dot; best_row = r; }
        }
        const bool m = picks[(size_t)tk].token == best_row;
        if (m) ++matches;
        std::printf("  lmhead T=%d tk=%d picks.token=%d ref=%d prob=%.3f %s\n", T, tk, picks[(size_t)tk].token,
                    best_row, picks[(size_t)tk].prob, m ? "match" : "MISMATCH");
        CHECK(m, "lmhead T=%d tk=%d argmax mismatch: got %d want %d", T, tk, picks[(size_t)tk].token, best_row);
      }
      (void)matches;
      cudaFree(dh);
      cudaFree(dp);
    }
    lmhead_prune_sm75_destroy(&st);
  }
  cudaFree(dw);
}

}  // namespace

int main() {
  std::printf("pt10_test_kernels start\n");
  test_block_dequant_bitwise();
  test_independent_anchors();
  test_dot_gemv_f32();
  test_gemv_quant();
  test_f16_path_error_distribution();
  test_mmq();
  test_fdec_int8tc();
  test_fattn();
  test_lmhead_prune();
  std::printf("pt10_test_kernels done: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
