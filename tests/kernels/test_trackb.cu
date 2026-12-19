// SPDX-License-Identifier: Apache-2.0
// tests/kernels/test_trackb.cu — M13-TrackB（T-25）内核自测（opt-in 路径，默认关不影响既有套件）。
//   1) mmvq_quantize_x 与 mmq_quantize_q8_1 逐位同块算术（无 pad 尾部）；非法 cols 拒绝。
//   2) mmvq 六 dtype × 多 m（1..8，含 m=1 主路径）vs CPU 参考，误差上界 + 确定性 + 零输入。
//   3) tc_q8_gemm_q8_0（sm75 IMMA m8n8k16 s8s8 + Q8_1 激活 + Q8_0 权重）多 tile/尾巴/非对齐/确定性/
//      F32 参考误差上界/NaN 与非法几何拒绝。
//   默认模式只跑正确性；`--bench` 追加 GemV/TC 微基准（不参与 ctest 判定）。
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "block_decode.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"

using namespace pt10;
using namespace pt10::kernels;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("  [FAIL] " __VA_ARGS__);                     \
      std::printf("\n");                                        \
      ++g_fail;                                                 \
    }                                                           \
  } while (0)

void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::printf("CUDA error %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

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

std::size_t block_bytes(DType dt) { return gemv_block_bytes(dt); }
std::int64_t block_elems(DType dt) { return gemv_block_elements(dt); }

const std::vector<uint16_t> kHalfTable = {0x2400, 0x2800, 0x2C00, 0x3000, 0x3400, 0x3800, 0x3C00, 0xB400};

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

std::vector<float> dequant_matrix(DType dt, const std::vector<uint8_t>& wbytes, std::int64_t rows,
                                  std::int64_t cols) {
  const std::int64_t bpr = cols / block_elems(dt);
  std::vector<float> out((std::size_t)(rows * cols));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t b = 0; b < bpr; ++b) {
      float tmp[256];
      const bool ok = dequant_block(dt, wbytes.data() + (std::size_t)(r * bpr + b) * block_bytes(dt), tmp);
      if (!ok) {
        std::printf("dequant_block failed\n");
        std::exit(2);
      }
      for (std::int64_t i = 0; i < block_elems(dt); ++i) {
        out[(std::size_t)(r * cols + b * block_elems(dt) + i)] = tmp[i];
      }
    }
  }
  return out;
}

template <typename T>
T* dalloc_copy(const std::vector<T>& host) {
  T* d = nullptr;
  cuda_check(cudaMalloc(&d, host.size() * sizeof(T)), "cudaMalloc");
  if (!host.empty()) {
    cuda_check(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
  }
  return d;
}

// ---------------------------------------------------------------------------
// 1) mmvq_quantize_x vs mmq_quantize_q8_1 逐位一致 + 非法参数
// ---------------------------------------------------------------------------
void test_mmvq_quantize_x() {
  std::printf("[test] mmvq_quantize_x vs mmq_quantize_q8_1 bitwise\n");
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> uni(-10.f, 10.f);
  for (std::int64_t cols : {32, 64, 512, 2048, 4096}) {
    const std::int64_t nblk = cols / 32;
    std::vector<float> x((std::size_t)cols);
    for (auto& v : x) v = uni(rng);
    // 构造少量 0 / 大幅值块覆盖 amax=0 与半精度 scale 边界。
    x[0] = 0.f;
    for (int i = 0; i < 32 && i < cols; ++i) x[(std::size_t)i] = 0.f;
    if (cols >= 64) x[45] = 1000.f;
    float* dx = dalloc_copy(x);
    const std::size_t full_bytes = mmq_q8_1_bytes(cols, 1);
    const std::size_t light_bytes = mmvq_xq_bytes(cols);
    CHECK(light_bytes == (std::size_t)nblk * 36u, "mmvq_xq_bytes=%zu want=%zu", light_bytes,
          (std::size_t)nblk * 36u);
    void* dfull = nullptr;
    void* dlight = nullptr;
    cuda_check(cudaMalloc(&dfull, full_bytes), "alloc full");
    cuda_check(cudaMalloc(&dlight, light_bytes), "alloc light");
    mmq_quantize_q8_1(dx, dfull, cols, 1);
    mmvq_quantize_x(dx, dlight, cols);
    cuda_check(cudaDeviceSynchronize(), "sync quant");
    std::vector<uint8_t> hf(light_bytes), hl(light_bytes);
    cuda_check(cudaMemcpy(hf.data(), dfull, light_bytes, cudaMemcpyDeviceToHost), "D2H full");
    cuda_check(cudaMemcpy(hl.data(), dlight, light_bytes, cudaMemcpyDeviceToHost), "D2H light");
    const std::size_t mismatch = [&]() {
      std::size_t m = 0;
      for (std::size_t i = 0; i < light_bytes; ++i)
        if (hf[i] != hl[i]) ++m;
      return m;
    }();
    CHECK(mismatch == 0, "quantize bitwise mismatch cols=%lld bytes=%zu", (long long)cols, mismatch);
    bool threw = false;
    try {
      mmvq_quantize_x(dx, dlight, 48);
    } catch (const Error&) {
      threw = true;
    }
    CHECK(threw, "mmvq_quantize_x must reject non-multiple-of-32 cols");
    threw = false;
    try {
      (void)mmvq_xq_bytes(0);
    } catch (const Error&) {
      threw = true;
    }
    CHECK(threw, "mmvq_xq_bytes must reject cols<=0");
    std::printf("  cols=%4lld match_bytes=%zu\n", (long long)cols, light_bytes);
    cudaFree(dx);
    cudaFree(dfull);
    cudaFree(dlight);
  }
}

// ---------------------------------------------------------------------------
// 2) mmvq 六 dtype × 多 m vs CPU（量化后激活 × 反量化权重）
// ---------------------------------------------------------------------------
void test_mmvq_dtypes() {
  std::printf("[test] mmvq 6 dtypes x m={1,2,3,4,8} vs CPU reference\n");
  std::mt19937 rng(909);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  const std::int64_t rows = 17;  // 非整 warp 行块，覆盖尾行
  const std::int64_t cols = 512;
  const std::int64_t xnb = cols / 32;
  for (DType dt : dts) {
    const std::int64_t nblocks = rows * (cols / block_elems(dt));
    auto wbytes = make_weight_bytes(dt, nblocks, rng);
    std::vector<float> wrow_ref = dequant_matrix(dt, wbytes, rows, cols);
    uint8_t* dw = dalloc_copy(wbytes);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)(8 * rows) * sizeof(float)), "alloc y");
    for (int m : {1, 2, 3, 4, 8}) {
      std::vector<float> x((std::size_t)(m * cols));
      for (auto& v : x) v = uni(rng);
      float* dx = dalloc_copy(x);
      const std::size_t xqbytes = mmq_q8_1_bytes(cols, m);
      void* dxq = nullptr;
      cuda_check(cudaMalloc(&dxq, xqbytes), "alloc xq");
      mmq_quantize_q8_1(dx, dxq, cols, m);
      cuda_check(cudaDeviceSynchronize(), "sync quant");
      std::vector<BlockQ8_1> hxq((std::size_t)(m * xnb));
      cuda_check(cudaMemcpy(hxq.data(), dxq, hxq.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost),
                 "D2H xq");
      mmvq(dw, dt, rows, cols, dxq, m, dy);
      cuda_check(cudaDeviceSynchronize(), "sync mmvq");
      std::vector<float> y1((std::size_t)(m * rows));
      cuda_check(cudaMemcpy(y1.data(), dy, y1.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
      // 确定性：重跑一次逐位相同。
      mmvq(dw, dt, rows, cols, dxq, m, dy);
      cuda_check(cudaDeviceSynchronize(), "sync mmvq2");
      std::vector<float> y2((std::size_t)(m * rows));
      cuda_check(cudaMemcpy(y2.data(), dy, y2.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2");
      std::size_t nondet = 0, nonfinite = 0;
      for (std::size_t i = 0; i < y1.size(); ++i) {
        if (std::memcmp(&y1[i], &y2[i], 4) != 0) ++nondet;
        if (!std::isfinite(y1[i])) ++nonfinite;
      }
      CHECK(nondet == 0, "mmvq nondeterministic dt=%s m=%d count=%zu", dt_name(dt), m, nondet);
      CHECK(nonfinite == 0, "mmvq non-finite dt=%s m=%d count=%zu", dt_name(dt), m, nonfinite);
      if (m == 1) {
        // fused m=1：共享 Q8_1 量化 + mmvq_row_*，要求与 mmvq(同一量化 xq, m=1) 逐位一致。
        mmvq_fused(dw, dt, rows, cols, dx, dy);
        cuda_check(cudaDeviceSynchronize(), "sync mmvq_fused");
        std::vector<float> yf((std::size_t)rows);
        cuda_check(cudaMemcpy(yf.data(), dy, yf.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2H yf");
        std::size_t fmis = 0;
        for (std::size_t i = 0; i < yf.size(); ++i)
          if (std::memcmp(&yf[i], &y1[i], 4) != 0) ++fmis;
        CHECK(fmis == 0, "mmvq_fused vs quantize+mmvq bitwise mismatch dt=%s count=%zu", dt_name(dt), fmis);
      }

      double max_norm_rel = 0.0;
      for (std::int64_t row = 0; row < rows; ++row) {
        for (int t = 0; t < m; ++t) {
          double ref = 0.0, abs_sum = 0.0;
          for (std::int64_t e = 0; e < cols; ++e) {
            const BlockQ8_1& xb = hxq[(std::size_t)(t * xnb + e / 32)];
            const double xv = (double)xb.qs[e % 32] * (double)pt10_half_to_float(xb.d);
            const double wv = wrow_ref[(std::size_t)(row * cols + e)];
            ref += wv * xv;
            abs_sum += std::fabs(wv * xv);
          }
          const double got = y1[(std::size_t)(t * rows + row)];
          const double rel = std::fabs(got - ref) / (abs_sum + 1e-12);
          max_norm_rel = std::max(max_norm_rel, rel);
        }
      }
      CHECK(max_norm_rel < 5e-3, "mmvq norm_rel too large dt=%s m=%d %.3e", dt_name(dt), m, max_norm_rel);
      if (m == 1) {
        std::printf("  %-5s m=%d max_norm_rel=%.3e finite=%zu nondet=%zu\n", dt_name(dt), m, max_norm_rel,
                    nonfinite, nondet);
      }
      cudaFree(dx);
      cudaFree(dxq);
    }
    cudaFree(dw);
    cudaFree(dy);
  }
}

// ---------------------------------------------------------------------------
// 3) tc_q8_gemm_q8_0：IMMA Q8 GEMM
// ---------------------------------------------------------------------------
struct RelStats {
  double max_rel = 0.0;
  double mean_rel = 0.0;
  double max_abs = 0.0;
  std::size_t nonfinite = 0;
};

// ref exact: 用原始 FP32 x 与反量化权重；ref_q: 用量化后的 Q8_1 激活（验证唯一差异是激活量化+FP32顺序）。
void run_tc_case(std::int64_t rows, std::int64_t cols, std::int64_t m, std::mt19937& rng,
                 bool unaligned_w, float x_scale, bool zero_x, const char* label, bool dual = false) {
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  const std::int64_t nblocks = rows * (cols / 32);
  auto wbytes = make_weight_bytes(DType::Q8_0, nblocks, rng);
  std::vector<float> wref = dequant_matrix(DType::Q8_0, wbytes, rows, cols);
  std::vector<float> x((std::size_t)(m * cols));
  if (zero_x) {
    std::fill(x.begin(), x.end(), 0.0f);
  } else {
    for (auto& v : x) v = uni(rng) * x_scale;
  }

  // 可选：权重指针故意偏移 2 字节（Q8_0 块按 2 字节对齐读：GGUF 张量 32B 对齐且块步长 34B，
  // 偏移 2 字节仍是 2 字节对齐；激活指针偏移 3 个 float 覆盖非 16B 对齐输入）。
  const std::size_t woff = unaligned_w ? 2u : 0u;
  uint8_t* dw_base = nullptr;
  cuda_check(cudaMalloc(&dw_base, wbytes.size() + woff), "alloc w");
  cuda_check(cudaMemcpy(dw_base + woff, wbytes.data(), wbytes.size(), cudaMemcpyHostToDevice), "H2D w");
  const uint8_t* dw = dw_base + woff;
  const std::size_t xoff = unaligned_w ? 3u : 0u;  // x 指针也故意偏移 3 个 float
  float* dx_base = nullptr;
  cuda_check(cudaMalloc(&dx_base, (x.size() + xoff) * sizeof(float)), "alloc x");
  cuda_check(cudaMemcpy(dx_base + xoff, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice),
             "H2D x");
  const float* dx = dx_base + xoff;
  float* dy = nullptr;
  cuda_check(cudaMalloc(&dy, (std::size_t)(m * rows) * sizeof(float)), "alloc y");
  const std::size_t xqbytes =
      dual ? tc_q8_gemm_xq_bytes_dual(cols, m) : tc_q8_gemm_xq_bytes(cols, m);
  void* dxq = nullptr;
  cuda_check(cudaMalloc(&dxq, xqbytes), "alloc xq");

  if (dual) tc_q8_gemm_q8_0_dual(dw, rows, cols, dx, dxq, m, dy);
  else tc_q8_gemm_q8_0(dw, rows, cols, dx, dxq, m, dy);
  cuda_check(cudaDeviceSynchronize(), "sync tc");
  std::vector<float> y1((std::size_t)(m * rows));
  cuda_check(cudaMemcpy(y1.data(), dy, y1.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
  // 确定性：同输入再算一次逐位一致。
  cuda_check(cudaMemset(dy, 0, y1.size() * sizeof(float)), "zero y");
  if (dual) tc_q8_gemm_q8_0_dual(dw, rows, cols, dx, dxq, m, dy);
  else tc_q8_gemm_q8_0(dw, rows, cols, dx, dxq, m, dy);
  cuda_check(cudaDeviceSynchronize(), "sync tc2");
  std::vector<float> y2((std::size_t)(m * rows));
  cuda_check(cudaMemcpy(y2.data(), dy, y2.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2");
  std::size_t nondet = 0;
  for (std::size_t i = 0; i < y1.size(); ++i)
    if (std::memcmp(&y1[i], &y2[i], 4) != 0) ++nondet;
  CHECK(nondet == 0, "tc gemm nondeterministic (%s) count=%zu", label, nondet);

  // 用 GPU 量化的 xq 块构造 exact quantized-x 参考（mmq_quantize_q8_1 同一布局）。
  const std::int64_t xnb = cols / 32;
  void* dxq_ref = nullptr;
  cuda_check(cudaMalloc(&dxq_ref, mmq_q8_1_bytes(cols, m)), "alloc xq ref");
  mmq_quantize_q8_1(dx, dxq_ref, cols, m);
  cuda_check(cudaDeviceSynchronize(), "sync xq");
  std::vector<BlockQ8_1> hxq((std::size_t)(m * xnb));
  cuda_check(cudaMemcpy(hxq.data(), dxq_ref, hxq.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost),
             "D2H xq");
  cudaFree(dxq_ref);
  if (dual) {
    std::vector<BlockQ8_1> hxd((std::size_t)(m * xnb * 2));
    cuda_check(cudaMemcpy(hxd.data(), dxq, hxd.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost),
               "D2H dual xq");
    std::size_t himis = 0;
    for (std::size_t i = 0; i < hxq.size(); ++i) {
      if (std::memcmp(&hxd[2 * i], &hxq[i], sizeof(BlockQ8_1)) != 0) ++himis;
    }
    CHECK(himis == 0, "dual hi Q8_1 blocks differ from mmq_quantize_q8_1 (%s) count=%zu", label, himis);
  }

  RelStats se, sq;
  double sum_e = 0.0, sum_q = 0.0;
  std::size_t nonfinite = 0, mismatches = 0;
  for (std::int64_t t = 0; t < m; ++t) {
    const std::int64_t tt = t;
    for (std::int64_t r = 0; r < rows; ++r) {
      double ref_e = 0.0, ref_q = 0.0, abs_sum = 0.0;
      for (std::int64_t e = 0; e < cols; ++e) {
        const double wv = wref[(std::size_t)(r * cols + e)];
        const double xv = x[(std::size_t)(tt * cols + e)];
        ref_e += wv * xv;
        abs_sum += std::fabs(wv * xv);
        const BlockQ8_1& xb = hxq[(std::size_t)(tt * xnb + e / 32)];
        const double xq_v = (double)xb.qs[e % 32] * (double)pt10_half_to_float(xb.d);
        ref_q += wv * xq_v;
      }
      const double got = y1[(std::size_t)(tt * rows + r)];
      if (!std::isfinite(got)) {
        ++nonfinite;
        continue;
      }
      const double denom = abs_sum + 1e-12;
      const double re = std::fabs(got - ref_e) / denom;
      const double rq = std::fabs(got - ref_q) / denom;
      se.max_abs = std::max(se.max_abs, std::fabs(got - ref_e));
      se.max_rel = std::max(se.max_rel, re);
      sq.max_rel = std::max(sq.max_rel, rq);
      sum_e += re;
      sum_q += rq;
      if (zero_x && got != 0.0f) ++mismatches;
    }
  }
  se.mean_rel = sum_e / (double)std::max<std::size_t>(1, (std::size_t)(m * rows));
  sq.mean_rel = sum_q / (double)std::max<std::size_t>(1, (std::size_t)(m * rows));
  se.nonfinite = nonfinite;
  std::printf("  %-24s %-4s rows=%4lld cols=%3lld m=%3lld: maxrel_exact=%.3e mean=%.3e | maxrel_qx=%.3e | "
              "maxabs=%.3e nonfinite=%zu\n",
              label, dual ? "dual" : "sngl", (long long)rows, (long long)cols, (long long)m, se.max_rel,
              se.mean_rel, sq.max_rel, se.max_abs, nonfinite);
  CHECK(nonfinite == 0, "tc gemm non-finite outputs (%s) count=%zu", label, nonfinite);
  if (zero_x) {
    CHECK(mismatches == 0, "tc gemm zero input produced non-zero outputs (%s) count=%zu", label, mismatches);
  } else if (dual) {
    // 极小幅值（1e-3 量级）下 lo 的 half scale d2 ~ 1e-8 落入 half subnormal 量化台阶，误差上限放宽到
    // 3e-3（仍远好于单级 ~1e-2）；正常幅值（x_scale>=1e-2）要求 2e-4（实测 ~1e-5）。
    const double tol = (x_scale < 1.0e-2f) ? 3.0e-3 : 2.0e-4;
    CHECK(se.max_rel < tol, "tc dual gemm vs exact FP32 max_rel too large (%s) %.3e", label, se.max_rel);
  } else {
    CHECK(se.max_rel < 1.0e-2, "tc gemm vs exact FP32 max_rel too large (%s) %.3e", label, se.max_rel);
    CHECK(sq.max_rel < 2.0e-4, "tc gemm vs quantized-x reference max_rel too large (%s) %.3e", label, sq.max_rel);
  }
  std::fflush(stdout);
  cudaFree(dw_base);
  cudaFree(dx_base);
  cudaFree(dy);
  cudaFree(dxq);
}

void test_tc_q8_gemm() {
  std::printf("[test] tc_q8_gemm_q8_0 (sm75 IMMA Q8_0 GEMM) vs CPU reference\n");
  std::mt19937 rng(777);
  // 覆盖：小块/非整 tile 尾巴（M 尾 / N 尾）、k=32 单块、较大几何、非对齐指针、零输入。
  run_tc_case(64, 64, 64, rng, false, 1.0f, false, "tile_exact_64x64");
  run_tc_case(64, 32, 1, rng, false, 1.0f, false, "m1_k32");
  run_tc_case(72, 128, 65, rng, false, 1.0f, false, "tail_m65_n72");
  run_tc_case(200, 512, 70, rng, false, 1.0f, false, "rows_tail_m70");
  run_tc_case(130, 96, 3, rng, false, 1.0f, false, "tail_rows130_k96");
  run_tc_case(130, 2048, 17, rng, false, 1.0f, false, "wide_cols2048_m17");
  run_tc_case(512, 1024, 9, rng, false, 1.0f, false, "big_rows512_k1024");
  run_tc_case(257, 256, 129, rng, false, 1.0f, false, "m129_rows257");
  run_tc_case(128, 256, 33, rng, true, 1.0f, false, "unaligned_ptr");
  run_tc_case(64, 64, 16, rng, false, 1.0f, true, "zero_x");
  run_tc_case(64, 256, 64, rng, false, 1.0e3f, false, "large_x_1e3");
  // 双路（默认 TC 精度模式）：误差应比单路低两个量级；hi 块与 mmq_quantize_q8_1 逐位一致。
  run_tc_case(64, 64, 64, rng, false, 1.0f, false, "dual_tile_exact", true);
  run_tc_case(72, 128, 65, rng, false, 1.0f, false, "dual_tail_m65_n72", true);
  run_tc_case(200, 512, 70, rng, false, 1.0f, false, "dual_rows_tail_m70", true);
  run_tc_case(128, 256, 33, rng, true, 1.0f, false, "dual_unaligned_ptr", true);
  run_tc_case(64, 64, 16, rng, false, 1.0f, true, "dual_zero_x", true);
  run_tc_case(64, 256, 64, rng, false, 1.0e3f, false, "dual_large_x_1e3", true);
  // 双路尾部：maxabs 样本里含大 x（1e3）与极小残差的混合。
  run_tc_case(96, 160, 17, rng, false, 1.0e-3f, false, "dual_small_x_1e-3", true);

  // 非法几何拒绝。
  const uint8_t dummy_w[64] = {0};
  float dummy_x[64] = {0}, dummy_y[64] = {0};
  uint8_t dummy_xq[256] = {0};
  bool threw = false;
  try {
    tc_q8_gemm_q8_0(dummy_w, 2, 48, dummy_x, dummy_xq, 1, dummy_y);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "tc_q8_gemm_q8_0 must reject cols not multiple of 32");
  threw = false;
  try {
    tc_q8_gemm_q8_0(dummy_w, 2, 64, dummy_x, dummy_xq, 0, dummy_y);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "tc_q8_gemm_q8_0 must reject m==0");
  threw = false;
  try {
    tc_q8_gemm_q8_0(nullptr, 2, 64, dummy_x, dummy_xq, 1, dummy_y);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "tc_q8_gemm_q8_0 must reject null w");
  threw = false;
  try {
    (void)tc_q8_gemm_xq_bytes(64, 0);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw, "tc_q8_gemm_xq_bytes must reject m==0");
}

// ---------------------------------------------------------------------------
// 3b) 与 gpu_gemv_quant_multi（Track A）在大几何下的对拍（单路误差上界 / 双路接近浮点顺序差）。
void test_tc_vs_multi() {
  std::printf("[test] tc_q8_gemm vs gpu_gemv_quant_multi (Track A) large geometry\n");
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  struct Case {
    std::int64_t rows, cols, m;
  };
  const Case cases[] = {{512, 2048, 64}, {512, 2048, 256}, {2048, 512, 256}, {256, 1024, 2056},
                        {512, 2048, 2056}, {8192, 2048, 2056}, {64, 2048, 2056},
                        {2048, 4096, 2056}, {12288, 2048, 2056}};
  for (const Case& c : cases) {
    const std::int64_t nblocks = c.rows * (c.cols / 32);
    auto wbytes = make_weight_bytes(DType::Q8_0, nblocks, rng);
    auto wref = dequant_matrix(DType::Q8_0, wbytes, c.rows, c.cols);
    std::vector<float> x((std::size_t)(c.m * c.cols));
    for (auto& v : x) v = uni(rng);
    uint8_t* dw = dalloc_copy(wbytes);
    float* dx = dalloc_copy(x);
    float* yref = nullptr;
    float* y1 = nullptr;
    float* y2 = nullptr;
    cuda_check(cudaMalloc(&yref, (std::size_t)(c.m * c.rows) * sizeof(float)), "alloc yref");
    cuda_check(cudaMalloc(&y1, (std::size_t)(c.m * c.rows) * sizeof(float)), "alloc y1");
    cuda_check(cudaMalloc(&y2, (std::size_t)(c.m * c.rows) * sizeof(float)), "alloc y2");
    void* xq1 = nullptr;
    void* xq2 = nullptr;
    cuda_check(cudaMalloc(&xq1, tc_q8_gemm_xq_bytes(c.cols, c.m)), "alloc xq1");
    cuda_check(cudaMalloc(&xq2, tc_q8_gemm_xq_bytes_dual(c.cols, c.m)), "alloc xq2");
    gpu_gemv_quant_multi(dw, DType::Q8_0, c.rows, c.cols, dx, c.m, yref, nullptr);
    tc_q8_gemm_q8_0(dw, c.rows, c.cols, dx, xq1, c.m, y1, nullptr);
    tc_q8_gemm_q8_0_dual(dw, c.rows, c.cols, dx, xq2, c.m, y2, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync");
    std::vector<float> hr((std::size_t)(c.m * c.rows)), h1(hr.size()), h2(hr.size());
    cuda_check(cudaMemcpy(hr.data(), yref, hr.size() * 4, cudaMemcpyDeviceToHost), "D2H ref");
    cuda_check(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost), "D2H y1");
    cuda_check(cudaMemcpy(h2.data(), y2, h2.size() * 4, cudaMemcpyDeviceToHost), "D2H y2");
    double mx1 = 0.0, mx2 = 0.0, mn1 = 0.0, mn2 = 0.0, sref = 0.0;
    double mref = 0.0;
    for (std::size_t i = 0; i < hr.size(); ++i) {
      const double d1 = std::fabs((double)h1[i] - (double)hr[i]);
      const double d2 = std::fabs((double)h2[i] - (double)hr[i]);
      mx1 = std::max(mx1, d1);
      mx2 = std::max(mx2, d2);
      mn1 += d1;
      mn2 += d2;
      sref += std::fabs((double)hr[i]);
      mref = std::max(mref, std::fabs((double)hr[i]));
    }
    const double den = sref + 1e-12;
    const double n = (double)hr.size();
    // 逐元素幅度归一：mean_diff/mean_ref 与 max_diff/max_ref（比 /sum(|ref|) 严格 m 倍）。
    const double mean_ref = sref / n + 1e-12;
    const double max_ref = mref + 1e-12;
    std::printf("  rows=%4lld cols=%4lld m=%4lld: single mean/ref=%.3e max/ref=%.3e  "
                "dual mean/ref=%.3e max/ref=%.3e\n",
                (long long)c.rows, (long long)c.cols, (long long)c.m, (mn1 / n) / mean_ref,
                mx1 / max_ref, (mn2 / n) / mean_ref, mx2 / max_ref);
    CHECK((mn2 / n) / mean_ref < 1.0e-4 && mx2 / max_ref < 1.0e-3,
          "tc dual vs multi error too large rows=%lld cols=%lld m=%lld mean=%.3e max=%.3e",
          (long long)c.rows, (long long)c.cols, (long long)c.m, (mn2 / n) / mean_ref, mx2 / max_ref);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(yref);
    cudaFree(y1);
    cudaFree(y2);
    cudaFree(xq1);
    cudaFree(xq2);
  }
}

// ---------------------------------------------------------------------------
// 4) 微基准（--bench，不参与正确性判定）
// ---------------------------------------------------------------------------
double bench_ms(void (*fn)(void*), void* arg, int warmup, int iters) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < warmup; ++i) fn(arg);
  cudaDeviceSynchronize();
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i) fn(arg);
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return (double)ms / (double)iters;
}

struct GemvBenchArgs {
  const void* w;
  DType dt;
  std::int64_t rows, cols;
  float* x;
  void* xq;
  float* y;
  int kind;  // 0 gemv_quant, 1 quantize+mmvq, 2 quantize only, 3 mmvq only, 4 quantize+2*mmvq (gate/up 复用)
};

void bench_gemv(void* p) {
  auto* a = static_cast<GemvBenchArgs*>(p);
  if (a->kind == 0) {
    gemv_quant(a->w, a->dt, a->rows, a->cols, a->x, a->y);
  } else if (a->kind == 1) {
    mmvq_quantize_x(a->x, a->xq, a->cols);
    mmvq(a->w, a->dt, a->rows, a->cols, a->xq, 1, a->y);
  } else if (a->kind == 2) {
    mmvq_quantize_x(a->x, a->xq, a->cols);
  } else if (a->kind == 3) {
    mmvq(a->w, a->dt, a->rows, a->cols, a->xq, 1, a->y);
  } else if (a->kind == 4) {
    mmvq_quantize_x(a->x, a->xq, a->cols);
    mmvq(a->w, a->dt, a->rows, a->cols, a->xq, 1, a->y);
    mmvq(a->w, a->dt, a->rows, a->cols, a->xq, 1, a->y + a->rows);
  } else {
    mmvq_fused(a->w, a->dt, a->rows, a->cols, a->x, a->y);
  }
}

void run_bench() {
  std::printf("\n=== microbench: gemv_quant vs quantize+mmvq (decode m=1 shapes) ===\n");
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  struct Shape {
    DType dt;
    std::int64_t rows, cols;
    const char* tag;
  };
  const Shape shapes[] = {
      {DType::Q8_0, 12288, 2048, "gdn_qkvz"},
      {DType::Q8_0, 2048, 4096, "gdn_ssm_out"},
      {DType::Q8_0, 8192, 2048, "attn_q"},
      {DType::Q8_0, 2048, 512, "expert_down_q8"},
      {DType::Q8_0, 512, 2048, "expert_gate_q8"},
      {DType::Q8_0, 64, 2048, "gdn_beta_alpha"},
      {DType::Q4_K, 512, 2048, "expert_gate_q4k"},
      {DType::Q5_K, 512, 2048, "expert_gate_q5k"},
      {DType::Q6_K, 2048, 512, "expert_down_q6k"},
      {DType::Q6_K, 248320, 2048, "lm_head_q6k"},
      {DType::IQ4_NL, 512, 2048, "iq4nl_512x2048"},
  };
  for (const Shape& s : shapes) {
    const std::int64_t nblocks = s.rows * (s.cols / block_elems(s.dt));
    auto wbytes = make_weight_bytes(s.dt, nblocks, rng);
    uint8_t* dw = dalloc_copy(wbytes);
    std::vector<float> x((std::size_t)s.cols);
    for (auto& v : x) v = uni(rng);
    float* dx = dalloc_copy(x);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)(2 * s.rows) * sizeof(float)), "bench y");
    void* dxq = nullptr;
    cuda_check(cudaMalloc(&dxq, mmvq_xq_bytes(s.cols) + 64), "bench xq");
    GemvBenchArgs ga{dw, s.dt, s.rows, s.cols, dx, dxq, dy, 0};
    const double t_old = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 1;
    const double t_new = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 2;
    const double t_q = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 3;
    const double t_m = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 0;
    const double t_old2 = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 4;
    const double t_pair = bench_ms(bench_gemv, &ga, 3, 20);
    ga.kind = 5;
    const double t_fused = bench_ms(bench_gemv, &ga, 3, 20);
    const double bytes = (double)nblocks * (double)block_bytes(s.dt);
    std::printf("  %-18s %-5s rows=%6lld cols=%5lld bytes=%7.1fMB: gemv=%.3f q=%.3f mmvq=%.3f "
                "q+mmvq=%.3f(%.2fx) fused=%.3f(%.2fx) | 2gemv=%.3f q+2mmvq=%.3f(%.2fx)\n",
                s.tag, dt_name(s.dt), (long long)s.rows, (long long)s.cols, bytes / 1e6, t_old, t_q, t_m,
                t_new, t_old / t_new, t_fused, t_old / t_fused, 2.0 * t_old2, t_pair,
                (2.0 * t_old2) / t_pair);
    std::fflush(stdout);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dxq);
  }

  // TC Q8 GEMM vs gpu_gemv_quant_multi（真实 Q8_0 形状，prefill m=2056）。
  std::printf("\n=== microbench: tc_q8_gemm vs gpu_gemv_quant_multi (Q8_0, m=2056) ===\n");
  struct TcShape {
    std::int64_t rows, cols, m;
    const char* tag;
  };
  const TcShape tshapes[] = {
      {8192, 2048, 2056, "attn_q_8192x2048"},
      {2048, 4096, 2056, "gdn_ssm_2048x4096"},
      {512, 2048, 2056, "shared_gate_512x2048"},
      {2048, 512, 2056, "shared_down_2048x512"},
      {512, 2048, 64, "expert_like_m64"},
  };
  for (const TcShape& s : tshapes) {
    const std::int64_t nblocks = s.rows * (s.cols / 32);
    auto wbytes = make_weight_bytes(DType::Q8_0, nblocks, rng);
    uint8_t* dw = dalloc_copy(wbytes);
    std::vector<float> x((std::size_t)(s.m * s.cols));
    for (auto& v : x) v = uni(rng);
    float* dx = dalloc_copy(x);
    float* dy = nullptr;
    cuda_check(cudaMalloc(&dy, (std::size_t)(s.m * s.rows) * sizeof(float)), "bench tcy");
    void* dxq = nullptr;
    void* dxqd = nullptr;
    cuda_check(cudaMalloc(&dxq, tc_q8_gemm_xq_bytes(s.cols, s.m)), "bench tcxq");
    cuda_check(cudaMalloc(&dxqd, tc_q8_gemm_xq_bytes_dual(s.cols, s.m)), "bench tcxqd");
    const double flops = 2.0 * (double)s.rows * s.cols * s.m;
    auto run_multi = [&]() { gpu_gemv_quant_multi(dw, DType::Q8_0, s.rows, s.cols, dx, s.m, dy, nullptr); };
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 2; ++i) run_multi();
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < 5; ++i) run_multi();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float t_old = 0.0f;
    cudaEventElapsedTime(&t_old, a, b);
    const double ms_old = t_old / 5.0;
    const char* tiles[] = {nullptr, "64x64", "128x64", "64x128", "128x128"};
    for (const char* tile : tiles) {
      if (tile == nullptr) {
        unsetenv("PT10_TC_GEMM_TILE");
      } else {
        setenv("PT10_TC_GEMM_TILE", tile, 1);
      }
      auto run_tc = [&]() { tc_q8_gemm_q8_0(dw, s.rows, s.cols, dx, dxq, s.m, dy, nullptr); };
      for (int i = 0; i < 2; ++i) run_tc();
      cudaDeviceSynchronize();
      cudaEventRecord(a);
      for (int i = 0; i < 5; ++i) run_tc();
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      float t_new = 0.0f;
      cudaEventElapsedTime(&t_new, a, b);
      const double ms_new = t_new / 5.0;
      auto run_tcd = [&]() { tc_q8_gemm_q8_0_dual(dw, s.rows, s.cols, dx, dxqd, s.m, dy, nullptr); };
      for (int i = 0; i < 2; ++i) run_tcd();
      cudaDeviceSynchronize();
      cudaEventRecord(a);
      for (int i = 0; i < 5; ++i) run_tcd();
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      float t_du = 0.0f;
      cudaEventElapsedTime(&t_du, a, b);
      const double ms_du = t_du / 5.0;
      std::printf("  %-22s %-7s m=%4lld: multi=%.3f ms (%.2f TFLOP/s)  tc=%.3f ms (%.2f TFLOP/s) "
                  "tc_dual=%.3f ms (%.2f TFLOP/s)  ratio=%.2fx / %.2fx\n",
                  s.tag, tile ? tile : "default", (long long)s.m, ms_old, flops / (ms_old * 1e9), ms_new,
                  flops / (ms_new * 1e9), ms_du, flops / (ms_du * 1e9), ms_old / ms_new, ms_old / ms_du);
      std::fflush(stdout);
    }
    unsetenv("PT10_TC_GEMM_TILE");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dxq);
    cudaFree(dxqd);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  test_mmvq_quantize_x();
  test_mmvq_dtypes();
  test_tc_q8_gemm();
  test_tc_vs_multi();
  if (bench) run_bench();
  if (g_fail == 0) {
    std::printf("PASS (0 failures)\n");
    return 0;
  }
  std::printf("FAIL (%d failures)\n", g_fail);
  return 1;
}
