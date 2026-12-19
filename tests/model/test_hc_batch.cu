// SPDX-License-Identifier: Apache-2.0
// tests/model/test_hc_batch.cu — M11-3：HC 批处理融合内核 vs 逐 token 单 token 参考逐位对拍。
//
// 对拍对象：prefill::hc_read_batch（xn → 融合 lo+inject → 融合 gate+mixed）与
// kernels::gpu_hc_read_with_scratch（旧单 token 路径，逐 token 调用），输出 mixed / xn /
// lo / inject_out / lo 写入 lo 缓冲逐字节比较（memcmp 级别：浮点位型完全相同）。
// 覆盖：真实几何（streams=4 hidden=2048 lowrank=256）、ntok 边界（1/3/7/8/9/16/17）、
// 非对齐 width（%4 != 0）、非 256 倍数 hidden/lowrank、lowrank>256 与 streams>4 的回退路径、
// inject 缺省分支、hc_write_batch vs gpu_hc_write。
//
// 运行：pt10_test_hc_batch（需要可用 CUDA 设备；不可用时退出 77 = SKIP）。
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gpu_ops.hpp"
#include "gpu_prefill_batch.hpp"
#include "pt10/types.hpp"

namespace {

using pt10::Error;

void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  float next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    const std::uint64_t v = s * 2685821657736338717ull;
    const float f = static_cast<float>((v >> 40) & 0xffffff) / static_cast<float>(0x800000);
    return f - 1.0f;  // [-1, 1)
  }
};

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b, std::size_t n,
               const char* tag, const char* name) {
  if (a.size() < n || b.size() < n) {
    std::printf("  [%s] %s: size mismatch a=%zu b=%zu n=%zu\n", tag, name, a.size(), b.size(), n);
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t xa = 0, xb = 0;
    std::memcpy(&xa, &a[i], 4);
    std::memcpy(&xb, &b[i], 4);
    if (xa != xb) {
      std::printf("  [%s] %s: first diff at %zu got=%.9g (0x%08x) ref=%.9g (0x%08x)\n", tag, name,
                  i, a[i], xa, b[i], xb);
      return false;
    }
  }
  return true;
}

struct Case {
  const char* tag;
  long long streams;
  long long hidden;
  long long lowrank;
  long long ntok;
  bool with_inject;
};

// 返回 true = 通过。
bool run_case(const Case& c) {
  const long long streams = c.streams;
  const long long hidden = c.hidden;
  const long long lowrank = c.lowrank;
  const long long ntok = c.ntok;
  const long long width = streams * hidden;
  const float offset = 1.0f;
  const float eps = 1e-5f;
  Rng rng(0x1234567ull + static_cast<std::uint64_t>(width * 131 + lowrank * 17 + ntok));

  // host 数据：stack [ntok, width]、norm [width]、up [width, lowrank]、
  // down [lowrank+streams, width]（inject_rows = down + lowrank*width）、inject_out 输出。
  std::vector<float> h_stack(static_cast<std::size_t>(ntok * width));
  for (float& v : h_stack) v = rng.next();
  std::vector<float> h_norm(static_cast<std::size_t>(width));
  for (float& v : h_norm) v = rng.next();
  std::vector<float> h_up(static_cast<std::size_t>(width * lowrank));
  for (float& v : h_up) v = rng.next();
  const long long down_rows = lowrank + (c.with_inject ? streams : 0);
  std::vector<float> h_down(static_cast<std::size_t>(down_rows * width));
  for (float& v : h_down) v = rng.next();

  float* d_stack = nullptr;
  float* d_norm = nullptr;
  float* d_up = nullptr;
  float* d_down = nullptr;
  float** d_stacks = nullptr;
  ck(cudaMalloc(&d_stack, h_stack.size() * sizeof(float)), "malloc stack");
  ck(cudaMalloc(&d_norm, h_norm.size() * sizeof(float)), "malloc norm");
  ck(cudaMalloc(&d_up, h_up.size() * sizeof(float)), "malloc up");
  ck(cudaMalloc(&d_down, h_down.size() * sizeof(float)), "malloc down");
  ck(cudaMalloc(&d_stacks, static_cast<std::size_t>(ntok) * sizeof(float*)), "malloc stacks");
  ck(cudaMemcpy(d_stack, h_stack.data(), h_stack.size() * sizeof(float), cudaMemcpyHostToDevice),
     "copy stack");
  ck(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(float), cudaMemcpyHostToDevice),
     "copy norm");
  ck(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(float), cudaMemcpyHostToDevice), "copy up");
  ck(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(float), cudaMemcpyHostToDevice),
     "copy down");
  std::vector<float*> h_stacks(static_cast<std::size_t>(ntok));
  for (long long t = 0; t < ntok; ++t) h_stacks[t] = d_stack + t * width;
  ck(cudaMemcpy(d_stacks, h_stacks.data(), static_cast<std::size_t>(ntok) * sizeof(float*),
                cudaMemcpyHostToDevice),
     "copy stacks");

  const float* d_inj = c.with_inject ? (d_down + lowrank * width) : nullptr;

  // ---- 批处理路径（被测）----
  const std::size_t sz_mixed = static_cast<std::size_t>(ntok * hidden);
  const std::size_t sz_xn = static_cast<std::size_t>(ntok * width);
  const std::size_t sz_lo = static_cast<std::size_t>(ntok * lowrank);
  const std::size_t sz_inj = static_cast<std::size_t>(ntok * streams);
  float *d_mixed = nullptr, *d_xn = nullptr, *d_lo = nullptr, *d_inject = nullptr;
  ck(cudaMalloc(&d_mixed, sz_mixed * sizeof(float)), "malloc mixed");
  ck(cudaMalloc(&d_xn, sz_xn * sizeof(float)), "malloc xn");
  ck(cudaMalloc(&d_lo, sz_lo * sizeof(float)), "malloc lo");
  ck(cudaMalloc(&d_inject, sz_inj * sizeof(float)), "malloc inject");
  // 哨兵：inject 未启用时不能被写。
  {
    std::vector<float> fill(sz_inj, 123.25f);
    ck(cudaMemcpy(d_inject, fill.data(), sz_inj * sizeof(float), cudaMemcpyHostToDevice),
       "fill inject");
  }
  pt10::model::prefill::hc_read_batch(d_stacks, d_norm, d_up, d_down, d_inj, streams, hidden,
                                      lowrank, offset, eps, ntok, d_mixed, d_xn, d_lo, d_inject,
                                      nullptr);
  ck(cudaDeviceSynchronize(), "sync batch");

  std::vector<float> g_mixed(sz_mixed), g_xn(sz_xn), g_lo(sz_lo), g_inject(sz_inj);
  ck(cudaMemcpy(g_mixed.data(), d_mixed, sz_mixed * sizeof(float), cudaMemcpyDeviceToHost),
     "copy mixed");
  ck(cudaMemcpy(g_xn.data(), d_xn, sz_xn * sizeof(float), cudaMemcpyDeviceToHost), "copy xn");
  ck(cudaMemcpy(g_lo.data(), d_lo, sz_lo * sizeof(float), cudaMemcpyDeviceToHost), "copy lo");
  ck(cudaMemcpy(g_inject.data(), d_inject, sz_inj * sizeof(float), cudaMemcpyDeviceToHost),
     "copy inject");

  // ---- 逐 token 参考路径（旧 gpu_hc_read_with_scratch）----
  float *d_r_mixed = nullptr, *d_r_xn = nullptr, *d_r_lo = nullptr, *d_r_gate = nullptr,
        *d_r_inject = nullptr;
  ck(cudaMalloc(&d_r_mixed, static_cast<std::size_t>(hidden) * sizeof(float)), "malloc r mixed");
  ck(cudaMalloc(&d_r_xn, static_cast<std::size_t>(width) * sizeof(float)), "malloc r xn");
  ck(cudaMalloc(&d_r_lo, static_cast<std::size_t>(lowrank) * sizeof(float)), "malloc r lo");
  ck(cudaMalloc(&d_r_gate, static_cast<std::size_t>(width) * sizeof(float)), "malloc r gate");
  ck(cudaMalloc(&d_r_inject, static_cast<std::size_t>(streams) * sizeof(float)), "malloc r inject");
  std::vector<float> r_mixed(sz_mixed), r_xn(sz_xn), r_lo(sz_lo), r_inject(sz_inj, 123.25f);
  for (long long t = 0; t < ntok; ++t) {
    pt10::kernels::gpu_hc_read_with_scratch(h_stacks[t], d_norm, d_up, d_down, d_inj, streams, hidden,
                                      lowrank, offset, eps, d_r_mixed, d_r_xn, d_r_lo, d_r_gate,
                                      c.with_inject ? d_r_inject : nullptr, nullptr);
    ck(cudaMemcpy(r_mixed.data() + t * hidden, d_r_mixed,
                  static_cast<std::size_t>(hidden) * sizeof(float), cudaMemcpyDeviceToHost),
       "copy r mixed");
    ck(cudaMemcpy(r_xn.data() + t * width, d_r_xn,
                  static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToHost),
       "copy r xn");
    ck(cudaMemcpy(r_lo.data() + t * lowrank, d_r_lo,
                  static_cast<std::size_t>(lowrank) * sizeof(float), cudaMemcpyDeviceToHost),
       "copy r lo");
    if (c.with_inject) {
      ck(cudaMemcpy(r_inject.data() + t * streams, d_r_inject,
                    static_cast<std::size_t>(streams) * sizeof(float), cudaMemcpyDeviceToHost),
         "copy r inject");
    }
  }
  ck(cudaDeviceSynchronize(), "sync ref");
  bool ok = true;
  ok = bit_equal(g_mixed, r_mixed, sz_mixed, c.tag, "mixed") && ok;
  ok = bit_equal(g_xn, r_xn, sz_xn, c.tag, "xn") && ok;
  ok = bit_equal(g_lo, r_lo, sz_lo, c.tag, "lo") && ok;
  if (c.with_inject) {
    ok = bit_equal(g_inject, r_inject, sz_inj, c.tag, "inject") && ok;
  } else {
    std::vector<float> sentinel(sz_inj, 123.25f);
    ok = bit_equal(g_inject, sentinel, sz_inj, c.tag, "inject-untouched") && ok;
  }

  // ---- hc_write_batch vs 逐 token gpu_hc_write ----
  {
    std::vector<float> h_y(static_cast<std::size_t>(ntok * hidden));
    for (float& v : h_y) v = rng.next();
    std::vector<float> h_injw(static_cast<std::size_t>(ntok * streams));
    for (float& v : h_injw) v = rng.next();
    float *d_y = nullptr, *d_injw = nullptr;
    ck(cudaMalloc(&d_y, h_y.size() * sizeof(float)), "malloc y");
    ck(cudaMalloc(&d_injw, h_injw.size() * sizeof(float)), "malloc injw");
    ck(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice), "copy y");
    ck(cudaMemcpy(d_injw, h_injw.data(), h_injw.size() * sizeof(float), cudaMemcpyHostToDevice),
       "copy injw");
    // batch 写回：直接更新 h_stack 对应的 device 栈
    pt10::model::prefill::hc_write_batch(d_stacks, d_y, d_injw, streams, hidden, ntok, nullptr);
    ck(cudaDeviceSynchronize(), "sync write batch");
    std::vector<float> g_stack(static_cast<std::size_t>(ntok * width));
    ck(cudaMemcpy(g_stack.data(), d_stack, g_stack.size() * sizeof(float), cudaMemcpyDeviceToHost),
       "copy stack after write");
    // 参考：逐 token gpu_hc_write 作用在原始 h_stack 的副本上
    std::vector<float> ref_stack = h_stack;
    float* d_row = nullptr;
    ck(cudaMalloc(&d_row, static_cast<std::size_t>(width) * sizeof(float)), "malloc row");
    for (long long t = 0; t < ntok; ++t) {
      ck(cudaMemcpy(d_row, h_stack.data() + t * width,
                    static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyHostToDevice),
         "copy row");
      pt10::kernels::gpu_hc_write(d_row, d_y + t * hidden, d_injw + t * streams, streams, hidden, nullptr);
      ck(cudaMemcpy(ref_stack.data() + t * width, d_row,
                    static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToHost),
         "copy row back");
    }
    ok = bit_equal(g_stack, ref_stack, static_cast<std::size_t>(ntok * width), c.tag, "write") && ok;
    ck(cudaFree(d_row), "free row");
    ck(cudaFree(d_y), "free y");
    ck(cudaFree(d_injw), "free injw");
  }

  ck(cudaFree(d_stack), "free stack");
  ck(cudaFree(d_norm), "free norm");
  ck(cudaFree(d_up), "free up");
  ck(cudaFree(d_down), "free down");
  ck(cudaFree(d_stacks), "free stacks");
  ck(cudaFree(d_mixed), "free mixed");
  ck(cudaFree(d_xn), "free xn");
  ck(cudaFree(d_lo), "free lo");
  ck(cudaFree(d_inject), "free inject");
  ck(cudaFree(d_r_mixed), "free r mixed");
  ck(cudaFree(d_r_xn), "free r xn");
  ck(cudaFree(d_r_lo), "free r lo");
  ck(cudaFree(d_r_gate), "free r gate");
  ck(cudaFree(d_r_inject), "free r inject");
  std::printf("[hc-batch] %-34s %s\n", c.tag, ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  int devs = 0;
  cudaError_t e = cudaGetDeviceCount(&devs);
  if (e != cudaSuccess || devs <= 0) {
    std::printf("[hc-batch] no CUDA device: SKIP\n");
    return 77;
  }
  const Case cases[] = {
      {"realgeo_s4_h2048_lr256_n17", 4, 2048, 256, 17, true},
      {"realgeo_s4_h2048_lr256_n1", 4, 2048, 256, 1, true},
      {"realgeo_s4_h2048_lr256_n8", 4, 2048, 256, 8, true},
      {"realgeo_s4_h2048_lr256_n9", 4, 2048, 256, 9, true},
      {"s4_h2048_lr256_n16_noinj", 4, 2048, 256, 16, false},
      {"s4_h48_lr256_n5", 4, 48, 256, 5, true},
      {"s3_h5_lr17_n7_unaligned", 3, 5, 17, 7, true},
      {"s2_h33_lr128_n9", 2, 33, 128, 9, true},
      {"s1_h64_lr256_n3", 1, 64, 256, 3, true},
      {"s3_h17_lr255_n11", 3, 17, 255, 11, true},
      {"s4_h64_lr256_n70_chunks", 4, 64, 256, 70, true},
      {"s2_h33_lr128_n70_chunks", 2, 33, 128, 70, true},
      {"s4_h64_lr300_n5_fallback", 4, 64, 300, 5, true},
      {"s5_h32_lr256_n4_fallback", 5, 32, 256, 4, true},
      {"s4_h7_lr1_n1_min", 4, 7, 1, 1, true},
  };
  bool all = true;
  for (const Case& c : cases) all = run_case(c) && all;
  std::printf("[hc-batch] %s\n", all ? "ALL PASS" : "FAILED");
  return all ? 0 : 1;
}
