// SPDX-License-Identifier: Apache-2.0
// tests/kernels/test_full_attn_batch.cu — M10-2（T-56）批量稠密 FullAttention 逐位对拍。
//
// 对拍基准：同一批输入逐 token 调用旧 kernels::gpu_full_attn（dmask=nullptr），
// 与 NEW kernels::gpu_full_attn_batch_dense 一次批量 launch 的 y 输出逐位比较
// （每个 float 按 bit 比较：bit_diff 必须为 0、max_abs 必须为 0.0）。
//
// 覆盖：
//   - ntok = 0, 1, 2, 3, 7, 8, 9, 10, 12, 16, 24, 32, 64；pos_base = 0 / 20 / 30 / 40 /
//     50 / 100 / 2040；n_pos 小（generic n_pos<=8）→ 混合（前缀 generic + 尾部 fast）→
//     全部 fast → 长 n_pos 2041..2048。
//   - 几何：16/2/256（真实）、8/2/128、4/4/64、12/3/100（VEC1 nonfull）、2/1/132
//     （VEC2 nonfull）、4/2/6（hd%4!=0 全 generic）。
//   - stride：紧邻、q/gate/y/kv 非默认 padding、q 基址 4B 未对齐（全 generic）、
//     kv_stride 非 4 倍数（float4 对齐回退）。
//   - gate 幅度普通与饱和（±12）；自定义非默认 stream。
//   - 越界/未写区域：y 输出行的 padding 段必须保持调用前哨兵值（不越界写）。
//   - 错误行为：新旧 API 非法几何均抛 pt10::Error::InvalidArgument；新 API 额外校验
//     stride/ntok/head_dim>256；ntok=0 为空操作。
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "full_attn_batch.hpp"
#include "gpu_ops.hpp"
#include "pt10/types.hpp"

using namespace pt10;
using namespace pt10::kernels;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                             \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                               \
      std::printf(__VA_ARGS__);                                                      \
      std::printf("\n");                                                             \
      ++g_fail;                                                                      \
    }                                                                                \
  } while (0)

void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::printf("CUDA error %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

// 确定性均匀分布 [-amp, amp)，避免 std::uniform_real_distribution 跨实现差异。
void fill_uniform(std::vector<float>& v, std::uint32_t seed, float amp) {
  std::uint32_t x = seed ? seed : 1u;
  for (float& f : v) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    f = (((float)(x & 0xffffffu) / 8388608.0f) - 1.0f) * amp;
  }
}

constexpr float kSentinel = 12345.0f;

std::uint32_t fbits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

struct Case {
  const char* name;
  long long ntok;
  std::uint32_t pos_base;
  long long n_heads;
  long long n_kv_heads;
  long long head_dim;
  long long q_pad = 0;
  long long gate_pad = 0;
  long long y_pad = 0;
  long long kv_pad = 0;
  bool misalign_q = false;
  float gate_amp = 2.0f;
  bool use_stream = false;
};

void run_case(const Case& c) {
  const long long q_dim = c.n_heads * c.head_dim;
  const long long kv_dim = c.n_kv_heads * c.head_dim;
  const long long q_stride = q_dim + c.q_pad;
  const long long gate_stride = q_dim + c.gate_pad;
  const long long y_stride = q_dim + c.y_pad;
  const long long kv_stride = kv_dim + c.kv_pad;
  const long long n_pos_max = (long long)c.pos_base + c.ntok;
  const long long kv_rows = n_pos_max > 0 ? n_pos_max : 1;
  const long long q_elems = c.ntok * q_stride;
  const long long y_elems = c.ntok * y_stride;

  const std::size_t q_off = c.misalign_q ? 1u : 0u;  // 4B 偏移 → 非 16B 对齐
  const std::size_t q_alloc_elems = q_off + (std::size_t)(q_elems > 0 ? q_elems : 1) + 1u;

  std::vector<float> hq_alloc(q_alloc_elems, 0.0f);
  if (q_elems > 0) {
    std::vector<float> hq((std::size_t)q_elems);
    fill_uniform(hq, 0x1234567u + (std::uint32_t)c.ntok + c.pos_base, 1.0f);
    std::memcpy(hq_alloc.data() + q_off, hq.data(), hq.size() * sizeof(float));
  }

  std::vector<float> hg((std::size_t)(c.ntok * gate_stride + 1));
  fill_uniform(hg, 0x89abcdefu + (std::uint32_t)c.ntok, c.gate_amp);

  std::vector<float> hk_p((std::size_t)(kv_rows * kv_stride));
  std::vector<float> hv_p((std::size_t)(kv_rows * kv_stride));
  fill_uniform(hk_p, 0x5a5a5a5au + (std::uint32_t)c.ntok, 1.0f);
  fill_uniform(hv_p, 0x13579bdfu + (std::uint32_t)c.ntok, 1.0f);
  // 旧 API 只认紧邻布局：构造一份紧凑 keys/values（padded 时逐行抽取）。
  std::vector<float> hk_c((std::size_t)(kv_rows * kv_dim));
  std::vector<float> hv_c((std::size_t)(kv_rows * kv_dim));
  if (kv_stride == kv_dim) {
    hk_c = hk_p;
    hv_c = hv_p;
  } else {
    for (long long pos = 0; pos < kv_rows; ++pos) {
      std::memcpy(hk_c.data() + (std::size_t)(pos * kv_dim),
                  hk_p.data() + (std::size_t)(pos * kv_stride),
                  (std::size_t)kv_dim * sizeof(float));
      std::memcpy(hv_c.data() + (std::size_t)(pos * kv_dim),
                  hv_p.data() + (std::size_t)(pos * kv_stride),
                  (std::size_t)kv_dim * sizeof(float));
    }
  }

  std::vector<float> hy_loop((std::size_t)(y_elems > 0 ? y_elems : 1), kSentinel);
  std::vector<float> hy_batch((std::size_t)(y_elems > 0 ? y_elems : 1), kSentinel);

  float* dq_alloc = nullptr;
  float* dkeys_p = nullptr;
  float* dvalues_p = nullptr;
  float* dkeys_c = nullptr;
  float* dvalues_c = nullptr;
  float* dgates = nullptr;
  float* dys_batch = nullptr;
  float* dys_loop = nullptr;
  float* dout = nullptr;
  cuda_check(cudaMalloc(&dq_alloc, q_alloc_elems * sizeof(float)), "dq alloc");
  cuda_check(cudaMemset(dq_alloc, 0, q_alloc_elems * sizeof(float)), "dq memset");
  cuda_check(cudaMemcpy(dq_alloc, hq_alloc.data(), hq_alloc.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "dq H2D");
  cuda_check(cudaMalloc(&dkeys_p, hk_p.size() * sizeof(float)), "dkeys_p");
  cuda_check(cudaMemcpy(dkeys_p, hk_p.data(), hk_p.size() * sizeof(float), cudaMemcpyHostToDevice),
             "dkeys_p H2D");
  cuda_check(cudaMalloc(&dvalues_p, hv_p.size() * sizeof(float)), "dvalues_p");
  cuda_check(cudaMemcpy(dvalues_p, hv_p.data(), hv_p.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "dvalues_p H2D");
  cuda_check(cudaMalloc(&dkeys_c, hk_c.size() * sizeof(float)), "dkeys_c");
  cuda_check(cudaMemcpy(dkeys_c, hk_c.data(), hk_c.size() * sizeof(float), cudaMemcpyHostToDevice),
             "dkeys_c H2D");
  cuda_check(cudaMalloc(&dvalues_c, hv_c.size() * sizeof(float)), "dvalues_c");
  cuda_check(cudaMemcpy(dvalues_c, hv_c.data(), hv_c.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "dvalues_c H2D");
  cuda_check(cudaMalloc(&dgates, hg.size() * sizeof(float)), "dgates");
  cuda_check(cudaMemcpy(dgates, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice),
             "dgates H2D");
  cuda_check(cudaMalloc(&dys_batch, hy_batch.size() * sizeof(float)), "dys_batch");
  cuda_check(cudaMemcpy(dys_batch, hy_batch.data(), hy_batch.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "dys_batch H2D");
  cuda_check(cudaMalloc(&dys_loop, hy_loop.size() * sizeof(float)), "dys_loop");
  cuda_check(cudaMemcpy(dys_loop, hy_loop.data(), hy_loop.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "dys_loop H2D");
  cuda_check(cudaMalloc(&dout, (std::size_t)q_dim * sizeof(float)), "dout");

  const float* dq = dq_alloc + q_off;
  cudaStream_t stream = nullptr;
  if (c.use_stream) {
    cuda_check(cudaStreamCreate(&stream), "stream create");
  }

  // 旧路径：逐 token 调用 gpu_full_attn（dmask=nullptr），得到基准 y_loop。
  for (long long t = 0; t < c.ntok; ++t) {
    const std::uint32_t n_pos = c.pos_base + (std::uint32_t)t + 1u;
    gpu_full_attn(dq + t * q_stride, dkeys_c, dvalues_c, (std::int64_t)n_pos,
                  (std::int64_t)c.n_heads, (std::int64_t)c.n_kv_heads,
                  (std::int64_t)c.head_dim, dout, dgates + t * gate_stride,
                  dys_loop + t * y_stride, nullptr, nullptr);
  }

  // 新路径：一次批量 launch（使用 padded keys/values 行距与 token stride）。
  bool batch_threw = false;
  try {
    gpu_full_attn_batch_dense(dq, (std::int64_t)q_stride, dkeys_p, dvalues_p,
                              (std::int64_t)kv_stride, (std::int64_t)c.n_heads,
                              (std::int64_t)c.n_kv_heads, (std::int64_t)c.head_dim, dgates,
                              (std::int64_t)gate_stride, dys_batch, (std::int64_t)y_stride,
                              (std::int64_t)c.ntok, c.pos_base, stream);
  } catch (const Error& e) {
    batch_threw = true;
    std::printf("  UNEXPECTED THROW %s: %s\n", c.name, e.what());
  }
  CHECK(!batch_threw, "%s: batch call threw", c.name);
  cuda_check(cudaDeviceSynchronize(), "sync case");
  if (stream != nullptr) cuda_check(cudaStreamDestroy(stream), "stream destroy");

  if (y_elems > 0) {
    cuda_check(cudaMemcpy(hy_batch.data(), dys_batch, hy_batch.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H batch y");
    cuda_check(cudaMemcpy(hy_loop.data(), dys_loop, hy_loop.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H loop y");
  } else {
    // ntok=0：整块 ys 必须保持哨兵（未写）。
    cuda_check(cudaMemcpy(hy_batch.data(), dys_batch, hy_batch.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H empty batch y");
  }

  long long bit_diff = 0;
  long long nonfinite = 0;
  double max_abs = 0.0;
  long long pad_bad = 0;
  long long n_vals = 0;
  for (long long t = 0; t < c.ntok; ++t) {
    for (long long i = 0; i < q_dim; ++i) {
      const std::size_t idx = (std::size_t)(t * y_stride + i);
      const float a = hy_batch[idx];
      const float b = hy_loop[idx];
      ++n_vals;
      if (fbits(a) != fbits(b)) {
        ++bit_diff;
        const double d = std::fabs((double)a - (double)b);
        if (std::isfinite(d) && d > max_abs) max_abs = d;
      }
      if (!std::isfinite(a)) ++nonfinite;
    }
    for (long long i = q_dim; i < y_stride; ++i) {
      const std::size_t idx = (std::size_t)(t * y_stride + i);
      if (fbits(hy_batch[idx]) != fbits(kSentinel)) ++pad_bad;
    }
  }
  if (c.ntok == 0) {
    for (float v : hy_batch) {
      if (fbits(v) != fbits(kSentinel)) ++pad_bad;
    }
  }

  std::printf(
      "  %-46s ntok=%3lld pos=%4u geom=%2lld/%lld/%3lld stride=%4lld/%4lld/%4lld/%4lld "
      "bit_diff=%lld max_abs=%.3e nonfinite=%lld pad_bad=%lld\n",
      c.name, c.ntok, c.pos_base, c.n_heads, c.n_kv_heads, c.head_dim, q_stride, gate_stride,
      y_stride, kv_stride, bit_diff, max_abs, nonfinite, pad_bad);
  CHECK(bit_diff == 0 && max_abs == 0.0, "%s: y not bitwise identical (bit_diff=%lld max_abs=%.3e)",
        c.name, bit_diff, max_abs);
  CHECK(nonfinite == 0, "%s: nonfinite outputs=%lld", c.name, nonfinite);
  CHECK(pad_bad == 0, "%s: y padding/untouched sentinel violated (%lld floats)", c.name, pad_bad);
  if (c.ntok > 0) {
    CHECK(n_vals > 0, "%s: no outputs compared", c.name);
  }

  cuda_check(cudaFree(dq_alloc), "free");
  cuda_check(cudaFree(dkeys_p), "free");
  cuda_check(cudaFree(dvalues_p), "free");
  cuda_check(cudaFree(dkeys_c), "free");
  cuda_check(cudaFree(dvalues_c), "free");
  cuda_check(cudaFree(dgates), "free");
  cuda_check(cudaFree(dys_batch), "free");
  cuda_check(cudaFree(dys_loop), "free");
  cuda_check(cudaFree(dout), "free");
}

template <typename Fn>
void expect_invalid_argument(const char* what, Fn fn) {
  bool threw = false;
  bool code_ok = false;
  try {
    fn();
  } catch (const Error& e) {
    threw = true;
    code_ok = (e.code() == Error::Code::InvalidArgument);
    if (!code_ok) std::printf("  wrong error code for %s: %s\n", what, e.what());
  } catch (...) {
    threw = true;
  }
  CHECK(threw, "%s: expected InvalidArgument throw", what);
  CHECK(code_ok, "%s: expected InvalidArgument code", what);
}

void test_errors() {
  std::printf("[test] error behavior (old API unchanged + new API validation)\n");
  float* p = nullptr;
  cuda_check(cudaMalloc(&p, 4096 * sizeof(float)), "err alloc");
  cuda_check(cudaMemset(p, 0, 4096 * sizeof(float)), "err memset");

  // 旧 API：非法几何行为保持不变（InvalidArgument）。
  expect_invalid_argument("old hd=512", [&] {
    gpu_full_attn(p, p, p, 16, 2, 1, 512, p, p, p, nullptr, nullptr);
  });
  expect_invalid_argument("old heads%kv!=0", [&] {
    gpu_full_attn(p, p, p, 16, 4, 3, 128, p, p, p, nullptr, nullptr);
  });
  expect_invalid_argument("old n_pos=0", [&] {
    gpu_full_attn(p, p, p, 0, 2, 1, 128, p, p, p, nullptr, nullptr);
  });

  // 新 API：几何/stride/ntok 校验。
  expect_invalid_argument("batch n_heads=0", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 0, 1, 128, p, 256, p, 256, 1, 0);
  });
  expect_invalid_argument("batch n_heads%kv!=0", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 4, 3, 128, p, 256, p, 256, 1, 0);
  });
  expect_invalid_argument("batch hd=300", [&] {
    gpu_full_attn_batch_dense(p, 300, p, p, 150, 1, 1, 300, p, 300, p, 300, 1, 0);
  });
  expect_invalid_argument("batch hd=512", [&] {
    gpu_full_attn_batch_dense(p, 512, p, p, 256, 1, 1, 512, p, 512, p, 512, 1, 0);
  });
  expect_invalid_argument("batch ntok=-1", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 2, 1, 128, p, 256, p, 256, -1, 0);
  });
  expect_invalid_argument("batch q_stride too small", [&] {
    gpu_full_attn_batch_dense(p, 255, p, p, 128, 2, 1, 128, p, 256, p, 256, 1, 0);
  });
  expect_invalid_argument("batch gate_stride too small", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 2, 1, 128, p, 128, p, 256, 1, 0);
  });
  expect_invalid_argument("batch y_stride too small", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 2, 1, 128, p, 256, p, 200, 1, 0);
  });
  expect_invalid_argument("batch kv_stride too small", [&] {
    gpu_full_attn_batch_dense(p, 256, p, p, 127, 2, 1, 128, p, 256, p, 256, 1, 0);
  });
  expect_invalid_argument("batch null q", [&] {
    gpu_full_attn_batch_dense(nullptr, 256, p, p, 128, 2, 1, 128, p, 256, p, 256, 1, 0);
  });
  // ntok=0 合法几何必须为空操作（不抛错）。
  bool threw = false;
  try {
    gpu_full_attn_batch_dense(p, 256, p, p, 128, 2, 1, 128, p, 256, p, 256, 0, 0);
  } catch (...) {
    threw = true;
  }
  CHECK(!threw, "batch ntok=0 must be a no-op");
  cuda_check(cudaDeviceSynchronize(), "sync errors");
  cuda_check(cudaFree(p), "free err");
}

void test_cases() {
  const Case cases[] = {
      // 小 n_pos（generic n_pos<=8）与 ntok=0
      {"ntok0 noop", 0, 0, 4, 2, 128},
      {"ntok1 pos0 2/1/8 (generic n_pos=1)", 1, 0, 2, 1, 8},
      {"ntok2 pos0 2/1/8 (generic 1..2)", 2, 0, 2, 1, 8},
      {"ntok7 pos0 4/2/128 (all generic <=7)", 7, 0, 4, 2, 128},
      {"ntok8 pos0 4/2/128 (all generic <=8)", 8, 0, 4, 2, 128},
      {"ntok9 pos0 4/2/128 (8 generic + 1 fast)", 9, 0, 4, 2, 128},
      {"ntok16 pos0 4/2/128 (prefix generic + fast)", 16, 0, 4, 2, 128},
      {"ntok16 pos0 16/2/256 real geom mixed", 16, 0, 16, 2, 256},
      {"ntok1 pos100 16/2/256 (fast single)", 1, 100, 16, 2, 256},
      {"ntok3 pos100 16/2/256", 3, 100, 16, 2, 256},
      {"ntok32 pos100 16/2/256", 32, 100, 16, 2, 256},
      {"ntok64 pos0 8/2/128", 64, 0, 8, 2, 128},
      {"ntok24 pos40 4/4/64 (VEC1 nonfull)", 24, 40, 4, 4, 64},
      {"ntok12 pos40 12/3/100 (VEC1 nonfull)", 12, 40, 12, 3, 100},
      {"ntok10 pos30 2/1/132 (VEC2 nonfull)", 10, 30, 2, 1, 132},
      {"ntok9 pos50 4/2/6 (hd%4!=0 generic)", 9, 50, 4, 2, 6},
      {"ntok16 pos0 16/2/256 gate amp=12", 16, 0, 16, 2, 256, 0, 0, 0, 0, false, 12.0f},
      {"ntok8 pos2040 16/2/256 (n_pos 2041..2048)", 8, 2040, 16, 2, 256},
      // 非默认 stride（4 float 倍数 padding）
      {"ntok12 pos20 4/2/256 padded q/g/y/kv", 12, 20, 4, 2, 256, 16, 8, 20, 4},
      {"ntok10 pos0 4/2/128 padded q (prefix+fast)", 10, 0, 4, 2, 128, 4, 0, 0, 0},
      {"ntok16 pos0 16/2/256 padded all + stream", 16, 0, 16, 2, 256, 12, 4, 8, 4, false, 2.0f,
       true},
      // 对齐/行距回退（全部走通用路径，与旧逐 token 逐个对应）
      {"ntok8 pos20 4/2/128 misaligned q (all generic)", 8, 20, 4, 2, 128, 0, 0, 0, 0, true},
      {"ntok6 pos0 4/2/128 kv_stride=257 (non-4 mult)", 6, 0, 4, 2, 128, 0, 0, 0, 1},
  };
  std::printf("[test] batch vs per-token gpu_full_attn (bitwise y)\n");
  for (const Case& c : cases) run_case(c);
}

}  // namespace

int main() {
  std::printf("pt10_test_full_attn_batch start\n");
  test_errors();
  test_cases();
  std::printf("pt10_test_full_attn_batch done: %s (%d failures)\n",
              g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
