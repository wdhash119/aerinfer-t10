// SPDX-License-Identifier: Apache-2.0
// tests/model/test_decode_opt.cu — M12-3（T-18）：
//   1) HC Q8_0 直读（decode 单 token：kernels::gpu_hc_read_q8_with_scratch）与「Q8_0 先
//      dequant_row 成 F32 再走旧核（kernels::gpu_hc_read_with_scratch）」逐位对拍
//      （mixed/xn/lo/inject）；覆盖真实几何、不同 streams/lowrank（含 lowrank>256 /
//      streams>4 通用回退）、inject 缺省分支与非法几何（非 32 倍数）抛错。
//      （prefill 批处理路径直接复用原 prefill::hc_read_batch，只是权重改成每层 dequant_row
//      到临时 F32 scratch，函数本身未改，见 test_hc_batch.cu 覆盖。）
//   2) lmhead_prune_sm75 精确贪心 argmax vs 全量 gemv_quant(Q6_K) 的 argmax 对拍
//      （T=1/2、多组随机 h）；init 拒绝不匹配几何（n_in!=2048 / n_out%16!=0）。
//
// 运行：pt10_test_decode_opt（需要可用 CUDA 设备；不可用时退出 77 = SKIP）。
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "block_decode.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "pt10/types.hpp"

namespace {

using pt10::Error;
using pt10::kernels::BlockQ8_0;
using pt10::kernels::Likeliest;
using pt10::kernels::LmHeadPruneSm75State;

int g_fail = 0;

#define CHECK(cond, ...)                                                          \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                    \
      std::fprintf(stderr, __VA_ARGS__);                                           \
      std::fprintf(stderr, "\n");                                                  \
      std::fflush(stderr);                                                         \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  std::uint32_t u32() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return static_cast<std::uint32_t>((s * 2685821657736338717ull) >> 32);
  }
  float next() {  // [-1, 1)
    const float f = static_cast<float>(u32() >> 8) / static_cast<float>(0x800000);
    return f - 1.0f;
  }
  int8_t i8() { return static_cast<int8_t>((int)(u32() % 255u) - 127); }
  // 有限正 normal half 位型（exp 8..14）：足够做权重 scale，不产生 inf/nan/denormal。
  std::uint16_t half_scale() {
    const std::uint32_t exp = 8u + (u32() % 7u);
    return static_cast<std::uint16_t>((exp << 10) | (u32() & 0x3ffu));
  }
};

/// 生成 rows×cols 的 Q8_0 原始字节（要求 cols % 32 == 0）。
std::vector<std::uint8_t> make_q8_0(Rng& rng, std::size_t n_elems) {
  const std::size_t nblk = n_elems / 32;
  std::vector<std::uint8_t> out(nblk * sizeof(BlockQ8_0));
  for (std::size_t b = 0; b < nblk; ++b) {
    BlockQ8_0 blk{};
    blk.d = rng.half_scale();
    for (int i = 0; i < 32; ++i) blk.qs[i] = rng.i8();
    std::memcpy(out.data() + b * sizeof(BlockQ8_0), &blk, sizeof(BlockQ8_0));
  }
  return out;
}

void upload(const void* src, std::size_t bytes, void** dst, const char* what) {
  ck(cudaMalloc(dst, bytes == 0 ? 1 : bytes), what);
  ck(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice), what);
}

void download(const void* src, void* dst, std::size_t bytes, const char* what) {
  ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), what);
}

bool bit_equal(const std::vector<float>& got, const std::vector<float>& ref, const char* tag,
               const char* name) {
  CHECK(got.size() == ref.size(), "[%s] %s size got=%zu ref=%zu", tag, name, got.size(),
        ref.size());
  if (got.size() != ref.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &got[i], 4);
    std::memcpy(&b, &ref[i], 4);
    if (a != b) {
      std::printf("  [%s] %s first diff @%zu q8=%.9g (0x%08x) f32=%.9g (0x%08x)\n", tag, name, i,
                  got[i], a, ref[i], b);
      CHECK(false, "[%s] %s bitwise mismatch", tag, name);
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 1a) 单 token：gpu_hc_read_q8_with_scratch vs gpu_hc_read_with_scratch(F32 dequant)
// ---------------------------------------------------------------------------
struct SingleCase {
  const char* tag;
  long long streams;
  long long hidden;
  long long lowrank;
  bool with_inject;
};

void run_single_case(const SingleCase& c) {
  const long long streams = c.streams;
  const long long hidden = c.hidden;
  const long long lowrank = c.lowrank;
  const long long width = streams * hidden;
  const float offset = 1.0f;
  const float eps = 1e-5f;
  Rng rng(0xabcdef01ull + static_cast<std::uint64_t>(width * 131 + lowrank * 17 + streams));
  const std::size_t up_n = static_cast<std::size_t>(width * lowrank);
  const std::size_t down_n = static_cast<std::size_t>((lowrank + streams) * width);
  const std::vector<std::uint8_t> h_up = make_q8_0(rng, up_n);
  const std::vector<std::uint8_t> h_down = make_q8_0(rng, down_n);
  std::vector<float> h_xs(static_cast<std::size_t>(width));
  std::vector<float> h_norm(static_cast<std::size_t>(width));
  for (float& v : h_xs) v = rng.next();
  for (float& v : h_norm) v = 0.5f + rng.next();  // offset + norm，避免过大/过小

  void *d_up_q8 = nullptr, *d_down_q8 = nullptr;
  upload(h_up.data(), h_up.size(), &d_up_q8, "up q8");
  upload(h_down.data(), h_down.size(), &d_down_q8, "down q8");
  float *d_up_f32 = nullptr, *d_down_f32 = nullptr;
  ck(cudaMalloc(&d_up_f32, up_n * sizeof(float)), "up f32");
  ck(cudaMalloc(&d_down_f32, down_n * sizeof(float)), "down f32");
  pt10::kernels::dequant_row(d_up_q8, pt10::DType::Q8_0, static_cast<std::int64_t>(up_n),
                             d_up_f32, nullptr);
  pt10::kernels::dequant_row(d_down_q8, pt10::DType::Q8_0, static_cast<std::int64_t>(down_n),
                             d_down_f32, nullptr);
  const std::size_t row_bytes = static_cast<std::size_t>(width / 32) * sizeof(BlockQ8_0);
  const void* d_inj_q8 =
      static_cast<const std::uint8_t*>(d_down_q8) + static_cast<std::size_t>(lowrank) * row_bytes;
  const float* d_inj_f32 = d_down_f32 + static_cast<std::size_t>(lowrank) * width;

  float *d_xs = nullptr, *d_norm = nullptr;
  upload(h_xs.data(), h_xs.size() * sizeof(float), reinterpret_cast<void**>(&d_xs), "xs");
  upload(h_norm.data(), h_norm.size() * sizeof(float), reinterpret_cast<void**>(&d_norm), "norm");

  const std::size_t n_mixed = static_cast<std::size_t>(hidden);
  const std::size_t n_xn = static_cast<std::size_t>(width);
  const std::size_t n_lo = static_cast<std::size_t>(lowrank);
  const std::size_t n_inj = c.with_inject ? static_cast<std::size_t>(streams) : 0;
  auto alloc_f = [](std::size_t n) -> float* {
    float* p = nullptr;
    ck(cudaMalloc(&p, (n == 0 ? 1 : n) * sizeof(float)), "alloc out");
    cudaMemset(p, 0, (n == 0 ? 1 : n) * sizeof(float));
    return p;
  };
  float* d_mixed_ref = alloc_f(n_mixed);
  float* d_xn_ref = alloc_f(n_xn);
  float* d_lo_ref = alloc_f(n_lo);
  float* d_gate_ref = alloc_f(n_xn);
  float* d_inj_ref = alloc_f(n_inj);
  float* d_mixed_new = alloc_f(n_mixed);
  float* d_xn_new = alloc_f(n_xn);
  float* d_lo_new = alloc_f(n_lo);
  float* d_inj_new = alloc_f(n_inj);

  pt10::kernels::gpu_hc_read_with_scratch(
      d_xs, d_norm, d_up_f32, d_down_f32, c.with_inject ? d_inj_f32 : nullptr, streams, hidden,
      lowrank, offset, eps, d_mixed_ref, d_xn_ref, d_lo_ref, d_gate_ref,
      c.with_inject ? d_inj_ref : nullptr, nullptr);
  pt10::kernels::gpu_hc_read_q8_with_scratch(
      d_xs, d_norm, d_up_q8, d_down_q8, c.with_inject ? d_inj_q8 : nullptr, streams, hidden,
      lowrank, offset, eps, d_mixed_new, d_xn_new, d_lo_new,
      c.with_inject ? d_inj_new : nullptr, nullptr);
  ck(cudaDeviceSynchronize(), "single sync");

  auto cmp = [&](float* dn, float* dr, std::size_t n, const char* name) {
    std::vector<float> hn(n), hr(n);
    download(dn, hn.data(), n * sizeof(float), name);
    download(dr, hr.data(), n * sizeof(float), name);
    bit_equal(hn, hr, c.tag, name);
  };
  cmp(d_mixed_new, d_mixed_ref, n_mixed, "mixed");
  cmp(d_xn_new, d_xn_ref, n_xn, "xn");
  cmp(d_lo_new, d_lo_ref, n_lo, "lo");
  if (c.with_inject) cmp(d_inj_new, d_inj_ref, n_inj, "inject");

  for (float* p : {d_up_f32, d_down_f32, d_xs, d_norm, d_mixed_ref, d_xn_ref, d_lo_ref,
                   d_gate_ref, d_inj_ref, d_mixed_new, d_xn_new, d_lo_new, d_inj_new})
    cudaFree(p);
  cudaFree(d_up_q8);
  cudaFree(d_down_q8);
}

// ---------------------------------------------------------------------------
// 2) lmhead_prune_sm75 贪心 argmax vs 全量 gemv_quant(Q6_K)
// ---------------------------------------------------------------------------
void run_lmhead_prune_case() {
  if (!pt10::kernels::lmhead_prune_sm75_available()) {
    std::printf("[decode_opt] lmhead_prune_sm75 unavailable (non-sm75 or disabled): skip\n");
    return;
  }
  const int n_in = 2048;
  const int n_out = 320;  // 20 tile（16 的倍数；足够覆盖 Stage1/Stage2 多候选）
  const int n_sb = n_in / 256;
  Rng rng(0x77aa11bbull);
  // 随机 Q6_K：BlockQ6_K = ql[128], qh[64], scales[16], d(fp16) = 210 B。
  std::vector<std::uint8_t> w(static_cast<std::size_t>(n_out) * n_sb * 210u);
  for (int r = 0; r < n_out; ++r) {
    for (int sb = 0; sb < n_sb; ++sb) {
      std::uint8_t* blk = w.data() + (static_cast<std::size_t>(r) * n_sb + sb) * 210u;
      for (int i = 0; i < 192; ++i) blk[i] = static_cast<std::uint8_t>(rng.u32() & 0xffu);
      for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<std::uint8_t>((int)(rng.u32() % 17u) - 8);
      const std::uint16_t d = rng.half_scale();
      std::memcpy(blk + 208, &d, 2);
    }
  }
  void* dw = nullptr;
  upload(w.data(), w.size(), &dw, "q6k weights");

  LmHeadPruneSm75State st{};
  const bool inited = pt10::kernels::lmhead_prune_sm75_init(&st, dw, n_out, n_in, nullptr);
  CHECK(inited, "lmhead_prune_sm75_init failed for valid geometry n_out=%d n_in=%d", n_out, n_in);
  if (!inited) {
    cudaFree(dw);
    return;
  }
  // 不匹配几何必须被拒绝（不分配/不 crash）。
  {
    LmHeadPruneSm75State bad{};
    void* dw_small = nullptr;
    upload(w.data(), w.size(), &dw_small, "q6k small");
    CHECK(!pt10::kernels::lmhead_prune_sm75_init(&bad, dw_small, n_out, 1024, nullptr),
          "init should reject n_in=1024");
    CHECK(!pt10::kernels::lmhead_prune_sm75_init(&bad, dw_small, 250, n_in, nullptr),
          "init should reject n_out=250 (not multiple of 16)");
    cudaFree(dw_small);
  }

  float* d_logits = nullptr;
  ck(cudaMalloc(&d_logits, static_cast<std::size_t>(n_out) * sizeof(float)), "logits");
  Likeliest* d_picks = nullptr;
  ck(cudaMalloc(&d_picks, 8 * sizeof(Likeliest)), "picks");

  int mismatches = 0;
  for (int tc = 0; tc < 6; ++tc) {
    const float scale = (tc % 3 == 0) ? 1.0f : ((tc % 3 == 1) ? 0.25f : 4.0f);
    std::vector<float> h(static_cast<std::size_t>(n_in));
    for (float& v : h) v = scale * rng.next();
    float* dh = nullptr;
    upload(h.data(), h.size() * sizeof(float), reinterpret_cast<void**>(&dh), "h");
    pt10::kernels::gemv_quant(dw, pt10::DType::Q6_K, n_out, n_in, dh, d_logits, nullptr);
    ck(cudaDeviceSynchronize(), "gemv_quant sync");
    std::vector<float> logits(static_cast<std::size_t>(n_out));
    download(d_logits, logits.data(), logits.size() * sizeof(float), "logits");
    int ref_arg = 0;
    float best = logits[0];
    for (int r = 1; r < n_out; ++r) {
      if (logits[r] > best) {
        best = logits[r];
        ref_arg = r;
      }
    }
    const bool ok = pt10::kernels::lmhead_prune_sm75_picks(&st, dh, d_picks, 1, nullptr);
    CHECK(ok, "lmhead_prune picks returned false (tc=%d)", tc);
    ck(cudaDeviceSynchronize(), "picks sync");
    Likeliest pick{};
    download(d_picks, &pick, sizeof(Likeliest), "picks D2H");
    const bool match = (pick.token == ref_arg);
    if (!match) ++mismatches;
    std::printf("  [lmhead_prune] tc=%d scale=%.2f picked=%d full_argmax=%d logit=%.6f %s\n", tc,
                scale, pick.token, ref_arg, best, match ? "match" : "MISMATCH");
    CHECK(match, "lmhead_prune picked=%d != full gemv argmax=%d (tc=%d)", pick.token, ref_arg,
          tc);
    cudaFree(dh);
  }
  pt10::kernels::lmhead_prune_sm75_destroy(&st);
  cudaFree(d_picks);
  cudaFree(d_logits);
  cudaFree(dw);
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  int dev_count = 0;
  const cudaError_t q = cudaGetDeviceCount(&dev_count);
  if (q != cudaSuccess || dev_count <= 0) {
    std::printf("[decode_opt] SKIP: no CUDA device\n");
    return 77;
  }

  std::printf("[decode_opt] 1a) HC Q8 single-token parity vs F32 dequant\n");
  const SingleCase singles[] = {
      {"single-real", 4, 2048, 256, true},
      {"single-real-noinj", 4, 2048, 256, false},
      {"single-4x256-lr64", 4, 256, 64, true},
      {"single-1x128-lr32", 1, 128, 32, true},
      {"single-3x96-lr128", 3, 96, 128, true},
      {"single-5x64-lr512", 5, 64, 512, true},
      {"single-2x2048-lr512", 2, 2048, 512, true},
      {"single-4x32-lr32", 4, 32, 32, true},
  };
  for (const SingleCase& c : singles) run_single_case(c);

  std::printf("[decode_opt] 1a') HC Q8 single-token invalid geometry throws\n");
  {
    struct BadGeom {
      long long streams, hidden, lowrank;
      const char* why;
    };
    const BadGeom bads[] = {
        {4, 64, 48, "lowrank=48 not multiple of 32 (width=256 aligned)"},
        {4, 33, 64, "width=132 not multiple of 32 (lowrank=64 aligned)"},
        {4, 100, 48, "width=400 and lowrank=48 both unaligned"},
        {4, 64, 0, "lowrank=0 invalid geometry"},
        {0, 64, 32, "streams=0 invalid geometry"},
    };
    for (const BadGeom& b : bads) {
      try {
        pt10::kernels::gpu_hc_read_q8_with_scratch(
            nullptr, nullptr, nullptr, nullptr, nullptr, b.streams, b.hidden, b.lowrank, 1.0f,
            1e-5f, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(false, "expected InvalidArgument: %s", b.why);
      } catch (const Error& e) {
        CHECK(e.code() == Error::Code::InvalidArgument, "unexpected error code: %s", b.why);
      }
    }
  }


  std::printf("[decode_opt] 2) lmhead_prune_sm75 greedy argmax parity\n");
  run_lmhead_prune_case();

  std::printf("[decode_opt] DONE: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
