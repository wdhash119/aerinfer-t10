// SPDX-License-Identifier: Apache-2.0
// aerinfer-probe：在 T10 上实测每个内核的 GB/s 与占实测峰值带宽的比例，输出 JSON。
// 用法：aerinfer-probe [--iters N] [--out /path/probe.json]
// 禁止拿文档数字交差：peak 与每内核 GB/s 全部来自本机 cudaEvent 计时。
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "full_attn_batch.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "probe_support.hpp"

using namespace pt10;
using namespace pt10::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Entry {
  std::string name;
  std::string dtype;
  double bytes = 0;
  double ms = 0;
  double gbps = 0;
  double pct_of_peak = 0;
};

template <typename Fn>
double time_ms(Fn fn, int warmup, int iters) {
  cudaEvent_t e0, e1;
  ck(cudaEventCreate(&e0), "event create");
  ck(cudaEventCreate(&e1), "event create");
  for (int i = 0; i < warmup; ++i) fn();
  ck(cudaDeviceSynchronize(), "sync warmup");
  ck(cudaEventRecord(e0), "record");
  for (int i = 0; i < iters; ++i) fn();
  ck(cudaEventRecord(e1), "record");
  ck(cudaEventSynchronize(e1), "sync");
  float ms = 0.f;
  ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
  ck(cudaEventDestroy(e0), "destroy");
  ck(cudaEventDestroy(e1), "destroy");
  return (double)ms / (double)iters;
}

std::string gpu_mem_csv() {
  FILE* f = popen("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null", "r");
  if (!f) return "";
  char buf[512];
  std::string out;
  while (fgets(buf, sizeof(buf), f)) {
    std::string line(buf);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (!out.empty()) out += "; ";
    out += line;
  }
  pclose(f);
  return out;
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o.push_back('\\');
    o.push_back(c);
  }
  return o;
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

}  // namespace

int main(int argc, char** argv) {
  int iters = 20;
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      out_path = argv[++i];
    }
  }
  const double kBaselineGbps = 375.0;  // 契约参考值，仅作比例分母之外的第二列对照

  cudaSetDevice(0);
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, 0), "props");
  size_t free_before = 0, total_before = 0;
  ck(cudaMemGetInfo(&free_before, &total_before), "meminfo");
  const std::string load_before = gpu_mem_csv();

  // ---- 1) 实测读带宽峰值（256 MiB）----
  const std::size_t bw_bytes = 256ull << 20;
  void* bw_buf = nullptr;
  float* bw_sink = nullptr;
  ck(cudaMalloc(&bw_buf, bw_bytes), "malloc bw");
  ck(cudaMemset(bw_buf, 0x11, bw_bytes), "memset bw");
  ck(cudaMalloc(&bw_sink, 512 * sizeof(float)), "malloc sink");
  const double bw_ms = run_read_bw_kernel(bw_buf, bw_bytes, bw_sink, 5, nullptr);
  const double peak_gbps = (double)bw_bytes / (bw_ms * 1e6);
  // 稳定性对照：再测 3 轮（每轮 10 iters 均值）取最小 ms（最大 GB/s），记为 peak_best_gbps；pct 分母仍用上面的 mean-of-5
  double best_ms = bw_ms;
  for (int r = 0; r < 3; ++r) best_ms = std::min(best_ms, run_read_bw_kernel(bw_buf, bw_bytes, bw_sink, 10, nullptr));
  const double peak_best_gbps = (double)bw_bytes / (best_ms * 1e6);
  ck(cudaFree(bw_buf), "free");
  ck(cudaFree(bw_sink), "free");

  std::vector<Entry> entries;
  auto add_entry = [&](const std::string& name, const std::string& dt, double bytes, double ms) {
    Entry e;
    e.name = name;
    e.dtype = dt;
    e.bytes = bytes;
    e.ms = ms;
    e.gbps = bytes / (ms * 1e6);
    e.pct_of_peak = 100.0 * e.gbps / peak_gbps;
    entries.push_back(e);
    std::printf("%-22s %-5s bytes=%11.0f ms=%8.4f GB/s=%8.2f pct_peak=%6.2f%% pct_375=%6.2f%%\n", name.c_str(),
                dt.c_str(), bytes, ms, e.gbps, e.pct_of_peak, 100.0 * e.gbps / kBaselineGbps);
  };

  // ---- 2) dot_f32 ----
  {
    const long long n = 1ll << 22;
    float *da = nullptr, *db = nullptr, *dout = nullptr;
    ck(cudaMalloc(&da, (size_t)n * sizeof(float)), "a");
    ck(cudaMalloc(&db, (size_t)n * sizeof(float)), "b");
    ck(cudaMalloc(&dout, sizeof(float)), "o");
    ck(cudaMemset(da, 0, (size_t)n * sizeof(float)), "z");
    ck(cudaMemset(db, 0, (size_t)n * sizeof(float)), "z");
    const double ms = time_ms([&] { dot_f32(da, db, n, dout, nullptr); }, 3, iters);
    add_entry("dot_f32", "-", (double)n * 8.0, ms);
    ck(cudaFree(da), "f"); ck(cudaFree(db), "f"); ck(cudaFree(dout), "f");
  }

  // ---- 3) gemv_f32 ----
  {
    const long long rows = 4096, cols = 4096;
    float *dw = nullptr, *dx = nullptr, *dy = nullptr;
    ck(cudaMalloc(&dw, (size_t)rows * cols * sizeof(float)), "w");
    ck(cudaMalloc(&dx, (size_t)cols * sizeof(float)), "x");
    ck(cudaMalloc(&dy, (size_t)rows * sizeof(float)), "y");
    ck(cudaMemset(dw, 0, (size_t)rows * cols * sizeof(float)), "z");
    ck(cudaMemset(dx, 0, (size_t)cols * sizeof(float)), "z");
    const double ms = time_ms([&] { gemv_f32(dw, dx, rows, cols, dy, nullptr); }, 3, iters);
    add_entry("gemv_f32", "F32", (double)rows * cols * 4.0, ms);
    ck(cudaFree(dw), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dy), "f");
  }

  // ---- 4) gemv_quant / mmvq（每种量化 dtype）----
  const DType dts[] = {DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  const long long rows = 8192, cols = 4096;
  for (DType dt : dts) {
    const long long be = gemv_block_elements(dt);
    const std::size_t bb = gemv_block_bytes(dt);
    const std::size_t wbytes = (std::size_t)(rows * (cols / be)) * bb;
    void* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    ck(cudaMalloc(&dw, wbytes), "w");
    ck(cudaMalloc(&dx, (size_t)cols * sizeof(float)), "x");
    ck(cudaMalloc(&dy, (size_t)rows * sizeof(float)), "y");
    ck(cudaMemset(dw, 0, wbytes), "z");
    ck(cudaMemset(dx, 0, (size_t)cols * sizeof(float)), "z");
    const double ms = time_ms([&] { gemv_quant(dw, dt, rows, cols, dx, dy, nullptr); }, 3, iters);
    add_entry("gemv_quant", dt_name(dt), (double)wbytes, ms);
    ck(cudaFree(dw), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dy), "f");
  }

  for (int m : {1, 4}) {
    for (DType dt : dts) {
      const long long be = gemv_block_elements(dt);
      const std::size_t bb = gemv_block_bytes(dt);
      const std::size_t wbytes = (std::size_t)(rows * (cols / be)) * bb;
      void* dw = nullptr;
      void* dxq = nullptr;
      float* dy = nullptr;
      ck(cudaMalloc(&dw, wbytes), "w");
      const std::size_t xqbytes = mmq_q8_1_bytes(cols, m);
      ck(cudaMalloc(&dxq, xqbytes), "xq");
      ck(cudaMalloc(&dy, (size_t)(m * rows) * sizeof(float)), "y");
      ck(cudaMemset(dw, 0, wbytes), "z");
      ck(cudaMemset(dxq, 0, xqbytes), "z");
      const double ms = time_ms([&] { mmvq(dw, dt, rows, cols, dxq, m, dy, nullptr); }, 3, iters);
      add_entry(m == 1 ? "mmvq_m1" : "mmvq_m4", dt_name(dt), (double)wbytes, ms);
      ck(cudaFree(dw), "f"); ck(cudaFree(dxq), "f"); ck(cudaFree(dy), "f");
    }
  }


  // ---- 4b) M8-1（T-36）gpu_gemv_quant_multi vs 逐 token gemv_quant 基线 ----
  // 口径：base_m = m 次逐 token gemv_quant 顺序调用，bytes = m*(wbytes + cols*4)
  //       （m 次重复读整份权重 + m 行激活的物理字节）；multi_m = 单次 gpu_gemv_quant_multi，
  //       bytes = wbytes + m*cols*4（有效字节：权重只读一次，激活 m 行）。
  //       gbps 为各自口径的字节/ms；加速比 = base_ms / multi_ms（由两行 ms 直接相除）。
  // M9-2：保留 m=64/256，另加真实 MoE 分布相关的 m=8/16/32/96/128（每 token 平均专家
  // 路由数 ~8；shared 专家 m≈2056 另由长上下文/整模测量覆盖）。
  for (int m : {8, 16, 32, 64, 96, 128, 256}) {
    for (DType dt : dts) {
      const long long be = gemv_block_elements(dt);
      const std::size_t bb = gemv_block_bytes(dt);
      const std::size_t wbytes = (std::size_t)(rows * (cols / be)) * bb;
      void* dw = nullptr;
      float* dx = nullptr;
      float* dy = nullptr;
      ck(cudaMalloc(&dw, wbytes), "w");
      ck(cudaMalloc(&dx, (size_t)m * cols * sizeof(float)), "x");
      ck(cudaMalloc(&dy, (size_t)m * rows * sizeof(float)), "y");
      ck(cudaMemset(dw, 0, wbytes), "z");
      ck(cudaMemset(dx, 0, (size_t)m * cols * sizeof(float)), "z");
      const double base_ms = time_ms(
          [&] {
            for (int t = 0; t < m; ++t)
              gemv_quant(dw, dt, rows, cols, dx + (size_t)t * cols, dy + (size_t)t * rows, nullptr);
          },
          3, iters);
      const std::string tag = std::to_string(m);
      add_entry("gemv_quant_base_m" + tag, dt_name(dt),
                (double)m * ((double)wbytes + (double)cols * 4.0), base_ms);
      const double multi_ms = time_ms(
          [&] { gpu_gemv_quant_multi(dw, dt, rows, cols, dx, m, dy, nullptr); }, 3, iters);
      add_entry("gemv_quant_multi_m" + tag, dt_name(dt),
                (double)wbytes + (double)m * cols * 4.0, multi_ms);
      ck(cudaFree(dw), "f");
      ck(cudaFree(dx), "f");
      ck(cudaFree(dy), "f");
    }
  }

  // ---- 5) fdec_int8tc_sm75（shale MIT 移植）----
  {
    struct Cfg { int dim, n_head, kv_heads, n, pos; const char* name; };
    const Cfg cfgs[] = {
        {256, 32, 8, 4, 4096, "fdec_int8tc_d256_m4"},
        {256, 32, 8, 1, 4096, "fdec_int8tc_d256_m1"},
    };
    for (const Cfg& c : cfgs) {
      const int rows = c.pos + c.n;
      const int kv_stride = c.kv_heads * c.dim;
      const int sc_stride = kv_stride / 32;
      const std::size_t kbytes = (std::size_t)rows * kv_stride;
      const std::size_t sbytes = (std::size_t)rows * sc_stride * 2;
      std::vector<int8_t> hkc(kbytes, 1), hvc(kbytes, 1);
      std::vector<uint16_t> hks((std::size_t)rows * sc_stride, 0x2200), hvs((std::size_t)rows * sc_stride, 0x2200);
      std::vector<float> hq((std::size_t)c.n * c.n_head * c.dim, 0.01f), hout(hq.size(), 0.f);
      int8_t *dkc, *dvc; uint16_t *dks, *dvs; float *dq, *dout, *dscratch;
      ck(cudaMalloc(&dkc, kbytes), "kc"); ck(cudaMalloc(&dvc, kbytes), "vc");
      ck(cudaMalloc(&dks, sbytes), "ks"); ck(cudaMalloc(&dvs, sbytes), "vs");
      ck(cudaMalloc(&dq, hq.size() * 4), "q"); ck(cudaMalloc(&dout, hout.size() * 4), "out");
      ck(cudaMalloc(&dscratch, (1u << 20) * 4), "scratch");
      ck(cudaMemcpy(dkc, hkc.data(), kbytes, cudaMemcpyHostToDevice), "kc h2d");
      ck(cudaMemcpy(dvc, hvc.data(), kbytes, cudaMemcpyHostToDevice), "vc h2d");
      ck(cudaMemcpy(dks, hks.data(), sbytes, cudaMemcpyHostToDevice), "ks h2d");
      ck(cudaMemcpy(dvs, hvs.data(), sbytes, cudaMemcpyHostToDevice), "vs h2d");
      ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q h2d");
      KvQ8 kq8, vq8;
      kq8.codes = dkc; kq8.scales = dks;
      vq8.codes = dvc; vq8.scales = dvs;
      const float scale = 1.0f / std::sqrt((float)c.dim);
      if (fdec_int8tc_available()) {
        const double ms = time_ms([&] {
          fdec_q8_int8tc_sm75(dq, kq8, vq8, c.pos, c.n, nullptr, 0, dout, c.dim, c.n_head, c.kv_heads, scale,
                              dscratch, 1u << 20, nullptr, false);
        }, 3, iters);
        const double bytes = 2.0 * (double)rows * ((double)kv_stride + (double)sc_stride * 2.0);
        add_entry(c.name, "Q8_0", bytes, ms);
      }
      ck(cudaFree(dkc), "f"); ck(cudaFree(dvc), "f"); ck(cudaFree(dks), "f"); ck(cudaFree(dvs), "f");
      ck(cudaFree(dq), "f"); ck(cudaFree(dout), "f"); ck(cudaFree(dscratch), "f");
    }
  }

  // ---- 6) fattn_q8（d256 照配方重写 + d128 shale 移植）----
  {
    struct Cfg { int dim, n_head, kv_heads, n, pos; const char* name; };
    const Cfg cfgs[] = {
        {256, 32, 8, 32, 2048, "fattn_q8_d256_rewrite"},
        {128, 32, 8, 32, 2048, "fattn_q8_d128_port"},
    };
    for (const Cfg& c : cfgs) {
      const int rows = c.pos + c.n;
      const int kv_stride = c.kv_heads * c.dim;
      const int sc_stride = kv_stride / 32;
      const std::size_t kbytes = (std::size_t)rows * kv_stride;
      const std::size_t sbytes = (std::size_t)rows * sc_stride * 2;
      std::vector<int8_t> hkc(kbytes, 1), hvc(kbytes, 1);
      std::vector<uint16_t> hks((std::size_t)rows * sc_stride, 0x2200), hvs((std::size_t)rows * sc_stride, 0x2200);
      std::vector<float> hq((std::size_t)c.n * c.n_head * c.dim, 0.01f), hout(hq.size(), 0.f);
      int8_t *dkc, *dvc; uint16_t *dks, *dvs; float *dq, *dout;
      ck(cudaMalloc(&dkc, kbytes), "kc"); ck(cudaMalloc(&dvc, kbytes), "vc");
      ck(cudaMalloc(&dks, sbytes), "ks"); ck(cudaMalloc(&dvs, sbytes), "vs");
      ck(cudaMalloc(&dq, hq.size() * 4), "q"); ck(cudaMalloc(&dout, hout.size() * 4), "out");
      ck(cudaMemcpy(dkc, hkc.data(), kbytes, cudaMemcpyHostToDevice), "kc h2d");
      ck(cudaMemcpy(dvc, hvc.data(), kbytes, cudaMemcpyHostToDevice), "vc h2d");
      ck(cudaMemcpy(dks, hks.data(), sbytes, cudaMemcpyHostToDevice), "ks h2d");
      ck(cudaMemcpy(dvs, hvs.data(), sbytes, cudaMemcpyHostToDevice), "vs h2d");
      ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q h2d");
      KvQ8 kq8, vq8;
      kq8.codes = dkc; kq8.scales = dks;
      vq8.codes = dvc; vq8.scales = dvs;
      const float scale = 1.0f / std::sqrt((float)c.dim);
      const double ms = time_ms([&] {
        fattn_q8_dense_sm75(dq, kq8, vq8, c.pos, c.n, dout, c.dim, c.n_head, c.kv_heads, scale, nullptr, false);
      }, 3, iters);
      const double bytes = 2.0 * (double)rows * ((double)kv_stride + (double)sc_stride * 2.0);
      add_entry(c.name, "Q8_0", bytes, ms);
      ck(cudaFree(dkc), "f"); ck(cudaFree(dvc), "f"); ck(cudaFree(dks), "f"); ck(cudaFree(dvs), "f");
      ck(cudaFree(dq), "f"); ck(cudaFree(dout), "f");
    }
  }


  // ---- 7) lmhead_prune_sm75（shale MIT 移植，Q6_K output.weight，V=248320, n_in=2048）----
  {
    const int n_out = 248320;
    const int n_in = 2048;
    const int n_sb = n_in / 256;
    const std::size_t wbytes = (std::size_t)n_out * n_sb * 210;
    void* dw = nullptr;
    ck(cudaMalloc(&dw, wbytes), "lmhead w");
    ck(cudaMemset(dw, 0x11, wbytes), "lmhead z");
    LmHeadPruneSm75State st{};
    if (lmhead_prune_sm75_available() && lmhead_prune_sm75_init(&st, dw, n_out, n_in, nullptr)) {
      const int T = 1;
      float* dh = nullptr;
      Likeliest* dp = nullptr;
      ck(cudaMalloc(&dh, (size_t)T * n_in * sizeof(float)), "lmhead h");
      ck(cudaMemset(dh, 0x3c, (size_t)T * n_in * sizeof(float)), "lmhead hz");
      ck(cudaMalloc(&dp, (size_t)T * sizeof(Likeliest)), "lmhead p");
      const double ms = time_ms([&] { lmhead_prune_sm75_picks(&st, dh, dp, T, nullptr); }, 3, iters);
      const int n_tiles = (n_out + 15) / 16;
      const double bytes = (double)n_tiles * (double)n_sb * 1856.0;  // PlaneA 粗索引流量
      add_entry("lmhead_prune_T1", "Q6_K", bytes, ms);
      ck(cudaFree(dh), "f"); ck(cudaFree(dp), "f");
      lmhead_prune_sm75_destroy(&st);
    }
    ck(cudaFree(dw), "f");
  }

  // ---- 8) full_attn（T-28：单遍 online softmax 重写前后的 A/B 口径）----
  // 几何取 T-18 真实热点：n_heads=32, n_kv_heads=4, head_dim=128（GQA group=8）。
  //   full_attn_dense_2048  ：n_pos=2048 稠密（长上下文每层每 token 的实际几何）
  //   full_attn_dense_512   ：n_pos=512 稠密（短上下文）
  //   full_attn_masked_2048 ：n_pos=2048 + QSA-style pos_mask（64-pos 块、每 4 块选 1 块，
  //                           8/32 块 = 512/2048 位置参与 softmax）
  // 字节分子：K+V 每 head 实读量 = n_heads * n_pos * head_dim * 2 * 4 B（每个 q head 都读
  // 一份 K/V；GQA 的 8 个 q head 共享同一 kv head，L2 命中时 DRAM 流量远低于此，口径见
  // src/kernels/PORTING.md §4.2）。
  {
    struct AttnCfg {
      int n_pos, n_heads, n_kv_heads, hd;
      bool masked;
      const char* name;
    };
    const AttnCfg cfgs[] = {
        {2048, 32, 4, 128, false, "full_attn_dense_2048"},
        {512, 32, 4, 128, false, "full_attn_dense_512"},
        {2048, 32, 4, 128, true, "full_attn_masked_2048"},
    };
    auto fill_attn = [](std::vector<float>& v, std::uint32_t seed) {
      std::uint32_t x = seed ? seed : 1u;
      for (float& f : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        f = ((float)(x & 0xffffffu) / 8388608.0f) - 1.0f;  // [-1, 1)
      }
    };
    const int fa_iters = (iters < 50) ? 50 : iters;
    for (const AttnCfg& c : cfgs) {
      const std::size_t qn = (std::size_t)c.n_heads * c.hd;
      const std::size_t kvn = (std::size_t)c.n_pos * c.n_kv_heads * c.hd;
      std::vector<float> hq(qn), hk(kvn), hv(kvn), hg(qn);
      fill_attn(hq, 0x1234567u + (std::uint32_t)c.n_pos);
      fill_attn(hk, 0x89abcdefu + (std::uint32_t)c.n_pos);
      fill_attn(hv, 0x5a5a5a5au + (std::uint32_t)c.n_pos);
      fill_attn(hg, 0x13579bdfu + (std::uint32_t)c.n_pos);
      std::vector<unsigned char> hmask;
      if (c.masked) {
        hmask.assign((std::size_t)c.n_pos, 0);
        for (int b = 0; b < c.n_pos / 64; ++b) {
          if (b % 4 != 0) continue;
          for (int p = b * 64; p < b * 64 + 64 && p < c.n_pos; ++p) hmask[(std::size_t)p] = 1;
        }
      }
      float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *dout = nullptr,
            *dy = nullptr;
      unsigned char* dmask = nullptr;
      ck(cudaMalloc(&dq, qn * 4), "fa q");
      ck(cudaMalloc(&dk, kvn * 4), "fa k");
      ck(cudaMalloc(&dv, kvn * 4), "fa v");
      ck(cudaMalloc(&dg, qn * 4), "fa gate");
      ck(cudaMalloc(&dout, qn * 4), "fa out");
      ck(cudaMalloc(&dy, qn * 4), "fa y");
      ck(cudaMemcpy(dq, hq.data(), qn * 4, cudaMemcpyHostToDevice), "fa q h2d");
      ck(cudaMemcpy(dk, hk.data(), kvn * 4, cudaMemcpyHostToDevice), "fa k h2d");
      ck(cudaMemcpy(dv, hv.data(), kvn * 4, cudaMemcpyHostToDevice), "fa v h2d");
      ck(cudaMemcpy(dg, hg.data(), qn * 4, cudaMemcpyHostToDevice), "fa gate h2d");
      if (!hmask.empty()) {
        ck(cudaMalloc(&dmask, hmask.size()), "fa mask");
        ck(cudaMemcpy(dmask, hmask.data(), hmask.size(), cudaMemcpyHostToDevice), "fa mask h2d");
      }
      const double ms = time_ms(
          [&] {
            gpu_full_attn(dq, dk, dv, (std::int64_t)c.n_pos, (std::int64_t)c.n_heads,
                          (std::int64_t)c.n_kv_heads, (std::int64_t)c.hd, dout, dg, dy, dmask,
                          nullptr);
          },
          2, fa_iters);
      const double bytes = 2.0 * (double)c.n_heads * (double)c.n_pos * (double)c.hd * 4.0;
      add_entry(c.name, "F32", bytes, ms);
      ck(cudaFree(dq), "f");
      ck(cudaFree(dk), "f");
      ck(cudaFree(dv), "f");
      ck(cudaFree(dg), "f");
      ck(cudaFree(dout), "f");
      ck(cudaFree(dy), "f");
      if (dmask != nullptr) ck(cudaFree(dmask), "f");
    }
  }

  // ---- 8b) M10-2（T-56）批量稠密 FullAttention：逐 token loop vs 单次 batch ----
  // 真实几何：n_heads=16, n_kv_heads=2, head_dim=256（GQA group=8）, pos_base=0，
  // keys/values 预填到 pos_base+ntok（分配 ntok_max=2048 行，各 ntok 用其前缀）。
  //   loop_ms  ：逐 token 调 gpu_full_attn（t=0..ntok-1，n_pos=t+1）整段总耗时；
  //   batch_ms ：单次 gpu_full_attn_batch_dense（pos_base=0, ntok）总耗时；
  //   bytes    ：逻辑 K+V 流量（每个 q head 读一遍 K/V，GQA 口径同 §4.2）
  //              = sum_t 2*n_heads*(t+1)*head_dim*4
  //              = 4*n_heads*head_dim*ntok*(ntok+1)。
  // 计时后校验两路 y 输出逐位一致（memcmp float），打印 bit_diff。
  {
    const int ntok_max = 2048;
    const std::int64_t n_heads = 16, n_kv_heads = 2, hd = 256;
    const std::int64_t q_dim = n_heads * hd;
    const std::int64_t kv_dim = n_kv_heads * hd;
    auto fill_prob = [](std::vector<float>& v, std::uint32_t seed, float amp) {
      std::uint32_t x = seed ? seed : 1u;
      for (float& f : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        f = (((float)(x & 0xffffffu) / 8388608.0f) - 1.0f) * amp;
      }
    };
    std::vector<float> hq((std::size_t)ntok_max * q_dim);
    std::vector<float> hg((std::size_t)ntok_max * q_dim);
    std::vector<float> hk((std::size_t)ntok_max * kv_dim);
    std::vector<float> hv((std::size_t)ntok_max * kv_dim);
    fill_prob(hq, 0x2468ace1u, 1.0f);
    fill_prob(hg, 0x13572468u, 2.0f);
    fill_prob(hk, 0x9e3779b9u, 1.0f);
    fill_prob(hv, 0x7f4a7c15u, 1.0f);
    float *dq = nullptr, *dg = nullptr, *dkeys = nullptr, *dvalues = nullptr;
    float *dy_loop = nullptr, *dy_batch = nullptr, *dout = nullptr;
    ck(cudaMalloc(&dq, hq.size() * sizeof(float)), "fa batch q");
    ck(cudaMalloc(&dg, hg.size() * sizeof(float)), "fa batch g");
    ck(cudaMalloc(&dkeys, hk.size() * sizeof(float)), "fa batch k");
    ck(cudaMalloc(&dvalues, hv.size() * sizeof(float)), "fa batch v");
    ck(cudaMalloc(&dy_loop, hq.size() * sizeof(float)), "fa batch yl");
    ck(cudaMalloc(&dy_batch, hq.size() * sizeof(float)), "fa batch yb");
    ck(cudaMalloc(&dout, (std::size_t)q_dim * sizeof(float)), "fa batch out");
    ck(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice), "fa bq");
    ck(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice), "fa bg");
    ck(cudaMemcpy(dkeys, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "fa bk");
    ck(cudaMemcpy(dvalues, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice),
       "fa bv");
    ck(cudaMemset(dy_loop, 0, hq.size() * sizeof(float)), "fa yl z");
    ck(cudaMemset(dy_batch, 0, hq.size() * sizeof(float)), "fa yb z");
    for (int ntok : {256, 512, 1024, 2048}) {
      const double bytes = 4.0 * (double)n_heads * (double)hd * (double)ntok * ((double)ntok + 1.0);
      const double loop_ms = time_ms(
          [&] {
            for (long long t = 0; t < (long long)ntok; ++t) {
              gpu_full_attn(dq + t * q_dim, dkeys, dvalues, t + 1, n_heads, n_kv_heads, hd, dout,
                            dg + t * q_dim, dy_loop + t * q_dim, nullptr, nullptr);
            }
          },
          2, iters);
      const double batch_ms = time_ms(
          [&] {
            gpu_full_attn_batch_dense(dq, q_dim, dkeys, dvalues, kv_dim, n_heads, n_kv_heads, hd,
                                      dg, q_dim, dy_batch, q_dim, (std::int64_t)ntok, 0,
                                      nullptr);
          },
          2, iters);
      // 逐位一致性：计时循环结束后设备缓冲已是最新输出，D2H 比较一次。
      ck(cudaDeviceSynchronize(), "fa batch sync");
      const std::size_t ny = (std::size_t)ntok * (std::size_t)q_dim;
      std::vector<float> yl(ny), yb(ny);
      ck(cudaMemcpy(yl.data(), dy_loop, ny * sizeof(float), cudaMemcpyDeviceToHost), "fa yl d2h");
      ck(cudaMemcpy(yb.data(), dy_batch, ny * sizeof(float), cudaMemcpyDeviceToHost),
         "fa yb d2h");
      long long bit_diff = 0;
      for (std::size_t i = 0; i < ny; ++i) {
        if (std::memcmp(&yl[i], &yb[i], sizeof(float)) != 0) ++bit_diff;
      }
      const std::string tag = std::to_string(ntok);
      add_entry("full_attn_loop_n" + tag, "F32", bytes, loop_ms);
      add_entry("full_attn_batch_n" + tag, "F32", bytes, batch_ms);
      std::printf("full_attn_batch ntok=%d loop_ms=%.4f batch_ms=%.4f speedup=%.3fx bit_diff=%lld\n",
                  ntok, loop_ms, batch_ms, loop_ms / batch_ms, bit_diff);
    }
    ck(cudaFree(dq), "f");
    ck(cudaFree(dg), "f");
    ck(cudaFree(dkeys), "f");
    ck(cudaFree(dvalues), "f");
    ck(cudaFree(dy_loop), "f");
    ck(cudaFree(dy_batch), "f");
    ck(cudaFree(dout), "f");
  }

  size_t free_after = 0, total_after = 0;
  ck(cudaMemGetInfo(&free_after, &total_after), "meminfo");
  const std::string load_after = gpu_mem_csv();
  // ---- JSON ----
  std::string json = "{\n";
  json += "  \"tool\": \"aerinfer-probe\",\n";
  json += "  \"device\": \"" + json_escape(prop.name) + "\",\n";
  json += "  \"cc\": \"" + std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\",\n";
  json += "  \"sm_count\": " + std::to_string(prop.multiProcessorCount) + ",\n";
  json += "  \"iters\": " + std::to_string(iters) + ",\n";
  json += "  \"peak_read_gbps\": " + std::to_string(peak_gbps) + ",\n";
  json += "  \"peak_read_gbps_best\": " + std::to_string(peak_best_gbps) + ",\n";
  json += "  \"baseline_375_gbps\": 375.0,\n";
  json += "  \"device_mem_free_before_bytes\": " + std::to_string(free_before) + ",\n";
  json += "  \"device_mem_free_after_bytes\": " + std::to_string(free_after) + ",\n";
  json += "  \"gpu_memory_used_before\": \"" + json_escape(load_before) + "\",\n";
  json += "  \"gpu_memory_used_after\": \"" + json_escape(load_after) + "\",\n";
  json += "  \"kernels\": [\n";
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const Entry& e = entries[i];
    json += "    {\"name\": \"" + e.name + "\", \"dtype\": \"" + e.dtype + "\", \"bytes\": " +
            std::to_string((long long)e.bytes) + ", \"ms\": " + std::to_string(e.ms) +
            ", \"gbps\": " + std::to_string(e.gbps) + ", \"pct_of_measured_peak\": " + std::to_string(e.pct_of_peak) +
            ", \"pct_of_375\": " + std::to_string(100.0 * e.gbps / kBaselineGbps) + "}";
    json += (i + 1 < entries.size()) ? ",\n" : "\n";
  }
  json += "  ]\n}\n";
  std::printf("%s", json.c_str());
  if (!out_path.empty()) {
    FILE* f = std::fopen(out_path.c_str(), "w");
    if (f) {
      std::fputs(json.c_str(), f);
      std::fclose(f);
    }
  }
  return 0;
}
