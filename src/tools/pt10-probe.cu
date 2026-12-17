// SPDX-License-Identifier: Apache-2.0
// pt10-probe：在 T10 上实测每个内核的 GB/s 与占实测峰值带宽的比例，输出 JSON。
// 用法：pt10-probe [--iters N] [--out /path/probe.json]
// 禁止拿文档数字交差：peak 与每内核 GB/s 全部来自本机 cudaEvent 计时。
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

  size_t free_after = 0, total_after = 0;
  ck(cudaMemGetInfo(&free_after, &total_after), "meminfo");
  const std::string load_after = gpu_mem_csv();

  // ---- JSON ----
  std::string json = "{\n";
  json += "  \"tool\": \"pt10-probe\",\n";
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
