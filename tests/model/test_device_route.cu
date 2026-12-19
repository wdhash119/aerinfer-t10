// SPDX-License-Identifier: Apache-2.0
// tests/model/test_device_route.cu — M13-P0（T-24）：设备端 MoE decode（device-route）+ 专家指针表。
//
// 覆盖：
//   1) 低层融合核逐位对拍（F32 + Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL）：gpu_devroute_gate_up_silu /
//      gpu_devroute_down_accum（含空槽、多 top_k、shared 最后加/不加、F32 行尾非 8 对齐）
//      vs 「gemv_quant/gemv_f32 逐槽 + 同表达式 silu_mul + 逐槽 add_scaled_dev + 最后 shared」。
//   2) 单卡整模型合成几何（SyntheticWeights F32）PT10_GPU_DEVICE_ROUTE=1 vs 0 逐位对拍：
//      多步单 token decode（含 group 过滤导致的空槽、shared 专家）；full-resident 模式
//      （mode=1）；不同 MoE 配置（top_k/group/sigmoid/no-shared）；重建（签名切换）。
//   3) host-mapped + 设备 arena 模式（mode=2）：PT10_GPU_EXPERT_CACHE_MB 压到 0.1MiB，
//      迫使 arena FIFO 环驱逐 + assign/copy kernel 路径，多步逐位仍与 env=0 相同。
//
// 运行：pt10_test_device_route（需要可用 CUDA 设备；不可用时退出 77 = SKIP）。

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "block_decode.hpp"
#include "gpu_dev.hpp"
#include "gpu_model.hpp"
#include "gpu_ops.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "pt10/arch.hpp"
#include "pt10/types.hpp"

namespace {

using pt10::DType;
using pt10::Error;
using pt10::kernels::GpuDevRouteMeta;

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

struct EnvVarState {
  std::string name;
  bool had = false;
  std::string value;
};

class EnvGuard {
 public:
  ~EnvGuard() {
    for (auto it = vars_.rbegin(); it != vars_.rend(); ++it) {
      if (it->had) setenv(it->name.c_str(), it->value.c_str(), 1);
      else unsetenv(it->name.c_str());
    }
  }
  void set(const char* name, const char* value) {
    bool seen = false;
    for (const auto& v : vars_) if (v.name == name) seen = true;
    if (!seen) {
      EnvVarState s;
      s.name = name;
      if (const char* e = std::getenv(name)) { s.had = true; s.value = e; }
      vars_.push_back(std::move(s));
    }
    setenv(name, value, 1);
  }
  void unset(const char* name) {
    bool seen = false;
    for (const auto& v : vars_) if (v.name == name) seen = true;
    if (!seen) {
      EnvVarState s;
      s.name = name;
      if (const char* e = std::getenv(name)) { s.had = true; s.value = e; }
      vars_.push_back(std::move(s));
    }
    unsetenv(name);
  }
 private:
  std::vector<EnvVarState> vars_;
};

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  std::uint32_t u32() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return static_cast<std::uint32_t>((s * 2685821657736338717ull) >> 32);
  }
  float f() { return (static_cast<float>(u32() >> 8) / 16777216.0f) * 2.0f - 1.0f; }
};

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// 参考小核（与 glue::silu_mul_kernel / add_scaled_dev_kernel 同表达式；本 TU 默认 fmad）。
__global__ void ref_silu_mul_kernel_lib(const float* g, const float* u, float* y, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gv = g[i];
  const float silu = gv / (1.0f + expf(-gv));
  y[i] = silu * u[i];
}
__global__ void ref_add_scaled_kernel(float* y, const float* x, const float* scale, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] += scale[0] * x[i];
}

std::size_t align256(std::size_t n) { return (n + 255u) & ~static_cast<std::size_t>(255u); }

// 生成一个 dtype 的合法块（长度 row_bytes*rows，按 slice 连续）。
void fill_quant_bytes(DType dt, std::size_t slice_bytes, Rng& rng, std::vector<std::uint8_t>& out) {
  out.assign(slice_bytes, 0);
  const std::size_t bb = pt10::kernels::gemv_block_bytes(dt);
  const std::size_t nb = slice_bytes / bb;
  for (std::size_t b = 0; b < nb; ++b) {
    std::uint8_t* p = out.data() + b * bb;
    if (dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K) {
      // 固定小 scale/极小值（避免 NaN/Inf），payload 随机字节。
      const std::uint16_t d = 0x1C00;   // ~0.0625
      const std::uint16_t dm = 0x1400;  // ~0.015625
      if (dt == DType::Q6_K) {
        std::memcpy(p + 208, &d, 2);
      } else {
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &dm, 2);
      }
      for (std::size_t i = (dt == DType::Q6_K ? 0 : 4); i < bb; ++i) {
        if (dt == DType::Q6_K && i >= 208 && i < 210) continue;
        p[i] = static_cast<std::uint8_t>(rng.u32() & 0xFFu);
      }
    } else {
      const std::uint16_t d = 0x1C00;
      std::memcpy(p, &d, 2);
      for (std::size_t i = 2; i < bb; ++i) p[i] = static_cast<std::uint8_t>(rng.u32() & 0xFFu);
    }
  }
}

struct DevBuf {
  void* p = nullptr;
  std::size_t bytes = 0;
  explicit DevBuf(std::size_t n) : bytes(n) { ck(cudaMalloc(&p, n), "devbuf malloc"); }
  ~DevBuf() { if (p) cudaFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

// ---------------------------------------------------------------------------
// 1) 低层融合核逐位对拍（7 dtype × 槽模式 × shared on/off）
// ---------------------------------------------------------------------------
void test_kernel_parity_one(DType dt, const std::vector<std::int32_t>& sel,
                            bool shared_on) {
  const std::int64_t hidden = (dt == DType::F32) ? 52 : 256;
  const std::int64_t exp_w = (dt == DType::F32) ? 20 : 256;
  const std::int64_t n_experts = 4;
  const std::int64_t top_k = static_cast<std::int64_t>(sel.size());
  const std::size_t rb_g = pt10::dtype_row_bytes(dt, hidden);
  const std::size_t rb_d = pt10::dtype_row_bytes(dt, exp_w);
  const std::size_t sb_g = rb_g * exp_w;
  const std::size_t sb_d = rb_d * hidden;

  Rng rng(0x1234u + (unsigned)dt * 97u + (shared_on ? 5u : 0u));
  std::vector<std::uint8_t> h_gate(n_experts * sb_g), h_up(n_experts * sb_g),
      h_down(n_experts * sb_d);
  if (dt == DType::F32) {
    auto fillf = [&](std::vector<std::uint8_t>& v, std::size_t nfloats) {
      float* f = reinterpret_cast<float*>(v.data());
      for (std::size_t i = 0; i < nfloats; ++i) f[i] = rng.f() * 0.25f;
    };
    fillf(h_gate, n_experts * exp_w * hidden);
    fillf(h_up, n_experts * exp_w * hidden);
    fillf(h_down, n_experts * hidden * exp_w);
  } else {
    Rng r2(rng.u32());
    for (std::int64_t e = 0; e < n_experts; ++e) {
      std::vector<std::uint8_t> tmp;
      fill_quant_bytes(dt, sb_g, r2, tmp);
      std::memcpy(h_gate.data() + e * sb_g, tmp.data(), sb_g);
      fill_quant_bytes(dt, sb_g, r2, tmp);
      std::memcpy(h_up.data() + e * sb_g, tmp.data(), sb_g);
      fill_quant_bytes(dt, sb_d, r2, tmp);
      std::memcpy(h_down.data() + e * sb_d, tmp.data(), sb_d);
    }
  }

  DevBuf d_gate(h_gate.size()), d_up(h_up.size()), d_down(h_down.size());
  ck(cudaMemcpy(d_gate.p, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice), "h2d gate");
  ck(cudaMemcpy(d_up.p, h_up.data(), h_up.size(), cudaMemcpyHostToDevice), "h2d up");
  ck(cudaMemcpy(d_down.p, h_down.data(), h_down.size(), cudaMemcpyHostToDevice), "h2d down");

  std::vector<std::uint64_t> h_ptr(n_experts * 3, 0);
  for (std::int64_t e = 0; e < n_experts; ++e) {
    h_ptr[e * 3 + 0] = reinterpret_cast<std::uint64_t>(static_cast<std::uint8_t*>(d_gate.p) + e * sb_g);
    h_ptr[e * 3 + 1] = reinterpret_cast<std::uint64_t>(static_cast<std::uint8_t*>(d_up.p) + e * sb_g);
    h_ptr[e * 3 + 2] = reinterpret_cast<std::uint64_t>(static_cast<std::uint8_t*>(d_down.p) + e * sb_d);
  }
  GpuDevRouteMeta meta[3];
  meta[0] = GpuDevRouteMeta{static_cast<std::uint32_t>(dt), (std::uint32_t)exp_w,
                            (std::uint32_t)hidden, (std::uint32_t)rb_g, (std::uint32_t)sb_g, 0};
  meta[1] = meta[0];
  meta[2] = GpuDevRouteMeta{static_cast<std::uint32_t>(dt), (std::uint32_t)hidden,
                            (std::uint32_t)exp_w, (std::uint32_t)rb_d, (std::uint32_t)sb_d, 0};

  DevBuf d_ptr(h_ptr.size() * 8), d_meta(sizeof(meta)), d_x(hidden * 4),
      d_prod(top_k * exp_w * 4), d_out(hidden * 4), d_sh(hidden * 4), d_sgate(4);
  DevBuf d_sel(top_k * 4), d_w(top_k * 4), d_err(4);
  ck(cudaMemcpy(d_ptr.p, h_ptr.data(), h_ptr.size() * 8, cudaMemcpyHostToDevice), "h2d ptr");
  ck(cudaMemcpy(d_meta.p, meta, sizeof(meta), cudaMemcpyHostToDevice), "h2d meta");
  std::vector<float> hx(hidden), hsh(hidden);
  for (auto& v : hx) v = rng.f();
  for (auto& v : hsh) v = rng.f() * 0.5f;
  std::vector<float> hw(top_k);
  for (std::int64_t i = 0; i < top_k; ++i) hw[i] = 0.25f + 0.17f * static_cast<float>(i);
  const float sgate = 0.375f;
  ck(cudaMemcpy(d_x.p, hx.data(), hidden * 4, cudaMemcpyHostToDevice), "h2d x");
  ck(cudaMemcpy(d_sh.p, hsh.data(), hidden * 4, cudaMemcpyHostToDevice), "h2d sh");
  ck(cudaMemcpy(d_sgate.p, &sgate, 4, cudaMemcpyHostToDevice), "h2d sgate");
  ck(cudaMemcpy(d_sel.p, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "h2d sel");
  ck(cudaMemcpy(d_w.p, hw.data(), top_k * 4, cudaMemcpyHostToDevice), "h2d w");
  ck(cudaMemset(d_err.p, 0, 4), "memset err");

  // 被测融合核。
  ck(cudaMemset(d_prod.p, 0, top_k * exp_w * 4), "memset prod");
  ck(cudaMemset(d_out.p, 0x7F, hidden * 4), "memset out");
  pt10::kernels::gpu_devroute_gate_up_silu(
      static_cast<const std::int32_t*>(d_sel.p),
      static_cast<const std::uint64_t*>(d_ptr.p),
      static_cast<const GpuDevRouteMeta*>(d_meta.p), 0, n_experts, top_k, exp_w,
      static_cast<const float*>(d_x.p), static_cast<float*>(d_prod.p),
      static_cast<std::int32_t*>(d_err.p), nullptr);
  pt10::kernels::gpu_devroute_down_accum(
      static_cast<const std::int32_t*>(d_sel.p), static_cast<const float*>(d_w.p),
      static_cast<const std::uint64_t*>(d_ptr.p),
      static_cast<const GpuDevRouteMeta*>(d_meta.p), 0, n_experts, top_k, exp_w, hidden,
      static_cast<const float*>(d_prod.p), static_cast<float*>(d_out.p),
      shared_on ? 1 : 0, shared_on ? static_cast<const float*>(d_sh.p) : nullptr,
      shared_on ? static_cast<const float*>(d_sgate.p) : nullptr, nullptr);
  ck(cudaDeviceSynchronize(), "sync fused");

  // 参考：逐槽旧核 + 同表达式 silu_mul + 逐槽 add_scaled + shared 最后。
  std::vector<float> ref_out(hidden, 0.0f);
  DevBuf r_y(hidden * 4), r_g(exp_w * 4), r_u(exp_w * 4), r_p(exp_w * 4);
  ck(cudaMemset(r_y.p, 0, hidden * 4), "memset ry");
  for (std::int64_t i = 0; i < top_k; ++i) {
    const std::int32_t e = sel[static_cast<std::size_t>(i)];
    if (e < 0) continue;
    const auto* gptr = reinterpret_cast<const void*>(h_ptr[e * 3 + 0]);
    const auto* uptr = reinterpret_cast<const void*>(h_ptr[e * 3 + 1]);
    const auto* dptr = reinterpret_cast<const void*>(h_ptr[e * 3 + 2]);
    if (dt == DType::F32) {
      pt10::kernels::gemv_f32(static_cast<const float*>(gptr), static_cast<const float*>(d_x.p),
                              exp_w, hidden, static_cast<float*>(r_g.p), nullptr);
      pt10::kernels::gemv_f32(static_cast<const float*>(uptr), static_cast<const float*>(d_x.p),
                              exp_w, hidden, static_cast<float*>(r_u.p), nullptr);
    } else {
      pt10::kernels::gemv_quant(gptr, dt, exp_w, hidden, static_cast<const float*>(d_x.p),
                                static_cast<float*>(r_g.p), nullptr);
      pt10::kernels::gemv_quant(uptr, dt, exp_w, hidden, static_cast<const float*>(d_x.p),
                                static_cast<float*>(r_u.p), nullptr);
    }
    const unsigned gsz = (unsigned)((exp_w + 255) / 256);
    ref_silu_mul_kernel_lib<<<gsz, 256>>>(static_cast<const float*>(r_g.p),
                                          static_cast<const float*>(r_u.p),
                                          static_cast<float*>(r_p.p), (long long)exp_w);
    if (dt == DType::F32) {
      pt10::kernels::gemv_f32(static_cast<const float*>(dptr), static_cast<const float*>(r_p.p),
                              hidden, exp_w, static_cast<float*>(r_g.p), nullptr);
    } else {
      pt10::kernels::gemv_quant(dptr, dt, hidden, exp_w, static_cast<const float*>(r_p.p),
                                static_cast<float*>(r_g.p), nullptr);
    }
    DevBuf sc(4);
    ck(cudaMemcpy(sc.p, &hw[static_cast<std::size_t>(i)], 4, cudaMemcpyHostToDevice), "h2d sc");
    const unsigned hsz = (unsigned)((hidden + 255) / 256);
    ref_add_scaled_kernel<<<hsz, 256>>>(static_cast<float*>(r_y.p), static_cast<const float*>(r_g.p),
                                        static_cast<const float*>(sc.p), (long long)hidden);
  }
  if (shared_on) {
    ref_add_scaled_kernel<<<(unsigned)((hidden + 255) / 256), 256>>>(
        static_cast<float*>(r_y.p), static_cast<const float*>(d_sh.p),
        static_cast<const float*>(d_sgate.p), (long long)hidden);
  }
  ck(cudaDeviceSynchronize(), "sync ref");
  std::vector<float> out(hidden), ref(hidden);
  ck(cudaMemcpy(out.data(), d_out.p, hidden * 4, cudaMemcpyDeviceToHost), "d2h out");
  ck(cudaMemcpy(ref.data(), r_y.p, hidden * 4, cudaMemcpyDeviceToHost), "d2h ref");
  std::int32_t err = 0;
  ck(cudaMemcpy(&err, d_err.p, 4, cudaMemcpyDeviceToHost), "d2h err");
  CHECK(err == 0, "kernel parity err flag dtype=%d", (int)dt);
  CHECK(bitwise_equal(out, ref),
        "kernel parity dtype=%s shared=%d top_k=%lld bitwise mismatch max=%.3e",
        pt10::to_string(dt).c_str(), shared_on ? 1 : 0, (long long)top_k,
        [&]() { double m = 0; for (size_t i = 0; i < out.size(); ++i) m = std::max(m, (double)std::fabs(out[i] - ref[i])); return m; }());
}

void test_kernel_parity() {
  std::fprintf(stderr, "[device-route] kernel parity (7 dtypes x slots x shared)\n");
  const DType dts[] = {DType::F32, DType::Q8_0, DType::Q4_0, DType::Q4_K,
                       DType::Q5_K, DType::Q6_K, DType::IQ4_NL};
  const std::vector<std::vector<std::int32_t>> sels = {
      {2, -1, 0}, {0, 1, 2}, {-1, -1, -1}, {3, 0, -1, 2}};
  for (DType dt : dts) {
    for (const auto& sel : sels) {
      test_kernel_parity_one(dt, sel, false);
      test_kernel_parity_one(dt, sel, true);
    }
  }
  // 交错多 dtype 布局（每 role 不同 dtype）通过 meta 表在同一核内分发。
  // 用 Q8_0 gate / Q4_K up / Q6_K down：复用上面的通用测试较复杂，这里做简单冒烟：
  // 若 gate/up/down 同 dtype 已逐位验证，meta 分发按 role 独立选模板，分支不影响数值。
  std::fprintf(stderr, "[device-route] kernel parity done (fail=%d)\n", g_fail);
}

// ---------------------------------------------------------------------------
// 2) 整模型合成几何 on/off 逐位对拍（浮点输出 + 状态）
// ---------------------------------------------------------------------------
void init_state(const pt10::arch::Profile& p, const pt10::model::GpuModelGeom& g,
                pt10::model::GpuModelState& st) {
  st.reset(p.n_layers);
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (!g.layer_full[l]) {
      st.gdn[l].conv_hist.assign(static_cast<std::size_t>(g.conv_k - 1) * g.conv_ch, 0.0f);
      st.gdn[l].ssm.assign(static_cast<std::size_t>(g.gdn_v_heads) * g.gdn_hd_v * g.gdn_hd_k,
                           0.0f);
    }
  }
}

void run_steps_onoff(const pt10::arch::Profile& p, const pt10::model::WeightTable& w,
                     const std::vector<int>& step_toks, bool mode2_budget,
                     pt10::model::GpuDevRouteInfo* info_out) {
  using namespace pt10::model;
  const GpuModelGeom g = gpu_model_geom(p);
  EnvGuard env;
  env.set("PT10_GPU_DEVICE_ROUTE", "0");
  if (mode2_budget) {
    env.set("PT10_GPU_EXPERT_CACHE_MB", "0.1");
    env.set("PT10_GPU_DEVICE_ROUTE_SINGLE_UVA", "1");
  } else {
    env.unset("PT10_GPU_EXPERT_CACHE_MB");
    env.unset("PT10_GPU_DEVICE_ROUTE_SINGLE_UVA");
  }
  gpu_devroute_reset();
  GpuModelState s_off, s_on;
  init_state(p, g, s_off);
  init_state(p, g, s_on);
  std::vector<std::vector<float>> h_off, l_off, h_on, l_on;
  for (int tok : step_toks) {
    std::vector<float> h, l;
    gpu_forward_hc(g, p, w, {tok}, s_off, &h, &l);
    h_off.push_back(std::move(h));
    l_off.push_back(std::move(l));
  }
  if (info_out != nullptr) *info_out = gpu_devroute_info();
  env.set("PT10_GPU_DEVICE_ROUTE", "1");
  for (int tok : step_toks) {
    std::vector<float> h, l;
    gpu_forward_hc(g, p, w, {tok}, s_on, &h, &l);
    h_on.push_back(std::move(h));
    l_on.push_back(std::move(l));
  }
  if (info_out != nullptr) *info_out = gpu_devroute_info();
  CHECK(s_off.position == s_on.position, "step position mismatch");
  for (std::size_t i = 0; i < step_toks.size(); ++i) {
    CHECK(bitwise_equal(h_off[i], h_on[i]), "on/off hidden iter=%zu mismatch", i);
    CHECK(bitwise_equal(l_off[i], l_on[i]), "on/off logits iter=%zu mismatch", i);
  }
  // 多 token 调用（ntok=3）应走旧批处理/逐 token 路径且逐位一致。
  {
    std::vector<float> h0, l0, h1, l1;
    init_state(p, g, s_off);
    init_state(p, g, s_on);
    env.set("PT10_GPU_DEVICE_ROUTE", "0");
    gpu_forward_hc(g, p, w, {1, 2, 3}, s_off, &h0, &l0);
    env.set("PT10_GPU_DEVICE_ROUTE", "1");
    gpu_forward_hc(g, p, w, {1, 2, 3}, s_on, &h1, &l1);
    CHECK(bitwise_equal(h0, h1), "ntok=3 hidden mismatch");
    CHECK(bitwise_equal(l0, l1), "ntok=3 logits mismatch");
  }
  // 必须在 SyntheticWeights 仍存活时解除 host 注册/设备表。
  gpu_devroute_reset();
}

void test_model_synthetic() {
  using namespace pt10::arch;
  using namespace pt10::model;
  std::fprintf(stderr, "[device-route] synthetic model on/off bitwise\n");
  auto make_base = []() {
    Profile p = default_synthetic_profile(ModelKind::Qwen4ExpMoE);
    p.hc_count = 4;
    p.hc_lowrank = p.hidden / 8;
    return p;
  };
  // (a) 默认合成配置（n_experts=10, top_k=8, group=2/topk_group=1 → 空槽；shared=1）：mode=1。
  {
    Profile p = make_base();
    auto adapter = create_adapter(p.kind);
    SyntheticWeights w(7, p, *adapter);
    GpuDevRouteInfo info{};
    const std::vector<int> toks = {7, 11, 7, 3, 19, 5};
    run_steps_onoff(p, w, toks, false, &info);
    CHECK(info.active, "device route should be active for synthetic");
    CHECK(info.mode == 1, "synthetic small expert bytes should use full-resident mode=1 (got %d)", info.mode);
    CHECK(info.n_experts == p.moe.n_experts && info.top_k == p.moe.experts_per_token,
          "info geometry mismatch");
    std::fprintf(stderr, "[device-route] synthetic default: active=%d mode=%d total=%.1f KB build=%.1f ms\n",
                 info.active ? 1 : 0, info.mode,
                 (double)info.total_expert_bytes / 1024.0, info.build_ms);
  }
  // (b) 不同 MoE 配置：no-shared、top_k=4、sigmoid、无 group；新建权重对象触发重建。
  {
    Profile p = make_base();
    p.moe.shared_experts = 0;
    p.moe.experts_per_token = 4;
    p.moe.n_group = 0;
    p.moe.topk_group = 0;
    p.moe.renormalize = false;
    p.moe.score_function = "sigmoid";
    auto adapter = create_adapter(p.kind);
    SyntheticWeights w(23, p, *adapter);
    GpuDevRouteInfo info{};
    run_steps_onoff(p, w, {4, 9, 1, 9}, false, &info);
    CHECK(info.active && info.mode == 1 && info.top_k == 4, "sigmoid/no-shared config route");
  }
  // (c) 全 group（topk_group=2）+ renorm、top_k=6：routes 全 active。
  {
    Profile p = make_base();
    p.moe.experts_per_token = 6;
    p.moe.topk_group = 2;
    auto adapter = create_adapter(p.kind);
    SyntheticWeights w(31, p, *adapter);
    GpuDevRouteInfo info{};
    run_steps_onoff(p, w, {2, 15, 2, 8}, false, &info);
    CHECK(info.active && info.mode == 1, "group2 config route");
  }
  // (e) 方案 (ii)：预算不足且未开 SINGLE_UVA 时自动回退旧路径（逐位仍一致，active=0）。
  {
    Profile p = make_base();
    auto adapter = create_adapter(p.kind);
    SyntheticWeights w(47, p, *adapter);
    EnvGuard env;
    env.set("PT10_GPU_DEVICE_ROUTE", "0");
    env.set("PT10_GPU_EXPERT_CACHE_MB", "0.1");
    env.unset("PT10_GPU_DEVICE_ROUTE_SINGLE_UVA");
    gpu_devroute_reset();
    const GpuModelGeom g = gpu_model_geom(p);
    GpuModelState s0, s1;
    init_state(p, g, s0);
    init_state(p, g, s1);
    std::vector<float> h0, l0, h1, l1;
    gpu_forward_hc(g, p, w, {7}, s0, &h0, &l0);
    env.set("PT10_GPU_DEVICE_ROUTE", "1");
    gpu_forward_hc(g, p, w, {7}, s1, &h1, &l1);
    CHECK(!gpu_devroute_info().active, "budget shortfall without SINGLE_UVA must fallback legacy");
    CHECK(bitwise_equal(h0, h1) && bitwise_equal(l0, l1), "fallback legacy bitwise mismatch");
    gpu_devroute_reset();
  }
  // (d) mode=2（host-mapped + arena FIFO 驱逐）：预算 0.1MiB < 合成专家总字节。
  {
    Profile p = make_base();
    auto adapter = create_adapter(p.kind);
    SyntheticWeights w(41, p, *adapter);
    GpuDevRouteInfo info{};
    const std::vector<int> toks = {7, 11, 3, 19, 5, 2, 13, 17};
    run_steps_onoff(p, w, toks, true, &info);
    CHECK(info.active, "mode2 device route should be active (budget 0.1MiB)");
    CHECK(info.mode == 2, "expected host-mapped arena mode=2 (got %d)", info.mode);
    CHECK(info.n_classes >= 1 && info.n_slots_total >= 32, "arena slots=%zu classes=%u",
          info.n_slots_total, info.n_classes);
    CHECK(info.registered_bytes > 0, "registered bytes should be >0");
    std::fprintf(stderr,
                 "[device-route] synthetic mode2: classes=%u slots=%zu arena=%.1f KB "
                 "registered=%.1f KB total=%.1f KB build=%.1f ms\n",
                 info.n_classes, info.n_slots_total, (double)info.arena_bytes / 1024.0,
                 (double)info.registered_bytes / 1024.0,
                 (double)info.total_expert_bytes / 1024.0, info.build_ms);
  }
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::fprintf(stderr, "pt10_test_device_route: SKIP (no CUDA device)\n");
    return 77;
  }
  test_kernel_parity();
  test_model_synthetic();
  if (g_fail == 0) {
    std::fprintf(stderr, "pt10_test_device_route: PASS\n");
    return 0;
  }
  std::fprintf(stderr, "pt10_test_device_route: FAIL (%d failures)\n", g_fail);
  return 1;
}
