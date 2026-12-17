// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/kernels/cuda/lmhead_prune_sm75.cu (+ engine/include/strata/kernels/lmhead_prune_sm75.hpp) @ a8dc9f388181be32e863747226e333b640d8c99a
//
// sm_75 词表裁剪贪心 argmax（移植自 shale MIT，接口适配 pt10::kernels）。
// 两阶段：PlaneA 粗索引 + 精确 Q6_K 候选复算；原 Q6_K output.weight 不被修改。
// STRICTLY greedy (temperature == 0), 1 <= T <= 8。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::kernels {

struct Likeliest;

struct LmHeadPruneSm75GraphEntry {
  int T = 0;
  const float* h_ptr = nullptr;
  void* picks_ptr = nullptr;
  void* graph_exec = nullptr;
};

struct LmHeadPruneSm75State {
  bool ready = false;
  bool is_soa = false;
  int n_out = 0;
  int n_in = 0;
  int n_sb = 0;
  int n_tiles = 0;
  const void* q6k_orig = nullptr;
  void* planeA = nullptr;
  void* d_xq = nullptr;
  void* d_pact = nullptr;
  void* d_ws = nullptr;
  void* d_ub = nullptr;
  void* d_surv = nullptr;
  LmHeadPruneSm75GraphEntry graphs[16] = {};
  int n_graphs = 0;
};

/// 是否可用（仅 sm_75 且未被环境变量 STRATA_LMHEAD_PRUNE_SM75=0 关闭）。
bool lmhead_prune_sm75_available();

/// 从只读 Q6_K output.weight（n_out × n_in）构建粗索引并分配工作区。成功返回 true。
bool lmhead_prune_sm75_init(LmHeadPruneSm75State* st, const void* output_q6k, int n_out, int n_in, void* stream);

/// 切换 SoA 权重视图（v0 未启用，保留上游接口）。
void lmhead_prune_sm75_set_soa(LmHeadPruneSm75State* st, bool on);

/// 释放 init 分配的设备内存。
void lmhead_prune_sm75_destroy(LmHeadPruneSm75State* st);

/// 100% 精确贪心 argmax（与稠密 Q6_K decode 0-ULP 对齐），T ∈ [1, 8]，写 T 个 Likeliest 到 d_picks。
/// 不满足几何/资源条件时返回 false 且不启动内核。
bool lmhead_prune_sm75_picks(LmHeadPruneSm75State* st, const float* h, Likeliest* d_picks, int T, void* stream);

}  // namespace pt10::kernels
