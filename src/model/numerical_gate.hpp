// SPDX-License-Identifier: Apache-2.0
// 数值门留位：GPU 前向 vs CPU 参考前向的对拍接口与误差口径（本轮不实现 GPU 路径）。
//
// 谁调用：tests/integration（T-8）在 1-2 层真实权重上，用 model::CpuReferenceModel 跑出
// 逐层 / 最终 hidden 或 logits 的 float 序列，与 GPU 前向对应输出一起传入 compare_cpu_vs_gpu；
// 误差分布（max/mean/p50/p95/p99 相对误差、norm 相对误差、bitwise 差异标志）由 report 携带。
// 口径（docs/CONTRACTS.md 三·1）：
//   - 块量化解码：逐位一致（tol.bitwise = true）；
//   - F16 计算路径：相对误差 <= 1e-2，并报误差分布（tol.max_rel_err / tol.norm_rel_err 缺省 1e-2）。
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace pt10::model {

struct NumericalTolerance {
  double max_rel_err = 1.0e-2;
  double norm_rel_err = 1.0e-2;
  bool bitwise = false;
  double rel_floor = 1.0e-6;  ///< 相对误差分母下限，避免 |ref|≈0 放大
};

struct NumericalGateReport {
  std::size_t compared = 0;
  bool bitwise_mismatch = false;
  std::size_t bitwise_mismatch_count = 0;
  double max_abs_err = 0.0;
  double mean_abs_err = 0.0;
  double max_rel_err = 0.0;
  double mean_rel_err = 0.0;
  double p50_rel_err = 0.0;
  double p95_rel_err = 0.0;
  double p99_rel_err = 0.0;
  double norm_rel_err = 0.0;  ///< ||cpu - gpu||_2 / max(||cpu||_2, 1e-12)
  bool passed = false;
  std::string tolerance_policy;
};

/// cpu 是参考（分母取 cpu），gpu 是被检输出。长度不等抛 Error{Contract}。
NumericalGateReport compare_cpu_vs_gpu(const std::vector<float>& cpu, const std::vector<float>& gpu,
                                       const NumericalTolerance& tol = {});

}  // namespace pt10::model
