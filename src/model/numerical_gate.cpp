// SPDX-License-Identifier: Apache-2.0
// 数值门实现：误差分布与通过判定（口径见 numerical_gate.hpp）。
#include "numerical_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "pt10/types.hpp"

namespace pt10::model {
namespace {

double percentile(const std::vector<double>& sorted, double q) {
  if (sorted.empty()) return 0.0;
  if (q <= 0.0) return sorted.front();
  if (q >= 1.0) return sorted.back();
  const double idx = q * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace

NumericalGateReport compare_cpu_vs_gpu(const std::vector<float>& cpu, const std::vector<float>& gpu,
                                       const NumericalTolerance& tol) {
  if (cpu.size() != gpu.size()) {
    throw Error(Error::Code::Contract, "numerical gate: size mismatch",
                std::to_string(cpu.size()) + " vs " + std::to_string(gpu.size()));
  }
  NumericalGateReport report;
  report.compared = cpu.size();
  report.tolerance_policy =
      tol.bitwise ? "bitwise (block-quantized decode)"
                  : "F16 compute: max_rel<=" + std::to_string(tol.max_rel_err) +
                        " norm_rel<=" + std::to_string(tol.norm_rel_err);
  if (cpu.empty()) {
    report.passed = false;
    return report;
  }

  std::vector<double> rel_errs;
  rel_errs.reserve(cpu.size());
  double sum_abs = 0.0;
  double sum_rel = 0.0;
  double cpu_sq = 0.0;
  double diff_sq = 0.0;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    const float a = cpu[i];
    const float b = gpu[i];
    if (std::memcmp(&a, &b, sizeof(float)) != 0) {
      report.bitwise_mismatch = true;
      ++report.bitwise_mismatch_count;
    }
    const double abs_err = std::fabs(static_cast<double>(a) - static_cast<double>(b));
    const double denom = std::max(std::fabs(static_cast<double>(a)), tol.rel_floor);
    const double rel = abs_err / denom;
    rel_errs.push_back(rel);
    sum_abs += abs_err;
    sum_rel += rel;
    report.max_abs_err = std::max(report.max_abs_err, abs_err);
    report.max_rel_err = std::max(report.max_rel_err, rel);
    cpu_sq += static_cast<double>(a) * static_cast<double>(a);
    diff_sq += abs_err * abs_err;
  }
  report.mean_abs_err = sum_abs / static_cast<double>(cpu.size());
  report.mean_rel_err = sum_rel / static_cast<double>(cpu.size());
  report.norm_rel_err = std::sqrt(diff_sq) / std::max(std::sqrt(cpu_sq), 1.0e-12);
  std::sort(rel_errs.begin(), rel_errs.end());
  report.p50_rel_err = percentile(rel_errs, 0.50);
  report.p95_rel_err = percentile(rel_errs, 0.95);
  report.p99_rel_err = percentile(rel_errs, 0.99);

  if (tol.bitwise) {
    report.passed = !report.bitwise_mismatch;
  } else {
    report.passed =
        report.max_rel_err <= tol.max_rel_err && report.norm_rel_err <= tol.norm_rel_err;
  }
  return report;
}

}  // namespace pt10::model
