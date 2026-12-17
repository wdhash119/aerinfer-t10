// SPDX-License-Identifier: Apache-2.0
// 域内私有头：qwen4exp 家族的两个 ArchAdapter（MoE / Dense）。
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pt10/arch.hpp"

namespace pt10::arch {

/// role -> qwen4exp GGUF 张量名（MoE 与 Dense 共用同一命名规则）。
std::string qwen4exp_tensor_name(std::uint32_t layer, TensorRole role);

class Qwen4ExpMoEAdapter final : public ArchAdapter {
 public:
  ModelKind kind() const noexcept override { return ModelKind::Qwen4ExpMoE; }
  Profile build_profile(const GgufFile& file) const override;
  std::string tensor_name(const Profile& p, std::uint32_t layer,
                          TensorRole role) const override;
  std::vector<std::string> expert_tensor_names(const Profile& p, std::uint32_t layer,
                                               TensorRole role) const override;
  std::vector<std::string> required_tensors(const Profile& p) const override;
};

class Qwen4DenseAdapter final : public ArchAdapter {
 public:
  ModelKind kind() const noexcept override { return ModelKind::Qwen4Dense; }
  Profile build_profile(const GgufFile& file) const override;
  std::string tensor_name(const Profile& p, std::uint32_t layer,
                          TensorRole role) const override;
  std::vector<std::string> expert_tensor_names(const Profile& p, std::uint32_t layer,
                                               TensorRole role) const override;
  std::vector<std::string> required_tensors(const Profile& p) const override;
};

}  // namespace pt10::arch
