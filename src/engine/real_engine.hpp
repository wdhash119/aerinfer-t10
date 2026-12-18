// SPDX-License-Identifier: Apache-2.0
// 真实权重引擎（M2-5）：GgufWeightTable（M2-1，按需解码 + 单窗口缓存）驱动的前向，
// 供 Engine::create 的真实 bundle 分支与 pt10-serve --gguf 使用。
//
// 前向后端（单卡、单 rank）：
//   - kCpu：CpuReferenceModel（M2-1 已验；40 层整模一次 ~9 min，作为正确性回退）。
//   - kGpu：src/model/gpu_model.cu 的 gpu_forward_hc（M2-2b，逐层流式；只有 gpu_model.cu 编入
//           本构建时可用，否则 create 抛 Unsupported）。等价于 w-model 的实现，未做任何改写。
//   - kAuto：编译进了 GPU 后端就用 GPU，否则 CPU（可用环境变量 PT10_ENGINE_BACKEND=cpu|gpu|auto 覆盖）。
//
// 注意：本文件只消费 src/model 的公开接口（GgufWeightTable / CpuReferenceModel / gpu_model.hpp），
// 不改 src/model/**、不改冻结头 include/pt10/engine.hpp。
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "pt10/engine.hpp"
#include "pt10/parallel.hpp"

namespace pt10::engine {

/// 真实引擎的前向选择。
enum class RealBackend {
  kAuto,  ///< 编译进了 GPU 整模前向就用 GPU，否则 CPU
  kCpu,   ///< CPU 参考前向（CpuReferenceModel）
  kGpu,   ///< GPU 整模前向（gpu_model.cu 的 gpu_forward_hc）
};

/// "cpu" | "gpu" | "auto"（大小写不敏感；空/未知 -> kAuto）。
RealBackend parse_real_backend(const std::string& s);

/// 读环境变量 PT10_ENGINE_BACKEND（未设/空 -> kAuto）。
RealBackend real_backend_from_env();

struct RealEngineOptions {
  std::string model_path;        ///< .gguf 文件 / .gguf-bundle manifest / 含 GGUF 的目录
  std::string model_name;        ///< 空 = profile.model_name（GGUF general.name）
  std::uint32_t sampling_seed = 0;   ///< SamplingParams::seed == 0 时的默认采样 seed（0 -> 1234）
  const Tokenizer* tokenizer = nullptr;  ///< 可空；空时用 "<tok:id>" 作为解码片段
  std::uint32_t max_context = 0;     ///< 0 => profile.context_train
  std::uint32_t max_concurrency = 1;
  /// dry_run：只打开 bundle（mmap 头 + 张量目录 + Profile），不建前向、不解码权重；
  /// info() 可用，generate() 抛 Error{Unsupported}。
  bool dry_run = false;
  RealBackend backend = RealBackend::kAuto;
  /// 非空 = 多 rank TP 拓扑（tp2/tp4、pp==1；由 Engine::create 解析校验后填入）。
  /// 空 = 保持现有单进程路径不变。
  std::optional<parallel::Topology> tp_topology;
};

/// 打开真实 bundle 并构造 Engine。bundle 缺失抛 Error{Io}；GPU 后端未编入而要求 kGpu 抛 Error{Unsupported}。
std::unique_ptr<Engine> create_real_engine(RealEngineOptions opts);

}  // namespace pt10::engine
