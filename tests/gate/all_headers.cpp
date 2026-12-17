// SPDX-License-Identifier: Apache-2.0
// 头自洽门：每个公共头必须能单独编译，且全部头一起编译不冲突。
// 由 CTest 以 g++（主机）与 nvcc -arch=sm_75 两种入口各跑一次。
// owner: scaffold（w-infra 负责把它接进 CTest）

// 逐个单独 include 的检查由 CMake 为每个头生成一个 TU 完成；
// 这里只做「全量同时包含」的组合检查。
#include "pt10/api.hpp"
#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/engine.hpp"
#include "pt10/gguf.hpp"
#include "pt10/kv.hpp"
#include "pt10/parallel.hpp"
#include "pt10/ple.hpp"
#include "pt10/tensor.hpp"
#include "pt10/tokenizer.hpp"
#include "pt10/types.hpp"

#include <cstdio>
#include <type_traits>

int main() {
  // 只做最小的编译期检查，不链接实现（实现还不存在时这个门也要能过），
  // 所以这里不调用任何只声明未实现的函数。
  static_assert(static_cast<int>(pt10::DType::F16) != static_cast<int>(pt10::DType::BF16), "");
  static_assert(pt10::arch::ModelKind::Qwen4Dense != pt10::arch::ModelKind::Unknown, "");

  pt10::Shape shape{2, 3, 4};
  const std::size_t ndim = shape.dims.size();
  pt10::SamplingParams params;
  pt10::api::GenerationRequest request;
  request.sampling = params;

  std::printf("pt10 headers ok: ndim=%zu greedy=%d kind=%d\n", ndim,
              static_cast<int>(params.greedy()), static_cast<int>(request.family));
  return 0;
}
