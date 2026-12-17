// SPDX-License-Identifier: Apache-2.0
// 临时桥接：Engine 基类 ctor/dtor 归 w-model 的 src/engine 所有（T-6 尚未开工）。
// 仅在 pt10_engine 目标不存在时由 src/server/CMakeLists.txt 编译进 pt10_server，
// 用 weak 符号让 w-model 落地后的强定义自动覆盖；不得在别处复制。
#include "pt10/engine.hpp"

namespace pt10 {

__attribute__((weak)) Engine::Engine() = default;
__attribute__((weak)) Engine::~Engine() = default;

}  // namespace pt10
