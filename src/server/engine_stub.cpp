// SPDX-License-Identifier: Apache-2.0
// 临时桥接：Engine 基类 ctor/dtor 归 w-model 的 src/engine 所有。
// 只在 pt10_engine 目标不存在时由 src/server/CMakeLists.txt 编译进 pt10_server（if/else 二选一）。
// 这里故意**不用 weak**：weak 会在“stub 与 pt10_engine 同时存在”时静默胜出（静态库按需抽取：
// weak 定义先满足未定义符号，pt10_engine.a 的成员根本不会被拉进来），把 w-model 的强定义默默遮掉。
// 去掉 weak 后，一旦两边定义同时进入链接就是 duplicate symbol 链接错误；但请注意归档语义：
// 只要 stub 仍以 .o 形式列在链接行上，它仍会先满足符号而引擎归档成员不被抽取（实测 rc=0 无 duplicate），
// 所以**真正的互斥靠 src/server/CMakeLists.txt 里的 if/else 二选一**，本文件只是它兼容不存在时的兜底。
// 不得在别处复制。
#include "pt10/engine.hpp"

namespace pt10 {

Engine::Engine() = default;
Engine::~Engine() = default;

}  // namespace pt10
