// SPDX-License-Identifier: Apache-2.0
// 仅链接进 tests/engine：满足 pt10_arch 里 profile_gguf.o 对 GgufFile 访问器的符号需求，
// 让本测试目标保持纯主机侧 g++（不链接 pt10_gguf / pt10_tensor，不触发 nvcc）。
// 本测试从不打开真实 GGUF，不会调用这些桩。与 tests/arch/gguf_link_stubs.cpp 同一模式。
#include "pt10/gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace pt10 {

namespace {
[[noreturn]] void unreachable_stub() {
  throw Error(Error::Code::Internal, "tests/engine: GGUF stub called (no pt10_gguf linked)");
}
}  // namespace

std::string GgufFile::architecture() const { unreachable_stub(); }
std::string GgufFile::model_name() const { unreachable_stub(); }
bool GgufFile::has(std::string_view) const noexcept { return false; }
std::string GgufFile::get_string(std::string_view, const std::string&) const {
  unreachable_stub();
}
std::int64_t GgufFile::get_i64(std::string_view, std::int64_t) const { unreachable_stub(); }
float GgufFile::get_f32(std::string_view, float) const { unreachable_stub(); }
bool GgufFile::get_bool(std::string_view, bool) const { unreachable_stub(); }
std::vector<std::string> GgufFile::get_string_array(std::string_view) const {
  unreachable_stub();
}
std::vector<std::int32_t> GgufFile::get_i32_array(std::string_view) const { unreachable_stub(); }

}  // namespace pt10
