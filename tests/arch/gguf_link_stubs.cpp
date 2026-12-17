// SPDX-License-Identifier: Apache-2.0
// 仅当 pt10_gguf target 不存在时链接进 tests/arch：满足 profile_gguf.o 对
// GgufFile 访问器的符号需求，让 tests/arch 在 w-loader 的 GGUF 实现落地前也能
// 离线链接与运行。offline 测试不会调用这些函数（从不打开真实 GGUF）。
#include "pt10/gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace pt10 {

namespace {
[[noreturn]] void unreachable_stub() {
  throw Error(Error::Code::Internal, "tests/arch: GGUF stub called (no pt10_gguf linked)");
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
std::vector<std::int32_t> GgufFile::get_i32_array(std::string_view) const {
  unreachable_stub();
}

}  // namespace pt10
