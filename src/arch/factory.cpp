// SPDX-License-Identifier: Apache-2.0
// kind -> ArchAdapter 工厂。新增 kind 只改这里一行 + 一个 Adapter 类。
#include "pt10/arch.hpp"

#include <memory>
#include <string>

#include "adapters.hpp"

namespace pt10::arch {

std::unique_ptr<ArchAdapter> create_adapter(ModelKind kind) {
  switch (kind) {
    case ModelKind::Qwen4ExpMoE:
      return std::make_unique<Qwen4ExpMoEAdapter>();
    case ModelKind::Qwen4Dense:
      return std::make_unique<Qwen4DenseAdapter>();
    case ModelKind::Unknown:
      break;
  }
  throw Error(Error::Code::Unsupported, "arch: unsupported ModelKind", to_string(kind));
}

}  // namespace pt10::arch
