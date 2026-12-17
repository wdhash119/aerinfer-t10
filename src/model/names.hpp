// SPDX-License-Identifier: Apache-2.0
// 内部命名辅助：tensor_name 的兄弟张量推导与层前缀提取。
// 只做字符串变换，不知道任何具体模型名；输入全部来自 ArchAdapter::tensor_name。
#pragma once

#include <string>
#include <string_view>

#include "pt10/types.hpp"

namespace pt10::model {

inline std::string replace_once(const std::string& text, std::string_view from, std::string_view to,
                                const char* what) {
  const std::string f(from);
  const auto pos = text.find(f);
  if (pos == std::string::npos) {
    throw Error(Error::Code::Contract, "model: sibling tensor name derivation failed",
                std::string(what) + " (pattern '" + f + "' not found in '" + text + "')");
  }
  std::string out = text;
  out.replace(pos, f.size(), to);
  return out;
}

/// "blk.3.ssm_out.weight" -> "blk.3."（取最后一个 '.' 之前的前缀）。
inline std::string layer_prefix_of(const std::string& tensor_name, const char* what) {
  const auto pos = tensor_name.rfind('.');
  if (pos == std::string::npos || pos + 1 >= tensor_name.size()) {
    throw Error(Error::Code::Contract, "model: cannot derive layer prefix",
                std::string(what) + " from '" + tensor_name + "'");
  }
  return tensor_name.substr(0, pos + 1);
}

}  // namespace pt10::model
