// SPDX-License-Identifier: Apache-2.0
// Jinja 子集解释器（自写，不复制 seppia/ninfer 代码行）。覆盖 Qwen4 chat template
// 实际用到的构造：
//   - {{ expr }} / {% stmt %} / {# comment #}，{%- -%} {{- -}} 空白控制；
//   - if / elif / else / endif；for（含双目标解包、loop.index0）/ endfor；
//   - set（含 ns.attr = 赋值）；namespace(...)；macro / endmacro 与调用；
//   - generation / endgeneration 块（字符串渲染时原样透出）；
//   - 表达式：字面量、名称、.attr、['k']、[i]、调用、+ - ~ * / %、比较、in / not in、
//     and / or / not、条件表达式 a if b else c、元组/列表/字典字面量、括号；
//   - is 测试：string / boolean / mapping / iterable / none / number；
//   - 过滤器：default(d[,true]) / trim / tojson / items / sort(attribute=..) / string /
//     join(sep) / length；
//   - 内置：raise_exception(msg)。
// 解析期收集不支持的构造名到 unsupported（status().unsupported_template_constructs）。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "pt10/types.hpp"
#include "server/json_mini.hpp"

namespace pt10::jinja_mini {

class Template {
 public:
  /// 解析模板。unsupported 收集「模板里出现但本实现不认」的构造名（如 loop.length）。
  static std::unique_ptr<Template> parse(const std::string& source,
                                         std::vector<std::string>* unsupported = nullptr);

  /// context 是对象（messages / add_generation_prompt / tools / ...）。
  /// 求值错误抛 pt10::Error{Contract}。
  std::string render(const json_mini::Value& context) const;

  bool has_macro(std::string_view name) const;

  /// 模板解析与求值阶段收集到的不支持构造（供 Tokenizer::status 透出）。
  std::vector<std::string> unsupported_constructs() const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace pt10::jinja_mini