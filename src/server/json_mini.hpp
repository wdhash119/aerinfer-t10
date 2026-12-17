// SPDX-License-Identifier: Apache-2.0
// 最小 JSON：解析 + 序列化，只覆盖 API 层需要的子集（对象/数组/字符串/数字/布尔/null）。
// 不依赖 third_party/json.hpp（w-infra 未放置时也能编译）；放置后也不强制切换。
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace pt10::json_mini {

enum class Type : std::uint8_t { Null, Bool, Number, String, Array, Object, Undefined };

class Value;
using Array = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>;  // 保序

class Value {
 public:
  Value() = default;
  static Value null() { return Value{}; }
  /// Jinja 语义的未定义：与 null 不同（`is none` 为假、default 过滤器会替换它）。
  static Value undefined() {
    Value v; v.type_ = Type::Undefined; return v;
  }
  static Value boolean(bool b) {
    Value v; v.type_ = Type::Bool; v.bool_ = b; return v;
  }
  static Value number(double d) {
    Value v; v.type_ = Type::Number; v.num_ = d; return v;
  }
  static Value integer(std::int64_t i) {
    Value v; v.type_ = Type::Number; v.num_ = static_cast<double>(i); v.int_ = true; v.ival_ = i;
    return v;
  }
  static Value string() { return Value::string(std::string()); }
  static Value string(std::string s) {
    Value v; v.type_ = Type::String; v.str_ = std::move(s); return v;
  }
  static Value array(Array a = Array{}) {
    Value v; v.type_ = Type::Array; v.arr_ = std::make_shared<Array>(std::move(a)); return v;
  }
  static Value object(Object o = Object{}) {
    Value v; v.type_ = Type::Object; v.obj_ = std::make_shared<Object>(std::move(o)); return v;
  }

  bool is_undefined() const noexcept { return type_ == Type::Undefined; }
  Type type() const noexcept { return type_; }
  bool is_null() const noexcept { return type_ == Type::Null; }
  bool is_bool() const noexcept { return type_ == Type::Bool; }
  bool is_number() const noexcept { return type_ == Type::Number; }
  bool is_string() const noexcept { return type_ == Type::String; }
  bool is_array() const noexcept { return type_ == Type::Array; }
  bool is_object() const noexcept { return type_ == Type::Object; }
  /// Jinja 的 mapping 判定：object 或（字符串键值对视图）。这里只认 object。
  bool is_mapping() const noexcept { return is_object(); }
  bool is_iterable() const noexcept { return is_array() || is_object() || is_string(); }

  bool as_bool() const;
  double as_number() const;
  std::int64_t as_integer() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;
  Array& as_array_mut();
  Object& as_object_mut();

  /// 对象键查找；缺失返回 nullptr。
  const Value* find(std::string_view key) const;
  /// 数组下标；越界返回 nullptr。
  const Value* at(std::size_t i) const;

  /// 解析。失败时 *err 给出原因（含大致位置）。
  static Value parse(std::string_view text, std::string* err = nullptr);
  /// 序列化。indent < 0 为紧凑；否则每层缩进 indent 个空格。
  std::string dump(int indent = -1) const;

  /// tojson 语义：字符串加引号转义，其余原样（数字整数不带小数点）。
  std::string to_json_string() const;

 private:
  void dump_to(std::string& out, int indent, int depth) const;

  Type type_ = Type::Null;
  bool bool_ = false;
  double num_ = 0.0;
  bool int_ = false;
  std::int64_t ival_ = 0;
  std::string str_;
  std::shared_ptr<Array> arr_;
  std::shared_ptr<Object> obj_;
};

/// JSON 字符串转义（含控制字符 \u00XX）。
std::string escape_string(std::string_view s);

}  // namespace pt10::json_mini