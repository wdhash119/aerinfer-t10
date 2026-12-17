// SPDX-License-Identifier: Apache-2.0
#include "server/json_mini.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace pt10::json_mini {
namespace {

struct Parser {
  std::string_view s;
  std::size_t i = 0;
  std::string* err = nullptr;

  void skip_ws() {
    while (i < s.size()) {
      const char c = s[i];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { ++i; }
      else break;
    }
  }
  bool fail(const std::string& msg) {
    if (err) *err = msg + " (at byte " + std::to_string(i) + ")";
    return false;
  }
  bool parse_value(Value& out);
  bool parse_string(std::string& out);
};

bool Parser::parse_string(std::string& out) {
  if (i >= s.size() || s[i] != '"') return fail("expected '\"'");
  ++i;
  out.clear();
  while (true) {
    if (i >= s.size()) return fail("unterminated string");
    const char c = s[i++];
    if (c == '"') return true;
    if (c == '\\') {
      if (i >= s.size()) return fail("unterminated escape");
      const char e = s[i++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          if (i + 4 > s.size()) return fail("bad \\u escape");
          unsigned cp = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s[i++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
            else return fail("bad hex in \\u escape");
          }
          // surrogate pair
          if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            const std::size_t save = i;
            i += 2;
            unsigned lo = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = s[i++];
              lo <<= 4;
              if (h >= '0' && h <= '9') lo |= unsigned(h - '0');
              else if (h >= 'a' && h <= 'f') lo |= unsigned(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') lo |= unsigned(h - 'A' + 10);
              else { i = save; lo = 0; break; }
            }
            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else i = save;
          }
          // UTF-8 encode
          if (cp < 0x80) out += char(cp);
          else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
          } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
          } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
          }
          break;
        }
        default: return fail(std::string("bad escape '\\") + e + "'");
      }
    } else {
      out += c;
    }
  }
}

bool Parser::parse_value(Value& out) {
  skip_ws();
  if (i >= s.size()) return fail("unexpected end of input");
  const char c = s[i];
  if (c == '{') {
    ++i;
    Object obj;
    skip_ws();
    if (i < s.size() && s[i] == '}') { ++i; out = Value::object(std::move(obj)); return true; }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key)) return false;
      skip_ws();
      if (i >= s.size() || s[i] != ':') return fail("expected ':'");
      ++i;
      Value v;
      if (!parse_value(v)) return false;
      // 重复键：后写覆盖先写（保持首次出现位置）。
      bool replaced = false;
      for (auto& kv : obj) {
        if (kv.first == key) { kv.second = std::move(v); replaced = true; break; }
      }
      if (!replaced) obj.emplace_back(std::move(key), std::move(v));
      skip_ws();
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') { ++i; break; }
      return fail("expected ',' or '}'");
    }
    out = Value::object(std::move(obj));
    return true;
  }
  if (c == '[') {
    ++i;
    Array arr;
    skip_ws();
    if (i < s.size() && s[i] == ']') { ++i; out = Value::array(std::move(arr)); return true; }
    while (true) {
      Value v;
      if (!parse_value(v)) return false;
      arr.push_back(std::move(v));
      skip_ws();
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == ']') { ++i; break; }
      return fail("expected ',' or ']'");
    }
    out = Value::array(std::move(arr));
    return true;
  }
  if (c == '"') {
    std::string str;
    if (!parse_string(str)) return false;
    out = Value::string(std::move(str));
    return true;
  }
  if (s.compare(i, 4, "true") == 0) { i += 4; out = Value::boolean(true); return true; }
  if (s.compare(i, 5, "false") == 0) { i += 5; out = Value::boolean(false); return true; }
  if (s.compare(i, 4, "null") == 0) { i += 4; out = Value::null(); return true; }
  // number
  const std::size_t start = i;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
  bool is_int = true;
  while (i < s.size()) {
    const char d = s[i];
    if (d >= '0' && d <= '9') { ++i; }
    else if (d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') { is_int = false; ++i; }
    else break;
  }
  if (i == start) return fail("expected value");
  const std::string numstr{s.substr(start, i - start)};
  if (is_int) {
    // 尽量保持整数语义（id、计数）
    errno = 0;
    const long long lv = std::strtoll(numstr.c_str(), nullptr, 10);
    out = Value::integer(static_cast<std::int64_t>(lv));
  } else {
    out = Value::number(std::strtod(numstr.c_str(), nullptr));
  }
  return true;
}

}  // namespace

bool Value::as_bool() const {
  if (is_bool()) return bool_;
  if (is_number()) return num_ != 0.0;
  if (is_string()) return !str_.empty();
  if (is_array()) return arr_ && !arr_->empty();
  if (is_object()) return obj_ && !obj_->empty();
  return false;
}
double Value::as_number() const {
  if (is_number()) return num_;
  if (is_bool()) return bool_ ? 1.0 : 0.0;
  return 0.0;
}
std::int64_t Value::as_integer() const {
  if (is_number()) return int_ ? ival_ : static_cast<std::int64_t>(std::llround(num_));
  if (is_bool()) return bool_ ? 1 : 0;
  return 0;
}
const std::string& Value::as_string() const {
  static const std::string kEmpty;
  return is_string() ? str_ : kEmpty;
}
const Array& Value::as_array() const {
  static const Array kEmpty;
  return (is_array() && arr_) ? *arr_ : kEmpty;
}
const Object& Value::as_object() const {
  static const Object kEmpty;
  return (is_object() && obj_) ? *obj_ : kEmpty;
}
Array& Value::as_array_mut() {
  if (!arr_) arr_ = std::make_shared<Array>();
  type_ = Type::Array;
  return *arr_;
}
Object& Value::as_object_mut() {
  if (!obj_) obj_ = std::make_shared<Object>();
  type_ = Type::Object;
  return *obj_;
}
const Value* Value::find(std::string_view key) const {
  if (!is_object() || !obj_) return nullptr;
  for (const auto& kv : *obj_) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}
const Value* Value::at(std::size_t i) const {
  if (!is_array() || !arr_ || i >= arr_->size()) return nullptr;
  return &(*arr_)[i];
}

Value Value::parse(std::string_view text, std::string* err) {
  Parser p{text, 0, err};
  Value v;
  if (!p.parse_value(v)) return Value{};
  p.skip_ws();
  if (p.i != text.size()) {
    if (err) *err = "trailing characters (at byte " + std::to_string(p.i) + ")";
    return Value{};
  }
  return v;
}

std::string escape_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out += '"';
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (u < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", u);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

void Value::dump_to(std::string& out, int indent, int depth) const {
  const std::string pad(indent >= 0 ? std::string(static_cast<std::size_t>(indent) * (depth + 1), ' ') : std::string());
  const std::string pad_end(indent >= 0 ? std::string(static_cast<std::size_t>(indent) * depth, ' ') : std::string());
  const char* nl = indent >= 0 ? "\n" : "";
  const char* sp = indent >= 0 ? " " : "";
  switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Undefined: out += "null"; break;
    case Type::Bool: out += bool_ ? "true" : "false"; break;
    case Type::Number: {
      if (int_) {
        out += std::to_string(ival_);
      } else {
        char buf[32];
        if (std::isfinite(num_)) {
          std::snprintf(buf, sizeof(buf), "%g", num_);
          out += buf;
        } else {
          out += "null";
        }
      }
      break;
    }
    case Type::String: out += escape_string(str_); break;
    case Type::Array: {
      if (!arr_ || arr_->empty()) { out += "[]"; break; }
      out += '['; out += nl;
      for (std::size_t k = 0; k < arr_->size(); ++k) {
        out += pad;
        (*arr_)[k].dump_to(out, indent, depth + 1);
        if (k + 1 < arr_->size()) out += ',';
        out += nl;
      }
      out += pad_end; out += ']';
      break;
    }
    case Type::Object: {
      if (!obj_ || obj_->empty()) { out += "{}"; break; }
      out += '{'; out += nl;
      for (std::size_t k = 0; k < obj_->size(); ++k) {
        out += pad;
        out += escape_string((*obj_)[k].first);
        out += ':'; out += sp;
        (*obj_)[k].second.dump_to(out, indent, depth + 1);
        if (k + 1 < obj_->size()) out += ',';
        out += nl;
      }
      out += pad_end; out += '}';
      break;
    }
  }
}

std::string Value::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

std::string Value::to_json_string() const { return dump(-1); }

}  // namespace pt10::json_mini