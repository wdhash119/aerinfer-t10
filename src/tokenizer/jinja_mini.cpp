// SPDX-License-Identifier: Apache-2.0
#include "tokenizer/jinja_mini.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <unordered_map>

namespace pt10::jinja_mini {
namespace {

using Value = json_mini::Value;
const Value& kUndef() {
  static const Value u = Value::undefined();
  return u;
}

// ---------------------------------------------------------------- Scope

struct Scope {
  std::unordered_map<std::string, Value> vars;
  Scope* parent = nullptr;

  const Value* find(const std::string& name) const {
    for (const Scope* s = this; s; s = s->parent) {
      auto it = s->vars.find(name);
      if (it != s->vars.end()) return &it->second;
    }
    return nullptr;
  }
  void set(const std::string& name, Value v) { vars[name] = std::move(v); }
};

// ---------------------------------------------------------------- AST

struct Expr;
struct Stmt;
using ExprP = std::shared_ptr<Expr>;
using StmtP = std::shared_ptr<Stmt>;

enum class EKind { Lit, Name, Attr, Sub, Call, Bin, Not, Ternary, Filter, List, Dict, Tuple };

struct Expr {
  EKind kind = EKind::Lit;
  Value lit;
  std::string name;                    // Name / Attr.name / Filter.name / is-test 名
  ExprP obj;                           // Attr.obj / Sub.obj / Call.fn / Filter.expr
  ExprP idx;                           // Sub.idx
  std::vector<ExprP> args;             // 位置参数 / List / Tuple 元素
  std::vector<std::pair<std::string, ExprP>> kwargs;  // namespace()/sort(attribute=)
  std::vector<std::pair<ExprP, ExprP>> kvs;           // Dict
  std::string op;                      // Bin 运算符（含 "is"）
  ExprP cond, lhs, rhs;                // Ternary
  bool negated = false;                // Not / `is not`
};

enum class SKind { Text, Output, If, For, Set, Macro, Gen };

struct Stmt {
  SKind kind = SKind::Text;
  std::string text;                    // Text
  ExprP expr;                          // Output / Set 右值
  // If
  std::vector<std::pair<ExprP, std::vector<StmtP>>> branches;
  std::vector<StmtP> else_body;
  // For
  std::vector<std::string> targets;
  ExprP iter;
  std::vector<StmtP> body;
  // Set
  std::string set_name;
  ExprP set_obj;                       // 非空 => 属性赋值目标（ns.attr = ..）
  std::string set_attr;
  // Macro / Gen（Gen 复用 macro_body 存块内容）
  std::string macro_name;
  std::vector<std::string> params;
  std::vector<StmtP> macro_body;
};

struct MacroDef {
  std::vector<std::string> params;
  std::vector<StmtP> body;
};

// ---------------------------------------------------------------- 模板词法

enum class TagKind { Out, Stmt, Comment };

struct Tok {
  TagKind kind = TagKind::Out;
  bool ltrim = false;   // {%-  {{-  {#-
  bool rtrim = false;   // -%}  -}}  -#}
  std::string body;
  bool is_text = false;
};

std::vector<Tok> lex_template(const std::string& s) {
  std::vector<Tok> out;
  std::string text;
  auto flush_text = [&]() {
    if (!text.empty()) {
      Tok t;
      t.is_text = true;
      t.body = text;
      out.push_back(std::move(t));
      text.clear();
    }
  };
  std::size_t i = 0;
  while (i < s.size()) {
    if (!(s[i] == '{' && i + 1 < s.size() &&
          (s[i + 1] == '{' || s[i + 1] == '%' || s[i + 1] == '#'))) {
      text += s[i++];
      continue;
    }
    const std::size_t open_pos = i;
    const bool is_comment = s[i + 1] == '#';
    // 三种定界符都是两字节闭合：}} / %} / #}
    const char close1 = is_comment ? '#' : (s[i + 1] == '%' ? '%' : '}');
    flush_text();
    Tok t;
    t.kind = is_comment ? TagKind::Comment : (s[i + 1] == '%' ? TagKind::Stmt : TagKind::Out);
    i += 2;
    if (i < s.size() && s[i] == '-') { t.ltrim = true; ++i; }
    const std::size_t body_start = i;
    std::size_t j = i;
    bool closed = false;
    std::size_t body_end = body_start;
    while (j < s.size()) {
      if (s[j] == '-' && j + 2 < s.size() && s[j + 1] == close1 && s[j + 2] == '}') {
        t.rtrim = true;
        body_end = j;
        j += 3;
        closed = true;
        break;
      }
      if (s[j] == close1 && j + 1 < s.size() && s[j + 1] == '}') {
        body_end = j;
        j += 2;
        closed = true;
        break;
      }
      ++j;
    }
    if (!closed) {
      // 未闭合定界符：整段当普通文本（宽容处理）。
      text += s.substr(open_pos);
      i = s.size();
      continue;
    }
    t.body = s.substr(body_start, body_end - body_start);
    out.push_back(std::move(t));
    i = j;
  }
  flush_text();
  return out;
}

std::string_view lstrip_sv(std::string_view s) {
  std::size_t k = 0;
  while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
  return s.substr(k);
}
std::string_view rstrip_sv(std::string_view s) {
  std::size_t k = s.size();
  while (k > 0 && std::isspace(static_cast<unsigned char>(s[k - 1]))) --k;
  return s.substr(0, k);
}

// ---------------------------------------------------------------- 表达式解析

struct ExprParser {
  std::string_view s;
  std::size_t i = 0;
  std::vector<std::string>* unsupported = nullptr;

  void ws() {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  }
  bool accept_word(std::string_view w) {
    ws();
    if (s.compare(i, w.size(), w) == 0) {
      const std::size_t after = i + w.size();
      const bool boundary =
          after >= s.size() ||
          !(std::isalnum(static_cast<unsigned char>(s[after])) || s[after] == '_');
      if (boundary) { i = after; return true; }
    }
    return false;
  }
  bool at_word(std::string_view w) const {
    std::size_t k = i;
    while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
    if (s.compare(k, w.size(), w) != 0) return false;
    const std::size_t after = k + w.size();
    return after >= s.size() ||
           !(std::isalnum(static_cast<unsigned char>(s[after])) || s[after] == '_');
  }
  bool accept_char(char c) {
    ws();
    if (i < s.size() && s[i] == c) { ++i; return true; }
    return false;
  }
  bool peek_op(std::string_view op) {
    ws();
    return s.compare(i, op.size(), op) == 0;
  }
  std::string ident() {
    ws();
    std::string out;
    while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) out += s[i++];
    return out;
  }
  bool parse_string_literal(std::string& out) {
    ws();
    if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) return false;
    const char q = s[i++];
    out.clear();
    while (i < s.size() && s[i] != q) {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        switch (s[i]) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case '\\': out += '\\'; break;
          case '\'': out += '\''; break;
          case '"': out += '"'; break;
          default: out += '\\'; out += s[i]; break;
        }
        ++i;
      } else {
        out += s[i++];
      }
    }
    if (i < s.size()) ++i;
    return true;
  }

  ExprP parse_expr() { return parse_ternary(); }

  ExprP parse_ternary() {
    ExprP a = parse_or();
    if (at_word("if")) {
      accept_word("if");
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Ternary;
      e->cond = parse_or();
      e->lhs = a;
      if (accept_word("else")) {
        e->rhs = parse_or();
      } else {
        auto u = std::make_shared<Expr>();
        u->kind = EKind::Lit;
        u->lit = Value::undefined();
        e->rhs = u;
      }
      return e;
    }
    return a;
  }

  ExprP parse_or() {
    ExprP a = parse_and();
    while (at_word("or")) {
      accept_word("or");
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = "or";
      e->lhs = a;
      e->rhs = parse_and();
      a = e;
    }
    return a;
  }
  ExprP parse_and() {
    ExprP a = parse_not();
    while (at_word("and")) {
      accept_word("and");
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = "and";
      e->lhs = a;
      e->rhs = parse_not();
      a = e;
    }
    return a;
  }
  ExprP parse_not() {
    if (at_word("not") && !at_not_in()) {
      accept_word("not");
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Not;
      e->obj = parse_comparison();
      return e;
    }
    return parse_comparison();
  }
  /// 当前位置（可跳过空白）是否为「not in」两词组合。
  bool at_not_in() const {
    std::size_t k = i;
    while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
    if (s.compare(k, 3, "not") != 0) return false;
    k += 3;
    if (k < s.size() && (std::isalnum(static_cast<unsigned char>(s[k])) || s[k] == '_')) return false;
    while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
    if (s.compare(k, 2, "in") != 0) return false;
    const std::size_t after = k + 2;
    return after >= s.size() ||
           !(std::isalnum(static_cast<unsigned char>(s[after])) || s[after] == '_');
  }

  ExprP parse_comparison() {
    ExprP a = parse_add();
    while (true) {
      if (at_word("is")) {
        accept_word("is");
        auto t = std::make_shared<Expr>();
        t->kind = EKind::Not;
        t->op = "is";
        if (at_word("not")) { t->negated = true; accept_word("not"); }
        t->name = ident();
        auto w = std::make_shared<Expr>();
        w->kind = EKind::Bin;
        w->op = "is";
        w->lhs = a;
        w->rhs = t;
        a = w;
        continue;
      }
      std::string op;
      if (peek_op("==")) op = "==";
      else if (peek_op("!=")) op = "!=";
      else if (peek_op("<=")) op = "<=";
      else if (peek_op(">=")) op = ">=";
      else if (peek_op("<")) op = "<";
      else if (peek_op(">")) op = ">";
      else if (at_not_in()) { accept_word("not"); accept_word("in"); op = "not in"; }
      else if (at_word("in")) { accept_word("in"); op = "in"; }
      else break;
      if (op != "not in" && op != "in") i += op.size();
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = op;
      e->lhs = a;
      e->rhs = parse_add();
      a = e;
    }
    return a;
  }

  ExprP parse_add() {
    ExprP a = parse_mul();
    while (true) {
      ws();
      std::string op;
      if (i < s.size() && s[i] == '+') op = "+";
      else if (i < s.size() && s[i] == '-') op = "-";
      else if (i < s.size() && s[i] == '~') op = "~";
      else break;
      ++i;
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = op;
      e->lhs = a;
      e->rhs = parse_mul();
      a = e;
    }
    return a;
  }
  ExprP parse_mul() {
    ExprP a = parse_unary();
    while (true) {
      ws();
      std::string op;
      if (i < s.size() && s[i] == '*') op = "*";
      else if (i < s.size() && s[i] == '/') op = "/";
      else if (i < s.size() && s[i] == '%') op = "%";
      else break;
      ++i;
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = op;
      e->lhs = a;
      e->rhs = parse_unary();
      a = e;
    }
    return a;
  }
  ExprP parse_unary() {
    ws();
    if (i < s.size() && s[i] == '-') {
      ++i;
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Bin;
      e->op = "neg";
      e->lhs = parse_unary();
      return e;
    }
    return parse_postfix();
  }

  ExprP parse_postfix() {
    ExprP a = parse_primary();
    while (true) {
      ws();
      if (i < s.size() && s[i] == '.') {
        ++i;
        auto e = std::make_shared<Expr>();
        e->kind = EKind::Attr;
        e->obj = a;
        e->name = ident();
        a = e;
      } else if (i < s.size() && s[i] == '[') {
        ++i;
        auto e = std::make_shared<Expr>();
        e->kind = EKind::Sub;
        e->obj = a;
        e->idx = parse_expr();
        ws();
        if (i < s.size() && s[i] == ']') ++i;
        a = e;
      } else if (i < s.size() && s[i] == '(') {
        ++i;
        auto e = std::make_shared<Expr>();
        e->kind = EKind::Call;
        e->obj = a;
        parse_call_args(*e);
        a = e;
      } else if (i < s.size() && s[i] == '|') {
        ++i;
        auto e = std::make_shared<Expr>();
        e->kind = EKind::Filter;
        e->obj = a;
        e->name = ident();
        ws();
        if (i < s.size() && s[i] == '(') { ++i; parse_call_args(*e); }
        a = e;
      } else {
        break;
      }
    }
    return a;
  }

  void parse_call_args(Expr& call) {
    ws();
    if (i < s.size() && s[i] == ')') { ++i; return; }
    while (true) {
      const std::size_t save = i;
      std::string maybe_name;
      ws();
      while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) maybe_name += s[i++];
      ws();
      if (!maybe_name.empty() && i < s.size() && s[i] == '=' &&
          (i + 1 >= s.size() || s[i + 1] != '=')) {
        ++i;
        call.kwargs.emplace_back(maybe_name, parse_expr());
      } else {
        i = save;
        call.args.push_back(parse_expr());
      }
      ws();
      if (i < s.size() && s[i] == ',') { ++i; ws(); if (i < s.size() && s[i] == ')') { ++i; break; } continue; }
      if (i < s.size() && s[i] == ')') { ++i; break; }
      break;
    }
  }

  ExprP parse_primary() {
    ws();
    if (i >= s.size()) {
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Lit;
      e->lit = Value::undefined();
      return e;
    }
    const char c = s[i];
    if (c == '(') {
      ++i;
      ExprP first = parse_expr();
      ws();
      if (i < s.size() && s[i] == ',') {
        auto t = std::make_shared<Expr>();
        t->kind = EKind::Tuple;
        t->args.push_back(first);
        ++i;
        while (true) {
          ws();
          if (i < s.size() && s[i] == ')') { ++i; break; }
          if (i < s.size() && s[i] == ',') { ++i; ws(); continue; }
          t->args.push_back(parse_expr());
          ws();
        }
        return t;
      }
      if (i < s.size() && s[i] == ')') ++i;
      return first;
    }
    if (c == '[') {
      ++i;
      auto e = std::make_shared<Expr>();
      e->kind = EKind::List;
      ws();
      if (i < s.size() && s[i] == ']') { ++i; return e; }
      while (true) {
        e->args.push_back(parse_expr());
        ws();
        if (i < s.size() && s[i] == ',') { ++i; ws(); if (i < s.size() && s[i] == ']') { ++i; break; } continue; }
        if (i < s.size() && s[i] == ']') { ++i; break; }
        break;
      }
      return e;
    }
    if (c == '{') {
      ++i;
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Dict;
      ws();
      if (i < s.size() && s[i] == '}') { ++i; return e; }
      while (true) {
        auto k = std::make_shared<Expr>();
        k->kind = EKind::Lit;
        std::string ks;
        if (parse_string_literal(ks)) k->lit = Value::string(ks);
        else k->lit = Value::string(ident());
        ws();
        if (i < s.size() && s[i] == ':') ++i;
        auto v = parse_expr();
        e->kvs.emplace_back(k, v);
        ws();
        if (i < s.size() && s[i] == ',') { ++i; ws(); if (i < s.size() && s[i] == '}') { ++i; break; } continue; }
        if (i < s.size() && s[i] == '}') { ++i; break; }
        break;
      }
      return e;
    }
    if (c == '\'' || c == '"') {
      std::string str;
      parse_string_literal(str);
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Lit;
      e->lit = Value::string(str);
      return e;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      const std::size_t start = i;
      while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.')) ++i;
      const std::string numstr{s.substr(start, i - start)};
      auto e = std::make_shared<Expr>();
      e->kind = EKind::Lit;
      e->lit = Value::number(std::strtod(numstr.c_str(), nullptr));
      return e;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const std::string name = ident();
      auto e = std::make_shared<Expr>();
      if (name == "true" || name == "True") { e->kind = EKind::Lit; e->lit = Value::boolean(true); return e; }
      if (name == "false" || name == "False") { e->kind = EKind::Lit; e->lit = Value::boolean(false); return e; }
      if (name == "none" || name == "None") { e->kind = EKind::Lit; e->lit = Value(); return e; }
      e->kind = EKind::Name;
      e->name = name;
      return e;
    }
    ++i;  // 未知字符：宽容跳过
    auto e = std::make_shared<Expr>();
    e->kind = EKind::Lit;
    e->lit = Value::undefined();
    return e;
  }
};

// ---------------------------------------------------------------- 求值辅助

std::string value_to_string(const Value& v) {
  switch (v.type()) {
    case json_mini::Type::String: return v.as_string();
    case json_mini::Type::Bool: return v.as_bool() ? "True" : "False";
    case json_mini::Type::Number: {
      const double d = v.as_number();
      if (std::isfinite(d) && std::floor(d) == d && std::fabs(d) < 1e15) {
        return std::to_string(v.as_integer());
      }
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%g", d);
      return buf;
    }
    case json_mini::Type::Null: return "None";
    case json_mini::Type::Undefined: return "";
    default: return v.dump(-1);
  }
}

bool values_equal(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) return a.as_number() == b.as_number();
  if (a.is_bool() || b.is_bool()) {
    if (a.is_number() && b.is_bool()) return a.as_number() == (b.as_bool() ? 1 : 0);
    if (b.is_number() && a.is_bool()) return b.as_number() == (a.as_bool() ? 1 : 0);
  }
  if (a.type() != b.type()) return false;
  switch (a.type()) {
    case json_mini::Type::Null: return true;
    case json_mini::Type::Undefined: return true;
    case json_mini::Type::Bool: return a.as_bool() == b.as_bool();
    case json_mini::Type::Number: return a.as_number() == b.as_number();
    case json_mini::Type::String: return a.as_string() == b.as_string();
    case json_mini::Type::Array: {
      const auto& x = a.as_array();
      const auto& y = b.as_array();
      if (x.size() != y.size()) return false;
      for (std::size_t k = 0; k < x.size(); ++k)
        if (!values_equal(x[k], y[k])) return false;
      return true;
    }
    case json_mini::Type::Object: {
      const auto& x = a.as_object();
      const auto& y = b.as_object();
      if (x.size() != y.size()) return false;
      for (const auto& kv : x) {
        const Value* o = b.find(kv.first);
        if (!o || !values_equal(kv.second, *o)) return false;
      }
      return true;
    }
    default: return false;
  }
}

bool truthy(const Value& v) {
  switch (v.type()) {
    case json_mini::Type::Null: case json_mini::Type::Undefined: return false;
    case json_mini::Type::Bool: return v.as_bool();
    case json_mini::Type::Number: return v.as_number() != 0.0;
    case json_mini::Type::String: return !v.as_string().empty();
    case json_mini::Type::Array: return !v.as_array().empty();
    case json_mini::Type::Object: return !v.as_object().empty();
    default: return false;
  }
}

int value_cmp(const Value& a, const Value& b) {
  if (a.is_string() && b.is_string()) {
    const int r = a.as_string().compare(b.as_string());
    return r < 0 ? -1 : (r > 0 ? 1 : 0);
  }
  if (a.is_number() && b.is_number()) {
    const double x = a.as_number(), y = b.as_number();
    return x < y ? -1 : (x > y ? 1 : 0);
  }
  return 0;
}

bool is_test_known(const std::string& t) {
  return t == "string" || t == "boolean" || t == "number" || t == "mapping" ||
         t == "iterable" || t == "none" || t == "undefined" || t == "sequence";
}
bool run_is_test(const Value& v, const std::string& test) {
  if (test == "string") return v.is_string();
  if (test == "boolean") return v.is_bool();
  if (test == "number") return v.is_number();
  if (test == "mapping") return v.is_mapping();
  if (test == "iterable") return v.is_iterable();
  if (test == "none") return v.is_null();
  if (test == "undefined") return v.is_undefined();
  if (test == "sequence") return v.is_array() || v.is_string();
  return false;
}

// ---------------------------------------------------------------- 求值器

struct EvalCtx {
  Scope* root = nullptr;
  std::unordered_map<std::string, MacroDef>* macros = nullptr;
  std::vector<std::string>* unsupported = nullptr;
};

struct Evaluator {
  EvalCtx& ctx;
  explicit Evaluator(EvalCtx& c) : ctx(c) {}

  void note_unsupported(const std::string& what) {
    if (ctx.unsupported) {
      for (const auto& u : *ctx.unsupported)
        if (u == what) return;
      ctx.unsupported->push_back(what);
    }
  }

  std::string render_body(const std::vector<StmtP>& body, Scope& scope) {
    std::string out;
    for (const auto& st : body) render_stmt(*st, scope, out);
    return out;
  }

  void render_stmt(const Stmt& st, Scope& scope, std::string& out) {
    switch (st.kind) {
      case SKind::Text: out += st.text; break;
      case SKind::Output: out += value_to_string(eval(*st.expr, scope)); break;
      case SKind::If: {
        for (const auto& br : st.branches) {
          if (truthy(eval(*br.first, scope))) {
            out += render_body(br.second, scope);
            return;
          }
        }
        out += render_body(st.else_body, scope);
        break;
      }
      case SKind::For: {
        const Value it = eval(*st.iter, scope);
        std::vector<Value> items;
        if (it.is_array()) {
          items = it.as_array();
        } else if (it.is_object()) {
          for (const auto& kv : it.as_object()) items.push_back(Value::string(kv.first));
        } else if (it.is_string()) {
          const std::string& s = it.as_string();
          for (std::size_t k = 0; k < s.size();) {
            const unsigned char u = static_cast<unsigned char>(s[k]);
            std::size_t len = 1;
            if ((u & 0xE0) == 0xC0) len = 2;
            else if ((u & 0xF0) == 0xE0) len = 3;
            else if ((u & 0xF8) == 0xF0) len = 4;
            if (k + len > s.size()) len = 1;
            items.push_back(Value::string(s.substr(k, len)));
            k += len;
          }
        }
        const std::size_t n = items.size();
        for (std::size_t k = 0; k < n; ++k) {
          Scope loop_scope;
          loop_scope.parent = &scope;
          loop_scope.set("loop", Value::object({
              {"index0", Value::integer(static_cast<long long>(k))},
              {"index", Value::integer(static_cast<long long>(k) + 1)},
              {"revindex0", Value::integer(static_cast<long long>(n - k - 1))},
              {"revindex", Value::integer(static_cast<long long>(n - k))},
              {"first", Value::boolean(k == 0)},
              {"last", Value::boolean(k + 1 == n)},
          }));
          if (st.targets.size() == 1) {
            loop_scope.set(st.targets[0], items[k]);
          } else {
            const auto& pair = items[k].is_array() ? items[k].as_array() : std::vector<Value>{items[k]};
            for (std::size_t t = 0; t < st.targets.size(); ++t)
              loop_scope.set(st.targets[t], t < pair.size() ? pair[t] : kUndef());
          }
          out += render_body(st.body, loop_scope);
        }
        break;
      }
      case SKind::Set: {
        const Value v = eval(*st.expr, scope);
        if (st.set_obj) write_back_attr(scope, st.set_obj, st.set_attr, v);
        else scope.set(st.set_name, v);
        break;
      }
      case SKind::Macro: {
        MacroDef def;
        def.params = st.params;
        def.body = st.macro_body;
        if (ctx.macros) (*ctx.macros)[st.macro_name] = std::move(def);
        break;
      }
      case SKind::Gen: out += render_body(st.macro_body, scope); break;
    }
  }

  void write_back_attr(Scope& scope, const ExprP& obj_expr, const std::string& attr, const Value& v) {
    if (!obj_expr) return;
    if (obj_expr->kind == EKind::Name) {
      for (Scope* s = &scope; s; s = s->parent) {
        if (s->vars.count(obj_expr->name)) {
          if (s->vars[obj_expr->name].is_object()) {
            auto copy = s->vars[obj_expr->name];
            auto& obj = copy.as_object_mut();
            for (auto& kv : obj)
              if (kv.first == attr) { kv.second = v; break; }
            s->vars[obj_expr->name] = std::move(copy);
          }
          return;
        }
      }
      auto holder = Value::object({{attr, v}});
      scope.set(obj_expr->name, std::move(holder));
      return;
    }
    if (obj_expr->kind == EKind::Attr && obj_expr->obj && obj_expr->obj->kind == EKind::Name) {
      const std::string host = obj_expr->obj->name;
      for (Scope* s = &scope; s; s = s->parent) {
        auto it = s->vars.find(host);
        if (it != s->vars.end() && it->second.is_object()) {
          auto copy = it->second;
          auto& obj = copy.as_object_mut();
          for (auto& kv : obj)
            if (kv.first == attr) { kv.second = v; break; }
          s->vars[host] = std::move(copy);
          return;
        }
      }
    }
  }

  Value eval(const Expr& e, Scope& scope) {
    switch (e.kind) {
      case EKind::Lit: return e.lit;
      case EKind::Name: {
        const Value* v = scope.find(e.name);
        return v ? *v : kUndef();
      }
      case EKind::Not: {
        if (e.op == "is") {
          if (!is_test_known(e.name)) note_unsupported("test:" + e.name);
          const bool r = run_is_test(eval(*e.obj, scope), e.name);
          return Value::boolean(e.negated ? !r : r);
        }
        return Value::boolean(!truthy(eval(*e.obj, scope)));
      }
      case EKind::Ternary:
        return truthy(eval(*e.cond, scope)) ? eval(*e.lhs, scope) : eval(*e.rhs, scope);
      case EKind::Bin: return eval_bin(e, scope);
      case EKind::Attr: {
        const Value obj = eval(*e.obj, scope);
        if (obj.is_object()) {
          const Value* v = obj.find(e.name);
          return v ? *v : kUndef();
        }
        return kUndef();
      }
      case EKind::Sub: {
        const Value obj = eval(*e.obj, scope);
        const Value idx = eval(*e.idx, scope);
        if (obj.is_array() && idx.is_number()) {
          long long k = idx.as_integer();
          const auto& a = obj.as_array();
          if (k < 0) k += static_cast<long long>(a.size());
          if (k >= 0 && static_cast<std::size_t>(k) < a.size()) return a[static_cast<std::size_t>(k)];
          return kUndef();
        }
        if (obj.is_object()) {
          const Value* v = obj.find(value_to_string(idx));
          return v ? *v : kUndef();
        }
        return kUndef();
      }
      case EKind::Call: return eval_call(e, scope);
      case EKind::Filter: return eval_filter(e, scope);
      case EKind::List: {
        json_mini::Array a;
        a.reserve(e.args.size());
        for (const auto& arg : e.args) a.push_back(eval(*arg, scope));
        return Value::array(std::move(a));
      }
      case EKind::Tuple: {
        json_mini::Array a;
        a.reserve(e.args.size());
        for (const auto& arg : e.args) a.push_back(eval(*arg, scope));
        return Value::array(std::move(a));
      }
      case EKind::Dict: {
        json_mini::Object o;
        for (const auto& kv : e.kvs)
          o.emplace_back(value_to_string(eval(*kv.first, scope)), eval(*kv.second, scope));
        return Value::object(std::move(o));
      }
    }
    return kUndef();
  }

  Value eval_bin(const Expr& e, Scope& scope) {
    if (e.op == "is") {
      // lhs 是被测值，rhs 是 is-test 节点（name + negated）。
      const Value v = eval(*e.lhs, scope);
      const Expr& t = *e.rhs;
      if (!is_test_known(t.name)) note_unsupported("test:" + t.name);
      const bool r = run_is_test(v, t.name);
      return Value::boolean(t.negated ? !r : r);
    }
    if (e.op == "and") {
      const Value a = eval(*e.lhs, scope);
      return truthy(a) ? eval(*e.rhs, scope) : a;
    }
    if (e.op == "or") {
      const Value a = eval(*e.lhs, scope);
      return truthy(a) ? a : eval(*e.rhs, scope);
    }
    if (e.op == "neg") return Value::number(-eval(*e.lhs, scope).as_number());
    const Value a = eval(*e.lhs, scope);
    const Value b = eval(*e.rhs, scope);
    if (e.op == "+") {
      if (a.is_string() || b.is_string()) return Value::string(value_to_string(a) + value_to_string(b));
      if (a.is_array() && b.is_array()) {
        auto r = a.as_array();
        r.insert(r.end(), b.as_array().begin(), b.as_array().end());
        return Value::array(std::move(r));
      }
      return Value::number(a.as_number() + b.as_number());
    }
    if (e.op == "~") return Value::string(value_to_string(a) + value_to_string(b));
    if (e.op == "-") return Value::number(a.as_number() - b.as_number());
    if (e.op == "*") return Value::number(a.as_number() * b.as_number());
    if (e.op == "/") return Value::number(a.as_number() / b.as_number());
    if (e.op == "%") return Value::number(std::fmod(a.as_number(), b.as_number()));
    if (e.op == "neg") return Value::number(-a.as_number());
    if (e.op == "==") return Value::boolean(values_equal(a, b));
    if (e.op == "!=") return Value::boolean(!values_equal(a, b));
    if (e.op == "<") return Value::boolean(value_cmp(a, b) < 0);
    if (e.op == ">") return Value::boolean(value_cmp(a, b) > 0);
    if (e.op == "<=") return Value::boolean(value_cmp(a, b) <= 0);
    if (e.op == ">=") return Value::boolean(value_cmp(a, b) >= 0);
    if (e.op == "in" || e.op == "not in") {
      bool r = false;
      if (b.is_array()) {
        for (const auto& x : b.as_array())
          if (values_equal(a, x)) { r = true; break; }
      } else if (b.is_object()) {
        r = b.find(value_to_string(a)) != nullptr;
      } else if (b.is_string()) {
        r = b.as_string().find(value_to_string(a)) != std::string::npos;
      }
      return Value::boolean(e.op == "in" ? r : !r);
    }
    return kUndef();
  }

  Value eval_call(const Expr& e, Scope& scope) {
    std::vector<Value> args;
    args.reserve(e.args.size());
    for (const auto& a : e.args) args.push_back(eval(*a, scope));
    json_mini::Object kwargs;
    for (const auto& kv : e.kwargs) kwargs.emplace_back(kv.first, eval(*kv.second, scope));

    if (e.obj->kind == EKind::Attr) {
      const Value obj = eval(*e.obj->obj, scope);
      if (!obj.is_object()) return kUndef();
      if (e.obj->name == "get") {
        const std::string key = args.empty() ? std::string() : value_to_string(args[0]);
        const Value* v = obj.find(key);
        if (v) return *v;
        return args.size() >= 2 ? args[1] : kUndef();
      }
      if (e.obj->name == "items") {
        json_mini::Array out;
        for (const auto& kv : obj.as_object())
          out.push_back(Value::array({Value::string(kv.first), kv.second}));
        return Value::array(std::move(out));
      }
      if (e.obj->name == "keys") {
        json_mini::Array out;
        for (const auto& kv : obj.as_object()) out.push_back(Value::string(kv.first));
        return Value::array(std::move(out));
      }
      return kUndef();
    }
    if (e.obj->kind == EKind::Name) {
      const std::string& fn = e.obj->name;
      if (fn == "raise_exception") {
        throw Error(Error::Code::Contract,
                    args.empty() ? "raise_exception" : value_to_string(args[0]));
      }
      if (fn == "namespace") {
        json_mini::Object o;
        for (const auto& kv : kwargs) o.push_back(kv);
        return Value::object(std::move(o));
      }
      if (ctx.macros) {
        auto it = ctx.macros->find(fn);
        if (it != ctx.macros->end()) {
          Scope macro_scope;
          macro_scope.parent = ctx.root;
          const auto& def = it->second;
          for (std::size_t k = 0; k < def.params.size(); ++k)
            macro_scope.set(def.params[k], k < args.size() ? args[k] : kUndef());
          return Value::string(render_body(def.body, macro_scope));
        }
      }
      const Value* v = scope.find(fn);
      if (v) return *v;
    }
    return kUndef();
  }

  Value eval_filter(const Expr& e, Scope& scope) {
    const Value v = eval(*e.obj, scope);
    std::vector<Value> args;
    for (const auto& a : e.args) args.push_back(eval(*a, scope));
    json_mini::Object kwargs;
    for (const auto& kv : e.kwargs) kwargs.emplace_back(kv.first, eval(*kv.second, scope));

    const std::string& f = e.name;
    if (f == "default") {
      const bool second = args.size() >= 2 && args[1].as_bool();
      if (v.is_undefined()) return args.empty() ? kUndef() : args[0];
      if (second && !truthy(v)) return args.empty() ? kUndef() : args[0];
      return v;
    }
    if (f == "trim")
      return Value::string(std::string(rstrip_sv(lstrip_sv(
          v.is_string() ? std::string_view(v.as_string()) : std::string_view(value_to_string(v))))));
    if (f == "tojson") return Value::string(v.dump(-1));
    if (f == "string") return Value::string(value_to_string(v));
    if (f == "items") {
      json_mini::Array out;
      if (v.is_object()) {
        for (const auto& kv : v.as_object())
          out.push_back(Value::array({Value::string(kv.first), kv.second}));
      }
      return Value::array(std::move(out));
    }
    if (f == "sort") {
      if (!v.is_array()) return v;
      auto arr = v.as_array();
      const std::string attr = kwargs.empty() ? std::string() : value_to_string(kwargs[0].second);
      std::stable_sort(arr.begin(), arr.end(), [&](const Value& x, const Value& y) {
        if (attr.empty()) return value_cmp(x, y) < 0;
        const Value xv = x.is_object() && x.find(attr) ? *x.find(attr) : kUndef();
        const Value yv = y.is_object() && y.find(attr) ? *y.find(attr) : kUndef();
        const bool xn = xv.is_undefined() || xv.is_null();
        const bool yn = yv.is_undefined() || yv.is_null();
        if (xn != yn) return !xn;
        return value_cmp(xv, yv) < 0;
      });
      return Value::array(std::move(arr));
    }
    if (f == "join") {
      const std::string sep = args.empty() ? std::string() : value_to_string(args[0]);
      std::string out;
      if (v.is_array()) {
        const auto& a = v.as_array();
        for (std::size_t k = 0; k < a.size(); ++k) {
          if (k) out += sep;
          out += value_to_string(a[k]);
        }
      }
      return Value::string(std::move(out));
    }
    if (f == "length" || f == "count") {
      if (v.is_array()) return Value::integer(static_cast<long long>(v.as_array().size()));
      if (v.is_string()) return Value::integer(static_cast<long long>(v.as_string().size()));
      if (v.is_object()) return Value::integer(static_cast<long long>(v.as_object().size()));
      return Value::integer(0);
    }
    note_unsupported("filter:" + f);
    return v;
  }
};

// ---------------------------------------------------------------- 语句解析

struct BodyResult {
  std::vector<StmtP> stmts;
  std::string terminator;   // 命中的终止符名；空 = 读到结尾
  std::string term_body;    // 终止 tag 的原始 body（elif 的 cond 要从这里取）
};

struct StmtParser {
  std::vector<Tok> toks;
  std::size_t i = 0;
  std::vector<std::string>* unsupported = nullptr;
  bool strip_next = false;  // 上一个 tag 带 -}}/-%}：下一段 text 要 lstrip

  void note(const std::string& what) {
    if (!unsupported) return;
    for (const auto& u : *unsupported)
      if (u == what) return;
    unsupported->push_back(what);
  }

  std::string take_text(const Tok& t) {
    if (strip_next) {
      strip_next = false;
      return std::string(lstrip_sv(t.body));
    }
    return t.body;
  }

  BodyResult parse_body(const std::vector<std::string>& terminators) {
    BodyResult res;
    std::string pending_text;
    auto flush = [&]() {
      if (!pending_text.empty()) {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::Text;
        st->text = pending_text;
        res.stmts.push_back(st);
        pending_text.clear();
      }
    };
    while (i < toks.size()) {
      const Tok t = toks[i];  // 拷贝，避免引用失效
      if (t.is_text) {
        pending_text += take_text(t);
        ++i;
        continue;
      }
      if (t.kind == TagKind::Comment) {
        if (t.ltrim) { pending_text.assign(rstrip_sv(pending_text)); }
        if (t.rtrim) strip_next = true;
        ++i;
        continue;
      }
      if (t.kind == TagKind::Out) {
        if (t.ltrim) pending_text.assign(rstrip_sv(pending_text));
        flush();
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::Output;
        ExprParser ep{t.body, 0, unsupported};
        st->expr = ep.parse_expr();
        res.stmts.push_back(st);
        if (t.rtrim) strip_next = true;
        ++i;
        continue;
      }
      // Stmt tag
      ExprParser ep{t.body, 0, unsupported};
      const std::string head = ep.ident();
      bool is_term = false;
      for (const auto& term : terminators) {
        if (head == term) { is_term = true; break; }
      }
      if (is_term) {
        if (t.ltrim) pending_text.assign(rstrip_sv(pending_text));
        flush();
        if (t.rtrim) strip_next = true;
        res.terminator = head;
        res.term_body = t.body;
        ++i;
        return res;
      }
      if (t.ltrim) pending_text.assign(rstrip_sv(pending_text));
      flush();

      if (head == "if") {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::If;
        ExprP cond = ep.parse_expr();
        ++i;
        while (true) {
          BodyResult br = parse_body({"elif", "else", "endif"});
          st->branches.emplace_back(cond, std::move(br.stmts));
          if (br.terminator == "elif") {
            ExprParser ne{br.term_body, 0, unsupported};
            ne.ident();  // 跳过 elif
            cond = ne.parse_expr();
            continue;
          }
          if (br.terminator == "else") {
            st->else_body = parse_body({"endif"}).stmts;
          }
          break;
        }
        res.stmts.push_back(st);
        continue;
      }
      if (head == "for") {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::For;
        while (true) {
          st->targets.push_back(ep.ident());
          if (ep.accept_char(',')) continue;
          break;
        }
        ep.accept_word("in");
        st->iter = ep.parse_expr();
        ++i;
        st->body = parse_body({"endfor"}).stmts;
        res.stmts.push_back(st);
        continue;
      }
      if (head == "set") {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::Set;
        const std::string n1 = ep.ident();
        if (ep.accept_char('.')) {
          st->set_obj = std::make_shared<Expr>();
          st->set_obj->kind = EKind::Name;
          st->set_obj->name = n1;
          st->set_attr = ep.ident();
        } else {
          st->set_name = n1;
        }
        ep.accept_char('=');
        st->expr = ep.parse_expr();
        res.stmts.push_back(st);
        ++i;
        continue;
      }
      if (head == "macro") {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::Macro;
        st->macro_name = ep.ident();
        ep.accept_char('(');
        while (true) {
          const std::string p = ep.ident();
          if (p.empty()) break;
          st->params.push_back(p);
          if (ep.accept_char(',')) continue;
          ep.accept_char(')');
          break;
        }
        ++i;
        st->macro_body = parse_body({"endmacro"}).stmts;
        res.stmts.push_back(st);
        continue;
      }
      if (head == "generation") {
        auto st = std::make_shared<Stmt>();
        st->kind = SKind::Gen;
        ++i;
        st->macro_body = parse_body({"endgeneration"}).stmts;
        res.stmts.push_back(st);
        continue;
      }
      note("stmt:" + head);
      ++i;
    }
    flush();
    return res;
  }
};

}  // namespace

// ---------------------------------------------------------------- Impl

struct Template::Impl {
  std::vector<StmtP> top;
  std::unordered_map<std::string, MacroDef> macros;
  std::vector<std::string> unsupported;
};

std::unique_ptr<Template> Template::parse(const std::string& source,
                                          std::vector<std::string>* unsupported) {
  auto impl = std::make_shared<Impl>();
  if (unsupported) impl->unsupported = *unsupported;
  auto t = std::unique_ptr<Template>(new Template());
  t->impl_ = impl;

  StmtParser sp;
  sp.toks = lex_template(source);
  sp.unsupported = &impl->unsupported;
  impl->top = sp.parse_body({}).stmts;

  if (unsupported) *unsupported = impl->unsupported;
  return t;
}

bool Template::has_macro(std::string_view name) const {
  return impl_->macros.count(std::string(name)) > 0;
}

std::vector<std::string> Template::unsupported_constructs() const {
  return impl_->unsupported;
}

std::string Template::render(const json_mini::Value& context) const {
  EvalCtx ctx;
  ctx.macros = &impl_->macros;
  ctx.unsupported = &impl_->unsupported;
  Scope root;
  if (context.is_object()) {
    for (const auto& kv : context.as_object()) root.set(kv.first, kv.second);
  }
  ctx.root = &root;
  Evaluator ev(ctx);
  return ev.render_body(impl_->top, root);
}

}  // namespace pt10::jinja_mini