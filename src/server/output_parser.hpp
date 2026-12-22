// SPDX-License-Identifier: Apache-2.0
// 输出解析与工具/思考格式化辅助（仅 server 内部使用，不改动冻结头 include/pt10/*.hpp）。
// 支持：
//   1. <think>...</think> 推理块与正文分离（流式 + 非流式）
//   2. <tool_call>{...}</tool_call> 与 Qwen XML 工具调用解析
//   3. OpenAI / Anthropic / Responses 工具定义注入 system prompt
#pragma once

#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "server/json_mini.hpp"

namespace pt10::api::detail {

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;  // compact JSON object string, default "{}"
  json_mini::Value arguments_obj;
};

struct ParsedOutput {
  std::string reasoning;
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
};

inline std::string trim_ws(std::string_view s) {
  std::size_t a = 0;
  std::size_t b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

inline std::string make_tool_call_id(std::uint64_t seq_num, bool anthropic) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out = anthropic ? "toolu_" : "call_";
  for (int i = 11; i >= 0; --i) {
    out.push_back(kHex[(seq_num >> (i * 4)) & 0xFu]);
  }
  return out;
}

// 解析单个 <tool_call>...</tool_call> 内部文本（支持 JSON 对象或 Qwen XML <function=name>）。
inline bool parse_one_tool_call(std::string_view raw, std::uint64_t seq_num, bool anthropic,
                                ParsedToolCall* out) {
  const std::string body = trim_ws(raw);
  if (body.empty()) return false;

  // 1) JSON 形式：{"name": "...", "arguments": {...} | "..."}
  std::string perr;
  json_mini::Value v = json_mini::Value::parse(body, &perr);
  if (perr.empty() && v.is_object()) {
    const json_mini::Value* name_v = v.find("name");
    if (!name_v || !name_v->is_string() || name_v->as_string().empty()) return false;
    out->id = make_tool_call_id(seq_num, anthropic);
    out->name = name_v->as_string();
    const json_mini::Value* args_v = v.find("arguments");
    if (!args_v) args_v = v.find("parameters");
    if (!args_v) args_v = v.find("input");
    if (args_v && args_v->is_object()) {
      out->arguments_obj = *args_v;
      out->arguments_json = args_v->dump(-1);
    } else if (args_v && args_v->is_string()) {
      std::string aerr;
      json_mini::Value parsed_args = json_mini::Value::parse(args_v->as_string(), &aerr);
      if (aerr.empty() && parsed_args.is_object()) {
        out->arguments_obj = parsed_args;
        out->arguments_json = parsed_args.dump(-1);
      } else {
        out->arguments_obj = json_mini::Value::object();
        out->arguments_json = args_v->as_string().empty() ? "{}" : args_v->as_string();
      }
    } else {
      out->arguments_obj = json_mini::Value::object();
      out->arguments_json = "{}";
    }
    return true;
  }

  // 2) Qwen3/4 XML 形式：<function=NAME>\n<parameter=KEY>VAL</parameter>\n</function>
  const std::size_t fpos = body.find("<function=");
  if (fpos != std::string::npos) {
    const std::size_t name_start = fpos + 10;
    const std::size_t name_end = body.find('>', name_start);
    if (name_end != std::string::npos) {
      std::string fn_name = trim_ws(std::string_view(body).substr(name_start, name_end - name_start));
      if (!fn_name.empty()) {
        json_mini::Object args;
        std::size_t cursor = name_end + 1;
        while (true) {
          const std::size_t ppos = body.find("<parameter=", cursor);
          if (ppos == std::string::npos) break;
          const std::size_t kstart = ppos + 11;
          const std::size_t kend = body.find('>', kstart);
          if (kend == std::string::npos) break;
          const std::string key = trim_ws(std::string_view(body).substr(kstart, kend - kstart));
          const std::size_t vstart = kend + 1;
          const std::size_t vend = body.find("</parameter>", vstart);
          if (vend == std::string::npos) break;
          const std::string val_str = trim_ws(std::string_view(body).substr(vstart, vend - vstart));
          std::string verr;
          json_mini::Value parsed_val = json_mini::Value::parse(val_str, &verr);
          if (verr.empty()) {
            args.push_back({key, std::move(parsed_val)});
          } else {
            args.push_back({key, json_mini::Value::string(val_str)});
          }
          cursor = vend + 12;
        }
        out->id = make_tool_call_id(seq_num, anthropic);
        out->name = std::move(fn_name);
        out->arguments_obj = json_mini::Value::object(std::move(args));
        out->arguments_json = out->arguments_obj.dump(-1);
        return true;
      }
    }
  }
  return false;
}

// 非流式解析完整输出 -> reasoning + content + tool_calls。
inline ParsedOutput parse_model_output(std::string_view text, bool parse_thinking,
                                       bool parse_tools, bool anthropic_ids,
                                       std::uint64_t id_base = 1,
                                       bool start_in_think = false) {
  ParsedOutput res;
  std::string remaining(text);

  if (parse_thinking) {
    static constexpr std::string_view kOpen = "<think>";
    static constexpr std::string_view kClose = "</think>";
    // 若模板已在 prompt 末尾注入了 <think>，模型输出会直接从思考正文开始、只带 </think>（或被截断未闭合）
    const std::size_t first_open = remaining.find(kOpen);
    const std::size_t first_close = remaining.find(kClose);
    if (first_close != std::string::npos &&
        (first_open == std::string::npos || first_close < first_open)) {
      res.reasoning.append(remaining, 0, first_close);
      remaining.erase(0, first_close + kClose.size());
    } else if (start_in_think && first_open == std::string::npos &&
               first_close == std::string::npos) {
      res.reasoning = std::move(remaining);
      remaining.clear();
    }
    std::string cleaned;
    std::size_t pos = 0;
    while (pos < remaining.size()) {
      const std::size_t op = remaining.find(kOpen, pos);
      if (op == std::string::npos) {
        cleaned.append(remaining, pos, std::string::npos);
        break;
      }
      cleaned.append(remaining, pos, op - pos);
      const std::size_t inner = op + kOpen.size();
      const std::size_t cl = remaining.find(kClose, inner);
      if (cl == std::string::npos) {
        // 未闭合 <think>：全部归入 reasoning
        if (!res.reasoning.empty()) res.reasoning.push_back('\n');
        res.reasoning.append(remaining, inner, std::string::npos);
        pos = remaining.size();
        break;
      }
      if (!res.reasoning.empty()) res.reasoning.push_back('\n');
      res.reasoning.append(remaining, inner, cl - inner);
      pos = cl + kClose.size();
    }
    remaining = std::move(cleaned);
  }

  if (parse_tools) {
    static constexpr std::string_view kOpen = "<tool_call>";
    static constexpr std::string_view kClose = "</tool_call>";
    std::string cleaned;
    std::size_t pos = 0;
    std::uint64_t idx = 0;
    while (pos < remaining.size()) {
      const std::size_t op = remaining.find(kOpen, pos);
      if (op == std::string::npos) {
        cleaned.append(remaining, pos, std::string::npos);
        break;
      }
      cleaned.append(remaining, pos, op - pos);
      const std::size_t inner = op + kOpen.size();
      const std::size_t cl = remaining.find(kClose, inner);
      if (cl == std::string::npos) {
        // 截断的 <tool_call> 保留在正文中，避免丢信息
        cleaned.append(remaining, op, std::string::npos);
        break;
      }
      ParsedToolCall tc;
      if (parse_one_tool_call(std::string_view(remaining).substr(inner, cl - inner),
                              id_base + idx, anthropic_ids, &tc)) {
        res.tool_calls.push_back(std::move(tc));
        ++idx;
      } else {
        cleaned.append(remaining, op, (cl + kClose.size()) - op);
      }
      pos = cl + kClose.size();
    }
    remaining = std::move(cleaned);
    // 兼容无 <tool_call> 外壳、直接输出 <function=NAME>...</function> 的 Qwen4 形式
    if (remaining.find("<function=") != std::string::npos) {
      static constexpr std::string_view kFOpen = "<function=";
      static constexpr std::string_view kFClose = "</function>";
      std::string cleaned2;
      std::size_t pos2 = 0;
      while (pos2 < remaining.size()) {
        const std::size_t op = remaining.find(kFOpen, pos2);
        if (op == std::string::npos) {
          cleaned2.append(remaining, pos2, std::string::npos);
          break;
        }
        cleaned2.append(remaining, pos2, op - pos2);
        const std::size_t cl = remaining.find(kFClose, op);
        if (cl == std::string::npos) {
          cleaned2.append(remaining, op, std::string::npos);
          break;
        }
        const std::size_t end_pos = cl + kFClose.size();
        ParsedToolCall tc;
        if (parse_one_tool_call(std::string_view(remaining).substr(op, end_pos - op),
                                id_base + idx, anthropic_ids, &tc)) {
          res.tool_calls.push_back(std::move(tc));
          ++idx;
        } else {
          cleaned2.append(remaining, op, end_pos - op);
        }
        pos2 = end_pos;
      }
      remaining = std::move(cleaned2);
    }
  }
  if (!res.reasoning.empty() || !res.tool_calls.empty()) {
    std::size_t a = 0;
    while (a < remaining.size() && (remaining[a] == '\n' || remaining[a] == '\r')) ++a;
    std::size_t b = remaining.size();
    while (b > a && (remaining[b - 1] == '\n' || remaining[b - 1] == '\r' || remaining[b - 1] == ' '))
      --b;
    res.content = remaining.substr(a, b - a);
  } else {
    res.content = std::move(remaining);
  }
  return res;
}

// 计算 buf 末尾有多少字节是 tag 的前缀（用于流式切分时避免泄露半截标签）。
inline std::size_t trailing_partial_tag_len(std::string_view buf, std::string_view tag) {
  const std::size_t max_k = (tag.size() > 1 && buf.size() >= 1)
                                ? std::min(tag.size() - 1, buf.size())
                                : 0;
  for (std::size_t k = max_k; k >= 1; --k) {
    if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) return k;
  }
  return 0;
}

// 流式增量状态机：把原始 token 流实时拆分为 reasoning_delta / content_delta。
// 若启用了 parse_tools，检测到 <tool_call> 后把后续工具块缓冲到流结束由调用方统一发出 tool_calls。
class StreamTagSplitter {
 public:
  StreamTagSplitter(bool parse_thinking, bool parse_tools, bool start_in_think = false)
      : parse_thinking_(parse_thinking),
        parse_tools_(parse_tools),
        in_think_(parse_thinking && start_in_think) {}

  struct Delta {
    std::string reasoning;
    std::string content;
    bool entered_tool_call = false;
  };

  Delta feed(std::string_view chunk) {
    Delta out;
    if (!parse_thinking_ && !parse_tools_) {
      out.content.assign(chunk);
      return out;
    }
    buf_.append(chunk);
    drain(&out, /*flush=*/false);
    return out;
  }

  Delta finish() {
    Delta out;
    if (!parse_thinking_ && !parse_tools_) return out;
    drain(&out, /*flush=*/true);
    return out;
  }

  const std::string& raw_tool_buf() const noexcept { return tool_buf_; }
  bool saw_tool_call() const noexcept { return saw_tool_call_; }

 private:
  void drain(Delta* out, bool flush) {
    while (!buf_.empty()) {
      if (in_tool_) {
        tool_buf_.append(buf_);
        buf_.clear();
        return;
      }
      if (in_think_) {
        static constexpr std::string_view kClose = "</think>";
        const std::size_t pos = buf_.find(kClose);
        if (pos != std::string::npos) {
          out->reasoning.append(buf_, 0, pos);
          buf_.erase(0, pos + kClose.size());
          in_think_ = false;
          skip_leading_nl_ = true;
          continue;
        }
        const std::size_t hold = flush ? 0 : trailing_partial_tag_len(buf_, kClose);
        const std::size_t emit = buf_.size() - hold;
        if (emit > 0) {
          out->reasoning.append(buf_, 0, emit);
          buf_.erase(0, emit);
        }
        return;
      }

      // 跳过紧随 </think> 的换行（即使跨 chunk 到达）
      if (skip_leading_nl_) {
        while (!buf_.empty() && (buf_[0] == '\n' || buf_[0] == '\r')) buf_.erase(0, 1);
        if (buf_.empty()) return;
        skip_leading_nl_ = false;
      }

      // 普通正文模式：同时寻找 <think> 与 <tool_call>
      static constexpr std::string_view kThinkOpen = "<think>";
      static constexpr std::string_view kToolOpen = "<tool_call>";
      const std::size_t tp = parse_thinking_ ? buf_.find(kThinkOpen) : std::string::npos;
      const std::size_t cp = parse_tools_ ? buf_.find(kToolOpen) : std::string::npos;
      const std::size_t next = std::min(tp, cp);
      if (next != std::string::npos) {
        if (next > 0) out->content.append(buf_, 0, next);
        if (next == tp) {
          buf_.erase(0, next + kThinkOpen.size());
          in_think_ = true;
        } else {
          in_tool_ = true;
          saw_tool_call_ = true;
          out->entered_tool_call = true;
          tool_buf_.append(buf_, next, std::string::npos);
          buf_.clear();
          return;
        }
        continue;
      }

      std::size_t hold = 0;
      if (!flush) {
        if (parse_thinking_) hold = std::max(hold, trailing_partial_tag_len(buf_, kThinkOpen));
        if (parse_tools_) hold = std::max(hold, trailing_partial_tag_len(buf_, kToolOpen));
      }
      const std::size_t emit = buf_.size() - hold;
      if (emit > 0) {
        out->content.append(buf_, 0, emit);
        buf_.erase(0, emit);
      }
      return;
    }
  }

  bool parse_thinking_ = true;
  bool parse_tools_ = false;
  bool in_think_ = false;
  bool skip_leading_nl_ = false;
  bool in_tool_ = false;
  bool saw_tool_call_ = false;
  std::string buf_;
  std::string tool_buf_;
};

// 将 OpenAI / Anthropic / Responses 的 tools 数组序列化为 Qwen 风格 <tools> 系统提示。
inline std::string format_tools_instruction(const json_mini::Value* tools,
                                            const json_mini::Value* tool_choice) {
  if (!tools || !tools->is_array() || tools->as_array().empty()) return {};
  if (tool_choice && tool_choice->is_string() && tool_choice->as_string() == "none") return {};

  std::string out;
  out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n";
  out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
  for (const auto& t : tools->as_array()) {
    if (!t.is_object()) continue;
    out.push_back('\n');
    // 兼容 OpenAI {type:"function", function:{...}} / Responses {type:"function", name, parameters} / Anthropic {name, description, input_schema}
    if (const auto* fn = t.find("function"); fn && fn->is_object()) {
      out += t.dump(-1);
    } else if (const auto* name = t.find("name"); name && name->is_string()) {
      json_mini::Object fn_obj;
      fn_obj.push_back({"name", *name});
      if (const auto* d = t.find("description")) fn_obj.push_back({"description", *d});
      if (const auto* p = t.find("parameters")) fn_obj.push_back({"parameters", *p});
      else if (const auto* is = t.find("input_schema")) fn_obj.push_back({"parameters", *is});
      else fn_obj.push_back({"parameters", json_mini::Value::object()});
      out += json_mini::Value::object({
          {"type", json_mini::Value::string("function")},
          {"function", json_mini::Value::object(std::move(fn_obj))},
      }).dump(-1);
    }
  }
  out += "\n</tools>\n\nFor each function call, return a json object with function name and "
         "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
         "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";

  if (tool_choice && tool_choice->is_string() && tool_choice->as_string() == "required") {
    out += "\nYou MUST call at least one function from <tools>.";
  } else if (tool_choice && tool_choice->is_object()) {
    if (const auto* fn = tool_choice->find("function"); fn && fn->is_object()) {
      if (const auto* n = fn->find("name"); n && n->is_string()) {
        out += "\nYou MUST call the function \"" + n->as_string() + "\".";
      }
    } else if (const auto* n = tool_choice->find("name"); n && n->is_string()) {
      out += "\nYou MUST call the function \"" + n->as_string() + "\".";
    }
  }
  return out;
}

}  // namespace pt10::api::detail
