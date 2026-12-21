// SPDX-License-Identifier: Apache-2.0
// 单元测试：output_parser.hpp（<think> 分离、JSON/XML/裸 <function> 工具调用、流式跨 chunk 标签切分）。
#include "server/output_parser.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_fails = 0;

void check(bool cond, const std::string& name) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", name.c_str());
    ++g_fails;
  }
}

void test_thinking_non_stream() {
  using namespace pt10::api::detail;
  // 1) 标准闭合 <think>...</think>
  {
    auto p = parse_model_output("<think>step 1\nstep 2</think>\n\nHello!", true, false, false);
    check(p.reasoning == "step 1\nstep 2", "closed think reasoning");
    check(p.content == "Hello!", "closed think content");
  }
  // 2) 未闭合 <think>
  {
    auto p = parse_model_output("<think>still thinking", true, false, false);
    check(p.reasoning == "still thinking", "unclosed think reasoning");
    check(p.content.empty(), "unclosed think content empty");
  }
  // 3) 模板已预置 <think>，模型输出仅含 </think>
  {
    auto p = parse_model_output("draft math here\n</think>\n42", true, false, false);
    check(p.reasoning == "draft math here\n", "close-only think reasoning");
    check(p.content == "42", "close-only think content");
  }
  // 4) 关闭 parse_thinking 时保留原文
  {
    auto p = parse_model_output("<think>raw</think>ok", false, false, false);
    check(p.reasoning.empty(), "disabled think reasoning empty");
    check(p.content == "<think>raw</think>ok", "disabled think content intact");
  }
}

void test_tool_calls_non_stream() {
  using namespace pt10::api::detail;
  // 1) OpenAI JSON 格式
  {
    auto p = parse_model_output(
        "Checking...\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>",
        false, true, false, 1);
    check(p.tool_calls.size() == 1, "json tool_call count == 1");
    check(p.tool_calls[0].id.rfind("call_", 0) == 0, "openai tool_call id prefix");
    check(p.tool_calls[0].name == "get_weather", "json tool_call name");
    check(p.tool_calls[0].arguments_json == "{\"city\":\"Tokyo\"}", "json tool_call args");
    check(p.content == "Checking...", "json tool_call remaining content");
  }
  // 2) Qwen XML 形式 + Anthropic id 前缀
  {
    auto p = parse_model_output(
        "<tool_call>\n<function=add>\n<parameter=a>3</parameter>\n<parameter=b>4</parameter>\n</function>\n</tool_call>",
        false, true, true, 7);
    check(p.tool_calls.size() == 1, "xml tool_call count == 1");
    check(p.tool_calls[0].id.rfind("toolu_", 0) == 0, "anthropic toolu_ id prefix");
    check(p.tool_calls[0].name == "add", "xml tool_call name");
    check(p.tool_calls[0].arguments_obj.find("a") &&
              p.tool_calls[0].arguments_obj.find("a")->as_integer() == 3,
          "xml tool_call typed int param");
  }
  // 3) 裸 <function=NAME>...</function>（Qwen4 无 <tool_call> 外壳）
  {
    auto p = parse_model_output(
        "Simple call.\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n",
        false, true, false, 1);
    check(p.tool_calls.size() == 1, "bare function count == 1");
    check(p.tool_calls[0].name == "get_weather", "bare function name");
    check(p.tool_calls[0].arguments_json == "{\"city\":\"Tokyo\"}", "bare function args");
    check(p.content == "Simple call.", "bare function remaining content");
  }
}

void test_stream_splitter() {
  using namespace pt10::api::detail;
  const std::string full =
      "<think>abc</think>\nFinal <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
  StreamTagSplitter sp(true, true);
  std::string r_acc, c_acc;
  // 逐字节输入，最严苛的跨 chunk 边界测试
  for (char ch : full) {
    auto d = sp.feed(std::string_view(&ch, 1));
    r_acc += d.reasoning;
    c_acc += d.content;
  }
  auto tail = sp.finish();
  r_acc += tail.reasoning;
  c_acc += tail.content;

  check(r_acc == "abc", "stream byte-by-byte reasoning == 'abc' (got '" + r_acc + "')");
  check(c_acc == "Final ", "stream byte-by-byte content == 'Final ' (got '" + c_acc + "')");
  check(sp.saw_tool_call(), "stream detected tool_call");
  auto parsed = parse_model_output(sp.raw_tool_buf(), false, true, false, 1);
  check(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "ping",
        "stream raw_tool_buf parsed ping tool_call");
}

void test_format_tools_instruction() {
  using namespace pt10::api::detail;
  namespace jm = pt10::json_mini;
  std::string err;
  auto tools = jm::Value::parse(
      R"([
        {"type":"function","function":{"name":"f1","description":"d1","parameters":{"type":"object"}}},
        {"name":"f2","description":"d2","input_schema":{"type":"object"}}
      ])",
      &err);
  check(err.empty(), "tools json parse ok");
  auto none = jm::Value::string("none");
  check(format_tools_instruction(&tools, &none).empty(), "tool_choice=none omits tools");
  auto req = jm::Value::string("required");
  const std::string s = format_tools_instruction(&tools, &req);
  check(s.find("\"f1\"") != std::string::npos && s.find("\"f2\"") != std::string::npos,
        "format_tools_instruction includes OpenAI & Anthropic tools");
  check(s.find("MUST call at least one function") != std::string::npos,
        "tool_choice=required appends constraint");
}

}  // namespace

int main() {
  test_thinking_non_stream();
  test_tool_calls_non_stream();
  test_stream_splitter();
  test_format_tools_instruction();
  if (g_fails > 0) {
    std::fprintf(stderr, "pt10_test_output_parser: %d failure(s)\n", g_fails);
    return 1;
  }
  std::fprintf(stdout, "pt10_test_output_parser: ALL PASSED\n");
  return 0;
}
