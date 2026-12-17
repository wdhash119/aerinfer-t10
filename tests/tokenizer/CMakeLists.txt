# pt10_test_tokenizer — BPE + Jinja 子集 + 真实词表往返（w-api）
add_executable(pt10_test_tokenizer test_tokenizer.cpp)
target_include_directories(pt10_test_tokenizer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_definitions(pt10_test_tokenizer PRIVATE PT10_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(pt10_test_tokenizer PRIVATE pt10_tokenizer)
if(TARGET pt10_gguf)
  target_link_libraries(pt10_test_tokenizer PRIVATE pt10_gguf)
  target_compile_definitions(pt10_test_tokenizer PRIVATE PT10_HAS_GGUF=1)
endif()
target_compile_options(pt10_test_tokenizer PRIVATE -Wall -Wextra)
add_test(NAME tokenizer COMMAND pt10_test_tokenizer)
# 真实 Qwen4 词表路径（WS-DEVGUET）；文件不存在时测试自动跳过该部分。
set_tests_properties(tokenizer PROPERTIES
  ENVIRONMENT "PT10_QWEN4_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf")