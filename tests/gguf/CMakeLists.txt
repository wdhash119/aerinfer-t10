# pt10_test_gguf — GGUF header/metadata/目录 + 四种 bundle 形态 + 块解码对拍（w-loader）
#
# 真实 Qwen4 文件路径通过环境变量给（tests 内部也会回落到 WS-DEVGUET 默认路径）；
# 文件不存在时测试自动 SKIP，不 FAIL。
if(NOT TARGET pt10_gguf)
  return()
endif()
add_executable(pt10_test_gguf test_header.cpp test_decode.cpp)
target_include_directories(pt10_test_gguf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_test_gguf PRIVATE pt10_gguf pt10_tensor)
target_compile_options(pt10_test_gguf PRIVATE -Wall -Wextra)
add_test(NAME gguf COMMAND pt10_test_gguf)
set_tests_properties(gguf PROPERTIES
  ENVIRONMENT "PT10_QWEN4_TEXT_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf;PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle;PT10_QWEN4_SHARD_DIR=/public/llm/models/qwen/qwen4-35b-a3b-gguf/unsloth-UD-Q4_K_XL")
