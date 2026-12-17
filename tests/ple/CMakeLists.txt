# pt10_test_ple — PLE 表 mmap / 三档驻留降级 / CPU 查表对拍（w-kvple）
add_executable(pt10_test_ple test_ple.cpp)
target_include_directories(pt10_test_ple PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ple
  ${CMAKE_CURRENT_SOURCE_DIR}/../gguf
)
# open_from_bundle 现在走真实 GgufBundle 句柄（TensorInfo::part_index ->
# parts()[i].path()），所以测试要链 pt10_gguf；GgufBuilder 复用 tests/gguf 的合成器。
target_link_libraries(pt10_test_ple PRIVATE pt10_ple pt10_gguf)
target_compile_options(pt10_test_ple PRIVATE -Wall -Wextra)
add_test(NAME ple COMMAND pt10_test_ple)
set_tests_properties(ple PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=3;PT10_QWEN4_PLE_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf;PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle")
