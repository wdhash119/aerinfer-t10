# pt10_test_ple — PLE 表 mmap / 三档驻留降级 / CPU 查表对拍（w-kvple）
add_executable(pt10_test_ple test_ple.cpp)
target_include_directories(pt10_test_ple PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ple
)
target_link_libraries(pt10_test_ple PRIVATE pt10_ple)
target_compile_options(pt10_test_ple PRIVATE -Wall -Wextra)
add_test(NAME ple COMMAND pt10_test_ple)
set_tests_properties(ple PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=3;PT10_QWEN4_PLE_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf")
