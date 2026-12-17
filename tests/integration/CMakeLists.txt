# tests/integration — 集成与数值黄金门（owner: w-integrate）
#
# Phase 1：真实 bundle -> GgufBundle -> arch::profile_from_gguf -> 定位单张量 ->
#          GgufBundle::decode_to_cpu -> 与 tests/integration/oracle（shale dequant.hpp 摘录）
#          逐位对拍 -> 快照写入/比对 tests/integration/golden/qwen4_bundle_golden.txt。
# 依赖 pt10_gguf（w-loader）与 pt10_arch（w-infra）的正式 CMake target；任一未落盘时不挂载。
# 真实 bundle 路径由环境变量 PT10_QWEN4_MANIFEST 给出（缺省回落 WS-DEVGUET 默认 manifest），
# 文件缺失时测试以退出码 77 报 SKIP（Ctest SKIP_RETURN_CODE=77），不 FAIL。
if(NOT TARGET pt10_gguf OR NOT TARGET pt10_arch OR NOT TARGET pt10_tensor)
  return()
endif()

add_executable(pt10_test_integration test_pipeline.cpp)
target_link_libraries(pt10_test_integration PRIVATE pt10_arch pt10_gguf pt10_tensor)
target_compile_definitions(pt10_test_integration PRIVATE
  PT10_INTEGRATION_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
target_compile_options(pt10_test_integration PRIVATE -Wall -Wextra)

add_test(NAME integration_pipeline COMMAND pt10_test_integration)
set_tests_properties(integration_pipeline PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle"
)
