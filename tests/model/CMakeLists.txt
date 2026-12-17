# pt10_test_model — CPU 参考前向单测（算子 / 路由 / indexer / 合成权重 / 同路径断言 / 数值门）
# 链接口径（看板 M-85/M-86 裁决）：pt10_arch 现在 PUBLIC 链 pt10_gguf（→ pt10_tensor 的 device.cu），
# 本目标不再是纯主机 g++。分枝形状与 tests/arch/CMakeLists.txt 完全一致：有 pt10_gguf 就链真库，
# 只有它未落盘（部分同步的副本）时才编 gguf_link_stubs.cpp——桩不再无条件进可执行文件，
# 避免与 libpt10_gguf.a 的 gguf_file.cpp.o 重复定义，也让真实 GGUF 路径能被覆盖。
add_executable(pt10_test_model test_model.cpp)
target_link_libraries(pt10_test_model PRIVATE pt10_model pt10_arch)
if(TARGET pt10_gguf)
  target_link_libraries(pt10_test_model PRIVATE pt10_gguf)
else()
  # pt10_gguf 尚未落地时用桩满足 profile_gguf.o 的 9 个 GgufFile 符号；
  # 离线测试不会调用桩函数。
  target_sources(pt10_test_model PRIVATE gguf_link_stubs.cpp)
endif()
target_compile_options(pt10_test_model PRIVATE -Wall -Wextra)
add_test(NAME model COMMAND pt10_test_model)

# pt10_test_real_weights — 真实 GGUF 权重表（M2-1）测试：张量对账 + 单层/整模前向。
# bundle 缺失时 SKIP（退出码 77，CTest SKIP_RETURN_CODE=77）；真实 bundle 用例昂贵，
# 需要显式 PT10_REAL_WEIGHTS=1 才执行（否则只对账不打开 bundle 的层/整模前向）。
# 标签 real-weights 用于把昂贵用例从常规 ctest 里隔离（ctest -L real-weights）。
add_executable(pt10_test_real_weights test_real_weights.cpp)
target_link_libraries(pt10_test_real_weights PRIVATE pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_real_weights PRIVATE -Wall -Wextra)
add_test(NAME model_real_weights COMMAND pt10_test_real_weights)
set_tests_properties(model_real_weights PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(model_real_weights PROPERTIES LABELS "real-weights")