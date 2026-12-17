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
