# pt10_test_engine — Engine::generate decode 循环单测（prefill/单步、采样、stop、取消、Usage/Telemetry）
# 链接口径（看板 M-85/M-86 裁决）：pt10_arch 现在 PUBLIC 链 pt10_gguf（→ pt10_tensor 的 device.cu），
# 本目标不再是纯主机 g++，也不链 pt10_tokenizer。分枝形状与 tests/arch / tests/model 一致：
# 有 pt10_gguf 就链真库，只有它未落盘时才编 gguf_link_stubs.cpp。
add_executable(pt10_test_engine test_engine.cpp)
target_link_libraries(pt10_test_engine PRIVATE pt10_engine pt10_model pt10_arch)
if(TARGET pt10_gguf)
  target_link_libraries(pt10_test_engine PRIVATE pt10_gguf)
else()
  # pt10_gguf 尚未落地时用桩满足 profile_gguf.o 的 9 个 GgufFile 符号；
  # 离线测试不会调用桩函数。
  target_sources(pt10_test_engine PRIVATE gguf_link_stubs.cpp)
endif()
target_compile_options(pt10_test_engine PRIVATE -Wall -Wextra)
add_test(NAME engine COMMAND pt10_test_engine)
