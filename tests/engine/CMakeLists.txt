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

# pt10_test_engine_real — 真实 Engine 端到端（M2-5，opt-in）。
# 需要真实 bundle（WS-DEVGUET；env PT10_BUNDLE 可换路径）+ 真实分词器（pt10_tokenizer/pt10_gguf）。
# bundle 缺失或 PT10_REAL_ENGINE 未设时 SKIP（退出码 77，CTest SKIP_RETURN_CODE=77）；
# 整模前向一次很贵（CPU 参考 40 层约 9 分钟，GPU 后端视后端），故用标签 real-weights 隔离，
# 不属常规 ctest 快路。
add_executable(pt10_test_engine_real test_engine_real.cpp)
if(TARGET pt10_tokenizer)
  target_link_libraries(pt10_test_engine_real PRIVATE pt10_engine pt10_tokenizer pt10_model pt10_arch)
  if(TARGET pt10_gguf)
    target_link_libraries(pt10_test_engine_real PRIVATE pt10_gguf)
  endif()
  target_compile_options(pt10_test_engine_real PRIVATE -Wall -Wextra)
  add_test(NAME engine_real COMMAND pt10_test_engine_real)
  set_tests_properties(engine_real PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(engine_real PROPERTIES LABELS "real-weights")
endif()

# pt10_test_engine_tp — M4-4 Engine 多 rank TP 协议/启动器/清理无 GPU 单测。
# 不初始化 CUDA：控制帧编解码、socketpair I/O、worker 命令循环、TpWorkerGroup fork/
# 握手/错误传播/清理、Engine::create 拓扑拒绝（pp!=1、非 tp2/tp4、合成 TP）。
add_executable(pt10_test_engine_tp test_engine_tp.cpp)
target_link_libraries(pt10_test_engine_tp PRIVATE pt10_engine pt10_model pt10_arch)
if(TARGET pt10_gguf)
  target_link_libraries(pt10_test_engine_tp PRIVATE pt10_gguf)
else()
  target_sources(pt10_test_engine_tp PRIVATE gguf_link_stubs.cpp)
endif()
target_compile_options(pt10_test_engine_tp PRIVATE -Wall -Wextra)
add_test(NAME engine_tp COMMAND pt10_test_engine_tp)

# pt10_test_engine_tp_real — M4-4 Engine 多 rank TP 真实 bundle e2e（opt-in）。
# 默认 SKIP（退出码 77）；PT10_REAL_ENGINE_TP=1 时按 PT10_ENGINE_TP_SPEC（默认 tp2）跑，
# 需要独占 GPU 窗口与 /public/src/pt10-gpu.lock（由调用方管理）。
add_executable(pt10_test_engine_tp_real test_engine_tp_real.cpp)
if(TARGET pt10_tokenizer)
  target_link_libraries(pt10_test_engine_tp_real PRIVATE pt10_engine pt10_tokenizer pt10_model pt10_arch)
  if(TARGET pt10_gguf)
    target_link_libraries(pt10_test_engine_tp_real PRIVATE pt10_gguf)
  endif()
  target_compile_options(pt10_test_engine_tp_real PRIVATE -Wall -Wextra)
  add_test(NAME engine_tp_real COMMAND pt10_test_engine_tp_real)
  set_tests_properties(engine_tp_real PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(engine_tp_real PROPERTIES LABELS "real-weights")
endif()

# pt10_test_engine_ple_real — M6-1 Engine PLE opt-in 真实端到端（单卡 / 多 rank TP，opt-in）。
# 默认 SKIP（退出码 77）；设 PT10_REAL_ENGINE_PLE=1 后启用 PLE（PT10_GPU_PLE=1）并跑真实
# bundle prompt {1,2,3}：模型层 PLE 基线 top-1=96021；PT10_ENGINE_TP_SPEC 为空=单卡、
# tp2/tp4=多 rank TP（需要独占对应 GPU 与 /public/src/pt10-gpu.lock，由调用方管理）。
add_executable(pt10_test_engine_ple_real test_engine_ple_real.cpp)
if(TARGET pt10_tokenizer)
  target_link_libraries(pt10_test_engine_ple_real PRIVATE pt10_engine pt10_tokenizer pt10_model pt10_arch)
  if(TARGET pt10_gguf)
    target_link_libraries(pt10_test_engine_ple_real PRIVATE pt10_gguf)
  endif()
  target_compile_options(pt10_test_engine_ple_real PRIVATE -Wall -Wextra)
  add_test(NAME engine_ple_real COMMAND pt10_test_engine_ple_real)
  set_tests_properties(engine_ple_real PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(engine_ple_real PROPERTIES LABELS "real-weights")
endif()
