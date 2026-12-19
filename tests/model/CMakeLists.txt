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

# pt10_test_gpu_model — M2-2b GPU 全模型前向编排测试。
# 编排实现在 src/model/gpu_model.cu（pt10_model 已链 pt10_kernels 拿 GPU 算子），
# 本测试只调用 gpu_model.hpp 公开 API + 对照 M2-1 golden。pt10_model PUBLIC 链
# pt10_kernels/pt10_arch，pt10_gguf 由 pt10_arch 传递（GgufWeightTable 需要）。
# 合成 Profile 结构验证必跑；真实 bundle 整模对拍需要 PT10_REAL_WEIGHTS=1（昂贵），
# bundle 缺失或 env 未设时退出 77（SKIP）。标签 real-weights 从常规 ctest 隔离。
add_executable(pt10_test_gpu_model test_gpu_model.cu)
target_link_libraries(pt10_test_gpu_model PRIVATE pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_gpu_model PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME model_gpu_model COMMAND pt10_test_gpu_model)
set_tests_properties(model_gpu_model PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(model_gpu_model PROPERTIES LABELS "real-weights;gpu-model")
# pt10_test_gpu_model_tp — M2-3 Phase B（T-9）：gpu_model TP 入口（分片 + allreduce）数值门。
# 合成小几何 + fork nranks（默认 2，CUDA_VISIBLE_DEVICES=1,2）；4-rank 需 PT10_TEST_NRANKS=4
# 与四卡空闲。可见设备不足时 SKIP rc=77。秒级。
add_executable(pt10_test_gpu_model_tp test_gpu_model_tp.cu)
target_link_libraries(pt10_test_gpu_model_tp PRIVATE pt10_model pt10_parallel pt10_arch pt10_gguf)
target_compile_options(pt10_test_gpu_model_tp PRIVATE -Wall -Wextra)
add_test(NAME model_gpu_model_tp COMMAND pt10_test_gpu_model_tp)
set_tests_properties(model_gpu_model_tp PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=1,2"
  SKIP_RETURN_CODE 77
  LABELS "gpu-model;tp"
  TIMEOUT 300)

# pt10_test_hc_batch — M11-3：HC 批处理融合内核（lo+inject / gate+mixed）vs 旧单 token
# 路径逐位对拍（合成几何：真实几何、ntok 边界、非对齐 width、lowrank>256 / streams>4 回退）。
add_executable(pt10_test_hc_batch test_hc_batch.cu)
target_link_libraries(pt10_test_hc_batch PRIVATE pt10_model pt10_kernels)
target_compile_options(pt10_test_hc_batch PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
add_test(NAME model_hc_batch COMMAND pt10_test_hc_batch)
set_tests_properties(model_hc_batch PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu-model;hc")

# pt10_test_gdn_batch — M11-4 GDN 批处理/单步 state 核逐位对拍（group 折叠 vs 旧 expand 路径）。
add_executable(pt10_test_gdn_batch test_gdn_batch.cu)
target_link_libraries(pt10_test_gdn_batch PRIVATE pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_gdn_batch PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME model_gdn_batch COMMAND pt10_test_gdn_batch)

# pt10_test_moe_expc — M11-5 decode 异步专家上传逐位对拍 + prefill bypass 只读热池命中。
add_executable(pt10_test_moe_expc test_moe_expc.cu)
target_link_libraries(pt10_test_moe_expc PRIVATE pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_moe_expc PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME model_moe_expc COMMAND pt10_test_moe_expc)

# pt10_test_decode_opt — M12-3：HC Q8_0 直读（decode 单 token）与 lmhead_prune_sm75 贪心 argmax 对拍。
add_executable(pt10_test_decode_opt test_decode_opt.cu)
target_link_libraries(pt10_test_decode_opt PRIVATE pt10_model pt10_kernels)
target_compile_options(pt10_test_decode_opt PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
add_test(NAME model_decode_opt COMMAND pt10_test_decode_opt)
set_tests_properties(model_decode_opt PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu-model;decode")


# pt10_test_device_route — M13-P0（T-24）：设备端 MoE decode（device-route）+ 专家指针表逐位对拍。
add_executable(pt10_test_device_route test_device_route.cu)
target_link_libraries(pt10_test_device_route PRIVATE pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_device_route PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
add_test(NAME model_device_route COMMAND pt10_test_device_route)
set_tests_properties(model_device_route PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu-model;decode")
