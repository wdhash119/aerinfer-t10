# pt10_model：CPU 参考前向（ops/weights/real_weights/hyper_connection/model/numerical_gate）
# + M2-2b GPU 全模型前向编排（gpu_model.cu，owner: w-model）。
#
# real_weights.cpp 依赖 pt10_gguf 的 GgufBundle/GgufFile 符号，由 pt10_arch PUBLIC 链
# pt10_gguf 传递（看板 M-85/M-86 裁决），本库不直接链。
#
# gpu_model.cu 是 CUDA 源（顶层 project(... LANGUAGES CXX CUDA) 已启用 CUDA 语言），
# 依赖 pt10_kernels 的 gpu_ops.hpp 公开 API（gpu_hc_read/gpu_hc_write/gpu_lm_head 等）。
# 用 EXISTS guard 挂 .cu，避免半成品源文件卡住全树 configure（与 src/kernels 同模式）。
add_library(pt10_model STATIC
  ops.cpp
  weights.cpp
  real_weights.cpp
  hyper_connection.cpp
  model.cpp
  numerical_gate.cpp
)
# M3-1：raw mmap 字节访问（real_weights 的 raw_view() 用）；仅主机 API，挂在纯 C++ 库上。
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_raw_mmap.cpp)
  target_sources(pt10_model PRIVATE gpu_raw_mmap.cpp)
endif()
target_include_directories(pt10_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_model PUBLIC pt10_api pt10_arch)
# M4-5：CPU 参考 PLE 钩子/单卡 fast PLE 接入依赖 pt10_ple（ple_forward / PleTable / ple_gpu）。
if(TARGET pt10_ple)
  target_link_libraries(pt10_model PUBLIC pt10_ple)
endif()
target_compile_features(pt10_model PUBLIC cxx_std_17)
target_compile_options(pt10_model PRIVATE -Wall -Wextra)

# M2-2b GPU 整模型编排（gpu_model.cu）。依赖 pt10_kernels 的 GPU 算子。
# 仅当 gpu_model.cu 存在时挂入（部分同步副本可能没有），并链 pt10_kernels。
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_model.cu)
  target_sources(pt10_model PRIVATE gpu_model.cu)
  # M3-1：GPU 驻留前向管线（gpu_forward_fast.cu）与私有 glue kernel（gpu_glue.cu）。
  # 用 EXISTS guard 挂 .cu，避免部分同步副本缺文件时卡住 configure。
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_forward_fast.cu)
    target_sources(pt10_model PRIVATE gpu_forward_fast.cu)
  endif()
  # M9-1（T-48）：单卡预填批处理内核（HC / GDN / FullAttn 跨 token 批处理）。
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_prefill_batch.cu)
    target_sources(pt10_model PRIVATE gpu_prefill_batch.cu)
  endif()
  # M4-1：TP 设备驻留前向管线（gpu_forward_tp_fast.cu）。
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_forward_tp_fast.cu)
    target_sources(pt10_model PRIVATE gpu_forward_tp_fast.cu)
  endif()
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_glue.cu)
    target_sources(pt10_model PRIVATE gpu_glue.cu)
  endif()
  # M4-5：PLE 接入运行时（gpu_ple.cu，依赖 pt10_ple 的 ple_gpu/PleTable/ple_forward）。
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gpu_ple.cu)
    target_sources(pt10_model PRIVATE gpu_ple.cu)
  endif()
  # P7：Qwen3-VL / Qwen4-VL ViT + qwen3vl_merger CUDA 编码器。
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vision_encoder.cu)
    target_sources(pt10_model PRIVATE vision_encoder.cu)
  endif()
  target_link_libraries(pt10_model PUBLIC pt10_kernels)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(pt10_model PUBLIC CUDA::cublas)
  # T-9（M2-3 Phase B）：gpu_model 的 TP 入口用 TpWeightProvider/tp_allreduce_sum/tp_allgather_rows。
  if(TARGET pt10_parallel)
    target_link_libraries(pt10_model PUBLIC pt10_parallel)
  endif()
  # -ffp-contract=off：与 tests/kernels/pt10_test_gpu_ops 一致，禁止 FMA 收缩，保证对拍可复现。
  target_compile_options(pt10_model PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
endif()