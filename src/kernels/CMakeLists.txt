# pt10_kernels：sm_75 内核静态库（owner: w-kernel，见 docs/CONTRACTS.md）。
# enable_language(CUDA) 已由顶层 project(... LANGUAGES CXX CUDA) 打开。
#
# 只挂已存在的源文件（EXISTS guard），避免半成品源文件卡住全树 configure。
set(PT10_KERNEL_SOURCES
  device_cuda.cu
  dot_gemv.cu
  gpu_ops.cu
  full_attn_batch.cu
  moe_batch.cu
  mmq_gemv.cu
  fdec_int8tc_sm75.cu
  fattn_q8_sm75.cu
  fattn_q8_d256.cu
  kv_quant_gpu.cu
  lmhead_prune_sm75.cu
  tc_q8_gemm.cu)
set(PT10_KERNEL_SOURCES_EXISTING "")
foreach(f IN LISTS PT10_KERNEL_SOURCES)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
    list(APPEND PT10_KERNEL_SOURCES_EXISTING ${f})
  endif()
endforeach()

if(PT10_KERNEL_SOURCES_EXISTING)
  add_library(pt10_kernels STATIC ${PT10_KERNEL_SOURCES_EXISTING})
  target_include_directories(pt10_kernels PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_link_libraries(pt10_kernels PUBLIC pt10_api)
  # -Xptxas -v：把每内核的寄存器/spill 汇总进构建日志（seppia 的门禁思路，只借设计）。
  target_compile_options(pt10_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
else()
  add_library(pt10_kernels INTERFACE)
  target_include_directories(pt10_kernels INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_link_libraries(pt10_kernels INTERFACE pt10_api)
endif()

# 数值门默认不开 fast math（顶层 PT10_FAST_MATH=OFF）；这里不额外加选项。
