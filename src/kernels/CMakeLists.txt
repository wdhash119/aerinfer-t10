# pt10_kernels：sm_75 内核静态库（owner: w-kernel，见 docs/CONTRACTS.md）。
# enable_language(CUDA) 已由顶层 project(... LANGUAGES CXX CUDA) 打开。

add_library(pt10_kernels STATIC
  device_cuda.cu
  dot_gemv.cu
  mmq_gemv.cu
  fdec_int8tc_sm75.cu
  fattn_q8_sm75.cu
  lmhead_prune_sm75.cu)

target_include_directories(pt10_kernels PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(pt10_kernels PUBLIC pt10_api)

# -Xptxas -v：把每内核的寄存器/spill 汇总进构建日志（seppia 的门禁思路，只借设计）。
# 产物解析见 pt10-probe 报告与 docs/STATUS.md 的 spill 汇总。
target_compile_options(pt10_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)

# 数值门默认不开 fast math（顶层 PT10_FAST_MATH=OFF）；这里不额外加选项。