# src/ple — host-RAM n-gram PLE 表（owner: w-kvple）+ M4-3 PLE GPU 基础模块（owner: worker-ple）
add_library(pt10_ple STATIC
  ple_table.cpp
  ple_forward.cpp
  ple_cuda.cu
  ple_gpu.cu
)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(pt10_ple PUBLIC pt10_api PRIVATE CUDA::cublas)
# ple_table.cpp 的 open_from_bundle 依赖 pt10_gguf 的 GgufBundle 符号；显式声明依赖顺序，
# 供 pt10_model 等下游静态库正确链接（M4-5）。
if(TARGET pt10_gguf)
  target_link_libraries(pt10_ple PUBLIC pt10_gguf)
endif()
target_include_directories(pt10_ple PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(pt10_ple PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
