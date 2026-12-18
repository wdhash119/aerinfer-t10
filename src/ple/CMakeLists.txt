# src/ple — host-RAM n-gram PLE 表（owner: w-kvple）+ M4-3 PLE GPU 基础模块（owner: worker-ple）
add_library(pt10_ple STATIC
  ple_table.cpp
  ple_forward.cpp
  ple_cuda.cu
  ple_gpu.cu
)
target_link_libraries(pt10_ple PUBLIC pt10_api)
target_include_directories(pt10_ple PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(pt10_ple PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
