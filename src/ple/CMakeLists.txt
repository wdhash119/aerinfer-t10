# src/ple — host-RAM n-gram PLE 表（owner: w-kvple）
add_library(pt10_ple STATIC
  ple_table.cpp
  ple_forward.cpp
  ple_cuda.cu
)
target_link_libraries(pt10_ple PUBLIC pt10_api)
target_include_directories(pt10_ple PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(pt10_ple PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
