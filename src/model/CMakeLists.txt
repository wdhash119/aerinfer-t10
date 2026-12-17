# pt10_model：CPU 参考前向（decoder block 算子 + 合成权重 + 数值门留位），纯主机侧无 CUDA 依赖。
add_library(pt10_model STATIC
  ops.cpp
  weights.cpp
  hyper_connection.cpp
  model.cpp
  numerical_gate.cpp
)
target_include_directories(pt10_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_model PUBLIC pt10_api pt10_arch)
target_compile_features(pt10_model PUBLIC cxx_std_17)
target_compile_options(pt10_model PRIVATE -Wall -Wextra)
