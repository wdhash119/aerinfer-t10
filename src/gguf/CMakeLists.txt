# pt10_gguf：GGUF 直读 + 块量化解码 + bundle 分片（owner: w-loader）
add_library(pt10_gguf STATIC
  gguf_file.cpp
  ggml_types.cpp
  dequant.cpp
  bundle.cpp
)
# 私有头（gguf_internal.hpp）给 tests/gguf 用，随库导出 include 路径。
target_include_directories(pt10_gguf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_gguf PUBLIC pt10_api pt10_tensor)
target_compile_features(pt10_gguf PUBLIC cxx_std_17)
