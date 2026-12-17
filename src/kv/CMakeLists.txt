# src/kv — 分页 KV + 可插拔 codec（owner: w-kvple）
add_library(pt10_kv STATIC
  kv_codec.cpp
  kv_cache.cpp
)
target_link_libraries(pt10_kv PUBLIC pt10_api pt10_tensor)
target_include_directories(pt10_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(pt10_kv PRIVATE -Wall -Wextra)
