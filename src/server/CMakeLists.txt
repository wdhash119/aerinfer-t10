# pt10_server — HTTP/SSE 两族 API + MockEngine（w-api）
# json_mini.cpp 由 pt10_json 编译（见 src/tokenizer/CMakeLists.txt，避免循环依赖）。
add_library(pt10_server STATIC
  http_server.cpp
  mock_engine.cpp
)
target_include_directories(pt10_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(pt10_server PUBLIC pt10_api pt10_tokenizer pt10_json)
if(NOT TARGET pt10_engine)
  target_sources(pt10_server PRIVATE engine_stub.cpp)
endif()
target_compile_options(pt10_server PRIVATE -Wall -Wextra)