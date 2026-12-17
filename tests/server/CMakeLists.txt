# pt10_test_server — HTTP/SSE 两族 API 全链路（MockEngine + 合成词表）（w-api）
add_executable(pt10_test_server test_server.cpp)
target_include_directories(pt10_test_server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/..   # tests/ —— 引 tokenizer/synthetic_vocab.hpp
)
target_link_libraries(pt10_test_server PRIVATE pt10_server pt10_tokenizer)
target_compile_options(pt10_test_server PRIVATE -Wall -Wextra)
add_test(NAME server COMMAND pt10_test_server)