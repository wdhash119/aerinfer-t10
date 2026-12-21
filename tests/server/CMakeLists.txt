# pt10_test_server — HTTP/SSE 两族 API 全链路（MockEngine + 合成词表）（w-api）
add_executable(pt10_test_server test_server.cpp)
target_include_directories(pt10_test_server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/..   # tests/ —— 引 tokenizer/synthetic_vocab.hpp
)
target_link_libraries(pt10_test_server PRIVATE pt10_server pt10_tokenizer)
target_compile_options(pt10_test_server PRIVATE -Wall -Wextra)
add_test(NAME server COMMAND pt10_test_server)

# pt10_test_output_parser — <think> / <tool_call> / 裸 <function> / 流式标签切分单测
add_executable(pt10_test_output_parser test_output_parser.cpp)
target_include_directories(pt10_test_output_parser PRIVATE
  ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(pt10_test_output_parser PRIVATE pt10_server)
target_compile_options(pt10_test_output_parser PRIVATE -Wall -Wextra)
add_test(NAME output_parser COMMAND pt10_test_output_parser)
