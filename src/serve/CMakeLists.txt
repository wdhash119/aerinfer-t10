# pt10-serve — v0 CLI（MockEngine + 可选真实分词器）（w-api）
add_executable(pt10-serve main.cpp)
target_include_directories(pt10-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(pt10-serve PRIVATE pt10_server pt10_tokenizer)
if(TARGET pt10_gguf)
  target_link_libraries(pt10-serve PRIVATE pt10_gguf)
  target_compile_definitions(pt10-serve PRIVATE PT10_HAS_GGUF=1)
endif()
target_compile_options(pt10-serve PRIVATE -Wall -Wextra)