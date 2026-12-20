# aerinfer-serve — CLI：MockEngine（--mock-model/无 --gguf）或真实 Engine（--gguf <bundle>）+ 真实分词器
add_executable(aerinfer-serve main.cpp)
target_include_directories(aerinfer-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(aerinfer-serve PRIVATE pt10_server pt10_tokenizer)
if(TARGET pt10_gguf)
  target_link_libraries(aerinfer-serve PRIVATE pt10_gguf)
  target_compile_definitions(aerinfer-serve PRIVATE PT10_HAS_GGUF=1)
endif()
# 真实 Engine：pt10_engine 存在时 --gguf 且未 --mock-model 走 Engine::create 真实路径；
# 否则该路径报错退出（保留 --mock-model 降级）。pt10_server 在有 pt10_engine 时已 PUBLIC 链它。
if(TARGET pt10_engine)
  target_link_libraries(aerinfer-serve PRIVATE pt10_engine)
  target_compile_definitions(aerinfer-serve PRIVATE PT10_HAS_ENGINE=1)
endif()
target_compile_options(aerinfer-serve PRIVATE -Wall -Wextra)
