# pt10_tokenizer — BPE 分词器 + Jinja 子集 chat template（w-api）
#
# json_mini 位于 src/server/（ownedScope 内）但被本域共用（jinja 的值模型），
# 拆成 pt10_json 避免 pt10_tokenizer <-> pt10_server 循环依赖。
# 顶层 PT10_AREAS 顺序里 tokenizer 先于 server，故在本文件定义 pt10_json。
add_library(pt10_json STATIC ${CMAKE_CURRENT_SOURCE_DIR}/../server/json_mini.cpp)
target_include_directories(pt10_json PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(pt10_json PRIVATE -Wall -Wextra)

add_library(pt10_tokenizer STATIC
  bpe_tokenizer.cpp
  jinja_mini.cpp
)
target_include_directories(pt10_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(pt10_tokenizer PUBLIC pt10_api pt10_json)
# pt10_gguf 由 w-loader 提供；存在时才启用 from_gguf 的真实 vocab 读取。
if(TARGET pt10_gguf)
  target_link_libraries(pt10_tokenizer PUBLIC pt10_gguf)
  target_compile_definitions(pt10_tokenizer PRIVATE PT10_HAS_GGUF=1)
endif()
target_compile_options(pt10_tokenizer PRIVATE -Wall -Wextra)