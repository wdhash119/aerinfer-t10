# pt10_server — HTTP/SSE 两族 API + MockEngine（w-api）
# json_mini.cpp 由 pt10_json 编译（见 src/tokenizer/CMakeLists.txt，避免循环依赖）。
add_library(pt10_server STATIC
  http_server.cpp
  mock_engine.cpp
)
target_include_directories(pt10_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(pt10_server PUBLIC pt10_api pt10_tokenizer pt10_json)
# Engine 基类 ctor/dtor/typeinfo 的所有权：w-model 的 pt10_engine 存在时**必须成对链接**它，
# 否则 pt10_server 里的 MockEngine（继承 Engine）会缺 typeinfo 而链接失败（verifier-api M-52 必修 2）。
# 反过来说：只靠 weak stub 不成立 —— 静态库按需抽取，weak 定义先满足未定义符号，
# pt10_engine.a 的目标文件根本不会被拉进来，w-model 的强定义会被静默忽略。
# 所以这里是 if/else 二选一：有真 Engine 就链它、不编 stub；没有才退回 stub。
if(TARGET pt10_engine)
  target_link_libraries(pt10_server PUBLIC pt10_engine)
else()
  target_sources(pt10_server PRIVATE engine_stub.cpp)
endif()
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  target_link_libraries(pt10_server PRIVATE ZLIB::ZLIB)
endif()
target_compile_options(pt10_server PRIVATE -Wall -Wextra)