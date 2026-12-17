# pt10_test_kv — KV 分页 + codec 接口 + 字节预算校验点（w-kvple）
add_executable(pt10_test_kv test_kv.cpp)
target_include_directories(pt10_test_kv PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/kv
)
target_link_libraries(pt10_test_kv PRIVATE pt10_kv pt10_tensor)
target_compile_options(pt10_test_kv PRIVATE -Wall -Wextra)
add_test(NAME kv COMMAND pt10_test_kv)
# GPU 分配：w-kvple 用第 3 号卡（见看板 M-11）。
set_tests_properties(kv PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=3")
