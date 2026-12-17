# pt10_test_tensor — DType 表 / Shape / slice_rows* / F16 位操作（w-loader；纯主机侧）
if(NOT TARGET pt10_tensor)
  return()
endif()
add_executable(pt10_test_tensor test_tensor.cpp)
target_link_libraries(pt10_test_tensor PRIVATE pt10_tensor)
target_compile_options(pt10_test_tensor PRIVATE -Wall -Wextra)
add_test(NAME tensor COMMAND pt10_test_tensor)
