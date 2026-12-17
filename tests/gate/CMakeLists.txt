# tests/gate — 公共头自洽门（owner: w-infra）
#
# 同一个 all_headers.cpp 以两种入口各注册一个 CTest 用例：
#   1. gate_headers       主机 g++ 编译，必跑（无 GPU 依赖）。
#   2. gate_headers_nvcc  nvcc -arch=sm_75 编译，label=cuda；资源紧张时用
#                         `ctest -LE cuda` 跳过，不拖垮别人。
add_executable(pt10_test_gate_headers all_headers.cpp)
target_link_libraries(pt10_test_gate_headers PRIVATE pt10_api)
target_compile_options(pt10_test_gate_headers PRIVATE -Wall -Wextra)
add_test(NAME gate_headers COMMAND pt10_test_gate_headers)
set_tests_properties(gate_headers PROPERTIES LABELS "gate;host")

add_executable(pt10_test_gate_headers_nvcc all_headers_nvcc.cu)
target_link_libraries(pt10_test_gate_headers_nvcc PRIVATE pt10_api)
set_target_properties(pt10_test_gate_headers_nvcc PROPERTIES
  CUDA_ARCHITECTURES 75
  CUDA_STANDARD 17)
add_test(NAME gate_headers_nvcc COMMAND pt10_test_gate_headers_nvcc)
set_tests_properties(gate_headers_nvcc PROPERTIES LABELS "gate;cuda")
