# tests/kernels：内核 CPU 参考对拍（owner: w-kernel）。
add_executable(pt10_test_kernels test_kernels.cu)
target_link_libraries(pt10_test_kernels PRIVATE pt10_kernels)
target_compile_options(pt10_test_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME pt10_test_kernels COMMAND pt10_test_kernels)
