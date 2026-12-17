# pt10-probe：内核 GB/s 标定工具（owner: w-kernel）。
add_executable(pt10-probe pt10-probe.cu)
target_link_libraries(pt10-probe PRIVATE pt10_kernels)
target_compile_options(pt10-probe PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
