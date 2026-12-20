# aerinfer-probe：sm_75 内核 GB/s 与吞吐标定工具
add_executable(aerinfer-probe aerinfer-probe.cu)
target_link_libraries(aerinfer-probe PRIVATE pt10_kernels)
target_compile_options(aerinfer-probe PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
