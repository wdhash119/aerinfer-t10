# tests/kernels：内核 CPU 参考对拍（owner: w-kernel）。
add_executable(pt10_test_kernels test_kernels.cu)
target_link_libraries(pt10_test_kernels PRIVATE pt10_kernels)
target_compile_options(pt10_test_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME pt10_test_kernels COMMAND pt10_test_kernels)

# pt10_test_gpu_ops — GPU 非 GEMV 算子 vs CPU 参考（M2-2，owner: w-kernel2）。
# 链接口径与 tests/model 的 pt10_test_real_weights 一致：本测试含真实 bundle 单层 gate
# （PT10_REAL_WEIGHTS=1），需要 pt10_model（WeightTable/GgufWeightTable/CPU 参考算子）、
# pt10_arch（Profile/ArchAdapter，PUBLIC 链 pt10_gguf 传递 GgufBundle 符号）与
# pt10_kernels（gemv_f32 等既有内核）。合成权重路径不需要 bundle。
add_executable(pt10_test_gpu_ops test_gpu_ops.cu)
target_link_libraries(pt10_test_gpu_ops PRIVATE pt10_kernels pt10_model pt10_arch pt10_gguf)
target_compile_options(pt10_test_gpu_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME pt10_test_gpu_ops COMMAND pt10_test_gpu_ops)
# bundle 缺失或 PT10_REAL_WEIGHTS 未设置时测试退出 77，ctest 记为 Skipped 而非 Failed。
set_tests_properties(pt10_test_gpu_ops PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(pt10_test_gpu_ops PROPERTIES LABELS "gpu-ops;real-weights")

# pt10_test_full_attn_batch — M10-2（T-56）批量稠密 FullAttention vs 逐 token gpu_full_attn
# 逐位对拍（y bit 相同）+ 非默认 stride/对齐回退/错误行为/越界哨兵。
add_executable(pt10_test_full_attn_batch test_full_attn_batch.cu)
target_link_libraries(pt10_test_full_attn_batch PRIVATE pt10_kernels)
target_compile_options(pt10_test_full_attn_batch PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME pt10_test_full_attn_batch COMMAND pt10_test_full_attn_batch)
set_tests_properties(pt10_test_full_attn_batch PROPERTIES LABELS "gpu-ops;kernels;full-attn")

# pt10_test_trackb — M13-TrackB（T-25）opt-in 内核自测（mmvq 六 dtype/多 m + sm75 IMMA Q8 GEMM）。
add_executable(pt10_test_trackb test_trackb.cu)
target_link_libraries(pt10_test_trackb PRIVATE pt10_kernels)
target_compile_options(pt10_test_trackb PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off;-Xptxas=-v>)
add_test(NAME pt10_test_trackb COMMAND pt10_test_trackb)
set_tests_properties(pt10_test_trackb PROPERTIES LABELS "gpu-ops;kernels;trackb")
