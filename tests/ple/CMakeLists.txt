# pt10_test_ple — PLE 表 mmap / 三档驻留降级 / CPU 查表对拍（w-kvple）
add_executable(pt10_test_ple test_ple.cpp)
target_include_directories(pt10_test_ple PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ple
  ${CMAKE_CURRENT_SOURCE_DIR}/../gguf
)
# open_from_bundle 现在走真实 GgufBundle 句柄（TensorInfo::part_index ->
# parts()[i].path()），所以测试要链 pt10_gguf；GgufBuilder 复用 tests/gguf 的合成器。
target_link_libraries(pt10_test_ple PRIVATE pt10_ple pt10_gguf)
target_compile_options(pt10_test_ple PRIVATE -Wall -Wextra)
add_test(NAME ple COMMAND pt10_test_ple)
set_tests_properties(ple PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=3;PT10_QWEN4_PLE_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf;PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle")

# pt10_test_ple_forward — M2-4 PLE 前向数值门（w-kvple2）：n-gram 哈希/查表/注入 CPU 参考 +
# 可选 GPU 朴素 Q8_0 查表 + 真实表 48 行抽样 + 真实 GGUF PLE metadata 核对。
# 真实表/manifest 缺失时对应子测试内部 SKIP（不返回 77）；其余合成门始终运行。
add_executable(pt10_test_ple_forward test_ple_forward.cpp)
target_include_directories(pt10_test_ple_forward PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ple
)
target_link_libraries(pt10_test_ple_forward PRIVATE pt10_ple pt10_gguf)
target_compile_options(pt10_test_ple_forward PRIVATE -Wall -Wextra)
add_test(NAME ple_forward COMMAND pt10_test_ple_forward)
set_tests_properties(ple_forward PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=3;PT10_QWEN4_PLE_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf;PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle")

# pt10_test_ple_gpu — M4-3 PLE GPU 基础模块对拍（worker-ple，T-9）：
# 设备端 Q8_0 行查表/n-gram embed、projection、PLE block 注入（groupnorm/gate/dilated
# depthwise conv+SiLU/stack 更新/history 递归与 reset），对照 ple_lookup_rows_f32_cpu /
# ple_ngram_embed_cpu / ple_block_cpu；dtype 覆盖 F32/BF16/F16；无 GPU 设备时 SKIP rc=77；
# 真实 PLE 表/常量用例 opt-in（PT10_REAL_WEIGHTS=1，未设时 SKIP 并最终返回 77）。
add_executable(pt10_test_ple_gpu test_ple_gpu.cpp)
target_include_directories(pt10_test_ple_gpu PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ple
)
target_link_libraries(pt10_test_ple_gpu PRIVATE pt10_ple pt10_gguf)
target_compile_options(pt10_test_ple_gpu PRIVATE -Wall -Wextra -ffp-contract=off)
add_test(NAME ple_gpu COMMAND pt10_test_ple_gpu)
set_tests_properties(ple_gpu PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=3;PT10_QWEN4_PLE_GGUF=/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf")
