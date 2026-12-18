# tests/parallel — 离线单测 + 多 rank 通信/前向实测（owner: w-tp）
#
# parallel_offline：纯主机单测（拓扑解析、shard plan 三维度 × MoE/Dense、HC 复制形状），不碰 GPU。
# parallel_tp_plan：纯主机单测（M2-3 Phase A）：TpWeightProvider 分片视图（合成 MoE + 真实
#                 Qwen4-35B 几何的 TP4/TP2/2TP+2PP 离线 plan）、dims 硬校验、未入表张量复制。
# parallel_comm：父进程 fork nranks 个子 rank（PT10_TEST_NRANKS=2|4，默认 2），8 个 phase 实测
#                P2P peer-write allreduce（one-shot ≤16KiB / push+reduce）、四个时延口径
#                （event / isolated / pipe / gpu，定义见 test_comm.cpp 文件头）、
#                显式 HostStaging、PT10_FORCE_HOST_STAGING=1 模拟 capability=false 的真降级、
#                tcp/file rendezvous、broadcast/allgather/barrier。
#                2-rank 用可见卡前两张（下面 ENVIRONMENT 给的是 1,2）；4-rank 需四卡空闲，
#                由调用方显式给 CUDA_VISIBLE_DEVICES=0,1,2,3 + PT10_TEST_NRANKS=4（看板协调后再跑）。
# parallel_tp_forward：M2-3 Phase A 层内数值自测（fork nranks rank，默认 2 卡 CUDA_VISIBLE_DEVICES=1,2）：
#                RowSplit 线性 + allgather、ColSplit 线性 + allreduce（one-shot）、MLP 单元（GPU
#                SiLU + ColSplit + allreduce）、32 KiB partial（PushReduce 两趟）、6 层×4 token
#                每层 2 次 allreduce 循环；以及 HostStaging 降级路径。合成小权重，不读真实 GGUF。
# oracle/gguf_dims_probe.py：独立解析真实 GGUF 的 ne 数组，给 shard_plan 的切分维度结论做证据，
#                不在 ctest 里（要读 23 GiB 权重的头部，只在需要时手动跑）。

add_executable(pt10_test_parallel_offline test_topology_shard.cpp)
target_link_libraries(pt10_test_parallel_offline PRIVATE pt10_parallel)
target_compile_options(pt10_test_parallel_offline PRIVATE -Wall -Wextra)
add_test(NAME parallel_offline COMMAND pt10_test_parallel_offline)

add_executable(pt10_test_parallel_tp_plan test_tp_plan.cpp)
target_link_libraries(pt10_test_parallel_tp_plan PRIVATE pt10_parallel pt10_tensor)
target_compile_options(pt10_test_parallel_tp_plan PRIVATE -Wall -Wextra)
add_test(NAME parallel_tp_plan COMMAND pt10_test_parallel_tp_plan)

add_executable(pt10_test_parallel_comm test_comm.cpp)
target_include_directories(pt10_test_parallel_comm PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/parallel)   # exchange_internal.hpp（私有头）
target_link_libraries(pt10_test_parallel_comm PRIVATE pt10_parallel pt10_tensor)
target_compile_options(pt10_test_parallel_comm PRIVATE -Wall -Wextra)
add_test(NAME parallel_comm COMMAND pt10_test_parallel_comm)
# GPU 分配（看板 M-11）：w-tp 默认用 1,2 做 2-rank；4-rank 需先与协调器/其他 worker 协调。
set_tests_properties(parallel_comm PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=1,2"
  TIMEOUT 300)

add_executable(pt10_test_parallel_tp_forward test_tp_forward.cpp tp_forward_kernels.cu)
target_link_libraries(pt10_test_parallel_tp_forward PRIVATE pt10_parallel pt10_tensor)
target_compile_options(pt10_test_parallel_tp_forward PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
add_test(NAME parallel_tp_forward COMMAND pt10_test_parallel_tp_forward)
set_tests_properties(parallel_tp_forward PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=1,2"
  TIMEOUT 300)
