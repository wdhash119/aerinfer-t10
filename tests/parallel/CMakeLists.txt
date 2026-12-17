# tests/parallel — T-5 离线单测 + 2-rank 通信实测（owner: w-tp）
#
# parallel_offline：纯主机单测（拓扑解析、shard plan 三维度 × MoE/Dense），不碰 GPU。
# parallel_comm：父进程 fork 2 个子 rank，在 CUDA_VISIBLE_DEVICES=1,2 上实测
#                P2P peer-write allreduce（one-shot / push+reduce）、HostStaging 降级、
#                tcp/file rendezvous、broadcast/allgather/barrier。

add_executable(pt10_test_parallel_offline test_topology_shard.cpp)
target_link_libraries(pt10_test_parallel_offline PRIVATE pt10_parallel)
target_compile_options(pt10_test_parallel_offline PRIVATE -Wall -Wextra)
add_test(NAME parallel_offline COMMAND pt10_test_parallel_offline)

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
