# pt10_parallel — 4 卡 TP：topology / shard plan / rank runtime / P2P peer-write collectives（owner: w-tp）
#
# 只含本域源文件；enable_language(CUDA) 已由顶层 project(... LANGUAGES CXX CUDA) 打开。
find_package(CUDAToolkit REQUIRED)

add_library(pt10_parallel STATIC
  topology.cpp
  shard_plan.cpp
  tp_forward.cpp
  rank_runtime.cpp
  cuda_exchange.cu
)
target_include_directories(pt10_parallel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_parallel PUBLIC pt10_api CUDA::cudart)
target_compile_features(pt10_parallel PUBLIC cxx_std_17)
# 注意：主机的 g++ 对象（topology/shard_plan/rank_runtime）不包含任何 CUDA 头，
# 只有 cuda_exchange.cu 走 nvcc；调用方链 pt10_parallel 即可拿到 cudart。
