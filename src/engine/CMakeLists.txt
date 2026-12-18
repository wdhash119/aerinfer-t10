# pt10_engine：Engine 门面 + decode 循环（采样/stop/取消/Usage/Telemetry）。
# Engine::create 支持 synthetic:<moe|dense>（合成权重 CPU 参考）与真实 bundle
# （.gguf / .gguf-bundle / 目录 → GgufWeightTable + 真实前向，见 real_engine.hpp）。
add_library(pt10_engine STATIC
  sampler.cpp
  engine.cpp
  tp_protocol.cpp
  tp_control.cpp
)
target_include_directories(pt10_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_engine PUBLIC pt10_api pt10_arch pt10_model)
if(TARGET pt10_parallel)
  # M4-4：Engine 多 rank TP 落地要用 parse_topology / RankRuntime / TpWeightProvider。
  target_link_libraries(pt10_engine PUBLIC pt10_parallel)
endif()
target_compile_features(pt10_engine PUBLIC cxx_std_17)
target_compile_options(pt10_engine PRIVATE -Wall -Wextra)

# M2-2b GPU 整模型前向（src/model/gpu_model.cu）编入本构建时，真实引擎可用
# PT10_ENGINE_BACKEND=gpu（或默认 auto=GPU）；否则真实引擎只有 CPU 参考前向。
# 判定条件与 src/model/CMakeLists.txt 挂 gpu_model.cu 的条件一致（EXISTS + pt10_kernels）。
if(TARGET pt10_kernels AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../model/gpu_model.cu)
  target_compile_definitions(pt10_engine PRIVATE PT10_ENGINE_HAS_GPU_MODEL=1)
  # M5-2：engine.cpp 的 DeviceMemoryMonitor 直接调 cudaMemGetInfo/cudaSetDevice。
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(pt10_engine PUBLIC CUDA::cudart)
  # M4-4 TP 路径还需要 pt10_parallel（TpWeightProvider / RankRuntime / gpu_forward_hc_tp）。
  if(TARGET pt10_parallel)
    target_compile_definitions(pt10_engine PRIVATE PT10_ENGINE_HAS_TP=1)
  endif()
endif()
