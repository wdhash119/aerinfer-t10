# pt10_engine：Engine 门面 + CPU 参考 decode 循环（采样/stop/取消/Usage/Telemetry），纯主机侧。
# 真实 GGUF 加载（T-2）与 GPU 内核（T-3）尚未接线，本轮 Engine::create 只支持 synthetic:<moe|dense>。
add_library(pt10_engine STATIC
  sampler.cpp
  engine.cpp
)
target_include_directories(pt10_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pt10_engine PUBLIC pt10_api pt10_arch pt10_model)
target_compile_features(pt10_engine PUBLIC cxx_std_17)
target_compile_options(pt10_engine PRIVATE -Wall -Wextra)
