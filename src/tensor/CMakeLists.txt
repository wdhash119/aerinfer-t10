# pt10_tensor：张量层 + 设备层（DeviceArena/DeviceBuffer/copy/probe_devices）。
# device.hpp 里的声明没有任何 area 显式认领，按「张量/设备层」归这里（见看板 M-7）。
add_library(pt10_tensor STATIC
  dtype.cpp
  tensor.cpp
  device.cu
)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(pt10_tensor PUBLIC pt10_api CUDA::cudart)
target_compile_features(pt10_tensor PUBLIC cxx_std_17)
