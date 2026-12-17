# 目标硬件唯一：Tesla T10（Turing sm_75）。其他架构一律拒绝配置，
# 免得有人误用 86/89/120 编出在 T10 上跑不了的二进制（seppia 就是这么栽的）。

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures" FORCE)
endif()

if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^75$")
  message(FATAL_ERROR
    "prototype-t10 只支持 sm_75（4xTesla T10）。收到 CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}。"
    " 要移植到别的代际请先改本文件与 docs/CONTRACTS.md 的架构假设。")
endif()

# 注意：genex 内容含多个选项时必须整体加引号（否则分号在参数层被拆开），
# -Xcompiler 内的逗号用 \, 转义。w-api 修复，见看板。
add_compile_options(
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wshadow;-Wconversion>"
  "$<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>"
  # 每个 host 选项单独一个 -Xcompiler；逗号形式在 shell 引号下会被 gcc 当成一个未知选项。
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>")

if(PT10_FAST_MATH)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
else()
  # 数值门要求 GPU 与 CPU 参考实现在容差内可复现，默认不开 fast math。
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-fmad=true>)
endif()
