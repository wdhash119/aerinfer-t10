# tests 挂载（w-infra 拥有本文件；w-api 先落 EXISTS-guard 最小版，见看板 M-8）。
# 各域自己写 tests/<area>/CMakeLists.txt；这里只负责按存在性挂载。
# tests/gate/CMakeLists.txt 把 all_headers.cpp 注册为 CTest 用例
# （gate_headers 主机必跑；gate_headers_nvcc 带 label=cuda 隔离）。
foreach(d gate arch gguf tensor kernels server tokenizer kv ple parallel model engine integration)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${d}/CMakeLists.txt)
    add_subdirectory(${d})
  endif()
endforeach()
