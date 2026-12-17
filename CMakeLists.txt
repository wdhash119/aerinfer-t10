# prototype-t10 — 顶层构建
#
# 并行开发约定（见 docs/CONTRACTS.md）：每个域自己写 src/<area>/CMakeLists.txt，
# 产出静态库 pt10_<area>；本文件只用 if(EXISTS) 挂载，避免多人同时改顶层。

cmake_minimum_required(VERSION 3.24)
project(prototype-t10 LANGUAGES CXX CUDA)

include(cmake/Cuda75.cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(PT10_FAST_MATH "Enable --use_fast_math (OFF: 数值门要求逐位/容差可复现)" OFF)

# 公共接口头（冻结）
add_library(pt10_api INTERFACE)
target_include_directories(pt10_api INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(pt10_api INTERFACE cxx_std_17)

# 第三方（MIT 单头库，由 w-infra 放置）
add_library(pt10_thirdparty INTERFACE)
target_include_directories(pt10_thirdparty INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

set(PT10_AREAS arch tensor gguf kernels kv ple parallel model engine tokenizer server)
foreach(area IN LISTS PT10_AREAS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/${area}/CMakeLists.txt)
    add_subdirectory(src/${area})
  endif()
endforeach()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/serve/CMakeLists.txt)
  add_subdirectory(src/serve)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/tools/CMakeLists.txt)
  add_subdirectory(src/tools)
endif()

include(CTest)
if(BUILD_TESTING AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
  add_subdirectory(tests)
endif()
