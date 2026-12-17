# src/arch — Profile 构建与模型 kind 工厂（owner: w-infra）
#
# 这是各域 src/<area>/CMakeLists.txt 的模板：
#   1. add_library(pt10_<area> STATIC <本域 .cpp>)
#   2. target_link_libraries(pt10_<area> PUBLIC pt10_api)
#   3. 需要 CUDA 的域追加 target_sources(*.cu) 并按 cmake/Cuda75.cmake 的全局设置编译。
# 顶层 CMakeLists.txt 只用 if(EXISTS) 挂载本目录，不需要别人改顶层。

# 源文件未全部落盘（w-infra 进行中）：只挂已存在的，避免卡住全树 configure。
# 与 src/kernels/CMakeLists.txt 同一模式（w-api 代改，见看板）。
set(PT10_ARCH_SOURCES
  types.cpp
  profile_builder.cpp
  profile_gguf.cpp
  adapters.cpp
  factory.cpp
  capability.cpp
)
set(PT10_ARCH_SOURCES_EXISTING "")
foreach(f IN LISTS PT10_ARCH_SOURCES)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
    list(APPEND PT10_ARCH_SOURCES_EXISTING ${f})
  endif()
endforeach()
add_library(pt10_arch STATIC ${PT10_ARCH_SOURCES_EXISTING})
target_link_libraries(pt10_arch PUBLIC pt10_api)
target_include_directories(pt10_arch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# 域内私有头随库导出（src/model 等需要 MetadataSource 接口时只链 pt10_arch 即可）。
