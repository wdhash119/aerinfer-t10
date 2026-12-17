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

# Profile 构建与 GgufFile 适配器调用 pt10::GgufFile 的 metadata 接口（architecture /
# model_name / has / get_string / get_i64 / get_f32 / get_bool / get_string_array /
# get_i32_array），必须 PUBLIC 链上 pt10_gguf；否则任何只链 pt10_arch 的新消费者都链接
# 失败（看板 M-74/M-75：远程 `nm -C --undefined-only libpt10_arch.a` 实测 9 个未定义符号，
# 今天靠 tests/*/gguf_link_stubs.cpp 掩盖）。根 CMakeLists.txt 已把 gguf 排在 arch 前，
# 保证本处 if(TARGET) 能为真。gguf 域未落盘时（部分同步的副本）仍走下面的桩分支。
if(TARGET pt10_gguf)
  target_link_libraries(pt10_arch PUBLIC pt10_gguf)
else()
  message(STATUS "pt10_gguf 未就绪：pt10_arch 的 GgufFile 符号由 tests/*/gguf_link_stubs.cpp 提供")
endif()

# 域内私有头随库导出（src/model 等需要 MetadataSource 接口时只链 pt10_arch 即可）。
