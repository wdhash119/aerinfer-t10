# pt10_test_arch — Profile 构建 / kind 工厂 / adapter 命名 / capability_report 离线单测
# 用内存 MetadataSource 驱动，不依赖真实 GGUF 与 CUDA（owner: w-infra）。
add_executable(pt10_test_arch test_profile.cpp)
target_include_directories(pt10_test_arch PRIVATE ${CMAKE_SOURCE_DIR}/src/arch)
target_link_libraries(pt10_test_arch PRIVATE pt10_arch)
if(TARGET pt10_gguf)
  target_link_libraries(pt10_test_arch PRIVATE pt10_gguf)
else()
  # pt10_gguf 尚未落地时（w-loader 进行中）用桩满足 profile_gguf.o 的符号；
  # 离线测试不会调用桩函数。
  target_sources(pt10_test_arch PRIVATE gguf_link_stubs.cpp)
endif()
target_compile_options(pt10_test_arch PRIVATE -Wall -Wextra)
add_test(NAME arch_profile COMMAND pt10_test_arch)
