// SPDX-License-Identifier: Apache-2.0
// 私有头：PLE 表内部 CUDA 桥接与 CPU 查表参考实现（owner: w-kvple）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pt10/ple.hpp"

namespace pt10::ple {

/// 读 /proc/meminfo 的 MemAvailable（字节）。带测试用环境变量覆盖
/// PT10_PLE_AVAIL_BYTES_OVERRIDE（仅用于确定性验证降级阈值，不影响默认行为）。
std::uint64_t read_mem_available_bytes();

/// CUDA 桥（实现在 ple_cuda.cu，主机侧 .cpp 只经此接口调用，避免相互污染）。
namespace cuda_api {
bool device_count_ok();
/// cudaHostRegister 前缀 addr..addr+bytes；失败返回 false 并写 err。
bool host_register(void* addr, std::size_t bytes, std::string& err);
void host_unregister(void* addr);
void* alloc(std::size_t bytes, std::string& err);
void free_mem(void* ptr);
/// cudaHostAlloc(cudaHostAllocMapped) 分配 pinned staging（注册 mmap 失败时的降级路径）。
void* alloc_pinned(std::size_t bytes, std::string& err);
void free_pinned(void* ptr);
/// 取 pinned 缓冲的设备侧可见地址（UVA 下等于 host 指针）。
void* pinned_device_ptr(void* host_pinned, std::string& err);
bool copy_h2d(void* dst, const void* src, std::size_t bytes, std::string& err);
bool copy_d2h(void* dst, const void* src, std::size_t bytes, std::string& err);
/// 当前可见设备的空闲显存（字节）；带测试用覆盖 PT10_PLE_GPU_FREE_OVERRIDE。
std::size_t gpu_free_bytes();
}  // namespace cuda_api

/// Q8_0 行解码（GGUF Q8_0：32 值/块，{FP16 d, int8 qs[32]} = 34 B）。
/// PLE 真实表 per_layer_token_embd.weight 是 Q8_0 [128, 160003584]。
void dequant_row_q8_0(const void* row, std::uint32_t columns, float* out);

/// PLE 查表 CPU 参考：从 host mmap 基址按行号取 n 行并解码到 out（n×columns）。
void ple_lookup_rows_cpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                         float* out);

}  // namespace pt10::ple
