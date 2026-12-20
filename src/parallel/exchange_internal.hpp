// SPDX-License-Identifier: Apache-2.0
// src/parallel 私有接口：纯 C++ 控制面（rank_runtime.cpp）与 CUDA 数据面（cuda_exchange.cu）的分界。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::parallel::detail {

constexpr int kMaxRanks = 16;
constexpr std::size_t kFlagRegionBytes = 4096;  // 每 rank pool 的头部 flags 区（kernel 访问）
constexpr std::size_t kRdzvBlobBytes = 128;     // 每个 rank 在 rendezvous 里交换的定长 blob

// blob 布局：magic/device_id/ipc_ok + cudaIpcMemHandle_t(64B) @ offset 16
constexpr std::uint32_t kBlobMagic = 0x50545450u;

// 本 rank 的 exchange pool 导出为 IPC 句柄，写入 blob。
// want_ipc=false（HostStaging）时不导出句柄，blob.ipc_ok=0。返回 ipc_ok。
bool cuda_export_pool(void* pool_base, int device_id, bool want_ipc,
                      unsigned char blob[kRdzvBlobBytes]);

// 新 pool 建立时必须先把 flags 区清零（cudaMalloc 不保证零初始化），并复位进程内累计计数。
void cuda_zero_pool_flags(void* pool_base);
void cuda_reset_comm_state();

struct OpenedPeers {
  bool p2p_ok = false;
  void* pool[kMaxRanks] = {};   // 各 global rank 的 pool 基址（本进程映射），self 为本地指针
  std::uint32_t opened_mask = 0;  // bit j = 已 cudaIpcOpenMemHandle 的 peer（j != my_rank）
};

OpenedPeers cuda_open_peers(int my_rank, int n_ranks, int my_device, void* my_pool_base,
                            const unsigned char* blobs);
void cuda_close_peers(OpenedPeers& peers, int my_rank, int n_ranks);
bool cuda_device_can_access_peer(int device, int peer_device);
void cuda_copy_d2h(const void* dev, void* host, std::size_t bytes);
void cuda_copy_h2d(void* dev, const void* host, std::size_t bytes);
void cuda_copy_d2d(const void* src, void* dst, std::size_t bytes);
void cuda_sync_device();

// ---- 集合通信（都在默认 stream 上 launch；float32 元素，n = 元素个数）----
// 所有 launch_* 的 seq 是整个 runtime 的全局单调序号（每次集合通信 +1，所有 rank 同步）；
// ar_seq 只统计 allreduce 调用次数；push_seq 统计 broadcast+allgather 调用次数。
void launch_oneshot(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                    std::uint64_t seq, std::uint64_t ar_seq, float* local, int n);
void launch_pushreduce(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                       std::uint64_t seq, std::uint64_t ar_seq, float* local, int n, int chunk);
void launch_broadcast(const OpenedPeers& peers, int my_rank, int n_ranks, int root,
                      std::uint64_t seq, std::uint64_t push_seq, float* buf, int n);
void launch_allgather(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                      std::uint64_t seq, std::uint64_t push_seq, const float* local, float* out,
                      int n_local);
void launch_barrier(const OpenedPeers& peers, int my_rank, int n_ranks, std::uint64_t seq);

// ---- 计时（cudaEvent，默认 stream）----
void timing_enable(bool on);
bool timing_enabled();
void timing_begin();
double timing_end_us();

// M15: 线程局部通信 stream（nullptr = 默认 stream 0），用于 CUDA Graph 捕获/回放。
void set_comm_stream(void* stream);
void* get_comm_stream();

}  // namespace pt10::parallel::detail
