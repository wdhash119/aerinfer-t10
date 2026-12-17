// SPDX-License-Identifier: Apache-2.0
// 设备探测、显存 arena、拷贝与带宽标定（头里不含 CUDA 类型，便于主机侧编译）
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "pt10/types.hpp"

namespace pt10 {

/// 设备事实。measured_bw_gbps 必须是本机实测（pt10-probe），不是纸面值；
/// 拿不到实测时填 0，禁止用理论值冒充。
struct DeviceInfo {
  int id = -1;
  std::string name;
  int cc_major = 0, cc_minor = 0;
  int sm_count = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t free_bytes = 0;
  int memory_clock_khz = 0;
  int memory_bus_width_bits = 0;
  double theoretical_bw_gbps = 0.0;
  double measured_bw_gbps = 0.0;
  std::string pci_bus_id;
  int numa_node = -1;
  std::uint32_t peer_mask = 0;  ///< 位 i 置位表示可与设备 i 做 P2P
  double peer_bw_gbps[16] = {0.0};
};

/// 探测全部可见设备；sm_75 之外的设备直接 Error{Unsupported}。
std::vector<DeviceInfo> probe_devices();

/// 一条可读的拓扑摘要（PCIe 代数、P2P 对数、是否同 PHB），进遥测与报告。
std::string describe_topology(const std::vector<DeviceInfo>& devices);

/// 设备侧内存。句柄语义：DeviceBuffer 复制得到同一底层内存的别名。
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  void* data() const noexcept { return data_; }
  std::size_t bytes() const noexcept { return bytes_; }
  int device() const noexcept { return device_; }
  bool valid() const noexcept { return data_ != nullptr; }

  DeviceBuffer(void* data, std::size_t bytes, int device)
      : data_(data), bytes_(bytes), device_(device) {}

 private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
  int device_ = -1;
};

/// 每设备一个 arena：一次向驱动申请大块，之后内部切分。
/// 设计输入：T10 每卡 15,930 MiB，现网同类负载非 KV 固定区约 6.6 GiB，
/// 余量只有 1.9–3.1 GiB，所以 arena 必须可预算、可报告水位。
class DeviceArena {
 public:
  class Impl;

  DeviceArena(int device_id, std::size_t pool_bytes);
  ~DeviceArena();
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  int device() const noexcept;
  std::size_t pool_bytes() const noexcept;
  std::size_t in_use_bytes() const noexcept;
  std::size_t peak_bytes() const noexcept;

  /// 失败抛 Error{Capacity}，message 内含需要字节数与当前水位。
  DeviceBuffer allocate(std::size_t bytes);
  void deallocate(const DeviceBuffer& buf);
  /// 把已申请但不再需要的区间归还（v0 允许 no-op，但必须可调用）。
  void reclaim_all();

 private:
  std::shared_ptr<Impl> impl_;
};

enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice, PeerToPeer };

/// 同步拷贝；PeerToPeer 要求 src/dst 设备在 peer_mask 里互相可见。
void copy(const void* src, DeviceBuffer& dst, CopyKind kind);
void copy(const DeviceBuffer& src, void* dst, CopyKind kind);
void copy(const DeviceBuffer& src, const DeviceBuffer& dst, CopyKind kind);
void memset_zero(const DeviceBuffer& dst);

/// 大块流式读带宽实测（GB/s）。基准跑在 pt10-probe 里，别用文档数字替代。
double measure_read_bandwidth(DeviceArena& arena);

}  // namespace pt10
