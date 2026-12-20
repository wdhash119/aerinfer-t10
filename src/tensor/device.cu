// SPDX-License-Identifier: Apache-2.0
// 设备层实现：探测、arena、同步拷贝、读带宽标定。只面向 sm_75（T10）。
// probe_devices / DeviceArena / copy / measure_read_bandwidth 归 pt10_tensor
// （见看板 M-7：device.hpp 的声明没有 area 显式认领，按张量/设备层归这里）。
#include "pt10/device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace pt10 {
namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, std::string(what), cudaGetErrorString(err));
  }
}

}  // namespace

std::vector<DeviceInfo> probe_devices() {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  std::vector<DeviceInfo> out;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, i), "cudaGetDeviceProperties");
    if (p.major != 7 || p.minor != 5) {
      throw Error(Error::Code::Unsupported, "non-sm_75 device",
                  "device " + std::to_string(i) + " is cc " + std::to_string(p.major) + "." +
                      std::to_string(p.minor) + ", this build only allows sm_75");
    }
    DeviceInfo info;
    info.id = i;
    info.name = p.name;
    info.cc_major = p.major;
    info.cc_minor = p.minor;
    info.sm_count = p.multiProcessorCount;
    info.total_bytes = p.totalGlobalMem;
    cudaMemGetInfo(&info.free_bytes, &info.total_bytes);
    // CUDA 13 移除了 cudaDeviceProp 的 memoryClockRate / memoryBusWidth / pciBusID 字段，
    // 改用 cudaDeviceGetAttribute 查询；属性不可用时字段如实留 0/-1，理论带宽留 0.0
    // （不填纸面值；验收认的是 aerinfer-probe 实测的 measured_bw_gbps）。
    int clock_khz = 0, bus_bits = 0, pci_bus = -1;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, i) != cudaSuccess) {
      clock_khz = 0;
    }
    if (cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, i) != cudaSuccess) {
      bus_bits = 0;
    }
    if (cudaDeviceGetAttribute(&pci_bus, cudaDevAttrPciBusId, i) != cudaSuccess) {
      pci_bus = -1;
    }
    info.memory_clock_khz = clock_khz;
    info.memory_bus_width_bits = bus_bits;
    // 理论带宽 = clock * 2(DDR) * bus/8；两个属性任一不可用就留 0.0（不编造）。
    info.theoretical_bw_gbps = (clock_khz > 0 && bus_bits > 0)
                                   ? static_cast<double>(clock_khz) * 1e3 * 2.0 *
                                         (static_cast<double>(bus_bits) / 8.0) / 1e9
                                   : 0.0;
    info.measured_bw_gbps = 0.0;  // 由 aerinfer-probe 实测后填入，禁止纸面值冒充
    info.pci_bus_id = pci_bus >= 0 ? std::to_string(pci_bus) : std::string();
    info.numa_node = -1;  // CUDA 13 之前无标准属性；需要时由 aerinfer-probe 从 sysfs 补
    std::uint32_t mask = 0;
    for (int j = 0; j < count && j < 16; ++j) {
      int ok = 0;
      if (i != j && cudaDeviceCanAccessPeer(&ok, i, j) == cudaSuccess && ok) mask |= (1u << j);
    }
    info.peer_mask = mask;
    out.push_back(info);
  }
  return out;
}

std::string describe_topology(const std::vector<DeviceInfo>& devices) {
  std::ostringstream os;
  os << "topology: " << devices.size() << " device(s)\n";
  for (const DeviceInfo& d : devices) {
    os << "  dev" << d.id << " " << d.name << " cc" << d.cc_major << "." << d.cc_minor
       << " SMs=" << d.sm_count << " mem=" << (d.total_bytes >> 30) << "GiB"
       << " theo_bw=" << d.theoretical_bw_gbps << "GB/s"
       << " meas_bw=" << d.measured_bw_gbps << "GB/s"
       << " pci=" << d.pci_bus_id << " peers=";
    for (int j = 0; j < 16; ++j)
      if (d.peer_mask & (1u << j)) os << j << (j == 15 ? "" : ",");
    os << "\n";
  }
  return os.str();
}

// ---- DeviceArena：bump 分配器。v0 的 deallocate 是 no-op（契约允许），
// 水位只增不减；reclaim_all 同样可调用但 v0 不清零（内核与 KV 共用生命周期）。

struct DeviceArena::Impl {
  int device = -1;
  std::size_t pool_bytes = 0;
  void* base = nullptr;
  std::size_t used = 0;
  std::size_t peak = 0;

  Impl(int device_id, std::size_t pool) : device(device_id), pool_bytes(pool) {
    check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
    if (pool > 0) check_cuda(cudaMalloc(&base, pool), "cudaMalloc(arena)");
  }
  ~Impl() {
    if (base) cudaFree(base);
  }
};

DeviceArena::DeviceArena(int device_id, std::size_t pool_bytes)
    : impl_(std::make_shared<Impl>(device_id, pool_bytes)) {}
DeviceArena::~DeviceArena() = default;

int DeviceArena::device() const noexcept { return impl_->device; }
std::size_t DeviceArena::pool_bytes() const noexcept { return impl_->pool_bytes; }
std::size_t DeviceArena::in_use_bytes() const noexcept { return impl_->used; }
std::size_t DeviceArena::peak_bytes() const noexcept { return impl_->peak; }

DeviceBuffer DeviceArena::allocate(std::size_t bytes) {
  constexpr std::size_t kAlign = 256;
  const std::size_t padded = (bytes + kAlign - 1) / kAlign * kAlign;
  if (impl_->used + padded > impl_->pool_bytes) {
    std::ostringstream os;
    os << "arena dev" << impl_->device << " needs " << bytes << " B, pool " << impl_->pool_bytes
       << " B, in use " << impl_->used << " B";
    throw Error(Error::Code::Capacity, "DeviceArena out of capacity", os.str());
  }
  void* p = static_cast<char*>(impl_->base) + impl_->used;
  impl_->used += padded;
  impl_->peak = std::max(impl_->peak, impl_->used);
  return DeviceBuffer(p, bytes, impl_->device);
}

void DeviceArena::deallocate(const DeviceBuffer& /*buf*/) {
  // v0 no-op：bump 分配器不回收。契约允许。
}

void DeviceArena::reclaim_all() {
  // v0 no-op，但必须可调用（契约）。
}

// ---- copy ----

void copy(const void* src, DeviceBuffer& dst, CopyKind kind) {
  if (kind == CopyKind::PeerToPeer) {
    check_cuda(cudaMemcpyPeer(dst.data(), dst.device(), src, -1, dst.bytes()), "copy H2P/P2P");
    return;
  }
  check_cuda(cudaMemcpy(dst.data(), src, dst.bytes(), cudaMemcpyHostToDevice), "copy H2D");
}

void copy(const DeviceBuffer& src, void* dst, CopyKind kind) {
  (void)kind;
  check_cuda(cudaMemcpy(dst, src.data(), src.bytes(), cudaMemcpyDeviceToHost), "copy D2H");
}

void copy(const DeviceBuffer& src, const DeviceBuffer& dst, CopyKind kind) {
  if (kind == CopyKind::PeerToPeer && src.device() != dst.device()) {
    check_cuda(cudaMemcpyPeer(dst.data(), dst.device(), src.data(), src.device(), src.bytes()),
               "copy P2P");
    return;
  }
  check_cuda(cudaMemcpy(dst.data(), src.data(), src.bytes(), cudaMemcpyDeviceToDevice), "copy D2D");
}

void memset_zero(const DeviceBuffer& dst) {
  check_cuda(cudaMemset(dst.data(), 0, dst.bytes()), "memset_zero");
}

// ---- measure_read_bandwidth ----

namespace {

__global__ void read_kernel(const float* buf, std::size_t n, float* sink, std::size_t stride) {
  float acc = 0.0f;
  for (std::size_t i = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    acc += buf[i];
  }
  if (acc == 12345.678f) sink[0] = acc;  // 防优化；正常不写
}

}  // namespace

double measure_read_bandwidth(DeviceArena& arena) {
  // 64 MiB 读带宽：cudaMemcpy D2D 往返近似读+写；更纯的读用 kernel。
  constexpr std::size_t kBytes = 64u << 20;
  DeviceBuffer buf = arena.allocate(kBytes);
  memset_zero(buf);
  cudaEvent_t a, b;
  check_cuda(cudaEventCreate(&a), "eventCreate");
  check_cuda(cudaEventCreate(&b), "eventCreate");
  check_cuda(cudaEventRecord(a), "eventRecord");
  for (int i = 0; i < 10; ++i) read_kernel<<<512, 256>>>(static_cast<const float*>(buf.data()),
                                                          kBytes / sizeof(float),
                                                          static_cast<float*>(buf.data()), 512 * 256);
  check_cuda(cudaEventRecord(b), "eventRecord");
  check_cuda(cudaEventSynchronize(b), "eventSync");
  float ms = 0;
  check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  arena.deallocate(buf);
  if (ms <= 0) return 0.0;
  return static_cast<double>(kBytes) * 10.0 / (ms * 1e-3) / 1e9;
}

}  // namespace pt10
