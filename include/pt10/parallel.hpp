// SPDX-License-Identifier: Apache-2.0
// 4 卡 TP：rank 进程模型、shard plan、P2P peer-write 集合通信。
// 不用 NCCL：NInfer 生产 decode 实测 8 KiB peer-write 单轮约 0.39 ms（约轮时 3.5%），
// 自研 push+reduce 足够，且能把 exchange bytes 计入遥测。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"

namespace pt10::parallel {

/// 拓扑。v0 支持两种：TP4（全层复制切分）与 2TP+2PP（对齐现网 ninfer-serve）。
/// 注意：单流在 2TP+2PP 下得不到流水线重叠（dev0 ∩ dev2 = 0），
/// PP 只在多请求时摊薄，不要把 PP 当单流加速手段。
struct Topology {
  std::uint32_t tp = 2;
  std::uint32_t pp = 2;
  std::vector<std::uint32_t> stage_layers;  ///< 例如 {21,19}；空 = 均匀切
  std::vector<int> device_ids;              ///< 长度必须 == tp*pp
  std::string rendezvous = "ipc";           ///< "ipc" | "tcp://127.0.0.1:PORT" | "file://path"

  std::uint32_t n_ranks() const noexcept { return tp * pp; }
  std::uint32_t stage_of(std::uint32_t layer) const noexcept;
};

/// CLI 串解析："2tp2pp"、"tp4"、"2tp2pp:stage=21,19:dev=0,1,2,3"。失败抛
/// Error{InvalidArgument}。
Topology parse_topology(const std::string& text, std::uint32_t n_devices);
std::string to_string(const Topology& t);

/// 本 rank 该持有什么。由 Profile × Topology × rank 唯一决定，可离线单测。
struct ShardPlan {
  std::uint32_t rank = 0;
  int device_id = -1;
  std::uint32_t tp_rank = 0, pp_stage = 0;
  std::vector<std::uint32_t> layers;  ///< 本 rank 负责的层（PP 切分结果）

  struct Slice {
    std::string tensor_name;          ///< 已由 ArchAdapter 展开成 GGUF 名
    std::uint64_t begin = 0, end = 0; ///< 本 rank 持有的行区间
    bool replicated = false;          ///< 切分为 col-parallel 的输入侧时整份复制
    bool transposed_shard = false;    ///< row-parallel 输出侧（allreduce 的半边）
  };
  std::vector<Slice> slices;
  std::vector<std::uint32_t> expert_ids;  ///< 本 rank 常驻的专家（MoE 分片）

  std::uint64_t shard_rows(const std::string& tensor_name) const;
  bool owns_layer(std::uint32_t layer) const noexcept;
};

ShardPlan build_shard_plan(const arch::Profile& p, const Topology& t, std::uint32_t rank);

/// 集合通信实现选择。PeerWriteOneShot 用于小消息（<= 16 KiB），
/// PushReduce 用于大消息；P2pDisabled 时回落 host 中转（用于单机跑不通时的降级验证）。
enum class Collectives : std::uint8_t {
  Auto = 0,
  PeerWriteOneShot,
  PushReduce,
  HostStaging,
};

/// rank 运行时。每个进程一个实例（v0：spawn 由 launcher 负责，进程内不做多线程 rank）。
class RankRuntime {
 public:
  struct Options {
    Topology topology;
    std::uint32_t rank = 0;
    Collectives collectives = Collectives::Auto;
    std::size_t exchange_pool_bytes = 8u << 20;
  };

  RankRuntime();
  ~RankRuntime();

  /// 建立 rendezvous 并交换 IPC 句柄。失败抛 Error{Parallel}。
  static std::unique_ptr<RankRuntime> bootstrap(const Options& opts, DeviceArena& arena);

  const Options& options() const noexcept;
  std::uint32_t rank() const noexcept;
  const ShardPlan& shard_plan() const noexcept;   ///< bootstrap 时按 Profile 构建
  void attach_profile(const arch::Profile& p);

  /// 集合通信。local 是本 rank 的 partial 或分片，就地得到归约/收集结果。
  void barrier();
  void broadcast(DeviceBuffer& buf, std::uint32_t root_rank);
  void allreduce_sum(DeviceBuffer& local) const;
  void allgather_rows(const DeviceBuffer& local, DeviceBuffer& whole) const;

  /// 遥测：累计交换字节与轮次，用来复核「TP 开销是否仍是瓶颈」。
  std::uint64_t exchange_bytes() const noexcept;
  std::uint64_t exchange_rounds() const noexcept;
  double last_allreduce_us(std::uint32_t bytes) const;

  /// P2P 连通性与带宽自检（pt10-probe 调用），返回可读报告。
  static std::string probe_p2p(const std::vector<DeviceInfo>& devices);

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace pt10::parallel
