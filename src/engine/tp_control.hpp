// SPDX-License-Identifier: Apache-2.0
// Engine 多 rank TP 进程编排（M4-4）：rank0（发起 Engine::create 的进程）fork N-1 个
// worker rank 子进程，每对进程用一条 socketpair 传控制帧（tp_protocol.hpp）。
//
// 约定：
//   * fork 必须发生在任何 CUDA 初始化之前（rank0 在 fork 后才创建 CUDA context）；
//   * 子进程设置 PR_SET_PDEATHSIG=SIGKILL，父进程异常死亡时不会留下持有显存的孤儿；
//   * 正常路径用 SHUTDOWN 握手 + waitpid 回收；异常路径 SIGTERM→SIGKILL 回收，避免僵尸。
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "tp_protocol.hpp"

namespace pt10::engine::tp {

/// worker 命令循环的实际动作（真实路径接 GPU 前向，单测可注入 fake）。
struct WorkerOps {
  /// 重置本地状态，返回重置后的 position（通常为 0）。
  std::function<std::uint32_t()> reset;
  /// 处理 tokens（位置从 start_pos 开始），返回处理后的 position；失败抛 Error。
  std::function<std::uint32_t(std::uint32_t start_pos, const std::vector<int>& tokens)> step;
  /// M16：MTP prefill + 初始草稿，返回 prefill 后的 position。
  std::function<std::uint32_t(std::uint32_t start_pos, const std::vector<int>& tokens)> mtp_prefill;
  /// M16：MTP 校验 + 回滚 + 下轮草稿，返回回滚提交后的 position。
  std::function<std::uint32_t(std::uint32_t start_pos, const std::vector<int>& tokens)> mtp_step;
  /// M20-3：切换多请求连续批处理状态槽，返回该槽当前 position。
  std::function<std::uint32_t(std::uint32_t slot_id)> select_slot;
  /// M21-2：多槽位共享权重批解码（flags bit0=greedy_only；packed=[slot,tok,pos,...]）。
  std::function<std::uint32_t(std::uint32_t flags, const std::vector<int>& packed)> decode_batch;
  /// M23-2：保存当前槽位状态到 prefix cache[cache_id]，返回当前 position。
  std::function<std::uint32_t(std::uint32_t cache_id)> prefix_save;
  /// M23-2：从 prefix cache[cache_id] 恢复状态到当前槽位，返回恢复后 position。
  std::function<std::uint32_t(std::uint32_t cache_id)> prefix_restore;
  /// M23-3：多槽位共享权重 MTP 联合校验与草稿。
  std::function<std::uint32_t(std::uint32_t k_draft, const std::vector<int>& packed)> mtp_batch_step;
  /// 可选：返回 worker 本地设备自上次 reset 以来的显存采样峰值（字节）；空/抛错时上报 0。
  std::function<std::uint64_t()> peak_device_bytes;
};

/// 纯命令循环：读 RESET/STEP/SHUTDOWN 帧，执行 ops 并回 OK{position}/ERR{code,msg}。
/// 返回 0 = 收到 SHUTDOWN 或对端干净关闭（EOF）；返回 1 = 协议错误/ops 抛错。
int run_worker_loop(int ctrl_fd, WorkerOps& ops);

/// 发送 READY{rank, position} 帧（worker 完成 bootstrap 后调用）。
bool send_ready_frame(int ctrl_fd, std::uint32_t rank, std::uint32_t position,
                      std::string* error = nullptr);

/// rank0 侧 worker 组句柄。
class TpWorkerGroup {
 public:
  /// 子进程入口：rank ∈ [1, n_ranks)，ctrl_fd 是本进程持有的控制 socket。
  using ChildMain = std::function<int(std::uint32_t rank, int ctrl_fd)>;

  /// fork n_ranks - 1 个 worker（rank 1..n_ranks-1）。失败抛 Error{Internal} 并回收已 fork 的子进程。
  static std::unique_ptr<TpWorkerGroup> spawn(std::uint32_t n_ranks, const ChildMain& child_main);

  ~TpWorkerGroup();
  TpWorkerGroup(const TpWorkerGroup&) = delete;
  TpWorkerGroup& operator=(const TpWorkerGroup&) = delete;

  std::uint32_t n_ranks() const noexcept { return n_ranks_; }
  std::uint32_t n_workers() const noexcept { return static_cast<std::uint32_t>(channels_.size()); }
  const std::vector<pid_t>& pids() const noexcept { return pids_; }
  bool all_reaped() const noexcept;

  /// 等待所有 worker 上报 READY；失败会终止并回收全部 worker，再抛 Error{Parallel}。
  void wait_ready();

  /// 广播 RESET 并等全部 OK；返回各 worker 上报的 position。失败终止组并抛 Error{Parallel}。
  std::vector<std::uint32_t> reset_all();

  /// 只发送 STEP 帧（rank0 随后本地进入前向，再用 wait_step_replies 收回复）。
  void send_step(const std::vector<int>& tokens, std::uint32_t start_pos);

  /// M16：发送 MTP_PREFILL / MTP_STEP 帧（用 wait_step_replies 收 OK）。
  void send_mtp_prefill(const std::vector<int>& tokens, std::uint32_t start_pos);
  void send_mtp_step(const std::vector<int>& tokens, std::uint32_t start_pos);

  /// M20-3：广播 SELECT_SLOT 并等全部 OK。
  std::vector<std::uint32_t> select_slot_all(std::uint32_t slot_id);

  /// M21-2：广播 DECODE_BATCH 帧（用 wait_step_replies 收 OK）。
  void send_decode_batch(const std::vector<int>& packed_triplets, std::uint32_t flags);

  /// M23-2：广播 PREFIX_SAVE / PREFIX_RESTORE 并等全部 OK。
  std::vector<std::uint32_t> prefix_save_all(std::uint32_t cache_id);
  std::vector<std::uint32_t> prefix_restore_all(std::uint32_t cache_id);

  /// M23-3：广播 MTP_BATCH_STEP 帧（用 wait_step_replies 收 OK）。
  void send_mtp_batch_step(const std::vector<int>& packed, std::uint32_t k_draft);

  /// 收集 STEP 的 OK 回复；失败终止组并抛 Error{Parallel}。
  std::vector<std::uint32_t> wait_step_replies();

  /// 便捷组合：send_step + wait_step_replies。
  std::vector<std::uint32_t> step_all(const std::vector<int>& tokens, std::uint32_t start_pos);

  /// 最近一次 OK 回复中各 worker 上报的本地设备显存采样峰值（按 rank 1..n_ranks-1 顺序）。
  std::vector<std::uint64_t> last_ok_peaks() const;
  /// 各 worker 最近上报峰值之和（无 worker 为 0）。
  std::uint64_t worker_peak_bytes_sum() const noexcept;

  /// 健康检查：用 waitpid(WNOHANG) 探测已退出的 worker；若有则强制回收全组并抛
  /// Error{Parallel}（detail 含 exit code/signal）。phase 仅用于错误消息定位。
  void check_workers_alive(const std::string& phase);

  /// 优雅关闭：广播 SHUTDOWN、限时等 OK、回收全部子进程（超时升级 SIGTERM→SIGKILL）。
  /// 返回 true 表示所有 worker 都回 OK 且以 exit 0 退出；不抛异常。
  bool shutdown(std::vector<int>* statuses = nullptr);

  /// 强制回收：关控制 fd、SIGTERM→SIGKILL、waitpid；不抛异常。返回 true 表示已全部回收。
  bool terminate(std::vector<int>* statuses = nullptr);

 private:
  struct Channel {
    std::uint32_t rank = 0;
    int fd = -1;
    pid_t pid = -1;
    bool reaped = false;
    int status = 0;
    std::uint64_t peak_device_bytes = 0;  ///< 最近一次 OK 上报的 worker 本地设备峰值
  };

  TpWorkerGroup() = default;
  void close_fds();
  bool reap_with_escalation(int grace_ms, bool sigterm_first);
  /// 尝试回收已退出的 worker（WNOHANG）；已退出返回 true 并写 detail。
  bool poll_worker_exit(Channel& c, std::string* detail);
  /// 轮询最多约 100ms 拿到 worker 退出状态，返回 "exit code N" / "killed by signal N"（拿不到返空）。
  std::string describe_worker_exit(Channel& c);
  [[noreturn]] void fail(const std::string& message, const std::string& detail);
  std::vector<Channel> channels_;
  std::vector<pid_t> pids_;
  std::uint32_t n_ranks_ = 1;
  bool reaped_ = false;
  bool last_clean_ = false;
};

}  // namespace pt10::engine::tp
