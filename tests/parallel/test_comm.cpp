// SPDX-License-Identifier: Apache-2.0
// TP 通信实测。进程模型：父进程 fork 出 nranks 个子进程，每个子进程是一个 rank（同生产 launcher）。
// rank 数与设备：rank 数取 PT10_TEST_NRANKS（默认 2）；未设 CUDA_VISIBLE_DEVICES 时本文件自己
//   把它设成 "1,2"，可见设备数 < nranks 直接退出。4-rank 会占满四卡，要显式
//   CUDA_VISIBLE_DEVICES=0,1,2,3 + PT10_TEST_NRANKS=4，并按看板约定先协调再跑。
//   详细行只由 rank 0 打印（PhaseCtx::verbose() == (rank == 0)，没有 verbose 开关 env）。
//   每个 phase 由 run_phase() 在 bootstrap 前设好 PT10_RDZV_KEY / PT10_TP_TIMING /
//   PT10_FORCE_HOST_STAGING，并把 Options::exchange_pool_bytes 固定为 32 MiB。
// 八个 phase（描述与实现逐条对齐；实现见 main() 里的 run_phase 调用点）：
//   phase 1: ipc rendezvous + Auto（one-shot ≤ kOneShotMaxBytes=16 KiB，>16 KiB 走 push+reduce），
//            带 runtime 内建 event 计时；body 末尾调 RankRuntime::probe_p2p() 逐对报
//            canAccessPeer 与 memcpyPeer 带宽（2-rank 1 对，4-rank 6 对）
//   phase 2: ipc + Auto，**关掉计时**（PT10_TP_TIMING=0）→ 先量 barrier-only floor，再量
//            背靠背流水时延与 GPU 侧 event 括测（对外对照数字主要用后两个）
//   phase 3: ipc + 显式 Collectives::HostStaging（POSIX shm），含 broadcast/allgather/barrier
//   phase 4: tcp rendezvous + 强制 PeerWriteOneShot
//   phase 5: file rendezvous + 强制 PushReduce
//   phase 6: ipc + 强制 PushReduce（小消息也走两趟，验证正确性）
//   phase 7: PT10_FORCE_HOST_STAGING=1（模拟 P2P capability=false）+ 强制 PeerWriteOneShot
//            → **实测 bootstrap 不抛错**：请求被**静默降级**成 HostStaging。原因是走 host 模式时
//              want_host 早退，"P2P IPC handles unavailable" 守卫（rank_runtime.cpp:671）在这条
//              路上不可达，本机无法注入该错误（本 phase 只证伪「强制 peer-write 会被无声覆盖」，
//              不证伪那个守卫）。phase 7 与 phase 8 共用 staging_evidence()。
//   phase 8: 同环境 + Auto → 真降级到 HostStaging：量各尺寸时延 + broadcast/allgather/barrier，
//            并用 staging_evidence() 的两条硬证据判定降级：① PT10_TP_TIMING=1 下
//            last_allreduce_us 仍为 0（host_allreduce 不 launch kernel）；② 请求 **32 MiB** 被拒，
//            文本是 "HostStaging allreduce message too large: 33554432 B > slot 16777216 B"。
//            上限 = host_slot_bytes = exchange_pool_bytes/2（本测试 pool=32 MiB → slot 16 **MiB**；
//            冻结头默认 pool=8 MiB → slot 只有 4 MiB），**不是 16 KiB**。
//            再记一条实现事实：这条降级没有任何 stderr/日志标记，调用方只能靠上面两条事后推断。
//   phase 9/10 (M13-TP4X): ipc 强制 PeerWriteOneShot / 强制 PushReduce 对 2..64 KiB 小消息的
//            pipe_us/gpu_us 时延与 exchange_bytes 计账对拍（阈值选型证据），均带非精确浮点
//            跨实现逐位门（期望 = host rank0..R-1 升序相加）。
//   phase 11 (M13-TP4X): Auto 容量查询 tp_allreduce_max_floats 与公式对拍；cap 恰好可行、
//            cap+1 必 Capacity；16 KiB 阈值边界（16384B one-shot / 16388B pushreduce）计账；
//            生产式分块 n=2056*2048 按 cap 分块（3 块）逐位 = host 参考。
//   phase 12 (M13-TP4X): PT10_TP_AR_ONESHOT_MAX=0（阈值覆盖）时 8 KiB 走 pushreduce、逐位不变。
//
// 五个时延口径（必须分开报，混起来就没法和 NInfer 的 8 KiB peer-write 4.83 µs 对照）：
//   event_us    —— cuda_exchange.cu 预建的一对 cudaEvent 夹住单次 kernel launch，
//                 含 cudaEventSynchronize；取**最后一轮**的值（last_us[] 每次覆写，不是均值）。
//                 因为每轮都同步，轮周期里 CPU 开销不被隐盖，所以偏高。
//   isolated_us —— rank0 逐轮墙钟 + 每轮 cudaDeviceSynchronize，取均值（生产 eager路径看到的单次交换）。
//   pipe_us     —— 无计时插桩，R 轮背靠背 launch + 末尾一次 cudaDeviceSynchronize，
//                 rank0 墙钟除以 R。轮与轮被 flag 协议串行化，所以是真实轮周期均摊。
//   gpu_us      —— 无计时插桩，一对预建 cudaEvent 括住 R 轮背靠背 launch，elapsed/R：
//                 GPU 侧均摊（含核间空隙，不含轮间 CPU launch 开销），最接近 NInfer probe 的
//                 pure 图回放口径。
//   floor       —— phase 2 开头先测一轮 barrier（2000 次，无 payload）：launch + 闩锁 +
//                 PCIe 上 flag 往近的本底。allreduce(X) - floor 才能归给 X 字节的搬运。
// 五个口径都由**全部 rank 同时跑同样轮次**（否则 flag 协议会死锁），打印的是 rank0 单侧读数；
// 全部带 warmup。
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "exchange_internal.hpp"
#include "tp_forward.hpp"   // M13-TP4X：tp_allreduce_max_floats（容量查询）
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"

using namespace pt10;
using namespace pt10::parallel;

namespace {

// 整数量级的测试数据：float32 在 <= 2^24 内加减结合律精确成立，任何求和顺序都逐位一致。
float pat(std::size_t i, int rank) { return static_cast<float>((i + 7u * static_cast<unsigned>(rank)) % 101u); }
float root_pat(std::size_t i) { return static_cast<float>((i * 3u + 1u) % 97u); }
float gather_pat(std::size_t i, int r) { return static_cast<float>(i % 37u + static_cast<unsigned>(r) * 13u); }

double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool check_allreduce(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int rank, int nranks) {
  const std::size_t n = bytes / 4;
  std::vector<float> h(n), out(n), expect(n);
  for (std::size_t i = 0; i < n; ++i) {
    h[i] = pat(i, rank);
    float e = 0.0f;
    for (int r = 0; r < nranks; ++r) e += pat(i, r);
    expect[i] = e;
  }
  DeviceBuffer buf = arena.allocate(bytes);
  pt10::copy(h.data(), buf, CopyKind::HostToDevice);
  rt.allreduce_sum(buf);
  pt10::copy(buf, out.data(), CopyKind::DeviceToHost);
  for (std::size_t i = 0; i < n; ++i) {
    if (out[i] != expect[i]) {
      std::printf("[rank %d] allreduce MISMATCH size=%zu at %zu: got %f want %f\n", rank, bytes, i,
                  static_cast<double>(out[i]), static_cast<double>(expect[i]));
      return false;
    }
  }
  return true;
}

// M13-TP4X：对「求和顺序敏感」的非精确浮点图案做逐位对拍。
// 期望 = host 上 float 从 0.0f 起按 rank0..R-1 升序累加（与 one-shot pass4 / pushreduce pass2 /
// HostStaging 的契约同序）。任何实现/chunk/消息长度/向量化都必须逐个 bit 相等。
float bitpat(std::size_t i, int rank) {
  const float frac = 1.0f / static_cast<float>(1u + static_cast<unsigned>((i * 13u + 5u) % 29u));
  return frac + static_cast<float>(rank) * 0.5f + static_cast<float>((i + 3u * static_cast<unsigned>(rank)) % 7u) * 0.1f;
}

bool check_allreduce_bits(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int rank,
                          int nranks, const char* tag) {
  const std::size_t n = bytes / 4;
  std::vector<float> h(n), out(n), expect(n);
  for (std::size_t i = 0; i < n; ++i) {
    h[i] = bitpat(i, rank);
  }
  for (std::size_t i = 0; i < n; ++i) {
    float e = 0.0f;
    for (int r = 0; r < nranks; ++r) e = e + bitpat(i, r);
    expect[i] = e;
  }
  DeviceBuffer buf = arena.allocate(bytes);
  pt10::copy(h.data(), buf, CopyKind::HostToDevice);
  rt.allreduce_sum(buf);
  pt10::copy(buf, out.data(), CopyKind::DeviceToHost);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::memcmp(&out[i], &expect[i], sizeof(float)) != 0) {
      if (bad == 0) {
        std::printf("[rank %d] %s bitwise MISMATCH bytes=%zu at %zu: got %.9g want %.9g\n", rank,
                    tag, bytes, i, static_cast<double>(out[i]), static_cast<double>(expect[i]));
      }
      ++bad;
    }
  }
  return bad == 0;
}

// 生产式分块（镜像 TpFastForward::allreduce_batch）：把 total_floats 按 cap 分块逐块 allreduce，
// 结果必须与 host 上 rank0..R-1 升序求和的逐位结果相等（分块/合并都不改顺序）。
bool check_allreduce_chunked(RankRuntime& rt, DeviceArena& arena, std::size_t total_floats,
                             std::size_t cap_floats, int rank, int nranks, const char* tag) {
  const std::size_t n = total_floats;
  std::vector<float> h(n), out(n), expect(n);
  for (std::size_t i = 0; i < n; ++i) h[i] = bitpat(i, rank);
  for (std::size_t i = 0; i < n; ++i) {
    float e = 0.0f;
    for (int r = 0; r < nranks; ++r) e = e + bitpat(i, r);
    expect[i] = e;
  }
  DeviceBuffer buf = arena.allocate(n * sizeof(float));
  pt10::copy(h.data(), buf, CopyKind::HostToDevice);
  float* p = static_cast<float*>(buf.data());
  std::size_t off = 0;
  while (off < n) {
    const std::size_t m = std::min<std::size_t>(cap_floats, n - off);
    DeviceBuffer sub(p + off, m * sizeof(float), buf.device());
    rt.allreduce_sum(sub);
    off += m;
  }
  pt10::copy(buf, out.data(), CopyKind::DeviceToHost);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::memcmp(&out[i], &expect[i], sizeof(float)) != 0) {
      if (bad == 0) {
        std::printf("[rank %d] %s chunked bitwise MISMATCH n=%zu cap=%zu at %zu: got %.9g want %.9g\n",
                    rank, tag, n, cap_floats, i, static_cast<double>(out[i]),
                    static_cast<double>(expect[i]));
      }
      ++bad;
    }
  }
  return bad == 0;
}

bool check_misc(RankRuntime& rt, DeviceArena& arena, int rank, int nranks) {
  bool ok = true;
  rt.barrier();
  rt.barrier();
  {
    const std::size_t bytes = 8192;
    const std::size_t n = bytes / 4;
    DeviceBuffer buf = arena.allocate(bytes);
    std::vector<float> h(n);
    for (std::size_t i = 0; i < n; ++i) h[i] = (rank == 0) ? root_pat(i) : -1.0f;
    pt10::copy(h.data(), buf, CopyKind::HostToDevice);
    rt.broadcast(buf, 0);
    std::vector<float> out(n);
    pt10::copy(buf, out.data(), CopyKind::DeviceToHost);
    for (std::size_t i = 0; i < n; ++i) {
      if (out[i] != root_pat(i)) {
        std::printf("[rank %d] broadcast MISMATCH at %zu\n", rank, i);
        ok = false;
        break;
      }
    }
  }
  {
    const std::size_t lb = 4096;
    const std::size_t nl = lb / 4;
    DeviceBuffer local = arena.allocate(lb);
    DeviceBuffer whole = arena.allocate(lb * static_cast<std::size_t>(nranks));
    std::vector<float> h(nl);
    for (std::size_t i = 0; i < nl; ++i) h[i] = gather_pat(i, rank);
    pt10::copy(h.data(), local, CopyKind::HostToDevice);
    rt.allgather_rows(local, whole);
    std::vector<float> out(nl * static_cast<std::size_t>(nranks));
    pt10::copy(whole, out.data(), CopyKind::DeviceToHost);
    for (int r = 0; r < nranks; ++r) {
      for (std::size_t i = 0; i < nl; ++i) {
        if (out[static_cast<std::size_t>(r) * nl + i] != gather_pat(i, r)) {
          std::printf("[rank %d] allgather MISMATCH rank %d at %zu\n", rank, r, i);
          ok = false;
          break;
        }
      }
    }
  }
  return ok;
}

// pipe_us：K 次 allreduce_sum 连着 launch，最后同步一次，墙钟/K。全部 rank 的 kernel
// 被 flag 协议串行化，所以轮与轮不会互相遮掩，得到的是真实轮周期均摊。
double bench_pipelined(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int iters) {
  DeviceBuffer buf = arena.allocate(bytes);
  pt10::memset_zero(buf);
  rt.allreduce_sum(buf);  // warmup
  detail::cuda_sync_device();
  const double t0 = now_us();
  for (int i = 0; i < iters; ++i) rt.allreduce_sum(buf);
  detail::cuda_sync_device();
  const double t1 = now_us();
  return (t1 - t0) / static_cast<double>(iters);
}

// isolated_us：逐轮墙钟，**每轮**都 cudaDeviceSynchronize，取均值。
// 与 bench_pipelined 的区别就是这一同步：那是均摊吐吐量，这是生产 eager 路径里
// 一次交换真正占用的时间（kernel 不跑完就不能开下一层）。
double bench_isolated(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int iters) {
  DeviceBuffer buf = arena.allocate(bytes);
  pt10::memset_zero(buf);
  rt.allreduce_sum(buf);  // warmup
  detail::cuda_sync_device();
  const double t0 = now_us();
  for (int i = 0; i < iters; ++i) {
    rt.allreduce_sum(buf);
    detail::cuda_sync_device();
  }
  const double t1 = now_us();
  return (t1 - t0) / static_cast<double>(iters);
}

// gpu_us：一对**预建** event 括住 K 轮背靠背 launch，elapsed/K，GPU 侧均摊。
// 与 runtime 自带的 event_us 区别：这里每 K 轮才碰一次 event，所以轮内没有
// event record / eventSynchronize 的 CPU 开销，剩下的基本都是 GPU 侧时延。
// 必须在计时插桩关掉（PT10_TP_TIMING=0）时调，否则 allreduce 内部会自己同步。
double bench_gpu_span(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int iters) {
  if (detail::timing_enabled()) return 0.0;  // 插桩开着时这个口径无意义
  cudaEvent_t e0{};
  cudaEvent_t e1{};
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    return -1.0;
  }
  DeviceBuffer buf = arena.allocate(bytes);
  pt10::memset_zero(buf);
  rt.allreduce_sum(buf);  // warmup
  detail::cuda_sync_device();
  cudaEventRecord(e0, 0);
  for (int i = 0; i < iters; ++i) rt.allreduce_sum(buf);
  cudaEventRecord(e1, 0);
  const bool ok = cudaEventSynchronize(e1) == cudaSuccess;
  float ms = 0.0f;
  if (ok) {
    if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) return -1.0;
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (!ok) return -1.0;
  return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

// 协议地板：纯 barrier（一次 kernel launch + peer 之间 flag 交换），不搬任何 payload。
// 用它可以把 allreduce 的固定开销（launch + 闩锁 + PCIe 上的 flag 往近）与 payload 搬运分开算：
// 同一轮里 allreduce(X) - floor ≈ X 字节真正走过的路径。口径同 bench_pipelined。
double bench_barrier_floor(RankRuntime& rt, int iters) {
  for (int i = 0; i < 50; ++i) rt.barrier();  // warmup
  detail::cuda_sync_device();
  const double t0 = now_us();
  for (int i = 0; i < iters; ++i) rt.barrier();
  detail::cuda_sync_device();
  const double t1 = now_us();
  return (t1 - t0) / static_cast<double>(iters);
}

// HostStaging 降级的可观察证据集（phase 7/8 共用）：
//   1) 各尺寸 allreduce 数值精确 + isolated 墙钟时延；
//   2) 计时插桩开着但 last_allreduce_us 仍为 0 → 本次调用没 launch kernel → 真的走了 host 路径；
//   3) 32 MiB 被 staging 自己的上限拒（host slot = exchange_pool_bytes/2；本测试 pool=32 MiB
//      → slot 16 MiB），报错文本必须指向 HostStaging。P2P 路径同尺寸报的是另一句文本
//      （rank_runtime.cpp:769 的 allreduce message exceeds exchange pool），两者可区分；
//      但本测试只实测了 HostStaging 那一条，P2P 那一条属代码事实，未在此验证。
bool staging_evidence(RankRuntime& rt, DeviceArena& arena, int rank, int nranks,
                      const std::vector<std::size_t>& bytes_list, const char* tag) {
  const bool verbose = (rank == 0);
  bool ok = true;
  for (std::size_t bytes : bytes_list) {
    if (!check_allreduce(rt, arena, bytes, rank, nranks)) ok = false;
    const int iters = 50;
    const double iso = bench_isolated(rt, arena, bytes, iters);
    const double ev = rt.last_allreduce_us(static_cast<std::uint32_t>(bytes));
    if (ev != 0.0) {
      std::printf("[rank %d] %s: bytes=%zu last_allreduce_us=%.3f != 0 -> 没走 host-staging\n", rank,
                  tag, bytes, ev);
      ok = false;
    }
    if (verbose) {
      std::printf("[rank %d] %s no-p2p staging bytes=%-8zu correctness=%s iters=%-3d "
                  "isolated_us=%.2f event_us=%.2f(必须 0)\n",
                  rank, tag, bytes, ok ? "PASS" : "FAIL", iters, iso, ev);
      std::fflush(stdout);
    }
  }
  bool threw = false;
  std::string msg;
  try {
    DeviceBuffer big = arena.allocate(32u << 20);
    pt10::memset_zero(big);
    rt.allreduce_sum(big);
  } catch (const Error& e) {
    threw = true;
    msg = e.what();
  }
  const bool cap_ok =
      threw && msg.find("HostStaging allreduce message too large") != std::string::npos;
  if (!cap_ok) {
    std::printf("[rank %d] %s: 32MiB 必须被 staging 上限拒，实际 threw=%d msg=%s\n", rank, tag,
                threw ? 1 : 0, msg.empty() ? "-" : msg.c_str());
    ok = false;
  }
  if (verbose) {
    std::printf("[rank %d] %s no-p2p 32MiB allreduce -> staging cap=%s (%s)\n", rank, tag,
                cap_ok ? "PASS" : "FAIL", msg.empty() ? "-" : msg.c_str());
    std::fflush(stdout);
  }
  return ok;
}

struct PhaseCtx {
  int rank;
  int nranks;
  int dev;
  int n_visible;
  std::string key_base;
  bool verbose() const { return rank == 0; }
};

// 一个 phase = 一次 bootstrap + 一段 body。env 列（timing / force_host_staging）必须在
// bootstrap 之前设好，因为 rank_runtime.cpp 是在 bootstrap 里读这两个环境变量的。
struct Phase {
  std::string name;
  std::string rdzv;                     ///< "ipc" | "tcp://127.0.0.1:P" | "file://path"
  Collectives kind = Collectives::Auto;
  bool timing = false;                  ///< true → PT10_TP_TIMING=1（runtime 自带 event 插桩）
  bool force_host_staging = false;      ///< true → PT10_FORCE_HOST_STAGING=1（模拟 P2P capability=false）
  long oneshot_max_bytes = -1;          ///>=0 → PT10_TP_AR_ONESHOT_MAX（M13-TP4X 阈值覆盖实验）
};

bool run_phase(const PhaseCtx& c, const Phase& phase,
               const std::function<void(RankRuntime&, DeviceArena&)>& body) {
  Topology t = parse_topology(c.nranks == 2 ? "tp2" : "tp4", static_cast<std::uint32_t>(c.n_visible));
  t.rendezvous = phase.rdzv;
  // rendezvous 名字按 phase 名加盐（ipc shm / file / host shm 都由此导出），
  // 所以同进程多 phase 串行跑不会互抢上一个 phase 的名字。
  const std::string key = c.key_base + "-" + phase.name;
  setenv("PT10_RDZV_KEY", key.c_str(), 1);
  setenv("PT10_TP_TIMING", phase.timing ? "1" : "0", 1);
  if (phase.force_host_staging) {
    ::setenv("PT10_FORCE_HOST_STAGING", "1", 1);
  } else {
    ::unsetenv("PT10_FORCE_HOST_STAGING");
  }
  if (phase.oneshot_max_bytes >= 0) {
    const std::string v = std::to_string(phase.oneshot_max_bytes);
    ::setenv("PT10_TP_AR_ONESHOT_MAX", v.c_str(), 1);
  } else {
    ::unsetenv("PT10_TP_AR_ONESHOT_MAX");
  }

  // 故意泄漏 arena：最后一批 kernel 写完 done flag 前不能 cudaFree，否则与 peer 的写竞争。
  DeviceArena* arena = new DeviceArena(c.dev, 96u << 20);
  RankRuntime::Options o;
  o.topology = t;
  o.rank = static_cast<std::uint32_t>(c.rank);
  o.collectives = phase.kind;
  o.exchange_pool_bytes = 32u << 20;
  std::unique_ptr<RankRuntime> rt;
  std::string threw;
  try {
    rt = RankRuntime::bootstrap(o, *arena);
  } catch (const Error& e) {
    threw = e.what();
  } catch (const std::exception& e) {
    threw = e.what();
  }

  if (!threw.empty()) {
    std::printf("[rank %d] phase %s: bootstrap failed: %s\n", c.rank, phase.name.c_str(),
                threw.c_str());
    std::fflush(stdout);
    return false;
  }
  if (c.verbose()) {
    std::printf("[rank %d] phase %s: bootstrap OK rdzv=%s collectives=%d timing=%d "
                "force_host_staging=%s\n",
                c.rank, phase.name.c_str(), phase.rdzv.c_str(), static_cast<int>(phase.kind),
                phase.timing ? 1 : 0, phase.force_host_staging ? "env" : "-");
    std::fflush(stdout);
  }
  body(*rt, *arena);
  rt->barrier();
  detail::cuda_sync_device();
  return true;
}

int run_worker(int rank, int nranks, int n_visible, const std::string& key_base) {
  const PhaseCtx c{rank, nranks, /*dev*/ -1, n_visible, key_base};
  PhaseCtx pc = c;
  {
    Topology t = parse_topology(nranks == 2 ? "tp2" : "tp4", static_cast<std::uint32_t>(n_visible));
    pc.dev = t.device_ids[static_cast<std::size_t>(rank)];
  }
  bool all_ok = true;

  const std::vector<std::size_t> sizes = {1024, 8192, 16384, 65536, 262144, 1048576, 4194304};
  const std::vector<std::size_t> small_sizes = {1024, 8192, 16384, 65536, 262144};

  // ---- phase 1: ipc + Auto + event 计时 ----
  all_ok = run_phase(pc, Phase{"p1-ipc-auto-timing", "ipc", Collectives::Auto, /*timing=*/true},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       for (std::size_t bytes : sizes) {
                         const bool ok = check_allreduce(rt, arena, bytes, rank, nranks);
                         if (!ok) all_ok = false;
                         const int iters = bytes <= 65536 ? 50 : 20;
                         const std::uint64_t rounds_before = rt.exchange_rounds();
                         const std::uint64_t bytes_before = rt.exchange_bytes();
                         const double wall_us = bench_isolated(rt, arena, bytes, iters);
                         const double ev_us = rt.last_allreduce_us(static_cast<std::uint32_t>(bytes));
                         const std::uint64_t dbytes = rt.exchange_bytes() - bytes_before;
                         const std::uint64_t drounds = rt.exchange_rounds() - rounds_before;
                         if (pc.verbose()) {
                           std::printf(
                               "[rank %d] allreduce bytes=%-8zu %-18s correctness=%s iters=%-3d "
                               "event_us=%.2f isolated_us=%.2f d_rounds=%llu d_bytes=%llu\n",
                               rank, bytes,
                               (bytes <= 16384 ? "Auto->one-shot" : "Auto->push+reduce"),
                               ok ? "PASS" : "FAIL", iters, ev_us, wall_us,
                               static_cast<unsigned long long>(drounds),
                               static_cast<unsigned long long>(dbytes));
                           std::fflush(stdout);
                         }
                         // rounds_before 取在 check_allreduce 之后：1（correctness）+ iters（bench）
                         if (drounds != static_cast<std::uint64_t>(iters + 1) || dbytes == 0) {
                           std::printf("[rank %d] telemetry delta wrong for %zu bytes\n", rank,
                                       bytes);
                           all_ok = false;
                         }
                       }
                       if (rank == 0) {
                         const std::vector<DeviceInfo> devs = probe_devices();
                         const std::string report = RankRuntime::probe_p2p(devs);
                         std::printf("%s", report.c_str());
                         std::fflush(stdout);
                       }
                     }) &&
          all_ok;

  // ---- phase 2: ipc + Auto，计时关 → 背靠背流水 + GPU 侧括测（对外对照数字）----
  all_ok = run_phase(pc, Phase{"p2-ipc-auto-pipelined", "ipc", Collectives::Auto, /*timing=*/false},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       const double floor_us = bench_barrier_floor(rt, 2000);
                       if (pc.verbose()) {
                         std::printf(
                             "[rank %d] barrier-only floor   iters=2000 pipe_us=%9.3f"
                             "（launch + 闩锁，无 payload）\n",
                             rank, floor_us);
                         std::fflush(stdout);
                       }
                       for (std::size_t bytes : sizes) {
                         if (!check_allreduce(rt, arena, bytes, rank, nranks)) all_ok = false;
                         const int iters = bytes <= 16384    ? 2000
                                           : bytes <= 65536  ? 500
                                           : bytes <= 1048576 ? 100
                                                              : 30;
                         const double pipe = bench_pipelined(rt, arena, bytes, iters);
                         const double gpu = bench_gpu_span(rt, arena, bytes, iters);
                         if (pc.verbose()) {
                           std::printf(
                               "[rank %d] auto(timing=off) bytes=%-8zu iters=%-5d "
                               "pipe_us=%9.3f gpu_us=%9.3f\n",
                               rank, bytes, iters, pipe, gpu);
                           std::fflush(stdout);
                         }
                       }
                     }) &&
          all_ok;

  // ---- phase 3: ipc + 显式 HostStaging 降级 ----
  all_ok = run_phase(
                 pc, Phase{"p3-ipc-hoststaging", "ipc", Collectives::HostStaging, /*timing=*/false},
                 [&](RankRuntime& rt, DeviceArena& arena) {
                   for (std::size_t bytes : sizes) {
                     const bool ok = check_allreduce(rt, arena, bytes, rank, nranks);
                     if (!ok) all_ok = false;
                     const int iters = bytes <= 65536 ? 50 : 20;
                     const double iso = bench_isolated(rt, arena, bytes, iters);
                     const double pipe = bench_pipelined(rt, arena, bytes, iters);
                     if (pc.verbose()) {
                       // staging 没 kernel 可括（每轮 cudaMemcpy 同步），所以只报两个墙钟口径。
                       std::printf(
                           "[rank %d] hoststaging allreduce bytes=%-8zu correctness=%s iters=%-3d "
                           "isolated_us=%.2f pipe_us=%.2f\n",
                           rank, bytes, ok ? "PASS" : "FAIL", iters, iso, pipe);
                       std::fflush(stdout);
                     }
                   }
                   const bool misc = check_misc(rt, arena, rank, nranks);
                   if (!misc) all_ok = false;
                   if (pc.verbose()) {
                     std::printf("[rank %d] hoststaging broadcast/allgather/barrier=%s\n", rank,
                                 misc ? "PASS" : "FAIL");
                     std::fflush(stdout);
                   }
                 }) &&
          all_ok;

  // ---- phase 4: tcp rendezvous + 强制 PeerWriteOneShot ----
  {
    const int port = 30000 + static_cast<int>(::getppid() % 20000);
    const std::string rdzv = "tcp://127.0.0.1:" + std::to_string(port);
    all_ok = run_phase(pc, Phase{"p4-tcp-oneshot", rdzv, Collectives::PeerWriteOneShot},
                       [&](RankRuntime& rt, DeviceArena& arena) {
                         bool ok = true;
                         for (std::size_t bytes : {1024u, 8192u, 16384u}) {
                           const bool good = check_allreduce(rt, arena, bytes, rank, nranks);
                           ok = ok && good;
                           if (pc.verbose()) {
                             std::printf("[rank %d] tcp one-shot bytes=%-6zu correctness=%s\n", rank,
                                         bytes, good ? "PASS" : "FAIL");
                             std::fflush(stdout);
                           }
                         }
                         const bool misc = check_misc(rt, arena, rank, nranks);
                         if (!ok || !misc) all_ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] tcp misc(broadcast/allgather/barrier)=%s\n", rank,
                                       misc ? "PASS" : "FAIL");
                           std::fflush(stdout);
                         }
                       }) &&
            all_ok;
  }

  // ---- phase 5: file rendezvous + 强制 PushReduce ----
  {
    const std::string rdzv = "file:///tmp/pt10-test-" + key_base + "-rdzv";
    all_ok = run_phase(pc, Phase{"p5-file-pushreduce", rdzv, Collectives::PushReduce},
                       [&](RankRuntime& rt, DeviceArena& arena) {
                         bool ok = true;
                         for (std::size_t bytes : {8192u, 16384u, 65536u}) {
                           const bool good = check_allreduce(rt, arena, bytes, rank, nranks);
                           ok = ok && good;
                           if (pc.verbose()) {
                             std::printf("[rank %d] file push+reduce bytes=%-6zu correctness=%s\n",
                                         rank, bytes, good ? "PASS" : "FAIL");
                             std::fflush(stdout);
                           }
                         }
                         const bool misc = check_misc(rt, arena, rank, nranks);
                         if (!ok || !misc) all_ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] file misc=%s\n", rank, misc ? "PASS" : "FAIL");
                           std::fflush(stdout);
                         }
                       }) &&
            all_ok;
  }

  // ---- phase 6: ipc + 强制 PushReduce 小消息（验证两趟算法在阈值以下也正确）----
  all_ok = run_phase(pc,
                     Phase{"p6-ipc-forced-pushreduce", "ipc", Collectives::PushReduce, /*timing=*/true},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       for (std::size_t bytes : small_sizes) {
                         const bool ok = check_allreduce(rt, arena, bytes, rank, nranks);
                         if (!ok) all_ok = false;
                         const int iters = 50;
                         const double iso = bench_isolated(rt, arena, bytes, iters);
                         if (pc.verbose()) {
                           std::printf(
                               "[rank %d] forced push+reduce bytes=%-8zu correctness=%s iters=%-3d "
                               "event_us=%.2f isolated_us=%.2f\n",
                               rank, bytes, ok ? "PASS" : "FAIL", iters,
                               rt.last_allreduce_us(static_cast<std::uint32_t>(bytes)), iso);
                           std::fflush(stdout);
                         }
                       }
                     }) &&
          all_ok;

  // ---- phase 7 / 8: 模拟 P2P 不通（capability=false）的降级实测 ----
  // 构造方式：PT10_FORCE_HOST_STAGING=1。rank_runtime.cpp 看到它之后会
  //   ① cuda_export_pool(want_ipc=false) → 本 rank blob 里 ipc_ok=0；
  //   ② want_host=true → **跳过** cuda_open_peers，直接 host_mode。
  // 因此两件事必须实测写清（都是实现事实，不是推测）：
  //   · 强制 PeerWriteOneShot 在这条路径上**不报错**，被静默降级（phase 7）；
  //     「P2P IPC handles unavailable」守卫在 want_host 早退下不可达，本机无法注入。
  //   · 真降级的硬证据（phase 8）：PT10_TP_TIMING=1 时 last_allreduce_us 仍是 0
  //     （host_allreduce 不 launch kernel，不会写 last_us），而 P2P 路径（phase 1/6）>0；
  //     并且 32 MiB 被 staging 自己的上限（host slot = pool/2 = 16 MiB）拒掉，
  //     而 P2P 路径在 64 KiB~4 MiB 是走 push-reduce 能过的。
  const bool ev7 = run_phase(
      pc, Phase{"p7-no-p2p-forced-oneshot", "ipc", Collectives::PeerWriteOneShot, /*timing=*/true,
                /*force_host_staging=*/true},
      [&](RankRuntime& rt, DeviceArena& arena) {
        const bool ok = staging_evidence(rt, arena, rank, nranks, /*bytes_list=*/{8192u}, "p7");
        if (!ok) all_ok = false;
      }) && all_ok;
  all_ok = ev7 && all_ok;

  all_ok = run_phase(pc,
                     Phase{"p8-no-p2p-auto-staging", "ipc", Collectives::Auto, /*timing=*/true,
                           /*force_host_staging=*/true},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       const bool ok = staging_evidence(
                           rt, arena, rank, nranks, {1024u, 8192u, 16384u, 65536u}, "p8");
                       const bool misc = check_misc(rt, arena, rank, nranks);
                       if (pc.verbose()) {
                         std::printf("[rank %d] no-p2p staging broadcast/allgather/barrier=%s\n",
                                     rank, misc ? "PASS" : "FAIL");
                         std::fflush(stdout);
                       }
                       if (!ok || !misc) all_ok = false;
                     }) &&
          all_ok;

  // ---- phase 9: ipc + 强制 PeerWriteOneShot 小消息（2..64 KiB）时延口径 + 逐位门 ----
  // M13-TP4X：为 Auto 阈值选型提供同口径对照（pipe_us / gpu_us 与 p10 的 pushreduce 对比）。
  all_ok = run_phase(pc, Phase{"p9-ipc-oneshot-small", "ipc", Collectives::PeerWriteOneShot},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       bool ok = true;
                       const int tp = nranks;
                       const std::size_t data = rt.options().exchange_pool_bytes - detail::kFlagRegionBytes;
                       for (std::size_t bytes : {2048u, 4096u, 8192u, 16384u, 32768u, 65536u,
                                                 262144u, 1048576u, 2097152u, 3145728u}) {
                         const std::size_t n = bytes / 4;
                         // one-shot need = 4*tp*(4n) 字节；放不进池的尺寸跳过（TP4 > 1 MiB / TP2 > 3 MiB）
                         if (static_cast<std::size_t>(16 * tp) * n > data) continue;
                         const bool bits = check_allreduce_bits(rt, arena, bytes, rank, nranks, "p9");
                         ok = ok && bits;
                         const int iters = bytes <= 16384 ? 500 : (bytes <= 65536 ? 200 : 30);
                         const std::uint64_t b0 = rt.exchange_bytes();
                         const double pipe = bench_pipelined(rt, arena, bytes, iters);
                         const std::uint64_t dbytes = rt.exchange_bytes() - b0;
                         const std::uint64_t per = static_cast<std::uint64_t>(tp - 1) * bytes;
                         const bool acct = dbytes == static_cast<std::uint64_t>(iters + 1) * per;
                         if (!acct) ok = false;
                         const double gpu = bench_gpu_span(rt, arena, bytes, iters);
                         if (pc.verbose()) {
                           std::printf("[rank %d] oneshot-small bytes=%-6zu correctness=%s acct=%s "
                                       "iters=%-4d pipe_us=%.3f gpu_us=%.3f d_bytes/round=%llu\n",
                                       rank, bytes, bits ? "PASS" : "FAIL", acct ? "PASS" : "FAIL",
                                       iters, pipe, gpu,
                                       static_cast<unsigned long long>(per));
                           std::fflush(stdout);
                         }
                       }
                       if (!ok) all_ok = false;
                     }) &&
          all_ok;

  // ---- phase 10: ipc + 强制 PushReduce 小消息（2..64 KiB）对比（两趟 vs one-shot）----
  all_ok = run_phase(pc, Phase{"p10-ipc-pushreduce-small", "ipc", Collectives::PushReduce},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       bool ok = true;
                       const int tp = nranks;
                       const std::size_t data = rt.options().exchange_pool_bytes - detail::kFlagRegionBytes;
                       for (std::size_t bytes : {2048u, 4096u, 8192u, 16384u, 32768u, 65536u,
                                                 262144u, 1048576u, 2097152u, 3145728u}) {
                         const std::size_t n = bytes / 4;
                         const std::size_t chunk0 = ((n + static_cast<std::size_t>(tp) - 1) /
                                                     static_cast<std::size_t>(tp) + 3u) &
                                                    ~static_cast<std::size_t>(3u);
                         // pushreduce need = 2*(2R)*c*4 = 16*tp*chunk 字节；放不进池的尺寸跳过
                         if (static_cast<std::size_t>(16 * tp) * chunk0 > data) continue;
                         const bool bits = check_allreduce_bits(rt, arena, bytes, rank, nranks, "p10");
                         ok = ok && bits;
                         std::size_t chunk = (n + static_cast<std::size_t>(tp) - 1) / static_cast<std::size_t>(tp);
                         chunk = (chunk + 3u) & ~static_cast<std::size_t>(3u);
                         const int iters = bytes <= 16384 ? 500 : (bytes <= 65536 ? 200 : 30);
                         const std::uint64_t b0 = rt.exchange_bytes();
                         const double pipe = bench_pipelined(rt, arena, bytes, iters);
                         const std::uint64_t dbytes = rt.exchange_bytes() - b0;
                         const std::uint64_t per =
                             static_cast<std::uint64_t>(2 * (tp - 1)) * chunk * sizeof(float);
                         const bool acct = dbytes == static_cast<std::uint64_t>(iters + 1) * per;
                         if (!acct) ok = false;
                         const double gpu = bench_gpu_span(rt, arena, bytes, iters);
                         if (pc.verbose()) {
                           std::printf("[rank %d] pushreduce-small bytes=%-6zu correctness=%s acct=%s "
                                       "iters=%-4d pipe_us=%.3f gpu_us=%.3f d_bytes/round=%llu\n",
                                       rank, bytes, bits ? "PASS" : "FAIL", acct ? "PASS" : "FAIL",
                                       iters, pipe, gpu,
                                       static_cast<unsigned long long>(per));
                           std::fflush(stdout);
                         }
                       }
                       if (!ok) all_ok = false;
                     }) &&
          all_ok;

  // ---- phase 11: Auto 容量查询 + 分块边界 + 逐位（M13-TP4X）----
  all_ok = run_phase(pc, Phase{"p11-auto-capacity", "ipc", Collectives::Auto},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       bool ok = true;
                       const std::size_t cap = tp_allreduce_max_floats(rt);
                       const std::size_t pool = rt.options().exchange_pool_bytes;
                       const std::size_t data = pool - detail::kFlagRegionBytes;
                       const std::size_t tp = static_cast<std::size_t>(nranks);  // 本测试 pp==1
                       const std::size_t chunk_max = (data / (16u * tp)) & ~static_cast<std::size_t>(3u);
                       const std::size_t expect = chunk_max * tp;
                       const bool cap_ok = cap == expect && cap > 0;
                       if (pc.verbose()) {
                         std::printf("[rank %d] auto-capacity max_floats=%zu expect=%zu pool=%zu tp=%zu "
                                     "-> %s\n",
                                     rank, cap, expect, pool, tp, cap_ok ? "PASS" : "FAIL");
                         std::fflush(stdout);
                       }
                       if (!cap_ok) ok = false;
                       // 1) 恰好 cap：成功且逐位 = host rank 升序参考；交换字节 = pushreduce 计账
                       {
                         const std::size_t n = cap;
                         const std::uint64_t b0 = rt.exchange_bytes();
                         const bool bits = check_allreduce_bits(rt, arena, n * sizeof(float), rank,
                                                                nranks, "p11@cap");
                         const std::uint64_t dbytes = rt.exchange_bytes() - b0;
                         std::size_t chunk = (n + tp - 1) / tp;
                         chunk = (chunk + 3u) & ~static_cast<std::size_t>(3u);
                         const std::uint64_t per =
                             static_cast<std::uint64_t>(2 * (tp - 1)) * chunk * sizeof(float);
                         const bool acct = dbytes == per;
                         if (!bits || !acct) ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] p11@cap n=%zu bits=%s acct=%s d_bytes=%llu per=%llu\n",
                                       rank, n, bits ? "PASS" : "FAIL", acct ? "PASS" : "FAIL",
                                       (unsigned long long)dbytes, (unsigned long long)per);
                           std::fflush(stdout);
                         }
                       }
                       // 2) cap+1：need 超池（chunk align4）→ 必须抛 Error{Capacity}
                       {
                         bool threw = false;
                         int code = -1;
                         try {
                           DeviceBuffer big = arena.allocate((cap + 1) * sizeof(float));
                           pt10::memset_zero(big);
                           rt.allreduce_sum(big);
                         } catch (const Error& e) {
                           threw = true;
                           code = static_cast<int>(e.code());
                         }
                         const bool guard = threw && code == static_cast<int>(Error::Code::Capacity);
                         if (!guard) ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] p11 cap+1(%zu) -> threw=%d code=%d %s\n", rank,
                                       cap + 1, threw ? 1 : 0, code, guard ? "PASS" : "FAIL");
                           std::fflush(stdout);
                         }
                       }
                       // 3) 阈值边界：4096 floats(16384B)=one-shot，4097 floats=pushreduce；均逐位=参考
                       {
                         bool bits = true;
                         const std::uint64_t b0 = rt.exchange_bytes();
                         bits = bits && check_allreduce_bits(rt, arena, 4096u * sizeof(float), rank,
                                                             nranks, "p11@16KiB");
                         const std::uint64_t d_one = rt.exchange_bytes() - b0;
                         const std::uint64_t per_one =
                             static_cast<std::uint64_t>(tp - 1) * 4096u * sizeof(float);
                         const std::uint64_t b1 = rt.exchange_bytes();
                         bits = bits && check_allreduce_bits(rt, arena, 4097u * sizeof(float), rank,
                                                             nranks, "p11@16KiB+4");
                         const std::uint64_t d_pr = rt.exchange_bytes() - b1;
                         std::size_t chunk = (4097u + tp - 1) / tp;
                         chunk = (chunk + 3u) & ~static_cast<std::size_t>(3u);
                         const std::uint64_t per_pr =
                             static_cast<std::uint64_t>(2 * (tp - 1)) * chunk * sizeof(float);
                         const bool acct = (d_one == per_one) && (d_pr == per_pr);
                         if (!bits || !acct) ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] p11 threshold 16384B->one-shot(acct=%s %llu==%llu) "
                                       "16388B->pushreduce(acct=%s %llu==%llu) bits=%s\n",
                                       rank, d_one == per_one ? "PASS" : "FAIL",
                                       (unsigned long long)d_one, (unsigned long long)per_one,
                                       d_pr == per_pr ? "PASS" : "FAIL",
                                       (unsigned long long)d_pr, (unsigned long long)per_pr,
                                       bits ? "PASS" : "FAIL");
                           std::fflush(stdout);
                         }
                       }
                       // 4) 生产式分块：n=2056*2048 floats（真实 [2056,2048]）按 cap 分块 → 逐位=参考
                       {
                         const std::size_t n = 2056u * 2048u;
                         const std::uint64_t b0 = rt.exchange_rounds();
                         const bool bits = check_allreduce_chunked(rt, arena, n, cap, rank, nranks,
                                                                  "p11-batch");
                         const std::uint64_t rounds = rt.exchange_rounds() - b0;
                         const std::uint64_t expect_rounds =
                             (n + cap - 1) / cap;  // 每块 1 轮（Auto 下均 > 16KiB → pushreduce）
                         const bool rc_ok = rounds == expect_rounds;
                         if (!bits || !rc_ok) ok = false;
                         if (pc.verbose()) {
                           std::printf("[rank %d] p11 batch n=%zu cap=%zu chunks=%llu bits=%s\n", rank, n,
                                       cap, (unsigned long long)rounds, bits ? "PASS" : "FAIL");
                           std::fflush(stdout);
                         }
                       }
                       if (!ok) all_ok = false;
                     }) &&
          all_ok;

  // ---- phase 12: Auto + PT10_TP_AR_ONESHOT_MAX=0（阈值覆盖：8 KiB 也走 pushreduce）----
  all_ok = run_phase(pc,
                     Phase{"p12-env-oneshot-zero", "ipc", Collectives::Auto, /*timing=*/false,
                           /*force_host_staging=*/false, /*oneshot_max_bytes=*/0},
                     [&](RankRuntime& rt, DeviceArena& arena) {
                       bool ok = true;
                       const std::size_t bytes = 8192;
                       const std::size_t n = bytes / 4;
                       const std::size_t tp = static_cast<std::size_t>(nranks);
                       std::vector<float> h(n), out(n), expect(n);
                       for (std::size_t i = 0; i < n; ++i) h[i] = bitpat(i, rank);
                       for (std::size_t i = 0; i < n; ++i) {
                         float e = 0.0f;
                         for (int r = 0; r < nranks; ++r) e = e + bitpat(i, r);
                         expect[i] = e;
                       }
                       DeviceBuffer buf = arena.allocate(bytes);
                       pt10::copy(h.data(), buf, CopyKind::HostToDevice);
                       const std::uint64_t b0 = rt.exchange_bytes();
                       rt.allreduce_sum(buf);
                       const std::uint64_t dbytes = rt.exchange_bytes() - b0;
                       pt10::copy(buf, out.data(), CopyKind::DeviceToHost);
                       std::size_t chunk = (n + tp - 1) / tp;
                       chunk = (chunk + 3u) & ~static_cast<std::size_t>(3u);
                       const std::uint64_t per_pr =
                           static_cast<std::uint64_t>(2 * (tp - 1)) * chunk * sizeof(float);
                       const bool path_ok = dbytes == per_pr;
                       std::size_t bad = 0;
                       for (std::size_t i = 0; i < n; ++i) {
                         if (std::memcmp(&out[i], &expect[i], sizeof(float)) != 0) ++bad;
                       }
                       // 阈值 0 下 Auto 容量查询 = pushreduce 容量；8KiB 也逐位不变
                       const std::size_t cap = tp_allreduce_max_floats(rt);
                       const std::size_t pool = rt.options().exchange_pool_bytes;
                       const std::size_t data = pool - detail::kFlagRegionBytes;
                       const std::size_t chunk_max = (data / (16u * tp)) & ~static_cast<std::size_t>(3u);
                       const bool cap_ok = cap == chunk_max * tp;
                       if (!path_ok || bad != 0 || !cap_ok) ok = false;
                       if (pc.verbose()) {
                         std::printf("[rank %d] p12 env-one-shot-max=0 bytes=%zu bits=%s "
                                     "pushreduce-acct=%s (%llu==%llu) cap=%zu %s\n",
                                     rank, bytes, bad == 0 ? "PASS" : "FAIL",
                                     path_ok ? "PASS" : "FAIL", (unsigned long long)dbytes,
                                     (unsigned long long)per_pr, cap, cap_ok ? "PASS" : "FAIL");
                         std::fflush(stdout);
                       }
                       if (!ok) all_ok = false;
                     }) &&
          all_ok;

  return all_ok ? 0 : 1;
}

int count_visible(const char* cvd) {
  if (!cvd || !*cvd) return 0;
  int n = 0;
  const char* p = cvd;
  while (*p) {
    while (*p == ',' || *p == ' ') ++p;
    if (!*p) break;
    ++n;
    while (*p && *p != ',' && *p != ' ') ++p;
  }
  return n;
}

}  // namespace

int main() {
  const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  if (!cvd || !*cvd) {
    setenv("CUDA_VISIBLE_DEVICES", "1,2", 1);
    cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  }
  int nranks = 2;
  if (const char* nr = std::getenv("PT10_TEST_NRANKS")) {
    nranks = std::atoi(nr);
  }
  const int n_visible = count_visible(cvd);
  if (n_visible < nranks) {
    std::printf("parallel_comm: need %d visible devices, CUDA_VISIBLE_DEVICES=%s\n", nranks, cvd);
    return 2;
  }
  const std::string key_base =
      "pt10test-" + std::to_string(static_cast<long>(::getpid())) + "-" + std::to_string(nranks) + "r";
  std::printf("parallel_comm: nranks=%d CUDA_VISIBLE_DEVICES=%s key=%s\n", nranks, cvd,
              key_base.c_str());
  std::fflush(stdout);

  std::vector<pid_t> kids;
  for (int r = 0; r < nranks; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) {
      std::printf("fork failed\n");
      return 2;
    }
    if (pid == 0) {
      ::alarm(240);  // 看门狗：卡死时由 SIGALRM 结束，父进程能看到非零退出
      int rc = 1;
      try {
        rc = run_worker(r, nranks, n_visible, key_base);
      } catch (const std::exception& e) {
        std::printf("[rank %d] FATAL: %s\n", r, e.what());
        std::fflush(stdout);
        rc = 1;
      }
      std::fflush(stdout);
      ::_exit(rc);
    }
    kids.push_back(pid);
  }

  bool ok = true;
  for (std::size_t i = 0; i < kids.size(); ++i) {
    int status = 0;
    if (::waitpid(kids[i], &status, 0) < 0) {
      std::printf("waitpid failed\n");
      ok = false;
      continue;
    }
    if (WIFSIGNALED(status)) {
      std::printf("[rank %zu] killed by signal %d\n", i, WTERMSIG(status));
      ok = false;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::printf("[rank %zu] exit status %d\n", i, WEXITSTATUS(status));
      ok = false;
    }
  }
  std::printf("parallel_comm: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
