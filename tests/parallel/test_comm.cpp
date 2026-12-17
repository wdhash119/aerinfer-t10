// SPDX-License-Identifier: Apache-2.0
// T-5 通信实测（2-rank，默认 CUDA_VISIBLE_DEVICES=1,2）：
//   phase 1: ipc rendezvous + Auto(one-shot ≤16KiB / push+reduce >16KiB) + event 计时
//   phase 2: ipc + Auto，关闭计时 → 连续背靠背流水时延
//   phase 3: ipc + HostStaging 降级（POSIX shm），含 broadcast/allgather/barrier
//   phase 4: tcp rendezvous + 强制 PeerWriteOneShot
//   phase 5: file rendezvous + 强制 PushReduce
//   phase 6: ipc + 强制 PushReduce（小消息也走两趟，验证正确性）
//
// 父进程 fork 出 nranks 个子进程，每个子进程是一个 rank（进程模型同生产 launcher）。
// 4-rank 会占满四卡，按看板约定必须先用 PT10_TEST_NRANKS=4 并在看板协调后再跑。
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "exchange_internal.hpp"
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

// 背靠背流水时延：K 次 allreduce_sum 连着 launch，最后同步一次。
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

// 单次同步时延（event 计时开时由 allreduce_sum 内部 event 记录；这里也测 wall）。
double bench_isolated(RankRuntime& rt, DeviceArena& arena, std::size_t bytes, int iters) {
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

struct PhaseCtx {
  int rank;
  int nranks;
  int dev;
  int n_visible;
  std::string key_base;
  bool verbose() const { return rank == 0; }
};

void run_phase(const PhaseCtx& c, const std::string& name, const std::string& rdzv,
               Collectives mode, bool timing,
               const std::function<void(RankRuntime&, DeviceArena&)>& body) {
  Topology t = parse_topology(c.nranks == 2 ? "tp2" : "tp4", static_cast<std::uint32_t>(c.n_visible));
  t.rendezvous = rdzv;
  const std::string key = c.key_base + "-" + name;
  setenv("PT10_RDZV_KEY", key.c_str(), 1);
  setenv("PT10_TP_TIMING", timing ? "1" : "0", 1);

  // 故意泄漏 arena：最后一批 kernel 写完 done flag 前不能 cudaFree，否则与 peer 的写竞争。
  DeviceArena* arena = new DeviceArena(c.dev, 64u << 20);
  RankRuntime::Options o;
  o.topology = t;
  o.rank = static_cast<std::uint32_t>(c.rank);
  o.collectives = mode;
  o.exchange_pool_bytes = 16u << 20;
  auto rt = RankRuntime::bootstrap(o, *arena);
  if (c.verbose()) {
    std::printf("[rank %d] phase %s: bootstrap OK rdzv=%s collectives=%d host_fallback=%s\n",
                c.rank, name.c_str(), rdzv.c_str(), static_cast<int>(mode),
                std::getenv("PT10_FORCE_HOST_STAGING") ? "env" : "-");
    std::fflush(stdout);
  }
  body(*rt, *arena);
  rt->barrier();
  detail::cuda_sync_device();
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
  run_phase(pc, "p1-ipc-auto-timing", "ipc", Collectives::Auto, /*timing=*/true,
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
                      "[rank %d] allreduce bytes=%-8zu  %-22s correctness=%s  event_us=%.2f  "
                      "sync_loop_us=%.2f  d_rounds=%llu  d_bytes=%llu\n",
                      rank, bytes, (bytes <= 16384 ? "Auto->one-shot" : "Auto->push+reduce"),
                      ok ? "PASS" : "FAIL", ev_us, wall_us,
                      static_cast<unsigned long long>(drounds),
                      static_cast<unsigned long long>(dbytes));
                  std::fflush(stdout);
                }
                if (drounds != static_cast<std::uint64_t>(iters) || dbytes == 0) {
                  std::printf("[rank %d] telemetry delta wrong for %zu bytes\n", rank, bytes);
                  all_ok = false;
                }
              }
              if (rank == 0) {
                const std::vector<DeviceInfo> devs = probe_devices();
                const std::string report = RankRuntime::probe_p2p(devs);
                std::printf("%s", report.c_str());
                std::fflush(stdout);
              }
            });

  // ---- phase 2: ipc + Auto，计时关，背靠背流水时延 ----
  run_phase(pc, "p2-ipc-auto-pipelined", "ipc", Collectives::Auto, /*timing=*/false,
            [&](RankRuntime& rt, DeviceArena& arena) {
              for (std::size_t bytes : sizes) {
                if (!check_allreduce(rt, arena, bytes, rank, nranks)) all_ok = false;
                const int iters = bytes <= 65536 ? 500 : (bytes <= 1048576 ? 100 : 30);
                const double us = bench_pipelined(rt, arena, bytes, iters);
                if (pc.verbose()) {
                  std::printf("[rank %d] pipelined bytes=%-8zu iters=%-4d per_iter_us=%.3f\n", rank,
                              bytes, iters, us);
                  std::fflush(stdout);
                }
              }
            });

  // ---- phase 3: ipc + HostStaging 降级 ----
  run_phase(pc, "p3-ipc-hoststaging", "ipc", Collectives::HostStaging, /*timing=*/false,
            [&](RankRuntime& rt, DeviceArena& arena) {
              for (std::size_t bytes : sizes) {
                const bool ok = check_allreduce(rt, arena, bytes, rank, nranks);
                if (!ok) all_ok = false;
                double us = 0.0;
                if (bytes <= 65536) us = bench_pipelined(rt, arena, bytes, 50);
                if (pc.verbose()) {
                  std::printf("[rank %d] hoststaging allreduce bytes=%-8zu correctness=%s", rank,
                              bytes, ok ? "PASS" : "FAIL");
                  if (bytes <= 65536) std::printf(" per_iter_us=%.2f", us);
                  std::printf("\n");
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
            });

  // ---- phase 4: tcp rendezvous + 强制 PeerWriteOneShot ----
  {
    const int port = 30000 + static_cast<int>(::getppid() % 20000);
    const std::string rdzv = "tcp://127.0.0.1:" + std::to_string(port);
    run_phase(pc, "p4-tcp-oneshot", rdzv, Collectives::PeerWriteOneShot, /*timing=*/false,
              [&](RankRuntime& rt, DeviceArena& arena) {
                bool ok = true;
                for (std::size_t bytes : {1024u, 8192u, 16384u}) {
                  const bool good = check_allreduce(rt, arena, bytes, rank, nranks);
                  ok = ok && good;
                  if (pc.verbose()) {
                    std::printf("[rank %d] tcp one-shot bytes=%-6zu correctness=%s\n", rank, bytes,
                                good ? "PASS" : "FAIL");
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
              });
  }

  // ---- phase 5: file rendezvous + 强制 PushReduce ----
  {
    const std::string rdzv = "file:///tmp/pt10-test-" + key_base + "-rdzv";
    run_phase(pc, "p5-file-pushreduce", rdzv, Collectives::PushReduce, /*timing=*/false,
              [&](RankRuntime& rt, DeviceArena& arena) {
                bool ok = true;
                for (std::size_t bytes : {8192u, 16384u, 65536u}) {
                  const bool good = check_allreduce(rt, arena, bytes, rank, nranks);
                  ok = ok && good;
                  if (pc.verbose()) {
                    std::printf("[rank %d] file push+reduce bytes=%-6zu correctness=%s\n", rank,
                                bytes, good ? "PASS" : "FAIL");
                    std::fflush(stdout);
                  }
                }
                const bool misc = check_misc(rt, arena, rank, nranks);
                if (!ok || !misc) all_ok = false;
                if (pc.verbose()) {
                  std::printf("[rank %d] file misc=%s\n", rank, misc ? "PASS" : "FAIL");
                  std::fflush(stdout);
                }
              });
  }

  // ---- phase 6: ipc + 强制 PushReduce 小消息（验证两趟算法在阈值以下也正确）----
  run_phase(pc, "p6-ipc-forced-pushreduce", "ipc", Collectives::PushReduce, /*timing=*/true,
            [&](RankRuntime& rt, DeviceArena& arena) {
              for (std::size_t bytes : small_sizes) {
                const bool ok = check_allreduce(rt, arena, bytes, rank, nranks);
                if (!ok) all_ok = false;
                const double us = bench_isolated(rt, arena, bytes, 50);
                if (pc.verbose()) {
                  std::printf("[rank %d] forced push+reduce bytes=%-8zu correctness=%s event_us=%.2f\n",
                              rank, bytes, ok ? "PASS" : "FAIL",
                              rt.last_allreduce_us(static_cast<std::uint32_t>(bytes)));
                  (void)us;
                  std::fflush(stdout);
                }
              }
            });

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
