// SPDX-License-Identifier: Apache-2.0
// RankRuntime 控制面：rendezvous（ipc unix socket / tcp / file）、IPC 句柄交换、
// P2P peer-write 集合通信调度、HostStaging（POSIX shm 中转）降级、遥测。
// owner: w-tp。CUDA 数据面在 cuda_exchange.cu。
#include "pt10/parallel.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "exchange_internal.hpp"

namespace pt10::parallel {
namespace {

// One-shot 阈值：<= 16 KiB 走 one-shot，大消息走 push+reduce 两趟（契约四）。
// M13-TP4X：Auto 阈值可被 PT10_TP_AR_ONESHOT_MAX（字节）覆盖，仅用于调优实验；默认 16 KiB
// 不变（= kOneShotMaxBytes），所有 rank 需设同一值（同其它 env）。0 = 全走 push+reduce。
constexpr std::size_t kOneShotMaxBytes = 16u << 10;
constexpr std::size_t kHostHdrBytes = 4096;

[[noreturn]] void fail(const std::string& msg, const std::string& detail = {}) {
  if (detail.empty()) throw Error(Error::Code::Parallel, "parallel: " + msg);
  throw Error(Error::Code::Parallel, "parallel: " + msg, detail);
}

std::string env_or(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : fallback;
}

std::uint64_t fnv1a(const std::string& s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

std::string hex64(std::uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// ---------------- socket 小工具 ----------------

bool write_all(int fd, const void* buf, std::size_t n) {
  const char* p = static_cast<const char*>(buf);
  while (n > 0) {
    const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    p += w;
    n -= static_cast<std::size_t>(w);
  }
  return true;
}

bool read_all(int fd, void* buf, std::size_t n) {
  char* p = static_cast<char*>(buf);
  while (n > 0) {
    const ssize_t r = ::recv(fd, p, n, 0);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += r;
    n -= static_cast<std::size_t>(r);
  }
  return true;
}

// 普通文件 fd 不能用 send/recv（ENOTSOCK），单独给 read/write 版本。
bool fd_write_all(int fd, const void* buf, std::size_t n) {
  const char* p = static_cast<const char*>(buf);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    p += w;
    n -= static_cast<std::size_t>(w);
  }
  return true;
}

bool fd_read_all(int fd, void* buf, std::size_t n) {
  char* p = static_cast<char*>(buf);
  while (n > 0) {
    const ssize_t r = ::read(fd, p, n);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += r;
    n -= static_cast<std::size_t>(r);
  }
  return true;
}

struct SockAddrSpec {
  bool unix_sock = true;
  std::string path;       // unix
  std::string host;       // tcp
  std::uint16_t port = 0; // tcp
};

SockAddrSpec parse_socket_spec(const Topology& t, const std::string& key) {
  SockAddrSpec s;
  if (t.rendezvous == "ipc") {
    s.unix_sock = true;
    s.path = "/tmp/pt10-rdzv-" + std::to_string(::getuid()) + "-" + hex64(fnv1a(key)) + ".sock";
    return s;
  }
  if (t.rendezvous.rfind("tcp://", 0) == 0) {
    const std::string rest = t.rendezvous.substr(6);
    const std::size_t colon = rest.rfind(':');
    if (colon == std::string::npos) fail("tcp rendezvous needs host:port", t.rendezvous);
    s.unix_sock = false;
    s.host = rest.substr(0, colon);
    if (s.host.empty()) s.host = "127.0.0.1";
    const long port = std::strtol(rest.substr(colon + 1).c_str(), nullptr, 10);
    if (port <= 0 || port > 65535) fail("tcp rendezvous bad port", t.rendezvous);
    s.port = static_cast<std::uint16_t>(port);
    return s;
  }
  fail("rendezvous must be \"ipc\", \"tcp://host:port\" or \"file://path\"", t.rendezvous);
}

int make_socket_addr(const SockAddrSpec& spec, sockaddr_un& un, sockaddr_in& in,
                     socklen_t& len) {
  std::memset(&un, 0, sizeof(un));
  std::memset(&in, 0, sizeof(in));
  if (spec.unix_sock) {
    un.sun_family = AF_UNIX;
    if (spec.path.size() >= sizeof(un.sun_path)) fail("unix socket path too long", spec.path);
    std::strncpy(un.sun_path, spec.path.c_str(), sizeof(un.sun_path) - 1);
    len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + spec.path.size() + 1);
    return AF_UNIX;
  }
  in.sin_family = AF_INET;
  in.sin_port = htons(spec.port);
  if (::inet_pton(AF_INET, spec.host.c_str(), &in.sin_addr) != 1) {
    fail("tcp rendezvous bad host address", spec.host);
  }
  len = sizeof(in);
  return AF_INET;
}

void set_socket_timeout(int fd, int seconds) {
  timeval tv{};
  tv.tv_sec = seconds;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// 套接字 rendezvous：root 收集所有 rank 的 blob，再把全表广播回去。
std::vector<unsigned char> socket_rendezvous(const Topology& t, std::uint32_t my_rank,
                                             const std::string& key,
                                             const unsigned char* my_blob,
                                             std::size_t blob_bytes) {
  const std::uint32_t n = t.n_ranks();
  const SockAddrSpec spec = parse_socket_spec(t, key);
  std::vector<unsigned char> table(static_cast<std::size_t>(n) * blob_bytes, 0);

  if (my_rank == 0) {
    const int ls = ::socket(spec.unix_sock ? AF_UNIX : AF_INET, SOCK_STREAM, 0);
    if (ls < 0) fail("rendezvous socket() failed", std::strerror(errno));
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_un un{};
    sockaddr_in in{};
    socklen_t len = 0;
    const int fam = make_socket_addr(spec, un, in, len);
    if (spec.unix_sock) ::unlink(spec.path.c_str());
    const sockaddr* sa = (fam == AF_UNIX) ? reinterpret_cast<const sockaddr*>(&un)
                                          : reinterpret_cast<const sockaddr*>(&in);
    if (::bind(ls, sa, len) != 0) {
      const std::string why = std::strerror(errno);
      ::close(ls);
      fail("rendezvous bind failed", spec.unix_sock ? spec.path : (spec.host + ":" +
           std::to_string(spec.port)) + " — " + why);
    }
    if (::listen(ls, static_cast<int>(n)) != 0) {
      ::close(ls);
      fail("rendezvous listen failed", std::strerror(errno));
    }
    std::vector<int> conns;
    conns.reserve(n - 1);
    for (std::uint32_t k = 0; k + 1 < n; ++k) {
      int c = -1;
      do {
        c = ::accept(ls, nullptr, nullptr);
      } while (c < 0 && errno == EINTR);
      if (c < 0) {
        for (int fd : conns) ::close(fd);
        ::close(ls);
        if (spec.unix_sock) ::unlink(spec.path.c_str());
        fail("rendezvous accept failed", std::strerror(errno));
      }
      conns.push_back(c);
    }
    ::close(ls);
    if (spec.unix_sock) ::unlink(spec.path.c_str());
    std::memcpy(table.data(), my_blob, blob_bytes);
    for (int c : conns) {
      std::uint32_t sender_rank = 0;
      if (!read_all(c, &sender_rank, sizeof(sender_rank)) ||
          !read_all(c, table.data() + static_cast<std::size_t>(sender_rank) * blob_bytes,
                    blob_bytes)) {
        fail("rendezvous read from peer failed");
      }
    }
    for (int c : conns) {
      if (!write_all(c, table.data(), static_cast<std::size_t>(n) * blob_bytes)) {
        fail("rendezvous send table failed");
      }
      ::close(c);
    }
    return table;
  }

  // 非 root：连 root（tcp 允许重试等待 listen 就绪）。
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  int fd = -1;
  while (true) {
    fd = ::socket(spec.unix_sock ? AF_UNIX : AF_INET, SOCK_STREAM, 0);
    if (fd < 0) fail("rendezvous socket() failed", std::strerror(errno));
    sockaddr_un un{};
    sockaddr_in in{};
    socklen_t len = 0;
    const int fam = make_socket_addr(spec, un, in, len);
    const sockaddr* sa = (fam == AF_UNIX) ? reinterpret_cast<const sockaddr*>(&un)
                                          : reinterpret_cast<const sockaddr*>(&in);
    if (::connect(fd, sa, len) == 0) break;
    ::close(fd);
    fd = -1;
    if (std::chrono::steady_clock::now() > deadline) {
      fail("rendezvous connect timed out", spec.unix_sock ? spec.path
                                                            : spec.host + ":" +
                                                                  std::to_string(spec.port));
    }
    sleep_ms(50);
  }
  set_socket_timeout(fd, 120);
  std::uint32_t sender_rank = my_rank;
  if (!write_all(fd, &sender_rank, sizeof(sender_rank)) || !write_all(fd, my_blob, blob_bytes)) {
    ::close(fd);
    fail("rendezvous send blob failed");
  }
  if (!read_all(fd, table.data(), static_cast<std::size_t>(n) * blob_bytes)) {
    ::close(fd);
    fail("rendezvous receive table failed");
  }
  ::close(fd);
  return table;
}

std::string rank_file_path(const std::string& base, const char* kind, std::uint32_t rank) {
  return base + "." + kind + std::to_string(rank);
}

std::vector<unsigned char> file_rendezvous(const Topology& t, std::uint32_t my_rank,
                                           const std::string& key, const unsigned char* my_blob,
                                           std::size_t blob_bytes) {
  (void)key;
  const std::uint32_t n = t.n_ranks();
  const std::string base = t.rendezvous.substr(7);  // strip "file://"
  if (base.empty()) fail("file rendezvous needs file://<path>");
  std::vector<unsigned char> table(static_cast<std::size_t>(n) * blob_bytes, 0);

  // 写自己的 blob（临时文件 + rename 原子发布）
  {
    const std::string path = rank_file_path(base, "r", my_rank);
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) fail("file rendezvous open failed", tmp + ": " + std::strerror(errno));
    const bool ok = fd_write_all(fd, my_blob, blob_bytes) && ::fsync(fd) == 0;
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
      fail("file rendezvous publish failed", path);
    }
  }
  // 等所有 rank 的 blob
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  for (std::uint32_t r = 0; r < n; ++r) {
    const std::string path = rank_file_path(base, "r", r);
    while (true) {
      const int fd = ::open(path.c_str(), O_RDONLY);
      if (fd >= 0) {
        const bool ok = fd_read_all(fd, table.data() + static_cast<std::size_t>(r) * blob_bytes,
                                    blob_bytes);
        ::close(fd);
        if (ok) break;
      }
      if (std::chrono::steady_clock::now() > deadline) {
        fail("file rendezvous timed out waiting for peer blob", path);
      }
      sleep_ms(20);
    }
  }
  // 每个 rank 读完后留 done 标记
  {
    const std::string done = rank_file_path(base, "d", my_rank);
    const int fd = ::open(done.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) fail("file rendezvous done marker failed", done);
    ::close(fd);
  }
  if (my_rank == 0) {
    for (std::uint32_t r = 0; r < n; ++r) {
      const std::string done = rank_file_path(base, "d", r);
      while (::access(done.c_str(), F_OK) != 0) {
        if (std::chrono::steady_clock::now() > deadline + std::chrono::seconds(60)) {
          fail("file rendezvous timed out waiting for done marker", done);
        }
        sleep_ms(20);
      }
    }
    for (std::uint32_t r = 0; r < n; ++r) {
      ::unlink(rank_file_path(base, "r", r).c_str());
      ::unlink(rank_file_path(base, "d", r).c_str());
    }
  }
  return table;
}

}  // namespace

// ============================================================================

class RankRuntime::Impl {
 public:
  Options opts;
  ShardPlan plan;

  std::uint32_t my_rank = 0;
  std::uint32_t n_ranks = 1;
  std::uint32_t tp = 1;
  std::uint32_t tp_rank = 0;
  std::uint32_t pp_stage = 0;
  int device = -1;

  void* pool_base = nullptr;
  std::size_t pool_bytes = 0;
  std::size_t data_bytes = 0;  // pool_bytes - kFlagRegionBytes

  detail::OpenedPeers peers;
  bool host_mode = false;        // true = HostStaging（shm）
  Collectives requested = Collectives::Auto;
  std::size_t oneshot_max_bytes = kOneShotMaxBytes;  // Auto 阈值（PT10_TP_AR_ONESHOT_MAX 可覆盖）

  // HostStaging（POSIX shm）
  void* shm_base = nullptr;
  std::size_t shm_bytes = 0;
  std::size_t host_slot_bytes = 0;  // 每 rank 的槽位字节数
  bool shm_owner = false;
  std::string shm_name;
  std::string shm_ready_marker;
  std::string rdzv_key;

  // 序号与遥测（const 集合通信方法需要写，用 mutable）
  mutable std::uint64_t seq = 0;
  mutable std::uint64_t ar_seq = 0;
  mutable std::uint64_t push_seq = 0;
  mutable std::uint64_t exchange_bytes = 0;
  mutable std::uint64_t exchange_rounds = 0;
  mutable std::map<std::uint32_t, double> last_us;

  ~Impl() {
    if (!host_mode) {
      detail::cuda_close_peers(peers, static_cast<int>(my_rank), static_cast<int>(n_ranks));
    }
    if (host_mode && shm_base != nullptr) {
      ::munmap(shm_base, shm_bytes);
      shm_base = nullptr;
      if (shm_owner) {
        ::unlink(shm_ready_marker.c_str());
        ::shm_unlink(shm_name.c_str());
      }
    }
  }

  // ---- 字节校验 ----
  int floats_of(const DeviceBuffer& b, const char* what) const {
    if (!b.valid() || b.bytes() == 0) {
      throw Error(Error::Code::InvalidArgument, std::string("parallel: ") + what + " is empty");
    }
    if (b.bytes() % 4 != 0) {
      throw Error(Error::Code::InvalidArgument,
                  std::string("parallel: ") + what + " bytes not a multiple of 4 (float32 lanes)");
    }
    return static_cast<int>(b.bytes() / 4);
  }

  // ---- HostStaging: shm 建立 ----
  void setup_host_shm() {
    const std::string key = opts.topology.rendezvous + "|" + rdzv_key;
    const std::string h = hex64(fnv1a(key));
    shm_name = "/pt10-" + std::to_string(::getuid()) + "-" + h;
    shm_ready_marker = "/tmp" + shm_name + ".ready";
    host_slot_bytes = pool_bytes / 2;
    shm_bytes = kHostHdrBytes + static_cast<std::size_t>(n_ranks) * host_slot_bytes;

    const int fd = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
      shm_owner = true;
      if (::ftruncate(fd, static_cast<off_t>(shm_bytes)) != 0) {
        ::close(fd);
        ::shm_unlink(shm_name.c_str());
        fail("host staging shm ftruncate failed", std::strerror(errno));
      }
      void* p = ::mmap(nullptr, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      ::close(fd);
      if (p == MAP_FAILED) fail("host staging mmap failed", std::strerror(errno));
      std::memset(p, 0, kHostHdrBytes);
      shm_base = p;
      const int m = ::open(shm_ready_marker.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
      if (m >= 0) ::close(m);
      return;
    }
    if (errno != EEXIST) fail("host staging shm_open failed", std::strerror(errno));
    // 非 owner：等 owner 初始化完
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (::access(shm_ready_marker.c_str(), F_OK) != 0) {
      if (std::chrono::steady_clock::now() > deadline) {
        fail("host staging timed out waiting for shm init", shm_name);
      }
      sleep_ms(20);
    }
    const int fd2 = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
    if (fd2 < 0) fail("host staging shm_open(existing) failed", std::strerror(errno));
    void* p = ::mmap(nullptr, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd2, 0);
    ::close(fd2);
    if (p == MAP_FAILED) fail("host staging mmap failed", std::strerror(errno));
    shm_base = p;
  }

  // ---- HostStaging: CPU 双计数屏障 ----
  std::uint64_t* host_arrive() const {
    return reinterpret_cast<std::uint64_t*>(shm_base);
  }
  std::uint64_t* host_leave() const {
    return reinterpret_cast<std::uint64_t*>(static_cast<char*>(shm_base) + 128);
  }
  char* host_data() const { return static_cast<char*>(shm_base) + kHostHdrBytes; }

  void host_phase_enter(std::uint64_t my_seq) const {
    std::uint64_t* arrive = host_arrive();
    __atomic_fetch_add(arrive, 1ull, __ATOMIC_ACQ_REL);
    const std::uint64_t target = my_seq * n_ranks;
    while (__atomic_load_n(arrive, __ATOMIC_ACQUIRE) < target) {
      std::this_thread::yield();
    }
  }
  void host_phase_leave(std::uint64_t my_seq) const {
    std::uint64_t* leave = host_leave();
    __atomic_fetch_add(leave, 1ull, __ATOMIC_ACQ_REL);
    const std::uint64_t target = my_seq * n_ranks;
    while (__atomic_load_n(leave, __ATOMIC_ACQUIRE) < target) {
      std::this_thread::yield();
    }
  }

  void host_allreduce(DeviceBuffer& local) const {
    const std::size_t bytes = local.bytes();
    const int n = floats_of(local, "allreduce local");
    if (bytes > host_slot_bytes) {
      throw Error(Error::Code::Capacity, "parallel: HostStaging allreduce message too large",
                  std::to_string(bytes) + " B > slot " + std::to_string(host_slot_bytes) + " B");
    }
    const std::uint64_t s = ++seq;
    ++exchange_rounds;
    exchange_bytes += static_cast<std::uint64_t>(n_ranks - 1) * bytes;

    std::vector<float> tmp(static_cast<std::size_t>(n));
    detail::cuda_copy_d2h(local.data(), tmp.data(), bytes);
    char* base = host_data();
    std::memcpy(base + static_cast<std::size_t>(my_rank) * host_slot_bytes, tmp.data(), bytes);
    host_phase_enter(s);
    // M9-3：固定 rank0..R-1 升序求和（自身贡献在 p==my_rank 位置，初值 0.0f），与
    // oneshot_kernel pass 4 / pushreduce_kernel pass 2 完全同序：跨 rank 加法顺序不受
    // 集合实现（one-shot/pushreduce/HostStaging）或消息长度影响，保证跨实现逐位一致。
    for (int i = 0; i < n; ++i) {
      const float self_val = tmp[static_cast<std::size_t>(i)];
      float s = 0.0f;
      for (std::uint32_t p = 0; p < n_ranks; ++p) {
        if (p == my_rank) {
          s += self_val;
        } else {
          const float* other = reinterpret_cast<const float*>(
              base + static_cast<std::size_t>(p) * host_slot_bytes);
          s += other[i];
        }
      }
      tmp[static_cast<std::size_t>(i)] = s;
    }
    detail::cuda_copy_h2d(local.data(), tmp.data(), bytes);
    host_phase_leave(s);
  }

  void host_broadcast(DeviceBuffer& buf, std::uint32_t root) const {
    const std::size_t bytes = buf.bytes();
    (void)floats_of(buf, "broadcast buf");
    const std::size_t cap = static_cast<std::size_t>(n_ranks) * host_slot_bytes;
    if (bytes > cap) {
      throw Error(Error::Code::Capacity, "parallel: HostStaging broadcast too large",
                  std::to_string(bytes) + " B > " + std::to_string(cap) + " B");
    }
    const std::uint64_t s = ++seq;
    ++exchange_rounds;
    char* base = host_data();
    if (my_rank == root) {
      std::vector<char> tmp(bytes);
      detail::cuda_copy_d2h(buf.data(), tmp.data(), bytes);
      std::memcpy(base, tmp.data(), bytes);
      exchange_bytes += static_cast<std::uint64_t>(n_ranks - 1) * bytes;
    }
    host_phase_enter(s);
    if (my_rank != root) detail::cuda_copy_h2d(buf.data(), base, bytes);
    host_phase_leave(s);
  }

  void host_allgather(const DeviceBuffer& local, DeviceBuffer& whole) const {
    const std::size_t nlocal = local.bytes();
    (void)floats_of(local, "allgather local");
    const std::size_t total = static_cast<std::size_t>(tp) * nlocal;
    const std::size_t cap = static_cast<std::size_t>(n_ranks) * host_slot_bytes;
    if (total > cap || whole.bytes() != total) {
      throw Error(Error::Code::Capacity, "parallel: HostStaging allgather size mismatch",
                  "whole=" + std::to_string(whole.bytes()) + " expected tp*local=" +
                      std::to_string(total) + ", cap=" + std::to_string(cap));
    }
    const std::uint64_t s = ++seq;
    ++exchange_rounds;
    exchange_bytes += static_cast<std::uint64_t>(tp - 1) * nlocal;
    char* base = host_data();
    std::vector<char> tmp(nlocal);
    detail::cuda_copy_d2h(local.data(), tmp.data(), nlocal);
    std::memcpy(base + static_cast<std::size_t>(tp_rank) * nlocal, tmp.data(), nlocal);
    host_phase_enter(s);
    detail::cuda_copy_h2d(whole.data(), base, total);
    host_phase_leave(s);
  }

  void host_barrier() const {
    const std::uint64_t s = ++seq;
    ++exchange_rounds;
    host_phase_enter(s);
    host_phase_leave(s);
  }

  void check_group_size_fits() const {
    if (tp > static_cast<std::uint32_t>(detail::kMaxRanks)) {
      throw Error(Error::Code::InvalidArgument, "parallel: tp exceeds kMaxRanks");
    }
  }
};

// ============================================================================

RankRuntime::RankRuntime() = default;
RankRuntime::~RankRuntime() = default;

std::unique_ptr<RankRuntime> RankRuntime::bootstrap(const Options& opts, DeviceArena& arena) {
  const Topology& t = opts.topology;
  const std::uint32_t n_ranks = t.n_ranks();
  if (t.tp == 0 || t.pp == 0) {
    throw Error(Error::Code::InvalidArgument, "parallel: bootstrap: topology tp/pp is zero");
  }
  if (n_ranks > static_cast<std::uint32_t>(detail::kMaxRanks)) {
    throw Error(Error::Code::InvalidArgument, "parallel: bootstrap: n_ranks > 16");
  }
  if (t.device_ids.size() != n_ranks) {
    throw Error(Error::Code::InvalidArgument,
                "parallel: bootstrap: topology.device_ids size != tp*pp");
  }
  if (opts.rank >= n_ranks) {
    throw Error(Error::Code::InvalidArgument, "parallel: bootstrap: rank >= n_ranks");
  }
  if (opts.exchange_pool_bytes <= detail::kFlagRegionBytes + 4096) {
    throw Error(Error::Code::InvalidArgument, "parallel: bootstrap: exchange_pool_bytes too small");
  }
  const int dev = arena.device();
  if (dev != t.device_ids[opts.rank]) {
    throw Error(Error::Code::Parallel, "parallel: bootstrap: arena device != topology device_ids[rank]",
                "arena device " + std::to_string(dev) + ", topology device " +
                    std::to_string(t.device_ids[opts.rank]) + " (rank " +
                    std::to_string(opts.rank) + ")");
  }

  auto impl = std::make_shared<Impl>();
  impl->opts = opts;
  impl->my_rank = opts.rank;
  impl->n_ranks = n_ranks;
  impl->tp = t.tp;
  impl->tp_rank = opts.rank % t.tp;
  impl->pp_stage = opts.rank / t.tp;
  impl->device = dev;
  impl->requested = opts.collectives;
  impl->rdzv_key = env_or("PT10_RDZV_KEY", "default");
  impl->check_group_size_fits();

  // 1) exchange pool（要求是 arena 首块分配，这样 cudaIpcGetMemHandle 拿到的是 cudaMalloc 基址）
  const DeviceBuffer pool = arena.allocate(opts.exchange_pool_bytes);
  if (!pool.valid()) {
    throw Error(Error::Code::Capacity, "parallel: bootstrap: arena returned empty exchange pool");
  }
  impl->pool_base = pool.data();
  impl->pool_bytes = pool.bytes();
  impl->data_bytes = impl->pool_bytes - detail::kFlagRegionBytes;
  // cudaMalloc 出来的 pool 不保证清零：flags 区必须显式清零后任何集合通信才能调用。
  detail::cuda_zero_pool_flags(impl->pool_base);
  detail::cuda_reset_comm_state();

  // 2) 请求的模式
  bool want_host = (opts.collectives == Collectives::HostStaging) ||
                   (std::getenv("PT10_FORCE_HOST_STAGING") != nullptr &&
                    std::string(std::getenv("PT10_FORCE_HOST_STAGING")) != "0");

  // 3) 导出 IPC 句柄 + rendezvous 交换 blob
  unsigned char my_blob[detail::kRdzvBlobBytes];
  const bool ipc_ok =
      detail::cuda_export_pool(impl->pool_base, dev, !want_host, my_blob);
  (void)ipc_ok;

  std::vector<unsigned char> table;
  if (t.rendezvous == "ipc" || t.rendezvous.rfind("tcp://", 0) == 0) {
    table = socket_rendezvous(t, opts.rank, impl->rdzv_key, my_blob, detail::kRdzvBlobBytes);
  } else if (t.rendezvous.rfind("file://", 0) == 0) {
    table = file_rendezvous(t, opts.rank, impl->rdzv_key, my_blob, detail::kRdzvBlobBytes);
  } else {
    throw Error(Error::Code::InvalidArgument,
                "parallel: bootstrap: unknown rendezvous (ipc | tcp://host:port | file://path)",
                t.rendezvous);
  }
  // 校验所有 blob 的 magic
  for (std::uint32_t r = 0; r < n_ranks; ++r) {
    const unsigned char* b = table.data() + static_cast<std::size_t>(r) * detail::kRdzvBlobBytes;
    std::uint32_t magic = 0;
    std::memcpy(&magic, b, 4);
    if (magic != detail::kBlobMagic) {
      throw Error(Error::Code::Parallel, "parallel: bootstrap: bad rendezvous blob",
                  "rank " + std::to_string(r));
    }
  }

  // 4) 打开 peer IPC 句柄（P2P 路径）
  if (!want_host) {
    impl->peers = detail::cuda_open_peers(static_cast<int>(opts.rank), static_cast<int>(n_ranks),
                                          dev, impl->pool_base, table.data());
    if (!impl->peers.p2p_ok) {
      if (opts.collectives == Collectives::Auto) {
        want_host = true;  // P2P 不通 -> 自动降级 HostStaging
      } else {
        throw Error(Error::Code::Parallel,
                    "parallel: bootstrap: P2P IPC handles unavailable for requested collectives");
      }
    }
  }

  // 5) HostStaging 模式初始化 shm
  impl->host_mode = want_host;
  if (want_host) impl->setup_host_shm();

  // 6) 计时开关（环境变量）
  detail::timing_enable(std::getenv("PT10_TP_TIMING") != nullptr &&
                        std::string(std::getenv("PT10_TP_TIMING")) != "0");
  // 6b) M13-TP4X：Auto one-shot 阈值覆盖（字节；未设/非法 → 默认 kOneShotMaxBytes）
  if (const char* v = std::getenv("PT10_TP_AR_ONESHOT_MAX")) {
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end != v && parsed >= 0) impl->oneshot_max_bytes = static_cast<std::size_t>(parsed);
  }

  auto rt = std::unique_ptr<RankRuntime>(new RankRuntime());
  rt->impl_ = std::move(impl);
  return rt;
}

const RankRuntime::Options& RankRuntime::options() const noexcept { return impl_->opts; }
std::uint32_t RankRuntime::rank() const noexcept { return impl_->my_rank; }
const ShardPlan& RankRuntime::shard_plan() const noexcept { return impl_->plan; }

void RankRuntime::attach_profile(const arch::Profile& p) {
  impl_->plan = build_shard_plan(p, impl_->opts.topology, impl_->my_rank);
}

void RankRuntime::barrier() {
  Impl& m = *impl_;
  if (m.n_ranks == 1) return;
  if (m.host_mode) {
    m.host_barrier();
    return;
  }
  const std::uint64_t s = ++m.seq;
  detail::launch_barrier(m.peers, static_cast<int>(m.my_rank), static_cast<int>(m.n_ranks), s);
  ++m.exchange_rounds;
}

void RankRuntime::broadcast(DeviceBuffer& buf, std::uint32_t root_rank) {
  Impl& m = *impl_;
  if (m.n_ranks == 1) return;
  if (root_rank >= m.n_ranks) {
    throw Error(Error::Code::InvalidArgument, "parallel: broadcast root out of range");
  }
  if (m.host_mode) {
    m.host_broadcast(buf, root_rank);
    return;
  }
  const int n = m.floats_of(buf, "broadcast buf");
  const std::size_t bytes = buf.bytes();
  if (bytes > m.data_bytes) {
    throw Error(Error::Code::Capacity, "parallel: broadcast message exceeds exchange pool",
                std::to_string(bytes) + " B > " + std::to_string(m.data_bytes) + " B");
  }
  const std::uint64_t s = ++m.seq;
  const std::uint64_t ps = ++m.push_seq;
  detail::launch_broadcast(m.peers, static_cast<int>(m.my_rank), static_cast<int>(m.n_ranks),
                           static_cast<int>(root_rank), s, ps,
                           static_cast<float*>(buf.data()), n);
  ++m.exchange_rounds;
  if (m.my_rank == root_rank) {
    m.exchange_bytes += static_cast<std::uint64_t>(m.n_ranks - 1) * bytes;
  }
}

void RankRuntime::allreduce_sum(DeviceBuffer& local) const {
  Impl& m = *impl_;
  if (m.tp == 1) {
    ++m.exchange_rounds;
    return;
  }
  const int n = m.floats_of(local, "allreduce local");
  const std::size_t bytes = local.bytes();
  if (m.host_mode) {
    m.host_allreduce(local);
    return;
  }

  const Collectives mode = m.requested;
  bool one_shot = false;
  switch (mode) {
    case Collectives::PeerWriteOneShot: one_shot = true; break;
    case Collectives::PushReduce: one_shot = false; break;
    case Collectives::Auto: one_shot = bytes <= m.oneshot_max_bytes; break;
    case Collectives::HostStaging: break;  // 已在 host_mode 分支处理
  }

  int chunk = 0;
  std::size_t need = 0;
  // 双缓冲布局（parity = ar_seq&1）：每 parity 区 2*R*c 个 float，两个 parity -> 4*R*c。
  if (one_shot) {
    need = static_cast<std::size_t>(4) * m.tp * bytes;
  } else {
    chunk = (n + static_cast<int>(m.tp) - 1) / static_cast<int>(m.tp);
    chunk = (chunk + 3) & ~3;  // 16B 对齐，便于 float4/warp 合并访问
    need = static_cast<std::size_t>(4) * m.tp * static_cast<std::size_t>(chunk) * 4;
  }
  if (need > m.data_bytes) {
    throw Error(Error::Code::Capacity, "parallel: allreduce message exceeds exchange pool",
                "need " + std::to_string(need) + " B, pool data " + std::to_string(m.data_bytes) +
                    " B (increase Options::exchange_pool_bytes)");
  }

  const std::uint64_t s = ++m.seq;
  const std::uint64_t as = ++m.ar_seq;
  detail::timing_begin();
  if (one_shot) {
    detail::launch_oneshot(m.peers, static_cast<int>(m.my_rank), static_cast<int>(m.n_ranks),
                           static_cast<int>(m.tp), static_cast<int>(m.tp_rank), s, as,
                           static_cast<float*>(local.data()), n);
    m.exchange_bytes += static_cast<std::uint64_t>(m.tp - 1) * bytes;
  } else {
    detail::launch_pushreduce(m.peers, static_cast<int>(m.my_rank), static_cast<int>(m.n_ranks),
                              static_cast<int>(m.tp), static_cast<int>(m.tp_rank), s, as,
                              static_cast<float*>(local.data()), n, chunk);
    m.exchange_bytes +=
        static_cast<std::uint64_t>(2) * (m.tp - 1) * static_cast<std::size_t>(chunk) * 4;
  }
  const double us = detail::timing_end_us();
  if (detail::timing_enabled()) {
    m.last_us[static_cast<std::uint32_t>(bytes)] = us;
  }
  ++m.exchange_rounds;
}

void RankRuntime::allgather_rows(const DeviceBuffer& local, DeviceBuffer& whole) const {
  Impl& m = *impl_;
  if (m.tp == 1) {
    if (whole.bytes() != local.bytes() || !whole.valid() || !local.valid()) {
      throw Error(Error::Code::InvalidArgument, "parallel: allgather whole must equal local (tp=1)");
    }
    detail::cuda_copy_d2d(local.data(), whole.data(), local.bytes());
    ++m.exchange_rounds;
    return;
  }
  const int n_local = m.floats_of(local, "allgather local");
  const std::size_t nlocal_bytes = local.bytes();
  const std::size_t total = static_cast<std::size_t>(m.tp) * nlocal_bytes;
  if (!whole.valid() || whole.bytes() != total) {
    throw Error(Error::Code::InvalidArgument, "parallel: allgather whole.bytes != tp*local.bytes",
                "whole " + std::to_string(whole.bytes()) + " B, expected " + std::to_string(total));
  }
  if (m.host_mode) {
    m.host_allgather(local, whole);
    return;
  }
  if (total > m.data_bytes) {
    throw Error(Error::Code::Capacity, "parallel: allgather exceeds exchange pool",
                std::to_string(total) + " B > " + std::to_string(m.data_bytes) + " B");
  }
  const std::uint64_t s = ++m.seq;
  const std::uint64_t ps = ++m.push_seq;
  detail::launch_allgather(m.peers, static_cast<int>(m.my_rank), static_cast<int>(m.n_ranks),
                           static_cast<int>(m.tp), static_cast<int>(m.tp_rank), s, ps,
                           static_cast<const float*>(local.data()),
                           static_cast<float*>(whole.data()), n_local);
  m.exchange_bytes += static_cast<std::uint64_t>(m.tp - 1) * nlocal_bytes;
  ++m.exchange_rounds;
}

std::uint64_t RankRuntime::exchange_bytes() const noexcept { return impl_->exchange_bytes; }
std::uint64_t RankRuntime::exchange_rounds() const noexcept { return impl_->exchange_rounds; }

double RankRuntime::last_allreduce_us(std::uint32_t bytes) const {
  const auto it = impl_->last_us.find(bytes);
  return it == impl_->last_us.end() ? 0.0 : it->second;
}

}  // namespace pt10::parallel
