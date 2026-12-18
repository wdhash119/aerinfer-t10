// SPDX-License-Identifier: Apache-2.0
// tests/engine/pt10_test_engine_tp：M4-4 Engine 多 rank TP 协议/进程编排无 GPU 单测。
// 覆盖：
//   1) 控制帧编解码与负载解析（RESET/STEP/SHUTDOWN/OK/ERR/READY + 损坏帧拒绝）；
//   2) socketpair 帧 I/O（EOF、截断、超时）；
//   3) run_worker_loop 命令循环（RESET/STEP/SHUTDOWN、OK/ERR、异常码传播、EOF 退出）；
//   4) TpWorkerGroup fork/握手/广播/reset/step/关闭/错误传播/异常退出清理（无僵尸子进程）；
//   5) Engine::create 拓扑校验：pp!=1、非 tp2/tp4 拒绝、合成路径拒绝 TP、空 spec 保持单进程。
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "pt10/arch.hpp"
#include "pt10/engine.hpp"
#include "synthetic_tokenizer.hpp"
#include "tp_control.hpp"
#include "tp_protocol.hpp"

// 与 test_engine.cpp 相同的测试专用 Tokenizer 基类定义（本目标不链接 pt10_tokenizer）。
namespace pt10 {
Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;
}  // namespace pt10

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      ++g_failures;                                                                 \
    } else {                                                                        \
      ++g_checks;                                                                   \
    }                                                                               \
  } while (0)

using namespace pt10;
namespace tp = pt10::engine::tp;

int make_socketpair(int sv[2]) {
  return ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
}

template <typename Fn>
Error::Code expect_error_code(Fn&& fn, std::string* message = nullptr) {
  try {
    fn();
  } catch (const Error& e) {
    if (message != nullptr) *message = e.what();
    return e.code();
  } catch (const std::exception& e) {
    if (message != nullptr) *message = std::string("std::exception: ") + e.what();
    return Error::Code::Internal;
  }
  if (message != nullptr) message->clear();
  return Error::Code::Internal;
}

// ---------------------------------------------------------------------------
// 1) 帧编解码
// ---------------------------------------------------------------------------
void test_frame_codec() {
  // 基本帧 round trip
  {
    std::vector<tp::Frame> frames;
    frames.push_back(tp::make_simple_frame(tp::FrameType::kReset));
    frames.push_back(tp::make_simple_frame(tp::FrameType::kShutdown));
    frames.push_back(tp::make_step_frame(42, {1, 2, 3, -7}));
    frames.push_back(tp::make_ok_frame(99));
    frames.push_back(tp::make_err_frame(Error::Code::Capacity, "not enough memory"));
    frames.push_back(tp::make_ready_frame(3, 0));
    for (const auto& f : frames) {
      const auto bytes = tp::encode_frame(f);
      CHECK(bytes.size() == tp::kFrameHeaderBytes + f.payload.size());
      tp::Frame out;
      std::string err;
      CHECK(tp::decode_frame(bytes.data(), bytes.size(), &out, &err));
      CHECK(out.type == f.type);
      CHECK(out.payload == f.payload);
    }
  }
  // STEP 负载解析（含负数 token 的 int32 保留）
  {
    const auto f = tp::make_step_frame(7, {10, -1, 123456});
    tp::StepPayload sp;
    std::string err;
    CHECK(tp::parse_step_payload(f.payload, &sp, &err));
    CHECK(sp.start_pos == 7);
    CHECK(sp.tokens.size() == 3);
    CHECK(sp.tokens[0] == 10);
    CHECK(sp.tokens[1] == -1);
    CHECK(sp.tokens[2] == 123456);
  }
    // OK / ERR / READY 负载解析
    {
    tp::OkPayload op;
    CHECK(tp::parse_ok_payload(tp::make_ok_frame(12).payload, &op));
    CHECK(op.position == 12 && op.peak_device_bytes == 0);
    // 12 字节 OK 携带 worker 显存峰值（大端/小端只用小端，验证 u64 编码）
    const std::uint64_t peak = 0x0102030405060708ull;
    const auto ok_with_peak = tp::make_ok_frame(34, peak);
    CHECK(ok_with_peak.payload.size() == 12);
    tp::OkPayload op2;
    CHECK(tp::parse_ok_payload(ok_with_peak.payload, &op2));
    CHECK(op2.position == 34 && op2.peak_device_bytes == peak);
    // 旧 4 字节 OK 兼容（peak=0）
    tp::OkPayload legacy;
    CHECK(tp::parse_ok_payload({4, 0, 0, 0}, &legacy));
    CHECK(legacy.position == 4 && legacy.peak_device_bytes == 0);
    // 长度不对的 OK 被拒绝
    tp::OkPayload bad;
    std::string err;
    CHECK(!tp::parse_ok_payload({1, 2, 3}, &bad, &err));
    CHECK(!tp::parse_ok_payload(std::vector<std::uint8_t>(8, 0), &bad, &err));
    // ERR 码与消息
    const auto ef = tp::make_err_frame(Error::Code::Contract, "position mismatch");
    tp::ErrPayload ep;
    CHECK(tp::parse_err_payload(ef.payload, &ep, &err));
    CHECK(ep.code == tp::error_code_to_wire(Error::Code::Contract));
    CHECK(ep.message == "position mismatch");
    CHECK(tp::error_code_from_wire(ep.code) == Error::Code::Contract);
    // 未知线缆码回落 Internal
    CHECK(tp::error_code_from_wire(9999u) == Error::Code::Internal);
    // READY
    tp::ReadyPayload rp;
    CHECK(tp::parse_ready_payload(tp::make_ready_frame(2, 5).payload, &rp));
    CHECK(rp.rank == 2 && rp.position == 5);
  }
  // 损坏帧拒绝
  {
    const auto good = tp::encode_frame(tp::make_ok_frame(1));
    tp::Frame out;
    std::string err;
    // 短于头
    CHECK(!tp::decode_frame(good.data(), 5, &out, &err));
    // 坏 magic
    auto bad = good;
    bad[0] ^= 0xff;
    CHECK(!tp::decode_frame(bad.data(), bad.size(), &out, &err));
    // 坏 version
    bad = good;
    bad[4] = 9;
    CHECK(!tp::decode_frame(bad.data(), bad.size(), &out, &err));
    // 未知 type
    bad = good;
    bad[6] = 99;
    CHECK(!tp::decode_frame(bad.data(), bad.size(), &out, &err));
    // reserved 非 0
    bad = good;
    bad[7] = 1;
    CHECK(!tp::decode_frame(bad.data(), bad.size(), &out, &err));
    // 长度不匹配（截断）
    CHECK(!tp::decode_frame(good.data(), good.size() - 1, &out, &err));
    // 尾随字节
    bad = good;
    bad.push_back(0);
    CHECK(!tp::decode_frame(bad.data(), bad.size(), &out, &err));
    // 超大 payload_len 头
    std::vector<std::uint8_t> huge(tp::kFrameHeaderBytes, 0);
    huge[0] = 0x30;
    huge[1] = 0x31;
    huge[2] = 0x54;
    huge[3] = 0x50;
    huge[4] = 1;
    huge[6] = static_cast<std::uint8_t>(tp::FrameType::kReset);
    const std::uint32_t too_big = static_cast<std::uint32_t>(tp::kMaxFramePayload + 1);
    huge[8] = static_cast<std::uint8_t>(too_big & 0xffu);
    huge[9] = static_cast<std::uint8_t>((too_big >> 8) & 0xffu);
    huge[10] = static_cast<std::uint8_t>((too_big >> 16) & 0xffu);
    huge[11] = static_cast<std::uint8_t>((too_big >> 24) & 0xffu);
    CHECK(!tp::decode_frame(huge.data(), huge.size(), &out, &err));
    // STEP 负载截断 / token 数超限
    auto step_frame = tp::make_step_frame(0, {1, 2});
    step_frame.payload.pop_back();
    tp::StepPayload sp;
    CHECK(!tp::parse_step_payload(step_frame.payload, &sp, &err));
    std::vector<std::uint8_t> bad_step(8, 0);
    const std::uint32_t huge_tokens = 0x7fffffffu;
    bad_step[4] = static_cast<std::uint8_t>(huge_tokens & 0xffu);
    bad_step[5] = static_cast<std::uint8_t>((huge_tokens >> 8) & 0xffu);
    bad_step[6] = static_cast<std::uint8_t>((huge_tokens >> 16) & 0xffu);
    bad_step[7] = static_cast<std::uint8_t>((huge_tokens >> 24) & 0xffu);
    CHECK(!tp::parse_step_payload(bad_step, &sp, &err));
  }
}

// ---------------------------------------------------------------------------
// 2) socketpair 帧 I/O
// ---------------------------------------------------------------------------
void test_frame_io() {
  // 正常收发
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    std::string err;
    CHECK(tp::write_frame_fd(sv[0], tp::make_step_frame(3, {5, 6}), &err) == tp::FrameIo::kOk);
    tp::Frame f;
    CHECK(tp::read_frame_fd(sv[1], &f, &err) == tp::FrameIo::kOk);
    CHECK(f.type == tp::FrameType::kStep);
    tp::StepPayload sp;
    CHECK(tp::parse_step_payload(f.payload, &sp));
    CHECK(sp.start_pos == 3 && sp.tokens.size() == 2 && sp.tokens[0] == 5);
    // EOF
    ::close(sv[0]);
    err.clear();
    CHECK(tp::read_frame_fd(sv[1], &f, &err) == tp::FrameIo::kEof);
    ::close(sv[1]);
  }
  // 截断帧 -> kError
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    const std::uint8_t partial[5] = {0x30, 0x31, 0x54, 0x50, 1};
    CHECK(::send(sv[0], partial, sizeof(partial), 0) == static_cast<ssize_t>(sizeof(partial)));
    ::shutdown(sv[0], SHUT_WR);
    tp::Frame f;
    std::string err;
    CHECK(tp::read_frame_fd(sv[1], &f, &err) == tp::FrameIo::kError);
    CHECK(!err.empty());
    ::close(sv[0]);
    ::close(sv[1]);
  }
  // 超时读 -> kError("timeout")
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    tp::Frame f;
    std::string err;
    CHECK(tp::read_frame_fd_timeout(sv[1], &f, 50, &err) == tp::FrameIo::kError);
    CHECK(err == "timeout");
    ::close(sv[0]);
    ::close(sv[1]);
  }
}

// ---------------------------------------------------------------------------
// 3) run_worker_loop
// ---------------------------------------------------------------------------
void test_worker_loop() {
  // 正常循环：RESET / STEP / SHUTDOWN
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    std::uint32_t pos = 77;
    std::uint64_t peak = 0;
    tp::WorkerOps ops;
    ops.reset = [&]() -> std::uint32_t {
      pos = 0;
      peak = 111;
      return pos;
    };
    ops.step = [&](std::uint32_t start_pos, const std::vector<int>& tokens) -> std::uint32_t {
      if (start_pos != pos) throw Error(Error::Code::Contract, "pos mismatch");
      pos += static_cast<std::uint32_t>(tokens.size());
      peak += 1000;
      return pos;
    };
    ops.peak_device_bytes = [&]() -> std::uint64_t { return peak; };
    int rc = -1;
    std::thread th([&]() { rc = tp::run_worker_loop(sv[1], ops); });

    tp::Frame reply;
    std::string err;
    CHECK(tp::write_frame_fd(sv[0], tp::make_simple_frame(tp::FrameType::kReset)) ==
          tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    tp::OkPayload op;
    CHECK(reply.type == tp::FrameType::kOk && tp::parse_ok_payload(reply.payload, &op));
    CHECK(op.position == 0);
    CHECK(op.peak_device_bytes == 111);
    CHECK(tp::write_frame_fd(sv[0], tp::make_step_frame(0, {1, 2, 3})) == tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    CHECK(reply.type == tp::FrameType::kOk && tp::parse_ok_payload(reply.payload, &op));
    CHECK(op.position == 3);
    CHECK(op.peak_device_bytes == 1111);
    CHECK(tp::write_frame_fd(sv[0], tp::make_simple_frame(tp::FrameType::kShutdown)) ==
          tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    CHECK(reply.type == tp::FrameType::kOk && tp::parse_ok_payload(reply.payload, &op));
    CHECK(op.position == 3);
    CHECK(op.peak_device_bytes == 1111);
    th.join();
    CHECK(rc == 0);
    ::close(sv[0]);
    ::close(sv[1]);
  }
  // 未安装 peak_device_bytes 回调时 OK 报 0
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    tp::WorkerOps ops;
    ops.reset = []() -> std::uint32_t { return 0; };
    ops.step = [](std::uint32_t, const std::vector<int>&) -> std::uint32_t { return 1; };
    int rc = -1;
    std::thread th([&]() { rc = tp::run_worker_loop(sv[1], ops); });
    tp::Frame reply;
    std::string err;
    CHECK(tp::write_frame_fd(sv[0], tp::make_simple_frame(tp::FrameType::kReset)) ==
          tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    tp::OkPayload op;
    CHECK(reply.type == tp::FrameType::kOk && tp::parse_ok_payload(reply.payload, &op));
    CHECK(op.position == 0 && op.peak_device_bytes == 0);
    CHECK(tp::write_frame_fd(sv[0], tp::make_simple_frame(tp::FrameType::kShutdown)) ==
          tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    th.join();
    CHECK(rc == 0);
    ::close(sv[0]);
    ::close(sv[1]);
  }
  // ops 抛 Error -> ERR 帧（原错误码与消息），返回 1
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    tp::WorkerOps ops;
    ops.reset = []() -> std::uint32_t { return 0; };
    ops.step = [](std::uint32_t, const std::vector<int>&) -> std::uint32_t {
      throw Error(Error::Code::Capacity, "fake out of memory");
    };
    int rc = -1;
    std::thread th([&]() { rc = tp::run_worker_loop(sv[1], ops); });
    tp::Frame reply;
    std::string err;
    CHECK(tp::write_frame_fd(sv[0], tp::make_step_frame(0, {1})) == tp::FrameIo::kOk);
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    CHECK(reply.type == tp::FrameType::kErr);
    tp::ErrPayload ep;
    CHECK(tp::parse_err_payload(reply.payload, &ep));
    CHECK(ep.code == tp::error_code_to_wire(Error::Code::Capacity));
    CHECK(ep.message.find("fake out of memory") != std::string::npos);
    th.join();
    CHECK(rc == 1);
    ::close(sv[0]);
    ::close(sv[1]);
  }
  // 坏 STEP 帧 -> ERR InvalidArgument + 返回 1
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    tp::WorkerOps ops;
    ops.reset = []() -> std::uint32_t { return 0; };
    ops.step = [](std::uint32_t, const std::vector<int>&) -> std::uint32_t { return 0; };
    int rc = -1;
    std::thread th([&]() { rc = tp::run_worker_loop(sv[1], ops); });
    tp::Frame bad;
    bad.type = tp::FrameType::kStep;
    bad.payload = {1, 2, 3};  // 太短
    CHECK(tp::write_frame_fd(sv[0], bad) == tp::FrameIo::kOk);
    tp::Frame reply;
    std::string err;
    CHECK(tp::read_frame_fd(sv[0], &reply, &err) == tp::FrameIo::kOk);
    tp::ErrPayload ep;
    CHECK(reply.type == tp::FrameType::kErr && tp::parse_err_payload(reply.payload, &ep));
    CHECK(tp::error_code_from_wire(ep.code) == Error::Code::InvalidArgument);
    th.join();
    CHECK(rc == 1);
    ::close(sv[0]);
    ::close(sv[1]);
  }
  // 对端 EOF -> 正常退出 0
  {
    int sv[2] = {-1, -1};
    CHECK(make_socketpair(sv) == 0);
    tp::WorkerOps ops;
    ops.reset = []() -> std::uint32_t { return 0; };
    ops.step = [](std::uint32_t, const std::vector<int>&) -> std::uint32_t { return 0; };
    int rc = -1;
    std::thread th([&]() { rc = tp::run_worker_loop(sv[1], ops); });
    ::close(sv[0]);
    th.join();
    CHECK(rc == 0);
    ::close(sv[1]);
  }
}

// ---------------------------------------------------------------------------
// 4) TpWorkerGroup（fork fake workers）
// ---------------------------------------------------------------------------
bool pid_gone(pid_t pid) {
  errno = 0;
  const int rc = ::kill(pid, 0);
  return rc == -1 && errno == ESRCH;
}

void test_worker_group_ok() {
  auto child = [](std::uint32_t rank, int fd) -> int {
    if (!tp::send_ready_frame(fd, rank, 0)) return 1;
    std::uint32_t pos = 0;
    std::uint64_t peak = 1000ull * rank;
    tp::WorkerOps ops;
    ops.reset = [&]() -> std::uint32_t {
      pos = 0;
      return pos;
    };
    ops.step = [&](std::uint32_t start_pos, const std::vector<int>& tokens) -> std::uint32_t {
      if (start_pos != pos) {
        throw Error(Error::Code::Contract, "fake position mismatch");
      }
      pos += static_cast<std::uint32_t>(tokens.size());
      peak += 7ull;
      return pos;
    };
    ops.peak_device_bytes = [&]() -> std::uint64_t { return peak; };
    return tp::run_worker_loop(fd, ops);
  };
  auto group = tp::TpWorkerGroup::spawn(3, child);
  CHECK(group->n_ranks() == 3);
  CHECK(group->n_workers() == 2);
  const std::vector<pid_t> pids = group->pids();
  CHECK(pids.size() == 2);
  CHECK(!group->all_reaped());
  group->wait_ready();
  const auto r = group->reset_all();
  CHECK(r.size() == 2 && r[0] == 0 && r[1] == 0);
  CHECK(group->last_ok_peaks() == std::vector<std::uint64_t>({1000, 2000}));
  CHECK(group->worker_peak_bytes_sum() == 3000);
  const auto positions = group->step_all({1, 2, 3}, 0);
  CHECK(positions.size() == 2 && positions[0] == 3 && positions[1] == 3);
  CHECK(group->last_ok_peaks() == std::vector<std::uint64_t>({1007, 2007}));
  CHECK(group->worker_peak_bytes_sum() == 3014);
  const auto positions2 = group->step_all({4}, 3);
  CHECK(positions2.size() == 2 && positions2[0] == 4 && positions2[1] == 4);
  // reset 后重新从 0 开始
  const auto r2 = group->reset_all();
  CHECK(r2.size() == 2 && r2[0] == 0 && r2[1] == 0);

  std::vector<int> statuses;
  CHECK(group->shutdown(&statuses));
  CHECK(group->all_reaped());
  CHECK(statuses.size() == 2);
  for (int st : statuses) {
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }
  for (pid_t pid : pids) CHECK(pid_gone(pid));
  group.reset();
  for (pid_t pid : pids) CHECK(pid_gone(pid));
}

void test_worker_group_error() {
  // worker STEP 抛 Error -> 父进程收到 Error{Parallel} 且组被回收
  auto child = [](std::uint32_t rank, int fd) -> int {
    if (!tp::send_ready_frame(fd, rank, 0)) return 1;
    std::uint32_t pos = 0;
    tp::WorkerOps ops;
    ops.reset = [&]() -> std::uint32_t {
      pos = 0;
      return pos;
    };
    ops.step = [&](std::uint32_t start_pos, const std::vector<int>& tokens) -> std::uint32_t {
      if (start_pos != pos) throw Error(Error::Code::Contract, "fake position mismatch");
      for (int t : tokens) {
        if (t == -1) throw Error(Error::Code::InvalidArgument, "fake bad token");
      }
      pos += static_cast<std::uint32_t>(tokens.size());
      return pos;
    };
    return tp::run_worker_loop(fd, ops);
  };
  {
    auto group = tp::TpWorkerGroup::spawn(2, child);
    const std::vector<pid_t> pids = group->pids();
    group->wait_ready();
    CHECK(group->step_all({1, 2}, 0)[0] == 2);
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->step_all({-1}, 2); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("worker rank 1") != std::string::npos);
    CHECK(msg.find("fake bad token") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // 本地 position 不一致（start_pos != pos）由 worker 报 Contract，父进程包成 Parallel
  {
    auto group = tp::TpWorkerGroup::spawn(2, child);
    const std::vector<pid_t> pids = group->pids();
    group->wait_ready();
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->step_all({1}, 5); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("Contract") != std::string::npos);
    CHECK(msg.find("fake position mismatch") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // 启动阶段抛错（READY 前）-> wait_ready 抛 Parallel，消息含原始错误；子进程被回收
  {
    auto bad_start = [](std::uint32_t, int) -> int {
      throw Error(Error::Code::Unsupported, "fake no device");
    };
    auto group = tp::TpWorkerGroup::spawn(2, bad_start);
    const std::vector<pid_t> pids = group->pids();
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->wait_ready(); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("failed during startup") != std::string::npos);
    CHECK(msg.find("Unsupported") != std::string::npos);
    CHECK(msg.find("fake no device") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // worker 未 READY 就退出 -> wait_ready 抛 Parallel（EOF），回收无僵尸
  {
    auto abrupt = [](std::uint32_t, int) -> int {
      ::_exit(7);
      return 1;
    };
    auto group = tp::TpWorkerGroup::spawn(2, abrupt);
    const std::vector<pid_t> pids = group->pids();
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->wait_ready(); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("exited before READY") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // 析构时未 shutdown -> terminate 回收，无僵尸
  {
    auto ok_child = [](std::uint32_t rank, int fd) -> int {
      if (!tp::send_ready_frame(fd, rank, 0)) return 1;
      tp::WorkerOps ops;
      ops.reset = []() -> std::uint32_t { return 0; };
      ops.step = [](std::uint32_t, const std::vector<int>&) -> std::uint32_t { return 0; };
      return tp::run_worker_loop(fd, ops);
    };
    std::vector<pid_t> pids;
    {
      auto group = tp::TpWorkerGroup::spawn(2, ok_child);
      pids = group->pids();
      group->wait_ready();
      // 不调 shutdown，直接离开作用域
    }
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
}

// ---------------------------------------------------------------------------
// 5) Engine::create 拓扑校验（无 GPU：全部在 GPU 初始化前失败）
// ---------------------------------------------------------------------------
void test_topology_rejection() {
  pt10::test::SyntheticTokenizer tok;
  EngineConfig cfg;
  cfg.model_path = "synthetic:moe";

  auto expect_create = [&](const std::string& spec, TopologyHandle* out_handle = nullptr) {
    (void)out_handle;
    TopologyHandle th;
    th.spec = spec;
    return expect_error_code([&]() { (void)Engine::create(cfg, th, tok); });
  };

  // 保持 4 个可见设备，避免环境变量影响 tp4 的解析检查
  ::setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3", 1);

  // pp != 1 -> Unsupported
  {
    std::string msg;
    TopologyHandle th;
    th.spec = "2tp2pp";
    const Error::Code code =
        expect_error_code([&]() { (void)Engine::create(cfg, th, tok); }, &msg);
    CHECK(code == Error::Code::Unsupported);
    CHECK(msg.find("pp != 1") != std::string::npos);
  }
  {
    std::string msg;
    TopologyHandle th;
    th.spec = "pp2";
    const Error::Code code =
        expect_error_code([&]() { (void)Engine::create(cfg, th, tok); }, &msg);
    CHECK(code == Error::Code::Unsupported);
  }
  // 非 tp2/tp4 拒绝
  CHECK(expect_create("tp1") == Error::Code::Unsupported);
  CHECK(expect_create("tp3") == Error::Code::Unsupported);
  CHECK(expect_create("tp8") == Error::Code::Unsupported);
  // 语法错误 -> InvalidArgument
  CHECK(expect_create("bogus") == Error::Code::InvalidArgument);
  // 可见设备数不足 -> InvalidArgument（parse_topology 检查）
  {
    ::setenv("CUDA_VISIBLE_DEVICES", "0,1", 1);
    CHECK(expect_create("tp4") == Error::Code::InvalidArgument);
    ::setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3", 1);
  }
  // 合成路径不支持 TP -> Unsupported
  {
    std::string msg;
    TopologyHandle th;
    th.spec = "tp2";
    const Error::Code code =
        expect_error_code([&]() { (void)Engine::create(cfg, th, tok); }, &msg);
    CHECK(code == Error::Code::Unsupported);
    CHECK(msg.find("real bundle") != std::string::npos);
  }
  // 空 spec 保持现有单进程路径
  {
    TopologyHandle th;
    auto eng = Engine::create(cfg, th, tok);
    CHECK(eng != nullptr);
    CHECK(eng->info().topology == "cpu-reference");
  }
  // 真实路径 + 非空 topology 但 bundle 缺失：在 fork 之前报 Io（不会创建子进程/GPU context）
  {
    EngineConfig missing_cfg;
    missing_cfg.model_path = "models/definitely_missing_bundle.gguf";
    TopologyHandle th;
    th.spec = "tp2";
    std::string msg;
    const Error::Code code =
        expect_error_code([&]() { (void)Engine::create(missing_cfg, th, tok); }, &msg);
    CHECK(code == Error::Code::Io);
    CHECK(msg.find("model path not found") != std::string::npos);
  }
}

void test_worker_group_early_exit() {
  // (a) worker 在 RESET 后退出：下一次 STEP 发送前健康检查报 Parallel + exit code
  {
    auto child = [](std::uint32_t rank, int fd) -> int {
      if (!tp::send_ready_frame(fd, rank, 0)) return 1;
      tp::Frame frame;
      std::string err;
      if (tp::read_frame_fd(fd, &frame, &err) != tp::FrameIo::kOk) return 1;
      if (frame.type != tp::FrameType::kReset) return 1;
      if (tp::write_frame_fd(fd, tp::make_ok_frame(0)) != tp::FrameIo::kOk) return 1;
      return 4;  // run_worker_loop 等价退出，exit code 4
    };
    auto group = tp::TpWorkerGroup::spawn(2, child);
    const std::vector<pid_t> pids = group->pids();
    group->wait_ready();
    CHECK(group->reset_all()[0] == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->step_all({1, 2}, 0); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("exited before STEP") != std::string::npos);
    CHECK(msg.find("exit code 4") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // (b) worker 收到 STEP 后不回包直接退出：wait_step_replies 报 EOF + exit code
  {
    auto child = [](std::uint32_t rank, int fd) -> int {
      if (!tp::send_ready_frame(fd, rank, 0)) return 1;
      tp::Frame frame;
      std::string err;
      if (tp::read_frame_fd(fd, &frame, &err) != tp::FrameIo::kOk) return 1;
      ::_exit(3);  // 不回复 STEP
      return 1;
    };
    auto group = tp::TpWorkerGroup::spawn(2, child);
    const std::vector<pid_t> pids = group->pids();
    group->wait_ready();
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->step_all({1}, 0); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("failed to read STEP reply") != std::string::npos);
    CHECK(msg.find("EOF") != std::string::npos);
    CHECK(msg.find("exit code 3") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
  // (c) worker 回 OK 后立即退出：STEP 收尾健康检查报 Parallel + exit code
  {
    auto child = [](std::uint32_t rank, int fd) -> int {
      if (!tp::send_ready_frame(fd, rank, 0)) return 1;
      tp::Frame frame;
      std::string err;
      if (tp::read_frame_fd(fd, &frame, &err) != tp::FrameIo::kOk) return 1;
      if (tp::write_frame_fd(fd, tp::make_ok_frame(1, 42)) != tp::FrameIo::kOk) return 1;
      return 5;  // 回 OK 后退出
    };
    auto group = tp::TpWorkerGroup::spawn(2, child);
    const std::vector<pid_t> pids = group->pids();
    group->wait_ready();
    group->send_step({1}, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::string msg;
    const Error::Code code = expect_error_code([&]() { group->wait_step_replies(); }, &msg);
    CHECK(code == Error::Code::Parallel);
    CHECK(msg.find("exited after STEP") != std::string::npos);
    CHECK(msg.find("exit code 5") != std::string::npos);
    CHECK(group->all_reaped());
    for (pid_t pid : pids) CHECK(pid_gone(pid));
  }
}

void test_device_preflight_unset_cvd() {
  std::string old_cvd;
  bool had_cvd = false;
  if (const char* v = std::getenv("CUDA_VISIBLE_DEVICES")) {
    had_cvd = true;
    old_cvd = v;
  }
  std::string old_dir;
  bool had_dir = false;
  if (const char* v = std::getenv("PT10_ENGINE_DEV_DIR")) {
    had_dir = true;
    old_dir = v;
  }
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("pt10-engine-devdir-" + std::to_string(static_cast<long>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  for (const char* name : {"nvidia0", "nvidia1"}) {
    std::FILE* f = std::fopen((dir / name).string().c_str(), "w");
    if (f) std::fclose(f);
  }
  ::unsetenv("CUDA_VISIBLE_DEVICES");
  ::setenv("PT10_ENGINE_DEV_DIR", dir.string().c_str(), 1);

  pt10::test::SyntheticTokenizer tok;
  EngineConfig cfg;
  cfg.model_path = "synthetic:moe";
  auto expect_spec = [&](const std::string& spec, std::string* msg) {
    TopologyHandle th;
    th.spec = spec;
    return expect_error_code([&]() { (void)Engine::create(cfg, th, tok); }, msg);
  };
  // 只有 2 个 /dev/nvidiaN 节点：tp4 在 fork/构造前被拒（InvalidArgument）
  {
    std::string msg;
    const Error::Code code = expect_spec("tp4", &msg);
    CHECK(code == Error::Code::InvalidArgument);
    CHECK(msg.find("only 2 visible") != std::string::npos);
  }
  // tp2 通过设备预检，随后在合成路径报 Unsupported（证明预检不误拒）
  {
    std::string msg;
    const Error::Code code = expect_spec("tp2", &msg);
    CHECK(code == Error::Code::Unsupported);
  }
  // 显式设备下标越界/重复也被预检拒绝
  CHECK(expect_spec("tp2:dev=0,2", nullptr) == Error::Code::InvalidArgument);
  CHECK(expect_spec("tp2:dev=0,0", nullptr) == Error::Code::InvalidArgument);
  // 只剩 1 个节点时 tp2 也被拒
  std::filesystem::remove(dir / "nvidia1", ec);
  {
    std::string msg;
    const Error::Code code = expect_spec("tp2", &msg);
    CHECK(code == Error::Code::InvalidArgument);
    CHECK(msg.find("only 1 visible") != std::string::npos);
  }
  std::filesystem::remove_all(dir, ec);
  if (had_cvd) ::setenv("CUDA_VISIBLE_DEVICES", old_cvd.c_str(), 1);
  else ::unsetenv("CUDA_VISIBLE_DEVICES");
  if (had_dir) ::setenv("PT10_ENGINE_DEV_DIR", old_dir.c_str(), 1);
  else ::unsetenv("PT10_ENGINE_DEV_DIR");
}

}  // namespace

int main() {
  ::signal(SIGPIPE, SIG_IGN);
  setvbuf(stdout, nullptr, _IOLBF, 0);
  test_frame_codec();
  test_frame_io();
  test_worker_loop();
  test_worker_group_ok();
  test_worker_group_error();
  test_worker_group_early_exit();
  test_topology_rejection();
  test_device_preflight_unset_cvd();
  std::printf("pt10_test_engine_tp: %d passed, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
