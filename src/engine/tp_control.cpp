// SPDX-License-Identifier: Apache-2.0
// TP 控制面实现（见 tp_control.hpp）。
#include "tp_control.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <thread>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace pt10::engine::tp {
namespace {

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

std::string describe_status(int status) {
  if (WIFEXITED(status)) return "exit code " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status)) return "killed by signal " + std::to_string(WTERMSIG(status));
  return "status " + std::to_string(status);
}

int send_ok(int fd, std::uint32_t position, std::uint64_t peak_device_bytes) {
  return write_frame_fd(fd, make_ok_frame(position, peak_device_bytes)) == FrameIo::kOk ? 0 : 1;
}

int send_err(int fd, Error::Code code, const std::string& message) {
  (void)write_frame_fd(fd, make_err_frame(code, message));
  return 1;
}

}  // namespace

int run_worker_loop(int ctrl_fd, WorkerOps& ops) {
  std::uint32_t last_pos = 0;
  auto current_peak = [&ops]() -> std::uint64_t {
    if (!ops.peak_device_bytes) return 0;
    try {
      return ops.peak_device_bytes();
    } catch (...) {
      return 0;
    }
  };
  for (;;) {
    Frame frame;
    std::string err;
    const FrameIo io = read_frame_fd(ctrl_fd, &frame, &err);
    if (io == FrameIo::kEof) return 0;
    if (io != FrameIo::kOk) return 1;

    switch (frame.type) {
      case FrameType::kReset: {
        try {
          const std::uint32_t pos = ops.reset ? ops.reset() : last_pos;
          last_pos = pos;
          if (send_ok(ctrl_fd, pos, current_peak()) != 0) return 1;
        } catch (const Error& e) {
          return send_err(ctrl_fd, e.code(), e.what());
        } catch (const std::exception& e) {
          return send_err(ctrl_fd, Error::Code::Internal, e.what());
        } catch (...) {
          return send_err(ctrl_fd, Error::Code::Internal, "unknown worker error");
        }
        break;
      }
      case FrameType::kStep:
      case FrameType::kMtpPrefill:
      case FrameType::kMtpStep:
      case FrameType::kDecodeBatch:
      case FrameType::kMtpBatchStep: {
        StepPayload sp;
        std::string perr;
        if (!parse_step_payload(frame.payload, &sp, &perr)) {
          return send_err(ctrl_fd, Error::Code::InvalidArgument, "bad STEP frame: " + perr);
        }
        try {
          auto& fn = frame.type == FrameType::kMtpPrefill
                         ? ops.mtp_prefill
                         : (frame.type == FrameType::kMtpStep
                                ? ops.mtp_step
                                : (frame.type == FrameType::kDecodeBatch
                                       ? ops.decode_batch
                                       : (frame.type == FrameType::kMtpBatchStep
                                              ? ops.mtp_batch_step
                                              : ops.step)));
          if (!fn) {
            throw Error(Error::Code::Internal,
                        std::string("tp worker: no handler installed for ") +
                            frame_type_name(frame.type));
          }
          const std::uint32_t pos = fn(sp.start_pos, sp.tokens);
          last_pos = pos;
          if (send_ok(ctrl_fd, pos, current_peak()) != 0) return 1;
        } catch (const Error& e) {
          return send_err(ctrl_fd, e.code(), e.what());
        } catch (const std::exception& e) {
          return send_err(ctrl_fd, Error::Code::Internal, e.what());
        } catch (...) {
          return send_err(ctrl_fd, Error::Code::Internal, "unknown worker error");
        }
        break;
      }
      case FrameType::kSelectSlot:
      case FrameType::kPrefixSave:
      case FrameType::kPrefixRestore: {
        StepPayload sp;
        std::string perr;
        if (!parse_step_payload(frame.payload, &sp, &perr)) {
          return send_err(ctrl_fd, Error::Code::InvalidArgument,
                          "bad slot/prefix frame: " + perr);
        }
        try {
          auto& fn = frame.type == FrameType::kSelectSlot
                         ? ops.select_slot
                         : (frame.type == FrameType::kPrefixSave ? ops.prefix_save
                                                                 : ops.prefix_restore);
          const std::uint32_t pos = fn ? fn(sp.start_pos) : last_pos;
          last_pos = pos;
          if (send_ok(ctrl_fd, pos, current_peak()) != 0) return 1;
        } catch (const Error& e) {
          return send_err(ctrl_fd, e.code(), e.what());
        } catch (const std::exception& e) {
          return send_err(ctrl_fd, Error::Code::Internal, e.what());
        } catch (...) {
          return send_err(ctrl_fd, Error::Code::Internal, "unknown worker error");
        }
        break;
      }
      case FrameType::kShutdown: {
        (void)write_frame_fd(ctrl_fd, make_ok_frame(last_pos, current_peak()));
        return 0;
      }
      default: {
        const std::string msg =
            std::string("unexpected frame type ") +
            std::to_string(static_cast<unsigned>(frame.type)) + " (" +
            frame_type_name(frame.type) + ")";
        return send_err(ctrl_fd, Error::Code::InvalidArgument, msg);
      }
    }
  }
}

bool send_ready_frame(int ctrl_fd, std::uint32_t rank, std::uint32_t position, std::string* error) {
  const FrameIo io = write_frame_fd(ctrl_fd, make_ready_frame(rank, position), error);
  return io == FrameIo::kOk;
}

std::unique_ptr<TpWorkerGroup> TpWorkerGroup::spawn(std::uint32_t n_ranks,
                                                    const ChildMain& child_main) {
  if (n_ranks == 0) {
    throw Error(Error::Code::InvalidArgument, "tp: n_ranks must be >= 1");
  }
  std::unique_ptr<TpWorkerGroup> group(new TpWorkerGroup());
  group->n_ranks_ = n_ranks;
  if (n_ranks == 1) return group;
  const std::uint32_t n_workers = n_ranks - 1;

  std::vector<std::pair<int, int>> pairs(n_workers, {-1, -1});
  for (std::uint32_t i = 0; i < n_workers; ++i) {
    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) {
      const std::string why = std::strerror(errno);
      for (auto& p : pairs) {
        if (p.first >= 0) ::close(p.first);
        if (p.second >= 0) ::close(p.second);
      }
      throw Error(Error::Code::Internal, "tp: socketpair failed", why);
    }
    pairs[i] = {sv[0], sv[1]};
  }

  const pid_t parent_pid = ::getpid();
  group->pids_.clear();
  for (std::uint32_t i = 0; i < n_workers; ++i) {
    const std::uint32_t rank = i + 1;
    const pid_t pid = ::fork();
    if (pid < 0) {
      const std::string why = std::strerror(errno);
      for (auto& p : pairs) {
        if (p.first >= 0) ::close(p.first);
        if (p.second >= 0) ::close(p.second);
      }
      group->close_fds();
      group->reap_with_escalation(200, true);
      throw Error(Error::Code::Internal, "tp: fork failed", why);
    }
    if (pid == 0) {
      // 子进程：父进程死亡时自动收信号，避免孤儿继续占用显存。
      (void)::prctl(PR_SET_PDEATHSIG, SIGKILL);
      if (::getppid() != parent_pid) ::_exit(127);
      for (std::uint32_t j = 0; j < n_workers; ++j) {
        if (j == i) {
          if (pairs[j].first >= 0) ::close(pairs[j].first);
          // 保留 pairs[j].second 作为本进程的控制 fd。
        } else {
          if (pairs[j].first >= 0) ::close(pairs[j].first);
          if (pairs[j].second >= 0) ::close(pairs[j].second);
        }
      }
      const int own_fd = pairs[i].second;
      int rc = 1;
      try {
        rc = child_main ? child_main(rank, own_fd) : 1;
      } catch (const Error& e) {
        (void)write_frame_fd(own_fd, make_err_frame(e.code(), e.what()));
        rc = 1;
      } catch (const std::exception& e) {
        (void)write_frame_fd(own_fd, make_err_frame(Error::Code::Internal, e.what()));
        rc = 1;
      } catch (...) {
        (void)write_frame_fd(own_fd, make_err_frame(Error::Code::Internal, "unknown worker error"));
        rc = 1;
      }
      if (own_fd >= 0) ::close(own_fd);
      ::_exit(rc & 0xff);
    }
    // 父进程：记录 worker，关闭本 worker 的 child 端。其他已创建的 child 端留到循环后关闭。
    group->channels_.push_back(Channel{rank, pairs[i].first, pid, false, 0});
    group->pids_.push_back(pid);
    pairs[i].first = -1;
    if (pairs[i].second >= 0) {
      ::close(pairs[i].second);
      pairs[i].second = -1;
    }
  }
  return group;
}

TpWorkerGroup::~TpWorkerGroup() {
  if (!reaped_) {
    (void)terminate(nullptr);
  }
}

bool TpWorkerGroup::all_reaped() const noexcept {
  if (channels_.empty()) return true;
  if (!reaped_) return false;
  for (const auto& c : channels_) {
    if (!c.reaped) return false;
  }
  return true;
}

void TpWorkerGroup::close_fds() {
  for (auto& c : channels_) {
    if (c.fd >= 0) {
      ::close(c.fd);
      c.fd = -1;
    }
  }
}

bool TpWorkerGroup::reap_with_escalation(int grace_ms, bool sigterm_first) {
  if (reaped_) return true;
  auto poll_once = [&]() -> bool {
    bool any_alive = false;
    for (auto& c : channels_) {
      if (c.reaped || c.pid <= 0) continue;
      int status = 0;
      const pid_t r = ::waitpid(c.pid, &status, WNOHANG);
      if (r == c.pid) {
        c.reaped = true;
        c.status = status;
      } else if (r == 0) {
        any_alive = true;
      } else {
        // ECHILD 等：进程已被回收（或不是我们的子进程），视为已结束。
        c.reaped = true;
        c.status = 0;
      }
    }
    return any_alive;
  };
  if (sigterm_first) {
    for (auto& c : channels_) {
      if (!c.reaped && c.pid > 0) (void)::kill(c.pid, SIGTERM);
    }
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(grace_ms);
  while (poll_once()) {
    if (std::chrono::steady_clock::now() >= deadline) break;
    sleep_ms(10);
  }
  // 仍未退出的进程：先 SIGTERM 再给 500 ms，最后 SIGKILL + 阻塞 waitpid。
  bool remaining = false;
  for (const auto& c : channels_) {
    if (!c.reaped && c.pid > 0) remaining = true;
  }
  if (remaining) {
    for (auto& c : channels_) {
      if (!c.reaped && c.pid > 0) (void)::kill(c.pid, SIGTERM);
    }
    const auto term_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (poll_once()) {
      if (std::chrono::steady_clock::now() >= term_deadline) break;
      sleep_ms(10);
    }
  }
  for (auto& c : channels_) {
    if (c.reaped || c.pid <= 0) continue;
    (void)::kill(c.pid, SIGKILL);
    for (;;) {
      int status = 0;
      const pid_t r = ::waitpid(c.pid, &status, 0);
      if (r < 0 && errno == EINTR) continue;
      if (r == c.pid) {
        c.reaped = true;
        c.status = status;
      } else {
        c.reaped = true;
        c.status = 0;
      }
      break;
    }
  }
  bool all_reaped = true;
  for (const auto& c : channels_) {
    if (!c.reaped) all_reaped = false;
  }
  reaped_ = all_reaped;
  return all_reaped;
}

void TpWorkerGroup::fail(const std::string& message, const std::string& detail) {
  std::vector<int> statuses;
  (void)terminate(&statuses);
  if (detail.empty()) {
    throw Error(Error::Code::Parallel, message);
  }
  throw Error(Error::Code::Parallel, message, detail);
}

bool TpWorkerGroup::poll_worker_exit(Channel& c, std::string* detail) {
  if (c.reaped) {
    if (detail != nullptr) *detail = describe_status(c.status);
    return true;
  }
  if (c.pid <= 0) return false;
  int status = 0;
  const pid_t r = ::waitpid(c.pid, &status, WNOHANG);
  if (r == c.pid) {
    c.reaped = true;
    c.status = status;
    if (detail != nullptr) *detail = describe_status(status);
    return true;
  }
  if (r < 0 && errno == ECHILD) {
    c.reaped = true;
    c.status = 0;
    if (detail != nullptr) *detail = "already reaped (ECHILD)";
    return true;
  }
  return false;
}

std::string TpWorkerGroup::describe_worker_exit(Channel& c) {
  std::string detail;
  for (int i = 0; i < 10; ++i) {
    if (poll_worker_exit(c, &detail)) return detail;
    sleep_ms(10);
  }
  return std::string();
}

void TpWorkerGroup::check_workers_alive(const std::string& phase) {
  for (auto& c : channels_) {
    std::string detail;
    if (poll_worker_exit(c, &detail)) {
      fail("tp: worker rank " + std::to_string(c.rank) + " exited " + phase, detail);
    }
  }
}

std::vector<std::uint64_t> TpWorkerGroup::last_ok_peaks() const {
  std::vector<std::uint64_t> out;
  out.reserve(channels_.size());
  for (const auto& c : channels_) out.push_back(c.peak_device_bytes);
  return out;
}

std::uint64_t TpWorkerGroup::worker_peak_bytes_sum() const noexcept {
  std::uint64_t sum = 0;
  for (const auto& c : channels_) sum += c.peak_device_bytes;
  return sum;
}

void TpWorkerGroup::wait_ready() {
  for (auto& c : channels_) {
    Frame frame;
    std::string err;
    const FrameIo io = read_frame_fd(c.fd, &frame, &err);
    if (io == FrameIo::kEof) {
      const std::string detail = describe_worker_exit(c);
      fail("tp: worker rank " + std::to_string(c.rank) + " exited before READY",
           detail.empty() ? "EOF" : "EOF (" + detail + ")");
    }
    if (io != FrameIo::kOk) {
      fail("tp: failed to read READY from worker rank " + std::to_string(c.rank), err);
    }
    if (frame.type == FrameType::kErr) {
      ErrPayload ep;
      std::string perr;
      if (!parse_err_payload(frame.payload, &ep, &perr)) {
        fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed ERR", perr);
      }
      const Error::Code code = error_code_from_wire(ep.code);
      fail("tp: worker rank " + std::to_string(c.rank) + " failed during startup",
           std::string(error_code_name(code)) + ": " + ep.message);
    }
    if (frame.type != FrameType::kReady) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent unexpected frame before READY",
           frame_type_name(frame.type));
    }
    ReadyPayload rp;
    std::string perr;
    if (!parse_ready_payload(frame.payload, &rp, &perr)) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed READY", perr);
    }
    if (rp.rank != c.rank) {
      fail("tp: worker rank mismatch in READY",
           "expected " + std::to_string(c.rank) + ", got " + std::to_string(rp.rank));
    }
  }
}

std::vector<std::uint32_t> TpWorkerGroup::reset_all() {
  check_workers_alive("before RESET");
  const Frame frame = make_simple_frame(FrameType::kReset);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send RESET to worker rank " + std::to_string(c.rank), err);
    }
  }
  std::vector<std::uint32_t> positions;
  positions.reserve(channels_.size());
  for (auto& c : channels_) {
    Frame reply;
    std::string err;
    const FrameIo io = read_frame_fd(c.fd, &reply, &err);
    if (io != FrameIo::kOk) {
      const std::string detail = io == FrameIo::kEof ? describe_worker_exit(c) : std::string();
      fail("tp: failed to read RESET reply from worker rank " + std::to_string(c.rank),
           io == FrameIo::kEof ? (detail.empty() ? "EOF" : "EOF (" + detail + ")") : err);
    }
    if (reply.type == FrameType::kErr) {
      ErrPayload ep;
      std::string perr;
      if (!parse_err_payload(reply.payload, &ep, &perr)) {
        fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed ERR", perr);
      }
      const Error::Code code = error_code_from_wire(ep.code);
      fail("tp: worker rank " + std::to_string(c.rank) + " failed RESET",
           std::string(error_code_name(code)) + ": " + ep.message);
    }
    if (reply.type != FrameType::kOk) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent unexpected RESET reply",
           frame_type_name(reply.type));
    }
    OkPayload op;
    std::string perr;
    if (!parse_ok_payload(reply.payload, &op, &perr)) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed OK", perr);
    }
    c.peak_device_bytes = op.peak_device_bytes;
    positions.push_back(op.position);
  }
  return positions;
}

void TpWorkerGroup::send_step(const std::vector<int>& tokens, std::uint32_t start_pos) {
  check_workers_alive("before STEP");
  const Frame frame = make_step_frame(start_pos, tokens);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send STEP to worker rank " + std::to_string(c.rank), err);
    }
  }
}

void TpWorkerGroup::send_mtp_prefill(const std::vector<int>& tokens, std::uint32_t start_pos) {
  check_workers_alive("before MTP_PREFILL");
  const Frame frame = make_mtp_prefill_frame(start_pos, tokens);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send MTP_PREFILL to worker rank " + std::to_string(c.rank), err);
    }
  }
}

void TpWorkerGroup::send_mtp_step(const std::vector<int>& tokens, std::uint32_t start_pos) {
  check_workers_alive("before MTP_STEP");
  const Frame frame = make_mtp_step_frame(start_pos, tokens);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send MTP_STEP to worker rank " + std::to_string(c.rank), err);
    }
  }
}

std::vector<std::uint32_t> TpWorkerGroup::select_slot_all(std::uint32_t slot_id) {
  check_workers_alive("before SELECT_SLOT");
  const Frame frame = make_select_slot_frame(slot_id);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send SELECT_SLOT to worker rank " + std::to_string(c.rank), err);
    }
  }
  return wait_step_replies();
}

void TpWorkerGroup::send_decode_batch(const std::vector<int>& packed_triplets,
                                      std::uint32_t flags) {
  check_workers_alive("before DECODE_BATCH");
  const Frame frame = make_decode_batch_frame(flags, packed_triplets);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send DECODE_BATCH to worker rank " + std::to_string(c.rank), err);
    }
  }
}

std::vector<std::uint32_t> TpWorkerGroup::prefix_save_all(std::uint32_t cache_id) {
  check_workers_alive("before PREFIX_SAVE");
  const Frame frame = make_prefix_save_frame(cache_id);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send PREFIX_SAVE to worker rank " + std::to_string(c.rank), err);
    }
  }
  return wait_step_replies();
}

std::vector<std::uint32_t> TpWorkerGroup::prefix_restore_all(std::uint32_t cache_id) {
  check_workers_alive("before PREFIX_RESTORE");
  const Frame frame = make_prefix_restore_frame(cache_id);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send PREFIX_RESTORE to worker rank " + std::to_string(c.rank), err);
    }
  }
  return wait_step_replies();
}

void TpWorkerGroup::send_mtp_batch_step(const std::vector<int>& packed, std::uint32_t k_draft) {
  check_workers_alive("before MTP_BATCH_STEP");
  const Frame frame = make_mtp_batch_step_frame(k_draft, packed);
  for (auto& c : channels_) {
    std::string err;
    if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) {
      fail("tp: failed to send MTP_BATCH_STEP to worker rank " + std::to_string(c.rank), err);
    }
  }
}

std::vector<std::uint32_t> TpWorkerGroup::wait_step_replies() {
  std::vector<std::uint32_t> positions;
  positions.reserve(channels_.size());
  for (auto& c : channels_) {
    Frame reply;
    std::string err;
    const FrameIo io = read_frame_fd(c.fd, &reply, &err);
    if (io != FrameIo::kOk) {
      const std::string detail = io == FrameIo::kEof ? describe_worker_exit(c) : std::string();
      fail("tp: failed to read STEP reply from worker rank " + std::to_string(c.rank),
           io == FrameIo::kEof ? (detail.empty() ? "EOF" : "EOF (" + detail + ")") : err);
    }
    if (reply.type == FrameType::kErr) {
      ErrPayload ep;
      std::string perr;
      if (!parse_err_payload(reply.payload, &ep, &perr)) {
        fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed ERR", perr);
      }
      const Error::Code code = error_code_from_wire(ep.code);
      fail("tp: worker rank " + std::to_string(c.rank) + " failed STEP",
           std::string(error_code_name(code)) + ": " + ep.message);
    }
    if (reply.type != FrameType::kOk) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent unexpected STEP reply",
           frame_type_name(reply.type));
    }
    OkPayload op;
    std::string perr;
    if (!parse_ok_payload(reply.payload, &op, &perr)) {
      fail("tp: worker rank " + std::to_string(c.rank) + " sent malformed OK", perr);
    }
    c.peak_device_bytes = op.peak_device_bytes;
    positions.push_back(op.position);
  }
  check_workers_alive("after STEP");
  return positions;
}

std::vector<std::uint32_t> TpWorkerGroup::step_all(const std::vector<int>& tokens,
                                                   std::uint32_t start_pos) {
  send_step(tokens, start_pos);
  return wait_step_replies();
}

bool TpWorkerGroup::shutdown(std::vector<int>* statuses) {
  if (reaped_) {
    if (statuses != nullptr) {
      statuses->clear();
      for (const auto& c : channels_) statuses->push_back(c.status);
    }
    return last_clean_;
  }
  bool clean = true;
  if (!channels_.empty()) {
    const Frame frame = make_simple_frame(FrameType::kShutdown);
    for (auto& c : channels_) {
      std::string err;
      if (write_frame_fd(c.fd, frame, &err) != FrameIo::kOk) clean = false;
    }
    for (auto& c : channels_) {
      Frame reply;
      std::string err;
      const FrameIo io = read_frame_fd_timeout(c.fd, &reply, 2000, &err);
      if (io != FrameIo::kOk || reply.type != FrameType::kOk) clean = false;
    }
    close_fds();
  }
  (void)reap_with_escalation(5000, false);
  for (const auto& c : channels_) {
    if (!c.reaped || !WIFEXITED(c.status) || WEXITSTATUS(c.status) != 0) clean = false;
  }
  if (statuses != nullptr) {
    statuses->clear();
    for (const auto& c : channels_) statuses->push_back(c.status);
  }
  last_clean_ = clean;
  return clean;
}

bool TpWorkerGroup::terminate(std::vector<int>* statuses) {
  if (!reaped_) {
    close_fds();
    (void)reap_with_escalation(2000, true);
  }
  if (statuses != nullptr) {
    statuses->clear();
    for (const auto& c : channels_) statuses->push_back(c.status);
  }
  bool clean = true;
  for (const auto& c : channels_) {
    if (!c.reaped || !WIFEXITED(c.status) || WEXITSTATUS(c.status) != 0) clean = false;
  }
  last_clean_ = clean;
  return all_reaped();
}

}  // namespace pt10::engine::tp
