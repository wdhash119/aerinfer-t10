// SPDX-License-Identifier: Apache-2.0
// TP 控制帧协议实现（见 tp_protocol.hpp 文件头）。
#include "tp_protocol.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace pt10::engine::tp {
namespace {

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xffu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xffu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xffu));
}

std::uint16_t get_u16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

std::uint32_t get_u32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t get_u64(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
  return v;
}

bool valid_frame_type(std::uint8_t t) {
  return t >= static_cast<std::uint8_t>(FrameType::kReset) &&
         t <= static_cast<std::uint8_t>(FrameType::kMtpBatchStep);
}

void set_error(std::string* error, const std::string& msg) {
  if (error != nullptr) *error = msg;
}

// 从 fd 精确读 n 字节；读到 0 字节且尚未读入任何数据 -> eof=true。
bool read_exact_fd(int fd, std::uint8_t* buf, std::size_t n, bool* eof, std::string* error) {
  std::size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(fd, buf + got, n - got, 0);
    if (r < 0) {
      if (errno == EINTR) continue;
      set_error(error, std::string("recv: ") + std::strerror(errno));
      return false;
    }
    if (r == 0) {
      if (got == 0 && n > 0) {
        *eof = true;
      } else {
        set_error(error, "truncated frame");
      }
      return false;
    }
    got += static_cast<std::size_t>(r);
  }
  return true;
}

}  // namespace

const char* frame_type_name(FrameType type) noexcept {
  switch (type) {
    case FrameType::kReset: return "RESET";
    case FrameType::kStep: return "STEP";
    case FrameType::kShutdown: return "SHUTDOWN";
    case FrameType::kOk: return "OK";
    case FrameType::kErr: return "ERR";
    case FrameType::kReady: return "READY";
    case FrameType::kMtpPrefill: return "MTP_PREFILL";
    case FrameType::kMtpStep: return "MTP_STEP";
    case FrameType::kSelectSlot: return "SELECT_SLOT";
    case FrameType::kDecodeBatch: return "DECODE_BATCH";
    case FrameType::kPrefixSave: return "PREFIX_SAVE";
    case FrameType::kPrefixRestore: return "PREFIX_RESTORE";
    case FrameType::kMtpBatchStep: return "MTP_BATCH_STEP";
  }
  return "UNKNOWN";
}

const char* error_code_name(Error::Code code) noexcept {
  switch (code) {
    case Error::Code::Io: return "Io";
    case Error::Code::Unsupported: return "Unsupported";
    case Error::Code::InvalidArgument: return "InvalidArgument";
    case Error::Code::Capacity: return "Capacity";
    case Error::Code::Device: return "Device";
    case Error::Code::Parallel: return "Parallel";
    case Error::Code::Numerics: return "Numerics";
    case Error::Code::Contract: return "Contract";
    case Error::Code::Internal: return "Internal";
  }
  return "Unknown";
}

std::uint32_t error_code_to_wire(Error::Code code) {
  return static_cast<std::uint32_t>(code);
}

Error::Code error_code_from_wire(std::uint32_t value) {
  switch (static_cast<Error::Code>(value)) {
    case Error::Code::Io:
    case Error::Code::Unsupported:
    case Error::Code::InvalidArgument:
    case Error::Code::Capacity:
    case Error::Code::Device:
    case Error::Code::Parallel:
    case Error::Code::Numerics:
    case Error::Code::Contract:
    case Error::Code::Internal:
      return static_cast<Error::Code>(value);
  }
  return Error::Code::Internal;
}

std::vector<std::uint8_t> encode_frame(const Frame& frame) {
  if (frame.payload.size() > kMaxFramePayload) {
    throw Error(Error::Code::InvalidArgument, "tp: frame payload exceeds limit",
                std::to_string(frame.payload.size()));
  }
  std::vector<std::uint8_t> out;
  out.reserve(kFrameHeaderBytes + frame.payload.size());
  put_u32(out, kFrameMagic);
  put_u16(out, kFrameVersion);
  out.push_back(static_cast<std::uint8_t>(frame.type));
  out.push_back(0);  // reserved
  put_u32(out, static_cast<std::uint32_t>(frame.payload.size()));
  out.insert(out.end(), frame.payload.begin(), frame.payload.end());
  return out;
}

bool decode_frame(const std::uint8_t* data, std::size_t len, Frame* out, std::string* error) {
  if (out == nullptr) {
    set_error(error, "decode_frame: null output");
    return false;
  }
  if (len < kFrameHeaderBytes) {
    set_error(error, "frame shorter than header");
    return false;
  }
  const std::uint32_t magic = get_u32(data);
  if (magic != kFrameMagic) {
    set_error(error, "bad frame magic");
    return false;
  }
  const std::uint16_t version = get_u16(data + 4);
  if (version != kFrameVersion) {
    set_error(error, "unsupported frame version " + std::to_string(version));
    return false;
  }
  const std::uint8_t type = data[6];
  if (!valid_frame_type(type)) {
    set_error(error, "unknown frame type " + std::to_string(type));
    return false;
  }
  if (data[7] != 0) {
    set_error(error, "reserved header byte is non-zero");
    return false;
  }
  const std::uint32_t payload_len = get_u32(data + 8);
  if (payload_len > kMaxFramePayload) {
    set_error(error, "frame payload length exceeds limit");
    return false;
  }
  if (len != kFrameHeaderBytes + static_cast<std::size_t>(payload_len)) {
    set_error(error, "frame length mismatch");
    return false;
  }
  out->type = static_cast<FrameType>(type);
  out->payload.assign(data + kFrameHeaderBytes, data + len);
  return true;
}

Frame make_simple_frame(FrameType type) {
  Frame f;
  f.type = type;
  return f;
}

Frame make_step_frame(std::uint32_t start_pos, const std::vector<int>& tokens) {
  if (tokens.size() > kMaxTokensPerStep) {
    throw Error(Error::Code::InvalidArgument, "tp: STEP token count exceeds limit",
                std::to_string(tokens.size()));
  }
  Frame f;
  f.type = FrameType::kStep;
  f.payload.reserve(8 + tokens.size() * 4);
  put_u32(f.payload, start_pos);
  put_u32(f.payload, static_cast<std::uint32_t>(tokens.size()));
  for (int t : tokens) put_u32(f.payload, static_cast<std::uint32_t>(static_cast<std::int32_t>(t)));
  return f;
}

Frame make_mtp_prefill_frame(std::uint32_t start_pos, const std::vector<int>& tokens) {
  Frame f = make_step_frame(start_pos, tokens);
  f.type = FrameType::kMtpPrefill;
  return f;
}

Frame make_mtp_step_frame(std::uint32_t start_pos, const std::vector<int>& tokens) {
  Frame f = make_step_frame(start_pos, tokens);
  f.type = FrameType::kMtpStep;
  return f;
}

Frame make_select_slot_frame(std::uint32_t slot_id) {
  Frame f = make_step_frame(slot_id, {});
  f.type = FrameType::kSelectSlot;
  return f;
}

Frame make_decode_batch_frame(std::uint32_t flags, const std::vector<int>& packed_triplets) {
  Frame f = make_step_frame(flags, packed_triplets);
  f.type = FrameType::kDecodeBatch;
  return f;
}

Frame make_prefix_save_frame(std::uint32_t cache_id) {
  Frame f = make_step_frame(cache_id, {});
  f.type = FrameType::kPrefixSave;
  return f;
}

Frame make_prefix_restore_frame(std::uint32_t cache_id) {
  Frame f = make_step_frame(cache_id, {});
  f.type = FrameType::kPrefixRestore;
  return f;
}

Frame make_mtp_batch_step_frame(std::uint32_t k_draft, const std::vector<int>& packed) {
  Frame f = make_step_frame(k_draft, packed);
  f.type = FrameType::kMtpBatchStep;
  return f;
}

Frame make_ok_frame(std::uint32_t position, std::uint64_t peak_device_bytes) {
  Frame f;
  f.type = FrameType::kOk;
  put_u32(f.payload, position);
  put_u64(f.payload, peak_device_bytes);
  return f;
}

Frame make_err_frame(Error::Code code, const std::string& message) {
  Frame f;
  f.type = FrameType::kErr;
  const std::size_t n = std::min(message.size(), kMaxErrorMessageBytes);
  put_u32(f.payload, error_code_to_wire(code));
  put_u32(f.payload, static_cast<std::uint32_t>(n));
  f.payload.insert(f.payload.end(), message.begin(), message.begin() + static_cast<long>(n));
  return f;
}

Frame make_ready_frame(std::uint32_t rank, std::uint32_t position) {
  Frame f;
  f.type = FrameType::kReady;
  put_u32(f.payload, rank);
  put_u32(f.payload, position);
  return f;
}

bool parse_step_payload(const std::vector<std::uint8_t>& payload, StepPayload* out,
                        std::string* error) {
  if (out == nullptr) {
    set_error(error, "parse_step_payload: null output");
    return false;
  }
  if (payload.size() < 8) {
    set_error(error, "STEP payload too short");
    return false;
  }
  const std::uint32_t start_pos = get_u32(payload.data());
  const std::uint32_t n = get_u32(payload.data() + 4);
  if (n > kMaxTokensPerStep) {
    set_error(error, "STEP token count exceeds limit");
    return false;
  }
  if (payload.size() != 8 + static_cast<std::size_t>(n) * 4) {
    set_error(error, "STEP payload length mismatch");
    return false;
  }
  out->start_pos = start_pos;
  out->tokens.resize(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    out->tokens[i] = static_cast<int>(static_cast<std::int32_t>(get_u32(payload.data() + 8 + i * 4)));
  }
  return true;
}

bool parse_ok_payload(const std::vector<std::uint8_t>& payload, OkPayload* out,
                      std::string* error) {
  if (out == nullptr) {
    set_error(error, "parse_ok_payload: null output");
    return false;
  }
  if (payload.size() != 4 && payload.size() != 12) {
    set_error(error, "OK payload length mismatch");
    return false;
  }
  out->position = get_u32(payload.data());
  out->peak_device_bytes = payload.size() == 12 ? get_u64(payload.data() + 4) : 0;
  return true;
}

bool parse_err_payload(const std::vector<std::uint8_t>& payload, ErrPayload* out,
                       std::string* error) {
  if (out == nullptr) {
    set_error(error, "parse_err_payload: null output");
    return false;
  }
  if (payload.size() < 8) {
    set_error(error, "ERR payload too short");
    return false;
  }
  const std::uint32_t code = get_u32(payload.data());
  const std::uint32_t n = get_u32(payload.data() + 4);
  if (n > kMaxErrorMessageBytes) {
    set_error(error, "ERR message length exceeds limit");
    return false;
  }
  if (payload.size() != 8 + static_cast<std::size_t>(n)) {
    set_error(error, "ERR payload length mismatch");
    return false;
  }
  out->code = code;
  out->message.assign(reinterpret_cast<const char*>(payload.data() + 8), n);
  return true;
}

bool parse_ready_payload(const std::vector<std::uint8_t>& payload, ReadyPayload* out,
                         std::string* error) {
  if (out == nullptr) {
    set_error(error, "parse_ready_payload: null output");
    return false;
  }
  if (payload.size() != 8) {
    set_error(error, "READY payload length mismatch");
    return false;
  }
  out->rank = get_u32(payload.data());
  out->position = get_u32(payload.data() + 4);
  return true;
}

FrameIo write_frame_fd(int fd, const Frame& frame, std::string* error) {
  std::vector<std::uint8_t> bytes;
  try {
    bytes = encode_frame(frame);
  } catch (const Error& e) {
    set_error(error, e.what());
    return FrameIo::kError;
  }
  std::size_t off = 0;
  while (off < bytes.size()) {
    const ssize_t w = ::send(fd, bytes.data() + off, bytes.size() - off, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR) continue;
      set_error(error, std::string("send: ") + std::strerror(errno));
      return FrameIo::kError;
    }
    if (w == 0) {
      set_error(error, "send returned 0");
      return FrameIo::kError;
    }
    off += static_cast<std::size_t>(w);
  }
  return FrameIo::kOk;
}

FrameIo read_frame_fd(int fd, Frame* frame, std::string* error) {
  if (frame == nullptr) {
    set_error(error, "read_frame_fd: null frame");
    return FrameIo::kError;
  }
  std::uint8_t hdr[kFrameHeaderBytes];
  bool eof = false;
  if (!read_exact_fd(fd, hdr, kFrameHeaderBytes, &eof, error)) {
    return eof ? FrameIo::kEof : FrameIo::kError;
  }
  const std::uint32_t magic = get_u32(hdr);
  if (magic != kFrameMagic) {
    set_error(error, "bad frame magic");
    return FrameIo::kError;
  }
  const std::uint16_t version = get_u16(hdr + 4);
  if (version != kFrameVersion) {
    set_error(error, "unsupported frame version");
    return FrameIo::kError;
  }
  if (!valid_frame_type(hdr[6])) {
    set_error(error, "unknown frame type");
    return FrameIo::kError;
  }
  if (hdr[7] != 0) {
    set_error(error, "reserved header byte is non-zero");
    return FrameIo::kError;
  }
  const std::uint32_t payload_len = get_u32(hdr + 8);
  if (payload_len > kMaxFramePayload) {
    set_error(error, "frame payload length exceeds limit");
    return FrameIo::kError;
  }
  frame->type = static_cast<FrameType>(hdr[6]);
  frame->payload.resize(payload_len);
  if (payload_len > 0) {
    bool payload_eof = false;
    if (!read_exact_fd(fd, frame->payload.data(), payload_len, &payload_eof, error)) {
      if (payload_eof) set_error(error, "truncated frame payload");
      return FrameIo::kError;
    }
  }
  return FrameIo::kOk;
}

FrameIo read_frame_fd_timeout(int fd, Frame* frame, int timeout_ms, std::string* error) {
  for (;;) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc < 0) {
      if (errno == EINTR) continue;
      set_error(error, std::string("poll: ") + std::strerror(errno));
      return FrameIo::kError;
    }
    if (rc == 0) {
      set_error(error, "timeout");
      return FrameIo::kError;
    }
    break;
  }
  return read_frame_fd(fd, frame, error);
}

}  // namespace pt10::engine::tp
