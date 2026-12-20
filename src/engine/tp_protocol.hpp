// SPDX-License-Identifier: Apache-2.0
// Engine 多 rank TP 控制帧协议（M4-4）。rank0 与 worker rank 之间用 socketpair 传输
// 定长头 + 变长负载的小控制帧；数值通信仍走 RankRuntime（src/parallel），本协议只管
// RESET / STEP / SHUTDOWN 命令与 OK / ERR / READY 回复。
//
// 帧布局（小端固定编码，无 struct padding）：
//   [0..3]   uint32 magic   = 0x50543130 ("PT10")
//   [4..5]   uint16 version = 1
//   [6]      uint8  type    (FrameType)
//   [7]      uint8  reserved (必须 0)
//   [8..11]  uint32 payload_len
//   [12..]   payload
//
// 负载：
//   RESET / SHUTDOWN : 空
//   STEP             : uint32 start_pos, uint32 n_tokens, int32 tokens[n_tokens]
//   OK               : uint32 position, uint64 peak_device_bytes（12 字节；v1 早期 4 字节
//                      OK 仅含 position，接收端按 peak_device_bytes=0 兼容）
//   ERR              : uint32 error_code, uint32 msg_len, char msg[msg_len]
//   READY            : uint32 rank, uint32 position
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pt10/types.hpp"

namespace pt10::engine::tp {

enum class FrameType : std::uint8_t {
  kReset = 1,
  kStep = 2,
  kShutdown = 3,
  kOk = 4,
  kErr = 5,
  kReady = 6,
  kMtpPrefill = 7,
  kMtpStep = 8,
  kSelectSlot = 9,
  kDecodeBatch = 10,
  kPrefixSave = 11,
  kPrefixRestore = 12,
  kMtpBatchStep = 13,
};

constexpr std::uint32_t kFrameMagic = 0x50543130u;
constexpr std::uint16_t kFrameVersion = 1u;
constexpr std::size_t kFrameHeaderBytes = 12u;
constexpr std::size_t kMaxFramePayload = 16u << 20;  // 16 MiB 上限，拒绝异常长度
constexpr std::size_t kMaxTokensPerStep = 1u << 20;  // 单步 token 数上限
constexpr std::size_t kMaxErrorMessageBytes = 64u << 10;

struct Frame {
  FrameType type = FrameType::kErr;
  std::vector<std::uint8_t> payload;
};

struct StepPayload {
  std::uint32_t start_pos = 0;
  std::vector<int> tokens;
};

struct OkPayload {
  std::uint32_t position = 0;
  /// worker 本地设备显存采样峰值（自上次 RESET 以来，字节；0 = 未采样/旧格式）。
  std::uint64_t peak_device_bytes = 0;
};

struct ErrPayload {
  std::uint32_t code = 0;
  std::string message;
};

struct ReadyPayload {
  std::uint32_t rank = 0;
  std::uint32_t position = 0;
};

/// 帧编解码（decode 要求 buffer 恰好是一整帧；不接收尾随字节）。
std::vector<std::uint8_t> encode_frame(const Frame& frame);
bool decode_frame(const std::uint8_t* data, std::size_t len, Frame* out,
                  std::string* error = nullptr);

/// 构造帧。
Frame make_simple_frame(FrameType type);
Frame make_step_frame(std::uint32_t start_pos, const std::vector<int>& tokens);
Frame make_mtp_prefill_frame(std::uint32_t start_pos, const std::vector<int>& tokens);
Frame make_mtp_step_frame(std::uint32_t start_pos, const std::vector<int>& tokens);
Frame make_select_slot_frame(std::uint32_t slot_id);
Frame make_decode_batch_frame(std::uint32_t flags, const std::vector<int>& packed_triplets);
Frame make_prefix_save_frame(std::uint32_t cache_id);
Frame make_prefix_restore_frame(std::uint32_t cache_id);
Frame make_mtp_batch_step_frame(std::uint32_t k_draft, const std::vector<int>& packed);
Frame make_ok_frame(std::uint32_t position, std::uint64_t peak_device_bytes = 0);
Frame make_err_frame(Error::Code code, const std::string& message);
Frame make_ready_frame(std::uint32_t rank, std::uint32_t position);

/// 解析负载（失败返回 false 并写 error）。
bool parse_step_payload(const std::vector<std::uint8_t>& payload, StepPayload* out,
                        std::string* error = nullptr);
bool parse_ok_payload(const std::vector<std::uint8_t>& payload, OkPayload* out,
                      std::string* error = nullptr);
bool parse_err_payload(const std::vector<std::uint8_t>& payload, ErrPayload* out,
                       std::string* error = nullptr);
bool parse_ready_payload(const std::vector<std::uint8_t>& payload, ReadyPayload* out,
                         std::string* error = nullptr);

/// Error::Code 与线缆 uint32 的互转（无效值回落 Internal）。
std::uint32_t error_code_to_wire(Error::Code code);
Error::Code error_code_from_wire(std::uint32_t value);
const char* error_code_name(Error::Code code) noexcept;
const char* frame_type_name(FrameType type) noexcept;

/// 面向 socketpair / 管道 fd 的帧 I/O。
enum class FrameIo {
  kOk,
  kEof,    ///< 对端干净关闭、未读到任何字节
  kError,  ///< 截断、坏帧、IO 错误或超时
};

FrameIo write_frame_fd(int fd, const Frame& frame, std::string* error = nullptr);
FrameIo read_frame_fd(int fd, Frame* frame, std::string* error = nullptr);
/// 同 read_frame_fd，但先用 poll 等待 timeout_ms 毫秒；超时返回 kError("timeout")。
FrameIo read_frame_fd_timeout(int fd, Frame* frame, int timeout_ms,
                              std::string* error = nullptr);

}  // namespace pt10::engine::tp
