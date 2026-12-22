// SPDX-License-Identifier: Apache-2.0
// 内部运行时统计计数器（仅 src/ 内部使用，不改动冻结头 include/pt10/*.hpp）。
#pragma once

#include <atomic>
#include <cstdint>

namespace pt10::telemetry {

struct RuntimeStats {
  // 瞬时状态
  std::atomic<std::uint64_t> active_prefill{0};
  std::atomic<std::uint64_t> active_decode{0};
  std::atomic<std::uint64_t> active_mtp{0};
  std::atomic<std::uint64_t> queue_depth{0};

  // 累计吞吐
  std::atomic<std::uint64_t> prefill_tokens_total{0};
  std::atomic<std::uint64_t> decode_tokens_total{0};

  // 前缀缓存统计
  std::atomic<std::uint64_t> prompt_tokens_total{0};
  std::atomic<std::uint64_t> prefix_hit_tokens_total{0};
  std::atomic<std::uint64_t> prefix_lookups{0};
  std::atomic<std::uint64_t> prefix_hits{0};

  // MTP / Draft 接受率统计
  std::atomic<std::uint64_t> mtp_rounds{0};
  std::atomic<std::uint64_t> mtp_drafted{0};
  std::atomic<std::uint64_t> mtp_accepted{0};
};

inline RuntimeStats& runtime_stats() {
  static RuntimeStats s;
  return s;
}

}  // namespace pt10::telemetry
