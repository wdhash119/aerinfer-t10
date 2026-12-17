// SPDX-License-Identifier: Apache-2.0
// n-gram PLE：约 20.5B 参数的 host-RAM 表，T10 每卡只剩 1.9–3.1 GiB 余量，
// 表不可能整放显存，所以走 mmap + pinned/UVA 读，GPU 侧只做查表融合。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"

namespace pt10::ple {

/// 驻留策略。HostMmapOnly 最省内存但页缺失会抖动；PinnedHostUva 要占
/// pinned 配额（本机 RAM 46 GiB、可用仅约 19 GiB、swap 已耗尽，必须可预算）。
enum class Residency : std::uint8_t {
  HostMmapOnly = 0,
  PinnedHostUva,
  GpuMirrorPartial,   ///< 热区按层/token 频率镜像一部分到显存
};

std::string to_string(Residency r);

/// 表句柄。数据来源由 ArchAdapter 给出（bundle 内文件、独立 artifact 或 GGUF 张量）。
class PleTable {
 public:
  PleTable();
  ~PleTable();

  /// 从 bundle/GGUF 定位并打开表。
  static PleTable open_from_bundle(const std::string& model_path_or_dir, const arch::PleDesc& desc);
  /// 直接打开一个表文件（mmap，只读）。
  static PleTable open_mmap(const std::string& path);

  bool valid() const noexcept;
  const std::string& path() const;
  std::uint64_t rows() const noexcept;
  std::uint64_t columns() const noexcept;
  std::size_t file_bytes() const noexcept;
  std::uint32_t ngram_size() const noexcept;
  std::uint32_t entry_bytes() const noexcept;

  const void* host_base() const noexcept;

  /// 生效的驻留策略（可能被可用内存降级，降级事实必须能从 status() 读出来）。
  Residency residency() const noexcept;
  std::size_t pinned_bytes() const noexcept;
  std::size_t mirrored_bytes() const noexcept;

  void request_residency(Residency want, std::size_t budget_bytes);
  /// GPU 侧可见的查询基址：pinned 指针、UVA 地址或显存镜像基址。
  const void* device_readable_base() const noexcept;

  struct Status {
    Residency effective = Residency::HostMmapOnly;
    std::size_t pinned_bytes = 0;
    std::size_t mirrored_bytes = 0;
    std::string degradation_note;  ///< 例如 "可用 RAM 19 GiB < 请求 24 GiB，回落到 mmap"
  };
  Status status() const;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

/// 每层的 PLE 参与参数（start/end 区间外的层不参与）。
struct LayerPlePlan {
  bool active = false;
  std::uint32_t shrink_numerator = 0, shrink_denominator = 1;  ///< kv_len_shrink
  bool conv_present = false;
  std::uint32_t conv_kernel = 0;
};
std::vector<LayerPlePlan> plans_for_layers(const arch::Profile& p);

}  // namespace pt10::ple
