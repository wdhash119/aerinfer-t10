// SPDX-License-Identifier: Apache-2.0
// KV 缓存：分页 + 可插拔 codec。v0 落 F16；rk4v4（Lloyd-Max + Hadamard，
// 实测 8,160 B/token、PPL ±0.09%）在 v1 接进 KvCodec，接口现在就得对。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pt10/arch.hpp"
#include "pt10/device.hpp"
#include "pt10/tensor.hpp"

namespace pt10::kv {

enum class KvFormat : std::uint8_t {
  F16 = 0,    ///< v0 默认
  F32,
  RK4V4,      ///< v1：4-bit 码表 + Hadamard 旋转（NInfer 已实测过门）
  Q8_0,       ///< 预留
};

std::string to_string(KvFormat fmt);

struct LayerGeom {
  std::uint32_t n_kv_heads = 0;
  std::uint32_t head_dim = 0;
  bool value_from_key = false;   ///< GDN 类结构可能只存 K
  bool indexer_present = false;  ///< QSA 索引器 K（rk4v4 里不缩的那 2,560 B/token）
  std::uint32_t indexer_dim = 0;
};

/// 每 token 每层的字节数，容量预算与显存报告的分母。
std::size_t bytes_per_token(const LayerGeom& g, KvFormat fmt);

/// codec 只做定长块的编解码，不管分页；逐位一致的门在 tests 里。
class KvCodec {
 public:
  virtual ~KvCodec() = default;
  virtual KvFormat format() const noexcept = 0;
  /// src 是 head_dim 个 float；dst 是 bytes_per_token() 字节。
  virtual void encode(const LayerGeom& g, const float* src, std::uint8_t* dst) const = 0;
  virtual void decode(const LayerGeom& g, const std::uint8_t* src, float* dst) const = 0;
  virtual std::size_t bytes_per_token(const LayerGeom& g) const = 0;
  static std::unique_ptr<KvCodec> create(KvFormat fmt);
};

/// 分页 KV。page 以 token 数为单位；block_table 把逻辑位置映射到物理页。
class KvCache {
 public:
  struct Config {
    std::uint32_t n_layers = 0;
    std::uint32_t page_tokens = 64;
    std::uint32_t max_pages = 0;       ///< 0 = 按 arena 余量自动推
    std::uint32_t max_sequences = 1;
    KvFormat format = KvFormat::F16;
    std::uint32_t sink_tokens = 0;     ///< 固定保留的 sink 段
  };

  KvCache(Config cfg, LayerGeom geom, std::vector<std::unique_ptr<DeviceArena>> arenas);
  ~KvCache();

  const Config& config() const noexcept;
  /// 实际能容纳的 token 上限（受 arena 水位约束），启动时打印。
  std::uint32_t capacity_tokens() const noexcept;
  std::size_t footprint_bytes() const noexcept;

  struct Sequence {
    std::uint32_t id = 0;
    std::vector<std::uint32_t> block_table;
    std::uint32_t length = 0;
  };
  Sequence create_sequence();
  void reset(Sequence& seq) noexcept;
  void free(Sequence&& seq);

  /// 追加一层本步的 K/V（多 token 批量，prefill 用）。
  void append(std::uint32_t layer, Sequence& seq, const TensorRef& keys, const TensorRef& values);
  /// 取本层可读取区间（decode/attention 用）。
  TensorRef view(std::uint32_t layer, const Sequence& seq) const;

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace pt10::kv
