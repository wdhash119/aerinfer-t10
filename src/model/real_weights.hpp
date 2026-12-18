// SPDX-License-Identifier: Apache-2.0
// 真实 GGUF 权重表后端（M2-1）：按需解码 + 单窗口缓存的 WeightTable，从 GgufBundle
// 取 ArchAdapter::tensor_name 指定的张量，decode_to_cpu 解码成 F32 后交给前向。
//
// 内存纪律（硬要求，看板 T-1）：
//   - 禁止一次性装载全部 40 层 F32（~140 GB）；峰值主机 RSS ≤ 8 GB。
//   - find() 按需解码：请求某张量时解码到单窗口缓存；缓存只保留「最近访问的一层」，
//     其余层张量立即释放。请求全局张量（token_embd / lm_head / output_hc_*）时
//     先清空层缓存再解码全局张量，保证层与全局不共存。
//   - 前向顺序（层 0..39 然后 lm_head）下，lm_head 投影时最后访问的层 39 已随
//     全局张量请求被清空；峰值 = 1 层（~3.5 GB F32）或 1 个全局张量（~2 GB）。
//   - 可选多窗口缓存（cache_max_layers）用于多轮前向摊销重解码成本，默认 0=单窗口。
//
// 前向语义与 CpuReferenceModel 完全一致（同一份 model.cpp 代码路径），本文件
// 只替换 WeightTable 后端：CpuReferenceModel(weights, profile, adapter) 直接用。
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gpu_raw_mmap.hpp"
#include "model.hpp"
#include "pt10/gguf.hpp"

namespace pt10::model {

/// 真实权重后端的构造选项。
class GgufWeightTable;
struct GgufWeightTableOptions {
  std::size_t cache_max_layers = 0;  ///< 0=单窗口（只缓存最近一层）；>0 时最多缓存
                                     ///< N 个已解码层（FIFO 淘汰）。多轮前向摊销用。
};

/// 真实权重后端。构造时打开 bundle（mmap header/目录，不搬权重数据）并构建
/// Profile + ArchAdapter；权重按张量惰性解码，单窗口缓存控制峰值。
class GgufWeightTable final : public WeightTable {
 public:
  using Options = GgufWeightTableOptions;

  /// 打开 bundle（manifest 文件或目录）并构建 Profile/adapter。
  /// bundle 缺失时抛 Error{Io}；manifest 引用的分片缺失同样抛 Error{Io}。
  explicit GgufWeightTable(const std::string& bundle_path, const Options& opts = Options{});

  /// 张量名 -> Matrix（F32 行主序；块量化解码为 F32 流，F16/BF16 原始类型
  /// 逐元素转 F32）。按需解码 + 单窗口缓存。
  ///
  /// 指针稳定性契约（与 CpuReferenceModel 的实际用法对齐）：
  ///   - 同一层内：先前 find() 返回的 const Matrix* 在后续同层 find() 之间保持有效。
  ///   - 全局组内（output_hc_up/down/norm、lm_head 等）：共存，先前返回的指针保持有效
  ///     （final mixer hc_read 同一次调用里先取 up 再取 down，不能互相释放）。
  ///   - 层↔全局切换后：被移除组的指针失效。
  ///   - token_embd 全程有效（常驻存储，不参与淘汰）。
  const Matrix* find(std::string_view tensor_name) const override;

  const arch::Profile& profile() const noexcept { return profile_; }
  const arch::ArchAdapter& adapter() const noexcept { return *adapter_; }
  const std::vector<TensorSpec>& specs() const noexcept { return specs_; }

  /// 张量对账：required_cpu_tensors 枚举名与 bundle 目录逐张量比对（不解码数据）。
  struct TensorAudit {
    std::size_t total = 0;         ///< required 枚举总数
    std::size_t hit = 0;           ///< bundle 目录命中
    std::size_t missing = 0;       ///< 缺失
    std::vector<std::string> missing_names;
    std::vector<std::string> shape_mismatch;  ///< 命中但 shape 与枚举不符
    std::vector<std::string> dtype_mismatch;  ///< 命中但 dtype 不是 F32/F16/BF16/块量化
  };
  TensorAudit audit() const;

  /// M3-1 additive：权重原始字节视图（GGUF 原生字节，mmap 直读；块量化**不解码**成 F32）。
  /// rows/cols 是 2D 行主视图（3D 专家张量摊平成 [nelem/cols, cols]，与 gemv_quant 的行几何
  /// 一致：专家维最外层，每个专家是连续的 rows_per_expert 行）。dtype 为 GGUF 原 dtype
  /// （Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/F32/F16/BF16/...）。data 指向 file-backed mmap（不占
  /// Anonymous），生命周期 = GgufWeightTable 生命周期。
  struct RawWeightView {
    const void* data = nullptr;
    std::size_t n_bytes = 0;
    DType dtype = DType::Unknown;
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;
    bool valid() const noexcept {
      return data != nullptr && n_bytes != 0 && rows != 0 && cols != 0;
    }
  };
  /// 按张量名取 raw 字节视图；不在 bundle 里返回 false（可选张量语义）。
  bool raw_view(std::string_view tensor_name, RawWeightView& out) const;

  /// M4-1 additive：TP raw 切片视图（字节几何，不复制权重；不改 raw_view 现有语义）。
  /// 切片 = 行 [rows_begin,rows_end) × 列 [cols_begin,cols_end)，基于 raw_view 的
  /// mmap 字节。行切片（cols 全域）连续；列切片在量化 dtype 下要求 cols_begin 与
  /// cols_end 均为 block 元素整数倍（否则抛 Error{Contract}），本地布局为
  /// [local_rows, row_bytes]（每行只保留本 rank 列区间，压紧后喂 gemv_quant）。
  struct RawSliceView {
    const std::uint8_t* base = nullptr;  ///< full tensor mmap 起点（第 0 行第 0 列）
    std::size_t n_bytes = 0;             ///< full tensor 字节数
    DType dtype = DType::Unknown;
    std::uint64_t total_rows = 0, total_cols = 0;
    std::uint64_t rows_begin = 0, rows_end = 0;
    std::uint64_t cols_begin = 0, cols_end = 0;
    std::uint64_t src_row_bytes = 0;     ///< full 行跨距
    std::uint64_t row_bytes = 0;         ///< 本地行字节（cols_begin..cols_end）
    std::uint64_t local_rows = 0, local_cols = 0;
    std::uint64_t col_byte_offset = 0;   ///< 每行列切片起始字节偏移
    bool contiguous = false;             ///< true: 切片在 base + rows_begin*src_row_bytes 连续
    bool valid() const noexcept {
      return base != nullptr && n_bytes != 0 && local_rows != 0 && local_cols != 0 &&
             row_bytes != 0;
    }
    /// 把本地布局压紧写到 dst（大小 local_rows*row_bytes）；行主、每行 row_bytes。
    void pack_rows(std::uint8_t* dst) const;
  };
  /// 按行/列区间取 raw 切片描述；张量不存在返回 false。
  bool raw_slice_view(std::string_view tensor_name, std::uint64_t rows_begin,
                      std::uint64_t rows_end, std::uint64_t cols_begin,
                      std::uint64_t cols_end, RawSliceView& out) const;

  /// required_cpu_tensors 里的张量规格（rows/cols）；不存在返回 nullptr。
  const TensorSpec* spec(std::string_view tensor_name) const;

  /// 当前缓存的张量名（调试/内存审计用）。
  std::vector<std::string> cached_names() const;

  /// 缓存峰值字节（调试用）。
  std::size_t cached_bytes() const;

 private:
  struct Entry {
    std::string name;
    Matrix matrix;
  };

  /// 该张量是否属于某层前缀（层窗口语义用）。
  bool is_layer_tensor(std::string_view name) const;

  /// 从 bundle 解码并转 F32。
  Matrix decode_f32(const std::string& name) const;

  GgufBundle bundle_;
  arch::Profile profile_;
  std::unique_ptr<const arch::ArchAdapter> adapter_;
  std::vector<TensorSpec> specs_;
  Options opts_;
  /// 地址稳定缓存：Entry 本体堆分配（unique_ptr 持有），容器增删只移动指针不移动
  /// Entry 本体，保证 find() 返回的 const Matrix* 在同层内跨后续 find() 始终有效
  /// （ASan 实证：std::vector<Entry> 的 push_back realloc / clear 会使先前引用悬空）。
  mutable std::vector<std::unique_ptr<Entry>> cache_;  ///< 当前缓存（单窗口时 ≤1 层）
  /// token_embd 常驻：CpuReferenceModel::forward 的 tok_emb 引用跨整个 token 循环持有
  /// （model.cpp:718），若被层窗口淘汰会 use-after-free。单独存储，不参与 cache_ 淘汰。
  mutable std::unique_ptr<Matrix> tok_emb_resident_;
  std::string tok_emb_name_;  ///< token_embd 的张量名（构造时从 adapter 解析）
  /// M3-1 additive：raw_view() 用的分片文件映射缓存（按分片路径）。
  mutable std::map<std::string, std::unique_ptr<RawFileMap>> raw_maps_;
};

}  // namespace pt10::model