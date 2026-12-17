// SPDX-License-Identifier: Apache-2.0
// 张量视图：形状、布局、主机侧解码结果
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

#include "pt10/device.hpp"
#include "pt10/types.hpp"

namespace pt10 {

/// 行主为主；块量化权重用 BlockPacked（GGUF 的 tile 排布）。
/// 若内核要 SoA/重排，由 src/kernels 自己做一次离线 repack 并在此登记布局，
/// 不在读取路径上偷偷改内存。
enum class Layout : std::uint8_t {
  RowMajor = 0,
  BlockPacked,   ///< GGUF 原生块排布
  ColMajor,
  KernelPacked,  ///< 内核专用重排（repack 后写入）
};

struct Shape {
  /// 维度顺序与 GGUF 一致：`dims[0]` 恒等于 GGUF 的 `ne[0]`（每行元素数），`dims[1]` 是行数。
  /// `src/gguf/gguf_file.cpp` 计算 `TensorInfo::n_bytes` 时用的就是 `cols = dims.front()`、
  /// `rows = nelem / cols`、行跨距 `ggml_row_bytes(type, cols)`；行切片与块量化行跨距都以此为准，
  /// 不要按 `dims.back()` 反推。
  std::vector<std::uint64_t> dims;

  Shape() = default;
  Shape(std::initializer_list<std::uint64_t> init) : dims(init) {}

  std::uint64_t nelement() const noexcept;
  std::size_t ndim() const noexcept { return dims.size(); }
  bool empty() const noexcept { return dims.empty(); }
  bool operator==(const Shape& o) const noexcept { return dims == o.dims; }
};

/// 设备侧张量视图：一段 arena 内存 + 类型 + 形状 + 布局。
struct TensorRef {
  DeviceBuffer buf;
  DType dtype = DType::Unknown;
  Shape shape;
  Layout layout = Layout::RowMajor;
  std::string name;  ///< GGUF 里的张量名，遥测与报错都靠它定位

  std::uint64_t nelement() const noexcept { return shape.nelement(); }
  std::size_t bytes() const noexcept { return buf.bytes(); }
};

/// 主机侧解码结果：CPU 参考实现与逐位比对门的载体。
struct CpuTensor {
  std::vector<std::byte> bytes;
  DType dtype = DType::Unknown;
  Shape shape;
  std::string name;

  /// 按元素类型解释；dtype 为块量化时返回块数据的字节视图。
  void* data() noexcept { return bytes.data(); }
  const void* data() const noexcept { return bytes.data(); }
};

/// 行切片（对 BlockPacked 要求 begin/end 是块边界，否则 Error{Contract}）。
///
/// 行轴是 `shape.dims[1]`（1D 张量视为 1 行），行跨距 = `dtype_row_bytes(dtype, shape.dims[0])`，
/// 与 `TensorInfo::n_bytes` 同口径（见 `src/gguf/gguf_file.cpp`）。
TensorRef slice_rows(const TensorRef& src, std::uint64_t row_begin, std::uint64_t row_end);
CpuTensor slice_rows_cpu(const CpuTensor& src, std::uint64_t row_begin, std::uint64_t row_end);

/// 主机侧 F16 <-> F32 的小工具（CPU 参考实现要用，避免各域自己手写位操作）。
float f16_to_f32(std::uint16_t bits) noexcept;
std::uint16_t f32_to_f16(float value) noexcept;

}  // namespace pt10
