// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/include/strata/poly/kernels.hpp
//             @ a8dc9f388181be32e863747226e333b640d8c99a
//
// 本文件只装从 shale 移植来的两个公共结构（Kvq8 -> KvQ8、Likeliest），机械搬运，
// 字段、类型、默认值与语义零改动。单独成文件是为了让 SPDX 与实际来源一致：
// 这两个结构沿用上游 MIT 许可，而伞头 kernels.hpp 是本项目自写的 Apache-2.0 文件。
// kernels.hpp include 本头，消费者继续 include "kernels.hpp" 即可拿到这两个类型。
#pragma once

#include <cstddef>
#include <cstdint>

namespace pt10::kernels {

// ---------------------------------------------------------------------------
// provenance: shale (VecSzn / PolyStrata) engine/include/strata/poly/kernels.hpp @ a8dc9f388181be32e863747226e333b640d8c99a
// Kvq8 -> KvQ8：Q8_0 KV 缓存视图（codes/scales 行主，rs/ss 为行距覆盖，h_*/c_* 为 UVA host / cold 影子）。
// ---------------------------------------------------------------------------
struct KvQ8 {
  const int8_t* codes = nullptr;
  const uint16_t* scales = nullptr;
  std::size_t rs = 0;  ///< 0: 用 kv_heads * dim
  std::size_t ss = 0;  ///< 0: 用 rs / 32
  const int8_t* h_codes = nullptr;
  const uint16_t* h_scales = nullptr;
  std::size_t h_rs = 0;
  std::size_t h_ss = 0;
  const int8_t* c_codes = nullptr;
  const uint16_t* c_scales = nullptr;
};

// provenance: shale engine/include/strata/poly/kernels.hpp @ a8dc9f3（Likeliest）
struct Likeliest {
  std::int32_t token;
  float prob;
};

}  // namespace pt10::kernels
