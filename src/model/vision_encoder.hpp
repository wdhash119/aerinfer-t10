// SPDX-License-Identifier: Apache-2.0
// src/model/vision_encoder.hpp — Qwen3-VL / Qwen4-VL ViT + qwen3vl_merger CUDA 编码器 (sm_75)。
// 直接从 mmproj GGUF (如 Qwen4-35B-A3B-OpenUncensored-vision-FP16.gguf) 加载全部 FP16/F32 权重，
// 使用 cuBLAS FP16 GEMM (FP32 accumulate) 与自定义 sm_75 CUDA kernel 输出对齐文本主干的
// [N_merged, projection_dim] 视觉 token 嵌入。不修改冻结公共头 include/pt10/*.hpp。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pt10::vision {

struct VisionConfig {
  std::string projector_type = "qwen3vl_merger";
  std::uint32_t image_size = 768;
  std::uint32_t patch_size = 16;
  std::uint32_t hidden_size = 1152;
  std::uint32_t ffn_size = 4304;
  std::uint32_t num_layers = 27;
  std::uint32_t num_heads = 16;
  std::uint32_t spatial_merge_size = 2;
  std::uint32_t projection_dim = 2048;
  std::uint32_t pos_grid_size = 48;  ///< image_size / patch_size
  float layer_norm_eps = 1.0e-6f;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  bool use_gelu = true;
};

struct VisionOutput {
  std::uint32_t grid_h = 0;         ///< patch 网格高 (image_h / patch_size)
  std::uint32_t grid_w = 0;         ///< patch 网格宽 (image_w / patch_size)
  std::uint32_t merged_tokens = 0;  ///< (grid_h / merge) * (grid_w / merge)
  std::uint32_t dim = 0;            ///< projection_dim (Qwen4-35B-A3B 为 2048)
  std::vector<float> embeddings;    ///< [merged_tokens, dim] 行主 FP32
  double encode_ms = 0.0;           ///< GPU 编码耗时（毫秒）
};

class VisionEncoder {
 public:
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// 从 mmproj/vision GGUF 文件加载权重到指定 GPU 设备。
  static std::unique_ptr<VisionEncoder> load_from_gguf(const std::string& path, int device = 0);

  bool valid() const noexcept;
  int device() const noexcept;
  const VisionConfig& config() const noexcept;
  std::size_t weight_device_bytes() const noexcept;

  /// 编码 [height, width, 3] 的 uint8 RGB 图像（自动缩放到 merge*patch 的整数倍，不超过 image_size）。
  VisionOutput encode_rgb_u8(const std::uint8_t* rgb, int width, int height) const;

  /// 编码已归一化或 [0,1] 范围的 [height, width, 3] float RGB 图像。
  VisionOutput encode_rgb_f32(const float* rgb01, int width, int height) const;

 private:
  VisionEncoder();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pt10::vision
