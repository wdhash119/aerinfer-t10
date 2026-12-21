// SPDX-License-Identifier: Apache-2.0
// Real GPU verification for Qwen3-VL / Qwen4-VL ViT + qwen3vl_merger CUDA encoder.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "vision_encoder.hpp"

int main(int argc, char** argv) {
  const char* default_path =
      "/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
      "Qwen4-35B-A3B-OpenUncensored-vision-FP16.gguf";
  const std::string path = (argc >= 2) ? argv[1] : default_path;

  std::printf("Loading ViT CUDA encoder from %s ...\n", path.c_str());
  auto enc = pt10::vision::VisionEncoder::load_from_gguf(path, /*device=*/0);
  const auto& c = enc->config();
  std::printf("Loaded OK: projector=%s layers=%u hidden=%u ffn=%u heads=%u patch=%u merge=%u "
              "proj_dim=%u img_size=%u VRAM=%.1f MiB\n",
              c.projector_type.c_str(), c.num_layers, c.hidden_size, c.ffn_size, c.num_heads,
              c.patch_size, c.spatial_merge_size, c.projection_dim, c.image_size,
              static_cast<double>(enc->weight_device_bytes()) / 1048576.0);

  auto make_img = [](int w, int h, int pattern) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3u);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3u;
        if (pattern == 0) {
          rgb[i + 0] = static_cast<std::uint8_t>((x * 255) / (w > 1 ? w - 1 : 1));
          rgb[i + 1] = static_cast<std::uint8_t>((y * 255) / (h > 1 ? h - 1 : 1));
          rgb[i + 2] = 128;
        } else {
          rgb[i + 0] = ((x / 16 + y / 16) % 2 == 0) ? 240 : 15;
          rgb[i + 1] = ((x / 16 + y / 16) % 2 == 0) ? 30 : 220;
          rgb[i + 2] = 40;
        }
      }
    }
    return rgb;
  };

  // Test 1: 256x256 gradient
  auto img0 = make_img(256, 256, 0);
  auto out0 = enc->encode_rgb_u8(img0.data(), 256, 256);
  // Test 2: 256x256 checkerboard (same size, distinct pixels)
  auto img1 = make_img(256, 256, 1);
  auto out1 = enc->encode_rgb_u8(img1.data(), 256, 256);
  // Test 3: 384x384 (different grid -> exercises bilinear pos_embd interpolation)
  auto img2 = make_img(384, 384, 0);
  auto out2 = enc->encode_rgb_u8(img2.data(), 384, 384);

  auto check_finite_norm = [](const char* tag, const pt10::vision::VisionOutput& o,
                              std::uint32_t exp_tok, std::uint32_t exp_dim) {
    if (o.merged_tokens != exp_tok || o.dim != exp_dim ||
        o.embeddings.size() != static_cast<std::size_t>(exp_tok) * exp_dim) {
      std::fprintf(stderr, "FAIL %s shape: got %ux%u expected %ux%u\n", tag,
                   o.merged_tokens, o.dim, exp_tok, exp_dim);
      std::exit(1);
    }
    double sum_sq = 0.0;
    float max_abs = 0.0f;
    for (float v : o.embeddings) {
      if (!std::isfinite(v)) {
        std::fprintf(stderr, "FAIL %s non-finite embedding value\n", tag);
        std::exit(1);
      }
      sum_sq += static_cast<double>(v) * v;
      max_abs = std::max(max_abs, std::fabs(v));
    }
    const double l2 = std::sqrt(sum_sq);
    if (l2 < 1e-3) {
      std::fprintf(stderr, "FAIL %s near-zero output L2=%g\n", tag, l2);
      std::exit(1);
    }
    std::printf("PASS %s: grid=%ux%u merged=%ux%u L2=%.3f max_abs=%.3f time=%.2f ms\n",
                tag, o.grid_h, o.grid_w, o.merged_tokens, o.dim, l2, max_abs, o.encode_ms);
  };

  check_finite_norm("256x256_grad", out0, 64, 2048);
  check_finite_norm("256x256_chk", out1, 64, 2048);
  check_finite_norm("384x384_grad", out2, 144, 2048);

  double dot = 0.0, n0 = 0.0, n1 = 0.0;
  for (std::size_t i = 0; i < out0.embeddings.size(); ++i) {
    dot += static_cast<double>(out0.embeddings[i]) * out1.embeddings[i];
    n0 += static_cast<double>(out0.embeddings[i]) * out0.embeddings[i];
    n1 += static_cast<double>(out1.embeddings[i]) * out1.embeddings[i];
  }
  const double cos_sim = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
  std::printf("Cosine(grad, checkerboard) = %.6f\n", cos_sim);
  if (cos_sim > 0.999) {
    std::fprintf(stderr, "FAIL: distinct images produced nearly identical embeddings!\n");
    return 1;
  }
  std::printf("test_vision_encoder: ALL PASSED\n");
  return 0;
}
