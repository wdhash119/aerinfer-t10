// SPDX-License-Identifier: Apache-2.0
// src/model/vision_inject.hpp — ViT 视觉嵌入向 TP4 prefill init_embedding() 注入的轻量全局桥接。
// 无锁 atomic 快路径保证纯文本请求零开销；不修改冻结公共头 include/pt10/*.hpp。
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace pt10::vision {

class VisionEncoder;

/// Qwen4-35B-A3B tokenizer 中真实确认的视觉特殊 token ID。
constexpr int kVisionStartTokenId = 248053;
constexpr int kVisionEndTokenId = 248054;
constexpr int kVisionPadTokenId = 248055;
constexpr int kImagePadTokenId = 248056;
constexpr int kVideoPadTokenId = 248057;

/// 回调类型：避免 pt10_server 直接耦合 pt10_model/CUDA 符号。
using VisionEncodeFn = bool (*)(const std::uint8_t* rgb, int w, int h,
                                std::vector<float>* out_emb,
                                std::uint32_t* out_tokens,
                                std::uint32_t* out_dim,
                                double* out_ms);

struct VisionInjectState {
  std::mutex mu;
  std::atomic<VisionEncoder*> encoder{nullptr};
  std::atomic<VisionEncodeFn> encode_fn{nullptr};
  std::atomic<bool> has_active{false};
  std::vector<float> active_embeddings;  ///< [n_tokens, dim]
  std::uint32_t active_tokens = 0;
  std::uint32_t active_dim = 0;
  std::atomic<std::uint32_t> active_grid_h{0};
  std::atomic<std::uint32_t> active_grid_w{0};
  std::atomic<int> active_mrope_delta{0};
};

inline VisionInjectState& inject_state() {
  static VisionInjectState* s = new VisionInjectState();
  return *s;
}

inline void set_global_encoder(VisionEncoder* enc, VisionEncodeFn fn = nullptr) noexcept {
  VisionInjectState& s = inject_state();
  s.encode_fn.store(fn, std::memory_order_release);
  s.encoder.store(enc, std::memory_order_release);
}

inline VisionEncodeFn global_encode_fn() noexcept {
  return inject_state().encode_fn.load(std::memory_order_acquire);
}

inline VisionEncoder* global_encoder() noexcept {
  return inject_state().encoder.load(std::memory_order_acquire);
}

inline void set_active_embeddings(std::vector<float> emb, std::uint32_t n_tokens,
                                  std::uint32_t dim) {
  VisionInjectState& s = inject_state();
  std::lock_guard<std::mutex> lk(s.mu);
  s.active_embeddings = std::move(emb);
  s.active_tokens = n_tokens;
  s.active_dim = dim;
  s.has_active.store(n_tokens > 0 && dim > 0 &&
                         s.active_embeddings.size() >= static_cast<std::size_t>(n_tokens) * dim,
                     std::memory_order_release);
}

inline void clear_active_embeddings() noexcept {
  VisionInjectState& s = inject_state();
  std::lock_guard<std::mutex> lk(s.mu);
  s.active_embeddings.clear();
  s.active_tokens = 0;
  s.active_dim = 0;
  s.has_active.store(false, std::memory_order_release);
  s.active_grid_h.store(0, std::memory_order_relaxed);
  s.active_grid_w.store(0, std::memory_order_relaxed);
  s.active_mrope_delta.store(0, std::memory_order_relaxed);
}

inline bool has_active_embeddings() noexcept {
  return inject_state().has_active.load(std::memory_order_relaxed);
}

inline int active_mrope_delta() noexcept {
  return inject_state().active_mrope_delta.load(std::memory_order_relaxed);
}

/// 为包含 <|image_pad|> 的 prefill 序列构建 3D M-RoPE [T, H, W] 位置数组。
/// 返回是否存在视觉 token；若存在，同时记录 mrope_delta = end_logical_pos - (pos_base + ntok)。
inline bool build_mrope_positions(const std::vector<int>& tokens, std::int64_t pos_base,
                                  std::vector<std::int32_t>& out_thw, int* out_delta = nullptr) {
  bool any_img = false;
  for (int t : tokens) {
    if (t == kImagePadTokenId) { any_img = true; break; }
  }
  if (!any_img) return false;
  VisionInjectState& s = inject_state();
  const std::uint32_t gh_hint = s.active_grid_h.load(std::memory_order_relaxed);
  const std::uint32_t gw_hint = s.active_grid_w.load(std::memory_order_relaxed);

  out_thw.resize(tokens.size() * 3u);
  std::int64_t cur = pos_base;
  std::size_t i = 0;
  while (i < tokens.size()) {
    if (tokens[i] == kImagePadTokenId) {
      std::size_t j = i;
      while (j < tokens.size() && tokens[j] == kImagePadTokenId) ++j;
      const std::size_t run = j - i;
      std::size_t gh = gh_hint, gw = gw_hint;
      if (gh == 0 || gw == 0 || gh * gw != run) {
        std::size_t sq = 1;
        while ((sq + 1) * (sq + 1) <= run) ++sq;
        if (sq * sq == run) {
          gh = gw = sq;
        } else {
          gh = 1;
          gw = run;
        }
      }
      for (std::size_t k = 0; k < run; ++k) {
        const std::size_t r = k / gw;
        const std::size_t c = k % gw;
        out_thw[(i + k) * 3u + 0] = static_cast<std::int32_t>(cur);
        out_thw[(i + k) * 3u + 1] = static_cast<std::int32_t>(cur + r);
        out_thw[(i + k) * 3u + 2] = static_cast<std::int32_t>(cur + c);
      }
      cur += static_cast<std::int64_t>(gh > gw ? gh : gw);
      i = j;
    } else {
      out_thw[i * 3u + 0] = static_cast<std::int32_t>(cur);
      out_thw[i * 3u + 1] = static_cast<std::int32_t>(cur);
      out_thw[i * 3u + 2] = static_cast<std::int32_t>(cur);
      ++cur;
      ++i;
    }
  }
  const int delta = static_cast<int>(cur - (pos_base + static_cast<std::int64_t>(tokens.size())));
  s.active_mrope_delta.store(delta, std::memory_order_relaxed);
  if (out_delta) *out_delta = delta;
  return true;
}

/// 返回第 idx 个视觉 token 的 [expected_dim] FP32 嵌入指针；不匹配或越界返回 nullptr。
inline const float* lookup_active_embedding(std::size_t idx, std::uint32_t expected_dim) noexcept {
  VisionInjectState& s = inject_state();
  if (!s.has_active.load(std::memory_order_acquire)) return nullptr;
  std::lock_guard<std::mutex> lk(s.mu);
  if (idx >= s.active_tokens || s.active_dim != expected_dim) return nullptr;
  return s.active_embeddings.data() + idx * expected_dim;
}

/// 方便 HTTP 请求线程在 eng.generate() 作用域内激活/自动清理的 RAII 守卫。
class VisionEmbedScope {
 public:
  VisionEmbedScope(const std::vector<float>& emb, std::uint32_t n_tok, std::uint32_t dim) {
    if (n_tok > 0 && dim > 0 && emb.size() >= static_cast<std::size_t>(n_tok) * dim) {
      set_active_embeddings(emb, n_tok, dim);
      armed_ = true;
    }
  }
  ~VisionEmbedScope() {
    if (armed_) clear_active_embeddings();
  }
  VisionEmbedScope(const VisionEmbedScope&) = delete;
  VisionEmbedScope& operator=(const VisionEmbedScope&) = delete;

 private:
  bool armed_ = false;
};

}  // namespace pt10::vision
