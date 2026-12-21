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
}

inline bool has_active_embeddings() noexcept {
  return inject_state().has_active.load(std::memory_order_relaxed);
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
