// SPDX-License-Identifier: Apache-2.0
// PLE 前向 API 的 CPU 参考实现（owner: w-kvple2，M2-4 T-4）。
// 语义逐项对齐 ninfer-t10（见 ple_forward.hpp 头部 provenance）：
//   * 哈希常量派生 / row id：src/models/qwen4_exp/ngram_hash.cpp:13-74, :76-114, :116-133,
//     :135-137, :139-181
//   * qwen4exp 默认常量：src/models/qwen4_exp/load/gguf_native.cpp:153-162
//   * PLE block 公式：include/ninfer/ops/ple_inject.h:19-37、
//     src/ops/ple_inject/ple_inject.cu:59-158
// 本文件只做主机 CPU 参考与元数据读取，不依赖 CUDA（GPU 查表在 ple_cuda.cu）。
#include "ple_forward.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "ple_internal.hpp"
#include "pt10/gguf.hpp"

namespace pt10::ple {
namespace {

using u64 = std::uint64_t;

// ---- 与 ninfer-t10 ngram_hash.cpp:13-74 同式的无 128-bit 模乘 / 素性判定 ----

u64 mul_mod(u64 a, u64 b, u64 m) {
  a %= m;
  b %= m;
  if (a < (1ULL << 32U) && b < (1ULL << 32U)) return a * b % m;
  u64 result = 0;
  while (b != 0) {
    if (b & 1U) result = result >= m - a ? result - (m - a) : result + a;
    a = a >= m - a ? a - (m - a) : a + a;
    b >>= 1U;
  }
  return result;
}

u64 pow_mod(u64 base, u64 exponent, u64 m) {
  u64 result = 1;
  base %= m;
  while (exponent != 0) {
    if (exponent & 1U) result = mul_mod(result, base, m);
    base = mul_mod(base, base, m);
    exponent >>= 1U;
  }
  return result;
}

bool is_prime(u64 n) {
  if (n < 2) return false;
  for (const u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL,
                      37ULL}) {
    if (n % p == 0) return n == p;
  }
  u64 d = n - 1;
  unsigned s = 0;
  while ((d & 1U) == 0) {
    d >>= 1U;
    ++s;
  }
  for (const u64 a : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL,
                      37ULL}) {
    u64 x = pow_mod(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool composite = true;
    for (unsigned r = 1; r < s; ++r) {
      x = mul_mod(x, x, n);
      if (x == n - 1) {
        composite = false;
        break;
      }
    }
    if (composite) return false;
  }
  return true;
}

u64 splitmix64(u64 value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

[[noreturn]] void bad(const char* what, const std::string& detail = {}) {
  throw Error(Error::Code::InvalidArgument, what, detail);
}

void require_non_null(const void* p, const char* what) {
  if (p == nullptr) bad("PLE forward: null pointer", what);
}

}  // namespace

// ---------------------------------------------------------------------------
// n-gram 哈希常量 / 上下文 / row id
// ---------------------------------------------------------------------------

PleNgramConstants derive_ple_ngram_constants(const PleNgramSpec& spec) {
  if (spec.vocab_size == 0 || spec.ngram_size < 2 || spec.heads_per_ngram == 0 ||
      spec.vocab_base < 2 || spec.divisible_by == 0) {
    bad("PLE n-gram: invalid specification");
  }
  PleNgramConstants out;
  out.order = spec.ngram_size;
  out.heads_per_order = spec.heads_per_ngram;

  // 每个乘子都保证 token * multiplier < 2^63：参考实现的 signed 64-bit 乘法/异或与这里的
  // unsigned 运算一致（ninfer-t10 ngram_hash.cpp:76-114）。
  constexpr u64 kMaxLong = static_cast<u64>(std::numeric_limits<std::int64_t>::max());
  const u64 half = (kMaxLong / spec.vocab_size) / 2;
  const u64 base_seed = spec.seed + 10007ULL * spec.ple_layer_index;
  for (std::uint32_t i = 0; i < spec.ngram_size; ++i) {
    const u64 mixed = splitmix64(base_seed + 0x9E3779B97F4A7C15ULL * (i + 1ULL));
    out.multipliers.push_back(2 * (mixed % half) + 1);
  }

  // 该 PLE 层的第 h 个 head 取 base 之上第 (global head + 1) 个素数，使各层 head 模数不同。
  const std::uint32_t heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
  const u64 skip = static_cast<u64>(spec.ple_layer_index) * heads;
  u64 candidate = spec.vocab_base;
  for (u64 found = 0; found < skip + heads; ++candidate) {
    if (!is_prime(candidate)) continue;
    if (found++ >= skip) out.head_vocab.push_back(candidate);
  }
  u64 offset = 0;
  for (const u64 vocab : out.head_vocab) {
    out.head_offset.push_back(offset);
    if (offset > std::numeric_limits<u64>::max() - vocab) {
      bad("PLE n-gram: table rows overflow");
    }
    offset += vocab;
  }
  out.rows = (offset + spec.divisible_by - 1) / spec.divisible_by * spec.divisible_by;
  return out;
}

std::uint64_t ple_ngram_fingerprint(const PleNgramConstants& constants) {
  u64 hash = 0xcbf29ce484222325ULL;
  const auto feed = [&](u64 value) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      hash ^= (value >> (8U * byte)) & 0xffU;
      hash *= 0x100000001b3ULL;
    }
  };
  feed(constants.order);
  feed(constants.heads_per_order);
  for (const auto* values :
       {&constants.multipliers, &constants.head_vocab, &constants.head_offset}) {
    feed(values->size());
    for (const u64 value : *values) feed(value);
  }
  feed(constants.rows);
  return hash;
}

PleNgramContext PleNgramContext::sequence_start(const PleNgramConstants& constants,
                                                std::int32_t eos) {
  if (constants.order < 2) bad("PLE n-gram: order must be >= 2");
  return PleNgramContext{std::vector<std::int32_t>(constants.order - 1, eos)};
}

void ple_ngram_row_ids(const PleNgramConstants& constants, const std::int32_t* tokens,
                       std::size_t n_tokens, std::int32_t eos, std::uint32_t vocab_size,
                       PleNgramContext& context, std::uint64_t* rows) {
  const std::uint32_t heads = constants.heads();
  if (context.previous.size() + 1 != constants.order ||
      constants.multipliers.size() != constants.order ||
      heads != (constants.order - 1) * constants.heads_per_order) {
    bad("PLE n-gram: context does not match the constants");
  }
  if (n_tokens != 0 && (tokens == nullptr || rows == nullptr)) {
    bad("PLE n-gram: null tokens/rows pointer");
  }
  if (eos < 0 || static_cast<std::uint32_t>(eos) >= vocab_size) {
    bad("PLE n-gram: EOS outside the vocabulary");
  }
  std::vector<std::int32_t> window(constants.order);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    const std::int32_t token = tokens[t];
    if (token < 0 || static_cast<std::uint32_t>(token) >= vocab_size) {
      bad("PLE n-gram: token outside the vocabulary", std::to_string(token));
    }
    window[0] = token;
    bool cut = false;
    for (std::uint32_t s = 1; s < constants.order; ++s) {
      const std::int32_t previous = context.previous[s - 1];
      window[s] = cut ? eos : previous;
      cut = cut || previous == eos;
    }
    u64 mixed = static_cast<u64>(window[0]) * constants.multipliers[0];
    for (std::uint32_t order = 2; order <= constants.order; ++order) {
      mixed ^= static_cast<u64>(window[order - 1]) * constants.multipliers[order - 1];
      for (std::uint32_t slot = 0; slot < constants.heads_per_order; ++slot) {
        const std::uint32_t head = (order - 2) * constants.heads_per_order + slot;
        rows[t * heads + head] = mixed % constants.head_vocab[head] + constants.head_offset[head];
      }
    }
    for (std::uint32_t s = constants.order - 1; s > 1; --s) {
      context.previous[s - 1] = context.previous[s - 2];
    }
    context.previous[0] = token;
  }
}

PleNgramSpec ple_ngram_spec_from_gguf(const GgufFile& file, std::uint32_t vocab_size) {
  if (!file.has("qwen4exp.ple.ngram_size")) {
    throw Error(Error::Code::Contract, "PLE: GGUF has no qwen4exp.ple.ngram_size",
                file.path());
  }
  PleNgramSpec s;
  s.vocab_size = vocab_size;
  s.ngram_size = static_cast<std::uint32_t>(file.get_i64("qwen4exp.ple.ngram_size", 0));
  s.heads_per_ngram =
      static_cast<std::uint32_t>(file.get_i64("qwen4exp.ple.heads_per_ngram", 0));
  if (s.ngram_size < 2 || s.heads_per_ngram == 0) {
    throw Error(Error::Code::Contract, "PLE: invalid qwen4exp.ple.* metadata",
                "ngram_size=" + std::to_string(s.ngram_size) +
                    " heads_per_ngram=" + std::to_string(s.heads_per_ngram));
  }
  // 常量默认值来自 ninfer-t10 gguf_native.cpp:159-161（qwen4exp 硬编码，不读 GGUF 键）。
  s.ple_layer_index = 0;  // 单 PLE 层列表中的 0-based 位置
  s.vocab_base = 10000000;
  s.divisible_by = 512;
  s.seed = 1234;
  return s;
}

PleNgramConstants ple_qwen4exp_ngram_constants(std::uint32_t vocab_size, std::uint32_t ngram_size,
                                               std::uint32_t heads_per_ngram,
                                               std::uint32_t ple_layer_index) {
  const auto env_u64 = [](const char* name, std::uint64_t fallback) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0' || errno != 0) return fallback;
    return static_cast<std::uint64_t>(v);
  };
  PleNgramSpec spec;
  spec.vocab_size = vocab_size;
  spec.ngram_size = ngram_size;
  spec.heads_per_ngram = heads_per_ngram;
  spec.ple_layer_index = ple_layer_index;
  // 默认值与 ple_ngram_spec_from_gguf / ninfer-t10 gguf_native.cpp:153-162 一致。
  spec.vocab_base = env_u64("PT10_GPU_PLE_NGRAM_VOCAB_BASE", 10000000ULL);
  spec.divisible_by = env_u64("PT10_GPU_PLE_NGRAM_DIVISIBLE_BY", 512ULL);
  spec.seed = env_u64("PT10_GPU_PLE_NGRAM_SEED", 1234ULL);
  return derive_ple_ngram_constants(spec);
}

PleNgramConstants ple_ngram_constants_from_gguf(const GgufFile& file, std::uint32_t vocab_size) {
  PleNgramConstants c = derive_ple_ngram_constants(ple_ngram_spec_from_gguf(file, vocab_size));
  // 交叉校验：checkpoint 里存的 head_vocab_sizes / head_offsets 必须与派生值相等
  // （ninfer-t10 tools/convert/qwen4_exp_gguf.py:1289-1300 check_hash_constants 同口径）。
  const auto hv = file.get_i32_array("qwen4exp.ple.head_vocab_sizes");
  if (!hv.empty()) {
    if (hv.size() != c.head_vocab.size()) {
      throw Error(Error::Code::Contract, "PLE: head_vocab_sizes length differs",
                  std::to_string(hv.size()) + " vs " + std::to_string(c.head_vocab.size()));
    }
    for (std::size_t i = 0; i < hv.size(); ++i) {
      if (hv[i] < 0 ||
          static_cast<std::uint64_t>(static_cast<std::int64_t>(hv[i])) != c.head_vocab[i]) {
        throw Error(Error::Code::Contract, "PLE: head_vocab_sizes differs from derived hash",
                    "head " + std::to_string(i));
      }
    }
  }
  const auto ho = file.get_i32_array("qwen4exp.ple.head_offsets");
  if (!ho.empty()) {
    if (ho.size() != c.head_offset.size()) {
      throw Error(Error::Code::Contract, "PLE: head_offsets length differs",
                  std::to_string(ho.size()) + " vs " + std::to_string(c.head_offset.size()));
    }
    for (std::size_t i = 0; i < ho.size(); ++i) {
      if (ho[i] < 0 ||
          static_cast<std::uint64_t>(static_cast<std::int64_t>(ho[i])) != c.head_offset[i]) {
        throw Error(Error::Code::Contract, "PLE: head_offsets differs from derived hash",
                    "head " + std::to_string(i));
      }
    }
  }
  // layer_multipliers 是 64-bit 数组；冻结 GgufFile 只暴露 i32 视图（GgufFile::get_i32_array
  // 会把每个 int64 截成 int32），这里仅用长度 + 截断值做部分一致性检查；完整 64-bit 值见
  // tests/ple/test_ple_forward.cpp 的 real-spec 常量锚点。
  const auto lm = file.get_i32_array("qwen4exp.ple.layer_multipliers");
  if (!lm.empty()) {
    if (lm.size() != c.multipliers.size()) {
      throw Error(Error::Code::Contract, "PLE: layer_multipliers length differs",
                  std::to_string(lm.size()) + " vs " + std::to_string(c.multipliers.size()));
    }
    for (std::size_t i = 0; i < lm.size(); ++i) {
      if (lm[i] != static_cast<std::int32_t>(c.multipliers[i])) {
        throw Error(Error::Code::Contract,
                    "PLE: layer_multipliers low 32 bits differ from derived hash",
                    "index " + std::to_string(i));
      }
    }
  }
  return c;
}

// ---------------------------------------------------------------------------
// 查表 + 拼接
// ---------------------------------------------------------------------------

void ple_lookup_rows_f32_cpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                             float* out) {
  ple_lookup_rows_cpu(table, row_ids, n, out);
}

void ple_ngram_embed_cpu(const PleTable& table, const PleNgramConstants& constants,
                         const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                         std::uint32_t vocab_size, PleNgramContext& context, float* out) {
  if (!table.valid()) bad("PLE embed: table is not open");
  const std::uint32_t heads = constants.heads();
  if (heads == 0) bad("PLE embed: constants have no heads");
  if (n_tokens != 0 && out == nullptr) bad("PLE embed: null output");
  std::vector<std::uint64_t> ids(n_tokens * heads);
  ple_ngram_row_ids(constants, tokens, n_tokens, eos, vocab_size, context, ids.data());
  if (!ids.empty()) {
    ple_lookup_rows_cpu(table, ids.data(), ids.size(), out);
  }
}

// ---------------------------------------------------------------------------
// 投影与注入（CPU 参考）
// ---------------------------------------------------------------------------

void ple_linear_cpu(const float* x, const float* w, std::uint32_t out_dim, std::uint32_t in_dim,
                    float* out) {
  require_non_null(x, "linear x");
  require_non_null(w, "linear w");
  require_non_null(out, "linear out");
  for (std::uint32_t o = 0; o < out_dim; ++o) {
    const float* row = w + static_cast<std::size_t>(o) * in_dim;
    double sum = 0.0;
    for (std::uint32_t i = 0; i < in_dim; ++i) sum += static_cast<double>(row[i]) * x[i];
    out[o] = static_cast<float>(sum);
  }
}

void ple_project_cpu(const float* emb, std::uint32_t embed_dim, const float* key_w,
                     const float* value_w, std::uint32_t streams, std::uint32_t hidden,
                     float* key_out, float* value_out) {
  require_non_null(emb, "project emb");
  require_non_null(key_w, "project key_w");
  require_non_null(value_w, "project value_w");
  require_non_null(key_out, "project key_out");
  require_non_null(value_out, "project value_out");
  if (streams == 0 || hidden == 0 || embed_dim == 0) bad("project: zero dimension");
  ple_linear_cpu(emb, key_w, streams * hidden, embed_dim, key_out);
  ple_linear_cpu(emb, value_w, hidden, embed_dim, value_out);
}

void ple_inject_cpu(float* stack, const float* key, const float* value,
                    const PleInjectWeightsF32& weights, std::uint32_t streams,
                    std::uint32_t hidden, std::uint32_t taps, std::uint32_t dilation, float eps,
                    float* history) {
  require_non_null(stack, "inject stack");
  require_non_null(key, "inject key");
  require_non_null(value, "inject value");
  require_non_null(weights.norm_key, "inject norm_key");
  require_non_null(weights.norm_query, "inject norm_query");
  require_non_null(weights.norm_conv, "inject norm_conv");
  require_non_null(weights.conv, "inject conv");
  if (streams == 0 || hidden == 0 || taps == 0 || dilation == 0) {
    bad("inject: zero dimension");
  }
  if (!(eps > 0.0f)) bad("inject: eps must be positive");
  const std::size_t width = static_cast<std::size_t>(streams) * hidden;
  const std::size_t hist_len = static_cast<std::size_t>(taps - 1) * dilation;
  if (hist_len != 0) require_non_null(history, "inject history");

  const double offset = weights.unit_offset ? 1.0 : 0.0;
  const double inv_sqrt_hidden = 1.0 / std::sqrt(static_cast<double>(hidden));

  // groupnorm 逐流：x[c,d] / sqrt(mean_d x^2 + eps) * (offset + w[c*hidden+d])。
  const auto groupnorm = [&](const float* x, const float* w, std::vector<double>& out) {
    for (std::uint32_t c = 0; c < streams; ++c) {
      const std::size_t base = static_cast<std::size_t>(c) * hidden;
      double squares = 0.0;
      for (std::uint32_t d = 0; d < hidden; ++d) {
        const double v = x[base + d];
        squares += v * v;
      }
      const double scale = 1.0 / std::sqrt(squares / static_cast<double>(hidden) +
                                            static_cast<double>(eps));
      for (std::uint32_t d = 0; d < hidden; ++d) {
        out[base + d] = static_cast<double>(x[base + d]) * scale *
                        (offset + static_cast<double>(w[base + d]));
      }
    }
  };

  std::vector<double> k(width), q(width), normalized(width), gates(streams);
  groupnorm(key, weights.norm_key, k);
  groupnorm(stack, weights.norm_query, q);

  double value_squares = 0.0;
  for (std::uint32_t d = 0; d < hidden; ++d) {
    const double v = value[d];
    value_squares += v * v;
  }
  const double value_mean_square = value_squares / static_cast<double>(hidden);

  for (std::uint32_t c = 0; c < streams; ++c) {
    const std::size_t base = static_cast<std::size_t>(c) * hidden;
    double dot = 0.0;
    for (std::uint32_t d = 0; d < hidden; ++d) dot += k[base + d] * q[base + d];
    const double s = dot * inv_sqrt_hidden;
    const double signed_root =
        s == 0.0 ? 0.0 : std::copysign(std::sqrt(std::max(std::fabs(s), 1e-6)), s);
    const double g = 1.0 / (1.0 + std::exp(-signed_root));
    gates[c] = g;
    const double conv_scale = 1.0 / std::sqrt(g * g * value_mean_square +
                                               static_cast<double>(eps));
    for (std::uint32_t d = 0; d < hidden; ++d) {
      const double gv = g * static_cast<double>(value[d]);
      normalized[base + d] = gv * conv_scale *
                             (offset + static_cast<double>(weights.norm_conv[base + d]));
    }
  }

  for (std::uint32_t c = 0; c < streams; ++c) {
    const std::size_t base = static_cast<std::size_t>(c) * hidden;
    for (std::uint32_t d = 0; d < hidden; ++d) {
      const std::size_t ch = base + d;
      double sum = 0.0;
      for (std::uint32_t j = 0; j < taps; ++j) {
        double nval = 0.0;
        if (j + 1 == taps) {
          nval = normalized[ch];
        } else if (hist_len != 0) {
          // t=0 时第 j 个 tap 位置为 -(taps-1-j)*dilation；history 行号 = hist_len + pos
          // = dilation*j（oldest first）。
          nval = static_cast<double>(history[static_cast<std::size_t>(j) * dilation * width + ch]);
        }
        sum += static_cast<double>(weights.conv[ch * taps + j]) * nval;
      }
      const double convolved = sum / (1.0 + std::exp(-sum));  // silu(sum) = sum*sigmoid(sum)
      const double gval = gates[c] * static_cast<double>(value[d]);
      stack[ch] = static_cast<float>(static_cast<double>(stack[ch]) + (gval + convolved));
    }
  }

  if (hist_len != 0) {
    for (std::size_t r = 0; r + 1 < hist_len; ++r) {
      for (std::size_t ch = 0; ch < width; ++ch) {
        history[r * width + ch] = history[(r + 1) * width + ch];
      }
    }
    for (std::size_t ch = 0; ch < width; ++ch) {
      history[(hist_len - 1) * width + ch] = static_cast<float>(normalized[ch]);
    }
  }
}

void ple_block_cpu(float* stack, const float* emb, const PleInjectWeightsF32& weights,
                   std::uint32_t streams, std::uint32_t hidden, std::uint32_t embed_dim,
                   std::uint32_t taps, std::uint32_t dilation, float eps, float* history) {
  require_non_null(weights.key, "block key weight");
  require_non_null(weights.value, "block value weight");
  const std::size_t width = static_cast<std::size_t>(streams) * hidden;
  std::vector<float> key(width), value(hidden);
  ple_project_cpu(emb, embed_dim, weights.key, weights.value, streams, hidden, key.data(),
                  value.data());
  ple_inject_cpu(stack, key.data(), value.data(), weights, streams, hidden, taps, dilation, eps,
                 history);
}

}  // namespace pt10::ple
