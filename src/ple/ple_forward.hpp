// SPDX-License-Identifier: Apache-2.0
// PLE 前向可调用 API（owner: w-kvple2，M2-4 T-4）：
//   n-gram 哈希常量/上下文与 row id → 查表（Q8_0 行解码，CPU 参考 + 可选朴素 GPU）
//   → key/value projection → PLE block 注注入（纯函数 CPU 参考，供 gpu_model 对拍）。
//
// 语义来源（全部来自 ninfer-t10，未自行发明）：
//   * n-gram 哈希常量派生与 row id：src/models/qwen4_exp/ngram_hash.cpp:13-74（mul_mod/pow_mod/
//     is_prime/splitmix64）、:76-114（derive_ngram_hash_constants）、:116-133（fingerprint）、
//     :135-137（sequence_start）、:139-181（ngram_row_ids：EOS 截断上下文、order 2..ngram_size 的
//     head 选择）；转换器独立重写 tools/convert/qwen4_exp.py:418-467 同式。
//   * qwen4exp 默认常量：src/models/qwen4_exp/load/gguf_native.cpp:153-162
//     （ngram_vocab_size_base=10000000、make_ngram_vocab_size_divisible_by=512、ngram_seed=1234）。
//   * 每个 head 的行宽与 ple_embed_dim：gguf_native.cpp:154-155
//     `ple_embed_dim = embedding_length_per_layer_input * (ngram_size-1) * heads_per_ngram`；
//     Qwen4-35B-A3B 真实值 128 * 2 * 8 = 2048（16 heads × 128 列）。表 per_layer_token_embd.weight
//     Q8_0 [128 cols × 160,003,584 rows]，每行 136 B。
//   * 行拼接布局 head-slowest：src/ops/ple_inject/ngram_rows.cu:150-176（rows 顺序
//     token-major/head-major，解码后 embedding[t] = concat_h table[row[t, h]]，head h 占
//     [h*cols, (h+1)*cols)）。
//   * PLE block 公式：include/ninfer/ops/ple_inject.h:19-37 与 src/ops/ple_inject/ple_inject.cu
//     （:59-109 gate 归一化/signed-sqrt、:117-143 depthwise dilated causal conv + stack 更新、
//     :145-158 history 推进；norm_unit_offset 默认 true，config.cpp:104 / config.h:118）。
//
// 注入位点（ninfer-t10 src/models/qwen4_exp/executor.cpp:8575-8605 run_ple；maintainer doc
// docs/maintainer/qwen4-exp-model.md §1.4）：只作用于 `qwen4exp.ple.layers` 指定的层（真实
// [1] → blk.1，0-based）。在该层 **attention HC read 之前**，把 PLE 贡献加到全部 HC 残差流：
//   R[c, d] += G[c, d] + conv[c, d]     (R = [HC=4, hidden=2048] stream-major 多流栈)
// key = key_proj @ emb、value = value_proj @ emb，emb 是 n-gram 查表的 2048 维 head-slowest
// 拼接（16 × 128）。`history` [history_len=(taps-1)*dilation=9, 4*hidden] FP32 与 n-gram
// `PleNgramContext`（最近 order-1 个 token id）都是每序列递归状态：重置时 history 全 0、
// context = sequence_start(..., eos=248044)。
//
// 真实 `qwen4exp.ple.layer_multipliers` 是 n-gram 哈希的 3 个位置乘子（ngram_hash.cpp:85-93），
// **不是** PLE 输出的层缩放；前向里没有 per-layer 输出乘子，唯一缩放是 PLE block 的 gate
// `sigmoid(sign(s)*sqrt(max(|s|,1e-6)))`。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pt10/ple.hpp"

namespace pt10 {
class GgufFile;
}

namespace pt10::ple {

// ---------------------------------------------------------------------------
// n-gram 哈希常量与 row id
// ---------------------------------------------------------------------------

/// 派生 n-gram 哈希常量的输入（对应 ninfer-t10 NgramHashSpec / ngram_hash.h:13-24）。
struct PleNgramSpec {
  std::uint32_t vocab_size = 0;       ///< 词表大小；约束乘子（真实 248320）
  std::uint32_t ngram_size = 3;       ///< 最大 order；order 2..ngram_size 被哈希
  std::uint32_t heads_per_ngram = 8;  ///< 每个 order 的 head 数
  std::uint32_t ple_layer_index = 0;  ///< 在 PLE 层列表中的 0-based 位置（单层真实=0）
  std::uint64_t vocab_base = 10000000;  ///< 每个 head 的表大小 = 从它起下一个素数
  std::uint64_t divisible_by = 512;     ///< 表总行数向上取整到它的倍数
  std::uint64_t seed = 1234;
};

/// 可复算的哈希常量（与 ninfer-t10 NgramHashConstants 同构）。
struct PleNgramConstants {
  std::uint32_t order = 0;                        ///< ngram_size
  std::uint32_t heads_per_order = 0;              ///< heads_per_ngram
  std::vector<std::uint64_t> multipliers;         ///< [order]，新→旧（即 GGUF layer_multipliers）
  std::vector<std::uint64_t> head_vocab;          ///< [heads]，每个 head 的素数词表大小
  std::vector<std::uint64_t> head_offset;         ///< [heads]，每个 head 的起始行
  std::uint64_t rows = 0;                         ///< 表行数（补齐到 divisible_by 的倍数）

  std::uint32_t heads() const noexcept {
    return static_cast<std::uint32_t>(head_vocab.size());
  }
};

/// 按 ninfer-t10 ngram_hash.cpp:76-114 派生常量。非法 spec 抛 Error{InvalidArgument}。
PleNgramConstants derive_ple_ngram_constants(const PleNgramSpec& spec);

/// FNV-1a 64 指纹（与 ngram_hash.cpp:116-133 同式；记录/比对哈希常量用）。
std::uint64_t ple_ngram_fingerprint(const PleNgramConstants& constants);

/// EOS 截断上下文：previous 为最近的 order-1 个前驱 token，新→旧；
/// 序列起点由 sequence_start 填满 EOS（ninfer-t10 ngram_hash.cpp:135-137、1.4.2 节）。
struct PleNgramContext {
  std::vector<std::int32_t> previous;
  static PleNgramContext sequence_start(const PleNgramConstants& constants, std::int32_t eos);
};

/// 为 n_tokens 个 token 写 row id（token-major，每 token constants.heads() 个）。
/// rows 大小必须 == n_tokens * constants.heads()。推进 context 越过这些 token。
/// EOS 截断语义与 ninfer-t10 ngram_hash.cpp:139-181 逐句一致：当前 token 自己的 EOS 不截断
/// 自己的上下文；任一前驱是 EOS 时，它和更旧的前驱都读作 EOS。
void ple_ngram_row_ids(const PleNgramConstants& constants, const std::int32_t* tokens,
                       std::size_t n_tokens, std::int32_t eos, std::uint32_t vocab_size,
                       PleNgramContext& context, std::uint64_t* rows);

/// 从 qwen4exp text 分片 GGUF metadata 读取 PLE 哈希参数：
/// qwen4exp.ple.ngram_size / heads_per_ngram；常量用 gguf_native.cpp:153-162 的默认
/// （vocab_base=10,000,000、divisible_by=512、seed=1234），ple_layer_index=0（单 PLE 层）。
/// vocab_size 由调用方传入（Profile::vocab；GgufFile 没有轻量的 vocab 计数接口）。
/// 缺 qwen4exp.ple.ngram_size 等键抛 Error{Contract}。
PleNgramSpec ple_ngram_spec_from_gguf(const GgufFile& file, std::uint32_t vocab_size);

/// 派生常量并与 GGUF 里存的 qwen4exp.ple.{head_offsets,head_vocab_sizes} 交叉校验（存在时）。
/// 注：layer_multipliers 在 GGUF 里是 64-bit 数组，而冻结的 GgufFile 只暴露 get_i32_array
/// （截断成 int32）——这里只核对长度并对低 32 位做部分比对；完整 64-bit 相等已用原始 header
/// 实测确认（见 tests/ple/test_ple_forward.cpp 的 real spec 常量锚点）。
PleNgramConstants ple_ngram_constants_from_gguf(const GgufFile& file, std::uint32_t vocab_size);

/// M4-5 additive：按 qwen4exp 默认（vocab_base=10000000、divisible_by=512、seed=1234）
/// 派生常量（与 ple_ngram_spec_from_gguf 同源）。GPU/CPU 前向接入 PLE 时从 profile/权重
/// 几何得到 (vocab_size, ngram_size, heads_per_ngram, ple_layer_index) 后调用，保证两路
/// 常量一致。
/// 合成小表测试可经环境变量覆盖（仅测试/合成几何用，真实 bundle 不设）：
///   PT10_GPU_PLE_NGRAM_VOCAB_BASE / PT10_GPU_PLE_NGRAM_DIVISIBLE_BY / PT10_GPU_PLE_NGRAM_SEED
PleNgramConstants ple_qwen4exp_ngram_constants(std::uint32_t vocab_size, std::uint32_t ngram_size,
                                               std::uint32_t heads_per_ngram,
                                               std::uint32_t ple_layer_index);

// ---------------------------------------------------------------------------
// 查表（Q8_0 行解码）+ head-slowest 拼接
// ---------------------------------------------------------------------------

/// 查 n 行并按 Q8_0 解码为 F32，out 大小 n × table.columns()。
void ple_lookup_rows_f32_cpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                             float* out);

/// n 个行号按顺序解码到 out：out[r*cols + j] == table[row_ids[r]][j]。
/// 当 row_ids 按 token-major/head-major 排列（每 token heads 个）时，out 的前
/// heads*cols 段就是 head-slowest 的 emb[t]（head h 占 [h*cols, (h+1)*cols)）。
/// 完整 n-gram 查表（CPU 参考）：算 row id（推进 ctx）→ 查表解码 → head-slowest emb。
/// out 大小 n_tokens × constants.heads() × table.columns()。要求 table.valid()。
void ple_ngram_embed_cpu(const PleTable& table, const PleNgramConstants& constants,
                         const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                         std::uint32_t vocab_size, PleNgramContext& context, float* out);

// ---------------------------------------------------------------------------
// PLE block 投影与注入（CPU 参考，纯函数式，供 gpu_model 对拍）
// ---------------------------------------------------------------------------

/// 参考线性层：out[o] = sum_i w[o*in_dim + i] * x[i]；w 行主序 [out_dim, in_dim]。
/// CPU 参考内部用 double 累加，结果写 float。
void ple_linear_cpu(const float* x, const float* w, std::uint32_t out_dim, std::uint32_t in_dim,
                    float* out);

/// key = key_w @ emb → [streams*hidden]；value = value_w @ emb → [hidden]。
/// key_w 行主序 [streams*hidden, embed_dim]，value_w 行主序 [hidden, embed_dim]。
void ple_project_cpu(const float* emb, std::uint32_t embed_dim, const float* key_w,
                     const float* value_w, std::uint32_t streams, std::uint32_t hidden,
                     float* key_out, float* value_out);

/// PLE block 的 F32 权重（全部行主序、连续）。
struct PleInjectWeightsF32 {
  const float* key = nullptr;         ///< [streams*hidden, embed_dim]（ninfer: ple_key.weight）
  const float* value = nullptr;       ///< [hidden, embed_dim]（ple_value.weight）
  const float* norm_key = nullptr;    ///< [streams*hidden]（ple_norm_key.weight）
  const float* norm_query = nullptr;  ///< [streams*hidden]（ple_norm_query.weight）
  const float* norm_conv = nullptr;   ///< [streams*hidden]（ple_norm_conv.weight）
  const float* conv = nullptr;        ///< [streams*hidden, taps]，每通道 taps 连续、oldest first
  bool unit_offset = true;            ///< true: 零中心 RMSNorm gamma = 1 + w（qwen4exp 默认）
};

/// PLE block CPU 参考（单 token/位置）：
/// 输入 key [streams*hidden] 与 value [hidden] 是已投影后的张量（ninfer ops::ple_inject 的入参），
/// stack [streams*hidden] 为残差栈（stream-major：stack[c*hidden+d]），
/// history [history_len, streams*hidden] 为前 history_len=(taps-1)*dilation 个位置的 normalized G
/// （位置主序、oldest first、序列起点全 0）。
///   k = groupnorm(key, norm_key); q = groupnorm(stack, norm_query)
///   s[c] = dot(k[c], q[c]) / sqrt(hidden); s' = sign(s)*sqrt(max(|s|, 1e-6))
///   G[c,d] = sigmoid(s'[c]) * value[d]; N = groupnorm(G, norm_conv)
///   conv[c,d] = silu(sum_j conv[c*hidden+d, j] * N_{t - dilation*(taps-1-j)}[c,d])
///   stack[c,d] += G[c,d] + conv[c,d]   （只写 stack，不回写 key/value）
/// 并把 history 推进一个位置（末尾追加本次 N）。纯函数式：无全局状态，可重复调用对拍。
void ple_inject_cpu(float* stack, const float* key, const float* value,
                    const PleInjectWeightsF32& weights, std::uint32_t streams,
                    std::uint32_t hidden, std::uint32_t taps, std::uint32_t dilation, float eps,
                    float* history);

/// 组合便利接口：投影 emb → key/value，再调 ple_inject_cpu。
void ple_block_cpu(float* stack, const float* emb, const PleInjectWeightsF32& weights,
                   std::uint32_t streams, std::uint32_t hidden, std::uint32_t embed_dim,
                   std::uint32_t taps, std::uint32_t dilation, float eps, float* history);

// ---------------------------------------------------------------------------
// 可选 GPU 查表（朴素 Q8_0 行解码，正确性优先；实现在 ple_cuda.cu）
// ---------------------------------------------------------------------------

/// GPU 版查表：把 n 行的 Q8_0 原始字节（直接读 device_readable_base 的 pinned/mirror 窗口，
/// 若所有行都在窗口内；否则把选中行 H2D 暂存）交给朴素 kernel 解码成 F32 再 D2H 到 out。
/// 失败（无 CUDA 设备/参数不合法/CUDA 错误）返回 false 并写 err。
bool ple_lookup_rows_f32_gpu(const PleTable& table, const std::uint64_t* row_ids, std::size_t n,
                             float* out, std::string& err);

/// GPU 版 n-gram 查表：row id 在主机侧按 ple_ngram_row_ids 计算（推进 context）后走
/// ple_lookup_rows_f32_gpu；输出布局与 ple_ngram_embed_cpu 相同（head-slowest）。
bool ple_ngram_embed_gpu(const PleTable& table, const PleNgramConstants& constants,
                         const std::int32_t* tokens, std::size_t n_tokens, std::int32_t eos,
                         std::uint32_t vocab_size, PleNgramContext& context, float* out,
                         std::string& err);

}  // namespace pt10::ple
