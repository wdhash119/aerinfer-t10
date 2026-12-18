// SPDX-License-Identifier: Apache-2.0
// CPU 参考前向：完整 decoder block 的算子级参考实现（纯主机侧 F32，无 CUDA 依赖）。
//
// 范围与既定裁决（2026-12-17 协调器裁决，见看板 M-29 回复）：
//  - 前向只读 arch::Profile 与 ArchAdapter::tensor_name；不出现按模型名 / architecture 字符串的分支；
//    Qwen4ExpMoE 与 Qwen4Dense 走同一段前向代码（ffn 路径由 LayerKind / has_moe() / moe.first_layer 决定）。
//  - HC（hyper-connection）已纳入 v0（协调器 2026-12-17 改判）：Profile::has_hc() 为真时
//    前向走多流残差栈（宽度 = hc_count * hidden），语义按 ninfer-t10
//    include/ninfer/ops/hyper_connection.h:13-42 的契约公式实现（本项目侧逐条 provenance 与行号
//    见 hyper_connection.cpp 头注）。
//    **绝不静默地按单流残差算**：has_hc() 为真而 HC 张量缺失时抛 Error{Contract}（不回落）；
//    只有 has_hc() 为假的合成 Profile 才走单流残差路径。HC 已由 T-12 普查确认存在于真实 text GGUF
//    （hc_count=4, hc_lowrank=256, hidden=2048, 残差宽度 8192）。
//  - 本轮不接入 PLE 表 / n-gram hash 注入：保留 Profile 的 layer_has_ple，前向不做 PLE；
//    前向不读 ple.table_rows/cols，因此 text 分片读出 0 不会引发除法或误判。
//  - RoPE：对每个 head 的前 partial_rotary_dim 维做 split-half（NeoX）旋转，theta = rope_theta，
//    绝对位置、不做 scale（依据 ninfer-t10 src/ops/rmsnorm_rope/d256.cuh:51 "channel p pairs with p+32"
//    与 qwen4-35b-a3b.md："rotary base of 1e7 over 64 of 256 dimensions"）。metadata 里有
//    rope.dimension_sections=[11,11,10,0]（4 段，和=32=rotary_dim/2）；**单流文本下各 section
//    使用同一位置，sections 退化为普通 RoPE**，不是「模型没有 mrope」。
//  - QSA indexer：qsa_index_topk 当 budget；compress ratio provisional 常量 4
//    （来源 qwen4exp.attention.compress_ratios=4，config.cpp:141/271，config.h:196；
//    不取 qsa_index_rope_dim/qsa_index_heads）；block budget = qsa_index_topk / 4；
//    位置数 <= qsa_index_topk 时走稠密 fallback。
//  - GDN：beta = sigmoid(b)（gdn_gating_proj kernels:146）；A/衰减门
//    g = -exp(A_log) * softplus(a + dt_bias)（同文件 :143-145）；ssm_a 存 log 系数；
//    conv1d 后接 fused SiLU（causal_conv1d.cuh:3）；q/k 每头 L2 norm eps=1e-6（recurrent.cuh:90-96）；
//    state [gdn_num_v_heads, gdn_head_v, gdn_head_qk]；递推 alpha/beta 步
//    recurrent.cuh:151-163；输出 gated_rmsnorm 用 sigmoid 门（executor.cpp:7041）。
//  - MoE：softmax(或 exp 归一) 路由 top-k + renormalize + shared expert（sigmoid 门，moe_route.cu:240）。
//    n_group/topk_group 只在 Profile 提供该键时生效；真实 bundle 无 group 键（M-40），钟不走分组。
//  - RMSNorm：y = x * rsqrt(mean(x^2)+eps) * gamma，gamma 是可学权重（d128.cuh:36-40），
//    不是单位增益；逐层 input/post-attn norm 在真实 bundle 里就是 HC 的 8192 宽 norm
//    （hc_attn_norm/hc_ffn_norm），无普通 attn_norm/ffn_norm；output_hc_norm 也是 8192 宽，
//    不是 2048 宽 final norm（见 FinalNorm 映射注释）。
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pt10/arch.hpp"

namespace pt10::ple {
class PleTable;
}

namespace pt10::model {

/// 主机侧行主序 F32 矩阵（CPU 参考与合成权重用；不是设备张量类型）。
struct Matrix {
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  std::vector<float> data;

  bool valid() const noexcept { return rows != 0 && cols != 0 && data.size() == rows * cols; }
  const float* row(std::uint64_t r) const { return data.data() + r * cols; }
  float* row(std::uint64_t r) { return data.data() + r * cols; }
  float at(std::uint64_t r, std::uint64_t c) const { return data[r * cols + c]; }
  float& at(std::uint64_t r, std::uint64_t c) { return data[r * cols + c]; }
};

/// 按 GGUF 张量名（ArchAdapter::tensor_name 的返回值）查主机侧权重。
class WeightTable {
 public:
  virtual ~WeightTable() = default;
  /// 找不到返回 nullptr（可选张量）；必选张量缺失由调用方抛 Error{Contract}。
  ///
  /// 指针稳定性契约（实现方必须遵守，CpuReferenceModel 依赖它）：
  ///   - 同一层内跨多次 find() 调用，先前返回的 const Matrix* 必须保持有效。
  ///   - 全局组内（如 output_hc_up/down/norm、lm_head）跨多次 find() 也必须共存：
  ///     final mixer 的 hc_read 同一次调用里先取 up 再取 down，不能互相释放。
  ///   - 层↔全局切换后被移除组的指针可失效；跨 token 循环被引用的张量
  ///     （如 token_embd）必须全程有效（常驻）。
  virtual const Matrix* find(std::string_view tensor_name) const = 0;
};

/// 合成权重所需的张量清单（名字来自 ArchAdapter，形状由 Profile 几何推导）。
struct TensorSpec {
  std::string name;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
};

/// 枚举一个 Profile 在 CPU 参考路径上会读取的全部张量（含 provisional 合成的逐层 norm 名）。
/// 注意：真 bundle 的逐层 input/post-attn norm 就在 hc_attn_norm / hc_ffn_norm 里（宽 hc_count*hidden，
/// ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp:364-396），所以只有 has_hc() 为假的合成 Profile
/// 才会枚举 blk.<L>.attn_norm.weight / ffn_norm.weight，那两个名字不对应真实 bundle 的任何张量；
/// has_hc() 为真时本函数枚举 hc_{attn,ffn}_{norm,up,down_inject} 与 output_hc_{norm,up,down}。
std::vector<TensorSpec> required_cpu_tensors(const arch::Profile& p, const arch::ArchAdapter& adapter);

/// 固定 seed 的确定性合成权重：同一 (seed, 张量名) 逐位可复现（跨平台用纯整数 hash + float）。
class SyntheticWeights final : public WeightTable {
 public:
  SyntheticWeights(std::uint64_t seed, const arch::Profile& p, const arch::ArchAdapter& adapter);
  const Matrix* find(std::string_view tensor_name) const override;
  std::size_t tensor_count() const noexcept { return tensors_.size(); }
  const std::vector<TensorSpec>& specs() const noexcept { return specs_; }

 private:
  std::vector<TensorSpec> specs_;
  std::map<std::string, Matrix, std::less<>> tensors_;
};

/// 合成 Profile：小几何，供 CPU 参考单测与 Engine 的 "synthetic:*" 路径使用。
/// 不设置 HC（hc_count = 0），不启用 PLE。
arch::Profile default_synthetic_profile(arch::ModelKind kind);

// ---------------------------------------------------------------------------
// 低层 CPU 参考算子（单测直接对拍手算值）
// ---------------------------------------------------------------------------

float sigmoid_cpu(float x);
float silu_cpu(float x);
float softplus_cpu(float x);

/// y = x * rsqrt(mean(x^2) + eps) * weight；weight 为 nullptr 时视为全 1。
void rmsnorm_cpu(const float* x, const float* weight, std::uint32_t n, float eps, float* out);

/// split-half（NeoX）partial RoPE：只旋转每个 head 的前 rotary_dim 维（偶数），
/// 通道 p 与 p + rotary_dim/2 配对；theta = rope_theta；位置为绝对 position，不做 scale。
void rope_partial_neox_cpu(float* head, std::uint32_t head_dim, std::uint32_t rotary_dim,
                           float theta, std::uint32_t position);

/// 每头 L2 归一化并乘以 scale（eps 加在平方和上，对应参考 inverse_norm 的 +1e-6）。
void l2norm_scaled_cpu(float* v, std::uint32_t n, float eps, float scale);

struct MoeRouteEntry {
  std::uint32_t expert = 0;
  float weight = 0.0f;
};

/// MoE 路由：router_logits[n_experts] -> 选中的 (expert, weight)（按权重降序、同权按 expert 升序）。
/// score_function: "softmax"（默认）或 "sigmoid"；n_group/topk_group>0 且能整除时启用分组约束
/// （组分为组内 top-2 分数之和）；renormalize 为真时选中权重归一化。
std::vector<MoeRouteEntry> compute_moe_route(const arch::MoeDesc& moe,
                                             const std::vector<float>& router_logits);

/// QSA indexer 的 block 选择（provisional 近似，见文件头）：按每个 block 内位置的最大
/// indexer 分数排序选 top block_budget 个，始终包含 center_pos 所在的未完成 block；
/// 不选择起点超过 center_pos 的块。返回按 block 索引升序的结果。
std::vector<std::uint32_t> select_indexer_blocks(const std::vector<float>& q_heads, const float* k_cache,
                                                 std::uint32_t n_pos, std::uint32_t center_pos,
                                                 std::uint32_t index_heads, std::uint32_t index_dim,
                                                 std::uint32_t compress_ratio,
                                                 std::uint32_t block_budget);

/// 编译期/运行期 provisional 常量（冻结 Profile 暂无对应字段，M2 扩 Profile 后替换）。
struct Provisional {
  /// QSA indexer 的压缩比 provisional 常量：4（来源 qwen4exp.attention.compress_ratios=4，
  /// ninfer-t10 src/models/qwen4_exp/config.cpp:141/271、config.h:196；冻结 Profile 无此字段）。
  static std::uint32_t qsa_index_compress_ratio(const arch::AttentionDesc& a) noexcept;
};

// ---------------------------------------------------------------------------
// Hyper-connection CPU 参考（依据 ninfer-t10 include/ninfer/ops/hyper_connection.h:13-42 契约；
// 逐条行号见 hyper_connection.cpp 头注）
// ---------------------------------------------------------------------------

/// HC 读：stack[streams*hidden]（流主序，stream c 的 hidden 块在 c*hidden）→ mixed[hidden]，
/// 并把 inject[streams] 写到 inject_out（inject_rows 为空则不做，用于 final mixer）。
/// norm 为已中心化的 norm 权重（[streams*hidden]，公式里用 offset + norm，offset=1 对应
/// norm_unit_offset=true）；down [lowrank, width]、up [width, lowrank]、
/// inject_rows [streams, width]。
void hyper_connection_read_cpu(std::uint32_t streams, std::uint32_t hidden, std::uint32_t lowrank,
                               const float* stack, const float* norm, const float* down,
                               const float* up, const float* inject_rows, float eps,
                               std::vector<float>& mixed_out, std::vector<float>* inject_out);

/// HC 写：stack[c*hidden + d] += y[d] * inject[c]。
void hyper_connection_write_cpu(std::uint32_t streams, std::uint32_t hidden,
                                std::vector<float>& stack, const float* y, const float* inject);

// ---------------------------------------------------------------------------
// 会话状态与前向
// ---------------------------------------------------------------------------

struct Session {
  std::uint32_t position = 0;
  struct GdnLayerState {
    std::vector<float> conv_hist;  ///< [(conv_kernel-1) * (2*kd+vd)]，最旧在前
    std::vector<float> ssm;        ///< [gdn_num_v_heads, gdn_head_v, gdn_head_qk]
  };
  struct FullAttnState {
    std::vector<float> keys;          ///< [seq, n_kv_heads * head_dim]
    std::vector<float> values;        ///< [seq, n_kv_heads * head_dim]
    std::vector<float> indexer_keys;  ///< [seq, idx_dim]（单 KV head）
  };
  std::vector<GdnLayerState> gdn;    ///< 与 layer 一一对应（非 GDN 层为空）
  std::vector<FullAttnState> full;   ///< 与 layer 一一对应（非 FullAttn 层为空）

  /// M4-5 additive：CPU 参考的可选 PLE 状态（仅当 CpuReferenceModel 传入 PleTable 时使用）。
  /// 与 GpuModelState::ple 同构，默认未初始化，不影响既有行为。
  struct PleLayerState {
    std::vector<std::int32_t> ngram_previous;  ///< order-1 个前驱 token（新→旧）
    std::vector<float> history;  ///< [(taps-1)*dilation, hc_width] F32
  };
  struct PleState {
    bool initialized = false;
    std::vector<PleLayerState> layers;
  };
  PleState ple;
};

namespace detail {
struct Geometry;
}

/// CPU 参考前向模型。构造即检查 Profile 是否能被 v0 前向忠实表达：
/// layer_kinds 长度不匹配抛 Error{Contract}；has_hc() 为真时走多流 HC 路径（HC 张量缺失抛
/// Error{Contract}，不回落单流），has_hc() 为假走单流残差路径。
class CpuReferenceModel {
 public:
  /// ple_table 为 M4-5 additive 可选 PLE 参考钩子：默认 nullptr（不做 PLE，与既有实现
  /// 逐位一致）；非空且 profile.has_ple() 时在 layer_has_ple 层的 attention HC read 前
  /// 按 src/ple/ple_forward.hpp 语义注入（权重经 WeightTable::find 按 ArchAdapter 命名取）。
  CpuReferenceModel(const arch::Profile& profile, const arch::ArchAdapter& adapter,
                    const WeightTable& weights, const pt10::ple::PleTable* ple_table = nullptr);
  ~CpuReferenceModel();

  const arch::Profile& profile() const noexcept;
  std::uint32_t hidden_size() const noexcept;
  std::uint32_t vocab_size() const noexcept;

  /// 清零所有 GDN / attention 状态（position = 0）。
  void reset(Session& session) const;

  /// 处理 tokens（位置 [start_pos, start_pos + tokens.size())），更新 session 状态。
  /// last_hidden（可空）写最后一个 token 的最终 norm 输出 [hidden]；
  /// logits（可空）写最后一个 token 的 lm_head 输出 [vocab]（分块计算，块大小见 kLmHeadChunkRows）。
  void forward(const std::vector<int>& tokens, std::uint32_t start_pos, Session& session,
               std::vector<float>* last_hidden, std::vector<float>* logits) const;

  /// lm_head：从最终 norm 输出计算 logits（按行分块，控制临时内存）。
  void project_lm_head(const float* hidden, std::vector<float>& logits) const;

  static constexpr std::uint32_t kLmHeadChunkRows = 256;

 private:
  const arch::Profile& profile_;
  const arch::ArchAdapter& adapter_;
  const WeightTable& weights_;
  const pt10::ple::PleTable* ple_table_ = nullptr;
  std::shared_ptr<detail::Geometry> geom_;
};

}  // namespace pt10::model
