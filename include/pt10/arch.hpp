// SPDX-License-Identifier: Apache-2.0
// 架构描述层：前向只认 Profile。新增模型 kind = 加一个 ArchAdapter，
// 不改 src/model 与 src/kernels。这是「后续 Qwen4 dense」的扩展点。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pt10/gguf.hpp"
#include "pt10/types.hpp"

namespace pt10::arch {

enum class ModelKind : std::uint8_t {
  Unknown = 0,
  Qwen4ExpMoE,   ///< general.architecture == "qwen4exp"：GDN+QSA + 256 专家 top-8 + n-gram PLE
  Qwen4Dense,    ///< 同族 dense 变体：无 MoE、无专家分片，其余层语义一致
};

std::string to_string(ModelKind kind);

/// 每层的类型。decode 循环按它分派，不用 if(model_name)。
enum class LayerKind : std::uint8_t {
  LinearAttn = 0,  ///< GDN（gated delta net）线性注意力层
  FullAttn,        ///< QSA/标准注意力层
  Mlp,             ///< dense FFN
  Moe,             ///< 稀疏专家 FFN
};

struct AttentionDesc {
  std::uint32_t n_heads = 0;
  std::uint32_t n_kv_heads = 0;
  std::uint32_t head_dim = 0;          ///< 目标模型是 256，移植 128 的内核必须适配
  std::uint32_t gdn_num_v_heads = 0, gdn_num_k_heads = 0;
  std::uint32_t gdn_head_qk = 0, gdn_head_v = 0;
  std::uint32_t gdn_conv_kernel = 0;
  std::uint32_t qsa_index_heads = 0, qsa_index_topk = 0, qsa_index_rope_dim = 0;
  bool qsa_enabled = false;
  std::uint32_t partial_rotary_dim = 0;
  float rope_theta = 0.0f;
};

struct MlpDesc {
  std::uint32_t intermediate = 0;
  std::string activation;  ///< "silu" 等
};

struct MoeDesc {
  std::uint32_t n_experts = 0;          ///< 256
  std::uint32_t experts_per_token = 0;  ///< top-8
  std::uint32_t shared_experts = 0;
  std::uint32_t n_group = 0, topk_group = 0;
  std::uint32_t intermediate = 0;
  bool renormalize = true;
  std::uint32_t first_layer = 0;        ///< 从第几层开始是 MoE
  std::string score_function;
};

struct PleDesc {
  bool enabled = false;
  std::uint32_t ngram_size = 0;
  std::uint64_t table_rows = 0, table_cols = 0;  ///< 目标模型约 20.5B 参数规模
  std::uint32_t conv_kernel = 0;
  std::uint32_t start_layer = 0, end_layer = 0;  ///< PLE 参与的层区间
  std::uint32_t kv_len_shrink = 0;               ///< 每 token 缩短 KV 的比例
  std::int32_t eos_token_id = -1;
  std::string artifact_path_hint;                ///< bundle 内的表文件名/键
};

struct NormDesc {
  std::string type;  ///< "rmsnorm" 等
  float eps = 1e-6f;
};

/// 张量命名角色。ArchAdapter::tensor_name 把它翻译成该模型的具体 GGUF 名，
/// 这样 model 层完全不知道命名细节。
enum class TensorRole : std::uint8_t {
  TokenEmbedding = 0,
  FinalNorm,
  LmHead,
  AttnQ, AttnK, AttnV, AttnO,
  AttnQNorm, AttnKNorm,
  GdnQkv, GdnConvW, GdnConvB, GdnGate, GdnAlog, GdnDown, GdnNorm, GdnOut,
  QsaIndexQ, QsaIndexK, QsaIndexNorm,
  MlpGate, MlpUp, MlpDown,
  MoeGate, MoeExpDown, MoeExpGateUp, MoeSharedGate, MoeSharedUp, MoeSharedDown,
  PleConvW, PleDense, PleKeyNorm, PleValueNorm, PleRouting,
};
std::string to_string(TensorRole role);

/// 模型结构的事实集合。由 GGUF metadata 构建，构建后不可变。
struct Profile {
  ModelKind kind = ModelKind::Unknown;
  std::string gguf_architecture;   ///< "qwen4exp"
  std::string model_name;
  std::uint32_t n_layers = 0;
  std::uint32_t hidden = 0;
  std::uint32_t vocab = 0;
  std::uint32_t context_train = 0;
  std::uint32_t n_mtp_layers = 0;
  /// Hyper-connection（HC）几何。真实 GGUF 键名是 `qwen4exp.hyper_connection.count` /
  /// `qwen4exp.hyper_connection.low_rank`（**不是** `hc_count` / `hc_lowrank`——后者是 NInfer
  /// `qwen4_exp/config.cpp:175-176` 的 JSON 内部名）。键缺失时留 0。
  /// NInfer 侧校验 hc_lowrank == hidden/8、hc_count == 4，但本层**不校验、不抛错**，如实填入。
  ///
  /// **v0 前向必须建模 HC**（2026-12-17 改判，取代此前「抛 Unsupported」的裁决）：真实 text
  /// 权重里 plain `attn_norm`/`ffn_norm` 数量为 0，全部是 `hc_attn_norm`/`hc_ffn_norm`
  /// （41 层×2，宽度 hc_count*hidden = 8192），`output_hc_norm` 同样是 8192 宽的 HC norm，
  /// 不是 hidden=2048 的普通 final norm。残差流本身就是 hc_count*hidden 宽的多流状态。
  /// 若实现尚未覆盖 HC，必须抛 Error{Contract/Unsupported} 显式拒绝，
  /// **不允许静默按单流残差计算**——那会算错而不是报错。
  std::uint32_t hc_count = 0;
  std::uint32_t hc_lowrank = 0;
  AttentionDesc attn;
  MlpDesc mlp;
  MoeDesc moe;
  PleDesc ple;
  NormDesc input_norm, post_attn_norm, final_norm;
  std::vector<LayerKind> layer_kinds;      ///< size == n_layers
  std::vector<bool> layer_has_ple;         ///< size == n_layers
  DType preferred_activation = DType::F16; ///< sm_75 无 bf16 Tensor Core，默认 F16

  bool has_moe() const noexcept { return kind == ModelKind::Qwen4ExpMoE && moe.n_experts > 0; }
  bool has_ple() const noexcept { return ple.enabled; }
  /// 该模型是否带 hyper-connection。为真而前向未实现时，必须拒绝运行而不是算错。
  bool has_hc() const noexcept { return hc_count > 0; }
  std::uint32_t experts_on_layer(std::uint32_t layer) const noexcept;
};

/// GGUF metadata -> Profile。未知 architecture 抛 Error{Unsupported}，
/// message 里带上收到的 architecture 字符串。
Profile profile_from_gguf(const GgufFile& file);

/// 结构适配层：一个 kind 一个实现。新增 dense 变体 = 新增一个 .cpp + 工厂里一行。
class ArchAdapter {
 public:
  virtual ~ArchAdapter() = default;

  virtual ModelKind kind() const noexcept = 0;
  virtual Profile build_profile(const GgufFile& file) const = 0;

  /// role -> GGUF 张量名（layer 为 0 表示全局张量，如 embedding/lm_head）。
  virtual std::string tensor_name(const Profile& p, std::uint32_t layer, TensorRole role) const = 0;
  /// MoE 专家张量的展开命名（256 个专家，命名带索引）。
  virtual std::vector<std::string> expert_tensor_names(const Profile& p, std::uint32_t layer,
                                                       TensorRole role) const = 0;
  /// bundle 里预期必须存在的张量（缺失即 Error{Contract}），用于加载前置校验。
  virtual std::vector<std::string> required_tensors(const Profile& p) const = 0;
};

/// 工厂。找不到 kind 抛 Error{Unsupported}。
std::unique_ptr<ArchAdapter> create_adapter(ModelKind kind);

/// 结构与设备的可行性检查（如 head_dim 是否被内核支持、专家能否常驻），
/// 返回人类可读的结论列表，供启动日志与 --dry-run。
std::vector<std::string> capability_report(const Profile& p, std::uint32_t n_devices);

}  // namespace pt10::arch
