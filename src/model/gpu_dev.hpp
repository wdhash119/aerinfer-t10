// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_dev.hpp — M3-1 GPU 驻留前向管线入口（src/model 内部头，不被 gpu_model.hpp 引用）。
//
// 设计（看板 T-1）：
//   * 权重：真实 GGUF bundle 走 GgufWeightTable::raw_view() 的 mmap 原始字节直传显存
//     （Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL 块量化权重不经过 F32 解码；F16/BF16 在 device 上转 F32；
//     非量化 F32 直接上传）；按层加载到显存、层结束即释放（内容/设备池复用）。MoE 只上传
//     本层本 token 被路由选中的专家切片（按专家字节偏移，层内跨 token 缓存复用）。
//     通用 WeightTable（SyntheticWeights 等）走同一套 device 管线，只是权重按 F32 上传。
//   * 激活：HC 残差栈、GDN conv/ssm 状态、FullAttn KV/indexer KV、注意力中间量、router/
//     SwiGLU/专家加权和/shared expert 全在 device；host↔device 只有每层状态 IO、embedding
//     行、MoE 路由结果（每 (层, token) 一次 32B D2H 以决定上传哪些专家切片）与最终
//     hidden/logits。
//   * 算子：复用 src/kernels 的 gemv_quant/gemv_f32/dequant_row 与 gpu_ops.hpp 现有算子；
//     缺的少量逐元素/小重排算子放在 src/model/gpu_glue.cu（私有，不改 src/kernels/**）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu_model.hpp"
#include "model.hpp"

namespace pt10::arch {
struct Profile;
}

namespace pt10::model {

/// GPU 驻留整模型前向（gpu_forward_hc 的实现；语义与 CpuReferenceModel 的 HC 分支对齐）。
/// gpu_model.hpp 的 gpu_forward_hc 直接转发到这里；gpu_forward_hc_tp 仍走原有 TP 分片路径。
void gpu_forward_hc_fast(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& w,
                         const std::vector<int>& tokens, GpuModelState& st,
                         std::vector<float>* last_hidden, std::vector<float>* logits);

/// M6-3（T-24）进程级权重缓存只读计数/容量快照（全局权重 + 非专家层权重）。
/// 供 PT10_GPU_STATS 之外的自测断言使用；计数为进程累计值，reset 只清计数不清条目。
struct GpuWeightCacheInfo {
  std::size_t hits = 0;
  std::size_t misses = 0;
  std::size_t layer_hits = 0;
  std::size_t layer_misses = 0;
  std::size_t bytes_saved = 0;
  std::size_t layer_bytes_saved = 0;
  std::size_t evictions = 0;
  std::size_t evicted_bytes = 0;
  std::size_t fallbacks = 0;
  std::size_t fallback_bytes = 0;
  std::size_t entry_bytes = 0;
  std::size_t layer_entry_bytes = 0;
  std::size_t slab_bytes = 0;
  std::size_t budget_bytes = 0;
  std::size_t entry_count = 0;
};

/// M11-1：若 StateCache 处于 resident 设备权威模式（PT10_GPU_STATE_RESIDENT=1）且归 st 所有，
/// 惰性把最新设备状态物化回 host（D2H 全量 KV/GDN + shadow 同步 + st.position 更新）。
/// 默认 kSyncHost 模式或 st 非当前 resident owner 时为无操作。
void gpu_state_cache_materialize(GpuModelState& st);

/// M13-P0（T-24）：单卡设备端 MoE decode（device-route）运行时只读信息（PT10_GPU_DEVICE_ROUTE=1）。
/// mode: 0=off, 1=full_resident（整份专家上传设备）, 2=host_mapped_arena（UVA host 映射 + 设备 arena）。
struct GpuDevRouteInfo {
  bool active = false;
  bool built = false;
  bool last_build_disabled = false;
  int mode = 0;
  int device = -1;
  std::uint32_t n_layers = 0;
  std::uint32_t n_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t n_classes = 0;
  std::size_t n_slots_total = 0;
  std::size_t arena_bytes = 0;
  std::size_t full_arena_bytes = 0;
  std::size_t registered_bytes = 0;
  std::size_t total_expert_bytes = 0;
  double build_ms = 0.0;
};
GpuDevRouteInfo gpu_devroute_info();
/// 测试/隔离用：解除 host 注册并释放设备路由表（下一个 decode 调用会重建）。
void gpu_devroute_reset();

GpuWeightCacheInfo gpu_weight_cache_info();
void gpu_weight_cache_reset_stats();

/// M7-2（T-29）进程级 routed expert 切片跨调用缓存只读计数/容量快照。
/// 与上面的非专家权重缓存是独立实例/独立预算（PT10_GPU_EXPERT_CACHE_MB），计数互不混入；
/// 计数为进程累计值，reset_stats 只清计数不清条目（条目保留到 LRU 驱逐/设备切换）。
struct GpuExpertCacheInfo {
  std::size_t hits = 0;            ///< expert_weight_hits（命中免 H2D 的切片次数）
  std::size_t misses = 0;          ///< expert_weight_misses（未命中：入缓存或回退）
  std::size_t bytes_saved = 0;     ///< expert_bytes_saved（命中免于 H2D 的 host 源字节）
  std::size_t entry_bytes = 0;     ///< expert_cache_bytes（缓存张量字节合计）
  std::size_t evictions = 0;       ///< expert_cache_evictions（LRU 驱逐条目数）
  std::size_t evicted_bytes = 0;   ///< 被驱逐条目的张量字节
  std::size_t fallbacks = 0;       ///< expert_fallbacks（分配失败/禁用时回退 lpool_ 次数）
  std::size_t fallback_bytes = 0;  ///< expert_fallback_bytes（回退上传的 host 源字节）
  std::size_t slab_bytes = 0;      ///< 已分配 slab 设备容量（含对齐/未用余量）
  std::size_t budget_bytes = 0;    ///< 当前解析出的预算
  std::size_t entry_count = 0;
};

GpuExpertCacheInfo gpu_expert_cache_info();
void gpu_expert_cache_reset_stats();

/// M8-2（T-37）MoE/FFN 预填批处理只读统计（PT10_GPU_MOE_BATCH）。
/// 进程级累计计数器：每次 gpu_forward_hc 成功返回后把本次调用的计数累加进来；
/// gpu_moe_batch_reset_stats() 只清计数（不影响缓存/权重）。
/// route_syncs = old_route_syncs + batch_route_syncs；旧逐 token 路径每 (MoE 层, token)
/// 一次 D2H+sync，批处理路径每 MoE 层一次 D2H+sync（batch_route_syncs = batch_layers）。
struct GpuMoeBatchInfo {
  std::uint64_t batch_layers = 0;        ///< 走批处理的 MoE 层次数
  std::uint64_t dense_batch_layers = 0;  ///< 走批处理的 dense FFN 层次数
  std::uint64_t batch_tokens = 0;        ///< 批处理 MoE 层累计 token 数（每层 +ntok）
  std::uint64_t batch_experts = 0;       ///< 批处理 MoE 层累计非空 routed 专家段数
  std::uint64_t batch_route_syncs = 0;   ///< 批处理层 route D2H+sync 次数（=batch_layers）
  std::uint64_t old_route_syncs = 0;     ///< 旧逐 token 路径 route D2H+sync 次数
  std::uint64_t route_syncs = 0;         ///< 两者合计（= 每次调用 PT10_GPU_STATS 的 route_syncs）
  std::uint64_t expert_slices = 0;       ///< expert_slice 取用次数（含专家缓存命中）
};

GpuMoeBatchInfo gpu_moe_batch_info();
void gpu_moe_batch_reset_stats();

}  // namespace pt10::model
