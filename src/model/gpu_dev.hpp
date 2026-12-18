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

}  // namespace pt10::model
