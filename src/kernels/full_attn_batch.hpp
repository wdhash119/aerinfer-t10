// SPDX-License-Identifier: Apache-2.0
// 批量稠密 FullAttention（M10-2，看板 T-56，owner: worker-m10-attn）。
//
// additive 新模块：不修改 gpu_ops.hpp / gpu_ops.cu 的既有 API 与 kernel。把逐 token
// 调用 kernels::gpu_full_attn（grid=n_heads，N=2056×10 层约 20,560 次 launch，每次只用
// 16/56 个 SM）改为一次 launch 覆盖全部 (token, head) 对：grid.x = ntok * n_heads，
// 每个 block 仍复用与 full_attn_fast_kernel<kVec,kExact> 完全相同的 q/k/v 读取、在线
// softmax 分块、warp 归约、shared 合并与输出/gate 表达式，只按 token 推导 q/gate/y 行、
// keys/values 寻址与 n_pos = pos_base + t + 1。
//
// 语义（逐位口径）：
//   对每个 t ∈ [0, ntok)：
//     q_t    = q_batch + t * q_stride            // [n_heads, head_dim]
//     gate_t = gates   + t * gate_stride         // [n_heads, head_dim]
//     y_t    = ys      + t * y_stride            // [n_heads, head_dim]
//     n_pos  = pos_base + t + 1
//   结果 y_t 与逐 token 调用
//     gpu_full_attn(q_t, keys, values, n_pos, n_heads, n_kv_heads, head_dim,
//                   scratch_out, gate_t, y_t, nullptr, stream)
//   逐位相同（要求 keys/values 行间距为默认紧邻 kv_stride = n_kv_heads * head_dim；
//   自定义 kv_stride 为 4 的倍数时与"把每行紧邻拷贝后按旧 API 计算"逐位相同；
//   kv_stride 非 4 的倍数时整批走通用标量路径，仅在旧 API 同样走通用路径的 token
//   上逐位相同，详见下方说明）。
//
// 说明：
//   - 只写 y（gate 乘法后的最终输出）；旧 API 的 out scratch（未乘 gate 的注意力加权和）
//     是调用方的瞬态缓冲（模型侧 attn_out 下游不使用），本接口不暴露、不写。
//   - 逐 token 的路径选择与旧 gpu_full_attn 完全一致：
//       fast = head_dim % 4 == 0 && n_pos > 8 && q_t/keys/values 16B 对齐
//     不满足时该 token 走与 full_attn_generic_kernel 相同的通用算法（逐位同序）；
//     head_dim 4 的倍数且 <= 256 时 fast 路径按 VEC=1/2、FULL=(hd==128/256) 特化。
//   - 新接口额外要求：head_dim <= 256（否则 InvalidArgument，与旧 API 一致）；
//     各 stride 以 float 元素计且不小于对应行长（q/gate/y: n_heads*head_dim；
//     kv: n_kv_heads*head_dim）；kv_stride 不是 4 的倍数时该批全部走通用标量路径
//     （float4 需要 16B 对齐；此时只与旧 API 的通用回退路径同序，不匹配旧 fast
//     路径的舍入顺序——旧 API 仅支持紧邻布局，紧邻布局在 head_dim%4==0 时必为
//     4 的倍数，真实模型调用不受此限制）。ntok == 0 为空操作（不 launch）；
//     ntok < 0 或 grid 溢出报错。
//   - 本接口仅支持稠密（pos_mask = nullptr）语义；QSA 稀疏路径仍由调用方逐 token
//     使用 gpu_full_attn + pos_mask。

#pragma once

#include <cstdint>

namespace pt10::kernels {

/// 批量稠密 FullAttention（additive，逐位等价于 ntok 次 gpu_full_attn(dm=nullptr)）。
/// @param q_batch    [ntok, n_heads, head_dim]（按 q_stride 跨 token）
/// @param q_stride   token 之间的 q 行距（float 元素，>= n_heads*head_dim）
/// @param keys       KV cache keys：[n_pos_max, n_kv_heads, head_dim]（行距 kv_stride）
/// @param values     KV cache values：同 keys
/// @param kv_stride  position 之间的 KV 行距（float 元素，>= n_kv_heads*head_dim；
///                   紧邻布局 = n_kv_heads*head_dim）
/// @param n_heads    查询头数
/// @param n_kv_heads KV 头数（n_heads % n_kv_heads == 0）
/// @param head_dim   每头维度（<= 256）
/// @param gates      [ntok, n_heads, head_dim]（按 gate_stride 跨 token）
/// @param gate_stride
/// @param ys         [ntok, n_heads, head_dim] 输出（按 y_stride 跨 token）
/// @param y_stride
/// @param ntok       token 数（=0 时直接返回）
/// @param pos_base   第一个 token 的位置（n_pos = pos_base + t + 1）
/// @param stream     cudaStream_t（默认流 = nullptr）
void gpu_full_attn_batch_dense(const float* q_batch, std::int64_t q_stride,
                               const float* keys, const float* values, std::int64_t kv_stride,
                               std::int64_t n_heads, std::int64_t n_kv_heads,
                               std::int64_t head_dim, const float* gates,
                               std::int64_t gate_stride, float* ys, std::int64_t y_stride,
                               std::int64_t ntok, std::uint32_t pos_base,
                               void* stream = nullptr);

/// 设备端 *d_pos_base 驱动的批量稠密 FullAttention（供 MTP Verify CUDA Graph 捕获/回放）。
void gpu_full_attn_batch_dense_dpos(const float* q_batch, std::int64_t q_stride,
                                    const float* keys, const float* values, std::int64_t kv_stride,
                                    std::int64_t n_heads, std::int64_t n_kv_heads,
                                    std::int64_t head_dim, const float* gates,
                                    std::int64_t gate_stride, float* ys, std::int64_t y_stride,
                                    std::int64_t ntok, const std::int32_t* d_pos_base,
                                    void* stream = nullptr);

/// M23-1: FP16 KV Cache 批量稠密 FullAttention（keys_f16/values_f16 为 __half），
/// 自动走 FlashAttention TC（ntok>=64）或向量化在线 Softmax，支持直接 GQA 索引。
void gpu_full_attn_batch_dense_kv_f16(const float* q_batch, std::int64_t q_stride,
                                      const void* keys_f16, const void* values_f16,
                                      std::int64_t kv_stride, std::int64_t n_heads,
                                      std::int64_t n_kv_heads, std::int64_t head_dim,
                                      const float* gates, std::int64_t gate_stride, float* ys,
                                      std::int64_t y_stride, std::int64_t ntok,
                                      std::uint32_t pos_base, void* stream = nullptr,
                                      std::int64_t gqa = 0, std::int64_t q_head_base = 0,
                                      std::int64_t kv_head_base = 0,
                                      const std::int32_t* block_table = nullptr,
                                      std::int64_t block_size = 0,
                                      const unsigned char* qsa_picked_batch = nullptr,
                                      std::int64_t qsa_stride = 0,
                                      std::int64_t qsa_compress = 0);
void gpu_full_attn_batch_dense_kv_f16_dpos(const float* q_batch, std::int64_t q_stride,
                                           const void* keys_f16, const void* values_f16,
                                           std::int64_t kv_stride, std::int64_t n_heads,
                                           std::int64_t n_kv_heads, std::int64_t head_dim,
                                           const float* gates, std::int64_t gate_stride, float* ys,
                                           std::int64_t y_stride, std::int64_t ntok,
                                           const std::int32_t* d_pos_base,
                                           void* stream = nullptr, std::int64_t gqa = 0,
                                           std::int64_t q_head_base = 0,
                                           std::int64_t kv_head_base = 0,
                                           const std::int32_t* block_table = nullptr,
                                           std::int64_t block_size = 0);

}  // namespace pt10::kernels
