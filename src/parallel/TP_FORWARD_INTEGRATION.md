# TP 前向接入说明（M2-3 Phase A → Phase B 给 w-model 的 hook 点清单）

owner: w-tp。接口在 `src/parallel/tp_forward.hpp`（实现 `tp_forward.cpp`），链接 `pt10_parallel`
即可 `#include "tp_forward.hpp"`（`target_include_directories(pt10_parallel PUBLIC src/parallel)`）。
本阶段不改 `src/model/**`、`src/kernels/**`、冻结头；Phase B（接进 `gpu_model`）另行派发。

## 1. 接口

```cpp
TpWeightProvider pv(rt);  // rt 已 bootstrap 且 attach_profile(p)；也可离线 TpWeightProvider(plan, topo)
TpWeightView v = pv.view_layer(1, "attn_output.weight", /*ne0=*/4096, /*ne1=*/2048);
//   或 pv.view("token_embd.weight", 2048, 248320)；专家：pv.view_layer(L, "ffn_down_exps.weight#e7", 512, 2048)
// v.mode: Replicated / RowSplit / ColSplit / VocabSplit / Expert
// v.owned: false = 本 rank 不装载（别的 PP stage 的层 / 别的 rank 的专家）
// v.listed: false = 不在 ShardPlan 表里（PLE / nextn / 全局未知），按整份 Replicated
// v.rows_begin/rows_end（ne1 区间）、v.cols_begin/cols_end（ne0 区间）、total_rows/total_cols
// v.needs_allreduce / v.allreduce_floats（归约的 float32 元素个数）
// v.reason: 复制/回落原因（诊断）
```

- 所有区间来自 `ShardPlan` 的 slice，按传入的真实 GGUF `ne0`/`ne1` 硬校验；越界 / 规则冲突 /
  本 stage 层张量缺表 → `Error{Contract}`（不静默截断）；dims 为 0 → `Error{InvalidArgument}`。
- allreduce 入口：

```cpp
tp_allreduce_sum(rt, device_ptr, n_floats);   // 或 DeviceBuffer& 版本；就地求和，所有 TP rank 同值
tp_allgather_rows(rt, local_buf, whole_buf);  // whole = tp * local（等长）
```

  路径由 `RankRuntime::allreduce_sum` 决定：`Auto` 下 `bytes <= 16 KiB` 走 PeerWriteOneShot，更大走
  PushReduce（两趟）；P2P 不通时 bootstrap 已自动降级 HostStaging（shm，上限 pool/2）；`tp==1` no-op。
  布局：连续 float32，4 字节对齐。调用时机：本 rank partial 写完后（rank_runtime 的 kernel 都在默认
  stream，天然同 stream 有序；但 `gpu_model` 目前每步 D2H 回 host，所以 Phase B 要把 partial 先 H2D 到
  device 缓冲（`cudaMalloc` 后包 `DeviceBuffer{ptr, n*4, dev}`），allreduce 后再 D2H）。**所有 TP rank
  必须走完全相同的控制流**（不能有 rank 跳过 allreduce），`tp==1` 也照常调用（no-op）。

## 2. 分片规则（Phase A 版，真实 Qwen4-35B 几何，`shard_plan.cpp`）

| 张量 | 真实 ne1×ne0 | 模式 | TP4 分片 | allreduce |
|---|---|---|---|---|
| `token_embd.weight` | 248320×2048 | VocabSplit | 62080 行/rank | 需要（hidden=2048 宽） |
| `output.weight` (lm_head) | 248320×2048 | RowSplit | 62080 行/rank | 不归约；采样侧 allgather logits |
| `blk.*.attn_q.weight` | 8192×2048（2*q_dim，q+gate 按 head 交错） | RowSplit | 2048 行/rank（4 head） | 无 |
| `blk.*.attn_k/v.weight` | 512×2048 | tp 整除 n_kv_heads 才 RowSplit，否则 Replicated | **TP4 回落 Replicated**；TP2 256 行/rank | 无 |
| `blk.*.attn_output.weight` | 2048×4096 | ColSplit | 1024 列/rank | 需要（hidden=2048） |
| `blk.*.indexer.q_proj.weight` | 512×2048 | RowSplit | 128 行/rank | 无 |
| `blk.*.indexer.k_proj.weight` | 128×2048（单 KV 头） | Replicated | 整份 | 无 |
| `blk.*.ffn_gate/up_shexp.weight` | 512×2048 | RowSplit | 128 行/rank | 无 |
| `blk.*.ffn_down_shexp.weight` | 2048×512 | ColSplit | 128 列/rank | 需要（hidden） |
| `blk.*.ffn_{gate,up,down}_exps` | per-expert 512×2048 / 2048×512 | Expert（`#e<id>`，expert_ids 分片） | 64 专家/rank | down 输出 partial → 需要（hidden） |
| `blk.*.ffn_gate_inp.weight` (router) | 256×2048 | Replicated | 整份 | 无 |
| GDN 融合张量：`attn_qkv_gate` 12288×2048、`ssm_beta_alpha` 64×2048、`ssm_out` 2048×4096、`ssm_conv1d`、`ssm_norm` | — | **全 Replicated** | 整份 | **无** |
| 各类 norm（`attn_q/k_norm`、`indexer.*_norm`、`ssm_norm`）、HC（`blk.*.hc_*`、`output_hc_*`） | — | Replicated | 整份 | 无 |
| PLE（`blk.1.ple_*`、`per_layer_token_embd.weight`）、MTP `nextn.*` | — | 未入表 → Replicated（`listed=false`） | 整份 | 无 |

`blk.*.attn_gate.weight` 与 `output_norm.weight`（HC 模型）是幻影名，`shard_plan` 不再签发；
`output_hc_norm.weight` 由 HC 分支签发（Replicated）。

## 3. Phase B hook 点清单（`src/model/gpu_model.cu` + `gpu_mixers.hpp`）

控制流按 `gpu_forward_hc` 顺序；只有标*的点需要插 `tp_allreduce_sum`，其余保持不变或改用本地分片：

1. **embedding（`token_embd.weight`，VocabSplit）***：HC 路径把 embedding 展开到 `hc_streams` 个 stream。
   每个 rank 只对落在自己 vocab 区间 `[rows_begin, rows_end)` 的 token 查表（不在区间则该 rank 贡献全 0
   hidden 向量），得到 partial `hidden` → `tp_allreduce_sum(hidden)` → 再复制到每个 stream。
   `position/token id` 仍按全局 vocab 判断，越界检查用 `v.total_rows`（248320）。
2. **HC read(attn)**（`hc_*`，Replicated）：不变，无需通信（残差流跨 rank 复制，各 rank 结果一致）。
3. **FullAttn mixer（`fused::full_attn_mixer`）**：
   - `attn_q`（RowSplit）：只算本地 `v.rows_begin..rows_end`，即本地 `n_heads/tp` 个 head 的
     `[q_h(hd) | gate_h(hd)]` 连续块（全局 head `h = head_base + local`）。
   - `attn_k/attn_v`：用 provider 给出的 view。TP4 为 Replicated（整份 512 行，按 GQA 取 `kh = h/gqa_ratio`
     的 256 行）；TP2 为 RowSplit 每 rank 1 个 kv head（本地 head 只映射到本 rank 的 kv head）。KV cache
     与 indexer 的状态按 rank 本地 Q 头数保存（TP4 每 rank 4 head；KV 按需复制存）。indexer q/k 投影
     同样用 provider view（q RowSplit 128 行/rank；k Replicated），indexer 打分与 block 选择是全 kv 头
     一致量，各 rank 用同一份 replicated k 与本地 q 子集计算得到一致的 allowed mask（或本阶段直接全量
     复算，正确性优先）。
   - attention 输出 `combined` 只有本地 `n_heads_local * hd` 个元素（= `attn_output.cols_end - cols_begin`）。
   - `attn_output`（ColSplit）：用本地 cols `[c0,c1)` 对应 `combined` 做 down-proj → partial `hidden`
     → **`tp_allreduce_sum(hidden)`*** → 得到完整 `mixer_out`，再进 HC write(attn) 与 HC read(ffn)。
4. **GDN mixer（`fused::gdn_mixer`）**：Phase A 全 Replicated，**不要**给它插 allreduce；每 rank 算完整
   `mixer_out`（`ssm_out` 虽然规则表里是 ColSplit，但 provider 返回 `Replicated`，以 view 为准）。
5. **MoE FFN（`fused::moe_ffn`）**：
   - router `ffn_gate_inp`（Replicated）：每 rank 算出相同 top-8 路由。
   - 只用 `pv.owns_expert(e)`（= `plan.expert_ids`）为本 rank 持有的专家计算 gate/up/silu/down；
     非本 rank 专家贡献 0。`ffn_*_exps` 是 3-D（ne2=256 专家），按 w-model 现有展开取自己专家的行。
   - routed 输出是 partial `hidden`；shared expert（gate/up RowSplit → 本地 `act_shexp`；down 用同一
     行/列区间的 cols → partial `hidden`）也是 partial。**推荐把 routed + shared 两个 partial 在 host
     相加成 1 个 `hidden` 向量后只做 1 次 `tp_allreduce_sum(hidden)`***（每 MoE 层 1 次；分开各做 1 次
     也对，只是多一轮）。归约结果再进 HC write(ffn)。
   - 注意 `ffn_gate_inp_shexp`（per-token shared gate 标量）与 router 是 Replicated，无需通信。
6. **final HC 混合（`output_hc_*`，Replicated）**：不变，无需通信。
7. **lm_head（`output.weight`，RowSplit）**：只算本地 vocab 区间 `[rows_begin, rows_end)` 的 logits
   切片；要完整 logits 时 `tp_allgather_rows`（真实 vocab 248320 被 2/4 整除 → 各 rank 等长 62080 ✓；
   若将来 vocab 不整除 tp，allgather 等长约束不满足，需在 Phase B 另行处理）。
8. **每 token 结束**：无额外同步；`tp_allreduce_sum` 内部已同步（host 路径 D2H/H2D 同步；P2P 路径下一步
   D2H 会把默认 stream 排队的结果同步回来）。

每层 TP4 的 allreduce 次数：FullAttn 层 1 次（attn_output, 2048 float = 8 KiB one-shot）+
MoE 层 1 次（routed+shared, 8 KiB one-shot）；GDN 层 0 次。全部 ≤16 KiB，走 PeerWriteOneShot 单趟。
embedding 每 token 1 次 8 KiB；lm_head 无 allreduce（allgather 仅采样/整 logits 需要）。

## 4. Phase B 前仍待协调/未做项

- **不影响正确性的暂缓项**：GDN 按 key-head 组切（需重排 `attn_qkv_gate` 的 [Q|K|V|Z] 布局，M3）；
  AttnK/V TP4 按头切（只有 2 个 kv 头，需 2 路复制分片或 kv 分片）；`AttnQ` 在 `n_heads % tp != 0` 时回落
  Replicated（真实 16 头 /2、/4 均整除，不触发）。
- **2TP+2PP 只到离线 plan/view**：PP 阶段间 `send/recv` 未实现（原裁决 M-40 A 项，M2 后 additive 扩契约）。
- **Phase A 没有改 `src/model/**`**：`gpu_model` 里没有插任何 allreduce；`gpu_model` 目前单卡路径按
  `WeightTable::find` 取全量 F32 权重。Phase B 需要：(a) 包装权重表，按 `TpWeightProvider` 只取本地
  行/列切片（注意 `Matrix` 是行主序 `rows × cols`，RowSplit 取行区间连续，ColSplit 取每行的列区间需重排
  成紧凑 `[rows, kl]`）；(b) 按上面 hook 点加 `tp_allreduce_sum`；(c) `gpu_forward_hc` 增加 `RankRuntime*`
  参数（nullptr = 单卡，保持现有行为）。
- 验证基线：`tests/parallel/test_tp_forward.cpp`（2-rank 默认，4-rank 用 `CUDA_VISIBLE_DEVICES=0,1,2,3
  PT10_TEST_NRANKS=4`）已把上述线性/MLP/大消息/多层循环与 HostStaging 降级全部对拍到 CPU 全量参考。

## 5. Phase A 自测结果（WS-DEVGUET，`/public/src/pt10-w-tp`，锁 w-tp）

- `parallel_offline` 1117 checks / 0 failed；`parallel_tp_plan` 343 checks / 0 failed。
- `parallel_tp_forward`（2-rank，GPU1/2，Auto）：RowSplit + allgather 逐位 PASS；ColSplit + allreduce
  （256 B one-shot）逐位 PASS；MLP 单元（GPU SiLU）max_abs 2.29e-5 / max_rel 7.38e-6；32 KiB partial
  （PushReduce 两趟）逐位 PASS；6 层×4 token 循环 48 轮 allreduce 不卡死、`exchange_rounds` 增量 48、
  结果与 CPU 参考 max_abs 0；HostStaging 阶段重跑 MLP + 2 层×1 token 循环 PASS。
- 4-rank 实测结果见 T-3 notes / 报告。
