# Engine 多 rank TP 接入设计笔记（`docs/ENGINE_TP.md`）

更新时间：2026-12-18（GMT+8）。owner：w-engine（看板 T-4 / M3-4）。
本文是**设计笔记**，不是已实现说明：Engine 目前仍是单 rank / 单卡单进程。文中「已实测」只引用仓库内已有测试与
`D:\workspace\ninfer\.context\pt10-2026-12\handoff-m3.md` 的移交记录，并标明来源；本文件描述的是把已有 TP 前向组件
接进 `pt10::Engine` / `pt10-serve` 的落地方案与未实现边界，**未在本轮写实现代码**。

## 1. 当前事实（代码层面，本轮核对）

| 事实 | 位置 / 证据 |
|---|---|
| `Engine::create(cfg, topo, tok)` 的真实 bundle 分支不消费拓扑：`(void)topo;` | `src/engine/engine.cpp:529` |
| 真实前向后端只有单卡 `GpuRunner`（`gpu_forward_hc`）与 `CpuRunner`（`CpuReferenceModel`） | `src/engine/engine.cpp`（`GpuRunner` / `CpuRunner`） |
| 前向选择靠环境变量 `PT10_ENGINE_BACKEND=cpu\|gpu\|auto`（默认 `auto` = 编入 GPU 整模就用 GPU） | `src/engine/engine.cpp:478`、`:500`；`src/engine/real_engine.hpp` |
| `info().topology` 目前是 `"gpu-model"` 或 `"cpu-reference"`，不是 `parallel::to_string` | `src/engine/engine.cpp:502` |
| `pt10-serve --gguf <bundle>`（且不给 `--mock-model`）走 `Engine::create` 真引擎，`TopologyHandle{}` 为空 | `src/serve/main.cpp:225` |
| 冻结头已为 TP 预留字段：`TopologyHandle::spec`（`parallel::parse_topology` 输入串，空 = 单卡）、`Engine::Info{devices, topology}`（`:84-96`）、`Usage.tp_exchange_bytes`、`RequestTelemetry.tp_exchange_bytes`（`:52-77`） | `include/pt10/engine.hpp:78-80` |
| 每次 `generate` 入口 `backend_->reset()`（position 归零、KV/GDN 清零），随后 `step(prompt, 0)` prefill + 单 token `step` 多步 decode | `src/engine/engine.cpp:252-254`、`:355-360` |

已有 TP 组件（模型层，**已实现并验证**，本轮未改动）：

- `src/parallel/tp_forward.hpp`：`TpWeightProvider`（`view` / `view_layer` / `owns_layer` / `owns_expert` / `tp()` / `tp_rank()` / `pp_stage()` / `plan()`）、
  `TpWeightView`（`mode` / `owned` / `listed` / `rows_begin..rows_end` / `cols_begin..cols_end` / `needs_allreduce` / `allreduce_floats`）、
  `tp_allreduce_sum(rt, DeviceBuffer&)` / `tp_allreduce_sum(rt, float*, n)`、`tp_allgather_rows(rt, local, whole)`。
- `src/parallel/TP_FORWARD_INTEGRATION.md`：hook 点清单与真实 Qwen4-35B 几何的分片规则表。
- `include/pt10/parallel.hpp`：`Topology` / `parse_topology` / `ShardPlan` / `RankRuntime`（`bootstrap` / `attach_profile` / `barrier` /
  `broadcast` / `allreduce_sum` / `allgather_rows` / `exchange_bytes` / `exchange_rounds`）。
- `src/model/gpu_model.hpp`：`gpu_forward_hc_tp(g, p, w, tokens, st, last_hidden, logits, tp, rt)`（与 `gpu_forward_hc` 同语义）。
- 验证入口：`tests/parallel/test_tp_forward.cpp`（2-rank 默认）、`tests/model/test_gpu_model_tp.cu`（合成 2/4-rank 数值门 + 真实 bundle 4-rank，opt-in `PT10_REAL_WEIGHTS=1`）。

M2 移交记录（来源 `handoff-m3.md`，本轮未重测）：4 卡 TP4 跑真实 bundle prompt `{1,2,3}`，top-10 10/10、top-1=4960、
`rounds=154`、`4,505,088 B/rank`、墙钟 **260.19 s**、每卡峰值 1513 MiB（提交 `36017d7`）。对照单卡 GPU 同口径 **144.3 s**、
2077 MiB（提交 `2b744b7`）。TP4 当前比单卡慢，是 M2「正确性优先」的后果（每个 rank 仍全量 F32 解码、逐算子 H2D/sync/D2H），
不代表 TP 方案的收益。

## 2. 目标边界

- 接入的是**同 TP 组全层切分**（`Topology{tp=N, pp=1}`，N ∈ {2,4}）：对应 `parse_topology("tp2"|"tp4")`。
- 2TP+2PP（`pp != 1`）**不在本设计实现范围**：`ShardPlan` 的 stage 切层已能离线给出视图，但 PP 阶段间 `send/recv`
  未实现（M2 裁决推迟，需先 additive 扩冻结头）。Engine 路径在 `topo.pp != 1` 时应抛 `Error{Unsupported}`，不静默按单卡跑。
- GDN、HC、norm、router 仍为 Replicated；FullAttn 的 KV/indexer 状态按 rank 本地 Q 头保存（见 §5）。
- 不改冻结头 `include/pt10/engine.hpp` 与 `docs/CONTRACTS.md`：`TopologyHandle` / `Engine::Info` / `Usage` / `RequestTelemetry`
  的既有字段足够承载 TP；`Engine::create` 签名不变。

## 3. 进程 / rank 编排

`RankRuntime` 的 v0 约定是**一个进程一个 rank**（`include/pt10/parallel.hpp:66-67`：「spawn 由 launcher 负责，进程内不做多线程 rank」）。
现有 fork 范式见 `tests/model/test_gpu_model_tp.cu:main`：

1. 父进程在**任何 CUDA 初始化之前** `fork()` 出 `n_ranks` 个子进程；
2. 每个子进程绑定自己的可见设备（`CUDA_VISIBLE_DEVICES` 列出恰好 N 张卡时用本地下标 = rank，或用 `cudaSetDevice`/`DeviceArena(dev)`）；
3. 子进程内 `RankRuntime::bootstrap(Options{topology, rank, Collectives::Auto, exchange_pool_bytes}, arena)` →
   `rt->attach_profile(p)` → `TpWeightProvider pv(*rt)` → `gpu_forward_hc_tp(...)`；
4. 父进程 `waitpid` 回收；rendezvous 用 `ipc`（同机）+ 每次启动唯一的 `PT10_RDZV_KEY`。

对 Engine / `pt10-serve` 的建议落点（**推荐方案 A**）：

```text
pt10-serve (launcher 进程，不做任何 CUDA 初始化)
  ├─ 解析 topo.spec（空 = 保持现有单进程路径，不动）
  ├─ 非空 → parallel::parse_topology(spec, n_visible_devices)，要求 pp == 1
  ├─ 建控制通道（每 rank 一对 pipe / socketpair；launcher 负责广播帧）
  └─ fork N 个子进程（rank 0..N-1）
       ├─ rank 0：bootstrap RankRuntime → GgufWeightTable → TpForwardRunner →
       │          起 HttpServer（与现在相同，ModelRegistry 里只注册一个 Engine 别名）→ 阻塞服务
       └─ rank 1..N-1：bootstrap RankRuntime → GgufWeightTable → 命令循环（不碰 HTTP / 不采样）
```

理由：

- HTTP 只在 rank 0 进程里（`ModelRegistry::lease` 已串行化，默认 `max_concurrency=1`），rank 0 进程同时持有自己的 CUDA context
  与 HTTP 线程；fork 发生在 CUDA 初始化之前，避免 CUDA 上下文跨 fork 的未定义状态。
- worker rank 是纯命令驱动的：不解析 prompt、不持有分词器副本的必要（`Engine::create` 只借 tokenizer 指针；worker 侧不需要 tokenizer）。
- 采样、stop 序列、取消标志、UTF-8 增量解码、`Usage`/`RequestTelemetry` 全部留在 rank 0 的 `ReferenceEngine`（现有 decode 循环代码），
  TP 只替换 `ForwardRunner` 实现。

**ForwardRunner 抽象已有，正好是插入点**（`src/engine/engine.cpp:59-73`）：新增 `TpGpuRunner final : public ForwardRunner`：

| ForwardRunner 方法 | 单卡 `GpuRunner`（现状） | `TpGpuRunner`（设计） |
|---|---|---|
| `reset()` | `state_.reset(n_layers)` + 补 conv_hist/ssm | 本地 reset + 向 workers 发 `RESET`，等全部 `OK` |
| `position()` | `state_.position` | 本地 `state_.position`（所有 rank 必须一致；不一致视为 bug） |
| `step(tokens, start_pos, last_hidden, logits)` | `gpu_forward_hc(...)` | 向 workers 发 `STEP{start_pos, tokens}`；所有 rank（含 rank0）以相同顺序进入 `gpu_forward_hc_tp(..., pv, *rt)`；rank0 等全部 `OK` 后返回 |
| `kv_state_bytes()` | 遍历 `state_` 的 host 向量 | 同左（rank0 口径；GDN 为复制、KV 为本地头） |

控制帧建议最小集：`RESET`、`STEP{start_pos, n_tokens, token_ids[]}`、`SHUTDOWN`；回复 `OK{position}` / `ERR{code, message}`。
token id 不需要单独 broadcast：rank 0 采样出的 token 直接放进下一个 `STEP`，所有 rank 天然看到同一序列。
`RankRuntime::broadcast(DeviceBuffer&, root)` 保留给设备端数值广播，不必用来传控制命令。

## 4. 权重分片与「视角」

- 分片**不变量**由 `ShardPlan` / `TpWeightProvider` 给出（真实 Qwen4-35B 几何表见 `TP_FORWARD_INTEGRATION.md` §2）：
  `token_embd` VocabSplit、`output`(lm_head) RowSplit、`attn_q` RowSplit、`attn_output` ColSplit、`attn_k/v` TP4 回落 Replicated
  （`n_kv_heads=2` 不整除 4）、`indexer.q_proj` RowSplit、`indexer.k_proj` Replicated、`ffn_{gate,up}_shexp` RowSplit、
  `ffn_down_shexp` ColSplit、`ffn_{gate,up,down}_exps` Expert（`#e<id>`，TP4 每 rank 64 专家）、`ffn_gate_inp` Replicated、
  GDN 融合张量（`attn_qkv_gate` / `ssm_beta_alpha` / `ssm_out` / `ssm_conv1d` / `ssm_norm`）**全 Replicated**、
  各类 norm / HC / `output_hc_*` Replicated、PLE 与 `nextn.*` 未入表（`listed=false` → 整份复制）。
- **当前缺口**：`gpu_forward_hc_tp` 仍通过 `WeightTable::find` 取**全量 F32** 权重，只在计算里用 `v.rows/cols` 的区间
  （`gpu_model.hpp` 的 `gpu_forward_hc_tp` 注释已写明「不实际省内存」）。真正按 rank 省显存/省解码需要：
  (a) 一个实现 `model::WeightTable`（非冻结头）的 **TP 包装器**：`RowSplit` 取行区间 `[rows_begin, rows_end)`；`ColSplit` 取每行的
  `[cols_begin, cols_end)` 并压紧成 `[rows, cols_local]`；`Expert` 按 `owns_expert(e)` 决定是否装载；`Replicated` 整份；
  (b) 等 M3-1 的量化权重直算接口（`src/model/real_weights.hpp` 的 additive raw 访问）稳定后再包，避免与 worker-core 并行改同一文件。
- Engine 侧**不**自己切权重：worker 进程各自 `GgufWeightTable` 打开同一 bundle（mmap file-backed，匿名内存峰值小），
  `TpWeightProvider` 负责区间语义；Engine 只持有 `TpWeightProvider` 与 `RankRuntime` 的生命周期。

## 5. 集合通信 hook 点（按层，来自 `TP_FORWARD_INTEGRATION.md` §3）

| 位置 | 张量 / 模式 | 通信 | 数值规格（Qwen4-35B，hidden=2048） |
|---|---|---|---|
| embedding（每 token） | `token_embd` VocabSplit | `tp_allreduce_sum(hidden)` | 2048 float = **8 KiB**（≤16 KiB → PeerWriteOneShot） |
| FullAttn | `attn_q` RowSplit（本地 head）、`attn_k/v` 按 view、`indexer.q_proj` RowSplit / `k_proj` Replicated | 本地算完 attention 后 `attn_output` ColSplit → `tp_allreduce_sum(hidden)` | 8 KiB，每 FullAttn 层每 token 1 次 |
| GDN | 全 Replicated | **不插 allreduce** | 0 次 |
| MoE FFN | router Replicated（各 rank 同 top-8）；只算 `owns_expert(e)` 的专家；shared expert 分片 | routed + shared 合并后 **1 次** `tp_allreduce_sum(hidden)` | 8 KiB，每 MoE 层每 token 1 次 |
| final HC | `output_hc_*` Replicated | 无 | — |
| lm_head | `output` RowSplit（本地 vocab 行） | `tp_allgather_rows(local, whole)` 拼回全 logits | 每 token 1 次 allgather；vocab 248320 可被 2/4 整除（62080 / 124160 行/rank） |

真实 TP4 4 卡实测轮次（`handoff-m3.md`，M2-6 `36017d7`）：`154 = embedding 3 + FullAttn 10×3 + MoE 40×3 + lm_head allgather 1`，
`4,505,088 B/rank`，与 `tests/model/test_gpu_model_tp.cu` 的 `exp_rounds = (nranks > 1) ? 154u : 0u` 断言一致（合成小几何为 22 轮）。

约束（必须遵守，否则死锁）：

1. 所有 TP rank 必须走**完全相同的控制流**；集合调用不能放进「只有部分 rank 执行」的分支（`tp_forward.hpp` 文件头）。
2. `tp_allreduce_sum` 的缓冲是默认 stream 上的连续 float32（4 字节对齐）；当前 `gpu_model` 每算子 D2H，若将来在 host 侧算 partial，
   必须先 H2D 到设备缓冲再调用（`tp_forward.hpp` 注释）。
3. `tp_allgather_rows` 要求各 rank local **等长**：`vocab % tp != 0` 时不满足，需要在 Engine/模型层另行处理（当前几何不触发）。
4. lm_head allgather 后**每个 rank 都会拿到完整 logits**（约 0.95 MiB/token）；只有 rank 0 需要它采样。后续优化方向是
   root-only gather 或各 rank 本地 top-k 归并，但都需要 additive 通信原语，v0 先沿用等长 allgather。
5. `tp == 1` 时这些调用是 no-op（`tp_forward.hpp` §1），Engine 单卡路径保持现状、不必经过 TP 代码。

## 6. CPU 端 API / 配置约束

- **不新增冻结头成员**：`Engine::create` 已接收 `const TopologyHandle&`，`TopologyHandle::spec` 注释就是 `parallel::parse_topology`
  的输入串（`include/pt10/engine.hpp:78-80`）。`pt10-serve` 需要新增的只是把顶层参数转成 `TopologyHandle{spec}`（当前写死 `{}`，
  `src/serve/main.cpp:225`）；建议 CLI 形态 `--topology tp4`（参数名留给实现阶段定，本轮不改 CLI）。
- **`Engine::Info` 映射**：`info().topology` 在 TP 路径改为 `parallel::to_string(topo)`（例如 `"tp4"`，与字段注释一致）；
  单 rank 路径保留 `"gpu-model"` / `"cpu-reference"` 以兼容现有测试断言（`tests/engine/test_engine_real.cpp`、
  `tests/engine/test_engine.cpp`）。`info().devices` 填各 rank 的 `DeviceInfo`（TP 可拿到多卡）。
- **`Usage` / `RequestTelemetry` 映射**：`tp_exchange_bytes` 取 `rt.exchange_bytes()` 在 `generate` 前后的差值
  （现有 `ReferenceEngine::finalize` 里写死 0，TP runner 可经虚接口提供）；`kv_tokens_committed = rank0 position`；
  `kv_bytes = rank0 kv_state_bytes()`（GDN 为复制、KV 为本 rank 本地头，因此是单 rank 口径而非总和）；
  `peak_device_bytes` 目前无 per-device 遥测，保持 0 并在文档注明。
- **`TopologyHandle` 的现状**：`Engine::create` 在 `src/engine/engine.cpp:529` 直接 `(void)topo;`——非空 `spec` 也被**静默忽略**，按单卡路径跑。实现 TP 前的过渡态建议先改为「非空且解析为 `pp != 1` 或未支持的 spec → `Error{Unsupported}`」，避免上层以为已按 `tp4` 分配却静默降级成单卡；代码改动很小（`src/engine/**` 归属本任务），但与「不做大改实现」的约束一起留给实现阶段确认。
- **并发**：v0 `max_concurrency=1`；rank worker 不可重入，`ModelRegistry::lease` 已串行。多并发请求会排队，
  不要在多请求之间交错 rank 控制帧（一个请求的 `RESET → STEP... → 完成` 必须整段完成）。
- **`dry_run`**：`cfg.dry_run=true` 时不应 fork/CUDA 初始化；只按 `GgufWeightTable` 打开 bundle 报结构与可算性
  （与当前真实路径一致），`generate()` 仍抛 `Unsupported`。

## 7. 采样、取消、确定性与错误传播

- **采样只在 rank 0**（host）：`sample_token` + `SamplerBuffer` + `rng` 都在 rank 0；worker 不做任何随机或分支决策，
  避免跨 rank 采样漂移。贪心（`temperature<=0`）下与单卡结果应逐 token 一致；采样下同一 seed 可复现。
- **取消 / stop / sink 返回 false**：只在 rank 0 判定（`ReferenceEngine::generate` 现有逻辑）。一旦决定停止，
  rank 0 必须**广播 `SHUTDOWN` 或发下一帧 `RESET`**，否则 worker 会停在等待帧处——worker 循环必须对 EOF / 管道断开发
  正常退出（`exit 0`）并把错误回传 launcher；`generate` 的 `cancelled` 语义不变。
- **错误**：某 rank 在 `gpu_forward_hc_tp` 内抛 `Error{Contract/InvalidArgument/...}` 时，该 rank 回 `ERR{code, message}` 后退出；
  rank 0 收到 `ERR` 或管道 EOF 应把当前 `generate` 以 `Error{Parallel}`（HTTP 层映射 503）结束，并让其余 rank 退出。
  **缺口**：`RankRuntime` 当前没有超时/abort 语义，若某 rank 在 allreduce 中等待，其它 rank 退出会导致
  等 rendezvous 超时（取决于实现）。这需要在 `src/parallel/**`（非本任务 scope）补超时或由 launcher 统一 `SIGKILL` 回收；
  设计上 Engine 只做「失败即终止全部 rank，不继续服务」，不尝试热恢复。
- **确定性**：`gpu_forward_hc_tp` 的浮点归约顺序由集合通信实现决定（PeerWriteOneShot / PushReduce / HostStaging 结果在
  1e-5–1e-3 级别可不同，见 `tests/model/test_gpu_model_tp.cu` 的 2e-3 门）；同一拓扑、同一路径下应逐位可复现。
  Engine 层不应假设 TP logits 与单卡 logits 逐位相等（M2 单卡与 golden `max|Δlogit|≈0.005`，TP4 top-10 10/10、top-1=4960）。

## 8. 权重内存与状态布局（TP4 视角）

- `GpuModelState`（`src/model/gpu_model.hpp:68-85`）是 host 侧状态：`position`、每层 `GdnSlot{conv_hist, ssm}`、每层
  `FullSlot{keys, values, indexer_keys}`。GDN 全 Replicated（每 rank 一份），FullAttn 的 Q 头本地化后 KV/indexer 按该 rank 的本地
  Q 头数保存（TP4 每 rank 4 head；KV 头为 GQA 共享，按需复制）。这与 `TP_FORWARD_INTEGRATION.md` §3.3 一致。
- 主机 Anonymous 峰值预算 ≤8 GB（`docs/CONTRACTS.md` 口径）、单卡显存 ≤16 GB：多 rank 时**每个进程**各自有一份
  `GgufWeightTable`（mmap 文件页不算匿名）与 `GpuModelState` 主机向量；4 rank 同机时匿名内存是单 rank 的 ≈4 倍（GDN 复制），
  需在实现阶段用 `smaps_rollup` 实测（M2 阶段 4 卡实测每卡 1513 MiB 显存，主机匿名峰值未单独记录，属待测项）。
- 当前 `gpu_forward_hc` / `gpu_forward_hc_tp` 逐算子 `cudaMalloc`+H2D+sync+D2H（正确性优先），是 M3-1（worker-core）
  的重构对象；TP Engine 应消费重构后的接口，不复制旧实现。

## 9. 未实现边界（明确清单）

| 项 | 现状 | 归属 / 说明 |
|---|---|---|
| Engine 多 rank TP 路径 | **未实现**：`Engine::create` 忽略 `TopologyHandle`；`pt10-serve` 传空 `TopologyHandle{}` | 本文件设计；实现需改 `src/engine/**` + `src/serve/**`（+ 可能 launcher 脚本） |
| 2TP+2PP / PP `send/recv` | 未实现；`parse_topology("2tp2pp")` 与离线 `ShardPlan` 可解析/给视图，Engine 应拒绝 `pp != 1` | 需先 additive 扩冻结头（M2 裁决推迟） |
| 权重按 rank 真正省内存 | 未实现：`gpu_forward_hc_tp` 仍 `WeightTable::find` 全量 F32，只用局部区间计算 | 依赖 §4 的 TP 包装器 + M3-1 raw 量化权重接口 |
| PLE 接入 TP / 前向 | 未实现：`PleTable` 尚未进 `gpu_model`；分片表未列 PLE（`listed=false` → Replicated） | `handoff-m3.md` 列为 M3 功能尾项；注入点 `blk.1` attention HC read 前（4 条残差流） |
| lm_head 只回 rank 0 / 本地 top-k | 未实现：当前所有 rank 走 `tp_allgather_rows` 拿全 logits | 需 additive 通信原语，M3+ |
| `RankRuntime` 失败超时 / abort | 未实现；仅依赖 launcher 回收 | `src/parallel/**` 后续 |
| `peak_device_bytes` 每卡遥测 | 未实现：`Usage`/`Telemetry` 恒 0 | 后续可读 `nvidia-smi`/`cudaMemGetInfo` 峰值 |
| 真实 bundle 4-rank TP 的 Engine 端到端 / HTTP | 未实现也未测：M2-6 只在 `tests/model/test_gpu_model_tp.cu` 模型层验（4 卡 top-10 10/10、top-1=4960、260.19 s、1513 MiB/卡，`handoff-m3.md`）；本轮 T-4 只跑了单卡真实 `engine_real` 的 `dry_run`/构造（`topology=gpu-model`，未跑整模前向） | 待实现后以 `PT10_REAL_ENGINE=1` 独占窗口验一次 |

## 10. 建议验收顺序（实现阶段）

1. **合成 Engine TP 单测**（快、主机 + 2 GPU）：`fork` 2 进程，rank 0 用 `TpGpuRunner` 跑 `Engine::create(synthetic:moe, topo={"tp2"})`，
   与单卡 `synthetic:moe` 贪心输出逐 token 比对（合成小几何，步数短）；断言 `Usage.tp_exchange_bytes > 0`、
   `info().topology == "tp2"`、`reset` 后第二次 `generate` 与全新引擎一致（复用现有 `tests/engine` 多轮语义断言）。
2. **真实 bundle 4-rank**：复用/扩展现有 `tests/model/test_gpu_model_tp.cu` 的 fork 范式，`PT10_REAL_ENGINE=1` 跑 1 token 贪心，
   对照 golden top-1=4960 与 `rounds` 计数，记录每卡显存与主机 Anonymous 峰值（独占 GPU 窗口 + `pt10-gpu.lock`）。
3. **HTTP**：`pt10-serve --topology tp4 --gguf <bundle>` 起服后的多轮请求由现有 `t_multi_turn` 同类用例覆盖；单卡 HTTP 多轮已由
   `tests/server/test_server.cpp` 的 `t_multi_turn`（MockEngine）覆盖协议层，真实引擎前向在阶段 2 验。
4. 回归门：`pt10_test_engine`、`pt10_test_server`、`pt10_test_parallel_tp_forward`（2-rank）、`pt10_test_gpu_model_tp`（合成 2/4-rank）全过；
   不改冻结头、不破坏单卡默认路径。
