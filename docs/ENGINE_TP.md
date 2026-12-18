# Engine 多 rank TP 实现与用法（`docs/ENGINE_TP.md`）

更新时间：2026-12-18（GMT+8）。owner：w-engine（看板 T-4 设计 / T-10 M4-4 落地）。
本文描述已实现的方案 A：`pt10-serve` / `Engine::create` 的多 rank TP 进程编排、控制协议、
权重/状态归属、用法、测试与已知边界。

## 1. 实现状态一览

| 项 | 状态 | 位置 / 证据 |
|---|---|---|
| `Engine::create(cfg, topo, tok)` 消费 `TopologyHandle::spec`（空 = 单进程单卡，不动） | **已实现** | `src/engine/engine.cpp`（`parse_engine_topology` / `create_tp_engine`） |
| 同 TP 组全层切分 `tp2` / `tp4`（`pp == 1`） | **已实现** | `parse_topology` → `ShardPlan` → `TpWeightProvider`（`src/parallel/tp_forward.hpp`） |
| `pp != 1`（2TP+2PP）或非 tp2/tp4 拓扑 | **拒绝**：`Error{Unsupported}` | `src/engine/engine.cpp` 拓扑校验；不静默降级 |
| rank0 进程持有 HTTP + `TpGpuRunner`，worker ranks 纯命令循环 | **已实现** | `src/engine/engine.cpp`（`TpGpuRunner`）、`src/engine/tp_control.*` |
| 控制帧协议 RESET/STEP/SHUTDOWN/OK/ERR/READY（socketpair） | **已实现** | `src/engine/tp_protocol.*`、`src/engine/tp_control.*` |
| 各 rank 各自 `GgufWeightTable` + `TpWeightProvider`（mmap 共享文件页） | **已实现** | `create_tp_engine` / `gpu_worker_main` |
| worker 启动/就绪/错误/关闭握手、异常回收（无僵尸子进程） | **已实现** | `TpWorkerGroup`（`wait_ready` / `shutdown` / `terminate`）、`PR_SET_PDEATHSIG=SIGKILL` |
| `pt10-serve --topology SPEC` CLI 透传 | **已实现** | `src/serve/main.cpp` |
| `info().topology` / `info().devices`、`Usage`/`Telemetry.tp_exchange_bytes` | **已实现** | TP 路径填 `parallel::to_string(topo)`、各 rank 的 `DeviceInfo`、`generate` 前后 `RankRuntime::exchange_bytes()` 差值 |
| 无 GPU 协议/启动器/清理单测 | **已实现** | `tests/engine/test_engine_tp.cpp`（`pt10_test_engine_tp`，147 断言） |
| 真实多 rank 端到端（opt-in） | **已实现** | `tests/engine/test_engine_tp_real.cpp`（`PT10_REAL_ENGINE_TP=1`） |
| 2TP+2PP 的 PP `send/recv` | 未实现（需先 additive 扩冻结头） | 见 §7 边界 |
| lm_head 只回 rank 0 / 本地 top-k 归并 | 未实现（当前各 rank `tp_allgather_rows` 拿全 logits） | 需 additive 通信原语 |
| `RankRuntime` 失败超时 / abort | 未实现（依赖 launcher 强制回收） | 见 §7 边界 |
| 每卡 `peak_device_bytes` 遥测 | 未实现（保持 0） | 后续可读 `cudaMemGetInfo`/`nvidia-smi` |

前向数值/集合通信语义由模型层 `gpu_forward_hc_tp`（`src/model/gpu_model.cu` 转发到
`gpu_forward_tp_fast.cu` 或旧实现，接口不变）提供；Engine 不复制前向实现，也不改冻结头
`include/pt10/engine.hpp` 与 `docs/CONTRACTS.md`。

## 2. 进程模型（方案 A，实际落地形态）

```text
rank0 = 调用 Engine::create 的进程（pt10-serve 主进程；未初始化 CUDA）
  ├─ 解析 TopologyHandle::spec（tp2/tp4，pp==1；空 = 原单进程路径）
  ├─ fork N-1 个 worker 子进程（rank 1..N-1），每个 worker 一条 socketpair 控制通道
  ├─ rank0 自己：打开 GgufWeightTable → RankRuntime(rank 0) → TpWeightProvider →
  │              TpGpuRunner → 等全部 worker READY → 传给 ReferenceEngine
  └─ pt10-serve：起 HttpServer（与单卡路径相同，只注册一个 Engine 别名）→ 阻塞服务
       └─ 请求 → ReferenceEngine::generate → TpGpuRunner reset/step（所有 rank 同序）
worker rank r（子进程）：
  ├─ PR_SET_PDEATHSIG=SIGKILL（rank0 异常死亡时自动被杀，不留孤儿占显存）
  ├─ 打开自己的 GgufWeightTable（mmap 共享文件页）→ DeviceArena(device_ids[r]) →
  │  RankRuntime(rank r) → attach_profile → TpWeightProvider
  ├─ 发 READY{rank, position=0}
  └─ 纯命令循环：读 RESET/STEP/SHUTDOWN 帧 → 本地执行 → 回 OK{position} 或 ERR{code,msg}
       （不做采样、不解析 prompt、不碰 HTTP/分词器）
```

关键约束：

- **fork 必须早于任何 CUDA 初始化**：`Engine::create` 带非空 `TopologyHandle::spec` 时会
  先 fork worker，再由 rank0 打开表、探测设备并创建 CUDA context。`pt10-serve` 在调用
  `Engine::create` 之前只加载分词器（CPU/文件 IO），满足此约束；不要在已初始化 CUDA 或
  多线程进程里调用带 TP 拓扑的 `Engine::create`。
- **设备映射**：`topology.device_ids` 是 `CUDA_VISIBLE_DEVICES` 列表内的可见下标（与
  `parse_topology` 一致，默认 `0..N-1`）。若设置了 `CUDA_VISIBLE_DEVICES`，可见条目数会
  在解析时校验；物理 GPU 的可见顺序由调用方通过 `CUDA_VISIBLE_DEVICES` 控制，例如
  `CUDA_VISIBLE_DEVICES=2,3 --topology tp2` 让 rank0/rank1 用可见设备 0/1（物理 2/3）。
  `--topology tp2:dev=1,2` 可显式指定可见下标（rank0 用可见设备 1，rank1 用 2）。
- **设备选择顺序**：rank0 在所有进程里第一个启动（先于 worker 完成 bootstrap），
  `RankRuntime` 的 ipc rendezvous 依赖此顺序；每个进程在创建 CUDA context 前不触碰 GPU。
- **主进程退出**：正常路径 `Engine` 析构 → `TpGpuRunner` 析构 → `TpWorkerGroup::shutdown`
  广播 `SHUTDOWN`、等 `OK`、`waitpid` 回收；`pt10-serve` 被 SIGTERM/SIGKILL 等硬终止时，
  worker 由 `PR_SET_PDEATHSIG=SIGKILL` 带走。异常路径（rank0 本地前向抛错、worker ERR/EOF）
  由 `TpWorkerGroup::fail` / `terminate` 关闭控制 fd、SIGTERM→SIGKILL 并 `waitpid` 回收。

## 3. 控制帧协议（`src/engine/tp_protocol.*`）

每个 worker 一条 `AF_UNIX` socketpair，小端定长头 12 字节 + 变长负载：

```text
[0..3]  uint32 magic   = 0x50543130 ("PT10")
[4..5]  uint16 version = 1
[6]     uint8  type    (1=RESET, 2=STEP, 3=SHUTDOWN, 4=OK, 5=ERR, 6=READY)
[7]     uint8  reserved (必须 0)
[8..11] uint32 payload_len (上限 16 MiB)
[12..]  payload
```

| 帧 | 方向 | 负载 | 说明 |
|---|---|---|---|
| `RESET` | rank0 → worker | 空 | worker 清零本地 GDN/KV/indexer 状态、position=0 |
| `STEP` | rank0 → worker | `u32 start_pos, u32 n_tokens, i32 tokens[n_tokens]` | 所有 rank 以相同顺序进入 `gpu_forward_hc_tp` |
| `SHUTDOWN` | rank0 → worker | 空 | worker 回 `OK{last_position}` 后退出（exit 0） |
| `OK` | worker → rank0 | `u32 position` | RESET/STEP/SHUTDOWN 的成功回复 |
| `ERR` | worker → rank0 | `u32 code, u32 msg_len, bytes msg` | worker 失败；rank0 包装为 `Error{Parallel}` |
| `READY` | worker → rank0 | `u32 rank, u32 position` | worker bootstrap 完成、进入命令循环 |

- `decode_frame` 严格校验 magic/version/type/reserved/payload 长度与整帧长度一致，拒绝截断、
  尾随字节、超长负载；`read_frame_fd` 区分 EOF（干净关闭）与截断/坏帧（错误）。
- 错误传播：worker 在任何阶段（包括启动 bootstrap）失败会回 `ERR{原 Error::Code, message}`
  后退出；`TpWorkerGroup` 把它包成 `Error{Code::Parallel}`（HTTP 层映射 503），detail 保留
  `Contract/InvalidArgument/...: 原消息`，并回收全部 worker。rank0 本地 `gpu_forward_hc_tp`
  抛错时原样上抛（如 `Device`/`Capacity`），同时强制回收 worker 组。
- `TpGpuRunner::step` 先向所有 worker 发 `STEP`，再本地进入 `gpu_forward_hc_tp`，最后收集
  所有 `OK` 并校验 position 与 rank0 一致；不一致按 `Contract` 报错并回收组。
- 取消/stop/采样/停止序列只发生在 rank0（`ReferenceEngine` 现有逻辑）；`generate` 结束
  （含取消）不改变 worker 状态，下一次 `generate` 入口的 `reset()` 会广播 `RESET`。

## 4. 权重、状态与遥测归属

- **权重**：每个 rank 各自构造 `GgufWeightTable`（mmap 共享文件页，不复制整份权重）；
  分片视图由各 rank 的 `TpWeightProvider` 决定（`RowSplit`/`ColSplit`/`Expert`/`Replicated`
  规则见 `src/parallel/TP_FORWARD_INTEGRATION.md`）。模型层 `gpu_forward_hc_tp` 按视图取本地
  权重并调用集合通信，Engine 不自己切权重。
- **状态**：每个 rank 持自己的 `GpuModelState`（GDN 全复制，FullAttn KV/indexer 按本地头）；
  rank0 的 `position` 与所有 worker 在每步后校验一致。`reset()` 本地清零 + 广播 `RESET`。
- **集合通信**：`RankRuntime`（ipc rendezvous，`PT10_RDZV_KEY` 由 Engine 每次创建生成唯一
  字符串；`exchange_pool_bytes=32 MiB`，`DeviceArena` 96 MiB 首块）。所有 rank 对同一
  `STEP` 走完全相同的 `gpu_forward_hc_tp` 路径（输出指针都非空），集合调用顺序一致。
- **`Engine::Info`**：`topology = parallel::to_string(topo)`（如 `"tp2"`/`"tp4"`，带显式 dev
  时含 `:dev=...`）；`devices` 填本拓扑各 rank 的 `DeviceInfo`（按 `device_ids` 顺序，来自
  rank0 在 fork 后 `probe_devices()`）。空 spec 路径保持 `"gpu-model"`/`"cpu-reference"` 与
  空 `devices` 不变。
- **`Usage` / `RequestTelemetry`**：
  - `tp_exchange_bytes` = `generate()` 期间 `RankRuntime::exchange_bytes()` 的差值（rank0
    口径，包含 allreduce 与 lm_head allgather；单卡 0）；
  - `kv_tokens_committed` = rank0 `position`；`kv_bytes` = rank0 `kv_state_bytes()`（GDN 复制、
    KV 本地头，单 rank 口径而非总和）；
  - `peak_device_bytes` 仍为 0（无 per-device 峰值遥测）。
- **`dry_run`**：带非空 topology 的 `dry_run=true` 只解析拓扑并打开 bundle 报结构
  （`info().topology` 为 `to_string(topo)`，`devices` 为空），**不 fork、不初始化 CUDA**；
  `generate()` 仍抛 `Unsupported`。显式 `PT10_ENGINE_BACKEND=cpu` + 非空 topology 且非
  dry_run 时 `create` 抛 `Unsupported`（TP 仅支持 GPU 前向）。
- **合成路径**：`synthetic:<moe|dense>` + 非空 topology 抛 `Unsupported`（合成权重走 CPU
  参考引擎，不走 GPU TP 管线）。

## 5. 用法

`pt10-serve` 新增 `--topology SPEC`（空 = 现有单进程路径完全不变）：

```bash
# 单卡（保持原行为；TopologyHandle 为空）
PT10_ENGINE_BACKEND=gpu ./build/src/serve/pt10-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --model-id pt10-real --port 8080

# 多 rank TP2（使用可见设备 0,1；需要 CUDA 可见设备 >= 2）
CUDA_VISIBLE_DEVICES=0,1 PT10_ENGINE_BACKEND=gpu ./build/src/serve/pt10-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --topology tp2 --model-id pt10-real --port 8080

# 多 rank TP4（四卡；显式指定可见设备下标）
CUDA_VISIBLE_DEVICES=0,1,2,3 ./build/src/serve/pt10-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --topology tp4:dev=0,1,2,3 --model-id pt10-real --port 8080
```

启动日志会打印 `topology=tp2 devices=2` 等字段。HTTP 路由/请求格式与单卡完全一致
（`docs/API.md`）。

Engine API（不改冻结头，签名不变）：

```cpp
pt10::EngineConfig cfg;
cfg.model_path = "/path/to/bundle.gguf-bundle";
pt10::TopologyHandle topo;
topo.spec = "tp2";  // 空 = 单进程单卡；支持 tp2 / tp4（pp==1）
auto engine = pt10::Engine::create(cfg, topo, tokenizer);  // 调用前进程不得初始化 CUDA
```

限制：`--mock-model` 与 `--topology` 互斥（`pt10-serve` 返回 2）；`--topology` 语法错误抛
`InvalidArgument`；`pp != 1`（如 `2tp2pp`、`pp2`）或 `tp1/tp3/...` 抛 `Unsupported`；
`CUDA_VISIBLE_DEVICES` 列出的设备数不足 `tp*pp` 时抛 `InvalidArgument`。

## 6. 测试与验证

| 测试 | 类型 | 覆盖 | 默认行为 |
|---|---|---|---|
| `pt10_test_engine_tp` | 无 GPU | 帧编解码/损坏拒绝、socketpair I/O（EOF/截断/超时）、`run_worker_loop`（RESET/STEP/SHUTDOWN、OK/ERR、坏帧、EOF）、`TpWorkerGroup` fork/握手/广播/错误传播/启动失败/异常退出/析构清理（无僵尸）、`Engine::create` 拓扑拒绝（pp!=1、tp1/tp3/tp8、可见设备不足、合成 TP）与空 spec 单进程保持 | 必跑 |
| `pt10_test_engine_tp_real` | 真实 bundle，opt-in | 分词器 + topology `dry_run`/`pp!=1` 拒绝；`PT10_REAL_ENGINE_TP=1` 时 `Engine::create` 多 rank + prompt `{1,2,3}` 贪心生成，检查 topology/devices、`tp_exchange_bytes > 0`、kv 字段、golden top-1=4960 解码一致、主动销毁 Engine 后 worker 回收 | 未设 env 或 bundle 缺失返回 77（SKIP） |
| `pt10_test_engine` / `pt10_test_engine_real` / `pt10_test_server` | 回归 | 现有合成 decode/多步/多轮、真实引擎 dry_run/构造、HTTP/SSE 全链路 | 全过 |

**本轮实测（2026-12-18，`/public/src/pt10-engine`，`--cuda yes` 构建 68/68 ALL OK）**：
- `pt10_test_engine_tp`：**147 passed, 0 failed**（rc=0）。
- `pt10_test_engine`：**1151 passed, 0 failed**（rc=0）；`pt10_test_server`：**160 passed, 0 failed**
  （rc=0）；`pt10_test_engine_real`（未设 `PT10_REAL_ENGINE`）：**17 passed, 0 failed (SKIP e2e)**，
  rc=77；`pt10_test_engine_tp_real`（未设 `PT10_REAL_ENGINE_TP`）：**5 passed, 0 failed (SKIP e2e)**，
  rc=77。
- `pt10-serve --mock-model --topology tp2`：打印错误并退出码 2（`--topology requires real engine`）。
**真实多 rank e2e（TP2，2026-12-18 12:46，独占四卡窗口，`/public/src/pt10-gpu.lock`）**：
- 命令（`/public/src/pt10-engine/build`）：
  `PT10_REAL_ENGINE_TP=1 PT10_ENGINE_TP_SPEC=tp2 PT10_ENGINE_TP_MAX_TOKENS=1 CUDA_VISIBLE_DEVICES=0,1 ./tests/engine/pt10_test_engine_tp_real`
- 结果：`test_engine_tp_real: 19 passed, 0 failed`（rc=0）；`topology=tp2 devices=2 model=Qwen4 35b A3B Uncensored vocab=248320 context=1048576 create_ms=816.3`。
- prompt `{1,2,3}` 贪心 `max_tokens=1`：`completion=1 finish=length kv_tokens=3 kv_bytes=65,925,120
  tp_exchange_bytes=1,750,016`（= 153×8192 B allreduce + 496,640 B allgather，与 TP2 几何/字节账一致；
  rounds 按模型层口径为 154：153 allreduce + 1 allgather，Engine 冻结头不暴露 rounds 字段）；
  输出 3 字节 UTF-8 `EF BC 9A`（"："），与 golden top-1=4960 的 `decode_incremental` 完全一致。
- 耗时/资源：generate 墙钟 **1038.3 ms**（prefill 1037.6 ms，decode 0.6 ms，ttft 1038.2 ms）；
  外层 `/usr/bin/time -v` elapsed 2.63 s（含分词器/两次 bundle 打开/dry_run/Engine 创建），
  主进程 Max RSS 3,366,496 KB（≈3.21 GiB）；0.2 s 采样 40 点 GPU 峰值 gpu0 367 MiB / gpu1 375 MiB。
- 清理：运行前后四卡均 0 MiB；退出后 `pgrep` 无残留 `pt10_test_engine_tp_real`/子进程；GPU 锁已释放。
  日志：`/public/src/pt10-engine/logs/m4-tp-engine-e2e-tp2.log`、`m4-tp-e2e-gpu.samples`、
  `m4-tp-e2e-before.txt`。
- 说明：TP4 的 Engine 端到端本轮未由 T-10 执行（每阶段整模真实 3-token 运行预算 1 次，已用于 TP2）；
  TP4 模型层由 T-7 验证（4-rank golden 10/10、top-1=4960）；Engine 的 TP2/TP4 共用同一进程编排与
  控制协议，`parse_topology`/`ShardPlan`/`Devices` 已覆盖两档。

## 7. 已知边界与未做

| 项 | 现状 / 说明 |
|---|---|
| 2TP+2PP / PP `send/recv` | 不支持；`Engine::create` 对 `pp != 1` 抛 `Unsupported`，不静默按单卡跑。需先 additive 扩冻结头 |
| `tp1` / `tp3` / `tp>4` | 拒绝（仅 tp2 / tp4；`tp4` 几何需 `attn_q` 等可切分、`attn_k/v` 按 `TP_FORWARD_INTEGRATION.md` 回落） |
| 合成权重引擎 TP | 不支持（合成 `synthetic:*` 走 `CpuReferenceModel`；TP 仅真实 bundle + GPU 前向） |
| CPU 后端 + TP | 非 dry_run 时抛 `Unsupported`（`PT10_ENGINE_BACKEND=cpu` 不支持非空 topology） |
| 并发 | `max_concurrency=1` 为预期用法；`ModelRegistry::lease` 串行请求，不要在多请求间交错控制帧；同一 `TpGpuRunner` 不支持并发 `step` |
| worker 在集合通信中失败 | `RankRuntime` 暂无 abort/超时原语：若某 rank 在 allreduce 等待中死亡，其余 rank 可能阻塞在集合核里；Engine 在 rank0 侧异常/析构会 SIGTERM→SIGKILL 回收全部 worker，硬杀由 `PR_SET_PDEATHSIG` 兜底；外部运行建议加超时保护 |
| 启动超时 | `wait_ready` 为阻塞读（worker bootstrap 侧有 `RankRuntime` 120 s rendezvous 超时）；不会无限等但无独立 watchdog |
| lm_head 全量 logits | 所有 rank 仍通过 `tp_allgather_rows` 拿完整 logits（非仅 rank0）；后续需 additive 通信原语做 root-only gather 或本地 top-k |
| `peak_device_bytes` | TP 路径仍为 0；单卡/TP 均无 per-device 峰值遥测 |
| PLE | Engine 前向未接 PLE（与单卡路径一致，归后续里程碑）；TP 权重表未列 PLE 张量按 Replicated 处理（若未来接入） |
| 多 TP Engine 实例 | 同一进程可顺序创建/销毁多个 TP Engine（每次独立 `PT10_RDZV_KEY`）；不要并发创建两个 TP 组 |
| 信号退出 | `pt10-serve` 正常退出（HttpServer 停止 → Engine 析构）走 `SHUTDOWN` 握手回收；被 SIGKILL/SIGTERM 硬杀时靠 worker `PR_SET_PDEATHSIG=SIGKILL` 回收；不保证优雅 flush |
