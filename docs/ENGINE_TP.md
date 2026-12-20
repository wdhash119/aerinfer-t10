# Engine 多 rank TP 实现与用法（`docs/ENGINE_TP.md`）

更新时间：2026-12-18（GMT+8）。owner：w-engine（看板 T-4 设计 / T-10 M4-4 落地 / T-17 M5-2 TP 补全 / T-22 M6-1 Engine PLE e2e 与文档同步）。
本文描述已实现的方案 A：`aerinfer-serve` / `Engine::create` 的多 rank TP 进程编排、控制协议、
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
| `aerinfer-serve --topology SPEC` CLI 透传 | **已实现** | `src/serve/main.cpp` |
| `info().topology` / `info().devices`、`Usage`/`Telemetry.tp_exchange_bytes` | **已实现** | TP 路径填 `parallel::to_string(topo)`、各 rank 的 `DeviceInfo`、`generate` 前后 `RankRuntime::exchange_bytes()` 差值 |
| 无 GPU 协议/启动器/清理单测 | **已实现** | `tests/engine/test_engine_tp.cpp`（`pt10_test_engine_tp`，192 断言：新增 OK peak 负载、worker 早退/EOF/STEP 后退出健康检查、pre-fork 设备预检） |
| 真实多 rank 端到端（opt-in） | **已实现** | `tests/engine/test_engine_tp_real.cpp`（`PT10_REAL_ENGINE_TP=1`，`PT10_ENGINE_TP_SPEC` 支持 tp2/tp4；核对 topology/devices/输出/tp_exchange_bytes 公式/peak_device_bytes；golden 默认 top-1=4960，`PT10_GPU_PLE=1` 时 top-1=96021） |
| HTTP/TP2 真实端到端脚本 | **已实现** | `tests/engine/serve_tp2_e2e.py`（后台起 `aerinfer-serve --topology tp2`，两轮真实请求 + 可选单卡配对，SIGTERM 清理/GPU 回 0） |
| 设备显存峰值遥测 `peak_device_bytes` | **已实现** | `DeviceMemoryMonitor`（engine.cpp，cudaMemGetInfo 10ms 采样）＋ worker OK 帧上报；TP 口径为各 rank 峰值之和（见 §4） |
| PLE opt-in（`PT10_GPU_PLE=1`）在 Engine 单卡/TP 生效 | **已实现**（单卡 M4-5/T-14；TP M5-1/T-16；Engine e2e M6-1/T-22） | 各 rank 继承 env、replicated 计算、无新增集合通信；真实 Engine 单卡与 TP2 输出 PLE golden top-1=96021（见 §4/§6/§7） |
| Engine PLE 真实 e2e（opt-in） | **已实现** | `tests/engine/test_engine_ple_real.cpp`（`PT10_REAL_ENGINE_PLE=1`；`PT10_ENGINE_TP_SPEC` 空=单卡、`tp2`/`tp4`=多 rank TP；核对输出/公式/peak_device_bytes） |
| worker 健康检查 / 早退错误路径 | **已实现** | `TpWorkerGroup::check_workers_alive`（RESET/STEP 前 + STEP 回复后 waitpid WNOHANG）；EOF/ERR 错误 detail 带 exit code/signal |
| 未设 `CUDA_VISIBLE_DEVICES` 的 fork 前设备预检 | **已实现（尽力而为）** | `count_nvidia_device_nodes()` 扫描 `/dev/nvidiaN`（`PT10_ENGINE_DEV_DIR` 可覆盖，仅测试）；读不到节点时保持 fork 后探测 |
| 并发 `generate` 串行化 | **已实现** | `ReferenceEngine` 内 `std::mutex`（即使 `max_concurrency>1` 也只有一个 forward 在飞） |
| 2TP+2PP 的 PP `send/recv` | 未实现（需先 additive 扩冻结头） | 见 §7 边界 |
| lm_head 只回 rank 0 / 本地 top-k 归并 | 未实现（当前各 rank `tp_allgather_rows` 拿全 logits） | 需 additive 通信原语 |
| `RankRuntime` 集合内失败 abort / 超时 | 未实现（依赖 launcher 强制回收；step 前后健康检查只能拦早退） | 见 §7 边界 |

前向数值/集合通信语义由模型层 `gpu_forward_hc_tp`（`src/model/gpu_model.cu` 转发到
`gpu_forward_tp_fast.cu` 或旧实现，接口不变）提供；Engine 不复制前向实现，也不改冻结头
`include/pt10/engine.hpp` 与 `docs/CONTRACTS.md`。

## 2. 进程模型（方案 A，实际落地形态）

```text
rank0 = 调用 Engine::create 的进程（aerinfer-serve 主进程；未初始化 CUDA）
  ├─ 解析 TopologyHandle::spec（tp2/tp4，pp==1；空 = 原单进程路径）
  ├─ fork N-1 个 worker 子进程（rank 1..N-1），每个 worker 一条 socketpair 控制通道
  ├─ rank0 自己：打开 GgufWeightTable → RankRuntime(rank 0) → TpWeightProvider →
  │              TpGpuRunner → 等全部 worker READY → 传给 ReferenceEngine
  └─ aerinfer-serve：起 HttpServer（与单卡路径相同，只注册一个 Engine 别名）→ 阻塞服务
       └─ 请求 → ReferenceEngine::generate → TpGpuRunner reset/step（所有 rank 同序）
worker rank r（子进程）：
  ├─ PR_SET_PDEATHSIG=SIGKILL（rank0 异常死亡时自动被杀，不留孤儿占显存）
  ├─ 打开自己的 GgufWeightTable（mmap 共享文件页）→ DeviceArena(device_ids[r]) →
  │  RankRuntime(rank r) → attach_profile → TpWeightProvider
  ├─ 发 READY{rank, position=0}
  └─ 纯命令循环：读 RESET/STEP/SHUTDOWN 帧 → 本地执行 → 回 OK{position,peak} 或 ERR{code,msg}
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
| `OK` | worker → rank0 | `u32 position, u64 peak_device_bytes`（12 字节；兼容旧 4 字节） | RESET/STEP/SHUTDOWN 的成功回复；`peak_device_bytes` 为 worker 自上次 RESET 以来本地设备采样峰值（字节，0=未采样/旧格式） |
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
- 健康检查：`reset_all`/`send_step` 广播前与 `wait_step_replies` 收齐回复后用 `waitpid(WNOHANG)`
  探测已退出的 worker，发现后报 `Error{Parallel}`（detail 为 `exit code N` / `killed by signal N`）
  并回收全组；这样 worker 在两步之间早退时 rank0 不会进入下一次集合通信。读回复 EOF/ERR 的错误
  也尝试拿 worker 退出状态写入 detail。worker 在集合通信内部失败仍属 §7 已披露边界。

## 4. 权重、状态与遥测归属

- **权重**：每个 rank 各自构造 `GgufWeightTable`（mmap 共享文件页，不复制整份权重）；
  分片视图由各 rank 的 `TpWeightProvider` 决定（`RowSplit`/`ColSplit`/`Expert`/`Replicated`
  规则见 `src/parallel/TP_FORWARD_INTEGRATION.md`）。模型层 `gpu_forward_hc_tp` 按视图取本地
  权重并调用集合通信，Engine 不自己切权重。
- **状态**：每个 rank 持自己的 `GpuModelState`（GDN 全复制，FullAttn KV/indexer 按本地头）；
  rank0 的 `position` 与所有 worker 在每步后校验一致。`reset()` 本地清零 + 广播 `RESET`。
- **PLE（opt-in，`PT10_GPU_PLE=1`）**：调用方必须在 `Engine::create`（TP 时 fork）前设置环境变量；
  worker 由 fork 继承同一进程环境（`gpu_worker_main` 只覆盖 `PT10_RDZV_KEY`/`PT10_TP_TIMING` 并清
  `PT10_FORCE_HOST_STAGING`，不动 `PT10_GPU_PLE`）。各 rank 用自己的 `GgufWeightTable`（mmap 共享文件页）
  在 `blk.1` 的 attention HC read 前按单卡一致语义注入 PLE，**replicated 计算、无新增集合通信**
  （TP4 3-token `rounds=154`、`exchange_bytes=4,505,088` 与无 PLE 不变）；各 rank 的 PLE 权重缓存
  （每进程 256 MiB 预算）与常驻 staging 各自独立，状态在 `GpuModelState::ple`（`reset()` 连同
  `reset_gpu_state` 清零，成功提交阶段写回，各 rank ngram/history 一致）。Engine 单卡/TP 实测输出
  PLE 基线 top-1=96021；未设 `PT10_GPU_PLE` 时仍为无 PLE golden top-1=4960。CPU 参考后端未接 PLE。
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
  - `peak_device_bytes`（M5-2 实现）：`DeviceMemoryMonitor` 在本地设备上每 10ms 调
    `cudaMemGetInfo` 记录 `used = total - free` 的采样最大值（`reset()`/RESET 时重置为当前值），
    `finalize()` 时取一次即时采样后上报。口径：
    - **单卡**：rank0 本地 1 张卡的 `used` 峰值（字节）；
    - **TP**：rank0 本地峰值 + 各 worker 在最近一次 OK 上报的本地峰值之和（各 rank 自 RESET
      以来的采样峰值之和，上界口径；worker 峰值经 OK 帧 `peak_device_bytes` 回传）；
    - `used` 是整卡已用显存（包含 CUDA context、常驻权重缓存、本次 forward 临时缓冲以及同卡
      其他进程占用），不是引擎单独计量；采样间隔 10ms，故为真实峰值的下界；`Usage` 与
      `RequestTelemetry` 同值；CPU 参考/合成/`dry_run` 仍为 0。
    - 测试断言：真实 `pt10_test_engine_tp_real` 要求 `>0` 且 `<= n_ranks × 2 GiB`；
      `pt10_test_engine_real`（GPU 后端）要求 `>0` 且 `<= 2 GiB`；合成 `pt10_test_engine` 仍断言 0。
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

# PLE opt-in（单卡或 TP2/TP4；必须在启动/Engine::create（fork）之前设置，worker 继承）
CUDA_VISIBLE_DEVICES=0,1 PT10_GPU_PLE=1 ./build/src/serve/pt10-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --topology tp2 --model-id pt10-real --port 8080
```

启动时会打印 `topology=tp2 devices=2` 等字段。HTTP 路由/请求格式与单卡完全一致
（`docs/API.md`）。

设备预检（M5-2）：在 `parse_engine_topology` 阶段，若 `CUDA_VISIBLE_DEVICES` 已设非空则按其中的
条目数校验；若未设/为空则尽力扫描 `/dev/nvidia[0-9]+` 节点数在 fork **之前**拒绝设备不足的拓扑
（错误 `InvalidArgument: parse_topology: needs N devices, only M visible`）。节点读不到（如容器内
无 `/dev/nvidia*` 或权限受限）时不做限制，仍由 fork 后的 `probe_devices()`/`RankRuntime` 报错并
回收 worker。扫描目录可用 `PT10_ENGINE_DEV_DIR` 覆盖（仅用于测试/诊断）。

HTTP/TP2 真实端到端脚本（`tests/engine/serve_tp2_e2e.py`）：

```bash
mkdir /public/src/pt10-gpu.lock   # 写 owner+时间；结束 rmdir
CUDA_VISIBLE_DEVICES=0,1 python3 tests/engine/serve_tp2_e2e.py \
    --serve-bin build/src/serve/pt10-serve \
    --bundle /public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --topology tp2 --expect-topology tp2 --expect-devices 2 \
    --compare-single-card \
    --log logs/m5-serve-tp2-e2e.server.log
rmdir /public/src/pt10-gpu.lock
```

脚本流程：后台启动 `pt10-serve` → 等 `/health` → 校验启动日志 `topology=tp2`/`devices=2` 与 worker
子进程数 → 两轮真实生成（`POST /v1/completions` 非流式贪心 1 token；`POST /v1/chat/completions`
多轮 messages）→ `/health` 计数与 0 错误 → `SIGTERM` 终止并确认主进程与 worker 子进程均回收、
四卡回到 0 MiB；`--compare-single-card` 会在 TP2 清理后再起一个空 topology 的单卡 `pt10-serve`，
用同一 prompt 发一次 `/v1/completions`，与 TP2 输出文本逐字节比较。任何失败都会在 finally 中
杀进程/子进程后返回 1。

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
`CUDA_VISIBLE_DEVICES` 列出的设备数不足 `tp*pp`（或未设时 `/dev/nvidiaN` 节点数不足）时抛
`InvalidArgument`。

并发：`ReferenceEngine::generate` 内部互斥锁把所有 `generate` 串行化；即使 `EngineConfig`/
`--max-concurrency` > 1（`ModelRegistry::lease` 会放行多个连接线程），实际也只有一个 forward
在飞，另一个等待。`last_usage()` / `last_telemetry()` 在同一锁下读。

## 6. 测试与验证

| 测试 | 类型 | 覆盖 | 默认行为 |
|---|---|---|---|
| `pt10_test_engine_tp` | 无 GPU | 帧编解码/损坏拒绝（含 OK 12 字节 peak 与旧 4 字节兼容）、socketpair I/O（EOF/截断/超时）、`run_worker_loop`（RESET/STEP/SHUTDOWN、OK peak、OK/ERR、坏帧、EOF）、`TpWorkerGroup` fork/握手/广播/错误传播/启动失败/异常退出/析构清理（无僵尸）、worker 早退/不回包/回包后退出健康检查、`Engine::create` 拓扑拒绝（pp!=1、tp1/tp3/tp8、可见设备不足、合成 TP）、未设 `CUDA_VISIBLE_DEVICES` 时 `/dev/nvidiaN` 预检（测试目录覆盖）与空 spec 单进程保持 | 必跑 |
| `pt10_test_engine_tp_real` | 真实 bundle，opt-in | 分词器 + topology `dry_run`/`pp!=1` 拒绝；`PT10_REAL_ENGINE_TP=1` 时 `Engine::create` 多 rank（`PT10_ENGINE_TP_SPEC=tp2|tp4`）+ prompt `{1,2,3}` 贪心生成，检查 `topology==to_string(parsed)`、`devices==n_ranks` 且 id 匹配、精确 `tp_exchange_bytes` 公式与 `peak_device_bytes>0` 且 `<= n_ranks*2GiB`、kv 字段、golden 解码一致（默认无 PLE top-1=4960；`PT10_GPU_PLE=1` 时 top-1=96021）、主动销毁 Engine 后 worker 回收 | 未设 env 或 bundle 缺失返回 77（SKIP） |
| `pt10_test_engine_ple_real` | 真实 bundle，opt-in（单卡/TP） | `PT10_REAL_ENGINE_PLE=1` 时启用 `PT10_GPU_PLE=1`（测试在 fork 前 setenv 或沿用已设值）；`PT10_ENGINE_TP_SPEC` 空=单卡、`tp2`/`tp4`=多 rank TP；prompt `{1,2,3}` 贪心 1 token 生成并断言文本 == `decode_incremental({96021})`（PLE 基线，区别于无 PLE 4960 的 `decode_incremental({4960})`），检查 topology/devices、`tp_exchange_bytes` 精确公式（单卡 0）、`peak_device_bytes>0` 且 `<= n_ranks×2GiB`、kv 字段、Usage/Telemetry 一致、Engine 销毁回收 | 未设 env 或 bundle 缺失返回 77（SKIP） |
| `tests/engine/serve_tp2_e2e.py` | 真实 HTTP/TP，脚本 | 后台起 `pt10-serve --topology tp2`；校验启动日志/子进程/`/health`/`/v1/models`；两轮真实生成（`/v1/completions` + 多轮 `/v1/chat/completions`）；`/health` 计数与错误；SIGTERM 清理与 GPU 回 0；可选 `--compare-single-card` 与单卡输出逐字节比对 | 需独占 GPU 窗口与锁，手动运行 |
| `pt10_test_engine` / `pt10_test_engine_real` / `pt10_test_server` | 回归 | 现有合成 decode/多步/多轮与并发串行（新增 `concurrent_generate_serialized`）、真实引擎 dry_run/构造、HTTP/SSE 全链路 | 全过 |

**本轮实测（2026-12-18，`/public/src/pt10-engine`，`--cuda yes` 构建 74/74 ALL OK，T-17/M5-2）**：
- `pt10_test_engine_tp`：**192 passed, 0 failed**（rc=0；新增 45 条断言：OK peak 12B/旧 4B、
  worker 循环 peak 上报、group peak 聚合、worker 早退/STEP 不回包/回包后退出健康检查、
  `/dev/nvidiaN` pre-fork 预检）。
- `pt10_test_engine`：**1160 passed, 0 failed**（rc=0；新增并发 `generate` 串行化用例 9 条断言）；
  `pt10_test_server`：**160 passed, 0 failed**（rc=0）；`pt10_test_engine_real`（未设
  `PT10_REAL_ENGINE`）：**17 passed, 0 failed (SKIP e2e)**，rc=77；`pt10_test_engine_tp_real`
  （未设 `PT10_REAL_ENGINE_TP`）：**5 passed, 0 failed (SKIP e2e)**，rc=77。
- `pt10-serve --mock-model --topology tp2`：`--topology requires real engine`，rc=2；
  `CUDA_VISIBLE_DEVICES=0,1 pt10-serve --gguf bundle --topology tp4`：`parse_topology: needs 4
  devices, only 2 visible`，rc=2（解析/预检阶段，未 fork）。
- 日志：`/public/src/pt10-engine/logs/m5-test-engine-tp.log`、`m5-test-engine.log`、
  `m5-test-server.log`、`m5-test-engine-real.log`、`m5-test-tp-real-skip.log`、
  `m5-serve-tp4-vis-fail.log`、`m5-serve-mock-tp-fail.log`。

**真实多 rank e2e（TP4，2026-12-18 14:30，独占四卡，`/public/src/pt10-engine`）**：
- 命令：`cd build && /usr/bin/time -v env PT10_REAL_ENGINE_TP=1 PT10_ENGINE_TP_SPEC=tp4
  PT10_ENGINE_TP_MAX_TOKENS=1 CUDA_VISIBLE_DEVICES=0,1,2,3
  ./tests/engine/pt10_test_engine_tp_real`（运行前四卡均 0 MiB，持 `/public/src/pt10-gpu.lock`）。
- 结果：**`test_engine_tp_real: 32 passed, 0 failed`，rc=0**；`topology=tp4 devices=4
  model=Qwen4 35b A3B Uncensored vocab=248320 context=1048576 create_ms=1547.4`（dry_run 段仍报
  `topology=tp2 devices=0`）。
- prompt `{1,2,3}` 贪心 `max_tokens=1`：`completion=1 finish=length kv_tokens=3
  kv_bytes=65,986,560 tp_exchange_bytes=4,505,088 peak_device_bytes=2,000,420,864`（≈1907.8 MiB，
  口径=4 rank 本地采样峰值之和）。字节账：153 × (4-1) × 8192 B allreduce（3,760,128）+
  (4-1) × (248320/4) × 4 B lm_head allgather（744,960）= **4,505,088**，与测试断言公式精确相等；
  输出 3 字节 UTF-8 `EF BC 9A`（"："），与 golden top-1=4960 `decode_incremental` 完全一致。
- 耗时/资源：generate 墙钟 **1080.8 ms**（prefill 1079.6 ms，decode 1.1 ms，ttft 1080.7 ms）；
  外层 `/usr/bin/time -v` elapsed **3.60 s**、主进程 Max RSS 2,708,180 KB（≈2.58 GiB）；
  进程树 `RssAnon` 0.1 s 采样点 827,536 KB（≈808.1 MiB，`nvidia-smi` 每次约 1.5s 导致仅 2 个
  采样点，为采样下界）；引擎自身 `peak_device_bytes` 和 2,000,420,864 B ≈1907.8 MiB。
- 清理：运行前后四卡 0 MiB；退出后无残留 `pt10_test_engine_tp_real`/worker 子进程；锁释放。
  日志：`/public/src/pt10-engine/logs/m5-tp4-e2e.log`、`m5-tp4-e2e.samples`、`m5-tp4-e2e.before`、
  `m5-tp4-e2e.after`。
- 说明：TP2 Engine e2e 本轮未重跑（仅新增并验证 TP4 与 HTTP/TP2）；TP2 的 M4 历史数字见本节末尾。

**HTTP/TP2 真实端到端（2026-12-18 14:32，独占 GPU 窗口，脚本 `tests/engine/serve_tp2_e2e.py --compare-single-card`）**：
- 命令（持锁，`/public/src/pt10-engine`）：`python3 tests/engine/serve_tp2_e2e.py --serve-bin
  build/src/serve/pt10-serve --bundle <bundle> --topology tp2 --expect-topology tp2
  --expect-devices 2 --compare-single-card --log logs/m5-serve-tp2-e2e.server.log`。
- 结果：**`checks: 37 passed, 0 failed`，rc=0**；启动日志 `topology=tp2, devices=2`、worker 子进程 1 个，
  `worker child pids=[3383234]`。
- round1 `/v1/completions`（prompt `hi`，非流式贪心 `max_tokens=1`）：200，`prompt_tokens=1
  completion_tokens=1 total_tokens=2`，`finish_reason=length`，输出 `'内容'`，请求墙钟 **693.1 ms**。
- round2 `/v1/chat/completions`（多轮 messages user/assistant/user，`max_tokens=1`）：200，
  `prompt_tokens=37 completion_tokens=1 total_tokens=38`，`finish_reason=length`，输出 `'-'`，
  请求墙钟 **5435.9 ms**（37 token prefill 在 TP2 上的耗时）。
- `/health`：`requests=2 errors=0 cancelled=0 models=['tp10-real']`。
- 单卡配对（`--compare-single-card`，TP2 清理后起 `CUDA_VISIBLE_DEVICES=0` 空 topology）：
  `topology=gpu-model devices=0`，同一 prompt `/v1/completions` 输出 `'内容'`（与 TP2 逐字节一致），
  请求墙钟 910.5 ms。
- 清理：`SIGTERM` 后主进程 rc=-15；记录的 worker 子进程 3383234 在 10s 内消失（无残留/无僵尸）；
  每次阶段后 `nvidia-smi` 四卡均 0 MiB；锁释放。日志：`/public/src/pt10-engine/logs/m5-http-tp2-e2e.log`、
  `m5-serve-tp2-e2e.server.log`、`m5-serve-tp2-e2e.server.log.singlecard`。
- 说明：HTTP 响应 JSON 不暴露 `peak_device_bytes`/`tp_exchange_bytes`（冻结头 Engine API 字段由
  `last_usage()/last_telemetry()` 提供，HTTP 层只序列化 token 计数）；本轮 Engine 层 TP4/单卡已分别
  断言 `peak_device_bytes>0` 与公式。

**M6-1 Engine PLE 真实 e2e（2026-12-18 15:17–15:18，独占 GPU 锁，`/public/src/pt10-engine`，`--cuda yes` 构建 76/76 ALL OK）**：
- 命令（锁内；`PT10_GPU_STATS=1` 只打印统计）：
  - 单卡：`env -u PT10_ENGINE_TP_SPEC PT10_REAL_ENGINE_PLE=1 PT10_GPU_STATS=1 CUDA_VISIBLE_DEVICES=0 ./tests/engine/pt10_test_engine_ple_real`
  - TP2：`env PT10_REAL_ENGINE_PLE=1 PT10_ENGINE_TP_SPEC=tp2 PT10_GPU_STATS=1 CUDA_VISIBLE_DEVICES=0,1 ./tests/engine/pt10_test_engine_ple_real`
- 单卡结果：**23 passed, 0 failed**（rc=0）；`topology=gpu-model devices=0 create_ms=50.4`；`generate wall=1404.4 ms`（prefill 1403.1 / decode 1.2 / ttft 1404.3）、`completion=1 finish=length`、`kv_tokens=3 kv_bytes=66,001,920`、`tp_exchange_bytes=0`、`peak_device_bytes=865,009,664`（≈824.9 MiB）；输出 `E9 87 8F`（“量”）与 `decode_incremental({96021})` 一致（无 PLE golden=4960 解码为 `EF BC 9A`“：”）；`[gpu-ple] layers=1 weights_device=40.2 MB table_read=6.4 KB history=288.0 KB weight_hits=0 bytes_saved=0.0 MB ple_cache=40.2 MB stage_bytes=6656 stage_grows=1 stage_async=1 stage_sync=0 stage_waits=0`；外层 `/usr/bin/time -v` elapsed 1.96 s、Max RSS 4,663,520 KB（≈4.45 GiB）。
- TP2 结果：**28 passed, 0 failed**（rc=0）；`topology=tp2 devices=2 create_ms=748.9`；`generate wall=1032.2 ms`（prefill 1031.6 / decode 0.6 / ttft 1032.2）、`kv_tokens=3 kv_bytes=65,925,120`、`tp_exchange_bytes=1,750,016`（=`153×8192 + 496,640` 断言通过）、`peak_device_bytes=1,331,560,448`（≈1269.9 MiB）；输出同单卡 `E9 87 8F`（top-1=96021）；两 rank 均 `rounds=154`、`bytes_uploaded=2728.3/2781.0 MB`、`expert_slices=1218/1290`、`route_syncs=120`，`[gpu-ple]` 各 rank `weights_device=40.2 MB/table_read=6.4 KB/history=288.0 KB/weight_hits=0/ple_cache=40.2 MB/stage_bytes=6656/stage_grows=1/stage_async=1/stage_sync=0`；外层 elapsed 2.53 s、Max RSS 3,317,956 KB（≈3.16 GiB）。
- 默认无 PLE 对照（单次复跑，`pt10_test_engine_tp_real`）：`PT10_REAL_ENGINE_TP=1 PT10_ENGINE_TP_SPEC=tp2 PT10_ENGINE_TP_MAX_TOKENS=1 CUDA_VISIBLE_DEVICES=0,1 ./tests/engine/pt10_test_engine_tp_real` → **29 passed, 0 failed**（rc=0；`golden ple=0 top-1=4960 decode="EF BC 9A"` 一致、`wall 1038.4 ms`、`tp_exchange_bytes=1,750,016`、`peak_device_bytes=1,243,480,064`、`kv_bytes=65,925,120`）。
- 每次运行前后四卡均 0 MiB；退出后无 `pt10_test_*` 残留、锁释放。
- 日志：`/public/src/pt10-engine/logs/m6-eng-ple-single.log`、`m6-eng-ple-tp2.log`、`m6-eng-tp2-default.log`；本地副本 `.context/pt10-2026-12/evidence/m6-engine/`。
- 无 GPU 回归（同一构建）：`pt10_test_engine_tp` **192/0**、`pt10_test_engine` **1160/0**、`pt10_test_server` **160/0**、`pt10_test_engine_real` **17/0 rc=77**、`pt10_test_engine_tp_real` 默认 **5/0 rc=77**、`pt10_test_engine_ple_real` 默认 **rc=77**（`logs/m6-pt10_test_*.log`）。
- 限制：本轮 Engine PLE 真实 e2e 跑单卡与 TP2；TP4 PLE 由 M5-1（T-16/T-19）模型层真实 4-rank 验证（top-1=96021、`rounds=154`/`bytes=4,505,088` 不变），Engine TP4 与 TP2 共用同一 `TpGpuRunner` 编排，本轮未单独重跑 Engine TP4 PLE；HTTP 端 PLE 请求未单独跑（与单卡/TP HTTP 路由相同，仅透传 Engine）；单卡实测耗时 1404.4 ms 为单次样本（含 PLE 附加计算，未作性能门）。

**TP2 Engine e2e 历史记录（T-10/M4-4，2026-12-18 12:46，未在本轮重跑）**：`test_engine_tp_real:
19 passed, 0 failed`（旧断言数），`topology=tp2 devices=2 create_ms=816.3`，`tp_exchange_bytes=1,750,016
（=153×8192+496,640）`，输出 `EF BC 9A` 与 golden 一致，generate 1038.3 ms，GPU 峰值 367/375 MiB；
详情见 `m4-engine-report.md` / `m4-verifier-engine.md`。

## 7. 已知边界与未做

| 项 | 现状 / 说明 |
|---|---|
| 2TP+2PP / PP `send/recv` | 不支持；`Engine::create` 对 `pp != 1` 抛 `Unsupported`，不静默按单卡跑。需先 additive 扩冻结头 |
| `tp1` / `tp3` / `tp>4` | 拒绝（仅 tp2 / tp4；`tp4` 几何需 `attn_q` 等可切分、`attn_k/v` 按 `TP_FORWARD_INTEGRATION.md` 回落） |
| 合成权重引擎 TP | 不支持（合成 `synthetic:*` 走 `CpuReferenceModel`；TP 仅真实 bundle + GPU 前向） |
| CPU 后端 + TP | 非 dry_run 时抛 `Unsupported`（`PT10_ENGINE_BACKEND=cpu` 不支持非空 topology） |
| 并发 | `max_concurrency=1` 为预期用法；`ModelRegistry::lease` 串行请求；同一 `TpGpuRunner` 的 `generate` 现在在 `ReferenceEngine` 内加互斥锁串行化（即使 `EngineConfig.max_concurrency>1` 也只允许一个 forward 在飞，另一个等待；`last_usage()`/`last_telemetry()` 同锁读） |
| worker 在集合通信中失败 | `RankRuntime` 暂无 abort/超时原语：若某 rank 已进入 allreduce 等待后死亡，其余 rank 可能阻塞在集合核里；Engine 侧已加 RESET/STEP 前与 STEP 回复后的 `waitpid(WNOHANG)` 健康检查（worker 早退/崩溃在进入下一次集合前即以 `Parallel` + exit code/signal 报错并回收），以及 rank0 本地异常/析构 SIGTERM→SIGKILL 回收全部 worker；硬杀由 `PR_SET_PDEATHSIG` 兜底；外部运行建议加超时保护 |
| 启动超时 | `wait_ready` 为阻塞读（worker bootstrap 侧有 `RankRuntime` 120 s rendezvous 超时）；不会无限等但无独立 watchdog |
| lm_head 全量 logits | 所有 rank 仍通过 `tp_allgather_rows` 拿完整 logits（非仅 rank0）；后续需 additive 通信原语做 root-only gather 或本地 top-k |
| `peak_device_bytes` | 已实现采样口径（见 §4）；采样间隔 10ms 的采样峰值（下界），包含整卡/其他进程占用；TP 为各 rank 峰值之和（各卡峰值未必同时发生，属上界口径） |
| PLE（`PT10_GPU_PLE=1`） | **Engine 单卡与多 rank TP 均已支持并真实 e2e 验（M6-1/T-22）**：各 rank 继承 env（须在 `Engine::create`/fork 前设置）、replicated 计算、无新增集合通信；限制：CPU 参考后端（`PT10_ENGINE_BACKEND=cpu`）与合成路径未接 PLE；PLE 表须在真实 bundle 或 `PT10_GPU_PLE_GGUF`；PLE 权重缓存每进程独立 256 MiB 预算；`Engine::Info`/HTTP JSON 不暴露 PLE 状态，`PT10_GPU_STATS=1` 时各 rank 打印 `[gpu-ple]`；详见 §4/§6 |
| 多 TP Engine 实例 | 同一进程可顺序创建/销毁多个 TP Engine（每次独立 `PT10_RDZV_KEY`）；不要并发创建两个 TP 组 |
| 信号退出 | `pt10-serve` 正常退出（HttpServer 停止 → Engine 析构）走 `SHUTDOWN` 握手回收；被 SIGKILL/SIGTERM 硬杀时靠 worker `PR_SET_PDEATHSIG=SIGKILL` 回收；不保证优雅 flush |
