# prototype-t10 接口契约（v0 · 约束性）

本文是并行开发的**唯一仲裁依据**。任何人（含 worker Agent）与本文冲突的实现，以本文为准；要改本文必须在协同看板发 `decision_needed` 并由协调器裁决。

命名空间 `pt10`。语言 C++17。构建 CMake ≥ 3.24 + Ninja。CUDA 架构**只允许 sm_75**（硬门，见 `cmake/Cuda75.cmake`）。第三方只允许两个单头库（`third_party/httplib.h`、`third_party/json.hpp`，均 MIT），**不引入 ggml / llama.cpp / NCCL**。

## 一、v0 范围（已与用户确认）

**进 v0**

1. GGUF 直读（mmap，无 ggml）：metadata、tensor 目录、按层惰性加载、多文件 bundle、块量化 CPU 解码 + GPU 上传。
2. OpenAI + Anthropic 两套 HTTP API（含 SSE 流式、`/v1/models`、`/health`、Anthropic `count_tokens`），错误体各自按对方规范。
3. 架构可扩展：前向路径**只依赖 `pt10::arch::Profile`**；`Qwen4ExpMoE` 与 `Qwen4Dense` 两种 kind 由 GGUF metadata 驱动切换，新增 kind 不得改 `src/model/` 与 `src/kernels/`。
4. 4 卡 TP 的**结构与接口**：rank 进程模型、rendezvous、shard plan、peer-write allreduce，并过 2-rank 通信 smoke test。
5. PLE host-RAM n-gram 表：mmap + pinned/UVA 读路径 + GPU 查询融合点。
6. 单机单流为主的 decode（并发批量推 v1）。

**推 v1**：rk4v4 级 4-bit KV（接口留好，v0 用 F16）、CUDA Graph、投机解码（MTP/DFlash2 按域开关）、连续批处理、prefix/context 缓存恢复、IQ3_XXS 等重表量化解码。

**M2（骨架之后的第二个里程碑）**：35B-A3B 在 4 卡端到端出 token。v0 的验收是「关键路径打通」：真实 bundle 直读 + 单层/子集前向数值对齐 + API 全链路（可对 MockEngine）+ 远程 sm_75 构建与测试全绿。

## 二、目录与归属（写冲突的唯一解）

| 路径 | owner | 说明 |
|---|---|---|
| `CMakeLists.txt`、`cmake/**`、`third_party/**`、`scripts/**`、`.gitignore` | `w-infra` | 构建体系与远程构建脚本 |
| `src/arch/**`、`docs/ARCHITECTURE.md` | `w-infra` | Profile 构建与 kind 工厂 |
| `src/gguf/**`、`src/tensor/**`、`tests/gguf/**`、`tests/tensor/**`、`docs/BUNDLE-QWEN4.md` | `w-loader` | GGUF 直读、dtype/block 解码 |
| `src/kernels/**`、`src/tools/**`、`tests/kernels/**` | `w-kernel` | sm_75 内核（shale MIT 移植 + 自写）与标定工具 |
| `src/server/**`、`src/tokenizer/**`、`src/serve/**`、`tests/{server,tokenizer}/**`、`docs/API.md` | `w-api` | HTTP/SSE、两套 API、分词器 |
| `src/parallel/**`、`tests/parallel/**` | `w-tp` | rank 模型、shard plan、allreduce |
| `src/model/**`、`src/engine/**`、`tests/{model,engine}/**` | `w-model` | 前向组装、CPU 参考实现、decode 循环 |
| `src/kv/**`、`src/ple/**`、`tests/{kv,ple}/**` | `w-kvple` | KV 分页 + codec 接口、PLE 表 |
| `tests/integration/**`、`docs/STATUS.md` | `w-integrate` | 端到端与数值黄金门 |
| `include/pt10/**`、`docs/CONTRACTS.md` | **coordinator** | 公共头与契约已冻结；worker 不得改 |

worker 只能改自己 ownedScope 内的文件。公共头确实需要变更时：**发看板 `decision_needed`，不要自己改头**。私有头（`src/<自己的域>/*.hpp`）自由。

### 二·补充 公共头自由函数的实现归属（2026-12-17 裁决）

`include/pt10/types.hpp` 与 `include/pt10/tensor.hpp` 声明的自由函数（`to_string(DType)`、`dtype_from_name`、`dtype_is_block_quantized`、`dtype_is_floating`、`dtype_block_elements`、`dtype_block_bytes`、`dtype_row_bytes`、`Shape::nelement`、`slice_rows*`、`f16_to_f32` / `f32_to_f16`）**只由 `src/tensor/dtype.cpp` 与 `src/tensor/tensor.cpp` 实现**（owner: w-loader）。`src/arch/` 只实现 `arch.hpp` 声明的符号，不得再定义上面任何一个；`arch::to_string(ModelKind/LayerKind/TensorRole)` 在 `pt10::arch` 命名空间内，不冲突。各域是独立静态库，重复定义在最终链接才会爆，所以必须现在就不重复。

**2026-12-17 14:05 追加**：`DType` 新增 `IQ4_NL`（32 元素/18 字节，f16 scale + 16 字节 nibble 索引，值 = `d * kvalues_iq4nl[nibble]`）。依据：真实 text 权重的 `token_embd.weight` 就是 IQ4_NL，不加则词嵌入无法解码。块几何、名字 `"IQ4_NL"`、`dtype_is_block_quantized=true` 归 `src/tensor/dtype.cpp` 实现（owner: w-loader）。**新增枚举值后，各域对 `DType` 做穷举 switch 的地方必须同步**（缺 default 会出 `-Wswitch`）。

**2026-12-17 17:40 追加（维度约定，勘误）**：`Shape::dims[0]` 恒等于 GGUF `ne[0]`（每行元素数），`dims[1]` 是行数；`slice_rows*` 的行轴是 `dims[1]`（1D 张量视为 1 行），行跨距 = `dtype_row_bytes(dtype, dims[0])`，与 `TensorInfo::n_bytes` 同口径（`src/gguf/gguf_file.cpp`）。冻结头 `include/pt10/tensor.hpp` 的 `Shape` 与 `slice_rows*` 注释已同步补上这条约定。此前 `src/tensor/tensor.cpp` 的实现把行轴与行跨距两个维度都用反了（T-5 / w-loader2 核实并修复），会静默切错非方阵张量。

> **勘误（2026-12-17 14:35，verifier-loader 独立复算）**：本条原文与 commit `524eef7` 把 `token_embd.weight` 的 IQ4_NL 体积写成 **0.474 GiB，是错的**。正确值是 **0.266 GiB**（286,064,640 B = 248320×2048 ÷ 32 元素/块 × 18 B/块）。0.474 GiB 是把「字节数」当成了「元素数」（508,559,360 个元素 × 1 B）。verifier-loader 的 911 条张量目录与 pt10 dump 逐行全等，`data_offset + Σn_bytes == file_size` 严格闭合，dtype 分布自算全等。

## 二·三 主机资源纪律（2026-12-17 13:40 修订，硬约束）

**前提已变更**（用户 2026-12-17 13:30 确认）：

- WS-DEV 上的 `ninfer-serve`（原 pid 3141662）**已停止**，四张 T10 **全部空闲**（每卡 15,931 MiB free）。
- worker 的推理**不再跑在这台主机上**，已改由在线 API 模型承担 → 主机现在是**专用的构建/测试机**，不再与推理争用内存。

实测基线（2026-12-17 13:40）：RAM total 46 GiB / available 31.5 GiB；swap 952 MiB **已满**（历史遗留，不再新增依赖）；load 1.29；无残留 ninja/nvcc/cc1plus。

规则：

1. **编译前先看资源**：`free -g` 取 available，**< 10 GiB 就不编译**，sleep 60 再看；连续三轮不足就报告协调器，不要硬拼。
2. **并行度上限**：主机侧 g++ 用 `-j 8`；**含 nvcc 的构建用 `-j 4`**；仍禁止 `-j$(nproc)`（32 核）。
3. **只建自己的 target**（`--target <你的库/测试>`），不跑全量 ctest，不跑别人的 target。
4. **构建锁只对含 nvcc 的构建强制**：远程 `mkdir /public/src/pt10-build.lock`，抢到才能编；抢不到 sleep 30 重试，最长等 15 分钟；锁目录内写自己名字与时间戳，**超过 20 分钟的陈旧锁可抢占**；编完必须 `rmdir` 释放。纯主机侧 g++ 构建不必抢锁，但同一时刻不要开超过 2 个 `-j 8`。
5. **先 CPU 后 CUDA 仍是推荐顺序**（快、便宜、好定位），但**不再禁止 CUDA**：GPU 现在全空，CUDA 编译与 GPU 测试可以正常做。
6. **GPU 预算**：v0 测试单卡 **≤ 4 GiB**；只有 M2 端到端才允许吃满整卡。跑 GPU 测试前后各记一次 `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`，把当时的负载条件写进报告。
7. **不得自行重启 ninfer-serve**（它会占满四卡并吃掉 11–12 GiB 主机内存）；某个任务确实需要它时，先发 `decision_needed`。
8. **不要把 35B 权重整体灌进主机内存**。2026-12-17 10:42 实际发生过：探针 `/public/src/gguf_dump.py` 读整份 text GGUF，父会话死后退化成孤儿进程，占 19 GiB RSS、95% CPU、顶满 swap，把 available 压到 12 GiB，阻塞了全部构建。只取单层张量以内，测试后释放；探针脚本必须限制读取量并在用完立刻退出。
9. **上下文体积也要控**：参考源码用 grep 定位 + `offset/limit` 取 ≤150 行片段，禁止整只读大于 200 行的参考文件。

## 三、数值与验收纪律

1. **CPU 参考实现优先**：每个 GPU 内核必须有一个 CPU 参考实现（`tests/` 内），GPU vs CPU 容差门：块量化解码**逐位一致**；F16 计算路径相对误差 ≤ 1e-2 且给出误差分布；宣称「与 NInfer 对齐」时必须附 NInfer 的导出读数与导出命令。
2. **禁止用文档数字当验收**：内核性能一律本机（WS-DEV T10）实测，工具是 `pt10-probe`，每内核报 GB/s 与占实测峰值（375 GB/s）的比例。
3. **构建门**：任何任务置 `in_review` 前，必须在 WS-DEVGUET 上 `-DCMAKE_CUDA_ARCHITECTURES=75` 全量配置 + 编译 + `ctest --output-on-failure` 全绿（用 `scripts/remote-build.ps1`）。本地 Windows 无 CUDA 工具链，不允许只凭本地语法检查交差。
4. **来源标注**：从 shale 移植的每个文件首部必须写
   `// SPDX-License-Identifier: MIT`
   `// provenance: shale (VecSzn / PolyStrata) engine/src/poly/<file> @ <上游 commit>`
   自写文件写 `// SPDX-License-Identifier: Apache-2.0`。**seppia 是 BUSL-1.1，只允许借设计，禁止复制任何代码行。**
5. **不可比数据不许混用**：shale 的 tok/s 全部来自单张改装 2080 Ti 22G（68 SM、616 GB/s），不得与 T10（56 SM、实测 375 GB/s）直接加减；跨机换算必须注明是按带宽（0.609）还是按 SM 数（0.82）。

## 四、关键工程决定（已定，不再讨论）

- **TP 交换走 P2P peer-write，不用 NCCL**：NInfer 生产 decode 实测 8 KiB peer-write 一轮 `4.83 µs × 80 ≈ 0.39 ms`（占轮时 ≈3.5%），已证明这条路在 T10 上够用且开销可控；allreduce 用 push+reduce 两趟或 one-shot（小消息）。
- **单流不要指望流水线收益**：2TP+2PP 下 dev0 ∩ dev2 = 0，单流零流水线重叠；PP 只在多请求并发时摊薄。拓扑默认 `2TP+2PP`（对齐现网）与 `TP4` 两条都要能配。
- **字节账是设计输入**：B=1 时四卡合计约 `3.471 GB/token`、每卡 `1.7356 GB`，理想带宽墙 `216 tok/s`，基线落在其 41.87%。内核与内存布局设计必须以此为分母，不得凭直觉。
- **注意力 head-dim 是 256**：shale 的 `fattn_q8_sm75` 只支持 head-dim **128**，移植到 d256 属于**照配方重写**，不能整文件复制后声称已支持。
- **KV v0 用 F16 + 可插拔 codec 接口**：rk4v4（Lloyd-Max + Hadamard，实测 8,160 B/token、PPL ±0.09%）在 v1 接入 `KvCodec`，接口必须现在就留准。
- **Tokenizer 的 chat template** 从 GGUF metadata 取 Jinja 模板；v0 只要求实现目标模型模板实际用到的构造子集，并在 `docs/API.md` 写清不支持的构造与降级行为。

## 五、公共头一览（已冻结在 `include/pt10/`）

| 头 | 内容 |
|---|---|
| `types.hpp` | `DType`、块大小表、`Error`、常量 |
| `device.hpp` | 设备探测、拓扑、`DeviceArena`/`DeviceBuffer` |
| `tensor.hpp` | `Shape`、`TensorRef`、layout、slice |
| `gguf.hpp` | `GgufFile`/`GgufBundle`、metadata、tensor 目录、惰性加载、词表访问 |
| `arch.hpp` | `ModelKind`、`Profile`、`profile_from_gguf`、kind 工厂 |
| `kv.hpp` | 分页 KV、`KvFormat`、`KvCodec` 接口 |
| `ple.hpp` | PLE 表 mmap、驻留策略、GPU 查询句柄 |
| `parallel.hpp` | `Topology`、`RankRuntime`、`ShardPlan`、集合通信接口 |
| `engine.hpp` | `EngineConfig`/`Engine`、`SamplingParams`、`TokenSink`、`Usage` |
| `tokenizer.hpp` | 分词器与 chat template 接口 |
| `api.hpp` | HTTP 路由、SSE 事件、OpenAI/Anthropic DTO |
