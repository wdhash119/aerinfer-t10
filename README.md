# aerinfer-t10

> 原项目名 `prototype-t10`，现更名为 **aerinfer-t10**（内部命名空间/目标/环境变量 `pt10`、`pt10_test_*`、`PT10_*` 保持兼容不变）。

专精 **WS-DEV（4×Tesla T10 16G · sm_75 · PCIe Gen3 · 无 NVLink）** 与 **Qwen4 架构**的推理引擎，从零起步，吸收三个来源的长处：

- **shale**（MIT）：sm_75 手写 PTX 内核与 16 GB 显存预算法 → **可直接移植**，逐文件标注 provenance。
- **seppia**（BUSL-1.1）：分层设计、KV 压缩思路、spill 门禁与每请求一行遥测 → **只借设计，禁止复制代码**。
- **NInfer-t10**（Apache-2.0）：4 卡 TP/PP 与 Qwen4 落地经验、带宽墙与字节账实测结论 → 作为设计输入与数值参照。

约束性文档是 **[docs/CONTRACTS.md](docs/CONTRACTS.md)**；架构说明见 `docs/ARCHITECTURE.md`。

## v0 范围

GGUF 直读（无 ggml）、OpenAI + Anthropic 双 API（含 SSE）、架构可扩展（`Qwen4ExpMoE` / `Qwen4Dense` 由 metadata 切换）、4 卡 TP 结构与接口（2-rank 通信 smoke）、PLE host-RAM n-gram 表、单流 decode。

**M2** 才是 35B-A3B 在 4 卡端到端出 token。v1：rk4v4 4-bit KV、CUDA Graph、投机解码按域开关、连续批处理、缓存恢复。

## 性能与优化成果（M11–M13）

在 4×Tesla T10 16G 上，M11–M13（2026-12-19/20，master `bab31d0`）完成了三轮深度优化，全部由独立验收与 ABBA 实测确认，默认路径保持逐位一致：

| 指标（N=2056 one-shot + 32 步 decode，中位） | M10 基线 `0b18a35` | M13 最终 `bab31d0` |
|---|---:|---:|
| 单卡 one-shot（默认 sync / resident） | 11,610.55 ms | ~8,750–8,850 / **8,684.1 ms** |
| 单卡 decode 稳态（sync / resident） | 163.95 ms/tok | ~82–83 / **44.8 ms/tok** |
| 单卡预热热池 one-shot（warm8@6144） | 11,610.55 ms | **7,685.5 ms** |
| **TP4 prefill / decode 稳态** | 41,917 ms / 203–214 ms | **6,308.2 ms / 28.35 ms/tok** |
| **TP2 prefill / decode 稳态** | 43,165 ms / 191–193 ms | **7,949.2 ms / 33.20 ms/tok** |

常用开关：`PT10_GPU_STATE_RESIDENT=1`（设备端状态驻留）、`PT10_GPU_TP_EXPERT_CACHE_MB=8192/12288`（TP4/TP2 专家全驻留）、`PT10_GPU_DEVICE_ROUTE=1`（TP 设备端路由去每 token 40 次同步）、`PT10_GPU_MOE_BATCH=1`（TP 批处理）。Track B 有损实验路径（`PT10_MMVQ=1`、`PT10_TC_GEMM=1`）默认关闭且不建议生产启用。

完整成果、开关表、验收数据与后续方向见 **[docs/OPTIMIZATION.md](docs/OPTIMIZATION.md)**；分阶段报告见 `docs/optimization/M11.md`、`M12.md`、`M13.md`。

## 构建（红线：本地 Windows 无 CUDA，编译与测试只在远程）

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CUDA 架构被硬性限制为 **75**，传别的值直接 `FATAL_ERROR`。第三方只有两个 MIT 单头库，不引入 ggml / llama.cpp / NCCL。

## 目录

| 目录 | 内容 |
|---|---|
| `include/pt10/` | 冻结的公共头（协调器持有） |
| `src/arch` | `Profile` 构建与模型 kind 工厂 |
| `src/gguf` `src/tensor` | GGUF 直读、dtype/块量化解码 |
| `src/kernels` | sm_75 内核与 `pt10-probe` 标定 |
| `src/model` `src/engine` | 前向组装与 decode 循环 |
| `src/parallel` | rank 模型、shard plan、P2P peer-write allreduce |
| `src/kv` `src/ple` | KV 分页 + codec 接口、n-gram PLE 表 |
| `src/server` `src/tokenizer` `src/serve` | HTTP/SSE、两套 API、分词器 |
| `tests/` | 与 `src/` 同域的测试，含 CPU 参考实现与数值黄金门 |
