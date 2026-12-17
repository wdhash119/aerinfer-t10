# prototype-t10

专精 **WS-DEV（4×Tesla T10 16G · sm_75 · PCIe Gen3 · 无 NVLink）** 与 **Qwen4 架构**的推理引擎，从零起步，吸收三个来源的长处：

- **shale**（MIT）：sm_75 手写 PTX 内核与 16 GB 显存预算法 → **可直接移植**，逐文件标注 provenance。
- **seppia**（BUSL-1.1）：分层设计、KV 压缩思路、spill 门禁与每请求一行遥测 → **只借设计，禁止复制代码**。
- **NInfer-t10**（Apache-2.0）：4 卡 TP/PP 与 Qwen4 落地经验、带宽墙与字节账实测结论 → 作为设计输入与数值参照。

约束性文档是 **[docs/CONTRACTS.md](docs/CONTRACTS.md)**；架构说明见 `docs/ARCHITECTURE.md`。

## v0 范围

GGUF 直读（无 ggml）、OpenAI + Anthropic 双 API（含 SSE）、架构可扩展（`Qwen4ExpMoE` / `Qwen4Dense` 由 metadata 切换）、4 卡 TP 结构与接口（2-rank 通信 smoke）、PLE host-RAM n-gram 表、单流 decode。

**M2** 才是 35B-A3B 在 4 卡端到端出 token。v1：rk4v4 4-bit KV、CUDA Graph、投机解码按域开关、连续批处理、缓存恢复。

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
