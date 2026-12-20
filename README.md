# aerinfer-t10

专精 **4× NVIDIA Tesla T10 16G（`sm_75` · PCIe Gen3 · 无 NVLink）** 与 **Qwen4 架构（Qwen4-35B-A3B）** 的原生 C++/CUDA 推理引擎。零 ggml / llama.cpp / NCCL 依赖，仅使用两个 MIT 单头第三方库，提供 OpenAI 与 Anthropic 双协议 HTTP/SSE 服务。

> 说明：项目原名 `prototype-t10`，现统一为 **aerinfer-t10**，可执行文件为 **`aerinfer-serve`** 与 **`aerinfer-probe`**。内部 C++ 命名空间 `pt10::`、冻结头 `include/pt10/*.hpp`、内部静态库 `pt10_*`、单元测试 `pt10_test_*` 及环境变量 `PT10_*` 保持向后兼容不变。

## 核心特性（截至 M28）

- **原生 GGUF / Bundle 直读**：直接读取单文件、分片目录及 `.gguf-bundle`（含 PLE 独立分片），支持 Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_NL / F16 / BF16 / F32。
- **4 卡 Tensor Parallelism（TP4 / TP2）**：基于 PCIe P2P peer-write 的 FP16-wire AllReduce 与通信-计算重叠（`pushreduce_f16_kernel`），路由专家全显存常驻与设备端零同步路由。
- **长上下文与稀疏注意力加速**：
  - FullAttn **FP16 Tensor Core FlashAttention** 与 **Tensor Core QSA 块选 + O(N) Radix Top-K**；
  - GDN **Chunkwise 并行扫描**；
  - **FP16 Paged KV Block Pool** 与 **Chunk-0 Prefix Cache** 命中跳算；
  - **Chunked Prefill**（默认 `2048`）与多请求 **Continuous Batching**。
- **低延迟解码**：单请求 / 批处理 **分段 CUDA Graph**、**MTP（Multi-Token Prediction, `blk.40`）投机解码**（含 Batched MTP 联合验证）、**MoE 全链路 FP16 Tensor Core GEMM** 与 Hyper-Connections 融合算子。
- **双协议服务**：`aerinfer-serve` 同时提供 OpenAI（`/v1/chat/completions`、`/v1/completions`、`/v1/models`）与 Anthropic（`/v1/messages`、`/v1/messages/count_tokens`）接口及 SSE 流式输出。

## 性能实测（`WS-DEVGUET`，4× Tesla T10 16G TP4，Qwen4-35B-A3B UD-Q4_K_XL）

### 长上下文 Prefill（全栈 TP4 + Paged KV + Prefix Cache + MTP + FP16 TC MoE）

| 场景 | Prompt Tokens | M27 TTFT / Prefill TPS | **M28 TTFT / Prefill TPS** | 峰值显存（4 卡 MiB） |
|---|---:|---:|---:|---|
| `exact8k`（冷启动首请求） | `8,034` | `6,680.0 ms` / `1,202.7 tok/s` | **`6,279.9 ms` / `1,279.3 tok/s`** | `[7925, 7925, 7925, 7925]` |
| `exact16k` | `16,435` | `10,176.9 ms` / `1,614.9 tok/s` | **`8,422.4 ms` / `1,951.3 tok/s`** | `[8005, 8005, 8005, 8005]` |
| `exact32k_A` | `32,835` | `21,567.6 ms` / `1,522.4 tok/s` | **`18,077.8 ms` / `1,816.3 tok/s`** | `[8071, 8419, 8419, 8419]` |
| `exact32k_B` | `32,835` | `21,454.3 ms` / `1,530.5 tok/s` | **`18,141.1 ms` / `1,810.0 tok/s`** | `[8137, 8485, 8485, 8551]` |

> 32K Prefill TTFT 从 M26 的 `100.5 s` 经 M27（Tensor Core QSA 块选与 Radix Top-K）压至 `21.5 s`，再经 M28（MoE FP16 Tensor Core GEMM 与高频 `f32_to_f16` 融合消除）进一步压至 **`18.1 s`**（累计 **5.55×** 提速）。

完整优化历程（M11–M28）、全部环境变量表与剖析数据见 **[docs/OPTIMIZATION.md](docs/OPTIMIZATION.md)** 及 `docs/optimization/M11.md`–`M28.md`。

## 构建与测试

> CUDA 架构硬性限定为 **`sm_75`**（Tesla T10 / Turing），传入其他架构将触发 `FATAL_ERROR`。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

构建产物：
- `build/src/serve/aerinfer-serve`：HTTP/SSE 推理服务主程序
- `build/src/tools/aerinfer-probe`：`sm_75` 显存带宽与核心算子标定工具

## 快速启动（4× T10 TP4 全栈推荐配置）

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PT10_GPU_MOE_BATCH=1 \
PT10_GPU_STATE_RESIDENT=1 \
PT10_GPU_TP_EXPERT_CACHE_MB=8192 \
PT10_GPU_DEVICE_ROUTE=1 \
PT10_HC_Q8_DIRECT=1 \
PT10_GPU_TP_GDN_SHARD=1 \
PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX=1 \
PT10_GPU_TP_GRAPH=1 \
PT10_GPU_PLE=1 \
PT10_QWEN4_GGUF_ALIGN=1 \
PT10_PREFILL_CUBLAS=fp16 \
PT10_PREFILL_AR_FP16=1 \
PT10_PREFILL_FLASH_ATTN=1 \
PT10_PREFILL_GDN_CHUNK=1 \
PT10_PREFILL_COMM_OVERLAP=1 \
PT10_CONTINUOUS_BATCH=1 \
PT10_CB_BATCH_DECODE=1 \
PT10_CB_BATCH_GRAPH=1 \
PT10_PAGED_KV=1 \
PT10_PAGED_KV_BLOCK=64 \
PT10_PAGED_KV_MB=1024 \
PT10_PREFIX_CACHE=1 \
PT10_GPU_TP_MTP=1 \
PT10_GPU_TP_MTP_K=1 \
./build/src/serve/aerinfer-serve \
  --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
  --topology tp4 --max-concurrency 4 --bind 127.0.0.1 --port 18080 --no-anthropic-version
```

## 目录与文档导航

| 目录 / 文档 | 说明 |
|---|---|
| `include/pt10/` | 冻结公共接口头（协调器持有） |
| `src/arch` | `Profile` 构建与模型架构适配（`Qwen4ExpMoE` / `Qwen4Dense`） |
| `src/gguf` `src/tensor` | GGUF / Bundle 直读与块量化解码 |
| `src/kernels` | `sm_75` CUDA/PTX 内核（FlashAttn、QSA、GDN、量化 GEMV/反量化） |
| `src/model` `src/engine` | TP4/单卡前向组装、Continuous Batching、MTP 与 CUDA Graph |
| `src/parallel` | Rank 拓扑、ShardPlan、PCIe P2P peer-write AllReduce |
| `src/kv` `src/ple` | Paged KV 显存池、Prefix Cache、n-gram PLE 注入 |
| `src/server` `src/tokenizer` `src/serve` | HTTP/SSE 服务、OpenAI/Anthropic API、BPE 分词器、`aerinfer-serve` |
| `src/tools` | `aerinfer-probe` 内核标定工具 |
| `tests/` | 与 `src/` 同域的单元测试、CPU 参考实现与数值黄金门 |
| `docs/CONTRACTS.md` `docs/ARCHITECTURE.md` | 工程约束、模块边界与整体架构 |
| `docs/API.md` `docs/ENGINE_TP.md` | HTTP API 参考与多 rank TP 进程编排说明 |
| `docs/OPTIMIZATION.md` `docs/optimization/M*.md` | M11–M28 性能优化汇总与逐阶段实测报告 |
