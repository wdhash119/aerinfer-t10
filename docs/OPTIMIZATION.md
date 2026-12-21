# aerinfer-t10 性能优化汇总（M11–M42）

本文汇总 `aerinfer-t10` 在 **4× NVIDIA Tesla T10 16G（`sm_75` · PCIe Gen3 · 无 NVLink）** 上针对 **Qwen4-35B-A3B（UD-Q4_K_XL）** 的 M11–M42 完整性能优化历程、端到端实测结果、环境变量参考与剩余热点分析。逐阶段详细报告见 `docs/optimization/M11.md`–`M42.md`。

> 内部 C++ 命名空间 `pt10::`、CMake 内部库 `pt10_*`、单测 `pt10_test_*` 与环境变量 `PT10_*` 保持兼容不变；主程序可执行文件为 `aerinfer-serve` 与 `aerinfer-probe`。

## 1. 阶段里程碑总览（M11–M42）

| 阶段 | 核心突破 | 关键实测收益（4× T10 TP4） | 详细报告 |
|---|---|---|---|
| **M11–M13** | 单卡/TP 批处理融合、路由专家 VRAM 全驻留、设备端零同步路由、float4 P2P AllReduce | TP4 N=2056 prefill `41.9 s → 6.31 s`（6.6×）；decode 稳态 `203–214 → 28.35 ms/tok`（7.2×） | `M11.md`–`M13.md` |
| **M14–M16** | TP4 HC Q8 直读、GDN 分片、LMHead 本地 Argmax、单步与 MTP Verify CUDA Graph、GGUF 对齐 | 解码延迟与显存进一步压低，MTP Verify 纳入 CUDA Graph | `M14.md`–`M16.md` |
| **M17–M18** | 寄存器缓存 HC Q8、长上下文 cuBLAS Dense/HC/MoE 批处理、批量 PLE、MTP Draft `blk.40` CUDA Graph | 长上下文 Prefill 切入 cuBLAS 批处理路径；MTP Draft 全图化 | `M17.md`–`M18.md` |
| **M19–M21** | Warp 合并 `dequant_f16`、FP16-wire P2P AllReduce、FullAttn FlashAttn TC、GDN Chunkwise TC、通信-计算重叠、Continuous Batching Phase 1/2 | Prefill 通信与注意力/GDN 算子全面 Tensor Core 化并支持多请求连续批处理 | `M19.md`–`M21.md` |
| **M22–M24** | Batched Decode 分段 CUDA Graph、Chunked Prefill、FP16 KV Cache、Exact Prefix 状态缓存、Batched MTP K=1 分段 CUDA Graph、Paged KV Block Pool | 消除长上下文连续 `cap_pos` 预留碎片，支持 Batched Decode + MTP 联合图执行 | `M22.md`–`M24.md` |
| **M25–M26** | 修复跨波次非对称长度死锁、Batched QSA FlashAttn TC、打通 Paged KV + Indexer 路径 Chunk-0 Prefix Cache 命中跳算、32K 显存池即时回收 | 32K 连续多请求显存零泄漏稳定运行，Chunk-0 命中可跳过重复预填充 | `M25.md`–`M26.md` |
| **M27** | QSA 块选打分全面 Tensor Core 化（`qsa_block_scores_tc_c4_kernel`）与 O(N) Radix Top-K（`qsa_pick_batch_kernel`） | 32K TTFT `100.5 s → 21.5 s`（**4.66×–4.69×**）；QSA 占比降至 `1.14%` | `M27.md` |
| **M28** | MoE 路由专家全链路 FP16 Tensor Core GEMM、融合 `gather`/`SiLU*mul`、`hc_xn_batch_f16_kernel` 与兄弟投影共享 `Xb_f16` | `volta_sgemm` **-93.1%**、`f32_to_f16` **-69.9%**；16K TTFT `10.18 s → 8.42 s`（**1,951 tok/s**），32K TTFT `21.5 s → 18.1 s`（**1,816 tok/s**） | `M28.md` |
| **M29** | `gdn_conv_silu_batch` 2D 并行化、HC 向量化单遍融合、MoE `add_scaled_slots_dev` 单遍融合 | `gdn_conv` **9.37×**、`hc_xn_f16` **1.93×**、MoE combine **6.24×**；16K `7.31 s`（**2,249 tok/s**），32K `15.53 s`（**2,115 tok/s**） | `M29.md` |
| **M30** | 拓扑感知 2 级层级（`PIX` 配对 + `PHB` 配对）FP16 AllReduce（`pushreduce_f16_hier_kernel`） | 跨 `PHB` 流量减半、AllReduce **-18.0%**；16K **`6.98 s`（2,354 tok/s）**，32K **`14.83 s`（2,214 tok/s）** | `M30.md` |
| **M31** | `gdn_chunk_scan_kernel` 指数预计算与 `float4`/`uint2` 向量化 + `full_attn_flash_tc_kernel` 单屏障早退与 `uint64_t` 快路径 | `gdn_chunk_scan` **2.31×**、`full_attn_flash_tc` **-3.0%**；16K **`6.71 s`（2,448 tok/s）**，32K **`14.22 s`（2,309 tok/s）** | `M31.md` |
| **M32** | `full_attn_flash_tc_kernel` `uint4`（`LDG.E.128` + `STS.128`）K/V 瓦片加载向量化 | `full_attn_flash_tc` **-15.5%**；16K **`6.63 s`（2,479 tok/s）**，32K 破 14s **`13.95 s`（2,354 tok/s）** | `M32.md` |
| **M33** | `pushreduce_f16_hier_kernel` 移除 3 处冗余 acquire 后 `__threadfence_system()` 并新增 `PT10_PREFILL_AR_BLOCKS` 扫描 | 证实 `blocks=8` 为 PCIe Gen3 甜点；32K 再降至 **`13.93 s`（2,358 tok/s）** | `M33.md` |
| **M34** | `dequant_q8_0_vec4_kernel` 4 块/warp、`uint2`/`float4` 合并写出 | `Q8_0 → __half` **1.66×（-39.9%）**；16K **`6.59 s`（2,496 tok/s）**，32K **`13.85 s`（2,371 tok/s）** | `M34.md` |
| **M35** | 结构级 Q8 层级 AllReduce（`PT10_PREFILL_AR_Q8=1`, 8 线程/块 128B 合并事务）+ `Q4_K`/`Q5_K`/`Q6_K` `__ldg`/scale 预加载 | Q8 模式下：8K 破 5s **`4.93 s`**，16K 破 2.6k **`6.29 s`（2,612 tok/s）**，32K **`13.30 s`（2,469 tok/s，vs M28 -26.7%）** | `M35.md` |
| **M36** | `pushreduce_q8_hier_kernel` 升级 `uint4` 16B（`STG.E.128`/`LDG.E.128`，2 线程/块 + `__activemask()` 修复）+ FP16 vs Q8 多提示质量对照 | Q8 模式下：16K **`6.18 s`（2,660 tok/s，-114 ms）**，32K 破 13s **`13.00 s`（2,526 tok/s，-302 ms vs M35-v2 / -28.4% vs M28）**；数学/逻辑/长文本检索与 FP16 逐字一致 | `M36.md` |
| **M37** | HC 三算子微优化 + `hc_up` 直接输出 `CUDA_R_16F` 复用 `gate_raw`（DRAM 流量减半 `128 → 64 MiB/chunk`） | Q8 模式下：8K **`4.83 s`（1,665 tok/s）**，16K 破 2.7k **`6.04 s`（2,720 tok/s，-137 ms）**，32K **`12.73 s`（2,579 tok/s，-264 ms vs M36 / -29.8% vs M28）** | `M37.md` |
| **M38** | 纯 FP16 `xn` 快路径（`hc_xn_batch_f16_only_vec4` + `hc_gate_mixed_epilogue_f16_xn16_vec4`），零额外显存 | 8K **`4.69 s`（1,712 tok/s）**，16K 破 6s/2.8k **`5.82 s`（2,822 tok/s，-219 ms）**，32K **`12.31 s`（2,668 tok/s，-426 ms vs M37 / -32.2% vs M28）** | `M38.md` |
| **M39** | A+B+C 三向协同：`f32_to_f16_vec8`、`full_attn_flash_tc` 位移快路径、`gdn_chunk_wy` `float4` 合并加载与 `sh_beta_expg` 消除 4,064 次 `expf` | 16K **`5.79 s`（2,836 tok/s，-29 ms）**，32K 破 2.7k **`12.16 s`（2,700 tok/s，-148 ms vs M38 / -33.0% vs M28）** | `M39.md` |
| **M40** | `dequant_q8_0_vec8_f16`（4 线程/块、`uint4` 16B）、`Q4_K`/`Q5_K`/`Q6_K` 无栈帧向量化（`q4k_load_scale_min_pair_ldg` 消除 16B stack frame）、`pushreduce_q8_hier_kernel` Stage-3 写回重叠 | 16K 新纪录 **`5.79 s`（2,840 tok/s，-8.3 ms）**，32K **`12.16–12.19 s`（~2,700 tok/s，-33.0% vs M28）**；5-prompt 质量与 3/3 ctest 全通过 | `M40.md` |
| **M41** | `full_attn_flash_tc_kernel` 切为单周期 SFU `ex2.approx.ftz.f32` + QSA tile-skip 位移 + 尾声 `__frcp_rn(1+__expf)` + `hc_write_batch_vec4` `__ldg`/`block_x=512` | 16K 破 2.85k **`5.76 s`（2,852 tok/s，-23 ms）**，32K **`12.08–12.09 s`（2,719 tok/s，-96 ms vs M40 / -33.4% vs M28）**；3/3 ctest 与 5-prompt 质量全通过 | `M41.md` |
| **M42** | 2-warp `D`-split `full_attn_flash_tc_d2_qsa_f16_kernel`（`kBr=32`，Q+O regs `192 → 96`，`ptxas` `255 regs + spill → 168 regs + 0 spill`，4 KB `sh_s` 归并） | 8K **`4.66 s`（1,723 tok/s，-56 ms）**、16K **`5.75 s`（2,859 tok/s，-14 ms）**、32K **`12.04 s`（2,727 tok/s，-36 ms vs M41 / -33.6% vs M28）** 三项创新纪录 | `M42.md` |

## 2. 最新端到端长上下文实测（M39）

测试条件：`WS-DEVGUET`（4× Tesla T10 16G TP4），`Qwen4-35B-A3B-OpenUncensored.gguf-bundle`（UD-Q4_K_XL），`max_tokens=16`，`temperature=0.0`，全栈优化环境变量。

| 场景 | Prompt Tokens | M37（`hc_up` FP16）TTFT / TPS | M38（纯 FP16 `xn`）TTFT / TPS | **M39（A+B+C）TTFT / TPS** | 峰值显存（MiB） |
|---|---:|---:|---:|---:|---|
| `exact8k` | `8,034` | `4,826.8 ms` / `1,664.5` | **`4,693.4 ms` / `1,711.8`** | `5,858.0 ms`\* / `1,371.5` | `[7927, 7927, 7927, 7927]` |
| `exact16k` | `16,435` | `6,042.6 ms` / `2,719.8` | `5,823.5 ms` / `2,822.2` | **`5,794.6 ms` / `2,836.3`** | `[8007, 8007, 8007, 8007]` |
| `exact32k_A` | `32,835` | `12,742.6 ms` / `2,576.8` | `12,311.8 ms` / `2,667.0` | **`12,204.4 ms` / `2,690.4`** | `[8073, 8421, 8421, 8421]` |
| `exact32k_B` | `32,835` | `12,734.4 ms` / `2,578.5` | `12,308.3 ms` / `2,667.7` | **`12,160.7 ms` / `2,700.1`** | `[8139, 8487, 8421, 8487]` |

\* M36 `exact8k` 为进程启动后首轮冷预热请求。

## 3. 环境变量参考

### 3.1 显存驻留、路由与 TP 基础设施
| 环境变量 | 默认 | 说明 / 推荐 |
|---|---|---|
| `PT10_GPU_STATE_RESIDENT` | `0` | 设 `1` 启用设备端 StateCache 驻留，跳过每步 GDN 状态 D2H |
| `PT10_GPU_TP_EXPERT_CACHE_MB` | 未设 | TP 路由专家显存预算；16 GiB 卡推荐 TP4=`8192`、TP2=`12288`（全驻留零换出） |
| `PT10_GPU_DEVICE_ROUTE` | `0` | 设 `1` 启用设备端 MoE 路由 + 专家指针表（每 token 同步 `40 → 0`） |
| `PT10_GPU_MOE_BATCH` | 自动 | 设 `1` 开启 TP 预填 MoE 批处理 |
| `PT10_HC_Q8_DIRECT` | `1` | 设 `1` 启用 HC Q8_0 直读，显著降低显存与带宽开销 |
| `PT10_GPU_TP_GDN_SHARD` | `0` | 设 `1` 开启 TP GDN 状态按头分片 |
| `PT10_GPU_TP_LMHEAD_LOCAL_ARGMAX` | `0` | 设 `1` 开启 LMHead 分片本地 argmax 归并 |
| `PT10_GPU_PLE` | `0` | 设 `1` 开启 `blk.1` PLE n-gram 注入 |
| `PT10_QWEN4_GGUF_ALIGN` | `0` | 设 `1` 对齐 Qwen4 GGUF 数值细节 |

### 3.2 Prefill Tensor Core 与通信优化
| 环境变量 | 默认 | 说明 / 推荐 |
|---|---|---|
| `PT10_PREFILL_CUBLAS` | 关 | 推荐 `fp16`：Dense、HC 与 MoE 路由专家全部走 FP16 Tensor Core GEMM（FP32 累加） |
| `PT10_MOE_FP16_DOWN` | `1` | MoE `down_exps` 是否使用 FP16 TC GEMM；设 `0` 可单独回退 FP32 |
| `PT10_PREFILL_AR_FP16` | `0` | 设 `1` 启用 FP16-wire PCIe P2P AllReduce（传输量减半） |
| `PT10_PREFILL_AR_HIER` | `1` | 设 `1` 启用拓扑感知 2 级层级（`PIX` + `PHB`）FP16 AllReduce |
| `PT10_PREFILL_AR_Q8` | `0` | 可选实验开关：设 `1` 启用 2 线程/块 `uint4`（16B `STG.E.128`/`LDG.E.128`）Q8 层级 AllReduce（较 FP16 再减 46.9% 传输量，默认保持关闭） |
| `PT10_PREFILL_AR_BLOCKS` | `8` | 层级 AllReduce CTA 数（`1..32`），实测 `8` 为 PCIe Gen3 最佳甜点 |
| `PT10_PREFILL_FLASH_ATTN` | `0` | 设 `1` 启用 FullAttn FP16 Tensor Core FlashAttention 与 TC QSA 块选 |
| `PT10_PREFILL_GDN_CHUNK` | `0` | 设 `1` 启用 GDN Chunkwise 并行扫描 |
| `PT10_PREFILL_COMM_OVERLAP` | `0` | 设 `1` 启用 Prefill 通信-计算重叠 |

### 3.3 Continuous Batching、Paged KV、CUDA Graph 与 MTP
| 环境变量 | 默认 | 说明 / 推荐 |
|---|---|---|
| `PT10_CONTINUOUS_BATCH` | `0` | 设 `1` 启用多请求连续批处理调度器 |
| `PT10_CB_PREFILL_CHUNK` | `2048` | Chunked Prefill 单步最大 token 分块大小 |
| `PT10_CB_BATCH_DECODE` | `0` | 设 `1` 启用多请求联合 Batched Decode |
| `PT10_CB_BATCH_GRAPH` | `0` | 设 `1` 启用 Batched Decode / Batched MTP 分段 CUDA Graph |
| `PT10_GPU_TP_GRAPH` | `0` | 设 `1` 启用单流 Decode 与 MTP CUDA Graph |
| `PT10_PAGED_KV` | `0` | 设 `1` 启用 FP16 Paged KV Block Pool |
| `PT10_PAGED_KV_BLOCK` | `64` | Paged KV 单块 token 数 |
| `PT10_PAGED_KV_MB` | `1024` | 单卡 Paged KV 显存池上限（MiB） |
| `PT10_PREFIX_CACHE` | `0` | 设 `1` 启用 Chunk-0 Prefix Cache 命中跳算 |
| `PT10_GPU_TP_MTP` / `PT10_GPU_TP_MTP_K` | `0` / `1` | 开启 `blk.40` MTP 投机解码及步数 `K` |

> 实验性有损路径 `PT10_MMVQ=1` / `PT10_TC_GEMM=1`（M13 Track B int8 激活量化）默认关闭且不建议生产启用。

## 4. 当前剩余热点与后续方向（Post-M32 `nsys`，`exact16k`）

M32 后 `exact16k` 总 GPU Kernel 时间为 `24,655.86 ms`（4 卡累计），Top 热点分布如下：
1. `pushreduce_f16_hier_kernel`：**28.25%**（`6,965.37 ms`, `avg=674.3 us`）— PCIe Gen3 无 NVLink 下的 TP4 AllReduce 通信墙，可探索进一步异步流水与分块通信隐藏。
2. `full_attn_flash_tc_kernel`：**6.65%**（`1,638.97 ms`, `avg=4,966.6 us`）— 较 M31 下降 `-15.5%`。
3. `turing_s1688gemm_fp16_128x128`：**6.59%**（`1,625.07 ms`）与 `256x128`：**5.45%**（`1,343.53 ms`）— 矩阵核心 GEMM 计算。
4. `dequant_warp_kernel`：**6.15%**（`1,517.51 ms`, `cnt=132,644`）与 `hc_xn_batch_f16_vec4_kernel`：**5.06%**（`1,246.49 ms`）。
5. `gdn_chunk_scan_kernel`：**3.01%**（`741.16 ms`, `avg=777.7 us`）。
