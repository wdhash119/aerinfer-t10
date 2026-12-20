# aerinfer-t10 深度性能优化方案（M14–M17 路线图）

- 制定日期：2026-12-20（GMT+8）
- 目标硬件：WS-DEVGUET（192.168.71.50，4×NVIDIA Tesla T10 16 GiB，`sm_75`，56 SMs，实测单卡读峰值 392.64 GB/s，PCIe P2P）
- 目标模型：Qwen4-35B-A3B OpenUncensored GGUF bundle（UD-Q4_K_XL；40 层 = 30 GDN + 10 FullAttn；256E/top-8 MoE；HC count=4/lowrank=256；PLE blk.1；MTP blk.40）
- 起点基线：`master` (`bab31d0`，M13 收官，独立验收 T-30 通过)

---

## 一、现状基线与核心瓶颈剖析

### 1.1 M13 实测基线（`bab31d0`，N=2056 one-shot + 32 步 decode）

| 拓扑 / 指标（同会话 ABBA 中位） | 实测基线 | 说明 |
|---|---:|---|
| **TP4 prefill wall** | 6,308.2 ms（warm ~4,960 ms） | rounds=154，exchange=1,289 MB |
| **TP4 decode 稳态** | **28.35 ms/tok（~35.3 tok/s）** | `route_syncs/tok = 0`，峰值显存 8.6–8.7 GiB/卡 |
| **TP2 prefill wall** | 7,949.2 ms（warm ~6,120 ms） | rounds=154，exchange=859 MB |
| **TP2 decode 稳态** | **33.20 ms/tok（~30.1 tok/s）** | `route_syncs/tok = 0`，峰值显存 14.0–14.1 GiB/卡 |
| **单卡（resident）decode 稳态** | 44.8–44.9 ms/tok（~22.3 tok/s） | one-shot 8,684.1 ms（warm8@6144 为 7,685.5 ms） |
| **单核带宽标定**（`probe-t10-2026-12-18-kernel-optimized.json`） | `gemv_f32` 387.0 GB/s（98.6%） | `gemv_quant` Q8_0 368.9 / Q6_K 351.4 / Q5_K 312.9 / Q4_K 275.9 GB/s |

### 1.2 源码审计定位的四大核心瓶颈

1. **TP4 Decode 存在严重冗余访存（占全卡读流量的 ~83%）**：
   - **HC 权重未移植 Q8_0 直读且全复制**：`src/model/gpu_forward_tp_fast.cu`（`run_layer` 与 `finish`）仍通过 `ensure_f32` 将 40 层×2 组 HC 权重及 `output_hc_{up,down}` 展开为 F32，每卡每 token 重复读取 **~1.35 GiB**。
   - **30 层 GDN 线性注意力 100% 全复制**：`src/parallel/shard_plan.cpp` 将 `attn_qkv_gate [2048,12288]`、`ssm_out [4096,2048]`、`ssm_beta_alpha` 及 GDN State `[32,128,128]` 在 4 卡上整份复制，每卡每 token 重复读写 **~1.19 GiB**（权重 1.07 GiB + 状态读写 126 MiB）。
   - 已切分的 FullAttn + MoE（TP4 平均每卡命中 2/8 专家）+ `lm_head` 合计仅 **~0.54 GiB/卡**。消除前两项冗余后，每卡每 token 访存可从 **~3.08 GiB 降至 ~0.95–1.15 GiB**。
2. **Decode 未捕获 CUDA Graph**：虽已消除 40 次 `route_sync`，但单 token 仍由 CPU 发射 ~2,500–3,000 个小 kernel（加 `lm_head` 1 MiB allgather + D2H），存在约 **5–9 ms/tok** 的 launch 间隙与调度开销。
3. **Prefill 卡死在 FP32 算力墙**：`src/kernels/moe_batch.cu` 的 `gpu_gemv_quant_multi` 全部运行在 FP32 CUDA Core（T10 ~10–11 TFLOPS），未利用 Turing FP16 HMMA Tensor Core（~65+ TFLOPS）。M13 Track B 失败根因为 INT8 激活量化（`Q8_1`）+ IMMA 在 40 层离散 MoE/QSA 路由边界级联放大误差（NLL +1.53 nats/tok）。
4. **算法与服务层尚未释放多倍吞吐空间**：bundle 自带 `blk.40`（MTP nextn）与 `mtp-Q8_0.gguf` 未接入投机解码；`ReferenceEngine::generate` 仍为单请求互斥锁串行；长上下文 KV 未接 `fdec_int8tc_sm75` 与量化编解码。

---

## 二、总体路线图（M14–M17）

| 阶段 | 核心主题 | 精度口径 | 预期性能目标（WS-DEVGUET TP4） | 投入/风险 |
|---|---|---|---|---|
| **M14** | TP Decode 去冗余（HC Q8 直读 + GDN 按头切分 + `lm_head` 本地归并） | **Track A 严格无损**（M14-1 逐字节；M14-2 锁定新 TP 拓扑基线） | Decode **28.35 → 16–19 ms/tok**（52–62 tok/s）；Prefill 降至 ~5.0–5.3 s | 低风险，最高性价比 |
| **M15** | TP Decode 全链路 CUDA Graph + 小核融合 + 通信/计算重叠 | **Track A 严格无损**（与 M14 逐位等价） | Decode **16–19 → 10–13 ms/tok**（75–100 tok/s） | 中低风险 |
| **M16** | Prefill FP16 HMMA（FP32 累加）混合精度 GEMM + 敏感层保护 | **Track B+ 质量受控**（opt-in，过 PPL/NIAH 门） | Prefill (N=2056) **6.3 s → 1.8–2.5 s**（2.5×–3.5×） | 中高风险 |
| **M17** | MTP/DFlash2 投机解码 + 量化 KV/FlashDecoding + 连续批处理/Prefix Cache | 投机解码**数学无损**；KV 量化 opt-in | 单流等效 **120–180+ tok/s**；4 并发 **200+ tok/s** | 系统工程 |

---

## 三、分阶段详细技术方案

### 阶段一（M14）：消除 TP4 Decode 冗余访存与通信（Track A 无损）

#### M14-1：TP 路径移植 HC Q8_0 直读
- **涉及文件**：`src/model/gpu_forward_tp_fast.cu`、`src/kernels/gpu_ops.cu`（复用现有 `gpu_hc_read_q8_with_scratch`）
- **实现要点**：
  - 将 M12-3 单卡已验证的 `PT10_HC_Q8_DIRECT`（默认开启，`=0` 可回退 F32 路径）移植到 `TpFastForward` 的 `run_layer`（decode `ntok==1` 或逐 token 路径）与 `finish()`。
  - 在 `ntok==1` 时直接保留 Q8_0 原始权重指针传给 `gpu_hc_read_q8_with_scratch`，不再调用 `ensure_f32` 展开至 `lpool_`/`ppool_`；prefill 批处理路径（`ntok>1`）仍复用 `ppool_` scratch 展开后喂 `prefill::hc_read_batch`（避免 `LAYER_CACHE_MB=0` 悬空风险，沿用 `6368748` 修复原则）。
- **收益与门禁**：单卡 HC decode 访存 **1.35 GiB → 0.36 GiB（−73%）**，每卡峰值显存 **−1.0 GiB**，TP4 decode 预计 **−4~5 ms/tok**；数值门要求与 M13 TP4/TP2 黄金 dump **逐字节一致**。

#### M14-2：GDN（30 层线性注意力）按头 TP 切分
- **涉及文件**：`src/parallel/shard_plan.cpp`、`src/model/gpu_forward_tp_fast.cu`、`src/kernels/gpu_ops.cu`、`src/model/gpu_prefill_batch.cu`
- **几何依据**：`gdn_num_k_heads = 16`、`gdn_num_v_heads = 32`、`gdn_head_qk = gdn_head_v = 128`，均可被 TP2/TP4 整除（TP4 每卡 4 k-heads / 8 v-heads）。
- **实现要点**：
  - `attn_qkv_gate.weight`（`[2048, 12288]`，分段 `[Q(kd)|K(kd)|V(vd)|Z(vd)]`）：加载到 TP 权重缓存时按 rank 抽取四段对应行带（TP4 每卡 `512+512+1024+1024 = 3072` 行）拼为本地紧凑 Q8_0 张量。
  - `ssm_conv1d [4, 8192]`（按 `[Q|K|V]` 三段切至 `[4, 2048]`）、`ssm_beta_alpha [2048, 64]`（按 `[beta(32)|alpha(32)]` 切至 `[2048, 16]`）、`ssm_a [32]`、`ssm_dt.bias [32]` 与设备端 GDN State `[32, 128, 128]` 同步按本地头切分（TP4 状态 62.9 MiB → 15.7 MiB/卡）。
  - `ssm_out.weight [4096, 2048]` 启用 `ColSplit`（TP4 每卡 1024 列，满足 Q8_0 32 元素块对齐），计算本地 partial 后执行 1 次 `tp_allreduce_sum(hidden)`（decode 8 KiB one-shot ~6 µs，30 层合计 ~0.18 ms；prefill 走 `allreduce_batch`）。
  - 提供开关 `PT10_GPU_TP_GDN_SHARD`（验证通过后默认开启，`=0` 可回退原 Replicated 路径逐字节对拍）。
- **收益与门禁**：GDN 权重访存、状态读写、计算量与显存占用全线 **4× 下降**；TP4 decode 预计 **−5~7 ms/tok**，TP4 prefill 预计 **−0.8~1.2 s**。同时治理 `gdn_state_step` 在 `hd_k=128` 下的寄存器溢出。

#### M14-3：Decode `lm_head` 本地 Argmax / Top-K 归并
- **涉及文件**：`src/model/gpu_forward_tp_fast.cu`、`src/parallel/cuda_exchange.cu`、`src/engine/engine.cpp`
- **实现要点**：贪心/Top-K 采样模式下，各 rank 在本地 RowSplit logits（62,080 维）直接做设备端 Argmax/Top-K，仅向 rank0 汇集 4×K 个 `(val, id)` 候选，消除每 token 1 MiB `tp_allgather_rows` + 1 MiB D2H（保留全 logits 路径供 logprobs 与 dump 门使用）。

---

### 阶段二（M15）：TP Decode 全链路 CUDA Graph 与微架构调优（Track A 无损）

1. **M15-1 静态化阻塞点**：`pos`/`n_pos` 改为设备端标量指针 `d_pos`；`cuda_exchange.cu` 的 `ar_seq`/`inbox_target`/`result_target` 改为设备端计数器（或奇/偶双 Graph 实例）；`dr_err_` 移出单步热循环。
2. **M15-2 TP Decode Graph 捕获**：在 `PT10_GPU_STATE_RESIDENT=1` + `PT10_GPU_DEVICE_ROUTE=1` + 专家全驻留条件下，整步捕获单 token 前向（消除 ~2,500–3,000 次 CPU kernel launch 开销），目标 TP4 decode **10–13 ms/tok（75–100 tok/s）**。
3. **M15-3 TP4 MoE 小负载调优**：优化 `gpu_devroute_gate_up_silu` / `down_accum` 在平均每卡仅命中 2 专家时的 Split-K / SM 占用率，并与 shared 专家重叠执行。

---

### 阶段三（M16）：Prefill FP16 HMMA（FP32 累加）混合精度 GEMM（Track B+）

1. **M16-1 内核实现**（`src/kernels/tc_fp16_gemm.cu`）：采用 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`，激活转 FP16（11-bit 尾数，动态范围 65504），权重（Q8_0 / Q4_K / Q5_K / Q6_K）寄存器/shared 解码为 `half2`，累加器全程 FP32。
2. **M16-2 分层精度保护**（`PT10_TC_HMMA=1`）：`ffn_gate_inp`、`indexer.{q,k}_proj`、HC norm/inject、GDN state、`lm_head` 保持 FP32；其余重计算投影在 `m >= 32`（MoE 单专家 `m_e >= 16`）启用 HMMA。
3. **质量门禁**：NLL 增量 < 0.005 nats/tok、PPL 漂移 < 0.5%、NIAH 与贪心前缀一致性达标；目标 TP4 N=2056 prefill **1.8–2.5 s**。

---

### 阶段四（M17）：算法与系统级吞吐飞跃

1. **M17-1 MTP 投机解码**：接入 bundle 内置 `blk.40` 或 `mtp-Q8_0.gguf`，支持 $K=2\text{–}4$ 并行验证 + 拒绝采样（数学无损），单流等效冲刺 **120–180+ tok/s**。
2. **M17-2 量化 KV + FlashDecoding**：将已验证的 `fdec_int8tc_sm75` 与 `KvCodec` 接入 FullAttn，支撑 64k–512k 长上下文。
3. **M17-3 连续批处理与 Prefix Cache**：解除 `ReferenceEngine::generate` 串行互斥锁，支持 $B=2\text{–}8$ 并发批处理 decode（多并发总吞吐 **200+ tok/s**）及多轮 GDN+KV 前缀快照复用。
4. **M17-4 单卡补强（按需）**：缓存 `MoeExpertCache` host 摘要、探索热专家设备表 + 冷专家稀疏同步。

---

## 四、验收与远程构建纪律

- 远程构建统一使用 `scripts/sync_remote.py` 与 `scripts/remote_build.py`（`-j 4` + `/public/src/pt10-build.lock`，编译前检查 `free -g >= 10 GiB`）。
- 性能对比一律使用同会话 ABBA 中位，测试前后确认 WS-DEVGUET 四卡显存归零（0 MiB）、无残留进程与锁文件。
