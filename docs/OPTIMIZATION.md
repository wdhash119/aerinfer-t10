# aerinfer-t10 性能优化成果（M11–M13）

本文汇总 2026-12-19 至 2026-12-20 三轮优化（M11–M13）的最终实测结果、用法开关与验收结论。逐阶段完整报告见 `docs/optimization/M11.md`、`M12.md`、`M13.md`（`[实测]` 为同机同会话 ABBA 复现数据，`[推算]` 另行标注）。

> 项目已由 `prototype-t10` 更名为 `aerinfer-t10`。内部 C++ 命名空间 `pt10::`、CMake 目标 `pt10_*`、测试可执行文件 `pt10_test_*` 与环境变量 `PT10_*` 为兼容性保持不变。

## 1. 最终性能（master `bab31d0`，独立验收 T-30 通过）

测试条件：WS-DEVGUET，4×Tesla T10 16G（sm_75），Qwen4-35B-A3B OpenUncensored GGUF bundle；N=2056 one-shot + 32 步 decode；单卡与 TP 数据均为同会话 ABBA 中位。

| 指标（中位） | 优化前 `0b18a35`（M10） | 最终 `bab31d0` | 变化 |
|---|---:|---:|---:|
| 单卡 one-shot（默认 sync / resident） | 11,610.55 ms | ~8,750–8,850 / **8,684.1 ms**（T-13） | 约 −25% |
| 单卡 decode 稳态（默认 sync / resident） | 163.95 ms/tok | ~82–83 / **44.8–44.9 ms/tok** | resident 约 3.65× |
| 单卡预热热池 one-shot（warm8@6144） | 11,610.55 ms | **7,685.5 ms** | −33.8% |
| 单卡 decode iter0 | 273.95 ms | 197.55（sync）/ 122.90 ms（resident） | −27.9% / −55.1% |
| **TP4 prefill** | 41,917 ms | **6,308.2 ms** | **6.6×（−84.9%）** |
| **TP4 decode 稳态** | 203–214 ms/tok | **28.35 ms/tok** | **约 7.2×（M12 后 −41.4%）** |
| **TP2 prefill** | 43,165 ms | **7,949.2 ms** | **5.4×（−81.5%）** |
| **TP2 decode 稳态** | 191–193 ms/tok | **33.20 ms/tok** | **5.9×（M12 后 −40.5%）** |

- TP4 关键副指标：decode iter0 128.20 ms（含一次性专家预加载 +46.5 ms）；prefill rounds 154（原 23,297）；decode route_syncs/tok **0**（原 40）；采样峰值显存 8.6–8.7 GiB。
- TP2 关键副指标：decode iter0 168.35 ms（预加载 +87.9 ms）；prefill rounds 154（原 22,977）；route_syncs/tok **0**；峰值显存 14.0–14.1 GiB。
- 所有里程碑均通过独立 verifier 的扩展数值门（单卡四 dump sha256 命中黄金；TP4/TP2 四 dump 与各自基线逐字节相等）、回归测试与变异回归。

## 2. 优化内容

### M11：单卡 Track-A（严格逐位一致）
- `0d3708b` 并行化 `moe_route`/`moe_route_multi` top-k（带精确 tie-break；微基准 m=1 2020→11.65 µs）；QSA `pos_mask` 设备端展开。
- `0a1bf1f`/`8206d0b` `finish()` 去掉只算最后 token 之外的无用计算；StateCache 设备驻留 + 惰性写回（`PT10_GPU_STATE_RESIDENT=1`）。
- `7e59ad8`/`65364b6` HC 批处理融合核（`lo+inject` 2D tiled 融合、`gate+mixed` 去 67 MB gate 物化；HC 相位 −58.1%）。
- `c82875a` GDN group-folded 流水 state 核（去两次 expand_heads 与 67 MB 中间显存）+ MoE 深预取/shared 重叠。
- `cb8b6c8` 专家热池：prefill bypass 只读热池命中 + decode 异步专家上传 + 预算守卫。

### M12：TP2/TP4 追平 + 专家常驻 + 单卡 decode 无损算子
- `c122666` TP 预填批处理（HC/GDN/FullAttn 复用单卡批核、设备端 QSA mask、embedding/attention 批 allreduce、去 gather 校验同步、TP 跨调用 StateCache）。
- `4fc831f` TP 路由专家 VRAM 缓存（跨调用 LRU slab，默认禁用；开启后 TP4@8192 / TP2@12288 全驻留，decode 每步上传归零）。
- `1a02e73`/`6368748` 单卡 decode HC Q8_0 直读（默认开，逐位等价，显存 −1 GiB）；`lmhead_prune_sm75` 精确贪心接入（opt-in，实测不划算保持默认关）；decode 剖析与 CUDA Graph 阻塞点分析。

### M13：设备端路由、交换路径、Track B opt-in
- `d240262` `allreduce_batch` 按真实容量分块（TP4 rounds 868→154、TP2 460→154）+ 交换核 float4 向量化/去除法。
- `e09c784`/`cbc20ed` 设备端 MoE route + 专家指针表：TP 全驻留预加载并 pin 全部 owned 专家、融合核逐位等价、**每 token 40 次 route D2H+sync → 0**（TP4 48.4→28.35 ms、TP2 55.75→33.20 ms）；单卡因 20.4 GB 专家无法全驻留且 UVA 注册 12–24 s，默认自动回退旧路径（逐位无回归），仅显式 UVA opt-in；附带 CUDA Graph 可捕获性清单。
- `bab31d0` Track B（默认关 opt-in）：`PT10_MMVQ=1`（decode DP4A）与 `PT10_TC_GEMM=1`（sm75 IMMA Q8_0 GEMM，双路 Q8_1 激活）实现并完成质量评估；性能 TC prefill −16%、MMVQ decode −2~3%，但端到端因离散路由/QSA 级联误差过大（NLL +0.78/+1.53 nats/tok，32 步贪婪共同前缀 1/32、0/32）→ **默认关、不建议生产启用**。

## 3. 环境变量与推荐配置

| 开关 | 默认 | 说明 / 推荐 |
|---|---|---|
| `PT10_GPU_STATE_RESIDENT=1` | 0 | 设备端 StateCache 驻留，跳过 GDN 状态 D2H/校验；decode 每步约 −38~40 ms，保持 host 状态惰性物化兼容 |
| `PT10_GPU_EXPERT_CACHE_MB` | 6144 | 单卡专家热池预算；16 GiB 卡可用 6144–9216；`PT10_GPU_LAYER_CACHE_MB` 默认 4096 |
| `PT10_GPU_TP_CACHE_MB` | 4096 | TP 非专家层权重缓存，≥4096 即 100% 常驻 |
| `PT10_GPU_TP_EXPERT_CACHE_MB` | 未设（禁用） | TP 路由专家缓存；16 GiB 卡推荐 TP4=8192、TP2=12288（全驻留，evict=0，峰值 8.6/14.0 GiB）；>设备总显存启动前拒绝 |
| `PT10_GPU_DEVICE_ROUTE=1` | 0 | 设备端路由 + 专家指针表（TP 全驻留下生效；单卡默认自动回退旧路径） |
| `PT10_GPU_MOE_BATCH=1` | 自动（ntok≥8） | TP 预填批处理；预填/长上下文建议开 |
| `PT10_HC_Q8_DIRECT=0` | 1 | 关闭单卡 decode HC Q8_0 直读（回退 F32 权重路径） |
| `PT10_GPU_LMHEAD_PRUNE=1` | 0 | `lmhead_prune_sm75` 精确贪心接入；正确但 decode +2 ms/tok，不建议开 |
| `PT10_GPU_DEVICE_ROUTE_SINGLE_UVA=1` | 0 | 单卡 UVA 零拷贝设备路由（20.4 GB 注册 12–24 s，总时长反而变差，不建议） |
| `PT10_MMVQ=1` / `PT10_TC_GEMM=1` | 0 / 0 | Track B 有损实验路径；**默认关，不建议生产启用**（质量门否决） |

TP4 全优化示例环境：`PT10_GPU_MOE_BATCH=1 PT10_GPU_STATE_RESIDENT=1 PT10_GPU_TP_EXPERT_CACHE_MB=8192 PT10_GPU_DEVICE_ROUTE=1`；TP2 将预算改为 `12288`。单卡 decode 示例：`PT10_GPU_STATE_RESIDENT=1`（可选 `PT10_GPU_EXPERT_CACHE_MB=9216` 预热热池）。

## 4. 验证摘要

- 独立 verifier 全流程（T-1..T-30）：每个里程碑均由独立 worktree/远程目录 clean 构建、全量回归（35 个 tracked targets，含 `pt10_test_device_route`、`pt10_test_trackb`、`pt10_test_gpu_model_tp`、`pt10_test_engine_tp`、`parallel_*` 等）、真实数值门、同会话 ABBA 与独立变异回归验收；最终合并树 `bab31d0` 由 T-30 复核通过。
- 数值门：单卡四 dump sha256 黄金值
  - hidden `1b2d0fd4246ef4e702c5cb353e97744b65f35b2df4ceac57ef9e5f615b2e4e96`
  - logits `2e015383ad43834d7691e00b1a07805dde30774a4f5fbc35b5a9707157672f99`
  - dec_hidden `43a453558ed43416deaf6d33ce89525a771fdaf6bd1d4b708c2fa96c88a095a2`
  - dec_logits `1b4e729ca4c7fd3a9ad32cac3f60acd6a9e8fd66811ada0de1ed9666fa44bbbe`
  - top-1 prefill=12 / decode=96254。
- TP4/TP2 使用各自拓扑基线 dump 字节等价（TP 跨 rank 求和顺序与单卡不同）：TP4 `7679923b…/e4125161…/07b9d359…/d9f709f9…`；TP2 `20222b3c…/386aafe0…/cc51bec3…/48f61096…`；prompt3 top1=4960、PLE opt-in top1=96021。
- 默认关闭的路径（Track B、单卡设备路由回退）均验证与优化前逐字节一致；所有 vrun 运行前后四卡 0 MiB。

## 5. 已知限制与后续方向

1. 单卡 decode 44.9 ms 剩余成本：HC ~12 ms、mixer ~10–11 ms、MoE 计算/launch 等；设备端路由受 20.4 GB 专家无法全驻留与 UVA 注册成本限制，可探索 CUDA VMM 分块映射/异步注册。
2. TP decode 28.35/33.20 ms 剩余：TP HC 仍为 F32 路径（可移植单卡 HC Q8 直读）、非 MoE 层固定形状 CUDA Graph、allreduce 与计算重叠。
3. TP prefill 6.3 s（warm ~5 s）距 2–3.5 s 目标仍远：MoE 计算/mixer FP32 算力墙为主，需要更高质量的 Track B 或更优 FP32 内核。
4. Track B 质量根因：int8 激活量化（含双路 Q8_1 补偿）在 40 层 MoE top-8/QSA 离散边界级联放大；可尝试 fp16 HMMA（FP32 累加）或仅对非路由主导投影启用，保持默认关。
5. 其他非阻塞项见各阶段报告（`resident_owner` 隐式生命周期、预算守卫未计 PLE、TP 缓存抽样摘要、`ple_gpu` ctest SKIP 属性缺失等）。
