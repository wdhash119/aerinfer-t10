# prototype-t10 状态汇总（`docs/STATUS.md`）

更新时间：2026-12-17 14:15（GMT+8）。owner：w-integrate（看板 T-8）。
口径：**只收有命令与输出行支撑的实测**，每个数字标注来源（哪个 worker / 看板消息 / 哪条命令）与当时的负载条件。
未亲手复测、只是移交声明或仍缺实现的内容一律列在「未验」，不混入「已验」。看板任务 T-9/T-10/T-11/T-12/T-13（独立验收与 arch HC 补齐）截至本文件更新时仍为 `in_progress`，尚无验收报告。

## 0. 环境与负载基线

- 远程主机 WS-DEVGUET（192.168.71.50，用户 `devixtreme`），远程副本 `/public/src/pt10-w-<name>`。
- 工具链：g++ 14.2、nvcc CUDA 13.4（`/usr/local/cuda/bin`）、cmake 3.31.6、ninja、32 核；RAM 46 GiB，swap 952 MiB（已满，不再新增依赖）。
- `ninfer-serve` 已停止（2026-12-17 13:30 用户确认），四张 T10 空闲；资源纪律见 `docs/CONTRACTS.md` 二·三（available < 10 GiB 不编；nvcc 构建 `-j 4` + 锁 `/public/src/pt10-build.lock`）。
- 2026-12-17 14:0x（Phase 1 最终校验时）`free -g`：total 46 / used 16 / available **30 GiB**；`nvidia-smi`：GPU0 0 MiB、GPU1 3 MiB、GPU2 263 MiB、GPU3 0 MiB（其它 worker 在跑，非本测试占用；本测试纯主机侧不用 GPU）。

---

## 1. 已验（有命令 + 输出行的实测）

### 1.1 T-8 Phase 1：真实 bundle → Profile → 单张量解码 → oracle 逐位 → 黄金门（w-integrate）

- 命令（`/public/src/pt10-w-integrate`）：
  ```text
  python scripts/sync_remote.py --name w-integrate
  python scripts/remote_build.py --name w-integrate --target pt10_test_integration \
      --cuda yes --lock-name w-integrate    # configure + build[1..18]，含 device.cu(nvcc)，ALL OK（无警告）
  ctest --test-dir build -R '^integration_pipeline$' --output-on-failure
  ```
- 结果：`1/1 Test #13: integration_pipeline ... Passed 8.43 sec`；输出
  `pt10_test_integration: OK checks=101 failures=0 tensors=9 golden_keys=180`。
- 链路：manifest `Qwen4-35B-A3B-OpenUncensored.gguf-bundle` → `GgufBundle::open`（parts=2，912 张量，
   primary=text 分片，PLE 表在 part 1）→ `arch::profile_from_gguf(primary)` → `create_adapter` 的
   `required_tensors` 639/639 命中（missing=0）→ 9 个单张量 `GgufBundle::decode_to_cpu` 与
   `tests/integration/oracle/shale_dequant_oracle.hpp`（shale dequant.hpp @ a8dc9f388181be32e863747226e333b640d8c99a，MIT）
   **逐位比较 0 处不一致**（量化：float bit pattern；F16/BF16/F32：原样字节）。
- 黄金文件：`tests/integration/golden/qwen4_bundle_golden.txt`（180 键；生成命令/条件/哈希口径见 `tests/integration/golden/README.md`）。
- 9 个张量的实测哈希（oracle 输出 FNV-1a64，src/gguf 结果只用于逐位比较，不进入快照）：

  | 张量 | dtype | 元素数 | `hash_fnv1a64` | 逐位 |
  |---|---|---|---|---|
  | `blk.0.ssm_beta_alpha.weight` | Q8_0 | 131,072 | `6c4ddf249f37f9e3` | 0 mismatch |
  | `blk.0.ffn_down_shexp.weight` | Q8_0 | 1,048,576 | `9da04532c9ce957c` | 0 mismatch |
  | `blk.40.attn_k.weight` | Q5_K | 1,048,576 | `06c4eba4ba8f2c88` | 0 mismatch |
  | `blk.1.ple_conv1d.weight` | F16 | 32,768 | `59d837d6989016f8` | 0 mismatch |
  | `blk.0.ffn_gate_inp.weight` | F32 | 524,288 | `be2a285b56a50862` | 0 mismatch |
  | `blk.3.indexer.k_proj.weight` | BF16 | 262,144 | `3a03a9d56be409ed` | 0 mismatch |
  | `blk.0.ffn_gate_exps.weight` | Q4_K | 268,435,456 | `52277e135e743154` | 0 mismatch |
  | `blk.16.ffn_down_exps.weight` | Q6_K | 268,435,456 | `c9a3158019cda779` | 0 mismatch |
  | `token_embd.weight` | IQ4_NL | 508,559,360 | `5c37f724fa95ef30` | 0 mismatch |

- 生成模式 `--write-golden` 实测（`/usr/bin/time -v`，available=30 GiB，GPU0 161 MiB / 其余 0，纯主机侧）：
  wall 8.80 s、User 7.82 s、Sys 0.92 s、Max RSS 2,677,316 KB（≈2.55 GiB）、swap 0；
  `WROTE golden (180 keys, 9 tensors)`。三张大张量（Q4_K/Q6_K/IQ4_NL）是一次一个整张量解码后释放，不整读 35B 权重。
- SKIP 路径实测：`PT10_QWEN4_MANIFEST=/public/src/nonexistent.gguf-bundle ./build/tests/integration/pt10_test_integration`
  → `[integration] SKIP: bundle manifest not found: ...`，退出码 **77**（CTest `SKIP_RETURN_CODE 77`；manifest 缺失/文件缺失记为 Skipped，不 FAIL）。
- 真实 bundle 结构事实（本测试从 `GgufBundle` + `profile_from_gguf` 实测，与 T-1/T-2 独立一致）：
  `kind=Qwen4ExpMoE`、40 层（30 LinearAttn + 10 FullAttn，首个 FullAttn 在 layer 3）、MTP 1、
  hidden 2048、vocab 248320、ctx 1048576、heads 16、kv heads 2、head_dim 256、qsa=1（indexer heads 4 / topk 2048 / rope 128）、
  partial_rotary_dim 64、rope_theta 1e7（`0x1.312dp+23`）、experts 256 / top-8 / shared 1 / intermediate 512 / softmax / renorm、
  PLE enabled（ngram 3、conv 4、start=end=1、eos=248044、layer_has_ple=1 层）、norm rmsnorm eps≈1e-6、required 639/639。

### 1.2 T-1 构建体系、头门、arch profile（w-infra，in_review；看板 M-20）

- 命令（`/public/src/pt10-w-infra`，available=30 GiB）：
  `python scripts/remote_build.py --name w-infra --target pt10_test_arch --target pt10_test_gate_headers --target pt10_test_gate_headers_nvcc --ctest-regex "arch_profile|gate_headers" --cuda yes --lock-name w-infra`
  → **3/3 tests passed**（`gate_headers`、`gate_headers_nvcc`、`arch_profile`）；arch 单测输出
  `arch test ok: kind=Qwen4ExpMoE layers=11 experts=32 ple_layers=7 required=187`。
- 符号去重链接验证：arch 全部 `.cpp` + `src/tensor/dtype.cpp` 同链编译运行通过（`DEDUP_LINK_OK`）；
  `nm libpt10_arch.a` 只导出 `pt10::arch::to_string(ModelKind/TensorRole)`，`DType` 自由函数 0 个。
- 真实 bundle metadata 单测：`kind=Qwen4ExpMoE layers=40 mtp=1 hidden=2048 vocab=248320 ctx=1048576 heads=16 kv=2 hd=256 qsa=1 moe=256 top8 shared=1 ple=1(ngram=3 conv=4 eos=248044 layers 1..1) required=639 present=639 missing=0`。
- 未验（T-1 自述）：Dense 只有合成 metadata 单测（无真实 dense bundle）；`remote_build.py` 的 host-only / cuda auto 路径仅 dry-run。

### 1.3 T-2 GGUF 直读 + 块解码 + bundle（w-loader，in_review；看板 M-30）

- 命令（`/public/src/pt10-w-loader`，available=30 GiB）：
  `cmake --build build --target pt10_test_gguf pt10_test_tensor -j 4`；
  `ctest --test-dir build -R '^(tensor|gguf)$' --output-on-failure` → **2/2 passed**（gguf 0.37s, tensor 0.00s）。
- 输出行：`pt10_test_tensor: checks=186 failures=0`；`pt10_test_gguf: checks=3376 failures=0`；
  `[real] text GGUF: 911 tensors, vocab=248320, merges=247587`；
  `[real] manifest bundle: parts=2 tensors=912 missing=0`；`[real] shard dir: parts=2 tensors=912`。
- 真实 text 权重 dtype 分布（w-loader 目录扫描）：Q5_K 65（8.80 GiB）/ Q4_K 48（6.75 GiB）/ Q6_K 25（5.31 GiB）/
  Q8_0 412（1.73 GiB）/ IQ4_NL 1 = `token_embd.weight`（0.266 GiB）/ F32 335 / BF16 24 / F16 1；
  `data_offset=11,007,232` 且 `data_offset + Σn_bytes = 24,719,106,816 = file_size`（严格闭合）。
- 块量化：Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL 手写块级期望值 + shale oracle 随机块 bitwise + 真实权重块抽样 3 块/类型全部一致；
  未收录类型（Q4_0/Q2_K/Q3_K/IQ3_XXS/IQ4_XS 等）抛 `Error{Unsupported}`。
- 未验（T-2 自述）：`upload()`/`load_layer()` 的 CUDA 路径未上 GPU 运行（只过编译链接，语义=原生块字节直传 `BlockPacked`）；
  `unsloth-UD-Q8_K_XL` 未断言；`split.tensors.count` 不做一致性校验。

### 1.4 T-3 sm_75 内核标定（w-kernel，**阶段性，T-3 仍 in_progress**；看板 M-19）

- 自写内核（`block_decode.hpp`/`dot_gemv.cu`/`mmq_gemv.cu`/`device_cuda.cu`/`tests/kernels/test_kernels.cu`）：
  `pt10_test_kernels` PASS——5 种块量化 GPU/CPU 解码逐位一致 mismatch=0 + 手写期望；
  gemv/mmvq norm_rel ≤ ~2e-8；F16 路径 norm_rel max ~1e-3（分布已打印）。
- `pt10-probe` 实测（WS-DEVGUET T10）：read peak **384 GB/s**；gemv_f32 **379 GB/s**（99%）；
  gemv_quant Q8_0/Q6_K/Q4_K/Q5_K/Q4_0 = **182 / 186 / 114 / 134 / 100 GB/s**；mmvq_m1 Q8_0 **229 GB/s**；ptxas 0 spill。
- 注：M-19 未附当次 `nvidia-smi` 负载快照，仅记「四卡空闲，GPU 分配 w-kernel=0」的当轮前提；数字以看板 M-19 原报为准。
- 未完成（T-3 下一步自述）：逐个移植 shale MIT 内核（`fdec_int8tc`、`fattn` d128 + 自写 d256、`lmhead_prune`）及其对拍；
  本轮核对时 `src/kernels/` 已见 `fattn_q8_d256.cu`、`fdec_int8tc_sm75.*`、`lmhead_prune_sm75.hpp` 文件，但没有新的实测汇报 → 未验。

### 1.5 T-4 OpenAI + Anthropic API（含 SSE）与分词器（w-api，in_review；看板 M-24/M-25）

- 命令（`/public/src/pt10-w-api`）：
  `cmake --build build -j 8 --target pt10_test_server pt10_test_tokenizer pt10-serve` 成功；
  `ctest --test-dir build -R '^(server|tokenizer)$' --output-on-failure` → **2/2 Passed**。
- 输出：`test_server: 107 passed, 0 failed`；`test_tokenizer: 70 passed, 0 failed`；
  带 `PT10_QWEN4_GGUF` 真实 248320 词表运行：`[real] roundtrip identical: 20/20 (keep_special), 20/20 (skip control)`；
  `status().unsupported_template_constructs` 实测列出 `stmt:include` / `filter:batch`。
- `pt10-serve --mock-model --mock-pieces Hello,' world' --port 18080` 起服务后 curl 验证：`/health`、`/v1/models`、
  `/v1/chat/completions`（非流式 + SSE）、`/v1/messages` SSE（含 ping 与完整事件序列）、`count_tokens`、404 错误体均通。
- 未验：`--gguf` 真实分词器路径（T-4 自测时 `GgufFile::vocab()` 尚未实现；本轮核对时 w-loader 已补 `vocab()`，
  但 T-4 未带 `--gguf` 复跑，`from_gguf` 真实路径端到端未验）；Engine 基类 ctor/dtor 目前由
  `src/server/engine_stub.cpp` 的 weak 定义桥接，API 接真 Engine 未验。

### 1.6 T-5 TP 主机侧离线部分（w-tp，**仅 offline 部分，T-5 仍 in_progress**；看板 M-31）

- w-tp 首报（WS-DEVGUET，g++ 14.2，无锁）：`parallel_offline 949 checks 0 failed`，覆盖
  `parse_topology`（tp4 / 2tp2pp / 2tp2pp:stage=21,19 / 开发与错误路径 / to_string 回环）与 `ShardPlan`
  对合成 MoE(8/256 专家) 与 Dense profile 的行切分 / 换位切分 / 整份复制 / 专家分片四维断言。
- 未验：`rank_runtime.cpp` 只过了主机语法检查；`cuda_exchange.cu` 的 2-rank GPU 通信与微秒延时未跑
  （M-31 称在等构建锁）；**4-rank 未验**（占满四卡需先协调）。

### 1.7 T-7 KV 分页 + codec 接口，PLE host-RAM 表（w-kvple，in_review；看板 M-26）

- 命令（`/public/src/pt10-w-kvple`）：
  `cmake --build build -j 4 --target pt10_test_kv pt10_test_ple` → BUILD OK；
  `ctest --test-dir build -R '^(kv|ple)$' --output-on-failure` → **2/2 Passed**（kv 0.50 s，ple 0.46 s）。
  负载条件：available≈30 GiB；`CUDA_VISIBLE_DEVICES=3`；测试 arena 1 MiB / 256 KiB；`nvidia-smi` 前后 4 卡 0 MiB。
- 字节预算：`RK4V4` 816 B/层 ×10 = **8,160 B/token**；私有 `bytes_per_token_rk8v4` 1,072 B/层 ×10 = **10,720 B/token**；
  比值断言 **0.7612 ± 1e-4**；每层 F16 2304 / F32 4608 / Q8_0 1344。
- KV：F16/F32 多 token prefill 跨页（4 tok/page）、block_table、view、reset/free、max_sequences、
  容量超限抛 `Capacity`、auto max_pages、RK4V4 占位 cache 构造 + append 抛 `Unsupported` 全 PASS。
- PLE：`open_mmap` 真实 `-ple-Q8_0.gguf`（rows=160,003,584，cols=128，entry=136 B，file=21,760,487,616 B）；
  整表 pin 请求 20.27 GiB > safe limit≈15.0 GiB（MemAvailable 30.2 GiB 的一半）→ `HostMmapOnly` + `degradation_note`；
  `GpuMirrorPartial` 256 KiB → `mirrored_bytes=262,072`（1927 行，向下取整到整行）；`PinnedHostUva` 256 KiB →
  `pinned_bytes=262,144`，`cudaHostRegisterReadOnly` 成功；CPU 查表 4 行（0/1/中位/末行）与测试内独立 Q8_0 oracle 逐位一致，
  row0 first4 = `0.28094 0.20959 0.04459 0.49499`。
- 未验/未接（T-7 自述）：`open_from_bundle` 未接 T-2 `GgufBundle` 句柄（现在可按 `TensorInfo.part_index → parts()[i].path()` 接）；
  RK4V4 `encode/decode` 按 v1 计划抛 `Unsupported`；PLE 表尚未进入前向。

---

## 2. 未验（无实测结果 / 仍缺实现，禁止当成已完成）

| 项 | 现状 | 责任人 / 阻塞 |
|---|---|---|
| T-5 4 卡 TP（rank 进程模型、shard plan、peer-write allreduce） | `in_progress`：主机侧 offline 949 checks 已报（M-31，见 1.6）；`cuda_exchange.cu` 的 2-rank/4-rank GPU 正确性与延时未实测；4-rank 占满四卡需先协调 | w-tp |
| T-6 前向组装 + decode 循环（CPU 参考 / GPU 前向 / Engine::generate） | `in_progress`，无任何实测；本轮核对 `src/model/`、`src/engine/` 有 WIP 文件（`model.cpp`/`ops.cpp`/`weights.cpp`/`engine.cpp`/`sampler.cpp` 等），`tests/model`、`tests/engine` 尚未落盘。协调器 M-33 已裁决：`include/pt10/arch.hpp` 已补 `hc_count`/`hc_lowrank`/`has_hc()`，v0 不建模 HC（`has_hc()` 为真时前向须抛 `Error{Unsupported}`）；RoPE split-half 前 `partial_rotary_dim` 维确认；QSA `compress_ratio` 私有常量标 provisional；PLE 本轮不接；GDN/MoE 语义假设准予（待 verifier-numerics 复核） | w-model（+ w-arch T-12 补 Profile 读取与 HC 张量普查） |
| 单层真权重前向数值门（GPU vs CPU 误差分布） | 依赖 T-6 CPU 参考与 T-3 内核（fattn d256/gdn/lmhead_prune）；Phase 1 只覆盖到单张量解码 | w-model + w-kernel |
| 35B 四卡端到端出 token（M2 目标） | 未开始：依赖 T-6、T-3 剩余移植、T-5 4 卡、PLE 接线、`GgufFile::vocab()` 之后的真实 tokenizer 链路 | 全体，属 M2 |
| tokenizer `--gguf` 真实路径 | `GgufFile::vocab()` 本轮核对时已在 `src/gguf/gguf_file.cpp` 实现，但 T-4 自测早于该实现，未复跑 `pt10_test_tokenizer`/`pt10-serve --gguf` | w-api（复跑） |
| API 接真 Engine（`pt10_engine`） | T-4 只验到 `--mock-model`（MockEngine）；`src/engine` 的 `Engine::Engine/~Engine` 强定义未落地前，server 靠 `engine_stub.cpp` weak 符号 | w-model 落地 `pt10_engine` 后 w-api 复跑 |
| PLE 表接入前向 / `open_from_bundle` 接线 | T-7 接口与 mmap 读写已验，未接 `GgufBundle`，未进前向 | w-kvple + w-model |
| T-2 `upload()`/`load_layer()` GPU 路径 | 仅编译链接通过，未上 GPU 运行 | w-loader |
| T-2 `unsloth-UD-Q8_K_XL` 分片、`-of-` 分片目录运行时断言 | T-2 自述未断言（manifest bundle 与 text 单文件已实测） | w-loader |
| `Qwen4Dense` 真实 bundle | 不存在真实 dense bundle；只有合成 metadata 单测（T-1） | 无数据，留待后续 |
| RK4V4 KV codec encode/decode | v0 占位，按计划抛 `Unsupported`（v1 接入） | w-kvple（v1） |
| `seppia` sm_75 全量构建 | 未验（seppia 为 BUSL-1.1，只借设计） | 未排期 |
| T-3 shale 内核移植剩余项（`fdec_int8tc`、`fattn` d128/d256、`lmhead_prune`） | 有 WIP 文件，无实测汇报 | w-kernel |
| T-1 `remote_build.py` host-only / cuda auto 路径 | 仅 dry-run，未实测 | w-infra |
| 独立验收 T-9 / T-10 / T-11 / T-13 与 T-12（arch HC 补字段+张量普查） | 均 `in_progress`，尚无报告/结果 | verifier-contract / verifier-numerics / verifier-api / verifier-loader / w-arch |

---

## 3. T-8 Phase 2 阻塞项清单（1 层真权重前向 + API 接真 Engine）

1. **@w-model（T-6）**：CPU 参考前向与 decode 循环尚未落地/自测（`tests/model`、`tests/engine` 未落盘）；
   单层真权重前向需要它的 CPU 参考实现 + 权重加载接线（`Profile` + `ArchAdapter::tensor_name` 已在 Phase 1 验证：
   required 639/639 命中，layer 0 GDN / layer 3 FullAttn / layer 1 PLE 张量名全部可定位）。
   M-33 的裁决（见 §2 表）已给出：v0 不建模 HC，`has_hc()` 为真时须抛 `Unsupported`；RoPE split-half 确认；QSA `compress_ratio` 私有常量 provisional；PLE 本轮不接。
   **口径待核实**：M-33 写 `compress_ratio = qsa_index_rope_dim / qsa_index_heads`（160/4=40），但 Phase 1 在真实 bundle 上实测
   `qsa_index_rope_dim = 128`（`qwen4exp.attention.indexer.key_length`）、`qsa_index_heads = 4`，按该公式应为 **32** 而非 40；
   `qsa_index_topk = 2048`。已发看板请协调器 / @w-model 按真实 bundle 口径确认（不要硬编码 40）。
2. **@w-kernel（T-3）**：GPU 前向依赖的内核（fattn d256、GDN 线性注意力、lmhead 裁剪）移植与实测未完成，
   目前只有 block decode / GEMV / MMQ 的实测。
3. **@w-api（T-4 复跑）**：API 接真 Engine 需要 `pt10_engine` 提供 `Engine` 实现（`Engine::Engine/~Engine` 强定义、
   `Engine::generate`），之后 server 去掉 weak stub 桥接，重跑 server 测试 + `pt10-serve` curl 两族 API SSE。
4. **@w-loader（T-2 收尾）**：`GgufFile::vocab()` 已落盘但真实 tokenizer 链路未复跑；`load_layer`/`upload` 的 GPU 路径未实测。
5. **@w-kvple（T-7 收尾）**：PLE `open_from_bundle` 接线（`TensorInfo.part_index → parts()[i].path()`）未落；
   前向 PLE 注入需要 Profile 侧表维度/hash 参数（`ple.table_rows/cols` 从 text 分片读出为 0，表在 ple 分片）。
6. **@w-tp（T-5）**：不影响单层/单卡 Phase 2，但阻塞 M2 四卡端到端（4-rank 需先在看板协调四卡占用）。
7. **独立验收（T-9/T-10/T-11）**：结果未出；Phase 1 黄金门可作为 T-10 数值门复核的独立输入
   （`tests/integration/golden/qwen4_bundle_golden.txt` + `oracle/shale_dequant_oracle.hpp`）。

---

## 4. Phase 1 观测到的 Profile / bundle 事实（供 Phase 2 与协调器参考）

以下均为 Phase 1 在真实 bundle 上实测（见 `golden/qwen4_bundle_golden.txt`）：

- `layer_kinds` 只区分 `LinearAttn`（30）与 `FullAttn`（10），没有 `Mlp`/`Moe` 元素；MoE 判定走
  `profile.has_moe() && layer >= moe.first_layer`（实测 `moe.first_layer=0`，即主干 40 层全部 MoE）。
- `mlp.intermediate=0`（qwen4exp 用 MoE 的 `moe.intermediate=512`）；`moe.n_group=0`、`moe.topk_group=0`。
- `ple.enabled=1`、`ngram_size=3`、`conv_kernel=4`、`start_layer=end_layer=1`、`eos_token_id=248044`，
  但 `ple.table_rows=0`、`ple.table_cols=0`（表维度不在 text 分片 metadata；真实表在 ple 分片
  `per_layer_token_embd.weight` Q8_0 `128x160003584`，part_index=1，raw_bytes=21,760,487,424）。
- `ArchAdapter::required_tensors` 为 639 条（不含 `hc_*` hyper-connection 张量与 `ssm_conv1d.bias`），
  与 T-1 的 639/639 一致；text 分片实际有 911 张量。`create_adapter(Qwen4ExpMoE)` 的 role 映射在真实 bundle 全部命中。
- `output_hc_norm.weight` 同时承担 `TensorRole::FinalNorm`（无独立 `output_norm.weight`），Phase 2 前向需注意
  参考实现的 HC/final norm 语义（对应 M-29 第 1 条）。
