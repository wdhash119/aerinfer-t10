# aerinfer-t10 状态汇总（`docs/STATUS.md`）

> 项目原名 `prototype-t10`，2026-12-20 更名为 `aerinfer-t10`（内部标识 `pt10`/`PT10_*` 保持兼容）。M11–M13 的最终性能、开关与验收见 [docs/OPTIMIZATION.md](OPTIMIZATION.md)。

更新时间：2026-12-18 00:44（GMT+8）。owner：w-integrate2（看板 T-7；前版 w-integrate / T-8）。

> 第四轮补充（worker-ple，看板 T-14 / M4-5，2026-12-18）：新增 §1.10 记录 PLE opt-in（`PT10_GPU_PLE=1`）
> 接入单卡 GPU 前向的实测结果与 golden 未变回归；§1.7 与 §2 中「PLE 表尚未进入前向」旧句已更新为
> 「opt-in 已接、默认关」。
> 第五轮补充（worker-ple，看板 T-16 / M5-1，2026-12-18）：新增 §1.11 记录 PLE 补全（TP 路径 PLE 支持、
> PLE 权重跨调用缓存、常驻 staging 批量异步查表）；§1.7/§2/§3 中「TP 不支持 / 尚未进入前向」旧句同步更新。
> 第六轮补充（worker-engine / 看板 T-17 M5-2 + worker-engine-m6 / T-22 M6-1，2026-12-18）：新增 §1.12 记录
> Engine TP 补全（peak_device_bytes / TP4 / HTTP TP2 / 鲁棒性，引用 m5 报告）与 Engine PLE 真实 e2e（单卡/TP2）；
> §1.10 中 T-14 的 TP PLE `Unsupported` 行与 §1.11/§2 中「Engine/HTTP 端 PLE e2e 未验」旧句已标注/更新。
口径：**只收有命令与输出行支撑的实测**，每个数字标注来源（哪个 worker / 看板消息 / 哪条命令）与当时的负载条件。
未亲手复测、只是移交声明或仍缺实现的内容一律列在「未验」，不混入「已验」。

本轮（w-integrate2 / T-7，2026-12-18）对本文做了口径收正：
① §1.4 删除无产物支撑的「229 GB/s」与「以 M-19 原报为准」，改为逐条引用
`src/tools/probe-t10-2026-12-17*.json` 的文件名与文件内数值，并补齐 IQ4_NL 读数；
② §1.4 新增「数值门口径」段：GPU/CPU「逐位一致」是同源对拍，不得写成充分门；
③ §1.1 SKIP 口径收紧（只允许文件缺失，格式错误一律 FAIL）+ 黄金快照补 HC 与 split 键；
④ §1.3 / §1.7 / §2 / §3 把已被 T-5、T-6 验收推翻的「未上 GPU」「open_from_bundle 未接」等旧句
改成已验，并登记 v0 有意不做的缺口。

第二轮（verifier-model 独立复现后，同一时间）继续清理过期状态：
⑤ §1.2–§1.7 小节标题的 `in_review` / `in_progress` 全部改为看板实际状态（done），
⑥ §1.5 补 T-10 后的当前读数（server 109 / tokenizer 71）并把「`--gguf` 未复跑」「weak 符号桥接」
改成已验/已改，§1.6 补 2-rank / 4-rank 实测数据，§1.7 标「行对齐修复前」读数，
⑦ §2 表与 §3 清单重写：HC 已建模（旧「不建模/须抛 Unsupported」撤回）、`compress_ratio` 固定为 4
（旧「应为 32」撤回）、`tests/model`/`tests/engine` 已落盘（668 / 1101 passed）、shale 内核已全部移植并实测、
独立验收 T-1–T-8 均已出结果。
⑧ 撤回一条错误指控：上一轮写的「`docs/BUNDLE-QWEN4.md` :15 与 :27 矛盾」不成立（`:15` 说的是
manifest 的 `text` 组件，`:24-28` 说的是另一种形态的 `-NNNNN-of-MMMMM.gguf` 分片目录，不是同一文件）；
该文档本身自洽，本轮未改它。

第三轮（w-engine / 看板 T-4，M3-4，2026-12-18）文档收口：
⑨ `docs/API.md` 与本文的 mock-only 旧句（§1.5 末句、§2 表、§3 第 1/5 项）改为当前事实：真实 Engine 路径
（`pt10-serve --gguf <bundle>` 且不带 `--mock-model`）、`PT10_ENGINE_BACKEND=cpu|gpu|auto`、mock 路径保留、
单 rank 限制；新增 §1.8 收拢 M2-5/M2-2b/M2-6 的移交记录（M3 交接 `handoff-m3.md`，本轮未重测那些整模耗时）
与本轮离线 Engine/HTTP 测试读数。
⑩ 新建 `docs/ENGINE_TP.md`（Engine 多 rank TP 集成设计，**未实现边界**已标清）；本轮不改 Engine 代码。

第四轮（w-engine / 看板 T-10，M4-4，2026-12-18）Engine 多 rank TP 落地：
⑪ 实现方案 A：`Engine::create` 对非空 `TopologyHandle::spec`（仅 `tp2`/`tp4`、`pp==1`）在任何 CUDA
初始化之前 fork N-1 个 worker rank（`src/engine/tp_control.*` 控制帧 socketpair + `PR_SET_PDEATHSIG`），
rank0 本进程持 `GgufWeightTable`/`RankRuntime`/`TpWeightProvider`/`TpGpuRunner` 参与 `gpu_forward_hc_tp`，
worker 纯命令循环；`pt10-serve --topology SPEC` 透传，空 spec 保持原单进程路径不变；`pp != 1`、
非 `tp2/tp4`、合成路径、非 dry_run 的 `cpu` 后端抛 `Unsupported`，可见设备不足/语法错抛
`InvalidArgument`，`--mock-model` 与 `--topology` 互斥（退出码 2）。
⑫ 新增无 GPU 单测 `pt10_test_engine_tp`（147 断言）与 opt-in 真实 e2e `pt10_test_engine_tp_real`；
回归 `pt10_test_engine` 1151、`pt10_test_server` 160、`pt10_test_engine_real` 17（SKIP 77）；
真实 **TP2** e2e 实测（§1.9）：wall 1038.3 ms、`tp_exchange_bytes=1,750,016`、golden top-1=4960 输出
`EF BC 9A` 一致、四卡显存归零/无残留进程。`docs/ENGINE_TP.md` 改为已实现说明，`docs/ARCHITECTURE.md`
修正 MockEngine 旧句，`docs/API.md` 补 `--topology` 用法与限制。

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
- 结果（首轮，w-integrate）：`1/1 Test #13: integration_pipeline ... Passed 8.43 sec`；输出
  `pt10_test_integration: OK checks=101 failures=0 tensors=9 golden_keys=180`。
- **本轮复跑（w-integrate2 / T-7，2026-12-18）**：`/public/src/pt10-w-integrate2`，`--cuda yes` + `-j 4` + `--clean-first`，
  构建 18/18 无警告；`ctest -R '^integration_pipeline$'` → `1/1 Test #15: integration_pipeline ... Passed 7.70 sec`；
  直跑输出 `pt10_test_integration: OK checks=115 failures=0 tensors=9 golden_keys=198`；
  `/usr/bin/time -v` Max RSS **2,677,544 KB**（≈2.55 GiB）、wall 7.64 s；四卡 0 MiB / 0 %（本测试不用 GPU）。
- 链路：manifest `Qwen4-35B-A3B-OpenUncensored.gguf-bundle` → `GgufBundle::open`（parts=2，912 张量，
   primary=text 分片，PLE 表在 part 1）→ `arch::profile_from_gguf(primary)` → `create_adapter` 的
   `required_tensors` 639/639 命中（missing=0）→ 9 个单张量 `GgufBundle::decode_to_cpu` 与
   `tests/integration/oracle/shale_dequant_oracle.hpp`（shale dequant.hpp @ a8dc9f388181be32e863747226e333b640d8c99a，MIT）
   **逐位比较 0 处不一致**（量化：float bit pattern；F16/BF16/F32：原样字节）。
- 黄金文件：`tests/integration/golden/qwen4_bundle_golden.txt`（**198 键**；原 180 键，本轮补 18 键：
  `meta.hc.count=4` / `meta.hc.low_rank=256` / `meta.hc.stream_width=8192`、
  `bundle.ple_tensor.{cols_from_shape,rows_from_shape,part_file_bytes}`、
  `bundle.split.part{0,1}.*` 共 10 键。生成命令/条件/哈希口径见 `tests/integration/golden/README.md`）。
  重生成的 9 个张量哈希与 `first4_f32_hex` 逐字节未变（`diff` 核对），即本轮只扩元数据键、未动数值门。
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
- **SKIP 口径已收紧（2026-12-17/18，w-integrate2）**：只有两种情形允许 SKIP（退出码 **77**，
  CTest `SKIP_RETURN_CODE 77`）——① manifest 路径不存在；② manifest 引用的分片文件不存在
  （`Error{Io}` 且 message 以 `open failed`（`src/gguf/gguf_file.cpp:183/:198`）或
  `bundle path does not exist`（`src/gguf/bundle.cpp:309`）开头）。
  **格式错误的 bundle 一律 FAIL（退出码 1）**。旧实现把所有 `Error{Io}` 都当 SKIP，
  会把「坏 magic」「目录截断」这类真缺陷静默成 Skipped。
  九情形实测矩阵（`/public/src/pt10-w-integrate2`，2026-12-18）：

  | # | 输入 | 期望 | 实测输出 / 退出码 |
  |---|---|---|---|
  | 1 | manifest 路径不存在 | SKIP 77 | `SKIP: bundle manifest not found` / 77 |
  | 2 | manifest 在、`text` 组件文件不存在 | SKIP 77 | `SKIP: bundle part file missing: bundle path does not exist` / 77 |
  | 3 | manifest 不是合法 JSON | FAIL 1 | `malformed JSON: expected '"'` / 1 |
  | 4 | `format=gguf-bundle-v2` | FAIL 1 | `unsupported bundle manifest format` / 1 |
  | 5 | 无 `text` 组件 | FAIL 1 | `bundle manifest has no 'text' component` / 1 |
  | 6 | `text` 指向随机字节文件 | FAIL 1 | `bad GGUF magic` / 1 |
  | 7 | `text` 是截断的合法头 GGUF | FAIL 1 | `truncated GGUF` / 1 |
  | 8 | 真实 bundle 校验模式 | OK 0 | `OK checks=115 failures=0 golden_keys=198` / 0 |
  | 9 | ctest `^integration_pipeline$` | Passed | `1/1 ... Passed 7.70 sec` |
- 真实 bundle 结构事实（本测试从 `GgufBundle` + `profile_from_gguf` 实测，与 T-1/T-2 独立一致）：
  `kind=Qwen4ExpMoE`、40 层（30 LinearAttn + 10 FullAttn，首个 FullAttn 在 layer 3）、MTP 1、
  hidden 2048、vocab 248320、ctx 1048576、heads 16、kv heads 2、head_dim 256、qsa=1（indexer heads 4 / topk 2048 / rope 128）、
  partial_rotary_dim 64、rope_theta 1e7（`0x1.312dp+23`）、experts 256 / top-8 / shared 1 / intermediate 512 / softmax / renorm、
  PLE enabled（ngram 3、conv 4、start=end=1、eos=248044、layer_has_ple=1 层）、norm rmsnorm eps≈1e-6、required 639/639。

### 1.2 T-1 构建体系、头门、arch profile（w-infra；**已 done**，看板 M-20）

- 命令（`/public/src/pt10-w-infra`，available=30 GiB）：
  `python scripts/remote_build.py --name w-infra --target pt10_test_arch --target pt10_test_gate_headers --target pt10_test_gate_headers_nvcc --ctest-regex "arch_profile|gate_headers" --cuda yes --lock-name w-infra`
  → **3/3 tests passed**（`gate_headers`、`gate_headers_nvcc`、`arch_profile`）；arch 单测输出
  `arch test ok: kind=Qwen4ExpMoE layers=11 experts=32 ple_layers=7 required=187`。
- 符号去重链接验证：arch 全部 `.cpp` + `src/tensor/dtype.cpp` 同链编译运行通过（`DEDUP_LINK_OK`）；
  `nm libpt10_arch.a` 只导出 `pt10::arch::to_string(ModelKind/TensorRole)`，`DType` 自由函数 0 个。
- 真实 bundle metadata 单测：`kind=Qwen4ExpMoE layers=40 mtp=1 hidden=2048 vocab=248320 ctx=1048576 heads=16 kv=2 hd=256 qsa=1 moe=256 top8 shared=1 ple=1(ngram=3 conv=4 eos=248044 layers 1..1) required=639 present=639 missing=0`。
- 未验（T-1 自述，本轮未变）：Dense 只有合成 metadata 单测（无真实 dense bundle）；
  `remote_build.py` 的 host-only / cuda auto 路径仅 dry-run。

### 1.3 T-2 GGUF 直读 + 块解码 + bundle（w-loader；**已 done**，看板 M-30）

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
- **已上 GPU 实测（推翻旧「未上 GPU 运行」句；verifier-loader 独立验收，T-5 = PASS）**：
  `PT10_GGUF_GPU_SMOKE=1 ./build/tests/gguf/pt10_test_gguf` → `checks=3507 failures=0`（比不带该环境变量的
  3456 多 **51 个站点**，全部执行）；真实 Q4_K 3-D 权重 `n_bytes=150,994,944`（144 MiB）上卡后
  头/尾各 1 MiB 逐字节一致 + 4608 B 行切片逐字节一致，arena peak=2048 B；
  独占窗口 00:50:19.827→00:50:20.722（0.9 s，dev0），跑前四卡 0 MiB / apps 空、跑后 apps 空。
  即 `upload()` / `load_layer()` 的 CUDA 路径已验证，不再是「只过编译链接」。
- 已知缺口（v0 不修，登记）：**`split.tensors.count` 不做一致性校验**（协调器裁决）。
  观测事实（2026-12-17/18 直接 dump 两个分片的 KV 实测，不是转述）：
  text 分片 `…-text-UD-Q4_K_XL.gguf`（n_kv=73、n_tensors=911）**没有任何 `split.*` 键**；
  ple 分片 `…-ple-Q8_0.gguf`（n_kv=3）只有 `split.count=2` / `split.no=1` / `split.tensors.count=912`；
  而 bundle 目录合计 912 = text 911 + ple 1。也就是说「单片声明数」与「单片实有数」在真实权重上
  本来就不等，正确口径是跨片求和后比，而本层无跨片求和契约 → v0 只写快照不判。
  这与 `docs/BUNDLE-QWEN4.md` 一致：`:15` 说 manifest 的 `text` 组件是「单文件 GGUF v3（无 `split.*` 键）」，
  `:16`/`:73` 说 ple 分片自带 `split.count=2` / `split.no=1` / `split.tensors.count=912`。
  （`:24-28`/`:74` 讲的是另一种形态 `-NNNNN-of-MMMMM.gguf` 分片目录——unsloth 的另一份权重，
  与本 manifest 的 text/ple 组件不是同一文件；verifier-model 已 dump 四个 GGUF 逐条对过，文档自洽。）
- 设计注记：bundle 跨片**不去重**。冻结头 `include/pt10/gguf.hpp` 没有去重契约，
  `GgufBundle::Impl` 按 `(name, part_index)` 稳定排序聚合（`src/gguf/bundle.cpp:392-402`），
  同名张量会各保留一份并带不同 `part_index`；真实两片（text 911 / ple 1）无同名张量，故 v0 不触发。
- 集成注记（T-6 行为变更）：`PleTable::open_from_bundle` 不再校验调用方传入的
  `desc.table_rows` / `desc.table_cols`（不一致的非零 desc 不会再抛 `Contract`），也不再按文件名
  含 `ple` 猜表文件，必须由 `GgufBundle` 目录定位 `per_layer_token_embd.weight`；
  真实 bundle 的这两个 metadata 键恒为 0，因此现网行为不变。
- 仍未验：`unsloth-UD-Q8_K_XL` 未断言。

### 1.4 T-3 sm_75 内核标定（w-kernel / w-kernel2；**已 done**，看板 M-19；内核独立验收 T-3 = PASS 7/7）

- 自写内核（`block_decode.hpp`/`dot_gemv.cu`/`mmq_gemv.cu`/`device_cuda.cu`/`tests/kernels/test_kernels.cu`）：
  `pt10_test_kernels` PASS——5 种块量化 GPU/CPU 解码 mismatch=0；gemv/mmvq norm_rel ≤ ~2e-8；
  F16 路径 norm_rel max ~1e-3（分布已打印）。
- **数值门口径（重要，不得误引）**：「GPU/CPU 解码逐位一致 mismatch=0」是**同源对拍**——
  两侧调的是同一份 inline `dequant_block`（GPU 侧与 CPU 侧共用 `src/kernels/block_decode.hpp`）。
  verifier-kernel2（T-3）用**变异回归**证明它抓不到语义错误：把 `block_decode` 改坏两处后
  `bitwise_mismatch` 仍全 0，而手写期望与独立锚点 FAIL 32 处。因此：
  - **不得把「逐位一致」写成充分门**；它只能证明两侧调用路径/打包一致。
  - 真正的判别力来自 **手写常数期望 + 独立 Python 锚点**：
    `tests/kernels/oracle/anchor_vectors.hpp` 共 **23 个锚点向量 / 4768 个元素**（由
    `tests/kernels/oracle/kquant_oracle.py` 生成，纯 Python/numpy 重实现 llama.cpp
    `ggml-common.h`/`ggml-quants.c` 公式，未转录任何上游 C 行）；
    verifier 另写**第三份 numpy 实现**反解，实测 **23/23 向量、4768/4768 元素位一致**。
  - 锚点自身的已知局限（`anchor_vectors.hpp:8-17` 已写明）：布局 / scale / IQ4_NL 码表部分是
    独立的；但 half→float 一步两边都是同一 IEEE-754 binary16→binary32 位算法，
    **不构成对该步的独立交叉验证**。
  - 五类难例全覆盖（zero / all_ff / subnormal / max_finite / random_small；
    Q6_K 用 scales_extremes 替代 6-bit 打包 scale，IQ4_NL 由 all_ff nibble 0xF 覆盖）。
  - `mmvq` 的 5e-3 门（实测 ≤3e-8）**不包含激活量化误差**：CPU 参考用的是把 GPU 量化出的
    Q8_1 块 D2H 回来再解码的值，两边抵消了量化误差，只衡量累加顺序/精度差异
    （口径详见 `src/kernels/PORTING.md` §4.4）。
- `pt10-probe` 实测（WS-DEVGUET T10）。**以下每个数字均标注来源 JSON 文件与文件内数值**
  （旧版的「229 GB/s」与「以 M-19 原报为准」已删：树内无任何产物支撑 229）：
  - 来源 A `src/tools/probe-t10-2026-12-17.json`（`peak_read_gbps=384.505754`，
    `gpu_memory_used_before/after` = `0, 135 MiB; 1, 231 MiB; 2, 363 MiB; 3, 0 MiB`）：
    gemv_quant Q8_0 **182.36** / Q6_K **211.04** / Q4_K **129.18** / Q5_K **151.30** / Q4_0 **108.44** /
    IQ4_NL **45.76** GB/s；mmvq_m1 Q8_0 **246.04** GB/s。
  - 来源 B `src/tools/probe-t10-2026-12-17-iq4nl.json`（`peak_read_gbps=384.600927`，
    `gpu_memory_used_before/after` = `0, 135 MiB; 1, 0 MiB; 2, 0 MiB; 3, 0 MiB`）：
    gemv_quant Q8_0 **182.67** / Q6_K **185.70** / Q4_K **114.17** / Q5_K **133.59** / Q4_0 **100.16** /
    **IQ4_NL 47.17** GB/s；mmvq_m1 Q8_0 **255.59** GB/s。
  - verifier-kernel2 独立复跑（T-3 报告）：mmvq_m1 Q8_0 **238.99** GB/s，落在上述两份之间。
  - 复现命令：`CUDA_VISIBLE_DEVICES=0 ./build/src/tools/pt10-probe --iters 20 --out <json>`。
  - `gemv_f32 = 379.32`（来源 A）/ **379.04 GB/s**（来源 B）= 实测纯读峰值 384.60 的 **98.55%**
    （64 MiB DRAM，分母写明 384.60）。**不得**写成「占 375 的 101%」——375 是 triad（读+写+读）
    口径，与本纯读峰值不同口径，不可相除（`src/kernels/PORTING.md` §4.1/§4.5）。
  - **口径约束**（`src/kernels/PORTING.md` §4.2/§4.5）：上面 gemv/mmvq 的分子是权重字节，可引用；
    但 **GB/s 跨度大半是 bytes/elem 分母假象**（各 dtype 字节数差 1.89×，耗时只差 1.32–1.50×），
    **不得当格式性能排名**；应报同一 8192×4096 = 33,554,432 MAC 形状下的 ms 或 ps/elem。
    按 ms：Q6_K 0.148 / Q4_K 0.165 / Q5_K 0.173 / Q8_0 0.195 / Q4_0 0.188 / **IQ4_NL 0.400**（来源 B）。
    没有任何量化 GEMV 打满带宽（比各自带宽下界慢 2.07–8.15×，而同形状 gemv_f32 只慢 1.01×），
    瓶颈在内层解码循环。**IQ4_NL 是唯一的真离群点**：与 Q4_0 字节数完全相同（18,874,368 B）
    却慢 2.12×（`iq4nl_value()` 运行期查表，ptxas 显示 16 B stack frame）；`token_embd.weight`
    正是 IQ4_NL（text 911 张量中唯一 1 个）→ v0 最值得优先修的单点。
  - **口径待定**（不得当验收带宽读数；数值均取自来源 B）：
    `fattn_q8_d256_rewrite = 4.54 GB/s`（B）、`fattn_q8_d128_port = 19.36 GB/s`（B）是「唯一 KV 字节」口径；
    d256 因每 (token, head) 一个 CTA 重复读 KV，按重复流量折算实际约 **570 GB/s**，
    但该值**未用计数器实测**，只能标「口径待定」。
    `lmhead_prune_T1 = 73.96 GB/s`（B）是 PlaneA 口径（分子 = 粗索引 230,440,960 B），可引用但须带分子说明。
    `dot_f32 = 15.92 GB/s`（B）只是单 CTA 延迟指标，不进带宽对比表。
    同一批内核在来源 A 的对应值（不得与 B 拼表）：fattn d256 4.04 / d128 19.13、
    lmhead 73.36、dot_f32 15.82。两次运行间同一内核可波动约 10–30%（`PORTING.md` §4）。
    另有 T-4 16:52 在 GPU 全空条件下的第三次复跑（peak 383.99；gemv_quant Q8_0 184.20 等），
    **JSON 未入库**，因此不得引用——这正是本文只引两份已入库 JSON 的原因。
  - ptxas 0 spill（热路径）；栈帧与寄存器区间见 `src/kernels/PORTING.md` §2。
- 注：M-19 未附当次 `nvidia-smi` 负载快照；上面的数字以**树内两份 JSON 的文件内容**为准，
  不再以看板原报为准。
- **shale 内核移植已全部落盘并实测**（旧「未完成/未验」句已删；T-3 验收 PASS 7/7）：
  `fdec_int8tc_sm75.{cu,hpp}`、`fattn_q8_sm75.{cu,hpp}`（head-dim 128 稠密路径）、
  `fattn_q8_d256.cu`（自写照配方重写，Apache-2.0）、`lmhead_prune_sm75.{cu,hpp}` 均在 `src/kernels/`。
  对拍读数（`src/kernels/PORTING.md` §3.2）：`fdec_int8tc` d256 G=2 n=4 rel_l2=2.216e-03 /
  d128 2.124e-03 / d256 whole 2.382e-03；`fattn_q8` d256 causal n=4 rel_l2=1.250e-03（whole 1.628e-03）、
  G=4 n=20 1.711e-03、d128 n=20 1.851e-04、d64 返回 false（Unsupported）；
  `lmhead_prune` n_out=64 / n_in=2048、T=1/4 全部 argmax token 与 CPU 精确点积一致（5/5 match）。
  仍未覆盖：`fattn` head-dim 64 与 QSA 稀疏路径（`fattn_q8_qsa_sm75`）按设计返回 false。

### 1.5 T-4 OpenAI + Anthropic API（含 SSE）与分词器（w-api / w-api2；**已 done**，看板 M-24/M-25；API 独立验收 T-1 = PASS）

- 命令（`/public/src/pt10-w-api`）：
  `cmake --build build -j 8 --target pt10_test_server pt10_test_tokenizer pt10-serve` 成功；
  `ctest --test-dir build -R '^(server|tokenizer)$' --output-on-failure` → **2/2 Passed**。
- 输出（T-4 首轮）：`test_server: 107 passed, 0 failed`；`test_tokenizer: 70 passed, 0 failed`。
  **T-10 补完后的当前读数**（verifier-api2 独立复现，`--cuda yes`、`-j 4`、`--clean-first`，39/39 构建）：
  `pt10_test_server` **109 passed**、`pt10_test_tokenizer`（带 `PT10_QWEN4_GGUF`）**71 passed**，均 0 failed。
  净增来源已逐条对账：109 比 107 多的 2 条是 OpenAI 首 chunk 位置与取值双断言
  （`tests/server/test_server.cpp:292-293`），恒真替换回旧写法后回到 107，不是凑数。
  带 `PT10_QWEN4_GGUF` 真实 248320 词表：`[real] roundtrip identical: 20/20 (keep_special), 20/20 (skip control)`；
  `status().unsupported_template_constructs` 实测列出 `stmt:include` / `filter:batch`。
- `pt10-serve --mock-model --mock-pieces Hello,' world' --port 18080` 起服务后 curl 验证：`/health`、`/v1/models`、
  `/v1/chat/completions`（非流式 + SSE）、`/v1/messages` SSE（含 ping 与完整事件序列）、`count_tokens`、404 错误体均通。
- **`--gguf` 真实分词器路径已端到端验（旧「未验」句已删）**：T-17 已落盘 `Tokenizer::from_gguf`，
  `src/serve/main.cpp:179-180` 按值持 `GgufFile` 再交 `Tokenizer::from_gguf(file)`（与 `include/pt10/gguf.hpp:55` 一致）。
  verifier-api2 真实 `--gguf` 起服日志：`tokenizer loaded from .../Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf (vocab 248320)`；
  非流式 200、OpenAI SSE 7 个 data 行（无 event 行、无三连 LF）、`count_tokens` 返回 `{"input_tokens":24}`。
- **Engine 桥接方式已改（旧「weak 定义桥接」句已删）**：`src/server/engine_stub.cpp:4-6` 明确
  「这里故意**不用 weak**」——weak 会在 stub 与 `pt10_engine` 同时存在时静默胜出、把真 Engine 遮掉；
  去掉 weak 后两边同时进入链接就是 duplicate symbol 链接错误。verifier-api2 核过链接产物：
  `build.ninja` 中 `engine_stub` 计数 0、`pt10_server.dir` 仅 `http_server.cpp.o` + `mock_engine.cpp.o`、
  两个可执行里 `pt10::Engine::Engine()` 均为 `T`。**API 接真 Engine 已由 M2-5（`68c329e`）完成**：
  `pt10-serve --gguf <bundle>`（不带 `--mock-model`）走 `Engine::create` 真引擎，见 §1.8。

### 1.6 T-8 TP：主机侧离线 + `cuda_exchange` 2-rank / 4-rank 实测（w-tp；**已 done**，看板 M-31；TP 独立验收 T-8 = PASS）

- w-tp 首报（WS-DEVGUET，g++ 14.2，无锁）：`parallel_offline 949 checks 0 failed`，覆盖
  `parse_topology`（tp4 / 2tp2pp / 2tp2pp:stage=21,19 / 开发与错误路径 / to_string 回环）与 `ShardPlan`
  对合成 MoE(8/256 专家) 与 Dense profile 的行切分 / 换位切分 / 整份复制 / 专家分片四维断言。
  verifier-tp 独立复现：`parallel_offline` **1123 checks / 0 failed**。
- **`cuda_exchange.cu` 的 2-rank 与 4-rank 已实测**（旧「2-rank 未跑 / 4-rank 未验」句已删）：
  verifier-tp 独占窗口 00:48:07–00:48:23（跑前四卡 0 MiB / apps 空，窗口 5 Hz 采样 60 样本 / 44 busy，
  2-rank 恰 2 PID、4-rank 恰 4 PID，跑后空）。口径 `pipe_us`（插桩关闭、R 轮背靠背 + 末尾一次 sync、
  rank0 墙钟均值、带 warmup、非 best-of-N；≤16 KiB 时 R=2000）：
  - 2-rank：floor 6.577 / 5.687；8 KiB 15.390 / 12.729；16 KiB 17.51–17.57；1 MiB 177.8–180.8；4 MiB 794.6–794.8 µs。
  - 4-rank：floor 10.631–10.736；8 KiB 22.275–22.373；64 KiB 52.18–52.20；1 MiB 333.66–334.37；4 MiB 1464.8–1466.9 µs。
    4-rank 全档与 w-tp 自报差 ≤0.1–0.3 µs。
  - 4-rank 12 方向：探针 6/6 `canAccessPeer=yes`、9.1–9.8 GB/s；one-shot 每 rank 3 写 + 3 读。
    这更正了早期「p2p cross false」的说法。
  - HostStaging 降级路径三条证据全复现（p7/p8 `timing=1` 而 `last_allreduce_us=0.00`；
    32 MiB 被拒文本 `> slot 16777216 B`；staging 下 broadcast/allgather/barrier PASS），
    降级 8 KiB 4-rank 18.05–18.97 µs。
- 非阻断观察（不阻塞结论）：“≤8 KiB staging 比 P2P 快”在 4-rank 稳定、**2-rank 不稳定**
  （2-rank 第 2 轮整体快约 15%），2-rank 交叉点结论只宜作参考；Auto ≤16 KiB one-shot 阈值
  本轮经协调器裁决不改。协调器同时裁决：2TP+2PP 的 send/recv 选 A 推迟到 M2（v0 不改冻结头；
  v0 验收口径 = 同 TP 组内 tp=N，2tp2pp 仅离线覆盖）；`exchange_pool_bytes=8 MiB` ⇒
  staging 单条 allreduce 上限 4 MiB 记 M2 再议。

### 1.7 T-6 KV 分页 + codec 接口，PLE host-RAM 表（w-kvple / w-kvple2；**已 done**，看板 M-26；KV/PLE 独立验收 T-6 = PASS）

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
  CPU 查表 4 行（0/1/中位/末行）与测试内独立 Q8_0 oracle 逐位一致，
  row0 first4 = `0.28094 0.20959 0.04459 0.49499`。
- **行对齐修复前的读数（保留作历史，已被下面一条覆盖）**：256 KiB 预算下
  `GpuMirrorPartial` → `mirrored_bytes=262,072`、`PinnedHostUva` → **`pinned_bytes=262,144`**
  （未向下取整到 136 B 整数倍，262,144 = 256 KiB 本身），`cudaHostRegisterReadOnly` 成功。
  修复后两个路径均为 **262,072 B**（= 1927 × 136），见下一条；引用时用 262,072，不要用 262,144。
- **已关闭（T-6 / w-kvple2，verifier-loader 独立验收 PASS）**：`open_from_bundle` 已接真 `GgufBundle`——
  `src/ple/ple_table.cpp:599` `find_bundle_table_tensor()`、`:623` `GgufBundle::open`、`:635` `parts()[part_index].path()`，
  旧的 `resolve_ple_path`（按目录名/文件名猜）已删净；`:646-:666` 用 bundle 目录 dims/n_bytes 与 mmap 重解析交叉校验。
  实测日志：parts=2、part_index=1、rows=160,003,584、cols=128、entry=136 B、file=21,760,487,616 B
  （verifier 独立 stat 同值；rows×entry = 21,760,487,424 = 目录 n_bytes）。
  行对齐也已修：`floor_to_rows()`（`:32`）+ `row_alignment_ok()`（`:39`）在 `Impl::request()`（`:465`）统一向下取整到
  entry_bytes 整数倍；实测 512→408、262,144→262,072（1927×136），半行 68 B 被拒并给 note。
  变异回归（副本把 `floor_to_rows` 改回 `return bytes`）后 10 条 FAIL，还原后全过 → 断言有牙。
- 集成注记（行为变更 2，verifier O1）：`open_from_bundle` **不再校验**调用方传入的
  `desc.table_rows` / `desc.table_cols`（不一致的非零 desc 不会再抛 `Contract`）。
  真实 bundle 的这两个 metadata 键恒为 0，因此现网行为不变；旧测已改为「一致 desc 被接受」。
- 仍未接：RK4V4 `encode/decode` 按 v1 计划抛 `Unsupported`。PLE 表已于 M4-5（T-14，2026-12-18）**opt-in**
  接进单卡 GPU 前向（`PT10_GPU_PLE=1`，默认关；`GgufWeightTable::raw_view` 选行，不整表 decode；
  M5-1 / T-16 起多 rank TP 同样支持 PLE，各 rank replicated，见 §1.10/§1.11）。

### 1.8 M2 收口：真实 Engine 接 HTTP / 单卡与 4 卡真权重前向（移交记录 + T-4 本轮核对）

本节分两类：标「移交记录」的数字来自 `D:\workspace\ninfer\.context\pt10-2026-12\handoff-m3.md`（M3 交接，
2026-12-18 11:05），本轮 T-4（w-engine）**未重测**那些整模耗时；标「本轮实测」的是本轮在
`/public/src/pt10-engine`（`sync_remote.py --name engine` + `remote_build.py --name engine --target pt10_test_engine
--target pt10_test_engine_real --target pt10_test_server --cuda yes --lock-name engine`）跑出的快测试读数。

**移交记录（来源 handoff-m3.md，提交链 `68c329e` / `2b744b7` / `36017d7`）**：
- M2-5（`68c329e`）：`Engine::create` 识别真实 bundle；`PT10_ENGINE_BACKEND=cpu|gpu|auto`；
  `pt10-serve --gguf <bundle>` 起真 Engine；单卡 HTTP 端到端 1 token 输出 `" greetings"`（prefill 180.7 s，无持久日志）。
- M2-1 golden（prompt `{1,2,3}`，无 PLE 的 CPU 参考）：logits `nan=0 inf=0 min=-14.3417 max=22.7628 mean=-1.51982`；
  top-10 = `4960 25 4406 535 77340 6964 2879 39381 35760 14964`；hidden mean=-0.0757 max=21.24。
- M2-2b（`2b744b7`）单卡 GPU 40 层 3-token：top-10 10/10、`max|Δlogit|≈0.005`、墙钟 **144.3 s**、GPU 峰值 2077 MiB。
- M2-6（`36017d7`）4 卡 TP4：top-10 10/10、top-1=4960、`rounds=154`、`4,505,088 B/rank`、墙钟 **260.19 s**、每卡 1513 MiB。
- 现状口径（handoff-m3.md）：这是「正确性优先」朴素实现（逐算子 H2D→launch→sync→D2H、每层全量 F32 解码），
  144.3 s 不是目标值；M3（T-1/T-2）正在重构，目标与轮廓见 handoff-m3.md。

**本轮实测（T-4，2026-12-18，`/public/src/pt10-engine`，`--cuda yes` 构建 56/56 链接通过、无失败）**：
- `pt10_test_engine`：**1151 passed, 0 failed**（基线 `36017d7` 实测 **1105**，本轮新增
  `test_multi_step_and_multi_turn` 贡献 **+46 条**；基线读数由 verifier-ops 独立复测。旧记账的「1101 passed」
  只是 T-7 当时的历史记录，**不作差值归因**）：多步 decode 与逐步重新 prefill 等价、换不同长度 prompt 后与全新实例一致、
  `kv_tokens_committed` 不跨调用累计、stop 截断后下一次调用从干净状态开始。
- `pt10_test_server`：**160 passed, 0 failed**（基线 `36017d7` 实测 **133**，本轮新增 `t_multi_turn` 贡献 **+27 条**；
  基线读数由 verifier-ops 独立复测。旧记账的「109 passed」只是 T-10 当时的历史记录，**不作差值归因**）：
  连续多轮会话历史、OpenAI/Anthropic 两族对同一历史渲染出相同 `input_tokens`、错误请求插在中间后恢复、
  非流式→流式交替、`stats.requests/errors/sse_streams` 计数断言。
- `pt10_test_engine_real`：`17 passed, 0 failed (SKIP e2e)`，退出码 77（opt-in；bundle 缺失或 `PT10_REAL_ENGINE`
  未设时 SKIP），其中 `dry_run` 读真实 bundle 报结构 `vocab=248320 context=1048576 topology=gpu-model`，
  非 `dry_run` 的 `Engine::create` 构造（GPU 后端）成功，**未跑**整模前向。
- ctest `-R '^(engine|engine_real|server)$'`：3 项中 2 Passed + 1 Skipped（engine_real），0 failed；耗时 3.06 s。
- 日志：`/public/src/pt10-engine/logs/m3-engine-{test_engine,test_server,test_engine_real,ctest}.log`。
- Engine 代码本轮**未改**（核对结论：`generate()` 入口 `backend_->reset()` 已保证 position/KV 语义，见
  `src/engine/engine.cpp:252-254`、`:355-360`；`GpuRunner::step` 校验 `start_pos == state_.position`）。

### 1.9 M4-4：Engine 多 rank TP 落地（w-engine / T-10 本轮实测）

实现范围见 `docs/ENGINE_TP.md` 与 `.context/pt10-2026-12/m4-engine-report.md`（仅 `src/engine/**`、
`src/serve/**`、`tests/engine/**`、`docs/ARCHITECTURE.md`、`docs/ENGINE_TP.md`、`docs/API.md`、本文）。

**远程构建（2026-12-18，`/public/src/pt10-engine`，共享树含 T-7 最终 `gpu_forward_tp_fast.cu`）**：
`sync_remote.py --name engine` + `remote_build.py --name engine --target pt10_test_engine
--target pt10_test_engine_tp --target pt10_test_engine_real --target pt10_test_engine_tp_real
--target pt10_test_server --target pt10-serve --cuda yes --lock-name engine` → **68/68 ALL OK**。

**无 GPU 测试/回归（本轮实测）**：
- `pt10_test_engine_tp`：**147 passed, 0 failed**（rc=0）——帧编解码/损坏拒绝、socketpair I/O
  （EOF/截断/超时）、`run_worker_loop`、`TpWorkerGroup` fork/READY/广播/错误传播/启动失败/异常
  退出/析构清理（无僵尸，kill(pid,0)=ESRCH）、拓扑拒绝（`2tp2pp`/`pp2`/`tp1`/`tp3`/`tp8`→
  Unsupported；`bogus`/可见设备不足→InvalidArgument；合成+TP→Unsupported；缺失 bundle+tp2→Io
  fork 前；空 spec 仍 `cpu-reference`）。
- `pt10_test_engine`：**1151 passed, 0 failed**（rc=0）；`pt10_test_server`：**160 passed, 0 failed**（rc=0）。
- `pt10_test_engine_real`（未设 `PT10_REAL_ENGINE`）：**17 passed, 0 failed (SKIP e2e)**，rc=77。
- `pt10_test_engine_tp_real`（未设 `PT10_REAL_ENGINE_TP`）：**5 passed, 0 failed (SKIP e2e)**，rc=77。
- `pt10-serve --mock-model --topology tp2 --port 0` → rc=2（`--topology requires real engine`）；
  `--gguf <bundle> --topology 2tp2pp` → rc=2（`pp != 1 is not supported`）；`--topology bogus` → rc=2
  （`parse_topology: expected ...`）。日志：`/public/src/pt10-engine/logs/m4-*`。

**真实 TP2 e2e（opt-in，独占四卡 `/public/src/pt10-gpu.lock`，运行前后四卡 0 MiB）**：
- 命令：`PT10_REAL_ENGINE_TP=1 PT10_ENGINE_TP_SPEC=tp2 PT10_ENGINE_TP_MAX_TOKENS=1
  CUDA_VISIBLE_DEVICES=0,1 ./tests/engine/pt10_test_engine_tp_real`（`/public/src/pt10-engine/build`）。
- 结果：`test_engine_tp_real: 19 passed, 0 failed`（rc=0）；`topology=tp2 devices=2 model=Qwen4 35b
  A3B Uncensored vocab=248320 context=1048576 create_ms=816.3`。
- prompt `{1,2,3}` 贪心 `max_tokens=1`：`completion=1 finish=length kv_tokens=3
  kv_bytes=65,925,120 tp_exchange_bytes=1,750,016`（=153×8192 B allreduce + 496,640 B allgather；
  rounds=154 按模型层口径 153 allreduce + 1 allgather，Engine 冻结头无 rounds 字段）；
  输出 UTF-8 `EF BC 9A`（"："）与 golden top-1=4960 的 `decode_incremental` 一致。
- 耗时/资源：generate wall **1038.3 ms**（prefill 1037.6 ms、decode 0.6 ms、ttft 1038.2 ms）；
  外层 `/usr/bin/time -v` elapsed 2.63 s，主进程 Max RSS 3,366,496 KB（≈3.21 GiB）；0.2 s 采样
  40 点 GPU 峰值 gpu0 367 MiB / gpu1 375 MiB；退出后四卡 0 MiB、无残留进程/锁已释放。
- 日志：`/public/src/pt10-engine/logs/m4-tp-engine-e2e-tp2.log`、`m4-tp-e2e-gpu.samples`、
  `m4-tp-e2e-before.txt`。TP4 的 Engine e2e 本轮未跑（整模真实运行预算 1 次已用于 TP2；TP4 模型层
  由 T-7 验证，Engine 两档共用同一编排）；**M5-2 / T-17 已补跑 TP4 真实 Engine e2e，见 §1.12 A**。

### 1.10 M4-5：PLE opt-in 接入单卡 GPU 前向（worker-ple / T-14 本轮实测）

- 开关与语义：`PT10_GPU_PLE=1` 启用（默认关，不设时既有路径逐位不变）。启用时在 `profile.has_ple()` 的
  层（真实 `layer_has_ple=[false,true,...]` → `blk.1`）的 attention HC read 之前向 4 流残差栈注入 PLE：
  host 计算 n-gram row id（`PleNgramContext`，EOS=248044）→ 从 `per_layer_token_embd.weight`（Q8_0
  [128,160003584]，经 `GgufWeightTable::raw_view` 的 mmap 字节）只取选中行（16 行×136 B=2,176 B/token）
  到 device 解码 → `ple_gpu::PleGpuInjector`（BF16 key/value、F32 norms、F16 conv，raw_view 原 dtype 上卡）
  投影/注入。权重 device 40.2 MB/调用；表只读 6.4 KB/3 token（48 行），不整表 decode。
- 状态：`GpuModelState::ple`（additive；每 PLE 层 `ngram_previous` + `history`，真实 history=73,728 float
  =288 KiB）跨调用持久；`reset()` 清空、`position==0` 新序列重新 `sequence_start` + 零 history；
  状态仅在成功提交阶段（`state_cache_commit`）写回，异常时保持原样。
- 测试（`/public/src/pt10-ple`，GPU 锁独占、前后四卡 0 MiB）：
  - 合成小几何（`tests/model/test_gpu_model.cu` + 合成 Q8_0 小表）：`PT10_GPU_PLE=1` 下 `{1,2,3}`
    prefill vs `1+1+1` decode：logits/hidden/history 最大差 **0.000e+00**（逐位）、ngram context 一致；
    `reset` 后新序列 vs 全新状态 **0.000e+00**；开/关 PLE logits 差 **0.8702**（非退化）；
    GPU(PLE) vs CPU 参考（新增 additive `CpuReferenceModel(..., const PleTable*)` 钩子）：logits
    **1.788e-07**、hidden **1.192e-07**、history **7.153e-07**。
  - 真实 bundle 前缀门（`PT10_GPU_PREFIX=2,4 PT10_GPU_TOK=1 PT10_GPU_NTOK=3 PT10_GPU_PLE=1`，
    权重/表同源，CPU(PLE) vs GPU(PLE)）：L=2 hidden max|cpu-gpu|=**2.9659e-04**，L=4=**5.7936e-05**
    （门 tol=2e-3；CPU/GPU ngram context 一致，history 均 73,728 float）。
  - 真实 40 层 3-token 开 PLE（唯一一次 PLE 全模，独占 GPU0，含 `PT10_REAL_DECODE_STEP=1`）：
    进程内 **1189.6 ms**（layers_wall 955.8 / final_wall 208.4；对照默认无 PLE 同轮复跑 1066.2 ms），
    logits `nan=0 inf=0 min=-9.4318 max=8.3547 mean=-0.51023`，hidden `mean=0.03462 max|.|=10.5698`，
    top-1=**96021**，top-10 `96021 111267 40354 76356 200676 82405 83678 98434 96598 53009`，
    `[gpu-ple] layers=1 weights_device=40.2 MB table_read=6.4 KB history=288.0 KB`；GPU0 采样峰值
    **825 MiB**（25 点）、主机进程 Anonymous 峰值 **177,652 KB≈173.5 MiB**（smaps_rollup）。
    第二步 decode token=4960：605.6 ms、pos=4、logits[248320] nan=0 inf=0、logits[4960]=2.0278，
    PLE context 续到 `[4960,3]`、history 288 KiB。
  - 默认（不设 `PT10_GPU_PLE`）真实全模复跑：**1066.2 ms**、golden top-10 **10/10**、top-1=**4960**、
    logits `-14.3413/22.7589/-1.51971`、hidden `-0.07567/21.2416`，与 M3/T-8 统计一致（未回退）。
  - 回归：`pt10_test_gpu_model` 默认 rc=77（合成全过，含新增 synthetic-ple）；`pt10_test_model` 668/0；
    `pt10_test_ple_gpu` 默认 rc=77 全过；`pt10_test_ple` 通过；`pt10_test_gpu_model_tp` 合成 2-rank PASS
    （rounds=22, max|tp-ref|=5.960e-08）；同测试在 `PT10_GPU_PLE=1` 下两 rank 均 FATAL
    `gpu_forward_hc_tp: PLE is not supported on the TP path (PT10_GPU_PLE=1)`（rc=1，四卡 0 MiB）。
    （历史记录：M5-1 / T-16 已移除该 Unsupported 限制并支持 TP 路径 PLE，见 §1.11/§1.12。）
- 日志：`/public/src/pt10-ple/logs/t14-gpu-model-synth.log`、`t14-prefix-ple-real.log`、`t14-real-ple.log`
  （+`.peak`）、`t14-real-default.log`、`t14-tp-ple-reject.log`、`t14-test-model.log`、`t14-ple-*.log`。
  实现与限制见 `.context/pt10-2026-12/m4-ple-integration-report.md`。

### 1.11 M5-1：PLE 补全——TP 路径 PLE + 权重跨调用缓存 + 常驻 staging 批量异步查表（worker-ple / T-16 本轮实测）

- 改动（`/public/src/pt10-ple` clean 构建 59/59 ALL OK；相对 HEAD 933fc8f 严格限 ownedScope 8 文件）：
  - **TP 路径 PLE**（`gpu_forward_tp_fast.cu`）：移除 `PT10_GPU_PLE=1` 的 `Unsupported` 拒绝；复用
    `GpuPleRuntime`，在 `layer_has_ple` 层 attention HC read 前按单卡一致语义注入；各 rank replicated
    计算（无新增集合通信，ngram/history 状态各 rank 一致），状态仅在 `finish()` 成功后
    `commit_to_state`。
  - **PLE 权重进程级缓存**（`gpu_ple.{hpp,cu}` + `ple_gpu.{hpp,cu}` 的 `upload_weights_device`）：
    256 MiB 预算，键=device+权重表指针+各张量地址/字节/几何/dtype/内容抽样摘要，调用期间固定、
    设备切换失效、预算不足回退当次 `PleGpuWeightBuffer`；`[gpu-ple]` 输出 `weight_hits` / `bytes_saved` / `ple_cache`。
  - **查表 staging 常驻/批量异步**（`ple_gpu.{hpp,cu}` `PleGpuRowStaging` + `lookup_rows_raw_device_async`）：
    进程常驻 pinned host gather + device staging（按需增长，复用前 event query/等待），层内一次
    批量 gather `n_tokens×heads` 行（真实 prefill 48×136 B=6,528 B）→ 一次 `cudaMemcpyAsync` H2D +
    decode kernel，token 循环消费；不再每 token `cudaMalloc`/`cudaMemcpy`/`cudaStreamSynchronize`/`cudaFree`；
    旧同步 API 保留兼容（共用常驻 staging）。加载权重时补充校验 `n_bytes == rows*cols*dtype_size`。
- 合成（与 longctx 在 GPU0 并发期间用 GPU1/2 跑正确性，非计时窗口；日志 `m5-synth-note.txt`）：
  - `pt10_test_gpu_model`：0 failed（rc=77），synthetic-ple 多步 0.000e+00、reset 0.000e+00、
    GPU(PLE) vs CPU(PLE) logits 1.788e-07/hidden 1.192e-07/history 7.153e-07；新增缓存/ staging 断言：
    第 1 次调用 hits=0 misses=1 bytes_saved=0 device_bytes=331264、staging async=1 sync=0 grows=1
    bytes=1792；3 次 decode 后 hits=3 misses=1 bytes_saved=993792、staging async=4 sync=0 grows=1。
  - `pt10_test_gpu_model_tp` 默认 2-rank/4-rank PASS（rounds=22，5.960e-08 / 1.192e-07）；
    `PT10_GPU_PLE=1` 合成 2-rank PASS（rounds=22，logits max|tp-single|=5.960e-08 hidden=2.980e-08，
    vs CPU logits=1.788e-07 hidden=1.192e-07，多步 5.960e-08/2.980e-08，off/on diff=0.8702）；
    4-rank PASS（rounds=22，logits 2.980e-08、hidden 2.980e-08–5.960e-08，vs CPU 1.788e-07/1.192e-07，
    多步 2.980e-08–5.960e-08）；无缓存断言失败；TP2 `PT10_GPU_STATS=1` 日志显示第 2 次调用起
    `weight_hits=1 bytes_saved=0.3 MB`、`stage_async` 递增且 `stage_sync=0`。
  - `pt10_test_model` 668 passed/0 failed；`pt10_test_ple` ALL PASS；`pt10_test_ple_gpu` 默认 rc=77 ALL PASS
    （真实表部分需 `PT10_REAL_WEIGHTS=1`，本轮未重跑）。
- 真实单卡 PLE（独占 GPU0 锁，四卡跑前 0 MiB → 跑后 0 MiB；含合成用例后唯一一次 40 层 3-token +
  `PT10_REAL_DECODE_STEP=1`）：prefill **1129.1 ms**（T-14 为 1189.6 ms），decode 步 **553.1 ms**
  （T-14 为 605.6 ms）；logits `nan=0 inf=0 min=-9.4318 max=8.3547 mean=-0.51023`、hidden
  `mean=0.03462 max|.|=10.5698`、top-1=96021、top-10 `96021 111267 40354 76356 200676 82405 83678 98434 96598 53009`
  与 T-14 逐项一致；state ngram_prev=[3,2]/history=73,728；decode logits[4960]=2.0278、pos=4。
  `[gpu-ple]` prefill：weights=40.2 MB、table_read=6.4 KB、history=288.0 KB、weight_hits=0、
  ple_cache=40.5 MB、stage_bytes=6656、stage_grows=2（含合成）、stage_async=6（含合成 5）、stage_sync=0、
  stage_waits=0；decode 步：weight_hits=1、**bytes_saved=40.2 MB**、table_read=2.1 KB、stage_async=7、
  stage_sync=0、stage_grows 不变、stage_waits=0。采样（~0.15 s）GPU0 峰值 **827 MiB**、
  进程 Anonymous 峰值 **177,744 KB≈173.6 MiB**。
- 真实 TP4 PLE（独占四卡、仅 1 次实际前向；首次尝试在 `begin` 前因测试宿主误传合成表 env 失败未进入前向，
  已修测试后重跑）：PASS rc=0，top-1=**96021**、top-10 **10/10** 与单卡 PLE 一致、nan=inf=0、
  logits `min=-9.4317 max=8.3547 mean=-0.51020`、hidden `mean=0.03462 max=10.5696`；
  `rounds=154`、`exchange_bytes=4,505,088` 不变；wall 1077–1099 ms（rank0 1091，layers_wall
  1022.1–1028.1 ms + final 36.7–36.8 ms）、每卡 GPU 采样峰值 **393/397/397/397 MiB**、
  进程树 Anonymous 峰值 **459,884 KB≈449.1 MiB**；与单卡 PLE 的二进制 dump 对比：logits max|Δ|=
  **2.236e-04**（rel 2.371e-05）、hidden max|Δ|=**2.968e-04**（rel 2.808e-05），均 ≤1e-3；
  四 rank PLE state 均 initialized=1/ngram=[3,2]/history=73,728；每 rank `[gpu-ple]`
  weights=40.2 MB/table_read=6.4 KB/history=288.0 KB/weight_hits=0/bytes_saved=0（仅 1 次前向）/
  ple_cache=40.2 MB/stage_bytes=6656/stage_grows=1/stage_async=1/stage_sync=0。
- 限制 / 备注：PLE 权重缓存为独立进程级 256 MiB 预算（不并入 T-8 1.5 GiB 权重缓存；TP 路径本身无
  T-8 权重缓存）；TP 路径 `bytes_uploaded` 统计不含 PLE 缓存上传的 40.2 MB；默认无 PLE 路径代码路径不变
  （合成默认 PASS；真实默认 golden 未在本轮重跑，T-14 实测 10/10/top-1=4960 仍为基线，verifier 可复跑）；
  Engine 端 PLE e2e 已由 M6-1 / T-22 补验（单卡与 TP2，见 §1.12；HTTP 端 PLE 请求未单独跑，HTTP 路由仅透传
  Engine）；`pt10_test_ple_gpu` 真实表部分未重跑。
- 日志：`/public/src/pt10-ple/logs/m5-*.log`（+`.peak`、`m5-real-*.bin`），本地证据
  `.context/pt10-2026-12/evidence/m5-ple/logs/`。实现与证据分级见 `.context/pt10-2026-12/m5-ple-report.md`。

### 1.12 M5-2 Engine TP 补全 + M6-1 Engine PLE 真实 e2e（worker-engine / T-17 引用 + worker-engine-m6 / T-22 本轮实测）

本节分两类，来源与日期均标注：**A** 引用 T-17（M5-2）已验收实测（本轮未重跑）；**B** 为 T-22（M6-1）本轮
在 `/public/src/pt10-engine` 的实测。

**A. M5-2 Engine TP 补全（T-17，2026-12-18，来源 `.context/pt10-2026-12/m5-engine-report.md` 与 `m5-verifier-engine.md`）**：
- 实现：`DeviceMemoryMonitor`（10 ms `cudaMemGetInfo` 采样本地 `used=total-free`；单卡=rank0 本地峰值；
  TP=rank0 + 各 worker 最近一次 OK 帧上报峰值）→ `Usage/RequestTelemetry.peak_device_bytes`；OK 帧扩展 12 B
  并兼容旧 4 B；`TpWorkerGroup` step 前/后 `waitpid(WNOHANG)` 健康检查；未设 `CUDA_VISIBLE_DEVICES` 时
  `/dev/nvidiaN` fork 前预检；`ReferenceEngine::generate` 互斥串行化。
- 独立 clean 构建 **74/74 ALL OK**（verifier-engine）；无 GPU：`pt10_test_engine_tp` **192/0**、
  `pt10_test_engine` **1160/0**、`pt10_test_server` **160/0**、`pt10_test_engine_real` **17/0 rc=77**、
  `pt10_test_engine_tp_real` 默认 **5/0 rc=77**；拒绝：`--mock-model --topology tp2` rc=2、
  `--gguf bundle --topology 2tp2pp` rc=2、`CUDA_VISIBLE_DEVICES=0,1 --topology tp4` rc=2（strace 无 fork）。
- 真实 TP4 Engine e2e（自报 / 独立验收）：**32/0 rc=0**；`topology=tp4 devices=4`、`create_ms=1547.4/1727.4`；
  prompt `{1,2,3}` 贪心 1 token：`completion=1`、`kv_tokens=3`、`kv_bytes=65,986,560`、
  `tp_exchange_bytes=4,505,088`（=153×3×8192 + 3×62,080×4，测试精确公式断言）、
  `peak_device_bytes=2,000,420,864 / 1,996,226,560`（≈1907.8 / 1903.75 MiB，4 rank 采样峰值之和上界口径）；
  输出 `EF BC 9A` 与 golden top-1=4960 一致；generate wall 1080.8 / 1100.7 ms（prefill 1079.6/1099.5，decode 1.1）；
  外层 elapsed 3.60/3.79 s；每次前后四卡 0 MiB、无残留。
- HTTP/TP2 e2e（`tests/engine/serve_tp2_e2e.py --compare-single-card`，自报 / 独立）：**37/0 rc=0**；
  启动 `topology=tp2 devices=2`、1 个 worker；round1 `/v1/completions` prompt `hi` → 200 `'内容'`
  （693.1/686.4 ms）；round2 `/v1/chat/completions` 多轮 → 200 `'-'`（prompt_tokens=37，5435.9/5434.2 ms）；
  `/health` requests=2 errors=0；SIGTERM 后 worker 10 s 内消失；单卡配对 `topology=gpu-model` 同 prompt
  `'内容'`（910.5/889.8 ms）逐字节一致；每次阶段后四卡 0 MiB。
- 仍存边界：worker 在集合通信内失败仍可能阻塞 rank0（step 前后健康检查只拦早退）；`peak_device_bytes` 为
  10 ms 采样下界 / TP 和为未必同时刻上界；HTTP JSON 不暴露遥测字段；TP2 Engine e2e 在 T-17 轮未重跑（M4 历史
  19/0）；详见 `docs/ENGINE_TP.md` §4/§7 与 `m5-engine-report.md` §8。

**B. M6-1 Engine PLE 真实 e2e（T-22，2026-12-18 本轮实测；`/public/src/pt10-engine`，`--cuda yes` 构建 76/76 ALL OK）**：
- 新增/扩展测试（`tests/engine/**`，均在 ownedScope）：新增 `tests/engine/test_engine_ple_real.cpp`
  （`pt10_test_engine_ple_real`，opt-in `PT10_REAL_ENGINE_PLE=1`，默认 SKIP rc=77；`PT10_ENGINE_TP_SPEC`
  空=单卡 / `tp2` / `tp4`；断言输出 == `decode_incremental({96021})`、topology/devices、`tp_exchange_bytes`
  精确公式、`peak_device_bytes>0` 且 `<= n_ranks×2GiB`、kv 字段、Usage/Telemetry 一致、Engine 销毁回收）；
  `tests/engine/test_engine_tp_real.cpp` 的 golden 按 `PT10_GPU_PLE` 切换（默认 4960 / PLE 96021）；
  `tests/engine/CMakeLists.txt` 登记 `pt10_test_engine_ple_real`（`SKIP_RETURN_CODE 77`，LABELS `real-weights`）。
- 单卡 PLE（`PT10_REAL_ENGINE_PLE=1 PT10_GPU_STATS=1 CUDA_VISIBLE_DEVICES=0 ./pt10_test_engine_ple_real`）：
  **23/0 rc=0**；`topology=gpu-model devices=0 create_ms=50.4`；`generate wall=1404.4 ms`（prefill 1403.1 /
  decode 1.2 / ttft 1404.3）、`completion=1 finish=length`、`kv_tokens=3 kv_bytes=66,001,920`、
  `tp_exchange_bytes=0`、`peak_device_bytes=865,009,664`（≈824.9 MiB）；输出 `E9 87 8F`（“量”）=
  `decode_incremental({96021})`（无 PLE golden=4960 为 `EF BC 9A`“：”）；`[gpu-ple]` `weights_device=40.2 MB
  table_read=6.4 KB history=288.0 KB weight_hits=0 ple_cache=40.2 MB stage_bytes=6656 stage_grows=1
  stage_async=1 stage_sync=0`；外层 elapsed 1.96 s、Max RSS 4,663,520 KB（≈4.45 GiB）。
- TP2 PLE（`PT10_REAL_ENGINE_PLE=1 PT10_ENGINE_TP_SPEC=tp2 PT10_GPU_STATS=1 CUDA_VISIBLE_DEVICES=0,1
  ./pt10_test_engine_ple_real`）：**28/0 rc=0**；`topology=tp2 devices=2 create_ms=748.9`；`generate
  wall=1032.2 ms`（prefill 1031.6 / decode 0.6）、`kv_tokens=3 kv_bytes=65,925,120`、
  `tp_exchange_bytes=1,750,016`（=153×8192+496,640 断言通过）、`peak_device_bytes=1,331,560,448`
  （≈1269.9 MiB）；输出同单卡 `E9 87 8F`（top-1=96021）；两 rank 统计 `rounds=154`、
  `bytes_uploaded=2728.3/2781.0 MB`、`expert_slices=1218/1290`、`route_syncs=120`；每 rank `[gpu-ple]`
  `weights_device=40.2 MB/table_read=6.4 KB/history=288.0 KB/weight_hits=0/ple_cache=40.2 MB/
  stage_bytes=6656/stage_async=1/stage_sync=0`；外层 elapsed 2.53 s、Max RSS 3,317,956 KB（≈3.16 GiB）。
- 默认无 PLE 对照（单次复跑 `pt10_test_engine_tp_real`，TP2）：**29/0 rc=0**；`golden ple=0 top-1=4960
  decode="EF BC 9A"` 一致、wall 1038.4 ms、`tp_exchange_bytes=1,750,016`、
  `peak_device_bytes=1,243,480,064`、`kv_bytes=65,925,120`。
- 无 GPU 回归（同一构建）：`pt10_test_engine_tp` 192/0、`pt10_test_engine` 1160/0、`pt10_test_server` 160/0、
  `pt10_test_engine_real` 17/0 rc=77、`pt10_test_engine_tp_real` 默认 5/0 rc=77、
  `pt10_test_engine_ple_real` 默认 rc=77。每次真实运行前后四卡 0 MiB、退出后无 `pt10_test_*` 残留、锁释放。
- 限制：Engine PLE 真实 e2e 本轮跑单卡 + TP2；Engine TP4 PLE 未单独重跑（TP4 PLE 已由 M5-1/T-16/T-19 模型层
  真实 4-rank 验证，Engine TP4 与 TP2 共用 `TpGpuRunner` 编排）；HTTP 端 PLE 请求未单独跑（HTTP 路由仅透传
  Engine，单卡/TP2 HTTP 已验证）；单卡 1404.4 ms 为单次样本（含 PLE 附加计算，不作性能门）；未改
  `src/model/**`/`src/kernels/**`/`src/ple/**`/`include/pt10/**`/`docs/CONTRACTS.md`/`tests/model/**`。
- 日志：`/public/src/pt10-engine/logs/m6-eng-ple-single.log`、`m6-eng-ple-tp2.log`、`m6-eng-tp2-default.log`、
  `m6-pt10_test_*.log`；本地副本 `.context/pt10-2026-12/evidence/m6-engine/`；完整报告
  `.context/pt10-2026-12/m6-engine-ple-report.md`。

---

## 2. 未验（无实测结果 / 仍缺实现，禁止当成已完成）

| 项 | 现状 | 责任人 / 阻塞 |
|---|---|---|
| ~~T-8 TP 4 卡~~ | **已关闭**：`cuda_exchange` 2-rank / 4-rank 均已 GPU 实测（见 §1.6；verifier-tp T-8 = PASS，含 5 Hz 独占窗口采样与 12 方向 peer 探针）。仍开口：2TP+2PP 的 send/recv 选 A 推迟到 M2（协调器裁决） | — |
| T-9 模型前向：M-40 语义修正 + HC 多流 | **已 done**：`pt10_test_model` **668 passed** / `pt10_test_engine` **1101 passed**（0 failed），verifier-model 独立 clean 复跑读数一致。`tests/model/`、`tests/engine/` **已落盘**。HC **已纳入 v0 建模**（`src/model/model.cpp:568` 走多流残差栈，宽度 `hc_count*hidden`；旧「v0 不建模 HC、`has_hc()` 为真须抛 `Unsupported`」的 M-33 裁决**已被 2026-12-17 改判推翻**，见 `include/pt10/arch.hpp:108-113`）。QSA `compress_ratio` 固定为 **4**（来源 `qwen4exp.attention.compress_ratios=4`；旧「应为 32」的推算已撤回，见 §3） | — |
| ~~单层真权重前向数值门~~ | **已由整模门覆盖（移交记录，§1.8）**：M2-1 golden（CPU 参考 40 层 3-token）→ 单卡 GPU 前向 top-10 10/10、`max|Δlogit|≈0.005`（`2b744b7`）、4 卡 TP4 top-10 10/10、top-1=4960（`36017d7`）。逐层误差分布仍未单独测（低优先级，整模门已覆盖主风险）；模型/引擎离线测试 `tests/model` 668（T-7 记录）/ `tests/engine` 基线 `36017d7` 实测 1105、T-4 新增 +46 后 **1151 passed, 0 failed**（旧记账 1101 仅为历史记录，见 §1.8） | — |
| ~~35B 四卡端到端出 token（M2 目标）~~ | **已完成（移交记录，§1.8）**：M2-6 `36017d7` 4 卡 TP4 真实 bundle 40 层 3-token top-10 10/10、top-1=4960、`rounds=154`、`4,505,088 B/rank`、墙钟 260.19 s、每卡 1513 MiB；单卡同口径 144.3 s / 2077 MiB（`2b744b7`）。M3 目标是性能重构（144.3 s → ≤15 s），不属未验 | — |
| ~~tokenizer `--gguf` 真实路径~~ | **已关闭**：T-17 已落盘 `Tokenizer::from_gguf`，verifier-api2 真实 `--gguf` 起服并跑通两族 API（见 §1.5） | — |
| ~~API 接真 Engine（`pt10_engine`）~~ | **已关闭（M2-5 `68c329e`，移交记录见 §1.8）**：`pt10-serve --gguf <bundle>`（不带 `--mock-model`）走 `Engine::create` 真引擎，前向由 `PT10_ENGINE_BACKEND=cpu|gpu|auto` 选择；`--mock-model` 路径保留。**多 rank TP 已接（T-10 / M4-4，见 §1.9）**：`pt10-serve --topology tp2|tp4` 或 `Engine::create(..., TopologyHandle{"tp2"}, ...)`，真实 TP2 e2e 19/0、147 断言无 GPU 单测；仍开口仅 PP send/recv、lm_head root-only gather、失败超时（见 `docs/ENGINE_TP.md` §7） | — |
| PLE 表接入前向 | **opt-in 已接（M4-5 / T-14；M5-1 / T-16 补全）**：`PT10_GPU_PLE=1` 单卡 fast 与多 rank TP 均在 PLE 层 attention HC read 前注入（`src/model/gpu_ple.{hpp,cu}` + `gpu_forward_fast.cu`/`gpu_forward_tp_fast.cu`，TP 各 rank replicated 无新增集合通信），状态 `GpuModelState::ple` 跨调用持久，`reset()` 清空；真实表只 mmap 选行 136 B/行不整表 decode。M5-1 起 PLE 权重 40.2 MB 进进程级缓存（第二次调用命中 bytes_saved=40.2 MB），查表改常驻 staging 批量异步（stage_sync=0）。默认关（无 PLE golden 未变）；真实 TP4 PLE top-1=96021/top10 10/10/rounds=154/bytes=4,505,088 不变；实测见 §1.10/§1.11。Engine 端 PLE e2e 已验（M6-1 / T-22，§1.12：单卡 23/0、TP2 28/0，top-1=96021）；HTTP 端 PLE 请求未单独跑（HTTP 仅透传 Engine）；CPU 参考后端未接 PLE（仅测试钩子） | — |
| ~~T-2 `upload()`/`load_layer()` GPU 路径~~ | **已关闭**：`PT10_GGUF_GPU_SMOKE=1` 实测 3507/0（+51 站点），真实 Q4_K 3-D 144 MiB 上卡头/尾各 1 MiB + 4608 B 行切片逐字节一致（见 §1.3；verifier-loader T-5 = PASS） | — |
| `split.tensors.count` 一致性校验 | **v0 有意不做**（协调器裁决）。观测：text 片无任何 `split.*` 键（911 张量），ple 片声明 `split.count=2/no=1/tensors.count=912`（实有 1 张量），bundle 合计 912 = 911+1。正确口径需跨片求和，本层无此契约 | 已登记缺口（见 §1.3） |
| T-2 `unsloth-UD-Q8_K_XL` 分片、`-of-` 分片目录运行时断言 | T-2 自述未断言（manifest bundle 与 text 单文件已实测） | w-loader |
| `Qwen4Dense` 真实 bundle | 不存在真实 dense bundle；只有合成 metadata 单测（T-1） | 无数据，留待后续 |
| RK4V4 KV codec encode/decode | v0 占位，按计划抛 `Unsupported`（v1 接入） | w-kvple（v1） |
| `seppia` sm_75 全量构建 | 未验（seppia 为 BUSL-1.1，只借设计） | 未排期 |
| ~~T-3 shale 内核移植剩余项~~ | **已关闭**：`fdec_int8tc_sm75`、`fattn_q8_sm75`（d128）、`fattn_q8_d256`、`lmhead_prune_sm75` 均已落盘并对拍实测（见 §1.4）；内核独立验收 T-3 = PASS 7/7。仍开口：`fattn` d64 与 QSA 稀疏路径按设计返回 false | — |
| T-1 `remote_build.py` host-only / cuda auto 路径 | 仅 dry-run，未实测 | w-infra |
| 独立验收 | **已全部出结果**：T-1（API，PASS）、T-2（模型/引擎，PASS）、T-3（内核，PASS 7/7）、T-4（许可证拆分，PASS）、T-5（GGUF 切行，PASS）、T-6（KV/PLE，PASS）、T-8（TP，PASS）均 done；T-7（本文）待本轮复验 | — |

---

## 3. M2 开口项清单（M2 收口后剩余开口）

Phase 1 的阻塞项已基本清完（看板 T-1/T-2/T-3/T-5/T-6/T-8/T-9/T-10 均 **done**）。
M2 收口后（§1.8，M2-5/M2-2b/M2-6 移交记录）：真实权重整模前向与 API 接真 Engine 均已关闭，下面保留删除线供追溯；
仍开口的只剩 PLE 接前向、2TP+2PP send/recv、`split.tensors.count`、契约 additive（T-7）等（多 rank TP Engine 已由 T-10 落地，见 §1.9）。

1. ~~**真实权重的单层前向数值门**~~ → **已由整模门覆盖（移交记录，§1.8）**：M2-1 golden（CPU 参考 40 层
   3-token）与单卡 GPU 前向 top-10 10/10、`max|Δlogit|≈0.005`（`2b744b7`）、4 卡 TP4 top-10 10/10、
   top-1=4960（`36017d7`）。逐层误差分布仍未单独测量（整模门已覆盖主风险）。模型/引擎离线自测：
   `tests/model` 668（T-7 记录）/ `tests/engine` 基线 `36017d7` 实测 1105、T-4 新增 +46 后 **1151 passed, 0 failed**（见 §1.8）。
2. ~~**HC 语义裁决**~~ → **已改判并实现**（旧「v0 不建模 HC、`has_hc()` 为真须抛 `Unsupported`」已撤回）：
   `src/model/model.cpp:566-568` 在 `profile.has_hc()` 为真时走多流残差栈（宽度 `hc_count*hidden`），
   仅 `has_hc()==false` 的合成 Profile 走单流残差；`src/model/weights.cpp:101-106` 与 `model.cpp:570`
   对 `has_hc() && hc_lowrank==0` 抛 `Contract`。真实 bundle 的 HC 几何已钉进黄金快照（§4）。
3. ~~**QSA `compress_ratio` 口径待核实**~~ → **已裁决，固定为 4**（旧「按公式应为 32 而非 40」的推算**已撤回**）：
   真实来源是 GGUF 的 `qwen4exp.attention.compress_ratios`（全注意力层 = 4），上游读法见
   `ninfer-t10 src/models/qwen4_exp/config.cpp:141`（`indexer_compress_ratio`）与 `:271`（`require_value(..., 4, ...)`），
   block budget = `indexer_budget / 4` = 2048 / 4 = 512（`config.h:196`）。
   **不得**拿 `qsa_index_rope_dim / qsa_index_heads` 推算：bundle 的 `indexer.key_length=128` 是 head dim
   不是 rope dim，算出 32 或 40 都是错的（`src/model/ops.cpp:71-80` 已注释此点；`tests/model/test_model.cpp:140-150`
   断言该常量恒为 4 且不随 head 数变）。冻结 Profile 没有 `compress_ratios` 字段，故仍为私有常量。
4. ~~**shale 内核移植**~~ → **已全部落盘并实测**（见 §1.4）；仍开口：`fattn` head-dim 64 与 QSA 稀疏路径
   按设计返回 false（Unsupported）。
5. ~~**API 接真 Engine**~~ → **已完成（M2-5 `68c329e`，移交记录见 §1.8）**：`pt10-serve --gguf <bundle>`
   （不带 `--mock-model`）走 `Engine::create` 真路径，前向由 `PT10_ENGINE_BACKEND=cpu|gpu|auto` 选择；
   `--mock-model` 路径保留。~~多 rank TP Engine~~ → **已完成（T-10 / M4-4，§1.9）**：`--topology tp2|tp4`
   + fork worker + 控制帧 + `gpu_forward_hc_tp`，空 spec 保持单进程；边界（PP、root-only lm_head、失败
   超时）见 `docs/ENGINE_TP.md` §7。
6. ~~**PLE 接入前向**~~ → **已落地**：M4-5（T-14）opt-in 单卡接入；M5-1（T-16）补 TP 路径 PLE、
   PLE 权重跨调用缓存与常驻 staging 批量异步查表（见 §1.10/§1.11）。表维度来自 ple 分片目录
   （cols=128、rows=160,003,584、entry=136 B），前向经 `GgufWeightTable::raw_view` 按行读取，不整表 decode。
7. ~~**TP 4-rank**~~ → **已关闭**（见 §1.6）；仍开口：2TP+2PP 的 send/recv 选 A 推迟到 M2（协调器裁决）。
8. **`split.tensors.count` 一致性校验**：v0 有意不做（协调器裁决，已登记缺口，见 §1.3）。
9. **Phase 1 黄金门的去向**：`tests/integration/golden/qwen4_bundle_golden.txt` + `oracle/shale_dequant_oracle.hpp`
   仍可作 T-10 数值门复核的独立输入（本轮已扩到 198 键，见 §1.1）。

---

## 4. Phase 1 观测到的 Profile / bundle 事实（供 Phase 2 与协调器参考）

以下均为 Phase 1 在真实 bundle 上实测（见 `golden/qwen4_bundle_golden.txt`）：

- `layer_kinds` 只区分 `LinearAttn`（30）与 `FullAttn`（10），没有 `Mlp`/`Moe` 元素；MoE 判定走
  `profile.has_moe() && layer >= moe.first_layer`（实测 `moe.first_layer=0`，即主干 40 层全部 MoE）。
- `mlp.intermediate=0`（qwen4exp 用 MoE 的 `moe.intermediate=512`）；`moe.n_group=0`、`moe.topk_group=0`。
- `ple.enabled=1`、`ngram_size=3`、`conv_kernel=4`、`start_layer=end_layer=1`、`eos_token_id=248044`，
  但 `ple.table_rows=0`、`ple.table_cols=0`（表维度不在 text 分片 metadata；真实表在 ple 分片
  `per_layer_token_embd.weight` Q8_0 `128x160003584`，part_index=1，raw_bytes=21,760,487,424）。
  **本轮（T-7）复核仍准确**，并把它钉进了黄金快照：
  `bundle.ple_tensor.rows_from_shape=160003584`、`bundle.ple_tensor.cols_from_shape=128`、
  `bundle.ple_tensor.part_file_bytes=21760487616`（分片文件大小；比 n_bytes 多 192 B 头/目录）。
  几何：GGUF ne = [128, 160003584]，按本树 `Shape` 约定 `dims[0]` = GGUF `ne[0]` = 128（cols）、
  行数 = nelem/128 = 160,003,584；Q8_0 = 34 B/32 值（1.0625 B/值）=> 136 B/行 × 160,003,584 =
  21,760,487,424 B = 20.266 GiB。**不是 1 B/值**（旧说法容易让人这么算）。
- `ArchAdapter::required_tensors` 为 639 条（不含 `hc_*` hyper-connection 张量与 `ssm_conv1d.bias`），
  与 T-1 的 639/639 一致；text 分片实际有 911 张量。`create_adapter(Qwen4ExpMoE)` 的 role 映射在真实 bundle 全部命中。
- **HC 几何（本轮补进快照）**：`meta.hc.count=4`、`meta.hc.low_rank=256`、`meta.hc.stream_width=8192`
  （= hc_count × hidden）。GGUF 键位是 `qwen4exp.hyper_connection.count` / `.low_rank`
  （`src/arch/profile_builder.cpp:75-76`；**不是** NInfer JSON 内部的 `hc_count`/`hc_lowrank`）。
  真实 bundle `has_hc()==true`、`low_rank*8 == hidden`、`count == 4` 三项已为断言；
  若这两个键静默变 0，v0 前向会按「不带 HC」走单流残差而算错（`include/pt10/arch.hpp:108-113` 明令不允许），
  所以必须钉住。
- `output_hc_norm.weight` 同时承担 `TensorRole::FinalNorm`（无独立 `output_norm.weight`），Phase 2 前向需注意
  参考实现的 HC/final norm 语义（对应 M-29 第 1 条）。
