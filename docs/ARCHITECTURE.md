# prototype-t10 架构说明（v0）

本文描述引擎的分层、各域职责、`arch::Profile` 扩展点、qwen4exp 的 GGUF 键/张量映射，
以及构建与远程资源纪律。接口的约束性定义见 [CONTRACTS.md](CONTRACTS.md)（不可改，冲突以它为准）。

## 分层与依赖方向

依赖只能从右往左，**不得反向**（下层 include 上层头是契约违规）：

```text
tensor ← gguf ← kernels ← model/engine ← server/serve
                  ↑            ↑
               kv/ple      parallel
                  ↑            ↑
                 arch（Profile 与 kind 工厂，横向服务于所有层）
```

| 层 | 静态库（owner） | 依赖 | 职责 |
|---|---|---|---|
| 公共接口 | `pt10_api`（INTERFACE，coordinator） | — | 冻结头 `include/pt10/*.hpp` + 公共类型/错误通道 |
| 第三方 | `pt10_thirdparty`（INTERFACE，w-infra） | — | `third_party/httplib.h`、`third_party/json.hpp`（均 MIT，单头） |
| 张量/设备层 | `pt10_tensor`（w-loader） | api | `DType` 自由函数唯一实现（`dtype.cpp`）、`Shape`/`TensorRef`（`tensor.cpp`）、`DeviceArena`/`DeviceBuffer`/`probe_devices`（`device.cu`） |
| GGUF 直读 | `pt10_gguf`（w-loader） | api, tensor | mmap 直读、metadata、张量目录、bundle 分片、块量化 CPU 解码、上传 GPU |
| 架构描述层 | `pt10_arch`（w-infra） | api, gguf（`if(TARGET pt10_gguf)` 条件 PUBLIC 链接） | `Profile` 构建、`ArchAdapter` kind 工厂、张量角色命名、`capability_report` |
| 内核层 | `pt10_kernels`（w-kernel） | api, tensor | sm_75 内核（GEMV/MMQ、QSA/GDN 语义的注意力、lm_head 剪枝等） |
| KV / PLE | `pt10_kv` / `pt10_ple`（w-kvple） | api, tensor, kernels | 分页 KV + codec 接口；PLE host-RAM n-gram 表 |
| 并行 | `pt10_parallel`（w-tp） | api, arch | rank 进程模型、shard plan、peer-write allreduce |
| 模型/引擎 | `pt10_model` / `pt10_engine`（w-model / w-engine） | api, arch, tensor, gguf, kernels, kv, ple, parallel | 前向组装、decode 循环（MoE/Dense 同一代码路径）、采样、TokenSink；`Engine::create` 多 rank TP 进程编排（fork worker + 控制帧 + `gpu_forward_hc_tp`，见 `docs/ENGINE_TP.md`） |
| 分词器 | `pt10_tokenizer`（w-api） | api, gguf | BPE + chat template 子集（从 GGUF metadata 读取） |
| API 服务 | `pt10_server` / `pt10_serve`（w-api） | api, tokenizer, engine | OpenAI + Anthropic HTTP/SSE 两套协议；真实 Engine 路由（`--gguf` → `Engine::create`，含 `--topology tp2|tp4` 多 rank TP 透传）与 MockEngine 降级路径（`--mock-model`/无 `--gguf`） |

约束要点：

- **前向路径只依赖 `pt10::arch::Profile`**：`src/model/` 与 `src/kernels/` 里不出现 `if (model_name == ...)`；
  层类型分派用 `LayerKind`，张量角色用 `TensorRole`。
- **自由函数唯一实现**：`include/pt10/types.hpp` 与 `tensor.hpp` 声明的自由函数只在 `src/tensor/dtype.cpp`
  与 `src/tensor/tensor.cpp` 定义（docs/CONTRACTS.md 二·补充）。`src/arch/types.cpp` 只定义
  `pt10::arch::to_string(ModelKind/TensorRole)`，不再定义任何 `DType` 函数。
- **公共头不可改**：需要改 `include/pt10/*.hpp` 时在看板发 `decision_needed`，由协调器裁决。
- **Engine 多 rank TP（M4-4）**：`pt10_engine` 在 `pt10_kernels` + `pt10_parallel` 可用时提供
  `TpGpuRunner`；`Engine::create` 对非空 `TopologyHandle::spec`（仅 `tp2`/`tp4`、`pp==1`）
  在任何 CUDA 初始化前 fork N-1 个 worker rank，rank0 在本进程参与 `gpu_forward_hc_tp`，
  worker 纯命令循环；进程模型/控制帧/边界见 `docs/ENGINE_TP.md`。空 spec 保持原单进程路径不变。

## arch 层（`src/arch/`）

| 文件 | 内容 |
|---|---|
| `profile_source.hpp` | 域内私有接口 `MetadataSource`（键值视图）+ 纯函数 `build_profile_from` 声明 |
| `profile_builder.cpp` | `MetadataSource -> Profile` 纯构建层，不依赖 `GgufFile`（离线可测） |
| `profile_gguf.cpp` | `GgufMetadataSource`（转发 `GgufFile` 访问器）+ `profile_from_gguf` 入口 |
| `types.cpp` | `pt10::arch::to_string(ModelKind/TensorRole)` |
| `adapters.hpp/.cpp` | `Qwen4ExpMoEAdapter` / `Qwen4DenseAdapter`：`tensor_name`、`expert_tensor_names`、`required_tensors` |
| `factory.cpp` | `create_adapter(ModelKind)`：Unknown 抛 `Error{Unsupported}` |
| `capability.cpp` | `capability_report(Profile, n_devices)`：启动日志 / `--dry-run` 的人类可读结论 |

kind 判定：`general.architecture == "qwen4exp"`；
`qwen4exp.expert_count > 0` ⇒ `Qwen4ExpMoE`，否则 ⇒ `Qwen4Dense`；其他 architecture 抛
`Error{Unsupported}`，message 带收到的字符串。`qwen4exp.nextn_predict_layers` 从 `block_count`
中拆出，`Profile::n_layers` 只计主干层，`n_mtp_layers` 记 MTP 层数。

### qwen4exp 的 GGUF metadata 键映射

参考：`ninfer-t10/src/models/qwen4_exp/load/gguf_native.cpp::native_qwen4exp_config`
（Apache-2.0，L65-165，2026-12-17 核对）。前缀 `qwen4exp.`（下表的「键」列省略前缀）。

| Profile 字段 | GGUF 键 | 缺省/规则 | 依据（gguf_native.cpp 行） |
|---|---|---|---|
| `gguf_architecture` | `general.architecture`（无前缀） | 必须 `"qwen4exp"` | L66-70, L74-75 |
| `model_name` | `general.name`（无前缀） | 缺省回落文件名 | `gguf.hpp` 契约 |
| `n_layers` / `n_mtp_layers` | `block_count` − `nextn_predict_layers` | nextn 缺省 0；nextn ≥ block_count 报错 | L80-84 |
| `hidden` | `embedding_length` | 必填 | L121 |
| `context_train` | `context_length` | 必填 | L122 |
| `vocab` | `vocab_size`，缺省 `tokenizer.ggml.tokens` 长度 | 两者皆空报错 | L120, L165 |
| `attn.n_heads` | `attention.head_count` | 必填 | L88 |
| `attn.n_kv_heads` | `attention.head_count_kv` | 必填 | L89 |
| `attn.head_dim` | `attention.key_length` | 必填；与 `attention.value_length` 不等报错 | L85-87 |
| `attn.gdn_num_v_heads` | `ssm.time_step_rank` | 必填；应为 `ssm.group_count` 整数倍 | L92-95 |
| `attn.gdn_num_k_heads` | `ssm.group_count` | 必填 | L91 |
| `attn.gdn_head_qk` / `gdn_head_v` | `ssm.state_size` | 两者同取此键 | L139-140 |
| `attn.gdn_conv_kernel` | `ssm.conv_kernel` | 必填 | L141 |
| `attn.qsa_index_heads` | `attention.indexer.head_count` | 可选；存在才开 QSA indexer | L135 |
| `attn.qsa_index_rope_dim` | `attention.indexer.key_length` | 可选（随 indexer） | L136 |
| `attn.qsa_index_topk` | `attention.indexer.top_k` | 可选（随 indexer） | L137 |
| `attn.partial_rotary_dim` | `rope.dimension_count` | 缺省 0 | L131 |
| `attn.rope_theta` | `rope.freq_base` | 缺省 `1e7` | L129 |
| `mlp.intermediate` | `feed_forward_length` | 缺省 0 | （dense 变体） |
| `mlp.activation` | `feed_forward_activation` | 缺省 `"silu"` | — |
| `moe.n_experts` | `expert_count` | 必填（仅 MoE） | L142 |
| `moe.experts_per_token` | `expert_used_count` | 必填（仅 MoE） | L143 |
| `moe.intermediate` | `expert_feed_forward_length` | 必填（仅 MoE） | L144 |
| `moe.shared_experts` | `expert_shared_feed_forward_length` | >0 记 1，否则 0 | L145 |
| `moe.n_group` / `topk_group` | `expert_group_count` / `expert_group_used_count` | 缺省 0 | — |
| `moe.renormalize` | `expert_norm_topk_prob` | 缺省 `true` | — |
| `moe.first_layer` | `expert_first_k` | 缺省 0 | — |
| `moe.score_function` | `expert_score_function` | 缺省 `"softmax"` | — |
| `ple.enabled` / `ngram_size` | `ple.ngram_size` | 存在且 >0 才启用（参考要求 ≥2） | L97-99 |
| `ple.conv_kernel` | `ple.conv_kernel` | 缺省 0 | L149 |
| `ple.eos_token_id` | `ple.eos_token_id` | 缺省 −1；真实 bundle 为 248044，与分词器用的 `tokenizer.ggml.eos_token_id`（248046）是两个独立键 | L125 |
| `ple` 参与层 | `ple.layers`（i64 数组） | **0-based** block 索引（真实 bundle 为 `[1]` ⇒ `blk.1.ple_*`）；越界抛 `Error{Contract}`；推导 `start/end_layer` 与 `layer_has_ple` | L101, L146；qwen4_exp_gguf.py L314/L388 |
| `ple.table_rows` / `table_cols` | `ple.table_rows` / `ple.table_cols` | 缺省 0——**真实 bundle 无这两个键**，真实读出 0×0；v0 不为此加字段，见表下说明 | — |
| `ple.kv_len_shrink` | `ple.kv_len_shrink` | 缺省 0 | — |
| `ple.artifact_path_hint` | `ple.artifact_path` | 缺省空 | — |
| `layer_kinds` | `attention.recurrent_layers`（0/1 数组） | 1 ⇒ `LinearAttn`，0 ⇒ `FullAttn`；数组短于 `block_count` 抛 `Error{Contract}`（不静默按 FullAttn）；缺省用 `full_attention_interval`（默认 4），`(layer+1) % interval == 0` ⇒ `FullAttn` | L102-114 |
| `input/post_attn/final_norm` | `attention.layer_norm_rms_epsilon` | 缺省 `1e-6`，类型 `rmsnorm` | L124 |
| `hc_count` | `hyper_connection.count` | 缺省 0（键缺失 ⇒ `has_hc()` 为假）；真实 bundle 为 4。NInfer 侧还校验 `hc_count == 4`，本层**不校验、不抛错**，如实填入 | L151 |
| `hc_lowrank` | `hyper_connection.low_rank` | 缺省 0；真实 bundle 为 256（= hidden/8）。与 NInfer 校验不一致也不抛错 | L152 |
| `preferred_activation` | — | 固定 `F16`（sm_75 无 bf16 Tensor Core） | 契约 |

补充说明：

- **HC 已建模**（取代本文早前「冻结 Profile 没有 hyper_connection 对应字段」的说法）：
  `Profile` 已有 `hc_count` / `hc_lowrank` / `has_hc()`（`include/pt10/arch.hpp:114-115`，
  协调器 commit f20c1fb），`src/arch/profile_builder.cpp:75-76` 已完成键映射。
  `hc_count` / `hc_lowrank` 是 NInfer 的 **JSON 内部名**，真实 GGUF 键是
  `qwen4exp.hyper_connection.count` / `.low_rank`；两层同时成立——`gguf_native.cpp:151-152`
  做 GGUF→JSON 映射，`config.cpp:175-176` 读的是 artifact JSON 字段。本层**只认真实键**，
  按内部名去读会在真实 bundle 上漏判 `has_hc()`。
- **`ple.table_rows` / `table_cols` 在真实 bundle 里没有对应 GGUF 键**（PLE 相关键只有
  `conv_kernel` / `eos_token_id` / `head_offsets` / `head_vocab_sizes` / `heads_per_ngram` /
  `image_token_id` / `layer_multipliers` / `layers` / `ngram_size`），因此真实 bundle 上读出 0×0；
  上游是从 `ngram_size` / `heads_per_ngram` / 词表推导（`gguf_native.cpp:155`、
  `gguf_plan.cpp:884-887`）。协调器 M-82 裁决 **v0 不为此改冻结头**：PLE 表维度以 ple 分片
  `per_layer_token_embd.weight` 的真实形状为准（`src/ple` 实测 128×160,003,584），
  `src/model` 前向不读这两个值也不做除法；M2 若要接 PLE 注入再发 `decision_needed`。
- 参考实现还读取 `embedding_length_per_layer_input`、`ple.heads_per_ngram`、
  `rope.dimension_sections`、`attention.compress_ratios`；这些在当前冻结的 `Profile` 里仍没有
  对应字段（M2 若需要，先改公共头再补）。其中 `rope.dimension_sections = [11,11,10,0]` 在
  单流文本下各段同位置，退化为普通 RoPE；`attention.compress_ratios`（全注意力层 = 4）目前由
  `src/model` 的私有常量给出（M-48）。
- **两个 eos 键不冲突**：`qwen4exp.ple.eos_token_id = 248044`（进 `Profile::ple.eos_token_id`）与
  `tokenizer.ggml.eos_token_id = 248046`（分词器用）是两个独立键（协调器 M-82 已确认）。

### qwen4exp 的张量角色 → GGUF 张量名映射

参考：`ninfer-t10/src/models/qwen4_exp/load/gguf_plan.cpp`（`plan_attention` L398-438、
`plan_gdn` L441-500、`plan_moe` L502-537、`plan_ple` L539-557）与
`tools/convert/qwen4_exp_gguf.py`（L316-410）。层内张量前缀 `blk.<layer>.`。

| `TensorRole` | GGUF 张量名 | 依据 |
|---|---|---|
| `TokenEmbedding` | `token_embd.weight` | gguf_plan.cpp L571 |
| `FinalNorm` | `output_hc_norm.weight` | qwen4_exp_gguf.py L287/L318（qwen4exp 无独立 `output_norm.weight`） |
| `LmHead` | `output.weight` | gguf_plan.cpp L572 |
| `AttnQ` | `attn_q.weight`（query+gate 头交错） | gguf_plan.cpp L401-409；L420 |
| `AttnK` / `AttnV` | `attn_k.weight` / `attn_v.weight` | gguf_plan.cpp L411-412 |
| `AttnO` | `attn_output.weight` | gguf_plan.cpp L414 |
| `AttnQNorm` / `AttnKNorm` | `attn_q_norm.weight` / `attn_k_norm.weight` | gguf_plan.cpp L420-421 |
| `QsaIndexQ` / `QsaIndexK` | `indexer.q_proj.weight` / `indexer.k_proj.weight` | gguf_plan.cpp L429-432 |
| `QsaIndexNorm` | `indexer.q_norm.weight`（兄弟 `indexer.k_norm.weight`） | gguf_plan.cpp L433-434 |
| `GdnQkv` | `attn_qkv_gate.weight`（融合 q/k/v/gate） | gguf_plan.cpp L443-444；qwen4_exp_gguf.py L32-33, L368-372 |
| `GdnGate` | `attn_qkv_gate.weight`（gate 行带） | 同上 |
| `GdnConvW` / `GdnConvB` | `ssm_conv1d.weight` / `ssm_conv1d.bias` | gguf_plan.cpp L494；bias 不在参考必选集 |
| `GdnAlog` | `ssm_a` | gguf_plan.cpp L486 |
| `GdnDown` | `ssm_beta_alpha.weight`（融合 beta/alpha） | gguf_plan.cpp L473-476；qwen4_exp_gguf.py L375-379 |
| `GdnNorm` | `ssm_norm.weight` | gguf_plan.cpp L497 |
| `GdnOut` | `ssm_out.weight` | gguf_plan.cpp L466 |
| `MlpGate` / `MlpUp` / `MlpDown` | `ffn_gate.weight` / `ffn_up.weight` / `ffn_down.weight` | qwen4_exp_gguf.py L328-330 |
| `MoeGate` | `ffn_gate_inp.weight`（共享门 `ffn_gate_inp_shexp.weight`） | gguf_plan.cpp L503-506 |
| `MoeExpGateUp` | `ffn_gate_exps.weight`（兄弟 `ffn_up_exps.weight`） | gguf_plan.cpp L526-528 |
| `MoeExpDown` | `ffn_down_exps.weight` | gguf_plan.cpp L528-536 |
| `MoeSharedGate` / `MoeSharedUp` | `ffn_gate_shexp.weight` / `ffn_up_shexp.weight` | gguf_plan.cpp L512-514 |
| `MoeSharedDown` | `ffn_down_shexp.weight` | gguf_plan.cpp L516 |
| `PleRouting` | `ple_key.weight` | gguf_plan.cpp L540-542 |
| `PleDense` | `ple_value.weight` | gguf_plan.cpp L543-544 |
| `PleKeyNorm` | `ple_norm_key.weight` | gguf_plan.cpp L547 |
| `PleValueNorm` | `ple_norm_conv.weight`（兄弟 `ple_norm_query.weight`） | gguf_plan.cpp L548-549 |
| `PleConvW` | `ple_conv1d.weight` | gguf_plan.cpp L553 |

专家张量命名约定：qwen4exp 的 256 个专家存成单个 3D 张量（expert 维），
`expert_tensor_names(p, layer, MoeExpDown|MoeExpGateUp)` 返回 `n_experts` 项
`blk.<L>.<base>#expert=<e>`，加载层按 `#` 拆分后取该专家的行带；Dense adapter 返回空。

注意：头里 `MoeExpGateUp` / `QsaIndexNorm` / `PleValueNorm` 各只给了一个角色但 qwen4exp
实际有两个对应张量（up_exps、k_norm、norm_query）。当前约定是主角色取上表张量，兄弟张量按
固定后缀关系由 model 层解析（`_gate_`↔`_up_`、`q_norm`↔`k_norm`、`norm_conv`↔`norm_query`）。
若要头层显式拆角色，按契约发 `decision_needed`。

### 新增模型 kind 的步骤

1. 在 `include/pt10/arch.hpp` 的 `ModelKind` 里加枚举值（改公共头 → 先发 `decision_needed`）。
2. 在 `src/arch/adapters.hpp/.cpp` 新增一个继承 `ArchAdapter` 的类：实现 `kind()`、
   `build_profile()`、`tensor_name()`、`expert_tensor_names()`、`required_tensors()`。
3. 在 `src/arch/profile_builder.cpp` 的 `build_profile_from` 里按 `general.architecture` 分派
   到该族的键映射（`metadata -> Profile`）。
4. 在 `src/arch/factory.cpp` 的 `create_adapter` 加一行 `case -> make_unique<...>()`。
5. 在 `tests/arch/test_profile.cpp` 用合成 `MetadataSource` 加覆盖用例。
6. `src/model/` 与 `src/kernels/` **不改**：只要能由已有 `LayerKind`/`TensorRole` 描述就复用；
   确实需要新算子时再按契约走 `decision_needed`。

## v0 与 v1 边界

- **v0**：GGUF mmap 直读 + bundle（单文件 / `-of-` 分片 / 目录 / `.gguf-bundle` manifest）；
  CPU 块解码 + GPU 上传；OpenAI + Anthropic HTTP/SSE + `/v1/models` + `/health` + `count_tokens`；
  `Qwen4ExpMoE`/`Qwen4Dense` 由 metadata 切换；4 卡 TP 结构 + 2/4-rank 集合通信与 Engine
  多 rank TP 路径（`tp2`/`tp4`，`pp==1`）；PLE host-RAM n-gram 表；单流 decode；KV 用 F16 +
  可插拔 `KvCodec` 接口。
- **v1**：rk4v4 级 4-bit KV（Lloyd-Max + Hadamard）、CUDA Graph、投机解码（MTP/DFlash2 按域开关）、
  连续批处理、prefix/context 缓存恢复、IQ3_XXS 等重表量化解码。

## 构建体系

- 顶层 `CMakeLists.txt` 只用 `if(EXISTS)` 挂载 `src/<area>/CMakeLists.txt` 与 `tests/<area>/CMakeLists.txt`，
  每个域自己产出静态库 `pt10_<area>`，避免并行开发互改顶层。
- `PT10_AREAS` 按**依赖方向**排序（tensor → gguf → arch → kernels → …）：`target_link_libraries`
  与 `if(TARGET x)` 都要求被引用的目标已定义，所以 `gguf` 必须排在 `arch` 前面（看板 M-74/M-75）。
- `pt10_arch` 调用 `pt10::GgufFile` 的 metadata 接口，因此 `if(TARGET pt10_gguf)` 为真时 PUBLIC
  链接它；`tests/*/gguf_link_stubs.cpp` 只在 `pt10_gguf` 未落盘的部分副本里生效。
- `cmake/Cuda75.cmake` 硬门限制 `CMAKE_CUDA_ARCHITECTURES=75`，其他架构直接 `FATAL_ERROR`。
- 每个头单独编译与全量包含由 `tests/gate/all_headers.cpp` 覆盖，并以两个 CTest 用例注册：
  `gate_headers`（g++ 必跑）与 `gate_headers_nvcc`（`label=cuda`，资源紧张时 `ctest -LE cuda` 跳过）。
- 第三方仅 `third_party/httplib.h`、`third_party/json.hpp`（MIT），通过 INTERFACE target
  `pt10_thirdparty` 暴露；不引入 ggml / llama.cpp / NCCL。

## 资源纪律摘要（远程 WS-DEVGUET）

完整约束见 `docs/CONTRACTS.md` 二·三，摘要如下：

- 编译前 `free -g`：available < 10 GiB 不编译，sleep 60 再看，连续 3 轮不足报协调器。
- 并行度：主机 g++ `-j 8`；含 nvcc `-j 4`；禁止 `-j$(nproc)`。
- 含 nvcc 的构建必须抢 `/public/src/pt10-build.lock`（`mkdir` 原子锁，>20 分钟陈旧可抢占，
  编完 `rmdir`）；纯主机侧构建不抢锁，但不要同时开超过 2 个 `-j 8`。
- 只建自己的 target，只跑自己的 ctest；GPU 测试单卡 ≤ 4 GiB 并记录测试前后 `nvidia-smi`。
- 不把 35B 权重整体读入主机内存；参考源码只取 ≤150 行片段，禁止整读 >200 行文件。
- **增量构建的 ABI 纪律（看板 M-68）**：`sync_remote.py` 不把本地 mtime 带到远程（打包时把所有条目
  mtime 统一成打包时刻，解包再用 `tar -m`）；`remote_build.py` 再加一道「头文件签名」门：
  `include/**` 或 `src/**` 的 `.hpp/.h/.cuh/.inl` 与上次成功构建不一致就 `rm -rf build` 后完整重编；
  configure/build 失败、或 ctest 输出出现 `Subprocess killed` / SIGSEGV / OOM 迹象时，自动清 build
  重跑一次。代价是每次 sync 后重编全部 TU，换取不会混链旧/新结构布局（实测混链会造假失败、
  越界读、Max RSS 24.5 GiB 与 SIGSEGV）。**改过公共头又不放心时，直接加 `--clean-first`。**
- 远程操作统一走 `scripts/sync_remote.py` + `scripts/remote_build.py`（单次 SSH 会话串完
  资源检查 + 抢锁 + configure + 编译 + ctest；banner 失败按 20/40/60 s 退避）。

标准远程验证（w-infra 自己的目标为例）：

```text
python scripts/sync_remote.py --name w-infra
python scripts/remote_build.py --name w-infra \
  --target pt10_test_arch --target pt10_test_gate_headers \
  --target pt10_test_gate_headers_nvcc \
  --ctest-regex "arch_profile|gate_headers" --cuda yes --lock-name w-infra
```
