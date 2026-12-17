# Qwen4 35B-A3B bundle 实况（`docs/BUNDLE-QWEN4.md`）

数据来源：WS-DEVGUET（192.168.71.50）上的真实模型目录
`/public/llm/models/qwen/qwen4-35b-a3b-gguf/`。本文所有数字都是 **本仓库 `GgufFile` / `GgufBundle`
读真实文件得到**（`describe_bundle()` 的原始输出 + `tests/gguf` 断言），不是从文档抄的。
复现命令见文末。

## 1. bundle 形态与 manifest

`Qwen4-35B-A3B-OpenUncensored.gguf-bundle` 是 JSON manifest（`format: gguf-bundle-v1`），
组件路径相对 manifest 所在目录：

| component | 文件（openuncensored/ 下） | 大小 | GGUF 形态 | v0 是否纳进 `GgufBundle` | 说明 |
|---|---|---|---|---|---|
| `text` | `Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf` | 24,719,106,816 B（23.021 GiB） | 单文件 GGUF v3（无 `split.*` 键） | ✅ part[0] / primary | 911 张量，全部主模型权重 + `blk.1.ple_*` 层参数 |
| `ple` | `Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf` | 21,760,487,616 B（20.266 GiB） | GGUF v3，1 张量，自带 `split.count=2 / split.no=1 / split.tensors.count=912` | ✅ part[1] | 唯一张量 `per_layer_token_embd.weight` Q8_0 [128, 160003584]，20.27 GiB；被 gguf-split 当成 text 的第 2 片 |
| `vision` | `Qwen4-35B-A3B-OpenUncensored-vision-FP16.gguf` | 899,283,200 B | clip 模型（`clip.*` 键，`v.blk.*` / `v.patch_embd.*` / `mm.0.*` 张量） | ❌ 不纳 | v0 不做视觉 |
| `draft` | `Qwen4-35B-A3B-OpenUncensored-mtp-Q8_0.gguf` | 2,006,805,984 B | mtp 模型（32 张量，`blk.40.*` + `token_embd.weight` + `output.weight`） | ❌ 不纳 | **与 text 的 `blk.40.*` 同名**（dtype 不同：draft Q8_0 / text Q5_K），混入统一视图会让 `find()` 有歧义；v1 投机解码单独挂 |
| `sidecar` | `Qwen4-35B-A3B-OpenUncensored-sidecar.nids` | 1,656,900,029 B | 非 GGUF | ❌ | 不解析 |

`GgufBundle::open()` 接受四种形态，统一成 `parts()` + `find()` 视图：

1. **单文件** `.gguf`：`parts=[该文件]`。
2. **`-NNNNN-of-MMMMM.gguf` 分片目录/任一分片路径**：按文件名序号排序，第 0 片为 primary（**不读 `split.no`**，
   因为真实 `unsloth-UD-Q4_K_XL/00002-of-00002` 是指向 `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf` 的符号链接，
   它自己的元数据写的是 `split.count=1, split.no=0`）。
   该目录实测：00001-of-00002 = 主模型 911 张量（`split.count=2, split.no=0, split.tensors.count=912`），
   00002-of-00002 = 1 张量 `per_layer_token_embd.weight` **IQ4_NL** [128, 160003584]（11,520,258,048 B）。
3. **普通 gguf 目录**：目录内有 `.gguf-bundle` manifest 时走 manifest；否则取 `-of-` 分片组；再否则全部
   `.gguf` 按文件名排序作为 parts。
4. **`.gguf-bundle` JSON manifest**：`parts() = [text 分片..., ple 分片]`，`primary()` 为 text 首片。

> PLE 给 T-7 的用法：`const TensorInfo* ti = bundle.find("per_layer_token_embd.weight");`
> `ti->part_index` 即 PLE 分片下标，`bundle.parts()[ti->part_index].path()` 得到 PLE 文件路径。
> 该张量 20.27 GiB（Q8_0），**只能 mmap 直读，不能 `decode_to_cpu`**（解成 F32 要 82 GB）。

## 2. metadata 关键键（text 分片，`n_kv=73`）

| 键 | 实测值 | 用途 |
|---|---|---|
| `general.architecture` | `"qwen4exp"` | 选择 arch/profile |
| `general.name` | `"Qwen4 35b A3B Uncensored"` | `/v1/models` 展示 |
| `general.file_type` / `general.quantization_version` | `15` / `2` | 量化档位（UD-Q4_K_XL） |
| `general.license` | `"apache-2.0"` | 许可证 |
| `qwen4exp.block_count` | `41` | `blk.0..blk.40`（40 层 + 1 层 nextn/MTP） |
| `qwen4exp.embedding_length` | `2048` | hidden |
| `qwen4exp.context_length` | `1048576` | 名义上下文 |
| `qwen4exp.attention.head_count` / `head_count_kv` | `16` / `2` | GQA |
| `qwen4exp.attention.key_length` / `value_length` | `256` / `256` | head-dim 256（**shale 的 fattn d128 不能直接用**） |
| `qwen4exp.attention.indexer.{head_count,key_length,top_k}` | `4` / `128` / `2048` | 全注意力层的 indexer（top-k 稀疏注意力） |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `1e-6` | RMSNorm |
| `qwen4exp.attention.recurrent_layers` | `array<bool>[41]` | 每层是否 SSM/GDN（**非全注意力**）；41 项 |
| `qwen4exp.attention.compress_ratios` | `array<int>[41]` | 每层 KV 压缩比 |
| `qwen4exp.full_attention_interval` | `4` | 全注意力层判定：`b % 4 == 3` → blk.3,7,...,39 |
| `qwen4exp.expert_count` / `expert_used_count` | `256` / `8` | MoE 路由（top-8） |
| `qwen4exp.expert_feed_forward_length` | `512` | 单专家中间维 |
| `qwen4exp.expert_shared_feed_forward_length` | `512` | 共享专家中间维（`*_shexp`） |
| `qwen4exp.hyper_connection.{count,low_rank}` | `4` / `256` | hyper-connection（`hc_*` / `output_hc_*`） |
| `qwen4exp.ssm.{conv_kernel,group_count,inner_size,state_size,time_step_rank}` | `4` / `16` / `4096` / `128` / `32` | GDN/SSM 线性注意力 |
| `qwen4exp.embedding_length_per_layer_input` | `128` | PLE 每层输入维（= PLE 表 `dims[0]=128`） |
| `qwen4exp.ple.{ngram_size,heads_per_ngram,conv_kernel,eos_token_id,image_token_id}` | `3` / `8` / `4` / `248044` / `248056` | PLE n-gram 参数 |
| `qwen4exp.ple.layers` | `array<int>[1]` = `[1]` | PLE 参与的层（0-based → `blk.1.ple_*`） |
| `qwen4exp.ple.layer_multipliers` | `array<int>[3]` | PLE 每 n-gram 位乘子 |
| `qwen4exp.ple.head_offsets` / `head_vocab_sizes` | `array<int>[16]` | PLE 16 个 head 的偏移与词表大小（`160003584 = 16 段之和`） |
| `qwen4exp.nextn_predict_layers` | `1` | `blk.40` 为 nextn/MTP 块（`nextn.*` 权重） |
| `qwen4exp.rope.{dimension_count,freq_base,dimension_sections}` | `64` / `1e7` / `array<int>[4]` | RoPE |
| `tokenizer.ggml.model` / `pre` | `"gpt2"` / `"qwen4"` | BPE 预分词器 |
| `tokenizer.ggml.tokens` / `token_type` / `merges` | 248320 / 248320 / 247587 | 词表 / 类型（3=CONTROL）/ BPE merges |
| `tokenizer.ggml.eos_token_id` / `padding_token_id` | `248046` / `248044` | 特殊 token |
| `tokenizer.ggml.add_bos_token` / `aliases` 相关 | `false` | 不加 BOS |
| `tokenizer.chat_template` | Jinja 模板原文（以 `{#- Qwen4 Jinja chat template ...` 开头） | 分词器渲染 |

PLE 分片（`n_kv=3`）只有 `split.count=2`、`split.no=1`、`split.tensors.count=912`，没有 `general.*`。
`unsloth-UD-Q4_K_XL/00002`（engram IQ4_NL 文件）只有 `split.count=1`、`split.no=0`、`split.tensors.count=882`。

## 3. 张量目录结构（每层命名与数量）

text 分片 911 张量；bundle（text + ple）912 张量；总共 43.277 GiB 张量字节。

**每块通用的 14 个张量**（所有 `blk.N.*` 都含，N=0..40）：

```
blk.N.ffn_gate_inp.weight           F32   [2048, 256]          MoE 路由器
blk.N.ffn_gate_inp_shexp.weight     F32   [2048]              共享专家门
blk.N.ffn_gate_exps.weight          Q4_K/Q5_K [2048, 512, 256]  MoE up-proj（256 专家）
blk.N.ffn_up_exps.weight            Q4_K/Q5_K [2048, 512, 256]
blk.N.ffn_down_exps.weight          Q5_K/Q6_K [512, 2048, 256]  MoE down-proj
blk.N.ffn_gate_shexp.weight         Q8_0  [2048, 512]         共享专家
blk.N.ffn_up_shexp.weight           Q8_0  [2048, 512]
blk.N.ffn_down_shexp.weight         Q8_0  [512, 2048]
blk.N.hc_attn_down_inject.weight    Q8_0  [8192, 260]         hyper-connection（attn 侧）
blk.N.hc_attn_norm.weight           F32   [8192]
blk.N.hc_attn_up.weight             Q8_0  [256, 8192]
blk.N.hc_ffn_down_inject.weight     Q8_0  [8192, 260]         hyper-connection（ffn 侧）
blk.N.hc_ffn_norm.weight            F32   [8192]
blk.N.hc_ffn_up.weight              Q8_0  [256, 8192]
```

**SSM/GDN 线性注意力层（21 个张量 = 通用 14 + 7）**：`blk.N` 中 `N % 4 != 3`（blk.0,1,2,4,...,38）：

```
blk.N.attn_qkv_gate.weight          Q8_0  [2048, 12288]
blk.N.ssm_a                         F32   [32]
blk.N.ssm_beta_alpha.weight         Q8_0  [2048, 64]
blk.N.ssm_conv1d.weight             F32   [4, 8192]
blk.N.ssm_dt.bias                   F32   [32]
blk.N.ssm_norm.weight               F32   [128]
blk.N.ssm_out.weight                Q8_0  [4096, 2048]
```

**全注意力层（24 个张量 = 通用 14 + 10）**：`blk.3,7,11,15,19,23,27,31,35,39` 共 10 层（`full_attention_interval=4`）：

```
blk.N.attn_q.weight                 Q8_0  [2048, 8192]
blk.N.attn_k.weight                 Q8_0  [2048, 512]
blk.N.attn_v.weight                 Q8_0  [2048, 512]
blk.N.attn_output.weight            Q8_0  [4096, 2048]
blk.N.attn_q_norm.weight            F32   [256]
blk.N.attn_k_norm.weight            F32   [256]
blk.N.indexer.q_proj.weight         BF16  [2048, 512]   （4 head × 128 = 512）
blk.N.indexer.k_proj.weight         BF16  [2048, 128]
blk.N.indexer.q_norm.weight         F32   [128]
blk.N.indexer.k_norm.weight         F32   [128]
```

**PLE 层参数（6 个，仅 `blk.1`）**：`blk.1` 共 27 张量 = 21 + 6：

```
blk.1.ple_conv1d.weight             F16   [4, 8192]     64 KiB
blk.1.ple_key.weight                BF16  [2048, 8192]  32 MiB
blk.1.ple_value.weight              BF16  [2048, 2048]  8 MiB
blk.1.ple_norm_conv.weight          F32   [8192]
blk.1.ple_norm_key.weight           F32   [8192]
blk.1.ple_norm_query.weight         F32   [8192]
```

**nextn/MTP 块 `blk.40`（30 张量）**：通用 14 + 全注意力 10（含 indexer）+ 6 个 nextn 权重：

```
blk.40.attn_{q,k,v,output}.weight   Q5_K  （注意：blk.40 的 attn 是 Q5_K，不是 Q8_0）
blk.40.attn_{q,k}_norm.weight       F32
blk.40.indexer.{q_proj,k_proj}.weight  BF16；indexer.{q,k}_norm.weight F32
blk.40.nextn.eh_proj.weight         Q5_K  [4096, 2048]
blk.40.nextn.enorm.weight           F32   [2048]
blk.40.nextn.hnorm.weight           F32   [8192]
blk.40.nextn.hc_head_down.weight    Q5_K  [8192, 256]
blk.40.nextn.hc_head_up.weight      Q5_K  [256, 8192]
blk.40.nextn.hc_head_norm.weight    F32   [8192]
```

**全局张量（6 个）**：

```
token_embd.weight                   IQ4_NL [2048, 248320]   286,064,640 B  (part[0])
output.weight                       Q6_K   [2048, 248320]   417,177,600 B  (part[0]，offset = data_offset)
output_hc_down.weight               Q8_0   [8192, 256]      2,228,224 B
output_hc_up.weight                 Q8_0   [256, 8192]      2,228,224 B
output_hc_norm.weight               F32    [8192]           32,768 B
per_layer_token_embd.weight         Q8_0   [128, 160003584] 21,760,487,424 B (part[1]，PLE 组件)
```

## 4. 按 dtype 的字节分布（真实实测）

bundle（912 张量）：

| dtype | 张量数 | n_bytes | GiB | 典型张量 |
|---|---|---|---|---|
| Q8_0 | 413 | 23,621,332,992 | 21.999 | `attn_*`、`ssm_*`、`hc_*`、`*_shexp` + PLE 表（21.76 GB） |
| Q5_K | 65 | 9,447,387,136 | 8.799 | `ffn_down_exps` 0..15、`blk.24..40` 的 exps/nextn |
| Q4_K | 48 | 7,247,757,312 | 6.750 | `ffn_gate_exps`/`ffn_up_exps` 0..23 |
| Q6_K | 25 | 5,702,000,640 | 5.310 | `ffn_down_exps` 16..40、`output.weight` |
| IQ4_NL | 1 | 286,064,640 | 0.266 | `token_embd.weight` |
| F32 | 335 | 93,199,872 | 0.087 | norm / `ffn_gate_inp*` / `ssm_a` / `ssm_dt.bias` |
| BF16 | 24 | 70,778,880 | 0.066 | `ple_key`/`ple_value`、`indexer.{q,k}_proj` |
| F16 | 1 | 65,536 | 0.000 | `blk.1.ple_conv1d.weight` |

text 分片单独（911 张量）：Q8_0 412（1,860,845,568 B）/ Q5_K 65 / Q4_K 48 / Q6_K 25 / IQ4_NL 1 /
F32 335 / BF16 24 / F16 1；合计 24,708,099,584 B，`data_offset(11,007,232) + 合计 = 24,719,106,816 = file_size`
（严格闭合，零重叠）。

各层量化档位（unsloth UD-Q4_K_XL 的混合策略）：

| 层范围 | `ffn_gate_exps` / `ffn_up_exps` | `ffn_down_exps` | `attn_*`（全注意力层） |
|---|---|---|---|
| blk.0–15 | Q4_K | Q5_K | Q8_0（blk.3,7,11,15） |
| blk.16–23 | Q4_K | Q6_K | Q8_0（blk.19,23） |
| blk.24–39 | Q5_K | Q6_K | Q8_0（blk.27,31,35,39） |
| blk.40（nextn） | Q5_K | Q5_K | Q5_K |

## 5. 解码支持矩阵（CPU，`src/gguf/dequant.cpp`）

| DType | ggml type id | 块几何 | 状态 |
|---|---|---|---|
| F32 / F16 / BF16 / I8 / I32 / I64 | 0 / 1 / 30 / 24 / 26 / 27 | 逐元素 | 原样字节（不解码） |
| Q8_0 | 8 | 32 元素 / 34 B | ✅ `decode_block_q8_0`（v = q·d，q=int8） |
| Q4_K | 12 | 256 元素 / 144 B | ✅ `decode_block_q4_k`（d/dmin + 12B 打包 8×(6-bit sc,m)） |
| Q5_K | 13 | 256 元素 / 176 B | ✅ `decode_block_q5_k`（Q4_K + 32B qh 第 5 位，掩码每 64 元素左移 2 位） |
| Q6_K | 14 | 256 元素 / 210 B | ✅ `decode_block_q6_k`（ql[128]+qh[64]+sc[16]+fp16 d 在块尾） |
| IQ4_NL | 20 | 32 元素 / 18 B | ✅ `decode_block_iq4_nl`（非线性 16 值码表） |
| Q4_0 / Q2_K / Q3_K / Q5_0 / Q5_1 / Q8_1 / Q8_K / IQ2_* / IQ3_* / IQ1_* / IQ4_XS 等 | 2/10/11/6/7/9/15/16..22/23/29 | — | ❌ `Error{Unsupported}`（`decode_to_cpu` 抛，`upload` 对未知 dtype 抛） |

对拍证据（`tests/gguf/test_decode.cpp`，全部通过）：

* 手写块级期望值：Q8_0 尺度 ±d、Q4_K/Q5_K 的 `k_scale_min_k4` 8 组 (sc,m) 打包表（手算
  `{42,1,63,0,7,43,15,20}` / `{43,13,47,19,37,57,61,2}`）、Q4_K super-block 分组与 dmin 减法、
  Q5_K 第五位掩码、Q6_K 的 d 在块尾 + 16 个 int8 scale 按 `is+{0,2,4,6}` 取用、IQ4_NL 16 项码表。
* oracle 逐位：`tests/gguf/oracle/dequant_oracle.hpp`（shale `engine/include/strata/artifact/dequant.hpp`
  @ `a8dc9f388181be32e863747226e333b640d8c99a`，MIT 摘录）在 5 种类型 × 200 个固定种子随机块上
  float bit-pattern 全等。
* 真实权重块抽样：从 text 分片按 `file_offset` 只读每类型 3 块（144/176/210/34/18 字节，不整读权重）
  与 oracle 逐位一致；小张量全量 `decode_to_cpu`（`blk.0.ssm_beta_alpha.weight` Q8_0 → F32 512 KiB）
  与手工 `int8(qs)*d` 一致。

## 6. 预期张量清单与缺失清单

`describe_bundle()` 的预期清单是**由 metadata 规则推导**的（`block_count=41`、`full_attention_interval=4`、
`nextn_predict_layers=1`、`expert_count=256`、`shared_ff=512`、`hyper_connection.count=4`、
`indexer.head_count=4`），不是从真实文件抄的名单：

* 每个 `blk.N`（N=0..40）：通用 14 个；`N % 4 != 3` 且非 nextn 层加 SSM 7 个；`N % 4 == 3` 或 nextn 层加
  全注意力 10 个（含 indexer 4 个）；`N=40`（nextn）加 `nextn.*` 6 个。
* 全局 5 个（`token_embd.weight`、`output.weight`、`output_hc_{down,up,norm}.weight`）+ 1 个 PLE 表
  `per_layer_token_embd.weight`。
* 合计 expected = **906**（不含 6 个 `blk.1.ple_*` 层参数——它们的层号由 `qwen4exp.ple.layers` 指定，
  不在通用规则里，`describe_bundle` 归为 "extra/unclassified" 时显式排除并单独打印）。

实测结果：

| bundle | expected | present | missing | extra |
|---|---|---|---|---|
| manifest bundle（text + ple） | 906 | 906 | **0** | 0 |
| unsloth-UD-Q4_K_XL 分片（00001 + 00002） | 906 | 906 | **0** | 0 |
| text 单文件（无 PLE 组件） | 906 | 905 | **1：`per_layer_token_embd.weight`** | 0 |

**预期缺失张量清单**：

* 完整 bundle / `-of-` 分片：**空**（0 个缺失）。
* 只打开 text 分片：`per_layer_token_embd.weight`（Q8_0，128×160003584，在 `ple` 组件里）。
* 不要为 `blk.40.*` 追加 draft/mtp 同名张量：`blk.40` 的 30 个张量在 text 里已经完整（Q5_K），
  draft 组件（`*-mtp-Q8_0.gguf`，Q8_0 版 `blk.40`）是 v1 投机解码才用，v0 明确不纳。

## 7. 复现命令（WS-DEVGUET，真实数据）

```bash
# 测试（含真实 bundle 断言；文件缺失时 SKIP）
cd /public/src/pt10-w-loader/build
./tests/tensor/pt10_test_tensor
./tests/gguf/pt10_test_gguf
ctest --test-dir . -R "^(tensor|gguf)$" --output-on-failure

# 报告生成（describe_bundle，等价的临时 dump 工具）
g++ -std=c++17 -O2 -Iinclude -Isrc/gguf wl_dump.cpp \
    build/src/gguf/libpt10_gguf.a build/src/tensor/libpt10_tensor.a \
    -L/usr/local/cuda/lib64 -lcudart -o wl_dump
./wl_dump /public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle
```

## 8. 覆盖边界与未验项

* **已验**：text/ple 的 header/metadata/目录（`data_offset + Σn_bytes == file_size`，区间无重叠）、
  四种 bundle 形态（合成小文件 + 真实 manifest/分片/目录）、F16/F32/BF16 原样、Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL
  块解码逐位对拍与真实块抽样、不支持量化报 `Error{Unsupported}`、`describe_bundle` 期望/缺失清单。
* **未验（CUDA 侧）**：按协调器 GPU 分配，w-loader 不占 GPU——`GgufFile::upload()` 与 `load_layer()`
  （解码/直传后 `cudaMemcpy` 到 `DeviceArena`）**没有在 GPU 上运行过**，只做过主机侧编译链接。
  `upload()` 的语义是「直传 GGUF 原生块字节」（量化张量保持 `Layout::BlockPacked`、原 dtype；
  非量化 `RowMajor`），供 `src/kernels` 的 `gemv_quant/mmuq` 按 dtype 直读；整层加载的显存预算未实测。
* **未验**：`unsloth-UD-Q8_K_XL/` 两分片（另一个量化档）未在测试里断言；`unsloth-UD-Q4_K_XL` 的
  第 2 片为符号链接且元数据自相矛盾（`split.count=1`）场景只按文件名顺序处理，未做 `split.tensors.count`
  一致性校验（仅供参考，不强制）。
* **未验**：`tokenizer.ggml.scores`/`eot_token_ids` 等可选键在真实文件里不存在，走空/回落路径只在合成 GGUF 测过。
