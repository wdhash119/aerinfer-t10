# tests/integration/golden/

`qwen4_bundle_golden.txt` 是 **Phase 1 集成黄金门**（真实 bundle → `GgufBundle` → `arch::profile_from_gguf` → 单张量 `decode_to_cpu` → 独立 oracle 逐位对拍）的快照。
它由 `tests/integration/test_pipeline.cpp` 自动生成，**请勿手改**。

## 它钉住了什么

| 组 | 内容 |
|---|---|
| `meta.*` | `arch::profile_from_gguf(真实 text 分片)` 的全部结构事实（40 层 / 1 MTP / hidden 2048 / vocab 248320 / ctx 1048576 / heads 16 / kv 2 / head_dim 256 / qsa=1 / 256 专家 top-8 / shared 1 / PLE 1 层 ngram=3 conv=4 eos=248044 / 30 LinearAttn + 10 FullAttn 等） |
| `bundle.*` | manifest 两分片（text + ple）视图：primary 文件名、张量总数 912、PLE 表 `per_layer_token_embd.weight` Q8_0 `128x160003584` 位于 part 1（`…-ple-Q8_0.gguf`） |
| `arch.adapter.*` | `create_adapter(Qwen4ExpMoE)` 的 `required_tensors` 639 条全部在 bundle 中命中（missing=0），列表哈希 |
| `arch.role.*` | 全局 / FullAttn(layer 3) / GDN(layer 0) / PLE(layer 1) 的 `TensorRole → GGUF 张量名` 映射及各名字在 bundle 中存在 |
| `tensor[<name>].*` | 9 个真实张量的单张量解码黄金：dtype、shape、nelem、raw_bytes、解码后 dtype/字节数、`hash_fnv1a64`、`first4_f32_hex`、`oracle=bit_exact` |

9 个张量覆盖真实 text 分片里所有可解 dtype：

| 张量 | dtype | 元素数 |
|---|---|---|
| `blk.0.ssm_beta_alpha.weight` | Q8_0 | 131,072 |
| `blk.0.ffn_down_shexp.weight` | Q8_0 | 1,048,576 |
| `blk.40.attn_k.weight` | Q5_K | 1,048,576 |
| `blk.1.ple_conv1d.weight` | F16 | 32,768 |
| `blk.0.ffn_gate_inp.weight` | F32 | 524,288 |
| `blk.3.indexer.k_proj.weight` | BF16 | 262,144 |
| `blk.0.ffn_gate_exps.weight` | Q4_K | 268,435,456 |
| `blk.16.ffn_down_exps.weight` | Q6_K | 268,435,456 |
| `token_embd.weight` | IQ4_NL | 508,559,360 |

> 真实 text 分片里 Q4_K/Q6_K 只出现在 268M 元素的专家张量上，IQ4_NL 只有 `token_embd.weight`。
> 公共头没有「只解前若干行」的 API，因此这三项走 `GgufBundle::decode_to_cpu` 整张量解码
> （峰值 RSS ≈ 2.55 GiB，单张量顺序释放，不整读 35B 权重）。

## 口径（防循环论证）

- **oracle**：`tests/integration/oracle/shale_dequant_oracle.hpp`，摘录自 shale
  `engine/include/strata/artifact/dequant.hpp` @ `a8dc9f388181be32e863747226e333b640d8c99a`（MIT；
  上游标注转录自 ggml-quants.c @ 3cf03257）。与 `src/gguf` 不共享任何代码/符号。
  本地摘录文件 sha256 `c8594282cdfe68119a7cf1c4aa3ae67b6d3ac0196acf59b602a7db3e16562402`
  （上游原文件 sha256 `084ee6d3cb5056cca5dce6a6c40b9047d01f2560b033afb35eb56c64985a69f1`）。
- **逐位对拍**：oracle 直接从分片文件的 `TensorInfo.file_offset` 按块读原始字节解码，
  与 `src/gguf` 的 `GgufBundle::decode_to_cpu` 输出用 `memcmp` 逐位比较（量化→F32 bit pattern；
  F16/BF16/F32 原样字节）。
- **哈希来源**：`hash_fnv1a64` 只由 **oracle 输出**计算（64-bit FNV-1a，offset 14695981039346656037、
  prime 1099511628211，逐字节作用于 canonical F32 小端字节流；F16/BF16 经 oracle 转 F32，F32 原样），
  不取自 `src/gguf` 的输出；`src/gguf` 的结果只用于逐位比较与 `oracle=bit_exact`。

## 生成命令与条件（2026-12-17）

远程主机 WS-DEVGUET（192.168.71.50），远程副本 `/public/src/pt10-w-integrate`，g++ 14.2 / nvcc 13.4，
Release 构建，`-DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON`。

```text
# 1) 同步（本地 Windows）
python scripts/sync_remote.py --name w-integrate
# 2) 编译（含 pt10_tensor/device.cu 的 nvcc，抢锁，-j 4）
python scripts/remote_build.py --name w-integrate --target pt10_test_integration \
    --cuda yes --lock-name w-integrate
# 3) 生成黄金（主机侧，不用 GPU）
PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
  ./build/tests/integration/pt10_test_integration --write-golden
# 4) 校验（与黄金逐键比对）
ctest --test-dir build -R '^integration_pipeline$' --output-on-failure
```

生成时的资源/负载条件：`free -g` available=30 GiB；ninfer-serve 已停止；四卡空闲
（`nvidia-smi`：GPU0 161 MiB、其余 0 MiB；本测试**不使用 GPU**）。
`--write-golden` 实测：wall 8.80 s，User 7.82 s，Sys 0.92 s，Max RSS 2,677,316 KB（≈2.55 GiB），swap 0。
校验模式：`pt10_test_integration: OK checks=101 failures=0 tensors=9 golden_keys=180`，ctest 8.37 s。

## 复现与重生成

- **校验**（默认模式）：需要真实 bundle 存在。`PT10_QWEN4_MANIFEST` 未设置时回落到上面的默认 manifest 路径；
  manifest 不存在（或打开时报告文件缺失）→ 打印 `SKIP`、退出码 **77**，CTest 记为 Skipped（`SKIP_RETURN_CODE 77`），**不会 FAIL**。
- **重生成**：`PT10_INTEGRATION_GOLDEN_FILE=<tmp>` 可以只写临时文件做对比；确认差异合理且 oracle 对拍
  全部 `bit_exact` 后，用 `--write-golden` 覆盖本目录文件，并把新文件一起提交。
- 如果换了真实模型/bundle（metadata 或权重版本不同），`meta.*`/`tensor[*]` 会不匹配：先确认是预期升级，
  再 `--write-golden` 重生成，并在提交说明里写清新 bundle 路径与日期。
