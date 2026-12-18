# src/kernels 移植与标定记录（w-kernel / T-3；w-kernel2 / T-15 补缺）

测量时间：2026-12-17 14:03 CST（w-kernel T-3 更新运行，落入 `probe-t10-2026-12-17.json`）与
2026-12-17 14:07 CST（w-kernel2 T-15 复跑，落入 `probe-t10-2026-12-17-iq4nl.json`）；
主机：WS-DEVGUET（Tesla T10，sm_75，56 SM，CUDA 13.4 工具链，`CUDA_VISIBLE_DEVICES=0`）。
ptxas 每内核 stack/register 数字在 2026-12-17 16:42 CST 由 w-kernel2（T-4 许可证拆分）用
`remote_build.py --clean-first --cuda yes --jobs 4 --lock-name w-kernel2` 全新重编重新实测（见 §2）。
GPU 负载条件：
- T-3 文件（14:03）：`gpu_memory_used_before/after` = `0, 135 MiB; 1, 231 MiB; 2, 363 MiB; 3, 0 MiB`（GPU1/2 有其他 worker 占用）；
- T-15 复跑（14:07）：`gpu_memory_used_before/after` = `0, 135 MiB; 1, 0 MiB; 2, 0 MiB; 3, 0 MiB`；
- T-4 复跑（16:52，仅作为拆分后的可运行性验证，JSON 未入库，只在远程
  `/tmp/pt10_probe_wkernel2.json`，md5 6a62cac7d2661daf41d6271833563cb6）：`gpu_memory_used_before/after`
  = `0, 135 MiB; 1, 0 MiB; 2, 0 MiB; 3, 0 MiB`（四卡全空），peak 383.99 / best 384.71；
三次运行 `cudaMemGetInfo` free 前后同为 16,562,913,280 B；构建时 `free -g` available=30 GiB。

## 1. 文件与许可证 / provenance

| 文件 | SPDX | provenance / 说明 |
|---|---|---|
| `src/kernels/block_decode.hpp` | Apache-2.0 | 自写：GGUF 块布局与 CPU/GPU 共用解码公式（Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_1/IQ4_NL）；IQ4_NL 为 T-15 补入（码表 `kvalues_iq4nl` 与 `src/gguf/dequant.cpp` 一致，16 个值逐值相同；公式低 16 元素取低 nibble、高 16 元素取高 nibble）；M3-2 起 `iq4nl_value()` 改为 4 个 32-bit 立即数寄存器合成（0 stack，逐值相同，见 §7） |
| `src/kernels/gpu_ops.{hpp,cu}` | Apache-2.0 | 自写：非 GEMV 设备算子；M3-2 additive 追加小/融合算子（add/mul/axpy/add_scaled_dev/scale_dev/weighted_sum/silu_mul/bias_add/deinterleave_qgate/expand_heads/bf16_to_f32/f16_to_f32/gather_rows，异步、显式 `__fmul_rn`/`__fadd_rn`）；M7-1（T-28）重写 `full_attn_kernel` 为单遍在线 softmax + warp 并行点积（旧实现改名 `full_attn_generic_kernel` 保留为回退，见 §8） |
| `src/tools/probe-t10-2026-12-18-kernel-{baseline,optimized}.json` | - | M3-2 同会话 A/B 对照（旧二进制 `/public/src/pt10-w-kernel2/build/src/tools/pt10-probe` 3 轮 vs 新构建 3 轮，--iters 20；日志在远程 `/public/src/pt10-kernel/logs/`） |
| `src/kernels/dot_gemv.cu` | Apache-2.0 | 自写：dot_f32 / gemv_f32 / gemv_quant（6 种量化：Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/**IQ4_NL**）/ dequant_row（同 6 种）。M3-2 吞吐重构（见 §7）：每 lane 每次迭代 8 元素 + float4 激活 + 4B 权重字 + 8 累加器；配方参考 ninfer-t10 `ggml_bridge_vec.cuh`（Apache-2.0）与 llama.cpp ggml-cuda vec_dot 设计，未复制代码行 |
| `src/kernels/mmq_gemv.cu` | Apache-2.0 | 自写（照配方重写）：Q8_1 激活量化 + mmvq；M3-2 起 6 种 dtype 全走 dp4a 整数点积 + 寄存器权重字（Q4_K/Q5_K min 项用 `dp4a(0x01010101, x)` 求整数和；Q6_K 无 min 项）；8/4 lane 块组映射（见 §7） |
| `src/kernels/device_cuda.cu` | Apache-2.0 | 自写：标定用流式只读带宽内核 |
| `src/kernels/kernels.hpp` | Apache-2.0 | 自写伞头：本域内核声明（`gemv_quant`/`dequant_row` 的 dtype 集含 IQ4_NL）；原先内嵌的 KvQ8 / Likeliest 已于 T-4 拆到 `shale_types.hpp`，本文件只 `#include` 它，消费者无需改 include |
| `src/kernels/shale_types.hpp` | MIT | provenance: shale (VecSzn / PolyStrata) `engine/include/strata/poly/kernels.hpp` @ a8dc9f388181be32e863747226e333b640d8c99a；只装 Kvq8 → KvQ8 与 Likeliest 两结构，从 `kernels.hpp` **机械搬运**（字段/类型/默认值/语义零改动，T-4 拆分的理由是让 SPDX 与实际来源一致：伞头是自写的 Apache-2.0，不该携带 MIT 段落） |
| `src/kernels/fdec_int8tc_sm75.{hpp,cu}` | MIT | provenance: shale (VecSzn / PolyStrata) `engine/src/poly/fdec_int8tc_sm75.{cu,hpp}` @ a8dc9f388181be32e863747226e333b640d8c99a；1 处语义修正：1tile kernel Phase 3 `l_loc` 归约 full-mask `__shfl_xor_sync` → `__activemask()`（修复 nq<8 / 空行分支导致的分歧死锁，见 .cu 行内注释）；`fdec_int8tc_sm75.cu:12` 定义 `STRATA_Q81_FASTMATH_DIV 1`（见 §6 fast-math 例外） |
| `src/kernels/q8_1_finite.hpp` | MIT | provenance: shale `engine/include/strata/kernels/q8_1_finite.hpp` @ a8dc9f3；仅修正尾部 namespace 注释名（`strata::kernels` → `pt10::kernels`） |
| `src/kernels/fattn_q8_sm75.{hpp,cu}` | MIT | provenance: shale `engine/src/poly/fattn_q8_sm75.{cu,hpp}` @ a8dc9f3；**仅移植 head-dim 128 稠密路径**（FattnDenseParams/helpers/Kernel A/launch）；d256 不在本文件；QSA 稀疏路径未移植（返回 false） |
| `src/kernels/fattn_q8_d256.cu` | Apache-2.0 | **自写照配方重写**：head-dim 256 Q8_0 FlashAttention（int8 Q 量化 + dp4a QK + fp32 PV + 8-warp 在线 softmax 合并），未复用 shale 代码行 |
| `src/kernels/lmhead_prune_sm75.{hpp,cu}` | MIT | provenance: shale `engine/src/kernels/cuda/lmhead_prune_sm75.cu`（+ `engine/include/strata/kernels/lmhead_prune_sm75.hpp`、`dense_soa_sm75.hpp` 的 Q6KSoATile32 定义）@ a8dc9f3；适配 namespace/返回 bool；is_soa 保留但 v0 未启用 |
| `src/kernels/probe_support.hpp`, `src/tools/pt10-probe.cu` | Apache-2.0 | 自写：GB/s 标定工具（cudaEvent 实测，JSON 输出；`peak_best_gbps` 注释已修正为「3 轮 × 10 iters 取最小 ms」，与代码 `std::min` 一致） |
| `tests/kernels/test_kernels.cu` | Apache-2.0 | 自写：CPU 参考对拍（解码逐位 + 独立锚点 / GEMV / MMQ / F16 误差分布 / fdec / fattn / lmhead） |
| `tests/kernels/oracle/kquant_oracle.py` | Apache-2.0 | **独立锚点生成器**（T-15）：纯 Python/numpy 重写 Q4_K/Q5_K/Q6_K/IQ4_NL 反量化，公式 provenance = llama.cpp @ d3178706 `ggml-common.h` + `ggml-quants.c`；块布局与反量化公式**不引用/不查看 `block_decode.hpp`**。写实（T-3 的 M2）：唯一非独立步骤是 `half_to_f32`（本文件 :53-79），它与 `block_decode.hpp:90-119` 的 `pt10_half_to_float`（CPU 位运算分支 :94-117，不含 `#else` / `#endif`）是同一个 IEEE-754 binary16→binary32 标准位算法、逐行同构（同一个 `while ((m & 0x400) == 0)` 规范化循环 + 113 / 0x3FF / <<13）；两边各写各的、不是从对方复制，但这一步**不能当成对 block_decode 的交叉验证**（锚点的判别力在块布局 / scale / IQ4_NL 码表）。未复制上游 MIT 源代码行（无 C 行、宏、模板搬运），故按本项目 Apache-2.0 发布 |
| `tests/kernels/oracle/anchor_vectors.hpp` | Apache-2.0 | 由上述脚本生成的 23 个锚点向量（块字节 + 期望 IEEE-754 binary32 位型），嵌入测试逐位对拍；头注已写实上述许可依据与独立性口径（T-4 重新生成，23 向量与全部期望位型逐字节未变） |
| `src/tools/probe-t10-2026-12-17.json` | - | T-3 更新实测 JSON 原文（25 行，含 IQ4_NL；peak 384.505754 / best 384.747337 GB/s；共享树中确认存在，4440 B） |
| `src/tools/probe-t10-2026-12-17-iq4nl.json` | - | T-15 独立复跑 JSON 原文（25 行；peak 384.600927 / best 384.886807 GB/s；md5 75dd51fb937cdc383abd192f8826b6e3） |

## 2. sm_75 编译与测试命令

远程副本 `/public/src/pt10-w-kernel2`（由 `scripts/sync_remote.py --name w-kernel2` 上传；含 nvcc 的构建走构建锁 `--lock-name w-kernel2`、`-j 4`）：

```bash
# 本地
python scripts/sync_remote.py --name w-kernel2
python scripts/remote_build.py --name w-kernel2 \
  --target pt10_test_kernels --target pt10-probe --cuda yes --lock-name w-kernel2

# 远程（单会话，GPU 只用 GPU0）
CUDA_VISIBLE_DEVICES=0 ./build/tests/kernels/pt10_test_kernels
CUDA_VISIBLE_DEVICES=0 ./build/src/tools/pt10-probe --iters 20 --out /tmp/pt10_probe_iq4nl.json
```

（T-3 的 `bash /public/src/pt10-w-kernel/build_kernel.sh` 等价于
`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON` +
`cmake --build build --target pt10_kernels pt10_test_kernels pt10-probe -j 4` + 上面两条运行命令。）

结果：sm_75 编译通过（无 PTX 错误）。T-4 于 16:42 CST 的 clean 重编（`--clean-first`、`-j 4`、
锁 `w-kernel2`、available=30 GiB）共 100 个 entry function，**spill stores/loads 全为 0**；
非零栈帧只出现在下面 4 组实例上（逐实例从构建日志的 ptxas 输出实测，不是引用旧值）：

- `dequant_row_kernel<Q4_K/Q5_K/Q6_K>`（test 辅助）：**1024 B** stack frame，regs 72 / 102 / 70；
- `dequant_row_kernel<IQ4_NL>`：**16 B** stack frame，regs 63；
- `gemv_quant_kernel<IQ4_NL>`：**16 B** stack frame，regs 46；
- `mmvq_kernel<IQ4_NL, M>`（M=1..8 全部）：**16 B** stack frame，regs 50–64（M=1 为 50）；
  其余 5 种 dtype 的 mmvq 全部 0 stack。热路径（gemv/mmvq/fdec/fattn/lmhead/quantize）无 spill。

寄存器范围：fdec 43–140，fattn_d256 64，fattn_d128 182–194，lmhead 12–60，gemv 32–102，mmvq 33–64（以上
区间与 T-4 实测逐项一致）。IQ4_NL 三处 16 B 栈帧的机理都是 `iq4nl_value()` 的局部 `tab[16]` 码表
落到本地内存。**旧版本文在 §2 与 §4.3 两处都把 `gemv_quant_kernel<IQ4_NL>` 写成「0 stack / 50 regs」，
stack 与 regs 两个数字都不对**（T-3 与 T-4 两次独立 clean 构建均为 16 B / 46 regs）；旧值更像是抄到了
`gemv_quant_kernel<Q4_K>`（实测 0 stack / 50 regs）这一实例上——此为推测，已按实测改正。
唯一编译警告：`fattn_q8_sm75.cu` 的 `ldmatrix_x2_b16` 未引用（T-3 既有，不影响构建）。

M7-1（T-28）新增 `full_attn_fast_kernel<VEC, FULL>` 四个实例（16:51 构建 ptxas 实测）：`<1,true>`（hd=128）
42 regs / 16512 B smem、`<1,false>` 40 regs / 16512 B、`<2,true>`（hd=256）48 regs / 16512 B、
`<2,false>` 47 regs / 16512 B，四个实例 **0 stack / 0 spill**；smem 恒为 16512 B
（16 warp × 256 float 的合并槽 16,384 B + `sh_m`/`sh_l` 128 B）。旧核只改名为
`full_attn_generic_kernel`（body 未变），作为通用回退路径。

## 3. CPU 对拍结果（`pt10_test_kernels`，PASS 0 failures）

### 3.1 块量化解码

- `dequant_row`（GPU）vs `dequant_block`（CPU）：Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/**IQ4_NL** 各 16 块，
  **逐位一致，mismatch=0**（输出行：`Q8_0/Q4_0/IQ4_NL blocks=16 elems=512 bitwise_mismatch=0`，
  `Q4_K/Q5_K/Q6_K blocks=16 elems=4096 bitwise_mismatch=0`）。
- 手写期望值（防同源自证）：Q8_0、Q4_0，以及 T-15 新增 **IQ4_NL**（d=1.0, `qs[0]=0x10` →
  `y[0]=-127`（kvalues[0]）、`y[16]=-104`（kvalues[1]）、`y[1]=-127`）全部通过。
- **独立锚点（T-15 补 K-quant 非自证）**：`tests/kernels/oracle/kquant_oracle.py` 用独立 Python/numpy
  实现（来源 llama.cpp @ d3178706 `ggml-common.h` + `ggml-quants.c`，不引用 `block_decode.hpp`）生成
  `oracle/anchor_vectors.hpp`：Q4_K/Q5_K/Q6_K 各 6 例 + IQ4_NL 5 例 = **23 向量 / 4,768 元素**，
  硬例覆盖：全 0、全 0xFF（payload + 全 0xFF scales）、subnormal half（0x0001）、最大有限 half（0x7BFF）、
  scales 高位（bit6..7）全 1（含 Q6_K int8 scale 端点 0x80/0x7F）、以及固定 xorshift 小值随机块。
  GPU `dequant_row` 与 CPU `dequant_block` 对嵌入期望位型均 **gpu_mismatch=0 / cpu_mismatch=0**
  （测试输出：`anchors=23 total_elems=4768 gpu_mismatch=0 cpu_mismatch=0`）。
  期望值还自然覆盖 −0.0 位型（Q6_K zero 与 IQ4_NL zero：d=+0 × 负值 = −0.0）。

### 3.2 GEMV / MMQ / 注意力误差

- `dot_f32` n=4096：rel=1.038e-07；`gemv_f32` 16×512：max_rel=7.715e-07。
- `gemv_quant`（16×512，rel / norm_rel 最大值，6 种 dtype 全过 norm_rel ≤1e-4 门）：
  Q8_0 7.11e-07 / 1.69e-08；Q4_0 1.00e-05 / 2.18e-08；Q4_K 2.15e-06 / 1.86e-08；
  Q5_K 1.40e-05 / 1.11e-08；Q6_K 5.26e-07 / 1.49e-08；**IQ4_NL 5.73e-07 / 1.86e-08**。
- `mmvq` m=1..4 × 6 种 dtype：Q8_1 `qs` 逐位一致（mismatch=0），d/s half 舍入误差 <2e-3；
  6 种 dtype（含 IQ4_NL）全部通过 5e-3 门，实测 norm_rel 均在 3e-8 以下（逐条输出见测试日志）。
  注意该门口径见 §4.4。
- **F16 计算路径误差分布**（权重 round-to-f16，64 行 × 1024 列，norm_rel = |y-y_ref| / Σ|w·x|）：
  rel: mean 5.727e-04, p50 1.979e-04, p95 1.634e-03, max 1.170e-02（单行抵消导致）；
  norm_rel: mean 5.735e-06, p50 4.698e-06, p95 1.190e-05, max 2.083e-05；分桶 <1e-4: 64/64；
  门槛用 norm_rel ≤ 1e-2 断言（实测 max 2.08e-05）。
- `fdec_int8tc_sm75` vs CPU 参考：d256 G=2 n=4 pos=8 causal rel_l2=2.216e-03；d128 rel_l2=2.124e-03；
  d256 whole rel_l2=2.382e-03。
- `fattn_q8` vs CPU 参考：d256 重写 causal n=4 rel_l2=1.250e-03（whole 1.628e-03）、G=4 n=20 1.711e-03；
  d128 shale 移植 n=20 rel_l2=1.851e-04；d64 返回 false（Unsupported）。
- `lmhead_prune_sm75`：n_out=64, n_in=2048，T=1/4 全部 argmax token 与 CPU 精确点积一致（5/5 match）。
- `gpu_full_attn`（M7-1 重写后，见 §8）：tiny 2/1/8/3 既有 1e-6 纯相对门 out 7.442e-7 / gated 7.280e-7 /
  masked 4.283e-7（n_pos<=8 走通用回退核）；真实几何 16/2/256 n_pos=512 双判据 rel max 5.980e-4 /
  abs max 1.192e-7（与重写前同一门，未改）；新增 `test_full_attn_variants` 14 组几何/遮罩
  （VEC1/2 × FULL true/false、GQA、partial mask、all-masked、hd%4 fallback、未对齐 q、n_pos<=8）
  最坏 ratio ≤0.067（判据 `|gpu-cpu| <= 1e-6 + 1e-4*|cpu|`），max_abs ≤1.49e-7；
  全遮罩回退 vs 稠密逐位 `out max|d|=0.000e+00 y max|d|=0.000e+00`。

## 4. pt10-probe 实测与读数口径

两份 JSON 均在共享树（每份内部 25 行与自身一致，引用时务必带文件名，勿混编）：
- `src/tools/probe-t10-2026-12-17.json`：w-kernel T-3 更新运行（25 行，含 IQ4_NL；peak=384.505754，
  best=384.747337 GB/s；GPU before/after `0, 135 MiB; 1, 231 MiB; 2, 363 MiB; 3, 0 MiB`）。
- `src/tools/probe-t10-2026-12-17-iq4nl.json`：w-kernel2 T-15 复跑（25 行，含 IQ4_NL；peak=384.600927，
  best-of-3=384.886807 GB/s；GPU before/after `0, 135 MiB; 1, 0 MiB; 2, 0 MiB; 3, 0 MiB`，free 字节数不变）。

下表逐行对应 **`src/tools/probe-t10-2026-12-17-iq4nl.json`**（14:07 复跑，四卡除 GPU0 上下文 135 MiB 外全空）；
pct 为占实测峰值（mean-of-5）；pct_375 为占契约参考 375 GB/s。

| kernel | dtype | ms | GB/s | %peak | %375 |
|---|---|---|---|---|---|
| dot_f32 (单 block，n=4M) | - | 2.1081 | 15.92 | 4.14 | 4.24 |
| gemv_f32 4096×4096 | F32 | 0.1771 | 379.04 | 98.55 | 101.08 |
| gemv_quant 8192×4096 | Q8_0 | 0.1952 | 182.67 | 47.50 | 48.71 |
| gemv_quant | Q4_0 | 0.1884 | 100.16 | 26.04 | 26.71 |
| gemv_quant | Q4_K | 0.1653 | 114.17 | 29.68 | 30.44 |
| gemv_quant | Q5_K | 0.1727 | 133.59 | 34.74 | 35.63 |
| gemv_quant | Q6_K | 0.1482 | 185.70 | 48.28 | 49.52 |
| gemv_quant | IQ4_NL | 0.4002 | 47.17 | 12.26 | 12.58 |
| mmvq_m1 | Q8_0 | 0.1395 | 255.59 | 66.45 | 68.16 |
| mmvq_m1 | Q4_0 | 0.1104 | 170.91 | 44.44 | 45.58 |
| mmvq_m1 | Q4_K | 0.1614 | 116.91 | 30.40 | 31.18 |
| mmvq_m1 | Q5_K | 0.1668 | 138.29 | 35.96 | 36.88 |
| mmvq_m1 | Q6_K | 0.1535 | 179.34 | 46.63 | 47.83 |
| mmvq_m1 | IQ4_NL | 0.3444 | 54.81 | 14.25 | 14.62 |
| mmvq_m4 | Q8_0 | 0.1880 | 189.69 | 49.32 | 50.58 |
| mmvq_m4 | Q4_0 | 0.1686 | 111.94 | 29.11 | 29.85 |
| mmvq_m4 | Q4_K | 0.3966 | 47.59 | 12.37 | 12.69 |
| mmvq_m4 | Q5_K | 0.4038 | 57.13 | 14.85 | 15.24 |
| mmvq_m4 | Q6_K | 0.3880 | 70.94 | 18.45 | 18.92 |
| mmvq_m4 | IQ4_NL | 0.5847 | 32.28 | 8.39 | 8.61 |
| fdec_int8tc_d256_m4 (n=4,pos=4096,G=4) | Q8_0 | 0.2706 | 65.93 | 17.14 | 17.58 |
| fdec_int8tc_d256_m1 (n=1,pos=4096,G=4) | Q8_0 | 0.1558 | 114.47 | 29.76 | 30.53 |
| fattn_q8_d256_rewrite (n=32,pos=2048,G=4) | Q8_0 | 1.9931 | 4.54 | 1.18 | 1.21 |
| fattn_q8_d128_port (n=32,pos=2048,G=4) | Q8_0 | 0.2338 | 19.36 | 5.03 | 5.16 |
| lmhead_prune_T1 (V=248320, n_in=2048) | Q6_K | 3.1158 | 73.96 | 19.23 | 19.72 |

（另一份 `probe-t10-2026-12-17.json` 的对应值：peak 384.505754/best 384.747337；Q8_0 gemv 182.36、
Q4_0 108.44、Q4_K 129.18、Q5_K 151.30、Q6_K 211.04、IQ4_NL 45.76；mmvq_m1 Q8_0 246.04；fdec m4/m1、
fattn d256/d128、lmhead 与本表接近。两次运行间同一内核可波动约 10–30%（如 Q4_K gemv 129→114、
fdec m1 差异更大），引用时注明来源 JSON 文件；不能把两次的值拼进同一张表。特别注意：旧版
`STATUS.md` 曾混入更早一次（无 IQ4_NL）的 182/186/114/134/100 GB/s，已作废，应以本表或其 JSON 为准。）

（T-4 于 16:52 在 GPU 全空条件下又复跑一次（peak 383.99 / best 384.71；gemv_quant
Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL = 184.20/101.67/115.68/135.58/188.36/40.47；mmvq_m1 Q8_0 231.52、
IQ4_NL 37.74），JSON 未入库。同一批内核第三次读数的波动幅度（mmvq_m1 Q8_0 231.52 vs 246.04 vs 255.59）
再次说明：**任何单个 GB/s 读数都不足以支撑结论，`STATUS.md` 引用的数字必须能对应到具体 JSON 文件**。）

### 4.1 测法口径（peak 与计时）

- 峰值带宽内核 `run_read_bw_kernel`（`device_cuda.cu`）：**256 MiB 连续 buffer、`float4` + `__ldg`、
  512 blocks × 256 threads 的 grid-stride 只读循环**；`cudaEvent` 计时；**1 次不计时预热 + 5 次取均值**
  = `peak_read_gbps`（384.60 GB/s）；随后另跑 **3 轮 × 10 iters 取最小 ms**（最大 GB/s）= `peak_read_gbps_best`
  （384.89 GB/s）。JSON 的 `pct_of_measured_peak` 一律用 mean-of-5 的 384.60 作分母；`pct_of_375` 用契约参考值 375.0。
- `gemv_f32` 的 379.04 GB/s 对应的权重是 4096×4096×4 B = **67.1 MB ≫ T10 的 4 MiB L2**，确在 DRAM 流式读，
  不是 L2 命中造成的虚高；分子只计权重字节（不含 x/y）。
- **384 GB/s 与历史 375 GB/s 不矛盾**：`.context/04-bottlenecks-levers.md:33` 的 375 是 **triad（读+写+读）** 读数；
  同文档 `:132` 记有「FP16 GEMV M=1 可达 390 GB/s」；此处 384 是**纯流式只读** peak。三者访问模式和分子不同，
  不可互相代入；引用时必须带口径。

### 4.2 每个内核的「字节分子」口径（陷阱说明）

所有 `pct_of_peak` 都只是「所选分子 / 384.60 GB/s」，分母不代表该内核真实 HBM 流量：

| kernel | 分子（bytes） | 口径与陷阱 |
|---|---|---|
| `dot_f32` | `2*n*4`（a+b 两个向量，n=2^22） | 单 CTA（256 线程）归约，延迟受限；不是吞吐基线 |
| `gemv_f32` | `rows*cols*4`（仅 W） | 不含 x/y；W=67.1 MB 确实在 DRAM |
| `gemv_quant` | `rows*(cols/be)*bb`（仅 W，8192×4096） | 不含 x/y；W 为 18.87–35.65 MiB ≫ 4 MiB L2，确在 DRAM |
| `mmvq_m1/m4` | 同 `gemv_quant`（仅 W） | 不含 x、Q8_1 激活图与 y |
| `fdec_int8tc_d256_m1/m4` | `2*(pos+n)*kv_heads*(dim + dim/32*2)` = 唯一 KV 字节（rows=4100/4097, kv_heads=8, dim=256） | **「有用唯一 KV 字节」**；若多 CTA 重复读同一 KV head，实际 HBM 流量更大；不能当硬件利用率 |
| `fattn_q8_d256_rewrite` | 同上的唯一 KV 字节（rows=2080, kv_heads=8, dim=256 → 9,052,160 B） | **陷阱最明显**：每 (token, head) 一个 CTA 重复读 KV；按重复读量折算实际 HBM 读流量约 570 GB/s（接近饱和，来源于重复流量估算而非计数器实测）；4.54 GB/s 只是「有用字节」口径 |
| `fattn_q8_d128_port` | 唯一 KV 字节（rows=2080, kv_heads=8, dim=128 → 4,526,080 B） | 同上，d128 每 (token, head) CTA 同样重复读 KV；19.36 GB/s 仅作同口径横向比较 |
| `lmhead_prune_T1` | `n_tiles*ceil(n_in/256)*sizeof(PlaneATileSB)` = 15520×8×1856 = 230,440,960 B（PlaneA 粗索引，219.77 MiB） | 只计 Stage1 PlaneA 读；不含 Stage2 候选 Q6_K 权重读与 workspace 写 |
| `full_attn_dense_2048/512`、`full_attn_masked_2048`（T-28） | `2*n_heads*n_pos*hd*4`（K+V 每个 q head 读一份：64 MiB / 16 MiB） | **按 q head 重复计数的逻辑读量**；GQA 32/4 下 8 个 q head 共享同一 kv head，L2 命中使有效 DRAM 流量远低于分子（唯一 K/V 仅 8 MiB），新核 GB/s（670–1700）会超过实测峰值，只能作同口径加速比读数，不能当带宽利用率 |

因此：**`gemv_quant`/`mmvq`/`gemv_f32` 的 GB/s 可进 `docs/STATUS.md`**（分子=权重字节、W ≫ L2、口径明确）；
**`fdec`/`fattn` 的 GB/s 必须带「唯一 KV 字节」口径，不能写成设备带宽利用率**，尤其是
`fattn_q8_d256_rewrite` 的 4.54 GB/s 只能作「有用 KV 字节口径」记录（真实 HBM 流量折算值 ~570 GB/s 属估算，
须标「口径待定」/非计数器实测）；**`lmhead_prune_T1` 的 73.96 GB/s 是 PlaneA 口径**（可进 STATUS 但必须带分子说明）；
**`dot_f32` 的 15.92 GB/s 只是单 CTA 延迟指标**，不要放进带宽对比表。

### 4.3 量化 GEMV 跨度判断：内核质量 vs 访存模式

所有 `gemv_quant` 行都是同一形状 8192×4096 = 33,554,432 个 MAC，工作量完全相同。按
`probe-t10-2026-12-17-iq4nl.json` 复算（GB/s 下标跨格式不可直接排名，应比较 ms 或 ps/elem）：

| dtype | bytes/elem | bytes | ms | ps/elem | Gelem/s | GB/s | 带宽下界 µs（按 384.60） | 实测/下界 |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 1.0625 | 35,651,584 | 0.1952 | 5.82 | 172 | 182.7 | 92.7 | 2.11× |
| Q4_0 | 0.5625 | 18,874,368 | 0.1884 | 5.62 | 178 | 100.2 | 49.1 | 3.84× |
| Q4_K | 0.5625 | 18,874,368 | 0.1653 | 4.93 | 203 | 114.2 | 49.1 | 3.37× |
| Q5_K | 0.6875 | 23,068,672 | 0.1727 | 5.15 | 194 | 133.6 | 60.0 | 2.88× |
| Q6_K | 0.8203 | 27,525,120 | 0.1482 | 4.42 | 226 | 185.7 | 71.6 | 2.07× |
| IQ4_NL | 0.5625 | 18,874,368 | 0.4002 | 11.93 | 84 | 47.2 | 49.1 | 8.15× |
| （对照）gemv_f32 | 4.0 | 67,108,864 | 0.1771 | 10.55 | 95 | 379.0 | 174.5 | 1.01× |

判断：
- **GB/s 跨度主要是分母假象**：不同 dtype 字节数差 1.89×（18.87→35.65 MB），耗时只差 1.32–1.50×
  （0.148–0.195 ms，IQ4_NL 除外）。按时间比较，5 种线性块量化差距远小于 GB/s 显示的 1.85×；
  **不要把 100 vs 186 GB/s 当成格式性能排名**，应报 ms 或 ps/elem。
- **没有一个量化 GEMV 是带宽受限的**：全部比各自带宽下界慢 2.07–8.15×，而同形状 `gemv_f32` 只慢 1.01×
  （379 GB/s / 64 MiB ≫ 4 MiB L2）。同一 launch 配置（8 warps/block、每 warp 一行）下，更小数据量却只到
  26–48% peak，说明瓶颈在内层解码循环：权重按 lane 只读 1 字节（Q8_0 每 warp 32 B/块、Q4_0/IQ4_NL 16 B/块，
  其中 lane16–31 与 lane0–15 重复读同一字节），未向量化；K-quant 每 lane 每块还重复计算 8 组
  `q4k_scale_min`（32 个 lane 算同一份 scale，纯冗余 ALU）。这是**内核质量问题**，v0 有 2–8× 优化空间。
- **IQ4_NL 是唯一真正的内核质量离群点**：与 Q4_0 字节数完全相同（18,874,368 B），耗时却是 2.12×
  （0.4002 vs 0.1884 ms），离带宽下界 8.15×。原因：`iq4nl_value()` 的非线性 16 值码表按 lane nibble 做
  运行期下标查表；ptxas 显示 `mmvq_kernel<IQ4_NL,M>` 各实例有 16 B stack frame（局部码表落到本地内存），
  `gemv_quant_kernel<IQ4_NL>` 同样有 16 B stack frame（0 spill，regs 46），并且仍是逐元素分歧查表。
  `token_embd.weight` 正是 IQ4_NL（text bundle 911 张量中唯一 1 个，[2048,248320]）→ 这是 v0 最值得优先
  修的单点（码表提到 `__constant__`/`__shared__` 或寄存器 `prmt`/`__shfl_sync` 合成映射）。
- `mmvq_m1 Q8_0`（255.6 GB/s）高于 `gemv_quant Q8_0`（182.7）：mmvq 的 Q8_0/Q4_0 走 `__dp4a` 整数点积
  （每指令 4 字节权重），而 K-quant 与 IQ4_NL 在 mmvq 里仍走 fp32 FMA 路径，故 K-quant 的 mmvq 与
  gemv_quant 差距小（如 Q6_K 179 vs 186）。

### 4.4 `mmvq` 5e-3 门的口径

`test_mmq()` 里 CPU 参考用的不是原始 fp32 激活，而是**把 GPU 量化出的 Q8_1 块 D2H 回来再解码**
（`xv = qs * half(d)`）。因此 `mmvq` 的 norm_rel 门（`max < 5e-3`，实测 ≤3e-8）只衡量
**累加顺序/精度差异**（GPU dp4a 整数精确和 vs CPU double 参考），**不包含激活量化误差**——
Q8_1 量化误差已被两边抵消。另有两项独立断言覆盖量化本身：`qs` 与 CPU 参考逐位一致（mismatch=0），
`d`/`s` 的 fp16 舍入相对误差 <2e-3。请勿把 5e-3 引用为「mmvq 端到端量化误差只有 5e-3」。

### 4.5 哪些数字可进 `docs/STATUS.md`，哪些必须标「口径待定」

**可直接进 STATUS（前提：每条附命令 `CUDA_VISIBLE_DEVICES=0 ./build/src/tools/pt10-probe --iters 20 --out <json>`、
来源 JSON 路径、以及该 JSON 的 `gpu_memory_used_before/after` 字段）：**

- `peak_read_gbps = 384.60`（T-15 文件；或 T-3 文件 384.51）与 `best = 384.89 / 384.75`：纯流式读峰值
  （256 MiB、float4+`__ldg`、512×256 grid-stride、cudaEvent、1 次预热 + 5 次均值），**须写明是纯读、与 triad 375 不同口径**。
- `gemv_f32 = 379.04 GB/s = 实测纯读峰值 384.60 的 98.55%`（64 MiB DRAM，分母写明 384.60）。
- `gemv_quant`/`mmvq` 的 **ms、ps/elem、元素吞吐 Gelem/s**（同形状 8192×4096；口径无歧义），以及
  占 384.60 GB/s 的百分比（分子=权重字节、单格式口径，可横向引用但须注明是带宽占比而非格式排名）。
- `lmhead_prune_T1 = 73.96 GB/s`，但必须带分母说明「分子 = PlaneA 粗索引 230,440,960 B（15,520 tiles × 8 sb × 1856 B）」；
  不含 Stage2 精确阶段 HBM 流量。
- `fdec_int8tc_d256_m1/m4` 的 GB/s 只能写成「**唯一 KV 字节口径**」的读数（分子定义见 §4.2），不得称为设备带宽利用率。
- 本表/JSON 中 IQ4_NL 的 gemv/mmvq 数值（权重字节口径，明确是慢路径）。

**必须标「口径待定」或改写的数：**

- `fattn_q8_d256_rewrite = 4.54 GB/s`、`fattn_q8_d128_port = 19.36 GB/s`：按唯一 KV 字节计，
  实际 HBM 流量因每 (token, head) CTA 重复读 KV 而大得多；d256 的「实际约 570 GB/s」是重复流量估算，
  **未用计数器实测**，只能标「口径待定」，不能作为验收带宽读数。
- 任何「占峰值 99%」而未写分母是 384.60 的表述；**379/375 = 101% 这类混口径数字一律不得出现**
  （gemv_f32 相对 triad 375 的 101% 不是有效指标）。
- 任何把 384 与 375 并列比较、或把其他卡（如 2080 Ti 616 GB/s）与 T10 数字混算的地方。
- 量化 GEMV 的 GB/s 横向对比（如 100 vs 186）——应改报同一 33,554,432 MAC 形状下的 ms 或 ps/elem，
  并注明「没有一个量化 GEMV 打满带宽，瓶颈在内层解码循环」。
- `PORTING.md` §4 表格与 JSON 不一致时，表格作废，以 JSON 为准。
- `full_attn_*`（T-28）的新旧 GB/s 是「每 q head 重复读 K/V」口径（见 §4.2），新核 670–1700 GB/s 超过实测
  峰值 392.6：只能与同口径旧核比加速（186–194× / 109×），不得写成带宽利用率或进 STATUS 带宽表。

## 5. head-dim 256 处理方式与未支持项

- **d256 处理**：shale `fattn_q8_sm75` 的移植路径只取 `D=128` 实例（`fattn_q8_sm75.cu`）；
  目标模型 head_dim=256 由独立的 `fattn_q8_d256.cu`（Apache-2.0，自写照配方重写）实现，
  使用 int8 Q 量化 + `__dp4a` QK + fp32 PV + 8-warp 在线 softmax 合并；未复制 shale 的 d256 模板代码。
- **T10 硬件约束**：无 bf16 Tensor Core、无 cp.async、无 `mma.sync.m16n8k16/32`；
  fattn 移植路径用 `mma.m16n8k8.f32.f16`，fdec 用 `mma.m8n8k16.{s8,u8}.s8.s32`（IMMA.8816），d256 重写用 dp4a。
- **未支持清单**：
  - `fattn_q8_sm75`: head-dim 64（返回 false）、QSA 稀疏路径 `fattn_q8_qsa_sm75`（v0 返回 false）；
  - `fdec_int8tc_sm75`: QSA 稀疏路径 v0 行为沿用上游返回 false（rows==1 等边界同上游）；
  - `gemv_quant`/`dequant_row`/`mmvq`: 仅 Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/**IQ4_NL**；其它 dtype（含 IQ3/IQ2/Q2_K 等）
    抛 `Error{Unsupported}` 或返回 0；
  - `lmhead_prune_sm75`: `is_soa` SoA 权重视图保留接口但 v0 未启用；仅 Q6_K 且 n_in==2048、n_out%16==0、T∈[1,8]；
  - Q8_1 仅作激活块（`mmq_quantize_q8_1` / fdec 内部 Q8_1），不支持作为权重格式解码。

## 6. fast-math 例外与逐位一致性的前提

全树默认**不开 fast math**：顶层 CMake `option(PT10_FAST_MATH ... OFF)`，默认编译选项不含 `--use_fast_math`
（仅当显式 `-DPT10_FAST_MATH=ON` 时 `cmake/Cuda75.cmake` 才加 `--use_fast_math`）。但 nvcc 默认 `-fmad=true`，
因此逐位一致性依赖以下显式约束：

1. `block_decode.hpp` 在 `__CUDA_ARCH__` 下把每个乘/加/减写成 `__fmul_rn` / `__fadd_rn` / `__fsub_rn`，
   禁止 FMA 收缩；CPU 侧测试（`tests/kernels/CMakeLists.txt`）用 `-ffp-contract=off` 编译，
   所以 `dequant_row` 的 GPU 输出与 CPU 参考、独立 Python 锚点逐位一致。
2. `dot_f32`/`gemv_*`/`mmvq` 的累加显式使用 `fmaf`，不依赖编译器收缩。
3. **全树唯一的 fast-math 例外**：`src/kernels/fdec_int8tc_sm75.cu:12` 在包含
   `q8_1_finite.hpp` 前 `#define STRATA_Q81_FASTMATH_DIV 1`，使该翻译单元的 `q81_div()` 发出内联 PTX
   `div.full.f32`（快速全范围除法，**最多 2 ULP**），以复现上游在 `--use_fast_math` 下生成的 Q8_1 量化码；
   影响范围仅限 **fdec 内核路径内部的 Q8_1 激活量化**（`q8_1_quant` 在边界点可能比 IEEE 除法差 1 个量化台阶，
   上游统计约 10^6 个元素 1 次）。`lmhead_prune_sm75.cu` 包含同一头文件但**未**定义该宏 → 使用 IEEE `a / b`；
   `mmq_gemv.cu` 的 `quantize_q8_1_kernel` 是独立实现（`amax/127`、`1/d`），走 IEEE 除法。
   该例外不影响 `dequant_row` 逐位门与 fdec 的 rel_l2 门（实测 2.1–2.4e-3）。
   （注：`q8_1_finite.hpp` 上游注释写的是 `STRATA_Q81_FASTMATH_DIV`；如需与上游宏名保持一致，改动只涉及
   这一对宏名，不改变行为。）

## 7. M3-2（T-2）吞吐重构与 additive 算子

测量：2026-12-18 11:39/11:49 CST，WS-DEVGUET（Tesla T10 sm_75，CUDA 13.4，`CUDA_VISIBLE_DEVICES=0`，
四卡空闲、独占 GPU 锁 `/public/src/pt10-gpu.lock`）；同会话 ABBA 交错：基线臂用旧构建二进制
`/public/src/pt10-w-kernel2/build/src/tools/pt10-probe`（pre-M3 HEAD），新臂用本树 `build/src/tools/pt10-probe`，
各 3 轮 `--iters 20`，取中位。JSON：`src/tools/probe-t10-2026-12-18-kernel-baseline.json` /
`-optimized.json`（各轮原文在远程 `/public/src/pt10-kernel/logs/`）。实测纯读峰值两臂 392.6–392.9 GB/s
（同机 12-17 文件为 384.6，分母口径仍按报告写明本轮中位 392.65 与 384.6 同时给出）。

| kernel | dtype | 基线中位 ms | 新中位 ms | 加速 | 新 GB/s | 新 ps/elem |
|---|---|---:|---:|---:|---:|---:|
| gemv_quant | Q8_0 | 0.1607 | 0.0968 | 1.66× | 368.4 | 2.89 |
| gemv_quant | Q4_0 | 0.1316 | 0.0706 | 1.86× | 267.3 | 2.10 |
| gemv_quant | Q4_K | 0.1132 | 0.0684 | 1.65× | 275.9 | 2.04 |
| gemv_quant | Q5_K | 0.1178 | 0.0738 | 1.60× | 312.6 | 2.20 |
| gemv_quant | Q6_K | 0.1032 | 0.0783 | 1.32× | 351.4 | 2.33 |
| gemv_quant | IQ4_NL | 0.3162 | 0.0811 | 3.90× | 232.7 | 2.42 |
| mmvq m1 | Q8_0 | 0.1391 | 0.0949 | 1.47× | 375.9 | 2.83 |
| mmvq m1 | Q4_0 | 0.1101 | 0.0607 | 1.81× | 310.8 | 1.81 |
| mmvq m1 | Q4_K | 0.1588 | 0.0664 | 2.39× | 284.4 | 1.98 |
| mmvq m1 | Q5_K | 0.1643 | 0.0737 | 2.23× | 312.9 | 2.20 |
| mmvq m1 | Q6_K | 0.1510 | 0.0772 | 1.96× | 356.6 | 2.30 |
| mmvq m1 | IQ4_NL | 0.3397 | 0.0893 | 3.80× | 211.4 | 2.66 |
| mmvq m4 | Q8_0 | 0.1851 | 0.1150 | 1.61× | 310.1 | 3.43 |
| mmvq m4 | Q4_0 | 0.1658 | 0.0908 | 1.83× | 207.9 | 2.71 |
| mmvq m4 | Q4_K | 0.3900 | 0.1203 | 3.24× | 156.9 | 3.59 |
| mmvq m4 | Q5_K | 0.3969 | 0.1253 | 3.17× | 184.2 | 3.74 |
| mmvq m4 | Q6_K | 0.3816 | 0.1151 | 3.32× | 239.2 | 3.43 |
| mmvq m4 | IQ4_NL | 0.5744 | 0.1034 | 5.56× | 182.5 | 3.08 |

（形状 8192×4096，权重字节分子；ps/elem = ms×1e9 / 33,554,432。旧 12-17 基线 JSON 的 Q8_0/Q4_0/Q4_K/Q5_K/
Q6_K/IQ4_NL 为 0.1952/0.1884/0.1653/0.1727/0.1482/0.4002 ms——本轮同会话基线更快，故报告以同会话中位为准并
同时列出旧文件值；对旧文件加速为 2.02×/2.67×/2.42×/2.34×/1.89×/4.94×。）

实现要点（全部在 ownedScope `src/kernels/**`）：

1. `block_decode.hpp::iq4nl_value`：局部 `tab[16]` 动态下标→4 个 32-bit 立即数寄存器合成，
   `gemv_quant/dequant_row/mmvq` 的 IQ4_NL 实例 ptxas stack 从 16B 降为 **0B**（逐值相同，锚点/逐位门全过）。
2. `dot_gemv.cu`：warp/行映射不变，每 lane 每次迭代 8 元素（Q8_0 8 lane/块 × 8 块/迭代；Q4_0/IQ4_NL
   4 lane/块 × 8 块/迭代；K-quant 32 lane/块 × 1 块）——两个 `float4` 激活载入、4B/8B 权重载入
   （2B 对齐地址用两条 u16 合并，Q4_K/Q5_K 4B 对齐直接 u32）、8 个独立累加器末尾树合并；
   Q4_K/Q5_K 的 6-bit scale/min 在寄存器解一次；Q5_K 高位用 `qh` 字移位掩码展开；Q6_K 用 h/p 分块
   4B ql+qh 字 + 每 lane 2 个 scale；ptxas：gemv_quant 48–55 regs、0 stack、0 spill，
   gemv_f32 不变（本轮实测 0.1734 ms / 387.0 GB/s = 实测峰值 392.64 的 98.57%；基线臂 0.1734 ms / 386.9 GB/s）。
3. `mmq_gemv.cu`：6 种 dtype 全 dp4a；Q4_K/Q5_K 以 `dp4a(q_word, x_word)` 与
   `dp4a(0x01010101, x_word)` 求和分别算 `Σq·x` 与 `Σx`，得 `xd·(d·Σq·x − m·Σx)`；Q6_K 无 min 项，
   `d·sc·dp4a`；权重字在 M 列间复用，x 4B 对齐字与 `half d` 每块每列只载一次（旧版每 32 组重复）。
   ptxas：mmvq 46–66 regs、0 stack、0 spill（M=8 两个 K 实例 66 regs）。
4. `gpu_ops.{hpp,cu}` additive 算子（不改既有签名/语义）：`gpu_add`/`gpu_mul`/`gpu_axpy`
   （y 可别名）/`gpu_add_scaled_dev`（device 单元素 fp32 scale，免 D2H）/`gpu_scale_dev`/
   `gpu_weighted_sum`（x [k,n] + w_dev [k] → y [n]，j 升序累加）/`gpu_silu_mul`（SwiGLU）/
   `gpu_bias_add`（bias 可 null）/`gpu_deinterleave_qgate`（[heads,2*hd]→q/gate 各 [heads,hd]）/
   `gpu_expand_heads`（dst[h]=src[h/(dst/src)]）/`gpu_bf16_to_f32`/`gpu_f16_to_f32`（逐位）/
   `gpu_gather_rows`。 全部异步、device 指针、逐元素用 `__fmul_rn`/`__fadd_rn`。

门结果（远程 `/public/src/pt10-kernel/logs/`）：

- `kernel_final_tests.log`：`pt10_test_kernels` rc=0，`PASS (0 failures)`（含 IQ4_NL 锚点/逐位、gemv_quant
  6 dtype norm_rel<1e-4、mmvq m=1..4 5e-3、fdec/fattn/lmhead）。
- `kernel_final_gpu_ops.log`：`pt10_test_gpu_ops` 合成路径 rc=77（真实 gate SKIP），`PASS (0 failures)`；
  新增 `[test] M3-2 additive small/fused ops` 全部过（add/mul/axpy/add_scaled_dev/scale_dev/
  weighted_sum/bias_add/gather/deinterleave/expand 逐位 0 max_abs，silu_mul max_abs 5.96e-8，
  bf16/f16→f32 逐位 mismatch=0）。另以独立 standalone（仅链 pt10_kernels，避免当时 shared tree
  worker-core 编辑中的 pt10_model 链接失败）复核同一批新算子 PASS。

已知限制/未做项：仅 sm_75 实测；Q4_0/Q4_K/Q5_K gemv 仍瓶颈在 nibble 解包与转换（267–313 GB/s，非带宽打满）；
Q9_0/Q2_K 等其它 dtype 不支持；未为 mmvq 做 M>8；本轮未重新测 12-17 的 fdec/fattn/lmhead 项（probe JSON
仍含它们，未变设计）。

## 8. M7-1（T-28）FullAttn 内核重写（单遍在线 softmax + warp 并行点积）

背景（T-18 实测）：2056-token 真实长上下文中 FullAttn mixer 390.35 s = 64.4%；旧 `full_attn_kernel`
每 head 一个 block、blockDim=head_dim，每个线程对每个 pos 重复算整段 q·k 点积并做三遍遍历
（max / denom / 加权和），计算量 3·n_pos·hd²/head，无 shared、无 warp 归约。

实现（`src/kernels/gpu_ops.cu`，仅改本文件；`gpu_ops.hpp` 与契约不变）：

- `full_attn_fast_kernel<VEC, FULL>`：grid=n_heads、block=512（16 warp）。每 lane 持 hd/32 个 q 分量
  （hd<=128 用 VEC=1，128<hd<=256 用 VEC=2；FULL=hd 恰为 32*4*VEC 即 128/256 时省越界维判断），
  K/V 用 `float4` 合并读（32 lane × 16B = 512B = 一行 hd=128），5 次 `__shfl_xor_sync` 归约得
  `s = (q·k) * rsqrtf(hd)`。
- 单遍在线 softmax：每个 warp 沿 `pos = warp; pos += 16` 维护自己的 `(m, l, acc[])`，一次扫过 K/V；
  末尾写 shared（`sh_m/sh_l/sh_acc[warp*256+d]`），以 `gmax = max_w m_w` 合并：
  `denom = Σ l_w*exp(m_w-gmax)`、`numer = Σ acc_w[d]*exp(m_w-gmax)`、`out = numer/denom`，
  `y = out / (1 + expf(-gate))`。数学与两遍 max→sum→加权等价，仅 fp32 归约顺序不同。
- GQA：`kh = h / (n_heads/n_kv_heads)`，行距 `n_kv_heads*head_dim`，与旧核一致。
- pos_mask（QSA 稀疏）：warp 只看 mask 为真的 pos；若全遮罩（gmax == -inf）整块以稠密口径
  重跑一遍（与旧核全遮罩回退同语义，避免 -inf/-inf）；该路径与直接稠密逐位相同（实测 0.000e+00）。
- 回退 `full_attn_generic_kernel`（旧实现原样）：`head_dim % 4 != 0`、q/keys/values 未 16B 对齐、
  或 `n_pos <= 8`。n_pos<=8 回退是为了保留既有 tiny 纯相对 1e-6 门（并行归约重排会让相消近零元素
  的相对误差到 ~1.4e-6，绝对误差 ~1e-7）；该长度注意力耗时微不足道。

pt10-probe（新增 3 条目：`full_attn_dense_2048` / `full_attn_dense_512` / `full_attn_masked_2048`；
几何 32/4/128，masked = 64-pos 块每 4 块选 1 块 = 512/2048 位置；warmup 2、iters = max(20,50)=50）。
命令：`CUDA_VISIBLE_DEVICES=0 ./build/src/tools/pt10-probe --iters 20 --out <json>`，四卡 0 MiB、
独占 `/public/src/pt10-gpu.lock`。基线臂 = 改 gpu_ops.cu 前用同一新 probe 二进制（旧核）；新臂 = 重写后
同二进制重编。各 3 轮中位（JSON 在远程 `/public/src/pt10-attn/logs/attn-probe-{baseline,new}-r{1,2,3}.json`，
本地证据 `.context/pt10-2026-12/evidence/m7-attn/logs/`）：

| 条目 | 基线中位 ms | 新中位 ms | 加速 | 新 GB/s（逻辑口径，见 §4.2） |
|---|---:|---:|---:|---:|
| full_attn_dense_2048 | 18.6107 | 0.0970 | **191.9×** | 691.9 |
| full_attn_dense_512 | 4.0840 | 0.0210 | **194.5×** | 799.8 |
| full_attn_masked_2048 | 4.2850 | 0.0393 | **109.0×** | 1707.2 |

（基线三轮 18.6107/18.5446/18.6395、4.0840/4.0840/4.0841、4.2850/4.2850/4.2856；新三轮
0.0946/0.0970/0.0991、0.0210/0.0210/0.0214、0.0393/0.0393/0.0398；两臂 peak_read：基线 r1/r2/r3 384.38 / 392.51 / 392.89、新 384.60 / 392.67 / 392.66 GB/s。
GB/s 分子为每 q head 重复读 K/V 量 64/16 MiB，超峰值属 L2 命中，仅同口径可比。）

门结果（远程 `/public/src/pt10-attn/logs/attn-test-*.log`）：`pt10_test_kernels` rc=0 PASS 0 failures；
`pt10_test_gpu_ops` 合成 rc=77 PASS 0 failures（既有 1e-6 / 1e-3 门与容差未改，仅追加
`test_full_attn_variants` 14 组用例 + 全遮罩逐位检查，共 9 个新断言组）；真实整模 40 层 3-token
（单进程独占 GPU0，PT10_REAL_WEIGHTS=1）：golden 10/10、top1=4960、nan=inf=0、
logits min/max/mean -14.3413/22.7589/-1.51971、hidden mean -0.07567 max|.|=21.2416，与 M6-3/T-27 逐项一致。
变异 M1（fast 核 `use_mask=false` 忽略 pos_mask）被 3 组 partial-mask 用例 × out/y 共 6 处断言杀死
（rc=1，max_abs 0.13–0.32），恢复 sha256 一致重编后 PASS。

限制：仅 sm_75；fast 核 32 blocks 占 56 SM 中的 32 个（未做 split-K，n_pos 很大时仍有余量）；
未做分块 tile 级 mask 跳块（mask 逐字节读，L1/L2 命中）；本轮未跑真实 2056-token 长上下文（T-18 的
FullAttn 占比将随之下降，需另轮整模测）；`pt10_test_gpu_model` 真实 run 所在共享树含 T-29/T-30 在途改动
（日志含 expert-cache 计数），故 3-token wall 1116.5 ms vs T-27 1107.1 ms 不作 T-28 归因（n_pos<=3
本来也走通用核）。provenance：全部自写，SPDX Apache-2.0，未引入第三方代码行。


## 9. M8-1（T-36）MoE 批处理内核（`src/kernels/moe_batch.cu`，additive）

新增 6 个 additive API（声明追加在 `gpu_ops.hpp` 末尾，既有 API/门槛零改动）：
`gpu_gemv_f32_multi`、`gpu_gemv_quant_multi`（Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_NL）、
`gpu_moe_route_multi`、`gpu_gather_rows_f32`、`gpu_scatter_add_rows_f32`、`gpu_add_scaled_rows_f32`。
布局/几何/错误码语义见 `gpu_ops.hpp` 各声明注释。

数值：gemv multi 与单 token `gemv_f32` / `gemv_quant` 逐 (t,r) 归约顺序完全同构
（同 warp 行映射、同 per-lane 8 累加器与 warp shuffle 树；token tile T=8 只复用解码后的权重），
实测 6 种量化 dtype × m={0,1,7,8,9,63} × 3 形状 bitwise_mismatch=0，f32 同；
`gpu_moe_route_multi` 每 token 一个 block、算法与 `moe_route_kernel` 逐行同构，与单 token 版
逐位一致、与 CPU `compute_moe_route` 5 分支 max_rel ≤ 2.6e-7。未写槽位不修改（不写 -1，同
`gpu_moe_route`）。gather/scatter 的 device idx 做同步 host 镜像校验：越界/重复抛
`Error{InvalidArgument}`（失败不发射 kernel）；其余 4 个 API 纯异步。

实现结构：gemv multi 每 block 512 线程（16 warp，16 行），每 warp 1 行；shared 存 [T, chunk]
fp32 激活块（量 chunk=1024/16 KiB、f32 chunk=512，32-float 块内 XOR(5<<2) swizzle 使每个
8-lane float4 wavefront 落在 8 个不同 bank 组），float4 编译为 LDS.U.128；权重块解码一次
复用于 T 个 token；token tile 按 `m/T` 满 tile（`__launch_bounds__(512)` 无分支）+ 可选 1 个
尾 tile（`Full=false`）两次 launch 处理。ptxas：quant full 核 127 regs / 0 spill / 32768 B smem，
f32 96 regs / 0 spill / 16384 B smem。

probe（新增 `gemv_quant_base_m{64,256}` 与 `gemv_quant_multi_m{64,256}` × 6 dtype；几何
rows=8192, cols=4096；基线 bytes=m*(wbytes+cols*4)，multi bytes=wbytes+m*cols*4；warmup 3、
iters=20；独占 GPU0，前后四卡 0 MiB）。远程日志 `/public/src/pt10-moek/logs/moek-final-probe.{log,json}`：

| m | dtype | 基线 ms | multi ms | 加速 | multi 有效 GB/s |
|---:|---|---:|---:|---:|---:|
| 64 | Q8_0 | 6.1886 | 2.3605 | 2.62× | 15.55 |
| 64 | Q4_0 | 4.5331 | 2.3071 | 1.97× | 8.64 |
| 64 | Q4_K | 4.4267 | 2.3951 | 1.85× | 8.32 |
| 64 | Q5_K | 4.7892 | 2.4493 | 1.96× | 9.85 |
| 64 | Q6_K | 5.0289 | 2.4948 | 2.02× | 11.45 |
| 64 | IQ4_NL | 5.2537 | 2.3215 | 2.26× | 8.58 |
| 256 | Q8_0 | 24.7421 | 9.3292 | 2.65× | 4.27 |
| 256 | Q4_0 | 18.0803 | 9.1351 | 1.98× | 2.53 |
| 256 | Q4_K | 17.7173 | 9.4263 | 1.88× | 2.45 |
| 256 | Q5_K | 19.3181 | 9.5824 | 2.02× | 2.85 |
| 256 | Q6_K | 20.1584 | 9.9084 | 2.03× | 3.20 |
| 256 | IQ4_NL | 21.1526 | 8.9887 | 2.35× | 2.57 |

（multi 的 GB/s 为“有效字节/ms”口径，不能与 DRAM 峰值直接比较；加速比为同口径 ms 比值。
实测 peak_read=392.72 GB/s。）

限制（如实记录）：实测加速 1.85–2.65×，**未达到任务书 3–5× 目标**。主因是流量模型受寄存器
预算约束：总字节 ≈ wbytes·m/T + rows·m·cols·4/R；逐位一致要求每 (row,token) 8 个累加器，
T=8 已占 64 寄存器/线程（full 核 127 regs，512 线程×1 block/SM 达上限），R=16 行/block 受
16 warp/block 限制，故 m=256/Q8_0 理论流量 3.29 GB，实测 9.33 ms ≈ 353 GB/s（接近实测峰值
392 GB/s），呈流量受限。已实测排除/验证：T=4（流量 4.43 GB，12.9 ms，比例吻合流量比 1.35）、
chunk 512/1024、row-major/token-major block 顺序、token tile 分组长驻（L1 放不下 16 行 Q8_0
权重 69.6 KiB，且屏障/负载均衡变差）、权重循环 `#pragma unroll 2`（Q5_K 寄存器溢出反变慢）。
进一步加速需更高 T·R（更多寄存器/更大 block 不可行）、改变归约顺序（放宽逐位/≤1e-6 门）或
L1 驻留权重的调度，留待后续。

## 10. M9-2（T-49）批量 GEMV 吞吐重构（`moe_batch.cu`：`gpu_gemv_quant_multi` / `gpu_gemv_f32_multi`）

公共 API、错误码与逐位语义零改动；仅重写两内核的搬运/分块/解码实现与测法条目。§9 的
M8-1 描述与数据保留为历史基线。

### 10.1 实测硬件 roofline（先定位再改）

- 用 `clock64()` 微基准实测本卡（Tesla T10，sm_75，56 SM，L2 = 4 MiB）：
  - `LDS.128`（512 B/warp 指令）稳定 8.0 cycles/warp-LDS/SM（= 64 B/cycle/SM，非理论
    128 B/cycle）；`LDS.64` 4.0 cycles（同为 64 B/cycle）；L1-hit `LDG.128` 8.0 cycles（同 64 B/cycle）。
  - 8 warp 即可把该 LDS 管道跑满（16/8 warp 每 warp-LDS 均 8.0 cycles）；FFMA 峰值
    8.82 TFLOP/s（≈ 1.55 warp-FFMA/cycle/SM）。
  - M8-1 的 dot 主循环（T=8/R=16/512 线程）即 100% 顶在 64 B/cycle/SM 的 shared/L1 端口上：
    每 (t,r) 每 FMA 需从 shared 读 1 个 fp32（4 B），m=256 总激活读 34.36 GB ÷ 5.7 TB/s
    ≈ 6.0 ms；M8-1 实测 9.33 ms = LDS 6.28 ms + 权重 L1 流量约 1.2 ms（Q8 每个 `LDG.U16`
    跨 8 块 272 B 触 9 sector，5 指令×9 sector 对 272 B 有用数据偏大）+ 解码/issue 约 1.8 ms，
    且与 DRAM 流量无关（L2 分组序把 DRAM 降到 40–75 MB 时间不变，证实瓶颈在 SM 内端口）。
- 结论：逐位一致下唯一可削减的大项是 **每个 x 的跨行复用（Rw）+ 解码/搬运指令数**。

### 10.2 实现结构（逐位归约树不变）

- 每 warp 负责 `Rw=2` 行（并行解码/累加 2 个输出行），同一 token 的 `xa/xb` float4 只读
  一次供两行共用 → 每 FMA 激活读字节 4 B → 2 B；行间各自保留与单 token `gemv_quant` /
  `gemv_f32` 完全相同的 lane→元素映射、8 个 per-lane 累加器、`fmaf` 顺序与
  `tile_finalize` + `warp_reduce_sum(shfl_down)` 树。
- 量化：`block = 12 warp（384 线程，≤168 regs）`，`T=6`（权重解码后复用于 6 token，
  编译期 `T×Rw×8=96` 累加器），`Rw=2` 覆盖 24 行，`chunk=1024`（24 KiB shared）；
  `m % 6` 尾块由 `Full=false` 尾 kernel 处理。`Full` 满块 dot 4 次迭代完全展开并预取
  下一迭代权重 Raw（先发 LDG 再解码/累加当前迭代）。
- f32：`block = 16 warp（512 线程，≤128 regs）`，`T=4`、`Rw=2` 覆盖 32 行，`chunk=512`
  （8 KiB shared），同 prefetch 流水。
- 权重解码按 dtype 改字节并行/位段等价重排（输出 fp32 逐位不变，测试逐位验证）：
  - Q4_K/Q5_K：块头 16 B（d|dmin + 12 B scales）一次 `uint4` 通读；`scale_min_pairs`
    用 2×`__byte_perm` + 字节并行整数移位/掩码/SEL 取代 q4k_scale_min 的分支/逐字节
    动态移位；nibble 打包成 `lo/hi` 两 32-bit 向量（Q5_K 的 qh 位并行贴入 `0x1F`），
    逐字节取 `&0x1F`；Q5_K 的 `+(bit?16:0)` 改为 `| (bit<<4)`（0..15 恒等）。
  - Q6_K：`((qh>>sh)&3)<<4` 重排为字节并行 `(qh << (4-sh)) & 0x30` / `(qh >> (sh-4)) & 0x30`
    （lo/hi 分别），与 ql nibble 打包后按字节取 `&0x3F` 再减 32。
  - IQ4_NL：本地 4×u32 码表（与 `block_decode.hpp` kvalues_iq4nl 逐值相同）+ 2×`__byte_perm`
    选字节，替代逐权重分支/查表展开。
  - Q8_0/Q4_0：保留原表达式，仅换用同一 Raw/decode 接口。
- L2 分组 block 序（修正 M8-1 注释与实现相反的线性序）：外层按 token-tile 分 G 组
  （`G = min(tiles, 2.5 MiB / (T·cols·4))`，实测 L2 4 MiB），组内 rb 外层、tile 内层：
  每个 row-block 的 24/32 行权重被组内各 tile 连续复用，同时组内 X 子集跨全部 row-block
  留在 L2；相比 M8-1 每 tile 扫全权重矩阵，DRAM 流量从 `W·m/T + X·rows/R` 降到
  `W·ceil(tiles/G) + X`（probe m=256：3.29 GB → 约 75 MB）。
- 逐位正确性另有必要修正：首版 `__byte_perm` selector 半字节顺序写错导致 Q4_K/Q5_K
  mismatch（已由测试捕获并修正，最终 mismatch=0）。

### 10.3 ptxas（sm_75，CUDA 13.1，Release）

- 量化 T=6/384 线程/`__launch_bounds__(384)`（上限 168 regs）：Full 核全部 168 regs；
  stack/spill：Q8_0 0 B；Q4_K 16 B（16 store / 16 load）；Q4_0 16 B（20/112）；
  Q5_K 16 B（20/112）；IQ4_NL 16 B（20/112）；Q6_K 48 B（44/136，spill 主要在 epilogue/
  收尾）。Tail(Full=false) 核 162–168 regs、全部 0 spill。shared 24576 B。
- f32 T=4/512 线程：Full 64 regs + 8 B stack；Tail 78 regs 0 spill；shared 8192 B。
- 说明：T=8/Rw=1（M8-1）512 线程 122–128 regs/0–64 B spill；T=4/Rw=2 512 线程 122–128 regs
  0–24 B spill；T=8/Rw=2 256 线程 246–255 regs 0 spill（8 warp/SM 延迟隐藏不足，Q4_0 反而
  6.35 ms）；T=6/384 线程为本轮综合最优。

### 10.4 测法（pt10-probe 扩展）与结果（独占 GPU0，3 轮 `--iters 20` 取中位）

`pt10-probe` 保留原有字段/格式，`gemv_quant_base_m*`/`gemv_quant_multi_m*` 的 m 列表从
`{64,256}` 扩为 `{8,16,32,64,96,128,256}`（rows=8192，cols=4096，6 dtype；base=逐 token
顺序调用 m 次 + 权重/激活实际字节口径，multi=单次 `gpu_gemv_quant_multi`）。最终源码
clean 构建后 3 轮中位（`peak_read` 392.42/392.63/392.85 GB/s）：

| m | dtype | base ms | multi ms | multi 加速（vs base） | vs M8-1 multi |
|---:|---|---:|---:|---:|---:|
| 8 | Q8_0 | 0.7729 | 0.3057 | 2.53× | — |
| 8 | Q4_0 | 0.5646 | 0.2555 | 2.21× | — |
| 8 | Q4_K | 0.5411 | 0.2881 | 1.88× | — |
| 8 | Q5_K | 0.5916 | 0.3229 | 1.83× | — |
| 8 | Q6_K | 0.6259 | 0.3409 | 1.84× | — |
| 8 | IQ4_NL | 0.6480 | 0.2991 | 2.17× | — |
| 16 | Q8_0 | 1.5463 | 0.4778 | 3.24× | — |
| 16 | Q4_0 | 1.1463 | 0.4164 | 2.75× | — |
| 16 | Q4_K | 1.0916 | 0.4675 | 2.33× | — |
| 16 | Q5_K | 1.1877 | 0.5090 | 2.33× | — |
| 16 | Q6_K | 1.2581 | 0.5332 | 2.36× | — |
| 16 | IQ4_NL | 1.3224 | 0.4645 | 2.85× | — |
| 32 | Q8_0 | 3.1003 | 0.8629 | 3.59× | — |
| 32 | Q4_0 | 2.2641 | 0.7674 | 2.95× | — |
| 32 | Q4_K | 2.1777 | 0.8831 | 2.47× | — |
| 32 | Q5_K | 2.4101 | 0.9460 | 2.55× | — |
| 32 | Q6_K | 2.5179 | 0.9735 | 2.59× | — |
| 32 | IQ4_NL | 2.6517 | 0.8597 | 3.08× | — |
| 64 | Q8_0 | 6.2075 | 1.6044 | 3.87× | 1.47× |
| 64 | Q4_0 | 4.5314 | 1.4372 | 3.15× | 1.60× |
| 64 | Q4_K | 4.4557 | 1.6758 | 2.66× | 1.44× |
| 64 | Q5_K | 4.8657 | 1.7558 | 2.77× | 1.39× |
| 64 | Q6_K | 5.0489 | 1.8103 | 2.79× | 1.39× |
| 64 | IQ4_NL | 5.3163 | 1.5692 | 3.39× | 1.45× |
| 96 | Q8_0 | 9.3018 | 2.2399 | 4.15× | — |
| 96 | Q4_0 | 6.7830 | 2.0808 | 3.26× | — |
| 96 | Q4_K | 6.6991 | 2.4188 | 2.77× | — |
| 96 | Q5_K | 7.2967 | 2.5222 | 2.89× | — |
| 96 | Q6_K | 7.5803 | 2.5663 | 2.95× | — |
| 96 | IQ4_NL | 8.0062 | 2.2323 | 3.59× | — |
| 128 | Q8_0 | 12.4040 | 3.0738 | 4.04× | — |
| 128 | Q4_0 | 9.0294 | 2.8276 | 3.19× | — |
| 128 | Q4_K | 8.8586 | 3.3031 | 2.68× | — |
| 128 | Q5_K | 9.8079 | 3.4300 | 2.86× | — |
| 128 | Q6_K | 10.1132 | 3.5360 | 2.86× | — |
| 128 | IQ4_NL | 10.6970 | 3.0626 | 3.49× | — |
| 256 | Q8_0 | 24.7778 | 6.0398 | 4.10× | 1.55× |
| 256 | Q4_0 | 18.0852 | 5.5690 | 3.25× | 1.64× |
| 256 | Q4_K | 17.9538 | 6.4523 | 2.78× | 1.48× |
| 256 | Q5_K | 19.6245 | 6.6536 | 2.95× | 1.44× |
| 256 | Q6_K | 20.3272 | 6.8973 | 2.95× | 1.44× |
| 256 | IQ4_NL | 21.4912 | 5.9614 | 3.60× | 1.54× |

（全量中位数见 `.context/pt10-2026-12/evidence/m9-kernels/final2-probe-medians.csv`；
base/multi 为 3 轮中位；M8-1 对照为其 T-39 独立验收 3 轮 probe 的 multi 中位：m=64
Q8_0 2.3593 / Q4_0 2.3037 / Q4_K 2.4204 / Q5_K 2.4466 / Q6_K 2.5243 / IQ4_NL 2.2727 ms；
m=256 9.3433 / 9.1423 / 9.5588 / 9.5922 / 9.9272 / 9.1820 ms。）

### 10.5 结论与限制（如实记录）

- 相对逐 token 基线：m=256 时 Q8_0 4.10×、Q4_0 3.25×、IQ4_NL 3.61× ≥3×；**K 系列
  Q4_K 2.78× / Q5_K 2.95× / Q6_K 2.95× 仍略低于 3×**（m=64 时 K 系列 2.66–2.79×）。
  m=8/16/32（真实路由每专家平均 token 数区间）受固定开销主导，加速 1.8–3.6×。
- K 系列停在 ~2.8–2.95× 的瓶颈（已用 SASS 指令计数 + 微基准定位）：
  - shared/L1 端口：Rw=2 已把激活字节压半，LDS 仍需 3.0 ms（m=256 量级）不可再降；要
    Rw=4/T=4 需 128 个累加器 → 256 线程/8 warp 满 255 寄存器和 1 block/SM，实测 8 warp
    延迟隐藏不足（Q4_K 6.84 ms vs 当前 6.45 ms，IQ4_NL 更差 8.38 ms），抵消收益。
  - K 解码 ALU（每行 8 权重的 nibble/bit 提取 + scale/min + 4×half/字节转换 + 8 I2F +
    FMUL/FFMA）每迭代仍 ~60 指令/行，与 LDS/issue 基本相加（scheduler 难以跨阶段重叠）；
    T=6 已把每 FMA 解码量压到 1/6（T=8 需 128 累加器，只能 256 线程/8 warp，实测不优）。
  - probe 实测同轮 base_ms 与 M8-1 一致（±0.3%），multi 数值 3 轮稳定（±0.5%）；K 距 3×
    差 2–8%，若要跨过需放宽逐位/≤1e-6 归约门或牺牲其它 dtype 的共享/L2 收益。
- 等价性证据：`pt10_test_kernels` rc=0 PASS 0 failures；`pt10_test_gpu_ops` 合成 rc=77
  PASS 0 failures：6 种量化 dtype × m={0,1,4,5,6,7,8,9,10,11,16,32,63,64,128,256} × 3 形状
  （{7,256},{512,2048},{2048,512}）`bitwise_mismatch=0 max_abs=0`；f32 multi 同 m 列表 ×
  4 形状 {9,13},{17,64},{512,2048},{2048,512} 逐位 0；m=0 不写内存；错误码用例通过。
- 兼容性说明：Q4_K/Q5_K 批处理现在以 `uint4` 对齐（16 B）读取权重块头（原仅需 4 B 对齐）；
  cudaMalloc/GGUF mmap 与 row_bytes（144/176 B 倍数）均满足；若调用方传入仅 4 B 对齐的
  量化权重指针需注意。f32 与量化多 token 的 `W` 行基址仍沿用原对齐约定。
- 未跑项：`PT10_REAL_WEIGHTS=1` 真实权重 gate 与 `pt10_test_gpu_model` 整模回归本轮未跑
  （M9-1/T-48 并行在途改 `gpu_forward_fast.cu`，且本任务仅内核域；单 token `gemv_quant`/
  `gemv_f32` 与 `gpu_ops.hpp` 未改，真实路径调用约定不变）。

## 11. M10-2（T-56）批量稠密 FullAttention 内核（`src/kernels/full_attn_batch.{hpp,cu}`，additive）

### 11.1 文件、API 与 provenance

| 文件 | SPDX | provenance / 说明 |
|---|---|---|
| `src/kernels/full_attn_batch.hpp` | Apache-2.0 | 自写 additive 头：`gpu_full_attn_batch_dense(...)` 声明与语义/前置条件注释；不改 `gpu_ops.hpp` 与冻结头 |
| `src/kernels/full_attn_batch.cu` | Apache-2.0 | 自写：批量快路径 kernel（逐字复用本仓库 `gpu_ops.cu` M7-1 `full_attn_fast_kernel` 的算术/归约/合并表达式，仅按 token 推导行指针与 `n_pos=pos_base+t+1`）+ 与 `full_attn_generic_kernel` 逐条同序的通用回退设备函数；无新第三方代码 |
| `src/kernels/CMakeLists.txt` | Apache-2.0 | 仅在 `PT10_KERNEL_SOURCES` 追加 `full_attn_batch.cu`（沿用 EXISTS guard，加入既有 `pt10_kernels` 静态库） |
| `tests/kernels/test_full_attn_batch.cu`、`tests/kernels/CMakeLists.txt` | Apache-2.0 | 新增 `pt10_test_full_attn_batch`：批量 vs 逐 token `gpu_full_attn` 逐位对拍 + 错误行为/越界哨兵 |
| `src/tools/pt10-probe.cu` | Apache-2.0 | 追加 §8b 对比：真实几何 (16/2/256, pos_base=0) N=256/512/1024/2048 逐 token loop vs 单次 batch（CUDA event，`--iters` 内均值，计时后校验两路 y `bit_diff=0`） |

API：`void pt10::kernels::gpu_full_attn_batch_dense(const float* q_batch, std::int64_t q_stride,
const float* keys, const float* values, std::int64_t kv_stride, std::int64_t n_heads,
std::int64_t n_kv_heads, std::int64_t head_dim, const float* gates, std::int64_t gate_stride,
float* ys, std::int64_t y_stride, std::int64_t ntok, std::uint32_t pos_base,
void* stream = nullptr);`
语义：对 `t∈[0,ntok)` 以 `n_pos=pos_base+t+1`、`q_t=q_batch+t*q_stride`、`gate_t=gates+t*gate_stride`、
`y_t=ys+t*y_stride`（stride 均以 float 元素计）计算，`y_t` 与逐 token
`gpu_full_attn(q_t, keys, values, n_pos, n_heads, n_kv_heads, head_dim, scratch_out, gate_t, y_t,
nullptr, stream)` 逐位相同（紧邻布局 `kv_stride = n_kv_heads*head_dim` 时与真实模型调用逐位一致）。
只写 `y`；旧 API 的 `out` 瞬态 scratch 不暴露。仅支持稠密（`pos_mask=nullptr`）；QSA 稀疏 token
仍由调用方逐 token 带 mask 调旧 API。输入校验（`InvalidArgument`）：几何同旧 API（`n_heads%n_kv_heads==0`、
`head_dim<=256`），各 stride ≥ 对应行长，`ntok<0` 报错，`ntok==0` 空操作，grid 溢出（`ntok*n_heads>2^31-1`）
报错，空指针报错。

### 11.2 实现要点

- **grid 展开**：`grid.x = ntok * n_heads`（`blockIdx.x = t*n_heads + h`），`block=512`（16 warp，与旧 fast
  核一致），`shared=16,512 B`（`sh_m[16] sh_l[16] sh_acc[16*256]`）。旧路径每 token 仅 `n_heads` 个 block
  （16/2/256 时 16/56 SM 活跃），批量后 112 个驻留 block（2 block/SM × 56 SM）在全部 SM 并发。
- **逐位一致路径选择**（每 block 逐 token 与旧 host 判定一致）：`fast_ok = head_dim%4==0 && n_pos>8 &&
  q_t/keys/values 16B 对齐 && kv_stride%4==0`。`fast` 块进入 `full_attn_batch_fast_kernel<VEC,FULL>`
  （`head_dim<=128` → VEC=1；`129..256` → VEC=2；`head_dim==128/256` → FULL=true），其 q 寄存器装载、
  float4 K/V 读取、点积累加与 `__shfl_xor_sync` 归约、在线 softmax \((m,l,acc)\) 更新、shared 合并
  `w=0..15` 顺序与 `res=numer/denom; y=res/(1+expf(-gate))` 表达式与 `gpu_ops.cu` 旧核完全同序；
  仅将 `q/gate/y` 基址换成 token 行、`n_pos` 加上 `pos_base+t+1`、`row_stride` 参数化为 `kv_stride`。
- **通用回退**：`n_pos<=8`、`head_dim%4!=0`、未对齐（q 行或 keys/values/kv_stride）的 token 在同一 kernel
  内调用 `__noinline__ full_attn_batch_generic_token`——与 `full_attn_generic_kernel`（`dm=nullptr`）
  同序的逐线程一维点积/三遍遍历算法（含 any_masked 稠密回退分支以保持极端输入行为），`__noinline__`
  避免抬高快路径寄存器。
- **ptxas（独立 clean 构建，`/usr/local/cuda/bin/cuobjdump --dump-resource-usage`）**：批量快核 4 个实例
  `<1,true>/<1,false>/<2,true>/<2,false>` 均为 **REG 64 / STACK 0 / LOCAL 0 / SHARED 16512**，0 spill；
  旧 `full_attn_fast_kernel` 同 4 实例为 42/40/48/47 regs、同 16512 B。SM75 每 SM 1024 线程上限下
  512 线程/block 最多 2 block/SM，64 regs 恰满足 2 block/SM（64×512×2=65,536），驻留度与旧核相同。

### 11.3 逐位验证（`pt10_test_full_attn_batch`，独占 GPU0，前后四卡 0 MiB）

23 组（含 ntok=0 空操作）：`ntok=0/1/2/3/6/7/8/9/10/12/16/24/32/64`，`pos_base=0/20/30/40/50/100/2040`；
几何 `16/2/256`（真实）、`8/2/128`、`4/2/128`、`4/4/64`、`12/3/100`（VEC1 nonfull）、`2/1/132`
（VEC2 nonfull）、`4/2/6`（hd%4!=0 全 generic）、`2/1/8`；混合段（n_pos 1..8 generic 前缀 + 快速尾部）、
全部 fast、n_pos 2041..2048；gate amp=12；非默认 stride（q/gate/y/kv padding 分别 16/8/20/4、12/4/8/4、
4/0/0/0）；q 基址 +4B 未对齐（全 generic）；`kv_stride=257`（非 4 倍数 → 全 generic）；自定义非默认
CUDA stream。全部 `bit_diff=0 max_abs=0.000e+00 nonfinite=0 pad_bad=0`；y 行 padding 哨兵未被越界写。
错误行为：旧 API 3 项（hd=512、heads%kv!=0、n_pos=0）与新 API 10 项（n_heads=0、heads%kv!=0、hd=300、
hd=512、ntok=-1、q/gate/y/kv_stride 过小、null q）均抛 `Error::InvalidArgument`；`ntok=0` 合法调用不写内存。
回归：`pt10_test_kernels` rc=0 PASS 0 failures；不变量快照 `/public/src/pt10-m10attn-base`（= T-54 基线
快照 + 本任务 7 文件）clean 构建 58/58 ALL OK，`pt10_test_gpu_ops` 合成 rc=77（ctest Skipped，0 failures）、
`pt10_test_full_attn_batch` Passed、`pt10_test_kernels` Passed。

### 11.4 实测性能（`pt10_probe` 3 轮 `--iters 20`，独占 GPU0，前/后四卡 0 MiB）

几何 16/2/256、`pos_base=0`、keys/values 预填 `ntok` 行；`loop_ms` = 逐 token `gpu_full_attn(t+1)` 整段，
`batch_ms` = 单次 `gpu_full_attn_batch_dense`；每轮计时后设备输出逐位比较 `bit_diff=0`。
逻辑 bytes = `4*n_heads*head_dim*ntok*(ntok+1)`（每 q head 重复读 K+V 的 GQA 逻辑口径，同 §4.2，
故 GB/s 可高于实测峰值，仅作同口径对照）。

| ntok | loop_ms（r1/r2/r3，中位） | batch_ms（r1/r2/r3，中位） | 加速比（每轮 / 中位） |
|---|---|---|---|
| 256 | 3.3314 / 3.3846 / 3.3914（3.3846） | 0.9387 / 0.9543 / 0.9496（0.9496） | 3.549 / 3.547 / 3.571×（中位 3.549×） |
| 512 | 9.1680 / 9.2338 / 9.2371（9.2338） | 3.1432 / 3.1227 / 3.1257（3.1257） | 2.917 / 2.957 / 2.955×（中位 2.955×） |
| 1024 | 30.2737 / 30.2574 / 30.2895（30.2737） | 12.3641 / 12.3952 / 12.3472（12.3641） | 2.449 / 2.441 / 2.453×（中位 2.449×） |
| 2048 | 130.8448 / 130.7959 / 130.8901（130.8448） | 51.2471 / 51.7864 / 52.1495（51.7864） | 2.553 / 2.526 / 2.510×（中位 2.526×） |

3 轮 probe 墙钟 15.35/15.32/15.34 s（`/usr/bin/time`，RSS ≈ 275 MiB），peak_read 384.78/392.46/392.81 GB/s；
每轮 4 个 N 的 `bit_diff=0`。结论：N=256/512/1024/2048 全部 ≥1.8× 目标；N=512 2.96×、N=2048 2.53× 达
2.5× 理想值，N=1024 2.45× 略低于 2.5×（−2%）。未达理论 7×（16→112 驻留 block）的原因是每 block 计算
受 expf/共享读带宽/延迟限制且随 n_pos 线性增长，batch 内长短块调度仍有尾效应；未再做 block 映射反转等
微调（先交付简单 (t,h) grid 与实测）。

### 11.5 限制与后续集成点（T-61 / 模型侧，不在本任务范围）

- 仅 dense；QSA 稀疏尾 token 保持逐 token `gpu_full_attn(dmask)`，模型侧应对 `dmask==nullptr` 的前缀
  token 批量调用、稀疏 token 逐 token（见 `gpu_forward_fast.cu:1674 full_attn_batch_step` 的循环）。
- 模型集成调用示例：`gpu_full_attn_batch_dense(pre_.q_buf, q_dim, sd_.keys, sd_.values, kv_dim, n_heads,
  n_kv_heads, hd, pre_.gate_buf, q_dim, pre_.y, q_dim, n_dense_tok, pos_base + t_begin, nullptr)`，
  其中 `pre_.q_buf/gate_buf/y` 行距 q_dim、`sd_.keys/values` 行距 `n_kv_heads*hd`，故 `y` 逐位不变。
  预期省去逐 token 注意力循环 (loop−batch)×10 层 ≈ N=2048 时约 0.8 s（10×79.1 ms，probe 几何外推，
  模型真实收益由 M10-0 profiling/T-57 与集成后实测确认）。
- `kv_stride` 非 4 的倍数时整批走通用标量路径（float4 需 16B 对齐），此时不与旧 fast 路径同舍入；
  真实模型紧邻布局不受影响（hd%4==0 时 `kv_dim=n_kv_heads*hd` 必为 4 的倍数）。
- 未在 T-56 中修改模型/TP/Engine；TP 路径 FullAttn 批量集成另案。
