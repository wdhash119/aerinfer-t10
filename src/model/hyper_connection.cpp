// SPDX-License-Identifier: Apache-2.0
// Hyper-connection（HC）CPU 参考实现。
// provenance / 依据：ninfer-t10（Apache-2.0）。以下公式与语义逐条给出上游 文件:行号（均已 grep 定位后小片段读取核实）：
//   - 契约公式与 FP64 oracle 定义：ninfer-t10 include/ninfer/ops/hyper_connection.h:13-42（doc block）。
//     逐条对应：
//       :16-17    残差流形态 "the residual is a stack of `streams` copies of the hidden width, and
//                 each block reads one mixed input from it and writes its output back into every
//                 stream with a per-stream weight"
//       :19-24    stack [hidden,streams,tokens]/norm/down/up/inject 的存储几何与各自行列尺寸
//       :24-26    n = streams；xs = stack[:, :, t] 按流主序拉平
//       :28       xn[c,d]  = xs[c,d] / sqrt(mean_d xs[c,d]^2 + eps) * (offset + norm[c*hidden + d])
//       :29       lo       = silu((down . xn) / n)                       (lowrank)
//       :30       gate     = sigmoid(up . lo)                            (streams * hidden)
//       :31       mixed[d] = (1/n) * sum_c gate[c*hidden + d] * xn[c, d]  (hidden, BF16 落值)
//       :32-33    inject[c]= 2 * sigmoid((inject . xn)[c] / n)            (streams, FP32)
//       :35       offset 取 1（unit_offset）或 0（存乘法 gamma）；本实现取 1，见下面 norm_unit_offset
//       :36-37    write:  stack[c, d] += y[d] * inject[c]
//       :37-39    oracle 用 FP64 从被表示的输入求值；mixed 按 BF16 落值后比较，inject 与 stack 按 FP32
//     read/write 的 C++ 声明在同文件 :70-73（hyper_connection_read）与 :75-76（hyper_connection_write）。
//   - offset=1 的依据：ninfer-t10 src/models/qwen4_exp/config.h:118 声明 norm_unit_offset = true。
//   - 张量命名与行带划分：ninfer-t10 src/models/qwen4_exp/load/gguf_plan.cpp:364-396（plan_hc）：
//     norm.weight [width] :367、up.weight [width, lowrank] :372、down.weight [lowrank, width] :387；
//     inject 存在时用 down_inject.weight [lowrank+hc_count, width] :378，前 lowrank 行是 down :379、
//     后 hc_count 行是 inject :381；width = hc_count*hidden。stored 前缀 output_hc_ / hc_attn_ /
//     hc_ffn_ 见同文件 :576 / :580 / :581。
//   - 残差流初始化（每 token 把 embedding 复制到每个 stream）：ninfer-t10 include/ninfer/ops/
//     hyper_connection.h:88-90（hyper_connection_expand(x, stack, stream)，注释 "The stack's start
//     (transformers repeats the embedding into every stream): stack[c, d] = x[d] for each stream c"）；
//     流形态本身见上面 :16-17。MTP 变体（embedding + mtp stream 之和）在同文件 :92-98。
// 注意：GPU 实现把 mixed 落为 BF16（hyper_connection.h:31 的 "BF16 [hidden, tokens]" 与 :38 的
// "mixed is compared after its BF16 store"）；CPU 参考全程 FP32（数值门容差见 CONTRACTS 三·1 的 1e-2）。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "model.hpp"

namespace pt10::model {

void hyper_connection_read_cpu(std::uint32_t streams, std::uint32_t hidden, std::uint32_t lowrank,
                               const float* stack, const float* norm, const float* down,
                               const float* up, const float* inject_rows, float eps,
                               std::vector<float>& mixed_out, std::vector<float>* inject_out) {
  if (streams == 0 || hidden == 0 || lowrank == 0 || stack == nullptr || norm == nullptr ||
      down == nullptr || up == nullptr) {
    throw Error(Error::Code::Contract, "hc read: invalid geometry or null matrix");
  }
  const std::size_t width = static_cast<std::size_t>(streams) * hidden;
  const float n = static_cast<float>(streams);
  const float offset = 1.0f;  // unit_offset = true（ninfer-t10 src/models/qwen4_exp/config.h:118）

  // xn[c, d] = xs[c, d] * rsqrt(mean_d xs[c,d]^2 + eps) * (offset + norm[c*hidden + d])
  std::vector<float> xn(width, 0.0f);
  for (std::uint32_t c = 0; c < streams; ++c) {
    const float* xs = stack + static_cast<std::size_t>(c) * hidden;
    float sum = 0.0f;
    for (std::uint32_t d = 0; d < hidden; ++d) sum += xs[d] * xs[d];
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(hidden) + eps);
    float* dst = xn.data() + static_cast<std::size_t>(c) * hidden;
    const float* gamma = norm + static_cast<std::size_t>(c) * hidden;
    for (std::uint32_t d = 0; d < hidden; ++d) dst[d] = xs[d] * inv * (offset + gamma[d]);
  }

  // lo = silu((down . xn) / n)，down 形状 [lowrank, width]
  std::vector<float> lo(static_cast<std::size_t>(lowrank), 0.0f);
  for (std::uint32_t r = 0; r < lowrank; ++r) {
    const float* row = down + static_cast<std::size_t>(r) * width;
    float acc = 0.0f;
    for (std::size_t i = 0; i < width; ++i) acc += row[i] * xn[i];
    lo[r] = silu_cpu(acc / n);
  }

  // gate = sigmoid(up . lo)，up 形状 [width, lowrank]
  std::vector<float> gate(width, 0.0f);
  for (std::size_t i = 0; i < width; ++i) {
    const float* row = up + i * lowrank;
    float acc = 0.0f;
    for (std::uint32_t r = 0; r < lowrank; ++r) acc += row[r] * lo[r];
    gate[i] = sigmoid_cpu(acc);
  }

  // mixed[d] = (1/n) * sum_c gate[c*hidden + d] * xn[c, d]
  mixed_out.assign(hidden, 0.0f);
  for (std::uint32_t c = 0; c < streams; ++c) {
    const float* g = gate.data() + static_cast<std::size_t>(c) * hidden;
    const float* x = xn.data() + static_cast<std::size_t>(c) * hidden;
    for (std::uint32_t d = 0; d < hidden; ++d) {
      mixed_out[d] += g[d] * x[d];
    }
  }
  for (std::uint32_t d = 0; d < hidden; ++d) mixed_out[d] /= n;

  if (inject_rows != nullptr && inject_out != nullptr) {
    // inject[c] = 2 * sigmoid((inject_row_c . xn) / n)，inject_rows 形状 [streams, width]
    inject_out->assign(streams, 0.0f);
    for (std::uint32_t c = 0; c < streams; ++c) {
      const float* row = inject_rows + static_cast<std::size_t>(c) * width;
      float acc = 0.0f;
      for (std::size_t i = 0; i < width; ++i) acc += row[i] * xn[i];
      (*inject_out)[c] = 2.0f * sigmoid_cpu(acc / n);
    }
  }
}

void hyper_connection_write_cpu(std::uint32_t streams, std::uint32_t hidden,
                                std::vector<float>& stack, const float* y, const float* inject) {
  if (streams == 0 || hidden == 0 || y == nullptr || inject == nullptr) {
    throw Error(Error::Code::Contract, "hc write: invalid geometry or null operand");
  }
  if (stack.size() != static_cast<std::size_t>(streams) * hidden) {
    throw Error(Error::Code::Contract, "hc write: stack size mismatch",
                std::to_string(stack.size()) + " vs " + std::to_string(streams * hidden));
  }
  // write: stack[c, d] += y[d] * inject[c]
  for (std::uint32_t c = 0; c < streams; ++c) {
    float* s = stack.data() + static_cast<std::size_t>(c) * hidden;
    const float w = inject[c];
    for (std::uint32_t d = 0; d < hidden; ++d) s[d] += y[d] * w;
  }
}

}  // namespace pt10::model
