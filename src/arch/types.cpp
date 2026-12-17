// SPDX-License-Identifier: Apache-2.0
// arch.hpp 声明的枚举名表（pt10::arch 命名空间；arch.hpp 只声明了 ModelKind 与 TensorRole 的 to_string）。
//
// 注意（docs/CONTRACTS.md 二·补充 2026-12-17 裁决）：types.hpp 的 DType 自由函数
// （to_string(DType)、dtype_* 等）归 src/tensor/dtype.cpp 唯一实现，本文件不得再定义，
// 否则最终链接会 multiple-definition。本文件只保留 arch.hpp 自己的符号。
#include "pt10/arch.hpp"

namespace pt10::arch {

std::string to_string(ModelKind kind) {
  switch (kind) {
    case ModelKind::Unknown:
      return "Unknown";
    case ModelKind::Qwen4ExpMoE:
      return "Qwen4ExpMoE";
    case ModelKind::Qwen4Dense:
      return "Qwen4Dense";
  }
  return "Unknown";
}

std::string to_string(TensorRole role) {
  switch (role) {
    case TensorRole::TokenEmbedding: return "TokenEmbedding";
    case TensorRole::FinalNorm: return "FinalNorm";
    case TensorRole::LmHead: return "LmHead";
    case TensorRole::AttnQ: return "AttnQ";
    case TensorRole::AttnK: return "AttnK";
    case TensorRole::AttnV: return "AttnV";
    case TensorRole::AttnO: return "AttnO";
    case TensorRole::AttnQNorm: return "AttnQNorm";
    case TensorRole::AttnKNorm: return "AttnKNorm";
    case TensorRole::GdnQkv: return "GdnQkv";
    case TensorRole::GdnConvW: return "GdnConvW";
    case TensorRole::GdnConvB: return "GdnConvB";
    case TensorRole::GdnGate: return "GdnGate";
    case TensorRole::GdnAlog: return "GdnAlog";
    case TensorRole::GdnDown: return "GdnDown";
    case TensorRole::GdnNorm: return "GdnNorm";
    case TensorRole::GdnOut: return "GdnOut";
    case TensorRole::QsaIndexQ: return "QsaIndexQ";
    case TensorRole::QsaIndexK: return "QsaIndexK";
    case TensorRole::QsaIndexNorm: return "QsaIndexNorm";
    case TensorRole::MlpGate: return "MlpGate";
    case TensorRole::MlpUp: return "MlpUp";
    case TensorRole::MlpDown: return "MlpDown";
    case TensorRole::MoeGate: return "MoeGate";
    case TensorRole::MoeExpDown: return "MoeExpDown";
    case TensorRole::MoeExpGateUp: return "MoeExpGateUp";
    case TensorRole::MoeSharedGate: return "MoeSharedGate";
    case TensorRole::MoeSharedUp: return "MoeSharedUp";
    case TensorRole::MoeSharedDown: return "MoeSharedDown";
    case TensorRole::PleConvW: return "PleConvW";
    case TensorRole::PleDense: return "PleDense";
    case TensorRole::PleKeyNorm: return "PleKeyNorm";
    case TensorRole::PleValueNorm: return "PleValueNorm";
    case TensorRole::PleRouting: return "PleRouting";
  }
  return "Unknown";
}

}  // namespace pt10::arch
