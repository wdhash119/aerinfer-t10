// SPDX-License-Identifier: Apache-2.0
// src/model/gpu_ple.cu — M4-5 PLE 接入单卡 GPU fast 前向的实现（owner: worker-ple，见 gpu_ple.hpp）。
//
// 语义逐项对齐 src/ple/ple_forward.hpp（ninfer-t10 provenance 见该文件头注）：
//   * row id：ple_ngram_row_ids（host，推进 PleNgramContext，EOS 截断）；
//   * 查表：GgufWeightTable::raw_view("per_layer_token_embd.weight") 的 mmap 字节 → 只读选中行
//     的 entry_bytes 到 device 解码（ple::gpu::lookup_rows_raw_device，不同整表 decode）；
//   * 投影 + 注入：ple::gpu::PleGpuInjector（groupnorm/unit_offset、signed-sqrt gate、
//     norm_conv、depthwise dilated conv+SiLU、stack += G+conv、history 推进）；
//   * 权重：真实 bundle 走 raw_view 的原始字节（BF16 key/value、F32 norms、F16 conv），
//     kernel 内按 dtype 解码；合成 WeightTable 走 find() 的 F32 Matrix。
#include "gpu_ple.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "geom.hpp"
#include "ple_forward.hpp"
#include "pt10/arch.hpp"
#include "pt10/ple.hpp"
#include "pt10/types.hpp"
#include "real_weights.hpp"

namespace pt10::model {
namespace {

using ple::gpu::PleGpuDType;
using ple::gpu::PleGpuParams;
using ple::gpu::PleGpuWeights;
using ple::gpu::PleGpuWeightsSource;

// qwen4exp PLE 语义常量（与阶段 A / tests/ple 真实几何一致）：
//   taps = profile.ple.conv_kernel（真实 4）；history 长度 (taps-1)*dilation = 9 ⇒ dilation = 3；
//   eps = 1e-6（PleInjectWeightsF32 默认）；unit_offset = true（qwen4exp 默认）。
constexpr std::uint32_t kPleDilation = 3;
constexpr float kPleEps = 1.0e-6f;
constexpr const char* kPleTableTensorName = "per_layer_token_embd.weight";

struct LoadedWeight {
  const void* data = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  PleGpuDType dtype = PleGpuDType::F32;
};

PleGpuDType map_dtype(DType dt, const std::string& name) {
  switch (dt) {
    case DType::F32:
      return PleGpuDType::F32;
    case DType::BF16:
      return PleGpuDType::BF16;
    case DType::F16:
      return PleGpuDType::F16;
    default:
      throw Error(Error::Code::Unsupported, "gpu_ple: unsupported PLE weight dtype",
                  name + " dtype=" + to_string(dt));
  }
}

LoadedWeight load_ple_weight(const WeightTable& table, const GgufWeightTable* gwt,
                             const std::string& name, const char* what) {
  LoadedWeight out;
  if (gwt != nullptr) {
    GgufWeightTable::RawWeightView rv;
    if (!gwt->raw_view(name, rv)) {
      throw Error(Error::Code::Contract, "gpu_ple: missing PLE weight tensor",
                  name + " (" + what + ")");
    }
    out.data = rv.data;
    out.rows = rv.rows;
    out.cols = rv.cols;
    out.dtype = map_dtype(rv.dtype, name);
    return out;
  }
  const Matrix* m = table.find(name);
  if (m == nullptr || !m->valid()) {
    throw Error(Error::Code::Contract, "gpu_ple: missing PLE weight tensor",
                name + " (" + what + ")");
  }
  out.data = m->data.data();
  out.rows = m->rows;
  out.cols = m->cols;
  out.dtype = PleGpuDType::F32;
  return out;
}

}  // namespace

bool gpu_ple_env_enabled() {
  const char* e = std::getenv("PT10_GPU_PLE");
  if (e == nullptr || e[0] == '\0') return false;
  return std::strcmp(e, "0") != 0;
}

GpuPleRuntime::GpuPleRuntime() = default;
GpuPleRuntime::~GpuPleRuntime() = default;

GpuPleRuntime::Layer* GpuPleRuntime::find_layer(std::uint32_t layer) noexcept {
  for (auto& lp : layers_) {
    if (lp != nullptr && lp->layer == layer) return lp.get();
  }
  return nullptr;
}

bool GpuPleRuntime::has_layer(std::uint32_t layer) const noexcept {
  for (const auto& lp : layers_) {
    if (lp != nullptr && lp->layer == layer) return true;
  }
  return false;
}

std::size_t GpuPleRuntime::weights_device_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& lp : layers_) {
    if (lp != nullptr) total += lp->weights.device_bytes();
  }
  return total;
}

std::size_t GpuPleRuntime::history_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& lp : layers_) {
    if (lp != nullptr) total += lp->history_floats * sizeof(float);
  }
  return total;
}

void GpuPleRuntime::begin(const GpuModelGeom& g, const arch::Profile& p, const WeightTable& table,
                          const GpuModelState& st, std::uint32_t pos_base) {
  layers_.clear();
  owned_table_.reset();
  table_base_ = nullptr;
  table_rows_ = 0;
  table_cols_ = 0;
  table_entry_bytes_ = 0;
  table_bytes_read_ = 0;

  if (!p.has_ple()) return;
  if (p.layer_has_ple.size() != p.n_layers) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.layer_has_ple size != n_layers",
                std::to_string(p.layer_has_ple.size()) + " vs " + std::to_string(p.n_layers));
  }
  std::vector<std::uint32_t> ple_layers;
  for (std::uint32_t l = 0; l < p.n_layers; ++l) {
    if (p.layer_has_ple[l]) ple_layers.push_back(l);
  }
  if (ple_layers.empty()) return;

  if (!g.hc) {
    throw Error(Error::Code::Contract, "gpu_ple: PLE injection requires the HC residual stack");
  }
  if (p.ple.ngram_size < 2) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.ngram_size < 2",
                std::to_string(p.ple.ngram_size));
  }
  const std::uint32_t taps = p.ple.conv_kernel;
  if (taps == 0) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.conv_kernel == 0");
  }
  const std::int32_t eos = p.ple.eos_token_id;
  if (eos < 0 || static_cast<std::uint32_t>(eos) >= p.vocab) {
    throw Error(Error::Code::Contract, "gpu_ple: profile.ple.eos_token_id invalid",
                std::to_string(eos) + " (vocab=" + std::to_string(p.vocab) + ")");
  }

  // ---- PLE 表字节视图（mmap，不整表 decode）----
  const auto* gwt = dynamic_cast<const GgufWeightTable*>(&table);
  if (const char* path = std::getenv("PT10_GPU_PLE_GGUF"); path != nullptr && path[0] != '\0') {
    owned_table_ = std::make_unique<pt10::ple::PleTable>(
        pt10::ple::PleTable::open_mmap(std::string(path)));
    if (!owned_table_->valid()) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table is not valid", std::string(path));
    }
    table_base_ = owned_table_->host_base();
    table_rows_ = owned_table_->rows();
    table_cols_ = owned_table_->columns();
    table_entry_bytes_ = owned_table_->entry_bytes();
  } else if (gwt != nullptr) {
    GgufWeightTable::RawWeightView rv;
    if (!gwt->raw_view(kPleTableTensorName, rv)) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table tensor not found in bundle",
                  kPleTableTensorName);
    }
    if (rv.dtype != DType::Q8_0 || rv.rows == 0 || rv.cols == 0 || rv.cols % 32 != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table is not Q8_0 with cols%32==0",
                  std::string(kPleTableTensorName) + " dtype=" + to_string(rv.dtype) +
                      " rows=" + std::to_string(rv.rows) + " cols=" + std::to_string(rv.cols));
    }
    const std::size_t expect_entry = static_cast<std::size_t>(rv.cols / 32) * 34;
    if (rv.n_bytes % rv.rows != 0 || rv.n_bytes / rv.rows != expect_entry) {
      throw Error(Error::Code::Contract, "gpu_ple: PLE table row stride mismatch",
                  "n_bytes=" + std::to_string(rv.n_bytes) + " rows=" + std::to_string(rv.rows) +
                      " expected_entry=" + std::to_string(expect_entry));
    }
    table_base_ = rv.data;
    table_rows_ = rv.rows;
    table_cols_ = rv.cols;
    table_entry_bytes_ = expect_entry;
  } else {
    throw Error(Error::Code::Contract,
                "gpu_ple: PT10_GPU_PLE=1 requires GgufWeightTable bundle PLE table or "
                "PT10_GPU_PLE_GGUF path");
  }
  if (table_base_ == nullptr || table_rows_ == 0 || table_cols_ == 0 ||
      table_cols_ % 32 != 0 || table_entry_bytes_ != (table_cols_ / 32) * 34) {
    throw Error(Error::Code::Contract, "gpu_ple: invalid PLE table geometry",
                "rows=" + std::to_string(table_rows_) + " cols=" + std::to_string(table_cols_) +
                    " entry_bytes=" + std::to_string(table_entry_bytes_));
  }

  const bool new_seq = (pos_base == 0) || !st.ple.initialized;
  if (!new_seq && st.ple.layers.size() != ple_layers.size()) {
    throw Error(Error::Code::Contract, "gpu_ple: PLE state layer count mismatch",
                std::to_string(st.ple.layers.size()) + " vs " +
                    std::to_string(ple_layers.size()));
  }

  const auto adapter = arch::create_adapter(p.kind);
  const std::size_t width = static_cast<std::size_t>(g.hc_streams) * g.hidden;
  const std::size_t hist_len = static_cast<std::size_t>(taps - 1) * kPleDilation;
  const std::size_t history_floats = hist_len * width;

  for (std::size_t idx = 0; idx < ple_layers.size(); ++idx) {
    const std::uint32_t l = ple_layers[idx];
    auto lp = std::make_unique<Layer>();
    lp->layer = l;
    lp->ordinal = static_cast<std::uint32_t>(idx);
    lp->eos = eos;
    lp->vocab_size = p.vocab;

    const std::string prefix = layer_prefix_of_layer(p, *adapter, l, g.layer_full[l]);
    const std::string key_name = adapter->tensor_name(p, l, arch::TensorRole::PleRouting);
    const std::string value_name = adapter->tensor_name(p, l, arch::TensorRole::PleDense);
    const std::string norm_key_name = adapter->tensor_name(p, l, arch::TensorRole::PleKeyNorm);
    const std::string norm_conv_name = adapter->tensor_name(p, l, arch::TensorRole::PleValueNorm);
    const std::string conv_name = adapter->tensor_name(p, l, arch::TensorRole::PleConvW);
    // qwen4exp 的 norm_query 是 norm_key 同缀兄弟张量（ArchAdapter 无独立角色）。
    const std::string norm_query_name = prefix + "ple_norm_query.weight";

    const LoadedWeight key = load_ple_weight(table, gwt, key_name, "ple_key");
    const LoadedWeight value = load_ple_weight(table, gwt, value_name, "ple_value");
    const LoadedWeight norm_key =
        load_ple_weight(table, gwt, norm_key_name, "ple_norm_key");
    const LoadedWeight norm_query =
        load_ple_weight(table, gwt, norm_query_name, "ple_norm_query");
    const LoadedWeight norm_conv =
        load_ple_weight(table, gwt, norm_conv_name, "ple_norm_conv");
    const LoadedWeight conv = load_ple_weight(table, gwt, conv_name, "ple_conv1d");

    if (key.rows != width || key.cols == 0) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_key shape mismatch",
                  key_name + " rows=" + std::to_string(key.rows) + " cols=" +
                      std::to_string(key.cols) + " expected rows=" + std::to_string(width));
    }
    const std::uint32_t embed_dim = static_cast<std::uint32_t>(key.cols);
    if (value.rows != g.hidden || value.cols != embed_dim) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_value shape mismatch",
                  value_name + " rows=" + std::to_string(value.rows) + " cols=" +
                      std::to_string(value.cols) + " expected rows=" +
                      std::to_string(g.hidden) + " cols=" + std::to_string(embed_dim));
    }
    const auto check_norm = [&](const LoadedWeight& w, const std::string& name) {
      if (w.rows * w.cols != width) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE norm shape mismatch",
                    name + " rows=" + std::to_string(w.rows) + " cols=" +
                        std::to_string(w.cols) + " expected elements=" + std::to_string(width));
      }
    };
    check_norm(norm_key, norm_key_name);
    check_norm(norm_query, norm_query_name);
    check_norm(norm_conv, norm_conv_name);
    if (conv.rows != width || conv.cols != taps) {
      throw Error(Error::Code::Contract, "gpu_ple: ple_conv1d shape mismatch",
                  conv_name + " rows=" + std::to_string(conv.rows) + " cols=" +
                      std::to_string(conv.cols) + " expected rows=" + std::to_string(width) +
                      " cols=" + std::to_string(taps));
    }

    // n-gram 常量：embed_dim = heads * table_cols；heads = (order-1)*heads_per_ngram。
    if (embed_dim % table_cols_ != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: embed_dim not divisible by PLE table columns",
                  std::to_string(embed_dim) + " vs " + std::to_string(table_cols_));
    }
    const std::uint32_t heads = static_cast<std::uint32_t>(embed_dim / table_cols_);
    const std::uint32_t order = p.ple.ngram_size;
    if (heads == 0 || heads % (order - 1) != 0) {
      throw Error(Error::Code::Contract, "gpu_ple: heads not divisible by (ngram_size-1)",
                  "heads=" + std::to_string(heads) + " order=" + std::to_string(order));
    }
    const std::uint32_t heads_per_ngram = heads / (order - 1);
    lp->embed_dim = embed_dim;
    lp->heads = heads;
    lp->hist_len = hist_len;
    lp->history_floats = history_floats;
    lp->constants =
        pt10::ple::ple_qwen4exp_ngram_constants(p.vocab, order, heads_per_ngram, lp->ordinal);
    if (lp->constants.rows != table_rows_) {
      throw Error(Error::Code::Contract, "gpu_ple: n-gram constants rows != PLE table rows",
                  "derived=" + std::to_string(lp->constants.rows) + " table=" +
                      std::to_string(table_rows_) +
                      " (synthetic small tables need PT10_GPU_PLE_NGRAM_* overrides)");
    }

    lp->params = PleGpuParams{g.hc_streams, g.hidden, embed_dim, taps, kPleDilation, kPleEps, true};

    PleGpuWeightsSource src;
    src.key = pt10::ple::gpu::PleGpuTensor{key.data, key.dtype};
    src.value = pt10::ple::gpu::PleGpuTensor{value.data, value.dtype};
    src.norm_key = pt10::ple::gpu::PleGpuTensor{norm_key.data, norm_key.dtype};
    src.norm_query = pt10::ple::gpu::PleGpuTensor{norm_query.data, norm_query.dtype};
    src.norm_conv = pt10::ple::gpu::PleGpuTensor{norm_conv.data, norm_conv.dtype};
    src.conv = pt10::ple::gpu::PleGpuTensor{conv.data, conv.dtype};
    std::string err;
    if (!lp->weights.upload(lp->params, src, err)) {
      throw Error(Error::Code::Device, "gpu_ple: PLE weight upload failed", err);
    }
    if (!lp->injector.configure(lp->params, lp->weights.view(), err)) {
      throw Error(Error::Code::Device, "gpu_ple: PLE injector configure failed", err);
    }

    if (new_seq) {
      lp->context = pt10::ple::PleNgramContext::sequence_start(lp->constants, eos);
      if (!lp->injector.reset_history(err)) {
        throw Error(Error::Code::Device, "gpu_ple: reset history failed", err);
      }
    } else {
      const GpuModelState::PleLayerState& saved = st.ple.layers[idx];
      if (saved.ngram_previous.size() != static_cast<std::size_t>(order - 1)) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE ngram context size mismatch",
                    "layer=" + std::to_string(l) + " got=" +
                        std::to_string(saved.ngram_previous.size()) +
                        " expected=" + std::to_string(order - 1));
      }
      if (saved.history.size() != history_floats) {
        throw Error(Error::Code::Contract, "gpu_ple: PLE history size mismatch",
                    "layer=" + std::to_string(l) + " got=" + std::to_string(saved.history.size()) +
                        " expected=" + std::to_string(history_floats));
      }
      lp->context.previous = saved.ngram_previous;
      if (history_floats > 0) {
        if (!lp->injector.set_history_from_host(saved.history.data(), err)) {
          throw Error(Error::Code::Device, "gpu_ple: set history failed", err);
        }
      }
    }
    layers_.push_back(std::move(lp));
  }
}

void GpuPleRuntime::inject_token(std::uint32_t layer, std::int32_t token, float* dev_stack) {
  Layer* lp = find_layer(layer);
  if (lp == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_token on non-PLE layer",
                std::to_string(layer));
  }
  if (dev_stack == nullptr) {
    throw Error(Error::Code::Contract, "gpu_ple: inject_token null stack");
  }
  const std::uint32_t heads = lp->heads;
  std::vector<std::uint64_t> ids(heads);
  pt10::ple::PleNgramContext next = lp->context;
  pt10::ple::ple_ngram_row_ids(lp->constants, &token, 1, lp->eos, lp->vocab_size, next,
                               ids.data());
  float* emb = lp->injector.device_emb_scratch();
  std::string err;
  if (!pt10::ple::gpu::lookup_rows_raw_device(table_base_, table_rows_, table_cols_,
                                              table_entry_bytes_, ids.data(), ids.size(), emb,
                                              err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE table row lookup failed", err);
  }
  table_bytes_read_ += ids.size() * table_entry_bytes_;
  lp->context = std::move(next);
  if (!lp->injector.inject_token(dev_stack, emb, err)) {
    throw Error(Error::Code::Device, "gpu_ple: PLE inject_token failed", err);
  }
}

void GpuPleRuntime::commit_to_state(GpuModelState& st) {
  if (layers_.empty()) return;
  std::vector<GpuModelState::PleLayerState> out(layers_.size());
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    Layer& lp = *layers_[i];
    out[i].ngram_previous = lp.context.previous;
    out[i].history.resize(lp.history_floats);
    if (lp.history_floats > 0) {
      std::string err;
      if (!lp.injector.copy_history_to_host(out[i].history.data(), err)) {
        throw Error(Error::Code::Device, "gpu_ple: PLE history copy failed", err);
      }
    }
  }
  st.ple.initialized = true;
  st.ple.layers = std::move(out);
}

}  // namespace pt10::model
