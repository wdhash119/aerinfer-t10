// SPDX-License-Identifier: Apache-2.0
// 真实 GGUF 权重表后端实现（M2-1）：按需解码 + 单窗口缓存 + 张量对账。
// 名字一律来自 ArchAdapter::tensor_name / required_cpu_tensors；本文件不出现任何
// 具体模型名字符串分支。
#include "real_weights.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "geom.hpp"
#include "pt10/tensor.hpp"

namespace pt10::model {
namespace {

/// 把 decode_to_cpu 的字节流解释成 F32 行主序 Matrix。
/// 块量化张量解码后已是 F32（decode_to_cpu 的输出约定）；F16/BF16 原始类型逐元素转 F32。
Matrix to_f32_matrix(const CpuTensor& t, std::uint64_t rows, std::uint64_t cols) {
  Matrix m;
  m.rows = rows;
  m.cols = cols;
  const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  m.data.resize(total);
  switch (t.dtype) {
    case DType::F32: {
      if (t.bytes.size() != total * sizeof(float)) {
        throw Error(Error::Code::Contract, "real-weights: decoded byte size mismatch",
                    t.name + " bytes=" + std::to_string(t.bytes.size()) + " expected=" +
                        std::to_string(total * sizeof(float)));
      }
      std::memcpy(m.data.data(), t.bytes.data(), total * sizeof(float));
      break;
    }
    case DType::F16: {
      const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(t.bytes.data());
      for (std::size_t i = 0; i < total; ++i) m.data[i] = f16_to_f32(src[i]);
      break;
    }
    case DType::BF16: {
      const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(t.bytes.data());
      for (std::size_t i = 0; i < total; ++i) {
        // BF16 -> F32：高 16 位左移 16 位。
        std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        float out;
        std::memcpy(&out, &bits, sizeof(out));
        m.data[i] = out;
      }
      break;
    }
    default:
      throw Error(Error::Code::Unsupported, "real-weights: unsupported decoded dtype",
                  t.name + " (" + to_string(t.dtype) + ")");
  }
  return m;
}

}  // namespace

GgufWeightTable::GgufWeightTable(const std::string& bundle_path, const Options& opts)
    : opts_(opts) {
  bundle_ = GgufBundle::open(bundle_path);
  // Profile 来自 text 分片（primary）的 metadata；qwen4exp 键集与 model.cpp 一致。
  profile_ = arch::profile_from_gguf(bundle_.primary());
  adapter_ = arch::create_adapter(profile_.kind);
  specs_ = required_cpu_tensors(profile_, *adapter_);
  // token_embd 常驻名（CpuReferenceModel::forward 跨 token 循环持有其引用）。
  tok_emb_name_ = adapter_->tensor_name(profile_, 0, arch::TensorRole::TokenEmbedding);
}

bool GgufWeightTable::is_layer_tensor(std::string_view name) const {
  // 层张量名形如 "blk.<n>.<role>..."；全局张量（token_embd / lm_head / output_hc_*）
  // 没有 "blk." 前缀。用 required_cpu_tensors 的枚举反查最稳：枚举里层张量的名字
  // 一定含 ".blk." 或 "blk." 前缀（由 adapter::tensor_name 决定）。这里只做字符串判断：
  // 名字以 "blk." 开头 => 层张量。
  return name.size() >= 4 && name.compare(0, 4, "blk.") == 0;
}

Matrix GgufWeightTable::decode_f32(const std::string& name) const {
  // 从枚举拿 (rows, cols)，与 CpuReferenceModel 的 need_matrix 校验一致。
  const TensorSpec* spec = nullptr;
  for (const TensorSpec& s : specs_) {
    if (s.name == name) {
      spec = &s;
      break;
    }
  }
  if (spec == nullptr) {
    // 不在 required 枚举里：返回空 Matrix（find 会据此返回 nullptr，让
    // read_vector_optional 的可选语义生效；need_matrix 会对必需张量抛 missing）。
    return Matrix{};
  }
  CpuTensor t = bundle_.decode_to_cpu(name);
  return to_f32_matrix(t, spec->rows, spec->cols);
}

const Matrix* GgufWeightTable::find(std::string_view tensor_name) const {
  // 0) token_embd 常驻：CpuReferenceModel::forward 的 tok_emb 引用跨整个 token 循环持有
  //    （model.cpp:718），若被层窗口淘汰会 use-after-free（实测 2-token prompt 爆炸到 1e17）。
  //    单独存储于 tok_emb_resident_，不参与 cache_ 淘汰；全程有效。
  if (tensor_name == tok_emb_name_) {
    if (tok_emb_resident_ == nullptr) {
      tok_emb_resident_ = std::make_unique<Matrix>(decode_f32(std::string(tensor_name)));
    }
    return tok_emb_resident_.get();
  }
  // 1) 缓存命中：直接返回。Entry 本体堆分配，返回的 &e->matrix 地址稳定。
  for (const std::unique_ptr<Entry>& e : cache_) {
    if (e->name == tensor_name) return &e->matrix;
  }
  // 2) 未命中：判断张量类别，执行窗口管理。
  //    窗口语义：缓存只保留「最近请求的一层」或「全局组」，二者不共存。
  //      - 同层内：多个张量共存（避免反复重解码，且先前返回的指针保持有效）。
  //      - 全局组内（output_hc_up/down/norm、lm_head 等）：共存。CpuReferenceModel 的
  //        final mixer hc_read 同一次调用里先取 output_hc_up 再取 output_hc_down，
  //        若全局张量互相 clear 会释放先前返回的引用（ASan heap-use-after-free）。
  //      - 层↔全局切换：移除对方组，保留自己组。
  //    token_embd 不在此列（已常驻，全程有效）。
  const bool layer = is_layer_tensor(tensor_name);
  if (layer) {
    const std::string req_prefix = std::string(tensor_name.substr(0, tensor_name.find('.', 4) + 1));
    // 移除所有全局张量 + 非当前层的层张量，保留当前层。
    cache_.erase(std::remove_if(cache_.begin(), cache_.end(),
                                [&](const std::unique_ptr<Entry>& e) {
                                  if (!is_layer_tensor(e->name)) return true;  // 全局：移除
                                  return e->name.compare(0, req_prefix.size(), req_prefix) != 0;
                                }),
                 cache_.end());
    // 当前层（req_prefix）的张量保留，追加新张量。
  } else {
    // 全局张量：移除所有层张量，保留全局组（全局之间共存）。
    cache_.erase(std::remove_if(cache_.begin(), cache_.end(),
                                [&](const std::unique_ptr<Entry>& e) {
                                  return is_layer_tensor(e->name);
                                }),
                 cache_.end());
  }
  // 3) 解码并插入缓存（空 Matrix = 不在 required 枚举，不缓存，返回 nullptr）。
  Matrix m = decode_f32(std::string(tensor_name));
  if (m.data.empty() && m.rows == 0 && m.cols == 0) return nullptr;
  auto entry = std::make_unique<Entry>();
  entry->name = std::string(tensor_name);
  entry->matrix = std::move(m);
  cache_.push_back(std::move(entry));
  return &cache_.back()->matrix;
}

GgufWeightTable::TensorAudit GgufWeightTable::audit() const {
  TensorAudit a;
  a.total = specs_.size();
  // 注意：不能用 bundle_.tensors() 的返回值建索引——tensors() 返回 vector<TensorInfo> 值，
  // 临时 vector 析构后 &ti 悬空（gdb 实测 SIGSEGV）。用 bundle_.find(name) 逐张量查，
  // 返回的 const TensorInfo* 指向 bundle_ 内部稳定存储。
  for (const TensorSpec& spec : specs_) {
    const TensorInfo* ti = bundle_.find(spec.name);
    if (ti == nullptr) {
      ++a.missing;
      a.missing_names.push_back(spec.name);
      continue;
    }
    ++a.hit;
    // shape 对账：dims[0] = cols（每行元素数）、dims[1] = rows（行数）。
    // MoE 专家张量在真实 bundle 里是 3D [hidden, intermediate, experts]（如
    // [2048,512,256]），而 required_cpu_tensors 期望 2D 摊平 [hidden, experts*intermediate]
    // （[2048,131072]）——decode_to_cpu 输出线性 F32 流，总元素数一致，2D 解读只是 reshape，
    // 数学等价。因此 3D 张量按「dims 乘积 == rows*cols」视为匹配，不记 shape_mismatch。
    if (ti->shape.dims.size() >= 2) {
      std::uint64_t prod = 1;
      for (std::uint64_t d : ti->shape.dims) prod *= d;
      if (prod != spec.rows * spec.cols) {
        a.shape_mismatch.push_back(spec.name + " got=[");
        for (std::size_t d = 0; d < ti->shape.dims.size(); ++d) {
          if (d) a.shape_mismatch.back() += ",";
          a.shape_mismatch.back() += std::to_string(ti->shape.dims[d]);
        }
        a.shape_mismatch.back() += "] expected=[" + std::to_string(spec.cols) + "," +
                                std::to_string(spec.rows) + "]";
      }
    } else if (!ti->shape.dims.empty()) {
      // 1D 张量（norm 权重等）：nelement 对账。
      if (ti->shape.nelement() != spec.rows * spec.cols) {
        a.shape_mismatch.push_back(spec.name + " nelement=" +
                                   std::to_string(ti->shape.nelement()) + " expected=" +
                                   std::to_string(spec.rows * spec.cols));
      }
    }
    // dtype 对账：F32/F16/BF16/块量化可解码；其他类型如实记录。
    if (ti->dtype != DType::F32 && ti->dtype != DType::F16 && ti->dtype != DType::BF16 &&
        !dtype_is_block_quantized(ti->dtype)) {
      a.dtype_mismatch.push_back(spec.name + " dtype=" + to_string(ti->dtype));
    }
  }
  return a;
}

const TensorSpec* GgufWeightTable::spec(std::string_view tensor_name) const {
  for (const TensorSpec& s : specs_) {
    if (s.name == tensor_name) return &s;
  }
  return nullptr;
}

bool GgufWeightTable::raw_view(std::string_view tensor_name, RawWeightView& out) const {
  const TensorInfo* ti = bundle_.find(tensor_name);
  if (ti == nullptr || ti->n_bytes == 0) return false;
  const std::vector<GgufFile>& parts = bundle_.parts();
  if (ti->part_index < 0 || static_cast<std::size_t>(ti->part_index) >= parts.size()) return false;
  const GgufFile& part = parts[static_cast<std::size_t>(ti->part_index)];
  RawFileMap* map = nullptr;
  auto it = raw_maps_.find(part.path());
  if (it == raw_maps_.end()) {
    auto up = std::make_unique<RawFileMap>();
    up->open(part.path());
    map = up.get();
    raw_maps_.emplace(part.path(), std::move(up));
  } else {
    map = it->second.get();
  }
  if (ti->file_offset > map->size() || ti->n_bytes > map->size() - ti->file_offset) {
    throw Error(Error::Code::Io, "real-weights: raw view out of mmap bounds", ti->name);
  }
  std::uint64_t rows = 0, cols = 0;
  if (const TensorSpec* sp = spec(tensor_name)) {
    rows = sp->rows;
    cols = sp->cols;
  } else {
    if (ti->shape.dims.empty()) return false;
    cols = ti->shape.dims[0];
    const std::uint64_t nelem = ti->shape.nelement();
    if (cols == 0 || nelem % cols != 0) return false;
    rows = nelem / cols;
  }
  out.data = map->base() + ti->file_offset;
  out.n_bytes = static_cast<std::size_t>(ti->n_bytes);
  out.dtype = ti->dtype;
  out.rows = rows;
  out.cols = cols;
  return true;
}

void GgufWeightTable::RawSliceView::pack_rows(std::uint8_t* dst) const {
  if (dst == nullptr) {
    throw Error(Error::Code::InvalidArgument, "real-weights: pack_rows null dst",
                "local_rows=" + std::to_string(local_rows));
  }
  if (!valid()) {
    throw Error(Error::Code::Contract, "real-weights: pack_rows invalid slice");
  }
  for (std::uint64_t r = 0; r < local_rows; ++r) {
    const std::uint8_t* src = base + (rows_begin + r) * src_row_bytes + col_byte_offset;
    std::memcpy(dst + r * row_bytes, src, static_cast<std::size_t>(row_bytes));
  }
}

bool GgufWeightTable::raw_slice_view(std::string_view tensor_name, std::uint64_t rows_begin,
                                     std::uint64_t rows_end, std::uint64_t cols_begin,
                                     std::uint64_t cols_end, RawSliceView& out) const {
  RawWeightView rv;
  if (!raw_view(tensor_name, rv)) return false;
  const std::uint64_t rows = rv.rows;
  const std::uint64_t cols = rv.cols;
  const std::string detail = std::string(tensor_name) + " rows=[" +
                             std::to_string(rows_begin) + "," + std::to_string(rows_end) +
                             ")/" + std::to_string(rows) + " cols=[" +
                             std::to_string(cols_begin) + "," + std::to_string(cols_end) +
                             ")/" + std::to_string(cols);
  if (rows_begin >= rows_end || rows_end > rows || cols_begin >= cols_end || cols_end > cols) {
    throw Error(Error::Code::Contract, "real-weights: TP raw slice range out of bounds", detail);
  }
  const std::size_t block_elems = dtype_block_elements(rv.dtype);
  const std::size_t block_bytes = dtype_block_bytes(rv.dtype);
  const std::size_t src_row_bytes = dtype_row_bytes(rv.dtype, cols);
  if (src_row_bytes == 0 || block_elems == 0 || block_bytes == 0) {
    throw Error(Error::Code::Unsupported, "real-weights: TP raw slice dtype unsupported",
                detail + " dtype=" + to_string(rv.dtype));
  }
  if (static_cast<std::size_t>(rv.n_bytes) != src_row_bytes * rows) {
    throw Error(Error::Code::Contract, "real-weights: TP raw slice tensor byte mismatch", detail);
  }
  // 量化列切片必须落在 block 边界（不能把 block 从中间劈开）。
  if (dtype_is_block_quantized(rv.dtype) &&
      (cols_begin % block_elems != 0 || cols_end % block_elems != 0)) {
    throw Error(Error::Code::Contract,
                "real-weights: quantized TP col slice not block aligned",
                detail + " block_elems=" + std::to_string(block_elems));
  }
  const std::uint64_t local_cols = cols_end - cols_begin;
  const std::uint64_t local_rows = rows_end - rows_begin;
  if (local_cols % block_elems != 0) {
    throw Error(Error::Code::Contract, "real-weights: TP slice cols not block aligned", detail);
  }
  const std::size_t row_bytes = dtype_row_bytes(rv.dtype, local_cols);
  if (row_bytes != (local_cols / block_elems) * block_bytes) {
    throw Error(Error::Code::Contract, "real-weights: TP slice row bytes mismatch", detail);
  }
  out = RawSliceView{};
  out.base = static_cast<const std::uint8_t*>(rv.data);
  out.n_bytes = rv.n_bytes;
  out.dtype = rv.dtype;
  out.total_rows = rows;
  out.total_cols = cols;
  out.rows_begin = rows_begin;
  out.rows_end = rows_end;
  out.cols_begin = cols_begin;
  out.cols_end = cols_end;
  out.src_row_bytes = src_row_bytes;
  out.row_bytes = row_bytes;
  out.local_rows = local_rows;
  out.local_cols = local_cols;
  out.col_byte_offset = (cols_begin / block_elems) * block_bytes;
  out.contiguous = (cols_begin == 0 && cols_end == cols);
  return true;
}

std::vector<std::string> GgufWeightTable::cached_names() const {
  std::vector<std::string> out;
  out.reserve(cache_.size());
  for (const std::unique_ptr<Entry>& e : cache_) out.push_back(e->name);
  return out;
}

std::size_t GgufWeightTable::cached_bytes() const {
  std::size_t bytes = 0;
  for (const std::unique_ptr<Entry>& e : cache_) bytes += e->matrix.data.size() * sizeof(float);
  return bytes;
}

}  // namespace pt10::model