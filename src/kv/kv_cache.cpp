// SPDX-License-Identifier: Apache-2.0
// 分页 KV 实现（owner: w-kvple）：block_table + 多 token prefill + view + capacity 报告。
//
// 布局：每个物理 page 在每层都是一段 page_tokens × bytes_per_token 的连续显存；
// 物理页 id p 对应所有层 backing 缓冲里的 [p*page_bytes, (p+1)*page_bytes)。
// 每个 sequence 持有物理页的一段连续区间（free-list 做 first-fit + 合并），
// 因此 seq.block_table[i] == start + i，view() 能把前 L 个 token 作为连续
// TensorRef 暴露给 decode/attention；增长需要迁移时做一次 D2D 拷贝。
#include "pt10/kv.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <sstream>
#include <unordered_map>
#include <utility>

#include "kv_budget.hpp"

namespace pt10::kv {
namespace {

DeviceBuffer alias_buffer(const DeviceBuffer& base, std::size_t offset, std::size_t bytes) {
  return DeviceBuffer(static_cast<char*>(base.data()) + offset, bytes, base.device());
}

std::vector<float> read_values_host(const TensorRef& t, std::uint32_t expected_cols,
                                    const char* what) {
  if (t.shape.ndim() != 2) {
    throw Error(Error::Code::Contract, std::string(what) + ": expected rank-2 tensor {tokens, cols}",
                "got rank " + std::to_string(t.shape.ndim()));
  }
  const std::uint64_t rows = t.shape.dims[0];
  const std::uint64_t cols = t.shape.dims[1];
  if (cols != expected_cols) {
    throw Error(Error::Code::Contract, std::string(what) + ": column mismatch",
                "expected " + std::to_string(expected_cols) + " got " + std::to_string(cols));
  }
  std::size_t elem_bytes = 0;
  if (t.dtype == DType::F32) {
    elem_bytes = 4;
  } else if (t.dtype == DType::F16) {
    elem_bytes = 2;
  } else {
    throw Error(Error::Code::Contract, std::string(what) + ": only F16/F32 inputs are accepted",
                "dtype=" + to_string(t.dtype));
  }
  const std::size_t raw_bytes = static_cast<std::size_t>(rows * cols) * elem_bytes;
  if (t.buf.valid() && t.buf.bytes() < raw_bytes) {
    throw Error(Error::Code::Contract, std::string(what) + ": buffer smaller than shape",
                "need " + std::to_string(raw_bytes) + " B, have " +
                    std::to_string(t.buf.bytes()) + " B");
  }
  std::vector<std::uint8_t> raw(raw_bytes);
  if (raw_bytes > 0) {
    const std::uint8_t* src_ptr = static_cast<const std::uint8_t*>(t.buf.data());
    if (t.buf.device() >= 0) {
      DeviceBuffer alias(t.buf.data(), raw_bytes, t.buf.device());
      copy(alias, raw.data(), CopyKind::DeviceToHost);
    } else {
      if (src_ptr == nullptr) {
        throw Error(Error::Code::Contract, std::string(what) + ": null host pointer");
      }
      std::memcpy(raw.data(), src_ptr, raw_bytes);
    }
  }
  std::vector<float> out(static_cast<std::size_t>(rows * cols));
  if (t.dtype == DType::F32) {
    std::memcpy(out.data(), raw.data(), raw_bytes);
  } else {
    const auto* u16 = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(u16[i]);
  }
  return out;
}

}  // namespace

class KvCache::Impl {
 public:
  Config cfg;
  LayerGeom geom;
  std::vector<std::unique_ptr<DeviceArena>> arenas;
  std::unique_ptr<KvCodec> codec;
  std::size_t bpt = 0;
  std::size_t page_bytes = 0;
  std::size_t page_bytes_per_layer = 0;
  std::uint32_t total_pages = 0;
  std::uint32_t sink_pages = 0;
  std::uint32_t next_seq_id = 1;

  std::vector<DeviceBuffer> layer_buf;  // n_layers × (total_pages * page_bytes)

  // 空闲物理页段：start -> len，按 start 有序。
  std::map<std::uint32_t, std::uint32_t> free_runs;

  struct SeqState {
    std::uint32_t start = 0;
    std::uint32_t pages = 0;  // 已持有的物理页数（连续区间）
    std::vector<std::uint32_t> layer_len;  // 每层已写入 token 数
  };
  std::unordered_map<std::uint32_t, SeqState> seqs;

  Impl(Config c, LayerGeom g, std::vector<std::unique_ptr<DeviceArena>> a)
      : cfg(c), geom(g), arenas(std::move(a)) {
    if (cfg.n_layers == 0) {
      throw Error(Error::Code::InvalidArgument, "KvCache: n_layers must be > 0");
    }
    if (cfg.page_tokens == 0) {
      throw Error(Error::Code::InvalidArgument, "KvCache: page_tokens must be > 0");
    }
    if (cfg.max_sequences == 0) {
      throw Error(Error::Code::InvalidArgument, "KvCache: max_sequences must be > 0");
    }
    if (arenas.empty()) {
      throw Error(Error::Code::InvalidArgument, "KvCache: at least one DeviceArena required");
    }
    codec = KvCodec::create(cfg.format);
    bpt = codec->bytes_per_token(geom);
    if (bpt == 0) {
      throw Error(Error::Code::InvalidArgument, "KvCache: bytes_per_token is 0 for this geometry");
    }
    page_bytes = static_cast<std::size_t>(cfg.page_tokens) * bpt;
    sink_pages = cfg.sink_tokens == 0
                     ? 0u
                     : static_cast<std::uint32_t>(ceil_div(cfg.sink_tokens, cfg.page_tokens));

    // 计算总物理页数：按 arena 现有水位，各 arena 上承载的层均分剩余容量。
    const std::size_t n_arenas = arenas.size();
    std::vector<std::uint32_t> layers_on(n_arenas, 0);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) layers_on[l % n_arenas]++;
    std::uint64_t auto_pages = ~0ull;
    for (std::size_t i = 0; i < n_arenas; ++i) {
      if (layers_on[i] == 0) continue;
      const std::size_t avail = arenas[i]->pool_bytes() - arenas[i]->in_use_bytes();
      const std::uint64_t pages_i = avail / (static_cast<std::uint64_t>(layers_on[i]) * page_bytes);
      auto_pages = std::min<std::uint64_t>(auto_pages, pages_i);
    }
    std::uint64_t chosen = auto_pages;
    if (cfg.max_pages > 0) chosen = std::min<std::uint64_t>(chosen, cfg.max_pages);
    if (chosen == 0) {
      throw Error(Error::Code::Capacity,
                  "KvCache: arena capacity cannot hold a single KV page",
                  "page_bytes=" + std::to_string(page_bytes) +
                      " layers=" + std::to_string(cfg.n_layers));
    }
    total_pages = static_cast<std::uint32_t>(std::min<std::uint64_t>(chosen, 0x7fffffffllu));

    layer_buf.reserve(cfg.n_layers);
    const std::size_t layer_bytes = static_cast<std::size_t>(total_pages) * page_bytes;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
      DeviceArena& arena = *arenas[l % n_arenas];
      layer_buf.push_back(arena.allocate(layer_bytes));
    }
    free_runs[0] = total_pages;
  }

  ~Impl() = default;

  // ---- free-list 页段分配 ----
  bool alloc_run(std::uint32_t pages, std::uint32_t& start) {
    for (auto it = free_runs.begin(); it != free_runs.end(); ++it) {
      if (it->second < pages) continue;
      start = it->first;
      const std::uint32_t residual = it->second - pages;
      free_runs.erase(it);
      if (residual > 0) free_runs[start + pages] = residual;
      return true;
    }
    return false;
  }

  void free_run(std::uint32_t start, std::uint32_t pages) {
    if (pages == 0) return;
    auto it = free_runs.lower_bound(start);
    if (it != free_runs.end() && it->first == start) {
      it->second += pages;
    } else {
      it = free_runs.emplace(start, pages).first;
    }
    // 与后继合并
    auto next = std::next(it);
    if (next != free_runs.end() && it->first + it->second == next->first) {
      it->second += next->second;
      free_runs.erase(next);
    }
    // 与前驱合并
    if (it != free_runs.begin()) {
      auto prev = std::prev(it);
      if (prev->first + prev->second == it->first) {
        prev->second += it->second;
        free_runs.erase(it);
      }
    }
  }

  // 把连续物理页段从 old start 拷到 new start（每层都拷）。
  void move_run(std::uint32_t old_start, std::uint32_t new_start, std::uint32_t pages) {
    const std::size_t bytes = static_cast<std::size_t>(pages) * page_bytes;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
      DeviceBuffer src = alias_buffer(layer_buf[l], static_cast<std::size_t>(old_start) * page_bytes,
                                      bytes);
      DeviceBuffer dst = alias_buffer(layer_buf[l], static_cast<std::size_t>(new_start) * page_bytes,
                                      bytes);
      copy(src, dst, CopyKind::DeviceToDevice);
    }
  }

  void ensure_pages(SeqState& st, std::uint32_t need_pages, Sequence& seq) {
    if (need_pages <= st.pages) {
      publish_block_table(st, seq, need_pages);
      return;
    }
    if (need_pages > total_pages) {
      throw Error(Error::Code::Capacity, "KvCache: sequence exceeds KV capacity",
                  "need " + std::to_string(need_pages) + " pages, cache total " +
                      std::to_string(total_pages) + " pages (" +
                      std::to_string(cfg.page_tokens) + " tokens/page)");
    }
    // 先尝试紧邻扩展，避免拷贝。
    if (st.pages > 0) {
      const std::uint32_t want_extra = need_pages - st.pages;
      auto it = free_runs.find(st.start + st.pages);
      if (it != free_runs.end() && it->second >= want_extra) {
        const std::uint32_t residual = it->second - want_extra;
        free_runs.erase(it);
        if (residual > 0) free_runs[st.start + need_pages] = residual;
        st.pages = need_pages;
        publish_block_table(st, seq, need_pages);
        return;
      }
    }
    // 否则分配新连续段并迁移已有页。
    std::uint32_t new_start = 0;
    if (!alloc_run(need_pages, new_start)) {
      throw Error(Error::Code::Capacity, "KvCache: no contiguous free page run",
                  "need " + std::to_string(need_pages) + " contiguous pages");
    }
    if (st.pages > 0) {
      move_run(st.start, new_start, st.pages);
      free_run(st.start, st.pages);
    }
    st.start = new_start;
    st.pages = need_pages;
    publish_block_table(st, seq, need_pages);
  }

  void publish_block_table(const SeqState& st, Sequence& seq, std::uint32_t used_pages) {
    seq.block_table.resize(used_pages);
    for (std::uint32_t i = 0; i < used_pages; ++i) seq.block_table[i] = st.start + i;
  }
};

KvCache::KvCache(Config cfg, LayerGeom geom, std::vector<std::unique_ptr<DeviceArena>> arenas)
    : impl_(std::make_shared<Impl>(cfg, geom, std::move(arenas))) {}

KvCache::~KvCache() = default;

const KvCache::Config& KvCache::config() const noexcept { return impl_->cfg; }

std::uint32_t KvCache::capacity_tokens() const noexcept {
  return impl_->total_pages * impl_->cfg.page_tokens;
}

std::size_t KvCache::footprint_bytes() const noexcept {
  return static_cast<std::size_t>(impl_->cfg.n_layers) * impl_->total_pages * impl_->page_bytes;
}

KvCache::Sequence KvCache::create_sequence() {
  if (impl_->seqs.size() >= impl_->cfg.max_sequences) {
    throw Error(Error::Code::Capacity, "KvCache: max_sequences reached",
                "max_sequences=" + std::to_string(impl_->cfg.max_sequences));
  }
  Sequence seq;
  seq.id = impl_->next_seq_id++;
  Impl::SeqState st;
  st.layer_len.assign(impl_->cfg.n_layers, 0);
  if (impl_->sink_pages > 0) {
    if (impl_->sink_pages > impl_->total_pages) {
      throw Error(Error::Code::Capacity, "KvCache: sink_tokens exceed capacity");
    }
    std::uint32_t start = 0;
    if (!impl_->alloc_run(impl_->sink_pages, start)) {
      throw Error(Error::Code::Capacity, "KvCache: cannot reserve sink pages");
    }
    st.start = start;
    st.pages = impl_->sink_pages;
  }
  impl_->seqs.emplace(seq.id, std::move(st));
  seq.length = 0;
  return seq;
}

void KvCache::reset(Sequence& seq) noexcept {
  try {
    auto it = impl_->seqs.find(seq.id);
    if (it == impl_->seqs.end()) return;
    Impl::SeqState& st = it->second;
    if (st.pages > impl_->sink_pages) {
      impl_->free_run(st.start + impl_->sink_pages, st.pages - impl_->sink_pages);
      st.pages = impl_->sink_pages;
    }
    if (st.pages == 0) st.start = 0;
    for (auto& v : st.layer_len) v = 0;
    seq.length = 0;
    seq.block_table.clear();
  } catch (...) {
    // noexcept：OOM 等极端情况不抛。
  }
}

void KvCache::free(Sequence&& seq) {
  auto it = impl_->seqs.find(seq.id);
  if (it == impl_->seqs.end()) return;
  impl_->free_run(it->second.start, it->second.pages);
  impl_->seqs.erase(it);
  seq.length = 0;
  seq.block_table.clear();
}

void KvCache::append(std::uint32_t layer, Sequence& seq, const TensorRef& keys,
                     const TensorRef& values) {
  Impl& im = *impl_;
  if (layer >= im.cfg.n_layers) {
    throw Error(Error::Code::InvalidArgument, "KvCache::append: layer out of range",
                "layer " + std::to_string(layer) + " n_layers " + std::to_string(im.cfg.n_layers));
  }
  auto it = im.seqs.find(seq.id);
  if (it == im.seqs.end()) {
    throw Error(Error::Code::InvalidArgument, "KvCache::append: unknown or freed sequence",
                "id " + std::to_string(seq.id));
  }
  Impl::SeqState& st = it->second;
  const KvColumns cols = kv_columns(im.geom);

  if (keys.shape.ndim() != 2) {
    throw Error(Error::Code::Contract, "KvCache::append: keys must be {tokens, cols}");
  }
  const std::uint32_t n_tokens = static_cast<std::uint32_t>(keys.shape.dims[0]);
  if (n_tokens == 0) return;

  // keys 列：k_cols（可选尾接 idx_cols 索引器 K）。
  const std::uint64_t key_cols = keys.shape.dims[1];
  const bool keys_have_indexer = cols.idx_cols > 0 && key_cols == cols.k_cols + cols.idx_cols;
  if (key_cols != cols.k_cols && !keys_have_indexer) {
    throw Error(Error::Code::Contract, "KvCache::append: keys column mismatch",
                "expected " + std::to_string(cols.k_cols) +
                    (cols.idx_cols ? " or " + std::to_string(cols.k_cols + cols.idx_cols) : "") +
                    ", got " + std::to_string(key_cols));
  }
  std::vector<float> k_vals = read_values_host(keys, static_cast<std::uint32_t>(key_cols), "keys");
  std::vector<float> v_vals;
  if (cols.v_cols > 0) {
    v_vals = read_values_host(values, cols.v_cols, "values");
    if (values.shape.dims[0] != keys.shape.dims[0]) {
      throw Error(Error::Code::Contract, "KvCache::append: keys/values token count mismatch");
    }
  }

  // 逐 token 编码成定长块（bpt 字节）。
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(n_tokens) * im.bpt);
  std::vector<float> token(cols.total_cols(), 0.0f);
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    for (std::uint32_t i = 0; i < cols.k_cols; ++i) {
      token[i] = k_vals[static_cast<std::size_t>(t) * key_cols + i];
    }
    std::uint32_t dst_col = cols.k_cols;
    if (cols.v_cols > 0) {
      for (std::uint32_t i = 0; i < cols.v_cols; ++i) {
        token[dst_col + i] = v_vals[static_cast<std::size_t>(t) * cols.v_cols + i];
      }
      dst_col += cols.v_cols;
    }
    if (cols.idx_cols > 0) {
      if (keys_have_indexer) {
        for (std::uint32_t i = 0; i < cols.idx_cols; ++i) {
          token[dst_col + i] = k_vals[static_cast<std::size_t>(t) * key_cols + cols.k_cols + i];
        }
      } else {
        for (std::uint32_t i = 0; i < cols.idx_cols; ++i) token[dst_col + i] = 0.0f;
      }
    }
    im.codec->encode(im.geom, token.data(), packed.data() + static_cast<std::size_t>(t) * im.bpt);
  }

  const std::uint32_t pos0 = st.layer_len[layer];
  const std::uint64_t new_len = static_cast<std::uint64_t>(pos0) + n_tokens;
  const std::uint64_t max_len = std::max<std::uint64_t>(seq.length, new_len);
  const std::uint32_t need_pages =
      static_cast<std::uint32_t>(ceil_div(static_cast<std::size_t>(max_len), im.cfg.page_tokens));
  im.ensure_pages(st, need_pages, seq);

  // 写入物理页：跨页时按页回读修改，整页新写时直接 H2D。
  std::vector<std::uint8_t> page_host(im.page_bytes);
  std::uint32_t done = 0;
  while (done < n_tokens) {
    const std::uint32_t pos = pos0 + done;
    const std::uint32_t logical_page = pos / im.cfg.page_tokens;
    const std::uint32_t slot = pos % im.cfg.page_tokens;
    const std::uint32_t in_page = std::min<std::uint32_t>(n_tokens - done, im.cfg.page_tokens - slot);
    const std::uint32_t phys_page = seq.block_table[logical_page];
    const std::size_t page_offset = static_cast<std::size_t>(phys_page) * im.page_bytes;
    const std::size_t byte_in_page = static_cast<std::size_t>(slot) * im.bpt;
    const std::size_t len = static_cast<std::size_t>(in_page) * im.bpt;
    const std::uint8_t* src = packed.data() + static_cast<std::size_t>(done) * im.bpt;
    const bool full_page = (slot == 0 && in_page == im.cfg.page_tokens);

    for (std::uint32_t l = 0; l < im.cfg.n_layers; ++l) {
      if (full_page) {
        DeviceBuffer dst = alias_buffer(im.layer_buf[l], page_offset, im.page_bytes);
        copy(src, dst, CopyKind::HostToDevice);
      } else {
        DeviceBuffer page_buf = alias_buffer(im.layer_buf[l], page_offset, im.page_bytes);
        if (done == 0 && slot == 0) {
          // 新页从头写：旧内容无意义，直接写整页（尾部清零），避免一次 D2H。
          std::memset(page_host.data(), 0, page_host.size());
        } else {
          copy(page_buf, page_host.data(), CopyKind::DeviceToHost);
        }
        std::memcpy(page_host.data() + byte_in_page, src, len);
        copy(page_host.data(), page_buf, CopyKind::HostToDevice);
      }
    }
    done += in_page;
  }

  st.layer_len[layer] = static_cast<std::uint32_t>(new_len);
  if (new_len > seq.length) seq.length = static_cast<std::uint32_t>(new_len);
}

TensorRef KvCache::view(std::uint32_t layer, const Sequence& seq) const {
  const Impl& im = *impl_;
  if (layer >= im.cfg.n_layers) {
    throw Error(Error::Code::InvalidArgument, "KvCache::view: layer out of range",
                "layer " + std::to_string(layer));
  }
  auto it = im.seqs.find(seq.id);
  if (it == im.seqs.end()) {
    throw Error(Error::Code::InvalidArgument, "KvCache::view: unknown or freed sequence",
                "id " + std::to_string(seq.id));
  }
  const Impl::SeqState& st = it->second;
  const std::uint32_t len = st.layer_len[layer];

  TensorRef ref;
  ref.name = "kv.layer" + std::to_string(layer);
  ref.layout = Layout::RowMajor;
  const KvColumns cols = kv_columns(im.geom);
  switch (im.cfg.format) {
    case KvFormat::F16:
      ref.dtype = DType::F16;
      ref.shape = Shape{static_cast<std::uint64_t>(len),
                        static_cast<std::uint64_t>(cols.total_cols())};
      break;
    case KvFormat::F32:
      ref.dtype = DType::F32;
      ref.shape = Shape{static_cast<std::uint64_t>(len),
                        static_cast<std::uint64_t>(cols.total_cols())};
      break;
    default:
      ref.dtype = DType::U8;
      ref.shape = Shape{static_cast<std::uint64_t>(len), static_cast<std::uint64_t>(im.bpt)};
      break;
  }
  if (len == 0) return ref;

  const std::uint32_t used_pages =
      static_cast<std::uint32_t>(ceil_div(len, im.cfg.page_tokens));
  if (seq.block_table.size() < used_pages) {
    throw Error(Error::Code::Contract, "KvCache::view: block_table too short");
  }
  for (std::uint32_t i = 0; i < used_pages; ++i) {
    if (seq.block_table[i] != st.start + i) {
      throw Error(Error::Code::Contract,
                  "KvCache::view: block_table is not a contiguous run; use block_table for paging");
    }
  }
  const std::size_t bytes = static_cast<std::size_t>(len) * im.bpt;
  ref.buf = alias_buffer(im.layer_buf[layer], static_cast<std::size_t>(st.start) * im.page_bytes,
                         bytes);
  return ref;
}

}  // namespace pt10::kv
