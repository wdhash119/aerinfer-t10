// SPDX-License-Identifier: Apache-2.0
// TP 前向接入层实现（owner: w-tp；T-3 / M2-3 Phase A）。
// 见 tp_forward.hpp 的口径说明；分片区间全部来自 ShardPlan，只做语义分类与真实维度校验。
#include "tp_forward.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

#include "exchange_internal.hpp"  // detail::kFlagRegionBytes（池头 flags 区大小）

namespace pt10::parallel {
namespace {

[[noreturn]] void fail(Error::Code code, const std::string& msg, const std::string& detail = {}) {
  if (detail.empty()) throw Error(code, "tp_forward: " + msg);
  throw Error(code, "tp_forward: " + msg, detail);
}

struct BaseRule {
  const char* base;
  TpShardMode mode;
};

// 真实 GGUF 张量名（不含 "blk.<L>." 前缀与 "#e<id>" 后缀）→ 语义分片方式。
// 与 shard_plan.cpp 的 emit 规则对应：这里只声明「期望怎么切」，实际区间仍以 ShardPlan 为准；
// 若 ShardPlan 把它标成 replicated（例如 AttnK/V 按头切不整除回落、GDN 全复制），以 plan 为准。
constexpr BaseRule kBaseRules[] = {
    // 行切（ne1，输出维；列并行，无 allreduce）
    {"attn_q.weight", TpShardMode::RowSplit},
    {"attn_k.weight", TpShardMode::RowSplit},
    {"attn_v.weight", TpShardMode::RowSplit},
    {"indexer.q_proj.weight", TpShardMode::RowSplit},
    {"ffn_gate.weight", TpShardMode::RowSplit},
    {"ffn_up.weight", TpShardMode::RowSplit},
    {"ffn_gate_shexp.weight", TpShardMode::RowSplit},
    {"ffn_up_shexp.weight", TpShardMode::RowSplit},
    {"output.weight", TpShardMode::RowSplit},
    // 列切（ne0，收缩维；行并行，输出 partial，需 allreduce）
    {"attn_output.weight", TpShardMode::ColSplit},
    {"ffn_down.weight", TpShardMode::ColSplit},
    {"ffn_down_shexp.weight", TpShardMode::ColSplit},
    {"ssm_out.weight", TpShardMode::ColSplit},
    // vocab 切（ne1=vocab；lookup 后 partial hidden 需 allreduce）
    {"token_embd.weight", TpShardMode::VocabSplit},
    // MoE 专家（整份持有 + #e<id>）
    {"ffn_gate_exps.weight", TpShardMode::Expert},
    {"ffn_up_exps.weight", TpShardMode::Expert},
    {"ffn_down_exps.weight", TpShardMode::Expert},
};

TpShardMode rule_of(const std::string& base) noexcept {
  for (const BaseRule& r : kBaseRules) {
    if (base == r.base) return r.mode;
  }
  return TpShardMode::Replicated;
}

// "blk.<digits>." 前缀 → (has_layer, layer, rest)。
struct LayerParse {
  bool has_layer = false;
  std::uint32_t layer = 0;
  std::string rest;
};

LayerParse parse_layer(const std::string& name) {
  LayerParse out;
  out.rest = name;
  if (name.rfind("blk.", 0) != 0) return out;
  std::size_t p = 4;
  std::uint64_t v = 0;
  bool any = false;
  while (p < name.size() && std::isdigit(static_cast<unsigned char>(name[p]))) {
    v = v * 10 + static_cast<std::uint64_t>(name[p] - '0');
    if (v > 1000000ull) return out;  // 不是层号
    ++p;
    any = true;
  }
  if (!any || p >= name.size() || name[p] != '.') return out;
  out.has_layer = true;
  out.layer = static_cast<std::uint32_t>(v);
  out.rest = name.substr(p + 1);
  return out;
}

// "#e<digits>" 后缀 → (is_expert, id, base)。
struct ExpertParse {
  bool is_expert = false;
  std::uint32_t expert_id = 0;
  std::string base;
};

ExpertParse parse_expert(const std::string& rest) {
  ExpertParse out;
  out.base = rest;
  const std::size_t h = rest.rfind("#e");
  if (h == std::string::npos) return out;
  const std::string digits = rest.substr(h + 2);
  if (digits.empty()) return out;
  std::uint64_t id = 0;
  for (char c : digits) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return out;
    id = id * 10 + static_cast<std::uint64_t>(c - '0');
    if (id > 100000ull) return out;
  }
  out.is_expert = true;
  out.expert_id = static_cast<std::uint32_t>(id);
  out.base = rest.substr(0, h);
  return out;
}

std::string replicated_reason(const std::string& base) {
  if (base.rfind("hc_", 0) == 0 || base.rfind("output_hc_", 0) == 0) {
    return "replicated: hyper-connection (residual stream replicated across TP ranks)";
  }
  if (base == "attn_k.weight" || base == "attn_v.weight") {
    return "replicated: kv heads not divisible by tp -> fallback (head-aligned split impossible)";
  }
  if (base == "indexer.k_proj.weight") {
    return "replicated: single KV head (cannot be TP-split)";
  }
  if (base == "attn_qkv_gate.weight" || base == "ssm_beta_alpha.weight" ||
      base == "ssm_out.weight" || base == "ssm_conv1d.weight" || base == "ssm_norm.weight") {
    return "replicated: GDN fused mixer (Phase A keeps GDN replicated; key-head split deferred)";
  }
  if (base == "ffn_gate_inp.weight") return "replicated: MoE router";
  if (base == "output_norm.weight" || base == "output_hc_norm.weight") {
    return "replicated: final norm";
  }
  if (base == "attn_q_norm.weight" || base == "attn_k_norm.weight" ||
      base == "indexer.q_norm.weight" || base == "indexer.k_norm.weight") {
    return "replicated: attention/indexer norm";
  }
  if (base == "attn_q.weight") return "replicated: n_heads not divisible by tp -> fallback";
  return "replicated";
}

}  // namespace

const char* to_string(TpShardMode m) noexcept {
  switch (m) {
    case TpShardMode::Replicated: return "Replicated";
    case TpShardMode::RowSplit: return "RowSplit";
    case TpShardMode::ColSplit: return "ColSplit";
    case TpShardMode::VocabSplit: return "VocabSplit";
    case TpShardMode::Expert: return "Expert";
  }
  return "?";
}

TpShardMode TpWeightProvider::intended_mode(const std::string& base_name) noexcept {
  const LayerParse lp = parse_layer(base_name);
  const ExpertParse ep = parse_expert(lp.rest);
  return rule_of(ep.base);
}

TpWeightProvider::TpWeightProvider(const ShardPlan& plan, const Topology& topo)
    : plan_(plan), topo_(topo), tp_rank_(plan.tp_rank), pp_stage_(plan.pp_stage) {
  if (topo_.tp == 0 || topo_.pp == 0) {
    fail(Error::Code::InvalidArgument, "provider: topology has zero tp/pp");
  }
  // 不强制 plan 非空：允许先构造再 attach（空 plan 下所有层张量都会报 not owned/missing）。
  if (tp_rank_ >= topo_.tp) tp_rank_ = plan_.rank % topo_.tp;
  if (pp_stage_ >= topo_.pp) pp_stage_ = plan_.rank / topo_.tp;
}

TpWeightProvider::TpWeightProvider(const RankRuntime& rt)
    : plan_(rt.shard_plan()), topo_(rt.options().topology) {
  tp_rank_ = plan_.slices.empty() ? (rt.rank() % topo_.tp) : plan_.tp_rank;
  pp_stage_ = plan_.slices.empty() ? (rt.rank() / topo_.tp) : plan_.pp_stage;
}

bool TpWeightProvider::owns_layer(std::uint32_t layer) const noexcept {
  return plan_.owns_layer(layer);
}

bool TpWeightProvider::owns_expert(std::uint32_t expert_id) const noexcept {
  return std::find(plan_.expert_ids.begin(), plan_.expert_ids.end(), expert_id) !=
         plan_.expert_ids.end();
}

TpWeightView TpWeightProvider::view(const std::string& tensor_name, std::uint64_t ne0_cols,
                                    std::uint64_t ne1_rows) const {
  if (ne0_cols == 0 || ne1_rows == 0) {
    fail(Error::Code::InvalidArgument, "view: GGUF dims must be > 0 (ne0, ne1)", tensor_name);
  }
  TpWeightView v;
  v.tensor_name = tensor_name;
  v.total_rows = ne1_rows;
  v.total_cols = ne0_cols;
  v.rows_begin = 0;
  v.rows_end = ne1_rows;
  v.cols_begin = 0;
  v.cols_end = ne0_cols;

  const LayerParse lp = parse_layer(tensor_name);
  const ExpertParse ep = parse_expert(lp.rest);
  const TpShardMode rule = rule_of(ep.base);
  const std::string dims = tensor_name + " dims=[ne0=" + std::to_string(ne0_cols) +
                           ", ne1=" + std::to_string(ne1_rows) + "]";

  const ShardPlan::Slice* slice = nullptr;
  for (const ShardPlan::Slice& s : plan_.slices) {
    if (s.tensor_name == tensor_name) {
      slice = &s;
      break;
    }
  }

  // ---- 专家张量（#e<id> 后缀）----
  if (ep.is_expert) {
    if (rule != TpShardMode::Expert) {
      fail(Error::Code::Contract, "view: #e<id> suffix on a non-expert tensor", dims);
    }
    v.mode = TpShardMode::Expert;
    if (slice != nullptr) {
      v.listed = true;
      v.owned = true;
      if (slice->end > ne1_rows) {
        fail(Error::Code::Contract, "view: expert slice exceeds real ne1 rows", dims);
      }
      // 专家整份持有；down_exps 的输出是 routed partial（hidden 宽），要 allreduce。
      if (ep.base == "ffn_down_exps.weight") {
        v.needs_allreduce = true;
        v.allreduce_floats = ne1_rows;
      }
      v.reason = "expert held whole by this rank";
      return v;
    }
    if (lp.has_layer && !plan_.owns_layer(lp.layer)) {
      v.owned = false;
      v.rows_begin = v.rows_end = 0;
      v.cols_begin = v.cols_end = 0;
      v.reason = "layer belongs to another pp stage";
      return v;
    }
    if (!owns_expert(ep.expert_id)) {
      v.owned = false;
      v.rows_begin = v.rows_end = 0;
      v.cols_begin = v.cols_end = 0;
      v.reason = "expert owned by another tp rank";
      return v;
    }
    fail(Error::Code::Contract,
         "view: expert is in this rank's expert_ids but missing from ShardPlan", dims);
  }
  if (rule == TpShardMode::Expert) {
    fail(Error::Code::Contract, "view: expert tensor name needs a #e<id> suffix", dims);
  }

  // ---- 普通张量：ShardPlan 有切片 ----
  if (slice != nullptr) {
    v.listed = true;
    v.owned = true;
    if (slice->replicated) {
      v.mode = TpShardMode::Replicated;
      v.reason = replicated_reason(ep.base);
      return v;
    }
    if (slice->begin >= slice->end) {
      fail(Error::Code::Contract, "view: ShardPlan slice has empty range", dims);
    }
    switch (rule) {
      case TpShardMode::VocabSplit:
        if (!slice->transposed_shard) {
          fail(Error::Code::Contract,
               "view: token_embd must be transposed_shard (vocab split)", dims);
        }
        if (slice->end > ne1_rows) {
          fail(Error::Code::Contract, "view: vocab split exceeds real ne1 (vocab) rows", dims);
        }
        v.mode = TpShardMode::VocabSplit;
        v.rows_begin = slice->begin;
        v.rows_end = slice->end;
        v.needs_allreduce = true;
        v.allreduce_floats = ne0_cols;  // lookup 出的 partial hidden = ne0
        return v;
      case TpShardMode::ColSplit:
        if (!slice->transposed_shard) {
          fail(Error::Code::Contract,
               "view: ColSplit rule but ShardPlan slice is not transposed_shard", dims);
        }
        if (slice->end > ne0_cols) {
          fail(Error::Code::Contract, "view: col split exceeds real ne0 (contraction) cols", dims);
        }
        v.mode = TpShardMode::ColSplit;
        v.cols_begin = slice->begin;
        v.cols_end = slice->end;
        v.needs_allreduce = true;
        v.allreduce_floats = ne1_rows;  // partial 输出长度 = 输出行数 = ne1
        return v;
      case TpShardMode::RowSplit:
      case TpShardMode::Replicated:
        if (slice->transposed_shard) {
          fail(Error::Code::Contract,
               "view: row-split rule but ShardPlan slice is transposed_shard", dims);
        }
        if (slice->end > ne1_rows) {
          fail(Error::Code::Contract, "view: row split exceeds real ne1 (rows)", dims);
        }
        v.mode = TpShardMode::RowSplit;
        v.rows_begin = slice->begin;
        v.rows_end = slice->end;
        return v;
      case TpShardMode::Expert:
        break;  // 上面已拦截
    }
    fail(Error::Code::Contract, "view: unreachable shard mode", dims);
  }

  // ---- 普通张量：ShardPlan 无切片 ----
  // PLE（blk.1.ple_*）与 MTP nextn（blk.40.nextn.*）不参与 TP 切分，按整份加载（不报错）。
  const bool unlisted_by_design =
      ep.base.rfind("ple_", 0) == 0 || ep.base.rfind("nextn.", 0) == 0;
  if (lp.has_layer) {
    if (plan_.owns_layer(lp.layer) && !unlisted_by_design) {
      fail(Error::Code::Contract,
           "view: tensor of an owned layer is missing from ShardPlan (name drift?)", dims);
    }
    if (!unlisted_by_design && !plan_.owns_layer(lp.layer)) {
      v.owned = false;
      v.listed = false;
      v.mode = TpShardMode::Replicated;
      v.rows_begin = v.rows_end = 0;
      v.cols_begin = v.cols_end = 0;
      v.reason = "layer belongs to another pp stage";
      return v;
    }
    v.owned = true;
    v.listed = false;
    v.mode = TpShardMode::Replicated;
    v.reason = "not in ShardPlan (PLE/MTP/other): replicated as-is";
    return v;
  }
  // 全局未入表张量（PLE 表 / MTP nextn / 其它）：不做 TP 切分，按整份加载。
  v.owned = true;
  v.listed = false;
  v.mode = TpShardMode::Replicated;
  v.reason = "not in ShardPlan (PLE/MTP/other): replicated as-is";
  return v;
}

TpWeightView TpWeightProvider::view_layer(std::uint32_t layer, const std::string& base_name,
                                          std::uint64_t ne0_cols, std::uint64_t ne1_rows) const {
  return view("blk." + std::to_string(layer) + "." + base_name, ne0_cols, ne1_rows);
}

// ---------------------------------------------------------------------------
// 集合通信入口
// ---------------------------------------------------------------------------

void tp_allreduce_sum(const RankRuntime& rt, DeviceBuffer& buf) { rt.allreduce_sum(buf); }

void tp_allreduce_sum(const RankRuntime& rt, float* device_ptr, std::size_t n_floats) {
  if (device_ptr == nullptr || n_floats == 0) {
    fail(Error::Code::InvalidArgument, "tp_allreduce_sum: empty buffer");
  }
  if (n_floats > (static_cast<std::size_t>(-1) / sizeof(float))) {
    fail(Error::Code::InvalidArgument, "tp_allreduce_sum: element count overflow");
  }
  const int dev = rt.options().topology.device_ids.empty()
                      ? -1
                      : rt.options().topology.device_ids[rt.rank()];
  DeviceBuffer buf(device_ptr, n_floats * sizeof(float), dev);
  rt.allreduce_sum(buf);
}

void tp_allgather_rows(const RankRuntime& rt, const DeviceBuffer& local, DeviceBuffer& whole) {
  rt.allgather_rows(local, whole);
}

bool tp_allreduce_is_oneshot(std::size_t bytes) noexcept { return bytes <= kTpOneShotMaxBytes; }

std::size_t tp_allreduce_max_floats(const RankRuntime& rt) {
  const RankRuntime::Options& o = rt.options();
  const std::size_t tp = o.topology.tp;
  if (tp <= 1) return static_cast<std::size_t>(-1) / 4;
  const std::size_t pool = o.exchange_pool_bytes;
  constexpr std::size_t kFlag = detail::kFlagRegionBytes;
  static_assert(kFlag == 4096, "exchange pool flag region changed; re-check capacity formula");
  const std::size_t data = pool > kFlag ? pool - kFlag : 0;
  // Auto 阈值（字节）：默认 16 KiB；PT10_TP_AR_ONESHOT_MAX 可覆盖（0 = 全走 push+reduce）。
  std::size_t oneshot_max_bytes = kTpOneShotMaxBytes;
  if (const char* v = std::getenv("PT10_TP_AR_ONESHOT_MAX")) {
    const long long parsed = std::strtoll(v, nullptr, 10);
    if (parsed >= 0) oneshot_max_bytes = static_cast<std::size_t>(parsed);
  }
  const std::size_t t_floats = oneshot_max_bytes / sizeof(float);

  // one-shot: need = 4*tp*(4n) = 16*tp*n 字节。
  const std::size_t oneshot_n_raw = data / (16u * tp);
  const std::size_t oneshot_cap = oneshot_n_raw < t_floats ? oneshot_n_raw : t_floats;
  // push+reduce: chunk = align4(ceil(n/tp))，need = 16*tp*chunk 字节。
  const std::size_t chunk_max = (data / (16u * tp)) & ~static_cast<std::size_t>(3u);
  const std::size_t pushreduce_cap = chunk_max * tp;

  switch (o.collectives) {
    case Collectives::PeerWriteOneShot: return oneshot_cap;
    case Collectives::PushReduce: return pushreduce_cap;
    case Collectives::HostStaging: return pool / 8u;  // host slot = pool/2 字节 = pool/8 float
    case Collectives::Auto: break;
  }
  std::size_t cap = oneshot_cap;
  if (pushreduce_cap > t_floats && pushreduce_cap > cap) cap = pushreduce_cap;
  return cap;
}

}  // namespace pt10::parallel
