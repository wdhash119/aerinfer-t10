// SPDX-License-Identifier: Apache-2.0
// GgufBundle：把四种形态统一成一个视图 + .gguf-bundle JSON manifest 解析 +
// describe_bundle 报告（docs/BUNDLE-QWEN4.md 的数据来源）。
//
// 四种形态（见 docs/CONTRACTS.md / docs/BUNDLE-QWEN4.md）：
//   1. 单文件 .gguf（目录里没有同名 -of- 分片）
//   2. -NNNNN-of-MMMMM.gguf 分片目录（按文件名序号排序，第 0 片为 primary）
//   3. 普通 gguf 目录（目录内 manifest 优先；否则取 -of- 组，再否则全部 .gguf 按名排序）
//   4. .gguf-bundle JSON manifest（gguf-bundle-v1）：parts() = [text 分片..., ple 分片]；
//      v0 只纳 text 与 ple，draft（mtp）/ vision（clip）不混入统一视图——draft 的 blk.40
//      与 text 里的 blk.40 同名，混入会让 find() 有歧义。
#include "pt10/gguf.hpp"

#include "gguf_internal.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>

namespace pt10 {
namespace {

namespace fs = std::filesystem;

bool ends_with(const std::string& s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool all_digits(const std::string& s) {
  if (s.empty()) return false;
  for (const char c : s) {
    if (c < '0' || c > '9') return false;
  }
  return true;
}

// `base-NNNNN-of-MMMMM.gguf` -> base / no / total。不是分片名返回 false。
bool parse_shard_name(const std::string& filename, std::string& base, int& no, int& total) {
  if (!ends_with(filename, ".gguf")) return false;
  const std::string stem = filename.substr(0, filename.size() - 5);
  const std::size_t of = stem.rfind("-of-");
  if (of == std::string::npos) return false;
  const std::string total_s = stem.substr(of + 4);
  const std::size_t dash = stem.rfind('-', of - 1);
  if (dash == std::string::npos) return false;
  const std::string no_s = stem.substr(dash + 1, of - dash - 1);
  if (!all_digits(no_s) || !all_digits(total_s)) return false;
  if (no_s.size() != 5 || total_s.size() != 5) return false;
  base = stem.substr(0, dash);
  no = std::stoi(no_s);
  total = std::stoi(total_s);
  return true;
}

// 列出目录下的 .gguf（跟随符号链接：unsloth 的 -00002-of-00002 是指向 engram 文件的链接）。
std::vector<std::string> list_gguf_in_dir(const fs::path& dir) {
  std::vector<std::string> out;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) break;
    const std::string fn = entry.path().filename().string();
    if (!ends_with(fn, ".gguf")) continue;
    if (!fs::exists(entry.path())) continue;
    out.push_back(entry.path().string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string read_text_file(const std::string& path, std::size_t max_bytes) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error(Error::Code::Io, "cannot open manifest", path);
  std::string data;
  char buf[4096];
  while (in && data.size() < max_bytes) {
    in.read(buf, static_cast<std::streamsize>(sizeof(buf)));
    data.append(buf, static_cast<std::size_t>(in.gcount()));
  }
  return data;
}

// ---- 最小 JSON 解析（只够读 .gguf-bundle 的扁平对象 / 字符串值；不做数字语义）----
struct JsonParser {
  const std::string& s;
  std::size_t i = 0;

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool eof() {
    ws();
    return i >= s.size();
  }
  char peek() {
    ws();
    if (i >= s.size()) throw Error(Error::Code::Io, "unexpected end of JSON");
    return s[i];
  }
  void expect(char c) {
    if (peek() != c) throw Error(Error::Code::Io, "malformed JSON", std::string("expected '") + c + "'");
    ++i;
  }
  static void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  std::string string() {
    expect('"');
    std::string out;
    while (i < s.size()) {
      const char c = s[i++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (i >= s.size()) break;
      const char e = s[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'n': out.push_back('\n'); break;
        case 't': out.push_back('\t'); break;
        case 'r': out.push_back('\r'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'u': {
          if (i + 4 > s.size()) throw Error(Error::Code::Io, "bad JSON \\u escape");
          unsigned cp = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s[i++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else throw Error(Error::Code::Io, "bad JSON \\u escape");
          }
          append_utf8(out, cp);
          break;
        }
        default: out.push_back(e); break;
      }
    }
    throw Error(Error::Code::Io, "unterminated JSON string");
  }
  // 跳过一个值（用于忽略不关心的字段）。
  void skip_value() {
    const char c = peek();
    if (c == '"') {
      (void)string();
    } else if (c == '{') {
      ++i;
      if (peek() == '}') { ++i; return; }
      for (;;) {
        (void)string();
        expect(':');
        skip_value();
        if (peek() == ',') { ++i; continue; }
        expect('}');
        return;
      }
    } else if (c == '[') {
      ++i;
      if (peek() == ']') { ++i; return; }
      for (;;) {
        skip_value();
        if (peek() == ',') { ++i; continue; }
        expect(']');
        return;
      }
    } else {
      while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' &&
             s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
        ++i;
      }
    }
  }
};

bool looks_like_manifest_file(const std::string& path) {
  if (ends_with(path, ".gguf-bundle")) return true;
  std::error_code ec;
  const auto sz = fs::file_size(path, ec);
  if (ec || sz == 0 || sz > (std::uintmax_t(1) << 22)) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char head = 0;
  while (in.get(head)) {
    if (head == ' ' || head == '\t' || head == '\n' || head == '\r') continue;
    return head == '{';
  }
  return false;
}

}  // namespace

// ---- manifest ----

const std::string* BundleManifest::component(std::string_view key) const {
  for (const auto& kv : components) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

BundleManifest parse_bundle_manifest(const std::string& path) {
  const std::string text = read_text_file(path, std::size_t(1) << 22);
  JsonParser jp{text, 0};
  BundleManifest m;
  m.present = true;
  m.path = path;
  const fs::path base_dir = fs::path(path).parent_path();
  jp.expect('{');
  if (jp.peek() == '}') {
    ++jp.i;
  } else {
    for (;;) {
      const std::string key = jp.string();
      jp.expect(':');
      if (key == "format" && jp.peek() == '"') {
        m.format = jp.string();
      } else if (key == "name" && jp.peek() == '"') {
        m.name = jp.string();
      } else if (key == "architecture" && jp.peek() == '"') {
        m.architecture = jp.string();
      } else if (key == "components" && jp.peek() == '{') {
        ++jp.i;
        if (jp.peek() == '}') {
          ++jp.i;
        } else {
          for (;;) {
            const std::string cname = jp.string();
            jp.expect(':');
            if (jp.peek() == '"') {
              const std::string rel = jp.string();
              const std::string abs = (base_dir / rel).lexically_normal().string();
              if (ends_with(abs, ".gguf") || ends_with(abs, ".gguf-bundle")) {
                m.components.emplace_back(cname, abs);
              } else {
                m.non_gguf_components.emplace_back(cname, abs);
              }
            } else {
              jp.skip_value();
            }
            if (jp.peek() == ',') { ++jp.i; continue; }
            jp.expect('}');
            break;
          }
        }
      } else {
        jp.skip_value();
      }
      if (jp.peek() == ',') { ++jp.i; continue; }
      jp.expect('}');
      break;
    }
  }
  if (m.format.empty() || m.format != "gguf-bundle-v1") {
    throw Error(Error::Code::Unsupported, "unsupported bundle manifest format",
                path + " format='" + m.format + "'");
  }
  return m;
}

// ---- 路径展开 ----

std::vector<std::string> expand_gguf_paths(const std::string& input) {
  std::error_code ec;
  const fs::path p(input);
  if (fs::is_directory(p, ec)) {
    const std::vector<std::string> all = list_gguf_in_dir(p);
    if (all.empty()) throw Error(Error::Code::Io, "no .gguf in directory", input);
    // 按 base 分组找 -of- 分片集；取分片最多的组（并列取名字最小）。
    std::map<std::string, std::map<int, std::string>> groups;
    for (const std::string& f : all) {
      std::string base;
      int no = 0, total = 0;
      if (!parse_shard_name(fs::path(f).filename().string(), base, no, total)) continue;
      groups[base][no] = f;
    }
    if (!groups.empty()) {
      const std::map<int, std::string>* best = nullptr;
      std::size_t best_n = 0;
      for (const auto& g : groups) {
        if (g.second.size() > best_n) {
          best_n = g.second.size();
          best = &g.second;
        }
      }
      std::vector<std::string> out;
      for (const auto& kv : *best) out.push_back(kv.second);
      return out;
    }
    return all;
  }
  if (!fs::exists(p, ec)) throw Error(Error::Code::Io, "bundle path does not exist", input);
  std::string base;
  int no = 0, total = 0;
  const std::string fn = p.filename().string();
  if (parse_shard_name(fn, base, no, total)) {
    const fs::path dir = p.parent_path().empty() ? fs::path(".") : p.parent_path();
    std::vector<std::string> out;
    for (const std::string& f : list_gguf_in_dir(dir)) {
      std::string b2;
      int n2 = 0, t2 = 0;
      if (parse_shard_name(fs::path(f).filename().string(), b2, n2, t2) && b2 == base &&
          t2 == total) {
        out.push_back(f);
      }
    }
    if (!out.empty()) return out;  // list_gguf_in_dir 已按文件名排序 => 按序号
    return {p.string()};
  }
  return {p.string()};
}

// ---- GgufBundle::Impl ----

struct GgufBundle::Impl {
  std::vector<GgufFile> parts;
  std::vector<TensorInfo> catalog;
  BundleManifest manifest;
};

GgufBundle::GgufBundle() : impl_(std::make_shared<Impl>()) {}
GgufBundle::~GgufBundle() = default;

GgufBundle GgufBundle::open(const std::string& path_or_dir) {
  GgufBundle b;
  Impl& im = *b.impl_;
  std::error_code ec;
  fs::path p(path_or_dir);
  std::vector<std::string> files;
  BundleManifest manifest;

  if (fs::is_directory(p, ec)) {
    // 目录内若有 .gguf-bundle manifest，优先按 manifest 解析（manifest 指定 text/ple 组件）。
    std::vector<std::string> manifests;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
      if (ec) break;
      if (ends_with(entry.path().filename().string(), ".gguf-bundle")) {
        manifests.push_back(entry.path().string());
      }
    }
    std::sort(manifests.begin(), manifests.end());
    if (!manifests.empty()) {
      manifest = parse_bundle_manifest(manifests.front());
    } else {
      files = expand_gguf_paths(path_or_dir);
    }
  } else if (!fs::exists(p, ec)) {
    throw Error(Error::Code::Io, "bundle path does not exist", path_or_dir);
  } else if (looks_like_manifest_file(path_or_dir)) {
    manifest = parse_bundle_manifest(path_or_dir);
  } else {
    files = expand_gguf_paths(path_or_dir);
  }

  if (manifest.present) {
    im.manifest = manifest;
    const std::string* text = manifest.component("text");
    if (text == nullptr) {
      throw Error(Error::Code::Io, "bundle manifest has no 'text' component", manifest.path);
    }
    std::vector<std::string> text_files = expand_gguf_paths(*text);
    for (std::string& f : text_files) files.push_back(f);
    const std::string* ple = manifest.component("ple");
    if (ple != nullptr) {
      std::vector<std::string> ple_files = expand_gguf_paths(*ple);
      for (std::string& f : ple_files) {
        if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
      }
    }
  }

  if (files.empty()) throw Error(Error::Code::Io, "empty GGUF bundle", path_or_dir);
  for (const std::string& f : files) im.parts.push_back(GgufFile::open(f));

  // 统一目录：把各 part 的 TensorInfo 带 part_index 聚合，按 (name, part_index) 稳定排序。
  for (std::size_t i = 0; i < im.parts.size(); ++i) {
    for (const TensorInfo& t : im.parts[i].tensors()) {
      TensorInfo ti = t;
      ti.part_index = static_cast<int>(i);
      im.catalog.push_back(std::move(ti));
    }
  }
  std::sort(im.catalog.begin(), im.catalog.end(), [](const TensorInfo& a, const TensorInfo& b) {
    if (a.name != b.name) return a.name < b.name;
    return a.part_index < b.part_index;
  });
  return b;
}

const std::vector<GgufFile>& GgufBundle::parts() const { return impl_->parts; }

const GgufFile& GgufBundle::primary() const {
  if (impl_->parts.empty()) throw Error(Error::Code::Internal, "empty GgufBundle");
  return impl_->parts.front();
}

std::size_t GgufBundle::n_parts() const noexcept { return impl_->parts.size(); }

std::vector<TensorInfo> GgufBundle::tensors() const { return impl_->catalog; }

const TensorInfo* GgufBundle::find(std::string_view name) const {
  for (const TensorInfo& t : impl_->catalog) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

CpuTensor GgufBundle::decode_to_cpu(std::string_view name) const {
  const TensorInfo* ti = find(name);
  if (ti == nullptr) {
    throw Error(Error::Code::InvalidArgument, "decode_to_cpu: no such tensor", std::string(name));
  }
  return impl_->parts[static_cast<std::size_t>(ti->part_index)].decode_to_cpu(name);
}

TensorRef GgufBundle::upload(std::string_view name, DeviceArena& arena) const {
  const TensorInfo* ti = find(name);
  if (ti == nullptr) {
    throw Error(Error::Code::InvalidArgument, "upload: no such tensor", std::string(name));
  }
  return impl_->parts[static_cast<std::size_t>(ti->part_index)].upload(name, arena);
}

std::vector<TensorRef> GgufBundle::load_layer(std::uint32_t layer, DeviceArena& arena,
                                              std::string_view role_prefix) const {
  std::vector<TensorRef> out;
  for (const GgufFile& part : impl_->parts) {
    std::vector<TensorRef> got = part.load_layer(layer, arena, role_prefix);
    for (auto& r : got) out.push_back(std::move(r));
  }
  return out;
}

VocabMeta GgufBundle::vocab() const { return primary().vocab(); }

// ---- describe_bundle ----

namespace {

std::string fmt_gib(std::uint64_t bytes) {
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(3);
  os << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
  return os.str();
}

std::string dims_to_string(const Shape& shape) {
  std::ostringstream os;
  os << "[";
  for (std::size_t i = 0; i < shape.dims.size(); ++i) {
    if (i) os << ",";
    os << shape.dims[i];
  }
  os << "]";
  return os.str();
}

// 由 metadata 推导的预期张量清单（结构性规则，不是从真实文件抄的清单）。
std::vector<std::string> expected_qwen4_tensors(const GgufFile& primary, std::string& rule_note) {
  std::vector<std::string> exp;
  const std::string arch = primary.architecture();
  const std::int64_t block_count = primary.get_i64(arch + ".block_count", 0);
  const std::int64_t full_attn_interval = primary.get_i64(arch + ".full_attention_interval", 4);
  const std::int64_t nextn = primary.get_i64(arch + ".nextn_predict_layers", 0);
  const std::int64_t experts = primary.get_i64(arch + ".expert_count", 0);
  const std::int64_t shared_ff = primary.get_i64(arch + ".expert_shared_feed_forward_length", 0);
  const std::int64_t hc = primary.get_i64(arch + ".hyper_connection.count", 0);
  const std::int64_t indexer_heads = primary.get_i64(arch + ".attention.indexer.head_count", 0);
  std::ostringstream note;
  note << "rules from primary metadata: block_count=" << block_count
       << ", full_attention_interval=" << full_attn_interval << ", nextn_predict_layers=" << nextn
       << ", expert_count=" << experts << ", shared_ff=" << shared_ff
       << ", hyper_connection.count=" << hc << ", indexer.head_count=" << indexer_heads;
  rule_note = note.str();
  if (block_count <= 0) return exp;

  for (std::int64_t b = 0; b < block_count; ++b) {
    const std::string p = "blk." + std::to_string(b) + ".";
    // MoE / 共享专家 / 路由器
    exp.push_back(p + "ffn_gate_inp.weight");
    exp.push_back(p + "ffn_gate_exps.weight");
    exp.push_back(p + "ffn_up_exps.weight");
    exp.push_back(p + "ffn_down_exps.weight");
    if (shared_ff > 0) {
      exp.push_back(p + "ffn_gate_inp_shexp.weight");
      exp.push_back(p + "ffn_gate_shexp.weight");
      exp.push_back(p + "ffn_up_shexp.weight");
      exp.push_back(p + "ffn_down_shexp.weight");
    }
    if (hc > 0) {
      exp.push_back(p + "hc_attn_down_inject.weight");
      exp.push_back(p + "hc_attn_norm.weight");
      exp.push_back(p + "hc_attn_up.weight");
      exp.push_back(p + "hc_ffn_down_inject.weight");
      exp.push_back(p + "hc_ffn_norm.weight");
      exp.push_back(p + "hc_ffn_up.weight");
    }
    const bool is_last_nextn = nextn > 0 && b == block_count - 1;
    const bool is_full_attn =
        full_attn_interval > 0 && (b % full_attn_interval) == (full_attn_interval - 1);
    if (is_full_attn || is_last_nextn) {
      exp.push_back(p + "attn_q.weight");
      exp.push_back(p + "attn_k.weight");
      exp.push_back(p + "attn_v.weight");
      exp.push_back(p + "attn_output.weight");
      exp.push_back(p + "attn_q_norm.weight");
      exp.push_back(p + "attn_k_norm.weight");
      if (indexer_heads > 0) {
        exp.push_back(p + "indexer.q_proj.weight");
        exp.push_back(p + "indexer.k_proj.weight");
        exp.push_back(p + "indexer.q_norm.weight");
        exp.push_back(p + "indexer.k_norm.weight");
      }
    }
    if (!is_last_nextn && !is_full_attn) {
      // GDN / SSM 线性注意力层
      exp.push_back(p + "attn_qkv_gate.weight");
      exp.push_back(p + "ssm_a");
      exp.push_back(p + "ssm_beta_alpha.weight");
      exp.push_back(p + "ssm_conv1d.weight");
      exp.push_back(p + "ssm_dt.bias");
      exp.push_back(p + "ssm_norm.weight");
      exp.push_back(p + "ssm_out.weight");
    }
    if (is_last_nextn) {
      exp.push_back(p + "nextn.eh_proj.weight");
      exp.push_back(p + "nextn.enorm.weight");
      exp.push_back(p + "nextn.hnorm.weight");
      exp.push_back(p + "nextn.hc_head_down.weight");
      exp.push_back(p + "nextn.hc_head_up.weight");
      exp.push_back(p + "nextn.hc_head_norm.weight");
    }
  }
  exp.push_back("token_embd.weight");
  exp.push_back("output.weight");
  if (hc > 0) {
    exp.push_back("output_hc_down.weight");
    exp.push_back("output_hc_up.weight");
    exp.push_back("output_hc_norm.weight");
  }
  exp.push_back("per_layer_token_embd.weight");  // PLE 表（独立组件）
  return exp;
}

}  // namespace

std::string describe_bundle(const GgufBundle& bundle) {
  std::ostringstream os;
  const GgufFile& primary = bundle.primary();
  const std::size_t np = bundle.n_parts();

  os << "== GgufBundle ==\n";
  os << "parts: " << np << "\n";
  for (std::size_t i = 0; i < np; ++i) {
    const GgufFile& p = bundle.parts()[i];
    os << "  part[" << i << "] " << p.path() << "\n";
    os << "      file_size=" << p.file_size() << " (" << fmt_gib(p.file_size())
       << ") version=" << p.version() << " n_tensors=" << p.n_tensors()
       << " n_kv=" << p.n_kv() << " data_offset=" << p.data_offset() << "\n";
  }
  os << "primary=" << primary.path() << "\n";
  os << "architecture=" << primary.architecture() << " model_name=" << primary.model_name() << "\n";

  os << "\n-- metadata (primary) --\n";
  for (const auto& kv : primary.kv_pairs()) {
    std::string v = kv.second;
    if (v.size() > 160) v = v.substr(0, 160) + "...";
    os << kv.first << " = " << v << "\n";
  }

  // 按 dtype 的字节分布
  struct Agg {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
  };
  std::map<std::string, Agg> by_dtype;
  std::map<std::string, std::uint64_t> by_prefix;
  std::map<int, std::uint64_t> per_layer_count;
  std::uint64_t total_bytes = 0;
  const std::vector<TensorInfo> catalog = bundle.tensors();
  for (const TensorInfo& t : catalog) {
    Agg& a = by_dtype[to_string(t.dtype)];
    a.count += 1;
    a.bytes += t.n_bytes;
    total_bytes += t.n_bytes;
    const std::size_t d1 = t.name.find('.');
    if (d1 == std::string::npos) {
      by_prefix["<global>"] += 1;
    } else {
      const std::size_t d2 = t.name.find('.', d1 + 1);
      const std::string pfx = d2 == std::string::npos ? t.name : t.name.substr(0, d2);
      by_prefix[pfx] += 1;
    }
    if (t.name.rfind("blk.", 0) == 0) {
      const std::size_t dot = t.name.find('.', 4);
      if (dot != std::string::npos) {
        const std::string ds = t.name.substr(4, dot - 4);
        if (all_digits(ds)) per_layer_count[std::stoi(ds)] += 1;
      }
    }
  }
  os << "\n-- tensor dtype distribution (whole bundle) --\n";
  os << "tensors total: " << catalog.size() << ", bytes total: " << total_bytes << " ("
     << fmt_gib(total_bytes) << ")\n";
  for (const auto& kv : by_dtype) {
    os << "  dtype " << kv.first << ": count=" << kv.second.count << " bytes=" << kv.second.bytes
       << " (" << fmt_gib(kv.second.bytes) << ")\n";
  }
  os << "\n-- name prefixes (first two dot segments) --\n";
  for (const auto& kv : by_prefix) os << "  " << kv.first << ": " << kv.second << "\n";
  os << "\n-- tensors per blk.<layer> --\n";
  for (const auto& kv : per_layer_count) os << "  blk." << kv.first << ": " << kv.second << "\n";

  // 特殊全局张量
  os << "\n-- global / special tensors --\n";
  for (const TensorInfo& t : catalog) {
    if (t.name.rfind("blk.", 0) == 0) {
      const std::size_t dot = t.name.find('.', 4);
      if (dot != std::string::npos && all_digits(t.name.substr(4, dot - 4))) {
        // 仍打印 PLE 层参数（blk.N.ple_*）
        if (t.name.find(".ple_") == std::string::npos) continue;
      }
    }
    os << "  " << t.name << " dtype=" << to_string(t.dtype) << " dims=" << dims_to_string(t.shape)
       << " n_bytes=" << t.n_bytes << " part=" << t.part_index << "\n";
  }

  // 预期缺失张量清单（仅 qwen4exp 有结构性规则）
  if (primary.architecture() == "qwen4exp") {
    std::string rule_note;
    const std::vector<std::string> expected = expected_qwen4_tensors(primary, rule_note);
    std::vector<std::string> missing;
    std::vector<std::string> extra;
    for (const std::string& n : expected) {
      if (bundle.find(n) == nullptr) missing.push_back(n);
    }
    for (const TensorInfo& t : catalog) {
      if (std::find(expected.begin(), expected.end(), t.name) != expected.end()) continue;
      if (t.name.find(".ple_") != std::string::npos) continue;  // PLE 层参数：位置未由 metadata 规定
      extra.push_back(t.name);
    }
    os << "\n-- expected tensors (qwen4exp) --\n" << rule_note << "\n";
    os << "expected=" << expected.size() << " present=" << (expected.size() - missing.size())
       << " missing=" << missing.size() << "\n";
    for (const std::string& n : missing) {
      os << "  MISSING " << n << "\n";
    }
    os << "extra/unclassified=" << extra.size() << "\n";
    for (const std::string& n : extra) os << "  extra " << n << "\n";
  } else {
    os << "\n-- expected tensors: no structural rules for architecture '" << primary.architecture()
       << "' --\n";
  }
  return os.str();
}

}  // namespace pt10
