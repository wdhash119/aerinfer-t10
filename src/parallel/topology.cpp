// SPDX-License-Identifier: Apache-2.0
// 拓扑解析：tp4 / 2tp2pp / 2tp2pp:stage=21,19[:dev=0,1,2,3]（owner: w-tp）
#include "pt10/parallel.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace pt10::parallel {
namespace {

[[noreturn]] void bad(const std::string& text, const std::string& why) {
  throw Error(Error::Code::InvalidArgument, "parse_topology: " + why, "input=\"" + text + "\"");
}

bool all_digits(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

std::uint32_t parse_u32(const std::string& text, const std::string& tok, bool allow_zero = false) {
  if (!all_digits(tok)) bad(text, "expected unsigned integer, got \"" + tok + "\"");
  const unsigned long v = std::stoul(tok);
  if ((!allow_zero && v == 0) || v > 64) bad(text, "integer out of range: \"" + tok + "\"");
  return static_cast<std::uint32_t>(v);
}

std::vector<std::uint32_t> parse_u32_list(const std::string& text, const std::string& value,
                                          const std::string& key, bool allow_zero = false) {
  std::vector<std::uint32_t> out;
  std::size_t pos = 0;
  while (true) {
    const std::size_t comma = value.find(',', pos);
    const std::string tok = value.substr(pos, comma == std::string::npos ? std::string::npos
                                                                         : comma - pos);
    if (tok.empty()) bad(text, "empty element in " + key);
    out.push_back(parse_u32(text, tok, allow_zero));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

}  // namespace

std::uint32_t Topology::stage_of(std::uint32_t layer) const noexcept {
  if (stage_layers.empty()) {
    // 均匀切分需要 n_layers，Topology 里没有；build_shard_plan 按 Profile.n_layers 展开。
    // 单 stage 时一切都属于 stage 0；多 stage 且未给显式 stage_layers 时返回 0（未定义）。
    return 0;
  }
  std::uint32_t cum = 0;
  for (std::uint32_t s = 0; s < stage_layers.size(); ++s) {
    cum += stage_layers[s];
    if (layer < cum) return s;
  }
  return stage_layers.empty() ? 0u : static_cast<std::uint32_t>(stage_layers.size() - 1);
}

Topology parse_topology(const std::string& text, std::uint32_t n_devices) {
  if (text.empty()) bad(text, "empty topology string");

  // 第一段：<lead>tp<after>[pp<n>] 或 pp<n>
  std::size_t colon = text.find(':');
  std::string head = text.substr(0, colon == std::string::npos ? std::string::npos : colon);
  if (head.empty()) bad(text, "empty topology head");

  Topology t;
  std::uint32_t tp = 0, pp = 0;
  bool pp_set = false;

  std::size_t pos = 0;
  std::string lead;
  while (pos < head.size() && std::isdigit(static_cast<unsigned char>(head[pos]))) {
    lead.push_back(head[pos++]);
  }
  if (head.compare(pos, 2, "tp") == 0) {
    // 形式：[<tp>]tp[<pp>]pp 或 tp<tp> 或 <tp>tp
    pos += 2;
    std::string mid;
    while (pos < head.size() && std::isdigit(static_cast<unsigned char>(head[pos]))) {
      mid.push_back(head[pos++]);
    }
    if (head.compare(pos, 2, "pp") == 0) {
      pos += 2;
      if (pos != head.size()) bad(text, "trailing characters after pp");
      if (lead.empty() || mid.empty()) bad(text, "expected <tp>tp<pp>pp");
      tp = parse_u32(text, lead);
      pp = parse_u32(text, mid);
      pp_set = true;
    } else {
      if (pos != head.size()) bad(text, "trailing characters in topology head");
      if (lead.empty() && mid.empty()) bad(text, "missing tp degree");
      if (!lead.empty() && !mid.empty() && lead != mid) {
        bad(text, "conflicting tp degrees \"" + lead + "\" and \"" + mid + "\"");
      }
      tp = parse_u32(text, mid.empty() ? lead : mid);
    }
  } else if (lead.empty() && head.compare(0, 2, "pp") == 0) {
    pos = 2;
    std::string p;
    while (pos < head.size() && std::isdigit(static_cast<unsigned char>(head[pos]))) {
      p.push_back(head[pos++]);
    }
    if (p.empty() || pos != head.size()) bad(text, "malformed pp topology");
    tp = 1;
    pp = parse_u32(text, p);
    pp_set = true;
  } else {
    bad(text, "expected tp<n> / <n>tp<m>pp / pp<n>");
  }
  if (!pp_set) pp = 1;
  if (tp == 0 || pp == 0) bad(text, "tp/pp must be positive");
  if (tp > 64 || pp > 64) bad(text, "tp/pp too large");
  t.tp = tp;
  t.pp = pp;

  // 其余段：k=v
  bool dev_set = false;
  if (colon != std::string::npos) {
    std::size_t p = colon + 1;
    while (p <= text.size()) {
      const std::size_t next = text.find(':', p);
      const std::string tok =
          text.substr(p, next == std::string::npos ? std::string::npos : next - p);
      if (!tok.empty()) {
        const std::size_t eq = tok.find('=');
        if (eq == std::string::npos) bad(text, "topology option without '=': \"" + tok + "\"");
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "stage") {
          if (t.pp == 1) bad(text, "stage= only valid with pp>1");
          t.stage_layers = parse_u32_list(text, val, "stage");
          if (t.stage_layers.size() != t.pp) {
            bad(text, "stage= needs exactly pp=" + std::to_string(t.pp) + " entries");
          }
        } else if (key == "dev") {
          const std::vector<std::uint32_t> devs = parse_u32_list(text, val, "dev", true);
          if (devs.size() != t.n_ranks()) {
            bad(text, "dev= needs exactly tp*pp=" + std::to_string(t.n_ranks()) + " entries");
          }
          std::vector<int> ids;
          for (std::uint32_t d : devs) ids.push_back(static_cast<int>(d));
          t.device_ids = std::move(ids);
          dev_set = true;
        } else {
          bad(text, "unknown topology option \"" + key + "\"");
        }
      }
      if (next == std::string::npos) break;
      p = next + 1;
    }
  }

  const std::uint32_t n_ranks = t.n_ranks();
  if (!dev_set) {
    if (n_devices > 0 && n_ranks > n_devices) {
      bad(text, "needs " + std::to_string(n_ranks) + " devices, only " +
                    std::to_string(n_devices) + " visible");
    }
    for (std::uint32_t i = 0; i < n_ranks; ++i) t.device_ids.push_back(static_cast<int>(i));
  } else {
    if (n_devices > 0) {
      std::vector<int> sorted = t.device_ids;
      std::sort(sorted.begin(), sorted.end());
      for (std::size_t i = 0; i < sorted.size(); ++i) {
        if (sorted[i] < 0 || static_cast<std::uint32_t>(sorted[i]) >= n_devices) {
          bad(text, "device id " + std::to_string(sorted[i]) + " out of range [0," +
                        std::to_string(n_devices) + ")");
        }
        if (i > 0 && sorted[i] == sorted[i - 1]) {
          bad(text, "duplicate device id " + std::to_string(sorted[i]));
        }
      }
    }
  }
  return t;
}

std::string to_string(const Topology& t) {
  std::ostringstream os;
  if (t.pp <= 1) {
    os << "tp" << t.tp;
  } else {
    os << t.tp << "tp" << t.pp << "pp";
  }
  if (!t.stage_layers.empty()) {
    os << ":stage=";
    for (std::size_t i = 0; i < t.stage_layers.size(); ++i) {
      if (i) os << ",";
      os << t.stage_layers[i];
    }
  }
  const std::uint32_t n = t.n_ranks();
  const bool is_identity = t.device_ids.size() == n &&
                           [&] {
                             for (std::uint32_t i = 0; i < n; ++i) {
                               if (t.device_ids[i] != static_cast<int>(i)) return false;
                             }
                             return true;
                           }();
  if (!t.device_ids.empty() && !is_identity) {
    os << ":dev=";
    for (std::size_t i = 0; i < t.device_ids.size(); ++i) {
      if (i) os << ",";
      os << t.device_ids[i];
    }
  }
  return os.str();
}

}  // namespace pt10::parallel
