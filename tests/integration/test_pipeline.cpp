// SPDX-License-Identifier: Apache-2.0
// tests/integration/test_pipeline.cpp — Phase 1：真实链路前半段（集成与数值黄金门）。
//
// 链路：真实 .gguf-bundle manifest → pt10::GgufBundle::open（text + ple 两分片）
//      → pt10::arch::profile_from_gguf（Profile 与 adapter 命名/必选张量）
//      → 定位单张量 → GgufBundle::decode_to_cpu（src/gguf 的 CPU 解码路径）
//      → 与独立 oracle（tests/integration/oracle/shale_dequant_oracle.hpp，shale dequant.hpp
//        @ a8dc9f3，MIT）逐位（float bit pattern）对拍
//      → 快照写入/比对 tests/integration/golden/qwen4_bundle_golden.txt。
//
// 用法：
//   pt10_test_integration                 # 校验模式：计算快照并与黄金文件逐键比对
//   pt10_test_integration --write-golden  # 生成模式：确认 oracle 逐位一致后重写黄金文件
//
// 环境变量：
//   PT10_QWEN4_MANIFEST            真实 .gguf-bundle manifest 路径（缺省回落到 WS-DEVGUET 默认路径）
//   PT10_INTEGRATION_GOLDEN_FILE   覆盖黄金文件路径（缺省 <源码>/golden/qwen4_bundle_golden.txt）
//
// **SKIP 口径（收紧后，2026-12-17 起）**：只有「环境里没有这套真实权重」才允许 SKIP——
//   ① manifest 路径不存在；② manifest 里引用的分片文件不存在（Error{Io} 且 message 以
//      "open failed" 或 "bundle path does not exist" 开头，前者于 GgufFile::open
//      src/gguf/gguf_file.cpp:183/:198，后者于 expand_gguf_paths src/gguf/bundle.cpp:309）。
// 这两种情况打印 SKIP 并以退出码 77 退出（CTest SKIP_RETURN_CODE=77），不 FAIL。
// **格式错误的 bundle 一律 FAIL**：manifest 的 JSON 语法错 / format 不是 gguf-bundle-v1 /
// 缺 text 组件 / 分片不是合法 GGUF（magic、版本、目录截断、张量范围越界）都返回 1。
// 判据刻意落在「文件级缺失」这一条 message 前缀上，而不是笼统的 Error::Code::Io——
// 否则截断/坏 magic 这类真缺陷会被当成环境问题跳过。黄金文件缺失属于仓库不完整，FAIL。
//
// 注意：黄金文件里的哈希由**oracle 从文件原始块**计算，不取自 src/gguf 的解码输出；
// src/gguf 的输出只用于与 oracle 逐位比较，不进入快照——避免黄金值同源导致的循环论证。

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "oracle/shale_dequant_oracle.hpp"
#include "pt10/arch.hpp"
#include "pt10/gguf.hpp"
#include "pt10/tensor.hpp"
#include "pt10/types.hpp"

namespace {

namespace fs = std::filesystem;
namespace orc = pt10_integration_oracle;

using pt10::DType;
using pt10::Error;
using pt10::GgufBundle;
using pt10::TensorInfo;

constexpr int kSkipReturnCode = 77;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

int g_checks = 0;
int g_failures = 0;

// SKIP 判定用：只看 Error::what() 的前缀（Error 把 detail 拼在 message 后面，
// 形如 "open failed: <path>"，因此前缀匹配即等价于命中 GgufFile::open 的文件缺失分支）。
bool starts_with(const std::string& s, const char* prefix) {
  return s.compare(0, std::strlen(prefix), prefix) == 0;
}

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

std::uint64_t fnv1a64_update(std::uint64_t h, const void* data, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= kFnvPrime;
  }
  return h;
}

std::string hex64(std::uint64_t v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
  return b;
}

std::string hex32(std::uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof(b), "%08x", v);
  return b;
}

std::string fmt_f32_hex(float v) {
  char b[64];
  std::snprintf(b, sizeof(b), "%a", static_cast<double>(v));
  return b;
}

std::string shape_str(const pt10::Shape& shape) {
  std::string out;
  for (std::size_t i = 0; i < shape.dims.size(); ++i) {
    if (i) out += "x";
    out += std::to_string(shape.dims[i]);
  }
  return out.empty() ? "scalar" : out;
}

// ---- 块量化 oracle 规格表（只覆盖本测试的黄金张量实际用到的量化类型）----
struct QuantSpec {
  DType dtype;
  std::uint64_t elems_per_block;
  std::uint64_t bytes_per_block;
  void (*decode)(const std::uint8_t*, float*);
};

const QuantSpec* quant_spec(DType dt) {
  static const QuantSpec kSpecs[] = {
      {DType::Q8_0, 32, 34, &orc::dequantize_q8_0},
      {DType::Q4_K, 256, 144, &orc::dequantize_q4_K},
      {DType::Q5_K, 256, 176, &orc::dequantize_q5_K},
      {DType::Q6_K, 256, 210, &orc::dequantize_q6_K},
      {DType::IQ4_NL, 32, 18, &orc::dequantize_iq4_nl},
  };
  for (const QuantSpec& s : kSpecs) {
    if (s.dtype == dt) return &s;
  }
  return nullptr;
}

// 从分片文件的 tensor 偏移处按块/按块字节读取原始数据（只读单张量范围，绝不整读文件）。
class RawReader {
 public:
  RawReader(const std::string& path, std::uint64_t offset) : in_(path, std::ios::binary) {
    if (!in_) throw std::runtime_error("RawReader: cannot open " + path);
    in_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in_) throw std::runtime_error("RawReader: seek failed: " + path);
  }

  void read_exact(void* dst, std::size_t n) {
    if (n == 0) return;
    in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (in_.gcount() != static_cast<std::streamsize>(n)) {
      throw std::runtime_error("RawReader: truncated read (short " + std::to_string(n) +
                               " bytes)");
    }
  }

 private:
  std::ifstream in_;
};

struct Snapshot {
  std::map<std::string, std::string> kv;
  std::size_t n_tensors_checked = 0;

  void put(const std::string& k, const std::string& v) { kv[k] = v; }
};

struct GoldenTensor {
  const char* name;
  DType expected_dtype;
};

// 覆盖真实 text 分片里所有可解 dtype 的最小可用张量（Q4_K/Q6_K/IQ4_NL 的真实分片里
// 只有巨型张量/词嵌入，必须整张量 decode_to_cpu 才能走公共 API 对拍；逐张量顺序释放）。
const GoldenTensor kGoldenTensors[] = {
    {"blk.0.ssm_beta_alpha.weight", DType::Q8_0},
    {"blk.0.ffn_down_shexp.weight", DType::Q8_0},
    {"blk.40.attn_k.weight", DType::Q5_K},
    {"blk.1.ple_conv1d.weight", DType::F16},
    {"blk.0.ffn_gate_inp.weight", DType::F32},
    {"blk.3.indexer.k_proj.weight", DType::BF16},
    {"blk.0.ffn_gate_exps.weight", DType::Q4_K},
    {"blk.16.ffn_down_exps.weight", DType::Q6_K},
    {"token_embd.weight", DType::IQ4_NL},
};

// 单张量：GgufFile::decode_to_cpu 输出 vs oracle（直接从分片原始字节解码）逐位对拍。返回快照条目。
void verify_tensor(const GgufBundle& bundle, const GoldenTensor& gt, Snapshot& snap) {
  const std::string name = gt.name;
  const std::string pfx = "tensor[" + name + "].";
  const TensorInfo* ti = bundle.find(name);
  check(ti != nullptr, "tensor exists in bundle: " + name);
  if (ti == nullptr) return;
  check(ti->dtype == gt.expected_dtype,
        name + " dtype expected " + pt10::to_string(gt.expected_dtype) + " got " +
            pt10::to_string(ti->dtype));

  const DType dt = ti->dtype;
  const std::uint64_t nelem = ti->shape.nelement();
  const QuantSpec* qs = quant_spec(dt);
  const bool is_quant = qs != nullptr;
  const bool is_f32 = dt == DType::F32;
  const bool is_f16 = dt == DType::F16 || dt == DType::BF16;

  if (!is_quant && !is_f32 && !is_f16) {
    check(false, name + ": dtype " + pt10::to_string(dt) + " has no oracle in tests/integration");
    return;
  }

  // 1) src/gguf 的解码输出（公共 API）
  pt10::CpuTensor ct = bundle.decode_to_cpu(name);
  check(ct.name == name, name + ": CpuTensor.name preserved");
  check(ct.shape == ti->shape, name + ": CpuTensor.shape matches TensorInfo");
  const DType expect_ct_dtype = (is_quant || is_f32) ? DType::F32 : dt;
  const std::size_t expect_ct_bytes =
      static_cast<std::size_t>((is_quant || is_f32) ? nelem * 4 : nelem * 2);
  const bool ct_shape_ok = ct.dtype == expect_ct_dtype && ct.bytes.size() == expect_ct_bytes;
  check(ct_shape_ok, name + ": decode_to_cpu dtype/byte-size contract (expected " +
                         pt10::to_string(expect_ct_dtype) + " x " +
                         std::to_string(expect_ct_bytes) + " bytes, got " +
                         pt10::to_string(ct.dtype) + " x " +
                         std::to_string(ct.bytes.size()) + " bytes)");
  if (!ct_shape_ok) {
    snap.put(pfx + "dtype", pt10::to_string(dt));
    snap.put(pfx + "shape", shape_str(ti->shape));
    snap.put(pfx + "oracle", "DECODE_CONTRACT_FAIL");
    return;
  }

  // 2) 从分片文件原始字节独立解码并与 ct.bytes 逐位比较 + 计算 oracle 输出哈希
  const std::string part_path = bundle.parts().at(static_cast<std::size_t>(ti->part_index)).path();
  RawReader reader(part_path, ti->file_offset);

  std::uint64_t hash = kFnvOffset;
  std::uint64_t mismatches = 0;       // 量化：坏块数；标量：坏元素数
  std::uint64_t first_bad_index = 0;
  bool have_first_bad = false;
  std::array<std::uint32_t, 4> sample{{0, 0, 0, 0}};

  if (is_quant) {
    const std::uint64_t be = qs->elems_per_block;
    const std::uint64_t bb = qs->bytes_per_block;
    check(nelem % be == 0, name + ": nelem divisible by oracle block elems");
    const std::uint64_t nblocks = nelem / be;
    const std::uint64_t blocks_per_chunk = std::max<std::uint64_t>(1, (1u << 20) / bb);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(blocks_per_chunk * bb));
    std::vector<float> tmp(static_cast<std::size_t>(be));

    std::uint64_t done = 0;
    while (done < nblocks) {
      const std::uint64_t take = std::min(blocks_per_chunk, nblocks - done);
      reader.read_exact(raw.data(), static_cast<std::size_t>(take * bb));
      for (std::uint64_t b = 0; b < take; ++b) {
        const std::uint64_t gi = done + b;
        qs->decode(raw.data() + b * bb, tmp.data());
        const std::byte* got = ct.bytes.data() + static_cast<std::size_t>(gi * be) * 4;
        if (std::memcmp(got, tmp.data(), static_cast<std::size_t>(be) * 4) != 0) {
          if (!have_first_bad) {
            for (std::uint64_t e = 0; e < be; ++e) {
              std::uint32_t a = 0, o = 0;
              std::memcpy(&a, got + e * 4, 4);
              std::memcpy(&o, &tmp[static_cast<std::size_t>(e)], 4);
              if (a != o) {
                first_bad_index = gi * be + e;
                have_first_bad = true;
                break;
              }
            }
          }
          ++mismatches;
        }
        if (gi == 0) {
          for (int i = 0; i < 4; ++i) {
            std::memcpy(&sample[static_cast<std::size_t>(i)], &tmp[static_cast<std::size_t>(i)], 4);
          }
        }
        hash = fnv1a64_update(hash, tmp.data(), static_cast<std::size_t>(be) * sizeof(float));
      }
      done += take;
    }
    if (mismatches > 0) {
      std::fprintf(stderr, "  %s: %llu quant block(s) mismatch, first bad element %llu\n",
                   name.c_str(), static_cast<unsigned long long>(mismatches),
                   static_cast<unsigned long long>(first_bad_index));
    }
  } else if (is_f32) {
    const std::size_t total = static_cast<std::size_t>(nelem * 4);
    check(ti->n_bytes >= total, name + ": TensorInfo.n_bytes covers F32 payload");
    std::vector<std::uint8_t> buf(std::min<std::size_t>(total, 1u << 20));
    std::size_t pos = 0;
    while (pos < total) {
      const std::size_t n = std::min(buf.size(), total - pos);
      reader.read_exact(buf.data(), n);
      if (std::memcmp(buf.data(), ct.bytes.data() + pos, n) != 0) {
        for (std::size_t e = 0; e < n / 4; ++e) {
          if (std::memcmp(buf.data() + e * 4, ct.bytes.data() + pos + e * 4, 4) != 0) {
            if (!have_first_bad) {
              first_bad_index = pos / 4 + e;
              have_first_bad = true;
            }
            ++mismatches;
          }
        }
      }
      if (pos == 0) {
        for (int i = 0; i < 4; ++i) {
          std::memcpy(&sample[static_cast<std::size_t>(i)], buf.data() + i * 4, 4);
        }
      }
      hash = fnv1a64_update(hash, buf.data(), n);
      pos += n;
    }
    if (mismatches > 0) {
      std::fprintf(stderr, "  %s: %llu F32 element(s) mismatch, first bad element %llu\n",
                   name.c_str(), static_cast<unsigned long long>(mismatches),
                   static_cast<unsigned long long>(first_bad_index));
    }
  } else {  // F16 / BF16：原样字节 + oracle 转 F32 后哈希
    const std::size_t total = static_cast<std::size_t>(nelem * 2);
    check(ti->n_bytes >= total, name + ": TensorInfo.n_bytes covers 2-byte payload");
    std::vector<std::uint8_t> buf(std::min<std::size_t>(total, 1u << 20));
    std::vector<float> fbuf(buf.size() / 2);
    std::size_t pos = 0;
    while (pos < total) {
      const std::size_t n = std::min(buf.size(), total - pos);
      reader.read_exact(buf.data(), n);
      if (std::memcmp(buf.data(), ct.bytes.data() + pos, n) != 0) {
        for (std::size_t e = 0; e < n / 2; ++e) {
          if (std::memcmp(buf.data() + e * 2, ct.bytes.data() + pos + e * 2, 2) != 0) {
            if (!have_first_bad) {
              first_bad_index = pos / 2 + e;
              have_first_bad = true;
            }
            ++mismatches;
          }
        }
      }
      const int cnt = static_cast<int>(n / 2);
      if (dt == DType::F16) {
        orc::dequantize_f16(buf.data(), fbuf.data(), cnt);
      } else {
        orc::dequantize_bf16(buf.data(), fbuf.data(), cnt);
      }
      if (pos == 0) {
        for (int i = 0; i < 4; ++i) {
          std::memcpy(&sample[static_cast<std::size_t>(i)], &fbuf[static_cast<std::size_t>(i)], 4);
        }
      }
      hash = fnv1a64_update(hash, fbuf.data(), static_cast<std::size_t>(cnt) * sizeof(float));
      pos += n;
    }
    if (mismatches > 0) {
      std::fprintf(stderr, "  %s: %llu scalar element(s) mismatch, first bad element %llu\n",
                   name.c_str(), static_cast<unsigned long long>(mismatches),
                   static_cast<unsigned long long>(first_bad_index));
    }
  }

  check(mismatches == 0, name + ": src/gguf decode bit-exact vs oracle");

  snap.put(pfx + "dtype", pt10::to_string(dt));
  snap.put(pfx + "shape", shape_str(ti->shape));
  snap.put(pfx + "nelements", std::to_string(nelem));
  snap.put(pfx + "raw_bytes", std::to_string(ti->n_bytes));
  snap.put(pfx + "decoded_dtype", pt10::to_string(ct.dtype));
  snap.put(pfx + "decoded_bytes", std::to_string(ct.bytes.size()));
  snap.put(pfx + "hash_fnv1a64", hex64(hash));
  snap.put(pfx + "first4_f32_hex", hex32(sample[0]) + " " + hex32(sample[1]) + " " +
                                      hex32(sample[2]) + " " + hex32(sample[3]));
  snap.put(pfx + "oracle", mismatches == 0 ? "bit_exact" : "MISMATCH");

  ++snap.n_tensors_checked;
  std::printf("[integration] tensor %-30s dtype=%-6s nelem=%-10llu mismatches=%llu hash=%s\n",
              name.c_str(), pt10::to_string(dt).c_str(),
              static_cast<unsigned long long>(nelem),
              static_cast<unsigned long long>(mismatches), hex64(hash).c_str());
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  const bool write_golden = (argc > 1 && std::string(argv[1]) == "--write-golden");

  std::string manifest;
  if (const char* e = std::getenv("PT10_QWEN4_MANIFEST")) {
    manifest = e;
  } else if (const char* e2 = std::getenv("PT10_QWEN4_BUNDLE")) {
    manifest = e2;
  } else {
    manifest = "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle";
  }

  if (!fs::exists(manifest)) {
    std::printf("[integration] SKIP: bundle manifest not found: %s\n", manifest.c_str());
    return kSkipReturnCode;
  }

  GgufBundle bundle;
  try {
    bundle = GgufBundle::open(manifest);
  } catch (const Error& e) {
    // 只有「引用的分片文件不存在」算环境缺失。两个来源：
    //   GgufFile::open 的 "open failed"（src/gguf/gguf_file.cpp:183 Windows / :198 POSIX）；
    //   expand_gguf_paths 的 "bundle path does not exist"（src/gguf/bundle.cpp:309，
    //   manifest 的 text/ple 组件指向不存在的文件时走这里）。
    // 其余 Error{Io}（bad GGUF magic、truncated GGUF、tensor extends past end of file …）
    // 与全部其他错误码都是真缺陷 -> FAIL。
    if (e.code() == Error::Code::Io &&
        (starts_with(e.what(), "open failed") ||
         starts_with(e.what(), "bundle path does not exist"))) {
      std::printf("[integration] SKIP: bundle part file missing: %s\n", e.what());
      return kSkipReturnCode;
    }
    std::fprintf(stderr, "FAIL: GgufBundle::open(%s): %s\n", manifest.c_str(), e.what());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: GgufBundle::open(%s): %s\n", manifest.c_str(), e.what());
    return 1;
  }

  Snapshot snap;
  try {
    // ---- 1. bundle 视图 + arch::profile_from_gguf ----
    check(bundle.n_parts() == 2, "manifest bundle has 2 parts (text + ple)");
    const pt10::arch::Profile profile = pt10::arch::profile_from_gguf(bundle.primary());

    snap.put("meta.architecture", profile.gguf_architecture);
    snap.put("meta.model_name", profile.model_name);
    snap.put("meta.kind", pt10::arch::to_string(profile.kind));
    snap.put("meta.n_layers", std::to_string(profile.n_layers));
    snap.put("meta.n_mtp_layers", std::to_string(profile.n_mtp_layers));
    snap.put("meta.hidden", std::to_string(profile.hidden));
    snap.put("meta.vocab", std::to_string(profile.vocab));
    snap.put("meta.context_train", std::to_string(profile.context_train));
    snap.put("meta.preferred_activation", pt10::to_string(profile.preferred_activation));

    // hyper-connection（HC）几何：GGUF 键 `qwen4exp.hyper_connection.count` / `.low_rank`
    // （src/arch/profile_builder.cpp:75-76）。真实 bundle 必须 has_hc()==true；若这两个键
    // 静默变 0，v0 前向会按「不带 HC」走单流残差而算错（arch.hpp:108-113 明令不允许），
    // 因此这里对真实 bundle 直接断言，并把两个键钉进黄金快照。
    snap.put("meta.hc.count", std::to_string(profile.hc_count));
    snap.put("meta.hc.low_rank", std::to_string(profile.hc_lowrank));
    snap.put("meta.hc.stream_width", std::to_string(profile.hc_count * profile.hidden));
    check(profile.has_hc(), "profile.has_hc() true for the real qwen4exp bundle (HC must not read 0)");
    check(profile.hc_lowrank * 8 == profile.hidden,
          "HC low_rank == hidden/8 (NInfer 校验口径, qwen4_exp/config.cpp)");
    check(profile.hc_count == 4, "HC count == 4 (NInfer 校验口径)");

    snap.put("meta.attn.n_heads", std::to_string(profile.attn.n_heads));
    snap.put("meta.attn.n_kv_heads", std::to_string(profile.attn.n_kv_heads));
    snap.put("meta.attn.head_dim", std::to_string(profile.attn.head_dim));
    snap.put("meta.attn.qsa_enabled", profile.attn.qsa_enabled ? "1" : "0");
    snap.put("meta.attn.qsa_index_heads", std::to_string(profile.attn.qsa_index_heads));
    snap.put("meta.attn.qsa_index_topk", std::to_string(profile.attn.qsa_index_topk));
    snap.put("meta.attn.qsa_index_rope_dim", std::to_string(profile.attn.qsa_index_rope_dim));
    snap.put("meta.attn.partial_rotary_dim", std::to_string(profile.attn.partial_rotary_dim));
    snap.put("meta.attn.rope_theta", fmt_f32_hex(profile.attn.rope_theta));
    snap.put("meta.attn.gdn_num_v_heads", std::to_string(profile.attn.gdn_num_v_heads));
    snap.put("meta.attn.gdn_num_k_heads", std::to_string(profile.attn.gdn_num_k_heads));
    snap.put("meta.attn.gdn_head_qk", std::to_string(profile.attn.gdn_head_qk));
    snap.put("meta.attn.gdn_head_v", std::to_string(profile.attn.gdn_head_v));
    snap.put("meta.attn.gdn_conv_kernel", std::to_string(profile.attn.gdn_conv_kernel));

    snap.put("meta.mlp.intermediate", std::to_string(profile.mlp.intermediate));
    snap.put("meta.mlp.activation", profile.mlp.activation);

    snap.put("meta.moe.n_experts", std::to_string(profile.moe.n_experts));
    snap.put("meta.moe.experts_per_token", std::to_string(profile.moe.experts_per_token));
    snap.put("meta.moe.shared_experts", std::to_string(profile.moe.shared_experts));
    snap.put("meta.moe.n_group", std::to_string(profile.moe.n_group));
    snap.put("meta.moe.topk_group", std::to_string(profile.moe.topk_group));
    snap.put("meta.moe.intermediate", std::to_string(profile.moe.intermediate));
    snap.put("meta.moe.first_layer", std::to_string(profile.moe.first_layer));
    snap.put("meta.moe.renormalize", profile.moe.renormalize ? "1" : "0");
    snap.put("meta.moe.score_function", profile.moe.score_function);

    snap.put("meta.ple.enabled", profile.ple.enabled ? "1" : "0");
    snap.put("meta.ple.ngram_size", std::to_string(profile.ple.ngram_size));
    snap.put("meta.ple.conv_kernel", std::to_string(profile.ple.conv_kernel));
    snap.put("meta.ple.start_layer", std::to_string(profile.ple.start_layer));
    snap.put("meta.ple.end_layer", std::to_string(profile.ple.end_layer));
    snap.put("meta.ple.table_rows", std::to_string(profile.ple.table_rows));
    snap.put("meta.ple.table_cols", std::to_string(profile.ple.table_cols));
    snap.put("meta.ple.kv_len_shrink", std::to_string(profile.ple.kv_len_shrink));
    snap.put("meta.ple.eos_token_id", std::to_string(profile.ple.eos_token_id));

    snap.put("meta.norm.input.type", profile.input_norm.type);
    snap.put("meta.norm.input.eps", fmt_f32_hex(profile.input_norm.eps));
    snap.put("meta.norm.post_attn.type", profile.post_attn_norm.type);
    snap.put("meta.norm.post_attn.eps", fmt_f32_hex(profile.post_attn_norm.eps));
    snap.put("meta.norm.final.type", profile.final_norm.type);
    snap.put("meta.norm.final.eps", fmt_f32_hex(profile.final_norm.eps));

    // 层类型统计
    std::uint32_t n_linear = 0, n_full = 0, n_mlp = 0, n_moe = 0;
    for (const pt10::arch::LayerKind lk : profile.layer_kinds) {
      switch (lk) {
        case pt10::arch::LayerKind::LinearAttn: ++n_linear; break;
        case pt10::arch::LayerKind::FullAttn: ++n_full; break;
        case pt10::arch::LayerKind::Mlp: ++n_mlp; break;
        case pt10::arch::LayerKind::Moe: ++n_moe; break;
      }
    }
    check(profile.layer_kinds.size() == profile.n_layers, "layer_kinds size == n_layers");
    check(profile.layer_has_ple.size() == profile.n_layers, "layer_has_ple size == n_layers");
    snap.put("meta.layer_kinds.count", std::to_string(profile.layer_kinds.size()));
    snap.put("meta.layer_kinds.linear_attn", std::to_string(n_linear));
    snap.put("meta.layer_kinds.full_attn", std::to_string(n_full));
    snap.put("meta.layer_kinds.mlp", std::to_string(n_mlp));
    snap.put("meta.layer_kinds.moe", std::to_string(n_moe));
    std::uint32_t n_has_ple = 0;
    for (const bool b : profile.layer_has_ple) {
      if (b) ++n_has_ple;
    }
    snap.put("meta.layer_has_ple.count", std::to_string(n_has_ple));

    // 关键结构不变量（不只是写进快照，对真实 bundle 直接断言）
    check(profile.kind == pt10::arch::ModelKind::Qwen4ExpMoE,
          "profile.kind == Qwen4ExpMoE for qwen4exp bundle");
    check(profile.gguf_architecture == "qwen4exp", "general.architecture == qwen4exp");

    // ---- 2. bundle 视图快照（分片、目录、PLE 组件定位）----
    snap.put("bundle.n_parts", std::to_string(bundle.n_parts()));
    snap.put("bundle.primary_basename",
             fs::path(bundle.primary().path()).filename().string());
    snap.put("bundle.tensor_count", std::to_string(bundle.tensors().size()));

    // split.* 元数据的**观测**（不是校验）。v0 明确不对 split.tensors.count 做一致性校验
    // （协调器裁决，看板 T-7 第 7 项）。实测（2026-12-17 WS-DEVGUET，直接开两个分片 dump kv）：
    //   text 分片 …-text-UD-Q4_K_XL.gguf：n_kv=73、n_tensors=911，**无任何 split.* 键**；
    //   ple   分片 …-ple-Q8_0.gguf：n_kv=3，只有 split.count=2 / split.no=1 /
    //         split.tensors.count=912 三个键（gguf-split 把整份 PLE 表当成 text 的第 2 片切）。
    // 因此「声明 912」与「单片实有 911」本来就不相等：912 = text 911 + ple 1，
    // 正确口径是跨片求和后再比，而本层没有跨片求和的契约，故 v0 只观测不判。
    // 下面把声明值原样写进快照，一旦上游换切分方式或元数据漂移，快照会显式变红而不是静默通过。
    // 这与 docs/BUNDLE-QWEN4.md 一致：:15 说 manifest 的 text 组件是「单文件 GGUF v3（无 split.* 键）」，
    // :16/:73 说 ple 分片自带 split.count=2 / split.no=1 / split.tensors.count=912。
    // （:24-28/:74 讲的是另一种形态 `-NNNNN-of-MMMMM.gguf` 分片目录，那是 unsloth 的另一份权重，
    //  与本 manifest 的 text/ple 组件不是同一文件，两者不矛盾。）
    for (std::size_t pi = 0; pi < bundle.parts().size(); ++pi) {
      const pt10::GgufFile& pf = bundle.parts()[pi];
      const std::string pfx = "bundle.split.part" + std::to_string(pi) + ".";
      snap.put(pfx + "basename", fs::path(pf.path()).filename().string());
      snap.put(pfx + "has_split_keys", pf.has("split.count") ? "1" : "0");
      snap.put(pfx + "count", std::to_string(pf.get_i64("split.count", -1)));
      snap.put(pfx + "no", std::to_string(pf.get_i64("split.no", -1)));
      snap.put(pfx + "tensors_count_declared", std::to_string(pf.get_i64("split.tensors.count", -1)));
      snap.put(pfx + "tensors_actual", std::to_string(pf.n_tensors()));
    }
    // 观测事实的断言（只钉「实测到的键位确实是这样」，不把它当正确性门）。
    const pt10::GgufFile& text_part = bundle.parts().at(0);
    const pt10::GgufFile& ple_part = bundle.parts().at(1);
    check(!text_part.has("split.count"),
          "observation: text part carries NO split.* keys (911 tensors, n_kv=73)");
    check(text_part.n_tensors() == 911, "observation: text part actually holds 911 tensors");
    check(ple_part.get_i64("split.count", -1) == 2, "observation: ple part declares split.count=2");
    check(ple_part.get_i64("split.no", -1) == 1, "observation: ple part declares split.no=1");
    check(ple_part.get_i64("split.tensors.count", -1) == 912,
          "observation: ple part declares split.tensors.count=912 (NOT checked against 911+1 by v0)");
    check(ple_part.n_tensors() == 1, "observation: ple part actually holds 1 tensor");
    check(bundle.tensors().size() == 912,
          "observation: 912 catalog entries = 911 text + 1 ple (cross-part sum, not per-part)");

    const TensorInfo* ple_ti = bundle.find("per_layer_token_embd.weight");
    check(ple_ti != nullptr, "PLE table tensor per_layer_token_embd.weight located in bundle");
    if (ple_ti != nullptr) {
      snap.put("bundle.ple_tensor.dtype", pt10::to_string(ple_ti->dtype));
      snap.put("bundle.ple_tensor.shape", shape_str(ple_ti->shape));
      snap.put("bundle.ple_tensor.raw_bytes", std::to_string(ple_ti->n_bytes));
      snap.put("bundle.ple_tensor.part_index", std::to_string(ple_ti->part_index));
      snap.put("bundle.ple_tensor.part_basename",
               fs::path(bundle.parts().at(static_cast<std::size_t>(ple_ti->part_index)).path())
                   .filename()
                   .string());
      check(ple_ti->part_index != 0, "PLE table lives in the ple part, not the text part");
      // PLE 表的真实形状（T-5/T-6 独立核过）：GGUF ne = [128, 160003584]，按本树 Shape 约定
      // dims[0] = GGUF ne[0] = 128（每行元素数 = cols）、行数 = nelem/dims[0] = 160,003,584；
      // nelem = 20,480,458,752，Q8_0 几何 34 B/32 值（1.0625 B/值）=> n_bytes = 21,760,487,424 B
      // = 20.266 GiB；分片文件大小 21,760,487,616 B（差 192 B 头/目录）。
      // 同时钉住「真实 bundle 的 metadata 里没有 ple.table_rows / ple.table_cols 键」：
      // 上面 meta.ple.table_rows/table_cols 恒为 0 不是 bug，是权重本身不声明；
      // 表的行列只能从张量目录取（src/ple 的 open_from_bundle 已改成这么做到）。
      snap.put("bundle.ple_tensor.rows_from_shape",
               std::to_string(ple_ti->shape.nelement() / ple_ti->shape.dims.front()));
      snap.put("bundle.ple_tensor.cols_from_shape", std::to_string(ple_ti->shape.dims.front()));
      snap.put("bundle.ple_tensor.part_file_bytes",
               std::to_string(fs::file_size(bundle.parts()
                                                .at(static_cast<std::size_t>(ple_ti->part_index))
                                                .path())));
      check(ple_ti->shape.dims.size() == 2 && ple_ti->shape.dims.front() == 128 &&
                ple_ti->shape.nelement() / ple_ti->shape.dims.front() == 160003584ULL,
            "PLE table geometry: cols=128, rows=160003584");
      // n_bytes 按 ggml 行几何算（src/gguf/ggml_types.cpp:94-101）：Q8_0 = 32 元素/34 字节块
      // （同文件 :25 的 {8,"Q8_0",32,34}），128 元素/行 = 4 块 = 136 B/行，
      // 乘 160,003,584 行 = 21,760,487,424 B。**不是** 1 B/值。
      check(ple_ti->n_bytes == 21760487424ULL,
            "PLE table n_bytes == 136 B/row x 160003584 rows == 21760487424");
      check(ple_ti->n_bytes * 32ULL == ple_ti->shape.nelement() * 34ULL,
            "PLE table n_bytes matches Q8_0 geometry (34 B per 32 values)");
      check(!profile.ple.enabled || profile.ple.table_rows == 0,
            "real bundle declares no ple.table_rows (0 expected; rows come from the tensor dir)");
    }

    // ---- 3. ArchAdapter：role -> 张量名、必选张量表 ----
    std::unique_ptr<pt10::arch::ArchAdapter> adapter =
        pt10::arch::create_adapter(profile.kind);
    check(adapter != nullptr, "create_adapter(profile.kind) returns adapter");
    if (adapter != nullptr) {
      const std::vector<std::string> req = adapter->required_tensors(profile);
      std::size_t present = 0, missing = 0;
      std::string first_missing;
      std::uint64_t req_hash = kFnvOffset;
      for (const std::string& n : req) {
        req_hash = fnv1a64_update(req_hash, n.data(), n.size());
        req_hash = fnv1a64_update(req_hash, "\n", 1);
        if (bundle.find(n) != nullptr) {
          ++present;
        } else {
          ++missing;
          if (first_missing.empty()) first_missing = n;
        }
      }
      check(missing == 0,
            "adapter required tensors all present; missing=" + std::to_string(missing) +
                " first=" + first_missing);
      snap.put("arch.adapter.kind", pt10::arch::to_string(adapter->kind()));
      snap.put("arch.adapter.required_count", std::to_string(req.size()));
      snap.put("arch.adapter.required_present", std::to_string(present));
      snap.put("arch.adapter.required_missing", std::to_string(missing));
      snap.put("arch.adapter.required_hash_fnv1a64", hex64(req_hash));

      // 找首个 FullAttn / LinearAttn 层
      std::int64_t first_full = -1, first_linear = -1;
      for (std::uint32_t l = 0; l < profile.layer_kinds.size(); ++l) {
        if (profile.layer_kinds[l] == pt10::arch::LayerKind::FullAttn && first_full < 0) {
          first_full = static_cast<std::int64_t>(l);
        }
        if (profile.layer_kinds[l] == pt10::arch::LayerKind::LinearAttn && first_linear < 0) {
          first_linear = static_cast<std::int64_t>(l);
        }
      }
      snap.put("arch.first_full_attn_layer", std::to_string(first_full));
      snap.put("arch.first_linear_attn_layer", std::to_string(first_linear));

      auto record_role = [&](const std::string& label, std::uint32_t layer,
                             pt10::arch::TensorRole role) {
        const std::string tn = adapter->tensor_name(profile, layer, role);
        check(bundle.find(tn) != nullptr, "adapter role " + label + " -> " + tn + " exists in bundle");
        snap.put("arch.role." + label, tn);
      };
      record_role("global.token_embedding", 0, pt10::arch::TensorRole::TokenEmbedding);
      record_role("global.final_norm", 0, pt10::arch::TensorRole::FinalNorm);
      record_role("global.lm_head", 0, pt10::arch::TensorRole::LmHead);
      if (first_full >= 0) {
        const auto l = static_cast<std::uint32_t>(first_full);
        record_role("full_attn.attn_q", l, pt10::arch::TensorRole::AttnQ);
        record_role("full_attn.attn_k", l, pt10::arch::TensorRole::AttnK);
        record_role("full_attn.attn_v", l, pt10::arch::TensorRole::AttnV);
        record_role("full_attn.attn_o", l, pt10::arch::TensorRole::AttnO);
        record_role("full_attn.attn_q_norm", l, pt10::arch::TensorRole::AttnQNorm);
        record_role("full_attn.attn_k_norm", l, pt10::arch::TensorRole::AttnKNorm);
        record_role("full_attn.qsa_index_q", l, pt10::arch::TensorRole::QsaIndexQ);
        record_role("full_attn.qsa_index_k", l, pt10::arch::TensorRole::QsaIndexK);
        record_role("full_attn.qsa_index_norm", l, pt10::arch::TensorRole::QsaIndexNorm);
        record_role("full_attn.moe_gate", l, pt10::arch::TensorRole::MoeGate);
        record_role("full_attn.moe_exp_down", l, pt10::arch::TensorRole::MoeExpDown);
        record_role("full_attn.moe_exp_gate_up", l, pt10::arch::TensorRole::MoeExpGateUp);
        record_role("full_attn.moe_shared_gate", l, pt10::arch::TensorRole::MoeSharedGate);
        record_role("full_attn.moe_shared_up", l, pt10::arch::TensorRole::MoeSharedUp);
        record_role("full_attn.moe_shared_down", l, pt10::arch::TensorRole::MoeSharedDown);
      }
      if (first_linear >= 0) {
        const auto l = static_cast<std::uint32_t>(first_linear);
        record_role("linear.gdn_qkv", l, pt10::arch::TensorRole::GdnQkv);
        record_role("linear.gdn_conv_w", l, pt10::arch::TensorRole::GdnConvW);
        record_role("linear.gdn_alog", l, pt10::arch::TensorRole::GdnAlog);
        record_role("linear.gdn_down", l, pt10::arch::TensorRole::GdnDown);
        record_role("linear.gdn_norm", l, pt10::arch::TensorRole::GdnNorm);
        record_role("linear.gdn_out", l, pt10::arch::TensorRole::GdnOut);
      }
      if (profile.ple.enabled) {
        const auto l = profile.ple.start_layer;
        record_role("ple.conv_w", l, pt10::arch::TensorRole::PleConvW);
        record_role("ple.dense", l, pt10::arch::TensorRole::PleDense);
        record_role("ple.key_norm", l, pt10::arch::TensorRole::PleKeyNorm);
        record_role("ple.value_norm", l, pt10::arch::TensorRole::PleValueNorm);
        record_role("ple.routing", l, pt10::arch::TensorRole::PleRouting);
      }
    }

    // ---- 4. 单张量 CPU 解码 vs 独立 oracle 逐位对拍 + 黄金快照 ----
    for (const GoldenTensor& gt : kGoldenTensors) {
      verify_tensor(bundle, gt, snap);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
    return 1;
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "pt10_test_integration: checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
  }

  // ---- 5. 黄金文件写入 / 比对 ----
  std::string golden_path;
  if (const char* e = std::getenv("PT10_INTEGRATION_GOLDEN_FILE")) {
    golden_path = e;
  } else {
    golden_path = std::string(PT10_INTEGRATION_GOLDEN_DIR) + "/qwen4_bundle_golden.txt";
  }

  if (write_golden) {
    const fs::path gp(golden_path);
    if (gp.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(gp.parent_path(), ec);
    }
    std::ofstream out(golden_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::fprintf(stderr, "FAIL: cannot write golden file: %s\n", golden_path.c_str());
      return 1;
    }
    out << "# pt10 integration golden v1 — Phase 1 (real bundle -> profile -> single-tensor decode -> oracle)\n"
        << "# 由 tests/integration/test_pipeline.cpp 自动生成；请勿手改。生成/更新命令见 golden/README.md。\n"
        << "# 生成命令（WS-DEVGUET /public/src/pt10-w-integrate）:\n"
        << "#   cmake --build build --target pt10_test_integration -j 8\n"
        << "#   PT10_QWEN4_MANIFEST=/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \\\n"
        << "#     ./build/tests/integration/pt10_test_integration --write-golden\n"
        << "# 校验命令: ctest --test-dir build -R '^integration_pipeline$' --output-on-failure\n"
        << "# 生成条件: 2026-12-17 WS-DEVGUET（g++ 14.2, Release），纯主机侧（不用 GPU），\n"
        << "#   free -g available=30 GiB，ninfer-serve 已停止，GPU0 161 MiB（空闲）其余 0 MiB。\n"
        << "# oracle: tests/integration/oracle/shale_dequant_oracle.hpp <- shale\n"
        << "#   engine/include/strata/artifact/dequant.hpp @ a8dc9f388181be32e863747226e333b640d8c99a (MIT)\n"
        << "# hash: 64-bit FNV-1a（offset 14695981039346656037, prime 1099511628211）逐字节作用于\n"
        << "#   oracle 解码出的 canonical F32 小端字节流（F16/BF16 经 oracle 转 F32；F32 原样）。\n"
        << "# SKIP 只允许两种情形（退出码 77，CTest SKIP_RETURN_CODE=77）：manifest 路径不存在、\n"
        << "#   或 manifest 引用的分片文件不存在。格式错误的 bundle（JSON 语法错 / format 不是\n"
        << "#   gguf-bundle-v1 / 缺 text 组件 / 分片不是合法 GGUF）一律 FAIL。\n"
        << "# 黄金值只由独立 oracle 从分片原始字节计算；src/gguf 的输出只参与逐位比对，不进快照。\n";
    for (const auto& kv : snap.kv) {
      out << kv.first << "=" << kv.second << "\n";
    }
    out.flush();
    if (!out) {
      std::fprintf(stderr, "FAIL: write error on golden file: %s\n", golden_path.c_str());
      return 1;
    }
    std::printf("pt10_test_integration: WROTE golden (%zu keys, %zu tensors) -> %s\n",
                snap.kv.size(), snap.n_tensors_checked, golden_path.c_str());
    return 0;
  }

  // 校验模式
  std::ifstream in(golden_path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "FAIL: golden file missing: %s\n", golden_path.c_str());
    return 1;
  }
  std::map<std::string, std::string> golden;
  std::string line;
  int line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const std::size_t pos = line.find('=');
    if (pos == std::string::npos) {
      std::fprintf(stderr, "FAIL: golden line %d has no '=': %s\n", line_no, line.c_str());
      return 1;
    }
    golden[line.substr(0, pos)] = line.substr(pos + 1);
  }

  int diffs = 0;
  std::size_t matched = 0;
  for (const auto& kv : snap.kv) {
    const auto it = golden.find(kv.first);
    if (it == golden.end()) {
      if (diffs < 30) std::fprintf(stderr, "GOLDEN MISSING KEY: %s\n", kv.first.c_str());
      ++diffs;
    } else if (it->second != kv.second) {
      if (diffs < 30) {
        std::fprintf(stderr, "GOLDEN MISMATCH %s: golden=%s computed=%s\n", kv.first.c_str(),
                     it->second.c_str(), kv.second.c_str());
      }
      ++diffs;
    } else {
      ++matched;
    }
  }
  for (const auto& kv : golden) {
    if (snap.kv.find(kv.first) == snap.kv.end()) {
      if (diffs < 30) std::fprintf(stderr, "GOLDEN EXTRA KEY: %s\n", kv.first.c_str());
      ++diffs;
    }
  }
  if (diffs > 0) {
    std::fprintf(stderr, "pt10_test_integration: golden mismatch: diffs=%d matched=%zu (%s)\n",
                 diffs, matched, golden_path.c_str());
    return 1;
  }
  std::printf("pt10_test_integration: OK checks=%d failures=0 tensors=%zu golden_keys=%zu (%s)\n",
              g_checks, snap.n_tensors_checked, matched, golden_path.c_str());
  return 0;
}
