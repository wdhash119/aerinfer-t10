// SPDX-License-Identifier: Apache-2.0
// PLE 单测（w-kvple）：合成 GGUF 表 + 真实 -ple-Q8_0.gguf 对拍；
// 三档驻留策略（HostMmapOnly / PinnedHostUva / GpuMirrorPartial）与降级原因。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gguf_test_util.hpp"
#include "ple_internal.hpp"
#include "pt10/gguf.hpp"
#include "pt10/ple.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    ++g_failures;
  }
}

std::uint16_t f32_to_half(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
  std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

float half_to_f32_local(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      return std::ldexp(static_cast<float>(mant), -24) * (sign ? -1.0f : 1.0f);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// 独立 Q8_0 行解码（与库实现不同代码路径，用于对拍）。
std::vector<float> oracle_q8_row(const std::uint8_t* row, std::uint32_t cols) {
  std::vector<float> out(cols);
  for (std::uint32_t b = 0; b < cols / 32; ++b) {
    const std::uint8_t* blk = row + b * 34;
    std::uint16_t d16 = static_cast<std::uint16_t>(blk[0]) |
                        (static_cast<std::uint16_t>(blk[1]) << 8);
    const float d = half_to_f32_local(d16);
    for (std::uint32_t i = 0; i < 32; ++i) {
      const std::int8_t q = static_cast<std::int8_t>(blk[2 + i]);
      out[b * 32 + i] = d * static_cast<float>(q);
    }
  }
  return out;
}

void append_u32(std::vector<std::uint8_t>& v, std::uint32_t x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void append_u64(std::vector<std::uint8_t>& v, std::uint64_t x) {
  for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xff));
}
void append_str(std::vector<std::uint8_t>& v, const std::string& s) {
  append_u64(v, s.size());
  v.insert(v.end(), s.begin(), s.end());
}

// 生成合成 GGUF：1 张量 per_layer_token_embd.weight Q8_0 [cols, rows]，外加 3 条 metadata。
std::vector<std::uint8_t> build_synthetic_gguf(std::uint64_t rows, std::uint32_t cols) {
  std::vector<std::uint8_t> h;
  h.insert(h.end(), {'G', 'G', 'U', 'F'});
  append_u32(h, 3);       // version
  append_u64(h, 1);       // n_tensors
  append_u64(h, 3);       // n_kv
  // kv1 general.architecture (string)
  append_str(h, "general.architecture");
  append_u32(h, 8);
  append_str(h, "qwen4exp");
  // kv2 general.name (string)
  append_str(h, "general.name");
  append_u32(h, 8);
  append_str(h, "synthetic-ple");
  // kv3 ple.ngram_size (uint32)
  append_str(h, "ple.ngram_size");
  append_u32(h, 4);
  append_u32(h, 3);
  // tensor info
  append_str(h, "per_layer_token_embd.weight");
  append_u32(h, 2);
  append_u64(h, cols);
  append_u64(h, rows);
  append_u32(h, 8);  // Q8_0
  append_u64(h, 0);  // offset
  while (h.size() % 32 != 0) h.push_back(0);
  const std::size_t data_offset = h.size();
  const std::size_t row_bytes = static_cast<std::size_t>(cols) / 32 * 34;
  h.resize(data_offset + static_cast<std::size_t>(rows) * row_bytes);
  std::uint8_t* base = h.data() + data_offset;
  for (std::uint64_t r = 0; r < rows; ++r) {
    std::uint8_t* row = base + r * row_bytes;
    for (std::uint32_t b = 0; b < cols / 32; ++b) {
      std::uint8_t* blk = row + b * 34;
      const float d = 0.01f * static_cast<float>((r + b) % 9 + 1);
      const std::uint16_t d16 = f32_to_half(d);
      blk[0] = static_cast<std::uint8_t>(d16 & 0xff);
      blk[1] = static_cast<std::uint8_t>(d16 >> 8);
      for (std::uint32_t i = 0; i < 32; ++i) {
        const int q = static_cast<int>((r * 31 + b * 17 + i * 7) % 255) - 127;
        blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      }
    }
  }
  return h;
}

void set_env(const char* name, const char* value) {
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
}

void test_synthetic() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "pt10_test_ple_synth.gguf";
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint32_t kCols = 128;
  const std::vector<std::uint8_t> bytes = build_synthetic_gguf(kRows, kCols);
  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }

  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(tmp.string());
  check(t.valid(), "synthetic open_mmap valid");
  check(t.rows() == kRows, "synthetic rows");
  check(t.columns() == kCols, "synthetic columns");
  check(t.entry_bytes() == 136, "synthetic entry_bytes 136");
  check(t.ngram_size() == 3, "synthetic ngram_size parsed from metadata");
  check(t.file_bytes() == bytes.size(), "synthetic file_bytes");
  check(t.path() == tmp.string(), "synthetic path");
  check(t.host_base() != nullptr, "synthetic host_base non-null");
  check(t.residency() == pt10::ple::Residency::HostMmapOnly, "default residency HostMmapOnly");
  {
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly && st.pinned_bytes == 0 &&
              st.mirrored_bytes == 0,
          "default status HostMmapOnly 0/0");
    check(t.device_readable_base() == nullptr, "HostMmapOnly device base nullptr");
  }

  // CPU 查表对拍：取 3 行，和测试内独立 oracle 解码比对。
  {
    const std::uint64_t ids[3] = {0, 2, 4};
    std::vector<float> got(3 * kCols, 0.0f);
    pt10::ple::ple_lookup_rows_cpu(t, ids, 3, got.data());
    const auto* base = static_cast<const std::uint8_t*>(t.host_base());
    const std::size_t data_off = bytes.size() - kRows * 136;
    for (int r = 0; r < 3; ++r) {
      std::vector<float> want =
          oracle_q8_row(base + ids[r] * 136, kCols);
      check(std::memcmp(got.data() + r * kCols, want.data(), kCols * sizeof(float)) == 0,
            "synthetic lookup row " + std::to_string(ids[r]) + " matches independent oracle");
      // 与构造时的数据起点也一致（防解析偏移错位）
      const std::uint8_t* file_row = bytes.data() + data_off + ids[r] * 136;
      check(std::memcmp(base + ids[r] * 136, file_row, 136) == 0,
            "table row bytes equal constructed data offset");
    }
    bool finite = true;
    for (float v : got) finite = finite && std::isfinite(v);
    check(finite, "decoded synthetic values finite");
  }

  // HostMmapOnly
  t.request_residency(pt10::ple::Residency::HostMmapOnly, 1024);
  {
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly && st.pinned_bytes == 0 &&
              st.mirrored_bytes == 0,
          "request HostMmapOnly -> effective HostMmapOnly");
  }

  // PinnedHostUva 成功路径。请求 512 B，但表行是 136 B：512 不是 136 的整数倍，
  // 必须向下取整到 3*136 = 408 B，保证 pinned_bytes % entry_bytes == 0（尾部不留半行）。
  set_env("PT10_PLE_AVAIL_BYTES_OVERRIDE", nullptr);
  set_env("PT10_PLE_GPU_FREE_OVERRIDE", nullptr);
  {
    const std::size_t req = 512;
    const std::size_t aligned = (req / 136) * 136;  // 408
    check(aligned == 408, "floor_to_rows(512,136) == 408");
    t.request_residency(pt10::ple::Residency::PinnedHostUva, req);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::PinnedHostUva,
          "request PinnedHostUva succeeds on real host, note=" + st.degradation_note);
    check(st.pinned_bytes == aligned,
          "pinned_bytes == floor(512/136)*136 = " + std::to_string(aligned) + " (got " +
              std::to_string(st.pinned_bytes) + ")");
    check(st.pinned_bytes % t.entry_bytes() == 0,
          "pinned_bytes is a whole number of table rows (entry_bytes=" +
              std::to_string(t.entry_bytes()) + ", pinned=" +
              std::to_string(st.pinned_bytes) + ")");
    check(st.mirrored_bytes == 0, "pinned path mirrored_bytes 0");
    check(t.device_readable_base() != nullptr, "pinned device_readable_base non-null");
    {
      // 整行都可读：从设备基址按 pinned_bytes 拷回，与 host mmap 前缀逐字节一致。
      std::vector<std::uint8_t> back(aligned);
      std::string err;
      const bool ok = pt10::ple::cuda_api::copy_d2h(
          back.data(), t.device_readable_base(), aligned, err);
      check(ok, "copy_d2h whole aligned prefix from pinned device base ok: " + err);
      check(std::memcmp(back.data(), t.host_base(), aligned) == 0,
            "pinned path prefix readable from device base equals host prefix");
      std::printf("[INFO] synthetic pinned: zero-copy=%d pinned_bytes=%zu (requested %zu, "
                  "entry=%u, %%entry=%zu)\n",
                  t.device_readable_base() == t.host_base() ? 1 : 0, st.pinned_bytes, req,
                  t.entry_bytes(), st.pinned_bytes % t.entry_bytes());
    }
    check(t.pinned_bytes() == aligned, "accessor pinned_bytes");
  }

  // 半行请求（68 B < 136 B）必须整行取整为 0，直接拒绝驻留并说明原因，
  // 不允许 pin 出不足一行的区域（否则 GPU 按行号取数会越界到未 pin 页）。
  {
    t.request_residency(pt10::ple::Residency::PinnedHostUva, 68);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly,
          "sub-row pin request stays HostMmapOnly");
    check(st.pinned_bytes == 0, "sub-row pin request pins 0 B");
    check(st.degradation_note.find("smaller than one table row") != std::string::npos,
          "sub-row pin note explains row granularity: " + st.degradation_note);
    std::printf("[INFO] synthetic sub-row pin: effective=%s note='%s'\n",
                pt10::ple::to_string(st.effective).c_str(), st.degradation_note.c_str());
  }
  // 释放再请求 HostMmapOnly
  t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);
  check(t.pinned_bytes() == 0 && t.device_readable_base() == nullptr, "release pin on switch");

  // PinnedHostUva 降级：假 MemAvailable=100 → 安全上限 50 < 512 → 回落 mmap 并报原因
  set_env("PT10_PLE_AVAIL_BYTES_OVERRIDE", "100");
  {
    t.request_residency(pt10::ple::Residency::PinnedHostUva, 512);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly, "pinned degraded to HostMmapOnly");
    check(st.pinned_bytes == 0, "degraded pinned_bytes 0");
    check(st.degradation_note.find("host safe pin limit") != std::string::npos,
          "degradation_note explains RAM limit: " + st.degradation_note);
    check(st.degradation_note.find("fell back to mmap") != std::string::npos,
          "degradation_note says fell back to mmap");
  }
  set_env("PT10_PLE_AVAIL_BYTES_OVERRIDE", nullptr);

  // GpuMirrorPartial 成功路径：预算 300 B 不是 136 的整数倍 → 必须取整到 2 行 272 B。
  {
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, 300);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::GpuMirrorPartial,
          "request GpuMirrorPartial succeeds, note=" + st.degradation_note);
    check(st.mirrored_bytes == 272,
          "mirrored_bytes == floor(300/136)*136 = 272 (got " +
              std::to_string(st.mirrored_bytes) + ")");
    check(st.mirrored_bytes % t.entry_bytes() == 0,
          "mirrored_bytes is a whole number of table rows");
    check(st.pinned_bytes == 0, "mirror path pinned_bytes 0");
    check(t.device_readable_base() != nullptr, "mirror device_readable_base non-null");
    // 从显存镜像读回前 136 B，和 host mmap 行 0 逐位一致。
    std::vector<std::uint8_t> back(136);
    std::string err;
    const bool ok = pt10::ple::cuda_api::copy_d2h(
        back.data(), t.device_readable_base(), 136, err);
    check(ok, "copy_d2h from mirror ok: " + err);
    check(std::memcmp(back.data(), t.host_base(), 136) == 0,
          "mirrored row 0 bytes equal host row 0");
  }
  // 整表预算但文件很小：部分镜像提示（request=file_bytes → 镜像 rows*136 或 file 全部）
  {
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, bytes.size());
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::GpuMirrorPartial, "full mirror small table ok");
    check(st.mirrored_bytes == kRows * 136, "mirrored_bytes == rows*entry_bytes");
  }

  // GpuMirrorPartial 降级链：GPU 无空闲 → 回落 PinnedHostUva
  set_env("PT10_PLE_GPU_FREE_OVERRIDE", "0");
  {
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, 272);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::PinnedHostUva,
          "GPU mirror unavailable degrades to PinnedHostUva, note=" + st.degradation_note);
    check(st.pinned_bytes == 272, "fallback pinned_bytes 272");
    check(st.mirrored_bytes == 0, "fallback mirrored_bytes 0");
    check(st.degradation_note.find("GPU mirror unavailable") != std::string::npos,
          "fallback note mentions GPU mirror unavailable");
    check(st.degradation_note.find("PinnedHostUva") != std::string::npos,
          "fallback note mentions PinnedHostUva");
  }
  // 全链路降级：GPU 无空闲 + RAM 安全上限 50 B < 272 → HostMmapOnly，两条原因都在
  set_env("PT10_PLE_AVAIL_BYTES_OVERRIDE", "100");
  {
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, 272);
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly,
          "GPU+RAM unavailable -> HostMmapOnly");
    check(st.pinned_bytes == 0 && st.mirrored_bytes == 0, "full degrade 0 pinned/mirrored");
    check(st.degradation_note.find("GPU mirror unavailable") != std::string::npos &&
              st.degradation_note.find("host safe pin limit") != std::string::npos,
          "full degrade note has both reasons: " + st.degradation_note);
  }
  set_env("PT10_PLE_AVAIL_BYTES_OVERRIDE", nullptr);
  set_env("PT10_PLE_GPU_FREE_OVERRIDE", nullptr);

  std::error_code ec;
  fs::remove(tmp, ec);

  // open_from_bundle：走真实 GgufBundle 句柄（GgufBundle::open -> find -> part_index ->
  // parts()[i].path()）。表维度来自 per_layer_token_embd.weight 的真实形状，
  // 不是 arch::PleDesc::table_rows/table_cols（真实 bundle 没有这两个键）。
  {
    const fs::path dir = fs::temp_directory_path() / "pt10_test_ple_bundle";
    fs::create_directories(dir, ec);
    const fs::path ple_file = dir / "synth-ple-Q8_0.gguf";
    {
      std::ofstream out(ple_file, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    // 先确认 bundle 侧确实能定位到该张量，并记下它给出的形状/字节数。
    const pt10::GgufBundle bundle = pt10::GgufBundle::open(dir.string());
    check(bundle.n_parts() == 1, "bundle has exactly 1 part (got " +
                                     std::to_string(bundle.n_parts()) + ")");
    const pt10::TensorInfo* ti = bundle.find("per_layer_token_embd.weight");
    check(ti != nullptr, "bundle finds per_layer_token_embd.weight");
    if (ti != nullptr) {
      check(ti->part_index == 0, "table tensor part_index == 0");
      check(ti->shape.dims.size() == 2 && ti->shape.dims[0] == kCols &&
                ti->shape.dims[1] == kRows,
            "catalog shape == {cols, rows} = {" + std::to_string(kCols) + ", " +
                std::to_string(kRows) + "}");
      check(ti->n_bytes == kRows * 136, "catalog n_bytes == rows*136");
      check(bundle.parts()[static_cast<std::size_t>(ti->part_index)].path() ==
                ple_file.string(),
            "part_index -> parts()[i].path() resolves to the PLE file");
    }

    pt10::arch::PleDesc desc;
    desc.enabled = true;
    desc.ngram_size = 3;
    // 故意把 desc.table_rows/table_cols 留成 0：真实 bundle 的 text 分片没有这两个键，
    // open_from_bundle 不得因此除零或误判，维度只能来自张量真实形状。
    desc.table_rows = 0;
    desc.table_cols = 0;
    pt10::ple::PleTable t2 = pt10::ple::PleTable::open_from_bundle(dir.string(), desc);
    check(t2.valid(), "open_from_bundle(dir) valid");
    check(t2.rows() == kRows && t2.columns() == kCols, "open_from_bundle dims");
    check(t2.entry_bytes() == 136, "open_from_bundle entry_bytes 136");
    check(t2.ngram_size() == 3, "open_from_bundle ngram from desc");
    check(t2.path() == ple_file.string(), "open_from_bundle path == PLE part path");

    // desc 里给了与表文件一致的维度也允许（交叉校验通过）。
    pt10::arch::PleDesc ok_desc = desc;
    ok_desc.table_rows = kRows;
    ok_desc.table_cols = kCols;
    bool ok_threw = false;
    try {
      pt10::ple::PleTable t3 =
          pt10::ple::PleTable::open_from_bundle(dir.string(), ok_desc);
      check(t3.rows() == kRows && t3.columns() == kCols, "consistent desc dims accepted");
    } catch (const pt10::Error&) {
      ok_threw = true;
    }
    check(!ok_threw, "matching desc dims do not throw");

    // bundle 里没有 PLE 张量 -> Io（不是 Contract，也不是除零）。
    const fs::path empty_dir = fs::temp_directory_path() / "pt10_test_ple_no_table";
    fs::create_directories(empty_dir, ec);
    {
      pt10test::GgufBuilder b;
      b.add_tensor("blk.0.attn_q.weight", 8, {64, 2},
                   std::vector<std::uint8_t>(2 * 2 * 34, 7));
      b.write_to((empty_dir / "text-only.gguf").string());
    }
    bool io_threw = false;
    try {
      (void)pt10::ple::PleTable::open_from_bundle(empty_dir.string(), desc);
    } catch (const pt10::Error& e) {
      io_threw = (e.code() == pt10::Error::Code::Io);
    }
    check(io_threw, "open_from_bundle reports Io when bundle has no PLE table tensor");
    fs::remove_all(empty_dir, ec);
    fs::remove_all(dir, ec);
  }
}

void test_real_table() {
  namespace fs = std::filesystem;
  const char* envp = std::getenv("PT10_QWEN4_PLE_GGUF");
  const std::string path =
      envp != nullptr ? std::string(envp)
                      : std::string("/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
                                    "Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf");
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    std::printf("[SKIP] real PLE table not found: %s\n", path.c_str());
    return;
  }
  pt10::ple::PleTable t = pt10::ple::PleTable::open_mmap(path);
  check(t.valid(), "real open_mmap valid");
  check(t.rows() == 160003584ull,
        "real rows == 160003584 (got " + std::to_string(t.rows()) + ")");
  check(t.columns() == 128, "real columns == 128");
  check(t.entry_bytes() == 136, "real entry_bytes == 136 (128/32*34)");
  check(t.file_bytes() == 21760487616ull,
        "real file_bytes == 21,760,487,616 (got " + std::to_string(t.file_bytes()) + ")");
  check(t.rows() * t.entry_bytes() == 21760487424ull, "real tensor bytes == 21,760,487,424");
  check(t.host_base() != nullptr, "real host_base non-null");
  std::printf("[INFO] real PLE: rows=%llu cols=%llu entry=%u file=%zu ngram=%u\n",
              static_cast<unsigned long long>(t.rows()), static_cast<unsigned long long>(t.columns()),
              t.entry_bytes(), t.file_bytes(), t.ngram_size());

  // CPU 查表对拍：4 个分散行（只触达 4 个页，不整表加载）。
  {
    const std::uint64_t ids[4] = {0, 1, t.rows() / 2, t.rows() - 1};
    std::vector<float> got(4 * 128, 0.0f);
    pt10::ple::ple_lookup_rows_cpu(t, ids, 4, got.data());
    const auto* base = static_cast<const std::uint8_t*>(t.host_base());
    for (int r = 0; r < 4; ++r) {
      std::vector<float> want = oracle_q8_row(base + ids[r] * t.entry_bytes(), 128);
      check(std::memcmp(got.data() + r * 128, want.data(), 128 * sizeof(float)) == 0,
            "real lookup row " + std::to_string(ids[r]) + " matches oracle");
      double max_abs = 0.0;
      bool finite = true;
      for (int c = 0; c < 128; ++c) {
        max_abs = std::max<double>(max_abs, std::fabs(got[r * 128 + c]));
        finite = finite && std::isfinite(got[r * 128 + c]);
      }
      check(finite, "real row " + std::to_string(ids[r]) + " finite");
      check(max_abs > 0.0 && max_abs < 1e3,
            "real row " + std::to_string(ids[r]) + " non-trivial (max_abs=" +
                std::to_string(max_abs) + ")");
    }
    std::printf("[INFO] real row0 first4: %.5f %.5f %.5f %.5f\n", got[0], got[1], got[2], got[3]);
  }

  // 默认 HostMmapOnly
  {
    auto st = t.status();
    check(st.effective == pt10::ple::Residency::HostMmapOnly && st.pinned_bytes == 0 &&
              st.mirrored_bytes == 0,
          "real default status HostMmapOnly");
  }

  // 驻留策略 A：请求整表 pin（20.27 GiB）→ 主机安全上限（MemAvailable 的一半）不足，
  // 必须降级为 HostMmapOnly，并且不实际 pin。
  {
    const std::size_t table_bytes = static_cast<std::size_t>(t.rows() * t.entry_bytes());
    const std::uint64_t avail = pt10::ple::read_mem_available_bytes();
    t.request_residency(pt10::ple::Residency::PinnedHostUva, table_bytes);
    auto st = t.status();
    std::printf("[INFO] real whole-table pin request: effective=%s pinned=%zu note='%s' "
                "(avail=%llu MiB)\n",
                pt10::ple::to_string(st.effective).c_str(), st.pinned_bytes,
                st.degradation_note.c_str(),
                static_cast<unsigned long long>(avail / (1024 * 1024)));
    if (table_bytes > avail / 2) {
      check(st.effective == pt10::ple::Residency::HostMmapOnly,
            "whole-table pin (>50% MemAvailable) degrades to HostMmapOnly");
      check(st.pinned_bytes == 0, "degraded whole-table pin pins 0 B");
      check(st.degradation_note.find("host safe pin limit") != std::string::npos,
            "whole-table degrade note explains limit");
    } else {
      check(st.effective == pt10::ple::Residency::PinnedHostUva,
            "host has enough RAM for whole-table pin");
    }
  }
  t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);

  // 驻留策略 B：GpuMirrorPartial 256 KiB（1927 行 × 136 B = 262,072 B）。
  {
    const std::size_t budget = 262144;
    t.request_residency(pt10::ple::Residency::GpuMirrorPartial, budget);
    auto st = t.status();
    const std::size_t expect_bytes = (budget / 136) * 136;
    check(st.effective == pt10::ple::Residency::GpuMirrorPartial,
          "real GpuMirrorPartial 256KiB effective, note=" + st.degradation_note);
    check(st.mirrored_bytes == expect_bytes,
          "real mirrored_bytes == floor(budget/136)*136 = " + std::to_string(expect_bytes) +
              " (got " + std::to_string(st.mirrored_bytes) + ")");
    check(st.pinned_bytes == 0, "real mirror pinned_bytes 0");
    check(t.device_readable_base() != nullptr, "real mirror device base non-null");
    std::vector<std::uint8_t> back(136);
    std::string err;
    check(pt10::ple::cuda_api::copy_d2h(back.data(), t.device_readable_base(), 136, err),
          "real mirror D2H ok: " + err);
    check(std::memcmp(back.data(), t.host_base(), 136) == 0,
          "real mirrored row0 bytes equal host row0");
    std::printf("[INFO] real mirror: mirrored_bytes=%zu note='%s'\n", st.mirrored_bytes,
                st.degradation_note.c_str());
  }

  // 驻留策略 C：PinnedHostUva 256 KiB。262144 不是 136 的整数倍（136*1927 = 262,072），
  // 所以按行向下取整：pinned 必须是 262,072 B 而不是 262,144 B，且 % 136 == 0。
  {
    const std::size_t budget = 262144;
    t.request_residency(pt10::ple::Residency::PinnedHostUva, budget);
    auto st = t.status();
    const std::size_t expect_bytes = (budget / 136) * 136;  // 262,072
    check(expect_bytes == 262072, "floor(262144/136)*136 == 262072");
    check(st.effective == pt10::ple::Residency::PinnedHostUva,
          "real PinnedHostUva 256KiB effective, note=" + st.degradation_note);
    check(st.pinned_bytes == expect_bytes,
          "real pinned_bytes == floor(262144/136)*136 = " + std::to_string(expect_bytes) +
              " (got " + std::to_string(st.pinned_bytes) + ")");
    check(st.pinned_bytes % t.entry_bytes() == 0,
          "real pinned_bytes is a whole number of 136 B rows");
    check(st.mirrored_bytes == 0, "real pinned mirrored_bytes 0");
    check(t.device_readable_base() != nullptr, "real pinned device base non-null");
    {
      std::vector<std::uint8_t> back(136);
      std::string err;
      check(pt10::ple::cuda_api::copy_d2h(back.data(), t.device_readable_base(), 136, err),
            "real pinned D2H ok: " + err);
      check(std::memcmp(back.data(), t.host_base(), 136) == 0,
            "real pinned row0 from device base equals host row0");
    }
    std::printf("[INFO] real pinned: pinned_bytes=%zu zero-copy=%d note='%s'\n", st.pinned_bytes,
                t.device_readable_base() == t.host_base() ? 1 : 0, st.degradation_note.c_str());
  }
  t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);
  check(t.pinned_bytes() == 0 && t.mirrored_bytes() == 0, "real release all residency");
}

// 真实 bundle（WS-DEVGUET）：PLE 表必须经 GgufBundle 定位，维度取张量真实形状。
// 文件缺失即 SKIP，不 FAIL（与 tests/gguf/test_header.cpp 的真实用例同一口径）。
void test_real_bundle() {
  namespace fs = std::filesystem;
  const char* envp = std::getenv("PT10_QWEN4_MANIFEST");
  const std::string manifest =
      envp != nullptr && envp[0] != '\0'
          ? std::string(envp)
          : std::string("/public/llm/models/qwen/qwen4-35b-a3b-gguf/"
                        "Qwen4-35B-A3B-OpenUncensored.gguf-bundle");
  std::error_code ec;
  if (!fs::exists(manifest, ec)) {
    std::printf("[SKIP] real bundle manifest not found: %s\n", manifest.c_str());
    return;
  }
  const pt10::GgufBundle bundle = pt10::GgufBundle::open(manifest);
  check(bundle.n_parts() == 2, "real bundle has 2 parts (text + ple), got " +
                                   std::to_string(bundle.n_parts()));
  const pt10::TensorInfo* ti = bundle.find("per_layer_token_embd.weight");
  check(ti != nullptr, "real bundle finds per_layer_token_embd.weight");
  if (ti == nullptr) return;
  check(ti->part_index == 1, "real table tensor part_index == 1 (got " +
                                 std::to_string(ti->part_index) + ")");
  check(ti->shape.dims.size() == 2 && ti->shape.dims[0] == 128 && ti->shape.dims[1] == 160003584ull,
        "real catalog shape == [128, 160003584]");
  check(ti->n_bytes == 21760487424ull,
        "real catalog n_bytes == 21,760,487,424 (got " + std::to_string(ti->n_bytes) + ")");

  // desc.table_rows/table_cols 保持 0（真实 text 分片没有这两个 GGUF 键）：
  // open_from_bundle 不得因此除零、误判或抛错，维度只能来自上面的张量形状。
  pt10::arch::PleDesc desc;
  desc.enabled = true;
  desc.ngram_size = 3;
  desc.table_rows = 0;
  desc.table_cols = 0;
  pt10::ple::PleTable t = pt10::ple::PleTable::open_from_bundle(manifest, desc);
  check(t.valid(), "real open_from_bundle(manifest) valid");
  check(t.rows() == 160003584ull, "real bundle rows == 160003584 (got " +
                                      std::to_string(t.rows()) + ")");
  check(t.columns() == 128, "real bundle columns == 128");
  check(t.entry_bytes() == 136, "real bundle entry_bytes == 136");
  check(t.file_bytes() == 21760487616ull,
        "real bundle file_bytes == 21,760,487,616 (got " + std::to_string(t.file_bytes()) + ")");
  check(t.path() == bundle.parts()[static_cast<std::size_t>(ti->part_index)].path(),
        "real open_from_bundle path == parts()[part_index].path()");
  check(t.rows() * t.entry_bytes() == 21760487424ull,
        "real rows*entry_bytes == catalog n_bytes");

  // 行对齐在真实表上的读数：256 KiB 预算 → 1927 行 → 262,072 B，% 136 == 0。
  {
    t.request_residency(pt10::ple::Residency::PinnedHostUva, 262144);
    const auto st = t.status();
    check(st.pinned_bytes % t.entry_bytes() == 0,
          "real bundle pinned_bytes %% entry_bytes == 0 (pinned=" +
              std::to_string(st.pinned_bytes) + ")");
    check(st.pinned_bytes == 262072,
          "real bundle 256KiB pin -> 262,072 B (got " + std::to_string(st.pinned_bytes) + ")");
    std::printf("[INFO] real bundle pin: effective=%s pinned=%zu %%entry=%zu note='%s'\n",
                pt10::ple::to_string(st.effective).c_str(), st.pinned_bytes,
                st.pinned_bytes % t.entry_bytes(), st.degradation_note.c_str());
  }
  t.request_residency(pt10::ple::Residency::HostMmapOnly, 0);
  std::printf("[INFO] real bundle: parts=%zu table path=%s rows=%llu cols=%llu entry=%u\n",
              bundle.n_parts(), t.path().c_str(),
              static_cast<unsigned long long>(t.rows()),
              static_cast<unsigned long long>(t.columns()), t.entry_bytes());
}

void test_plans_for_layers() {
  pt10::arch::Profile p;
  p.n_layers = 4;
  p.ple.enabled = true;
  p.ple.start_layer = 1;
  p.ple.end_layer = 3;
  p.ple.kv_len_shrink = 10;
  p.ple.conv_kernel = 4;
  p.layer_has_ple = {false, true, true, true};
  auto plans = pt10::ple::plans_for_layers(p);
  check(plans.size() == 4, "plans size == n_layers");
  check(!plans[0].active, "layer 0 outside [1,3) inactive");
  check(plans[1].active && plans[2].active, "layers 1,2 active");
  check(!plans[3].active, "layer 3 outside [1,3) inactive");
  check(plans[1].shrink_numerator == 10 && plans[1].shrink_denominator == 100,
        "shrink ratio 10/100");
  check(plans[1].conv_present && plans[1].conv_kernel == 4, "conv kernel propagated");
  pt10::arch::Profile disabled;
  disabled.n_layers = 3;
  auto none = pt10::ple::plans_for_layers(disabled);
  check(none.size() == 3 && !none[0].active && !none[2].active, "disabled -> all inactive");
  check(pt10::ple::to_string(pt10::ple::Residency::HostMmapOnly) == "HostMmapOnly" &&
            pt10::ple::to_string(pt10::ple::Residency::PinnedHostUva) == "PinnedHostUva" &&
            pt10::ple::to_string(pt10::ple::Residency::GpuMirrorPartial) == "GpuMirrorPartial",
        "Residency to_string");
}

}  // namespace

int main() {
  test_plans_for_layers();
  test_synthetic();
  test_real_table();
  test_real_bundle();
  if (g_failures == 0) {
    std::printf("pt10_test_ple: ALL PASS\n");
    return 0;
  }
  std::fprintf(stderr, "pt10_test_ple: %d failure(s)\n", g_failures);
  return 1;
}
