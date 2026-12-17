// SPDX-License-Identifier: Apache-2.0
// GGUF header / metadata / 张量目录 / 四种 bundle 形态（合成 + 真实 Qwen4 bundle）。
// 真实文件不存在时 SKIP（不 FAIL）；所有真实路径都可用环境变量覆盖。
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "gguf_test_util.hpp"
#include "pt10/gguf.hpp"
#include "pt10/tensor.hpp"
#include "pt10/types.hpp"

namespace {

using namespace pt10test;
using pt10::DType;
using pt10::Error;
using pt10::GgufBundle;
using pt10::GgufFile;
using pt10::TensorInfo;

std::vector<std::uint8_t> pattern_bytes(std::size_t n, std::uint8_t seed) {
  std::vector<std::uint8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>((i * 13 + seed) & 0xFF);
  return out;
}

// 一个带各种 metadata 类型 + 3 个张量的小 GGUF。
GgufBuilder make_rich_builder(std::uint64_t* n_kv_out) {
  GgufBuilder b;
  b.kv_string("general.architecture", "qwen4exp");
  b.kv_string("general.name", "Synthetic Qwen4");
  b.kv_u32("general.file_type", 15);
  b.kv_i32("synthetic.i32", -7);
  b.kv_i64("synthetic.i64", 1234567890123LL);
  b.kv_u64("synthetic.u64", 42);
  b.kv_f32("synthetic.f32", 0.5f);
  b.kv_bool("synthetic.bool", true);
  b.kv_u8("synthetic.u8", 7);
  b.kv_string_array("synthetic.strs", {"a", "bb", "ccc"});
  b.kv_i32_array("synthetic.i32s", {-1, 0, 42});
  b.kv_f32_array("synthetic.f32s", {0.25f, -1.5f});
  // tokenizer 键
  b.kv_string("tokenizer.ggml.model", "gpt2");
  b.kv_string("tokenizer.chat_template", "{{ messages }}");
  b.kv_string_array("tokenizer.ggml.tokens", {"a", "b", "ab", "<|end|>"});
  b.kv_i32_array("tokenizer.ggml.token_type", {1, 1, 1, 3});
  b.kv_string_array("tokenizer.ggml.merges", {"a b"});
  b.kv_i32("tokenizer.ggml.eos_token_id", 3);
  b.kv_i32("tokenizer.ggml.padding_token_id", 0);
  b.kv_bool("tokenizer.ggml.add_bos_token", false);
  b.kv_string("tokenizer.ggml.pre", "qwen4");

  std::vector<std::uint8_t> f32(32);
  for (int i = 0; i < 8; ++i) {
    const float v = static_cast<float>(i) * 0.5f;
    std::memcpy(f32.data() + i * 4, &v, 4);
  }
  b.add_tensor("blk.0.alpha", 0, {4, 2}, f32);
  std::vector<std::uint8_t> q8(3 * 2 * 34, 0);
  for (int r = 0; r < 3; ++r) {
    for (int blk = 0; blk < 2; ++blk) {
      std::uint8_t* p = q8.data() + (r * 2 + blk) * 34;
      p[0] = 0x00;
      p[1] = 0x3C;  // d = 1.0
      for (int j = 0; j < 32; ++j) p[2 + j] = static_cast<std::uint8_t>(j);
    }
  }
  b.add_tensor("blk.0.beta", 8, {64, 3}, q8);  // Q8_0，cols=64 -> 2 块/行，3 行
  b.add_tensor("tensor_b", 1, {8}, pattern_bytes(16, 3));
  if (n_kv_out != nullptr) *n_kv_out = 21;
  return b;
}

void test_synthetic_gguf() {
  TempDir dir("header");
  const std::string p = dir.file("rich.gguf");
  GgufBuilder builder = make_rich_builder(nullptr);
  builder.write_to(p);
  const std::size_t file_bytes = builder.build().size();

  GgufFile f = GgufFile::open(p);
  CHECK_EQ(f.version(), std::uint32_t(3));
  CHECK_EQ(f.n_tensors(), std::size_t(3));
  CHECK_EQ(f.n_kv(), std::size_t(21));
  CHECK_EQ(f.file_size(), static_cast<std::uint64_t>(file_bytes));
  CHECK_EQ(f.path(), p);
  CHECK_EQ(f.architecture(), std::string("qwen4exp"));
  CHECK_EQ(f.model_name(), std::string("Synthetic Qwen4"));

  // metadata 访问器（含缺失回落、错误类型回落）
  CHECK(f.has("general.name"));
  CHECK(!f.has("no.such.key"));
  CHECK_EQ(f.get_string("general.name"), std::string("Synthetic Qwen4"));
  CHECK_EQ(f.get_string("missing", "fb"), std::string("fb"));
  CHECK_EQ(f.get_string("synthetic.f32", "fb"), std::string("fb"));  // 类型不符 -> fallback
  CHECK_EQ(f.get_i32("synthetic.i32"), -7);
  CHECK_EQ(f.get_i32("synthetic.u32.missing", 11), 11);
  CHECK_EQ(f.get_i64("synthetic.i64"), 1234567890123LL);
  CHECK_EQ(f.get_i64("general.file_type"), 15LL);
  CHECK_EQ(f.get_i32("synthetic.u8"), 7);
  CHECK_EQ(f.get_f32("synthetic.f32"), 0.5f);
  CHECK_EQ(f.get_i32("synthetic.f32"), 0);  // 0.5 截断
  CHECK(f.get_bool("synthetic.bool"));
  CHECK(!f.get_bool("tokenizer.ggml.add_bos_token"));
  CHECK_EQ(f.get_i64("synthetic.u64"), 42LL);
  const std::vector<std::string> strs = f.get_string_array("synthetic.strs");
  CHECK_EQ(strs.size(), std::size_t(3));
  CHECK_EQ(strs[1], std::string("bb"));
  const std::vector<std::int32_t> i32s = f.get_i32_array("synthetic.i32s");
  CHECK_EQ(i32s.size(), std::size_t(3));
  CHECK_EQ(i32s[2], 42);
  const std::vector<float> f32s = f.get_f32_array("synthetic.f32s");
  CHECK_EQ(f32s.size(), std::size_t(2));
  CHECK_EQ(f32s[1], -1.5f);
  CHECK(f.get_string_array("missing").empty());
  bool saw_array_summary = false;
  bool saw_str_scalar = false;
  for (const auto& kv : f.kv_pairs()) {
    if (kv.first == "synthetic.strs" && kv.second == "array<string>[3]") saw_array_summary = true;
    if (kv.first == "general.name" && kv.second == "Synthetic Qwen4") saw_str_scalar = true;
  }
  CHECK(saw_array_summary);
  CHECK(saw_str_scalar);

  // 张量目录：按名字典序；n_bytes 按行几何
  const std::vector<TensorInfo> ts = f.tensors();
  CHECK_EQ(ts.size(), std::size_t(3));
  CHECK_EQ(ts[0].name, std::string("blk.0.alpha"));
  CHECK_EQ(ts[1].name, std::string("blk.0.beta"));
  CHECK_EQ(ts[2].name, std::string("tensor_b"));
  CHECK(ts[0].dtype == DType::F32);
  CHECK_EQ(ts[0].n_bytes, std::uint64_t(32));
  CHECK_EQ(ts[0].shape.nelement(), std::uint64_t(8));
  CHECK_EQ(ts[0].file_offset, f.data_offset());
  CHECK(ts[1].dtype == DType::Q8_0);
  CHECK_EQ(ts[1].n_bytes, std::uint64_t(204));  // 3 行 × 2 块 × 34 B
  CHECK_EQ(ts[1].file_offset, f.data_offset() + 32);
  CHECK(ts[2].dtype == DType::F16);
  CHECK_EQ(ts[2].n_bytes, std::uint64_t(16));
  CHECK_EQ(ts[2].file_offset, f.data_offset() + 256);  // 每张量偏移按 32 字节对齐
  CHECK(f.find("no.such") == nullptr);
  CHECK(f.find("blk.0.beta") != nullptr);
  CHECK_EQ(f.tensor_names().size(), std::size_t(3));
  CHECK_EQ(f.with_prefix("blk.0.").size(), std::size_t(2));
  CHECK_EQ(f.with_prefix("blk.0.b").size(), std::size_t(1));

  // decode_to_cpu：F32 原样、Q8_0 解成 F32 流
  const pt10::CpuTensor alpha = f.decode_to_cpu("blk.0.alpha");
  CHECK(alpha.dtype == DType::F32);
  CHECK_EQ(alpha.bytes.size(), std::size_t(32));
  std::vector<std::uint8_t> f32(32);
  for (int i = 0; i < 8; ++i) {
    const float v = static_cast<float>(i) * 0.5f;
    std::memcpy(f32.data() + i * 4, &v, 4);
  }
  CHECK(std::memcmp(alpha.bytes.data(), f32.data(), 32) == 0);
  const pt10::CpuTensor beta = f.decode_to_cpu("blk.0.beta");
  CHECK(beta.dtype == DType::F32);
  CHECK_EQ(beta.bytes.size(), std::size_t(192 * 4));
  const float* bp = reinterpret_cast<const float*>(beta.bytes.data());
  // 每行 64 元素 = 2 块（d=1，qs=j 0..31）→ 第一行: 0,1,...,31, 0,1,...,31
  for (int j = 0; j < 32; ++j) CHECK_EQ(bp[j], static_cast<float>(j));
  CHECK_EQ(bp[32], 0.0f);
  CHECK_EQ(bp[63], 31.0f);
  CHECK_EQ(bp[64], 0.0f);  // 第二行重新从 0 开始
  CHECK_EQ(bp[127], 31.0f);
  const pt10::CpuTensor tb = f.decode_to_cpu("tensor_b");
  CHECK(tb.dtype == DType::F16);
  CHECK_EQ(tb.bytes.size(), std::size_t(16));
  CHECK_THROWS_CODE(f.decode_to_cpu("no.such.tensor"), Error::Code::InvalidArgument);

  // vocab
  const pt10::VocabMeta v = f.vocab();
  CHECK_EQ(v.tokens.size(), std::size_t(4));
  CHECK_EQ(v.tokens[3], std::string("<|end|>"));
  CHECK_EQ(v.token_type.size(), std::size_t(4));
  CHECK_EQ(v.token_type[3], 3);
  CHECK_EQ(v.merges.size(), std::size_t(1));
  CHECK_EQ(v.merges[0].first, 0);
  CHECK_EQ(v.merges[0].second, 1);
  CHECK_EQ(v.eos_token_id, 3);
  CHECK_EQ(v.padding_token_ids.size(), std::size_t(1));
  CHECK_EQ(v.padding_token_ids[0], 0);
  CHECK_EQ(v.eos_token_ids.size(), std::size_t(1));
  CHECK_EQ(v.eos_token_ids[0], 3);
  CHECK_EQ(v.tokenizer_type, std::string("gpt2"));
  CHECK_EQ(v.chat_template, std::string("{{ messages }}"));
  CHECK_EQ(v.pre.size(), std::size_t(1));
  CHECK_EQ(v.pre[0], std::string("qwen4"));
  CHECK(!v.add_bos_token);
  CHECK_EQ(v.specials.size(), std::size_t(1));
  CHECK_EQ(v.specials[0], std::string("<|end|>"));

  // describe_bundle（单文件 bundle）
  const GgufBundle bundle = GgufBundle::open(p);
  CHECK_EQ(bundle.n_parts(), std::size_t(1));
  const std::string desc = pt10::describe_bundle(bundle);
  CHECK(desc.find("architecture=qwen4exp") != std::string::npos);
  CHECK(desc.find("dtype Q8_0: count=1") != std::string::npos);
  CHECK(desc.find("tensors total: 3") != std::string::npos);

  // 打开失败：不存在 / 截断 / 坏 magic
  CHECK_THROWS_CODE(GgufFile::open(dir.file("nope.gguf")), Error::Code::Io);
  {
    const std::string bad = dir.file("trunc.gguf");
    std::ofstream o(bad, std::ios::binary);
    o << "GGUF";
    o.close();
    CHECK_THROWS_CODE(GgufFile::open(bad), Error::Code::Io);
  }
  {
    const std::string bad = dir.file("magic.gguf");
    std::ofstream o(bad, std::ios::binary);
    const char junk[64] = {1, 2, 3, 4};
    o.write(junk, sizeof(junk));
    o.close();
    CHECK_THROWS_CODE(GgufFile::open(bad), Error::Code::Io);
  }
}

void write_manifest(const std::string& path, const std::string& body) {
  std::ofstream o(path, std::ios::binary | std::ios::trunc);
  o << body;
}

void test_synthetic_bundle_forms() {
  TempDir dir("forms");
  // 三个小 gguf：text / ple / vision
  const std::string text = dir.file("text.gguf");
  const std::string ple = dir.file("ple.gguf");
  const std::string vision = dir.file("vision.gguf");
  {
    GgufBuilder b;
    b.kv_string("general.architecture", "qwen4exp");
    b.add_tensor("blk.0.alpha", 0, {4}, pattern_bytes(16, 1));
    b.add_tensor("blk.1.alpha", 0, {4}, pattern_bytes(16, 2));
    b.write_to(text);
  }
  {
    GgufBuilder b;
    b.kv_i32("split.count", 2);
    b.kv_i32("split.no", 1);
    b.add_tensor("per_layer_token_embd.weight", 8, {64, 2}, pattern_bytes(2 * 2 * 34, 4));
    b.write_to(ple);
  }
  {
    GgufBuilder b;
    b.kv_string("general.architecture", "clip");
    b.add_tensor("v.blk.0.ln1.weight", 0, {4}, pattern_bytes(16, 9));
    b.write_to(vision);
  }

  // ---- 形态 1：单文件 ----
  {
    const GgufBundle b = GgufBundle::open(text);
    CHECK_EQ(b.n_parts(), std::size_t(1));
    CHECK_EQ(b.primary().path(), text);
    CHECK_EQ(b.tensors().size(), std::size_t(2));
    CHECK(b.find("blk.0.alpha") != nullptr);
    CHECK_EQ(b.find("blk.0.alpha")->part_index, 0);
    CHECK(b.find("per_layer_token_embd.weight") == nullptr);
  }

  // ---- 形态 2：-of- 分片目录（按文件名序号；不读 split.no）----
  {
    TempDir sdir("shards");
    const std::string p1 = sdir.file("model-00001-of-00002.gguf");
    const std::string p2 = sdir.file("model-00002-of-00002.gguf");
    {
      GgufBuilder b;
      b.kv_string("general.architecture", "qwen4exp");
      b.kv_i32("split.count", 2);
      b.kv_i32("split.no", 0);
      b.add_tensor("blk.0.alpha", 0, {4}, pattern_bytes(16, 1));
      b.write_to(p1);
    }
    {
      // 分片 2 的 split.no 故意写成 0（真实 unsloth 第 2 片就是元数据不一致），
      // 验证我们只按文件名序号排序。
      GgufBuilder b;
      b.kv_i32("split.count", 1);
      b.kv_i32("split.no", 0);
      b.add_tensor("extra.weight", 0, {2}, pattern_bytes(8, 5));
      b.write_to(p2);
    }
    // 从目录打开
    const GgufBundle b = GgufBundle::open(sdir.path());
    CHECK_EQ(b.n_parts(), std::size_t(2));
    CHECK_EQ(b.primary().path(), p1);
    CHECK_EQ(b.parts()[1].path(), p2);
    CHECK_EQ(b.tensors().size(), std::size_t(2));
    CHECK(b.find("extra.weight") != nullptr);
    CHECK_EQ(b.find("extra.weight")->part_index, 1);
    CHECK_EQ(b.find("blk.0.alpha")->part_index, 0);
    const pt10::CpuTensor got = b.decode_to_cpu("extra.weight");  // 跨分片解码走正确 part
    CHECK_EQ(got.bytes.size(), std::size_t(8));
    // 从任一分片路径打开也解析出同一组
    const GgufBundle b2 = GgufBundle::open(p2);
    CHECK_EQ(b2.n_parts(), std::size_t(2));
    CHECK_EQ(b2.primary().path(), p1);
  }

  // ---- 形态 3：普通 gguf 目录（无 manifest、无 -of-）----
  {
    TempDir pdir("plain");
    {
      GgufBuilder b;
      b.kv_string("general.architecture", "qwen4exp");
      b.add_tensor("blk.0.alpha", 0, {4}, pattern_bytes(16, 1));
      b.write_to(pdir.file("a.gguf"));
    }
    {
      GgufBuilder b;
      b.add_tensor("zz.weight", 0, {2}, pattern_bytes(8, 6));
      b.write_to(pdir.file("b.gguf"));
    }
    const GgufBundle b = GgufBundle::open(pdir.path());
    CHECK_EQ(b.n_parts(), std::size_t(2));
    CHECK_EQ(b.primary().path(), pdir.file("a.gguf"));
    CHECK_EQ(b.tensors().size(), std::size_t(2));
    CHECK(b.find("zz.weight") != nullptr);
    CHECK_EQ(b.find("zz.weight")->part_index, 1);
  }

  // ---- 形态 4：.gguf-bundle JSON manifest ----
  {
    TempDir mdir("manifest");
    const std::string mtext = mdir.file("c-text.gguf");
    const std::string mple = mdir.file("c-ple.gguf");
    const std::string mvis = mdir.file("c-vis.gguf");
    {
      GgufBuilder b;
      b.kv_string("general.architecture", "qwen4exp");
      b.add_tensor("blk.0.alpha", 0, {4}, pattern_bytes(16, 1));
      b.write_to(mtext);
    }
    {
      GgufBuilder b;
      b.add_tensor("per_layer_token_embd.weight", 8, {64, 2}, pattern_bytes(2 * 2 * 34, 4));
      b.write_to(mple);
    }
    {
      GgufBuilder b;
      b.add_tensor("v.blk.0.ln1.weight", 0, {4}, pattern_bytes(16, 9));
      b.write_to(mvis);
    }
    const std::string mpath = mdir.file("model.gguf-bundle");
    write_manifest(mpath,
                   "{\n"
                   "  \"format\": \"gguf-bundle-v1\",\n"
                   "  \"name\": \"Syn \\\"Qwen4\\\" \\u4e2d\\u6587\",\n"
                   "  \"architecture\": \"qwen4exp\",\n"
                   "  \"components\": {\n"
                   "    \"text\": \"c-text.gguf\",\n"
                   "    \"ple\": \"c-ple.gguf\",\n"
                   "    \"vision\": \"c-vis.gguf\",\n"
                   "    \"sidecar\": \"side.nids\"\n"
                   "  }\n"
                   "}\n");
    const GgufBundle b = GgufBundle::open(mpath);
    // v0 只纳 text + ple；vision 不混入。
    CHECK_EQ(b.n_parts(), std::size_t(2));
    CHECK_EQ(b.primary().path(), mtext);
    CHECK_EQ(b.parts()[1].path(), mple);
    CHECK_EQ(b.tensors().size(), std::size_t(2));
    CHECK(b.find("v.blk.0.ln1.weight") == nullptr);
    const TensorInfo* ple_t = b.find("per_layer_token_embd.weight");
    CHECK(ple_t != nullptr);
    if (ple_t != nullptr) {
      CHECK_EQ(ple_t->part_index, 1);
      CHECK(ple_t->dtype == DType::Q8_0);
      CHECK_EQ(ple_t->n_bytes, std::uint64_t(2 * 2 * 34));
    }
    CHECK(b.find("blk.0.alpha") != nullptr);
    CHECK_EQ(b.find("blk.0.alpha")->part_index, 0);
    const std::string desc = pt10::describe_bundle(b);
    CHECK(desc.find("parts: 2") != std::string::npos);
    // 目录里含 manifest 时，open(目录) 也走 manifest
    const GgufBundle b2 = GgufBundle::open(mdir.path());
    CHECK_EQ(b2.n_parts(), std::size_t(2));
    CHECK_EQ(b2.primary().path(), mtext);
  }

  // manifest 错误路径
  {
    TempDir edir("manifest_err");
    const std::string m1 = edir.file("no_text.gguf-bundle");
    write_manifest(m1, "{\"format\":\"gguf-bundle-v1\",\"components\":{\"ple\":\"x.gguf\"}}");
    CHECK_THROWS_CODE(GgufBundle::open(m1), Error::Code::Io);
    const std::string m2 = edir.file("bad_format.gguf-bundle");
    write_manifest(m2, "{\"format\":\"gguf-bundle-v9\",\"components\":{\"text\":\"x.gguf\"}}");
    CHECK_THROWS_CODE(GgufBundle::open(m2), Error::Code::Unsupported);
    const std::string m3 = edir.file("broken.gguf-bundle");
    write_manifest(m3, "{\"format\": \"gguf-bundle-v1\", \"components\": {");
    CHECK_THROWS_CODE(GgufBundle::open(m3), Error::Code::Io);
    CHECK_THROWS_CODE(GgufBundle::open(edir.file("does-not-exist")), Error::Code::Io);
  }
}

// ---- 真实 Qwen4 bundle（WS-DEVGUET）；缺失即 SKIP ----

std::string env_or(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] != '\0') ? std::string(v) : fallback;
}

void test_real_text() {
  const std::string text = env_or(
      "PT10_QWEN4_TEXT_GGUF",
      "/public/llm/models/qwen/qwen4-35b-a3b-gguf/openuncensored/"
      "Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf");
  if (!std::filesystem::exists(text)) {
    std::cout << "[skip] real text GGUF not found: " << text << "\n";
    return;
  }
  GgufFile f = GgufFile::open(text);
  CHECK_EQ(f.version(), std::uint32_t(3));
  CHECK_EQ(f.n_tensors(), std::size_t(911));
  CHECK_EQ(f.architecture(), std::string("qwen4exp"));
  CHECK_EQ(f.file_size(), std::uint64_t(24719106816ULL));
  // 数据区起点：目录结束处按 32 对齐；用「最后一张量末尾 == 文件大小」交叉验证过。
  CHECK_EQ(f.data_offset(), std::uint64_t(11007232ULL));

  // metadata 关键键（真实值）
  CHECK_EQ(f.get_i64("qwen4exp.block_count"), 41LL);
  CHECK_EQ(f.get_i64("qwen4exp.embedding_length"), 2048LL);
  CHECK_EQ(f.get_i64("qwen4exp.expert_count"), 256LL);
  CHECK_EQ(f.get_i64("qwen4exp.expert_used_count"), 8LL);
  CHECK_EQ(f.get_i64("qwen4exp.expert_feed_forward_length"), 512LL);
  CHECK_EQ(f.get_i64("qwen4exp.expert_shared_feed_forward_length"), 512LL);
  CHECK_EQ(f.get_i64("qwen4exp.full_attention_interval"), 4LL);
  CHECK_EQ(f.get_i64("qwen4exp.attention.head_count"), 16LL);
  CHECK_EQ(f.get_i64("qwen4exp.attention.head_count_kv"), 2LL);
  CHECK_EQ(f.get_i64("qwen4exp.attention.key_length"), 256LL);
  CHECK_EQ(f.get_i64("qwen4exp.attention.value_length"), 256LL);
  CHECK_EQ(f.get_i64("qwen4exp.attention.indexer.top_k"), 2048LL);
  CHECK_EQ(f.get_i64("qwen4exp.nextn_predict_layers"), 1LL);
  CHECK_EQ(f.get_i64("qwen4exp.ple.ngram_size"), 3LL);
  CHECK_EQ(f.get_i64("qwen4exp.ple.heads_per_ngram"), 8LL);
  CHECK_EQ(f.get_i64("qwen4exp.ple.eos_token_id"), 248044LL);
  CHECK_EQ(f.get_i64("qwen4exp.ple.conv_kernel"), 4LL);
  CHECK_EQ(f.get_i64("qwen4exp.hyper_connection.count"), 4LL);
  CHECK_EQ(f.get_i64("qwen4exp.context_length"), 1048576LL);
  CHECK_EQ(f.get_i64("qwen4exp.rope.dimension_count"), 64LL);
  CHECK_EQ(f.get_i64("qwen4exp.embedding_length_per_layer_input"), 128LL);
  CHECK_EQ(f.get_i64("qwen4exp.ssm.inner_size"), 4096LL);
  CHECK_EQ(f.get_i64("qwen4exp.ssm.state_size"), 128LL);
  CHECK_EQ(f.get_f32("qwen4exp.attention.layer_norm_rms_epsilon"), 1e-6f);
  CHECK_EQ(f.get_i32("general.file_type"), 15);
  CHECK_EQ(f.get_i64("quantize.imatrix.chunks_count"), 93LL);
  CHECK_EQ(f.get_i64("quantize.imatrix.entries_count"), 632LL);

  // 张量目录：按 dtype 计数（与独立 python 探针结果一致）
  std::map<std::string, int> counts;
  std::map<std::string, std::uint64_t> bytes;
  for (const TensorInfo& t : f.tensors()) {
    counts[pt10::to_string(t.dtype)] += 1;
    bytes[pt10::to_string(t.dtype)] += t.n_bytes;
  }
  CHECK_EQ(counts["Q5_K"], 65);
  CHECK_EQ(counts["Q4_K"], 48);
  CHECK_EQ(counts["Q6_K"], 25);
  CHECK_EQ(counts["Q8_0"], 412);
  CHECK_EQ(counts["IQ4_NL"], 1);
  CHECK_EQ(counts["F32"], 335);
  CHECK_EQ(counts["BF16"], 24);
  CHECK_EQ(counts["F16"], 1);
  CHECK_EQ(counts["Unknown"], 0);
  CHECK_EQ(bytes["IQ4_NL"], std::uint64_t(286064640ULL));
  CHECK_EQ(bytes["Q6_K"], std::uint64_t(5702000640ULL));

  // 单张量几何与绝对偏移（手算）
  const TensorInfo* out = f.find("output.weight");
  CHECK(out != nullptr);
  if (out != nullptr) {
    CHECK(out->dtype == DType::Q6_K);
    CHECK_EQ(out->n_bytes, std::uint64_t(417177600ULL));  // 248320 行 × (2048/256×210=1680 B)
    CHECK_EQ(out->file_offset, f.data_offset());
    CHECK_EQ(out->shape.nelement(), std::uint64_t(508559360ULL));
  }
  const TensorInfo* emb = f.find("token_embd.weight");
  CHECK(emb != nullptr);
  if (emb != nullptr) {
    CHECK(emb->dtype == DType::IQ4_NL);
    CHECK_EQ(emb->n_bytes, std::uint64_t(286064640ULL));
    CHECK_EQ(emb->file_offset, f.data_offset() + 421666816ULL);
  }
  const TensorInfo* gate = f.find("blk.0.ffn_gate_exps.weight");
  CHECK(gate != nullptr);
  if (gate != nullptr) {
    CHECK(gate->dtype == DType::Q4_K);
    CHECK_EQ(gate->n_bytes, std::uint64_t(150994944ULL));
  }
  const TensorInfo* down = f.find("blk.0.ffn_down_exps.weight");
  CHECK(down != nullptr);
  if (down != nullptr) {
    CHECK(down->dtype == DType::Q5_K);
    CHECK_EQ(down->n_bytes, std::uint64_t(184549376ULL));
  }
  const TensorInfo* qkv = f.find("blk.0.attn_qkv_gate.weight");
  CHECK(qkv != nullptr);
  if (qkv != nullptr) {
    CHECK(qkv->dtype == DType::Q8_0);
    CHECK_EQ(qkv->n_bytes, std::uint64_t(26738688ULL));
  }
  const TensorInfo* ple_key = f.find("blk.1.ple_key.weight");
  CHECK(ple_key != nullptr);
  if (ple_key != nullptr) {
    CHECK(ple_key->dtype == DType::BF16);
    CHECK_EQ(ple_key->n_bytes, std::uint64_t(33554432ULL));
  }
  const TensorInfo* ple_conv = f.find("blk.1.ple_conv1d.weight");
  CHECK(ple_conv != nullptr);
  if (ple_conv != nullptr) {
    CHECK(ple_conv->dtype == DType::F16);
    CHECK_EQ(ple_conv->n_bytes, std::uint64_t(65536ULL));
  }
  // 目录里没有 PLE 表（在独立组件里）与 draft 张量（同名的 blk.40 属于 text 自己）
  CHECK(f.find("per_layer_token_embd.weight") == nullptr);
  CHECK_EQ(f.with_prefix("blk.40.").size(), std::size_t(30));
  CHECK_EQ(f.with_prefix("blk.3.").size(), std::size_t(24));   // 全注意力层（indexer）
  CHECK_EQ(f.with_prefix("blk.4.").size(), std::size_t(21));   // SSM 层
  CHECK_EQ(f.with_prefix("blk.1.").size(), std::size_t(27));   // SSM + 6 个 ple_* 层参数

  // 词表
  const pt10::VocabMeta v = f.vocab();
  CHECK_EQ(v.tokens.size(), std::size_t(248320));
  CHECK_EQ(v.merges.size(), std::size_t(247587));
  CHECK_EQ(v.eos_token_id, 248046);
  CHECK_EQ(v.tokenizer_type, std::string("gpt2"));
  CHECK(!v.chat_template.empty());
  CHECK_EQ(v.pre.size(), std::size_t(1));
  CHECK_EQ(v.pre[0], std::string("qwen4"));
  CHECK(!v.add_bos_token);
  std::cout << "[real] text GGUF: 911 tensors, vocab=" << v.tokens.size()
            << ", merges=" << v.merges.size() << "\n";
}

void test_real_manifest_and_shards() {
  const std::string base = "/public/llm/models/qwen/qwen4-35b-a3b-gguf";
  const std::string manifest = env_or("PT10_QWEN4_MANIFEST", base + "/Qwen4-35B-A3B-OpenUncensored.gguf-bundle");
  const std::string shard_dir = env_or("PT10_QWEN4_SHARD_DIR", base + "/unsloth-UD-Q4_K_XL");
  const std::string ple_path = base + "/openuncensored/Qwen4-35B-A3B-OpenUncensored-ple-Q8_0.gguf";

  if (std::filesystem::exists(manifest)) {
    const GgufBundle b = GgufBundle::open(manifest);
    CHECK_EQ(b.n_parts(), std::size_t(2));
    CHECK_EQ(b.primary().path(),
             base + "/openuncensored/Qwen4-35B-A3B-OpenUncensored-text-UD-Q4_K_XL.gguf");
    CHECK_EQ(b.parts()[1].path(), ple_path);
    CHECK_EQ(b.tensors().size(), std::size_t(912));  // 911 text + 1 ple
    const TensorInfo* ple = b.find("per_layer_token_embd.weight");
    CHECK(ple != nullptr);
    if (ple != nullptr) {
      CHECK_EQ(ple->part_index, 1);
      CHECK(ple->dtype == DType::Q8_0);
      CHECK_EQ(ple->shape.nelement(), std::uint64_t(20480458752ULL));  // 128 × 160003584
      CHECK_EQ(ple->n_bytes, std::uint64_t(21760487424ULL));  // 160003584 × (128/32×34=136)
      // PLE 文件只有一个张量：data_offset + n_bytes == 文件大小
      CHECK_EQ(ple->n_bytes, b.parts()[1].file_size() - b.parts()[1].data_offset());
    }
    const TensorInfo* b0 = b.find("blk.0.ffn_gate_exps.weight");
    CHECK(b0 != nullptr);
    if (b0 != nullptr) CHECK_EQ(b0->part_index, 0);
    // draft 的 blk.40 不在 bundle：统一视图里的 blk.40 是 text 自己的 30 个张量
    const TensorInfo* blk40 = b.find("blk.40.attn_k.weight");
    CHECK(blk40 != nullptr);
    if (blk40 != nullptr) {
      CHECK_EQ(blk40->part_index, 0);
      CHECK(blk40->dtype == DType::Q5_K);  // draft 里是 Q8_0，text 里是 Q5_K
    }
    CHECK_EQ(b.vocab().tokens.size(), std::size_t(248320));
    // 目录打开（含 manifest）走同一路径
    const GgufBundle b2 = GgufBundle::open(base + "/openuncensored");
    CHECK_EQ(b2.n_parts(), std::size_t(2));
    CHECK_EQ(b2.primary().path(), b.primary().path());

    const std::string desc = pt10::describe_bundle(b);
    CHECK(desc.find("parts: 2") != std::string::npos);
    CHECK(desc.find("missing=0") != std::string::npos);
    CHECK(desc.find("per_layer_token_embd.weight") != std::string::npos);
    CHECK(desc.find("MISSING") == std::string::npos);
    CHECK(desc.find("dtype Q5_K: count=65") != std::string::npos);
    CHECK(desc.find("dtype Q8_0: count=413") != std::string::npos);  // 412 text + 1 ple 表
    CHECK(desc.find("dtype IQ4_NL: count=1") != std::string::npos);
    std::cout << "[real] manifest bundle: parts=" << b.n_parts() << " tensors=" << b.tensors().size()
              << " missing=0\n";
  } else {
    std::cout << "[skip] real manifest not found: " << manifest << "\n";
  }

  if (std::filesystem::exists(shard_dir)) {
    const GgufBundle b = GgufBundle::open(shard_dir);
    CHECK_EQ(b.n_parts(), std::size_t(2));
    CHECK_EQ(b.primary().path(),
             shard_dir + "/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    CHECK_EQ(b.parts()[1].path(),
             shard_dir + "/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    CHECK_EQ(b.tensors().size(), std::size_t(912));
    const TensorInfo* ple = b.find("per_layer_token_embd.weight");
    CHECK(ple != nullptr);
    if (ple != nullptr) {
      CHECK_EQ(ple->part_index, 1);
      CHECK(ple->dtype == DType::IQ4_NL);
      CHECK_EQ(ple->n_bytes, std::uint64_t(11520258048ULL));  // 160003584 × (128/32×18=72)
      CHECK_EQ(ple->n_bytes, b.parts()[1].file_size() - b.parts()[1].data_offset());
    }
    CHECK_EQ(b.find("blk.0.ffn_gate_inp.weight")->part_index, 0);
    // 任一分片路径都可打开整个集合
    const GgufBundle b2 = GgufBundle::open(shard_dir + "/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    CHECK_EQ(b2.n_parts(), std::size_t(2));
    std::cout << "[real] shard dir: parts=" << b.n_parts() << " tensors=" << b.tensors().size()
              << "\n";
  } else {
    std::cout << "[skip] real shard dir not found: " << shard_dir << "\n";
  }

  if (std::filesystem::exists(ple_path)) {
    GgufFile f = GgufFile::open(ple_path);
    CHECK_EQ(f.n_tensors(), std::size_t(1));
    CHECK_EQ(f.get_i64("split.count"), 2LL);
    CHECK_EQ(f.get_i64("split.no"), 1LL);
    CHECK_EQ(f.get_i64("split.tensors.count"), 912LL);
    const TensorInfo* ple = f.find("per_layer_token_embd.weight");
    CHECK(ple != nullptr);
    if (ple != nullptr) {
      CHECK(ple->dtype == DType::Q8_0);
      CHECK_EQ(ple->shape.dims.size(), std::size_t(2));
      CHECK_EQ(ple->file_offset, f.data_offset());
    }
  } else {
    std::cout << "[skip] real PLE gguf not found: " << ple_path << "\n";
  }
}

}  // namespace

int run_decode_tests();

int main() {
  test_synthetic_gguf();
  test_synthetic_bundle_forms();
  test_real_text();
  test_real_manifest_and_shards();
  run_decode_tests();
  return report("pt10_test_gguf");
}
