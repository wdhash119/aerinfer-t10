#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""独立 K-quant / IQ4_NL 反量化锚点生成器（w-kernel2 / T-15）。

provenance：块布局与反量化公式取自 llama.cpp @ d3178706 的
`ggml/src/ggml-common.h`（block_q4_K / block_q5_K / block_q6_K / block_iq4_nl、
get_scale_min_k4、kvalues_iq4nl）与 `ggml/src/ggml-quants.c`
（dequantize_row_q4_K / dequantize_row_q5_K / dequantize_row_q6_K / dequantize_row_iq4_nl）。

本脚本的**块布局与 K-quant / IQ4_NL 反量化公式**不引用、也不查看 prototype-t10 的
`src/kernels/block_decode.hpp`；它与内核侧实现是两条独立来源，产出的期望值按位
（IEEE-754 binary32 bit pattern）嵌入 `anchor_vectors.hpp`，供
`tests/kernels/test_kernels.cu` 逐位对拍，避免 GPU/CPU 同源自证。

唯一非独立步骤（写实，不要笼统写成「与 block_decode 无关」）：`half_to_f32`（本文件
:53-79）是 IEEE 754 binary16 → binary32 的标准位算法，与
`src/kernels/block_decode.hpp:90-119` 的 `pt10_half_to_float`（CPU 位运算分支
:94-117）**逐行同构**：同一个 `while ((m & 0x400) == 0)` 规范化循环加 `113` /
`0x3FF` / `<<13` 的指数偏置。两边是各自实现的同一个 IEEE 标准算法，不是从
`block_decode.hpp` 复制来的（llama.cpp 侧只做 fp16→fp32 转换，本机无 llama.cpp 源，
其内部实现未逐行核对）；但这一步也不构成对 block_decode 的独立交叉验证——锚点的
判别力来自块布局、scale 与 IQ4_NL 码表公式部分。

许可证：本脚本按本项目 **Apache-2.0** 发布。从 llama.cpp（MIT）取的是块布局与反量化
公式，本文件用纯 Python/numpy 独立重写，**未复制上游 MIT 源代码行**（无 C 行、宏或
模板搬运），不派生 MIT 义务。

用法：
  python tests/kernels/oracle/kquant_oracle.py            # 重新生成 anchor_vectors.hpp
  python tests/kernels/oracle/kquant_oracle.py --check    # 只打印各向量摘要
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

# ggml-common.h @ d3178706: kvalues_iq4nl
KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

SMALL_HALFS = [0x2400, 0x2800, 0x2C00, 0x3000, 0x3400, 0x3800, 0x3C00, 0xB400]
SUBNORMAL_HALF = 0x0001
MAX_FINITE_HALF = 0x7BFF


def f32(x) -> np.float32:
    """把标量/数组显式收敛到 binary32（每一步运算单独舍入，对应内核的 __fmul_rn/__fsub_rn）。"""
    return np.float32(x)


def half_to_f32(h: int) -> np.float32:
    """IEEE 754 binary16 -> binary32 位精确转换（含次正规/负值/±0/inf/NaN）。

    写实：这段位算法与 `src/kernels/block_decode.hpp:90-119` 的 `pt10_half_to_float`
    CPU 分支（:94-117，不含 `#else` / `#endif` 两行预处理）逐行同构（同一个规范化循环 +
    113 / 0x3FF / <<13），是两边各自实现的同一个 IEEE 标准转换，**不属于本脚本与内核
    实现相互独立的部分**（详见模块 docstring）；块布局与 K-quant / IQ4_NL 公式部分
    仍是独立重写。
    """
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            bits = sign
        else:
            e = 113
            m = mant
            while (m & 0x400) == 0:
                m <<= 1
                e -= 1
            m &= 0x3FF
            bits = sign | (e << 23) | (m << 13)
    elif exp == 31:
        bits = sign | 0x7F800000 | (mant << 13)
    else:
        bits = sign | ((exp + 112) << 23) | (mant << 13)
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def f32_bits(x: np.float32) -> int:
    return int(np.frombuffer(np.float32(x).tobytes(), dtype=np.uint32)[0])


def half_bytes(h: int) -> bytes:
    return struct.pack("<H", h)


def get_scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    """ggml-common.h get_scale_min_k4：6-bit scale/min 解包。"""
    if j < 4:
        d = q[j] & 63
        m = q[j + 4] & 63
    else:
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return d, m


def dequant_q4_k(block: bytes) -> np.ndarray:
    """llama.cpp dequantize_row_q4_K（256 值 / 144 B = fp16 d, fp16 dmin, 12B scales, 128B qs）。"""
    assert len(block) == 144
    d = half_to_f32(struct.unpack_from("<H", block, 0)[0])
    dmin = half_to_f32(struct.unpack_from("<H", block, 2)[0])
    scales = block[4:16]
    qs = block[16:144]
    out = np.zeros(256, dtype=np.float32)
    qi = 0
    is_ = 0
    for j in range(0, 256, 64):
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1 = f32(d * f32(sc))
        m1 = f32(dmin * f32(m))
        sc2, m2 = get_scale_min_k4(is_ + 1, scales)
        d2 = f32(d * f32(sc2))
        mm2 = f32(dmin * f32(m2))
        for l in range(32):
            q = qs[qi + l]
            out[j + l] = f32(f32(d1 * f32(q & 0x0F)) - m1)
        for l in range(32):
            q = qs[qi + l]
            out[j + 32 + l] = f32(f32(d2 * f32(q >> 4)) - mm2)
        qi += 32
        is_ += 2
    return out


def dequant_q5_k(block: bytes) -> np.ndarray:
    """llama.cpp dequantize_row_q5_K（256 值 / 176 B = 同 Q4_K + 32B qh；qh 不随 64 组前进）。"""
    assert len(block) == 176
    d = half_to_f32(struct.unpack_from("<H", block, 0)[0])
    dmin = half_to_f32(struct.unpack_from("<H", block, 2)[0])
    scales = block[4:16]
    qh = block[16:48]
    qs = block[48:176]
    out = np.zeros(256, dtype=np.float32)
    qi = 0
    is_ = 0
    u1 = 1
    u2 = 2
    for j in range(0, 256, 64):
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1 = f32(d * f32(sc))
        m1 = f32(dmin * f32(m))
        sc2, m2 = get_scale_min_k4(is_ + 1, scales)
        d2 = f32(d * f32(sc2))
        mm2 = f32(dmin * f32(m2))
        for l in range(32):
            q = qs[qi + l]
            v = (q & 0x0F) + (16 if (qh[l] & u1) else 0)
            out[j + l] = f32(f32(d1 * f32(v)) - m1)
        for l in range(32):
            q = qs[qi + l]
            v = (q >> 4) + (16 if (qh[l] & u2) else 0)
            out[j + 32 + l] = f32(f32(d2 * f32(v)) - mm2)
        qi += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return out


def dequant_q6_k(block: bytes) -> np.ndarray:
    """llama.cpp dequantize_row_q6_K（256 值 / 210 B = 128B ql, 64B qh, 16×int8 scales, fp16 d）。"""
    assert len(block) == 210
    ql = block[0:128]
    qh = block[128:192]
    raw_sc = block[192:208]
    sc = [struct.unpack_from("<b", raw_sc, i)[0] for i in range(16)]
    d = half_to_f32(struct.unpack_from("<H", block, 208)[0])
    out = np.zeros(256, dtype=np.float32)
    qli = 0
    qhi = 0
    sci = 0
    for n in range(0, 256, 128):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[qli + l] & 0x0F) | (((qh[qhi + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[qli + l + 32] & 0x0F) | (((qh[qhi + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[qli + l] >> 4) | (((qh[qhi + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[qli + l + 32] >> 4) | (((qh[qhi + l] >> 6) & 3) << 4)) - 32
            out[n + l + 0] = f32(f32(d * f32(sc[sci + is_ + 0])) * f32(q1))
            out[n + l + 32] = f32(f32(d * f32(sc[sci + is_ + 2])) * f32(q2))
            out[n + l + 64] = f32(f32(d * f32(sc[sci + is_ + 4])) * f32(q3))
            out[n + l + 96] = f32(f32(d * f32(sc[sci + is_ + 6])) * f32(q4))
        qli += 64
        qhi += 32
        sci += 8
    return out


def dequant_iq4_nl(block: bytes) -> np.ndarray:
    """llama.cpp dequantize_row_iq4_nl（32 值 / 18 B = fp16 d, 16B nibble + 16 值非线性码表）。"""
    assert len(block) == 18
    d = half_to_f32(struct.unpack_from("<H", block, 0)[0])
    qs = block[2:18]
    out = np.zeros(32, dtype=np.float32)
    for j in range(16):
        out[j] = f32(d * f32(KVALUES_IQ4NL[qs[j] & 0x0F]))
        out[j + 16] = f32(d * f32(KVALUES_IQ4NL[qs[j] >> 4]))
    return out


def xorshift_bytes(seed: int, n: int) -> bytes:
    """固定 xorshift32，产出可复现的伪随机字节序列。"""
    x = seed & 0xFFFFFFFF or 0x12345678
    out = bytearray()
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x & 0xFF)
    return bytes(out)


def make_raw(seed: int, n: int) -> bytes:
    return xorshift_bytes(seed, n)


def q4k_blocks() -> list[tuple[str, bytes]]:
    cases = []
    cases.append(("zero", bytes(144)))
    # d=1.0, dmin=1.0, scales/qs 全 0xFF（同时覆盖 6-bit scale 高位全 1）
    cases.append(("all_ff_payload", half_bytes(0x3C00) + half_bytes(0x3C00) + bytes([0xFF]) * 140))
    # scales 高 2 位（bit6..7）全 1，低 4 位为 0，用于拆错位立即暴露
    cases.append((
        "scales_hi_bits_all_one",
        half_bytes(0x3C00) + half_bytes(0x3C00) + bytes([0xFF]) * 8 + bytes([0x00]) * 4 + make_raw(0x4B01, 128),
    ))
    cases.append((
        "subnormal_d",
        half_bytes(SUBNORMAL_HALF) + half_bytes(0x0003) + make_raw(0x4B02, 12) + make_raw(0x4B03, 128),
    ))
    cases.append((
        "max_finite_d",
        half_bytes(MAX_FINITE_HALF) + half_bytes(MAX_FINITE_HALF) + make_raw(0x4B04, 12) + make_raw(0x4B05, 128),
    ))
    d = SMALL_HALFS[0x4B06 % len(SMALL_HALFS)]
    dm = SMALL_HALFS[0x4B07 % len(SMALL_HALFS)]
    cases.append((
        "random_small",
        half_bytes(d) + half_bytes(dm) + make_raw(0x4B08, 12) + make_raw(0x4B09, 128),
    ))
    return cases


def q5k_blocks() -> list[tuple[str, bytes]]:
    cases = []
    cases.append(("zero", bytes(176)))
    cases.append(("all_ff_payload", half_bytes(0x3C00) + half_bytes(0x3C00) + bytes([0xFF]) * 172))
    cases.append((
        "scales_hi_bits_all_one",
        half_bytes(0x3C00) + half_bytes(0x3C00) + bytes([0xFF]) * 8 + bytes([0x00]) * 4
        + make_raw(0x5B01, 32) + make_raw(0x5B02, 128),
    ))
    cases.append((
        "subnormal_d",
        half_bytes(SUBNORMAL_HALF) + half_bytes(0x0003) + make_raw(0x5B03, 12)
        + make_raw(0x5B04, 32) + make_raw(0x5B05, 128),
    ))
    cases.append((
        "max_finite_d",
        half_bytes(MAX_FINITE_HALF) + half_bytes(MAX_FINITE_HALF) + make_raw(0x5B06, 12)
        + make_raw(0x5B07, 32) + make_raw(0x5B08, 128),
    ))
    d = SMALL_HALFS[0x5B09 % len(SMALL_HALFS)]
    dm = SMALL_HALFS[0x5B0A % len(SMALL_HALFS)]
    cases.append((
        "random_small",
        half_bytes(d) + half_bytes(dm) + make_raw(0x5B0B, 12)
        + make_raw(0x5B0C, 32) + make_raw(0x5B0D, 128),
    ))
    return cases


def q6k_blocks() -> list[tuple[str, bytes]]:
    def blk(d: int, ql: bytes, qh: bytes, scales: bytes) -> bytes:
        assert len(ql) == 128 and len(qh) == 64 and len(scales) == 16
        # 布局：128B ql, 64B qh, 16B scales, fp16 d
        return ql + qh + scales + half_bytes(d)

    cases = []
    cases.append(("zero", bytes(210)))
    cases.append((
        "all_ff_payload",
        blk(0x3C00, bytes([0xFF]) * 128, bytes([0xFF]) * 64, bytes([0xFF]) * 16),
    ))
    # scales 全 -128 / 全 127 交替 + 高低 nibble 全 1，覆盖 int8 scale 端点
    alt = bytes([0x80 if i % 2 == 0 else 0x7F for i in range(16)])
    cases.append((
        "scales_extremes",
        blk(0x3C00, bytes([0xFF]) * 64 + bytes([0x00]) * 64, bytes([0xFF]) * 32 + bytes([0x00]) * 32, alt),
    ))
    cases.append((
        "subnormal_d",
        blk(SUBNORMAL_HALF, make_raw(0x6B01, 128), make_raw(0x6B02, 64), make_raw(0x6B03, 16)),
    ))
    cases.append((
        "max_finite_d",
        blk(MAX_FINITE_HALF, make_raw(0x6B04, 128), make_raw(0x6B05, 64), make_raw(0x6B06, 16)),
    ))
    d = SMALL_HALFS[0x6B07 % len(SMALL_HALFS)]
    cases.append((
        "random_small",
        blk(d, make_raw(0x6B08, 128), make_raw(0x6B09, 64), make_raw(0x6B0A, 16)),
    ))
    return cases


def iq4nl_blocks() -> list[tuple[str, bytes]]:
    cases = []
    cases.append(("zero", bytes(18)))
    cases.append(("all_ff_payload", half_bytes(0x3C00) + bytes([0xFF]) * 16))
    cases.append(("subnormal_d", half_bytes(SUBNORMAL_HALF) + make_raw(0x7B01, 16)))
    cases.append(("max_finite_d", half_bytes(MAX_FINITE_HALF) + make_raw(0x7B02, 16)))
    cases.append(("random_small", half_bytes(SMALL_HALFS[0x7B03 % len(SMALL_HALFS)]) + make_raw(0x7B04, 16)))
    return cases


SPECS = [
    ("Q4_K", 144, q4k_blocks, dequant_q4_k),
    ("Q5_K", 176, q5k_blocks, dequant_q5_k),
    ("Q6_K", 210, q6k_blocks, dequant_q6_k),
    ("IQ4_NL", 18, iq4nl_blocks, dequant_iq4_nl),
]


def build_vectors():
    vecs = []
    for dtype, nbytes, gen, fn in SPECS:
        for name, block in gen():
            assert len(block) == nbytes, (dtype, name, len(block))
            vals = fn(block)
            bits = [f32_bits(v) for v in vals]
            vecs.append((dtype, name, block, bits))
    return vecs


def fmt_bytes(b: bytes) -> str:
    lines = []
    for i in range(0, len(b), 16):
        lines.append("  " + ", ".join(f"0x{x:02X}" for x in b[i:i + 16]) + ",")
    return "\n".join(lines)


def fmt_bits(bits: list[int]) -> str:
    lines = []
    for i in range(0, len(bits), 4):
        lines.append("  " + ", ".join(f"0x{x:08X}u" for x in bits[i:i + 4]) + ",")
    return "\n".join(lines)


def write_header(path: Path, vecs) -> None:
    out = []
    out.append("// SPDX-License-Identifier: Apache-2.0")
    out.append("// GENERATED by tests/kernels/oracle/kquant_oracle.py -- do not edit by hand.")
    out.append("// Independent anchors for Q4_K/Q5_K/Q6_K/IQ4_NL block dequantization.")
    out.append("// Provenance: llama.cpp @ d3178706 ggml-common.h + ggml-quants.c formulas,")
    out.append("// reimplemented independently in Python/numpy. No upstream MIT source lines were")
    out.append("// copied (pure Python/numpy; no C lines, macros or templates transcribed), so this file")
    out.append("// is released under this project's Apache-2.0.")
    out.append("//")
    out.append("// Independence, stated precisely: the block layouts and the K-quant / IQ4_NL dequant")
    out.append("// formulas do not consult src/kernels/block_decode.hpp. The half->float step is the one")
    out.append("// exception -- oracle half_to_f32 (kquant_oracle.py:53-79) and pt10_half_to_float")
    out.append("// (src/kernels/block_decode.hpp:90-119, CPU bit-twiddling branch :94-117) implement the")
    out.append("// same IEEE-754 binary16->binary32 bit algorithm (same normalization loop with 113 /")
    out.append("// 0x3FF / <<13). Both sides implement that IEEE standard conversion on their own, so the")
    out.append("// step is not a copy of block_decode.hpp, but it is also not an independent cross-check")
    out.append("// of it; the discriminating part of these anchors is layout / scale / IQ4_NL table code.")
    out.append("#pragma once")
    out.append("")
    out.append("#include <cstddef>")
    out.append("#include <cstdint>")
    out.append("")
    out.append('#include "pt10/types.hpp"')
    out.append("")
    out.append("namespace pt10::kernels::oracle {")
    out.append("")
    out.append("struct AnchorVector {")
    out.append("  DType dtype;")
    out.append("  const char* name;")
    out.append("  std::size_t block_bytes;")
    out.append("  std::size_t n_elems;")
    out.append("  const std::uint8_t* bytes;")
    out.append("  const std::uint32_t* expected_bits;  // IEEE-754 binary32 bit patterns")
    out.append("};")
    out.append("")
    entries = []
    for idx, (dtype, name, block, bits) in enumerate(vecs):
        sym = f"kVec{idx:02d}_{dtype}_{name}"
        out.append(f"inline constexpr std::uint8_t {sym}_bytes[] = {{")
        out.append(fmt_bytes(block))
        out.append("};")
        out.append(f"inline constexpr std::uint32_t {sym}_expected[] = {{")
        out.append(fmt_bits(bits))
        out.append("};")
        entries.append(
            f"    {{DType::{dtype}, \"{name}\", {len(block)}, {len(bits)}, {sym}_bytes, {sym}_expected}},"
        )
        out.append("")
    out.append("inline constexpr AnchorVector kAnchors[] = {")
    out.extend(entries)
    out.append("};")
    out.append("inline constexpr std::size_t kAnchorCount = sizeof(kAnchors) / sizeof(kAnchors[0]);")
    out.append("")
    out.append("}  // namespace pt10::kernels::oracle")
    out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "anchor_vectors.hpp")
    parser.add_argument("--check", action="store_true", help="只打印向量摘要，不写文件")
    args = parser.parse_args()
    vecs = build_vectors()
    if args.check:
        for dtype, name, block, bits in vecs:
            nonzero = sum(1 for b in bits if (b & 0x7FFFFFFF) != 0)
            print(f"{dtype:6s} {name:24s} bytes={len(block):3d} elems={len(bits):3d} nonzero={nonzero}")
        return 0
    write_header(args.out, vecs)
    print(f"wrote {args.out}: {len(vecs)} vectors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
