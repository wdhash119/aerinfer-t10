#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""独立 GGUF 张量形状探针（TP 口径）：只读 GGUF 头与张量目录，不依赖本仓库 C++。

用途：给 src/parallel/shard_plan.cpp 的切分维度结论提供**真实形状**依据。
TP 的 slice 语义是「按数学朝向 [rows, cols] 切 rows」，而 GGUF 存的是
ne[0]（最快变化维，即 cols）在前，所以切哪一维必须由 ne 数组本身推出来，
不能按 hidden=2048 或张量名猜（看板 T-5 已证明 dims/ne 顺序会静默切错）。

用法：
    python3 tests/parallel/oracle/gguf_dims_probe.py <text.gguf | *.gguf-bundle>
bundle manifest 会自动解析出 text 分片。

输出三块：
  1) 元数据（hidden / hc_count / hc_lowrank / n_experts / n_tensors ...）
  2) HC 张量的真实 ne 数组，并与「hidden × hc_count」等推导值对账
  3) 全 911/912 张量按角色分组，核对 required_tensors=639 是否确实不含 HC
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import Counter, defaultdict

GGUF_MAGIC = b"GGUF"

T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32 = range(7)
T_BOOL, T_STRING, T_ARRAY = 7, 8, 9
T_UINT64, T_INT64, T_FLOAT64 = 10, 11, 12

# ggml type 序号 → (名称, block_elems, block_bytes)。逐行照抄本仓库
# src/gguf/ggml_types.cpp 的 kGgmlTypes（其序号对照 llama.cpp ggml.h）：
# 6=Q5_0, 7=Q5_1, 8=Q8_0, 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 30=BF16。
# 自己猜这张表会把 id 全体错位（本探针第一版就把 Q8_0 标成了 Q5_1）。
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}


def type_name(typ: int) -> str:
    row = GGML_TYPES.get(typ)
    return row[0] if row else f"type{typ}"


def tensor_bytes(typ: int, ne) -> int:
    """按 ggml 块几何算张量字节（与 src/tensor/dtype.cpp 的 dtype_row_bytes 同口径）。"""
    row = GGML_TYPES.get(typ)
    if row is None:
        return 0
    _name, elems, rbytes = row
    if elems == 1:
        prod = 1
        for d in ne:
            prod *= d
        return prod * rbytes
    blocks = (ne[0] + elems - 1) // elems
    rows = 1
    for d in ne[1:]:
        rows *= d
    return blocks * rbytes * rows


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def need(self, n):
        buf = self.fh.read(n)
        if len(buf) != n:
            raise EOFError(f"expected {n} bytes at {self.fh.tell()}")
        return buf

    def u32(self):
        return struct.unpack("<I", self.need(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.need(8))[0]

    def string(self):
        n = self.u64()
        return self.need(n).decode("utf-8", errors="replace")

    def value(self, typ):
        if typ == T_UINT8:
            return struct.unpack("<B", self.need(1))[0]
        if typ == T_INT8:
            return struct.unpack("<b", self.need(1))[0]
        if typ == T_UINT16:
            return struct.unpack("<H", self.need(2))[0]
        if typ == T_INT16:
            return struct.unpack("<h", self.need(2))[0]
        if typ == T_UINT32:
            return self.u32()
        if typ == T_INT32:
            return struct.unpack("<i", self.need(4))[0]
        if typ == T_UINT64:
            return self.u64()
        if typ == T_INT64:
            return struct.unpack("<q", self.need(8))[0]
        if typ == T_FLOAT32:
            return struct.unpack("<f", self.need(4))[0]
        if typ == T_FLOAT64:
            return struct.unpack("<d", self.need(8))[0]
        if typ == T_BOOL:
            return struct.unpack("<?", self.need(1))[0]
        if typ == T_STRING:
            return self.string()
        if typ == T_ARRAY:
            elem = self.u32()
            count = self.u64()
            if elem == T_STRING:  # strings are big here; skip by counting lengths
                out = [self.string() for _ in range(count)]
                return out
            return [self.value(elem) for _ in range(count)]
        raise ValueError(f"unknown gguf metadata type {typ}")


def resolve_text_shard(path: str) -> str:
    """*.gguf-bundle 是 JSON manifest；取其中的 text 组件（相对 manifest 目录）。"""
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".gguf-bundle"):
                return resolve_text_shard(os.path.join(path, name))
        for name in sorted(os.listdir(path)):
            if name.endswith(".gguf"):
                return os.path.join(path, name)
        raise SystemExit(f"no gguf found in directory {path}")
    if path.endswith(".gguf-bundle"):
        manifest = json.loads(open(path, encoding="utf-8").read())
        base = os.path.dirname(os.path.abspath(path))
        comps = manifest.get("components")
        if isinstance(comps, dict):
            rel = comps.get("text") or next(iter(comps.values()))
        else:
            lst = comps or manifest.get("parts") or []
            text = [c for c in lst if isinstance(c, dict) and c.get("kind") == "text"] or lst
            rel = text[0]["path"] if isinstance(text[0], dict) else text[0]
        return os.path.normpath(os.path.join(base, str(rel)))
    return path


def parse(path: str):
    with open(path, "rb") as fh:
        r = Reader(fh)
        if r.need(4) != GGUF_MAGIC:
            raise SystemExit("not a GGUF file")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            typ = r.u32()
            meta[key] = r.value(typ)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = tuple(r.u64() for _ in range(n_dims))
            typ = r.u32()
            offset = r.u64()
            tensors.append({"name": name, "ne": dims, "type": typ, "offset": offset})
        info_end = fh.tell()
        return version, n_tensors, n_kv, meta, tensors, info_end


def role_of(name: str) -> str:
    """把 blk.N. 前缀去掉，归一到角色名，用于按形状分组。"""
    parts = name.split(".")
    if parts and parts[0] == "blk" and len(parts) > 2:
        parts = parts[2:]  # 去掉 blk 与层号
    return ".".join(parts)


def is_layered(name: str) -> bool:
    return name.startswith("blk.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json", action="store_true", help="额外输出机器可读汇总")
    args = ap.parse_args()

    path = resolve_text_shard(args.path)
    print(f"[probe] file = {path}")
    version, n_tensors, n_kv, meta, tensors, info_end = parse(path)
    print(f"[probe] GGUF v{version}  n_tensors={n_tensors}  n_kv={n_kv}")

    arch = meta.get("general.architecture", "?")
    hidden = meta.get(f"{arch}.embedding_length")
    hc_count = meta.get("qwen4exp.hyper_connection.count")
    hc_lowrank = meta.get("qwen4exp.hyper_connection.low_rank")
    n_layers = meta.get(f"{arch}.block_count")
    n_experts = meta.get(f"{arch}.expert_count")
    align = meta.get("general.alignment", 32)
    print(f"[meta] arch={arch} hidden={hidden} layers={n_layers} n_experts={n_experts} "
          f"hc_count={hc_count} hc_low_rank={hc_lowrank} alignment={align}")
    for k in sorted(meta):
        if k.startswith("split.") or k.startswith("qwen4exp.hyper_connection"):
            v = meta[k]
            print(f"[meta] {k} = {v if not isinstance(v, list) else v}")

    # ---------- HC 真实形状 ----------
    print("\n[hc] 真实 ne 数组（GGUF 顺序：ne[0] 是最快变化维 = 数学朝向的 cols）")
    hc_rows = defaultdict(list)
    for t in tensors:
        n = t["name"]
        if "hc_" not in n:
            continue
        role = role_of(n)
        hc_rows[role].append(t)
    width = (hidden * hc_count) if isinstance(hidden, int) and isinstance(hc_count, int) else None
    inj = (hc_lowrank + hc_count) if isinstance(hc_lowrank, int) and isinstance(hc_count, int) else None
    for role in sorted(hc_rows):
        ts = hc_rows[role]
        ne = ts[0]["ne"]
        typ = type_name(ts[0]["type"])
        math_shape = "x".join(str(d) for d in reversed(ne))  # [rows, cols] = reversed(ne)
        print(f"  {role:34s} n={len(ts):3d} {typ:6s} ne={list(ne)} -> math[rows,cols]={math_shape}")

    print("\n[hc] 与元数据推导值对账")

    def expect(name, want, got):
        ok = "OK " if want == got else "MISMATCH"
        print(f"  [{ok}] {name}: 推导={want} 真实={got}")

    def find(role):
        for t in tensors:
            if role_of(t["name"]) == role:
                return t
        return None

    down = find("output_hc_down.weight")
    up = find("output_hc_up.weight")
    norm = find("output_hc_norm.weight")
    per_down = next((t for t in tensors if t["name"].endswith(".hc_ffn_down_inject.weight")), None)
    per_up = next((t for t in tensors if t["name"].endswith(".hc_ffn_up.weight")), None)
    per_norm = next((t for t in tensors if t["name"].endswith(".hc_ffn_norm.weight")), None)
    if down:
        expect("output_hc_down ne[0] == width(hidden*hc_count)", width, down["ne"][0])
        expect("output_hc_down ne[1] == lowrank", hc_lowrank, down["ne"][1])
    if up:
        expect("output_hc_up ne[0] == lowrank", hc_lowrank, up["ne"][0])
        expect("output_hc_up ne[1] == width", width, up["ne"][1])
    if norm:
        expect("output_hc_norm ne[0] == width", width, norm["ne"][0])
    if per_down:
        expect("blk.*.hc_*_down_inject ne[0] == width", width, per_down["ne"][0])
        expect("blk.*.hc_*_down_inject ne[1] == lowrank+hc_count", inj, per_down["ne"][1])
    if per_up:
        expect("blk.*.hc_*_up ne[0] == lowrank", hc_lowrank, per_up["ne"][0])
        expect("blk.*.hc_*_up ne[1] == width", width, per_up["ne"][1])
    if per_norm:
        expect("blk.*.hc_*_norm ne[0] == width", width, per_norm["ne"][0])

    # ---------- 角色分组 + required_tensors=639 口径 ----------
    print("\n[roles] 按角色分组的形状与数量（ne 为 GGUF 原始顺序）")
    by_role = defaultdict(Counter)
    layered_roles = set()
    for t in tensors:
        role = role_of(t["name"])
        by_role[role][(t["ne"], t["type"])] += 1
        if is_layered(t["name"]):
            layered_roles.add(role)
    hc_roles = {r for r in by_role if "hc_" in r}
    non_hc_roles = sorted(set(by_role) - hc_roles)
    for r in sorted(hc_roles):
        for (ne, typ), c in sorted(by_role[r].items()):
            print(f"  HC  {r:38s} n={c:3d} ne={list(ne)} type={type_name(typ)}")
    total_hc = sum(sum(by_role[r].values()) for r in hc_roles)
    print(f"  含 'hc_' 的张量总数 = {total_hc}")

    # required_tensors 口径：ARCHITECTURE/STATUS 记的是 639 条且不含 hc_*。
    # 这里按「角色 × 层」重算一遍可归属主模型的张量数（不含 blk.40.nextn.* 与 ple 组件）。
    global_roles = sorted(r for r in by_role if r not in layered_roles)
    layered = sorted(layered_roles)
    print(f"\n[count] 全局（非 blk.*）角色数 = {len(global_roles)}: {global_roles}")
    print(f"[count] 逐层角色数（层号已去重）= {len(layered)}")
    for r in layered:
        for (ne, typ), c in sorted(by_role[r].items()):
            print(f"  {'HC ' if r in hc_roles else '   '}{r:38s} n={c:3d} ne={list(ne)} "
                  f"type={type_name(typ)}")

    # ---------- dtype 直方图 + 文件字节数自洽校验 ----------
    # 目的：证明 ne/type 字段的解析自洽（max(offset + n_bytes) == 文件大小），
    # 否则上面的形状结论本身不可信。
    print("\n[dtype] 直方图（count / 张量字节）与文件总字节自洽校验")
    hist = defaultdict(lambda: [0, 0])
    last_end = 0
    for t in tensors:
        nb = tensor_bytes(t["type"], t["ne"])
        t["n_bytes"] = nb
        hist[type_name(t["type"])][0] += 1
        hist[type_name(t["type"])][1] += nb
        last_end = max(last_end, t["offset"] + nb)
    total_bytes = 0
    for name in sorted(hist, key=lambda k: -hist[k][1]):
        c, b = hist[name]
        total_bytes += b
        print(f"  {name:10s} n={c:4d} bytes={b:16,d}")
    size = os.path.getsize(path)
    data_start = ((info_end + align - 1) // align) * align
    print(f"  张量区起点（tensor-info 末尾按 {align} 对齐）= {data_start:,d}")
    print(f"  Σ 张量字节（未计对齐填充）= {total_bytes:,d}")
    print(f"  data_start + max(offset + n_bytes) = {data_start + last_end:,d}")
    print(f"  文件大小                    = {size:,d}  -> "
          f"{'OK' if data_start + last_end == size else 'MISMATCH'}")
    hc_all = sum(t["n_bytes"] for t in tensors if "hc_" in t["name"])
    hc_l40 = sum(t["n_bytes"] for t in tensors
                 if "hc_" in t["name"] and is_layered(t["name"])
                 and not t["name"].startswith("blk.40."))
    glob = sum(t["n_bytes"] for t in tensors
               if "hc_" in t["name"] and not is_layered(t["name"]))
    print(f"  HC 字节：全部含 'hc_' = {hc_all:,d} B ({hc_all / 2**30:.3f} GiB)；"
          f"仅 blk.0..39 = {hc_l40:,d} B ({hc_l40 / 2**30:.3f} GiB)；"
          f"全局 output_hc_* = {glob:,d} B")

    if args.json:
        summary = {
            "file": os.path.basename(path),
            "n_tensors": n_tensors,
            "meta": {k: v for k, v in meta.items()
                     if k.startswith(("general.architecture", "general.name", "qwen4exp.hyper_connection",
                                      "split.", arch + ".embedding_length", arch + ".block_count",
                                      arch + ".expert_count"))},
            "hc": {r: {"n": len(ts), "ne": list(ts[0]["ne"]),
                       "type": type_name(ts[0]["type"])}
                   for r, ts in sorted(hc_rows.items())},
            "hc_total": total_hc,
        }
        print("\n[json] " + json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
