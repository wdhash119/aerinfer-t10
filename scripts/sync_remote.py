#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""把 aerinfer-t10/ 源码树同步到远程主机（WS-DEVGUET）。

只上传源码（排除 build*、.git、缓存与临时产物），不上传构建目录。
上传走 SFTP 同目录临时文件 + rename 原子替换，再用同一条 SSH 会话解压。

**mtime 纪律（看板 M-68）**：本地 mtime 会早于远程上一次构建留下的 `.o`，ninja 于是判定
旧对象比新头还新、只重建个别 TU，把旧/新结构布局混链进同一个可执行文件（实测
`Profile` 布局错位 → SIGSEGV + Max RSS 24.5 GiB + ctest OOM-kill）。因此本脚本**不把本地
mtime 带到远程**：打包时把所有条目的 mtime 统一成打包时刻，解压时再用 `tar -m` 让文件落在
解压时刻。代价是每次 sync 后 ninja 会重编该 build 目录里的全部 TU（保守换 ABI 正确性）。

用法：
  python scripts/sync_remote.py --name w-infra --dry-run
  python scripts/sync_remote.py --name w-infra

配置读取顺序：--config / REMOTE_SSH_CONFIG / %APPDATA%\\remote-ssh-ops\\config.json。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import posixpath
import sys
import tarfile
import time
from pathlib import Path

try:
    import paramiko
except ImportError:  # pragma: no cover
    print("需要 paramiko：python -m pip install paramiko", file=sys.stderr)
    raise

EXCLUDE_DIRS = {"build", ".git", "__pycache__", ".cache", ".pytest_cache"}
EXCLUDE_SUFFIXES = (".o", ".obj", ".exe", ".pdb", ".log", ".tmp", ".pyc")
EXCLUDE_NAMES = {"compile_commands.json", "CMakeUserPresets.json"}
TREE_NAME = "aerinfer-t10"
LEGACY_TREE_NAME = "prototype-t10"


def default_config_path() -> Path:
    env = os.environ.get("REMOTE_SSH_CONFIG")
    if env:
        return Path(env).expanduser()
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidate = Path(appdata) / "remote-ssh-ops" / "config.json"
        if candidate.exists():
            return candidate
    return Path.home() / ".config" / "remote-ssh-ops" / "config.json"


def _expand(value: str | None) -> str | None:
    return os.path.expandvars(os.path.expanduser(value)) if value else value


def resolve_host(config_path: Path, host_alias: str) -> dict:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    host_name = raw.get("default", {}).get("host") if host_alias is None else host_alias
    hosts = raw.get("hosts", {})
    entry = hosts.get(host_name)
    if entry is None:
        raise SystemExit(f"主机别名不在配置里: {host_name} (可用: {', '.join(hosts)})")
    settings = raw.get("settings", {})
    resolved = {
        "host": entry["host"],
        "hostname": entry.get("hostname", host_name),
        "port": entry.get("port", 22),
        "user": None,
        "key_file": None,
        "known_hosts": _expand(settings.get("known_hosts")),
        "allow_unknown_host_key": bool(settings.get("allow_unknown_host_key", False)),
        "timeout": int(settings.get("timeout", 20)),
        "keepalive": int(settings.get("keepalive", 30)),
    }
    profile_name = entry.get("profile")
    if profile_name:
        profile = raw.get("profiles", {}).get(profile_name, {})
        for key in ("user", "key_file", "passphrase", "password", "port"):
            if key in profile and (key != "port" or "port" not in entry):
                resolved[key] = _expand(profile[key]) if key == "key_file" else profile[key]
    for key in ("user", "key_file", "port"):
        if key in entry:
            resolved[key] = _expand(entry[key]) if key == "key_file" else entry[key]
    return resolved


def connect(resolved: dict) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    known_hosts = resolved.get("known_hosts")
    if known_hosts and Path(known_hosts).is_file():
        client.load_host_keys(known_hosts)
    if resolved["allow_unknown_host_key"]:
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    else:
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
    kwargs = {
        "hostname": resolved["host"],
        "port": int(resolved["port"]),
        "username": resolved.get("user"),
        "timeout": resolved["timeout"],
        "banner_timeout": resolved["timeout"],
        "auth_timeout": resolved["timeout"],
    }
    if resolved.get("key_file"):
        kwargs["key_filename"] = resolved["key_file"]
    if resolved.get("passphrase") is not None:
        kwargs["passphrase"] = resolved["passphrase"]
    if resolved.get("password") is not None:
        kwargs["password"] = resolved["password"]
    client.connect(**kwargs)
    transport = client.get_transport()
    if transport:
        transport.set_keepalive(resolved["keepalive"])
    return client


def should_skip(rel_parts: tuple[str, ...]) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel_parts):
        return True
    name = rel_parts[-1]
    if name in EXCLUDE_NAMES:
        return True
    return name.endswith(EXCLUDE_SUFFIXES)


def build_tarball(src_root: Path) -> tuple[bytes, list[str]]:
    buf = io.BytesIO()
    files: list[str] = []
    # M-68：TarInfo 默认继承本地文件 mtime（Windows 上还可能带 1970/1601 一类异常值）。
    # 统一成打包时刻，保证远端源码一律比既有构建产物新，ninja 不会跳过任何依赖 TU。
    packed_mtime = int(time.time())
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(src_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(src_root)
            if should_skip(rel.parts):
                continue
            files.append(rel.as_posix())
            arcname = f"{TREE_NAME}/{rel.as_posix()}"
            info = tar.gettarinfo(str(path), arcname=arcname)
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mtime = packed_mtime
            with path.open("rb") as fh:
                tar.addfile(info, fh)
        # 显式加入目录项，保留空目录（如 tests/arch 占位）。
        for path in sorted(src_root.rglob("*")):
            if not path.is_dir():
                continue
            rel = path.relative_to(src_root)
            if any(part in EXCLUDE_DIRS or part.startswith("build") for part in rel.parts):
                continue
            info = tarfile.TarInfo(f"{TREE_NAME}/{rel.as_posix()}")
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.mtime = packed_mtime
            tar.addfile(info)
    return buf.getvalue(), files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--host", default=None, help="别名（默认用配置里的 default.host）")
    parser.add_argument("--name", default=TREE_NAME, help="远程目录名：aerinfer-t10 → /public/src/aerinfer-t10，其它 → /public/src/pt10-<name>")
    parser.add_argument("--remote-dir", default=None, help="远程目标目录（覆盖 --name 推导）")
    parser.add_argument("--local-tree", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    src_root = args.local_tree.resolve()
    if not (src_root / "CMakeLists.txt").is_file():
        raise SystemExit(f"本地源码树不像是 aerinfer-t10: {src_root}")
    remote_dir = args.remote_dir or (f"/public/src/{args.name}" if args.name in (TREE_NAME, LEGACY_TREE_NAME) else f"/public/src/pt10-{args.name}")
    remote_tgz = f"/public/src/{TREE_NAME}-sync-{args.name}.tgz"

    payload, files = build_tarball(src_root)
    print(f"[sync] {len(files)} files, {len(payload)} bytes -> {remote_dir}")

    if args.dry_run:
        print(f"[sync] dry-run: would upload {remote_tgz} via SFTP atomic rename and extract in one SSH session")
        for f in files:
            print(f"  {f}")
        return 0

    resolved = resolve_host(args.config, args.host)
    print(f"[sync] connecting {args.host or 'default'}: {resolved['user']}@{resolved['host']} -> {remote_dir}")
    client = connect(resolved)
    try:
        sftp = client.open_sftp()
        tmp_path = f"{remote_tgz}.tmp-{int(time.time())}"
        try:
            with sftp.open(tmp_path, "wb") as fh:
                fh.set_pipelined(True)
                fh.write(payload)
            try:
                sftp.posix_rename(tmp_path, remote_tgz)
            except IOError:
                try:
                    sftp.remove(remote_tgz)
                except IOError:
                    pass
                sftp.rename(tmp_path, remote_tgz)
        finally:
            sftp.close()

        # `-m/--touch`：不解出归档里的 mtime，落盘时间取解压时刻（M-68 的解包端兜底，
        # 与打包端的 mtime 归一构成双保险）。ninja 因此必定重编所有依赖 TU。
        cmd = (
            f"mkdir -p {remote_dir!r} && "
            f"tar xzf {remote_tgz!r} -C {remote_dir!r} --strip-components=1 -m && "
            f"rm -f {remote_tgz!r} && "
            f"echo '[sync] extracted (mtime = extract time, tar -m)' && ls {remote_dir!r} | head"
        )
        stdin, stdout, stderr = client.exec_command(cmd, timeout=120)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if err:
            print(err, end="" if err.endswith("\n") else "\n", file=sys.stderr)
        if code != 0:
            print(f"[sync] remote command failed: exit={code}", file=sys.stderr)
            return code
    finally:
        client.close()
    print(f"[sync] done: {remote_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
