#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""在 WS-DEVGUET 上一条命令完成：资源门槛 + (可选)构建锁 + configure + 限并行编译 + ctest。

全部步骤装进**单次 SSH 会话**的一条 bash 脚本里执行（docs/CONTRACTS.md 二·三）：
  1. `free -g` 查 available，< 10 GiB 时 sleep 60 重试，连续 3 轮不足退出码 3；
  2. 含 nvcc 的构建（--cuda yes / auto 判定）用 `/public/src/pt10-build.lock` 互斥，
     超过 20 分钟的陈旧锁可抢占，退出时由 trap 释放；纯主机侧构建不抢锁；
  3. 并行度：主机 g++ `-j 8`，含 nvcc `-j 4`（禁止 -j$(nproc)）；
  4. configure 固定 `-DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON`；
  5. 只编译 --target 指定的目标，ctest 只跑 --ctest-regex 匹配的用例。

示例（w-infra 自己的 arch + gate 门）：
  python scripts/remote_build.py --name w-infra \
    --target pt10_test_arch --target pt10_test_gate_headers \
    --target pt10_test_gate_headers_nvcc --ctest-regex "arch_profile|gate_headers" --cuda yes
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

try:
    import paramiko
except ImportError:  # pragma: no cover
    print("需要 paramiko：python -m pip install paramiko", file=sys.stderr)
    raise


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


def resolve_host(config_path: Path, host_alias: str | None) -> dict:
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


def needs_cuda(cuda_arg: str, targets: list[str]) -> bool:
    if cuda_arg == "yes":
        return True
    if cuda_arg == "no":
        return False
    # auto：名字里带这些特征的目标会牵涉 nvcc 源码（kernels/tensor/显式 nvcc 测试）。
    markers = ("kernel", "tensor", "cuda", "nvcc")
    return any(any(m in t.lower() for m in markers) for t in targets)


def build_remote_script(args, remote_dir: str, build_dir: str, cuda: bool, jobs: int) -> str:
    q = shlex.quote
    targets = " ".join(q(t) for t in args.target)
    lines = [
        "set -euo pipefail",
        "export PATH=/usr/local/cuda/bin:$PATH",
        "# 1) 资源门槛：available >= 10 GiB，否则 sleep 60 重试（最多 3 轮）",
        "avail=$(free -g | awk '/^Mem:/{print $7}')",
        "ok=0",
        "for i in 1 2 3; do",
        "  avail=$(free -g | awk '/^Mem:/{print $7}')",
        "  if [ \"${avail:-0}\" -ge 10 ]; then ok=1; break; fi",
        "  echo \"[remote_build] available=${avail}GiB < 10GiB, sleep 60 ($i/3)\"",
        "  sleep 60",
        "done",
        "if [ \"$ok\" != 1 ]; then echo \"[remote_build] refusing: available=${avail}GiB\"; exit 3; fi",
        "echo \"[remote_build] available=${avail}GiB\"",
        "echo \"[remote_build] loadavg: $(cut -d' ' -f1-3 /proc/loadavg)\"",
    ]
    if cuda:
        lines += [
            "# 2) 含 nvcc：抢构建锁（陈旧 >20 分钟可抢占）",
            f"LOCK={q(args.lock_dir)}",
            "held=0",
            "release_lock() { if [ \"$held\" = 1 ]; then rm -rf \"$LOCK\"; echo '[remote_build] lock released'; fi; }",
            "trap release_lock EXIT",
            "waited=0",
            "while ! mkdir \"$LOCK\" 2>/dev/null; do",
            "  if [ -d \"$LOCK\" ]; then",
            "    age=$(( $(date +%s) - $(stat -c %Y \"$LOCK\") ))",
            "    if [ \"$age\" -gt 1200 ]; then",
            "      echo \"[remote_build] stealing stale lock age=${age}s: $(cat \"$LOCK/owner\" 2>/dev/null || true)\"",
            "      rm -rf \"$LOCK\"; continue",
            "    fi",
            "  fi",
            "  if [ \"$waited\" -ge 900 ]; then echo '[remote_build] lock wait timeout (15 min)'; exit 4; fi",
            "  echo '[remote_build] build lock busy, sleep 30'",
            "  sleep 30; waited=$((waited + 30))",
            "done",
            f"printf '%s %s\\n' {q(args.lock_name)} \"$(date -Iseconds)\" > \"$LOCK/owner\"",
            "held=1",
            f"echo \"[remote_build] lock acquired: {args.lock_name} ($(cat \"$LOCK/owner\"))\"",
        ]
    else:
        lines.append("echo '[remote_build] host-only build: no lock required'")

    if not args.no_configure:
        lines += [
            "# 3) configure（固定 sm_75 + BUILD_TESTING）",
            f"cmake -S {q(remote_dir)} -B {q(build_dir)} -G Ninja "
            f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON",
        ]
    if args.target:
        lines += [
            f"# 4) 只编译自己的 target（-j {jobs}）",
            f"cmake --build {q(build_dir)} --target {targets} -j {jobs}",
        ]
    if args.ctest_regex:
        lines += [
            f"# 5) 只跑自己的 ctest（-R '{args.ctest_regex}'）",
            f"ctest --test-dir {q(build_dir)} --output-on-failure -R {q(args.ctest_regex)}",
        ]
    lines.append("echo '[remote_build] ALL OK'")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--host", default=None)
    parser.add_argument("--name", default="prototype-t10")
    parser.add_argument("--remote-dir", default=None)
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--target", action="append", default=[], help="cmake --target（可重复）")
    parser.add_argument("--ctest-regex", default=None, help="ctest -R 正则；不给则跳过 ctest")
    parser.add_argument("--cuda", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--jobs", type=int, default=None, help="默认：主机 8 / 含 nvcc 4")
    parser.add_argument("--lock-dir", default="/public/src/pt10-build.lock")
    parser.add_argument("--lock-name", default="pt10")
    parser.add_argument("--no-configure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--connect-retries", type=int, default=3, help="SSH banner 失败退避 20/40/60s，最多 3 次")
    parser.add_argument("--timeout", type=int, default=1800, help="命令总时长上限（秒）")
    args = parser.parse_args()

    remote_dir = args.remote_dir or (
        f"/public/src/{args.name}" if args.name == "prototype-t10" else f"/public/src/pt10-{args.name}"
    )
    build_dir = args.build_dir or f"{remote_dir}/build"
    cuda = needs_cuda(args.cuda, args.target)
    jobs = args.jobs if args.jobs is not None else (4 if cuda else 8)
    if jobs > (4 if cuda else 8):
        print(f"[remote_build] jobs={jobs} exceeds contract cap; clamping", file=sys.stderr)
        jobs = 4 if cuda else 8

    script = build_remote_script(args, remote_dir, build_dir, cuda, jobs)
    print(f"[remote_build] dir={remote_dir} build={build_dir} cuda={cuda} jobs={jobs} targets={args.target}")
    if args.dry_run:
        print(script)
        return 0

    resolved = resolve_host(args.config, args.host)
    backoff = [20, 40, 60]
    last_error: Exception | None = None
    client = None
    for attempt in range(max(1, args.connect_retries)):
        try:
            client = connect(resolved)
            break
        except Exception as exc:  # banner 失败按 20/40/60 退避
            last_error = exc
            if attempt + 1 >= max(1, args.connect_retries):
                break
            delay = backoff[min(attempt, len(backoff) - 1)]
            print(f"[remote_build] connect failed ({exc}); retry in {delay}s", file=sys.stderr)
            time.sleep(delay)
    if client is None:
        print(f"[remote_build] could not connect: {last_error}", file=sys.stderr)
        return 5

    try:
        stdin, stdout, stderr = client.exec_command(f"bash -lc {shlex.quote(script)}", timeout=args.timeout)
        channel = stdout.channel
        channel.settimeout(1.0)
        buf_err = b""
        while True:
            if channel.recv_ready():
                data = channel.recv(65536)
                if data:
                    sys.stdout.write(data.decode("utf-8", "replace"))
                    sys.stdout.flush()
                    continue
            if channel.recv_stderr_ready():
                buf_err += channel.recv_stderr(65536)
                continue
            if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                break
            time.sleep(0.05)
        if buf_err:
            sys.stderr.write(buf_err.decode("utf-8", "replace"))
        code = channel.recv_exit_status()
        return code
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
