#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""aerinfer-serve 真实多 rank TP（默认 tp2）HTTP 端到端回归脚本（T-17 / M5-2）。

流程：
  1) 在后台启动 aerinfer-serve --gguf <bundle> --topology <spec> --port <free>（独占 GPU 窗口，
     调用方负责 /public/src/pt10-gpu.lock 与 CUDA_VISIBLE_DEVICES 映射）；
  2) 等 /health 200，核对启动日志 topology=/devices=、/v1/models 注册名；
  3) 连续两轮真实生成（均为非流式贪心 max_tokens=1）：
       round1: POST /v1/completions   （raw prompt）
       round2: POST /v1/chat/completions（多轮 messages：user/assistant/user）
     核对 HTTP 200、响应对象形状、usage token 计数、finish_reason；可选 --expect-completions-text
     与 golden 文本逐字节比对；
  4) /health 请求计数 >=2；
  5) SIGTERM 终止服务，确认主进程退出、worker 子进程全部回收（无残留/无僵尸）、四卡回到 0 MiB。

用法示例（远程 /public/src/pt10-engine）：
  mkdir /public/src/pt10-gpu.lock
  CUDA_VISIBLE_DEVICES=0,1 python3 tests/engine/serve_tp2_e2e.py \
      --serve-bin build/src/serve/aerinfer-serve \
      --bundle /public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
      --topology tp2 --expect-topology tp2 --expect-devices 2 \
      --log logs/m5-serve-tp2-e2e.server.log
  rmdir /public/src/pt10-gpu.lock

脚本不修改仓库、不长时间挂起服务；任何失败都会在 finally 中杀掉进程/子进程后退出 1。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BUNDLE = (
    "/public/llm/models/qwen/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-OpenUncensored.gguf-bundle"
)


def log(msg: str) -> None:
    print(f"[serve-tp2-e2e] {msg}", flush=True)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_request(port: int, method: str, path: str, body: dict | None = None, timeout: float = 600.0):
    url = f"http://127.0.0.1:{port}{path}"
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw


def pgrep_children(pid: int) -> list[int]:
    """读取 /proc/<pid>/task/*/children（父进程直接子进程），失败回退 pgrep -P。"""
    kids: set[int] = set()
    task_dir = f"/proc/{pid}/task"
    try:
        for tid in os.listdir(task_dir):
            try:
                with open(f"{task_dir}/{tid}/children", "r", encoding="utf-8") as f:
                    for tok in f.read().split():
                        kids.add(int(tok))
            except OSError:
                continue
    except OSError:
        pass
    if not kids:
        try:
            out = subprocess.run(
                ["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False
            ).stdout
            for line in out.split():
                kids.add(int(line))
        except OSError:
            pass
    return sorted(kids)


def find_procs_by_comm(name: str) -> list[int]:
    """按 /proc/<pid>/comm 精确匹配进程名（避开命令行字符串自匹配）；排除当前进程。"""
    pids: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    me = os.getpid()
    for d in entries:
        if not d.isdigit():
            continue
        p = int(d)
        if p == me:
            continue
        try:
            with open(f"/proc/{p}/comm", "r", encoding="utf-8") as f:
                comm = f.read().strip()
        except OSError:
            continue
        if comm == name:
            pids.append(p)
    return sorted(pids)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_pids_gone(pids: list[int], timeout_s: float = 10.0) -> list[int]:
    deadline = time.time() + timeout_s
    remaining = list(pids)
    while time.time() < deadline:
        remaining = [p for p in remaining if pid_alive(p)]
        if not remaining:
            return []
        time.sleep(0.05)
    return remaining


def gpu_used_mib() -> list[int] | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    vals = []
    for line in out.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            vals.append(int(float(line.split()[0])))
        except ValueError:
            return None
    return vals


def wait_gpus_zero(timeout_s: float = 10.0) -> list[int] | None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        last = gpu_used_mib()
        if last is None or all(v == 0 for v in last):
            return last
        time.sleep(0.2)
    return last


class Check:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def ok(self, cond: bool, label: str, detail: str = "") -> bool:
        if cond:
            self.passed += 1
            return True
        self.failed += 1
        print(f"[serve-tp2-e2e] FAIL: {label} {detail}", file=sys.stderr, flush=True)
        return False


def run_single_card_reference(args, checks: Check, expected_completions_text: str | None) -> None:
    """单卡（空 topology）配对检验：同一 /v1/completions prompt 的输出应与 TP2 逐字节一致。"""
    first_dev = args.cuda_visible.split(",")[0].strip() or "0"
    port = free_port()
    log_path = args.log + ".singlecard"
    log_file = open(log_path, "wb")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = first_dev
    cmd = [
        args.serve_bin,
        "--gguf",
        args.bundle,
        "--model-id",
        args.model_id,
        "--port",
        str(port),
        "--bind",
        "127.0.0.1",
    ]
    log(f"single-card reference: CUDA_VISIBLE_DEVICES={first_dev} {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, close_fds=True)
    children: list[int] = []
    try:
        deadline = time.time() + args.startup_timeout
        healthy = False
        last_err = ""
        while time.time() < deadline:
            if proc.poll() is not None:
                last_err = f"single-card exited early rc={proc.returncode}"
                break
            try:
                status, _ = http_request(port, "GET", "/health", timeout=5.0)
                if status == 200:
                    healthy = True
                    break
                last_err = f"health status={status}"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            time.sleep(0.25)
        checks.ok(healthy, "single-card reaches /health 200", last_err)
        if not healthy:
            return
        children = pgrep_children(proc.pid)
        checks.ok(len(children) == 0, "single-card spawns no worker children", str(children))
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            slog = f.read()
        checks.ok("topology=gpu-model" in slog, "single-card startup log topology=gpu-model")
        t0 = time.time()
        status, raw = http_request(
            port,
            "POST",
            "/v1/completions",
            {
                "model": args.model_id,
                "prompt": args.completions_prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            },
        )
        ms = (time.time() - t0) * 1000.0
        checks.ok(status == 200, "single-card /v1/completions status 200", f"got {status}: {raw[:300]}")
        if status == 200:
            comp = json.loads(raw)
            choices = comp.get("choices") or []
            text = choices[0].get("text") if choices else None
            log(f"single-card completions: ms={ms:.1f} text={text!r} usage={comp.get('usage')}")
            if expected_completions_text is not None:
                checks.ok(
                    text == expected_completions_text,
                    "TP2 HTTP output matches single-card output",
                    f"tp2={expected_completions_text!r} single={text!r}",
                )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        children = children or pgrep_children(proc.pid)
        for p in children:
            if pid_alive(p):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
        log_file.close()
    if not args.skip_gpu_check:
        gpu_after = wait_gpus_zero(timeout_s=10.0)
        log(f"gpu after single-card = {gpu_after}")
        checks.ok(
            gpu_after is None or all(v == 0 for v in gpu_after),
            "GPU memory returns to 0 MiB after single-card",
            str(gpu_after),
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--serve-bin",
        default=os.environ.get("PT10_SERVE_BIN", "build/src/serve/aerinfer-serve"),
    )
    ap.add_argument("--bundle", default=os.environ.get("PT10_BUNDLE", DEFAULT_BUNDLE))
    ap.add_argument("--topology", default="tp2")
    ap.add_argument("--expect-topology", default="tp2")
    ap.add_argument("--expect-devices", type=int, default=2)
    ap.add_argument("--model-id", default="tp10-real")
    ap.add_argument("--cuda-visible", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    ap.add_argument("--completions-prompt", default=os.environ.get("PT10_HTTP_PROMPT", "hi"))
    ap.add_argument("--expect-completions-text", default=os.environ.get("PT10_HTTP_EXPECT_TEXT", ""))
    ap.add_argument("--log", default="logs/m5-serve-tp2-e2e.server.log")
    ap.add_argument("--startup-timeout", type=float, default=180.0)
    ap.add_argument("--skip-gpu-check", action="store_true")
    ap.add_argument(
        "--compare-single-card",
        action="store_true",
        help="TP2 清理后再启动单卡 aerinfer-serve，用同一 prompt 配对比较输出文本",
    )
    args = ap.parse_args()

    checks = Check()
    if not os.path.exists(args.serve_bin):
        print(f"[serve-tp2-e2e] serve binary not found: {args.serve_bin}", file=sys.stderr)
        return 1
    if not os.path.exists(args.bundle):
        print(f"[serve-tp2-e2e] bundle not found: {args.bundle}", file=sys.stderr)
        return 1

    gpu_before = gpu_used_mib() if not args.skip_gpu_check else None
    log(f"gpu before = {gpu_before}")
    if not args.skip_gpu_check and gpu_before is not None and any(v != 0 for v in gpu_before):
        log("GPU not idle before test; pre-existing memory usage present")

    port = free_port()
    os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".", exist_ok=True)
    log_file = open(args.log, "wb")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible
    cmd = [
        args.serve_bin,
        "--gguf",
        args.bundle,
        "--topology",
        args.topology,
        "--model-id",
        args.model_id,
        "--port",
        str(port),
        "--bind",
        "127.0.0.1",
    ]
    log(f"launch: CUDA_VISIBLE_DEVICES={args.cuda_visible} {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
    log(f"server pid={proc.pid} port={port} log={args.log}")

    children: list[int] = []
    try:
        # 1) 等 /health 200
        deadline = time.time() + args.startup_timeout
        healthy = False
        last_err = ""
        while time.time() < deadline:
            if proc.poll() is not None:
                last_err = f"server exited early rc={proc.returncode}"
                break
            try:
                status, body = http_request(port, "GET", "/health", timeout=5.0)
                if status == 200:
                    healthy = True
                    break
                last_err = f"health status={status}"
            except Exception as e:  # noqa: BLE001 - 启动期连接拒绝属正常
                last_err = str(e)
            time.sleep(0.25)
        checks.ok(healthy, "server reaches /health 200", last_err)
        if not healthy:
            return 1

        children = pgrep_children(proc.pid)
        log(f"worker child pids={children}")
        checks.ok(
            len(children) >= args.expect_devices - 1,
            "spawns expected worker children",
            f"children={children} expect>={args.expect_devices - 1}",
        )

        # 2) 启动日志关键字
        with open(args.log, "r", encoding="utf-8", errors="replace") as f:
            startup_log = f.read()
        checks.ok(
            f"topology={args.topology}" in startup_log,
            "startup log reports topology",
            f"want topology={args.topology}",
        )
        checks.ok(
            f"devices={args.expect_devices}" in startup_log,
            "startup log reports devices count",
            f"want devices={args.expect_devices}",
        )
        checks.ok("real-engine" in startup_log, "startup log real-engine marker")

        # 3) /health 与 /v1/models
        status, raw = http_request(port, "GET", "/health")
        checks.ok(status == 200, "GET /health status 200", f"got {status}")
        health = json.loads(raw)
        checks.ok(health.get("status") == "ok", "/health status=ok", raw)
        checks.ok(args.model_id in (health.get("models") or []), "/health lists model")

        status, raw = http_request(port, "GET", "/v1/models")
        checks.ok(status == 200, "GET /v1/models status 200", f"got {status}")
        models = json.loads(raw)
        ids = [m.get("id") for m in models.get("data", [])]
        checks.ok(args.model_id in ids, "/v1/models lists model", str(ids))

        # 4) round1: /v1/completions（raw prompt，贪心 1 token）
        t0 = time.time()
        status, raw = http_request(
            port,
            "POST",
            "/v1/completions",
            {
                "model": args.model_id,
                "prompt": args.completions_prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            },
        )
        round1_ms = (time.time() - t0) * 1000.0
        checks.ok(status == 200, "round1 /v1/completions status 200", f"got {status}: {raw[:300]}")
        comp = json.loads(raw)
        choices = comp.get("choices") or []
        text1 = choices[0].get("text") if choices else None
        usage1 = comp.get("usage") or {}
        log(
            f"round1 completions: status={status} ms={round1_ms:.1f} text={text1!r} "
            f"model={comp.get('model')!r} usage={usage1} finish={choices[0].get('finish_reason') if choices else None}"
        )
        checks.ok(comp.get("object") == "text_completion", "round1 object=text_completion")
        checks.ok(isinstance(text1, str) and len(text1) > 0, "round1 non-empty text", repr(text1))
        checks.ok(usage1.get("prompt_tokens", 0) >= 1, "round1 prompt_tokens >= 1", str(usage1))
        checks.ok(usage1.get("completion_tokens", 0) == 1, "round1 completion_tokens == 1", str(usage1))
        checks.ok(
            usage1.get("total_tokens") == usage1.get("prompt_tokens", 0) + 1,
            "round1 total_tokens = prompt + completion",
            str(usage1),
        )
        if choices:
            checks.ok(
                choices[0].get("finish_reason") in ("length", "stop"),
                "round1 finish_reason valid",
                str(choices[0].get("finish_reason")),
            )
        if args.expect_completions_text:
            checks.ok(
                text1 == args.expect_completions_text,
                "round1 text matches golden expectation",
                f"got={text1!r} want={args.expect_completions_text!r}",
            )

        # 5) round2: /v1/chat/completions（多轮 messages）
        t0 = time.time()
        status, raw = http_request(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": args.model_id,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "again"},
                ],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            },
        )
        round2_ms = (time.time() - t0) * 1000.0
        checks.ok(status == 200, "round2 /v1/chat/completions status 200", f"got {status}: {raw[:300]}")
        chat = json.loads(raw)
        cchoices = chat.get("choices") or []
        msg = cchoices[0].get("message") if cchoices else {}
        text2 = msg.get("content") if isinstance(msg, dict) else None
        usage2 = chat.get("usage") or {}
        log(
            f"round2 chat: status={status} ms={round2_ms:.1f} text={text2!r} "
            f"model={chat.get('model')!r} usage={usage2} finish={cchoices[0].get('finish_reason') if cchoices else None}"
        )
        checks.ok(chat.get("object") == "chat.completion", "round2 object=chat.completion")
        checks.ok(isinstance(msg, dict) and msg.get("role") == "assistant", "round2 message role=assistant")
        checks.ok(isinstance(text2, str) and len(text2) > 0, "round2 non-empty text", repr(text2))
        checks.ok(usage2.get("prompt_tokens", 0) >= 1, "round2 prompt_tokens >= 1", str(usage2))
        checks.ok(usage2.get("completion_tokens", 0) == 1, "round2 completion_tokens == 1", str(usage2))
        if cchoices:
            checks.ok(
                cchoices[0].get("finish_reason") in ("length", "stop"),
                "round2 finish_reason valid",
                str(cchoices[0].get("finish_reason")),
            )
        # 多轮模板 prompt 应比单条 user 的 prompt 更长；这里只能与 round1 的 prompt_tokens 比较
        # （不同模板但都包含两条以上文本，至少 2 token）。
        checks.ok(usage2.get("prompt_tokens", 0) >= 2, "round2 multi-turn prompt_tokens >= 2", str(usage2))

        # 6) /health 请求计数 >= 2
        status, raw = http_request(port, "GET", "/health")
        checks.ok(status == 200, "GET /health after requests status 200", f"got {status}")
        health2 = json.loads(raw)
        checks.ok(health2.get("requests", 0) >= 2, "/health requests >= 2", raw)
        checks.ok(health2.get("errors", 0) == 0, "/health errors == 0", raw)
        log(f"health after rounds: {health2}")

        # 7) SIGTERM 清理
        children = pgrep_children(proc.pid) or children
        log(f"terminating server pid={proc.pid} children={children}")
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=10.0)
            log(f"server exited rc={rc}")
            checks.ok(True, "SIGTERM exits server")
        except subprocess.TimeoutExpired:
            checks.ok(False, "SIGTERM exits server within 10s")
            proc.kill()
            proc.wait(timeout=5.0)

        remaining = wait_pids_gone(children, timeout_s=10.0)
        if remaining:
            for p in remaining:
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
            wait_pids_gone(remaining, timeout_s=3.0)
        checks.ok(not remaining, "no worker child processes remain", str(remaining))
        # 额外按 /proc/<pid>/comm 查同名 aerinfer-serve 残留（只报信息，不误判命令行/其它目录）
        leftover = find_procs_by_comm(os.path.basename(args.serve_bin))
        if leftover:
            log(f"note: aerinfer-serve processes still present: {leftover}")
        if not args.skip_gpu_check:
            gpu_after = wait_gpus_zero(timeout_s=10.0)
            log(f"gpu after = {gpu_after}")
            checks.ok(
                gpu_after is None or all(v == 0 for v in gpu_after),
                "GPU memory returns to 0 MiB",
                str(gpu_after),
            )

        # 8) 可选：单卡配对检验（同一 prompt，与 TP2 输出文本逐字节一致）
        if args.compare_single_card:
            run_single_card_reference(args, checks, text1)

        log(f"checks: {checks.passed} passed, {checks.failed} failed")
        return 0 if checks.failed == 0 else 1
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
        for p in children:
            if pid_alive(p):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
        log_file.close()


if __name__ == "__main__":
    sys.exit(main())
