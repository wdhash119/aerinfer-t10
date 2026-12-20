# scripts/

本地 Windows **没有 CUDA 工具链**，编译、CUDA 测试、基准、困惑度全部在远程主机 **WS-DEVGUET**（`192.168.71.50`，用户 `devixtreme`，密钥 `~/.ssh/id_rsa`）上跑。远程操作按 `remote-ssh-ops` skill 的 Paramiko 写法（不要拼裸 `ssh`/`scp`），别名与密钥从 `%APPDATA%\remote-ssh-ops\config.json` 读取。

## 脚本（owner: w-infra）

| 脚本 | 作用 |
|---|---|
| `sync_remote.py` | 打包并上传 `aerinfer-t10/` 源码（排除 `build*`、`.git`、缓存/临时产物），SFTP 原子替换 tgz，同一条 SSH 会话解压到 `/public/src/pt10-<name>`（或 `--remote-dir`），支持 `--dry-run` |
| `remote_build.py` | 单次 SSH 会话完成资源门槛 + (含 nvcc 时)构建锁 + configure + 限并行编译指定 target + 跑自己的 ctest |
| `remote_probe.py` | （w-kernel）跑 `pt10-probe` 并把每内核 GB/s、设备标定、P2P 拓扑落成 JSON 报告 |

## 用法

每个人的远程根目录是 `/public/src/pt10-<name>`（`name` 取 `w-infra` / `w-loader` / `w-kernel` / `w-api` / `w-tp` / `w-model` / `w-kvple` / `w-integrate`；`aerinfer-t10` 映射到 `/public/src/aerinfer-t10`，旧名 `prototype-t10` 仍兼容映射到 `/public/src/prototype-t10`）。

```text
# 1. 同步源码（先 --dry-run 看文件清单）
python scripts/sync_remote.py --name w-infra --dry-run
python scripts/sync_remote.py --name w-infra

# 2. 一条命令 configure + 编译自己的 target + 跑自己的 ctest
python scripts/remote_build.py --name w-infra \
  --target pt10_test_arch --target pt10_test_gate_headers \
  --target pt10_test_gate_headers_nvcc \
  --ctest-regex "arch_profile|gate_headers" --cuda yes --lock-name w-infra

# 纯主机侧目标（不抢锁，-j 8）
python scripts/remote_build.py --name w-infra --target pt10_test_arch \
  --ctest-regex "arch_profile" --cuda no
```

`remote_build.py` 内置的纪律（docs/CONTRACTS.md 二·三）：

1. 编译前 `free -g` 查 available，**< 10 GiB 不编译**，sleep 60 重试，连续 3 轮不足以退出码 3 失败。
2. `--cuda yes` 或 `--cuda auto` 判定含 nvcc 的目标（名字含 kernel/tensor/cuda/nvcc）时，用
   `/public/src/pt10-build.lock` 互斥（`mkdir` 原子锁，>20 分钟陈旧锁可抢占，trap 在退出时释放），
   并行度自动降到 `-j 4`；纯主机侧用 `-j 8`。
3. configure 固定 `-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON`。
4. 只编译 `--target` 列出的目标，ctest 只跑 `--ctest-regex` 匹配的用例（不跑全量 ctest）。
5. SSH 连接 banner 失败按 20/40/60 s 退避重试（`--connect-retries 3`）。
6. 想先看将要执行的远程脚本：加 `--dry-run`。
7. **增量构建的 ABI 兜底（看板 M-68）**：见下一节。

## 增量构建与 mtime 纪律（必读）

症状：明明只改了一个公共头，ctest 却给出风马牛不相及的失败，甚至 SIGSEGV / Max RSS 24.5 GiB /
OOM-kill。看板 M-68 已定位：**不是源码错，是增量构建混链了旧/新结构布局**——sync 把本地 mtime
原样带到远程，ninja 于是判定旧 `.o` 比新头还新，只重建个别 TU，新旧 `Profile` 布局被链进同一个
可执行文件。两条命令都已修：

- `sync_remote.py`：**不把本地 mtime 上传**。打包时把所有文件/目录条目的 mtime 统一成打包时刻
  （`build_tarball()` 里的 `info.mtime`），解包用 `tar xzf … --strip-components=1 -m`（`-m/--touch`，
  落盘时间取解压时刻）。后果：每次 sync 后 ninja 会重编该 build 目录里的**全部** TU（故意保守）。
- `remote_build.py`：再加一道内容签名门。把 `include/**` 与 `src/**` 的 `*.hpp/*.h/*.cuh/*.inl`
  聚合成一个 sha256 签名，存在 `<build>/.pt10-header-sig`：
  - 签名与上次**成功**构建不同，或 build 目录里没有签名文件（首次/手动 `rm -rf` 后）→
    `rm -rf build` 后完整重编，日志打印「公共头变更必须 rm -rf build 后重编（M-68）」；
  - configure/build 失败 → 自动 `rm -rf build` 重编一次（假失败不阻断）；
  - ctest 非 0 且输出含 `Killed|SIGSEGV|Segmentation fault|Subprocess killed|out of memory|Cannot
    allocate|bad_alloc|OOM` → 自动 `rm -rf build` 重编重跑一次；普通断言失败**不**重试，直接报 rc。
- 开关：`--clean-first` 无条件清 build；`--no-auto-clean` 关掉签名门与自动重编（仅调试用，
  用它得到的“通过”在旧 build 目录上**不作准**）。

因此：**验收报告一律以 clean build 为准**。任何在旧 build 目录上跑出的 3/3 Passed 都不能单独作数
（verifier-contract M-74 就是这么判的）。

## 测试标签约定

- `tests/arch`：`arch_profile`（离线，用合成 `MetadataSource`，不依赖真实 GGUF / CUDA）。
- `tests/gate`：`gate_headers`（主机 g++ 必跑，label `gate;host`）；
  `gate_headers_nvcc`（nvcc `-arch=sm_75` 编译同一份头，label `gate;cuda`，资源紧张时用
  `ctest -LE cuda` 跳过）。
