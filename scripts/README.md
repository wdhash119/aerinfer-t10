# scripts/

本地 Windows **没有 CUDA 工具链**，编译、CUDA 测试、基准、困惑度全部在远程主机 **WS-DEVGUET**（`192.168.71.50`，用户 `devixtreme`，密钥 `~/.ssh/id_rsa`）上跑，源码目录 `/public/src/prototype-t10`。

远程操作按 `remote-ssh-ops` skill 的 Paramiko 写法（不要拼裸 `ssh`/`scp`），并把别名从 `%APPDATA%\remote-ssh-ops\config.json` 读取。

## 标准构建与测试门

同步的只是 `prototype-t10/` 这棵小树（不要把 `ninfer-t10/build*` 带过去，远程约 52 GB）：

```text
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

任何任务标记完成之前必须这三步全绿。

## 需要的脚本（owner: w-infra）

| 脚本 | 作用 |
|---|---|
| `sync_remote.py` | 只上传 `prototype-t10/` 源码（排除 `build/`），原子写、可 dry-run |
| `remote_build.py` | 流式执行 configure/build/ctest，超时与 UTF-8 解码按 skill 约定 |
| `remote_probe.py` | 跑 `pt10-probe` 并把每内核 GB/s、设备标定、P2P 拓扑落成 JSON 报告 |
