# third_party

只允许两个 MIT 单头库（docs/CONTRACTS.md 约定），不引入 ggml / llama.cpp / NCCL。

| 文件 | 上游 | 版本 | 许可证 | 来源 |
|---|---|---|---|---|
| `httplib.h` | yhirose/cpp-httplib | 0.67.0（`CPPHTTPLIB_VERSION`） | MIT（`LICENSE.httplib`） | 复制自 `ninfer-t10/third_party/cpp-httplib/`（2026-12-17） |
| `json.hpp` | nlohmann/json | 3.12.0（`NLOHMANN_JSON_VERSION_*`） | MIT（`LICENSE.json`） | 复制自 `ninfer-t10/third_party/nlohmann/`（2026-12-17，amalgamated 单头） |

用法：`#include "httplib.h"` / `#include "json.hpp"`（`pt10_thirdparty` INTERFACE 目标已把本目录加进 include path）。
升级时整文件替换并更新本表的版本号与日期。