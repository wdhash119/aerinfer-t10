# aerinfer-serve API 参考

本文描述 `src/server/`（`pt10_server`）与 `src/serve/`（`aerinfer-serve`）提供的 HTTP 接口、参数支持矩阵、降级行为、错误码，以及分词器与 chat template 的来源。权威类型定义见 `include/pt10/api.hpp` 与 `include/pt10/tokenizer.hpp`。

## 一、启动与路由

`aerinfer-serve` 是 HTTP/SSE 推理前端，支持两条引擎路径：

- **真实 Engine**：传 `--gguf <bundle>` 且**不加** `--mock-model` 时，
  `aerinfer-serve` 调 `Engine::create`（`pt10_engine`）打开真实 Qwen4-35B-A3B bundle（`.gguf-bundle` manifest /
  含分片的目录 / 单个 `.gguf`），同时加载真实分词器并注册真实引擎；`--gguf` 既是模型路径也是分词器来源。
  前向由环境变量 `PT10_ENGINE_BACKEND=cpu|gpu|auto` 选择（大小写不敏感，未设/空/未知值 = `auto`：
  构建里编入 GPU 整模前向 `src/model/gpu_model.cu` 就用 GPU（`info().topology=="gpu-model"`），
  否则退回 CPU 参考（`"cpu-reference"`）；显式 `gpu` 但未编入 GPU 前向时 `create` 抛 `Unsupported`）。
  **多 rank TP（M4-4）**：`--topology SPEC` 显式传入 `TopologyHandle::spec`（`tp2` / `tp4`，
  `pp` 必须为 1；空 = 现有单进程单卡路径不变）。非空时 `Engine::create` 在任何 CUDA 初始化前
  fork N-1 个 worker rank，rank0 本进程起 HTTP 并经控制帧驱动 worker，共同进入
  `gpu_forward_hc_tp`；`pp != 1`、非 tp2/tp4、合成路径或显式 `PT10_ENGINE_BACKEND=cpu` 抛
  `Unsupported`，可见设备不足/语法错抛 `InvalidArgument`。`--mock-model` 与 `--topology` 互斥
  （退出码 2）。用法与协议细节见 `docs/ENGINE_TP.md`。
- **MockEngine**（`--mock-model`，或既不给 `--gguf` 也不给 `--mock-model`）：降级/回归路径，按
  `--mock-pieces` 输出固定片段；此时 `--gguf` **只**替换分词器（GGUF metadata 的 BPE + chat template）。
  没有 `--gguf` 时用内置字节分词器（每字节一个 token、ChatML 风格模板），仅用于 `--mock-model` 联调。

性能口径（M2 正确性优先基线，来源 `D:\workspace\ninfer\.context\pt10-2026-12\handoff-m3.md`；
本文档整理时未重测）：单卡 GPU 40 层 3-token（prompt `{1,2,3}`）墙钟 **144.3 s**、GPU 峰值 2077 MiB，
对照 M2-1 golden top-10 10/10、`max|Δlogit|≈0.005`；单卡 HTTP 端到端 1 token（输出 `" greetings"`）
prefill 180.7 s。该前向是「逐算子 H2D/sync/D2H + 每层全量 F32 解码」的朴素实现，M3 正在重构，
上述数字不是性能目标值。

```bash
# 1) 真实 Engine（--gguf 指向 bundle manifest / 目录 / 单个 .gguf；不加 --mock-model）
PT10_ENGINE_BACKEND=gpu ./build/src/serve/aerinfer-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --model-id aerinfer --port 8080

# 1b) 真实 Engine 多 rank TP（tp2 / tp4；需要对应可见 GPU，独占运行）
CUDA_VISIBLE_DEVICES=0,1,2,3 ./build/src/serve/aerinfer-serve \
    --gguf /path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle \
    --topology tp4 --max-concurrency 4 --model-id aerinfer --port 8080

# 2) MockEngine（无鉴权，随机端口）
./build/src/serve/aerinfer-serve --mock-model --model-id mock-model \
    --mock-pieces Hello,' world' --port 8080

# 3) MockEngine + 真实分词器（GGUF metadata 的 BPE + chat template；需要链接 pt10_gguf）
./build/src/serve/aerinfer-serve --mock-model --gguf /path/to/model.gguf \
    --model-id qwen4 --port 8080 --api-key secret
```

| 路由 | 方法 | 族 | 说明 |
|---|---|---|---|
| `/health` | GET | 通用 | 状态、计数（requests/sse_streams/errors/cancelled）、已注册模型名 |
| `/v1/models` | GET | OpenAI | 模型列表 `{object:"list", data:[{id,object:"model",owned_by:"pt10"}]}` |
| `/v1/chat/completions` | POST | OpenAI | 对话补全（非流式 / SSE） |
| `/v1/completions` | POST | OpenAI | 文本补全（非流式 / SSE） |
| `/v1/messages` | POST | Anthropic | Messages 补全（非流式 / SSE） |
| `/v1/messages/count_tokens` | POST | Anthropic | 用当前分词器统计 chat template 渲染后的 token 数 |

鉴权：`ServerConfig::api_keys` 为空时不校验；否则读取 `Authorization: Bearer <key>`（也接受裸值）或 `x-api-key: <key>`。鉴权只挂在 POST 路由上：两个只读 GET 路由 `/health` 与 `/v1/models` 在鉴权检查之前返回，未带 key 或带错 key 都是 200（实测 2026-12-17：`/v1/models` 无 key / 错 key 均 200，`/v1/chat/completions` 无 key / 错 key 均 401）。Anthropic 路由在 `require_anthropic_version=true`（默认）时要求 `anthropic-version` 头，缺失返回 400。

## 二、curl 示例

### OpenAI chat（非流式）

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer secret' \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

返回标准 `chat.completion` 对象，含 `choices[0].message{role,content}`、`finish_reason` 与 `usage{prompt_tokens,completion_tokens,total_tokens}`。

### OpenAI chat（流式）

```bash
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer secret' \
  -d '{"model":"mock-model","stream":true,"stream_options":{"include_usage":true},
       "messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

事件序列（每条仅 `data:` 行，无 `event:` 名）：

1. 首个 chunk：`choices[0].delta = {"role":"assistant","content":""}`；
2. 每个增量 chunk：`choices[0].delta = {"content":"<piece>"}`；
3. 终止 chunk：`choices[0].delta = {}`，`finish_reason` 非空；若 `stream_options.include_usage=true`，该 chunk 额外带 `usage`；
4. `data: [DONE]`。

`/v1/completions` 流式使用 `object:"text_completion"`，增量在 `choices[0].text`，id 前缀 `cmpl-`，同样以 `[DONE]` 结束。

### Anthropic messages（非流式）

```bash
curl -s http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: secret' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"mock-model","max_tokens":16,"system":"You are helpful.",
       "messages":[{"role":"user","content":"hi"}]}'
```

返回 `type:"message"`、`id:"msg-..."`、`content:[{type:"text",text}]`、`stop_reason`（`end_turn` / `max_tokens`）、`usage{input_tokens,output_tokens}`。

### Anthropic messages（流式）

```bash
curl -sN http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: secret' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"mock-model","max_tokens":16,"stream":true,
       "messages":[{"role":"user","content":"hi"}]}'
```

严格事件序列（每个事件 `event: <name>` 且 JSON 内 `type` 等于事件名）：

`message_start` → `ping` → `content_block_start`（`content_block:{type:"text",text:""}`）→ `content_block_delta`（0..N 次，`delta:{type:"text_delta",text}`）→ `content_block_stop` → `message_delta`（`delta:{stop_reason,stop_sequence:null}` + `usage:{output_tokens}`）→ `message_stop`。

流空闲超过 15 秒时插入 SSE 注释心跳（`ServerConfig::sse_heartbeat_comment`，默认 `: keepalive`）。
间隔本身不在冻结头的 `ServerConfig` 里，15 秒是服务端默认值；需要非默认间隔时走具体类
`HttpServer::set_sse_heartbeat_interval_seconds(int)`（`<=0` 关闭心跳，默认 15）。服务端测试用它注入
短间隔跑慢流用例（`pt10_test_server`），而「15 秒默认间隔 + 16 秒空闲 → 恰好 1 条 keepalive」
的完整复刻只在 `PT10_SERVER_SLOW_SSE=1` 时跑，以免拖慢常规 ctest。

### count_tokens

```bash
curl -s http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: secret' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"mock-model","system":"You are helpful.",
       "messages":[{"role":"user","content":"hi"}]}'
# {"input_tokens": N}
```

### 错误体

两族错误形状不兼容，按路由族分别返回：

```json
// OpenAI 族
{"error":{"message":"...","type":"not_found_error","code":null,"param":null}}
// Anthropic 族
{"type":"error","error":{"type":"not_found_error","message":"..."}}
```

## 三、参数支持矩阵

| 参数 | OpenAI chat | OpenAI completions | Anthropic messages | 行为 / 备注 |
|---|---|---|---|---|
| `model` | 必填 | 必填 | 必填 | 必须已注册，否则 404 `not_found_error` |
| `messages` | 必填 | — | 必填 | content 可为字符串或 `[{type:"text",text}]` 数组；非 text 块忽略 |
| `prompt` | — | 必填（字符串或字符串数组拼接） | — | 逐字作为原始 prompt，不套 chat template |
| `system` | — | — | 可选（字符串或 text block 数组） | 归一化为最前面的 system 消息 |
| `max_tokens` / `max_completion_tokens` | 可选，默认 1024 | `max_tokens` 可选，默认 1024 | `max_tokens` **必填** | `0` 或超 `max_max_tokens`（若配置）→ 400 |
| `stream` | 支持 | 支持 | 支持 | 见第二节事件序列 |
| `stream_options.include_usage` | 支持 | 不生效 | — | 终止 chunk 带 `usage` |
| `stop`（OpenAI）/ `stop_sequences`（Anthropic） | 支持字符串/数组 | 同左 | 仅数组/字符串 | 引擎按序列截断；流式不可回收已发片段（见降级） |
| `temperature` | 支持 | 支持 | 支持 | 透传 `SamplingParams`；`<=0` 为 greedy |
| `top_p` | 支持 | 支持 | 支持 | 透传 |
| `top_k` | 支持 | — | 支持 | 透传 |
| `frequency_penalty` | 支持 | — | — | 透传（v0 Mock 忽略；真实引擎按域使用） |
| `presence_penalty` | 支持 | — | — | 透传 |
| `repetition_penalty` | 支持 | — | 支持 | 透传 |
| `seed` | 支持 | 支持 | — | 透传 |
| `n` | 仅 `1` | — | — | `n != 1` → 400 |
| `logprobs` | 忽略（返回 `null`） | 忽略 | — | v1 |
| `tools` / `tool_choice` | 不支持 | — | 不支持 | 模板支持 tools 变量，但 HTTP 层 v0 不解析；见降级 |
| `reasoning_effort` / `enable_thinking` | 不支持 | — | 不支持 | 模板接受这些变量，v0 HTTP 层不注入 |
| `anthropic-version` 头 | — | — | 默认必填 | `--no-anthropic-version` 可关闭 |

## 四、不支持项与降级行为

1. **`n > 1`**：返回 400 `invalid_request_error`（v0 单候选）。
2. **工具调用**：不做 tool call 解析或执行；`messages` 里的 `tool`/`tool_calls` 字段不会注入 chat template 上下文，模板渲染时按普通消息处理。
3. **多模态**：image/video/audio 内容块在 DTO 解析阶段被忽略，只保留 text 部分；v0 无视觉/音频输入。
4. **logprobs**：字段占位为 `null`。
5. **流式 stop 截断**：引擎在命中 stop 序列后会截掉输出尾部，但已经发出的 SSE 增量无法收回；客户端需按 `finish_reason:"stop"` 自行截断已累计文本（与非流式响应保持一致应以最终累计为准）。
6. **取消语义**：客户端断开连接后，SSE 写失败置 `cancel_flag`，引擎停止生成并计入 `stats.cancelled`。OpenAI 流式中 `cancelled` 降级为 `finish_reason:"stop"`（该族无 cancelled）；Anthropic 非流式 `stop_reason` 仅 `end_turn`/`max_tokens`。
7. **finish_reason 映射**：引擎 `eos` → `stop`（OpenAI）/ `end_turn`（Anthropic）；`length` → `length` / `max_tokens`；`stop` → `stop` / `end_turn`（`stop_sequence` 暂不回报具体串）。
8. **请求体传输**：仅按 `Content-Length` 读取；`Transfer-Encoding: chunked` 未解码（curl `-d` 正常）。`Expect: 100-continue` 已支持。请求体超过 `max_body_bytes`（默认 32 MiB）→ 413。
9. **并发**：`ModelRegistry::lease` 按 `Engine::Info::max_concurrency` 限流，默认单实例串行；排队超过 30 秒返回 503（OpenAI `server_error` / Anthropic `overloaded_error`）。
10. **Jinja 模板子集**：只实现目标模型模板实际用到的构造（见第六节）；不支持的模板构造不会静默假装成功，而会收集到 `Tokenizer::Status::unsupported_template_constructs`，调用方需检查 `status()`。
11. **连接与会话**：每个 HTTP/1.1 连接只处理一个请求，响应固定带 `Connection: close`（未实现 keep-alive）。服务端不缓存会话状态：多轮会话由客户端每轮带完整 `messages` 历史重新请求；引擎在每次 `generate` 入口 reset 前向状态（`position` 归零、KV/GDN 状态清零），同一历史重复请求得到相同结果。

## 五、错误码表

| HTTP | type（OpenAI / Anthropic） | 触发条件 |
|---|---|---|
| 400 | `invalid_request_error` | JSON 解析失败、缺必填字段、`model` 缺失、`max_tokens<=0`、`n!=1`、缺 `anthropic-version`、`messages`/`content` 形状错误、`stop` 类型错误 |
| 401 | `authentication_error` | 已配置 `api_keys` 但请求未带或带错 key |
| 404 | `not_found_error` | 未知模型（消息含已注册模型列表）、未知路由、方法不匹配 |
| 413 | `invalid_request_error` | 请求体超过 `max_body_bytes` |
| 500 | `server_error` / `api_error` | 引擎内部错误、Io/Numerics/Contract 等 `Error` 映射、未注入 tokenizer |
| 503 | `server_error` / `overloaded_error` | 并发租约超时（Capacity）或并行域错误（Parallel） |

`Error` 映射规则（`api::map_error`）：`InvalidArgument`→400，`Unsupported`→400（OpenAI `code:"unsupported"`），`Capacity`/`Parallel`→503，其余→500。

## 六、分词器与 chat template

- **来源**：真实模型的 vocab、merges 与 `tokenizer.chat_template` 都取自 GGUF metadata（`GgufFile::vocab()`），由 `Tokenizer::from_gguf()` 构造 `BpeTokenizer`。v0 的目标模型 Qwen4-35B-A3B 实测 vocab 248,320、merges 247,587、模板 11,670 字节。
- **模板副本**：完整 Qwen4 模板固定在 `tests/tokenizer/qwen4_chat_template.jinja`（与 `ninfer-t10/tests/fixtures/qwen4/chat_template.jinja` 一致），`pt10_test_tokenizer` 会用它离线验证渲染与 `status()`，不依赖远程 GGUF。文件首部有一个 `{#- … -#}` 来源/校验/许可注释块（看板 M-82 口径）：来源是上述 GGUF 的 `tokenizer.chat_template` 键，校验 md5 `658d7d9733f04b5e8fb1a75bf69bbeab` / 11670 字节（= 注释块之外那段原始字节的 md5 与长度，与真实 GGUF 逐字节一致），许可标注为“待确认”。该注释块两端都带空白控制，`apply_chat_template` 的渲染结果与不加注释块时逐字节相同，不影响本节其他数字。
- **Jinja 子集**（`src/tokenizer/jinja_mini.cpp`）：`{{ }}` / `{% %}` / `{# #}` 与 `-` 空白控制；`if/elif/else/endif`、`for`（含解包、`loop.index0`/`index`/`first`/`last`）、`set`（含 `ns.attr =`）、`namespace()`、`macro`、`generation` 块；表达式（属性/下标/调用、`+ - ~ * / %`、比较、`in` / `not in`、`and/or/not`、三元、列表/字典/元组）；`is` 测试（string/boolean/number/mapping/iterable/none/undefined/sequence）；过滤器 `default(d[,true])`、`trim`、`tojson`、`items`、`sort(attribute=)`、`string`、`join`、`length`；内置 `raise_exception`；方法 `.get(k[,default])`、`.items()`、`.keys()`。
- **不支持构造的暴露**：解析期遇到未知语句/过滤器/测试名会记入 `status().unsupported_template_constructs`（如 `stmt:include`、`filter:batch`、`test:...`）；`status()` 会触发模板编译并把求值阶段新发现的项一起返回。
- **编码/解码语义**：GPT-2 正则子集预分词 + merges 合并（整词查表失败时最长前缀递归）+ 256 个 GPT-2 byte-to-unicode 单字节兜底；CONTROL 特殊 token 在 `parse_special` 下最长匹配切出，`decode` 默认跳过、`keep_special=true` 保留；`decode_incremental` 用 `carry` 保存跨 token 的不完整 UTF-8 字节，保证流式首字节不丢、不提前吐出半个字符。
- **chat template 上下文**：v0 只传 `messages`（`role`/`content`）与 `add_generation_prompt`；`tools`、`reasoning_effort` 等变量不注入，模板中的 `default()` 路径生效（例如 Qwen4 模板默认 `effort = "high"`，并输出 `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n` 前缀）。
- **Add BOS**：由 `VocabMeta::add_bos_token` 决定；Qwen4 为 false。

## 七、bundle 形态与模型注册

HTTP 层只通过 `ModelRegistry`（别名 → `Engine`）工作，不直接解析 GGUF/bundle。GGUF 直读与 bundle 形态（单文件、`-of-` 分片目录、普通 gguf 目录、`.gguf-bundle` manifest JSON）由 T-2（`docs/BUNDLE-QWEN4.md`）负责。`pt10-serve` 的 `--gguf` 有两个角色：

- **模型路径 + 分词器来源**（不带 `--mock-model`）：`Engine::create` 识别 `.gguf` / `.gguf-bundle` / 目录，走 `engine::create_real_engine`（`src/engine/real_engine.hpp`）：`GgufWeightTable` 按需解码权重，前向按 `PT10_ENGINE_BACKEND` 选 GPU 整模（`gpu_forward_hc`）或 CPU 参考（`CpuReferenceModel`）。成功时启动日志打印 `engine: real bundle ... (kind=..., vocab=..., context=..., topology=..., devices=..., model=...)`。
- **只做分词器来源**（带 `--mock-model`）：`GgufFile::open` → `Tokenizer::from_gguf`，引擎仍为 `MockEngine`。

多 rank TP（M4-4）：`pt10-serve --topology tp2|tp4` 或 `Engine::create(cfg, TopologyHandle{"tp2"}, tok)`
会 fork N-1 个 worker rank 子进程并在 rank0 起 HTTP；`info().topology` 为 `parallel::to_string(topo)`
（如 `"tp2"`），`info().devices` 填该拓扑各 rank 的设备信息（单卡路径仍为空），
`Usage.tp_exchange_bytes` / `RequestTelemetry.tp_exchange_bytes` 为本次 `generate` 期间 rank0
的集合通信字节数。限制：仅 `tp2`/`tp4` 且 `pp==1`（`2tp2pp` 抛 `Unsupported`）；仅真实 bundle +
GPU 前向；`--mock-model` 不支持；`max_concurrency=1` 为预期用法；逐请求取消/采样仍在 rank0。
协议、进程清理与边界见 `docs/ENGINE_TP.md`。`HttpServer::create` 的同一个 `ModelRegistry`
可注册多个别名。

**Engine TP 补全（M5-2 / T-17，2026-12-18；引用 `m5-engine-report.md` / `m5-verifier-engine.md`）**：
- `Usage.peak_device_bytes` / `RequestTelemetry.peak_device_bytes`（M5-2）：单卡为 rank0 本地设备
  `used=total-free` 的 10 ms 采样峰值；多 rank TP 为 rank0 本地峰值 + 各 worker 最近一次 OK 帧上报的
  本地峰值之和（各卡峰值未必同时刻，上界口径）；CPU 参考/合成/`dry_run` 为 0。口径与边界见
  `docs/ENGINE_TP.md` §4。
- 真实 TP4 Engine e2e（各自独占四卡；独立验收值 / 自报）：32/0 rc=0；`topology=tp4 devices=4`；
  `kv_tokens=3`、`kv_bytes=65,986,560`、`tp_exchange_bytes=4,505,088`（=153×3×8192 + 3×62,080×4 精确公式）、
  `peak_device_bytes=1,996,226,560`（≈1903.75 MiB；自报 2,000,420,864）；输出 `EF BC 9A` 与 golden
  top-1=4960 一致；generate wall ≈1.08–1.10 s，外层 elapsed 3.60–3.79 s，前后四卡 0 MiB。
- HTTP/TP2 e2e（`tests/engine/serve_tp2_e2e.py --compare-single-card`）：37/0 rc=0；`topology=tp2 devices=2`、
  1 个 worker；round1 `/v1/completions` prompt `hi` → 200 `'内容'`（约 0.69 s）；round2 多轮
  `/v1/chat/completions` → 200 `'-'`（prompt_tokens=37，约 5.43 s）；`/health` requests=2/errors=0；
  SIGTERM 后 worker 10 s 内回收、四卡 0 MiB；单卡配对 `topology=gpu-model` 同 prompt `'内容'` 逐字节一致。
  HTTP JSON 只返回 token usage，不暴露 `peak_device_bytes`/`tp_exchange_bytes`（Engine API 字段）。
- 鲁棒性补全（M5-2）：OK 帧扩展 12 B（`position u32 + peak u64`）兼容旧 4 B；worker step 前/后
  `waitpid(WNOHANG)` 健康检查与 EOF/ERR 错误 detail（exit code/signal）；未设 `CUDA_VISIBLE_DEVICES`
  时 `/dev/nvidiaN` fork 前设备数预检（`PT10_ENGINE_DEV_DIR` 仅测试覆盖）；`ReferenceEngine::generate`
  互斥串行化。仍存边界：worker 在集合通信内部失败仍可能阻塞 rank0；详见 `docs/ENGINE_TP.md` §7。

**PLE opt-in（M4-5 / T-14 + M5-1 / T-16）**：单卡 GPU 前向与多 rank TP（`gpu_forward_hc` /
`gpu_forward_hc_tp`）均支持环境变量 `PT10_GPU_PLE=1`：在 `blk.1` 的 attention HC read 之前注入
PLE（默认关；不设时保持既有 golden 行为，实测默认真权重重复跑 top-10 10/10、top-1=4960）。
TP 路径各 rank replicated 计算同一 PLE（无新增集合通信；TP4 真实 3-token rounds=154、
bytes/rank=4,505,088 不变；各 rank ngram/history 状态一致）。状态跨调用持久
（`GpuModelState::ple` 保存 n-gram context 与 history；`reset()` / `position==0` 重置）；真实
PLE 表 `per_layer_token_embd.weight`（Q8_0 [128,160003584]，20.27 GiB）经 mmap 只取选中行
（每 token 16 行×136 B）解码，不整表 decode。M5-1 起：
- PLE 权重（真实 40.2 MB/层，原 dtype）进入进程级缓存（256 MiB 预算；键=device+权重表+张量
  地址/字节/几何/dtype/内容抽样摘要；调用期间条目固定、设备切换失效）：第二次及之后调用命中，
  `[gpu-ple] ... weight_hits=1 bytes_saved=40.2 MB`；预算不足/无设备时回退当次上传；
- 查表改为层内批量：一次 gather n_tokens×heads 行到进程常驻 pinned/device staging 缓冲，
  一次 async H2D + decode kernel，token 循环消费（去每 token `cudaMalloc`/`memcpy`/`sync`/
  `free`；`[gpu-ple] ... stage_async=... stage_sync=0`）。
限制：CPU 参考（`PT10_ENGINE_BACKEND=cpu`）未接入该开关；合成小表测试可用
`PT10_GPU_PLE_GGUF` 与 `PT10_GPU_PLE_NGRAM_{VOCAB_BASE,DIVISIBLE_BY,SEED}`（仅测试覆盖）。
实测（真实 40 层 prompt `{1,2,3}`，2026-12-18 独占 GPU）：单卡 prefill 1129.1 ms、decode 步
553.1 ms（缓存命中 + staging 优化；T-14 前为 1189.6/605.6 ms）、top-1=96021、logits
min/max/mean=-9.4318/8.3547/-0.51023；TP4 开 PLE wall 1077–1099 ms（独立验收 1082–1102 ms）、top-1=96021、top-10 10/10、
与单卡 PLE logits/hidden max|Δ|=2.236e-04/2.968e-04。细节与参考门容差见 `docs/STATUS.md`
§1.10/§1.11 与 `.context/pt10-2026-12/m5-ple-report.md`。
- **Engine 端 PLE 真实 e2e（M6-1 / T-22，2026-12-18 实测）**：`pt10-serve` / `Engine::create` 单卡与
  TP2/TP4 在 `PT10_GPU_PLE=1` 下生效（须在启动/`Engine::create` 前设置；TP fork 的 worker 继承同一
  env，各 rank replicated、无新增集合通信）。`pt10_test_engine_ple_real`（`PT10_REAL_ENGINE_PLE=1`，
  `PT10_ENGINE_TP_SPEC` 空=单卡、`tp2`/`tp4`=多 rank TP）实测：prompt `{1,2,3}` 贪心 1 token → 输出
  `E9 87 8F`（“量”= `decode_incremental({96021})`，模型层 PLE 基线 top-1=96021），单卡 **23/0**
  （wall 1404.4 ms、`peak_device_bytes=865,009,664`、`kv_bytes=66,001,920`、`tp_exchange_bytes=0`）、
  TP2 **28/0**（wall 1032.2 ms、`tp_exchange_bytes=1,750,016`、`peak_device_bytes=1,331,560,448`、
  `kv_bytes=65,925,120`，统计 `rounds=154`）；默认无 PLE 复跑 `pt10_test_engine_tp_real`（TP2）→
  29/0、golden top-1=4960 输出 `EF BC 9A`（“：”）、wall 1038.4 ms。详见 `docs/STATUS.md` §1.12、
  `docs/ENGINE_TP.md` §6 与 `.context/pt10-2026-12/m6-engine-ple-report.md`。

## 八、测试入口

- `pt10_test_server`（`tests/server/test_server.cpp`）：真 socket 起服务，覆盖 `/health`、`/v1/models`、两族非流式/流式事件序列（含 Anthropic `ping` 与 OpenAI `[DONE]`/`include_usage`）、`/v1/completions` 文本流、`count_tokens`、连续多轮会话与错误插入后恢复（`t_multi_turn`）、401/400/404 两族错误体、客户端断开触发 `stats.cancelled`。
- `pt10_test_tokenizer`（`tests/tokenizer/test_tokenizer.cpp`）：合成词表 BPE/特殊 token/UTF-8 续接/不支持构造收集；Qwen4 模板 fixture 渲染；`PT10_QWEN4_GGUF` 指向真实 GGUF 时执行 20 条中英样本往返（实测 20/20）与真模板渲染断言（无该环境变量时自动跳过真实词表部分）。
- `pt10_test_engine`（`tests/engine/test_engine.cpp`，离线、合成 Profile/权重/分词器）：`Engine::create` 选路、贪心/采样边界、stop 序列、取消、eos、Usage/Telemetry，以及多步 decode 与多轮 `generate` 的 reset/position 语义（`test_multi_step_and_multi_turn`：增量 decode 与逐步重新 prefill 等价、换不同长度 prompt 后结果与全新实例一致、`kv_tokens_committed` 不跨调用累计、stop 截断后下一次调用从干净状态开始）。
- `pt10_test_gpu_model`（`tests/model/test_gpu_model.cu`，GPU；默认合成必跑，真实重门 `PT10_REAL_WEIGHTS=1`）：合成含 PLE opt-in 多步/对拍用例（`PT10_GPU_PLE=1`，合成小表 + CPU(PLE) 钩子，并断言 PLE 权重缓存 miss→hit/bytes_saved 与常驻 staging async 无 sync）；真实前缀门可设 `PT10_GPU_PREFIX=2,4 PT10_GPU_NTOK=3 PT10_GPU_PLE=1` 对拍 CPU(PLE) vs GPU(PLE)；真实整模 `PT10_GPU_PLE=1` 走 PLE 基线输出（可选 `PT10_REAL_DECODE_STEP=1` 续跑一步 decode；`PT10_REAL_DUMP=<path>` 可选 dump logits/hidden），默认无 PLE 走 golden 门。
- `pt10_test_gpu_model_tp`（`tests/model/test_gpu_model_tp.cu`，GPU；默认合成 2-rank/4-rank）：合成 TP PLE 用例（`PT10_GPU_PLE=1`：TP vs 单卡 PLE/CPU PLE 对拍、多步 `{1,2}+{3}`、rounds 仍 22、缓存 miss→hit、staging async），真实 4-rank PLE 用 `PT10_REAL_WEIGHTS=1 PT10_GPU_PLE=1 PT10_TEST_NRANKS=4 CUDA_VISIBLE_DEVICES=0,1,2,3`（top-1=96021、top-10 与单卡 PLE 一致、rounds=154/bytes=4,505,088 不变）。
- `pt10_test_engine_real`（`tests/engine/test_engine_real.cpp`，**opt-in**）：真实 bundle 打开 + 真实分词器 + `dry_run` 结构检查；bundle 不存在或未设 `PT10_REAL_ENGINE=1` 时 SKIP（退出码 77），整模前向一次很贵（M2 单卡 GPU 3-token 144.3 s，CPU 参考 40 层约 9 分钟），不属常规快路。
- `pt10_test_engine_tp`（`tests/engine/test_engine_tp.cpp`，无 GPU）：多 rank TP 控制帧编解码、socketpair I/O、worker 命令循环、`TpWorkerGroup` fork/握手/错误传播/异常回收（无僵尸）、worker 早退/健康检查与 `peak_device_bytes` 聚合、`/dev/nvidiaN` 预检、拓扑拒绝（`pp!=1`、非 `tp2/tp4`、合成 TP、可见设备不足）与空 spec 单进程回归；必跑，192 断言。
- `pt10_test_engine_tp_real`（`tests/engine/test_engine_tp_real.cpp`，**opt-in**）：真实 bundle 的 TP topology `dry_run`/`pp!=1` 检查；设 `PT10_REAL_ENGINE_TP=1`（`PT10_ENGINE_TP_SPEC` 默认 `tp2`，可设 `tp4`；`PT10_ENGINE_TP_MAX_TOKENS` 默认 1）后跑 `Engine::create` 多 rank + prompt `{1,2,3}` 贪心生成并校验 golden 解码（默认无 PLE top-1=4960；同时设 `PT10_GPU_PLE=1` 时 top-1=96021）；未设 env 或 bundle 缺失返回 77（SKIP），需独占 GPU 窗口并自行持有 `/public/src/pt10-gpu.lock`。
- `pt10_test_engine_ple_real`（`tests/engine/test_engine_ple_real.cpp`，**opt-in**）：设 `PT10_REAL_ENGINE_PLE=1` 后启用 `PT10_GPU_PLE=1`（测试在 `Engine::create`/fork 前设置或沿用已设值）；`PT10_ENGINE_TP_SPEC` 空=单卡、`tp2`/`tp4`=多 rank TP；prompt `{1,2,3}` 贪心 1 token 生成并断言输出 == `decode_incremental({96021})`（PLE 基线，区分无 PLE 的 4960），校验 topology/devices、`tp_exchange_bytes` 精确公式、`peak_device_bytes`、kv 字段与 Engine 销毁回收；未设 env 或 bundle 缺失返回 77（SKIP）。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j 8 --target pt10_test_server pt10_test_tokenizer pt10_test_engine pt10_test_engine_real pt10_test_engine_tp pt10_test_engine_tp_real aerinfer-serve
./build/tests/server/pt10_test_server
./build/tests/engine/pt10_test_engine
./build/tests/engine/pt10_test_engine_tp
PT10_QWEN4_GGUF=/path/to/Qwen4-text-UD-Q4_K_XL.gguf ./build/tests/tokenizer/pt10_test_tokenizer
PT10_REAL_ENGINE_TP=1 PT10_ENGINE_TP_SPEC=tp2 CUDA_VISIBLE_DEVICES=0,1 ./build/tests/engine/pt10_test_engine_tp_real
PT10_REAL_ENGINE_PLE=1 CUDA_VISIBLE_DEVICES=0 ./build/tests/engine/pt10_test_engine_ple_real
PT10_REAL_ENGINE_PLE=1 PT10_ENGINE_TP_SPEC=tp2 CUDA_VISIBLE_DEVICES=0,1 ./build/tests/engine/pt10_test_engine_ple_real
```
