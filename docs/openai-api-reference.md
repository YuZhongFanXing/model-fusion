# Fusion API

Gateway 地址为 `http://127.0.0.1:18130`，公共模型名为 **`dsx-fusion`**。
Main、Base、Domain 和不同 tokenizer 的配置都留在服务内部。客户端只连接 Gateway。

## 协议与约束

| 入口 | 支持内容 |
|---|---|
| `GET /health`、`GET /v1/models` | 服务健康、单一融合模型发现 |
| `POST /v1/chat/completions` | 文本、function tools、工具结果历史、JSON/SSE |
| `POST /v1/completions` | 文本或 Main token IDs、JSON/SSE，容量实验使用此入口 |
| `POST /v1/responses` | 文本 items、function tools/namespace、function_call_output、JSON/SSE |
| `POST /v1/messages` | 文本块、tool_use/tool_result、JSON/SSE，供 Claude Code 使用 |
| `POST /v1/messages/count_tokens` | 渲染后 Main tokenizer 输入计数 |
| `POST /v1/requests/{request_id}/cancel` | 请求取消，支持幂等调用 |
| `GET /v1/requests/{request_id}` | 使用原凭据只读查询传输状态和物理清理确认 |

当前部署为文本贪心生成：省略 `temperature` 时设为 0，显式非零温度、惩罚、`n>1` 等不支持的
参数在进入模型前返回 400。关闭思考模式；Responses 使用 `reasoning.effort=none`、`summary=none`。
当前执行器不输出 token 概率。Completions 的 `logprobs=0` 和 Responses 的
`include=["message.output_text.logprobs"]` 均在网关返回 400。
服务不执行工具、规划任务或保存会话。客户端保存历史、执行工具并提交结果。

工具 auto 模式使用 DeepSeek-V4.1 DSML parser。只有完整解析了该次调用的全部参数，才发送工具参数 delta。
`tool_choice=required`、指定函数和 `response_format` 使用 vLLM 语法约束，掩码应用于融合后的最终评分。
`strict=true` 的 auto 工具选择尚不支持，明确返回 400；custom/freeform tools、服务端内置工具、
多模态和思考输出尚未验收。Responses 必须由客户端回传完整历史：默认 `store=false`，
拒绝 `store=true`、`background`、`previous_response_id` 和服务器保存的历史引用。

## Token 预算

输入经 Main 模板渲染和 tokenize 后，加上预留输出不得超过 **256000 tokens**。
工具定义、历史 tool calls 和 tool results 都计入输入。Chat 可以使用 `max_completion_tokens` 或
`max_tokens`，一次请求只指定一个。Completions 和 Messages 使用 `max_tokens`，Responses 使用
`max_output_tokens`。上述字段指定的预留包含在 256000 总额内。

本部署每次最多生成 4096 个 Main tokens，分为最多两个 2048-token SubQuery。省略输出上限时使用 4096。
更长输出需要同时调整内部配置并重新验证，不能仅修改客户端数字。
Main 保留完整规范输入，辅助视图按配置确定性裁剪。当前配置的辅助逻辑视图为 3072 Main tokens，
Base 和 Domain 各有 16384 auxiliary tokens 的物理窗口，实际投影长度须通过容量检查。

## 请求与流

```bash
curl -sS http://127.0.0.1:18130/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: example-attempt-1' \
  -d '{"model":"dsx-fusion","messages":[{"role":"user","content":"说明润滑脂的作用。"}],"max_tokens":64}'
```

`stream=true` 使用对应协议的 SSE。Chat/Completions 正常结束有 `[DONE]`；Responses 有
`response.completed`；Messages 有 `message_stop`。客户端必须区分正常结束与中途断流。
Chat 流中设置 `stream_options.include_usage=true` 可取得 usage；不能以事件数估算 tokens。
usage 来自 Main tokenizer，服务不会编造取消后的完整 usage。

## 打断、重试与所有权

客户端断开 JSON 或 SSE 连接会触发取消，包括等待首个响应头的阶段。主动取消时，客户端应在
生成请求中预先指定唯一的 `X-Request-Id`，这样无需等待响应头即可打断：

```bash
curl -sS -X POST http://127.0.0.1:18130/v1/requests/example-attempt-1/cancel
```

响应的 `status` 为 `cancelling` 或 `cancelled`；`transport_closed` 表示公共连接结束；
**`cleanup_acknowledged=true` 才表示原生运行时已等待在途工作并清理 Main/Base/Domain 请求状态**。
请用 `GET /v1/requests/{request_id}` 轮询清理确认。对于包含多个 prompt 的 Completions，
整组确认要求每个子请求都已完成物理清理，包括先于取消正常结束的子请求。
预填充在 DSX 安全边界协作退出，不强杀 worker；已提交 CUDA 工作和正在进行的存储读取仍需完成。
取消后不会补发成功终止事件。超时使用同一清理路径；未发送响应头时返回 504，主动取消返回 409。

请求 ID 限制为 1–128 个 ASCII 字母、数字、`_.:-`。每次重试用新 ID；最近完成 ID 在有界保留期内
不能重用（409）。请求身份按凭据隔离；他人的 ID 与未知 ID 均返回 404。
达到 `max_active_requests` 返回 429。进程重启不恢复取消查询记录。

`common.services.gateway.api_key_env` 可指定环境变量名启用共享凭据；密钥值仅放环境中。
支持 `Authorization: Bearer ...` 和 `x-api-key`。本地默认只监听 127.0.0.1，未配置密钥时同属匿名身份。
若启用密钥，取消请求与原请求必须使用同一凭据。内部服务端口不作为公共入口。

## 已实测客户端配置

验收版本：Codex CLI **0.169.1**、Claude Code **2.1.218**、OpenCode **1.18.31**。
三者都实际执行了读取文件、修改代码、运行测试、回传工具结果和最终答复。
可复现配置及隔离任务在 `tests/validation/validate_agent_clients.py`；性能和限制见[验证基线](implementation-summary.md)。

- Codex：自定义 provider，`base_url=http://127.0.0.1:18130/v1`、`wire_api=responses`、
  `supports_websockets=false`、`model=dsx-fusion`、`model_context_window=256000`，关闭 web search、
  reasoning 和 reasoning summary。验收使用 `--ignore-user-config --ephemeral --no-daemon`，
  关闭 multi_agent/goals。模型未登记于 CLI 内置目录时会出现 fallback metadata 提示；该组合已完成实际任务。
- Claude Code：`ANTHROPIC_BASE_URL=http://127.0.0.1:18130`（不加 `/v1`）、
  `ANTHROPIC_MODEL=dsx-fusion`，凭据通过环境设置。关闭 thinking/tool search。
  验收使用 `--bare`、隔离配置、显式 Read/Edit/Bash 工具和短 system prompt；不代表全部插件与默认扩展功能已兼容。
- OpenCode 1.18.31：使用 `provider.fusion.npm=@ai-sdk/openai-compatible`，
  `options.baseURL=http://127.0.0.1:18130/v1`、模型 `fusion/dsx-fusion`，
  `limit.context=256000`、`limit.output=4096`、`agent.build.temperature=0`，开启 tool_call。
  此版本需用单数 `provider`；最新在线文档中的复数 `providers` 配置在本版本会被忽略。

参考：[Codex 配置](https://developers.openai.com/codex/config-reference/)、
[Claude Code Gateway 协议](https://code.claude.com/docs/en/llm-gateway-protocol)、
[OpenCode Providers](https://opencode.ai/docs/providers/)。客户端升级需要重新执行对应真实任务测试。
